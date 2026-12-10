//! Renderer port 2 (`BOXON_PORT_DESCRIPTORS=1`, read in `boxon-gpu-vk`'s
//! `port_descriptors`): instruments caller-supplied descriptor-copy stores so
//! the Vulkan frontend knows which shader-visible descriptor heap slots were
//! written.
//!
//! Each instrumented store becomes a jump to a generated stub that executes
//! the store, checks whether the destination lies in the heap described by
//! [`Marks`], marks the corresponding slot(s) and 4 KiB chunk(s), and jumps
//! back. Every general-purpose register is preserved; flags may be clobbered
//! (callers supply windows whose trailing instructions reset flags before use).
//!
//! Zero target binary RVAs or `.text` byte slices live here; site descriptors
//! are supplied by the caller (for example from an external `TitleProfile`),
//! discovered generically at runtime, or loaded from the user's local cache.

use std::path::{Path, PathBuf};

/// The cells the stubs read, `#[repr(C)]` in `boxon-gpu-vk`: the heap's first
/// byte, its length in bytes (0: none, nothing is marked), the map of slots
/// (a byte each), the map of chunks (a byte for 128 slots).
pub const MARKS_LEN: usize = 32;

/// Descriptor store instruction shape handled by the stub emitter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreKind {
    /// Single `vmovups [base+index], ymm0` store decoded via [`lea_of`].
    SingleSib,
    /// Any 256-bit VEX vector memory store decoded via [`lea_of_vec32`].
    GenericVec32,
    /// Any 128-bit VEX or legacy SSE vector memory store decoded via [`lea_of_vec16`].
    GenericVec16,
    /// Four consecutive unrolled 32-byte `vmovups [base_reg+0x60..0], ymm*` stores.
    FourUnrolled { base_reg: u8 },
}

/// A store site to hook: window RVA in the image, store offset inside the
/// window, store byte length, instruction shape, and expected window bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Site {
    pub window: usize,
    pub store: usize,
    pub len: usize,
    pub kind: StoreKind,
    pub bytes: Vec<u8>,
}

/// `lea rax, [base+index]` for a `vmovups [base+index], ymm0` (VEX, ModRM
/// 04h with a SIB byte, no displacement, the stack pointer not its base):
/// `None` for another form.
pub fn lea_of(store: &[u8]) -> Option<[u8; 4]> {
    let (x, b, op_at) = match *store.first()? {
        0xc5 => (false, false, 2),
        0xc4 => {
            let p = *store.get(1)?;
            if p & 0x1f != 1 {
                return None;
            }
            (p & 0x40 == 0, p & 0x20 == 0, 3)
        }
        _ => return None,
    };
    let (op, modrm, sib) = (
        *store.get(op_at)?,
        *store.get(op_at + 1)?,
        *store.get(op_at + 2)?,
    );
    if op != 0x11 || modrm != 0x04 || store.len() != op_at + 3 {
        return None;
    }
    // No base (mode 0, base 101), or the stack pointer as base, or rsp as index (none).
    if sib & 7 == 5 || (sib & 7 == 4 && !b) || (sib >> 3 & 7 == 4 && !x) {
        return None;
    }
    Some([0x48 | u8::from(x) << 1 | u8::from(b), 0x8d, 0x04, sib])
}

/// `jmp rel32` at `at` to `to`, if it reaches.
#[cfg(any(windows, test))]
fn rel_jump(at: usize, to: usize) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (at as i64 + 5)).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// Decoded 256-bit VEX memory store metadata for generic analysis.
struct DecodedVec32 {
    len: usize,
    x: bool,
    b: bool,
    modrm: u8,
    sib: Option<u8>,
    disp: i32,
    lea: Vec<u8>,
}

/// Decoded memory operand: encoded length, `modrm`, `sib`, displacement, and the `lea` bytes.
type MemLea = (usize, u8, Option<u8>, i32, Vec<u8>);

fn decode_mem_lea(code: &[u8], x: bool, b: bool, modrm_at: usize) -> Option<MemLea> {
    let modrm = *code.get(modrm_at)?;
    let mode = modrm >> 6;
    let rm = modrm & 7;
    if mode == 3 || (mode == 0 && rm == 5) {
        return None;
    }
    let rest_at = modrm_at + 1;
    let sib = if rm == 4 {
        let s = *code.get(rest_at)?;
        if (s & 7 == 4 && !b) || (mode == 0 && s & 7 == 5) {
            return None;
        }
        Some(s)
    } else {
        None
    };
    let disp_at = rest_at + usize::from(sib.is_some());
    let (disp_len, disp) = match mode {
        1 => (1, i32::from(*code.get(disp_at)? as i8)),
        2 => {
            let bytes: [u8; 4] = code.get(disp_at..disp_at + 4)?.try_into().ok()?;
            (4, i32::from_le_bytes(bytes))
        }
        _ => (0, 0),
    };
    let len = disp_at + disp_len;
    let mut lea = Vec::with_capacity(2 + (len - rest_at));
    lea.push(0x48 | (u8::from(x) << 1) | u8::from(b));
    lea.push(0x8d);
    lea.push(modrm & 0xc7);
    lea.extend_from_slice(&code[rest_at..len]);
    Some((len, modrm, sib, disp, lea))
}

fn decode_vex_store(code: &[u8], want_l: u8) -> Option<DecodedVec32> {
    let (x, b, vvvv, l, pp, op_at) = match *code.first()? {
        0xc5 => {
            let b1 = *code.get(1)?;
            (false, false, (b1 >> 3) & 0x0f, (b1 >> 2) & 1, b1 & 3, 2)
        }
        0xc4 => {
            let b1 = *code.get(1)?;
            if b1 & 0x1f != 1 {
                return None;
            }
            let b2 = *code.get(2)?;
            (
                b1 & 0x40 == 0,
                b1 & 0x20 == 0,
                (b2 >> 3) & 0x0f,
                (b2 >> 2) & 1,
                b2 & 3,
                3,
            )
        }
        _ => return None,
    };
    if l != want_l || vvvv != 0x0f {
        return None;
    }
    let op = *code.get(op_at)?;
    let supported = matches!((op, pp), (0x11 | 0x29, 0 | 1) | (0x7f, 1 | 2));
    if !supported {
        return None;
    }
    let (len, modrm, sib, disp, lea) = decode_mem_lea(code, x, b, op_at + 1)?;
    Some(DecodedVec32 {
        len,
        x,
        b,
        modrm,
        sib,
        disp,
        lea,
    })
}

fn decode_vec32(code: &[u8]) -> Option<DecodedVec32> {
    decode_vex_store(code, 1)
}

/// Decodes any 256-bit VEX memory store (`vmovups`/`vmovupd`/`vmovaps`/`vmovapd`/`vmovdqa`/`vmovdqu`)
/// that is at least 5 bytes long and produces `(len, lea_rax_mem)`.
pub fn lea_of_vec32(code: &[u8]) -> Option<(usize, Vec<u8>)> {
    let decoded = decode_vec32(code)?;
    (decoded.len >= 5).then_some((decoded.len, decoded.lea))
}

/// Decodes any 128-bit VEX or legacy SSE vector memory store
/// (`vmovup*`/`vmovap*`/`vmovdq*` and `movup*`/`movap*`/`movdq*`)
/// that is at least 5 bytes long and produces `(len, lea_rax_mem)`.
pub fn lea_of_vec16(code: &[u8]) -> Option<(usize, Vec<u8>)> {
    if let Some(decoded) = decode_vex_store(code, 0) {
        return (decoded.len >= 5).then_some((decoded.len, decoded.lea));
    }
    let mut pos = 0usize;
    let prefix = match *code.get(pos)? {
        0x66 | 0xf3 => {
            pos += 1;
            Some(code[0])
        }
        _ => None,
    };
    let (x, b) = match *code.get(pos)? {
        rex @ 0x40..=0x4f => {
            pos += 1;
            (rex & 0x02 != 0, rex & 0x01 != 0)
        }
        _ => (false, false),
    };
    if *code.get(pos)? != 0x0f {
        return None;
    }
    let op = *code.get(pos + 1)?;
    let supported = matches!(
        (prefix, op),
        (None | Some(0x66), 0x11 | 0x29) | (Some(0x66) | Some(0xf3), 0x7f)
    );
    if !supported {
        return None;
    }
    let (len, _, _, _, lea) = decode_mem_lea(code, x, b, pos + 2)?;
    (len >= 5).then_some((len, lea))
}

fn base_disp_of_vec32(code: &[u8]) -> Option<(usize, u8, i32)> {
    let d = decode_vec32(code)?;
    let mode = d.modrm >> 6;
    let rm = d.modrm & 7;
    let base_reg = match d.sib {
        Some(sib) => {
            // Only scale=1 with no index register (index bits == 4 and REX.X == 0):
            // `[r12 + r12 + disp]` has `sib == 0x24`, `b == true`, `x == true` and must be rejected.
            if sib != 0x24 || !d.b || d.x {
                return None;
            }
            12
        }
        None => (u8::from(d.b) << 3) | rm,
    };
    if base_reg == 4 || (mode == 0 && d.disp != 0) {
        return None;
    }
    Some((d.len, base_reg, d.disp))
}

fn match_four_unrolled(image: &[u8], start: usize) -> Option<Site> {
    let tail = image.get(start..)?;
    let mut off = 0usize;
    let mut base_reg: Option<u8> = None;
    let mut seen_disps = [false; 4];
    for _ in 0..4 {
        let (len, base, disp) = base_disp_of_vec32(tail.get(off..)?)?;
        if let Some(prev) = base_reg {
            if prev != base {
                return None;
            }
        } else {
            base_reg = Some(base);
        }
        let slot = match disp {
            0x00 => 0,
            0x20 => 1,
            0x40 => 2,
            0x60 => 3,
            _ => return None,
        };
        if seen_disps[slot] {
            return None;
        }
        seen_disps[slot] = true;
        off += len;
    }
    if off < 5 || !seen_disps.into_iter().all(|s| s) {
        return None;
    }
    Some(Site {
        window: start,
        store: 0,
        len: off,
        kind: StoreKind::FourUnrolled {
            base_reg: base_reg?,
        },
        bytes: tail[..off].to_vec(),
    })
}

/// Generically inspects code at `rva` inside `image` and, if it is a supported 256-bit
/// descriptor store (or one of four consecutive unrolled stores into `[base+0..0x60]`),
/// returns a self-contained [`Site`] with `store = 0` and exact instruction bytes.
pub fn analyze_store_at(image: &[u8], rva: usize) -> Option<Site> {
    if let Some(site) = match_four_unrolled(image, rva) {
        return Some(site);
    }
    if let Some((_, base, disp)) = base_disp_of_vec32(image.get(rva..)?)
        && matches!(disp, 0x00 | 0x20 | 0x40 | 0x60)
    {
        for back in 4..=24 {
            let Some(cand) = rva.checked_sub(back) else {
                break;
            };
            if let Some(site) = match_four_unrolled(image, cand)
                && site.kind == (StoreKind::FourUnrolled { base_reg: base })
                && cand + site.len > rva
            {
                return Some(site);
            }
        }
    }
    if let Some((len, _)) = lea_of_vec32(image.get(rva..)?) {
        let bytes = image.get(rva..rva + len)?.to_vec();
        let kind = if lea_of(&bytes).is_some() {
            StoreKind::SingleSib
        } else {
            StoreKind::GenericVec32
        };
        return Some(Site {
            window: rva,
            store: 0,
            len,
            kind,
            bytes,
        });
    }
    let (len, _) = lea_of_vec16(image.get(rva..)?)?;
    let bytes = image.get(rva..rva + len)?.to_vec();
    Some(Site {
        window: rva,
        store: 0,
        len,
        kind: StoreKind::GenericVec16,
        bytes,
    })
}

/// Resolves the per-binary descriptor-site cache file path for `pe_blake3` under
/// `$XDG_CACHE_HOME/boxon/descriptor-sites/<prefix16>.sites`,
/// `$HOME/.cache/boxon/descriptor-sites/<prefix16>.sites`, or
/// `%LOCALAPPDATA%\Boxon\cache\descriptor-sites\<prefix16>.sites`.
pub fn cache_path_for(pe_blake3: &str) -> Option<PathBuf> {
    cache_path_with(pe_blake3, |k| {
        match k {
            "XDG_CACHE_HOME" => boxon_core::env::var_os(k).or_else(|| std::env::var_os(k)),
            _ => std::env::var_os(k),
        }
        .filter(|v| !v.is_empty())
    })
}

fn cache_path_with(
    pe_blake3: &str,
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Option<PathBuf> {
    if !pe_blake3.is_ascii()
        || pe_blake3.len() < 16
        || !pe_blake3.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return None;
    }
    let prefix = pe_blake3[..16].to_ascii_lowercase();
    let non_empty = |k: &str| env(k).filter(|v| !v.is_empty());
    let dir = if let Some(xdg) = non_empty("XDG_CACHE_HOME") {
        boxon_core::live_config::resolve_host_path(&PathBuf::from(xdg))
            .join("boxon")
            .join("descriptor-sites")
    } else if let Some(home) = non_empty("HOME") {
        let base = PathBuf::from(home).join(".cache");
        boxon_core::live_config::resolve_host_path(&base)
            .join("boxon")
            .join("descriptor-sites")
    } else {
        let local = non_empty("LOCALAPPDATA")?;
        PathBuf::from(local)
            .join("Boxon")
            .join("cache")
            .join("descriptor-sites")
    };
    Some(dir.join(format!("{prefix}.sites")))
}

fn parse_hex_bytes(hex: &str) -> Option<Vec<u8>> {
    if hex.is_empty() || !hex.len().is_multiple_of(2) || !hex.is_ascii() {
        return None;
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for pair in hex.as_bytes().as_chunks::<2>().0 {
        let s = std::str::from_utf8(pair).ok()?;
        out.push(u8::from_str_radix(s, 16).ok()?);
    }
    Some(out)
}

/// Loads cached descriptor store sites from `path`, ignoring missing or malformed lines.
pub fn load_cached_sites(path: &Path) -> Vec<Site> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut sites = Vec::new();
    let mut seen_rvas = std::collections::BTreeSet::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(rva_s), Some(kind_s), Some(len_s), Some(hex_s), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            continue;
        };
        let Ok(rva) = usize::from_str_radix(rva_s.trim_start_matches("0x"), 16) else {
            continue;
        };
        let Ok(len) = len_s.parse::<usize>() else {
            continue;
        };
        let Some(bytes) = parse_hex_bytes(hex_s) else {
            continue;
        };
        if len < 5 || bytes.len() < len {
            continue;
        }
        let kind = if kind_s == "single_sib" {
            StoreKind::SingleSib
        } else if kind_s == "generic_vec32" {
            StoreKind::GenericVec32
        } else if kind_s == "generic_vec16" {
            StoreKind::GenericVec16
        } else if let Some(reg_s) = kind_s.strip_prefix("four_unrolled:") {
            let Ok(base_reg) = reg_s.parse::<u8>() else {
                continue;
            };
            if base_reg >= 16 || base_reg == 4 {
                continue;
            }
            StoreKind::FourUnrolled { base_reg }
        } else {
            continue;
        };
        if seen_rvas.insert(rva) {
            sites.push(Site {
                window: rva,
                store: 0,
                len,
                kind,
                bytes,
            });
        }
    }
    sites
}

/// Atomically writes deduplicated `sites` to `path`.
pub fn save_cached_sites(path: &Path, sites: &[Site]) -> std::io::Result<()> {
    use std::fmt::Write as _;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut dedup: std::collections::BTreeMap<usize, &Site> = std::collections::BTreeMap::new();
    for site in sites {
        if site.len >= 5 && site.store + site.len <= site.bytes.len() {
            dedup.entry(site.window + site.store).or_insert(site);
        }
    }
    let mut text = String::from("# rva kind len bytes\n");
    for (rva, site) in dedup {
        let slice = &site.bytes[site.store..site.store + site.len];
        let mut hex = String::with_capacity(slice.len() * 2);
        for &b in slice {
            let _ = write!(&mut hex, "{b:02x}");
        }
        let kind = match site.kind {
            StoreKind::SingleSib => "single_sib".to_string(),
            StoreKind::GenericVec32 => "generic_vec32".to_string(),
            StoreKind::GenericVec16 => "generic_vec16".to_string(),
            StoreKind::FourUnrolled { base_reg } => format!("four_unrolled:{base_reg}"),
        };
        let _ = writeln!(&mut text, "{rva:x} {kind} {} {hex}", site.len);
    }
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&tmp, text)?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(path);
        std::fs::rename(&tmp, path).map_err(|_| err)?;
    }
    Ok(())
}

/// Generates the stub at `to` for `store` at `at`, marking slots in `marks`
/// and jumping back to `at + store.len()`, preserving all GPRs and RFLAGS.
#[cfg(any(windows, test))]
fn stub(store: &[u8], kind: StoreKind, at: usize, to: usize, marks: usize) -> Option<Vec<u8>> {
    match kind {
        StoreKind::FourUnrolled { base_reg } => {
            if base_reg >= 16 || base_reg == 4 || store.len() < 5 {
                return None;
            }
            let mut out = store.to_vec();
            out.extend([0x50, 0x52, 0x51, 0x9c]); // push rax ; push rdx ; push rcx ; pushfq
            // mov rax, base_reg
            out.extend([
                0x48 | ((base_reg >> 3) << 2),
                0x89,
                0xc0 | ((base_reg & 7) << 3),
            ]);
            out.extend([0x48, 0xba]); // mov rdx, marks
            out.extend((marks as u64).to_le_bytes());
            out.extend([0x48, 0x2b, 0x02]); // sub rax, [rdx]
            out.extend([0x48, 0x8b, 0x4a, 0x08]); // mov rcx, [rdx+8]
            out.extend([0x48, 0x81, 0xe9, 0x80, 0x00, 0x00, 0x00]); // sub rcx, 0x80
            out.extend([0x72, 44]); // jb skip (+44)
            out.extend([0x48, 0x39, 0xc8]); // cmp rax, rcx
            out.extend([0x77, 39]); // ja skip (+39)
            out.extend([0x48, 0xc1, 0xe8, 0x05]); // shr rax, 5
            out.extend([0x48, 0x8b, 0x4a, 0x10]); // mov rcx, [rdx+16]
            out.extend([0xc7, 0x04, 0x01, 0x01, 0x01, 0x01, 0x01]); // mov dword [rcx+rax], 0x01010101
            out.extend([0x48, 0x8b, 0x4a, 0x18]); // mov rcx, [rdx+24]
            out.extend([0x48, 0x8d, 0x50, 0x03]); // lea rdx, [rax+3]
            out.extend([0x48, 0xc1, 0xe8, 0x07]); // shr rax, 7
            out.extend([0x48, 0xc1, 0xea, 0x07]); // shr rdx, 7
            out.extend([0xc6, 0x04, 0x01, 0x01]); // mov byte [rcx+rax], 1
            out.extend([0xc6, 0x04, 0x11, 0x01]); // mov byte [rcx+rdx], 1
            out.extend([0x9d, 0x59, 0x5a, 0x58]); // popfq ; pop rcx ; pop rdx ; pop rax
            let back = rel_jump(to + out.len(), at + store.len())?;
            out.extend(back);
            Some(out)
        }
        StoreKind::SingleSib | StoreKind::GenericVec32 | StoreKind::GenericVec16 => {
            if store.len() < 5 {
                return None;
            }
            let lea = match kind {
                StoreKind::SingleSib => lea_of(store)?.to_vec(),
                StoreKind::GenericVec32 => lea_of_vec32(store)?.1,
                StoreKind::GenericVec16 => lea_of_vec16(store)?.1,
                StoreKind::FourUnrolled { .. } => unreachable!(),
            };
            let mut out = store.to_vec();
            out.push(0x50); // push rax
            out.extend(lea); // lea rax, [mem]
            out.extend([0x52, 0x51, 0x9c]); // push rdx ; push rcx ; pushfq
            out.extend([0x48, 0xba]); // mov rdx, marks
            out.extend((marks as u64).to_le_bytes());
            out.extend([0x48, 0x2b, 0x02]); // sub rax, [rdx]
            out.extend([0x48, 0x3b, 0x42, 0x08]); // cmp rax, [rdx+8]
            out.extend([0x73, 0x18]); // jae past the marks
            out.extend([0x48, 0xc1, 0xe8, 0x05]); // shr rax, 5: the slot
            out.extend([0x48, 0x8b, 0x4a, 0x10]); // mov rcx, [rdx+16]
            out.extend([0xc6, 0x04, 0x01, 0x01]); // mov byte [rcx+rax], 1
            out.extend([0x48, 0xc1, 0xe8, 0x07]); // shr rax, 7: the chunk
            out.extend([0x48, 0x8b, 0x4a, 0x18]); // mov rcx, [rdx+24]
            out.extend([0xc6, 0x04, 0x01, 0x01]); // mov byte [rcx+rax], 1
            out.extend([0x9d, 0x59, 0x5a, 0x58]); // popfq ; pop rcx ; pop rdx ; pop rax
            let back = rel_jump(to + out.len(), at + store.len())?;
            out.extend(back);
            Some(out)
        }
    }
}

/// What became of a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hooked {
    Done,
    /// Its bytes are not the ones expected: left alone.
    Differs,
    /// Outside the image, no room for code near it, or Windows refused.
    Failed(&'static str),
}

#[cfg(windows)]
static LAST_STUB: [std::sync::atomic::AtomicUsize; 2] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 2];

/// Address and byte length of the stub allocation from the most recent [`apply`]
/// call that patched at least one site.
#[cfg(windows)]
pub fn last_stub_range() -> Option<(usize, usize)> {
    let len = LAST_STUB[1].load(std::sync::atomic::Ordering::Relaxed);
    (len != 0).then(|| (LAST_STUB[0].load(std::sync::atomic::Ordering::Relaxed), len))
}

/// Hooks `sites` in the image of `size` bytes at `base`; the stubs read the
/// cells at `marks` ([`MARKS_LEN`] bytes).
///
/// # Safety
/// The image stays mapped and no thread runs its code yet; `marks` stays
/// valid for as long as the image runs.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, marks: usize, sites: &[Site]) -> Vec<Hooked> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    LAST_STUB[0].store(0, std::sync::atomic::Ordering::Relaxed);
    LAST_STUB[1].store(0, std::sync::atomic::Ordering::Relaxed);
    let mut room: Option<(usize, usize)> = None;
    let mut out = Vec::new();
    for site in sites {
        let done = (|| {
            if site.len < 5
                || site
                    .window
                    .checked_add(site.bytes.len())
                    .is_none_or(|end| end > size)
                || site
                    .store
                    .checked_add(site.len)
                    .is_none_or(|end| end > site.bytes.len())
            {
                return Hooked::Failed("outside the image");
            }
            let window = base + site.window;
            // SAFETY: inside the mapped image (checked above).
            let there =
                unsafe { std::slice::from_raw_parts(window as *const u8, site.bytes.len()) };
            if there != site.bytes {
                return Hooked::Differs;
            }
            let at = window + site.store;
            if room.is_none() {
                room = crate::console_insn::near(at).map(|place| (place, 0));
            }
            let Some((place, used)) = room.as_mut() else {
                return Hooked::Failed("no room for code near target binary");
            };
            let to = *place + *used;
            let store = &site.bytes[site.store..site.store + site.len];
            let (Some(body), Some(jump)) = (
                stub(store, site.kind, at, to, marks),
                crate::console_insn::jump(at, to),
            ) else {
                return Hooked::Failed("not a store of the expected form, or out of reach");
            };
            if *used + body.len() > crate::console_insn::STUBS_LEN {
                return Hooked::Failed("no room for code near target binary");
            }
            let mut old = 0;
            // SAFETY: our own code memory, which nothing runs yet; then the
            // store, whose page is made writable for it and put back, and
            // which nothing runs either.
            unsafe {
                std::ptr::copy_nonoverlapping(body.as_ptr(), to as *mut u8, body.len());
                if VirtualProtect(at as *const _, site.len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                    return Hooked::Failed("Windows would not make it writable");
                }
                std::ptr::write_bytes(at as *mut u8, 0x90, site.len);
                std::ptr::copy_nonoverlapping(jump.as_ptr(), at as *mut u8, jump.len());
                VirtualProtect(at as *const _, site.len, old, &mut old);
                FlushInstructionCache(GetCurrentProcess(), at as *const _, site.len);
            }
            *used += body.len().next_multiple_of(16);
            Hooked::Done
        })();
        let offset = format_args!("{:#x}", site.window + site.store);
        match done {
            Hooked::Done => tracing::info!(
                site = %offset,
                "renderer port 2: descriptor record store patched to mark heap slot (BOXON_PORT_DESCRIPTORS)"
            ),
            Hooked::Differs => tracing::warn!(
                site = %offset,
                "renderer port 2: not patched, bytes at site do not match expected profile"
            ),
            Hooked::Failed(why) => tracing::warn!(site = %offset, why, "renderer port 2: not patched"),
        }
        out.push(done);
    }
    if let Some((place, used)) = room
        && used > 0
    {
        LAST_STUB[0].store(place, std::sync::atomic::Ordering::Relaxed);
        LAST_STUB[1].store(
            crate::console_insn::STUBS_LEN,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Synthetic `Marks` matching `boxon-gpu-vk`'s `#[repr(C)]` layout.
    #[cfg(windows)]
    #[repr(C)]
    struct Marks {
        start: u64,
        len: u64,
        slots: *mut u8,
        chunks: *mut u8,
    }

    #[cfg(windows)]
    fn synthetic_single_sib_site() -> Site {
        // Synthetic window:
        //   and ecx, 7FE0h            (6 bytes)
        //   vmovups ymm0, [rsi]       (4 bytes)
        //   vmovups [rcx+rsi], ymm0   (5 bytes, store at offset 10)
        //   cmp eax, eax              (2 bytes)
        Site {
            window: 0,
            store: 10,
            len: 5,
            kind: StoreKind::SingleSib,
            bytes: vec![
                0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, // and ecx, 7FE0h
                0xc5, 0xfc, 0x10, 0x06, // vmovups ymm0, [rsi]
                0xc5, 0xfc, 0x11, 0x04, 0x31, // vmovups [rcx+rsi], ymm0
                0x39, 0xc0, // cmp eax, eax
            ],
        }
    }

    fn synthetic_four_unrolled_site() -> Site {
        // Synthetic 4-record unrolled store into [rbx+0x60..0]:
        //   vmovups ymm3, [r12+0x60]  (7 bytes)
        //   vmovups [rbx+0x60], ymm3  (5 bytes)
        //   vmovups [rbx+0x40], ymm2  (5 bytes)
        //   vmovups [rbx+0x20], ymm1  (5 bytes)
        //   vmovups [rbx], ymm0       (4 bytes)
        //   xor eax, eax              (2 bytes)
        Site {
            window: 0,
            store: 7,
            len: 19,
            kind: StoreKind::FourUnrolled { base_reg: 3 },
            bytes: vec![
                0xc4, 0xc1, 0x7c, 0x10, 0x5c, 0x24, 0x60, // vmovups ymm3, [r12+0x60]
                0xc5, 0xfc, 0x11, 0x5b, 0x60, // vmovups [rbx+0x60], ymm3
                0xc5, 0xfc, 0x11, 0x53, 0x40, // vmovups [rbx+0x40], ymm2
                0xc5, 0xfc, 0x11, 0x4b, 0x20, // vmovups [rbx+0x20], ymm1
                0xc5, 0xfc, 0x11, 0x03, // vmovups [rbx], ymm0
                0x31, 0xc0, // xor eax, eax
            ],
        }
    }

    #[test]
    fn lea_of_decodes_sib_stores_and_rejects_invalid_forms() {
        assert_eq!(
            lea_of(&[0xc5, 0xfc, 0x11, 0x04, 0x31]).unwrap(),
            [0x48, 0x8d, 0x04, 0x31] // lea rax, [rcx+rsi]
        );
        assert_eq!(
            lea_of(&[0xc4, 0x81, 0x7c, 0x11, 0x04, 0x01]).unwrap(),
            [0x4b, 0x8d, 0x04, 0x01] // lea rax, [r9+r8]
        );
        assert_eq!(
            lea_of(&[0xc4, 0xa1, 0x7c, 0x11, 0x04, 0x07]).unwrap(),
            [0x4a, 0x8d, 0x04, 0x07] // lea rax, [rdi+r8]
        );

        let four = synthetic_four_unrolled_site();
        assert!(
            stub(
                &four.bytes[four.store..four.store + four.len],
                four.kind,
                0x1000,
                0x2000,
                0x3000
            )
            .is_some()
        );

        // Displacement, stack pointer base, or load opcode must be rejected.
        assert!(lea_of(&[0xc5, 0xfc, 0x11, 0x44, 0x31, 0x08]).is_none());
        assert!(lea_of(&[0xc5, 0xfc, 0x11, 0x04, 0x24]).is_none());
        assert!(lea_of(&[0xc5, 0xfc, 0x10, 0x04, 0x31]).is_none());
    }

    #[test]
    fn lea_of_vec32_decodes_addressing_modes_and_rejects_invalid() {
        // vmovups [rbx+0x20], ymm1 (disp8)
        let (len, lea) = lea_of_vec32(&[0xc5, 0xfc, 0x11, 0x4b, 0x20]).unwrap();
        assert_eq!(len, 5);
        assert_eq!(lea, vec![0x48, 0x8d, 0x43, 0x20]);

        // vmovdqu [rcx+r8*1+0x40], ymm0 (3-byte VEX, SIB + disp8, B=0, X=1)
        let (len, lea) = lea_of_vec32(&[0xc4, 0xa1, 0x7e, 0x7f, 0x44, 0x01, 0x40]).unwrap();
        assert_eq!(len, 7);
        assert_eq!(lea, vec![0x4a, 0x8d, 0x44, 0x01, 0x40]);

        // vmovaps [r12+0x60], ymm2 (3-byte VEX, B=1, rm=4, sib=0x24, disp8)
        let (len, lea) = lea_of_vec32(&[0xc4, 0xc1, 0x7c, 0x29, 0x54, 0x24, 0x60]).unwrap();
        assert_eq!(len, 7);
        assert_eq!(lea, vec![0x49, 0x8d, 0x44, 0x24, 0x60]);

        // 4-byte store `[rbx], ymm0` is too short (< 5 bytes) for a single-site jump.
        assert!(lea_of_vec32(&[0xc5, 0xfc, 0x11, 0x03]).is_none());
        // Register-only, RIP-relative, RSP-base, and disp32-only SIB must be rejected.
        assert!(lea_of_vec32(&[0xc5, 0xfc, 0x11, 0xc1]).is_none());
        assert!(lea_of_vec32(&[0xc5, 0xfc, 0x11, 0x05, 0x10, 0x00, 0x00, 0x00]).is_none());
        assert!(lea_of_vec32(&[0xc5, 0xfc, 0x11, 0x44, 0x24, 0x20]).is_none());
        assert!(lea_of_vec32(&[0xc5, 0xfc, 0x11, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00]).is_none());
        // 128-bit (L=0) store is rejected by 256-bit analyzer.
        assert!(lea_of_vec32(&[0xc5, 0xf8, 0x11, 0x4b, 0x20]).is_none());
    }

    #[test]
    fn analyze_store_at_identifies_single_generic_and_four_unrolled() {
        let mut image = vec![0x90u8; 256];
        // Offset 0x10: SingleSib (`vmovups [rcx+rsi], ymm0`)
        let single = [0xc5, 0xfc, 0x11, 0x04, 0x31];
        image[0x10..0x10 + single.len()].copy_from_slice(&single);
        let site_s = analyze_store_at(&image, 0x10).unwrap();
        assert_eq!(site_s.kind, StoreKind::SingleSib);
        assert_eq!(site_s.window, 0x10);
        assert_eq!(site_s.store, 0);
        assert_eq!(site_s.len, 5);

        // Offset 0x30: GenericVec32 (`vmovups [rbx+0x20], ymm1`)
        let generic = [0xc5, 0xfc, 0x11, 0x4b, 0x20];
        image[0x30..0x30 + generic.len()].copy_from_slice(&generic);
        let site_g = analyze_store_at(&image, 0x30).unwrap();
        assert_eq!(site_g.kind, StoreKind::GenericVec32);
        assert_eq!(site_g.window, 0x30);
        assert_eq!(site_g.len, 5);

        // Offset 0x60: FourUnrolled (`[rbx+0x60], [rbx+0x40], [rbx+0x20], [rbx]`)
        let four = [
            0xc5, 0xfc, 0x11, 0x5b, 0x60, //
            0xc5, 0xfc, 0x11, 0x53, 0x40, //
            0xc5, 0xfc, 0x11, 0x4b, 0x20, //
            0xc5, 0xfc, 0x11, 0x03, //
        ];
        image[0x60..0x60 + four.len()].copy_from_slice(&four);
        let from_start = analyze_store_at(&image, 0x60).unwrap();
        assert_eq!(from_start.kind, StoreKind::FourUnrolled { base_reg: 3 });
        assert_eq!(from_start.window, 0x60);
        assert_eq!(from_start.len, four.len());
        // Faulting on any inner store (e.g. +0x20 at 0x6a or [rbx] at 0x6f) normalizes to start.
        assert_eq!(analyze_store_at(&image, 0x6a), Some(from_start.clone()));
        assert_eq!(analyze_store_at(&image, 0x6f), Some(from_start));
    }

    #[test]
    fn stub_preserves_flags_with_pushfq_and_popfq_at_branch_target() {
        let single_code = stub(&[0xc5, 0xfc, 0x11, 0x04, 0x31], StoreKind::SingleSib, 0x1000, 0x2000, 0x3000)
            .expect("single stub");
        let jae_pos = single_code.windows(2).position(|w| w == [0x73, 0x18]).unwrap();
        assert_eq!(single_code[jae_pos + 2 + 0x18], 0x9d); // jae lands on popfq
        assert!(single_code.contains(&0x9c)); // pushfq emitted

        let generic_code = stub(
            &[0xc5, 0xfc, 0x11, 0x4b, 0x20],
            StoreKind::GenericVec32,
            0x1000,
            0x2000,
            0x3000,
        )
        .expect("generic stub");
        let g_jae_pos = generic_code.windows(2).position(|w| w == [0x73, 0x18]).unwrap();
        assert_eq!(generic_code[g_jae_pos + 2 + 0x18], 0x9d);

        let four_bytes = [
            0xc5, 0xfc, 0x11, 0x5b, 0x60, 0xc5, 0xfc, 0x11, 0x53, 0x40, 0xc5, 0xfc, 0x11, 0x4b,
            0x20, 0xc5, 0xfc, 0x11, 0x03,
        ];
        let four_code = stub(
            &four_bytes,
            StoreKind::FourUnrolled { base_reg: 3 },
            0x1000,
            0x2000,
            0x3000,
        )
        .expect("four unrolled stub");
        let jb_pos = four_code.windows(2).position(|w| w == [0x72, 44]).unwrap();
        assert_eq!(four_code[jb_pos + 2 + 44], 0x9d);
        let ja_pos = four_code.windows(2).position(|w| w == [0x77, 39]).unwrap();
        assert_eq!(four_code[ja_pos + 2 + 39], 0x9d);
    }

    #[test]
    fn cache_path_and_sites_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let hash = "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef";
        let path = cache_path_with(hash, |k| match k {
            "XDG_CACHE_HOME" => Some(dir.path().as_os_str().to_os_string()),
            _ => None,
        })
        .unwrap();
        assert!(path.ends_with(Path::new("boxon/descriptor-sites/0123456789abcdef.sites"))
            || path.ends_with(Path::new(r"boxon\descriptor-sites\0123456789abcdef.sites")));
        assert!(cache_path_with("not-hex", |_| None).is_none());

        let sites = vec![
            Site {
                window: 0x100,
                store: 0,
                len: 5,
                kind: StoreKind::SingleSib,
                bytes: vec![0xc5, 0xfc, 0x11, 0x04, 0x31],
            },
            Site {
                window: 0x200,
                store: 0,
                len: 5,
                kind: StoreKind::GenericVec32,
                bytes: vec![0xc5, 0xfc, 0x11, 0x4b, 0x20],
            },
            Site {
                window: 0x200,
                store: 0,
                len: 5,
                kind: StoreKind::GenericVec32,
                bytes: vec![0xc5, 0xfc, 0x11, 0x4b, 0x20],
            },
            Site {
                window: 0x300,
                store: 0,
                len: 19,
                kind: StoreKind::FourUnrolled { base_reg: 3 },
                bytes: vec![
                    0xc5, 0xfc, 0x11, 0x5b, 0x60, 0xc5, 0xfc, 0x11, 0x53, 0x40, 0xc5, 0xfc, 0x11,
                    0x4b, 0x20, 0xc5, 0xfc, 0x11, 0x03,
                ],
            },
        ];
        save_cached_sites(&path, &sites).unwrap();
        let loaded = load_cached_sites(&path);
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded[0], sites[0]);
        assert_eq!(loaded[1], sites[1]);
        assert_eq!(loaded[2], sites[3]);
    }

    #[cfg(windows)]
    #[test]
    fn a_hooked_site_stores_and_marks_its_slot() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        let mut code: Vec<u8> = Vec::new();
        let site = Site {
            window: 0,
            store: 11,
            len: 6,
            kind: StoreKind::SingleSib,
            bytes: vec![
                0x41, 0x81, 0xe0, 0xe0, 0x7f, 0x00, 0x00, // and r8d, 7FE0h
                0xc5, 0xfc, 0x10, 0x06, // vmovups ymm0, [rsi]
                0xc4, 0x81, 0x7c, 0x11, 0x04, 0x01, // vmovups [r9+r8], ymm0
                0x39, 0xc0, // cmp eax, eax
            ],
        };
        code.push(0x56); // push rsi
        code.extend([0x4c, 0x89, 0xc6]); // mov rsi, r8 (record)
        code.extend([0x49, 0x89, 0xc8]); // mov r8, rcx (offset)
        code.extend([0x49, 0x89, 0xd1]); // mov r9, rdx (table)
        let at = code.len();
        code.extend(&site.bytes);
        code.extend([0x4b, 0x8d, 0x04, 0x01]); // lea rax, [r9+r8]
        code.push(0x5e); // pop rsi
        code.extend([0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper ; ret

        type F = unsafe extern "system" fn(u64, *mut u8, *const u8) -> u64;
        // SAFETY: allocates private RWX memory for synthetic code and heap, frees nothing on leak test.
        unsafe {
            let place = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            assert_ne!(place, 0);
            let (plain, hooked) = (place + 0x100 - at, place + 0x1100 - at);
            std::ptr::copy_nonoverlapping(code.as_ptr(), plain as *mut u8, code.len());
            std::ptr::copy_nonoverlapping(code.as_ptr(), hooked as *mut u8, code.len());

            let heap = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            let (mut slots, mut chunks) = (vec![0u8; 0x8000 / 32], vec![0u8; 0x8000 / 32 / 128]);
            let marks = Box::new(Marks {
                start: heap as u64 + 0x2000,
                len: 0x8000,
                slots: slots.as_mut_ptr(),
                chunks: chunks.as_mut_ptr(),
            });
            let mine = [Site {
                window: 0x1100,
                ..site.clone()
            }];
            assert_eq!(
                apply(place, 0x10000, &raw const *marks as usize, &mine),
                [Hooked::Done]
            );
            let stub_range = last_stub_range().expect("apply patched a site");
            assert_ne!(stub_range.0, 0);
            assert_eq!(stub_range.1, crate::console_insn::STUBS_LEN);
            assert_eq!(*((place + 0x1100 + site.store) as *const u8), 0xe9);

            let (plain_fn, hooked_fn): (F, F) = (
                std::mem::transmute::<usize, F>(plain),
                std::mem::transmute::<usize, F>(hooked),
            );
            let record: [u8; 32] = std::array::from_fn(|k| k as u8 ^ 0x5a);
            let table = heap.add(0x2000 + 0x40 * 32);
            let first = plain_fn(0x60 | 0x8000_0000, table.add(0x4000), record.as_ptr());
            let second = hooked_fn(0x60 | 0x8000_0000, table, record.as_ptr());
            assert_eq!(first.wrapping_sub(0x4000), second);
            assert_eq!(std::slice::from_raw_parts(table.add(0x60), 32), &record);
            assert_eq!(std::slice::from_raw_parts(table.add(0x4060), 32), &record);
            let slot = 0x40 + 3;
            assert_eq!(slots[slot], 1);
            assert_eq!(slots.iter().filter(|&&b| b != 0).count(), 1);
            assert_eq!(chunks[slot / 128], 1);

            slots.fill(0);
            chunks.fill(0);
            let below = heap.add(0x1000);
            hooked_fn(0x20, below, record.as_ptr());
            assert_eq!(std::slice::from_raw_parts(below.add(0x20), 32), &record);
            assert!(slots.iter().chain(&chunks).all(|&b| b == 0));
            drop(marks);
        }
    }

    #[cfg(windows)]
    #[test]
    fn other_bytes_are_left_alone() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        let site = synthetic_single_sib_site();
        // SAFETY: allocates private RWX memory for synthetic test.
        unsafe {
            let place = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            let mut bytes = site.bytes.clone();
            bytes[3] = 0x7e;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), place.add(0x100), bytes.len());
            let mine = [Site {
                window: 0x100,
                ..site.clone()
            }];
            assert_eq!(apply(place as usize, 0x10000, 0, &mine), [Hooked::Differs]);
            assert!(last_stub_range().is_none());
            assert_eq!(
                std::slice::from_raw_parts(place.add(0x100), bytes.len()),
                &bytes[..]
            );
            let outside = [Site {
                window: 0xfff8,
                ..site
            }];
            assert!(matches!(
                apply(place as usize, 0x10000, 0, &outside)[..],
                [Hooked::Failed(_)]
            ));
        }
    }

    #[cfg(windows)]
    #[test]
    fn four_record_site_stores_and_marks_four_slots() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        let site = synthetic_four_unrolled_site();
        // fn(table: rcx, src128: rdx)
        let mut code: Vec<u8> = vec![0x53, 0x41, 0x54]; // push rbx ; push r12
        code.extend([0x48, 0x89, 0xcb]); // mov rbx, rcx
        code.extend([0x49, 0x89, 0xd4]); // mov r12, rdx
        code.extend([0xc4, 0xc1, 0x7c, 0x10, 0x04, 0x24]); // vmovups ymm0, [r12]
        code.extend([0xc4, 0xc1, 0x7c, 0x10, 0x4c, 0x24, 0x20]); // vmovups ymm1, [r12+0x20]
        code.extend([0xc4, 0xc1, 0x7c, 0x10, 0x54, 0x24, 0x40]); // vmovups ymm2, [r12+0x40]
        let at = code.len();
        code.extend(&site.bytes);
        code.extend([0x41, 0x5c, 0x5b]); // pop r12 ; pop rbx
        code.extend([0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper ; ret
        type F = unsafe extern "system" fn(*mut u8, *const u8);
        // SAFETY: allocates private RWX memory for synthetic test.
        unsafe {
            let place = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            assert_ne!(place, 0);
            let hooked = place + 0x1100 - at;
            std::ptr::copy_nonoverlapping(code.as_ptr(), hooked as *mut u8, code.len());
            let heap = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            let n_slots = 512usize;
            let (mut slots, mut chunks) = (vec![0u8; n_slots], vec![0u8; n_slots / 128]);
            let marks = Box::new(Marks {
                start: heap as u64 + 0x1000,
                len: (n_slots * 32) as u64,
                slots: slots.as_mut_ptr(),
                chunks: chunks.as_mut_ptr(),
            });
            let mine = [Site {
                window: 0x1100,
                ..site
            }];
            assert_eq!(
                apply(place, 0x10000, &raw const *marks as usize, &mine),
                [Hooked::Done]
            );
            let hooked_fn: F = std::mem::transmute(hooked);
            let src: [u8; 128] = std::array::from_fn(|k| (k as u8).wrapping_mul(3).wrapping_add(1));
            let table = heap.add(0x1000 + 126 * 32);
            hooked_fn(table, src.as_ptr());
            assert_eq!(std::slice::from_raw_parts(table, 128), &src);
            assert_eq!(&slots[126..130], &[1, 1, 1, 1]);
            assert_eq!(slots.iter().filter(|&&b| b != 0).count(), 4);
            assert_eq!(&chunks[0..2], &[1, 1]);

            slots.fill(0);
            chunks.fill(0);
            hooked_fn(heap.add(0x800), src.as_ptr());
            assert_eq!(std::slice::from_raw_parts(heap.add(0x800), 128), &src);
            assert!(slots.iter().chain(&chunks).all(|&b| b == 0));
            drop(marks);
        }
    }

    #[test]
    fn base_disp_of_vec32_rejects_r12_scaled_index_when_vex_x_is_set() {
        // C4 A1 7C 11 44 24 20 = vmovups [r12 + r12 + 0x20], ymm0 (R=1, X=0 bit -> X=1, B=0 bit -> B=1).
        let bytes = [0xc4, 0xa1, 0x7c, 0x11, 0x44, 0x24, 0x20];
        assert!(base_disp_of_vec32(&bytes).is_none());
        // C4 C1 7C 11 44 24 20 = vmovups [r12 + 0x20], ymm0 (R=0->1, X=1->0, B=0->1).
        let valid = [0xc4, 0xc1, 0x7c, 0x11, 0x44, 0x24, 0x20];
        assert_eq!(base_disp_of_vec32(&valid), Some((7, 12, 0x20)));
    }

    #[test]
    fn generic_vec16_decodes_vex_and_sse_saves_and_builds_stub() {
        let mut image = vec![0x90u8; 128];
        // vmovups [rdx+0x10], xmm0 (5 bytes)
        let vex16 = [0xc5, 0xf8, 0x11, 0x42, 0x10];
        // movups [r8+0x10], xmm0 (5 bytes)
        let sse_r8 = [0x41, 0x0f, 0x11, 0x40, 0x10];
        // movdqu [rcx+rax], xmm1 (5 bytes)
        let sse_dqu = [0xf3, 0x0f, 0x7f, 0x0c, 0x01];

        image[0x10..0x15].copy_from_slice(&vex16);
        image[0x30..0x35].copy_from_slice(&sse_r8);
        image[0x50..0x55].copy_from_slice(&sse_dqu);

        let s1 = analyze_store_at(&image, 0x10).expect("vex16");
        let s2 = analyze_store_at(&image, 0x30).expect("sse r8");
        let s3 = analyze_store_at(&image, 0x50).expect("sse movdqu");
        assert_eq!(s1.kind, StoreKind::GenericVec16);
        assert_eq!(s2.kind, StoreKind::GenericVec16);
        assert_eq!(s3.kind, StoreKind::GenericVec16);
        assert_eq!(lea_of_vec16(&vex16).unwrap().1, vec![0x48, 0x8d, 0x42, 0x10]);
        assert_eq!(lea_of_vec16(&sse_r8).unwrap().1, vec![0x49, 0x8d, 0x40, 0x10]);
        assert_eq!(lea_of_vec16(&sse_dqu).unwrap().1, vec![0x48, 0x8d, 0x04, 0x01]);

        let code = stub(&sse_dqu, StoreKind::GenericVec16, 0x1000, 0x2000, 0x3000).expect("stub");
        let jae_pos = code.windows(2).position(|w| w == [0x73, 0x18]).unwrap();
        assert_eq!(code[jae_pos + 2 + 0x18], 0x9d);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vec16.sites");
        save_cached_sites(&path, &[s1.clone(), s2.clone(), s3.clone()]).unwrap();
        assert_eq!(load_cached_sites(&path), vec![s1, s2, s3]);
    }
}
