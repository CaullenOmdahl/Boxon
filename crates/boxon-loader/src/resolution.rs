//! Generic output-size, render-scale, and upscaler patching engine
//! (`BOXON_OUTPUT`, `BOXON_RENDER_SCALE`, `BOXON_FFX_SCALE`, `BOXON_UPSCALER`).
//!
//! Zero target binary RVAs, `.text` slices, or titles are hardcoded here;
//! callers pass optional [`ResolutionSpec`] descriptors loaded from an external
//! `TitleProfile`.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use crate::frame_rate::Patched;

/// Live render scale (`f32` bits) read by patched upscaler sites.
static LIVE_RENDER_SCALE: AtomicU32 = AtomicU32::new((2.0_f32 / 3.0).to_bits());
/// Live FidelityFX render scale (`f32` bits), clamped >= configured minimum.
static LIVE_FFX_SCALE: AtomicU32 = AtomicU32::new((2.0_f32 / 3.0).to_bits());
/// Configured field offset on the upscaler object written by [`set_live_render_scale`].
#[cfg_attr(not(windows), allow(dead_code))]
static OWN_SCALE_FIELD_OFFSET: AtomicU32 = AtomicU32::new(0x90);
/// Configured minimum FFX scale (`f32` bits) applied in [`set_live_render_scale`].
static FFX_MIN_SCALE_BITS: AtomicU32 = AtomicU32::new(0.67_f32.to_bits());
/// Configured maximum safe `own_scale` (`f32` bits) applied in [`set_live_render_scale`].
/// Defaults to `1.0`; capped to [`discovered_pool_safe_max_scale`] when `own_scale` was
/// structurally discovered without a `pool_check` expansion patch.
static MAX_RENDER_SCALE_BITS: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
/// Captured `rcx` pointer of the target binary's upscaler object.
#[cfg_attr(not(windows), allow(dead_code))]
static OWN_UPSCALER_PTR: AtomicUsize = AtomicUsize::new(0);

/// Default display resolutions when no profile supplies a mode table.
pub const DEFAULT_MODES: [(u32, u32); 4] = [
    (1280, 720),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
];

/// `BOXON_OUTPUT=<w>x<h>`: one of `valid_modes` (or [`DEFAULT_MODES`]). Falls
/// back to `overlay.conf` `output_resolution` if unset. `None` if neither is
/// set or valid.
pub fn asked_output(valid_modes: Option<&[(u32, u32)]>) -> Option<(u32, u32)> {
    let modes = valid_modes.filter(|m| !m.is_empty()).unwrap_or(&DEFAULT_MODES);
    if let Ok(spec) = boxon_core::env::var_result("BOXON_OUTPUT") {
        let size = parse_output(&spec, modes);
        if size.is_none() {
            let list: Vec<String> = modes.iter().map(|(w, h)| format!("{w}x{h}")).collect();
            eprintln!(
                "Boxon: BOXON_OUTPUT={spec}: expected one of {}",
                list.join(", ")
            );
        }
        return size;
    }
    boxon_core::live_config::load_overlay_defaults()
        .output_resolution
        .filter(|size| modes.contains(size))
}

pub fn parse_output(spec: &str, modes: &[(u32, u32)]) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let size = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    modes.contains(&size).then_some(size)
}

/// Parses an arbitrary `WxH` display mode inside Boxon's supported output range (`640×360`–`7680×4320`),
/// matching `boxon-gpu-vk`'s DXGI `display_size()` parser.
fn parse_display_mode_any(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let (w, h) = (w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?);
    ((640..=7680).contains(&w) && (360..=4320).contains(&h)).then_some((w, h))
}

/// Resolves the active display output size (`BOXON_DISPLAY_MODE`, `BOXON_OUTPUT`,
/// `overlay.conf` `output_resolution`, else `3840×2160`), matching DXGI `display_size()`.
pub fn active_output_size(valid_modes: Option<&[(u32, u32)]>) -> (u32, u32) {
    boxon_core::env::var("BOXON_DISPLAY_MODE")
        .as_deref()
        .and_then(parse_display_mode_any)
        .or_else(|| asked_output(valid_modes))
        .unwrap_or((3840, 2160))
}

/// Effective internal render-target pool output size used to compute
/// [`discovered_pool_safe_max_scale`] when `pool_check` is not patched (#363).
///
/// INVARIANT (#363): When `has_output_patch` is `false` (e.g. structural runtime discovery
/// without an external `TitleProfile`), `BOXON_OUTPUT` / `BOXON_DISPLAY_MODE` only resizes
/// the host swapchain — the title's own internal render-target pool still runs at
/// `console_native` (`3840×2160` on Series X, `1920×1080` on Series S). Computing the
/// pool-safe scale ceiling from `active` alone (`1920×1080`) would allow `own_scale = 1.0`
/// on Series X and overflow the `2560×1440` render-target heap at `Game Init` (`0x80000003`).
pub fn effective_pool_output_size(
    active: (u32, u32),
    console_native: (u32, u32),
    has_output_patch: bool,
) -> (u32, u32) {
    if has_output_patch {
        active
    } else {
        (active.0.max(console_native.0), active.1.max(console_native.1))
    }
}

/// Maximum safe internal render-scale factor (`[2/3, 1.0]`) for an `own_scale` site without a
/// `pool_check` override (`spec.pool_check.is_none()`), keeping internal render targets within the
/// console `2560×1440` (`3840 × 2/3`) render-target pool ceiling so `3840×2160 @ 1.00` does not
/// overflow the title's fixed render-target heap at `Game Init`.
pub fn discovered_pool_safe_max_scale(output: (u32, u32)) -> f32 {
    // INVARIANT: Console titles without a `pool_check` expansion size their fixed render-target
    // pool for at most `2560×1440` (`3840 × 2/3`); forcing `[rcx + 0x90] > 2/3` at `3840×2160`
    // overflows the render-target allocator via `vmaxss xmm0, xmm0, [rsi + 0x90]`.
    let (w, h) = (output.0.max(1) as f32, output.1.max(1) as f32);
    (2560.0 / w).min(1440.0 / h).clamp(2.0_f32 / 3.0, 1.0)
}

/// `BOXON_RENDER_SCALE=<s>`, 0.5 to 1.0: target upscaler's render scale.
/// Falls back to `overlay.conf` `render_scale` if unset.
pub fn asked_render_scale() -> Option<f32> {
    if let Ok(spec) = boxon_core::env::var_result("BOXON_RENDER_SCALE") {
        let scale = parse_render_scale(&spec);
        if scale.is_none() {
            eprintln!("Boxon: BOXON_RENDER_SCALE={spec}: expected 0.5 to 1.0");
        }
        return scale;
    }
    boxon_core::live_config::load_overlay_defaults().render_scale
}

pub fn parse_render_scale(spec: &str) -> Option<f32> {
    spec.trim()
        .parse::<f32>()
        .ok()
        .filter(|s| (0.5..=1.0).contains(s))
}

/// `BOXON_FFX_SCALE=<s>`, 0.5 to 1.0: FidelityFX render scale override.
pub fn asked_ffx_scale() -> Option<f32> {
    let spec = boxon_core::env::var_result("BOXON_FFX_SCALE").ok()?;
    let scale = parse_render_scale(&spec);
    if scale.is_none() {
        eprintln!("Boxon: BOXON_FFX_SCALE={spec}: expected 0.5 to 1.0");
    }
    scale
}

/// `BOXON_UPSCALER=<kind>`: integer upscaler selector; if `valid_kinds` is
/// non-empty, validates against it.
pub fn asked_upscaler(valid_kinds: Option<&[u32]>) -> Option<u32> {
    let spec = boxon_core::env::var_result("BOXON_UPSCALER").ok()?;
    let parsed = spec.trim().parse::<u32>().ok();
    let kind = parsed.filter(|k| match valid_kinds {
        Some(allowed) if !allowed.is_empty() => allowed.contains(k),
        _ => true,
    });
    if kind.is_none() {
        match valid_kinds {
            Some(allowed) if !allowed.is_empty() => {
                let names: Vec<String> = allowed.iter().map(u32::to_string).collect();
                eprintln!(
                    "Boxon: BOXON_UPSCALER={spec}: expected one of {}",
                    names.join(", ")
                );
            }
            _ => eprintln!("Boxon: BOXON_UPSCALER={spec}: expected non-negative integer"),
        }
    }
    kind
}

/// A place in a target binary to verify and patch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Site {
    pub at: usize,
    pub what: String,
    pub bytes: Vec<u8>,
}

/// Descriptor for the settings output-size hook site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputSpec {
    pub site: Site,
    pub set_screen_size_rva: usize,
    pub screen_height_rva: usize,
    pub height_changed_rva: usize,
    pub settings_width_offset: u32,
    pub settings_height_offset: u32,
}

/// Descriptor for the back-buffer pool check site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolCheckSpec {
    pub site: Site,
    pub jump_byte_offset: usize,
    pub jump_opcode: u8,
    pub patch_len: usize,
}

/// Descriptor for the target upscaler's constant/field scale site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnScaleSpec {
    pub site: Site,
    pub prefix_len: usize,
    pub scale_field_offset: u32,
    pub max_field_offset: u32,
}

/// Descriptor for the FidelityFX render-scale site.
#[derive(Debug, Clone, PartialEq)]
pub struct FfxScaleSpec {
    pub site: Site,
    pub load_offsets: [usize; 2],
    pub slot_offset: usize,
    pub live_window: [usize; 2],
    pub min_scale: f32,
}

/// Complete resolution/upscaler patch configuration supplied by a caller.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolutionSpec {
    pub modes: Vec<(u32, u32)>,
    pub valid_upscaler_kinds: Vec<u32>,
    pub output: Option<OutputSpec>,
    pub pool_check: Option<PoolCheckSpec>,
    pub own_scale: Option<OwnScaleSpec>,
    pub ffx_scale: Option<FfxScaleSpec>,
    pub picker: Option<Site>,
    pub ffx_min_scale: f32,
    pub upscaler_scale_field_offset: u32,
}

/// `rel32` from the end of an instruction at image offset `next` to `to`.
fn rel(to: usize, next: usize) -> Option<[u8; 4]> {
    i32::try_from(to as i128 - next as i128)
        .ok()
        .map(i32::to_le_bytes)
}

/// Replacement code for [`OutputSpec`] forcing `width` x `height` into the
/// live settings fields and calling the target's screen-size setter.
pub fn output_code(spec: &OutputSpec, width: u32, height: u32) -> Option<Vec<u8>> {
    let at = spec.site.at;
    let end = spec.site.bytes.len();
    let mut c = Vec::with_capacity(end);
    c.push(0xb8); // mov eax, width
    c.extend(width.to_le_bytes());
    c.extend([0x89, 0x86]); // mov [rsi + disp32], eax
    c.extend(spec.settings_width_offset.to_le_bytes());
    c.push(0xbf); // mov edi, height
    c.extend(height.to_le_bytes());
    c.extend([0x89, 0xbe]); // mov [rsi + disp32], edi
    c.extend(spec.settings_height_offset.to_le_bytes());
    c.extend([0x8b, 0x2d]); // mov ebp, [screen height]
    c.extend(rel(
        spec.screen_height_rva,
        at.checked_add(c.len())?.checked_add(4)?,
    )?);
    c.extend([0x89, 0xc1, 0x89, 0xfa]); // mov ecx, eax ; mov edx, edi
    c.push(0xe8); // call set_screen_size
    c.extend(rel(
        spec.set_screen_size_rva,
        at.checked_add(c.len())?.checked_add(4)?,
    )?);
    let je_disp = end
        .checked_sub(c.len().checked_add(4)?)
        .and_then(|d| i8::try_from(d).ok())
        .filter(|&d| d >= 0)
        .map(|d| d as u8)?;
    c.extend([0x39, 0xfd, 0x74, je_disp]); // cmp ebp, edi ; je end
    c.extend([0xb1, 0x01, 0xe8]); // mov cl, 1 ; call height_changed
    c.extend(rel(
        spec.height_changed_rva,
        at.checked_add(c.len())?.checked_add(4)?,
    )?);
    let jmp_disp = end
        .checked_sub(c.len().checked_add(2)?)
        .and_then(|d| i8::try_from(d).ok())
        .filter(|&d| d >= 0)
        .map(|d| d as u8)?;
    c.extend([0xeb, jmp_disp]); // jmp end
    if c.len() > end {
        return None;
    }
    c.resize(end, 0xcc);
    Some(c)
}

/// Replacement code for [`PoolCheckSpec`].
pub fn pool_check_code(spec: &PoolCheckSpec) -> Option<Vec<u8>> {
    if spec.patch_len == 0
        || spec.patch_len > spec.site.bytes.len()
        || spec.jump_byte_offset >= spec.patch_len
    {
        return None;
    }
    let mut c = spec.site.bytes[..spec.patch_len].to_vec();
    c[spec.jump_byte_offset] = spec.jump_opcode;
    Some(c)
}

/// Static replacement code for [`OwnScaleSpec`] setting immediate `scale`.
pub fn own_scale_code(spec: &OwnScaleSpec, scale: f32) -> Option<Vec<u8>> {
    if spec
        .prefix_len
        .checked_add(4)
        .is_none_or(|end| end > spec.site.bytes.len())
    {
        return None;
    }
    let mut c = spec.site.bytes[..spec.prefix_len].to_vec();
    c.extend(scale.to_le_bytes());
    Some(c)
}

/// Replacement code for [`FfxScaleSpec`] pointing both `vmovss` loads at `scale`
/// written into padding at `spec.slot_offset`.
pub fn ffx_scale_code(spec: &FfxScaleSpec, scale: f32) -> Option<Vec<u8>> {
    if spec
        .slot_offset
        .checked_add(4)
        .is_none_or(|end| end > spec.site.bytes.len())
        || spec
            .load_offsets
            .iter()
            .any(|&l| l.checked_add(8).is_none_or(|end| end > spec.site.bytes.len()))
    {
        return None;
    }
    let mut c = spec.site.bytes.clone();
    c[spec.slot_offset..spec.slot_offset + 4].copy_from_slice(&scale.to_le_bytes());
    for l in spec.load_offsets {
        let disp = i32::try_from(spec.slot_offset as i128 - (l as i128 + 8)).ok()?;
        c[l + 4..l + 8].copy_from_slice(&disp.to_le_bytes());
    }
    Some(c)
}

/// Live `OWN_SCALE` site code (`jmp stub ; nops`) and executable stub reading
/// `LIVE_RENDER_SCALE` from `scale_addr`, recording `rcx` into `ptr_addr`, and
/// initializing `[rcx + max_field_offset]` to `1.0f`.
pub fn own_scale_live_code(
    at: usize,
    stub_addr: usize,
    scale_addr: usize,
    ptr_addr: usize,
    site_len: usize,
    scale_field_offset: u32,
    max_field_offset: u32,
) -> Option<(Vec<u8>, Vec<u8>)> {
    if site_len < 5 {
        return None;
    }
    let jmp_to_stub = i32::try_from(stub_addr as i128 - (at as i128 + 5)).ok()?;
    let mut site_code = vec![0xe9];
    site_code.extend(jmp_to_stub.to_le_bytes());
    site_code.resize(site_len, 0x90);

    let mut stub = Vec::with_capacity(48);
    stub.push(0x50); // push rax
    stub.extend([0x48, 0xb8]); // mov rax, ptr_addr
    stub.extend((ptr_addr as u64).to_le_bytes());
    stub.extend([0x48, 0x89, 0x08]); // mov [rax], rcx
    stub.extend([0x48, 0xb8]); // mov rax, scale_addr
    stub.extend((scale_addr as u64).to_le_bytes());
    stub.extend([0x8b, 0x00]); // mov eax, [rax]
    stub.extend([0x89, 0x81]); // mov [rcx + scale_field_offset], eax
    stub.extend(scale_field_offset.to_le_bytes());
    stub.extend([0xc7, 0x81]); // mov dword [rcx + max_field_offset], 1.0f
    stub.extend(max_field_offset.to_le_bytes());
    stub.extend(1.0_f32.to_le_bytes());
    stub.push(0x58); // pop rax
    let back_from = stub_addr.checked_add(stub.len())?;
    let site_end = at.checked_add(site_len)?;
    let jmp_back = i32::try_from(site_end as i128 - (back_from as i128 + 5)).ok()?;
    stub.push(0xe9);
    stub.extend(jmp_back.to_le_bytes());
    Some((site_code, stub))
}

/// Live `FFX_SCALE` code reading `LIVE_FFX_SCALE` at `scale_addr` inside `spec.live_window`.
pub fn ffx_scale_live_code_at(spec: &FfxScaleSpec, scale_addr: usize) -> Option<Vec<u8>> {
    let [win_start, win_end] = spec.live_window;
    let win_len = win_end.checked_sub(win_start)?;
    if win_len < 14 || win_end > spec.site.bytes.len() {
        return None;
    }
    let mut patch = Vec::with_capacity(win_len);
    patch.extend([0x48, 0xb8]); // mov rax, scale_addr
    patch.extend((scale_addr as u64).to_le_bytes());
    patch.extend([0xc5, 0xfa, 0x10, 0x00]); // vmovss xmm0, [rax]
    if win_len == 15 {
        patch.push(0x90);
    } else if win_len >= 16 {
        let jmp_disp = win_len
            .checked_sub(16)
            .and_then(|d| i8::try_from(d).ok())
            .filter(|&d| d >= 0)
            .map(|d| d as u8)?;
        patch.extend([0xeb, jmp_disp]); // jmp to win_end
        patch.resize(win_len, 0xcc);
    }
    let mut c = spec.site.bytes.clone();
    c[win_start..win_end].copy_from_slice(&patch);
    Some(c)
}

/// Clamps a requested `scale` into `(own_scale, ffx_scale)` honoring `max_own` and `min_ffx`.
fn clamp_live_scales(scale: f32, raw_max: f32, raw_min: f32) -> (f32, f32) {
    let max_own = if raw_max.is_finite() {
        raw_max.clamp(2.0_f32 / 3.0, 1.0)
    } else {
        1.0
    };
    let clamped = scale.clamp(0.5, max_own);
    let min_ffx = if raw_min.is_finite() {
        raw_min.clamp(0.5, 1.0)
    } else {
        0.67
    };
    (clamped, clamped.max(min_ffx).min(max_own))
}

/// Updates the live render scale mid-scene (`0.5..=1.0`, clamped for FFX to
/// the configured minimum so phase-count divisors stay non-zero, and capped by
/// [`MAX_RENDER_SCALE_BITS`] when no `pool_check` expansion is installed).
pub fn set_live_render_scale(scale: f32) {
    if !scale.is_finite() {
        return;
    }
    let raw_max = f32::from_bits(MAX_RENDER_SCALE_BITS.load(Ordering::Relaxed));
    let raw_min = f32::from_bits(FFX_MIN_SCALE_BITS.load(Ordering::Relaxed));
    let (clamped, ffx) = clamp_live_scales(scale, raw_max, raw_min);
    LIVE_RENDER_SCALE.store(clamped.to_bits(), Ordering::Relaxed);
    LIVE_FFX_SCALE.store(ffx.to_bits(), Ordering::Relaxed);
    #[cfg(windows)]
    {
        let ptr = OWN_UPSCALER_PTR.load(Ordering::Acquire);
        if ptr != 0 {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
                VirtualQuery,
            };
            let field_off = OWN_SCALE_FIELD_OFFSET.load(Ordering::Acquire) as usize;
            let target = (ptr + field_off) as *mut u32;
            // SAFETY: zeroed MEMORY_BASIC_INFORMATION is valid before VirtualQuery.
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: verifying the captured upscaler object is committed writable memory.
            let ok = unsafe {
                VirtualQuery(target.cast(), &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) != 0
            };
            if ok
                && mbi.State == MEM_COMMIT
                && matches!(mbi.Protect & 0xff, PAGE_READWRITE | PAGE_EXECUTE_READWRITE)
            {
                // SAFETY: `target` is inside a committed writable page.
                unsafe { target.write_volatile(clamped.to_bits()) };
            }
        }
    }
}

pub fn live_render_scale() -> f32 {
    f32::from_bits(LIVE_RENDER_SCALE.load(Ordering::Relaxed))
}

pub fn live_ffx_scale() -> f32 {
    f32::from_bits(LIVE_FFX_SCALE.load(Ordering::Relaxed))
}

/// `mov eax, kind ; ret`.
pub fn picker_code(kind: u32) -> Vec<u8> {
    let mut c = vec![0xb8];
    c.extend(kind.to_le_bytes());
    c.push(0xc3);
    c
}

/// Compares `site`'s bytes in the image of `size` bytes at `base`.
///
/// # Safety
/// The image is mapped.
pub unsafe fn matches(base: usize, size: usize, site: &Site) -> Patched {
    if site
        .at
        .checked_add(site.bytes.len())
        .is_none_or(|end| end > size)
    {
        return Patched::Failed("outside the image");
    }
    // SAFETY: inside the mapped image (checked above).
    let there =
        unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) };
    if there == site.bytes {
        Patched::Done
    } else {
        Patched::Differs
    }
}

/// Writes `code` over `site` if its bytes are the expected ones.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn write(base: usize, size: usize, site: &Site, code: &[u8]) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if code.len() > site.bytes.len() {
        return Patched::Failed("replacement longer than the bytes compared");
    }
    // SAFETY: the caller's promise.
    let found = unsafe { matches(base, size, site) };
    if found != Patched::Done {
        return found;
    }
    let at = base + site.at;
    let mut old = 0;
    // SAFETY: inside the image (checked); made writable for this and put
    // back; nothing runs it yet.
    unsafe {
        if VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Patched::Failed("Windows would not make it writable");
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        VirtualProtect(at as *const _, code.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
    }
    Patched::Done
}

/// Applies resolution, render-scale, and upscaler overrides from environment /
/// overlay defaults using `spec` (falling back to clean-room structural runtime
/// discovery when `spec` is `None`).
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(
    base: usize,
    size: usize,
    spec: Option<&ResolutionSpec>,
    frame_rate: Option<(&[crate::frame_rate::Site], Option<usize>, u32)>,
    console_native_output: (u32, u32),
) {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let discovered_spec = if spec.is_none() && base != 0 && size > 0 {
        // SAFETY: caller guarantees `base..base+size` stays mapped and idle.
        let image = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
        let found = crate::resolution_discover::discover_resolution_spec(image);
        if let Some(ref s) = found
            && let Some(ref own) = s.own_scale
        {
            tracing::info!(
                site = format_args!("{:#x}", own.site.at),
                scale_field_offset = format_args!("{:#x}", own.scale_field_offset),
                "resolution: discovered runtime own_scale site"
            );
        }
        found
    } else {
        None
    };
    let spec = spec.or(discovered_spec.as_ref());

    let min_ffx = spec.map_or(0.67, |s| {
        if s.ffx_min_scale.is_finite() {
            s.ffx_min_scale.clamp(0.5, 1.0)
        } else {
            0.67
        }
    });
    let scale_field_off = spec.map_or(0x90, |s| s.upscaler_scale_field_offset);
    let max_own = if spec.is_some_and(|s| s.own_scale.is_some() && s.pool_check.is_none()) {
        // INVARIANT (#363): Without an `output` patch, the title's internal output stays at
        // `console_native_output` even when `BOXON_OUTPUT` is 1080p; clamp against the larger.
        let active = active_output_size(spec.map(|s| s.modes.as_slice()));
        let has_output_patch = spec.is_some_and(|s| s.output.is_some());
        discovered_pool_safe_max_scale(effective_pool_output_size(
            active,
            console_native_output,
            has_output_patch,
        ))
    } else {
        1.0
    };
    FFX_MIN_SCALE_BITS.store(min_ffx.to_bits(), Ordering::Release);
    MAX_RENDER_SCALE_BITS.store(max_own.to_bits(), Ordering::Release);
    OWN_SCALE_FIELD_OFFSET.store(scale_field_off, Ordering::Release);

    let init_render = asked_render_scale();
    let init_ffx = asked_ffx_scale();
    let initial_own = init_render.unwrap_or(2.0_f32 / 3.0).clamp(0.5, max_own);
    let initial_ffx = init_ffx
        .unwrap_or_else(|| initial_own.max(min_ffx))
        .min(max_own);
    LIVE_RENDER_SCALE.store(initial_own.to_bits(), Ordering::Relaxed);
    LIVE_FFX_SCALE.store(initial_ffx.to_bits(), Ordering::Relaxed);
    boxon_core::live_config::register_scale_hook(set_live_render_scale);

    if let Some(spec) = spec {
        let mut asked: Vec<(&Site, Vec<u8>, String, bool)> = Vec::new();
        let mut pool_check_patched = false;

        if let Some((w, h)) = asked_output(Some(&spec.modes))
            && let Some(out_spec) = &spec.output
            && let Some(code) = output_code(out_spec, w, h)
        {
            asked.push((&out_spec.site, code, format!("{w}x{h}"), true));
            if (w, h) != (3840, 2160)
                && let Some(pool) = &spec.pool_check
                && let Some(pool_code) = pool_check_code(pool)
            {
                asked.push((&pool.site, pool_code, format!("{w}x{h}"), true));
                pool_check_patched = true;
            }
        }

        if let Some(own) = &spec.own_scale {
            if let Some(stub_addr) = crate::console_insn::near(base + own.site.at)
                && let Some((site_code, stub)) = own_scale_live_code(
                    base + own.site.at,
                    stub_addr,
                    &raw const LIVE_RENDER_SCALE as usize,
                    &raw const OWN_UPSCALER_PTR as usize,
                    own.site.bytes.len(),
                    own.scale_field_offset,
                    own.max_field_offset,
                )
            {
                // SAFETY: `stub_addr` is RWX memory allocated by `console_insn::near`.
                unsafe {
                    std::ptr::copy_nonoverlapping(stub.as_ptr(), stub_addr as *mut u8, stub.len());
                    FlushInstructionCache(GetCurrentProcess(), stub_addr as *const _, stub.len());
                }
                asked.push((
                    &own.site,
                    site_code,
                    format!("live({initial_own:.3})"),
                    init_render.is_some(),
                ));
            } else if let Some(s) = init_render
                && let Some(code) = own_scale_code(own, s)
            {
                asked.push((&own.site, code, format!("{s}"), true));
            }
        }

        if let Some(ffx) = &spec.ffx_scale
            && let Some(code) = ffx_scale_live_code_at(ffx, &raw const LIVE_FFX_SCALE as usize)
        {
            asked.push((
                &ffx.site,
                code,
                format!("live({initial_ffx:.3})"),
                init_ffx.is_some(),
            ));
        }

        let valid_kinds = (!spec.valid_upscaler_kinds.is_empty())
            .then_some(spec.valid_upscaler_kinds.as_slice());
        if let Some(kind) = asked_upscaler(valid_kinds) {
            boxon_core::live_config::set_upscaler_kind(kind);
            if let Some(picker) = &spec.picker {
                asked.push((picker, picker_code(kind), format!("returns {kind}"), true));
            }
            if !pool_check_patched
                && let Some(pool) = &spec.pool_check
                && let Some(pool_code) = pool_check_code(pool)
            {
                asked.push((&pool.site, pool_code, format!("upscaler {kind}"), true));
            }
        }

        for (site, code, value, noisy) in asked {
            // SAFETY: the caller's promise.
            let done = unsafe { write(base, size, site, &code) };
            let offset = format!("{:#x}", site.at);
            match done {
                Patched::Done => {
                    tracing::info!(site = %offset, what = %site.what, value, "resolution: patched")
                }
                Patched::Differs => tracing::warn!(
                    site = %offset,
                    what = %site.what,
                    "resolution: not patched, bytes at site do not match expected profile"
                ),
                Patched::Failed(why) => {
                    tracing::warn!(site = %offset, what = %site.what, why, "resolution: not patched")
                }
            }
            if noisy {
                println!(
                    "resolution: {} ({value}) at target+{offset}: {done:?}",
                    site.what
                );
            }
        }
    }

    if let Some((sites, frame_us_rva, default_fps)) = frame_rate {
        // SAFETY: the caller's promise.
        unsafe {
            crate::frame_rate::ensure_live_patched(base, size, sites, frame_us_rva, default_fps)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_output_spec() -> OutputSpec {
        // 61-byte synthetic output block ending at `at + 61`.
        OutputSpec {
            site: Site {
                at: 0x1000,
                what: "synthetic output".to_owned(),
                bytes: vec![0x90; 61],
            },
            set_screen_size_rva: 0x2000,
            screen_height_rva: 0x4000,
            height_changed_rva: 0x3000,
            settings_width_offset: 0x204,
            settings_height_offset: 0x208,
        }
    }

    fn synthetic_own_scale_spec() -> OwnScaleSpec {
        // mov dword [rcx+0x90], 2/3
        let mut bytes = vec![0xc7, 0x81, 0x90, 0x00, 0x00, 0x00];
        bytes.extend((2.0_f32 / 3.0).to_le_bytes());
        OwnScaleSpec {
            site: Site {
                at: 0x100,
                what: "synthetic own scale".to_owned(),
                bytes,
            },
            prefix_len: 6,
            scale_field_offset: 0x90,
            max_field_offset: 0x94,
        }
    }

    fn synthetic_ffx_scale_spec() -> FfxScaleSpec {
        let mut bytes = vec![0x90u8; 0x68];
        for at in [0x28, 0x32] {
            bytes[at..at + 8].copy_from_slice(&[0xc5, 0xfa, 0x10, 0x05, 0, 0, 0, 0]);
        }
        bytes[0x60..].fill(0xcc);
        FfxScaleSpec {
            site: Site {
                at: 0x500,
                what: "synthetic ffx scale".to_owned(),
                bytes,
            },
            load_offsets: [0x28, 0x32],
            slot_offset: 0x64,
            live_window: [0x24, 0x3a],
            min_scale: 0.67,
        }
    }

    #[test]
    fn switches_parse() {
        assert_eq!(parse_output("1920x1080", &DEFAULT_MODES), Some((1920, 1080)));
        assert_eq!(parse_output(" 2560X1440 ", &DEFAULT_MODES), Some((2560, 1440)));
        assert_eq!(parse_output("1600x900", &DEFAULT_MODES), None);
        assert_eq!(parse_output("1080p", &DEFAULT_MODES), None);
        assert_eq!(parse_render_scale("0.67"), Some(0.67));
        assert_eq!(parse_render_scale("0.5"), Some(0.5));
        assert_eq!(parse_render_scale("1"), Some(1.0));
        assert_eq!(parse_render_scale("0.4"), None);
        assert_eq!(parse_render_scale("1.5"), None);
    }

    #[test]
    fn output_code_emits_expected_branches_and_targets() {
        let spec = synthetic_output_spec();
        let c = output_code(&spec, 1920, 1080).unwrap();
        assert_eq!(c.len(), spec.site.bytes.len());
        assert_eq!(c[0], 0xb8);
        assert_eq!(c[1..5], 1920u32.to_le_bytes());
        assert_eq!(c[5..11], [0x89, 0x86, 0x04, 0x02, 0x00, 0x00]);
        assert_eq!(c[12..16], 1080u32.to_le_bytes());
        assert_eq!(c[16..22], [0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]);
        let target = |op_end: usize| {
            (spec.site.at + op_end) as i64
                + i64::from(i32::from_le_bytes(c[op_end - 4..op_end].try_into().unwrap()))
        };
        assert_eq!(c[22..24], [0x8b, 0x2d]);
        assert_eq!(target(28), spec.screen_height_rva as i64);
        assert_eq!(c[32], 0xe8);
        assert_eq!(target(37), spec.set_screen_size_rva as i64);
        assert_eq!(c[37..40], [0x39, 0xfd, 0x74]);
        assert_eq!(41 + c[40] as usize, 61, "je lands at the end");
        assert_eq!(c[43], 0xe8);
        assert_eq!(target(48), spec.height_changed_rva as i64);
        assert_eq!(c[48], 0xeb);
        assert_eq!(50 + c[49] as usize, 61, "jmp lands at the end");
        assert!(c[50..].iter().all(|&x| x == 0xcc));
    }

    #[test]
    fn scale_and_pool_check_codes_generate_cleanly() {
        let own_spec = synthetic_own_scale_spec();
        let own = own_scale_code(&own_spec, 0.5).unwrap();
        assert_eq!(own[..6], own_spec.site.bytes[..6]);
        assert_eq!(own[6..], 0.5f32.to_le_bytes());

        let ffx_spec = synthetic_ffx_scale_spec();
        let ffx = ffx_scale_code(&ffx_spec, 0.75).unwrap();
        assert_eq!(ffx.len(), ffx_spec.site.bytes.len());
        assert_eq!(ffx[0x64..0x68], 0.75f32.to_le_bytes());
        for at in [0x28, 0x32] {
            assert_eq!(ffx[at..at + 4], [0xc5, 0xfa, 0x10, 0x05]);
            let disp = i32::from_le_bytes(ffx[at + 4..at + 8].try_into().unwrap());
            assert_eq!(at as i32 + 8 + disp, 0x64);
        }

        let pool_spec = PoolCheckSpec {
            site: Site {
                at: 0x200,
                what: "synthetic pool check".to_owned(),
                bytes: vec![0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc],
            },
            jump_byte_offset: 6,
            jump_opcode: 0xeb,
            patch_len: 8,
        };
        assert_eq!(
            pool_check_code(&pool_spec).unwrap(),
            [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0xeb, 0x01]
        );
        assert_eq!(picker_code(7), [0xb8, 7, 0, 0, 0, 0xc3]);
    }

    #[cfg(windows)]
    #[test]
    fn a_site_is_written_only_over_its_bytes() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, VirtualAlloc, VirtualFree,
        };
        let own_spec = synthetic_own_scale_spec();
        let site = Site {
            at: 0x100,
            what: "test".to_owned(),
            bytes: own_spec.site.bytes.clone(),
        };
        // SAFETY: allocates private page, tests write protection & bounds, frees it.
        unsafe {
            let place = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, 0x40) as *mut u8;
            assert!(!place.is_null());
            std::ptr::copy_nonoverlapping(site.bytes.as_ptr(), place.add(0x100), site.bytes.len());
            let mut old = 0;
            windows_sys::Win32::System::Memory::VirtualProtect(
                place.cast(),
                0x1000,
                PAGE_EXECUTE_READ,
                &mut old,
            );
            assert_eq!(
                write(
                    place as usize,
                    0x1000,
                    &site,
                    &own_scale_code(&own_spec, 0.5).unwrap()
                ),
                Patched::Done
            );
            assert_eq!(
                std::slice::from_raw_parts(place.add(0x106), 4),
                0.5f32.to_le_bytes()
            );
            assert_eq!(
                write(
                    place as usize,
                    0x1000,
                    &site,
                    &own_scale_code(&own_spec, 0.75).unwrap()
                ),
                Patched::Differs
            );
            let far = Site {
                at: 0xffa,
                what: "test".to_owned(),
                bytes: own_spec.site.bytes.clone(),
            };
            assert!(matches!(
                write(
                    place as usize,
                    0x1000,
                    &far,
                    &own_scale_code(&own_spec, 0.5).unwrap()
                ),
                Patched::Failed(_)
            ));
            VirtualFree(place.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn live_render_scale_codes_and_clamps() {
        FFX_MIN_SCALE_BITS.store(0.67_f32.to_bits(), Ordering::Relaxed);
        set_live_render_scale(0.5);
        assert_eq!(live_render_scale(), 0.5);
        assert_eq!(live_ffx_scale(), 0.67);

        set_live_render_scale(0.85);
        assert_eq!(live_render_scale(), 0.85);
        assert_eq!(live_ffx_scale(), 0.85);

        let ffx_spec = synthetic_ffx_scale_spec();
        let ffx = ffx_scale_live_code_at(&ffx_spec, 0x1122_3344_5566_7788).unwrap();
        assert_eq!(ffx.len(), ffx_spec.site.bytes.len());
        assert_eq!(&ffx[0x24..0x26], &[0x48, 0xb8]);
        assert_eq!(&ffx[0x26..0x2e], &0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(&ffx[0x2e..0x34], &[0xc5, 0xfa, 0x10, 0x00, 0xeb, 0x06]);
        assert_eq!(&ffx[0x3a..], &ffx_spec.site.bytes[0x3a..]);

        let (site_code, stub) = own_scale_live_code(
            0x1000,
            0x2000,
            0xaaaa_bbbb_cccc_dddd,
            0x1111_2222_3333_4444,
            10,
            0x90,
            0x94,
        )
        .unwrap();
        assert_eq!(site_code.len(), 10);
        assert_eq!(site_code[0], 0xe9);
        assert_eq!(
            i32::from_le_bytes(site_code[1..5].try_into().unwrap()),
            0x2000 - 0x1005
        );
        assert_eq!(&site_code[5..], &[0x90; 5]);
        assert_eq!(stub[0], 0x50);
        assert_eq!(stub[stub.len() - 5], 0xe9);
        let back_disp = i32::from_le_bytes(stub[stub.len() - 4..].try_into().unwrap());
        assert_eq!(0x2000 + stub.len() as i64 + i64::from(back_disp), 0x100a);
    }

    #[cfg(windows)]
    #[test]
    fn live_own_scale_stub_updates_scale_and_max_target() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        OWN_SCALE_FIELD_OFFSET.store(0x90, Ordering::Release);
        // SAFETY: allocates private RWX page, executes synthetic stub, frees page.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                0x2000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            assert!(!page.is_null());
            let mut obj = [0u32; 0x40];
            let site_at = page as usize + 0x100;
            let stub_at = page as usize + 0x1000;
            let (site_code, stub) = own_scale_live_code(
                site_at,
                stub_at,
                &raw const LIVE_RENDER_SCALE as usize,
                &raw const OWN_UPSCALER_PTR as usize,
                10,
                0x90,
                0x94,
            )
            .unwrap();
            std::ptr::copy_nonoverlapping(site_code.as_ptr(), site_at as *mut u8, site_code.len());
            std::ptr::copy_nonoverlapping(stub.as_ptr(), stub_at as *mut u8, stub.len());
            *((site_at + 10) as *mut u8) = 0xc3;

            set_live_render_scale(0.55);
            let f: extern "system" fn(*mut u32) = std::mem::transmute(site_at);
            f(obj.as_mut_ptr());
            assert_eq!(f32::from_bits(obj[0x90 / 4]), 0.55);
            assert_eq!(f32::from_bits(obj[0x94 / 4]), 1.0);
            set_live_render_scale(0.95);
            assert_eq!(f32::from_bits(obj[0x90 / 4]), 0.95);
            OWN_UPSCALER_PTR.store(0, Ordering::Release);
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn ffx_scale_live_code_at_handles_boundary_windows() {
        let make_spec = |len: usize, win: [usize; 2]| FfxScaleSpec {
            site: Site {
                at: 0x500,
                what: "boundary".to_owned(),
                bytes: vec![0x90; len],
            },
            load_offsets: [0, 0],
            slot_offset: 0,
            live_window: win,
            min_scale: 0.67,
        };
        let scale_addr = 0x1122_3344_5566_7788usize;

        // 13 bytes is too short.
        assert!(ffx_scale_live_code_at(&make_spec(32, [2, 15]), scale_addr).is_none());

        // 14 bytes: exact mov rax, imm64 + vmovss xmm0, [rax] (no jmp).
        let w14 = ffx_scale_live_code_at(&make_spec(32, [2, 16]), scale_addr).unwrap();
        assert_eq!(&w14[2..4], &[0x48, 0xb8]);
        assert_eq!(&w14[4..12], &scale_addr.to_le_bytes());
        assert_eq!(&w14[12..16], &[0xc5, 0xfa, 0x10, 0x00]);
        assert_eq!(&w14[16..], &[0x90; 16]);

        // 15 bytes: 14-byte load + 1 NOP.
        let w15 = ffx_scale_live_code_at(&make_spec(32, [2, 17]), scale_addr).unwrap();
        assert_eq!(&w15[12..17], &[0xc5, 0xfa, 0x10, 0x00, 0x90]);

        // 16 bytes: 14-byte load + jmp +0.
        let w16 = ffx_scale_live_code_at(&make_spec(32, [2, 18]), scale_addr).unwrap();
        assert_eq!(&w16[12..18], &[0xc5, 0xfa, 0x10, 0x00, 0xeb, 0x00]);

        // 143 bytes (disp = 127 = i8::MAX) succeeds; 144 and 200 reject instead of negative rel8.
        let w143 = ffx_scale_live_code_at(&make_spec(160, [0, 143]), scale_addr).unwrap();
        assert_eq!(&w143[14..16], &[0xeb, 127]);
        assert!(ffx_scale_live_code_at(&make_spec(160, [0, 144]), scale_addr).is_none());
        assert!(ffx_scale_live_code_at(&make_spec(220, [0, 200]), scale_addr).is_none());
    }

    #[test]
    fn output_code_rejects_oversized_site() {
        let mut spec = synthetic_output_spec();
        spec.site.bytes = vec![0x90; 200];
        assert!(output_code(&spec, 1920, 1080).is_none());
    }

    #[test]
    fn code_emitters_reject_usize_max_without_overflow() {
        let mut own = synthetic_own_scale_spec();
        own.prefix_len = usize::MAX;
        assert!(own_scale_code(&own, 0.75).is_none());

        let mut ffx = synthetic_ffx_scale_spec();
        ffx.slot_offset = usize::MAX;
        assert!(ffx_scale_code(&ffx, 0.75).is_none());

        let mut ffx2 = synthetic_ffx_scale_spec();
        ffx2.load_offsets = [usize::MAX, 0x32];
        assert!(ffx_scale_code(&ffx2, 0.75).is_none());

        let mut out = synthetic_output_spec();
        out.site.at = usize::MAX;
        assert!(output_code(&out, 1920, 1080).is_none());

        let mut ffx_live = synthetic_ffx_scale_spec();
        ffx_live.live_window = [0, usize::MAX];
        assert!(ffx_scale_live_code_at(&ffx_live, 0x1000).is_none());
    }

    #[test]
    fn set_live_render_scale_ignores_non_finite() {
        FFX_MIN_SCALE_BITS.store(0.67_f32.to_bits(), Ordering::Relaxed);
        set_live_render_scale(0.75);
        assert_eq!(live_render_scale(), 0.75);
        assert_eq!(live_ffx_scale(), 0.75);

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            set_live_render_scale(bad);
            assert_eq!(live_render_scale(), 0.75);
            assert_eq!(live_ffx_scale(), 0.75);
        }
    }

    #[test]
    fn discovered_pool_safe_max_scale_caps_4k_and_allows_native_up_to_1440p() {
        assert_eq!(discovered_pool_safe_max_scale((1280, 720)), 1.0);
        assert_eq!(discovered_pool_safe_max_scale((1920, 1080)), 1.0);
        assert_eq!(discovered_pool_safe_max_scale((2560, 1440)), 1.0);
        assert!((discovered_pool_safe_max_scale((3840, 2160)) - (2.0_f32 / 3.0)).abs() < 1e-6);

        let (own, ffx) = clamp_live_scales(1.0, 2.0_f32 / 3.0, 0.67);
        assert!((own - (2.0_f32 / 3.0)).abs() < 1e-6);
        assert!((ffx - (2.0_f32 / 3.0)).abs() < 1e-6);
        assert_eq!(clamp_live_scales(1.0, 1.0, 0.67), (1.0, 1.0));
        assert_eq!(clamp_live_scales(0.5, 2.0_f32 / 3.0, 0.67), (0.5, 2.0_f32 / 3.0));
    }

    #[test]
    fn effective_pool_output_size_respects_console_native_when_output_unpatched_363() {
        // Series X (3840x2160 native) with 1080p BOXON_OUTPUT and no output patch must clamp to 2/3.
        let sx_1080 = effective_pool_output_size((1920, 1080), (3840, 2160), false);
        assert_eq!(sx_1080, (3840, 2160));
        assert!((discovered_pool_safe_max_scale(sx_1080) - (2.0_f32 / 3.0)).abs() < 1e-6);

        // Series S (1920x1080 native) with 1080p BOXON_OUTPUT still permits 1.0.
        let ss_1080 = effective_pool_output_size((1920, 1080), (1920, 1080), false);
        assert_eq!(ss_1080, (1920, 1080));
        assert_eq!(discovered_pool_safe_max_scale(ss_1080), 1.0);

        // With an explicit output patch, active output governs directly.
        let patched_1080 = effective_pool_output_size((1920, 1080), (3840, 2160), true);
        assert_eq!(patched_1080, (1920, 1080));
        assert_eq!(discovered_pool_safe_max_scale(patched_1080), 1.0);
    }
}
