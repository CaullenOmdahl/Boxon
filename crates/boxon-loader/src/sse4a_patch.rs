//! The Windows half of #271: hot SSE4a `extrq` / `insertq` sites patched to jump into native
//! thunks ([`crate::sse4a_thunk`] makes the code and decides what may be patched).
//!
//! **Switch.** `BOXON_PATCH_SSE4A`: unset or `auto` patches a site at its
//! [`t::AUTO_THRESHOLD`]-th trap when the CPU lacks SSE4a (every Intel CPU), and does nothing on
//! a CPU with SSE4a, which never traps. `0` forces it off (every execution traps and is
//! emulated); `1` or `<n>` forces it on at the `n`-th trap (A/B, debugging); never on a CPU with
//! SSE4a. The trap path stays the correctness fallback: a site that cannot be patched safely
//! keeps trapping, and a thread that fetched a site's old bytes still traps and is emulated.
//!
//! **Ownership.** Process-wide, never freed (a patched site jumps into them for the life of the
//! process): the site table ([`SITES`]), the thunk arenas, six TLS indices whose TEB slots hold
//! borrowed XMM registers while a thunk runs, and one growable function table per image whose
//! sites have unwind entries (each patched thunk an indirect entry in it).
//!
//! **Unwind tables.** Wine resolves a PC outside modules by the *first registered* dynamic table
//! whose range (`[base, base + last EndAddress)` for `RtlAddFunctionTable`) holds it, and a table
//! that holds no entry for it ends the search. So thunks are not given one table each (a lower
//! thunk would fall into an earlier table's range): each image gets one growable table over one
//! arena above it, thunks and entries ascending, and an arena is placed where it lies in exactly
//! one table's range ([`t::arena_is_unambiguous`]). Module code is resolved through its module
//! first, so a range that starts at the image base does not shadow it.
//!
//! **Threading.** [`on_trap`] runs on the faulting thread, inside the vectored handler. The one
//! thread that claims a site patches it under [`PATCHING`] (one patch at a time, so no two
//! threads loosen and restore the same page's protection); every other thread keeps emulating.
//!
//! **Pages (W^X).** Arenas are read-execute; a new thunk is written with the arena made
//! read-write-execute (thunks already there may be running) and put back. Title code is made
//! writable for the length of the stores and put back. The first store is always `ud2`, so the
//! jump never lands on an instruction a processor may be running, only on a trap. Each store is
//! one `cmpxchg16b`, followed by `FlushInstructionCache` and `FlushProcessWriteBuffers` (on
//! Windows an interrupt on every processor running the process; on Wine a membarrier or an
//! mprotect shootdown, which need not serialise instruction fetch). Correctness does not rest on
//! that: a thread that runs stale bytes finds the original instruction, the `ud2` or the jump,
//! and the trap path emulates the saved instruction at the first two.

use crate::sse4a_thunk::{self as t, Refusal, Then, Trap};
use std::ptr::null_mut;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use windows_sys::Win32::System::Diagnostics::Debug::{
    FlushInstructionCache, M128A, RtlLookupFunctionEntry,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
    VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::{
    FlushProcessWriteBuffers, GetCurrentProcess, TlsAlloc, TlsFree, TlsSetValue,
};

/// Faulting SSE4a sites of the process.
static SITES: t::Sites<1024> = t::Sites::new();

/// SSE4a traps emulated, sites patched, sites refused, since the start.
static TRAPS: AtomicU64 = AtomicU64::new(0);
static PATCHED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// One patch at a time.
static PATCHING: Mutex<()> = Mutex::new(());

/// Thunk memory. A *based* arena (one per image whose functions have unwind entries) lies above
/// its image and starts with that image's growable function table ([`ENTRIES`] entries), then
/// its thunks in ascending order, as the table needs them. A *leaf* arena holds thunks of sites
/// without an unwind entry (unwound as leaves, as their sites are).
struct Arena {
    /// The image base the arena's table entries are relative to (`None`: a leaf arena).
    base: Option<usize>,
    at: usize,
    /// Bytes used from `at` (a based arena's table room included).
    used: usize,
    /// The growable function table (based arenas) and the entries in it.
    table: usize,
    entries: u32,
}
static ARENAS: Mutex<Vec<Arena>> = Mutex::new(Vec::new());
const BASED_LEN: usize = 1 << 20;
const LEAF_LEN: usize = 64 << 10;
/// Function-table entries a based arena holds, and the room they take at its start.
const ENTRIES: u32 = 2048;
const TABLE_ROOM: usize = 32 << 10;
const _: () = assert!(ENTRIES as usize * 12 <= TABLE_ROOM);
/// Room taken per thunk.
const ROOM: usize = t::MAX_THUNK;

/// `TEB.TlsSlots` on x64: slot `i` is `gs:[0x1480 + 8 * i]` for `i < 64`.
const TLS_SLOTS: u32 = 0x1480;

/// Whether the CPU has SSE4a (CPUID `8000_0001h` ECX bit 6).
fn has_sse4a() -> bool {
    use std::arch::x86_64::__cpuid;
    __cpuid(0x8000_0000).eax >= 0x8000_0001 && __cpuid(0x8000_0001).ecx & 1 << 6 != 0
}

/// The trap count at which a site is patched (0: never), from `BOXON_PATCH_SSE4A` (unset:
/// `auto`, see the module docs and [`t::threshold_from`]).
fn threshold() -> u32 {
    static ON: OnceLock<u32> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = boxon_core::env::var("BOXON_PATCH_SSE4A");
        let sse4a = has_sse4a();
        let n = t::threshold_from(value.as_deref(), sse4a);
        if n > 0 {
            tracing::info!(
                threshold = n,
                "BOXON_PATCH_SSE4A: hot extrq/insertq sites become native thunks (#271)"
            );
        } else if value.as_deref().is_some_and(|v| v.trim() != "0") {
            tracing::info!(
                sse4a,
                "BOXON_PATCH_SSE4A set but off (the CPU has SSE4a, or not a number)"
            );
        } else if value.is_none() && sse4a {
            tracing::debug!("BOXON_PATCH_SSE4A auto: the CPU has SSE4a, nothing traps (#271)");
        }
        n
    })
}

/// The trap path's step for SSE4a: the illegal instruction at `rip`, whose readable bytes from
/// `rip` on are `code`, emulated on the saved registers `xmm`; its length (the caller steps
/// over it), or `None` if it is not `extrq` / `insertq`. At the site's threshold this thread
/// patches it (see the module docs) before returning.
///
/// # Safety
/// `rip` is code that just raised the exception being handled, and `code` its bytes.
pub(crate) unsafe fn on_trap(rip: usize, code: &[u8], xmm: &mut [M128A; 16]) -> Option<usize> {
    // SAFETY: forwarded from the caller.
    unsafe { on_trap_with(&SITES, rip, code, xmm, threshold()) }
}

/// [`on_trap`] with its table and threshold given.
///
/// # Safety
/// As [`on_trap`].
unsafe fn on_trap_with<const N: usize>(
    sites: &t::Sites<N>,
    rip: usize,
    code: &[u8],
    xmm: &mut [M128A; 16],
    threshold: u32,
) -> Option<usize> {
    let Trap::Emulate { what, len, then } = sites.trap(rip, code, threshold) else {
        return None;
    };
    let mut x: [t::Xmm; 16] = std::array::from_fn(|i| [xmm[i].Low, xmm[i].High as u64]);
    t::apply(what, &mut x);
    for (r, v) in xmm.iter_mut().zip(x) {
        r.Low = v[0];
        r.High = v[1] as i64;
    }
    let traps = TRAPS.fetch_add(1, Ordering::Relaxed) + 1;
    if traps >= 1 << 12 && traps.is_power_of_two() {
        tracing::info!(
            traps,
            patched = PATCHED.load(Ordering::Relaxed),
            refused = REFUSED.load(Ordering::Relaxed),
            "SSE4a extrq/insertq traps emulated so far, and sites patched / refused (#271)"
        );
    }
    match then {
        Then::Nothing => {}
        Then::Refused(why) => refused(rip, why),
        // SAFETY: `rip` is the title code that just faulted, and `code` its bytes.
        Then::Patch(site) => match unsafe { patch(rip, what, len, code, site) } {
            Ok(thunk) => {
                site.state.store(t::PATCHED, Ordering::Release);
                PATCHED.fetch_add(1, Ordering::Relaxed);
                tracing::info!(
                    at = format_args!("{rip:#x}"),
                    thunk = format_args!("{thunk:#x}"),
                    instruction = ?what,
                    "SSE4a site patched to a native thunk (#271)"
                );
            }
            Err((why, untouched)) => {
                // Bytes left mid-patch (the rollback failed too) stay `PATCHING`: the trap path
                // keeps emulating the saved instruction there.
                if untouched {
                    site.state.store(t::REFUSED, Ordering::Release);
                }
                refused(rip, why);
            }
        },
    }
    Some(len)
}

fn refused(at: usize, why: Refusal) {
    REFUSED.fetch_add(1, Ordering::Relaxed);
    tracing::info!(at = format_args!("{at:#x}"), reason = ?why, "SSE4a site keeps trapping: not patched (#271)");
}

/// Six TLS slots as TEB offsets, checked to be where `TlsSetValue` writes; `None` if there are
/// not six below 64 (higher ones live outside the TEB).
fn scratch() -> Option<t::Scratch> {
    static SCRATCH: OnceLock<Option<t::Scratch>> = OnceLock::new();
    *SCRATCH.get_or_init(|| {
        let mut got = Vec::new();
        for _ in 0..6 {
            // SAFETY: no preconditions.
            let i = unsafe { TlsAlloc() };
            if i == u32::MAX {
                break;
            }
            got.push(i);
        }
        let offset = |i: u32| TLS_SLOTS + 8 * i;
        // SAFETY: the slot is ours; the read is of this thread's TEB.
        let in_teb = |i: u32| unsafe {
            let marker = 0x5aa5_0000 + i as usize;
            TlsSetValue(i, marker as *const _);
            let there: usize;
            std::arch::asm!("mov {v}, qword ptr gs:[{o}]", v = out(reg) there, o = in(reg) offset(i) as usize, options(nostack, readonly));
            TlsSetValue(i, null_mut());
            there == marker
        };
        if got.len() == 6 && got.iter().all(|&i| i < 64 && in_teb(i)) {
            let o: Vec<u32> = got.iter().map(|&i| offset(i)).collect();
            return Some(t::Scratch { lo: [o[0], o[1], o[2]], hi: [o[3], o[4], o[5]] });
        }
        for i in got {
            // SAFETY: an index allocated above.
            unsafe { TlsFree(i) };
        }
        None
    })
}

/// The function-table entry covering `at`, as `(image base, entry address)`: `None` for code
/// without one (unwound as a leaf, as its thunk then is too).
///
/// # Safety
/// `at` is code in a mapped image or other registered code.
unsafe fn parent(at: usize) -> Result<Option<(usize, usize)>, Refusal> {
    let mut base = 0u64;
    // SAFETY: looks up the table entry covering `at`, if any.
    let entry = unsafe { RtlLookupFunctionEntry(at as u64, &mut base, null_mut()) };
    if entry.is_null() {
        return Ok(None);
    }
    // SAFETY: the entry the lookup returned; its unwind info lies at `base + UnwindData`, the
    // prologue size in its second byte.
    let (begin, prolog) = unsafe {
        let (begin, unwind) = ((*entry).BeginAddress, (*entry).Anonymous.UnwindData);
        if unwind & 1 != 0 {
            return Err(Refusal::NoUnwind);
        }
        (begin, *((base as usize + unwind as usize + 1) as *const u8))
    };
    if !t::past_prolog(at, base as usize, begin, prolog) {
        return Err(Refusal::InProlog);
    }
    Ok(Some((base as usize, entry as usize)))
}

/// Whether a thunk at `place` reaches the site `at..at + len` and back.
fn fits(place: usize, at: usize, len: usize) -> bool {
    t::jump(at, place).is_some() && t::rel32(place + ROOM, at + len).is_some()
}

/// A leaf arena above `at` within reach.
///
/// # Safety
/// None beyond allocating memory.
unsafe fn leaf_arena(at: usize, len: usize) -> Option<usize> {
    for k in 1..0x700usize {
        let place = (at & !0xffff) + k * 0x10_0000;
        if !fits(place, at, len) {
            return None;
        }
        // SAFETY: allocates memory only.
        if let Some(got) = unsafe { allocate(place, LEAF_LEN) } {
            return Some(got);
        }
    }
    None
}

/// Read-execute memory at `place`, if it is free.
///
/// # Safety
/// None beyond allocating memory.
unsafe fn allocate(place: usize, len: usize) -> Option<usize> {
    // SAFETY: reserves free memory at that address or fails; then protects what it got.
    unsafe {
        let got = VirtualAlloc(
            place as *const _,
            len,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        ) as usize;
        if got == 0 {
            return None;
        }
        let mut old = 0;
        VirtualProtect(got as *const _, len, PAGE_EXECUTE_READ, &mut old);
        Some(got)
    }
}

/// `SizeOfImage` of the PE image mapped at `base`, if its headers are there.
///
/// # Safety
/// None: the headers are read only after `VirtualQuery` says the page is readable.
unsafe fn image_size(base: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(base as *const _, &mut m, size_of_val(&m)) } != 0;
    let readable = found
        && m.State == MEM_COMMIT
        && m.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0
        && m.BaseAddress as usize + m.RegionSize >= base + 0x400;
    if !readable {
        return None;
    }
    // SAFETY: the first 0x400 bytes at `base` are readable (above).
    unsafe {
        let read32 = |off: usize| ((base + off) as *const u32).read_unaligned();
        let pe = read32(0x3c) as usize;
        let ok = read32(0) & 0xffff == 0x5a4d && pe + 24 + 60 <= 0x400 && read32(pe) == 0x4550;
        // PE32+: the optional header follows the 24-byte file header; SizeOfImage at 56.
        ok.then(|| read32(pe + 24 + 56) as usize)
    }
}

/// A based arena and its registered function table for the image at `base`, placed above it so
/// that every arena lies in exactly one table's range (`t::arena_is_unambiguous`).
///
/// # Safety
/// None beyond allocating memory and registering a table over it.
unsafe fn based_arena(base: usize, arenas: &[Arena]) -> Result<(usize, usize), Refusal> {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlAddGrowableFunctionTable;
    // SAFETY: reads headers only where they are readable.
    let size = unsafe { image_size(base) }.ok_or(Refusal::NoUnwind)?;
    let tables: Vec<(usize, usize, usize)> = arenas
        .iter()
        .filter_map(|a| a.base.map(|b| (b, a.at, a.at + BASED_LEN)))
        .collect();
    let start = (base + size).next_multiple_of(0x1_0000);
    for k in 0..0x800usize {
        let place = start + k * 0x1_0000;
        // Every site of the image reaches every thunk of the arena, and back.
        if place + BASED_LEN - base > 0x7fff_0000 {
            break;
        }
        if !t::arena_is_unambiguous(base, place, BASED_LEN, &tables) {
            continue;
        }
        // SAFETY: allocates memory only.
        let Some(got) = (unsafe { allocate(place, BASED_LEN) }) else {
            continue;
        };
        let mut table = null_mut();
        // SAFETY: an empty table at the start of the arena, which is never freed; its RVAs are
        // relative to `base`, its range ends with the arena.
        let status = unsafe {
            RtlAddGrowableFunctionTable(
                &mut table,
                got as *const _,
                0,
                ENTRIES,
                base,
                got + BASED_LEN,
            )
        };
        if status != 0 {
            return Err(Refusal::NoUnwind);
        }
        return Ok((got, table as usize));
    }
    Err(Refusal::NoRoom)
}

/// Writes `bytes` into arena memory at `at` (made read-write-execute and put back).
///
/// # Safety
/// `at..at + bytes.len()` is unused room of an arena.
unsafe fn write_arena(at: usize, bytes: &[u8]) -> bool {
    let mut old = 0;
    // SAFETY: arena memory of ours; earlier thunks in it may run meanwhile, so it stays
    // executable while it is writable.
    unsafe {
        if VirtualProtect(
            at as *const _,
            bytes.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) == 0
        {
            return false;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        VirtualProtect(at as *const _, bytes.len(), PAGE_EXECUTE_READ, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, bytes.len());
    }
    true
}

/// Patches the site `at` (`what`, `len` bytes, the first of them `code`): the thunk's address,
/// or why not and whether the site's bytes are as they were.
///
/// The thunk and (for a site with an unwind entry) its indirect entry are in place and the
/// entry is published (`RtlGrowFunctionTable`) before the first store, so a thread that takes
/// the jump is unwound correctly from its first instruction. An entry of a patch that failed
/// afterwards stays (a growable table only grows); nothing reaches its thunk.
///
/// # Safety
/// `at` is title code that just faulted with `what`; `site` is its claimed slot.
unsafe fn patch(
    at: usize,
    what: crate::console_insn_decode::ConsoleOnly,
    len: usize,
    code: &[u8],
    site: &t::Site,
) -> Result<usize, (Refusal, bool)> {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlGrowFunctionTable;
    let untouched = |why| (why, true);
    if code.len() < 5 || !std::is_x86_feature_detected!("cmpxchg16b") {
        return Err(untouched(Refusal::Write));
    }
    let scratch = scratch().ok_or(untouched(Refusal::NoScratch))?;
    // SAFETY: `at` is title code.
    let parent = unsafe { parent(at) }.map_err(untouched)?;
    let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
    let base = parent.map(|p| p.0);
    let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
    let k = match base {
        Some(b) => match arenas.iter().position(|a| a.base == Some(b)) {
            Some(k) => k,
            None => {
                // SAFETY: allocates memory and registers a table over it only.
                let (got, table) = unsafe { based_arena(b, &arenas) }.map_err(untouched)?;
                arenas.push(Arena {
                    base,
                    at: got,
                    used: TABLE_ROOM,
                    table,
                    entries: 0,
                });
                arenas.len() - 1
            }
        },
        None => {
            let free = |a: &Arena| {
                a.base.is_none() && a.used + ROOM <= LEAF_LEN && fits(a.at + a.used, at, len)
            };
            match arenas.iter().position(free) {
                Some(k) => k,
                None => {
                    // SAFETY: allocates memory only.
                    let got = unsafe { leaf_arena(at, len) }.ok_or(untouched(Refusal::NoRoom))?;
                    arenas.push(Arena {
                        base: None,
                        at: got,
                        used: 0,
                        table: 0,
                        entries: 0,
                    });
                    arenas.len() - 1
                }
            }
        }
    };
    let a = &mut arenas[k];
    let room = if a.base.is_some() {
        BASED_LEN
    } else {
        LEAF_LEN
    };
    let thunk_at = a.at + a.used;
    if a.used + ROOM > room || a.entries >= ENTRIES || !fits(thunk_at, at, len) {
        return Err(untouched(Refusal::NoRoom));
    }
    let thunk = t::thunk(what, thunk_at, at + len, &scratch).ok_or(untouched(Refusal::NoRoom))?;
    let jump = t::jump(at, thunk_at).ok_or(untouched(Refusal::NoRoom))?;
    let stores = t::stores(at, jump).ok_or(untouched(Refusal::WordEnd))?;
    let entry = match parent {
        Some((b, p)) => Some(
            t::indirect_entry(thunk_at, thunk_at + thunk.code_len, b, p)
                .ok_or(untouched(Refusal::NoUnwind))?,
        ),
        None => None,
    };
    if thunk.bytes.len() > ROOM {
        return Err(untouched(Refusal::NoRoom));
    }
    a.used += thunk.bytes.len().next_multiple_of(16);
    // SAFETY: unused room of the arena, taken above.
    if !unsafe { write_arena(thunk_at, &thunk.bytes) } {
        return Err(untouched(Refusal::Write));
    }
    if let Some(entry) = entry {
        let bytes: Vec<u8> = entry.iter().flat_map(|v| v.to_le_bytes()).collect();
        // SAFETY: the next free entry of the arena's table room; then published. Entries are
        // appended in thunk order, so the table stays sorted.
        unsafe {
            if !write_arena(a.at + 12 * a.entries as usize, &bytes) {
                return Err(untouched(Refusal::Write));
            }
            a.entries += 1;
            RtlGrowFunctionTable(a.table as *mut _, a.entries);
        }
    }
    drop(arenas);
    site.set_jump(jump);
    // SAFETY: the stores go to the faulting instruction's own bytes.
    unsafe { store_all(at, code, &stores) }.map_err(|untouched| (Refusal::Write, untouched))?;
    Ok(thunk_at)
}

/// Replaces `expected` at `at` by `new` in one atomic store of the aligned 16 bytes around them;
/// whether it did (not if the bytes there differ).
///
/// # Safety
/// The 16 aligned bytes around `at` are writable; the CPU has `cmpxchg16b`.
unsafe fn exchange(at: usize, expected: &[u8], new: &[u8]) -> bool {
    use std::arch::x86_64::cmpxchg16b;
    use std::sync::atomic::Ordering::SeqCst;
    let word_at = at & !15;
    let word = word_at as *mut u128;
    let off = at - word_at;
    let store = t::Store {
        at,
        bytes: new.to_vec(),
    };
    // SAFETY: as the caller says; reading by a compare-exchange with 0 writes 0 over 0 only.
    let mut now = unsafe { cmpxchg16b(word, 0, 0, SeqCst, SeqCst) };
    loop {
        if now.to_le_bytes().get(off..off + expected.len()) != Some(expected) {
            return false;
        }
        let Some(next) = t::store_into(now, word_at, &store) else {
            return false;
        };
        // SAFETY: as above.
        let there = unsafe { cmpxchg16b(word, now, next, SeqCst, SeqCst) };
        if there == now {
            return true;
        }
        now = there;
    }
}

/// Every processor sees the last store before any runs the next one's bytes.
fn sync(at: usize) {
    // SAFETY: no preconditions beyond a valid process handle.
    unsafe {
        FlushInstructionCache(GetCurrentProcess(), (at & !15) as *const _, 32);
        FlushProcessWriteBuffers();
    }
}

/// Applies `stores` at the site `at`, whose bytes start with `code`, with its pages writable
/// meanwhile: `Err(whether the site is as it was)` if one failed (they are undone in reverse).
///
/// # Safety
/// `at` is title code that stays mapped; `stores` come from [`t::stores`] for it.
// INVARIANT (#271): every intermediate state is the original instruction, `ud2` or the whole
// jump (`t::stores`), and the trap path emulates the saved instruction at all three.
unsafe fn store_all(at: usize, code: &[u8], stores: &[t::Store]) -> Result<(), bool> {
    let pages: Vec<usize> = {
        let mut p = vec![at & !0xfff, (at + 4) & !0xfff];
        p.dedup();
        p
    };
    let mut olds = Vec::new();
    for &p in &pages {
        let mut old = 0;
        // SAFETY: a page of title code, put back below.
        if unsafe { VirtualProtect(p as *const _, 1, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            break;
        }
        olds.push((p, old));
    }
    let mut cur: Vec<u8> = code[..5].to_vec();
    let mut done: Vec<(usize, Vec<u8>, Vec<u8>)> = Vec::new();
    let mut result = if olds.len() == pages.len() {
        Ok(())
    } else {
        Err(true)
    };
    if result.is_ok() {
        for s in stores {
            let off = s.at - at;
            let was = cur[off..off + s.bytes.len()].to_vec();
            // SAFETY: the pages are writable; the CPU has the instruction (checked by `patch`).
            if !unsafe { exchange(s.at, &was, &s.bytes) } {
                // Undo in reverse: each write back expects what was written.
                let undone = done.iter().rev().all(|(a, wrote, was)| {
                    // SAFETY: as above.
                    let ok = unsafe { exchange(*a, wrote, was) };
                    sync(*a);
                    ok
                });
                result = Err(undone);
                break;
            }
            cur[off..off + s.bytes.len()].copy_from_slice(&s.bytes);
            done.push((s.at, s.bytes.clone(), was));
            sync(at);
        }
    }
    for (p, old) in olds {
        let mut was = 0;
        // SAFETY: puts back the protection the page had.
        unsafe { VirtualProtect(p as *const _, 1, old, &mut was) };
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::arch::x86_64::__m128i;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        RtlAddFunctionTable, RtlDeleteFunctionTable,
    };

    fn page() -> usize {
        // SAFETY: fresh memory of the test's own (never freed: a thunk may name it).
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0);
        at
    }

    /// Traps at `at` (bytes there) `n` times, as the vectored handler would, on `xmm`.
    fn trap<const N: usize>(sites: &t::Sites<N>, at: usize, n: u32, threshold: u32) {
        for _ in 0..n {
            // SAFETY: test code of our own at `at`, 16 readable bytes.
            let code = unsafe { std::slice::from_raw_parts(at as *const u8, 16) };
            let mut xmm = [M128A { Low: 0, High: 0 }; 16];
            // SAFETY: as above.
            assert!(unsafe { on_trap_with(sites, at, code, &mut xmm, threshold) }.is_some());
        }
    }

    /// Calls `f` with xmm0 = `a` and xmm1 = `b`: xmm0 after.
    fn call(f: usize, a: t::Xmm, b: t::Xmm) -> t::Xmm {
        // SAFETY: plain 128-bit values.
        let (mut x0, x1) = unsafe {
            (
                std::mem::transmute::<t::Xmm, __m128i>(a),
                std::mem::transmute::<t::Xmm, __m128i>(b),
            )
        };
        // SAFETY: `f` is code of the test's own ending in `ret`, which (patched) touches only
        // xmm0, and borrows and restores others.
        unsafe {
            std::arch::asm!("call {f}", f = in(reg) f, inout("xmm0") x0, in("xmm1") x1, clobber_abi("C"))
        };
        // SAFETY: as above.
        unsafe { std::mem::transmute::<__m128i, t::Xmm>(x0) }
    }

    /// A site traps until its threshold, is then a jump into a thunk, and runs natively (on any
    /// CPU) to what the trap path computes: in two stores (`ud2`, then the jump) inside one
    /// aligned 16 bytes, and in three across them.
    #[test]
    fn a_hot_site_becomes_a_native_thunk_with_the_trap_path_s_result() {
        let sites = t::Sites::<64>::new();
        let p = page();
        let insertq = [0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10, 0xc3];
        let extrq = [0x66, 0x0f, 0x78, 0xc0, 0x08, 0x14, 0xc3];
        // INVARIANT (#271): `ud2` always goes first (`t::stores`), so a site inside one aligned
        // 16 takes two stores, not one.
        for (off, code, stores) in [(0x40, insertq, 2), (0x8d, extrq, 3), (0xc1, extrq, 2)] {
            let at = p + off;
            // SAFETY: the test's page.
            unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len()) };
            assert_eq!(t::stores(at, [0xe9, 0, 0, 0, 0]).unwrap().len(), stores);
            trap(&sites, at, 2, 3);
            // SAFETY: as above.
            assert_eq!(unsafe { *(at as *const u8) }, code[0], "not yet");
            trap(&sites, at, 1, 3);
            // SAFETY: as above.
            let first = unsafe { *(at as *const u8) };
            assert_eq!(first, 0xe9, "patched at the threshold");
            assert_eq!(sites.state(at), Some(t::PATCHED));
            let (a, b) = ([0x1111_2222_3333_4444, 0x5555], [0xabcd, 0x6666]);
            let mut want = [[0; 2]; 16];
            want[0] = a;
            want[1] = b;
            let (what, _) = crate::console_insn_decode::decode(&code).unwrap();
            t::apply(what, &mut want);
            assert_eq!(call(at, a, b), want[0]);
            // A thread that fetched the old bytes traps once more: emulated as saved.
            trap(&sites, at, 1, 3);
        }
    }

    /// A 4-byte register form keeps trapping, its bytes untouched.
    #[test]
    fn a_short_site_keeps_trapping_with_its_bytes_untouched() {
        let sites = t::Sites::<64>::new();
        let at = page() + 0x20;
        let code = [0x66, 0x0f, 0x79, 0xca, 0xc3];
        // SAFETY: the test's page.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len()) };
        trap(&sites, at, 10, 2);
        assert_eq!(sites.state(at), Some(t::REFUSED));
        // SAFETY: as above.
        let now = unsafe { std::slice::from_raw_parts(at as *const u8, 5) };
        assert_eq!(now, code);
    }

    /// A thread stopped inside a thunk unwinds as one in the patched function's body: the
    /// crash handler's walk reaches the function's caller from the thunk as from the site.
    #[test]
    fn unwinding_from_a_thunk_reaches_the_patched_function_s_caller() {
        let sites = t::Sites::<64>::new();
        let p = page();
        // sub rsp, 0x28; insertq xmm0, xmm1, 16, 16; add rsp, 0x28; ret
        let f = [
            0x48, 0x83, 0xec, 0x28, 0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10, 0x48, 0x83, 0xc4, 0x28,
            0xc3,
        ];
        // Unwind info: version 1, a 4-byte prologue, one code: at 4, UWOP_ALLOC_SMALL 0x28.
        let info = [0x01, 0x04, 0x01, 0x00, 0x04, 0x42, 0x00, 0x00];
        let entry = [0x100u32, 0x100 + f.len() as u32, 0x200];
        // SAFETY: the test's page.
        unsafe {
            // Headers enough for a PE image of one page at `p` (its table is based there).
            let put32 = |off: usize, v: u32| ((p + off) as *mut u32).write_unaligned(v);
            put32(0, 0x5a4d);
            put32(0x3c, 0x40);
            put32(0x40, 0x4550);
            put32(0x40 + 24 + 56, 0x1000);
            std::ptr::copy_nonoverlapping(f.as_ptr(), (p + 0x100) as *mut u8, f.len());
            std::ptr::copy_nonoverlapping(info.as_ptr(), (p + 0x200) as *mut u8, info.len());
            std::ptr::copy_nonoverlapping(entry.as_ptr(), (p + 0x300) as *mut u32, 3);
            assert!(RtlAddFunctionTable((p + 0x300) as *const _, 1, p as u64));
        }
        let site = p + 0x104;
        trap(&sites, site, 1, 1);
        assert_eq!(sites.state(site), Some(t::PATCHED));
        // SAFETY: the jump just written.
        let rel = unsafe { ((site + 1) as *const i32).read_unaligned() };
        let thunk = (site as i64 + 5 + i64::from(rel)) as usize;
        let mut base = 0u64;
        // SAFETY: looks up the thunk's entry: the function's own, through the indirect one.
        let found = unsafe { RtlLookupFunctionEntry(thunk as u64 + 3, &mut base, null_mut()) };
        assert_eq!((found as usize, base as usize), (p + 0x300, p));
        // A stack as the function leaves it: 0x28 bytes, then the caller's return address.
        let mut stack = [0u64; 64];
        stack[8 + 5] = 0x7ff0_1234_5678;
        let low = stack.as_ptr() as usize;
        let walk = |rip: usize| {
            // SAFETY: a zeroed context is valid; only rip and rsp matter to the walk.
            let mut context: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT =
                unsafe { std::mem::zeroed() };
            context.Rip = rip as u64;
            context.Rsp = (low + 8 * 8) as u64;
            let mut frames = Vec::with_capacity(crate::crash::MAX_FRAMES);
            crate::crash::unwind_into(context, low, low + 8 * stack.len(), &mut frames);
            frames
        };
        assert_eq!(walk(site).get(1), Some(&0x7ff0_1234_5678));
        assert_eq!(
            walk(thunk + 3).get(1),
            Some(&0x7ff0_1234_5678),
            "from inside the thunk"
        );
        // SAFETY: the table registered above.
        unsafe { RtlDeleteFunctionTable((p + 0x300) as *const _) };
    }
}
