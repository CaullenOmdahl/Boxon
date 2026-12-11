//! Through which of the title's view spaces each page of umem's pool has been shown (row 5a, placement).
//!
//! The title reserves big address ranges for views of its physical pages, each with the console's protection: on
//! the title a 24 GiB GPU-only space (0x801), a 24 GiB CPU-only cached one (0x4) 0x6_0000_0000 below it,
//! a write-combined one (0x2404) and a cached GPU one (0x2004). A page shown only through spaces the CPU cannot read
//! (GPU-only) or reads uncached (write-combined) is a page no CPU code reads on the console: it may be VRAM here.
//! A page shown through a cached CPU space may be read by the title's CPU code, so it must stay GTT cached.
//! This module keeps, per 64 KiB pool page, the set of space classes it has been shown in, and sums them up for the
//! umem summary line. Cost: one map lookup and one hash insert per view, on the mapping threads.
#[cfg(any(windows, test))]
use std::collections::BTreeMap;
#[cfg(windows)]
use std::collections::HashMap;
#[cfg(windows)]
use std::sync::{LazyLock, Mutex, MutexGuard};

#[cfg(windows)]
const PAGE: u64 = 64 << 10;

/// Class bits of a view space (by its console protection).
#[cfg(any(windows, test))]
pub(crate) const CPU_CACHED: u8 = 1;
#[cfg(any(windows, test))]
pub(crate) const GPU_ONLY: u8 = 2;
#[cfg(any(windows, test))]
pub(crate) const WRITE_COMBINED: u8 = 4;
#[cfg(any(windows, test))]
pub(crate) const BOTH_CACHED: u8 = 8;
#[cfg(any(windows, test))]
pub(crate) const UNKNOWN: u8 = 16;

/// Console protection bits: GPU access without CPU access, write-combined, GPU access (cached).
#[cfg(any(windows, test))]
const P_GPU_NO_CPU: u32 = 0x800;
#[cfg(any(windows, test))]
const P_WRITE_COMBINE: u32 = 0x400;
#[cfg(any(windows, test))]
const P_GPU: u32 = 0x2000;

/// The class of a view space asked for with console protection `protect`.
#[cfg(any(windows, test))]
pub(crate) fn class(protect: u32) -> u8 {
    if protect & P_GPU_NO_CPU != 0 {
        GPU_ONLY
    } else if protect & P_WRITE_COMBINE != 0 {
        WRITE_COMBINED
    } else if protect & P_GPU != 0 {
        BOTH_CACHED
    } else if protect & 0xff == 0x01 {
        // Asked as PAGE_NOACCESS: the title sets the protection itself later (VirtualProtect), so the space says
        // nothing yet; and the CPU probe must not sample it (its restore would undo the title's own change: placement
        // b4 retry 2 crashed on a write to 0x6541220 there).
        UNKNOWN
    } else {
        CPU_CACHED
    }
}

#[cfg(windows)]
#[derive(Default)]
struct State {
    /// Reservations of the title's: start -> (bytes, class).
    spaces: BTreeMap<usize, (usize, u8)>,
    /// Pool page -> class bits of every space it was shown in.
    pages: HashMap<u64, u8>,
    /// Pool allocations: start offset -> bytes.
    allocations: BTreeMap<u64, u64>,
    /// Pool pages our own code (DirectStorage and the other HLE writers) wrote through the pool window.
    hle: std::collections::HashSet<u64>,
    /// Shown now: view page (address / 64 KiB) -> (pool page, class).
    views: HashMap<usize, (u64, u8)>,
    /// Shown now: pool page -> views per class bit (CPU_CACHED, GPU_ONLY, WRITE_COMBINED, BOTH_CACHED, UNKNOWN).
    now: HashMap<u64, [u16; 5]>,
}

#[cfg(windows)]
fn state() -> MutexGuard<'static, State> {
    static S: LazyLock<Mutex<State>> = LazyLock::new(Default::default);
    S.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title reserved `[at, at + len)` with console protection `protect`.
#[cfg(windows)]
pub(crate) fn reserved(at: usize, len: usize, protect: u32) {
    state().spaces.insert(at, (len, class(protect)));
}

#[cfg(windows)]
fn class_in(spaces: &BTreeMap<usize, (usize, u8)>, at: usize) -> u8 {
    match spaces.range(..=at).next_back() {
        Some((&b, &(l, c))) if at < b + l => c,
        _ => UNKNOWN,
    }
}

/// Destination pages of page-mapping copies (xmem `map_aliases`) per class bit of the space they land in
/// (CPU_CACHED, GPU_ONLY, WRITE_COMBINED, BOTH_CACHED, UNKNOWN), and unmapped ones (index 5). Diagnostic
/// (lazy CPU views): a copy destination in a space the console's CPU cannot reach needs no CPU view.
#[cfg(windows)]
static COPY_DEST: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// A page-mapping copy changes `pages` 64 KiB pages from `at` on (`unmap`: to no page).
#[cfg(windows)]
pub(crate) fn copy_destination(at: usize, pages: u64, unmap: bool) {
    let i = if unmap { 5 } else { class_at(at).trailing_zeros() as usize };
    COPY_DEST[i].fetch_add(pages, std::sync::atomic::Ordering::Relaxed);
}

/// `[at, at + len)` lies inside one of the title's CPU-only (cached) view spaces: the console's GPU cannot
/// address it, so umem leaves it out of the title window (#236). Both ends must be in the same reservation.
#[cfg(any(windows, test))]
fn cpu_only_in(spaces: &BTreeMap<usize, (usize, u8)>, at: usize, len: usize) -> bool {
    match spaces.range(..=at).next_back() {
        Some((&b, &(l, c))) => c == CPU_CACHED && len > 0 && at.checked_add(len).is_some_and(|e| e <= b + l),
        None => false,
    }
}

/// See [`cpu_only_in`].
#[cfg(windows)]
pub(crate) fn cpu_only(at: usize, len: usize) -> bool {
    cpu_only_in(&state().spaces, at, len)
}

/// The class of the view space holding `at` (UNKNOWN: none of the title's reservations).
#[cfg(windows)]
pub(crate) fn class_at(at: usize) -> u8 {
    class_in(&state().spaces, at)
}

/// A pool allocation of `len` bytes at pool offset `start`.
#[cfg(windows)]
pub(crate) fn allocated(start: u64, len: u64) {
    state().allocations.insert(start, len);
}

/// Pool bytes `[offset, offset + len)` were shown at `at`.
#[cfg(windows)]
pub(crate) fn shown(at: usize, len: usize, offset: u64) {
    let mut s = state();
    let c = class_in(&s.spaces, at);
    let mut p = offset / PAGE;
    let mut v = at / PAGE as usize;
    while p * PAGE < offset + len as u64 {
        *s.pages.entry(p).or_default() |= c;
        if let Some((old, oc)) = s.views.insert(v, (p, c)) {
            drop_view(&mut s, old, oc);
        }
        s.now.entry(p).or_default()[c.trailing_zeros() as usize] += 1;
        p += 1;
        v += 1;
    }
}

#[cfg(windows)]
fn drop_view(s: &mut State, page: u64, class: u8) {
    if let Some(n) = s.now.get_mut(&page) {
        let i = class.trailing_zeros() as usize;
        n[i] = n[i].saturating_sub(1);
        if n.iter().all(|&x| x == 0) {
            s.now.remove(&page);
        }
    }
}

/// Pool pages `first..first + n` get written by our HLE code through the pool window (umem.rs `pool_window`).
#[cfg(windows)]
pub(crate) fn windowed(first: u64, n: u64) {
    let mut s = state();
    for p in first..first + n {
        s.hle.insert(p);
    }
}

/// The view `[at, at + len)` of pool pages is gone.
#[cfg(windows)]
pub(crate) fn hidden(at: usize, len: usize) {
    let mut s = state();
    let (first, end) = (at / PAGE as usize, (at + len).div_ceil(PAGE as usize));
    for v in first..end {
        if let Some((p, c)) = s.views.remove(&v) {
            drop_view(&mut s, p, c);
        }
    }
}

/// Up to `n` random view pages shown now through a cached CPU space: (view page address, pool page), for the
/// CPU probe (cpuprobe.rs).
#[cfg(windows)]
pub(crate) fn cpu_view_pages(n: usize, seed: &mut u64) -> Vec<(usize, u64)> {
    let s = state();
    let all: Vec<(usize, u64)> = s
        .views
        .iter()
        .filter(|(_, v)| v.1 & (CPU_CACHED | BOTH_CACHED) != 0)
        .map(|(&v, &(p, _))| (v * PAGE as usize, p))
        .collect();
    if all.is_empty() {
        return vec![];
    }
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            all[(*seed % all.len() as u64) as usize]
        })
        .collect()
}

/// The CPU probe's counts per pool allocation and set of classes ever shown: pages sampled, windows, windows
/// whose first access was a read / a write, pages read at least once, pages read in half their windows or more
/// (at least 4 windows: touched every frame or so), pages only ever written.
#[cfg(windows)]
fn probe_line(s: &State) -> String {
    let seen = super::cpuprobe::seen();
    let mut per: BTreeMap<(u64, u8), [u64; 7]> = BTreeMap::new();
    for (p, c) in &seen {
        let off = p * PAGE;
        let a = s.allocations.range(..=off).next_back().map_or(u64::MAX, |(&a, _)| a);
        let bits = s.pages.get(p).copied().unwrap_or(0);
        let e = per.entry((a, bits)).or_default();
        e[0] += 1;
        e[1] += u64::from(c[0]);
        e[2] += u64::from(c[1]);
        e[3] += u64::from(c[2]);
        e[4] += u64::from(c[1] > 0);
        e[5] += u64::from(c[0] >= 4 && c[1] * 2 >= c[0]);
        e[6] += u64::from(c[1] == 0 && c[2] > 0);
    }
    per.iter()
        .map(|((a, bits), e)| {
            let mb = s.allocations.get(a).map_or(0, |l| l >> 20);
            format!(
                "alloc {mb} MB {}: pages {} windows {} read {} write {}; pages read {} hot {} write-only {}",
                class_name(*bits), e[0], e[1], e[2], e[3], e[4], e[5], e[6]
            )
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

#[cfg(windows)]
fn class_name(bits: u8) -> String {
    let n: Vec<&str> = [(CPU_CACHED, "cpu"), (GPU_ONLY, "gpu"), (WRITE_COMBINED, "wc"), (BOTH_CACHED, "both"), (UNKNOWN, "?")]
        .iter()
        .filter(|(b, _)| bits & b != 0)
        .map(|&(_, n)| n)
        .collect();
    n.join("+")
}

/// "alloc <MB>: <classes> <MB>, ..." per pool allocation, over pages shown at least once.
#[cfg(windows)]
pub(crate) fn line() -> String {
    let s = state();
    let mut per: BTreeMap<u64, BTreeMap<u8, u64>> = BTreeMap::new();
    for (&p, &bits) in &s.pages {
        let off = p * PAGE;
        let a = s.allocations.range(..=off).next_back().map_or(u64::MAX, |(&a, _)| a);
        *per.entry(a).or_default().entry(bits).or_default() += PAGE;
    }
    let name = |bits: u8| -> String {
        let n: Vec<&str> = [(CPU_CACHED, "cpu"), (GPU_ONLY, "gpu"), (WRITE_COMBINED, "wc"), (BOTH_CACHED, "both"), (UNKNOWN, "?")]
            .iter()
            .filter(|(b, _)| bits & b != 0)
            .map(|&(_, n)| n)
            .collect();
        n.join("+")
    };
    let mut now: BTreeMap<u64, BTreeMap<u8, u64>> = BTreeMap::new();
    for (&p, n) in &s.now {
        let off = p * PAGE;
        let a = s.allocations.range(..=off).next_back().map_or(u64::MAX, |(&a, _)| a);
        let bits = (0..5).filter(|&i| n[i] != 0).fold(0u8, |b, i| b | 1 << i);
        *now.entry(a).or_default().entry(bits).or_default() += PAGE;
    }
    let ever = per.iter()
        .map(|(a, m)| {
            let mb = s.allocations.get(a).map_or(0, |l| l >> 20);
            let parts: Vec<String> = m.iter().map(|(&b, &by)| format!("{} {}", name(b), by >> 20)).collect();
            format!("alloc {mb} MB: {}", parts.join(", "))
        })
        .collect::<Vec<_>>()
        .join(" | ");
    let now = now.iter()
        .map(|(a, m)| {
            let mb = s.allocations.get(a).map_or(0, |l| l >> 20);
            let parts: Vec<String> = m.iter().map(|(&b, &by)| format!("{} {}", name(b), by >> 20)).collect();
            format!("alloc {mb} MB: {}", parts.join(", "))
        })
        .collect::<Vec<_>>()
        .join(" | ");
    let mut hle: BTreeMap<(u64, u8), u64> = BTreeMap::new();
    for p in &s.hle {
        let off = p * PAGE;
        let a = s.allocations.range(..=off).next_back().map_or(u64::MAX, |(&a, _)| a);
        *hle.entry((a, s.pages.get(p).copied().unwrap_or(0))).or_default() += PAGE;
    }
    let hle = hle.iter().map(|((a, b), by)| format!("alloc {} MB {}: {}", s.allocations.get(a).map_or(0, |l| l >> 20), class_name(*b), by >> 20)).collect::<Vec<_>>().join(", ");
    #[cfg(windows)]
    let probe = if super::cpuprobe::on() { format!(" || CPU probe: {}", probe_line(&s)) } else { String::new() };
    #[cfg(not(windows))]
    let probe = String::new();
    let dest: Vec<String> = ["cpu", "gpu", "wc", "both", "?", "unmapped"]
        .iter()
        .zip(&COPY_DEST)
        .map(|(n, c)| format!("{n} {}", c.load(std::sync::atomic::Ordering::Relaxed)))
        .collect();
    format!("ever shown: {ever} || shown now: {now} || written by our HLE (MB): {hle} || copy destination pages: {}{probe}", dest.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_follow_the_console_protection() {
        assert_eq!(class(0x801), GPU_ONLY);
        assert_eq!(class(0x4), CPU_CACHED);
        assert_eq!(class(0x2404), WRITE_COMBINED);
        assert_eq!(class(0x2004), BOTH_CACHED);
        assert_eq!(class(0x22004), BOTH_CACHED);
        assert_eq!(class(0x1), UNKNOWN);
    }

    #[test]
    fn cpu_only_ranges_lie_inside_one_cpu_cached_space_236() {
        let mut s = BTreeMap::new();
        s.insert(0x1_410c_0000usize, (0x6_0000_0000usize, class(0x4)));
        s.insert(0x7_410c_0000, (0x6_0000_0000, class(0x801)));
        s.insert(0xe_3920_0000, (0x1000_0000, class(0x4)));
        assert!(cpu_only_in(&s, 0x1_410c_0000, 0x10000));
        assert!(cpu_only_in(&s, 0x7_410b_0000, 0x10000), "ends at the space's end");
        assert!(!cpu_only_in(&s, 0x7_410b_0000, 0x20000), "runs into the GPU-only space");
        assert!(!cpu_only_in(&s, 0x7_410c_0000, 0x10000), "GPU-only");
        assert!(!cpu_only_in(&s, 0x1_0000_0000, 0x10000), "no reservation");
        assert!(!cpu_only_in(&s, 0xd_4110_0000, 0x1_0000_0000), "spans a gap into another CPU-only space");
        assert!(!cpu_only_in(&s, 0x1_410c_0000, 0), "empty");
    }
}
