//! Pure interval math, batch round splitting, and view/unmap coalescing helpers.
//!
//! Stateless / read-only over `&State` (used by `mapping` and `pool`): no locks are acquired and no
//! Vulkan or OS syscalls are issued here. Given a slice of pool batch ops, `split_cpu_batch_rounds`
//! partitions them into conflict-free rounds, and the coalescing/interval helpers merge adjacent
//! `mmap` / `map_none` ranges and subtract covered unmaps before syscalls run outside `Memory::state`.

use crate::os::OsHandle;
use crate::{Kind, Pool, State};

/// One round of disjoint unviews followed by disjoint views within a pool batch.
#[derive(Default)]
pub(crate) struct CpuRound {
    pub(crate) unviews: Vec<(usize, usize)>,
    pub(crate) views: Vec<(u64, u64, usize)>,
    view_ranges: Vec<(usize, usize)>,
}

pub(crate) fn intervals_overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Splits `ops` into sequential rounds where each round runs disjoint `unviews` followed by
/// disjoint `views`, starting a new round only when an op overlaps an earlier `view` in the
/// current round.
pub(crate) fn split_cpu_batch_rounds(ops: &[(u64, u64, usize, Option<Kind>)]) -> Vec<CpuRound> {
    let mut rounds = Vec::new();
    let mut cur = CpuRound::default();
    for &(offset, len, at, _) in ops {
        let range = (at, at + len as usize);
        if cur.view_ranges.iter().any(|&vr| intervals_overlap(vr, range)) {
            merge_ranges(&mut cur.unviews);
            cur.views.sort_unstable_by_key(|v| v.2);
            rounds.push(cur);
            cur = CpuRound::default();
        }
        if offset == u64::MAX {
            cur.unviews.push(range);
        } else {
            cur.views.push((offset, len, at));
            cur.view_ranges.push(range);
        }
    }
    if !cur.unviews.is_empty() || !cur.views.is_empty() {
        merge_ranges(&mut cur.unviews);
        cur.views.sort_unstable_by_key(|v| v.2);
        rounds.push(cur);
    }
    rounds
}

/// Sorts and merges overlapping or touching `[start, end)` intervals in place.
pub(crate) fn merge_ranges(ranges: &mut Vec<(usize, usize)>) {
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable();
    let mut write = 0usize;
    for i in 1..ranges.len() {
        let next = ranges[i];
        if next.0 <= ranges[write].1 {
            ranges[write].1 = ranges[write].1.max(next.1);
        } else {
            write += 1;
            ranges[write] = next;
        }
    }
    ranges.truncate(write + 1);
}

/// Sorts and merges overlapping or touching `(start, len)` intervals in place.
pub(crate) fn merge_u64_ranges(ranges: &mut Vec<(usize, u64)>) {
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable_by_key(|&(a, _)| a);
    let mut write = 0usize;
    for i in 1..ranges.len() {
        let (na, nl) = ranges[i];
        let end = ranges[write].0 + ranges[write].1 as usize;
        if na <= end {
            let new_end = end.max(na + nl as usize);
            ranges[write].1 = (new_end - ranges[write].0) as u64;
        } else {
            write += 1;
            ranges[write] = (na, nl);
        }
    }
    ranges.truncate(write + 1);
}

/// Filters `removed` to CPU-mapped pieces (`cpu == true`) and merges contiguous ranges.
pub(crate) fn coalesce_unmap_ranges(removed: &[(usize, u64, bool)]) -> Vec<(usize, u64)> {
    let mut out: Vec<(usize, u64)> = removed.iter().filter(|r| r.2).map(|&(a, l, _)| (a, l)).collect();
    merge_u64_ranges(&mut out);
    out
}

/// Expands `views` across `cs`-sized pool chunks and coalesces adjacent pieces contiguous in
/// `(dst, chunk, chunk_off)`.
pub(crate) fn expand_and_coalesce_pieces(
    st: &State,
    pool: Pool,
    cs: u64,
    views: &[(u64, u64, usize)],
    need_handle: bool,
) -> Vec<(usize, u64, u32, u64, OsHandle)> {
    let mut pieces = Vec::with_capacity(views.len());
    let p = &st.pools[&pool.0];
    for &(offset, len, at) in views {
        let mut lo = offset;
        while lo < offset + len {
            let idx = (lo / cs) as usize;
            let hi = (offset + len).min((idx as u64 + 1) * cs);
            let chunk = p.backing[idx].expect("pool chunk backed above").0;
            let handle = if need_handle { st.chunks[&chunk].handle.clone() } else { OsHandle::dummy() };
            pieces.push((at + (lo - offset) as usize, hi - lo, chunk, lo - idx as u64 * cs, handle));
            lo = hi;
        }
    }
    coalesce_cpu_pieces(&mut pieces);
    pieces
}

/// Coalesces adjacent same-chunk view pieces `(dst, len, chunk, chunk_off, handle)` sorted by `dst`.
pub(crate) fn coalesce_cpu_pieces(pieces: &mut Vec<(usize, u64, u32, u64, OsHandle)>) {
    if pieces.len() <= 1 {
        return;
    }
    pieces.sort_unstable_by_key(|p| p.0);
    let mut write = 0usize;
    for i in 1..pieces.len() {
        let (ndst, nlen, nchunk, noff) = (pieces[i].0, pieces[i].1, pieces[i].2, pieces[i].3);
        let prev = &mut pieces[write];
        if prev.0 + prev.1 as usize == ndst && prev.2 == nchunk && prev.3 + prev.1 == noff {
            prev.1 += nlen;
        } else {
            write += 1;
            pieces.swap(write, i);
        }
    }
    pieces.truncate(write + 1);
}

/// Returns the sub-intervals of sorted/disjoint `base` not covered by sorted/disjoint `sub`.
pub(crate) fn subtract_intervals(base: &[(usize, u64)], sub: &[(usize, usize)]) -> Vec<(usize, u64)> {
    if base.is_empty() || sub.is_empty() {
        return base.to_vec();
    }
    let mut out = Vec::with_capacity(base.len());
    let mut si = 0usize;
    for &(ba, bl) in base {
        let mut cur = ba;
        let end = ba + bl as usize;
        while si < sub.len() && sub[si].1 <= cur {
            si += 1;
        }
        let mut j = si;
        while j < sub.len() && sub[j].0 < end {
            if sub[j].0 > cur {
                out.push((cur, (sub[j].0 - cur) as u64));
            }
            cur = cur.max(sub[j].1);
            if cur >= end {
                break;
            }
            j += 1;
        }
        if cur < end {
            out.push((cur, (end - cur) as u64));
        }
    }
    out
}

/// Returns the intersection of `base` intervals with `target = (start, end)`.
pub(crate) fn intersect_intervals(base: &[(usize, u64)], target: (usize, usize)) -> Vec<(usize, u64)> {
    let mut out = Vec::new();
    for &(ba, bl) in base {
        let lo = ba.max(target.0);
        let hi = (ba + bl as usize).min(target.1);
        if lo < hi {
            out.push((lo, (hi - lo) as u64));
        }
    }
    out
}
