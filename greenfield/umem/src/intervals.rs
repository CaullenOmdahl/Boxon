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

/// One contiguous Win32 `MEM_RESERVE` placeholder region reported by `VirtualQuery`.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaceholderSpan {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) alloc_base: usize,
}

/// Exact sequence of Win32 placeholder split/coalesce operations needed to carve `[dst, end)`
/// into a single replaceable placeholder (`#546`).
///
/// Order of execution:
/// 1. Run each `(addr, len)` in `&splits[..split_count]` with
///    `VirtualFree(addr, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)`.
/// 2. If `coalesce`, run `VirtualFree(dst, end - dst, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS)`.
/// 3. Replace any tracked placeholders overlapping `[cover_start, cover_end)` with `prefix` and
///    `suffix` (when present).
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlaceholderTakePlan {
    pub(crate) alloc_base: usize,
    pub(crate) cover_start: usize,
    pub(crate) cover_end: usize,
    pub(crate) splits: [(usize, usize); 2],
    pub(crate) split_count: usize,
    pub(crate) coalesce: bool,
    pub(crate) prefix: Option<(usize, usize)>,
    pub(crate) suffix: Option<(usize, usize)>,
}

/// Plans how to isolate `[dst, end)` as a single Win32 placeholder from the contiguous
/// `VirtualQuery` placeholder regions `spans` covering `[dst, end)`.
///
/// INVARIANT (#546): All spans must be contiguous (`spans[i].end == spans[i + 1].start`) and
/// cover `[dst, end)` completely (`spans[0].start <= dst < spans[0].end` and
/// `spans.last().start < end <= spans.last().end`). Note that Windows
/// `VirtualFree(..., MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)` assigns each split placeholder its
/// own `AllocationBase == BaseAddress`, while `MEM_COALESCE_PLACEHOLDERS` merges any contiguous
/// placeholders back into one; callers therefore must NOT reject differing `mbi.AllocationBase`
/// values across split spans.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn plan_placeholder_take(
    dst: usize,
    end: usize,
    spans: &[PlaceholderSpan],
) -> Option<PlaceholderTakePlan> {
    if dst >= end || spans.is_empty() {
        return None;
    }
    let first = spans[0];
    let last = *spans.last()?;
    if first.start >= first.end
        || last.start >= last.end
        || first.start > dst
        || first.end <= dst
        || last.start >= end
        || last.end < end
    {
        return None;
    }
    let alloc_base = first.alloc_base;
    for w in spans.windows(2) {
        if w[0].start >= w[0].end || w[1].start >= w[1].end || w[0].end != w[1].start {
            return None;
        }
    }

    let mut splits = [(0usize, 0usize); 2];
    let mut split_count = 0usize;
    let coalesce = spans.len() > 1;

    if spans.len() == 1 {
        if first.start < dst || end < first.end {
            splits[0] = (dst, end - dst);
            split_count = 1;
        }
    } else {
        if first.start < dst {
            splits[split_count] = (dst, first.end - dst);
            split_count += 1;
        }
        if end < last.end {
            splits[split_count] = (last.start, end - last.start);
            split_count += 1;
        }
    }

    Some(PlaceholderTakePlan {
        alloc_base,
        cover_start: first.start,
        cover_end: last.end,
        splits,
        split_count,
        coalesce,
        prefix: (first.start < dst).then_some((first.start, dst)),
        suffix: (end < last.end).then_some((end, last.end)),
    })
}

#[cfg(test)]
mod tests {
    use super::{PlaceholderSpan, PlaceholderTakePlan, plan_placeholder_take};

    #[test]
    fn placeholder_plan_handles_single_and_multi_span_coalesce_546() {
        let base = 0x1_0000_0000usize;
        let g = 0x1_0000usize;

        // Exact single placeholder: no split, no coalesce.
        let exact = plan_placeholder_take(
            base,
            base + g,
            &[PlaceholderSpan { start: base, end: base + g, alloc_base: base }],
        )
        .expect("exact single placeholder");
        assert_eq!(
            exact,
            PlaceholderTakePlan {
                alloc_base: base,
                cover_start: base,
                cover_end: base + g,
                splits: [(0, 0), (0, 0)],
                split_count: 0,
                coalesce: false,
                prefix: None,
                suffix: None,
            }
        );

        // Interior slice of one large placeholder: one split, prefix + suffix kept.
        let inner = plan_placeholder_take(
            base + g,
            base + 3 * g,
            &[PlaceholderSpan { start: base, end: base + 4 * g, alloc_base: base }],
        )
        .expect("interior slice of single placeholder");
        assert_eq!(inner.split_count, 1);
        assert_eq!(inner.splits[0], (base + g, 2 * g));
        assert!(!inner.coalesce);
        assert_eq!(inner.prefix, Some((base, base + g)));
        assert_eq!(inner.suffix, Some((base + 3 * g, base + 4 * g)));

        // Shattered 64 KiB fragments covering the exact target run (the #546 boot crash shape):
        // note Windows assigns each split fragment `AllocationBase == BaseAddress`; zero splits,
        // one MEM_COALESCE_PLACEHOLDERS call.
        let shattered: Vec<PlaceholderSpan> = (0..4)
            .map(|i| PlaceholderSpan {
                start: base + i * g,
                end: base + (i + 1) * g,
                alloc_base: base + i * g,
            })
            .collect();
        let coal = plan_placeholder_take(base, base + 4 * g, &shattered)
            .expect("exact shattered multi-placeholder span");
        assert_eq!(coal.split_count, 0);
        assert!(coal.coalesce);
        assert_eq!(coal.prefix, None);
        assert_eq!(coal.suffix, None);

        // Partial overlap across two wider adjacent placeholders: split both edges, then coalesce.
        let partial = plan_placeholder_take(
            base + g,
            base + 3 * g,
            &[
                PlaceholderSpan { start: base, end: base + 2 * g, alloc_base: base },
                PlaceholderSpan { start: base + 2 * g, end: base + 4 * g, alloc_base: base + 2 * g },
            ],
        )
        .expect("partial overlap across two placeholders");
        assert_eq!(partial.split_count, 2);
        assert_eq!(partial.splits, [(base + g, g), (base + 2 * g, g)]);
        assert!(partial.coalesce);
        assert_eq!(partial.prefix, Some((base, base + g)));
        assert_eq!(partial.suffix, Some((base + 3 * g, base + 4 * g)));
    }

    #[test]
    fn placeholder_plan_rejects_gaps_and_short_coverage_546() {
        let base = 0x1_0000_0000usize;
        let g = 0x1_0000usize;

        // Non-contiguous gap between spans.
        assert!(plan_placeholder_take(
            base,
            base + 3 * g,
            &[
                PlaceholderSpan { start: base, end: base + g, alloc_base: base },
                PlaceholderSpan { start: base + 2 * g, end: base + 3 * g, alloc_base: base + 2 * g },
            ],
        )
        .is_none());

        // Incomplete coverage (short end).
        assert!(plan_placeholder_take(
            base,
            base + 2 * g,
            &[PlaceholderSpan { start: base, end: base + g, alloc_base: base }],
        )
        .is_none());

        // Empty range or empty spans.
        assert!(plan_placeholder_take(base, base, &[PlaceholderSpan { start: base, end: base + g, alloc_base: base }]).is_none());
        assert!(plan_placeholder_take(base, base + g, &[]).is_none());
    }
}
