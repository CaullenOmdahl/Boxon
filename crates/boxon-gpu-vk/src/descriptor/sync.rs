//! Heap sync: the records the title copies into its shader-visible heaps as bytes (no
//! descriptor method sees those copies), found through the heaps' write watch and sent to the
//! heap's sink (the host heap on the D3D12 path, `sent::SentSlots` standalone) before a
//! submission goes to the queue. Split from descriptor.rs; the module is Windows only.

use super::*;

/// Whether [`sync_heaps`] is done (`BOXON_HEAP_SYNC=0`: not).
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::enabled_unless_zero("BOXON_HEAP_SYNC"))
}

/// Where [`sync_heaps`] sends what it finds of a heap: vkback, through the heap's
/// [`sent::SentSlots`].
#[derive(Clone, Copy)]
struct Sink<'a>(&'a sent::SentSlots);

impl<'a> Sink<'a> {
    fn of(heap: &'a Heap) -> Option<Self> {
        heap.sent.as_ref().map(Sink)
    }

    fn count(self) -> u32 {
        self.0.count()
    }

    fn copied_begin(self, step: usize) -> super::copied::Copied<'a> {
        self.0.copied_begin(step)
    }

    fn first_look(self) -> bool {
        self.0.first_look()
    }

    fn was_sent(self, index: u32) -> bool {
        self.0.was_sent(index)
    }

    /// Batch of slots `[indices]` starting at `start`: appended into `out`.
    fn take_batch(self, start: u64, step: u64, indices: &[u32], out: &mut Vec<(u64, u64, [u32; 3])>) {
        self.0.send_batch(start, step, indices, out);
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream counts 1,300 to 14,400 such slots a frame in complex workloads,
/// against a few hundred views made by calls; without it those slots stayed
/// null in vkback, or went on showing what they showed before.
/// `BOXON_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
pub(crate) fn sync_heaps() {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut job_ns = [0u64; 3];
    let mut short = 0u64;
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(sink), Some(written), Some(step)) = (Sink::of(heap), &heap.written, increment(heap.desc.kind)) else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(sink.count());
        let (pages_a_job, _records_a_job) = sync_jobs();
        // Ranges of the heap to look at, and whether a range is one the
        // fallback of renderer port #2 looks at whole. Fallback pages run in a
        // separate pass after marked runs so `copied.seen` is updated first and
        // worker threads never race on overlapping slots.
        let mut parts: Vec<(usize, usize, bool)> = Vec::new();
        let mut fallback_parts: Vec<(usize, usize, bool)> = Vec::new();
        let port = crate::port_descriptors::adopted(start);
        if port {
            // Renderer port #2: the slots the title's patched stores and our
            // calls marked, in place of the changed pages; and a few of the
            // pages the watch says were written, looked at whole.
            let phase = crate::timeline::span("the heaps' records: the marks taken (renderer port 2)");
            for (first, n) in crate::port_descriptors::take(start).unwrap_or_default() {
                let from = start as usize + first as usize * step as usize;
                parts.push((from, from + n as usize * step as usize, false));
            }
            phase.end();
            if crate::port_descriptors::ask_due(frame) {
                let began = std::time::Instant::now();
                let phase = crate::timeline::span("the heaps' records: asking (renderer port 2's fallback)");
                let taken = written.take(start as usize, end as usize);
                phase.end();
                spent[0] += since(began);
                crate::port_descriptors::asked(&taken);
            }
            for page in crate::port_descriptors::to_check(frame) {
                fallback_parts.push((page.max(start as usize), (page + crate::watch::PAGE).min(end as usize), true));
            }
        } else {
            let began = std::time::Instant::now();
            let phase = crate::timeline::span("the heaps' records: asking");
            let taken = written.take(start as usize, end as usize);
            phase.end();
            spent[0] += since(began);
            for (range_from, range_end) in taken {
                let mut page = range_from & !(crate::watch::PAGE - 1);
                while page < range_end {
                    parts.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end), false));
                    page += crate::watch::PAGE;
                }
            }
        }
        // Standalone, a heap's first round: all of it (`SentSlots::first_look`), in place of what
        // was taken above (the parts must not overlap).
        if sink.first_look() {
            parts.clear();
            fallback_parts.clear();
            let mut page = start as usize;
            while page < end as usize {
                let next = (page & !(crate::watch::PAGE - 1)) + crate::watch::PAGE;
                parts.push((page, next.min(end as usize), false));
                page = next;
            }
        }
        // The marks' runs are short: more of them a job. Split overly large coalesced spans so 4K
        // descriptor bursts fan out across all `spread` workers cleanly.
        const MAX_SYNC_RANGE_BYTES: usize = 128 * 1024;
        coalesce_parts(&mut parts);
        split_large_parts(&mut parts, MAX_SYNC_RANGE_BYTES, step as usize);
        split_large_parts(&mut fallback_parts, MAX_SYNC_RANGE_BYTES, step as usize);
        let pages_a_job = if port { pages_a_job.max(parts.len() / 48).max(1) } else { pages_a_job.max(1) };
        static LOOSE_POOL: std::sync::Mutex<Vec<Vec<(u64, u64, [u32; 3])>>> = std::sync::Mutex::new(Vec::new());
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = sink.copied_begin(step as usize);
        let samplers = heap.samplers();
        // A changed page's records are read where they are, each once, and compared
        // with the ones last seen as they are read, 32 bytes at a time (records of
        // another size, or without `safecopy`: into a copy of the page first, then
        // compared).
        //
        // The copy and the compare were each a pass over all of the page: 7.4 and
        // 5.3 ms a frame of the six threads for 35 MB (run heapsync-ab1). A page
        // the title unmaps meanwhile fails where the copy failed; the records
        // before the place are taken as they were read. Run heapsync-ab2 closed
        // the in-place sync switch: the pass 12.7 ms a frame against 15.7-16.2,
        // the copy and compare 7.4 ms of its threads against 13.3, the submitting
        // thread's wait for it 2.0 ms against 2.2-2.6; the picture the same.
        let in_place = step == 32 && crate::safecopy::on();
        #[derive(Default)]
        struct SyncScratch {
            page_bytes: Vec<u8>,
            changed: Vec<u32>,
            bits: Vec<u64>,
            make: Vec<u32>,
        }
        thread_local! {
            static SYNC_SCRATCH: std::cell::RefCell<SyncScratch> = std::cell::RefCell::new(SyncScratch::default());
        }
        let run_pass = |work: &[(usize, usize, bool)], chunk_size: usize| -> Vec<std::sync::Mutex<SyncPart>> {
            let total_bytes: usize = work.iter().map(|&(f, t, _)| t - f).sum();
            let chunk_size = if total_bytes < 16 * 1024 { work.len().max(1) } else { chunk_size.max(1) };
            let n_jobs = work.len().div_ceil(chunk_size);
            let mut pooled = LOOSE_POOL.lock().unwrap_or_else(|e| e.into_inner());
            let found: Vec<std::sync::Mutex<SyncPart>> = (0..n_jobs)
                .map(|_| {
                    let mut p = SyncPart::default();
                    if let Some(mut v) = pooled.pop() {
                        v.clear();
                        p.loose = v;
                    }
                    std::sync::Mutex::new(p)
                })
                .collect();
            drop(pooled);
            crate::spread::each_view(true, found.len(), &|n| {
                SYNC_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let SyncScratch { page_bytes, changed, bits, make } = &mut *sc;
                changed.clear();
                make.clear();
                if make.capacity() < 256 {
                    make.reserve(256);
                }
                let mut guard = found[n].lock().unwrap_or_else(|e| e.into_inner());
                let out = &mut *guard;
                let chunk_start = std::time::Instant::now();
                for &(from, to, check) in work.chunks(chunk_size).nth(n).unwrap_or_default() {
                    let checking = check.then(std::time::Instant::now);
                    let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                    // A record that straddles the range's ends is left
                    // to the range that holds its first byte.
                    let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                    let lead = (start + first * step) as usize;
                    let prev_changed = changed.len();
                    let count = if in_place {
                        // Read where they are, each record once, and compared
                        // as it is read (`host::Copied::changes_in_place`).
                        let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                        // SAFETY: as below; title memory is read by a copy that
                        // fails where a page is not there.
                        let whole = unsafe { copied.changes_in_place(first as u32, lead as *const u8, count as usize, bits, changed) };
                        // (A run of marked slots is no page; nor does it ask the guards.)
                        if !port || check {
                            out.pages += 1;
                            out.views += u64::from(crate::watch::guarded(from, to));
                        }
                        out.bytes += (to - from) as u64;
                        out.looked += count;
                        out.short += u64::from(!whole);
                        count
                    } else {
                        // The page's records are read through the kernel, into a
                        // copy: a page the title unmaps meanwhile fails the read
                        // where 2,048 reads in place would fault.
                        let at = std::time::Instant::now();
                        page_bytes.resize(to - from, 0);
                        if !crate::safecopy::read_into(from as *const u8, page_bytes) {
                            continue;
                        }
                        out.ns[0] += since(at);
                        out.pages += 1;
                        out.views += u64::from(crate::watch::guarded(from, to));
                        out.bytes += (to - from) as u64;
                        let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
                            continue;
                        };
                        let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                        out.looked += count;
                        // Only the records that are not the ones last seen
                        // there (`host::Copied::changes`).
                        // SAFETY: the parts are ranges of the heap apart from one
                        // another, and only records that lie whole in one are its.
                        unsafe { copied.changes(first as u32, &records[..(count * step) as usize], changed) };
                        count
                    };
                    if port {
                        sink.0.take_mirrored_in_range(first as u32, count as usize, changed, prev_changed);
                    }
                    if check || !port {
                        // INVARIANT (#181): Workers mutate disjoint `[first, first + count)` ranges
                        // of `Copied` concurrently; never slice `[0, mirrored_count)` across sibling
                        // threads, and preserve `SentSlots` stripe locks in `send_batch`.
                        let part_seen_now = unsafe { copied.seen(first as u32, count as usize) };
                        for &index in &changed[prev_changed..] {
                            let Some(local) = index.checked_sub(first as u32) else {
                                continue;
                            };
                            let off = local as usize * step as usize;
                            let words = part_seen_now
                                .get(off..off + 12)
                                .map_or([0u32; 3], |b| {
                                    [
                                        u32::from_le_bytes(b[0..4].try_into().unwrap()),
                                        u32::from_le_bytes(b[4..8].try_into().unwrap()),
                                        u32::from_le_bytes(b[8..12].try_into().unwrap()),
                                    ]
                                });
                            let is_view = super::plausible_view_words(words);
                            if check {
                                crate::port_descriptors::missed(index, start + u64::from(index) * step, !samplers && is_view, false);
                            } else if !samplers && is_view {
                                crate::port_descriptors::observe_view_write(start + u64::from(index) * step);
                            }
                            if !port && (is_view || sink.was_sent(index)) {
                                make.push(index);
                            }
                        }
                    }
                    if let Some(began) = checking {
                        crate::port_descriptors::CHECKED[4].fetch_add(since(began), Relaxed);
                    }
                }
                let emit_at = std::time::Instant::now();
                let before_emit = emit_at.duration_since(chunk_start).as_nanos() as u64;
                if port {
                    sink.0.send_batch(start, step, changed, &mut out.loose);
                    out.mirrored = out.loose.len() as u64;
                } else {
                    out.mirrored = make.len() as u64;
                    if !make.is_empty() {
                        sink.take_batch(start, step, make, &mut out.loose);
                    }
                }
                out.ns[1] = before_emit.saturating_sub(out.ns[0]);
                out.ns[2] = since(emit_at);
                });
            });
            found
        };
        let phase = crate::timeline::span("the heaps' records: pages read and compared");
        let mut found = if !parts.is_empty() {
            run_pass(&parts, pages_a_job)
        } else {
            Vec::new()
        };
        if !fallback_parts.is_empty() {
            let fb_chunk = pages_a_job.min(fallback_parts.len()).max(1);
            found.extend(run_pass(&fallback_parts, fb_chunk));
        }
        phase.end();
        drop(copied);
        let mut loose_chunks: Vec<Vec<(u64, u64, [u32; 3])>> = Vec::with_capacity(found.len());
        let mut empty_vecs: Vec<Vec<(u64, u64, [u32; 3])>> = Vec::new();
        for part in found {
            let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            short += part.short;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += part.mirrored;
            wait.append(&mut part.wait);
            if !part.loose.is_empty() {
                loose_chunks.push(part.loose);
            } else if part.loose.capacity() > 0 {
                empty_vecs.push(part.loose);
            }
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
            for (ns, n) in job_ns.iter_mut().zip(part.ns) {
                *ns += n;
            }
        }
        crate::record::extend_loose(&loose_chunks);
        let mut pooled = LOOSE_POOL.lock().unwrap_or_else(|e| e.into_inner());
        for mut v in loose_chunks.into_iter().chain(empty_vecs) {
            if pooled.len() >= 64 {
                break;
            }
            v.clear();
            pooled.push(v);
        }
        drop(pooled);
        spent[1] += since(began);
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    crate::FRAME_SYNC_US.fetch_add(micros, Relaxed);
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNC_JOBS_NS.iter().zip(job_ns) {
        count.fetch_add(n, Relaxed);
    }
    SYNC_SHORT.fetch_add(short, Relaxed);
}

/// Pages [`sync_heaps`] read in place of which a part could not be read,
/// since the last frame line.
static SYNC_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Of [`sync_heaps`]'s page jobs since the last frame line, on all threads:
/// nanoseconds reading pages, comparing them with what was last seen, and
/// sorting out the records that changed.
static SYNC_JOBS_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Pages and records [`sync_heaps`] gives a thread at a time
/// (`BOXON_SYNC_FINE=1`: [`SYNC_PAGES_FINE`] and [`SYNC_AT_A_TIME_FINE`];
/// otherwise [`SYNC_PAGES`] and [`SYNC_AT_A_TIME`], as before).
///
/// A round for a submission finds a dozen pages or so: by eight a job that
/// was two jobs, on two of the six threads, while the submission waited
/// for the round (2 to 3.4 ms at a time, run city4).
fn sync_jobs() -> (usize, usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(feature = "diagnostics")]
    let picked = crate::ab::pick("BOXON_SYNC_FINE");
    #[cfg(not(feature = "diagnostics"))]
    let picked = None;
    let fine = picked.unwrap_or_else(|| *ON.get_or_init(|| boxon_core::env::var_os("BOXON_SYNC_FINE").is_some_and(|v| v != "0")));
    if fine { (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE) } else { (SYNC_PAGES, SYNC_AT_A_TIME) }
}

const SYNC_PAGES_FINE: usize = 2;

const SYNC_AT_A_TIME_FINE: usize = 64;

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    mirrored: u64,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// Nanoseconds reading, comparing, sorting out ([`SYNC_JOBS_NS`]).
    ns: [u64; 3],
    /// Pages read in place not all there ([`SYNC_SHORT`]).
    short: u64,
    /// Loose slots produced by this worker, merged in order after `each_view`.
    loose: Vec<(u64, u64, [u32; 3])>,
}

/// Pages [`sync_heaps`] gives a thread at a time.
const SYNC_PAGES: usize = 4;

/// Records [`sync_heaps`] gives a thread at a time.
const SYNC_AT_A_TIME: usize = 256;

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
pub(crate) fn sync_line(frames: f64) {
    #[cfg(feature = "vklive")]
    sent::line(frames);
    crate::port_descriptors::line(frames);
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let jobs = [0, 1, 2].map(|i| SYNC_JOBS_NS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / frames);
    let short = SYNC_SHORT.swap(0, std::sync::atomic::Ordering::Relaxed);
    if pages == 0 {
        return;
    }
    tracing::info!(
        "the heaps' records' jobs per frame (BOXON_SYNC_FINE={}): on all threads {:.2} ms reading pages, \
         {:.2} comparing (in place: reading too), {:.2} sorting out; {} pages read in place not all there",
        u8::from(sync_jobs().0 == SYNC_PAGES_FINE),
        jobs[0],
        jobs[1],
        jobs[2],
        short
    );
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (BOXON_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
pub(super) fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// Coalesces overlapping or adjacent byte ranges with matching `check` flag so `sync_heaps`
/// never scans or emits duplicate slots for overlapping watch/mark regions.
fn coalesce_parts(parts: &mut Vec<(usize, usize, bool)>) {
    if parts.len() <= 1 {
        return;
    }
    if !parts.windows(2).all(|w| w[0].0 <= w[1].0) {
        parts.sort_unstable_by_key(|p| (p.0, p.1));
    }
    let mut write = 0usize;
    for i in 0..parts.len() {
        let cur = parts[i];
        if cur.0 >= cur.1 {
            continue;
        }
        if write > 0 {
            let prev = &mut parts[write - 1];
            if prev.2 == cur.2 && cur.0 <= prev.1 {
                prev.1 = prev.1.max(cur.1);
                continue;
            }
        }
        parts[write] = cur;
        write += 1;
    }
    parts.truncate(write);
}

/// Splits any coalesced `(from, to, check)` span larger than `max_bytes` into `step`-aligned
/// chunks so large contiguous dirty ranges parallelize evenly across worker threads.
fn split_large_parts(parts: &mut Vec<(usize, usize, bool)>, max_bytes: usize, step: usize) {
    let chunk = max_bytes.max(step).next_multiple_of(step.max(1));
    if !parts.iter().any(|&(from, to, _)| to.saturating_sub(from) > chunk) {
        return;
    }
    let mut out = Vec::with_capacity(parts.len() + 8);
    for &(from, to, check) in parts.iter() {
        let mut cur = from;
        while cur < to {
            let next = cur.saturating_add(chunk).min(to);
            out.push((cur, next, check));
            cur = next;
        }
    }
    *parts = out;
}

#[cfg(test)]
mod tests {
    use super::{coalesce_parts, split_large_parts};

    #[test]
    fn coalesce_parts_merges_adjacent_and_overlapping_runs() {
        let mut p = vec![(200, 264, false), (100, 164, false), (132, 200, false), (300, 332, true)];
        coalesce_parts(&mut p);
        assert_eq!(p, vec![(100, 264, false), (300, 332, true)]);
    }

    #[test]
    fn split_large_parts_partitions_large_dirty_span_evenly() {
        const CHUNK: usize = 128 * 1024;
        let base = 0x1_0000_0000usize;
        let mut p = vec![(base, base + 1024 * 1024, false), (base + 2 * 1024 * 1024, base + 2 * 1024 * 1024 + 4096, true)];
        split_large_parts(&mut p, CHUNK, 32);
        assert_eq!(p.len(), 9);
        for w in p[..8].windows(2) {
            assert_eq!(w[0].1, w[1].0);
            assert_eq!(w[0].1 - w[0].0, CHUNK);
        }
        assert_eq!(p[0], (base, base + CHUNK, false));
        assert_eq!(p[7], (base + 7 * CHUNK, base + 1024 * 1024, false));
        assert_eq!(p[8], (base + 2 * 1024 * 1024, base + 2 * 1024 * 1024 + 4096, true));
    }
}
