//! Lazily backed physical page pools (`Pool`) and single/batched pool view operations on [`Memory`].
//!
//! A [`Pool`] reserves a virtual block id with `chunk_size`-aligned slots backed on demand on the
//! first `pool_view*` or `pool_view_*_batch` covering each slot. Missing chunks are allocated
//! outside `Memory::state` (`make_pool_chunks`, spilling `Vram` to `GttWriteCombined` when full)
//! and entered under the lock once ready; duplicate chunks allocated concurrently are freed unused.
//!
//! Batched operations (`pool_view_gpu_only_batch`, `pool_view_cpu_batch`) acquire `Memory::state`
//! once per round, coalesce contiguous pieces via [`crate::intervals`], perform CPU `mmap` /
//! `map_none` syscalls outside the lock under a `Claim`, and update `Lookup` + `run` chains in O(K).
//!
//! Which views are bound in a sparse window (`Mapping::gpu`): every view a shader can reach. Not bound:
//! views in the title's CPU-only view spaces (#236) and views in the caller's own host range, its window
//! over the pool (#260). Their lookup records name the chunk's own buffer, so GPU copies still reach them.

use crate::intervals::{
    coalesce_unmap_ranges, expand_and_coalesce_pieces, intersect_intervals, merge_ranges,
    merge_u64_ranges, split_cpu_batch_rounds, subtract_intervals, CpuRound,
};
use crate::lookup::PAGE;
use crate::mapping::Guard;
use crate::os;
use crate::{BlockState, Error, Kind, Memory, Pool, PoolState, Prot, RawChunk, Result, State};
use std::collections::BTreeSet;
use std::sync::atomic::Ordering::Relaxed;

impl Memory {
    /// A physical page pool of `size` bytes of `kind`, backed on demand in
    /// `chunk_size` buffer objects (e.g. 2-64 MiB) the first time a view
    /// shows them. Nothing is allocated here.
    pub fn create_pool(&self, kind: Kind, size: u64, chunk_size: u64) -> Result<Pool> {
        if size == 0 || chunk_size == 0 || !chunk_size.is_multiple_of(PAGE) || chunk_size > self.max_bo || !size.is_multiple_of(chunk_size) {
            return Err(Error::Invalid("pool size must be a multiple of a 4 KiB-aligned chunk size <= max_bo"));
        }
        let mut st = self.lock_state();
        let block = st.next_block;
        st.next_block += 1;
        st.blocks.insert(block, BlockState { kind, extents: Vec::new(), mappings: BTreeSet::new() });
        let id = block;
        st.pools.insert(id, PoolState { block, kind, size, chunk_size, backing: vec![None; (size / chunk_size) as usize] });
        Ok(Pool(id))
    }

    /// Show `[offset, offset+len)` of the pool at `at`. Chunks not yet backed
    /// are allocated now, in the pool's kind (spilling VRAM to GTT write-combined
    /// when full; the kind is recorded per chunk, see `pool_chunk_kind`).
    ///
    /// The allocation runs without the state lock: the missing chunks are made (`make_chunk`,
    /// ~0.7 ms each), then the lock is taken again and they are entered where the backing is
    /// still missing. A chunk another caller backed meanwhile is freed unused. *Why:* in the
    /// streaming phase `vk new_chunk` was 1,177 of the 1,438 ms per 5 s the lock was held in
    /// pool_view, and the title's mapping threads waited 934 ms at this lock (stream4 m1-old).
    pub fn pool_view(&self, pool: Pool, offset: u64, len: u64, at: usize) -> Result<()> {
        self.pool_view_as(pool, offset, len, at, None)
    }

    /// [`Self::pool_view_as`] for the GPU alone: the range is bound in the title window, nothing is
    /// mapped for the CPU (whatever reservation the caller has there stays). For views in the title's
    /// GPU-only view spaces (console protection 0x800: no CPU access on the console either, boxon-hle
    /// viewspace.rs): each CPU view was an mmap now and a map_none at its unview, ~5-15k a second during
    /// streaming. Our own writers reach such pages through the pool window; a CPU read
    /// of one goes through [`Self::read_backing`].
    pub fn pool_view_gpu_only(&self, pool: Pool, offset: u64, len: u64, at: usize, want: Option<Kind>) -> Result<()> {
        self.pool_view_with(pool, offset, len, at, want, (false, true))
    }

    /// [`Self::pool_view_as`] for the CPU alone (#236): the range is mapped for the CPU and **not bound** in the
    /// title window. For views in the title's CPU-only view spaces (console protection without a GPU bit, boxon-hle
    /// viewspace.rs `CPU_CACHED`): the console's GPU cannot address them, so a window bind there only costs a sparse
    /// bind now and an unbind at the unview (42% of the cutscene's sparse ops on the outside save). The lookup's
    /// records name the chunk's own buffer, so a GPU address handed out for such a range still reaches its bytes.
    pub fn pool_view_cpu_only(&self, pool: Pool, offset: u64, len: u64, at: usize, want: Option<Kind>) -> Result<()> {
        self.pool_view_with(pool, offset, len, at, want, (true, false))
    }

    /// [`Self::pool_view`], with the kind for the chunks this view backs (`None`: the pool's kind). The caller
    /// knows how the title reaches the pages through this view (boxon-hle viewspace.rs: a GPU-only or
    /// write-combined view space asks for VRAM, a cached CPU one for GTT cached); a chunk keeps the kind it
    /// was first backed in. VRAM spills to GTT write-combined when full, as for the pool's own kind.
    pub fn pool_view_as(&self, pool: Pool, offset: u64, len: u64, at: usize, want: Option<Kind>) -> Result<()> {
        self.pool_view_with(pool, offset, len, at, want, (true, true))
    }

    /// `cpu`: mapped for the CPU; `gpu`: bound in the title window (at least one of them).
    fn pool_view_with(&self, pool: Pool, offset: u64, len: u64, at: usize, want: Option<Kind>, (cpu, gpu): (bool, bool)) -> Result<()> {
        debug_assert!(cpu || gpu);
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        Self::check_range(at, len)?;
        if cpu {
            os::check_cpu_view_range(at, len, offset)?;
            if !self.supports_host_alias() {
                return Err(Error::Invalid("host CPU view aliasing unsupported by Vulkan driver"));
            }
        }
        // Chunks made outside the lock for this view: (pool chunk index, objects, kind got).
        let mut made: Vec<(usize, RawChunk, Kind)> = Vec::new();
        let result = loop {
            let st = self.lock_state();
            let mut st = self.wait_for(st, |st| st.range_free(at, at + len as usize));
            let held = crate::span!("held pool_view");
            // INVARIANT (#260): a CPU view in the caller's own host range is not bound (see `pool_view_cpu_batch`).
            let gpu = gpu && !(cpu && st.in_host(at, len));
            let Some(p) = st.pools.get(&pool.0) else { break Err(Error::UnknownBlock) };
            let (size, cs, block, kind) = (p.size, p.chunk_size, p.block, want.unwrap_or(p.kind));
            if !offset.is_multiple_of(PAGE) || offset.checked_add(len).is_none_or(|e| e > size) {
                break Err(Error::Invalid("pool view outside pool / unaligned offset"));
            }
            let (first, last) = ((offset / cs) as usize, ((offset + len - 1) / cs) as usize);
            if (first..=last).any(|i| st.pools[&pool.0].backing[i].is_none() && !made.iter().any(|m| m.0 == i)) {
                let missing: Vec<usize> = (first..=last)
                    .filter(|&i| st.pools[&pool.0].backing[i].is_none() && !made.iter().any(|m| m.0 == i))
                    .collect();
                drop(held);
                drop(st);
                match unsafe { self.make_pool_chunks(&missing, kind, cs) } {
                    Ok(mut m) => { made.append(&mut m); continue; }
                    Err(e) => break Err(e),
                }
            }
            for (idx, raw, got) in std::mem::take(&mut made) {
                if st.pools[&pool.0].backing[idx].is_some() {
                    // Backed by another caller while this one allocated: never named, freed as is.
                    unsafe { self.free_raw_chunk(raw) };
                    continue;
                }
                let c = self.enter_chunk(&mut st, got, cs, true, raw);
                if got != kind {
                    st.stats.spills += 1;
                }
                st.chunks.get_mut(&c).unwrap().free.alloc(cs, PAGE).unwrap();
                self.used[got.index()].fetch_add(cs, Relaxed);
                st.pools.get_mut(&pool.0).unwrap().backing[idx] = Some((c, got));
            }
            if !cpu {
                let mut res = Ok(());
                let mut run_fixups = Vec::new();
                let mut lo = offset;
                while lo < offset + len {
                    let idx = (lo / cs) as usize;
                    let hi = (offset + len).min((idx as u64 + 1) * cs);
                    let dst = at + (lo - offset) as usize;
                    let plen = hi - lo;
                    let chunk = st.pools[&pool.0].backing[idx].expect("pool chunk backed above").0;
                    let chunk_off = lo - idx as u64 * cs;
                    match self.carve_with(&mut st, dst, dst + plen as usize, false, false) {
                        Ok((old, left_ms)) => {
                            if old.iter().any(|r| r.2) {
                                crate::loud::fail("umem: GPU-only view over a CPU-mapped range (its CPU mapping stays)", || format!("{dst:#x}+{plen:#x}"));
                            }
                            if let Err(e) = self.insert_mapping_with(&mut st, dst, plen, block, chunk, chunk_off, true, false, true, !old.is_empty(), false) {
                                if let Some(ms) = left_ms {
                                    run_fixups.push(ms);
                                }
                                res = Err(e);
                                break;
                            }
                            if let Some(ms) = left_ms {
                                run_fixups.push(ms);
                            }
                            run_fixups.push(dst);
                        }
                        Err(e) => {
                            res = Err(e);
                            break;
                        }
                    }
                    lo = hi;
                }
                self.flush_run_fixups_with(&mut st, &mut run_fixups, Some(Self::MAX_RUN_BACKWALK));
                break res;
            }
            let mut pieces = vec![];
            let mut lo = offset;
            while lo < offset + len {
                let idx = (lo / cs) as usize;
                let hi = (offset + len).min((idx as u64 + 1) * cs);
                let chunk = st.pools[&pool.0].backing[idx].expect("pool chunk backed above").0;
                pieces.push((at + (lo - offset) as usize, hi - lo, chunk, lo - idx as u64 * cs, st.chunks[&chunk].handle.clone()));
                lo = hi;
            }
            let claim = st.claim(vec![(at, at + len as usize)], pieces.iter().map(|p| p.2).collect());
            drop(held);
            drop(st);
            break self.map_pieces(block, &pieces, claim, true, cpu, gpu);
        };
        // Chunks left over from a failed attempt: never booked.
        for (_, raw, _) in made {
            unsafe { self.free_raw_chunk(raw) };
        }
        result
    }

    /// Waits for `ranges` to be unclaimed, validates `ops` against `pool`, backs any missing
    /// pool chunks outside `Memory::state`, and returns `(st, chunk_size, block)` with `st` held.
    fn prepare_pool_batch<'a>(
        &'a self,
        pool: Pool,
        ops: &[(u64, u64, usize, Option<Kind>)],
        ranges: &[(usize, usize)],
    ) -> Result<(Guard<'a>, u64, u64)> {
        let mut made: Vec<(usize, RawChunk, Kind)> = Vec::new();
        let res = 'batch: loop {
            let st = self.lock_state();
            let mut st = self.wait_for(st, |st| ranges.iter().all(|&(s, e)| st.range_free(s, e)));
            let held = crate::span!("held pool_view");
            let Some(p) = st.pools.get(&pool.0) else { break 'batch Err(Error::UnknownBlock) };
            let (size, cs, block, pool_kind) = (p.size, p.chunk_size, p.block, p.kind);
            let mut missing: Vec<(usize, Kind)> = Vec::new();
            for &(offset, len, _, want) in ops {
                if offset == u64::MAX || len == 0 {
                    continue;
                }
                if !offset.is_multiple_of(PAGE) || offset.checked_add(len).is_none_or(|e| e > size) {
                    break 'batch Err(Error::Invalid("pool view outside pool / unaligned offset"));
                }
                let op_kind = want.unwrap_or(pool_kind);
                let (first, last) = ((offset / cs) as usize, ((offset + len - 1) / cs) as usize);
                for i in first..=last {
                    if p.backing[i].is_none() && !made.iter().any(|m| m.0 == i) && !missing.iter().any(|&(m, _)| m == i) {
                        missing.push((i, op_kind));
                    }
                }
            }
            if !missing.is_empty() {
                drop(held);
                drop(st);
                for kind in [Kind::Vram, Kind::GttCached, Kind::GttWriteCombined] {
                    let idxs: Vec<usize> = missing.iter().filter(|&&(_, k)| k == kind).map(|&(i, _)| i).collect();
                    if idxs.is_empty() {
                        continue;
                    }
                    match unsafe { self.make_pool_chunks(&idxs, kind, cs) } {
                        Ok(mut m) => made.append(&mut m),
                        Err(e) => break 'batch Err(e),
                    }
                }
                continue;
            }
            for (idx, raw, got) in std::mem::take(&mut made) {
                if st.pools[&pool.0].backing[idx].is_some() {
                    unsafe { self.free_raw_chunk(raw) };
                    continue;
                }
                let c = self.enter_chunk(&mut st, got, cs, true, raw);
                if got != pool_kind {
                    st.stats.spills += 1;
                }
                st.chunks.get_mut(&c).unwrap().free.alloc(cs, PAGE).unwrap();
                self.used[got.index()].fetch_add(cs, Relaxed);
                st.pools.get_mut(&pool.0).unwrap().backing[idx] = Some((c, got));
            }
            drop(held);
            break Ok((st, cs, block));
        };
        for (_, raw, _) in made {
            unsafe { self.free_raw_chunk(raw) };
        }
        res
    }

    /// Applies a batch of GPU-only pool ops (`offset == u64::MAX`: unview `[at, at + len)`;
    /// otherwise map `[offset, offset + len)` at `at`) under a single `Memory::state` lock hold,
    /// coalescing contiguous map pieces and updating predecessor runs in O(K).
    pub fn pool_view_gpu_only_batch(&self, pool: Pool, ops: &[(u64, u64, usize, Option<Kind>)]) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let _send = self.send_after();
        let mut ranges = Vec::with_capacity(ops.len());
        for &(_, len, at, _) in ops {
            Self::check_range(at, len)?;
            ranges.push((at, at + len as usize));
        }
        merge_ranges(&mut ranges);
        let rounds = split_cpu_batch_rounds(ops);
        let (mut st, cs, block) = self.prepare_pool_batch(pool, ops, &ranges)?;
        let _held = crate::span!("held pool_view");
        for round in &rounds {
            let mut removed = Vec::new();
            let mut cpu_unviews = Vec::new();
            if !round.unviews.is_empty() {
                st.lazy_now = crate::binds::lazy_unbind_on();
                for &(u_s, u_e) in &round.unviews {
                    match self.carve(&mut st, u_s, u_e, true) {
                        Ok(r) => {
                            if r.iter().any(|x| x.2) {
                                cpu_unviews.push((u_s, u_e - u_s));
                            }
                            removed.extend(r);
                        }
                        Err(e) => {
                            st.lazy_now = false;
                            return Err(e);
                        }
                    }
                }
                st.lazy_now = false;
                for (u_s, u_len) in cpu_unviews {
                    crate::loud::fail(
                        "umem: GPU-only unview over a CPU-mapped range (its CPU mapping stays)",
                        || format!("{u_s:#x}+{u_len:#x}"),
                    );
                }
            }
            let mut all_removed: Vec<(usize, u64)> = removed.iter().map(|&(a, l, _)| (a, l)).collect();
            merge_u64_ranges(&mut all_removed);

            let pieces = expand_and_coalesce_pieces(&st, pool, cs, &round.views, false);
            let mut run_fixups = Vec::with_capacity(pieces.len() * 2);
            let mut res = Ok(());
            for &(dst, plen, chunk, chunk_off, _) in &pieces {
                let (old, left_ms) = match self.carve_with(&mut st, dst, dst + plen as usize, false, false) {
                    Ok(r) => r,
                    Err(e) => {
                        res = Err(e);
                        break;
                    }
                };
                if old.iter().any(|r| r.2) {
                    crate::loud::fail(
                        "umem: GPU-only view over a CPU-mapped range (its CPU mapping stays)",
                        || format!("{dst:#x}+{plen:#x}"),
                    );
                }
                let was_unviewed = !intersect_intervals(&all_removed, (dst, dst + plen as usize)).is_empty();
                if let Err(e) = self.insert_mapping_with(&mut st, dst, plen, block, chunk, chunk_off, true, false, true, !old.is_empty() || was_unviewed, false) {
                    if let Some(ms) = left_ms {
                        run_fixups.push(ms);
                    }
                    res = Err(e);
                    break;
                }
                if let Some(ms) = left_ms {
                    run_fixups.push(ms);
                }
                run_fixups.push(dst);
            }
            self.flush_run_fixups(&mut st, &mut run_fixups);
            res?;
        }
        Ok(())
    }

    /// Applies a batch of CPU-mapped pool ops (`offset == u64::MAX`: unview `[at, at + len)`;
    /// otherwise map `[offset, offset + len)` at `at`), coalescing adjacent unviews and
    /// same-chunk views into minimal `mmap` calls and updating lookup/binds once per round.
    ///
    /// `cpu_only` (#236): every view of the batch is in one of the title's CPU-only view spaces and is not bound
    /// in the title window ([`Self::pool_view_cpu_only`]); an unview binds nothing back either way (`Mapping::gpu`).
    ///
    /// `is_host_range` (#260): `ops` are in the caller's own address space ([`Self::host_range`]), which is never
    /// a title address, so no shader reaches it and its views are not bound in any sparse window either.
    /// Precondition: the caller hands the GPU no address there except what [`Self::locate`] returns.
    pub fn pool_view_cpu_batch(&self, pool: Pool, ops: &[(u64, u64, usize, Option<Kind>)], is_host_range: bool, cpu_only: bool) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        if ops.iter().any(|&(off, ..)| off != u64::MAX) && !self.supports_host_alias() {
            return Err(Error::Invalid("host CPU view aliasing unsupported by Vulkan driver"));
        }
        let _send = self.send_after();
        let mut all_ranges = Vec::with_capacity(ops.len());
        for &(offset, len, at, _) in ops {
            Self::check_range(at, len)?;
            os::check_cpu_view_range(at, len, if offset == u64::MAX { 0 } else { offset })?;
            all_ranges.push((at, at + len as usize));
        }
        merge_ranges(&mut all_ranges);
        let rounds = split_cpu_batch_rounds(ops);

        let (mut st, cs, block) = self.prepare_pool_batch(pool, ops, &all_ranges)?;
        if is_host_range {
            for &(s, e) in &all_ranges {
                self.add_host_locked(&mut st, s, (e - s) as u64);
            }
        }
        let mut chunk_ids = Vec::new();
        {
            let p = &st.pools[&pool.0];
            for &(offset, len, _, _) in ops {
                if offset == u64::MAX {
                    continue;
                }
                let (first, last) = ((offset / cs) as usize, ((offset + len - 1) / cs) as usize);
                for i in first..=last {
                    chunk_ids.push(p.backing[i].expect("pool chunk backed above").0);
                }
            }
        }
        chunk_ids.sort_unstable();
        chunk_ids.dedup();
        let claim = st.claim(all_ranges, chunk_ids);
        // INVARIANT (#260): host-range views (the HLE's pool window) queue no sparse bind and, at their unview,
        // no unbind. Anything a shader can address must stay bound: unbound sparse pages read zeros silently.
        let (mut st, res) = self.run_cpu_batch_rounds(st, pool, block, cs, &rounds, !(cpu_only || is_host_range));
        self.unclaim(&mut st, claim);
        res
    }

    fn run_cpu_batch_rounds<'a>(
        &'a self,
        mut st: Guard<'a>,
        pool: Pool,
        block: u64,
        cs: u64,
        rounds: &[CpuRound],
        gpu: bool,
    ) -> (Guard<'a>, Result<()>) {
        for round in rounds {
            let held = crate::span!("held pool_view");
            let mut removed = Vec::new();
            if !round.unviews.is_empty() {
                st.lazy_now = crate::binds::lazy_unbind_on();
                for &(u_s, u_e) in &round.unviews {
                    match self.carve(&mut st, u_s, u_e, true) {
                        Ok(r) => removed.extend(r),
                        Err(e) => {
                            st.lazy_now = false;
                            return (st, Err(e));
                        }
                    }
                }
                st.lazy_now = false;
            }
            let cpu_removed = coalesce_unmap_ranges(&removed);
            let mut all_removed: Vec<(usize, u64)> = removed.iter().map(|&(a, l, _)| (a, l)).collect();
            merge_u64_ranges(&mut all_removed);

            let pieces = expand_and_coalesce_pieces(&st, pool, cs, &round.views, true);

            if cpu_removed.is_empty() && pieces.is_empty() {
                continue;
            }
            drop(held);
            drop(st);

            let covered: Vec<(usize, usize)> = pieces.iter().map(|&(dst, len, ..)| (dst, dst + len as usize)).collect();
            let to_unmap = subtract_intervals(&cpu_removed, &covered);
            unsafe { os::map_none_coalesced(&to_unmap) };
            let mut mapped = 0usize;
            let mut map_res = Ok(());
            for (dst, len, _, chunk_off, handle) in &pieces {
                if let Err(e) = unsafe { os::map_view(handle, *chunk_off, *len, *dst, Prot::ReadWrite) } {
                    map_res = Err(e);
                    break;
                }
                mapped += 1;
            }
            if map_res.is_err() {
                for (dst, len, ..) in &pieces[mapped..] {
                    for (a, l) in intersect_intervals(&cpu_removed, (*dst, *dst + *len as usize)) {
                        unsafe { os::map_none(a, l) };
                    }
                }
            }

            st = self.lock_state();
            let _held = crate::span!("held pool_view");
            let mut run_fixups = Vec::with_capacity(mapped * 2);
            let mut book_res = Ok(());
            for (dst, len, chunk, chunk_off, _) in &pieces[..mapped] {
                let (dst, len, chunk, chunk_off) = (*dst, *len, *chunk, *chunk_off);
                let (old, left_ms) = match self.carve_with(&mut st, dst, dst + len as usize, false, false) {
                    Ok(o) => o,
                    Err(e) => {
                        book_res = Err(e);
                        break;
                    }
                };
                let was_unviewed = !intersect_intervals(&all_removed, (dst, dst + len as usize)).is_empty();
                if let Err(e) = self.insert_mapping_with(&mut st, dst, len, block, chunk, chunk_off, true, true, gpu, !old.is_empty() || was_unviewed, false) {
                    if let Some(ms) = left_ms {
                        run_fixups.push(ms);
                    }
                    book_res = Err(e);
                    break;
                }
                if let Some(ms) = left_ms {
                    run_fixups.push(ms);
                }
                run_fixups.push(dst);
            }
            self.flush_run_fixups(&mut st, &mut run_fixups);
            if let Err(e) = book_res {
                return (st, Err(e));
            }
            if let Err(e) = map_res {
                return (st, Err(e));
            }
        }
        (st, Ok(()))
    }

    /// Makes the pool chunks `missing` (indices) of `size` bytes in `kind`, without the state lock:
    /// a VRAM pool spills to GTT write-combined when VRAM is full. On failure the ones made are freed.
    unsafe fn make_pool_chunks(&self, missing: &[usize], kind: Kind, size: u64) -> Result<Vec<(usize, RawChunk, Kind)>> {
        let mut made = Vec::with_capacity(missing.len());
        for &idx in missing {
            // `can_grow` reads `held`, which counts a chunk once it is entered, so the chunks this call
            // made already count here. (Callers allocating at the same time can still pass
            // `vram_limit` by the chunks in flight, one view's worth each; the driver's heap budget,
            // the other test, counts the memory at once.)
            let pending = made.iter().filter(|m: &&(usize, RawChunk, Kind)| m.2 == kind).count() as u64 * size;
            let got = if self.can_grow(kind, size + pending) {
                self.make_chunk(kind, size).map(|r| (r, kind))
            } else {
                Err(Error::OutOfMemory(kind))
            };
            let got = match got {
                Err(Error::OutOfMemory(_)) if kind == Kind::Vram && self.has_kind(Kind::GttWriteCombined) => {
                    self.log(&format!("VRAM full ({} MiB held), spilling pool chunk {idx} ({} MiB) to GTT write-combined",
                        self.held[0].load(Relaxed) >> 20, size >> 20));
                    self.make_chunk(Kind::GttWriteCombined, size).map(|r| (r, Kind::GttWriteCombined))
                }
                other => other,
            };
            match got {
                Ok((raw, k)) => made.push((idx, raw, k)),
                Err(e) => {
                    for (_, raw, _) in made {
                        self.free_raw_chunk(raw);
                    }
                    return Err(e);
                }
            }
        }
        Ok(made)
    }

    /// Kind of the physical chunk holding pool offset `offset`, if backed yet.
    pub fn pool_chunk_kind(&self, pool: Pool, offset: u64) -> Option<Kind> {
        let st = self.lock_state();
        let p = st.pools.get(&pool.0)?;
        p.backing.get((offset / p.chunk_size) as usize).copied().flatten().map(|b| b.1)
    }

    /// Give back the backing of pool chunks fully inside `[offset, offset+len)`
    /// (their views everywhere are unmapped, ranges stay reserved).
    /// The caller guarantees the GPU is done with them.
    pub fn pool_release(&self, pool: Pool, offset: u64, len: u64) -> Result<()> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        let st = self.lock_state();
        let cs = st.pools.get(&pool.0).ok_or(Error::UnknownBlock)?.chunk_size;
        let (first, last) = (offset.div_ceil(cs), (offset + len) / cs);
        let backed = |st: &State| -> Vec<u32> {
            st.pools.get(&pool.0).map_or(vec![], |p| (first..last).filter_map(|i| p.backing.get(i as usize).copied().flatten().map(|b| b.0)).collect())
        };
        let mut st = self.wait_for(st, |st| st.chunks_free(&backed(st)));
        let held = crate::span!("held pool_release");
        let p = st.pools.get_mut(&pool.0).ok_or(Error::UnknownBlock)?;
        let taken: Vec<(u32, Kind)> = (first..last).filter_map(|i| p.backing.get_mut(i as usize).and_then(|b| b.take())).collect();
        let (removed, claim) = self.carve_chunks(&mut st, &taken.iter().map(|t| t.0).collect::<Vec<_>>())?;
        for (c, k) in taken {
            self.used[k.index()].fetch_sub(cs, Relaxed);
            unsafe { self.destroy_chunk(&mut st, c) };
        }
        drop(held);
        drop(st);
        self.finish_unmap(&removed, claim);
        Ok(())
    }

    /// Destroy a pool: unmap all its views and free its backing.
    pub fn destroy_pool(&self, pool: Pool) -> Result<()> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        let st = self.lock_state();
        let backed = |st: &State| -> Vec<u32> { st.pools.get(&pool.0).map_or(vec![], |p| p.backing.iter().flatten().map(|b| b.0).collect()) };
        let mut st = self.wait_for(st, |st| st.chunks_free(&backed(st)));
        let held = crate::span!("held destroy_pool");
        let p = st.pools.remove(&pool.0).ok_or(Error::UnknownBlock)?;
        let taken: Vec<(u32, Kind)> = p.backing.into_iter().flatten().collect();
        let (removed, claim) = self.carve_chunks(&mut st, &taken.iter().map(|t| t.0).collect::<Vec<_>>())?;
        for (c, k) in taken {
            self.used[k.index()].fetch_sub(p.chunk_size, Relaxed);
            unsafe { self.destroy_chunk(&mut st, c) };
        }
        st.blocks.remove(&p.block);
        drop(held);
        drop(st);
        self.finish_unmap(&removed, claim);
        Ok(())
    }
}
