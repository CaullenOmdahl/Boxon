//! The mapping operations (commit, views, pools, protection), with their system calls outside
//! the state lock.
//!
//! Each operation runs in three steps:
//! 1. Under the state lock: wait until no other operation has claimed its title range (or, for
//!    the ones that free memory, the chunks it frees and the ranges they are mapped at), do the
//!    bookkeeping that must come before the system call (allocate, carve what goes away and queue
//!    its unbinds), and claim the range and the chunks whose fds the call uses.
//! 2. Without the lock: mmap / map_none / mprotect.
//! 3. Under the lock again: publish what was mapped (lookup, binds) and drop the claim.
//!
//! *Why:* the title's mapping threads held the state lock through those calls; title threads
//! waited 14-16 s per 5 s summed for it in the streaming dip, and the renderer's short lock users
//! (`bind_wait`, and then the bounded-stores guard) waited behind them (streaming.md, hand-off 2). The kernel orders
//! mmap/munmap of one process on its mmap lock anyway; what this buys is that bookkeeping and
//! the renderer's short lock users no longer wait for a system call.
//!
//! What a claim keeps: two operations on overlapping title ranges run one after the other, in
//! the order they claimed (as under one lock), so the bookkeeping and the kernel's mappings agree;
//! a chunk is never freed (fd closed, `bury`) while a call maps its fd. Unchanged: the order of
//! bookkeeping and system call per operation (a view is entered in the lookup after its mmap
//! returned; an unview leaves the lookup and queues its unbind before its munmap), and the sparse
//! binds (queued at the same points, under the lock, `binds.rs`).
//!
//! Reference: no boxon-gpu-vk counterpart (the D3D12 path maps title memory through Wine's
//! sections, and Wine holds its `virtual_mutex` through mmap; that is the behaviour this
//! replaces). The D3D12 path's answer to the same contention was fewer calls (xmem.rs
//! `Section::window`, one kept view instead of one per DirectStorage write).

use crate::lockwait;
use crate::lookup::PAGE;
use crate::os::{self, OsHandle};
use crate::{Block, BlockState, Error, Extent, Kind, Memory, Pool, PoolState, Prot, Result, State};
use crate::{WIN_SHIFT, WIN_SIZE};
use std::collections::BTreeSet;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::MutexGuard;

type Guard<'a> = MutexGuard<'a, State>;

/// What one operation claimed (`State::busy`, `State::busy_chunks`) until its system calls are done.
#[derive(Default)]
pub(crate) struct Claim {
    ranges: Vec<(usize, usize)>,
    chunks: Vec<u32>,
}

impl State {
    fn range_free(&self, s: usize, e: usize) -> bool {
        !self.busy.range(..e).next_back().is_some_and(|(_, &be)| be > s)
    }

    /// No claim on any of `chunks`, nor on a title range they are mapped at (looked up from the
    /// claims, a handful, not from every mapping).
    fn chunks_free(&self, chunks: &[u32]) -> bool {
        chunks.iter().all(|c| !self.busy_chunks.contains_key(c))
            && self.busy.iter().all(|(&s, &e)| {
                !self.maps.range(..e).rev().take_while(|(&ms, m)| ms + m.len as usize > s).any(|(_, m)| chunks.contains(&m.chunk))
            })
    }

    fn claim(&mut self, ranges: Vec<(usize, usize)>, chunks: Vec<u32>) -> Claim {
        for &(s, e) in &ranges {
            self.busy.insert(s, e);
        }
        for &c in &chunks {
            *self.busy_chunks.entry(c).or_insert(0) += 1;
        }
        Claim { ranges, chunks }
    }
}

/// Waits (the lock released meanwhile) until `clear` holds; the wait is timed as a lock wait.
#[track_caller]
fn wait_for_cond<'a>(idle: &std::sync::Condvar, mut st: Guard<'a>, clear: impl Fn(&State) -> bool) -> Guard<'a> {
    while !clear(&st) {
        st.waiters += 1;
        let t0 = std::time::Instant::now();
        st = idle.wait(st).unwrap();
        lockwait::add(t0.elapsed());
        st.waiters -= 1;
    }
    st
}

struct PreparedCommit {
    kind_got: Kind,
    extents: Vec<crate::ExtentState>,
    id: u64,
    handles: Vec<OsHandle>,
    claim: Claim,
}

/// Allocates/carves extents for `[addr, addr + len)` in `kind` (with `VRAM -> GttWriteCombined`
/// spill), creating any missing chunks outside `Memory::state` and claiming the target range and
/// backing chunks before releasing the lock.
#[allow(clippy::too_many_arguments)]
fn prepare_commit_extents(
    state: &std::sync::Mutex<State>,
    idle: &std::sync::Condvar,
    held: &[std::sync::atomic::AtomicU64; 3],
    used: &[std::sync::atomic::AtomicU64; 3],
    cfg_chunk_size: u64,
    max_bo: u64,
    has_gtt_wc: bool,
    kind: Kind,
    addr: usize,
    len: u64,
    mut can_grow: impl FnMut(Kind, u64, u64) -> bool,
    mut make_chunk: impl FnMut(Kind, u64) -> Result<crate::RawChunk>,
    mut free_raw: impl FnMut(crate::RawChunk),
    mut log: impl FnMut(&str),
) -> Result<PreparedCommit> {
    let end = addr + len as usize;
    let mut target_kind = kind;
    let mut spilled = false;
    let mut spill_counted = false;
    let mut made: Vec<crate::MadeChunk> = Vec::new();
    let res = 'commit: loop {
        let st = lockwait::lock(state).unwrap();
        let mut st = wait_for_cond(idle, st, |st| st.range_free(addr, end));
        let held_span = crate::span!("held commit_prot");
        if spilled && !spill_counted {
            st.stats.spills += 1;
            spill_counted = true;
        }
        if st.maps.range(..end).next_back().map(|(&s, m)| s + m.len as usize > addr).unwrap_or(false) {
            break 'commit Err(Error::Overlap);
        }
        match crate::try_alloc_extents(&mut st, held, used, cfg_chunk_size, max_bo, target_kind, len, &mut made) {
            crate::CommitAlloc::Ready(extents) => {
                let id = st.next_block;
                st.next_block += 1;
                let handles: Vec<OsHandle> = extents.iter().map(|x| st.chunks[&x.chunk].handle.clone()).collect();
                let claim = st.claim(vec![(addr, end)], extents.iter().map(|x| x.chunk).collect());
                drop(held_span);
                break 'commit Ok(PreparedCommit { kind_got: target_kind, extents, id, handles, claim });
            }
            crate::CommitAlloc::Need(missing) => {
                drop(held_span);
                drop(st);
                let mut spill = false;
                for (size, dedicated) in missing {
                    let pending: u64 = made.iter().filter(|m| m.kind == target_kind).map(|m| m.size).sum();
                    let got = if can_grow(target_kind, size, pending) {
                        make_chunk(target_kind, size)
                    } else {
                        Err(Error::OutOfMemory(target_kind))
                    };
                    match got {
                        Ok(raw) => made.push(crate::MadeChunk { kind: target_kind, size, dedicated, raw }),
                        Err(Error::OutOfMemory(_)) if target_kind == Kind::Vram && has_gtt_wc => {
                            spill = true;
                            break;
                        }
                        Err(e) => break 'commit Err(e),
                    }
                }
                if spill {
                    for m in made.drain(..) {
                        free_raw(m.raw);
                    }
                    log(&format!(
                        "VRAM full ({} MiB held), spilling {} KiB commit at {addr:#x} to GTT write-combined",
                        held[0].load(Relaxed) >> 20,
                        len >> 10
                    ));
                    target_kind = Kind::GttWriteCombined;
                    spilled = true;
                }
            }
        }
    };
    for m in made {
        free_raw(m.raw);
    }
    res
}

impl Memory {
    #[track_caller]
    pub(crate) fn lock_state(&self) -> Guard<'_> {
        lockwait::lock(&self.state).unwrap()
    }

    /// Waits (the lock released meanwhile) until `clear` holds; the wait is timed as a lock wait.
    #[track_caller]
    fn wait_for<'a>(&'a self, st: Guard<'a>, clear: impl Fn(&State) -> bool) -> Guard<'a> {
        wait_for_cond(&self.idle, st, clear)
    }

    fn unclaim(&self, st: &mut State, c: Claim) {
        for (s, _) in c.ranges {
            st.busy.remove(&s);
        }
        for ch in c.chunks {
            if let Some(n) = st.busy_chunks.get_mut(&ch) {
                *n -= 1;
                if *n == 0 {
                    st.busy_chunks.remove(&ch);
                }
            }
        }
        if st.waiters > 0 {
            self.idle.notify_all();
        }
    }

    /// Step 3 of the unmapping operations: replace the removed pieces mapped for the CPU by reservations
    /// (a GPU-only piece has nothing mapped), then drop the claim.
    fn finish_unmap(&self, removed: &[(usize, u64, bool)], c: Claim) {
        let merged = coalesce_unmap_ranges(removed);
        unsafe { os::map_none_coalesced(&merged) };
        let mut st = self.lock_state();
        self.unclaim(&mut st, c);
    }

    /// Allocate `len` bytes of `kind` and map them at exactly `addr`.
    ///
    /// The range must be address space the caller owns (e.g. from [`crate::reserve`]
    /// or committed through Wine first); whatever is there is replaced. It
    /// must not overlap memory this library already maps. If `kind` is
    /// `Vram` and VRAM is full, the block is placed in `GttWriteCombined`
    /// (see `Block::kind`) and the spill is logged.
    pub fn commit(&self, kind: Kind, addr: usize, len: u64) -> Result<Block> {
        self.commit_prot(kind, addr, len, Prot::ReadWrite)
    }

    /// `commit` with an initial CPU protection (the title often commits as
    /// no-access and opens it later with `protect`). The kind never depends on it.
    pub fn commit_prot(&self, kind: Kind, addr: usize, len: u64, prot: Prot) -> Result<Block> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        let requested = kind;
        let kind = self.cfg.force_kind.unwrap_or(kind);
        Self::check_range(addr, len)?;
        if os::is_committed_private(addr, len) {
            return self.commit_external(kind, requested, addr, len);
        }
        os::check_cpu_view_range(addr, len, 0)?;
        if !self.supports_host_alias() {
            return self.commit_private_placeholders(kind, requested, addr, len, prot);
        }
        let PreparedCommit { kind_got, extents, id, handles, claim } = prepare_commit_extents(
            &self.state,
            &self.idle,
            &self.held,
            &self.used,
            self.cfg.chunk_size,
            self.max_bo,
            self.has_kind(Kind::GttWriteCombined),
            kind,
            addr,
            len,
            |k, size, pending| self.can_grow_pending(k, size, pending),
            |k, size| unsafe { self.make_chunk(k, size) },
            |raw| unsafe { self.free_raw_chunk(raw) },
            |msg| self.log(msg),
        )?;

        let mut mapped = 0;
        let mut res = Ok(());
        for (x, h) in extents.iter().zip(&handles) {
            if let Err(e) = unsafe { os::map_view(h, x.chunk_off, x.len, addr + x.block_off as usize, prot) } {
                res = Err(e);
                break;
            }
            mapped += 1;
        }
        if res.is_err() {
            for x in extents.iter().take(mapped) {
                unsafe { os::map_none(addr + x.block_off as usize, x.len) };
            }
        }

        let mut st = self.lock_state();
        let _held = crate::span!("held commit_prot");
        self.unclaim(&mut st, claim);
        if let Err(e) = res {
            for x in extents {
                self.used[kind_got.index()].fetch_sub(x.len, Relaxed);
                unsafe { self.free_piece(&mut st, x.chunk, x.chunk_off, x.len) };
            }
            return Err(e);
        }
        st.blocks.insert(id, BlockState { kind: kind_got, extents: Vec::new(), mappings: BTreeSet::new() });
        let mut out = Vec::new();
        for x in &extents {
            self.insert_mapping(&mut st, addr + x.block_off as usize, x.len, id, x.chunk, x.chunk_off, true, true, false)?;
            let c = &st.chunks[&x.chunk];
            let (memory, memory_offset) = (c.memory, x.chunk_off);
            let t = (addr + x.block_off as usize) as u64;
            let w = st.windows[&(t >> WIN_SHIFT)];
            let (buffer, buffer_offset, device_address) = (w.buffer, t & (WIN_SIZE - 1), w.da + (t & (WIN_SIZE - 1)));
            out.push(Extent { block_offset: x.block_off, len: x.len, memory, memory_offset, buffer, buffer_offset, device_address });
        }
        st.blocks.get_mut(&id).unwrap().extents = extents;
        Ok(Block { id, kind: kind_got, requested, addr, len, extents: out })
    }

    fn commit_external(&self, kind: Kind, requested: Kind, addr: usize, len: u64) -> Result<Block> {
        let end = addr + len as usize;
        let mut target_kind = kind;
        let mut spill_counted = false;
        let (kind_got, raw, id, claim) = loop {
            let st = self.lock_state();
            let mut st = self.wait_for(st, |st| st.range_free(addr, end));
            if st.maps.range(..end).next_back().is_some_and(|(&s, m)| s + m.len as usize > addr) {
                return Err(Error::Overlap);
            }
            let claim = st.claim(vec![(addr, end)], vec![]);
            drop(st);

            let got = if self.can_grow_pending(target_kind, len, 0) {
                unsafe { os::make_external_chunk(self, target_kind, addr, len) }
            } else {
                Err(Error::OutOfMemory(target_kind))
            };
            match got {
                Ok(raw) => {
                    let mut st = self.lock_state();
                    if spill_counted {
                        st.stats.spills += 1;
                    }
                    let id = st.next_block;
                    st.next_block += 1;
                    break (target_kind, raw, id, claim);
                }
                Err(Error::OutOfMemory(_)) if target_kind == Kind::Vram && self.has_kind(Kind::GttWriteCombined) => {
                    let mut st = self.lock_state();
                    self.unclaim(&mut st, claim);
                    drop(st);
                    self.log(&format!(
                        "VRAM full ({} MiB held), spilling {} KiB external commit at {addr:#x} to GTT write-combined",
                        self.held[0].load(Relaxed) >> 20,
                        len >> 10
                    ));
                    target_kind = Kind::GttWriteCombined;
                    spill_counted = true;
                }
                Err(e) => {
                    let mut st = self.lock_state();
                    self.unclaim(&mut st, claim);
                    return Err(e);
                }
            }
        };

        let mut st = self.lock_state();
        self.unclaim(&mut st, claim);
        let chunk = self.enter_chunk(&mut st, kind_got, len, true, raw);
        st.chunks.get_mut(&chunk).unwrap().free.alloc(len, PAGE).unwrap();
        self.used[kind_got.index()].fetch_add(len, Relaxed);
        let extents = vec![crate::ExtentState { block_off: 0, len, chunk, chunk_off: 0 }];
        st.blocks.insert(id, BlockState { kind: kind_got, extents: Vec::new(), mappings: BTreeSet::new() });
        self.insert_mapping(&mut st, addr, len, id, chunk, 0, true, true, false)?;
        let c = &st.chunks[&chunk];
        let memory = c.memory;
        let t = addr as u64;
        let w = st.windows[&(t >> WIN_SHIFT)];
        let (buffer, buffer_offset, device_address) = (w.buffer, t & (WIN_SIZE - 1), w.da + (t & (WIN_SIZE - 1)));
        st.blocks.get_mut(&id).unwrap().extents = extents;
        Ok(Block {
            id,
            kind: kind_got,
            requested,
            addr,
            len,
            extents: vec![Extent {
                block_offset: 0,
                len,
                memory,
                memory_offset: 0,
                buffer,
                buffer_offset,
                device_address,
            }],
        })
    }

    fn commit_private_placeholders(
        &self,
        kind: Kind,
        requested: Kind,
        addr: usize,
        len: u64,
        prot: Prot,
    ) -> Result<Block> {
        let end = addr + len as usize;
        let max_slice = (self.max_bo / (64 * crate::KIB) * (64 * crate::KIB)).max(64 * crate::KIB);
        let mut target_kind = kind;
        let mut spill_counted = false;
        let (kind_got, slices, id, claim) = loop {
            let mut st = self.lock_state();
            self.reap(&mut st);
            let mut st = self.wait_for(st, |st| st.range_free(addr, end));
            if st.maps.range(..end).next_back().is_some_and(|(&s, m)| s + m.len as usize > addr) {
                return Err(Error::Overlap);
            }
            let claim = st.claim(vec![(addr, end)], vec![]);
            drop(st);

            let mut off = 0u64;
            let mut made: Vec<(u64, u64, crate::RawChunk)> = Vec::new();
            let mut err: Option<Error> = None;
            while off < len {
                let slice_len = (len - off).min(max_slice);
                let got = if self.can_grow_pending(target_kind, slice_len, off) {
                    unsafe {
                        os::make_private_placeholder_chunk(
                            self,
                            target_kind,
                            addr + off as usize,
                            slice_len,
                            prot,
                        )
                    }
                } else {
                    Err(Error::OutOfMemory(target_kind))
                };
                match got {
                    Ok(raw) => {
                        made.push((off, slice_len, raw));
                        off += slice_len;
                    }
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }

            if let Some(e) = err {
                for (m_off, m_len, raw) in made {
                    unsafe {
                        self.free_raw_chunk(raw);
                        os::map_none(addr + m_off as usize, m_len);
                    }
                }
                match e {
                    Error::OutOfMemory(_)
                        if target_kind == Kind::Vram && self.has_kind(Kind::GttWriteCombined) =>
                    {
                        let mut st = self.lock_state();
                        self.unclaim(&mut st, claim);
                        drop(st);
                        self.log(&format!(
                            "VRAM full ({} MiB held), spilling {} KiB private commit at {addr:#x} to GTT write-combined",
                            self.held[0].load(Relaxed) >> 20,
                            len >> 10
                        ));
                        target_kind = Kind::GttWriteCombined;
                        spill_counted = true;
                        continue;
                    }
                    other => {
                        let mut st = self.lock_state();
                        self.unclaim(&mut st, claim);
                        return Err(other);
                    }
                }
            }

            let mut st = self.lock_state();
            if spill_counted {
                st.stats.spills += 1;
            }
            let id = st.next_block;
            st.next_block += 1;
            break (target_kind, made, id, claim);
        };

        let mut st = self.lock_state();
        self.unclaim(&mut st, claim);
        st.blocks.insert(id, BlockState { kind: kind_got, extents: Vec::new(), mappings: BTreeSet::new() });
        let mut extents_state = Vec::with_capacity(slices.len());
        let mut out = Vec::with_capacity(slices.len());
        for (block_off, slice_len, raw) in slices {
            let chunk = self.enter_chunk(&mut st, kind_got, slice_len, true, raw);
            st.chunks.get_mut(&chunk).unwrap().free.alloc(slice_len, PAGE).unwrap();
            self.used[kind_got.index()].fetch_add(slice_len, Relaxed);
            let dst = addr + block_off as usize;
            self.insert_mapping(&mut st, dst, slice_len, id, chunk, 0, true, true, false)?;
            let memory = st.chunks[&chunk].memory;
            let t = dst as u64;
            let w = st.windows[&(t >> WIN_SHIFT)];
            let (buffer, buffer_offset, device_address) = (w.buffer, t & (WIN_SIZE - 1), w.da + (t & (WIN_SIZE - 1)));
            extents_state.push(crate::ExtentState { block_off, len: slice_len, chunk, chunk_off: 0 });
            out.push(Extent { block_offset: block_off, len: slice_len, memory, memory_offset: 0, buffer, buffer_offset, device_address });
        }
        st.blocks.get_mut(&id).unwrap().extents = extents_state;
        Ok(Block { id, kind: kind_got, requested, addr, len, extents: out })
    }

    /// Step 2 and 3 of the mapping operations: map each piece `(dst, len, chunk, chunk_off, handle)`
    /// read-write (`cpu`; a GPU-only view maps nothing), then enter the ones mapped (in order, up to the
    /// first failure) and drop the claim.
    fn map_pieces(&self, block: u64, pieces: &[(usize, u64, u32, u64, OsHandle)], claim: Claim, pool: bool, cpu: bool) -> Result<()> {
        let mut owned;
        let work_pieces: &[(usize, u64, u32, u64, OsHandle)] = if cpu && pieces.len() > 1 {
            owned = pieces.to_vec();
            coalesce_cpu_pieces(&mut owned);
            &owned
        } else {
            pieces
        };
        let mut res = Ok(());
        let mut mapped = if cpu { 0 } else { work_pieces.len() };
        for (dst, len, _, chunk_off, handle) in work_pieces.iter().take_while(|_| cpu) {
            if let Err(e) = unsafe { os::map_view(handle, *chunk_off, *len, *dst, Prot::ReadWrite) } {
                res = Err(e);
                break;
            }
            mapped += 1;
        }
        let mut st = self.lock_state();
        let _held = if pool { crate::span!("held pool_view") } else { crate::span!("held view") };
        self.unclaim(&mut st, claim);
        let mut run_fixups = Vec::new();
        let mut book_res = Ok(());
        for (dst, len, chunk, chunk_off, _) in &work_pieces[..mapped] {
            // A CPU view replaced by a GPU-only one leaves its old CPU mapping behind; the callers unview
            // first (boxon-hle xmem `hide`), so that is our own bookkeeping gone wrong (rule 32).
            let (old, left_ms) = match self.carve_with(&mut st, *dst, *dst + *len as usize, false, false) {
                Ok(v) => v,
                Err(e) => {
                    book_res = Err(e);
                    break;
                }
            };
            if !cpu && old.iter().any(|r| r.2) {
                crate::loud::fail("umem: GPU-only view over a CPU-mapped range (its CPU mapping stays)", || format!("{dst:#x}+{len:#x}"));
            }
            if let Err(e) = self.insert_mapping_with(&mut st, *dst, *len, block, *chunk, *chunk_off, true, cpu, !old.is_empty(), false) {
                if let Some(ms) = left_ms {
                    run_fixups.push(ms);
                }
                book_res = Err(e);
                break;
            }
            if let Some(ms) = left_ms {
                run_fixups.push(ms);
            }
            run_fixups.push(*dst);
        }
        self.flush_run_fixups_with(&mut st, &mut run_fixups, Some(Self::MAX_RUN_BACKWALK));
        book_res?;
        res
    }

    /// Show `[offset, offset+len)` of `block` at `at`, replacing whatever
    /// this library mapped there. 4 KiB granularity on Unix, 64 KiB on Windows. The GPU sees the same
    /// bytes at the same buffer offsets (see `gpu_address_of`).
    pub fn view(&self, block: &Block, offset: u64, len: u64, at: usize) -> Result<()> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        Self::check_range(at, len)?;
        if offset % PAGE != 0 || offset.checked_add(len).map_or(true, |e| e > block.len) {
            return Err(Error::Invalid("view outside block / unaligned offset"));
        }
        os::check_cpu_view_range(at, len, offset)?;
        let st = self.lock_state();
        let mut st = self.wait_for(st, |st| st.range_free(at, at + len as usize));
        let held = crate::span!("held view");
        let Some(bs) = st.blocks.get(&block.id) else { return Err(Error::UnknownBlock) };
        let mut pieces = vec![];
        for x in &bs.extents {
            let lo = offset.max(x.block_off);
            let hi = (offset + len).min(x.block_off + x.len);
            if lo >= hi {
                continue;
            }
            let h = st.chunks[&x.chunk].handle.clone();
            if !h.can_alias() {
                return Err(Error::Invalid("cannot alias non-section allocation"));
            }
            pieces.push((at + (lo - offset) as usize, hi - lo, x.chunk, x.chunk_off + (lo - x.block_off), h));
        }
        let claim = st.claim(vec![(at, at + len as usize)], pieces.iter().map(|p| p.2).collect());
        drop(held);
        drop(st);
        self.map_pieces(block.id, &pieces, claim, false, true)
    }

    /// Drop our mappings in `[at, at+len)`; the range stays reserved (PROT_NONE / placeholder).
    pub fn unview(&self, at: usize, len: u64) -> Result<()> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        Self::check_range(at, len)?;
        let end = at + len as usize;
        let st = self.lock_state();
        let mut st = self.wait_for(st, |st| st.range_free(at, end));
        let held = crate::span!("held unview");
        let has_section_cpu = st.maps.range(..end).rev()
            .take_while(|(&ms, m)| ms + m.len as usize > at)
            .any(|(_, m)| m.cpu && st.chunks.get(&m.chunk).is_some_and(|c| c.handle.can_alias()));
        if has_section_cpu {
            os::check_cpu_view_range(at, len, 0)?;
        }
        st.lazy_now = crate::binds::lazy_unbind_on();
        let removed = self.carve(&mut st, at, end, true);
        st.lazy_now = false;
        let removed = removed?;
        if !removed.iter().any(|r| r.2) {
            return Ok(());
        }
        let claim = st.claim(vec![(at, end)], vec![]);
        drop(held);
        drop(st);
        self.finish_unmap(&removed, claim);
        Ok(())
    }

    /// Drops multiple `[at, at + len)` mappings under a single `Memory::state` acquisition,
    /// coalescing contiguous `map_none` unmap syscalls and deferring run updates.
    pub fn unview_batch(&self, ranges: &[(usize, u64)]) -> Result<()> {
        let _send = self.send_after();
        let mut clean = Vec::with_capacity(ranges.len());
        for &(at, len) in ranges {
            if len == 0 {
                continue;
            }
            Self::check_range(at, len)?;
            clean.push((at, at + len as usize, len));
        }
        if clean.is_empty() {
            return Ok(());
        }
        let st = self.lock_state();
        let mut st = self.wait_for(st, |st| clean.iter().all(|&(s, e, _)| st.range_free(s, e)));
        let held = crate::span!("held unview_batch");
        for &(at, end, len) in &clean {
            let has_section_cpu = st.maps.range(..end).rev()
                .take_while(|(&ms, m)| ms + m.len as usize > at)
                .any(|(_, m)| m.cpu && st.chunks.get(&m.chunk).is_some_and(|c| c.handle.can_alias()));
            if has_section_cpu {
                os::check_cpu_view_range(at, len, 0)?;
            }
        }
        st.lazy_now = crate::binds::lazy_unbind_on();
        let mut removed = Vec::new();
        let mut fixups = Vec::new();
        for &(at, end, _) in &clean {
            match self.carve_with(&mut st, at, end, true, false) {
                Ok((rem, left_ms)) => {
                    removed.extend(rem);
                    fixups.push(left_ms.unwrap_or(at));
                }
                Err(e) => {
                    st.lazy_now = false;
                    return Err(e);
                }
            }
        }
        st.lazy_now = false;
        self.flush_run_fixups_with(&mut st, &mut fixups, Some(Self::MAX_RUN_BACKWALK));
        if !removed.iter().any(|r| r.2) {
            return Ok(());
        }
        let claim_ranges: Vec<(usize, usize)> = clean.iter().map(|&(s, e, _)| (s, e)).collect();
        let claim = st.claim(claim_ranges, vec![]);
        drop(held);
        drop(st);
        self.finish_unmap(&removed, claim);
        Ok(())
    }

    /// Carves every mapping of `chunks` (queueing their unbinds) and claims the removed ranges; the
    /// caller frees the chunks next, still under the lock, and calls `finish_unmap` after it.
    fn carve_chunks(&self, st: &mut State, chunks: &[u32]) -> Result<(Vec<(usize, u64, bool)>, Claim)> {
        let hits: Vec<(usize, u64)> = st.maps.iter().filter(|(_, m)| chunks.contains(&m.chunk)).map(|(&s, m)| (s, m.len)).collect();
        let mut removed = vec![];
        for (s, l) in hits {
            removed.extend(self.carve(st, s, s + l as usize, true)?);
        }
        let claim = st.claim(removed.iter().map(|&(a, l, _)| (a, a + l as usize)).collect(), vec![]);
        Ok((removed, claim))
    }

    /// Unmap the block and all its views (ranges stay reserved), free its
    /// memory. The caller guarantees the GPU is done with it.
    pub fn decommit(&self, block: &Block) -> Result<()> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        let st = self.lock_state();
        let chunks_of = |st: &State| st.blocks.get(&block.id).map(|b| b.extents.iter().map(|x| x.chunk).collect::<Vec<_>>());
        let mut st = self.wait_for(st, |st| chunks_of(st).is_none_or(|c| st.chunks_free(&c)));
        let held = crate::span!("held decommit");
        let bs = st.blocks.get(&block.id).ok_or(Error::UnknownBlock)?;
        let starts: Vec<usize> = bs.mappings.iter().copied().collect();
        let mut removed = vec![];
        for s in starts {
            if let Some(len) = st.maps.get(&s).map(|m| m.len) {
                removed.extend(self.carve(&mut st, s, s + len as usize, true)?);
            }
        }
        let claim = st.claim(removed.iter().map(|&(a, l, _)| (a, a + l as usize)).collect(), vec![]);
        let bs = st.blocks.remove(&block.id).unwrap();
        let mut needs_sync_reap = false;
        for x in bs.extents {
            if st.chunks.get(&x.chunk).is_some_and(|c| c.handle.needs_sync_reap()) {
                needs_sync_reap = true;
            }
            self.used[bs.kind.index()].fetch_sub(x.len, Relaxed);
            unsafe { self.free_piece(&mut st, x.chunk, x.chunk_off, x.len) };
        }
        drop(held);
        drop(st);
        if needs_sync_reap && self.order.can_reap_now(&self.device) {
            // Ensure the unbind flush completes and `vkFreeMemory` + `release_handle`
            // (`VirtualFree(..., MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)`) finish before
            // unclaiming the address range.
            self.wait_binds(u64::MAX);
            let mut st = self.lock_state();
            self.reap(&mut st);
            drop(st);
        }
        self.finish_unmap(&removed, claim);
        Ok(())
    }

    /// Change the CPU protection of `[addr, addr+len)` without moving memory.
    /// Only the parts this library maps are touched; GPU access is unaffected.
    pub fn protect(&self, addr: usize, len: u64, prot: Prot) -> Result<()> {
        Self::check_range(addr, len)?;
        let (s, e) = (addr, addr + len as usize);
        let st = self.lock_state();
        let mut st = self.wait_for(st, |st| st.range_free(s, e));
        let held = crate::span!("held protect");
        // (A GPU-only view has no CPU mapping to protect: an mprotect there would change the caller's reservation.)
        let parts: Vec<(usize, usize)> = st.maps.range(..e).rev().take_while(|(&ms, m)| ms + m.len as usize > s)
            .filter(|(_, m)| m.cpu).map(|(&ms, m)| (ms.max(s), (ms + m.len as usize).min(e))).collect();
        let claim = st.claim(vec![(s, e)], vec![]);
        drop(held);
        drop(st);
        let mut res = Ok(());
        for (a, b) in parts {
            if let Err(e) = unsafe { os::protect_range(a, b - a, prot) } {
                res = Err(e);
                break;
            }
        }
        let mut st = self.lock_state();
        self.unclaim(&mut st, claim);
        res
    }

    /// Reads `out.len()` bytes at title address `at` from the memory behind umem's mappings, whether the
    /// range is mapped for the CPU or not (a GPU-only view, [`Self::pool_view_gpu_only`], has no CPU
    /// mapping). Each piece through a temporary read-only mapping of its chunk, under the state lock: for
    /// the few reads where reading the address itself failed (vkback selfread.rs `peek_small`, GPU wait
    /// values the GPU writes into GPU-only pages). Err if any byte is not in one of umem's mappings.
    pub fn read_backing(&self, at: usize, out: &mut [u8]) -> Result<()> {
        let st = self.lock_state();
        let mut done = 0;
        while done < out.len() {
            let a = at + done;
            let Some((&ms, m)) = st.maps.range(..=a).next_back().filter(|(&ms, m)| a < ms + m.len as usize) else {
                return Err(Error::Invalid("read_backing: address not in a umem mapping"));
            };
            let n = (out.len() - done).min(ms + m.len as usize - a);
            let off = m.chunk_off + (a - ms) as u64;
            let handle = &st.chunks[&m.chunk].handle;
            unsafe { os::read_backing(handle, off, &mut out[done..done + n])? };
            done += n;
        }
        Ok(())
    }

    /// A physical page pool of `size` bytes of `kind`, backed on demand in
    /// `chunk_size` buffer objects (e.g. 2-64 MiB) the first time a view
    /// shows them. Nothing is allocated here.
    pub fn create_pool(&self, kind: Kind, size: u64, chunk_size: u64) -> Result<Pool> {
        if size == 0 || chunk_size == 0 || chunk_size % PAGE != 0 || chunk_size > self.max_bo || size % chunk_size != 0 {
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
        self.pool_view_with(pool, offset, len, at, want, false)
    }

    /// [`Self::pool_view`], with the kind for the chunks this view backs (`None`: the pool's kind). The caller
    /// knows how the title reaches the pages through this view (boxon-hle viewspace.rs: a GPU-only or
    /// write-combined view space asks for VRAM, a cached CPU one for GTT cached); a chunk keeps the kind it
    /// was first backed in. VRAM spills to GTT write-combined when full, as for the pool's own kind.
    pub fn pool_view_as(&self, pool: Pool, offset: u64, len: u64, at: usize, want: Option<Kind>) -> Result<()> {
        self.pool_view_with(pool, offset, len, at, want, true)
    }

    fn pool_view_with(&self, pool: Pool, offset: u64, len: u64, at: usize, want: Option<Kind>, cpu: bool) -> Result<()> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        Self::check_range(at, len)?;
        if cpu {
            os::check_cpu_view_range(at, len, offset)?;
            if !self.supports_host_alias() {
                return Err(Error::Invalid("host CPU view aliasing unsupported by Vulkan driver"));
            }
        }
        // Chunks made outside the lock for this view: (pool chunk index, objects, kind got).
        let mut made: Vec<(usize, crate::RawChunk, Kind)> = Vec::new();
        let result = loop {
            let st = self.lock_state();
            let mut st = self.wait_for(st, |st| st.range_free(at, at + len as usize));
            let held = crate::span!("held pool_view");
            let Some(p) = st.pools.get(&pool.0) else { break Err(Error::UnknownBlock) };
            let (size, cs, block, kind) = (p.size, p.chunk_size, p.block, want.unwrap_or(p.kind));
            if offset % PAGE != 0 || offset.checked_add(len).map_or(true, |e| e > size) {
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
                            if let Err(e) = self.insert_mapping_with(&mut st, dst, plen, block, chunk, chunk_off, true, false, !old.is_empty(), false) {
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
            break self.map_pieces(block, &pieces, claim, true, cpu);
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
        let mut made: Vec<(usize, crate::RawChunk, Kind)> = Vec::new();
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
                if offset % PAGE != 0 || offset.checked_add(len).map_or(true, |e| e > size) {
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
                if let Err(e) = self.insert_mapping_with(&mut st, dst, plen, block, chunk, chunk_off, true, false, !old.is_empty() || was_unviewed, false) {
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
    pub fn pool_view_cpu_batch(&self, pool: Pool, ops: &[(u64, u64, usize, Option<Kind>)], is_host_range: bool) -> Result<()> {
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
        let (mut st, res) = self.run_cpu_batch_rounds(st, pool, block, cs, &rounds);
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
                if let Err(e) = self.insert_mapping_with(&mut st, dst, len, block, chunk, chunk_off, true, true, !old.is_empty() || was_unviewed, false) {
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

    /// Runs deferred `set_runs_before` updates in descending address order so rising multi-piece
    /// batches update each predecessor mapping at most once (O(K) instead of O(K^2)).
    fn flush_run_fixups(&self, st: &mut State, fixups: &mut Vec<usize>) {
        self.flush_run_fixups_with(st, fixups, None);
    }

    fn flush_run_fixups_with(&self, st: &mut State, fixups: &mut Vec<usize>, max_steps: Option<usize>) {
        if fixups.is_empty() {
            return;
        }
        fixups.sort_unstable();
        fixups.dedup();
        for &at in fixups.iter().rev() {
            self.set_runs_before_capped(st, at, max_steps);
        }
    }

    /// Makes the pool chunks `missing` (indices) of `size` bytes in `kind`, without the state lock:
    /// a VRAM pool spills to GTT write-combined when VRAM is full. On failure the ones made are freed.
    unsafe fn make_pool_chunks(&self, missing: &[usize], kind: Kind, size: u64) -> Result<Vec<(usize, crate::RawChunk, Kind)>> {
        let mut made = Vec::with_capacity(missing.len());
        for &idx in missing {
            // `can_grow` reads `held`, which counts a chunk once it is entered, so the chunks this call
            // made already count here. (Callers allocating at the same time can still pass
            // `vram_limit` by the chunks in flight, one view's worth each; the driver's heap budget,
            // the other test, counts the memory at once.)
            let pending = made.iter().filter(|m: &&(usize, crate::RawChunk, Kind)| m.2 == kind).count() as u64 * size;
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
        let (first, last) = ((offset + cs - 1) / cs, (offset + len) / cs);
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

#[derive(Default)]
struct CpuRound {
    unviews: Vec<(usize, usize)>,
    views: Vec<(u64, u64, usize)>,
    view_ranges: Vec<(usize, usize)>,
}

fn intervals_overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Splits `ops` into sequential rounds where each round runs disjoint `unviews` followed by
/// disjoint `views`, starting a new round only when an op overlaps an earlier `view` in the
/// current round.
fn split_cpu_batch_rounds(ops: &[(u64, u64, usize, Option<Kind>)]) -> Vec<CpuRound> {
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

fn merge_ranges(ranges: &mut Vec<(usize, usize)>) {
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

fn merge_u64_ranges(ranges: &mut Vec<(usize, u64)>) {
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

fn coalesce_unmap_ranges(removed: &[(usize, u64, bool)]) -> Vec<(usize, u64)> {
    let mut out: Vec<(usize, u64)> = removed.iter().filter(|r| r.2).map(|&(a, l, _)| (a, l)).collect();
    merge_u64_ranges(&mut out);
    out
}

/// Expands `views` across `cs`-sized pool chunks and coalesces adjacent pieces contiguous in
/// `(dst, chunk, chunk_off)`.
fn expand_and_coalesce_pieces(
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
fn coalesce_cpu_pieces(pieces: &mut Vec<(usize, u64, u32, u64, OsHandle)>) {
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

fn subtract_intervals(base: &[(usize, u64)], sub: &[(usize, usize)]) -> Vec<(usize, u64)> {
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

fn intersect_intervals(base: &[(usize, u64)], target: (usize, usize)) -> Vec<(usize, u64)> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesces_adjacent_unviews_and_same_chunk_cpu_pieces() {
        let unviews = vec![(0x30000, 0x10000, true), (0x10000, 0x10000, true), (0x20000, 0x10000, false), (0x20000, 0x10000, true)];
        // Note: (0x20000, 0x10000, false) is GPU-only so skipped; (0x10000..0x20000) and (0x20000..0x40000) merge!
        assert_eq!(coalesce_unmap_ranges(&unviews), vec![(0x10000, 0x30000)]);

        let mut pieces = vec![
            (0x20000, 0x10000, 1, 0x10000, OsHandle::fake(10)),
            (0x10000, 0x10000, 1, 0x00000, OsHandle::fake(10)),
            // Same chunk & contiguous dst, but non-contiguous chunk_off -> stays separate.
            (0x30000, 0x10000, 1, 0x40000, OsHandle::fake(10)),
            // Different chunk -> stays separate.
            (0x40000, 0x10000, 2, 0x00000, OsHandle::fake(11)),
        ];
        coalesce_cpu_pieces(&mut pieces);
        assert_eq!(pieces, vec![
            (0x10000, 0x20000, 1, 0x00000, OsHandle::fake(10)),
            (0x30000, 0x10000, 1, 0x40000, OsHandle::fake(10)),
            (0x40000, 0x10000, 2, 0x00000, OsHandle::fake(11)),
        ]);
    }

    #[test]
    fn cpu_batch_rounds_preserve_overlap_order_and_subtract_covered_unmaps() {
        // [unview(A), view(A)] stays 1 round; [view(B), unview(B)] splits into 2 rounds.
        let ops = vec![
            (u64::MAX, 0x20000, 0x100000, None),
            (0, 0x10000, 0x100000, None),
            (0x10000, 0x10000, 0x200000, None),
            (u64::MAX, 0x10000, 0x200000, None),
        ];
        let rounds = split_cpu_batch_rounds(&ops);
        assert_eq!(rounds.len(), 2);
        assert_eq!(rounds[0].unviews, vec![(0x100000, 0x120000)]);
        assert_eq!(rounds[0].views, vec![(0, 0x10000, 0x100000), (0x10000, 0x10000, 0x200000)]);
        assert_eq!(rounds[1].unviews, vec![(0x200000, 0x210000)]);
        assert!(rounds[1].views.is_empty());

        assert_eq!(
            subtract_intervals(&[(0x100000, 0x40000)], &[(0x100000, 0x110000), (0x120000, 0x130000)]),
            vec![(0x110000, 0x10000), (0x130000, 0x10000)],
        );
    }

    fn unclaim_test(state: &std::sync::Mutex<State>, idle: &std::sync::Condvar, c: Claim) {
        let mut st = lockwait::lock(state).unwrap();
        for (s, _) in c.ranges {
            st.busy.remove(&s);
        }
        for ch in c.chunks {
            if let Some(n) = st.busy_chunks.get_mut(&ch) {
                *n -= 1;
                if *n == 0 {
                    st.busy_chunks.remove(&ch);
                }
            }
        }
        if st.waiters > 0 {
            idle.notify_all();
        }
    }

    fn record_dummy_map(st: &mut State, addr: usize, len: u64, block: u64, chunk: u32, chunk_off: u64) {
        st.maps.insert(
            addr,
            crate::Mapping { len, block, recs: Vec::new(), chunk, chunk_off, run: len, cpu: true },
        );
    }

    #[test]
    fn commit_extents_preserves_suballoc_dedicated_multi_extent_and_spill_semantics() {
        use crate::{KIB, MIB};
        use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering::Relaxed};
        use std::sync::{Condvar, Mutex};

        let state = Mutex::new(State::new());
        let idle = Condvar::new();
        let held: [std::sync::atomic::AtomicU64; 3] = Default::default();
        let used: [std::sync::atomic::AtomicU64; 3] = Default::default();
        let chunk_size = 512 * KIB;
        let max_bo = MIB;
        let next_fd = AtomicI32::new(100);
        let live_raw = AtomicUsize::new(0);
        let vram_cap = 2 * MIB;

        let make = |k: Kind, _sz: u64| {
            assert!(state.try_lock().is_ok(), "state lock must not be held during make_chunk ({k:?})");
            live_raw.fetch_add(1, Relaxed);
            Ok(crate::RawChunk::fake(next_fd.fetch_add(1, Relaxed)))
        };
        let free = |_raw: crate::RawChunk| {
            live_raw.fetch_sub(1, Relaxed);
        };
        let can_grow = |k: Kind, sz: u64, pending: u64| {
            assert!(state.try_lock().is_ok(), "state lock must not be held during can_grow ({k:?})");
            k != Kind::Vram || held[0].load(Relaxed) + pending + sz <= vram_cap
        };

        // 1. Small commit (<= chunk_size / 2) creates one shared chunk; next aligned small commit reuses it.
        let p1 = prepare_commit_extents(
            &state, &idle, &held, &used, chunk_size, max_bo, true, Kind::Vram, 0x1000_0000, 4 * KIB,
            can_grow, make, free, |_| {},
        ).unwrap();
        assert_eq!(p1.kind_got, Kind::Vram);
        assert_eq!(p1.extents.len(), 1);
        assert_eq!((p1.extents[0].block_off, p1.extents[0].chunk_off, p1.extents[0].len), (0, 0, 4 * KIB));
        {
            let mut st = state.lock().unwrap();
            record_dummy_map(&mut st, 0x1000_0000, 4 * KIB, p1.id, p1.extents[0].chunk, p1.extents[0].chunk_off);
            assert_eq!(st.stats.chunks_created, 1);
            assert!(!st.chunks[&p1.extents[0].chunk].dedicated);
        }
        unclaim_test(&state, &idle, p1.claim);

        let p2 = prepare_commit_extents(
            &state, &idle, &held, &used, chunk_size, max_bo, true, Kind::Vram, 0x1001_0000, 64 * KIB,
            can_grow, make, free, |_| {},
        ).unwrap();
        assert_eq!(p2.extents[0].chunk, p1.extents[0].chunk, "64 KiB reuses existing shared chunk");
        assert_eq!(p2.extents[0].chunk_off, 64 * KIB, ">= 64 KiB piece is 64 KiB aligned");
        unclaim_test(&state, &idle, p2.claim);

        // 2. Dedicated commit (> chunk_size / 2): creates dedicated chunk of exact size.
        let p3 = prepare_commit_extents(
            &state, &idle, &held, &used, chunk_size, max_bo, true, Kind::Vram, 0x1010_0000, 384 * KIB,
            can_grow, make, free, |_| {},
        ).unwrap();
        assert_eq!(p3.extents.len(), 1);
        assert_ne!(p3.extents[0].chunk, p1.extents[0].chunk);
        assert!(state.lock().unwrap().chunks[&p3.extents[0].chunk].dedicated);
        unclaim_test(&state, &idle, p3.claim);

        // 3. Multi-extent (> max_bo): 1 MiB dedicated + 128 KiB suballocated from shared chunk.
        let p4 = prepare_commit_extents(
            &state, &idle, &held, &used, chunk_size, max_bo, true, Kind::Vram, 0x1100_0000, max_bo + 128 * KIB,
            can_grow, make, free, |_| {},
        ).unwrap();
        assert_eq!(p4.kind_got, Kind::Vram);
        assert_eq!(p4.extents.len(), 2);
        assert_eq!(p4.extents[0].block_off, 0);
        assert_eq!(p4.extents[0].len, max_bo);
        assert_eq!(p4.extents[1].block_off, max_bo);
        assert_eq!(p4.extents[1].len, 128 * KIB);
        assert_eq!(p4.extents[1].chunk, p1.extents[0].chunk, "tail piece suballocated from existing shared chunk");
        unclaim_test(&state, &idle, p4.claim);
        assert_eq!(held[Kind::Vram.index()].load(Relaxed), 512 * KIB + 384 * KIB + max_bo);

        // 4. VRAM full on a multi-extent commit (piece 0 would fit vram_cap, piece 1 exceeds it):
        //    spills cleanly to GttWriteCombined and frees any tentative VRAM RawChunk made outside the lock.
        let mut logs = Vec::new();
        let before_raw = live_raw.load(Relaxed);
        let p5 = prepare_commit_extents(
            &state, &idle, &held, &used, chunk_size, max_bo, true, Kind::Vram, 0x1200_0000, max_bo + 128 * KIB,
            can_grow, make, free, |m| logs.push(m.to_owned()),
        ).unwrap();
        assert_eq!(p5.kind_got, Kind::GttWriteCombined);
        assert_eq!(p5.extents.len(), 2);
        assert_eq!(state.lock().unwrap().stats.spills, 1);
        assert_eq!(logs.len(), 1);
        assert!(logs[0].contains("spilling"));
        // Only the two GTT-WC chunks created for p5 remain live; no leaked VRAM raw chunk.
        assert_eq!(live_raw.load(Relaxed), before_raw + 2);
        unclaim_test(&state, &idle, p5.claim);

        // 5. Overlap discovered after make_chunk frees the unused RawChunk cleanly.
        let before_overlap = live_raw.load(Relaxed);
        let err = prepare_commit_extents(
            &state, &idle, &held, &used, chunk_size, max_bo, true, Kind::GttCached, 0x1000_0000, 4 * KIB,
            can_grow, make, free, |_| {},
        );
        assert!(matches!(err, Err(Error::Overlap)));
        assert_eq!(live_raw.load(Relaxed), before_overlap);

        // 6. Unused RawChunk when another thread adds a shared chunk while make_chunk is in flight.
        let before_unused = live_raw.load(Relaxed);
        let p6 = prepare_commit_extents(
            &state, &idle, &held, &used, chunk_size, max_bo, true, Kind::GttCached, 0x1300_0000, 4 * KIB,
            can_grow,
            |k, sz| {
                // Simulate another thread inserting a GttCached chunk while we dropped state.
                {
                    let mut st = state.lock().unwrap();
                    st.enter_chunk(&held, k, sz, false, crate::RawChunk::fake(999));
                }
                make(k, sz)
            },
            free,
            |_| {},
        ).unwrap();
        // The extra RawChunk from `make` was freed unused because p6 carved from chunk 999!
        assert_eq!(live_raw.load(Relaxed), before_unused);
        assert_eq!(p6.handles, vec![OsHandle::fake(999)]);
        unclaim_test(&state, &idle, p6.claim);
    }

    #[test]
    fn commit_extents_releases_state_lock_during_chunk_creation_and_concurrent_pool_batch() {
        use crate::KIB;
        use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering::Relaxed};
        use std::sync::{Arc, Barrier, Condvar, Mutex};

        let state = Arc::new(Mutex::new(State::new()));
        let idle = Arc::new(Condvar::new());
        let held: Arc<[std::sync::atomic::AtomicU64; 3]> = Arc::new(Default::default());
        let used: Arc<[std::sync::atomic::AtomicU64; 3]> = Arc::new(Default::default());
        let live_raw = Arc::new(AtomicUsize::new(0));
        let next_fd = Arc::new(AtomicI32::new(200));

        let entered_make = Arc::new(Barrier::new(2));
        let pool_done = Arc::new(Barrier::new(2));

        let t1 = {
            let state = Arc::clone(&state);
            let idle = Arc::clone(&idle);
            let held = Arc::clone(&held);
            let used = Arc::clone(&used);
            let live_raw = Arc::clone(&live_raw);
            let next_fd = Arc::clone(&next_fd);
            let entered_make = Arc::clone(&entered_make);
            let pool_done = Arc::clone(&pool_done);
            std::thread::spawn(move || {
                let prep = prepare_commit_extents(
                    &state, &idle, &held, &used, 512 * KIB, 1024 * KIB, true, Kind::Vram, 0x2000_0000, 64 * KIB,
                    |_, _, _| true,
                    |_, _| {
                        assert!(state.try_lock().is_ok(), "state must be unlocked during make_chunk");
                        entered_make.wait();
                        pool_done.wait();
                        live_raw.fetch_add(1, Relaxed);
                        Ok(crate::RawChunk::fake(next_fd.fetch_add(1, Relaxed)))
                    },
                    |_| {
                        live_raw.fetch_sub(1, Relaxed);
                    },
                    |_| {},
                ).unwrap();
                unclaim_test(&state, &idle, prep.claim);
                prep.kind_got
            })
        };

        // Thread 2 simulates prepare_pool_batch running uncontended while Thread 1 is inside make_chunk.
        entered_make.wait();
        {
            let st = state.try_lock().expect("prepare_pool_batch must acquire Memory::state without waiting on commit_prot make_chunk");
            let mut st = wait_for_cond(&idle, st, |st| st.range_free(0x3000_0000, 0x3001_0000));
            let c = st.enter_chunk(&held, Kind::GttCached, 512 * KIB, false, crate::RawChunk::fake(500));
            record_dummy_map(&mut st, 0x3000_0000, 64 * KIB, 0, c, 0);
        }
        pool_done.wait();
        assert_eq!(t1.join().unwrap(), Kind::Vram);

        // Concurrent overlapping commits: winner claims & maps, loser waits for claim and gets Error::Overlap without leaking.
        let both_in_make = Arc::new(Barrier::new(2));
        let winner_claimed = Arc::new((Mutex::new(false), Condvar::new()));
        let spawn_racer = |winner: bool| {
            let state = Arc::clone(&state);
            let idle = Arc::clone(&idle);
            let held = Arc::clone(&held);
            let used = Arc::clone(&used);
            let live_raw = Arc::clone(&live_raw);
            let next_fd = Arc::clone(&next_fd);
            let both_in_make = Arc::clone(&both_in_make);
            let winner_claimed = Arc::clone(&winner_claimed);
            std::thread::spawn(move || {
                let res = prepare_commit_extents(
                    &state, &idle, &held, &used, 512 * KIB, 1024 * KIB, true, Kind::GttWriteCombined, 0x4000_0000, 64 * KIB,
                    |_, _, _| true,
                    |_, _| {
                        both_in_make.wait();
                        if !winner {
                            let (lk, cv) = &*winner_claimed;
                            let mut done = lk.lock().unwrap();
                            while !*done {
                                done = cv.wait(done).unwrap();
                            }
                        }
                        live_raw.fetch_add(1, Relaxed);
                        Ok(crate::RawChunk::fake(next_fd.fetch_add(1, Relaxed)))
                    },
                    |_| {
                        live_raw.fetch_sub(1, Relaxed);
                    },
                    |_| {},
                );
                if winner {
                    let prep = res.unwrap();
                    {
                        let (lk, cv) = &*winner_claimed;
                        *lk.lock().unwrap() = true;
                        cv.notify_all();
                    }
                    // Hold claim briefly, then publish mapping and unclaim.
                    {
                        let mut st = state.lock().unwrap();
                        record_dummy_map(&mut st, 0x4000_0000, 64 * KIB, prep.id, prep.extents[0].chunk, prep.extents[0].chunk_off);
                    }
                    unclaim_test(&state, &idle, prep.claim);
                    Ok(())
                } else {
                    res.map(|_| ())
                }
            })
        };

        let rw = spawn_racer(true);
        let rl = spawn_racer(false);
        assert!(rw.join().unwrap().is_ok());
        assert!(matches!(rl.join().unwrap(), Err(Error::Overlap)));
        // 1 chunk for t1 (Vram), 1 chunk for rw (GttWC); rl's unused chunk was freed!
        assert_eq!(live_raw.load(Relaxed), 2);
    }
}
