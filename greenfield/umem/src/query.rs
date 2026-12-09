//! Lock-free CPU-to-GPU address translation, backing queries, and `host_range` registration.
//!
//! All lookup methods read `Memory::lookup` (a lock-free 3-level page table) and `Memory::host_cache`
//! without acquiring `Memory::state`. Concurrent writes from `insert_mapping` / `carve` cause the
//! affected slot to transiently read as unmapped (`Lookup::busy_answers`) rather than blocking
//! renderer or worker threads behind OS `mmap`/`munmap` syscalls.
//!
//! `host_range` updates `HostCache` on its slow path under `Memory::state` (`State::add_host`) so
//! `check_reach` and lock-free callers share a consistent monotonic view of caller-owned windows.

use crate::{slow_read, GpuLocation, Kind, Memory, State, WIN_SIZE};
use ash::vk;

impl Memory {
    /// `[start, start + len)` is the caller's own address space, never a title address: boxon-hle's
    /// pool window (umem.rs `reserve_window`, above 2^41 on purpose), through which our HLE writers
    /// (DirectStorage ...) reach pool pages. No shader reaches it, so the title window need not hold
    /// it, and a mapping there past the window's end is no rule-32 error. Mappings at any other address
    /// past the end still are. Ranges only grow (the window is never given back).
    pub fn host_range(&self, start: usize, len: u64) {
        if self.host_cache.contains(start, len) {
            return;
        }
        let mut st = self.lock_state();
        self.add_host_locked(&mut st, start, len);
    }

    pub(crate) fn add_host_locked(&self, st: &mut State, start: usize, len: u64) {
        let (ms, me) = st.add_host(start, len);
        self.host_cache.insert(ms, me);
    }

    /// Translate a CPU address inside a block or view to where the GPU sees
    /// it: (buffer, offset in buffer, device address). Lock-free.
    #[inline]
    pub fn gpu_address_of(&self, cpu: usize) -> Option<(vk::Buffer, u64, u64)> {
        self.locate(cpu).map(|l| (l.buffer, l.offset, l.device_address))
    }

    /// The memory kinds that back `[cpu, cpu + len)` where umem maps it (none: not umem memory).
    /// Lock-free, from the lookup's records, skipping empty spans of the tree (it took the state lock before,
    /// which title threads hold while they map: the renderer waited there for every texture's provider call and
    /// every `cpu_read_ok`; streaming.md, s1). A mapping being replaced meanwhile reads as not mapped, as in `locate`.
    pub fn kinds_in(&self, cpu: usize, len: u64) -> Vec<Kind> {
        let end = (cpu as u64).saturating_add(len.max(1));
        let mut at = cpu as u64;
        let mut out = vec![];
        while at < end {
            match self.lookup.get_or_gap(at) {
                Ok(d) => {
                    let k = Kind::ALL[d.kind as usize];
                    if !out.contains(&k) {
                        out.push(k);
                    }
                    at = d.start + d.len;
                }
                Err(next) => at = next,
            }
        }
        out
    }

    /// The device memory behind CPU address `cpu` (for an image bound in place over title memory):
    /// (memory, offset in it, bytes that follow in the same mapping and chunk, memory type index).
    /// Lock-free from the lookup's record (the state lock and a walk of the following mappings before: 98 µs a
    /// call while textures stream in, most of it waiting for the lock; streaming.md, s1). The bytes that follow
    /// are the record's run (mappings that continue in the same chunk), cut at the chunk's end.
    pub fn memory_of(&self, cpu: usize) -> Option<(vk::DeviceMemory, u64, u64, u32)> {
        let d = self.lookup.get(cpu as u64)?;
        let delta = cpu as u64 - d.start;
        let off = d.memory_off + delta;
        if off >= d.memory_size {
            return None;
        }
        Some((<vk::DeviceMemory as vk::Handle>::from_raw(d.memory), off, (d.run - delta).min(d.memory_size - off), d.mem_type))
    }

    /// The checked entry point for CPU reads of title memory by our own code (HLE, vkback):
    /// false when part of the range is VRAM or write-combined GTT, which the CPU reads at
    /// 0.02-0.16 GB/s. Such reads are counted per caller ([`slow_read`]); the caller should not
    /// read (or read only what it must, from RAM staging).
    pub fn cpu_read_ok(&self, cpu: usize, len: u64, caller: &'static str) -> bool {
        let slow = self.kinds_in(cpu, len).iter().any(|k| matches!(k, Kind::Vram | Kind::GttWriteCombined));
        if slow {
            slow_read(caller, len);
        }
        !slow
    }

    /// Bytes from `cpu` on that are one GPU range over committed memory in `locate`'s buffer: the mappings that follow
    /// in the same buffer object at the following offsets (the record's `run`, kept by `set_runs_before`). Sparse
    /// mode can reach further (`locate_span` with a length). `locate`'s `remaining` ends at the first
    /// mapping's end (pool views are 64 KiB mappings). Lock-free: it ran per buffer view write on the renderer
    /// thread, and through the state lock and the mapping tree it cost 8.5 % of that thread (perf-2 p16).
    #[inline]
    pub fn span_of(&self, cpu: usize) -> Option<u64> {
        let d = self.lookup.get(cpu as u64)?;
        Some(d.run - (cpu as u64 - d.start))
    }

    /// `locate`, with `remaining` reaching as far as `span_of` when `len` goes past the first mapping:
    /// one lookup for both.
    #[inline]
    pub fn locate_span(&self, cpu: usize, len: u64) -> Option<GpuLocation> {
        let d = self.lookup.get(cpu as u64)?;
        let delta = cpu as u64 - d.start;
        let offset = d.buffer_offset + delta;
        let mut remaining = d.len - delta;
        if len > remaining {
            let run = d.run - delta;
            remaining = remaining.max(if len > run { self.committed_from(cpu, len) } else { run });
        }
        Some(GpuLocation { buffer: <vk::Buffer as vk::Handle>::from_raw(d.buffer), offset, device_address: d.device_base + offset, remaining })
    }

    /// Sparse-window mode, for a view longer than its run: the committed bytes from `cpu` on, looked at up to `len`, in
    /// mappings that follow in title address whatever chunk backs them (each is bound at its own place in the window),
    /// cut at the window's end. A hole (an uncommitted page) ends it: what an unbound sparse page reads is not defined
    /// without residencyNonResidentStrict (spans review #14). Only views longer than one chunk's run come here.
    ///
    /// Lock-free, hopping run by run through the lookup (each record's `run` reaches the end of its chunk's run, the
    /// next record starts where that ends or there is a hole). It walked the mapping tree 64 KiB mapping by mapping
    /// under the state lock before: 5.4 % of the renderer thread in the world (perf5 f1, whole-buffer views over
    /// pools), and the lock is the one title threads map under. A record read while its mapping is replaced reads as
    /// a hole, as `locate` and `span_of` do.
    fn committed_from(&self, cpu: usize, len: u64) -> u64 {
        let cpu = cpu as u64;
        let win = WIN_SIZE - (cpu & (WIN_SIZE - 1));
        let want = len.min(win);
        let Some(d) = self.lookup.get(cpu) else { return 0 };
        let mut end = d.start + d.run;
        while end - cpu < want {
            match self.lookup.get(end) {
                Some(n) if n.start == end => end = n.start + n.run,
                _ => break,
            }
        }
        (end - cpu).min(win)
    }

    /// Where the bytes at `cpu` live: (backing address, bytes left in the mapping). The backing address is the
    /// device address of the page in its buffer object (chunk), so two views of the same pages (a texture's own view
    /// and the pool window DirectStorage writes through) give the same value. `locate`'s device address
    /// does not: it is the view's place in the window (bias + title address), one per view.
    /// Lock-free, from the lookup's record (as `locate`). It took the state lock before, which title threads map under:
    /// 539 ms per 5 s of the renderer thread, mostly off the CPU, while textures stream in (streaming.md, b2), since
    /// `title_written` asks per 64 KiB page. Bytes left: to the end of the record (a mapping's part in one window),
    /// at most the mapping's; a record read while its mapping is replaced reads as not mapped.
    pub fn backing_of(&self, cpu: usize) -> Option<(u64, u64)> {
        let d = self.lookup.get(cpu as u64)?;
        let delta = cpu as u64 - d.start;
        Some((d.backing + delta, d.len - delta))
    }

    /// Like `gpu_address_of`, plus how many bytes remain in the mapping.
    #[inline]
    pub fn locate(&self, cpu: usize) -> Option<GpuLocation> {
        let d = self.lookup.get(cpu as u64)?;
        let delta = cpu as u64 - d.start;
        let offset = d.buffer_offset + delta;
        Some(GpuLocation { buffer: <vk::Buffer as vk::Handle>::from_raw(d.buffer), offset,
            device_address: d.device_base + offset, remaining: d.len - delta })
    }
}
