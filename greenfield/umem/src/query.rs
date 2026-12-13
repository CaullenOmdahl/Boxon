//! Lock-free CPU-to-GPU address translation, backing queries, and `host_range` registration.
//!
//! All lookup methods read `Memory::lookup` (a lock-free 3-level page table) and `Memory::host_cache`
//! without acquiring `Memory::state`. Concurrent writes from `insert_mapping` / `carve` cause the
//! affected slot to transiently read as unmapped (`Lookup::busy_answers`) rather than blocking
//! renderer or worker threads behind OS `mmap`/`munmap` syscalls.
//!
//! `host_range` updates `HostCache` on its slow path under `Memory::state` (`State::add_host`) so
//! `check_reach` and lock-free callers share a consistent monotonic view of caller-owned windows.

use crate::lookup::{Lookup, RecordData};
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

    /// Lock-free, zero-allocation check whether every byte of `[cpu, cpu + len)` is mapped with
    /// `Kind == want` (with no unmapped gaps).
    #[inline]
    pub fn is_all_kind(&self, cpu: usize, len: u64, want: Kind) -> bool {
        all_kind_in(&self.lookup, cpu as u64, len, want)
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
        span_in(&self.lookup, cpu as u64, len)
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

fn all_kind_in(lookup: &Lookup, cpu: u64, len: u64, want: Kind) -> bool {
    let want_id = want as u64;
    let end = cpu.saturating_add(len.max(1));
    let mut at = cpu;
    while at < end {
        match lookup.get_or_gap(at) {
            Ok(d) if d.kind == want_id => at = d.start + d.len,
            _ => return false,
        }
    }
    true
}

/// [`Memory::locate_span`] over `lookup`.
#[inline]
fn span_in(lookup: &Lookup, cpu: u64, len: u64) -> Option<GpuLocation> {
    let d = lookup.get(cpu)?;
    let delta = cpu - d.start;
    let offset = d.buffer_offset + delta;
    let mut remaining = d.len - delta;
    if len > remaining {
        let run = d.run - delta;
        remaining = remaining.max(if len > run { committed_from(lookup, cpu, len) } else { run });
    }
    Some(GpuLocation { buffer: <vk::Buffer as vk::Handle>::from_raw(d.buffer), offset, device_address: d.device_base + offset, remaining })
}

/// Whether `next` carries on `from`'s GPU range: the same buffer, as far into it as into the address range.
/// True for every pair of mappings bound in one window (their buffer offset is their address in it), and for
/// unbound ones (#236, #260) only inside one chunk at the following chunk offsets.
fn continues(from: &RecordData, next: &RecordData) -> bool {
    next.buffer == from.buffer
        && next.device_base == from.device_base
        && next.buffer_offset == from.buffer_offset.wrapping_add(next.start - from.start)
}

/// For a view longer than its run: the committed bytes from `cpu` on, looked at up to `len`, that are one
/// range of `cpu`'s buffer, cut at the window's end. In the title window that is every mapping that follows in
/// title address, whatever chunk backs it (each is bound at its own place). A hole (an uncommitted page) ends
/// it: what an unbound sparse page reads is not defined without residencyNonResidentStrict (spans review #14).
/// Only views longer than one chunk's run come here.
///
/// Lock-free, hopping run by run through the lookup (each record's `run` reaches the end of its chunk's run, the
/// next record starts where that ends or there is a hole). It walked the mapping tree 64 KiB mapping by mapping
/// under the state lock before: 5.4 % of the renderer thread in the world (perf5 f1, whole-buffer views over
/// pools), and the lock is the one title threads map under. A record read while its mapping is replaced reads as
/// a hole, as `locate` and `span_of` do.
///
/// INVARIANT (#260): the range ends where the next record names another buffer or offset ([`continues`]). An
/// unbound mapping's records name its chunk's buffer: running past it reads outside that buffer, and running
/// from a window-bound record into an unbound one reads window pages nothing is bound to.
fn committed_from(lookup: &Lookup, cpu: u64, len: u64) -> u64 {
    let win = WIN_SIZE - (cpu & (WIN_SIZE - 1));
    let want = len.min(win);
    let Some(d) = lookup.get(cpu) else { return 0 };
    let mut end = d.start + d.run;
    while end - cpu < want {
        match lookup.get(end) {
            Some(n) if n.start == end && continues(&d, &n) => end = n.start + n.run,
            _ => break,
        }
    }
    (end - cpu).min(win)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window_pieces;

    const PAGE: u64 = 0x1_0000;
    const BASE: u64 = 0x10_0000_0000;

    /// A 64 KiB record at page `i` naming `buffer` (device address `base`) at `offset`.
    fn rec(l: &Lookup, i: u64, buffer: u64, base: u64, offset: u64) {
        l.insert(RecordData { start: BASE + i * PAGE, len: PAGE, buffer, buffer_offset: offset, device_base: base, run: PAGE,
            backing: 0, memory: 0, memory_off: offset, memory_size: 1 << 30, kind: 0, mem_type: 0 }).unwrap();
    }

    #[test]
    fn window_bound_mappings_continue_whatever_chunk_backs_them_260() {
        let l = Lookup::new();
        // One window buffer, buffer offset = address in the window.
        for i in 0..4 {
            rec(&l, i, 7, 0x1000, BASE + i * PAGE);
        }
        assert_eq!(committed_from(&l, BASE, 4 * PAGE), 4 * PAGE);
        assert_eq!(committed_from(&l, BASE + 0x800, 8 * PAGE), 4 * PAGE - 0x800, "ends at the hole");
    }

    #[test]
    fn unbound_mappings_end_at_their_buffer_260() {
        let l = Lookup::new();
        rec(&l, 0, 11, 0xa000, 0); // chunk A
        rec(&l, 1, 11, 0xa000, PAGE); // chunk A, next offset
        rec(&l, 2, 12, 0xb000, 0); // chunk B
        rec(&l, 3, 12, 0xb000, 5 * PAGE); // chunk B, elsewhere
        assert_eq!(committed_from(&l, BASE, 4 * PAGE), 2 * PAGE, "chunk A's buffer ends there");
        assert_eq!(committed_from(&l, BASE + 2 * PAGE, 2 * PAGE), PAGE, "same buffer, offsets not contiguous");
    }

    #[test]
    fn a_window_span_does_not_run_into_an_unbound_neighbour_260() {
        let l = Lookup::new();
        rec(&l, 0, 7, 0x1000, BASE); // window
        rec(&l, 1, 11, 0xa000, 0); // unbound: nothing is bound at this window page
        rec(&l, 2, 7, 0x1000, BASE + 2 * PAGE); // window again
        assert_eq!(committed_from(&l, BASE, 3 * PAGE), PAGE);
    }

    #[test]
    fn an_unbound_mapping_across_a_window_boundary_ends_at_its_buffer_260() {
        let l = Lookup::new();
        // 4 pages, 2 each side of a window boundary, as the last 4 of an 8-page chunk's buffer.
        let (start, len, chunk_off, chunk_size) = (WIN_SIZE - 2 * PAGE, 4 * PAGE, 4 * PAGE, 8 * PAGE);
        let pieces: Vec<_> = window_pieces(start, len, len).collect();
        assert_eq!(pieces, [(start, 2 * PAGE, 4 * PAGE), (WIN_SIZE, 2 * PAGE, 2 * PAGE)]);
        for (s, piece, run) in pieces {
            let off = chunk_off + (s - start);
            l.insert(RecordData { start: s, len: piece, buffer: 11, buffer_offset: off, device_base: 0xa000, run,
                backing: 0, memory: 0, memory_off: off, memory_size: chunk_size, kind: 0, mem_type: 0 }).unwrap();
        }
        // From every page, for views shorter and longer than what is left (`run` and `committed_from` paths).
        for cpu in (start..start + len).step_by(PAGE as usize) {
            for want in 1..=8 {
                let at = span_in(&l, cpu, want * PAGE).unwrap();
                assert!(at.offset + at.remaining <= chunk_size, "{cpu:#x} +{want} pages: past the chunk's buffer");
            }
        }
        assert_eq!(span_in(&l, WIN_SIZE, 3 * PAGE).unwrap().remaining, 2 * PAGE);
    }

    #[test]
    fn all_kind_in_rejects_gaps_and_mismatched_kinds() {
        let l = Lookup::new();
        for i in 0..3 {
            let kind = if i == 2 { Kind::Vram } else { Kind::GttCached };
            l.insert(RecordData {
                start: BASE + i * PAGE,
                len: PAGE,
                buffer: 7,
                buffer_offset: i * PAGE,
                device_base: 0x1000,
                run: PAGE,
                backing: 0,
                memory: 0,
                memory_off: i * PAGE,
                memory_size: 1 << 30,
                kind: kind as u64,
                mem_type: 0,
            })
            .unwrap();
        }
        assert!(all_kind_in(&l, BASE, 2 * PAGE, Kind::GttCached));
        assert!(!all_kind_in(&l, BASE, 3 * PAGE, Kind::GttCached), "page 2 is Vram");
        assert!(!all_kind_in(&l, BASE, 4 * PAGE, Kind::GttCached), "page 3 is unmapped");
    }
}
