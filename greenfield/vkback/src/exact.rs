//! Buffer views that do not start on 4 bytes: each gets a copy of its title bytes ("home") in one
//! persistent buffer, refreshed before the first op of each sync epoch that reads it.
//!
//! Why a copy: a console buffer descriptor's base is a byte address (RDNA V# `base_address`, 48
//! bits, no alignment), and the title puts 16-bit data at addresses ending in 2 (the world's mesh
//! shaders, e.g. f607be37, read a 16-bit value per 4 bytes from such a view through its raw twin).
//! The translator lowers those reads to dword loads from the view's base, so the base must be the
//! exact byte. A Vulkan storage-buffer descriptor cannot start there (minStorageBufferOffsetAlignment),
//! a copy of the bytes from that address on can. Learnings: d3d12-path-gaps.md (the D3D12 path nulls
//! such raw twins instead, `move_raw` fails on vkd3d-proton's descriptors).
//!
//! The descriptors of a slot point at its view's home from the slot write on and never move, so ops
//! recorded earlier into the same command buffer (direct descriptors are written at once) still
//! read the copy made right before them. A home goes back to the free list only once the timeline
//! passes the batch that may still read it.
use crate::fx::HashMap;
use std::collections::BTreeMap;

/// Which view a home stands for: the descriptors it gets, and whether what an op writes into it
/// goes back into title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ExactKind {
    Shader,
    Unordered,
    Constant,
}

/// A view's title bytes: where they begin and how many.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub addr: u64,
    pub len: u64,
    pub kind: ExactKind,
}

/// Default size of the buffer the homes live in on >= 12 GiB VRAM GPUs.
pub(crate) const SIZE: u64 = 32 << 20;
/// Default largest view that gets a home on >= 12 GiB VRAM GPUs (the world's largest seen: 288 KB).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const MOST: u64 = SIZE / 4;

/// Scales the persistent unaligned-view copy buffer by usable device-local VRAM so neither low-VRAM
/// nor 16 GiB GPUs over-reserve 256 MiB for small unaligned buffer views (#194, #503).
pub(crate) fn exact_pool_bytes(vram_bytes: u64) -> u64 {
    if vram_bytes > 0 && vram_bytes <= crate::arena::LOW_USABLE_VRAM_BYTES {
        16 << 20
    } else if vram_bytes > 0 && vram_bytes < (12 << 30) {
        24 << 20
    } else {
        SIZE
    }
}

impl Key {
    /// Bytes the copy takes in the descriptor (whole dwords).
    pub(crate) fn bytes(&self) -> u64 {
        self.len.next_multiple_of(4)
    }

    /// Bytes the home takes: the copy, for an unordered view also a snapshot of it beside it (what
    /// the op changed is written back, `exact_write_back`).
    pub(crate) fn span(&self) -> u64 {
        let one = self.bytes().next_multiple_of(256);
        if self.kind == ExactKind::Unordered { 2 * one } else { one }
    }
}

struct Home {
    off: u64,
    refs: u32,
    due: bool,
    /// The sync epoch it was last copied in (`take_due`).
    copied: u64,
}

/// The homes, the slots that show them, and the ones read since the last op.
#[derive(Default)]
pub(crate) struct Homes {
    started: bool,
    cap: u64,
    free: BTreeMap<u64, u64>,
    homes: HashMap<Key, Home>,
    slots: HashMap<u32, Key>,
    due: Vec<Key>,
    /// Homes let go: (dual-timeline retirement epoch, offset, span) (`#264`).
    later: Vec<(crate::state::TimelineEpoch, u64, u64)>,
}

impl Homes {
    /// Slot `index` shows `key` from now on: the offset of its home, `None` when it gets none (too
    /// large, or no room). What the slot showed before is let go (`detach`).
    #[cfg(test)]
    pub(crate) fn attach(&mut self, index: u32, key: Key, serial: u64) -> Option<u64> {
        self.attach_with_cap(index, key, crate::state::TimelineEpoch::gfx_only(serial), SIZE)
    }

    pub(crate) fn attach_with_cap(&mut self, index: u32, key: Key, epoch: crate::state::TimelineEpoch, cap: u64) -> Option<u64> {
        self.detach(index, epoch);
        if !self.started {
            self.started = true;
            self.cap = cap.max(1);
            self.free.insert(0, self.cap);
        }
        if let Some(h) = self.homes.get_mut(&key) {
            h.refs += 1;
            self.slots.insert(index, key);
            return Some(h.off);
        }
        let most = self.cap / 4;
        if key.len == 0 || key.len > most {
            return None;
        }
        let off = crate::arena::take(&mut self.free, key.span(), 256)?;
        self.homes.insert(key, Home { off, refs: 1, due: false, copied: u64::MAX });
        self.slots.insert(index, key);
        Some(off)
    }

    /// Slot `index` shows no home any more; a home no slot shows goes back once both timelines
    /// pass `epoch` (the batches that may still read it, `#264`).
    pub(crate) fn detach(&mut self, index: u32, epoch: crate::state::TimelineEpoch) {
        let Some(key) = self.slots.remove(&index) else { return };
        let Some(h) = self.homes.get_mut(&key) else { return };
        h.refs -= 1;
        if h.refs == 0 {
            let off = h.off;
            self.homes.remove(&key);
            self.due.retain(|k| *k != key);
            self.later.push((epoch, off, key.span()));
        }
    }

    /// Slot `index` is read by the op being recorded: its home is copied before that op.
    pub(crate) fn read(&mut self, index: u32) {
        let Some(key) = self.slots.get(&index) else { return };
        if let Some(h) = self.homes.get_mut(key)
            && !h.due {
                h.due = true;
                self.due.push(*key);
            }
    }

    /// The view slot `index` shows a home of, and the home's offset.
    pub(crate) fn home_of(&self, index: u32) -> Option<(Key, u64)> {
        let key = self.slots.get(&index)?;
        Some((*key, self.homes.get(key)?.off))
    }

    pub(crate) fn any_due(&self) -> bool {
        !self.due.is_empty()
    }

    pub(crate) fn any_unordered_due(&self) -> bool {
        self.due.iter().any(|k| k.kind == ExactKind::Unordered)
    }

    pub(crate) fn clear_due(&mut self) {
        for k in self.due.drain(..) {
            if let Some(h) = self.homes.get_mut(&k) {
                h.due = false;
            }
        }
    }

    /// The homes read since the last call that were not copied in sync epoch `epoch` yet, with
    /// their offsets; they count as copied in it from now on. Within an epoch (no barrier between
    /// two ops) an op is not promised what an earlier one wrote (D3D12's and the console's
    /// contract: a UAV barrier orders them), so one copy per epoch reads what the op may rely on.
    pub(crate) fn take_due(&mut self, epoch: u64) -> Vec<(Key, u64)> {
        let due = std::mem::take(&mut self.due);
        due.into_iter()
            .filter_map(|k| {
                let h = self.homes.get_mut(&k)?;
                h.due = false;
                if h.copied == epoch {
                    return None;
                }
                h.copied = epoch;
                Some((k, h.off))
            })
            .collect()
    }

    /// A list starts: every home is copied again at its next read. The title may have written the
    /// bytes from the CPU between lists without a barrier the epochs see (the D3D12 path refreshes
    /// its copies per list, shadow.rs:5875-5877).
    pub(crate) fn stale_all(&mut self) {
        for h in self.homes.values_mut() {
            h.copied = u64::MAX;
        }
    }

    /// Both timelines passed `done`: homes let go before it are free again (`#264`).
    pub(crate) fn retire(&mut self, done: crate::state::TimelineEpoch) {
        if !self.later.iter().any(|l| l.0.is_reached(done)) {
            return;
        }
        // In place, so `later` keeps its capacity (as `VulkanBackend::retire`'s list).
        let passed: Vec<_> = self.later.extract_if(.., |l| l.0.is_reached(done)).collect();
        for (_, off, span) in passed {
            crate::arena::give(&mut self.free, off, span);
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Homes held and their bytes (diagnostics).
    pub(crate) fn usage(&self) -> (usize, u64) {
        (self.homes.len(), self.homes.keys().map(Key::span).sum())
    }
}

use crate::VulkanBackend;
use ash::vk;

/// A contiguous mapped GPU slice contributing to an exact-home copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExactSpan {
    pub rel_off: u64,
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub device_address: u64,
    pub len: u64,
}

/// Walks `[addr, addr + total_len)` in `tm`, collecting up to 64 mapped GPU spans and advancing
/// past unmapped holes by 64 KiB page boundaries.
pub(crate) fn exact_copy_spans(tm: &crate::tmem::TitleMemory, addr: u64, total_len: u64) -> Vec<ExactSpan> {
    let mut spans = Vec::new();
    let end = addr.saturating_add(total_len);
    let mut cur_addr = addr;
    while cur_addr < end && spans.len() < 64 {
        let rem = end - cur_addr;
        if let Some(loc) = tm.locate_span(cur_addr, rem) {
            let n = loc.remaining.min(rem);
            if n > 0 {
                spans.push(ExactSpan {
                    rel_off: cur_addr - addr,
                    buffer: loc.buffer,
                    offset: loc.offset,
                    device_address: loc.device_address,
                    len: n,
                });
                cur_addr += n;
                continue;
            }
        }
        cur_addr = (cur_addr & !0xffff).saturating_add(0x10000);
    }
    spans
}

/// Plans zero-fill before copying mapped spans for an exact home.
/// Each entry in `spans_len_and_offs` is `(len, rel_off)`.
/// Returns `Some((zero_from, has_hole))` when `[zero_from, padded_bytes)` must be zero-filled,
/// or `None` when no zero-fill is needed.
pub(crate) fn exact_copy_plan(spans_len_and_offs: &[(u64, u64)], key_len: u64, padded_bytes: u64) -> Option<(u64, bool)> {
    if spans_len_and_offs.is_empty() {
        return None;
    }
    let covered: u64 = spans_len_and_offs.iter().map(|&(len, _)| len).sum();
    if covered < key_len {
        let zero_from = if spans_len_and_offs.len() == 1 && spans_len_and_offs[0].1 == 0 {
            spans_len_and_offs[0].0 & !3
        } else {
            0
        };
        Some((zero_from, true))
    } else if key_len < padded_bytes {
        Some((key_len & !3, false))
    } else {
        None
    }
}

/// Formats diagnostic detail for a partially mapped exact-home copy.
pub(crate) fn exact_hole_detail(key: Key, spans: &[ExactSpan]) -> String {
    let covered: u64 = spans.iter().map(|s| s.len).sum();
    let hole_at = spans.first().map_or(key.addr, |s| if s.rel_off > 0 { key.addr } else { key.addr + s.len });
    let tl = umem::timeline::hole("buffer view not on 4 bytes past its title memory", hole_at);
    format!("{:#x} covered {} of {} ({} spans) {tl}", key.addr, covered, key.len, spans.len())
}

impl VulkanBackend {
    /// Slot `index` shows a buffer view that does not start on 4 bytes (`write_buffer`; the caller
    /// nulled the slot first): its descriptors, and its raw twin's, point at the view's home, which
    /// is copied before the next op (`exact_copy_due`). An unordered view's home is written back
    /// after each op (`exact_write_back`). Over no title memory, too large or without room: null.
    fn classify_unmapped(addr: u64) -> Result<&'static str, &'static str> {
        if addr < 0x10000 {
            Ok("buffer view in the null page (null)")
        } else if !crate::live::peek_small(addr, &mut [0u8; 4]) {
            Ok("buffer view over no memory (null)")
        } else {
            Err("buffer view not on 4 bytes over no title memory (null)")
        }
    }

    pub(crate) fn exact_view(&mut self, index: u32, key: Key) {
        if self.tm.as_ref().and_then(|t| t.locate(key.addr)).is_none() {
            // Stale words (0x9, 0xd00000007 ...): no title memory there.
            match Self::classify_unmapped(key.addr) {
                Ok(msg) if key.addr < 0x10000 => {
                    // The null page (never mapped, here or on the console): the title's own null or stale
                    // view (a null base plus a first element, 0x7 / 0x9; constant and shader views alike,
                    // loud-fail n4 2026-11-29). The D3D12 path finds no copy there and nulls it too
                    // (boxon-gpu-vk descriptor/host.rs `View::Constant` shadow::find ->
                    // None): a note (rule 5), not a rule-32 error.
                    self.note(msg, || format!("{:#x} len {} {:?} view, slot {index}", key.addr, key.len, key.kind));
                }
                Ok(msg) => {
                    let tl = umem::timeline::hole("buffer view not on 4 bytes over no title memory", key.addr);
                    self.note(msg, || format!("{:#x} len {} {:?} view, slot {index} {tl}", key.addr, key.len, key.kind));
                }
                Err(msg) => {
                    let tl = umem::timeline::hole("buffer view not on 4 bytes over no title memory", key.addr);
                    self.fail(msg, || format!("{:#x} len {} {:?} view, slot {index} {tl}", key.addr, key.len, key.kind));
                }
            }
            return;
        }
        let pool_cap = exact_pool_bytes(crate::arena::detected_vram_bytes());
        if self.desc.exact_buf.is_none() {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
                | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC;
            match self.d.buffer(pool_cap, usage, false) {
                Ok(b) => self.desc.exact_buf = Some(b),
                Err(e) => {
                    self.fail("buffer view not on 4 bytes: no buffer for copies (null)", || e);
                    return;
                }
            }
        }
        let ep = self.retire_epoch();
        let Some(off) = self.desc.exact.attach_with_cap(index, key, ep, pool_cap) else {
            self.fail("buffer view not on 4 bytes without room for a copy (null)", || format!("{:#x} len {}", key.addr, key.len));
            return;
        };
        let at = self.desc.exact_buf.as_ref().map_or(0, |b| b.addr) + off;
        self.note(
            match key.kind {
                ExactKind::Shader => "buffer view not on 4 bytes (own copy, shader view)",
                ExactKind::Unordered => "buffer view not on 4 bytes (own copy, unordered: copied back)",
                ExactKind::Constant => "buffer view not on 4 bytes (own copy, constants)",
            },
            || format!("{:#x} len {}", key.addr, key.len),
        );
        // The bindings `write_buffer` gives each kind, and its raw twin's (`write_twin`).
        let writes: &[(u32, u32)] = match key.kind {
            ExactKind::Shader => &[(4, index), (4, index + crate::RAW_TWIN)],
            ExactKind::Unordered => &[(5, index), (4, index), (4, index + crate::RAW_TWIN), (5, index + crate::RAW_TWIN)],
            ExactKind::Constant => &[(6, index), (4, index + crate::RAW_TWIN)],
        };
        for &(b, i) in writes {
            let blob = self.buf_blob(b, at, key.bytes(), vk::Format::UNDEFINED);
            self.queue_desc(b, i, &blob);
        }
        self.desc.exact.read(index);
    }

    /// A typed view of slot `index` that shows a home (`exact_view`): its texel buffer descriptor
    /// and immutable companion `R16*_UINT` twin (`index + RAW_TWIN`), on the home as well.
    pub(crate) fn exact_texel(&mut self, index: u32, srv: bool, format: u32) {
        let Some((key, off)) = self.desc.exact.home_of(index) else { return };
        let Some((vf, _)) = crate::fmt::dxgi(format, false) else { return };
        let twin_vf = crate::fmt::raw_u16_twin(format)
            .and_then(|tf| crate::fmt::dxgi(tf, false))
            .map_or(vf, |(f, _)| f);
        let at = self.desc.exact_buf.as_ref().map_or(0, |b| b.addr) + off;
        let binding = if srv { 2 } else { 3 };
        let blob = self.buf_blob(binding, at, key.len, vf);
        self.queue_desc(binding, index, &blob);
        let twin_blob = if twin_vf == vf { blob } else { self.buf_blob(binding, at, key.len, twin_vf) };
        self.queue_desc(binding, index + crate::RAW_TWIN, &twin_blob);
    }

    /// Before an op (`pre_op`): the homes of the slots read for it are copied from title memory,
    /// after everything recorded before, unless copied in this sync epoch already (an earlier op of
    /// the same list may write those bytes behind a barrier: vk24, copied once per command buffer,
    /// every vertex of mesh b7a81f5b read index 0). vk31, once per op: 101,279 copies of
    /// 288 KB in about three world minutes.
    pub(crate) fn exact_copy_due(&mut self, cb: vk::CommandBuffer) {
        if !self.desc.exact.any_due() {
            return;
        }
        // Precise sync: one copy per epoch (`Homes::take_due`); otherwise every op is its own.
        let epoch = if self.sync.precise { self.sync.sync_stats.epochs } else { u64::MAX - 1 - (self.draws + self.dispatches) };
        let due = self.desc.exact.take_due(epoch);
        if due.is_empty() {
            return;
        }
        let Some((dst, base)) = self.desc.exact_buf.as_ref().map(|b| (b.buf, b.addr)) else { return };
        self.end_pass(cb);
        self.barrier_all(cb);
        for (key, off) in due {
            self.res.pins.pin_transient(key.addr, key.len);
            let spans = self.tm.as_ref().map(|t| exact_copy_spans(t, key.addr, key.len)).unwrap_or_default();
            if spans.is_empty() {
                let tl = umem::timeline::hole("buffer view not on 4 bytes: title memory gone before its copy", key.addr);
                self.fail("buffer view not on 4 bytes: title memory gone before its copy (stale copy read)", || format!("{:#x} {tl}", key.addr));
                continue;
            }
            let snap = key.span() / 2;
            let plan_spans: Vec<(u64, u64)> = spans.iter().map(|s| (s.len, s.rel_off)).collect();
            if let Some((from, has_hole)) = exact_copy_plan(&plan_spans, key.len, key.bytes()) {
                // The view runs past its backing block / hits a sparse hole (or ends off 4 bytes):
                // unmapped bytes read 0, as reads past a view's end on the D3D12 path (pipeline/host.rs
                // robustness), not a previous home's bytes.
                if has_hole {
                    self.note("buffer view not on 4 bytes past its title memory (tail reads 0)", || exact_hole_detail(key, &spans));
                }
                // Only the tail from the dword the copy ends in (or 0 when multi-span/leading hole);
                // the copies below (after a barrier) write the mapped bytes again.
                unsafe {
                    self.vk.cmd_fill_buffer(cb, dst, off + from, key.bytes() - from, 0);
                    if key.kind == ExactKind::Unordered {
                        self.vk.cmd_fill_buffer(cb, dst, off + snap + from, key.bytes() - from, 0);
                    }
                }
                self.barrier_all(cb);
            }
            for s in &spans {
                unsafe {
                    self.vk.cmd_copy_buffer(cb, s.buffer, dst, &[vk::BufferCopy { src_offset: s.offset, dst_offset: off + s.rel_off, size: s.len }]);
                    if key.kind == ExactKind::Unordered {
                        self.vk.cmd_copy_buffer(cb, s.buffer, dst, &[vk::BufferCopy { src_offset: s.offset, dst_offset: off + snap + s.rel_off, size: s.len }]);
                    }
                }
                if key.kind == ExactKind::Unordered {
                    self.desc.exact_back.push((base + off + s.rel_off, base + off + snap + s.rel_off, s.device_address, s.len));
                }
            }
            self.desc.exact_copies += 1;
        }
        self.barrier_all(cb);
    }

    /// After an op (`sync_op`): what it wrote into homes of unordered views goes back into title
    /// memory, byte by byte where the copy differs from its snapshot (shaders/writeback.comp): the
    /// console writes those bytes in place. shortcut: a byte the op wrote with the value it already
    /// had is not written back (the same as a write that did not happen, unless another view wrote
    /// that byte in between).
    pub(crate) fn exact_write_back(&mut self) {
        if self.desc.exact_back.is_empty() {
            return;
        }
        let Some(cb) = self.sync.cb else { return };
        let todo = std::mem::take(&mut self.desc.exact_back);
        self.end_pass(cb);
        self.barrier_all(cb);
        // The bind cache does not know about this compute pipeline (as for rect lists).
        self.sync.bound.1[1] = vk::Pipeline::null();
        self.sync.bound.2[1] = vk::PipelineLayout::null();
        self.sync.desc_bound[1] = false;
        self.sync.last_quad = None;
        unsafe { self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.writeback.0) };
        for (copy, snap, title, len) in todo {
            let mut pc = [0u8; 28];
            pc[..8].copy_from_slice(&copy.to_le_bytes());
            pc[8..16].copy_from_slice(&snap.to_le_bytes());
            pc[16..24].copy_from_slice(&title.to_le_bytes());
            pc[24..28].copy_from_slice(&(len as u32).to_le_bytes());
            unsafe {
                self.vk.cmd_push_constants(cb, self.pipes.writeback.1, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.vk.cmd_dispatch(cb, len.div_ceil(64).clamp(1, 65_535) as u32, 1, 1);
            }
            self.desc.exact_backs += 1;
        }
        self.barrier_all(cb);
        self.sync.need_barrier = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(addr: u64, len: u64) -> Key {
        Key { addr, len, kind: ExactKind::Shader }
    }

    #[test]
    fn slots_of_one_view_share_its_home_and_it_moves_never() {
        let mut h = Homes::default();
        let a = h.attach(1, key(0x14fd1dd2, 294_914), 1).unwrap();
        assert_eq!(h.attach(2, key(0x14fd1dd2, 294_914), 1), Some(a));
        let b = h.attach(3, key(0x1002, 6), 1).unwrap();
        assert_ne!(a, b);
        assert_eq!(b % 256, 0);
        // Slot 1 lets go; slot 2 still shows it.
        h.detach(1, crate::state::TimelineEpoch::gfx_only(5));
        h.retire(crate::state::TimelineEpoch::gfx_only(10));
        assert_eq!(h.attach(4, key(0x14fd1dd2, 294_914), 10), Some(a));
    }

    #[test]
    fn a_home_let_go_waits_for_the_timeline() {
        let mut h = Homes::default();
        let a = h.attach(1, key(0x2, MOST), 1).unwrap();
        let _ = h.attach(2, key(0x6, MOST), 1).unwrap();
        let _ = h.attach(3, key(0xa, MOST), 1).unwrap();
        let _ = h.attach(4, key(0xe, MOST - 1024), 1).unwrap();
        // Full: slot 1 shows another view, its old home waits for serial 7.
        assert_eq!(h.attach(1, key(0x12, MOST), 7), None);
        h.retire(crate::state::TimelineEpoch::gfx_only(6));
        assert_eq!(h.attach(5, key(0x16, MOST), 6), None);
        h.retire(crate::state::TimelineEpoch::gfx_only(7));
        assert_eq!(h.attach(5, key(0x16, MOST), 7), Some(a));
    }

    #[test]
    fn a_home_let_go_waits_for_both_gfx_and_compute_timelines_264() {
        use crate::state::TimelineEpoch;
        let mut h = Homes::default();
        let a = h.attach_with_cap(1, key(0x2, MOST), TimelineEpoch::new(1, 0), SIZE).unwrap();
        let _ = h.attach_with_cap(2, key(0x6, MOST), TimelineEpoch::new(1, 0), SIZE).unwrap();
        let _ = h.attach_with_cap(3, key(0xa, MOST), TimelineEpoch::new(1, 0), SIZE).unwrap();
        let _ = h.attach_with_cap(4, key(0xe, MOST - 1024), TimelineEpoch::new(1, 0), SIZE).unwrap();
        // Detach slot 1 at (gfx=7, comp=3): must stay reserved until BOTH timelines reach it.
        h.detach(1, TimelineEpoch::new(7, 3));
        h.retire(TimelineEpoch::new(7, 2));
        assert_eq!(h.attach_with_cap(5, key(0x16, MOST), TimelineEpoch::new(7, 2), SIZE), None);
        h.retire(TimelineEpoch::new(6, 3));
        assert_eq!(h.attach_with_cap(5, key(0x16, MOST), TimelineEpoch::new(6, 3), SIZE), None);
        h.retire(TimelineEpoch::new(7, 3));
        assert_eq!(h.attach_with_cap(5, key(0x16, MOST), TimelineEpoch::new(7, 3), SIZE), Some(a));
    }

    #[test]
    fn reads_are_copied_once_per_op_and_not_after_the_slot_lets_go() {
        let mut h = Homes::default();
        let a = h.attach(1, key(0x2, 100), 1).unwrap();
        let _ = h.attach(2, key(0x2, 100), 1);
        h.read(1);
        h.read(2);
        h.read(9);
        assert_eq!(h.take_due(7), vec![(key(0x2, 100), a)]);
        assert!(!h.any_due());
        // Read again in the same epoch: no second copy; in the next one: copied.
        h.read(1);
        assert!(h.take_due(7).is_empty());
        h.read(2);
        assert_eq!(h.take_due(8), vec![(key(0x2, 100), a)]);
        h.read(1);
        h.detach(1, crate::state::TimelineEpoch::gfx_only(2));
        h.detach(2, crate::state::TimelineEpoch::gfx_only(2));
        assert!(h.take_due(9).is_empty());
        assert!(h.is_empty());
    }

    #[test]
    fn an_unordered_home_holds_a_snapshot_too() {
        let k = Key { addr: 0x2, len: 300, kind: ExactKind::Unordered };
        assert_eq!(k.bytes(), 300);
        assert_eq!(k.span(), 1024);
        assert_eq!(key(0x2, 301).bytes(), 304);
        assert_eq!(key(0x2, 0).span(), 0);
    }

    #[test]
    fn empty_and_too_large_views_get_no_home() {
        let mut h = Homes::default();
        assert_eq!(h.attach(1, key(0x2, 0), 1), None);
        assert_eq!(h.attach(1, key(0x2, MOST + 1), 1), None);
        assert!(h.is_empty());
    }

    #[test]
    fn unmapped_view_classification_separates_null_unmapped_and_cpu_memory() {
        assert_eq!(
            VulkanBackend::classify_unmapped(0x9),
            Ok("buffer view in the null page (null)")
        );
        assert_eq!(
            VulkanBackend::classify_unmapped(0xd_0000_0007),
            Ok("buffer view over no memory (null)")
        );
        let local: u64 = 0x1234_5678_9abc_def0;
        let cpu_addr = (&raw const local) as u64;
        assert_eq!(
            VulkanBackend::classify_unmapped(cpu_addr),
            Err("buffer view not on 4 bytes over no title memory (null)")
        );
    }

    #[test]
    fn exact_copy_plan_handles_multi_span_contiguous_copies() {
        assert_eq!(exact_copy_plan(&[(100, 0)], 100, 100), None);
        assert_eq!(exact_copy_plan(&[(64, 0), (36, 64)], 100, 100), None);
        assert_eq!(exact_copy_plan(&[(40, 0), (40, 40), (20, 80)], 100, 100), None);
    }

    #[test]
    fn exact_copy_plan_handles_four_byte_alignment_tails() {
        assert_eq!(exact_copy_plan(&[(102, 0)], 102, 104), Some((100, false)));
        assert_eq!(exact_copy_plan(&[(64, 0), (38, 64)], 102, 104), Some((100, false)));
        assert_eq!(exact_copy_plan(&[(1, 0)], 1, 4), Some((0, false)));
    }

    #[test]
    fn exact_copy_plan_zero_fills_sparse_holes_and_tails() {
        // Single span ending early: zero from aligned tail of mapped prefix.
        assert_eq!(exact_copy_plan(&[(50, 0)], 100, 100), Some((48, true)));
        assert_eq!(exact_copy_plan(&[(50, 0)], 102, 104), Some((48, true)));
        // Leading hole (rel_off > 0): zero entire range.
        assert_eq!(exact_copy_plan(&[(50, 0x10000)], 0x20000, 0x20000), Some((0, true)));
        // Middle hole across two spans: zero entire range.
        assert_eq!(exact_copy_plan(&[(0xfffe, 0), (100, 0x20000)], 0x20064, 0x20064), Some((0, true)));
        // Multi-span with trailing unmapped tail: zero entire range.
        assert_eq!(exact_copy_plan(&[(64, 0), (32, 64)], 128, 128), Some((0, true)));
        // Empty spans handled by caller.
        assert_eq!(exact_copy_plan(&[], 100, 100), None);
    }

    #[test]
    fn exact_pool_bytes_scales_with_physical_vram() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(exact_pool_bytes(4 * GIB), 16 * MIB);
        assert_eq!(exact_pool_bytes(6 * GIB), 16 * MIB);
        assert_eq!(exact_pool_bytes(8 * GIB), 24 * MIB);
        assert_eq!(exact_pool_bytes(10 * GIB), 24 * MIB);
        assert_eq!(exact_pool_bytes(16 * GIB), 32 * MIB);
        assert_eq!(exact_pool_bytes(0), 32 * MIB);
    }
}
