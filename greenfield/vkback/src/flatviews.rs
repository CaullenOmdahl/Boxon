//! The views over the title window: title memory by address (boxon-vkshader `emit::shader`
//! `TITLE_ADDRESS_BITS`).
//!
//! umem binds every title mapping below `1 << umem::TITLE_ADDRESS_BITS` into one sparse buffer,
//! the title window, at byte = title address (device address = bias + title address, as buffer
//! views and root views already were). Shaders that read or write title memory by a 40-bit address
//! (the structure builder through its root views, the `global_*` walkers, the BVH node reads) pick
//! view `address >> FLAT_SLICE_BITS` at heap slot `mem_base + k` and read byte `address & (slice -
//! 1)` in it; slot `mem_base + FLAT_VIEWS` stays the null view (an address past the window), and
//! slot `mem_base + FLAT_PAST` is a small host-visible buffer where shaders count such accesses
//! with a recent address, per shader (`past_report`, every `PAST_EVERY` presents: rule 5/32). The window never moves, so
//! the views are written once, at setup.
//!
//! This replaces the t254 directory (title page -> copy number and offset), the copies' views (one
//! per umem chunk, rewritten as chunks came and went), the u253 missing-page notes and the
//! bounded-stores guard (flatimpl, 2026-11-29; learnings flatva.md and flatimpl.md). Mirror note
//! (rule 9): boxon-gpu-vk's `memory.rs` kept host copies of title memory with a directory because
//! D3D12 had no title-address view of its memory; the console's GPU reads the title's addresses
//! directly, which the window does too. A page nothing is bound to reads zeros and drops writes
//! (residencyNonResidentStrict, measured in flatva).

use crate::VulkanBackend;
use ash::vk;

/// Title bytes per view (2 GiB): a view's byte offset is a 32-bit number and a view is at most
/// 4 GiB long (boxon-vkshader `FLAT_SLICE_BITS`; `tests::flat_views_match_the_translator`).
pub(crate) const FLAT_SLICE_BITS: u32 = 31;
/// Views over the title window.
pub(crate) const FLAT_VIEWS: u32 = 1 << (umem::TITLE_ADDRESS_BITS - FLAT_SLICE_BITS);
/// Bytes of each view: its slice and 64 KiB more, so an access of several dwords that begins at a
/// slice's end stays in one view (the last view ends with the window).
pub(crate) const FLAT_VIEW_BYTES: u64 = (1 << FLAT_SLICE_BITS) + (1 << 16);
/// Slot (after `mem_base`) of the past-the-window count (boxon-vkshader `FLAT_PAST`).
pub(crate) const FLAT_PAST: u32 = FLAT_VIEWS + 1;
/// Slot (after `mem_base`) of the 16-byte `[window_da, null_slice_da]` header read by
/// `spv_pass::flatbda` (default on; `VKB_FLAT_BDA=0` opts out) once in `main`'s entry block.
pub(crate) const FLAT_BDA_INFO: u32 = FLAT_PAST + 1;
const FLAT_BDA_INFO_BYTES: u64 = 32;
/// Size of the permanently unbound sparse null-slice buffer (`8 GiB + 64 KiB`): rounding
/// `null_da` up to a `4 GiB` boundary (`null_da_4g`) guarantees `[null_da_4g, null_da_4g + 4 GiB
/// + 64 KiB)` stays strictly inside this buffer on every Vulkan driver with zero physical VRAM,
/// returning `0` on loads and dropping stores under `residencyNonResidentStrict` whenever
/// `slice >= FLAT_VIEWS` (including `DirectMode::FullBase` offsets `< 64 KiB`).
const FLAT_BDA_NULL_BYTES: u64 = (2u64 << 32) + (1u64 << 16);
/// The count's per-shader table (boxon-vkshader `FLAT_PAST_TABLE`, `FLAT_PAST_ENTRIES`): from this byte,
/// entries of four dwords by container id: count, id, a recent address (low, high).
pub(crate) const FLAT_PAST_TABLE: u32 = 64;
pub(crate) const FLAT_PAST_ENTRIES: u32 = 1024;
/// Presents between two reports of the count (one line each, so the log stays small).
const PAST_EVERY: u64 = 150;
const FLAT_PAST_BYTES: u64 = FLAT_PAST_TABLE as u64 + FLAT_PAST_ENTRIES as u64 * 16;
/// Heap slots from `mem_base` on: the views, the null view, the count, and the BDA info slot.
pub(crate) const SLOTS: u32 = FLAT_BDA_INFO + 1;

/// View `k`: its first byte in the window and its length.
pub(crate) fn view_range(k: u32) -> (u64, u64) {
    let start = u64::from(k) << FLAT_SLICE_BITS;
    (start, FLAT_VIEW_BYTES.min((1u64 << umem::TITLE_ADDRESS_BITS) - start))
}

impl VulkanBackend {
    /// Writes the views over the title window into both raw-buffer bindings (4 read-only, 5
    /// writable: a program that never stores by address loads through binding 4, a load the host
    /// compiler may reorder). Without umem's title window (no title memory, or umem not in sparse
    /// mode) nothing is written: every access by address then reads the null descriptors the heap
    /// was filled with, which is a rule-32 error, logged.
    pub(crate) fn write_flat_views(&mut self) {
        let Some((_, da)) = self.tm.as_ref().and_then(|t| t.m.title_window()) else {
            crate::spv_pass::flatbda::set_runtime_ready(false);
            if self.tm.is_some() {
                self.fail("no title window: title memory by address reads zeros", || "umem has no sparse title window".into());
            }
            return;
        };
        let base = self.desc.mem_base;
        for k in 0..FLAT_VIEWS {
            let (start, len) = view_range(k);
            for b in [4u32, 5] {
                let blob = self.buf_blob(b, da + start, len, vk::Format::UNDEFINED);
                self.queue_desc(b, base + k, &blob);
            }
        }
        match self.d.buffer_readback(FLAT_PAST_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER) {
            Ok(b) => {
                // SAFETY: host-visible and FLAT_PAST_BYTES long; no GPU work names it yet.
                unsafe { std::ptr::write_bytes(b.ptr, 0, FLAT_PAST_BYTES as usize) };
                let blob = self.buf_blob(5, b.addr, FLAT_PAST_BYTES, vk::Format::UNDEFINED);
                self.queue_desc(5, base + FLAT_PAST, &blob);
                self.pipes.flat_past = Some(b);
            }
            Err(e) => self.fail("no past-the-window count buffer: such accesses go uncounted", || e),
        }
        // INVARIANT (#228): `spv_pass::flatbda` loads `[window_da, null_slice_da]` from slot
        // `mem_base + FLAT_BDA_INFO` through either binding 4 (read-only) or binding 5 (writable).
        // `null_slice_da` is rounded up to a 4 GiB boundary inside an `8 GiB + 64 KiB` permanently
        // unbound sparse buffer (`0` bytes VRAM) so out-of-window accesses (`slice >= FLAT_VIEWS`,
        // plus `DirectMode::FullBase` offsets `< 64 KiB`) read zeros and drop writes without GPUVM
        // faults. When both `window_da` and `null_da_4g` have low 32 bits == 0 (`BIAS_REQUEST` is
        // `0xffff_a000_0000_0000`), `flatbda` packs `(lo & !3, hi_sel)` directly with zero 64-bit
        // carry-add; otherwise `set_aligned_4g(false)` falls back cleanly to the general add path.
        let null_res = unsafe {
            self.d.create_shared_buffer(
                FLAT_BDA_NULL_BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY,
            )
        };
        match null_res {
            Ok(null_buf) => {
                let null_da = unsafe {
                    self.d.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(null_buf))
                };
                let null_da_4g = (null_da + 0xffff_ffff) & !0xffff_ffff;
                let aligned_4g = (da & 0xffff_ffff) == 0 && (null_da_4g & 0xffff_ffff) == 0;
                match self.d.buffer_readback(FLAT_BDA_INFO_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER) {
                    Ok(b) => {
                        // SAFETY: host-visible and FLAT_BDA_INFO_BYTES (32) long; no GPU work names it yet.
                        unsafe {
                            let header = [da, null_da_4g, 0u64, 0u64];
                            std::ptr::copy_nonoverlapping(header.as_ptr().cast::<u8>(), b.ptr, FLAT_BDA_INFO_BYTES as usize);
                        }
                        for binding in [4u32, 5] {
                            let blob = self.buf_blob(binding, b.addr, FLAT_BDA_INFO_BYTES, vk::Format::UNDEFINED);
                            self.queue_desc(binding, base + FLAT_BDA_INFO, &blob);
                        }
                        self.pipes.flat_bda = Some(b);
                        self.pipes.flat_bda_null = Some(null_buf);
                        crate::spv_pass::flatbda::set_aligned_4g(aligned_4g);
                        crate::spv_pass::flatbda::set_runtime_ready(true);
                    }
                    Err(e) => {
                        crate::spv_pass::flatbda::set_runtime_ready(false);
                        unsafe { self.d.dev.destroy_buffer(null_buf, None) };
                        self.fail("no flat-BDA info buffer: falling back to SSBO flat views", || e);
                    }
                }
            }
            Err(e) => {
                crate::spv_pass::flatbda::set_runtime_ready(false);
                self.fail("no flat-BDA null sparse buffer: falling back to SSBO flat views", || e.to_string());
            }
        }
    }

    /// Every `PAST_EVERY` presents (live.rs): accesses by address at or past the title window's end since
    /// the last report (a 40-bit pointer past 2^37: stale or corrupt title data, title-crash.md), with a recent
    /// address, and per shader (the first 8 hex digits of its shader-store key) since the last report,
    /// the eight with the most. A rule-32 error (`umem::loud`: logged, counted, an abort under
    /// VKB_STRICT=1).
    ///
    /// INVARIANT (#202): `0xff00000000` is the guarded `root_memory` sentinel (suppressed by `guard`);
    /// non-zero low bits with `hi >= 0x20` (e.g. `0xff00ffff38`) are active-lane out-of-window (>128 GiB)
    /// dereferences whose shader `container_id` prefix is reported below.
    pub(crate) fn past_report(&mut self, present: u64) -> Option<String> {
        if !present.is_multiple_of(PAST_EVERY) {
            return None;
        }
        let p = self.pipes.flat_past.as_ref().map(|b| b.ptr as *const u32)?;
        // SAFETY: host-visible and coherent, FLAT_PAST_BYTES long; the GPU writes it with atomics and
        // plain stores (a torn sample only mislabels one address).
        let rd = |i: usize| unsafe { std::ptr::read_volatile(p.add(i)) };
        let (n, lo, hi) = (rd(0), rd(1), rd(2));
        if n == self.pipes.flat_past_seen {
            return None;
        }
        let new = n.wrapping_sub(self.pipes.flat_past_seen);
        self.pipes.flat_past_seen = n;
        self.pipes.flat_past_counts.resize(FLAT_PAST_ENTRIES as usize, 0);
        let mut per: Vec<(u32, u32, u64)> = vec![];
        for e in 0..FLAT_PAST_ENTRIES as usize {
            let w = FLAT_PAST_TABLE as usize / 4 + e * 4;
            let c = rd(w);
            let d = c.wrapping_sub(self.pipes.flat_past_counts[e]);
            if d != 0 {
                self.pipes.flat_past_counts[e] = c;
                per.push((d, rd(w + 1), u64::from(rd(w + 3)) << 32 | u64::from(rd(w + 2))));
            }
        }
        per.sort_by_key(|e| std::cmp::Reverse(e.0));
        let shaders: Vec<String> = per
            .iter()
            .take(8)
            .map(|(d, id, a)| format!("{} +{d} ({a:#x})", id.to_le_bytes().iter().map(|b| format!("{b:02x}")).collect::<String>()))
            .collect();
        let line = format!(
            "vkback live: past the title window: {new} accesses in the last {PAST_EVERY} presents ({n} in all), a recent address {:#x}; by shader ({} with any): {}",
            u64::from(hi) << 32 | u64::from(lo),
            per.len(),
            shaders.join(", ")
        );
        umem::loud::fail("title memory by address at or past the title window's end (shaders read 0, stores dropped)", || line.clone());
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One address scheme, one set of facts (rule 3): the translator's, umem's and these agree.
    #[test]
    fn flat_views_match_the_translator() {
        use boxon_vkshader::emit as e;
        assert_eq!(umem::TITLE_ADDRESS_BITS, e::TITLE_ADDRESS_BITS);
        assert_eq!(FLAT_SLICE_BITS, e::FLAT_SLICE_BITS);
        assert_eq!(FLAT_VIEWS, e::FLAT_VIEWS);
        assert_eq!(FLAT_VIEW_BYTES, e::FLAT_VIEW_BYTES);
        assert_eq!(FLAT_PAST, e::FLAT_PAST);
        assert_eq!(FLAT_PAST_TABLE, e::FLAT_PAST_TABLE);
        assert_eq!(FLAT_PAST_ENTRIES, e::FLAT_PAST_ENTRIES);
    }

    #[test]
    fn the_views_cover_the_window_and_end_with_it() {
        assert_eq!(FLAT_VIEWS, 64);
        assert_eq!(view_range(0), (0, (2 << 30) + (64 << 10)));
        assert_eq!(view_range(1).0, 2 << 30);
        let (start, len) = view_range(FLAT_VIEWS - 1);
        assert_eq!(start + len, 1 << 37, "the last view ends with the window");
        assert!(len < u64::from(u32::MAX), "a view fits a descriptor's range");
    }

    #[test]
    fn null_slice_buffer_covers_4g_aligned_window_plus_direct_offset_228() {
        for null_da in [0x1_0000_0000u64, 0x1_0000_0004, 0x1_0001_0000, 0x1_ffff_fffc] {
            let null_da_4g = (null_da + 0xffff_ffff) & !0xffff_ffff;
            assert_eq!(null_da_4g & 0xffff_ffff, 0);
            assert!(null_da_4g >= null_da);
            assert!(
                null_da_4g + (1u64 << 32) + (1u64 << 16) <= null_da + FLAT_BDA_NULL_BYTES,
                "4 GiB null slice + 64 KiB FullBase offset must stay within FLAT_BDA_NULL_BYTES"
            );
        }
    }
}
