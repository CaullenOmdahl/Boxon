//! Pure format mapping, ring-buffer slicing, compaction-query run coalescing, and geometry/topology
//! hashing helpers for [`super::live_build`].
//!
//! Ownership & Threading: Stateless pure functions invoked on the single `vkback-live` renderer
//! thread during `Call::RtasBuild` handling and setup-command-buffer flushing.

use crate::rtas::RtasPool;
use ash::vk;
use std::collections::VecDeque;

// INVARIANT (#194, #195, #198): 32 MiB avoids a 1,300 ms `rtas: tlas map+copy_insts`
// cutscene-entry freeze observed at 4 MiB, while `inst_ring_alloc_cap` still grows via
// `next_power_of_two()` if an instance buffer exceeds 32 MiB.
pub(super) const DEFAULT_INST_RING_BYTES: u64 = 32 << 20;

/// Maps a DXGI vertex format code to `(VkFormat, min_bytes_per_vertex)` supported by
/// `VK_KHR_acceleration_structure` triangle builds.
pub(crate) fn dxgi_vertex_format(fmt: u32) -> Option<(vk::Format, u64)> {
    match fmt {
        2 => Some((vk::Format::R32G32B32A32_SFLOAT, 16)),
        6 => Some((vk::Format::R32G32B32_SFLOAT, 12)),
        10 => Some((vk::Format::R16G16B16A16_SFLOAT, 8)),
        11 => Some((vk::Format::R16G16B16A16_UNORM, 8)),
        13 => Some((vk::Format::R16G16B16A16_SNORM, 8)),
        16 => Some((vk::Format::R32G32_SFLOAT, 8)),
        34 => Some((vk::Format::R16G16_SFLOAT, 4)),
        35 => Some((vk::Format::R16G16_UNORM, 4)),
        37 => Some((vk::Format::R16G16_SNORM, 4)),
        _ => None,
    }
}

/// Maps a DXGI index format code to `(VkIndexType, bytes_per_index)`.
pub(crate) fn dxgi_index_type(fmt: u32) -> Option<(vk::IndexType, u64)> {
    match fmt {
        0 => Some((vk::IndexType::NONE_KHR, 0)),
        53 | 57 => Some((vk::IndexType::UINT16, 2)),
        39 | 42 => Some((vk::IndexType::UINT32, 4)),
        _ => None,
    }
}

/// Distinguishes dynamic BLAS/TLAS builds from static ones (`ALLOW_UPDATE=0x1 | PREFER_FAST_BUILD=0x8 | PERFORM_UPDATE=0x20`).
#[inline]
pub(crate) const fn is_dynamic_as_flags(guest_flags: u32) -> bool {
    guest_flags & 0x29 != 0
}

/// Returns `true` when guest D3D12 raytracing build flags request or permit BVH refit (`ALLOW_UPDATE=0x1 | PERFORM_UPDATE=0x20`).
#[inline]
pub(crate) const fn wants_allow_update(guest_flags: u32) -> bool {
    guest_flags & 0x21 != 0
}

// INVARIANT (#196): Hash exact Vulkan `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` topology
// invariants (`build_flags`, geometry count, and per-geometry `[geom_flags, vfmt, vertex_count,
// itype, has_transform, prim_count]`) while intentionally excluding buffer device addresses and
// vertex strides so dynamic skinned/deformed BLASes with identical topology can refit via `UPDATE`
// (`VUID-VkAccelerationStructureBuildGeometryInfoKHR-mode-03758..03763`), while any topology change
// falls back cleanly to a fresh `BUILD`.
pub(super) fn compute_blas_topo_sig(
    build_flags: vk::BuildAccelerationStructureFlagsKHR,
    topo_words: &[[u64; 6]],
) -> (u64, u64) {
    #[inline(always)]
    fn mix64(mut h: u64, v: u64, prime: u64) -> u64 {
        h ^= v;
        h = h.wrapping_mul(prime);
        h ^ (h >> 29)
    }
    let (mut h0, mut h1) = (0x517c_c1b7_2722_0a95u64, 0x94d0_49bb_1331_11ebu64);
    const P0: u64 = 0x1000_0000_01b3;
    const P1: u64 = 0xbf58_476d_1ce4_e5b9;
    let hdr = (u64::from(build_flags.as_raw()) << 32) | (topo_words.len() as u64);
    h0 = mix64(h0, hdr, P0);
    h1 = mix64(h1, hdr.rotate_left(19), P1);
    for words in topo_words {
        for (idx, &w) in words.iter().enumerate() {
            h0 = mix64(h0, w, P0);
            h1 = mix64(h1, w.rotate_left(((idx as u32) * 11 + 3) & 63), P1);
        }
    }
    (h0, h1)
}

// INVARIANT (#131, #174): Hash guest flags, raw geometry structs, AND physical `(vk::Buffer, offset, device_address)`
// backings for vertices/indices/transforms so remapping a guest VA to new physical memory never hits a stale static BLAS.
pub(super) fn compute_blas_geom_sig(
    guest_flags: u32,
    geoms: &[u8],
    resolved_addrs: &[[u64; 9]],
) -> (u64, u64) {
    #[inline(always)]
    fn mix64(mut h: u64, v: u64, prime: u64) -> u64 {
        h ^= v;
        h = h.wrapping_mul(prime);
        h ^ (h >> 29)
    }
    let (mut h0, mut h1) = (0xcbf2_9ce4_8422_2325u64, 0x9e37_79b9_7f4a_7c15u64);
    const P0: u64 = 0x1000_0000_01b3;
    const P1: u64 = 0xbf58_476d_1ce4_e5b9;
    h0 = mix64(h0, u64::from(guest_flags), P0);
    h1 = mix64(h1, u64::from(guest_flags), P1);
    for chunk in geoms.chunks_exact(8) {
        let v = u64::from_le_bytes(chunk.try_into().unwrap());
        h0 = mix64(h0, v, P0);
        h1 = mix64(h1, v.rotate_left(17), P1);
    }
    for &b in geoms.chunks_exact(8).remainder() {
        h0 = mix64(h0, u64::from(b), P0);
        h1 = mix64(h1, u64::from(b), P1);
    }
    for words in resolved_addrs {
        for (idx, &w) in words.iter().enumerate() {
            h0 = mix64(h0, w, P0);
            h1 = mix64(h1, w.rotate_left(((idx as u32) * 7 + 5) & 63), P1);
        }
    }
    (h0, h1)
}

/// Computes power-of-two capacity for TLAS instance ring buffers, floored at [`DEFAULT_INST_RING_BYTES`].
#[inline]
pub(super) const fn inst_ring_alloc_cap(aligned_need: u64) -> u64 {
    let base = if aligned_need > DEFAULT_INST_RING_BYTES {
        aligned_need
    } else {
        DEFAULT_INST_RING_BYTES
    };
    base.next_power_of_two()
}

/// Advances an aligned ring cursor by `need` bytes within `[base_addr, base_addr + size)`,
/// wrapping to `base_aligned` (`wrapped = true`) when the tail lacks room.
pub(super) fn bump_ring_offset(
    cursor: &mut u64,
    base_addr: u64,
    size: u64,
    align: u64,
    need: u64,
) -> Option<(u64, u64, bool)> {
    let base_aligned = RtasPool::align_scratch(base_addr, align);
    let limit = base_addr.checked_add(size)?;
    let pos = RtasPool::align_scratch(base_addr.checked_add(*cursor)?, align);
    if pos.checked_add(need).is_some_and(|e| e <= limit) {
        *cursor = (pos + need) - base_addr;
        return Some((pos, pos - base_addr, false));
    }
    if base_aligned.checked_add(need).is_some_and(|e| e <= limit) {
        *cursor = (base_aligned + need) - base_addr;
        return Some((base_aligned, base_aligned - base_addr, true));
    }
    None
}

/// Pulls the oldest completed (`serial <= completed_serial`) ring buffer of at least `min_size`,
/// moving undersized completed buffers into `retired`.
pub(super) fn take_ready_ring_buf<T>(
    pool: &mut VecDeque<(u64, T)>,
    completed_serial: u64,
    min_size: u64,
    retired: &mut Vec<T>,
    size_of: impl Fn(&T) -> u64,
) -> Option<T> {
    let mut i = 0;
    while i < pool.len() {
        if pool[i].0 <= completed_serial {
            let (_, buf) = pool.remove(i).expect("index in bounds");
            if size_of(&buf) >= min_size {
                return Some(buf);
            }
            retired.push(buf);
        } else {
            i += 1;
        }
    }
    None
}

/// Groups `(accel, query_idx)` pairs into sorted contiguous query-index runs `(first_q, accels)`
/// so static BLAS compaction property writes can issue one barrier + batched `cmd_reset_query_pool`
/// / `cmd_write_acceleration_structures_properties` calls (#196).
pub(super) fn coalesce_prop_write_runs(
    items: &[(vk::AccelerationStructureKHR, u32)],
) -> Vec<(u32, Vec<vk::AccelerationStructureKHR>)> {
    if items.is_empty() {
        return Vec::new();
    }
    let mut sorted = items.to_vec();
    sorted.sort_unstable_by_key(|&(_, q)| q);
    let mut runs: Vec<(u32, Vec<vk::AccelerationStructureKHR>)> = Vec::new();
    for (accel, q) in sorted {
        match runs.last_mut() {
            Some((first, v)) if *first + v.len() as u32 == q => v.push(accel),
            _ => runs.push((q, vec![accel])),
        }
    }
    runs
}
