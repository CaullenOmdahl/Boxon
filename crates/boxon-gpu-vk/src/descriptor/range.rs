//! What title memory a buffer view names: its address and length, decoded from the view's
//! raw D3D12 description words. Read by the slot-read dedupe (`descriptor::slot_dedupable`) and the
//! draw state (`draw.rs`).

use std::mem::{offset_of, size_of};

use super::View;

const D3D12_BUFFER_SRV_FLAG_RAW: u32 = 1;
const D3D12_BUFFER_UAV_FLAG_RAW: u32 = 1;

/// `D3D12_BUFFER_SRV` inside `SrvDesc::union`.
#[repr(C)]
#[derive(Clone, Copy)]
struct BufferSrv {
    first_element: u64,
    num_elements: u32,
    structure_byte_stride: u32,
    flags: u32,
}

/// `D3D12_BUFFER_UAV` inside `UavDesc::union`.
#[repr(C)]
#[derive(Clone, Copy)]
struct BufferUav {
    first_element: u64,
    num_elements: u32,
    structure_byte_stride: u32,
    counter_offset_in_bytes: u64,
    flags: u32,
}

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` (40 bytes; union is 8-byte aligned at offset 16).
#[repr(C)]
struct SrvDesc {
    format: u32,
    view_dimension: u32,
    shader4_component_mapping: u32,
    union: [u64; 3],
}

/// `D3D12_UNORDERED_ACCESS_VIEW_DESC` (40 bytes; union starts at offset 8).
#[repr(C)]
struct UavDesc {
    format: u32,
    view_dimension: u32,
    union: [u64; 4],
}

const _: () = {
    assert!(size_of::<SrvDesc>() == 40);
    assert!(offset_of!(SrvDesc, union) == 16);
    assert!(size_of::<UavDesc>() == 40);
    assert!(offset_of!(UavDesc, union) == 8);
};

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> SrvDesc {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in D3D12 SRV desc layout.
    unsafe { std::ptr::from_ref(&words).cast::<SrvDesc>().read_unaligned() }
}

fn uav_desc(words: &[u32; 10]) -> UavDesc {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in D3D12 UAV desc layout.
    unsafe { std::ptr::from_ref(&words).cast::<UavDesc>().read_unaligned() }
}

fn srv_buffer(desc: &SrvDesc) -> BufferSrv {
    // SAFETY: buffer view reads `BufferSrv` at word 4 (offset 16).
    unsafe {
        std::ptr::from_ref(&desc.union)
            .cast::<BufferSrv>()
            .read_unaligned()
    }
}

fn uav_buffer(desc: &UavDesc) -> BufferUav {
    // SAFETY: buffer view reads `BufferUav` at word 2 (offset 8).
    unsafe {
        std::ptr::from_ref(&desc.union)
            .cast::<BufferUav>()
            .read_unaligned()
    }
}

/// Bytes per element of a buffer view.
fn element_size(desc: &SrvDesc) -> u64 {
    let buffer = srv_buffer(desc);
    if buffer.structure_byte_stride > 0 {
        u64::from(buffer.structure_byte_stride)
    } else if buffer.flags & D3D12_BUFFER_SRV_FLAG_RAW != 0 {
        4
    } else {
        crate::resource::element(desc.format).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    let buffer = srv_buffer(&desc);
    Some((
        base + buffer.first_element * element,
        u64::from(buffer.num_elements) * element,
    ))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    let buffer = uav_buffer(&desc);
    let element = if buffer.structure_byte_stride > 0 {
        u64::from(buffer.structure_byte_stride)
    } else if buffer.flags & D3D12_BUFFER_UAV_FLAG_RAW != 0 {
        4
    } else {
        crate::resource::element(desc.format)?.0
    };
    Some((
        base + buffer.first_element * element,
        u64::from(buffer.num_elements) * element,
    ))
}
