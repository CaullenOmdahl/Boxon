//! The D3D12-shaped structures the capture's pointer arguments hold
//! (console variants use the same layouts), decoded from bytes.

use crate::rd::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

impl Viewport {
    pub const SIZE: usize = 24;
    #[inline]
    pub fn parse_one(c: &[u8]) -> Viewport {
        Viewport {
            x: f32_at(c, 0),
            y: f32_at(c, 4),
            w: f32_at(c, 8),
            h: f32_at(c, 12),
            min_depth: f32_at(c, 16),
            max_depth: f32_at(c, 20),
        }
    }
    pub fn parse(b: &[u8]) -> Vec<Viewport> {
        b.as_chunks::<{ Self::SIZE }>().0.iter().map(|c| Self::parse_one(c)).collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Rect {
    pub const SIZE: usize = 16;
    #[inline]
    pub fn parse_one(c: &[u8]) -> Rect {
        Rect { left: i32_at(c, 0), top: i32_at(c, 4), right: i32_at(c, 8), bottom: i32_at(c, 12) }
    }
    pub fn parse(b: &[u8]) -> Vec<Rect> {
        b.as_chunks::<{ Self::SIZE }>().0.iter().map(|c| Self::parse_one(c)).collect()
    }
}

/// `D3D12_BOX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Box3 {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

impl Box3 {
    pub fn parse(b: &[u8]) -> Option<Box3> {
        (b.len() >= 24).then(|| Box3 {
            left: u32_at(b, 0),
            top: u32_at(b, 4),
            front: u32_at(b, 8),
            right: u32_at(b, 12),
            bottom: u32_at(b, 16),
            back: u32_at(b, 20),
        })
    }
}

/// `D3D12_INDEX_BUFFER_VIEW`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexView {
    pub address: u64,
    pub size: u32,
    pub format: u32,
}

impl IndexView {
    pub fn parse(b: &[u8]) -> Option<IndexView> {
        (b.len() >= 16).then(|| IndexView { address: u64_at(b, 0), size: u32_at(b, 8), format: u32_at(b, 12) })
    }
}

/// `D3D12_VERTEX_BUFFER_VIEW`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexView {
    pub address: u64,
    pub size: u32,
    pub stride: u32,
}

impl VertexView {
    pub const SIZE: usize = 16;
    #[inline]
    pub fn parse_one(c: &[u8]) -> VertexView {
        VertexView { address: u64_at(c, 0), size: u32_at(c, 8), stride: u32_at(c, 12) }
    }
    pub fn parse(b: &[u8]) -> Vec<VertexView> {
        b.as_chunks::<{ Self::SIZE }>().0.iter().map(|c| Self::parse_one(c)).collect()
    }
}

/// `D3D12_RESOURCE_BARRIER` (32 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResBarrier {
    Transition { resource: u64, subresource: u32, before: u32, after: u32, flags: u32 },
    Aliasing { before: u64, after: u64 },
    Uav { resource: u64 },
    Other(u32),
}

impl ResBarrier {
    pub const SIZE: usize = 32;
    #[inline]
    pub fn parse_one(c: &[u8]) -> ResBarrier {
        match u32_at(c, 0) {
            0 => ResBarrier::Transition {
                resource: u64_at(c, 8),
                subresource: u32_at(c, 16),
                before: u32_at(c, 20),
                after: u32_at(c, 24),
                flags: u32_at(c, 4),
            },
            1 => ResBarrier::Aliasing { before: u64_at(c, 8), after: u64_at(c, 16) },
            2 => ResBarrier::Uav { resource: u64_at(c, 8) },
            k => ResBarrier::Other(k),
        }
    }
    pub fn parse(b: &[u8]) -> Vec<ResBarrier> {
        b.as_chunks::<{ Self::SIZE }>().0.iter().map(|c| Self::parse_one(c)).collect()
    }
}

/// One enhanced barrier (`D3D12_GLOBAL/TEXTURE/BUFFER_BARRIER`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupBarrier {
    Global { sync: [u32; 2], access: [u32; 2] },
    Texture { resource: u64, sync: [u32; 2], access: [u32; 2], layout: [u32; 2], subresources: [u32; 6] },
    Buffer { resource: u64, sync: [u32; 2], access: [u32; 2], offset: u64, size: u64 },
}

impl GroupBarrier {
    /// Sizes by group type (global, texture, buffer).
    pub const SIZES: [usize; 3] = [16, 64, 40];
    pub fn parse(kind: u32, b: &[u8]) -> Vec<GroupBarrier> {
        let Some(&size) = Self::SIZES.get(kind as usize) else { return Vec::new() };
        let sync_access = |c: &[u8]| ([u32_at(c, 0), u32_at(c, 4)], [u32_at(c, 8), u32_at(c, 12)]);
        b.chunks_exact(size)
            .map(|c| {
                let (sync, access) = sync_access(c);
                match kind {
                    0 => GroupBarrier::Global { sync, access },
                    1 => GroupBarrier::Texture {
                        resource: u64_at(c, 24),
                        sync,
                        access,
                        layout: [u32_at(c, 16), u32_at(c, 20)],
                        subresources: [
                            u32_at(c, 32),
                            u32_at(c, 36),
                            u32_at(c, 40),
                            u32_at(c, 44),
                            u32_at(c, 48),
                            u32_at(c, 52),
                        ],
                    },
                    _ => GroupBarrier::Buffer { resource: u64_at(c, 16), sync, access, offset: u64_at(c, 24), size: u64_at(c, 32) },
                }
            })
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BarrierGroup {
    /// 0 global, 1 texture, 2 buffer.
    pub kind: u32,
    pub barriers: Vec<GroupBarrier>,
}

/// A `D3D12_TEXTURE_COPY_LOCATION`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexLoc {
    pub resource: u64,
    pub what: TexLocKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexLocKind {
    Subresource(u32),
    Placed { offset: u64, format: u32, width: u32, height: u32, depth: u32, row_pitch: u32 },
}

impl TexLoc {
    pub fn parse(b: &[u8]) -> Option<TexLoc> {
        if b.len() < 20 {
            return None;
        }
        let what = match u32_at(b, 8) {
            0 => TexLocKind::Subresource(u32_at(b, 16)),
            _ => TexLocKind::Placed {
                offset: u64_at(b, 16),
                format: u32_at(b, 24),
                width: u32_at(b, 28),
                height: u32_at(b, 32),
                depth: u32_at(b, 36),
                row_pitch: u32_at(b, 40),
            },
        };
        Some(TexLoc { resource: u64_at(b, 0), what })
    }
}

/// `D3D12_RESOURCE_DESC` (56 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceDesc {
    /// 1 buffer, 2 1D, 3 2D, 4 3D.
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array: u16,
    pub mips: u16,
    pub format: u32,
    pub samples: u32,
    pub quality: u32,
    pub layout: u32,
    pub flags: u32,
}

impl ResourceDesc {
    pub const SIZE: usize = 56;

    /// Mip levels of a texture: `MipLevels`, the full chain for 0 (D3D12 semantics, as boxon-gpu-vk
    /// resource.rs `mip_count`). Every user of a texture's level count goes through this.
    pub fn mip_levels(&self) -> u32 {
        match self.mips {
            0 => {
                let h = if self.dimension == 2 { 1 } else { u64::from(self.height) };
                let d = if self.dimension == 4 { u64::from(self.depth_or_array) } else { 1 };
                64 - self.width.max(h).max(d).max(1).leading_zeros()
            }
            n => u32::from(n),
        }
    }
    pub fn parse(b: &[u8]) -> Option<ResourceDesc> {
        (b.len() >= Self::SIZE).then(|| ResourceDesc {
            dimension: u32_at(b, 0),
            alignment: u64_at(b, 8),
            width: u64_at(b, 16),
            height: u32_at(b, 24),
            depth_or_array: u32_at(b, 28) as u16,
            mips: (u32_at(b, 28) >> 16) as u16,
            format: u32_at(b, 32),
            samples: u32_at(b, 36),
            quality: u32_at(b, 40),
            layout: u32_at(b, 44),
            flags: u32_at(b, 48),
        })
    }
    pub fn is_buffer(&self) -> bool {
        self.dimension == 1
    }
}

/// The hand-written offsets above against `#[repr(C)]` mirrors of the D3D12 structs (sizes as in
/// d3d12.h): a mismatch fails here.
#[cfg(test)]
mod layout {
    use std::mem::{offset_of, size_of};

    #[repr(C)]
    struct IndexBufferView { location: u64, size: u32, format: u32 }
    #[repr(C)]
    struct VertexBufferView { location: u64, size: u32, stride: u32 }
    #[repr(C)]
    struct ResourceDesc { dimension: u32, alignment: u64, width: u64, height: u32, depth_or_array: u16, mips: u16, format: u32, count: u32, quality: u32, layout: u32, flags: u32 }
    #[repr(C)]
    struct TransitionBarrier { resource: u64, subresource: u32, before: u32, after: u32 }
    #[repr(C)]
    struct ResourceBarrier { kind: u32, flags: u32, union: TransitionBarrier }
    #[repr(C)]
    struct SubresourceRange { mip: u32, mips: u32, slice: u32, slices: u32, plane: u32, planes: u32 }
    #[repr(C)]
    struct TextureBarrier { sync: [u32; 2], access: [u32; 2], layout: [u32; 2], resource: u64, subresources: SubresourceRange, flags: u32 }
    #[repr(C)]
    struct BufferBarrier { sync: [u32; 2], access: [u32; 2], resource: u64, offset: u64, size: u64 }
    #[repr(C)]
    struct Footprint { format: u32, width: u32, height: u32, depth: u32, row_pitch: u32 }
    #[repr(C)]
    struct PlacedFootprint { offset: u64, footprint: Footprint }
    #[repr(C)]
    struct CopyLocation { resource: u64, kind: u32, union: PlacedFootprint }
    #[repr(C)]
    struct Viewport { x: f32, y: f32, w: f32, h: f32, min: f32, max: f32 }

    #[test]
    fn offsets_match_the_d3d12_structs() {
        assert_eq!((size_of::<IndexBufferView>(), offset_of!(IndexBufferView, size), offset_of!(IndexBufferView, format)), (16, 8, 12));
        assert_eq!((size_of::<VertexBufferView>(), offset_of!(VertexBufferView, stride)), (super::VertexView::SIZE, 12));
        assert_eq!(size_of::<ResourceDesc>(), super::ResourceDesc::SIZE);
        assert_eq!(
            [offset_of!(ResourceDesc, alignment), offset_of!(ResourceDesc, width), offset_of!(ResourceDesc, height), offset_of!(ResourceDesc, depth_or_array), offset_of!(ResourceDesc, mips), offset_of!(ResourceDesc, format), offset_of!(ResourceDesc, count), offset_of!(ResourceDesc, quality), offset_of!(ResourceDesc, layout), offset_of!(ResourceDesc, flags)],
            [8, 16, 24, 28, 30, 32, 36, 40, 44, 48]
        );
        let t = offset_of!(ResourceBarrier, union);
        assert_eq!((size_of::<ResourceBarrier>(), t, t + offset_of!(TransitionBarrier, subresource), t + offset_of!(TransitionBarrier, before), t + offset_of!(TransitionBarrier, after)), (super::ResBarrier::SIZE, 8, 16, 20, 24));
        assert_eq!((size_of::<TextureBarrier>(), offset_of!(TextureBarrier, layout), offset_of!(TextureBarrier, resource), offset_of!(TextureBarrier, subresources)), (super::GroupBarrier::SIZES[1], 16, 24, 32));
        assert_eq!((size_of::<BufferBarrier>(), offset_of!(BufferBarrier, resource), offset_of!(BufferBarrier, offset), offset_of!(BufferBarrier, size)), (super::GroupBarrier::SIZES[2], 16, 24, 32));
        let u = offset_of!(CopyLocation, union);
        assert_eq!((offset_of!(CopyLocation, kind), u, u + offset_of!(PlacedFootprint, footprint), u + 8 + offset_of!(Footprint, row_pitch)), (8, 16, 24, 40));
        assert_eq!(size_of::<Viewport>(), super::Viewport::SIZE);
    }
}
