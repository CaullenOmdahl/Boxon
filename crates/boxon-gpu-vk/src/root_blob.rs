//! Pure-Rust DXBC `RTS0` root-signature serializer and v1.0 deserializer.
//!
//! Replaces host-runtime calls (`D3D12SerializeRootSignature`,
//! `D3D12SerializeVersionedRootSignature`, `D3D12CreateRootSignatureDeserializer`).
//! Every struct layout mirrors the 64-bit Windows D3D12 ABI byte-for-byte.

use std::ffi::c_void;
use std::mem::{offset_of, size_of};

use boxon_vkshader::dxbc::{self, Container, FourCC};

use crate::root::{CONSOLE_FLAGS, Desc};

/// Maximum element counts accepted from a caller or serialized blob so malformed
/// headers cannot trigger huge allocations.
const MAX_ROOT_ITEMS: usize = 65_536;

/// `D3D_ROOT_SIGNATURE_VERSION_1_0` (`1`).
pub(crate) const VERSION_1_0: u32 = 1;
/// `D3D_ROOT_SIGNATURE_VERSION_1_1` (`2`).
pub(crate) const VERSION_1_1: u32 = 2;
/// `D3D_ROOT_SIGNATURE_VERSION_1_2` (`3`).
pub(crate) const VERSION_1_2: u32 = 3;

const PARAM_TABLE: u32 = 0;
const PARAM_CONSTANTS: u32 = 1;
const PARAM_CBV: u32 = 2;
const PARAM_SRV: u32 = 3;
const PARAM_UAV: u32 = 4;

const MAX_RANGE_TYPE: u32 = 3;

const RTS0_HEADER_SIZE: usize = 24;
const PARAM_HEADER_SIZE: usize = 12;
const STATIC_SAMPLER_V10_SIZE: usize = 52;
const STATIC_SAMPLER_V12_SIZE: usize = 56;

/// `D3D12_ROOT_DESCRIPTOR_TABLE` / `D3D12_ROOT_DESCRIPTOR_TABLE1` (64-bit C ABI).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DescriptorTable {
    pub num_ranges: u32,
    pub ranges: *const c_void,
}

/// `D3D12_ROOT_CONSTANTS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RootConstants {
    pub shader_register: u32,
    pub register_space: u32,
    pub num_32bit_values: u32,
}

/// `D3D12_ROOT_DESCRIPTOR` (v1.0).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RootDescriptor {
    pub shader_register: u32,
    pub register_space: u32,
}

/// `D3D12_ROOT_DESCRIPTOR1` (v1.1 / v1.2).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RootDescriptor1 {
    pub shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
}

/// Union body inside `D3D12_ROOT_PARAMETER` / `D3D12_ROOT_PARAMETER1`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union RootParamUnion {
    pub table: DescriptorTable,
    pub constants: RootConstants,
    pub descriptor: RootDescriptor,
    pub descriptor1: RootDescriptor1,
}

/// `D3D12_ROOT_PARAMETER` / `D3D12_ROOT_PARAMETER1` (64-bit C ABI: 32 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RootParameter {
    pub parameter_type: u32,
    pub body: RootParamUnion,
    pub shader_visibility: u32,
}

/// `D3D12_DESCRIPTOR_RANGE` (v1.0, 20 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DescriptorRange {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

/// `D3D12_DESCRIPTOR_RANGE1` (v1.1 / v1.2, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DescriptorRange1 {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

/// `D3D12_STATIC_SAMPLER_DESC` (v1.0 / v1.1, 52 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StaticSamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: u32,
}

/// `D3D12_STATIC_SAMPLER_DESC1` (v1.2, 56 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StaticSamplerDesc1 {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: u32,
    pub flags: u32,
}

const _: () = {
    assert!(size_of::<DescriptorTable>() == 16);
    assert!(offset_of!(DescriptorTable, ranges) == 8);
    assert!(size_of::<RootParameter>() == 32);
    assert!(offset_of!(RootParameter, body) == 8);
    assert!(offset_of!(RootParameter, shader_visibility) == 24);
    assert!(size_of::<DescriptorRange>() == 20);
    assert!(size_of::<DescriptorRange1>() == 24);
    assert!(offset_of!(DescriptorRange1, flags) == 16);
    assert!(offset_of!(DescriptorRange1, offset_in_descriptors_from_table_start) == 20);
    assert!(size_of::<StaticSamplerDesc>() == STATIC_SAMPLER_V10_SIZE);
    assert!(size_of::<StaticSamplerDesc1>() == STATIC_SAMPLER_V12_SIZE);
};

/// Owned v1.0 root signature description returned by `ID3D12RootSignatureDeserializer`.
///
/// The `Desc` pointer returned by `GetRootSignatureDesc` points into `parameters`
/// and `samplers`, and descriptor tables point into `_ranges`. Keeping the arrays
/// in separate heap allocations guarantees pointer stability if the outer wrapper
/// moves.
pub(crate) struct OwnedRootDescV10 {
    pub desc: Desc,
    _parameters: Box<[RootParameter]>,
    _samplers: Box<[StaticSamplerDesc]>,
    _ranges: Vec<Box<[DescriptorRange]>>,
}

/// Serializes `desc` (with console flags already stripped) as a hashed DXBC `RTS0` container.
///
/// # Safety
/// Caller must guarantee `desc.parameters` points to at least `desc.parameter_count` valid
/// [`RootParameter`] entries (with valid descriptor-range arrays) and `desc.samplers` points
/// to at least `desc.sampler_count` static sampler structs for `version`.
pub(crate) unsafe fn serialize_rts0(version: u32, desc: &Desc) -> Result<Vec<u8>, &'static str> {
    if !matches!(version, VERSION_1_0 | VERSION_1_1 | VERSION_1_2) {
        return Err("unsupported root signature version");
    }
    let param_count = desc.parameter_count as usize;
    let sampler_count = desc.sampler_count as usize;
    if param_count > MAX_ROOT_ITEMS || sampler_count > MAX_ROOT_ITEMS {
        return Err("root signature item count exceeds limit");
    }
    if param_count > 0 && desc.parameters.is_null() {
        return Err("null pParameters with non-zero NumParameters");
    }
    if sampler_count > 0 && desc.samplers.is_null() {
        return Err("null pStaticSamplers with non-zero NumStaticSamplers");
    }

    let params = if param_count == 0 {
        &[][..]
    } else {
        // SAFETY: validated non-null and bounded above; caller guarantees readable slice.
        unsafe { std::slice::from_raw_parts(desc.parameters.cast::<RootParameter>(), param_count) }
    };

    let mut rts0 = Vec::with_capacity(RTS0_HEADER_SIZE + param_count * 24 + sampler_count * 56);
    let param_headers_offset = RTS0_HEADER_SIZE;
    // Reserve RTS0 header + parameter header table.
    rts0.resize(RTS0_HEADER_SIZE + param_count * PARAM_HEADER_SIZE, 0);

    for (i, param) in params.iter().enumerate() {
        if param.parameter_type > PARAM_UAV {
            return Err("invalid D3D12_ROOT_PARAMETER_TYPE");
        }
        let payload_offset = u32::try_from(rts0.len()).map_err(|_| "RTS0 payload overflow")?;
        let hdr_at = param_headers_offset + i * PARAM_HEADER_SIZE;
        write_u32_at(&mut rts0, hdr_at, param.parameter_type);
        write_u32_at(&mut rts0, hdr_at + 4, param.shader_visibility);
        write_u32_at(&mut rts0, hdr_at + 8, payload_offset);

        match param.parameter_type {
            PARAM_TABLE => {
                // SAFETY: `parameter_type == PARAM_TABLE` selects `body.table`.
                let table = unsafe { param.body.table };
                let num_ranges = table.num_ranges as usize;
                if num_ranges > MAX_ROOT_ITEMS {
                    return Err("descriptor range count exceeds limit");
                }
                if num_ranges > 0 && table.ranges.is_null() {
                    return Err("null pDescriptorRanges with non-zero NumDescriptorRanges");
                }
                push_u32(&mut rts0, table.num_ranges);
                let ranges_offset =
                    u32::try_from(rts0.len() + 4).map_err(|_| "RTS0 range offset overflow")?;
                push_u32(&mut rts0, ranges_offset);
                if version == VERSION_1_0 {
                    let ranges = if num_ranges == 0 {
                        &[][..]
                    } else {
                        // SAFETY: caller guarantees `num_ranges` valid v1.0 ranges.
                        unsafe {
                            std::slice::from_raw_parts(
                                table.ranges.cast::<DescriptorRange>(),
                                num_ranges,
                            )
                        }
                    };
                    for r in ranges {
                        if r.range_type > MAX_RANGE_TYPE {
                            return Err("invalid D3D12_DESCRIPTOR_RANGE_TYPE");
                        }
                        push_u32(&mut rts0, r.range_type);
                        push_u32(&mut rts0, r.num_descriptors);
                        push_u32(&mut rts0, r.base_shader_register);
                        push_u32(&mut rts0, r.register_space);
                        push_u32(&mut rts0, r.offset_in_descriptors_from_table_start);
                    }
                } else {
                    let ranges = if num_ranges == 0 {
                        &[][..]
                    } else {
                        // SAFETY: caller guarantees `num_ranges` valid v1.1/v1.2 ranges.
                        unsafe {
                            std::slice::from_raw_parts(
                                table.ranges.cast::<DescriptorRange1>(),
                                num_ranges,
                            )
                        }
                    };
                    for r in ranges {
                        if r.range_type > MAX_RANGE_TYPE {
                            return Err("invalid D3D12_DESCRIPTOR_RANGE_TYPE");
                        }
                        push_u32(&mut rts0, r.range_type);
                        push_u32(&mut rts0, r.num_descriptors);
                        push_u32(&mut rts0, r.base_shader_register);
                        push_u32(&mut rts0, r.register_space);
                        push_u32(&mut rts0, r.flags);
                        push_u32(&mut rts0, r.offset_in_descriptors_from_table_start);
                    }
                }
            }
            PARAM_CONSTANTS => {
                // SAFETY: `parameter_type == PARAM_CONSTANTS` selects `body.constants`.
                let c = unsafe { param.body.constants };
                push_u32(&mut rts0, c.shader_register);
                push_u32(&mut rts0, c.register_space);
                push_u32(&mut rts0, c.num_32bit_values);
            }
            PARAM_CBV | PARAM_SRV | PARAM_UAV => {
                if version == VERSION_1_0 {
                    // SAFETY: v1.0 root descriptor selects `body.descriptor`.
                    let d = unsafe { param.body.descriptor };
                    push_u32(&mut rts0, d.shader_register);
                    push_u32(&mut rts0, d.register_space);
                } else {
                    // SAFETY: v1.1/v1.2 root descriptor selects `body.descriptor1`.
                    let d = unsafe { param.body.descriptor1 };
                    push_u32(&mut rts0, d.shader_register);
                    push_u32(&mut rts0, d.register_space);
                    push_u32(&mut rts0, d.flags);
                }
            }
            _ => unreachable!(),
        }
    }

    let samplers_offset = u32::try_from(rts0.len()).map_err(|_| "RTS0 sampler offset overflow")?;
    if sampler_count > 0 {
        if version == VERSION_1_2 {
            // SAFETY: caller guarantees `sampler_count` valid v1.2 static samplers.
            let samplers = unsafe {
                std::slice::from_raw_parts(desc.samplers.cast::<StaticSamplerDesc1>(), sampler_count)
            };
            for s in samplers {
                push_static_sampler_v10(
                    &mut rts0,
                    &StaticSamplerDesc {
                        filter: s.filter,
                        address_u: s.address_u,
                        address_v: s.address_v,
                        address_w: s.address_w,
                        mip_lod_bias: s.mip_lod_bias,
                        max_anisotropy: s.max_anisotropy,
                        comparison_func: s.comparison_func,
                        border_color: s.border_color,
                        min_lod: s.min_lod,
                        max_lod: s.max_lod,
                        shader_register: s.shader_register,
                        register_space: s.register_space,
                        shader_visibility: s.shader_visibility,
                    },
                );
                push_u32(&mut rts0, s.flags);
            }
        } else {
            // SAFETY: caller guarantees `sampler_count` valid v1.0/v1.1 static samplers.
            let samplers = unsafe {
                std::slice::from_raw_parts(desc.samplers.cast::<StaticSamplerDesc>(), sampler_count)
            };
            for s in samplers {
                push_static_sampler_v10(&mut rts0, s);
            }
        }
    }

    let clean_flags = desc.flags & !CONSOLE_FLAGS;
    write_u32_at(&mut rts0, 0x00, version);
    write_u32_at(&mut rts0, 0x04, desc.parameter_count);
    write_u32_at(&mut rts0, 0x08, param_headers_offset as u32);
    write_u32_at(&mut rts0, 0x0C, desc.sampler_count);
    write_u32_at(&mut rts0, 0x10, samplers_offset);
    write_u32_at(&mut rts0, 0x14, clean_flags);

    Ok(dxbc::build_hashed(&[(FourCC::RTS0, &rts0)]))
}

/// Parses a DXBC container with an `RTS0` chunk and constructs an owned v1.0 root description.
pub(crate) fn deserialize_rts0_v10(bytes: &[u8]) -> Result<OwnedRootDescV10, &'static str> {
    let container = Container::parse(bytes).map_err(|_| "malformed DXBC container")?;
    let declared_total = u32::from_le_bytes(
        bytes
            .get(0x18..0x1C)
            .ok_or("truncated DXBC header")?
            .try_into()
            .expect("4 bytes"),
    ) as usize;
    if declared_total != bytes.len() {
        return Err("DXBC container length disagrees with buffer size");
    }
    let rts0 = container
        .part(FourCC::RTS0)
        .ok_or("DXBC container has no RTS0 part")?
        .data;
    if rts0.len() < RTS0_HEADER_SIZE {
        return Err("truncated RTS0 header");
    }

    let version = read_u32(rts0, 0x00)?;
    if !matches!(version, VERSION_1_0 | VERSION_1_1 | VERSION_1_2) {
        return Err("unsupported RTS0 version");
    }
    let param_count = read_u32(rts0, 0x04)? as usize;
    let params_offset = read_u32(rts0, 0x08)? as usize;
    let sampler_count = read_u32(rts0, 0x0C)? as usize;
    let samplers_offset = read_u32(rts0, 0x10)? as usize;
    let flags = read_u32(rts0, 0x14)? & !CONSOLE_FLAGS;

    if param_count > MAX_ROOT_ITEMS || sampler_count > MAX_ROOT_ITEMS {
        return Err("RTS0 item count exceeds limit");
    }

    let param_table_bytes = param_count
        .checked_mul(PARAM_HEADER_SIZE)
        .ok_or("RTS0 parameter table overflow")?;
    if param_count > 0
        && params_offset
            .checked_add(param_table_bytes)
            .is_none_or(|end| end > rts0.len())
    {
        return Err("RTS0 parameter table out of bounds");
    }

    let mut parameters = Vec::with_capacity(param_count);
    let mut owned_ranges = Vec::new();
    let range_stride = if version == VERSION_1_0 { 20 } else { 24 };

    for i in 0..param_count {
        let hdr = params_offset + i * PARAM_HEADER_SIZE;
        let param_type = read_u32(rts0, hdr)?;
        let visibility = read_u32(rts0, hdr + 4)?;
        let payload = read_u32(rts0, hdr + 8)? as usize;

        let body = match param_type {
            PARAM_TABLE => {
                let num_ranges = read_u32(rts0, payload)? as usize;
                let ranges_off = read_u32(rts0, payload + 4)? as usize;
                if num_ranges > MAX_ROOT_ITEMS {
                    return Err("RTS0 range count exceeds limit");
                }
                let need = num_ranges
                    .checked_mul(range_stride)
                    .ok_or("RTS0 range byte length overflow")?;
                if num_ranges > 0
                    && ranges_off
                        .checked_add(need)
                        .is_none_or(|end| end > rts0.len())
                {
                    return Err("RTS0 descriptor ranges out of bounds");
                }
                let mut ranges = Vec::with_capacity(num_ranges);
                for r in 0..num_ranges {
                    let at = ranges_off + r * range_stride;
                    let range_type = read_u32(rts0, at)?;
                    if range_type > MAX_RANGE_TYPE {
                        return Err("invalid RTS0 descriptor range type");
                    }
                    let num_descriptors = read_u32(rts0, at + 4)?;
                    let base_shader_register = read_u32(rts0, at + 8)?;
                    let register_space = read_u32(rts0, at + 12)?;
                    let offset_in_descriptors_from_table_start = if version == VERSION_1_0 {
                        read_u32(rts0, at + 16)?
                    } else {
                        // Word 4 (+16) is v1.1/v1.2 flags; v1.0 downgrades it away.
                        read_u32(rts0, at + 20)?
                    };
                    ranges.push(DescriptorRange {
                        range_type,
                        num_descriptors,
                        base_shader_register,
                        register_space,
                        offset_in_descriptors_from_table_start,
                    });
                }
                let boxed = ranges.into_boxed_slice();
                let ptr = if boxed.is_empty() {
                    std::ptr::null()
                } else {
                    boxed.as_ptr().cast::<c_void>()
                };
                owned_ranges.push(boxed);
                RootParamUnion {
                    table: DescriptorTable {
                        num_ranges: num_ranges as u32,
                        ranges: ptr,
                    },
                }
            }
            PARAM_CONSTANTS => RootParamUnion {
                constants: RootConstants {
                    shader_register: read_u32(rts0, payload)?,
                    register_space: read_u32(rts0, payload + 4)?,
                    num_32bit_values: read_u32(rts0, payload + 8)?,
                },
            },
            PARAM_CBV | PARAM_SRV | PARAM_UAV => {
                if version >= VERSION_1_1 {
                    // Verify optional v1.1/v1.2 descriptor flags dword is in bounds.
                    let _ = read_u32(rts0, payload + 8)?;
                }
                RootParamUnion {
                    descriptor: RootDescriptor {
                        shader_register: read_u32(rts0, payload)?,
                        register_space: read_u32(rts0, payload + 4)?,
                    },
                }
            }
            _ => return Err("invalid RTS0 parameter type"),
        };

        parameters.push(RootParameter {
            parameter_type: param_type,
            body,
            shader_visibility: visibility,
        });
    }

    let sampler_stride = if version == VERSION_1_2 {
        STATIC_SAMPLER_V12_SIZE
    } else {
        STATIC_SAMPLER_V10_SIZE
    };
    let sampler_bytes = sampler_count
        .checked_mul(sampler_stride)
        .ok_or("RTS0 sampler byte length overflow")?;
    if sampler_count > 0
        && samplers_offset
            .checked_add(sampler_bytes)
            .is_none_or(|end| end > rts0.len())
    {
        return Err("RTS0 static samplers out of bounds");
    }

    let mut samplers = Vec::with_capacity(sampler_count);
    for i in 0..sampler_count {
        let at = samplers_offset + i * sampler_stride;
        samplers.push(StaticSamplerDesc {
            filter: read_u32(rts0, at)?,
            address_u: read_u32(rts0, at + 4)?,
            address_v: read_u32(rts0, at + 8)?,
            address_w: read_u32(rts0, at + 12)?,
            mip_lod_bias: f32::from_bits(read_u32(rts0, at + 16)?),
            max_anisotropy: read_u32(rts0, at + 20)?,
            comparison_func: read_u32(rts0, at + 24)?,
            border_color: read_u32(rts0, at + 28)?,
            min_lod: f32::from_bits(read_u32(rts0, at + 32)?),
            max_lod: f32::from_bits(read_u32(rts0, at + 36)?),
            shader_register: read_u32(rts0, at + 40)?,
            register_space: read_u32(rts0, at + 44)?,
            shader_visibility: read_u32(rts0, at + 48)?,
        });
    }

    let parameters = parameters.into_boxed_slice();
    let samplers = samplers.into_boxed_slice();
    let desc = Desc {
        parameter_count: parameters.len() as u32,
        parameters: if parameters.is_empty() {
            std::ptr::null()
        } else {
            parameters.as_ptr().cast()
        },
        sampler_count: samplers.len() as u32,
        samplers: if samplers.is_empty() {
            std::ptr::null()
        } else {
            samplers.as_ptr().cast()
        },
        flags,
    };

    Ok(OwnedRootDescV10 {
        desc,
        _parameters: parameters,
        _samplers: samplers,
        _ranges: owned_ranges,
    })
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_u32_at(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn read_u32(data: &[u8], at: usize) -> Result<u32, &'static str> {
    data.get(at..at + 4)
        .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
        .ok_or("truncated RTS0 data")
}

fn push_static_sampler_v10(out: &mut Vec<u8>, s: &StaticSamplerDesc) {
    push_u32(out, s.filter);
    push_u32(out, s.address_u);
    push_u32(out, s.address_v);
    push_u32(out, s.address_w);
    push_u32(out, s.mip_lod_bias.to_bits());
    push_u32(out, s.max_anisotropy);
    push_u32(out, s.comparison_func);
    push_u32(out, s.border_color);
    push_u32(out, s.min_lod.to_bits());
    push_u32(out, s.max_lod.to_bits());
    push_u32(out, s.shader_register);
    push_u32(out, s.register_space);
    push_u32(out, s.shader_visibility);
}
