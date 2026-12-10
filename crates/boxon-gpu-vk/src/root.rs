//! Root signatures and pure-Rust DXBC `RTS0` serialization/deserialization.
//!
//! `D3D12SerializeRootSignature`, `D3D12SerializeVersionedRootSignature`, and
//! `D3D12CreateRootSignatureDeserializer` are implemented natively in pure Rust
//! (via [`root_blob`]) with zero dependency on a host D3D12 runtime. Console-only
//! root signature flags (`bits 24..31`) are stripped during serialization.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use crate::object::{
    self, E_INVALIDARG, HRESULT, Iid, Object, ROOT_SIGNATURE, S_OK, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;
use crate::root_blob;

const ROOT_SIGNATURE_IIDS: [Iid; 3] = [
    guid(
        0xc54a6b66,
        0x72df,
        0x4ee8,
        [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// `ID3D10Blob` (`{8ba5fb08-5195-40e2-ac58-0d989c3a0102}`, aliased as `ID3DBlob`).
const D3D10_BLOB_IID: Iid = guid(
    0x8ba5_fb08,
    0x5195,
    0x40e2,
    [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02],
);

/// `ID3D12RootSignatureDeserializer` (`{34ab647b-3cc8-46ac-841b-c0965645c046}`).
const ROOT_DESERIALIZER_IID: Iid = guid(
    0x34ab_647b,
    0x3cc8,
    0x46ac,
    [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46],
);

pub(crate) const CONSOLE_FLAGS: u32 = 0xff00_0000;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    pub(crate) parameter_count: u32,
    pub(crate) parameters: *const c_void,
    pub(crate) sampler_count: u32,
    pub(crate) samplers: *const c_void,
    pub(crate) flags: u32,
}

/// Every version's description starts with the fields of [`Desc`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VersionedDesc {
    version: u32,
    desc: Desc,
}

fn without_console_flags(desc: Desc) -> Desc {
    if desc.flags & CONSOLE_FLAGS != 0 {
        tracing::debug!(
            flags = format_args!("{:#x}", desc.flags),
            "console root signature flags dropped"
        );
    }
    Desc {
        flags: desc.flags & !CONSOLE_FLAGS,
        ..desc
    }
}

#[repr(C)]
struct D3DBlob {
    object: Object,
    bytes: Box<[u8]>,
}

extern "system" fn blob_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let known = [D3D10_BLOB_IID];
    let found = object::is(iid, &known).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}

extern "system" fn blob_release(this: This) -> u32 {
    object::release_boxed::<D3DBlob>(this)
}

extern "system" fn blob_pointer(this: This) -> *mut c_void {
    if this.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `this` is a valid `D3DBlob`.
    let blob = unsafe { &*this.cast::<D3DBlob>() };
    if blob.bytes.is_empty() {
        std::ptr::null_mut()
    } else {
        blob.bytes.as_ptr().cast_mut().cast()
    }
}

extern "system" fn blob_size(this: This) -> usize {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a valid `D3DBlob`.
    unsafe { &*this.cast::<D3DBlob>() }.bytes.len()
}

/// `ID3DBlob` (`IUnknown` 3 methods + `GetBufferPointer` `0x18` + `GetBufferSize` `0x20`).
static BLOB_FUNCTIONS: Table<5> = Table([
    blob_query as *const (),
    object::add_ref as *const (),
    blob_release as *const (),
    blob_pointer as *const (),
    blob_size as *const (),
]);

pub(crate) fn make_blob(bytes: Vec<u8>) -> This {
    let boxed = Box::new(D3DBlob {
        object: Object::new(&BLOB_FUNCTIONS),
        bytes: bytes.into_boxed_slice(),
    });
    let ptr: This = Box::into_raw(boxed).cast();
    object::add_ref(ptr);
    ptr
}

fn write_error_blob(error: *mut *mut c_void, message: &str) {
    if !error.is_null() {
        let mut msg = message.as_bytes().to_vec();
        msg.push(0);
        // SAFETY: `error` was checked non-null; caller provides pointer storage.
        unsafe { error.write(make_blob(msg).cast_mut().cast()) };
    }
}

fn serialize_inner(
    version: u32,
    desc: Desc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // INVARIANT (#212): Clear caller output pointers on entry and serialize pure-Rust DXBC
    // `RTS0` blobs without calling any host D3D12 runtime export.
    if !blob.is_null() {
        // SAFETY: `blob` is non-null.
        unsafe { blob.write(std::ptr::null_mut()) };
    }
    if !error.is_null() {
        // SAFETY: `error` is non-null.
        unsafe { error.write(std::ptr::null_mut()) };
    }
    if blob.is_null() {
        return E_INVALIDARG;
    }
    let clean = without_console_flags(desc);
    // SAFETY: caller guarantees `clean.parameters` / `clean.samplers` point to valid
    // arrays for the non-zero counts passed in `desc`.
    match unsafe { root_blob::serialize_rts0(version, &clean) } {
        Ok(bytes) => {
            // SAFETY: `blob` is checked non-null above.
            unsafe { blob.write(make_blob(bytes).cast_mut().cast()) };
            S_OK
        }
        Err(msg) => {
            tracing::warn!(version, reason = msg, "root signature serialization failed");
            write_error_blob(error, msg);
            E_INVALIDARG
        }
    }
}

/// `d3d12_xs!D3D12SerializeRootSignature`.
pub extern "system" fn serialize(
    desc: *const Desc,
    version: u32,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        if !blob.is_null() {
            // SAFETY: `blob` is non-null.
            unsafe { blob.write(std::ptr::null_mut()) };
        }
        if !error.is_null() {
            // SAFETY: `error` is non-null.
            unsafe { error.write(std::ptr::null_mut()) };
        }
        return E_INVALIDARG;
    };
    serialize_inner(version, desc, blob, error)
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature`.
pub extern "system" fn serialize_versioned(
    desc: *const VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        if !blob.is_null() {
            // SAFETY: `blob` is non-null.
            unsafe { blob.write(std::ptr::null_mut()) };
        }
        if !error.is_null() {
            // SAFETY: `error` is non-null.
            unsafe { error.write(std::ptr::null_mut()) };
        }
        return E_INVALIDARG;
    };
    serialize_inner(desc.version, desc.desc, blob, error)
}

#[repr(C)]
struct RootSignatureDeserializer {
    object: Object,
    owned: root_blob::OwnedRootDescV10,
}

extern "system" fn deserializer_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let known = [ROOT_DESERIALIZER_IID];
    let found = object::is(iid, &known).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}

extern "system" fn deserializer_release(this: This) -> u32 {
    object::release_boxed::<RootSignatureDeserializer>(this)
}

extern "system" fn deserializer_get_desc(this: This) -> *const Desc {
    if this.is_null() {
        return std::ptr::null();
    }
    // SAFETY: `this` is a live `RootSignatureDeserializer` whose `owned` arrays
    // live on the heap until final `Release`.
    let des = unsafe { &*this.cast::<RootSignatureDeserializer>() };
    &raw const des.owned.desc
}

/// `ID3D12RootSignatureDeserializer` (`IUnknown` 3 + `GetRootSignatureDesc` `0x18`).
static DESERIALIZER_FUNCTIONS: Table<4> = Table([
    deserializer_query as *const (),
    object::add_ref as *const (),
    deserializer_release as *const (),
    deserializer_get_desc as *const (),
]);

/// `d3d12_xs!D3D12CreateRootSignatureDeserializer`: parses serialized DXBC
/// `RTS0` blobs purely in Rust and exposes a COM `ID3D12RootSignatureDeserializer`
/// (with `IUnknown` and `GetRootSignatureDesc`).
pub extern "system" fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: `out` is checked non-null before zeroing.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    if blob.is_null() || size == 0 || iid.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: caller passes a readable blob of `size` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(blob, size) };
    let owned = match root_blob::deserialize_rts0_v10(bytes) {
        Ok(owned) => owned,
        Err(reason) => {
            tracing::warn!(size, reason, "invalid RTS0 root signature blob");
            return E_INVALIDARG;
        }
    };
    let deserializer = Box::new(RootSignatureDeserializer {
        object: Object::new(&DESERIALIZER_FUNCTIONS),
        owned,
    });
    object::hand_out(
        ROOT_SIGNATURE,
        deserializer,
        iid,
        &[ROOT_DESERIALIZER_IID],
        out.cast(),
    )
}

#[repr(C)]
struct RootSignature {
    object: Object,
    /// The serialized form, kept for translating pipelines later.
    blob: Vec<u8>,
}

/// Device method.
pub(crate) extern "system" fn create(
    _this: This,
    _nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(all(windows, feature = "vklive"))]
    let _creation = crate::record::creation!(
        crate::record::Entry::CreateRoot,
        _this,
        out,
        _nodes,
        crate::record::Bytes(blob, size),
        crate::record::Bytes::of(iid, 1)
    );
    if blob.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `size` bytes.
    let blob = unsafe { std::slice::from_raw_parts(blob, size) }.to_vec();
    tracing::debug!(size, "root signature");
    let root = Box::new(RootSignature {
        object: Object::new(&FUNCTIONS),
        blob,
    });
    object::hand_out(ROOT_SIGNATURE, root, iid, &ROOT_SIGNATURE_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ROOT_SIGNATURE_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<RootSignature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ROOT_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::ROOT_SIGNATURE);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{E_NOINTERFACE, E_NOTIMPL, E_POINTER, S_FALSE, slot};

    /// An interface we do not implement.
    const OTHER_IID: Iid = guid(0x5a5a_5a5a, 0x5a5a, 0x5a5a, [0x5a; 8]);

    /// Plain bytes for `create` smoke checks.
    const BLOB: [u8; 4] = [0x01, 0x02, 0x03, 0x04];

    fn created(iid: &Iid) -> This {
        let mut out = std::ptr::null();
        let hr = create(
            std::ptr::null(),
            0,
            BLOB.as_ptr(),
            BLOB.len(),
            iid,
            &mut out,
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        out
    }

    fn read_blob(blob: *mut c_void) -> (This, &'static [u8]) {
        assert!(!blob.is_null());
        let obj = blob.cast_const().cast::<Object>();
        let data = slot::<extern "system" fn(This) -> *const u8>(obj, 0x18)(obj);
        let size = slot::<extern "system" fn(This) -> usize>(obj, 0x20)(obj);
        assert!(size > 0);
        // SAFETY: caller owns `blob` until release.
        let bytes = unsafe { std::slice::from_raw_parts(data, size) };
        (obj, bytes)
    }

    /// The host's structures, field for field (64-bit layout).
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn descriptions_keep_the_pc_layout() {
        assert_eq!(std::mem::size_of::<Desc>(), 40);
        assert_eq!(std::mem::offset_of!(Desc, parameter_count), 0);
        assert_eq!(std::mem::offset_of!(Desc, parameters), 8);
        assert_eq!(std::mem::offset_of!(Desc, sampler_count), 16);
        assert_eq!(std::mem::offset_of!(Desc, samplers), 24);
        assert_eq!(std::mem::offset_of!(Desc, flags), 32);
        assert_eq!(std::mem::size_of::<VersionedDesc>(), 48);
        assert_eq!(std::mem::offset_of!(VersionedDesc, version), 0);
        assert_eq!(std::mem::offset_of!(VersionedDesc, desc), 8);
    }

    #[test]
    fn console_flags_are_dropped_and_the_rest_kept() {
        assert_eq!(CONSOLE_FLAGS, 0xff00_0000);
        let desc = Desc {
            parameter_count: 2,
            parameters: BLOB.as_ptr().cast(),
            sampler_count: 1,
            samplers: BLOB.as_ptr().cast(),
            flags: 0xffff_ffff,
        };
        let plain = without_console_flags(desc);
        assert_eq!(plain.flags, 0x00ff_ffff);
        assert_eq!((plain.parameter_count, plain.sampler_count), (2, 1));
        assert!(std::ptr::eq(plain.parameters, desc.parameters));
        assert!(std::ptr::eq(plain.samplers, desc.samplers));

        let low = Desc {
            flags: 0x00ab_cdef,
            ..desc
        };
        assert_eq!(without_console_flags(low).flags, 0x00ab_cdef);
        let none = Desc { flags: 0, ..desc };
        assert_eq!(without_console_flags(none).flags, 0);
    }

    #[test]
    fn serializers_reject_a_null_description() {
        let mut blob = std::ptr::null_mut();
        let mut error = std::ptr::null_mut();
        assert_eq!(
            serialize(std::ptr::null(), 1, &mut blob, &mut error),
            E_INVALIDARG
        );
        assert_eq!(
            serialize_versioned(std::ptr::null(), &mut blob, &mut error),
            E_INVALIDARG
        );
        assert!(blob.is_null() && error.is_null());
    }

    #[test]
    fn deserializer_creation_rejects_missing_arguments() {
        let iid = ROOT_DESERIALIZER_IID;
        let mut out = std::ptr::null_mut();
        assert_eq!(
            create_deserializer(std::ptr::null(), BLOB.len(), &iid, &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            create_deserializer(BLOB.as_ptr(), BLOB.len(), std::ptr::null(), &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            create_deserializer(BLOB.as_ptr(), 0, &iid, &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            create_deserializer(BLOB.as_ptr(), BLOB.len(), &iid, std::ptr::null_mut()),
            E_INVALIDARG
        );
        assert!(out.is_null());
    }

    #[test]
    fn creating_a_root_signature_checks_its_arguments() {
        let iid = ROOT_SIGNATURE_IIDS[0];
        let mut out = std::ptr::null();
        assert_eq!(
            create(
                std::ptr::null(),
                0,
                std::ptr::null(),
                BLOB.len(),
                &iid,
                &mut out
            ),
            E_INVALIDARG
        );
        assert_eq!(
            create(std::ptr::null(), 0, BLOB.as_ptr(), 0, &iid, &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());

        assert_eq!(
            create(
                std::ptr::null(),
                0,
                BLOB.as_ptr(),
                BLOB.len(),
                &OTHER_IID,
                &mut out
            ),
            E_NOINTERFACE
        );
        assert!(out.is_null());
        assert_eq!(
            create(
                std::ptr::null(),
                0,
                BLOB.as_ptr(),
                BLOB.len(),
                std::ptr::null(),
                &mut out
            ),
            E_NOINTERFACE
        );
        assert!(out.is_null());

        assert_eq!(
            create(
                std::ptr::null(),
                0,
                BLOB.as_ptr(),
                BLOB.len(),
                &iid,
                std::ptr::null_mut()
            ),
            S_FALSE
        );
    }

    #[test]
    fn every_known_interface_creates_a_working_object() {
        let root = created(&ROOT_SIGNATURE_IIDS[0]);
        let query = slot::<extern "system" fn(This, *const Iid, *mut This) -> HRESULT>(root, 0);
        for iid in &ROOT_SIGNATURE_IIDS {
            let mut out = std::ptr::null();
            assert_eq!(query(root, iid, &mut out), S_OK);
            assert!(std::ptr::eq(out, root));
            assert_eq!(object::release(out), 1, "the original reference remains");
        }
        let mut out = std::ptr::null();
        assert_eq!(query(root, &OTHER_IID, &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(query(root, std::ptr::null(), &mut out), E_NOINTERFACE);
        assert_eq!(
            query(root, &ROOT_SIGNATURE_IIDS[0], std::ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(object::release(root), 0);
    }

    #[test]
    fn the_table_has_the_object_and_device_child_slots() {
        let root = created(&ROOT_SIGNATURE_IIDS[1]);
        assert_eq!(
            slot::<extern "system" fn() -> HRESULT>(root, 0x28)(),
            E_NOTIMPL
        );
        assert_eq!(
            slot::<extern "system" fn(This, *const u16) -> HRESULT>(root, 0x30)(
                root,
                std::ptr::null()
            ),
            S_OK
        );
        let mut device = std::ptr::null();
        let get_device =
            slot::<extern "system" fn(This, *const Iid, *mut This) -> HRESULT>(root, 0x38);
        assert_eq!(
            get_device(root, std::ptr::null(), &mut device),
            E_NOINTERFACE
        );
        assert!(device.is_null());
        assert_eq!(object::release(root), 0);
    }

    /// One 32-bit constant at b0, serialized purely in Rust, then turned into a root signature.
    #[test]
    fn native_serialized_blobs_create_root_signatures() {
        let parameter = root_blob::RootParameter {
            parameter_type: 1,
            body: root_blob::RootParamUnion {
                constants: root_blob::RootConstants {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 1,
                },
            },
            shader_visibility: 0,
        };
        let desc = Desc {
            parameter_count: 1,
            parameters: (&raw const parameter).cast(),
            sampler_count: 0,
            samplers: std::ptr::null(),
            flags: 0x0100_0001,
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize(&desc, 1, &mut blob, &mut error), S_OK);
        assert!(error.is_null());
        let (blob_obj, bytes) = read_blob(blob);
        assert_eq!(&bytes[0..4], b"DXBC");
        // Console flag bits 24..31 must be stripped in RTS0 flags.
        let mut out = std::ptr::null_mut();
        assert_eq!(
            create_deserializer(bytes.as_ptr(), bytes.len(), &ROOT_DESERIALIZER_IID, &mut out),
            S_OK
        );
        let des = out.cast_const().cast::<Object>();
        // SAFETY: `des` is the live deserialized root-signature object created above; the pointers and counts it reports describe memory it owns for the rest of this test.
        let read_desc = unsafe { &*slot::<extern "system" fn(This) -> *const Desc>(des, 0x18)(des) };
        assert_eq!((read_desc.parameter_count, read_desc.flags), (1, 1));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(des, 0x10)(des), 0);

        let mut root = std::ptr::null();
        assert_eq!(
            create(
                std::ptr::null(),
                0,
                bytes.as_ptr(),
                bytes.len(),
                &ROOT_SIGNATURE_IIDS[0],
                &mut root,
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(root, 0x10)(root), 0);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(blob_obj, 0x10)(blob_obj), 0);
    }

    /// Empty and versioned v1.1/v1.2 descriptions serialize with valid DXBC headers
    /// and deserialize cleanly to v1.0 via `ID3D12RootSignatureDeserializer`.
    #[test]
    fn versioned_roundtrip_handles_tables_descriptors_constants_and_samplers() {
        let ranges_v11 = [root_blob::DescriptorRange1 {
            range_type: 0, // SRV
            num_descriptors: 4,
            base_shader_register: 2,
            register_space: 1,
            flags: 0x2, // DATA_STATIC_WHILE_SET_AT_EXECUTE
            offset_in_descriptors_from_table_start: 8,
        }];
        let params_v11 = [
            root_blob::RootParameter {
                parameter_type: 0, // TABLE
                body: root_blob::RootParamUnion {
                    table: root_blob::DescriptorTable {
                        num_ranges: ranges_v11.len() as u32,
                        ranges: ranges_v11.as_ptr().cast(),
                    },
                },
                shader_visibility: 5, // PIXEL
            },
            root_blob::RootParameter {
                parameter_type: 1, // CONSTANTS
                body: root_blob::RootParamUnion {
                    constants: root_blob::RootConstants {
                        shader_register: 3,
                        register_space: 2,
                        num_32bit_values: 4,
                    },
                },
                shader_visibility: 0,
            },
            root_blob::RootParameter {
                parameter_type: 3, // SRV
                body: root_blob::RootParamUnion {
                    descriptor1: root_blob::RootDescriptor1 {
                        shader_register: 7,
                        register_space: 4,
                        flags: 0x4,
                    },
                },
                shader_visibility: 1, // VERTEX
            },
        ];
        let samplers_v12 = [root_blob::StaticSamplerDesc1 {
            filter: 0x15,
            address_u: 1,
            address_v: 2,
            address_w: 3,
            mip_lod_bias: -0.5,
            max_anisotropy: 8,
            comparison_func: 4,
            border_color: 1,
            min_lod: 0.0,
            max_lod: 12.0,
            shader_register: 1,
            register_space: 2,
            shader_visibility: 5,
            flags: 0x1,
        }];
        let desc = VersionedDesc {
            version: 3, // v1.2
            desc: Desc {
                parameter_count: params_v11.len() as u32,
                parameters: params_v11.as_ptr().cast(),
                sampler_count: samplers_v12.len() as u32,
                samplers: samplers_v12.as_ptr().cast(),
                flags: 0x0200_0041,
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&desc, &mut blob, &mut error), S_OK);
        assert!(error.is_null());
        let (blob_obj, bytes) = read_blob(blob);
        // MD5 digest must be populated (non-zero).
        assert_ne!(&bytes[4..20], &[0u8; 16]);

        let mut out = std::ptr::null_mut();
        assert_eq!(
            create_deserializer(bytes.as_ptr(), bytes.len(), &ROOT_DESERIALIZER_IID, &mut out),
            S_OK
        );
        let des = out.cast_const().cast::<Object>();
        // SAFETY: `des` is the live deserialized root-signature object created above; the pointers and counts it reports describe memory it owns for the rest of this test.
        let read_desc = unsafe { &*slot::<extern "system" fn(This) -> *const Desc>(des, 0x18)(des) };
        assert_eq!(
            (read_desc.parameter_count, read_desc.sampler_count, read_desc.flags),
            (3, 1, 0x41)
        );
        // SAFETY: `des` is the live deserialized root-signature object created above; the pointers and counts it reports describe memory it owns for the rest of this test.
        let read_params = unsafe {
            std::slice::from_raw_parts(
                read_desc.parameters.cast::<root_blob::RootParameter>(),
                read_desc.parameter_count as usize,
            )
        };
        assert_eq!((read_params[0].parameter_type, read_params[0].shader_visibility), (0, 5));
        // SAFETY: `des` is the live deserialized root-signature object created above; the pointers and counts it reports describe memory it owns for the rest of this test.
        let table = unsafe { read_params[0].body.table };
        assert_eq!(table.num_ranges, 1);
        // SAFETY: `des` is the live deserialized root-signature object created above; the pointers and counts it reports describe memory it owns for the rest of this test.
        let read_ranges = unsafe {
            std::slice::from_raw_parts(table.ranges.cast::<root_blob::DescriptorRange>(), 1)
        };
        assert_eq!(
            read_ranges[0],
            root_blob::DescriptorRange {
                range_type: 0,
                num_descriptors: 4,
                base_shader_register: 2,
                register_space: 1,
                offset_in_descriptors_from_table_start: 8,
            }
        );
        // SAFETY: `des` is the live deserialized root-signature object created above; the pointers and counts it reports describe memory it owns for the rest of this test.
        let read_consts = unsafe { read_params[1].body.constants };
        assert_eq!(read_consts.shader_register, 3);
        assert_eq!(read_consts.register_space, 2);
        assert_eq!(read_consts.num_32bit_values, 4);
        // SAFETY: `des` is the live deserialized root-signature object created above; the pointers and counts it reports describe memory it owns for the rest of this test.
        let read_srv = unsafe { read_params[2].body.descriptor };
        assert_eq!((read_srv.shader_register, read_srv.register_space), (7, 4));
        // SAFETY: `des` is the live deserialized root-signature object created above; the pointers and counts it reports describe memory it owns for the rest of this test.
        let read_samplers = unsafe {
            std::slice::from_raw_parts(
                read_desc.samplers.cast::<root_blob::StaticSamplerDesc>(),
                read_desc.sampler_count as usize,
            )
        };
        assert_eq!(
            (read_samplers[0].filter, read_samplers[0].max_anisotropy, read_samplers[0].shader_register),
            (0x15, 8, 1)
        );
        assert!((read_samplers[0].mip_lod_bias + 0.5).abs() < 1e-6);

        assert_eq!(slot::<extern "system" fn(This) -> u32>(des, 0x10)(des), 0);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(blob_obj, 0x10)(blob_obj), 0);
    }

    /// Truncated and garbage blobs are rejected cleanly with `E_INVALIDARG`.
    #[test]
    fn malformed_blobs_are_rejected_cleanly() {
        let desc = VersionedDesc {
            version: 1,
            desc: Desc {
                parameter_count: 0,
                parameters: std::ptr::null(),
                sampler_count: 0,
                samplers: std::ptr::null(),
                flags: 1,
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&desc, &mut blob, &mut error), S_OK);
        let (blob_obj, bytes) = read_blob(blob);

        let mut out = std::ptr::null_mut();
        assert_eq!(
            create_deserializer(bytes.as_ptr(), bytes.len() - 1, &ROOT_DESERIALIZER_IID, &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());

        // Unsupported version is rejected with an error blob.
        let bad_ver = VersionedDesc {
            version: 99,
            ..desc
        };
        let (mut err_blob_out, mut err_out) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(
            serialize_versioned(&bad_ver, &mut err_blob_out, &mut err_out),
            E_INVALIDARG
        );
        assert!(err_blob_out.is_null());
        let (err_obj, err_bytes) = read_blob(err_out);
        assert!(!err_bytes.is_empty());
        assert_eq!(slot::<extern "system" fn(This) -> u32>(err_obj, 0x10)(err_obj), 0);

        let garbage = [0xffu8; 64];
        assert_eq!(
            create_deserializer(garbage.as_ptr(), garbage.len(), &ROOT_DESERIALIZER_IID, &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());
        assert_eq!(slot::<extern "system" fn(This) -> u32>(blob_obj, 0x10)(blob_obj), 0);
    }
}
