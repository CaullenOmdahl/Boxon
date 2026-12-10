//! Passthrough hooks for title-loaded `XboxBvhBuilder.dll` entry points.
//!
//! During hardware-RT bring-up, we intercept GTA VI's static imports of
//! `XboxBvhBuilder.dll` so exact BLAS/TLAS build, rehydrate, and copy
//! descriptors flow to `vkback` over `vklive` while still executing the real
//! `XboxBvhBuilder.dll` code unmodified.

#[cfg(all(windows, feature = "vklive"))]
mod imp {
    use core::ffi::c_void;
    use core::mem::size_of;
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    /// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct D3D12BuildInputs {
        pub as_type: u32,
        pub flags: u32,
        pub num_descs: u32,
        pub descs_layout: u32,
        pub ptr_or_va: u64,
    }

    /// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes = `0x30`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct D3D12BuildDesc {
        pub dst_va: u64,
        pub inputs: D3D12BuildInputs,
        pub src_va: u64,
        pub scratch_va: u64,
    }

    /// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` (80 bytes = `0x50`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct D3D12XboxBatchedDesc2 {
        pub desc: D3D12BuildDesc,
        pub num_postbuild: u32,
        pub _pad: u32,
        pub postbuild: *const c_void,
        pub _extra: [u64; 2],
    }

    /// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes = `0x38`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct D3D12GeomDesc {
        pub geom_type: u32,
        pub flags: u32,
        pub transform_va: u64,
        pub index_fmt: u32,
        pub vertex_fmt: u32,
        pub index_count: u32,
        pub vertex_count: u32,
        pub index_va: u64,
        pub vertex_va: u64,
        pub vertex_stride: u64,
    }

    const _: () = assert!(size_of::<D3D12BuildInputs>() == 24);
    const _: () = assert!(size_of::<D3D12BuildDesc>() == 0x30);
    const _: () = assert!(size_of::<D3D12XboxBatchedDesc2>() == 0x50);
    const _: () = assert!(size_of::<D3D12GeomDesc>() == 0x38);

    const SYM_BUILD: &str = "?BuildRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@IPEBUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC@@@Z";
    const SYM_BUILD_BATCHED2: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
    const SYM_COPY: &str = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";
    const SYM_REHYDRATE_BATCHED2: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";

    static REAL_BUILD: AtomicUsize = AtomicUsize::new(0);
    static REAL_BUILD_BATCHED2: AtomicUsize = AtomicUsize::new(0);
    static REAL_COPY: AtomicUsize = AtomicUsize::new(0);
    static REAL_REHYDRATE_BATCHED2: AtomicUsize = AtomicUsize::new(0);

    const MAX_BATCH_DESCS: u32 = 4096;
    const MAX_PACKED_GEOMS: u32 = 32;

    fn pack_geoms(inputs: &D3D12BuildInputs, out: &mut Vec<u8>) {
        out.clear();
        if inputs.as_type != 1 || inputs.num_descs == 0 || inputs.ptr_or_va == 0 {
            return;
        }
        let count = inputs.num_descs.min(MAX_PACKED_GEOMS) as usize;
        out.reserve(count * 56);
        for i in 0..count {
            // SAFETY: caller validates `inputs.ptr_or_va` against `descs_layout` just before the
            // real `XboxBvhBuilder.dll` entry reads the exact same array.
            let geom = unsafe {
                match inputs.descs_layout {
                    0 => &*(inputs.ptr_or_va as *const D3D12GeomDesc).add(i),
                    1 => {
                        let ptr = *(inputs.ptr_or_va as *const *const D3D12GeomDesc).add(i);
                        if ptr.is_null() {
                            continue;
                        }
                        &*ptr
                    }
                    _ => break,
                }
            };
            out.extend_from_slice(&geom.geom_type.to_le_bytes());
            out.extend_from_slice(&geom.flags.to_le_bytes());
            out.extend_from_slice(&geom.index_fmt.to_le_bytes());
            out.extend_from_slice(&geom.vertex_fmt.to_le_bytes());
            out.extend_from_slice(&geom.index_count.to_le_bytes());
            out.extend_from_slice(&geom.vertex_count.to_le_bytes());
            out.extend_from_slice(&geom.index_va.to_le_bytes());
            out.extend_from_slice(&geom.vertex_va.to_le_bytes());
            out.extend_from_slice(&geom.vertex_stride.to_le_bytes());
            out.extend_from_slice(&geom.transform_va.to_le_bytes());
        }
    }

    fn emit_build(cmd_list: *mut c_void, kind: u8, desc: &D3D12BuildDesc, src_override: u64, geoms_buf: &mut Vec<u8>) {
        let src_va = if src_override != 0 { src_override } else { desc.src_va };
        let instances_va = if desc.inputs.as_type == 0 { desc.inputs.ptr_or_va } else { 0 };
        pack_geoms(&desc.inputs, geoms_buf);
        let geoms_arg = if geoms_buf.is_empty() {
            crate::record::Bytes(core::ptr::null(), 0)
        } else {
            crate::record::Bytes(geoms_buf.as_ptr(), geoms_buf.len())
        };
        let cmd_u64 = cmd_list as u64;
        crate::record::view_table(
            crate::record::Entry::RtasBuild,
            &[
                &cmd_u64 as &dyn crate::record::Arg,
                &kind as &dyn crate::record::Arg,
                &desc.dst_va as &dyn crate::record::Arg,
                &src_va as &dyn crate::record::Arg,
                &desc.scratch_va as &dyn crate::record::Arg,
                &desc.inputs.as_type as &dyn crate::record::Arg,
                &desc.inputs.flags as &dyn crate::record::Arg,
                &desc.inputs.num_descs as &dyn crate::record::Arg,
                &desc.inputs.descs_layout as &dyn crate::record::Arg,
                &instances_va as &dyn crate::record::Arg,
                &geoms_arg as &dyn crate::record::Arg,
            ],
        );
    }

    extern "system" fn hook_build(
        this: *mut c_void,
        cmd_list: *mut c_void,
        desc: *const D3D12BuildDesc,
        num_postbuild: u32,
        postbuild: *const c_void,
    ) {
        if !desc.is_null() {
            let mut geoms_buf = Vec::new();
            // SAFETY: non-null build descriptor passed from title to XboxBvhBuilder.dll.
            emit_build(cmd_list, 0, unsafe { &*desc }, 0, &mut geoms_buf);
        }
        let real = REAL_BUILD.load(Relaxed);
        if real != 0 {
            type FnTy = extern "system" fn(*mut c_void, *mut c_void, *const D3D12BuildDesc, u32, *const c_void);
            // SAFETY: exact function pointer resolved from XboxBvhBuilder.dll.
            let f: FnTy = unsafe { core::mem::transmute(real) };
            f(this, cmd_list, desc, num_postbuild, postbuild);
        }
    }

    extern "system" fn hook_build_batched2(
        this: *mut c_void,
        cmd_list: *mut c_void,
        num_descs: u32,
        descs: *const D3D12XboxBatchedDesc2,
    ) {
        if !descs.is_null() && num_descs > 0 {
            let n = num_descs.min(MAX_BATCH_DESCS) as usize;
            let mut geoms_buf = Vec::new();
            for i in 0..n {
                // SAFETY: caller provides `num_descs` elements at `descs`.
                let d = unsafe { &*descs.add(i) };
                emit_build(cmd_list, 0, &d.desc, 0, &mut geoms_buf);
            }
        }
        let real = REAL_BUILD_BATCHED2.load(Relaxed);
        if real != 0 {
            type FnTy = extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D12XboxBatchedDesc2);
            // SAFETY: exact function pointer resolved from XboxBvhBuilder.dll.
            let f: FnTy = unsafe { core::mem::transmute(real) };
            f(this, cmd_list, num_descs, descs);
        }
    }

    extern "system" fn hook_copy(
        this: *mut c_void,
        cmd_list: *mut c_void,
        dst_va: u64,
        src_va: u64,
        mode: u32,
    ) {
        let cmd_u64 = cmd_list as u64;
        crate::record::view_table(
            crate::record::Entry::RtasCopy,
            &[
                &cmd_u64 as &dyn crate::record::Arg,
                &dst_va as &dyn crate::record::Arg,
                &src_va as &dyn crate::record::Arg,
                &mode as &dyn crate::record::Arg,
            ],
        );
        let real = REAL_COPY.load(Relaxed);
        if real != 0 {
            type FnTy = extern "system" fn(*mut c_void, *mut c_void, u64, u64, u32);
            // SAFETY: exact function pointer resolved from XboxBvhBuilder.dll.
            let f: FnTy = unsafe { core::mem::transmute(real) };
            f(this, cmd_list, dst_va, src_va, mode);
        }
    }

    extern "system" fn hook_rehydrate_batched2(
        this: *mut c_void,
        cmd_list: *mut c_void,
        num_descs: u32,
        descs: *const D3D12BuildDesc,
        header_addrs: *const u64,
    ) -> i32 {
        if !descs.is_null() && num_descs > 0 {
            let n = num_descs.min(MAX_BATCH_DESCS) as usize;
            let mut geoms_buf = Vec::new();
            for i in 0..n {
                // SAFETY: caller provides `num_descs` elements at `descs` (and optional `header_addrs`).
                let d = unsafe { &*descs.add(i) };
                // SAFETY: a non-null `header_addrs` holds one address per description (`i < num_descs`), like `descs`.
                let src_override = if header_addrs.is_null() { 0 } else { unsafe { *header_addrs.add(i) } };
                emit_build(cmd_list, 1, d, src_override, &mut geoms_buf);
            }
        }
        let real = REAL_REHYDRATE_BATCHED2.load(Relaxed);
        if real != 0 {
            type FnTy = extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D12BuildDesc, *const u64) -> i32;
            // SAFETY: exact function pointer resolved from XboxBvhBuilder.dll.
            let f: FnTy = unsafe { core::mem::transmute(real) };
            f(this, cmd_list, num_descs, descs, header_addrs)
        } else {
            0
        }
    }

    pub fn resolve(dll: &str, symbol: &str, real_address: usize) -> Option<usize> {
        if !dll.eq_ignore_ascii_case("XboxBvhBuilder.dll") || real_address == 0 {
            return None;
        }
        match symbol {
            SYM_BUILD => {
                REAL_BUILD.store(real_address, Relaxed);
                Some(hook_build as *const () as usize)
            }
            SYM_BUILD_BATCHED2 => {
                REAL_BUILD_BATCHED2.store(real_address, Relaxed);
                Some(hook_build_batched2 as *const () as usize)
            }
            SYM_COPY => {
                REAL_COPY.store(real_address, Relaxed);
                Some(hook_copy as *const () as usize)
            }
            SYM_REHYDRATE_BATCHED2 => {
                REAL_REHYDRATE_BATCHED2.store(real_address, Relaxed);
                Some(hook_rehydrate_batched2 as *const () as usize)
            }
            _ => None,
        }
    }
}

/// Returns a passthrough wrapper address for supported `XboxBvhBuilder.dll` exports in
/// `vklive` Windows builds while recording `real_address` to forward to.
pub fn resolve(dll: &str, symbol: &str, real_address: usize) -> Option<usize> {
    #[cfg(all(windows, feature = "vklive"))]
    {
        imp::resolve(dll, symbol, real_address)
    }
    #[cfg(not(all(windows, feature = "vklive")))]
    {
        let _ = (dll, symbol, real_address);
        None
    }
}
