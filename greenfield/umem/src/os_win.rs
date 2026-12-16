//! Native Windows (`VirtualAlloc2` placeholders + `CreateFileMapping2`/`MapViewOfFile3` +
//! `VK_EXT_external_memory_host`) platform backend for `umem`.
//!
//! Ownership & threading:
//! - A process-global `Mutex<VmTracker>` serializes placeholder split/coalesce and section view
//!   map/unmap mutations so `VirtualAlloc2`, `MapViewOfFile3`, `UnmapViewOfFile2`, and
//!   `VirtualFree` never race on overlapping placeholder ranges.
//! - `VmTracker::take_placeholder` walks the live Win32 VAD via `VirtualQuery` across `[dst, end)`
//!   and executes [`crate::intervals::plan_placeholder_take`] (`MEM_PRESERVE_PLACEHOLDER` edge
//!   splits + `MEM_COALESCE_PLACEHOLDERS` when spanning multiple fragments in one `AllocationBase`),
//!   so externally reserved or split placeholders never fail with `target range is not a placeholder`
//!   (`#546`).
//! - Section views are always mapped with `PAGE_READWRITE` in `MapViewOfFile3` and then narrowed
//!   via `VirtualProtect` when `Prot::None` or `Prot::Read` is requested (`#493`), ensuring
//!   subsequent `protect_range` upgrades to `PAGE_READWRITE` remain valid under Windows VAD rules.

use crate::intervals::{PlaceholderSpan, plan_placeholder_take};
use crate::{memreport, os_err, Error, Kind, Memory, Prot, RawChunk, Result};
use ash::vk;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex, OnceLock};
use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_INVALID_ADDRESS, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile3, UnmapViewOfFile, UnmapViewOfFile2, VirtualAlloc2,
    VirtualFree, VirtualProtect, VirtualQuery, FILE_MAP_ALL_ACCESS, MEM_COMMIT, MEM_DECOMMIT,
    MEM_EXTENDED_PARAMETER, MEM_PRESERVE_PLACEHOLDER, MEM_PRIVATE, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION,
    MEMORY_MAPPED_VIEW_ADDRESS, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY,
    PAGE_READWRITE, SEC_COMMIT,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Windows allocation / placeholder granularity (64 KiB).
pub(crate) const WIN_GRAN: u64 = 64 * 1024;
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

#[link(name = "vulkan-1", kind = "raw-dylib")]
extern "system" {
    fn vkGetInstanceProcAddr(
        instance: vk::Instance,
        p_name: *const std::ffi::c_char,
    ) -> vk::PFN_vkVoidFunction;
}

pub(crate) struct ExtDev {
    pub(crate) dev: ash::ext::external_memory_host::Device,
    pub(crate) mapped_host_ok: bool,
}

pub(crate) struct SectionHandle(pub(crate) HANDLE);
// SAFETY: Windows section HANDLEs are process-wide kernel object handles safe to send/share across threads.
unsafe impl Send for SectionHandle {}
unsafe impl Sync for SectionHandle {}
impl Drop for SectionHandle {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: owned section handle created by CreateFileMapping2 / CreateFileMappingW.
            unsafe { CloseHandle(self.0) };
        }
    }
}

#[derive(Clone)]
pub(crate) enum OsHandle {
    Section {
        section: Arc<SectionHandle>,
        host_ptr: *mut u8,
        len: u64,
    },
    Private {
        ptr: *mut u8,
        len: u64,
    },
    PlaceholderPrivate {
        addr: usize,
        len: u64,
    },
    External {
        ptr: *mut u8,
        len: u64,
    },
    #[cfg(test)]
    Fake(i32),
}

// SAFETY: pointers inside `OsHandle` refer to process-wide virtual mappings whose lifetimes are
// synchronized by `Memory::state`, `Claim`, and `binds::Order`.
unsafe impl Send for OsHandle {}
unsafe impl Sync for OsHandle {}

#[cfg(test)]
impl PartialEq for OsHandle {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Fake(a), Self::Fake(b)) => a == b,
            _ => false,
        }
    }
}

#[cfg(test)]
impl std::fmt::Debug for OsHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Section { len, .. } => write!(f, "Section({len:#x})"),
            Self::Private { len, .. } => write!(f, "Private({len:#x})"),
            Self::PlaceholderPrivate { addr, len } => write!(f, "PlaceholderPrivate({addr:#x}, {len:#x})"),
            Self::External { len, .. } => write!(f, "External({len:#x})"),
            Self::Fake(id) => write!(f, "Fake({id})"),
        }
    }
}

impl OsHandle {
    pub(crate) fn dummy() -> Self {
        Self::External { ptr: null_mut(), len: 0 }
    }

    pub(crate) fn can_alias(&self) -> bool {
        matches!(self, Self::Section { .. })
    }

    pub(crate) fn needs_sync_reap(&self) -> bool {
        matches!(self, Self::PlaceholderPrivate { .. } | Self::External { .. })
    }

    #[cfg(test)]
    pub(crate) fn fake(id: i32) -> Self {
        Self::Fake(id)
    }
}

fn prot_flags(p: Prot) -> PAGE_PROTECTION_FLAGS {
    match p {
        Prot::None => PAGE_NOACCESS,
        Prot::Read => PAGE_READONLY,
        Prot::ReadWrite => PAGE_READWRITE,
    }
}

/// Returns `(initial_map_prot, post_map_virtual_protect)` for `MapViewOfFile3`.
///
/// INVARIANT (#493): `MapViewOfFile3` must always receive `PAGE_READWRITE` as its initial view
/// protection, and any narrower requested `Prot` (`Prot::None` / `Prot::Read`) must be applied
/// immediately afterward via `VirtualProtect`. Passing `PAGE_NOACCESS` directly to
/// `MapViewOfFile3` either fails with `ERROR_INVALID_PARAMETER` (87) or caps the view's VAD
/// protection so a later `VirtualProtect(..., PAGE_READWRITE)` fails with error 87 (and likewise
/// `PAGE_READONLY` blocks later upgrades to `PAGE_READWRITE`).
fn map_view_prot_plan(prot: Prot) -> (PAGE_PROTECTION_FLAGS, Option<PAGE_PROTECTION_FLAGS>) {
    match prot {
        Prot::ReadWrite => (PAGE_READWRITE, None),
        Prot::Read => (PAGE_READWRITE, Some(PAGE_READONLY)),
        Prot::None => (PAGE_READWRITE, Some(PAGE_NOACCESS)),
    }
}

pub(crate) unsafe fn load_entry() -> Result<ash::Entry> {
    // INVARIANT (#508): Defense-in-depth in case an internal caller invokes `os::load_entry()`
    // directly instead of `crate::load_entry()`.
    crate::disable_broken_windows_vk_layers();
    Ok(ash::Entry::from_static_fn(ash::StaticFn {
        get_instance_proc_addr: vkGetInstanceProcAddr,
    }))
}

pub(crate) fn instance_surface_exts() -> [&'static std::ffi::CStr; 2] {
    [ash::khr::surface::NAME, ash::khr::win32_surface::NAME]
}

// INVARIANT (#480): Windows title-memory import relies exclusively on `VK_EXT_external_memory_host`
// (never Linux fd/dma-buf); `gpusel::Caps::missing` and `device.rs` must gate on this extension.
pub(crate) fn create_ext_dev(instance: &ash::Instance, device: &ash::Device) -> ExtDev {
    ExtDev {
        dev: ash::ext::external_memory_host::Device::new(instance, device),
        mapped_host_ok: true,
    }
}

unsafe fn probe_host_ptr_import(
    device: &ash::Device,
    dev: &ash::ext::external_memory_host::Device,
    types: &[Option<u32>; 3],
    host_ptr: *mut c_void,
    size: u64,
) -> std::result::Result<(), vk::Result> {
    use vk::BufferUsageFlags as U;
    let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
    let buffer = device.create_buffer(
        &vk::BufferCreateInfo::default()
            .size(size)
            .usage(U::TRANSFER_SRC | U::TRANSFER_DST | U::STORAGE_BUFFER)
            .push_next(&mut ext_buf),
        None,
    )?;
    let req = device.get_buffer_memory_requirements(buffer);
    let mut hp_props = vk::MemoryHostPointerPropertiesEXT::default();
    if let Err(e) = (dev.fp().get_memory_host_pointer_properties_ext)(
        dev.device(),
        vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
        host_ptr,
        &mut hp_props,
    )
    .result()
    {
        device.destroy_buffer(buffer, None);
        return Err(e);
    }
    let allowed = hp_props.memory_type_bits & req.memory_type_bits;
    let pick = |cand: Option<u32>| cand.filter(|&i| allowed & (1 << i) != 0);
    let ty = pick(types[Kind::GttCached.index()])
        .or_else(|| pick(types[Kind::GttWriteCombined.index()]))
        .or_else(|| pick(types[Kind::Vram.index()]))
        .or_else(|| (allowed != 0).then(|| allowed.trailing_zeros()));
    let Some(ty) = ty else {
        device.destroy_buffer(buffer, None);
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    };
    let mut imp = vk::ImportMemoryHostPointerInfoEXT::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
        .host_pointer(host_ptr);
    let res = device.allocate_memory(
        &vk::MemoryAllocateInfo::default()
            .allocation_size(req.size.max(size))
            .memory_type_index(ty)
            .push_next(&mut imp),
        None,
    );
    if let Ok(m) = res {
        device.free_memory(m, None);
    }
    device.destroy_buffer(buffer, None);
    res.map(|_| ())
}

pub(crate) fn probe_device(device: &ash::Device, ext: &mut ExtDev, types: &[Option<u32>; 3]) {
    unsafe {
        let Ok(section) = create_section(WIN_GRAN) else {
            return;
        };
        let view = MapViewOfFile3(
            section.0,
            GetCurrentProcess(),
            null(),
            0,
            WIN_GRAN as usize,
            0,
            PAGE_READWRITE,
            null_mut(),
            0,
        );
        if view.Value.is_null() {
            return;
        }
        let sec_res = probe_host_ptr_import(device, &ext.dev, types, view.Value, WIN_GRAN);
        UnmapViewOfFile(view);
        drop(section);
        match sec_res {
            Ok(()) => ext.mapped_host_ok = true,
            Err(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE | vk::Result::ERROR_OUT_OF_HOST_MEMORY) => {
                let priv_ptr = windows_sys::Win32::System::Memory::VirtualAlloc(
                    null(),
                    WIN_GRAN as usize,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                );
                if !priv_ptr.is_null() {
                    let priv_res = probe_host_ptr_import(device, &ext.dev, types, priv_ptr, WIN_GRAN);
                    VirtualFree(priv_ptr, 0, MEM_RELEASE);
                    if priv_res.is_ok() {
                        ext.mapped_host_ok = false;
                    }
                }
            }
            Err(_) => {}
        }
    }
}

pub(crate) fn supports_host_alias(mem: &Memory) -> bool {
    mem.ext.mapped_host_ok
}

type CreateFileMapping2Fn = unsafe extern "system" fn(
    file: HANDLE,
    security_attributes: *const SECURITY_ATTRIBUTES,
    desired_access: u32,
    page_protection: PAGE_PROTECTION_FLAGS,
    allocation_attributes: u32,
    maximum_size: u64,
    name: *const u16,
    extended_parameters: *mut MEM_EXTENDED_PARAMETER,
    parameter_count: u32,
) -> HANDLE;

fn resolve_create_file_mapping2() -> Option<CreateFileMapping2Fn> {
    static FN: OnceLock<Option<CreateFileMapping2Fn>> = OnceLock::new();
    *FN.get_or_init(|| unsafe {
        let kb = GetModuleHandleA(c"kernelbase.dll".as_ptr().cast());
        if kb.is_null() {
            return None;
        }
        let p = GetProcAddress(kb, c"CreateFileMapping2".as_ptr().cast())?;
        Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, CreateFileMapping2Fn>(p))
    })
}

unsafe fn create_section(size: u64) -> Result<Arc<SectionHandle>> {
    let h = if let Some(cfm2) = resolve_create_file_mapping2() {
        cfm2(
            INVALID_HANDLE_VALUE,
            null(),
            FILE_MAP_ALL_ACCESS,
            PAGE_READWRITE,
            SEC_COMMIT,
            size,
            null(),
            null_mut(),
            0,
        )
    } else {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            null(),
            PAGE_READWRITE,
            (size >> 32) as u32,
            size as u32,
            null(),
        )
    };
    if h.is_null() || h == INVALID_HANDLE_VALUE {
        return Err(os_err());
    }
    Ok(Arc::new(SectionHandle(h)))
}

#[derive(Clone, Copy)]
struct Placeholder {
    end: usize,
    alloc_base: usize,
}

#[derive(Clone)]
struct MappedView {
    end: usize,
    alloc_base: usize,
    section: Arc<SectionHandle>,
    off: u64,
    prot: Prot,
}

#[derive(Clone, Copy)]
struct PrivateAlloc {
    end: usize,
    alloc_base: usize,
    vk_owned: bool,
}

#[derive(Default)]
struct VmTracker {
    placeholders: BTreeMap<usize, Placeholder>,
    views: BTreeMap<usize, MappedView>,
    privates: BTreeMap<usize, PrivateAlloc>,
}

fn tracker() -> &'static Mutex<VmTracker> {
    static T: OnceLock<Mutex<VmTracker>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(VmTracker::default()))
}

fn check_64k_aligned(at: usize, len: u64, off: u64) -> Result<()> {
    if len == 0 || !(at as u64).is_multiple_of(WIN_GRAN) || !len.is_multiple_of(WIN_GRAN) || !off.is_multiple_of(WIN_GRAN) {
        return Err(Error::Invalid(
            "Windows placeholder operations require 64 KiB alignment",
        ));
    }
    Ok(())
}

impl VmTracker {
    fn overlaps_any(&self, start: usize, end: usize) -> bool {
        let ph_hit = self
            .placeholders
            .range(..end)
            .next_back()
            .is_some_and(|(_, p)| p.end > start);
        let vw_hit = self
            .views
            .range(..end)
            .next_back()
            .is_some_and(|(_, v)| v.end > start);
        let pv_hit = self
            .privates
            .range(..end)
            .next_back()
            .is_some_and(|(_, p)| p.end > start);
        ph_hit || vw_hit || pv_hit
    }

    /// Removes any tracked placeholders overlapping `[lo, hi)` while preserving portions strictly
    /// outside `[lo, hi)` when an earlier cached entry was wider than the live Win32 VAD.
    fn clear_placeholders_in(&mut self, lo: usize, hi: usize) {
        let overlapping: Vec<(usize, Placeholder)> = self
            .placeholders
            .range(..hi)
            .rev()
            .take_while(|(_, p)| p.end > lo)
            .map(|(&s, &p)| (s, p))
            .collect();
        for (s, p) in overlapping {
            self.placeholders.remove(&s);
            if s < lo {
                self.placeholders.insert(s, Placeholder { end: lo, alloc_base: p.alloc_base });
            }
            if p.end > hi {
                self.placeholders.insert(hi, Placeholder { end: p.end, alloc_base: p.alloc_base });
            }
        }
    }

    /// Ensures `[dst, dst + len)` is an exact unreplaced placeholder, walking the live Win32 VAD
    /// via `VirtualQuery` across `[dst, dst + len)` so externally reserved or split adjacent
    /// placeholders sharing one `AllocationBase` are split (`MEM_PRESERVE_PLACEHOLDER`) and/or
    /// coalesced (`MEM_COALESCE_PLACEHOLDERS`) into `[dst, dst + len)` (`#546`).
    ///
    /// Removes `[dst, dst + len)` from `placeholders` so `MapViewOfFile3` / `VirtualAlloc2` can
    /// replace it, and returns the `alloc_base` of the placeholder on success.
    unsafe fn take_placeholder(&mut self, dst: usize, len: usize) -> Result<usize> {
        check_64k_aligned(dst, len as u64, 0)?;
        let end = dst.checked_add(len).ok_or(Error::Invalid("address overflow"))?;

        // INVARIANT (#546): Walk the live Win32 VAD across `[dst, end)` rather than relying on a
        // single `VirtualQuery` or a potentially stale `self.placeholders` cache. External callers
        // (`xmem`) reserve title spaces directly and can leave adjacent split placeholders (e.g.
        // after unmapping a non-pool view). Windows assigns each split placeholder its own
        // `mbi.AllocationBase == BaseAddress`, so we preserve our tracked reservation `alloc_base`
        // when known and let `MEM_COALESCE_PLACEHOLDERS` merge contiguous placeholders cleanly.
        let tracked_base = self
            .placeholders
            .range(..=dst)
            .next_back()
            .filter(|(_, p)| p.end > dst)
            .map(|(_, p)| p.alloc_base);
        let mut spans = Vec::new();
        let mut cur = dst;
        while cur < end {
            let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            if VirtualQuery(cur as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
                return Err(os_err());
            }
            let base_addr = mbi.BaseAddress as usize;
            let reg_e = base_addr.saturating_add(mbi.RegionSize);
            // INVARIANT (#546): `VirtualQuery(cur)` returns `BaseAddress == align_down(cur, 4K)`
            // and `RegionSize == reg_e - BaseAddress`, NOT the start of the enclosing placeholder.
            // `AllocationBase` is the true start of each Win32 placeholder VAD (Windows assigns
            // every split placeholder `AllocationBase == placeholder_start`), so using `AllocationBase`
            // ensures `plan_placeholder_take` detects `first.start < dst` and emits the leading split
            // before `MEM_COALESCE_PLACEHOLDERS`.
            let reg_s = mbi.AllocationBase as usize;
            if mbi.State != MEM_RESERVE || mbi.Type != MEM_PRIVATE || reg_s > cur || reg_e <= cur {
                return Err(Error::Invalid("target range is not a placeholder"));
            }
            spans.push(PlaceholderSpan {
                start: reg_s,
                end: reg_e,
                alloc_base: reg_s,
            });
            cur = reg_e;
        }

        let plan = plan_placeholder_take(dst, end, &spans)
            .ok_or(Error::Invalid("target range is not a placeholder"))?;
        let alloc_base = tracked_base.unwrap_or(plan.alloc_base);

        for &(s_addr, s_len) in &plan.splits[..plan.split_count] {
            if VirtualFree(s_addr as *mut c_void, s_len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) == 0 {
                return Err(os_err());
            }
        }
        if plan.coalesce
            && VirtualFree(dst as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) == 0
        {
            return Err(os_err());
        }

        self.clear_placeholders_in(plan.cover_start, plan.cover_end);
        if let Some((ps, pe)) = plan.prefix {
            self.placeholders.insert(ps, Placeholder { end: pe, alloc_base });
        }
        if let Some((ss, se)) = plan.suffix {
            self.placeholders.insert(ss, Placeholder { end: se, alloc_base });
        }
        Ok(alloc_base)
    }

    unsafe fn insert_placeholder_and_coalesce(&mut self, start: usize, end: usize, alloc_base: usize) {
        self.clear_placeholders_in(start, end);
        self.placeholders.insert(start, Placeholder { end, alloc_base });

        // Find contiguous placeholders sharing `alloc_base` around `[start, end)`.
        let mut lo = start;
        while let Some((&ps, &p)) = self.placeholders.range(..lo).next_back() {
            if p.end == lo && p.alloc_base == alloc_base {
                lo = ps;
            } else {
                break;
            }
        }
        let mut hi = end;
        while let Some(&p) = self.placeholders.get(&hi) {
            if p.alloc_base == alloc_base {
                hi = p.end;
            } else {
                break;
            }
        }
        if (lo < start || hi > end)
            && VirtualFree(lo as *mut c_void, hi - lo, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0
        {
            let keys: Vec<usize> = self.placeholders.range(lo..hi).map(|(&k, _)| k).collect();
            for k in keys {
                self.placeholders.remove(&k);
            }
            self.placeholders.insert(lo, Placeholder { end: hi, alloc_base });
        }
    }

    /// Replaces the placeholder at `[dst, dst + len)` with a section view at `off`, applying any
    /// narrower protection (`Prot::None` / `Prot::Read`) via `VirtualProtect` after mapping
    /// `PAGE_READWRITE` (see `map_view_prot_plan` / `INVARIANT (#493)`).
    ///
    /// On failure, restores and coalesces the placeholder at `[dst, dst + len)` before returning.
    unsafe fn map_view_internal(
        &mut self,
        section: &Arc<SectionHandle>,
        off: u64,
        len: usize,
        dst: usize,
        prot: Prot,
    ) -> Result<()> {
        let alloc_base = self.take_placeholder(dst, len)?;
        let (map_prot, post_prot) = map_view_prot_plan(prot);
        let res = MapViewOfFile3(
            section.0,
            GetCurrentProcess(),
            dst as *const c_void,
            off,
            len,
            MEM_REPLACE_PLACEHOLDER,
            map_prot,
            null_mut(),
            0,
        );
        if res.Value.is_null() {
            let err = os_err();
            self.insert_placeholder_and_coalesce(dst, dst + len, alloc_base);
            return Err(err);
        }
        if let Some(target_prot) = post_prot {
            let mut old: PAGE_PROTECTION_FLAGS = 0;
            if VirtualProtect(dst as *const c_void, len, target_prot, &mut old) == 0 {
                let err = os_err();
                let _ = UnmapViewOfFile2(GetCurrentProcess(), res, MEM_PRESERVE_PLACEHOLDER);
                self.insert_placeholder_and_coalesce(dst, dst + len, alloc_base);
                return Err(err);
            }
        }
        self.views.insert(
            dst,
            MappedView {
                end: dst + len,
                alloc_base,
                section: Arc::clone(section),
                off,
                prot,
            },
        );
        Ok(())
    }

    unsafe fn unmap_overlapping(&mut self, at: usize, len: usize) -> Result<()> {
        check_64k_aligned(at, len as u64, 0)?;
        let end = at.checked_add(len).ok_or(Error::Invalid("address overflow"))?;
        let hits: Vec<usize> = self
            .views
            .range(..end)
            .rev()
            .take_while(|(_, v)| v.end > at)
            .map(|(&s, _)| s)
            .collect();

        for vs in hits {
            let mv = self.views.remove(&vs).unwrap();
            let addr = MEMORY_MAPPED_VIEW_ADDRESS { Value: vs as *mut c_void };
            if UnmapViewOfFile2(GetCurrentProcess(), addr, MEM_PRESERVE_PLACEHOLDER) == 0 {
                let err = os_err();
                self.views.insert(vs, mv);
                return Err(err);
            }
            self.insert_placeholder_and_coalesce(vs, mv.end, mv.alloc_base);
            if vs < at {
                self.map_view_internal(&mv.section, mv.off, at - vs, vs, mv.prot)?;
            }
            if end < mv.end {
                let suf_off = mv.off + (end - vs) as u64;
                self.map_view_internal(&mv.section, suf_off, mv.end - end, end, mv.prot)?;
            }
        }
        let p_hits: Vec<usize> = self
            .privates
            .range(..end)
            .rev()
            .take_while(|(_, p)| p.end > at)
            .map(|(&s, _)| s)
            .collect();
        for ps in p_hits {
            let pv = *self.privates.get(&ps).unwrap();
            if pv.vk_owned {
                // Defer VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) until
                // `release_handle` runs after `vkDestroyBuffer` + `vkFreeMemory`, preventing
                // `amdgpu` HMM userptr invalidation from racing with `vkFreeMemory`.
                continue;
            }
            self.privates.remove(&ps);
            if at <= ps && pv.end <= end {
                if VirtualFree(ps as *mut c_void, pv.end - ps, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) == 0 {
                    let err = os_err();
                    self.privates.insert(ps, pv);
                    return Err(err);
                }
                self.insert_placeholder_and_coalesce(ps, pv.end, pv.alloc_base);
            } else {
                let ds = ps.max(at);
                let de = pv.end.min(end);
                if de > ds {
                    VirtualFree(ds as *mut c_void, de - ds, MEM_DECOMMIT);
                }
                self.privates.insert(ps, pv);
            }
        }
        Ok(())
    }
}

pub(crate) unsafe fn map_view(handle: &OsHandle, off: u64, len: u64, at: usize, prot: Prot) -> Result<()> {
    let _t = crate::span!("sys MapViewOfFile3");
    let OsHandle::Section { section, .. } = handle else {
        return Err(Error::Invalid("cannot map view of non-section handle"));
    };
    check_64k_aligned(at, len, off)?;
    let len_usize = usize::try_from(len).map_err(|_| Error::Invalid("length overflow"))?;
    let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
    tr.unmap_overlapping(at, len_usize)?;
    tr.map_view_internal(section, off, len_usize, at, prot)
}

pub(crate) unsafe fn map_none(at: usize, len: u64) {
    let _t = crate::span!("sys UnmapViewOfFile2");
    if len == 0 {
        return;
    }
    let Ok(len_usize) = usize::try_from(len) else { return };
    let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
    let has_view = tr
        .views
        .range(..at.saturating_add(len_usize))
        .next_back()
        .is_some_and(|(_, v)| v.end > at);
    let has_private = tr
        .privates
        .range(..at.saturating_add(len_usize))
        .next_back()
        .is_some_and(|(_, p)| p.end > at);
    if has_view || has_private {
        let _ = tr.unmap_overlapping(at, len_usize);
    }
}

pub(crate) unsafe fn map_none_coalesced(ranges: &[(usize, u64)]) -> usize {
    for &(at, len) in ranges {
        if len > 0 {
            unsafe { map_none(at, len) };
        }
    }
    ranges.len()
}

pub(crate) unsafe fn protect_range(at: usize, len: usize, prot: Prot) -> Result<()> {
    let _t = crate::span!("sys VirtualProtect");
    let mut old: PAGE_PROTECTION_FLAGS = 0;
    if VirtualProtect(at as *const c_void, len, prot_flags(prot), &mut old) == 0 {
        return Err(os_err());
    }
    Ok(())
}

pub(crate) unsafe fn read_backing(handle: &OsHandle, off: u64, out: &mut [u8]) -> Result<()> {
    let _t = crate::span!("sys read_backing");
    let (ptr, len) = match handle {
        OsHandle::Section { host_ptr, len, .. } => (*host_ptr, *len),
        OsHandle::Private { ptr, len } => (*ptr, *len),
        OsHandle::PlaceholderPrivate { addr, len } => (*addr as *mut u8, *len),
        OsHandle::External { ptr, len } => (*ptr, *len),
        #[cfg(test)]
        OsHandle::Fake(_) => return Err(Error::Invalid("fake handle")),
    };
    if ptr.is_null() || off.checked_add(out.len() as u64).is_none_or(|e| e > len) {
        return Err(Error::Invalid("read_backing out of chunk bounds"));
    }
    std::ptr::copy_nonoverlapping(ptr.add(off as usize), out.as_mut_ptr(), out.len());
    Ok(())
}

pub(crate) unsafe fn hash_sample(handle: &OsHandle, off: u64, len: usize) -> Option<u64> {
    let (ptr, total) = match handle {
        OsHandle::Section { host_ptr, len, .. } => (*host_ptr, *len),
        OsHandle::Private { ptr, len } => (*ptr, *len),
        OsHandle::PlaceholderPrivate { addr, len } => (*addr as *mut u8, *len),
        OsHandle::External { ptr, len } => (*ptr, *len),
        #[cfg(test)]
        OsHandle::Fake(_) => return None,
    };
    if ptr.is_null() || off.checked_add(len as u64).is_none_or(|e| e > total) {
        return None;
    }
    Some(crate::content_hash(ptr.add(off as usize), len))
}

pub(crate) unsafe fn release_handle(handle: OsHandle) {
    match handle {
        OsHandle::Section { host_ptr, .. } => {
            if !host_ptr.is_null() {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: host_ptr as *mut c_void,
                });
            }
        }
        OsHandle::Private { ptr, .. } => {
            if !ptr.is_null() {
                VirtualFree(ptr as *mut c_void, 0, MEM_RELEASE);
            }
        }
        OsHandle::PlaceholderPrivate { addr, len } => {
            let len_usize = usize::try_from(len).unwrap_or(0);
            if len_usize > 0 {
                let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pv) = tr.privates.remove(&addr) {
                    if VirtualFree(addr as *mut c_void, len_usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0 {
                        tr.insert_placeholder_and_coalesce(addr, addr + len_usize, pv.alloc_base);
                    } else {
                        tr.privates.insert(addr, pv);
                    }
                }
            }
        }
        OsHandle::External { .. } => {}
        #[cfg(test)]
        OsHandle::Fake(_) => {}
    }
}

/// Reserve address space (`MEM_RESERVE | MEM_RESERVE_PLACEHOLDER`). With `at`, exactly there or fail.
pub fn reserve(at: Option<usize>, len: u64) -> Result<usize> {
    if len == 0 || !len.is_multiple_of(WIN_GRAN) {
        return Err(Error::Invalid("Windows reserve length must be 64 KiB aligned and > 0"));
    }
    if let Some(a) = at {
        if !(a as u64).is_multiple_of(WIN_GRAN) {
            return Err(Error::Invalid("Windows reserve address must be 64 KiB aligned"));
        }
    }
    let len_usize = usize::try_from(len).map_err(|_| Error::Invalid("length overflow"))?;
    let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(a) = at {
        if tr.overlaps_any(a, a.saturating_add(len_usize)) {
            return Err(Error::Overlap);
        }
    }
    let base_arg = at.map_or(null(), |a| a as *const c_void);
    let p = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base_arg,
            len_usize,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            null_mut(),
            0,
        )
    };
    if p.is_null() {
        let err = unsafe { GetLastError() };
        if at.is_some() && err == ERROR_INVALID_ADDRESS {
            return Err(Error::Overlap);
        }
        return Err(os_err());
    }
    let addr = p as usize;
    if let Some(a) = at {
        if addr != a {
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
            return Err(Error::Overlap);
        }
    }
    tr.placeholders.insert(
        addr,
        Placeholder {
            end: addr + len_usize,
            alloc_base: addr,
        },
    );
    Ok(addr)
}

pub(crate) fn now_ns() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    let epoch = EPOCH.get_or_init(std::time::Instant::now);
    epoch.elapsed().as_nanos() as u64
}

pub(crate) fn abort_process() {
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(GetCurrentProcess(), 0xc000_0409);
    }
    std::process::abort();
}

/// Returns `true` when `[addr, addr + len)` is an already-committed private Win32 allocation
/// (e.g. from `XMemVirtualAlloc`) rather than a `umem` placeholder or section view.
pub(crate) fn is_committed_private(addr: usize, len: u64) -> bool {
    let Ok(len_usize) = usize::try_from(len) else { return false };
    let Some(end) = addr.checked_add(len_usize) else { return false };
    if len == 0 {
        return false;
    }
    let tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
    if tr.overlaps_any(addr, end) {
        return false;
    }
    drop(tr);

    let mut cur = addr;
    while cur < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQuery(
                cur as *const c_void,
                &mut mbi,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || mbi.State != MEM_COMMIT || mbi.Type != MEM_PRIVATE {
            return false;
        }
        let reg_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if reg_end <= cur {
            return false;
        }
        cur = reg_end;
    }
    true
}

pub(crate) fn check_cpu_view_range(addr: usize, len: u64, off: u64) -> Result<()> {
    check_64k_aligned(addr, len, off)
}

pub(crate) fn needs_64k_suballoc() -> bool {
    true
}

unsafe fn import_host_pointer_chunk(
    mem: &Memory,
    kind: Kind,
    size: u64,
    host_ptr: *mut c_void,
    handle: OsHandle,
) -> Result<RawChunk> {
    use vk::BufferUsageFlags as U;
    let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
    // INVARIANT (#264): Chunk backing buffers are `CONCURRENT` across graphics + compute families
    // so direct chunk buffer accesses from async compute lists need no QFOT.
    let (fams, fam_len) = mem.buffer_sharing_families();
    let mut bci = vk::BufferCreateInfo::default()
        .size(size)
        .usage(
            U::TRANSFER_SRC
                | U::TRANSFER_DST
                | U::SHADER_DEVICE_ADDRESS
                | U::STORAGE_BUFFER
                | U::UNIFORM_BUFFER
                | U::VERTEX_BUFFER
                | U::INDEX_BUFFER
                | U::INDIRECT_BUFFER
                | U::STORAGE_TEXEL_BUFFER
                | U::UNIFORM_TEXEL_BUFFER,
        )
        .push_next(&mut ext_buf);
    if fam_len > 1 {
        bci = bci
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(&fams[..fam_len]);
    }
    let buffer = mem
        .device
        .create_buffer(&bci, None)
        .map_err(Error::from)?;

    let req = mem.device.get_buffer_memory_requirements(buffer);
    let mut hp_props = vk::MemoryHostPointerPropertiesEXT::default();
    if let Err(e) = (mem.ext.dev.fp().get_memory_host_pointer_properties_ext)(
        mem.ext.dev.device(),
        vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
        host_ptr,
        &mut hp_props,
    )
    .result()
    {
        mem.device.destroy_buffer(buffer, None);
        release_handle(handle);
        return Err(e.into());
    }

    let allowed = hp_props.memory_type_bits & req.memory_type_bits;
    let pick = |cand: Option<u32>| cand.filter(|&i| allowed & (1 << i) != 0);
    let ty = pick(mem.types[kind.index()])
        .or_else(|| match kind {
            Kind::Vram | Kind::GttWriteCombined => {
                pick(mem.types[Kind::GttWriteCombined.index()])
                    .or_else(|| pick(mem.types[Kind::GttCached.index()]))
            }
            Kind::GttCached => pick(mem.types[Kind::GttCached.index()])
                .or_else(|| pick(mem.types[Kind::GttWriteCombined.index()])),
        })
        .or_else(|| (allowed != 0).then(|| allowed.trailing_zeros()));

    let Some(ty) = ty else {
        mem.device.destroy_buffer(buffer, None);
        release_handle(handle);
        return Err(Error::NoMemoryType(kind));
    };

    let alloc_size = req.size.max(size);
    let mut flags = vk::MemoryAllocateFlagsInfo::default()
        .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut imp = vk::ImportMemoryHostPointerInfoEXT::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
        .host_pointer(host_ptr);
    // INVARIANT (#453): Tag VRAM title-memory chunks at priority 0.7 when VK_EXT_memory_priority is active.
    let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(0.7);
    let mut ai = vk::MemoryAllocateInfo::default()
        .allocation_size(alloc_size)
        .memory_type_index(ty)
        .push_next(&mut imp)
        .push_next(&mut flags);
    if mem.has_memory_priority() && kind == Kind::Vram {
        ai = ai.push_next(&mut prio);
    }
    let memory = match mem.device.allocate_memory(&ai, None) {
        Ok(m) => m,
        Err(e) => {
            mem.device.destroy_buffer(buffer, None);
            release_handle(handle);
            return Err(
                if e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                    || e == vk::Result::ERROR_OUT_OF_HOST_MEMORY
                {
                    Error::OutOfMemory(kind)
                } else {
                    e.into()
                },
            );
        }
    };

    if let Err(e) = mem.device.bind_buffer_memory(buffer, memory, 0) {
        mem.device.destroy_buffer(buffer, None);
        mem.device.free_memory(memory, None);
        release_handle(handle);
        return Err(e.into());
    }
    let da = mem
        .device
        .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
    Ok(RawChunk {
        memory,
        buffer,
        handle,
        device_address: da,
        mem_type: ty,
    })
}

pub(crate) unsafe fn make_chunk(mem: &Memory, kind: Kind, size: u64) -> Result<RawChunk> {
    let _t = crate::span!("vk new_chunk");
    let _tag = memreport::tag(["umem chunk vram", "umem chunk gtt", "umem chunk gttwc"][kind.index()]);
    let size_usize = usize::try_from(size).map_err(|_| Error::Invalid("chunk size overflow"))?;
    if !mem.ext.mapped_host_ok {
        let ptr = windows_sys::Win32::System::Memory::VirtualAlloc(
            null(),
            size_usize,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        );
        if ptr.is_null() {
            return Err(os_err());
        }
        let handle = OsHandle::Private {
            ptr: ptr as *mut u8,
            len: size,
        };
        return import_host_pointer_chunk(mem, kind, size, ptr, handle);
    }
    let section = create_section(size)?;
    let view = MapViewOfFile3(
        section.0,
        GetCurrentProcess(),
        null(),
        0,
        size_usize,
        0,
        PAGE_READWRITE,
        null_mut(),
        0,
    );
    if view.Value.is_null() {
        return Err(os_err());
    }
    let host_ptr = view.Value as *mut u8;
    let handle = OsHandle::Section {
        section,
        host_ptr,
        len: size,
    };
    import_host_pointer_chunk(mem, kind, size, host_ptr as *mut c_void, handle)
}

pub(crate) unsafe fn make_private_placeholder_chunk(
    mem: &Memory,
    kind: Kind,
    addr: usize,
    len: u64,
    prot: Prot,
) -> Result<RawChunk> {
    let _t = crate::span!("vk new_priv_chunk");
    let _tag = memreport::tag(["umem chunk vram", "umem chunk gtt", "umem chunk gttwc"][kind.index()]);
    check_64k_aligned(addr, len, 0)?;
    let len_usize = usize::try_from(len).map_err(|_| Error::Invalid("chunk size overflow"))?;
    let alloc_base = {
        let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
        tr.take_placeholder(addr, len_usize)?
    };
    let p = VirtualAlloc2(
        GetCurrentProcess(),
        addr as *const c_void,
        len_usize,
        MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
        PAGE_READWRITE,
        null_mut(),
        0,
    );
    if p.is_null() || p as usize != addr {
        let err = if p.is_null() {
            os_err()
        } else {
            VirtualFree(p, 0, MEM_RELEASE);
            Error::Overlap
        };
        let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
        tr.insert_placeholder_and_coalesce(addr, addr + len_usize, alloc_base);
        return Err(err);
    }

    let handle = OsHandle::PlaceholderPrivate { addr, len };
    let raw = match import_host_pointer_chunk(mem, kind, len, addr as *mut c_void, handle) {
        Ok(raw) => raw,
        Err(e) => {
            VirtualFree(addr as *mut c_void, len_usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
            tr.insert_placeholder_and_coalesce(addr, addr + len_usize, alloc_base);
            return Err(e);
        }
    };

    if prot != Prot::ReadWrite {
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        if VirtualProtect(addr as *const c_void, len_usize, prot_flags(prot), &mut old) == 0 {
            let err = os_err();
            mem.device.destroy_buffer(raw.buffer, None);
            mem.device.free_memory(raw.memory, None);
            VirtualFree(addr as *mut c_void, len_usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
            tr.insert_placeholder_and_coalesce(addr, addr + len_usize, alloc_base);
            return Err(err);
        }
    }

    let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
    tr.privates.insert(
        addr,
        PrivateAlloc {
            end: addr + len_usize,
            alloc_base,
            vk_owned: true,
        },
    );
    Ok(raw)
}

pub(crate) unsafe fn make_external_chunk(
    mem: &Memory,
    kind: Kind,
    addr: usize,
    len: u64,
) -> Result<RawChunk> {
    let _t = crate::span!("vk new_ext_chunk");
    let _tag = memreport::tag(["umem chunk vram", "umem chunk gtt", "umem chunk gttwc"][kind.index()]);
    let handle = OsHandle::External {
        ptr: addr as *mut u8,
        len,
    };
    import_host_pointer_chunk(mem, kind, len, addr as *mut c_void, handle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, Memory, MIB};
    use windows_sys::Win32::System::Memory::{MEM_FREE, VirtualAlloc};

    #[test]
    fn test_virtualalloc2_placeholder_split_map_unmap_coalesce() {
        let base = reserve(None, 4 * WIN_GRAN).expect("reserve 256 KiB placeholder");
        let section = unsafe { create_section(4 * WIN_GRAN) }.expect("CreateFileMapping2");
        let mid = base + WIN_GRAN as usize;

        unsafe {
            let mut tr = tracker().lock().unwrap();
            tr.map_view_internal(&section, WIN_GRAN, WIN_GRAN as usize, mid, Prot::ReadWrite)
                .expect("split + MapViewOfFile3 middle");
            assert!(tr.views.contains_key(&mid));
            assert!(tr.placeholders.contains_key(&base));
            assert!(tr.placeholders.contains_key(&(mid + WIN_GRAN as usize)));

            std::ptr::write_volatile(mid as *mut u32, 0xCAFE_BABE);
            assert_eq!(std::ptr::read_volatile(mid as *const u32), 0xCAFE_BABE);

            // Alias the same section offset at `base` (prefix placeholder).
            tr.map_view_internal(&section, WIN_GRAN, WIN_GRAN as usize, base, Prot::ReadWrite)
                .expect("MapViewOfFile3 prefix alias");
            assert_eq!(std::ptr::read_volatile(base as *const u32), 0xCAFE_BABE);

            // Unmap both and verify placeholders coalesce back into one 4 * WIN_GRAN placeholder.
            tr.unmap_overlapping(base, (4 * WIN_GRAN) as usize)
                .expect("unmap + coalesce placeholders");
            assert!(tr.views.range(base..base + (4 * WIN_GRAN) as usize).next().is_none());
            let ph = tr.placeholders.get(&base).expect("coalesced placeholder at base");
            assert_eq!(ph.end, base + (4 * WIN_GRAN) as usize);

            let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(
                VirtualQuery(base as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()),
                0
            );
            assert_eq!(mbi.State, MEM_RESERVE);
            assert!(mbi.RegionSize >= (4 * WIN_GRAN) as usize);

            tr.placeholders.remove(&base);
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn test_virtualalloc2_unaligned_placeholder_split_error() {
        let base = reserve(None, 2 * WIN_GRAN).expect("reserve 128 KiB placeholder");
        let section = unsafe { create_section(2 * WIN_GRAN) }.expect("create_section");

        unsafe {
            let mut tr = tracker().lock().unwrap();
            let err_off_addr = tr.map_view_internal(&section, 0, WIN_GRAN as usize, base + 4096, Prot::ReadWrite);
            assert!(matches!(err_off_addr, Err(Error::Invalid(_))), "unaligned address must error");

            let err_len = tr.map_view_internal(&section, 0, 4096, base, Prot::ReadWrite);
            assert!(matches!(err_len, Err(Error::Invalid(_))), "unaligned length must error");

            let err_split = tr.take_placeholder(base + 4096, WIN_GRAN as usize);
            assert!(matches!(err_split, Err(Error::Invalid(_))), "unaligned placeholder split must error");

            tr.placeholders.remove(&base);
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }

        let err_res_addr = reserve(Some(base + 4096), WIN_GRAN);
        assert!(matches!(err_res_addr, Err(Error::Invalid(_))), "unaligned reserve addr must error");
        let err_res_len = reserve(None, 4096);
        assert!(matches!(err_res_len, Err(Error::Invalid(_))), "unaligned reserve len must error");
    }

    #[test]
    fn test_create_file_mapping2_and_map_view_of_file3_aliasing() {
        let size = 3 * WIN_GRAN;
        let section = unsafe { create_section(size) }.expect("create_section");
        let host = unsafe {
            MapViewOfFile3(
                section.0,
                GetCurrentProcess(),
                null(),
                0,
                size as usize,
                0,
                PAGE_READWRITE,
                null_mut(),
                0,
            )
        };
        assert!(!host.Value.is_null(), "canonical MapViewOfFile3 failed");
        let host_ptr = host.Value as *mut u32;

        let p1 = reserve(None, size).expect("reserve p1");
        let p2 = reserve(None, WIN_GRAN).expect("reserve p2");
        let handle = OsHandle::Section {
            section: Arc::clone(&section),
            host_ptr: host_ptr.cast(),
            len: size,
        };

        unsafe {
            map_view(&handle, 0, size, p1, Prot::ReadWrite).expect("map 192 KiB view");
            map_view(&handle, WIN_GRAN, WIN_GRAN, p2, Prot::ReadWrite).expect("map 64 KiB alias");

            std::ptr::write_volatile(host_ptr.add((WIN_GRAN as usize) / 4), 0x1357_2468);
            assert_eq!(std::ptr::read_volatile(p2 as *const u32), 0x1357_2468);
            assert_eq!(
                std::ptr::read_volatile((p1 + WIN_GRAN as usize) as *const u32),
                0x1357_2468
            );

            std::ptr::write_volatile(p2 as *mut u32, 0xABCD_EF01);
            assert_eq!(
                std::ptr::read_volatile(host_ptr.add((WIN_GRAN as usize) / 4)),
                0xABCD_EF01
            );

            // Unview the middle 64 KiB of the 192 KiB view; prefix and suffix remain mapped!
            std::ptr::write_volatile(p1 as *mut u32, 0x1111_2222);
            std::ptr::write_volatile((p1 + 2 * WIN_GRAN as usize) as *mut u32, 0x3333_4444);
            map_none(p1 + WIN_GRAN as usize, WIN_GRAN);
            assert_eq!(std::ptr::read_volatile(p1 as *const u32), 0x1111_2222);
            assert_eq!(
                std::ptr::read_volatile((p1 + 2 * WIN_GRAN as usize) as *const u32),
                0x3333_4444
            );
            let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(
                (p1 + WIN_GRAN as usize) as *const c_void,
                &mut mbi,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            );
            assert_eq!(mbi.State, MEM_RESERVE);

            map_none(p1, size);
            map_none(p2, WIN_GRAN);
            let mut tr = tracker().lock().unwrap();
            tr.placeholders.remove(&p1);
            tr.placeholders.remove(&p2);
            assert_ne!(VirtualFree(p1 as *mut c_void, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(p2 as *mut c_void, 0, MEM_RELEASE), 0);
            UnmapViewOfFile(host);
            let mut mbi2: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(p1 as *const c_void, &mut mbi2, size_of::<MEMORY_BASIC_INFORMATION>());
            assert_eq!(mbi2.State, MEM_FREE);
        }
    }

    #[test]
    fn test_commit_prot_imported_private_allocation() {
        let mem = Memory::new(Config {
            chunk_size: 16 * MIB,
            vram_headroom: 256 * MIB,
            ..Default::default()
        })
        .expect("Memory::new");
        let len = WIN_GRAN;
        let ptr = unsafe {
            VirtualAlloc(null(), len as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert_ne!(ptr, 0);
        assert!(is_committed_private(ptr, len));
        mem.host_range(ptr, len);

        let blk = mem
            .commit_prot(Kind::GttCached, ptr, len, Prot::ReadWrite)
            .expect("commit_prot on committed private allocation");
        assert!(mem.gpu_address_of(ptr).is_some());
        unsafe { std::ptr::write_volatile(ptr as *mut u32, 0xFEED_FACE) };
        let mut buf = [0u8; 4];
        mem.read_backing(ptr, &mut buf).expect("read_backing external");
        assert_eq!(u32::from_le_bytes(buf), 0xFEED_FACE);

        // Aliasing a non-section allocation is cleanly rejected.
        let alias = reserve(None, len).unwrap();
        assert!(matches!(mem.view(&blk, 0, len, alias), Err(Error::Invalid(_))));
        unsafe {
            tracker().lock().unwrap().placeholders.remove(&alias);
            VirtualFree(alias as *mut c_void, 0, MEM_RELEASE);
        }

        mem.decommit(&blk).expect("decommit external");
        assert!(mem.gpu_address_of(ptr).is_none());
        // Caller's private Win32 allocation stays valid until the caller calls VirtualFree.
        unsafe {
            assert_eq!(std::ptr::read_volatile(ptr as *const u32), 0xFEED_FACE);
            assert_ne!(VirtualFree(ptr as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }


    #[test]
    fn placeholder_separate_reservations_do_not_coalesce_across_alloc_base() {
        let (a, b) = (0x1800_0000_0000usize..0x2000_0000_0000usize)
            .step_by(0x100_0000)
            .find_map(|cand| {
                let a = reserve(Some(cand), WIN_GRAN).ok()?;
                match reserve(Some(cand + WIN_GRAN as usize), WIN_GRAN) {
                    Ok(b) => Some((a, b)),
                    Err(_) => {
                        unsafe {
                            tracker().lock().unwrap().placeholders.remove(&a);
                            VirtualFree(a as *mut c_void, 0, MEM_RELEASE);
                        }
                        None
                    }
                }
            })
            .expect("reserve two adjacent independent 64 KiB placeholders");
        let sec = unsafe { create_section(WIN_GRAN) }.expect("create_section");
        let h = OsHandle::Section { section: sec, host_ptr: null_mut(), len: WIN_GRAN };
        unsafe {
            map_view(&h, 0, WIN_GRAN, a, Prot::ReadWrite).expect("map first");
            map_view(&h, 0, WIN_GRAN, b, Prot::ReadWrite).expect("map second");
            map_none(a, WIN_GRAN);
            map_none(b, WIN_GRAN);
            let mut tr = tracker().lock().unwrap();
            assert_eq!(tr.placeholders.get(&a).map(|p| (p.end, p.alloc_base)), Some((b, a)));
            assert_eq!(tr.placeholders.get(&b).map(|p| (p.end, p.alloc_base)), Some((b + WIN_GRAN as usize, b)));
            tr.placeholders.remove(&a);
            tr.placeholders.remove(&b);
            assert_ne!(VirtualFree(a as *mut c_void, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn placeholder_private_replace_release_and_coalesce() {
        let base = reserve(None, 3 * WIN_GRAN).expect("reserve 192 KiB placeholder");
        let mid = base + WIN_GRAN as usize;
        unsafe {
            {
                let mut tr = tracker().lock().unwrap();
                let alloc_base = tr.take_placeholder(mid, WIN_GRAN as usize).expect("take middle");
                let p = VirtualAlloc2(
                    GetCurrentProcess(),
                    mid as *const c_void,
                    WIN_GRAN as usize,
                    MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    null_mut(),
                    0,
                );
                assert_eq!(p as usize, mid);
                tr.privates.insert(
                    mid,
                    PrivateAlloc { end: mid + WIN_GRAN as usize, alloc_base, vk_owned: false },
                );
            }
            std::ptr::write_volatile(mid as *mut u32, 0x55AA_1234);
            assert_eq!(std::ptr::read_volatile(mid as *const u32), 0x55AA_1234);

            map_none(mid, WIN_GRAN);
            let mut tr = tracker().lock().unwrap();
            assert!(!tr.privates.contains_key(&mid));
            let ph = tr.placeholders.get(&base).expect("coalesced back into base");
            assert_eq!(ph.end, base + (3 * WIN_GRAN) as usize);
            tr.placeholders.remove(&base);
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn placeholder_private_vk_owned_defers_virtualfree_until_release_handle() {
        let base = reserve(None, 3 * WIN_GRAN).expect("reserve 192 KiB placeholder");
        let mid = base + WIN_GRAN as usize;
        unsafe {
            {
                let mut tr = tracker().lock().unwrap();
                let alloc_base = tr.take_placeholder(mid, WIN_GRAN as usize).expect("take middle");
                let p = VirtualAlloc2(
                    GetCurrentProcess(),
                    mid as *const c_void,
                    WIN_GRAN as usize,
                    MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    null_mut(),
                    0,
                );
                assert_eq!(p as usize, mid);
                tr.privates.insert(
                    mid,
                    PrivateAlloc { end: mid + WIN_GRAN as usize, alloc_base, vk_owned: true },
                );
            }
            std::ptr::write_volatile(mid as *mut u32, 0xCAFE_55AA);
            map_none(mid, WIN_GRAN);
            // Must remain committed until `release_handle` runs (after vkFreeMemory).
            assert_eq!(std::ptr::read_volatile(mid as *const u32), 0xCAFE_55AA);
            assert!(tracker().lock().unwrap().privates.contains_key(&mid));

            release_handle(OsHandle::PlaceholderPrivate { addr: mid, len: WIN_GRAN });
            let mut tr = tracker().lock().unwrap();
            assert!(!tr.privates.contains_key(&mid));
            let ph = tr.placeholders.get(&base).expect("coalesced back into base");
            assert_eq!(ph.end, base + (3 * WIN_GRAN) as usize);
            tr.placeholders.remove(&base);
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn map_view_prot_plan_uses_rw_initial_and_downgrades_493() {
        assert_eq!(map_view_prot_plan(Prot::ReadWrite), (PAGE_READWRITE, None));
        assert_eq!(
            map_view_prot_plan(Prot::Read),
            (PAGE_READWRITE, Some(PAGE_READONLY))
        );
        assert_eq!(
            map_view_prot_plan(Prot::None),
            (PAGE_READWRITE, Some(PAGE_NOACCESS))
        );
    }

    #[test]
    fn map_view_noaccess_and_readonly_can_upgrade_to_rw_493() {
        let base = reserve(None, 2 * WIN_GRAN).expect("reserve 128 KiB placeholder");
        let second = base + WIN_GRAN as usize;
        let section = unsafe { create_section(2 * WIN_GRAN) }.expect("create_section");
        let handle = OsHandle::Section {
            section: Arc::clone(&section),
            host_ptr: null_mut(),
            len: 2 * WIN_GRAN,
        };

        unsafe {
            map_view(&handle, 0, WIN_GRAN, base, Prot::None).expect("map Prot::None view");
            let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(
                VirtualQuery(base as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()),
                0
            );
            assert_eq!(mbi.Protect & 0xff, PAGE_NOACCESS);

            protect_range(base, WIN_GRAN as usize, Prot::ReadWrite)
                .expect("upgrade Prot::None view to ReadWrite");
            std::ptr::write_volatile(base as *mut u32, 0x1234_5678);
            assert_eq!(std::ptr::read_volatile(base as *const u32), 0x1234_5678);

            protect_range(base, 4096, Prot::None).expect("downgrade first page to Prot::None");
            assert_ne!(
                VirtualQuery(base as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()),
                0
            );
            assert_eq!(mbi.Protect & 0xff, PAGE_NOACCESS);
            assert_ne!(
                VirtualQuery(
                    (base + 4096) as *const c_void,
                    &mut mbi,
                    size_of::<MEMORY_BASIC_INFORMATION>(),
                ),
                0
            );
            assert_eq!(mbi.Protect & 0xff, PAGE_READWRITE);

            map_view(&handle, WIN_GRAN, WIN_GRAN, second, Prot::Read).expect("map Prot::Read view");
            assert_ne!(
                VirtualQuery(second as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()),
                0
            );
            assert_eq!(mbi.Protect & 0xff, PAGE_READONLY);
            protect_range(second, WIN_GRAN as usize, Prot::ReadWrite)
                .expect("upgrade Prot::Read view to ReadWrite");
            std::ptr::write_volatile(second as *mut u32, 0x8765_4321);
            assert_eq!(std::ptr::read_volatile(second as *const u32), 0x8765_4321);

            map_none(base, 2 * WIN_GRAN);
            let mut tr = tracker().lock().unwrap();
            tr.placeholders.remove(&base);
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn external_shattered_placeholders_coalesce_for_multi_page_map_view_546() {
        let total = 4 * WIN_GRAN;
        let section = unsafe { create_section(total) }.expect("create_section");
        let handle = OsHandle::Section {
            section: Arc::clone(&section),
            host_ptr: null_mut(),
            len: total,
        };

        unsafe {
            // Reserve externally via VirtualAlloc2 (like `xmem`) without registering in `VmTracker`,
            // then shatter into four 64 KiB placeholders to reproduce the #546 crash topology.
            let raw = VirtualAlloc2(
                GetCurrentProcess(),
                null(),
                total as usize,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                null_mut(),
                0,
            );
            assert!(!raw.is_null(), "external VirtualAlloc2 placeholder reserve failed");
            let base = raw as usize;
            for i in 0..3usize {
                let page = base + i * WIN_GRAN as usize;
                assert_ne!(
                    VirtualFree(
                        page as *mut c_void,
                        WIN_GRAN as usize,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                    ),
                    0,
                    "external placeholder split {i} failed"
                );
            }

            // Map a single 256 KiB view across all four shattered 64 KiB placeholders.
            map_view(&handle, 0, total, base, Prot::ReadWrite)
                .expect("map_view must coalesce shattered external placeholders (#546)");
            std::ptr::write_volatile(base as *mut u32, 0xDEAD_BEEF);
            std::ptr::write_volatile((base + 3 * WIN_GRAN as usize) as *mut u32, 0xCAFE_0546);
            assert_eq!(std::ptr::read_volatile(base as *const u32), 0xDEAD_BEEF);
            assert_eq!(
                std::ptr::read_volatile((base + 3 * WIN_GRAN as usize) as *const u32),
                0xCAFE_0546
            );

            map_none(base, total);

            // Split into two 128 KiB placeholders and map a 128 KiB view straddling the boundary
            // (`[base + 64 KiB, base + 192 KiB)`), exercising prefix+suffix edge splits + coalesce.
            assert_ne!(
                VirtualFree(
                    base as *mut c_void,
                    (2 * WIN_GRAN) as usize,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                ),
                0
            );
            let mid = base + WIN_GRAN as usize;
            map_view(&handle, WIN_GRAN, 2 * WIN_GRAN, mid, Prot::ReadWrite)
                .expect("map_view must split edges and coalesce across boundary (#546)");
            assert_eq!(std::ptr::read_volatile((mid + 2 * WIN_GRAN as usize - 4) as *const u32), 0);

            map_none(mid, 2 * WIN_GRAN);
            let mut tr = tracker().lock().unwrap();
            tr.clear_placeholders_in(base, base + total as usize);
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }
}
