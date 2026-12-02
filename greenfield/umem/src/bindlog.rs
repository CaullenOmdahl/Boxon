//! Sparse bind log (`UMEM_BINDLOG=<file>`): one line per queued bind or unbind of a title range
//! (`ns bind|unbind start len`, CLOCK_MONOTONIC, hex range) and one per completed flush
//! (`ns flushed <buffers> n=<flush> after=<reader value> binds=<queued>-><sent>`; since the binds are ordered on
//! the GPU (`binds`), a line marks when the flush was queued, not when it ran), written at each flush so the lines survive a device loss.
//!
//! With the log on, the device also reports every GPU virtual address range it maps or unmaps
//! (VK_EXT_device_address_binding_report, the standard tool for page faults, rule 19):
//! `ns va bind|unbind base len <object type> <handle>` for every object of the device (vkback's
//! images and buffers too), and umem's chunks are named (`ns chunk new|dead id n mem buf da size kind`).
//! A kernel fault address is a 48-bit VA: compare it with `base & 0xffff_ffff_ffff`. The sparse
//! windows sit at title address + `device_bias` (0xffff_e000_0000_0000 on RADV with
//! `BIAS_REQUEST`), so a fault at 0x8xxx_xxxx_xxxx is not a title page (devlost-3, 2026-11-27).
//!
//! Owner: the gpu-perf agent (device losses 2026-11-27: TCP read permission faults at title
//! addresses in the sparse windows, <scratch>/devlost). Reason: match a fault address and its
//! kernel timestamp (`journalctl -k -o short-monotonic`) to the last binds of that page. Remove
//! when the fault is explained.

use ash::vk;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

static LOG: OnceLock<Option<Mutex<(std::fs::File, Vec<u8>)>>> = OnceLock::new();

fn log() -> Option<&'static Mutex<(std::fs::File, Vec<u8>)>> {
    LOG.get_or_init(|| {
        let p = std::env::var_os("UMEM_BINDLOG")?;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(p).ok()?;
        Some(Mutex::new((f, Vec::new())))
    })
    .as_ref()
}

fn now_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// The log is on (`UMEM_BINDLOG`): `Memory::new` then turns on the address binding report.
pub fn on() -> bool { log().is_some() }

/// One line (`ns <text>`); written out once 64 KiB are buffered, besides at each flush.
pub fn line(text: std::fmt::Arguments) {
    if let Some(m) = log() {
        let mut g = crate::lockwait::lock(&m).unwrap_or_else(|p| p.into_inner());
        let _ = writeln!(g.1, "{} {text}", now_ns());
        if g.1.len() >= 64 << 10 {
            let (f, b) = &mut *g;
            let _ = f.write_all(b);
            b.clear();
        }
    }
}

/// Debug-utils callback for VK_EXT_device_address_binding_report: one `va` line per report.
pub(crate) unsafe extern "system" fn va_report(_sev: vk::DebugUtilsMessageSeverityFlagsEXT, ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>, _user: *mut std::ffi::c_void) -> vk::Bool32 {
    if !ty.contains(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING) || data.is_null() { return vk::FALSE; }
    let d = &*data;
    let mut p = d.p_next as *const vk::BaseInStructure<'_>;
    while !p.is_null() && (*p).s_type != vk::StructureType::DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT { p = (*p).p_next; }
    if p.is_null() { return vk::FALSE; }
    let b = &*(p as *const vk::DeviceAddressBindingCallbackDataEXT<'_>);
    let (oty, h) = if d.object_count > 0 && !d.p_objects.is_null() { ((*d.p_objects).object_type, (*d.p_objects).object_handle) } else { (vk::ObjectType::UNKNOWN, 0) };
    let kind = if b.binding_type == vk::DeviceAddressBindingTypeEXT::BIND { "bind" } else { "unbind" };
    let internal = if b.flags.contains(vk::DeviceAddressBindingFlagsEXT::INTERNAL_OBJECT) { " internal" } else { "" };
    let th = std::thread::current();
    let th = th.name().unwrap_or("?");
    line(format_args!("va {kind} {:#x} {:#x} {oty:?} {h:#x}{internal} thread={th}", b.base_address, b.size));
    vk::FALSE
}

/// The messengers made by `attach`, by instance handle, destroyed by `detach` before the instance.
static MESSENGERS: Mutex<Vec<(u64, ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>> = Mutex::new(Vec::new());

/// Registers `va_report` on an instance made with VK_EXT_debug_utils.
pub(crate) unsafe fn attach(entry: &ash::Entry, instance: &ash::Instance) {
    let du = ash::ext::debug_utils::Instance::new(entry, instance);
    let ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::INFO | vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE
            | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        .message_type(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING)
        .pfn_user_callback(Some(va_report));
    if let Ok(m) = du.create_debug_utils_messenger(&ci, None) {
        crate::lockwait::lock(&MESSENGERS).unwrap_or_else(|p| p.into_inner()).push((vk::Handle::as_raw(instance.handle()), du, m));
    }
}

pub(crate) unsafe fn detach(instance: &ash::Instance) {
    let raw = vk::Handle::as_raw(instance.handle());
    let mut v = crate::lockwait::lock(&MESSENGERS).unwrap_or_else(|p| p.into_inner());
    v.retain(|(i, du, m)| { if *i == raw { du.destroy_debug_utils_messenger(*m, None); false } else { true } });
}

pub(crate) fn bind(start: u64, len: u64, bound: bool) {
    if let Some(m) = log() {
        let mut g = crate::lockwait::lock(&m).unwrap_or_else(|p| p.into_inner());
        let _ = writeln!(g.1, "{} {} {start:#x} {len:#x}", now_ns(), if bound { "bind" } else { "unbind" });
    }
}

/// A queued bind or unbind of exactly `[start, start + len)` was replaced by the next one
/// (`binds::coalesce`): it never reaches the GPU.
pub(crate) fn coalesced(start: u64, len: u64) {
    if let Some(m) = log() {
        let mut g = crate::lockwait::lock(&m).unwrap_or_else(|p| p.into_inner());
        let _ = writeln!(g.1, "{} coalesced {start:#x} {len:#x}", now_ns());
    }
}

/// `number`: the flush's value on umem's bind timeline; `after`: the reader timeline value it waits
/// for (0: none), so a fault can be placed against the work the unbind waited on (`binds`);
/// `queued`/`sent`: the binds queued and the SparseMemoryBinds sent after merging (`binds::merge`).
pub(crate) fn flushed(buffers: usize, number: u64, after: u64, queued: usize, sent: usize) {
    if let Some(m) = log() {
        let mut g = crate::lockwait::lock(&m).unwrap_or_else(|p| p.into_inner());
        let _ = writeln!(g.1, "{} flushed {buffers} n={number} after={after} binds={queued}->{sent}", now_ns());
        let (f, b) = &mut *g;
        let _t = crate::span!("bind flush: bind log write");
        let _ = f.write_all(b);
        b.clear();
    }
}
