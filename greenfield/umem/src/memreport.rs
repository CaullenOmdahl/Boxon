//! Device memory by owner (`UMEM_MEMREPORT=1`): VK_EXT_device_memory_report tallies every
//! allocation and free of device memory the driver reports, by heap and by owner. The owner is the
//! label the allocating thread set with [`tag`] around its vkAllocateMemory (vkback's arena blocks,
//! images of their own, twins, buffers; umem's chunks), else the reported object type (memory the
//! driver allocates for itself: pipelines, descriptor pools, command buffers).
//!
//! Owner: the vram agent (2026-11-27: VRAM grew to the budget in a 20 min play test while the image
//! arena stayed at 36 blocks; 6 GB outside the arena with no owner in the memory line). Reason:
//! name what holds the card's memory over a run. Remove once the memory line carries every owner
//! from vkback's own counts and they match the driver's heap usage.

use ash::vk;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Whether the report is asked for (read once).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UMEM_MEMREPORT").is_ok_and(|v| v == "1"))
}

thread_local! {
    static TAG: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Restores the thread's previous label when dropped.
pub struct Tagged(Option<&'static str>);

impl Drop for Tagged {
    fn drop(&mut self) {
        TAG.with(|t| t.set(self.0));
    }
}

/// Device memory this thread allocates until the guard drops belongs to `label`.
pub fn tag(label: &'static str) -> Tagged {
    Tagged(TAG.with(|t| t.replace(Some(label))))
}

/// As [`tag`], unless a caller further up already set a label (which then stays).
pub fn tag_default(label: &'static str) -> Tagged {
    TAG.with(|t| {
        let was = t.get();
        if was.is_none() {
            t.set(Some(label));
        }
        Tagged(was)
    })
}

/// A label naming the caller's source line (`#[track_caller]` sites), made once per line.
pub fn at(loc: &'static std::panic::Location<'static>, what: &'static str) -> &'static str {
    static NAMES: OnceLock<Mutex<HashMap<(&'static str, u32), &'static str>>> = OnceLock::new();
    let mut m = crate::lockwait::lock(NAMES.get_or_init(Default::default)).unwrap_or_else(|p| p.into_inner());
    m.entry((loc.file(), loc.line())).or_insert_with(|| {
        let file = loc.file().rsplit('/').next().unwrap_or(loc.file());
        Box::leak(format!("{what} {file}:{}", loc.line()).into_boxed_str())
    })
}

#[derive(Default)]
struct Tally {
    /// Live allocations: memory object id -> (bytes, heap, owner).
    live: HashMap<u64, (u64, u32, String)>,
    failed: u64,
}

fn tally() -> &'static Mutex<Tally> {
    static T: OnceLock<Mutex<Tally>> = OnceLock::new();
    T.get_or_init(Default::default)
}

/// The callback for `VkDeviceDeviceMemoryReportCreateInfoEXT`.
pub(crate) unsafe extern "system" fn callback(data: *const vk::DeviceMemoryReportCallbackDataEXT<'_>, _user: *mut std::ffi::c_void) {
    let Some(d) = (unsafe { data.as_ref() }) else { return };
    let mut t = crate::lockwait::lock(tally()).unwrap_or_else(|p| p.into_inner());
    use vk::DeviceMemoryReportEventTypeEXT as E;
    match d.ty {
        E::ALLOCATE | E::IMPORT => {
            let owner = match TAG.with(|t| t.get()) {
                Some(l) => l.to_string(),
                None => format!("untagged {:?}", d.object_type),
            };
            t.live.insert(d.memory_object_id, (d.size, d.heap_index, owner));
        }
        E::FREE | E::UNIMPORT => {
            t.live.remove(&d.memory_object_id);
        }
        E::ALLOCATION_FAILED => t.failed += 1,
        _ => {}
    }
}

/// Live bytes by heap and owner, largest first: `heap N: <MB> MB (owner <MB>/<count>, ...)`.
/// Empty when the report is off.
pub fn summary() -> String {
    if !enabled() {
        return String::new();
    }
    let t = crate::lockwait::lock(tally()).unwrap_or_else(|p| p.into_inner());
    let mut by: HashMap<(u32, &str), (u64, u64)> = HashMap::new();
    for (size, heap, owner) in t.live.values() {
        let e = by.entry((*heap, owner.as_str())).or_default();
        e.0 += size;
        e.1 += 1;
    }
    let mut heaps: Vec<u32> = by.keys().map(|k| k.0).collect();
    heaps.sort_unstable();
    heaps.dedup();
    let mut out = String::new();
    for h in heaps {
        let mut rows: Vec<(&str, u64, u64)> = by.iter().filter(|(k, _)| k.0 == h).map(|(k, v)| (k.1, v.0, v.1)).collect();
        rows.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
        let total: u64 = rows.iter().map(|r| r.1).sum();
        let parts: Vec<String> = rows.iter().map(|r| format!("{} {}/{}", r.0, r.1 >> 20, r.2)).collect();
        out += &format!("heap {h}: {} MB ({}); ", total >> 20, parts.join(", "));
    }
    out + &format!("failed allocations {}", t.failed)
}
