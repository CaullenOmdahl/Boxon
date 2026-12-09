//! CPU-side checks for the m2 device loss (cmdpool-fault, cmdpool-2, 2026-11-29): a scalar load (SQC
//! data) at RADV's 32-bit window base + 0x82f4000, which is resource-descriptor binding 2 (uniform
//! texel buffer), slots 193,536-193,791, against a descriptor-set base of 0 (the old `dbuf0` address
//! before `use_direct_descriptors`, and RADV's default). Each check here counts one candidate and
//! keeps its first example for the renderer to note (rule 5); none changes what is recorded:
//!
//! - **stale base** (`check_bind`): a descriptor-buffer bind whose addresses are not the current
//!   `dbuf0`/`dbuf1` (checked where the bind reaches Vulkan, the replay, on any thread).
//! - **out-of-range slot** (`check_slot`): a descriptor written at a slot past its binding's count
//!   (renderer and the descriptor helper thread).
//! - **unbound set** (`Bound`): a title draw or dispatch in a command buffer that has no
//!   descriptor-buffer bind for its bind point; RADV then emits no set pointer for it
//!   (radv_emit_descriptors_per_stage: only `dirty & valid` sets) and the shader reads whatever the
//!   user SGPR held. `bind_cached`'s cache keys on the command buffer handle, and recycled handles
//!   (cbpool.rs, Mesa's pool free list) repeat; this checks the cache independently.
//!
//! Owner: cmdpool-2. Removal: once the m2 loss is explained (then the class that explains it keeps a
//! plain count, the others go).

use ash::vk;
use ash::vk::Handle;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

/// Current addresses of the resource and sampler descriptor buffers (`set_bases`).
static BASES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Per kind (stale base, out-of-range slot): how many, and the first example not noted yet.
static COUNTS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static FIRST: Mutex<[Option<String>; 2]> = Mutex::new([None, None]);

const KINDS: [&str; 2] = ["descriptor-buffer bind with a stale base address", "descriptor written past its binding's slot count"];

/// The descriptor buffers moved (creation, `use_direct_descriptors`).
pub fn set_bases(resource: u64, sampler: u64) {
    BASES[0].store(resource, Relaxed);
    BASES[1].store(sampler, Relaxed);
}

/// Both kinds break our own bookkeeping (the bases we set, the slot counts we sized): a rule-32c
/// invariant error (logged in full 16 times, counted, an abort under VKB_STRICT=1) besides the
/// renderer's note. Rare by design, so the detail is formed for every hit.
#[track_caller]
fn bad(kind: usize, detail: impl FnOnce() -> String) {
    let d = detail();
    umem::loud::invariant(KINDS[kind], || d.clone());
    if COUNTS[kind].fetch_add(1, Relaxed) == 0 {
        let mut f = umem::lockwait::lock(&FIRST).unwrap_or_else(|p| p.into_inner());
        f[kind] = Some(d);
    }
}

/// At a descriptor-buffer bind as it goes to Vulkan.
pub fn check_bind(a: [vk::DeviceAddress; 2]) {
    let want = [BASES[0].load(Relaxed), BASES[1].load(Relaxed)];
    if want[0] != 0 && a != want {
        bad(0, || format!("bound {:#x}/{:#x}, current {:#x}/{:#x}", a[0], a[1], want[0], want[1]));
    }
}

/// At a descriptor write: `index` of `binding` against the binding's slot count.
pub fn check_slot(binding: u32, index: u32, count: u32) -> bool {
    if index >= count {
        bad(1, || format!("binding {binding} slot {index} of {count}"));
        return false;
    }
    true
}

/// The kinds counted since the last call that have a first example: (kind, total so far, example).
pub fn take_notes() -> Vec<(&'static str, u64, String)> {
    let mut f = umem::lockwait::lock(&FIRST).unwrap_or_else(|p| p.into_inner());
    (0..2).filter_map(|k| f[k].take().map(|e| (KINDS[k], COUNTS[k].load(Relaxed), e))).collect()
}

/// Which bind points of the command buffer being recorded have a descriptor-buffer bind (renderer).
#[derive(Default)]
pub struct Bound(Cell<(u64, [bool; 2])>);

impl Bound {
    /// A descriptor-buffer bind into `cb` for bind point `i` (0 graphics, 1 compute).
    pub fn bound(&self, cb: vk::CommandBuffer, i: usize) {
        let (c, mut b) = self.0.get();
        if c != cb.as_raw() {
            b = [false; 2];
        }
        b[i] = true;
        self.0.set((cb.as_raw(), b));
    }

    /// `cb` was just allocated or opened: a handle the last one had (recycled) starts unbound.
    pub fn fresh(&self, cb: vk::CommandBuffer) {
        if self.0.get().0 == cb.as_raw() {
            self.0.set((0, [false; 2]));
        }
    }

    /// Whether `cb` has a descriptor-buffer bind for bind point `i`.
    pub fn has(&self, cb: vk::CommandBuffer, i: usize) -> bool {
        let (c, b) = self.0.get();
        c == cb.as_raw() && b[i]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bound_follows_the_command_buffer_and_resets_on_reuse() {
        let b = Bound::default();
        let (c1, c2) = (vk::CommandBuffer::from_raw(0x1000), vk::CommandBuffer::from_raw(0x2000));
        assert!(!b.has(c1, 0));
        b.bound(c1, 0);
        assert!(b.has(c1, 0) && !b.has(c1, 1) && !b.has(c2, 0));
        b.fresh(c2);
        assert!(b.has(c1, 0), "another handle allocated: c1 keeps its bind");
        // The same handle handed out again (recycled): unbound until bound in the new recording.
        b.fresh(c1);
        assert!(!b.has(c1, 0));
        b.bound(c2, 1);
        assert!(b.has(c2, 1) && !b.has(c1, 1));
    }

    #[test]
    fn slot_range_and_stale_base_are_counted() {
        static STRICT_SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
        fn on_strict(msg: &str) {
            STRICT_SEEN.lock().unwrap().push(msg.to_owned());
        }
        STRICT_SEEN.lock().unwrap().clear();
        umem::loud::with_strict_hook(on_strict, || {
            assert!(check_slot(2, 7, 8));
            let before = COUNTS[1].load(Relaxed);
            assert!(!check_slot(2, 8, 8));
            assert_eq!(COUNTS[1].load(Relaxed), before + 1);
            set_bases(0x1000, 0x2000);
            let before = COUNTS[0].load(Relaxed);
            check_bind([0x1000, 0x2000]);
            assert_eq!(COUNTS[0].load(Relaxed), before);
            check_bind([0, 0x2000]);
            assert_eq!(COUNTS[0].load(Relaxed), before + 1);
            assert!(take_notes().iter().any(|n| n.0 == KINDS[0]));
        });
        if umem::loud::strict() {
            let seen = STRICT_SEEN.lock().unwrap();
            assert_eq!(seen.len(), 2, "expected 2 strict aborts, got {seen:?}");
            assert!(seen[0].contains("ERROR invariant") && seen[0].contains(KINDS[1]));
            assert!(seen[1].contains("ERROR invariant") && seen[1].contains(KINDS[0]));
        }
    }
}
