//! The renderer's command pool (`Dev::pool`): every real command buffer vkback allocates from it,
//! submits and frees goes through [`Ledger`], which knows each one's life (recording, or pending
//! on the GPU until a timeline serial) and counts every step that breaks it (rule 5): a buffer
//! submitted while still pending, submitted after its free, or freed before the timeline passed
//! its serial. Diagnostic for the device loss of dstor/runs/m2 (cmdpool-fault, 2026-11-29): a GPU
//! read at a command buffer's memory 2.8 s after `vkTrimCommandPool` destroyed it.
//!
//! The renderer thread owns the pool (Vulkan wants a pool's use externally synchronised); the
//! ledger is a `RefCell` because only that thread calls it.

use ash::vk;
use ash::vk::Handle;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

/// Every real command buffer of the renderer's pool is recycled (cmdpool-2). The renderer freed every
/// command buffer of its pool when the GPU was done with it, and `trim_pool` gave the pool's free list back
/// to the kernel once a second: 25-74 ms a call on the renderer during stream-in (image-create a2,
/// slowbatch lines), each destroyed buffer a GEM close and VA unmap that waits for the VM lock the bind
/// sender holds, and every buffer of the next second made fresh (~30 us against 0.4 us recycled, cbcost.c).
/// Now every real command buffer of the pool (latency pair, setup buffers, lists recorded on the renderer)
/// goes back to `Ledger::spare` when the GPU is done with it, at most `SPARE_ALL`; only the overflow goes to
/// the pool's free list, and the trim runs only when there is overflow. As vkd3d-proton reuses a command
/// allocator's buffers by resetting its pool (command.c d3d12_command_allocator_reset_command_pool) and
/// never trims. It was the A/B switches `VKB_CB_RECYCLE` and `VKB_SETUP_RECYCLE`, removed in the merge
/// (rule 28; cmdpool-2 ABBA: trims 43 -> 0 and the latency pair's allocations ~1 s -> < 0.1 s per 45 s of
/// stream-in; learnings cmdpool-fault.md, image-create.md).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Life {
    Recording,
    /// Submitted with this timeline serial.
    Pending(u64),
}

#[derive(Default)]
pub struct Ledger {
    /// Every real command buffer allocated and not freed: its life.
    live: RefCell<HashMap<u64, Life>>,
    /// Command buffers the GPU is done with, kept for reuse (reset at `alloc`), at most `SPARE_ALL`.
    spare: RefCell<Vec<vk::CommandBuffer>>,
    /// Estimate of the pool's free list: freed into it, less allocations it served (Mesa's pool
    /// hands out a free-listed buffer before making one, vk_command_pool_find_free), 0 after a trim.
    pool_free: Cell<u64>,
    /// Since the last `take_stats`: buffers made fresh by the driver (none on the free list or spare),
    /// taken from the spare list, freed into the pool.
    stats: Cell<[u64; 3]>,
    /// Broken steps not noted yet (kind, example): the backend notes them at `retire` (`take_bad`).
    bad: RefCell<Vec<(&'static str, String)>>,
}

/// Command buffers kept for reuse at most (`Ledger::spare`). In test runs (cmdpool2 runs/b1, bound 64) up to ~70 were pending at once and
/// the stream-in overflowed a 64 keep by 20-120 buffers a second (pooled, then trimmed and made fresh);
/// pending + kept peaked near 130. vkd3d-proton keeps up to 256 per allocator (command.c
/// d3d12_command_allocator_reset_command_pool, `recycled_command_list_limit`). Bounds the command
/// memory kept: each kept buffer holds its last command-stream buffer (RADV radv_amdgpu_cs_reset keeps
/// `ib_buffer`, 80 KiB at first, at most ~4 MiB, C_3F3_IB_SIZE) and its first upload buffer
/// (radv_reset_cmd_buffer frees the others); most kept buffers here are the latency pair's and setup
/// buffers, a few commands each.
pub const SPARE_ALL: usize = 160;

impl Ledger {
    /// A command buffer from `spare` (reset, its command-stream memory kept) or allocated from
    /// `pool`, begun (one-time submit). It goes back to `spare` once the GPU is done with it (while
    /// `spare` has room), else it is freed into the pool.
    pub fn alloc(&self, dev: &ash::Device, pool: vk::CommandPool) -> Result<vk::CommandBuffer, vk::Result> {
        unsafe {
            let spare = self.spare.borrow_mut().pop();
            let mut st = self.stats.get();
            let cb = match spare {
                Some(cb) => {
                    st[1] += 1;
                    if let Err(e) = dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) {
                        dev.free_command_buffers(pool, &[cb]);
                        return Err(e);
                    }
                    cb
                }
                None => {
                    match self.pool_free.get() {
                        0 => st[0] += 1,
                        n => self.pool_free.set(n - 1),
                    }
                    dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0]
                }
            };
            self.stats.set(st);
            if let Err(e) = dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) {
                dev.free_command_buffers(pool, &[cb]);
                return Err(e);
            }
            self.live.borrow_mut().insert(cb.as_raw(), Life::Recording);
            Ok(cb)
        }
    }

    /// `cbs` (real ones) go to the GPU with timeline serial `serial`.
    pub fn submitted(&self, cbs: &[vk::CommandBuffer], serial: u64) {
        if umem::bindlog_on() {
            // The bind log names each command buffer's memory by handle (`va bind ... COMMAND_BUFFER <handle>`).
            let real: Vec<u64> = cbs.iter().filter(|c| !crate::tape::is_virtual(**c)).map(|c| c.as_raw()).collect();
            umem::bindlog_line(format_args!("cbs {serial} {real:x?}"));
        }
        let mut bad = self.bad.borrow_mut();
        let mut live = self.live.borrow_mut();
        for &cb in cbs.iter().filter(|c| !crate::tape::is_virtual(**c)) {
            match live.get_mut(&cb.as_raw()) {
                Some(l @ Life::Recording) => *l = Life::Pending(serial),
                Some(l @ Life::Pending(_)) => {
                    let Life::Pending(s) = *l else { unreachable!() };
                    bad.push(("command buffer submitted again while pending", format!("{cb:?} pending at {s}, again at {serial}")));
                    *l = Life::Pending(serial.max(s));
                }
                None => bad.push(("command buffer submitted that is not allocated (freed?)", format!("{cb:?} at {serial}"))),
            }
        }
    }

    /// Frees `cbs` (real ones) once the timeline is at `done`: into `spare` when they were allocated
    /// when it has room, else into `pool`. Counted: a buffer still pending (its serial
    /// past `done`; kept), never submitted, or not allocated.
    pub fn free(&self, dev: &ash::Device, pool: vk::CommandPool, cbs: &[vk::CommandBuffer], done: u64) {
        let mut bad = self.bad.borrow_mut();
        let mut free = Vec::with_capacity(cbs.len());
        {
            let mut live = self.live.borrow_mut();
            let mut spare = self.spare.borrow_mut();
            for &cb in cbs.iter().filter(|c| !crate::tape::is_virtual(**c)) {
                match live.remove(&cb.as_raw()) {
                    Some(Life::Pending(s)) if s <= done && spare.len() < SPARE_ALL => spare.push(cb),
                    Some(Life::Pending(s)) if s <= done => free.push(cb),
                    Some(Life::Pending(s)) => {
                        // Not freed: a pending buffer goes back to the pool's free list and the next
                        // allocation would reset it under the GPU. Counted; kept as pending.
                        bad.push(("command buffer freed while pending (kept)", format!("{cb:?} pending at {s}, timeline at {done}")));
                        live.insert(cb.as_raw(), Life::Pending(s));
                    }
                    Some(Life::Recording) => {
                        bad.push(("command buffer freed that was never submitted", format!("{cb:?}")));
                        free.push(cb);
                    }
                    None => bad.push(("command buffer freed that is not allocated (double free, not freed again)", format!("{cb:?}"))),
                }
            }
        }
        if !free.is_empty() {
            if umem::bindlog_on() {
                let h: Vec<u64> = free.iter().map(|c| c.as_raw()).collect();
                umem::bindlog_line(format_args!("cbfree done={done} {h:x?}"));
            }
            let n = free.len() as u64;
            self.pool_free.set(self.pool_free.get() + n);
            let mut st = self.stats.get();
            st[2] += n;
            self.stats.set(st);
            unsafe { dev.free_command_buffers(pool, &free) };
        }
    }

    /// The pool was trimmed: its free list is empty.
    pub fn trimmed(&self) {
        self.pool_free.set(0);
    }

    /// Since the last call: [made fresh, reused from spare, freed into the pool].
    pub fn take_stats(&self) -> [u64; 3] {
        self.stats.replace([0; 3])
    }

    /// Command buffers kept for reuse, and the estimate of the pool's free list.
    pub fn kept(&self) -> (usize, u64) {
        (self.spare.borrow().len(), self.pool_free.get())
    }

    /// The broken steps since the last call.
    pub fn take_bad(&self) -> Vec<(&'static str, String)> {
        std::mem::take(&mut *self.bad.borrow_mut())
    }

    /// After a lost device: frees `cbs` whatever their state (nothing runs any more), and the spare ones.
    pub fn free_lost(&self, dev: &ash::Device, pool: vk::CommandPool, cbs: &[vk::CommandBuffer]) {
        let mut real: Vec<_> = cbs.iter().copied().filter(|c| !crate::tape::is_virtual(*c) && self.live.borrow_mut().remove(&c.as_raw()).is_some()).collect();
        real.append(&mut self.spare.borrow_mut());
        if !real.is_empty() {
            unsafe { dev.free_command_buffers(pool, &real) };
        }
    }

    /// Command buffers recording and pending.
    pub fn counts(&self) -> (usize, usize) {
        let live = self.live.borrow();
        let rec = live.values().filter(|l| **l == Life::Recording).count();
        (rec, live.len() - rec)
    }
}
