//! Who holds, and who waits for, the title's mapping lock (`xmem::PHYSICAL`), and what the
//! mapping calls cost per frame (#231, U22).
//!
//! **Ownership / threading.** Every thread that takes `PHYSICAL` does it through [`Tracked::lock`]
//! with a [`Role`]: the title's own mapping calls (`XMemMapPhysicalPages`, `...Scatter`) are
//! [`Role::Title`]; the GPU's page-mapping copies (`map_alias`, `map_aliases`, run by the PE
//! remapper `vkback-remaps`) are [`Role::Remap`]; everything else (DirectStorage's `write_title`,
//! `VirtualQuery`) is [`Role::Other`]. A thread's role for the length of an entry point is also
//! kept in a thread-local ([`enter`]) so the title's whole call is timed once (`mapus`).
//!
//! **Dataflow.** A lock that is free is taken with `try_lock` and costs one clock read. On
//! contention the waiter counts itself in `waiters`, reads the holder's role (`holder`, written
//! right after acquiring and cleared before releasing), blocks, and attributes the wait to that
//! holder. The holder's hold time is taken in `Drop`. Process-wide counters are summed per
//! frame into [`boxon_gpu_vk::FRAME_MAP`] (swapped by the PE side's frame note into `frec`:
//! `mapus`, `maplockus`, `mapwrus`, `remapus`) and per second into the `M` line of the streaming
//! log ([`take_costs`]).
//!
//! // INVARIANT (#231): the holder is read *before* the waiter blocks and is best effort (it may
//! change while the waiter sleeps): the attribution names who held the lock when contention was
//! first seen, which is the one the waiter queued behind. A thread must never yield or block
//! while holding the lock to let a waiter in: it drops the guard first ([`Tracked::waiters`] is
//! only read between groups, `xmem::map_aliases` / `scatter`).

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

/// Who is taking the lock.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Role {
    /// Anything that is not one of the two below.
    Other = 0,
    /// The title's own `XMemMapPhysicalPages` / `...Scatter`.
    Title = 1,
    /// The GPU's page-mapping copies (`map_alias`, `map_aliases`) on the PE remapper.
    Remap = 2,
}

impl Role {
    const ALL: [Role; 3] = [Role::Other, Role::Title, Role::Remap];
    const NONE: u8 = 3;

    fn of(v: u8) -> Option<Role> {
        Role::ALL.get(v as usize).copied()
    }
}

thread_local! {
    static ROLE: Cell<Role> = const { Cell::new(Role::Other) };
}

/// The role of an entry point until dropped; the title's outermost call is timed (`mapus`).
pub(crate) struct RoleGuard {
    prev: Role,
    started: Option<Instant>,
}

/// Marks the calling thread as `role` for the lifetime of the guard. Nested entries of the same
/// role (`...Scatter` calling `XMemMapPhysicalPages`) are one call.
pub(crate) fn enter(role: Role) -> RoleGuard {
    let prev = ROLE.with(|r| r.replace(role));
    let started = (role == Role::Title && prev != Role::Title).then(Instant::now);
    RoleGuard { prev, started }
}

impl Drop for RoleGuard {
    fn drop(&mut self) {
        ROLE.with(|r| r.set(self.prev));
        if let Some(at) = self.started {
            boxon_gpu_vk::FRAME_MAP[0].fetch_add(at.elapsed().as_micros() as u64, Relaxed);
        }
    }
}

const fn zeros<const N: usize>() -> [AtomicU64; N] {
    [const { AtomicU64::new(0) }; N]
}

/// Nanoseconds waited for the lock, by waiter and holder: `[waiter * 3 + holder]`, where a holder
/// that was not noted (a lock that was free when asked, then taken by someone between) counts as
/// [`Role::Other`].
static WAIT_NS: [AtomicU64; 9] = zeros();
/// Contended acquisitions, by waiter.
static WAIT_N: [AtomicU64; 3] = zeros();
/// Nanoseconds the lock was held, by holder.
static HOLD_NS: [AtomicU64; 3] = zeros();
/// The longest single hold, by holder (nanoseconds).
static MAX_HOLD_NS: [AtomicU64; 3] = zeros();
/// Nanoseconds spent acquiring the change of mapping (`MAPPING.write()`), by role.
static MAPWR_NS: [AtomicU64; 3] = zeros();
/// The most threads seen waiting for the lock at once.
static MAX_WAITERS: AtomicU64 = AtomicU64::new(0);

/// A mutex that notes who holds it, who waits behind whom, and for how long.
pub(crate) struct Tracked<T> {
    lock: Mutex<T>,
    /// [`Role`] of the holder, [`Role::NONE`] when free.
    holder: AtomicU8,
    waiters: AtomicUsize,
}

/// What the guard learned when it was taken (read by the tests; the counters carry it to `frec`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct Waited {
    /// The role that held the lock when this thread found it taken.
    pub(crate) behind: Role,
    pub(crate) took: Duration,
}

/// The guard: dereferences to the locked value; on drop notes the hold time and frees the holder.
pub(crate) struct Timed<T: 'static> {
    // Dropped after `Drop::drop` ran (fields drop after the type's own drop), so the holder is
    // cleared before the mutex is released.
    guard: Option<MutexGuard<'static, T>>,
    owner: &'static Tracked<T>,
    role: Role,
    since: Instant,
    /// `Some` if the lock was taken while another thread held it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) waited: Option<Waited>,
}

impl<T: 'static> Tracked<T> {
    pub(crate) const fn new(value: T) -> Self {
        Tracked { lock: Mutex::new(value), holder: AtomicU8::new(Role::NONE), waiters: AtomicUsize::new(0) }
    }

    /// Threads blocked waiting for the lock right now (a hint: it may be stale when read).
    pub(crate) fn waiters(&self) -> usize {
        self.waiters.load(Relaxed)
    }

    /// Takes the lock as `role`.
    pub(crate) fn lock(&'static self, role: Role) -> Timed<T> {
        let asked = Instant::now();
        let (guard, waited) = match self.lock.try_lock() {
            Ok(g) => (g, None),
            Err(TryLockError::Poisoned(e)) => (e.into_inner(), None),
            Err(TryLockError::WouldBlock) => {
                let now = self.waiters.fetch_add(1, Relaxed) + 1;
                MAX_WAITERS.fetch_max(now as u64, Relaxed);
                let behind = Role::of(self.holder.load(Relaxed)).unwrap_or(Role::Other);
                let g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                self.waiters.fetch_sub(1, Relaxed);
                let took = asked.elapsed();
                note_wait(role, behind, took);
                (g, Some(Waited { behind, took }))
            }
        };
        self.holder.store(role as u8, Relaxed);
        Timed { guard: Some(guard), owner: self, role, since: Instant::now(), waited }
    }
}

fn note_wait(waiter: Role, behind: Role, took: Duration) {
    let ns = took.as_nanos() as u64;
    WAIT_NS[waiter as usize * 3 + behind as usize].fetch_add(ns, Relaxed);
    WAIT_N[waiter as usize].fetch_add(1, Relaxed);
    if waiter == Role::Title {
        boxon_gpu_vk::FRAME_MAP[1].fetch_add(ns / 1000, Relaxed);
    }
}

impl<T: 'static> std::ops::Deref for Timed<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.guard.as_deref().expect("the guard is present until drop")
    }
}

impl<T: 'static> std::ops::DerefMut for Timed<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.guard.as_deref_mut().expect("the guard is present until drop")
    }
}

impl<T: 'static> Drop for Timed<T> {
    fn drop(&mut self) {
        let held = self.since.elapsed().as_nanos() as u64;
        HOLD_NS[self.role as usize].fetch_add(held, Relaxed);
        MAX_HOLD_NS[self.role as usize].fetch_max(held, Relaxed);
        if self.role == Role::Remap {
            boxon_gpu_vk::FRAME_MAP[3].fetch_add(held / 1000, Relaxed);
        }
        self.owner.holder.store(Role::NONE, Relaxed);
        // Release after the holder is cleared.
        self.guard = None;
    }
}

/// Takes the change of mapping (`title_memory_remapping`, `MAPPING.write()`: it waits for every
/// read of title memory in place) and notes how long that took as `mapwr` for `role`.
pub(crate) fn remapping(role: Role) -> impl Sized {
    let asked = Instant::now();
    let changing = boxon_gpu_vk::title_memory_remapping();
    let ns = asked.elapsed().as_nanos() as u64;
    MAPWR_NS[role as usize].fetch_add(ns, Relaxed);
    if role == Role::Title {
        boxon_gpu_vk::FRAME_MAP[2].fetch_add(ns / 1000, Relaxed);
    }
    changing
}

/// The per-second columns the `M` line of the streaming log ends with (after `xmem::map_costs`'s fifteen),
/// reset as read. Tab separated, in this order: wait for the lock by waiter then holder (ms), the
/// waiter `Title` behind `Title`, `Remap`, `Other`, then `Remap` behind the three, then `Other` behind the
/// three (`wT<T wT<R wT<O wR<T wR<R wR<O wO<T wO<R wO<O`); contended acquisitions by waiter (`nT nR nO`);
/// hold time by holder in ms (`holdT holdR holdO`); the longest hold by holder in ms (`maxT maxR maxO`);
/// the wait for the change of mapping (`MAPPING.write()`) by role in ms (`mapwrT mapwrR mapwrO`); the most
/// threads waiting at once (`waiters`). The flag says whether anything moved.
pub(crate) fn take_costs() -> (bool, String) {
    let ms = |ns: u64| ns as f64 / 1e6;
    let wait: Vec<u64> = WAIT_NS.iter().map(|a| a.swap(0, Relaxed)).collect();
    let n: Vec<u64> = WAIT_N.iter().map(|a| a.swap(0, Relaxed)).collect();
    let hold: Vec<u64> = HOLD_NS.iter().map(|a| a.swap(0, Relaxed)).collect();
    let max: Vec<u64> = MAX_HOLD_NS.iter().map(|a| a.swap(0, Relaxed)).collect();
    let mapwr: Vec<u64> = MAPWR_NS.iter().map(|a| a.swap(0, Relaxed)).collect();
    let waiters = MAX_WAITERS.swap(0, Relaxed);
    let moved = [&wait, &n, &hold, &max, &mapwr].iter().any(|v| v.iter().any(|&x| x != 0));
    // Waiter-major, in the order Title, Remap, Other (the title's own calls first).
    let order = [Role::Title, Role::Remap, Role::Other];
    let mut cols: Vec<String> = Vec::new();
    for w in order {
        for h in order {
            cols.push(format!("{:.1}", ms(wait[w as usize * 3 + h as usize])));
        }
    }
    cols.extend(order.iter().map(|&r| n[r as usize].to_string()));
    cols.extend(order.iter().map(|&r| format!("{:.1}", ms(hold[r as usize]))));
    cols.extend(order.iter().map(|&r| format!("{:.1}", ms(max[r as usize]))));
    cols.extend(order.iter().map(|&r| format!("{:.1}", ms(mapwr[r as usize]))));
    cols.push(waiters.to_string());
    (moved, cols.join("\t"))
}

/// Times a DirectStorage entry point of the title (`submit`, `enqueue_*`, `is_complete`) into
/// `dsus`.
pub(crate) struct DsTimer(Instant);

pub(crate) fn ds() -> DsTimer {
    DsTimer(Instant::now())
}

impl Drop for DsTimer {
    fn drop(&mut self) {
        boxon_gpu_vk::FRAME_DS.fetch_add(self.0.elapsed().as_micros() as u64, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    fn current() -> Role {
        ROLE.with(Cell::get)
    }

    /// #231 / O44: a thread that finds the lock taken is told whose hold it queued behind, and the
    /// holder is cleared again on release. A free lock reports no wait.
    #[test]
    fn a_waiter_is_attributed_to_the_role_that_holds_the_lock() {
        static L: Tracked<u32> = Tracked::new(0);
        let started = Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {
                let _role = enter(Role::Remap);
                let mut held = L.lock(Role::Remap);
                *held += 1;
                started.wait();
                std::thread::sleep(Duration::from_millis(60));
            });
            started.wait();
            assert_eq!(L.waiters(), 0);
            let mine = L.lock(Role::Title);
            let waited = mine.waited.expect("the lock was held by the remapper");
            assert_eq!(waited.behind, Role::Remap);
            assert!(waited.took >= Duration::from_millis(30), "waited {:?}", waited.took);
            assert_eq!(*mine, 1);
        });
        // Free now: no wait, and the next holder is the one noted.
        let free = L.lock(Role::Other);
        assert!(free.waited.is_none());
        assert_eq!(free.owner.holder.load(Relaxed), Role::Other as u8);
        drop(free);
        assert_eq!(L.holder.load(Relaxed), Role::NONE);
        assert_eq!(L.waiters(), 0);
    }

    /// #231: while a thread waits it is counted, so a holder between groups can see it and yield.
    #[test]
    fn a_blocked_thread_is_counted_as_a_waiter() {
        static L: Tracked<()> = Tracked::new(());
        let held = L.lock(Role::Remap);
        std::thread::scope(|s| {
            let waiter = s.spawn(|| drop(L.lock(Role::Title)));
            let until = Instant::now() + Duration::from_secs(5);
            while L.waiters() == 0 && Instant::now() < until {
                std::thread::yield_now();
            }
            assert_eq!(L.waiters(), 1);
            drop(held);
            waiter.join().unwrap();
        });
        assert_eq!(L.waiters(), 0);
    }

    /// The role of an entry point nests and is restored.
    #[test]
    fn the_role_nests_and_is_restored() {
        assert_eq!(current(), Role::Other);
        {
            let _a = enter(Role::Title);
            {
                let _b = enter(Role::Title);
                assert_eq!(current(), Role::Title);
            }
            assert_eq!(current(), Role::Title);
        }
        assert_eq!(current(), Role::Other);
    }
}
