//! Page-mapping copies in queue order (vkback live; the roadmap, learnings map-order.md).
//!
//! `CopyPageMappingsBatchX` is a queue operation on the console: it runs after the work submitted to
//! the queue before it and before the work after it ("order CopyPageMappingsBatchX behind a queue's
//! timeline"): the batch is read at the call
//! (the title's arrays may be reused at once) and mapped when the queue gets there. Here the queue is
//! vkback's live renderer: the call is recorded and registered with vkback-unix (`vklive::remap`),
//! the renderer releases it at its queue position (vkback maporder.rs, live.rs `remap_reached`) and
//! waits, and this module's remapper thread maps it. Earlier D3D12-path races (a remap under a running
//! submission faulted it, or GPU writes landed before a remap) are handled by vkback's umem binds:
//! they wait for the submitted work on the GPU and vkback lands no
//! writes by CPU copy into remapped title memory, so nothing more is needed for them.
//!
//! Deviation: the console's XMemMapPhysicalPages* calls stay immediate (CPU calls);
//! only the queue operation waits. The source pool pages are read when the remap runs, as the
//! console's GPU reads the pool's page entries when it gets there.

use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::queue::PageOp;

/// Remaps registered as deferred, by event sequence number: the pool and the ops read at the call.
static PENDING: Mutex<BTreeMap<u64, (u64, Vec<PageOp>)>> = Mutex::new(BTreeMap::new());

/// The call was recorded as event `seq`, under the event buffer's lock (`record_queue_call_then`):
/// registers it with vkback-unix. None: deferred (kept here, mapped once released); the ops: the
/// caller maps them now (no renderer to release them). The legacy immediate call-time path
/// is gone: it applied every remap ahead of its queue position (learnings map-order.md).
pub(crate) fn registered(seq: u64, pool: u64, ops: Vec<PageOp>, dests: &[(u64, u64)]) -> Option<Vec<PageOp>> {
    use crate::vklive::codes::REMAP_DEFERRED;
    // Into PENDING before the unix side can release it (the renderer sees the event only after this
    // call returns: we are under the event buffer's lock).
    PENDING.lock().unwrap_or_else(|p| p.into_inner()).insert(seq, (pool, ops));
    if crate::vklive::remap(seq, dests, REMAP_DEFERRED) {
        start_remapper();
        return None;
    }
    // Refused (the renderer stopped or never started): mapped now, counted.
    static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::warn!(seq, "page-mapping copy not deferred (no vkback renderer to release it): mapped at the call");
    }
    crate::vklive::remap(seq, &[], crate::vklive::codes::REMAP_APPLYING);
    PENDING.lock().unwrap_or_else(|p| p.into_inner()).remove(&seq).map(|p| p.1)
}

/// The remapper thread: maps released remaps in order, reports them done with its next wait.
fn start_remapper() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("vkback-remaps".into()).spawn(|| {
            let mut out = [0u64; 64];
            let mut done = 0;
            loop {
                let Some(n) = crate::vklive::remaps_released(&mut out, 50, done) else {
                    tracing::warn!("vkback live: the remapper has no unix side; it stops");
                    return;
                };
                for (i, &seq) in out[..n].iter().enumerate() {
                    let job = PENDING.lock().unwrap_or_else(|p| p.into_inner()).remove(&seq);
                    match job {
                        Some((pool, ops)) => {
                            crate::vklive::remap(seq, &[], crate::vklive::codes::REMAP_APPLYING);
                            crate::queue::apply_page_mappings(pool, &ops);
                        }
                        // Rule 32: our own bookkeeping; loud.
                        None => tracing::error!(seq, "vkback live: a released page-mapping copy is not pending (map-order bookkeeping)"),
                    }
                    done = done.max(seq);
                    // INVARIANT (#210): Report each completed remap immediately when multiple remaps
                    // drained in one batch so an earlier held queue never waits behind later remaps.
                    if i + 1 < n {
                        let _ = crate::vklive::remaps_released(&mut [], 0, done);
                    }
                }
            }
        });
        if let Err(e) = spawned {
            tracing::error!(%e, "vkback live: no remapper thread; deferred page-mapping copies never run");
        }
    });
}
