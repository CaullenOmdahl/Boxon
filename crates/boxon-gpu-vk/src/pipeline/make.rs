//! A title pipeline's shaders are translated by workers, not by the title thread that first
//! records a draw with them: the translation (cached on disk, `crate::shader_cache`) says which
//! descriptor slots the pipeline's draws read (`crate::draw`). A draw whose pipeline is not
//! translated yet reads no slots; the title never waits (a wait budget made the world run at
//! 9-11 fps instead of 16-18: greenfield/main-cpu g33-g36). vkback translates and makes the
//! pipelines itself.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};
use crate::panic_text;

/// What a pipeline is made from, and its translation once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queued: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state).
    key: String,
}

// SAFETY: the graphics state (whose input elements point into its own names) is only read after
// creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        Pending {
            shaders,
            graphics,
            queued: AtomicBool::new(false),
            made: OnceLock::new(),
            key: key.finalize().to_hex()[..32].to_owned(),
        }
    }


    fn make(&self) {
        self.made.get_or_init(|| {
            // A panic in a translation is this pipeline's failure, not the worker's.
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| HostPipeline::new(&self.shaders, self.graphics.as_deref())))
                .unwrap_or_else(|panic| {
                    tracing::error!(shaders = %hashes(self), key = %self.key, panic = %panic_text(&*panic), "pipeline translation panicked; its draws read no slots");
                    None
                })
        });
    }
}


/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);
/// Queued pipelines the workers have finished since the start.
static FINISHED: AtomicU64 = AtomicU64::new(0);



/// The queue the workers take from, in the order of first use.
static QUEUE: (Mutex<VecDeque<Arc<Pending>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());

/// The translation if it is made; queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if p.made.get().is_none() && !p.queued.swap(true, Ordering::Relaxed) {
        workers();
        WAITING.fetch_add(1, Ordering::Relaxed);
        let (queue, available) = &QUEUE;
        queue.lock().unwrap_or_else(|e| e.into_inner()).push_back(Arc::clone(p));
        available.notify_one();
    }
    p.made.get()?.as_ref()
}

/// True once the worker finished translating `p` and failed (`Some(None)`).
pub(crate) fn is_failed(p: &Pending) -> bool {
    matches!(p.made.get(), Some(None))
}

/// How many workers translate: two thirds of the logical processors, 2 to 16. They run below
/// the title's own threads, and a cold cache queues hundreds at once.
fn worker_count(processors: usize) -> usize {
    (processors * 2 / 3).clamp(2, 16)
}

/// Starts the workers on first use.
fn workers() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let n = worker_count(std::thread::available_parallelism().map_or(2, |n| n.get()));
        tracing::info!(workers = n, "pipeline translation workers");
        for i in 0..n {
            let spawned = std::thread::Builder::new()
                .name(format!("boxon-pipelines-{i}"))
                // The world's large mesh programs overflow the default 2 MiB in the translator
                // (live3 c40f550e; greenfield/main-cpu g4/g5).
                .stack_size(32 << 20)
                .spawn(|| {
                    #[cfg(windows)]
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
                    }
                    loop {
                        let p = {
                            let (queue, available) = &QUEUE;
                            let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some(p) = q.pop_front() {
                                    break p;
                                }
                                q = available.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        p.make();
                        FINISHED.fetch_add(1, Ordering::Relaxed);
                        WAITING.fetch_sub(1, Ordering::Relaxed);
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(%e, "no pipeline translation worker");
            }
        }
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn worker_counts_follow_the_processors() {
        assert_eq!(super::worker_count(1), 2);
        assert_eq!(super::worker_count(16), 10);
        assert_eq!(super::worker_count(64), 16);
    }
}
