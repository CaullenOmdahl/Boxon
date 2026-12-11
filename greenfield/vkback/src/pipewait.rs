//! Waiting for pipelines (live): a draw or dispatch waits until its pipeline exists, with the
//! on-screen line while it waits.
//!
//! **No drops (hard rule, user 2026-11-27).** A draw or dispatch whose pipeline is being made
//! (translation, rectangle geometry stage or the driver's compile) waits for it, however long that
//! takes; it is never left out. Work the title runs once (a skinning or setup dispatch) and loses
//! is not redone: on a cold cache the drop-then-hold design of greenfield/overlay (frames lost
//! draws, the next frame waited for the batch) left bronze and metallic skin, black lips and
//! missing heads for the whole session (verify r1, flick/k1 and k2: 6,072 drops despite the hold).
//! The one exception is a wait in which nothing finishes for [`STUCK`] (a hung translator or
//! driver): it is given up, counted in `draws dropped being made` (`pipe_stats.1`) and noted, and
//! the frame that lost it is not shown (`pipelines_at_present`).
//!
//! **A fast-linked graphics pipeline is built** (#262): draws use it at once; `collect_made` swaps the
//! optimized one in when its background compile ends. Nothing waits for that.
//!
//! **A pipeline given up is stuck, a counted failure state, not a wait that starts again** (audit
//! A26). Until 2026-11-28 a wait given up left the pipeline "being made" and cleared the wait's
//! stamp, so the next draw with it waited `STUCK` again, and every draw after it: a hung
//! translator or driver compile was a hang by instalments, one counted drop a minute. Now the
//! pipeline is marked (`Hold::stuck`, `gave_up`) and `stuck_draw` handles its later draws without
//! a wait: what finished meanwhile is taken, every [`PROBE_EVERY`] its making is pushed on without
//! waiting (its translation may have ended), and while it is not made its draws are left out like
//! a failed pipeline's ("graphics pipeline unavailable"), counted (`stuck_stats`) and noted. Their
//! frames are shown: holding every frame back for a pipeline that may never come would freeze the
//! window for the rest of the run, which is the hang again. A stuck pipeline that is made after
//! all draws from then on (counted). The same state is entered at once, without the 60 s, when a
//! translation job is found running past `STUCK` (xlate.rs).
//!
//! **The state is typed** ([`NotMade`], [`Being`]). It was the error string's prefix
//! ("being made", tested with `starts_with` at five sites): a reworded message changed what the renderer did
//! with no compile error. `no_control_flow_on_message_text` keeps it that way.
//!
//! **The line.** While the renderer waits for pipelines (any wait: a draw's, an inline make), the
//! window shows the last complete frame with "Compiling shaders N/M" in its bottom-left corner
//! (`present::Source::Overlay`) once the wait is longer than [`OVERLAY_AFTER`], again at about the
//! display rate ([`OVERLAY_EVERY`]), so a long wait never freezes the window or shows black. N/M
//! counts the pipelines draws asked for since the last frame shown: made or failed, of all. While
//! the renderer waits, every pipeline worker works (`pipejob::busy_threads`); in play, 3.
//!
//! **The line lingers** (user 2026-11-29): once shown, it stays over the title's frames for
//! [`LINGER`] after the wait. A wait in that time adds its pipelines to the numbers (shown at once,
//! without [`OVERLAY_AFTER`]) and starts the [`LINGER`] again; once it runs out the numbers start
//! from zero.
//!
//! Deviation from the reference (rule 9): the D3D12 path draws frames with those draws left out
//! (boxon-gpu-vk pipeline/make.rs `ready`, half a second per frame) and shows its count in a GDI
//! popup beside the swap chain (06a07fa8, crates/boxon-gpu-vk/src/overlay.rs,
//! "building shaders done/total"). That is the drop class above; vkback owns the present, so it
//! waits instead and keeps the window alive itself. The popup's lesson is kept: a few pipelines may
//! never finish, hence [`STUCK`].
use crate::fx::{FxMap, FxSet};
use crate::{pipejob, VulkanBackend};
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant};

/// Why a pipeline cannot be used now (`build_pipeline`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum NotMade {
    /// Not made yet: the caller may try again.
    Being(Being),
    /// Not made and not going to be in this run: the reason (`pipe_failed` in live).
    Failed(String),
}

/// What a pipeline that is not made yet is waiting for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Being {
    /// Its shaders are translating in the background.
    Translating,
    /// Its rectangle geometry stage is being made.
    RectStage,
    /// Refused with the rectangle geometry stage: `build_pipeline` makes it again without.
    AgainWithoutRect,
    /// On a worker; a draw's wait for it was given up after [`STUCK`].
    OnWorker,
    /// Not waited for: given up before, or its translation job runs past [`STUCK`] (`stuck_draw`).
    Stuck,
    /// Compiling asynchronously in the background under `VKB_ASYNC_GFX_PSO=1`.
    AsyncCompiling,
}

impl std::fmt::Display for NotMade {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            NotMade::Failed(e) => e,
            NotMade::Being(Being::Translating) => "being made (shaders translating in the background)",
            NotMade::Being(Being::RectStage) => "being made (rectangle geometry stage)",
            NotMade::Being(Being::AgainWithoutRect) => "being made (again without the rectangle geometry stage)",
            NotMade::Being(Being::OnWorker) => "being made (pipeline on a worker, given up after 12 s)",
            NotMade::Being(Being::Stuck) => "given up as stuck (not waited for; drawn again once it is made)",
            NotMade::Being(Being::AsyncCompiling) => "compiling asynchronously in the background",
        })
    }
}

impl From<String> for NotMade {
    fn from(e: String) -> NotMade {
        NotMade::Failed(e)
    }
}

impl From<&str> for NotMade {
    fn from(e: &str) -> NotMade {
        NotMade::Failed(e.to_owned())
    }
}

/// `VKB_SHADER_OVERLAY=0`: no on-screen line while pipelines are waited for (the window keeps the
/// last frame shown). Draws wait either way. Default on.
/// Owner: cold-cache agent (greenfield/cold-cache, 2026-11-27; the overlay agent made it).
/// Reason: the user asked for the line to be switchable. Removal: once the user settles on it.
pub fn hold_on() -> bool {
    crate::envc!("VKB_SHADER_OVERLAY").map_or(true, |v| v != "0")
}

/// `VKB_ASYNC_GFX_PSO=1`: allow unrecorded non-screen graphics PSOs to compile
/// asynchronously in the background without stalling the render thread, while
/// keeping `screen_pass` graphics PSOs and all compute / cull-first shaders
/// synchronous (Issue #68).
pub(crate) fn async_gfx_pso_on() -> bool {
    crate::envc!("VKB_ASYNC_GFX_PSO").is_ok_and(|v| v == "1")
}

/// Returns true if a compute shader name is a visibility/culling pass that must
/// execute synchronously before downstream draws.
#[allow(dead_code)]
pub(crate) fn is_cull_first_compute(name: &str) -> bool {
    const PREFIXES: &[&str] = &["depthpyramid", "batchcull", "cs_visibility", "cullmaskpass"];
    let lower = name.to_ascii_lowercase();
    PREFIXES.iter().any(|p| lower.contains(p))
}

/// Returns true if a pipeline is a screen/composite/post-process graphics pass
/// (or non-graphics / unparsed) that must stay synchronous to avoid black frames.
pub(crate) fn is_screen_pass_gfx(info: &frame::objects::PipelineInfo) -> bool {
    let Some(g) = info.graphics.as_deref() else {
        return true;
    };
    g.inputs.is_empty() || (!g.depth_enable && g.depth_write_mask == 0 && g.rt_count == 1)
}

/// Returns true if `info` references a one-time LUT, tonemap, or decoration pass that must not
/// be deferred or dropped by async PSO pacing.
pub(crate) fn is_lut_or_decor_pass(info: &frame::objects::PipelineInfo) -> bool {
    const TAGS: &[&str] = &["lut", "tonemap", "decor"];
    info.shaders.iter().any(|(stage, _)| {
        let lower = stage.to_ascii_lowercase();
        TAGS.iter().any(|t| lower.contains(t))
    })
}

/// Whether `build_pipeline` may dispatch `info` asynchronously without waiting
/// when `VKB_ASYNC_GFX_PSO=1` (excludes compute, unparsed, LUT/tonemap/decor, and `screen_pass` PSOs).
pub(crate) fn allow_async_pso(info: &frame::objects::PipelineInfo) -> bool {
    async_gfx_pso_on()
        && info.graphics.is_some()
        && !is_screen_pass_gfx(info)
        && !is_lut_or_decor_pass(info)
}

/// How long the renderer waits for pipelines before the on-screen line is shown.
const OVERLAY_AFTER: Duration = Duration::from_millis(200);
/// How long the line stays over the title's frames after a wait that showed it.
const LINGER: Duration = Duration::from_millis(1500);
/// The line is shown again at most this often: about the display rate, so a long wait keeps the
/// window presenting (a present whose last blit is not done yet is skipped, `Presenter::show`).
const OVERLAY_EVERY: Duration = Duration::from_millis(16);
/// A draw's wait gives up (the draw is dropped, counted and noted) after this long: a hung
/// translator or driver, not a slow compile (a single pipeline takes seconds at most; verify r1).
pub(crate) const STUCK: Duration = Duration::from_secs(12);
/// A stuck pipeline's making is pushed on (without a wait) at most this often.
const PROBE_EVERY: Duration = Duration::from_millis(250);

#[derive(Default)]
pub struct Hold {
    /// The line is shown (`hold_on`).
    pub on: bool,
    /// The game window's presenter (moved here from `live::Live`: the line is shown from the
    /// backend's waits too).
    pub window: crate::present::Window,
    /// Pipelines a draw or dispatch asked for since the last frame shown.
    batch: FxSet<u64>,
    /// Draws and dispatches of this frame given up on (`STUCK`).
    dropped: u64,
    /// The first pipeline wait since the last frame shown.
    stall_began: Option<Instant>,
    /// The current draw's wait began (for `STUCK`).
    wait_began: Option<Instant>,
    last_line: Option<Instant>,
    /// (made or failed, all) of the earlier waits the line still counts ([`LINGER`]).
    tally: (usize, usize),
    /// The line stays over the title's frames until then ([`LINGER`]).
    line_until: Option<Instant>,
    /// Every worker at work (a wait since the last present, or the store's warm-up).
    busy: bool,
    /// Pipelines given up as stuck, and when each was last pushed on (`stuck_draw`).
    stuck: FxMap<u64, Instant>,
    /// Translation jobs found running past [`STUCK`], each said once (xlate.rs `job_stuck`).
    pub(crate) stuck_jobs: FxSet<String>,
    /// Draws and dispatches left out at once for a stuck pipeline, stuck pipelines made after all
    /// (since the start).
    stuck_stats: (u64, u64),
    /// Stalls (waits between two presents), draws given up, presents showing the line, time
    /// waited, the longest stall (since the start).
    pub stats: (u64, u64, u64, Duration, Duration),
}

impl Hold {
    pub fn new() -> Hold {
        Hold { on: hold_on(), ..Default::default() }
    }

    /// Whether pipeline `id` was given up as stuck and is not made yet.
    pub(crate) fn is_stuck(&self, id: u64) -> bool {
        self.stuck.contains_key(&id)
    }

    /// The title released object `id`.
    pub(crate) fn gone(&mut self, id: u64) {
        self.stuck.remove(&id);
    }
}

impl VulkanBackend {
    /// A draw or dispatch asked for pipeline `id` and it is not built: it joins the batch.
    pub(crate) fn hold_want(&mut self, id: u64) {
        if self.live {
            self.pipes.hold.batch.insert(id);
        }
    }

    /// A draw or dispatch was given up while its pipeline was being made (`STUCK`).
    pub(crate) fn hold_dropped(&mut self) {
        self.pipes.hold.dropped += 1;
    }

    /// A draw's or dispatch's pipeline was not made within what it may wait (`build_pipeline`): the
    /// draw is dropped (its frame not shown) and the pipeline is stuck from now on.
    pub(crate) fn gave_up(&mut self, id: u64) {
        self.pipes.hold.stuck.insert(id, Instant::now());
        self.hold_dropped();
    }

    /// Live: a draw or dispatch whose pipeline was given up as stuck: no wait (see the module text).
    pub(crate) fn stuck_draw(&mut self, id: u64) -> Result<(), NotMade> {
        self.collect_made(Duration::ZERO);
        let mut failed = self.pipes.pipe_failed.get(&id).cloned();
        if failed.is_none() && !self.pipes.built.contains_key(&id) && self.pipes.hold.stuck.get(&id).is_some_and(|t| t.elapsed() >= PROBE_EVERY) {
            self.pipes.hold.stuck.insert(id, Instant::now());
            // Without a wait: starts what can start now (made, or on a worker, is read below).
            if let Err(NotMade::Failed(e)) = self.build_pipeline_inner(id, false) {
                failed = Some(e);
            }
        }
        if self.pipes.built.contains_key(&id) {
            self.pipes.hold.stuck.remove(&id);
            self.pipes.hold.stuck_stats.1 += 1;
            return Ok(());
        }
        if let Some(e) = failed {
            // Its job ended with an error: a failed pipeline from here on, not a stuck one.
            self.pipes.hold.stuck.remove(&id);
            return Err(NotMade::Failed(e));
        }
        self.pipes.hold.stuck_stats.0 += 1;
        self.note("draw or dispatch left out at once: its pipeline was given up as stuck", || format!("{id:#x}"));
        Err(NotMade::Being(Being::Stuck))
    }

    /// (made or failed, all) of the batch.
    fn hold_counts(&self) -> (usize, usize) {
        let done = self.pipes.hold.batch.iter().filter(|id| self.pipes.built.contains_key(id) || self.pipes.pipe_failed.contains_key(id)).count();
        (done, self.pipes.hold.batch.len())
    }

    /// The line's text and numbers: the batch's plus those of the earlier waits it still counts.
    fn line_counts(&self) -> (String, usize, usize) {
        let (done, total) = self.hold_counts();
        let (done, total) = (done + self.pipes.hold.tally.0, total + self.pipes.hold.tally.1);
        (format!("Compiling shaders {done}/{total}"), done, total)
    }

    /// The line is still over the title's frames ([`LINGER`]).
    fn lingering(&self, now: Instant) -> bool {
        self.pipes.hold.line_until.is_some_and(|t| now < t)
    }

    /// Every worker at work (`busy`), or the play count.
    pub(crate) fn workers_busy(&mut self, busy: bool) {
        if self.pipes.hold.busy == busy {
            return;
        }
        self.pipes.hold.busy = busy;
        if let Some(w) = self.pipes.workers.as_ref() {
            w.set_active(if busy { w.all } else { pipejob::play_threads() });
        }
    }

    /// The renderer is waiting for pipelines (any wait: a draw's, an inline make): every worker
    /// works; the line goes on screen once the stall is long enough, again every [`OVERLAY_EVERY`].
    pub(crate) fn overlay_tick(&mut self) {
        if !self.live {
            return;
        }
        let now = Instant::now();
        let began = *self.pipes.hold.stall_began.get_or_insert(now);
        self.workers_busy(true);
        if !self.pipes.hold.on || (now - began < OVERLAY_AFTER && !self.lingering(now)) || self.pipes.hold.last_line.is_some_and(|t| now - t < OVERLAY_EVERY) {
            return;
        }
        self.pipes.hold.last_line = Some(now);
        let (text, done, total) = self.line_counts();
        let mut win = std::mem::take(&mut self.pipes.hold.window);
        // Presenter messages from here are rare (window changes); they go to stderr with the rest
        // of the backend's.
        if win.show(&self.d, &|f| self.queue_call(f), crate::present::Source::Overlay { text: &text, done, total }, &mut |s| eprintln!("{s}")) {
            self.pipes.hold.stats.2 += 1;
        }
        self.pipes.hold.window = win;
    }

    /// Shows the title's frame `src` (and optional `over` HUD/overlay plane) in the game window: whether it was shown.
    pub fn show_title(&mut self, src: ash::vk::Image, w: u32, h: u32, fmt: ash::vk::Format, over: Option<(ash::vk::Image, u32, u32, ash::vk::Format)>, log: &mut dyn FnMut(&str)) -> bool {
        let text = (self.pipes.hold.on && self.lingering(Instant::now())).then(|| self.line_counts());
        let line = text.as_ref().map(|(t, done, total)| (t.as_str(), *done, *total));
        let mut win = std::mem::take(&mut self.pipes.hold.window);
        let shown = win.show(&self.d, &|f| self.queue_call(f), crate::present::Source::Title { src, w, h, fmt, over, line }, log);
        self.pipes.hold.window = win;
        shown
    }

    /// The 5-second line's part on the waits.
    pub fn hold_report(&self) -> String {
        let (h, g, l, t, m) = self.pipes.hold.stats;
        let (left_out, healed) = self.pipes.hold.stuck_stats;
        let gfx = self.pipes.gpl.as_ref().map(|g| format!("; {}", g.upgrade_report())).unwrap_or_default();
        format!("pipeline waits: stalls {h} ({:.1} s, longest {:.1} s), given up {g}, presents showing the line {l}; pipelines stuck now {}, draws left out at once for them {left_out}, stuck pipelines made after all {healed}{gfx}", t.as_secs_f64(), m.as_secs_f64(), self.pipes.hold.stuck.len())
    }

    /// Whether the current draw's wait is past [`STUCK`] (then it is given up: counted, noted).
    fn wait_stuck(&mut self) -> bool {
        let began = *self.pipes.hold.wait_began.get_or_insert_with(Instant::now);
        if began.elapsed() < STUCK {
            return false;
        }
        self.pipes.pipe_stats.1 += 1;
        self.pipes.hold.stats.1 += 1;
        self.note("pipeline wait given up (60 s: the draw or dispatch is dropped, its frame not shown)", || format!("{:.0} s", began.elapsed().as_secs_f64()));
        true
    }

    /// The draw's wait is over (made, failed or given up).
    pub(crate) fn wait_over(&mut self) {
        self.pipes.hold.wait_began = None;
    }

    /// Live: waits for the next translation job to end (5 ms at most, then the caller looks
    /// again); false once the draw's wait is [`STUCK`].
    pub(crate) fn wait_translation(&mut self, what: &'static str) -> bool {
        if self.wait_stuck() {
            return false;
        }
        self.overlay_tick();
        let t0 = crate::tick::Tick::now();
        crate::xlate::wait(Duration::from_millis(5));
        self.pf(what, t0);
        true
    }

    /// Live: takes what the workers finished (all of it), and swaps in the optimized pipelines for
    /// fast-linked ones.
    pub(crate) fn collect_made(&mut self, timeout: Duration) {
        let Some(w) = self.pipes.workers.as_ref() else { return };
        // INVARIANT (#262): upgrades are taken before the results: a worker publishes a linked pipeline
        // before it queues its upgrade, so every upgrade held here has its pipeline taken by now.
        let upgraded = w.take_upgraded();
        for (id, n, r) in w.take(timeout) {
            match self.pipes.making.get(&id) {
                Some((m, _)) if *m == n => {
                    let (_, part) = self.pipes.making.remove(&id).unwrap();
                    if crate::shaderstore::is_warm_id(id) {
                        // The store's warm-up made it for the driver's caches only.
                        self.store_warm_made(id, r, part);
                        continue;
                    }
                    let _ = self.pipe_made(id, r, part);
                }
                // The object went (or was made again) meanwhile.
                _ => {
                    if let Ok(p) = r {
                        unsafe { self.d.dev.destroy_pipeline(p, None) };
                    }
                }
            }
        }
        for (id, n, r) in upgraded {
            self.pipe_upgraded(id, n, r);
        }
    }

    /// The optimized compile of fast-linked pipeline (`id`, request `n`) ended: swapped in for later
    /// draws, or let go if the object went or was made again.
    // INVARIANT (#262): the swap is a plain store by the renderer thread, which owns `built` (the
    // recording workers only borrow it, and not across this call): no lock, no wait. Command buffers
    // and tapes may still hold the linked handle, so it is retired until the backend is dropped, at
    // most once per built pipeline. Both pipelines have the same layout and dynamic state.
    fn pipe_upgraded(&mut self, id: u64, n: u64, r: Result<ash::vk::Pipeline, String>) {
        let Some(gpl) = self.pipes.gpl.clone() else { return };
        match r {
            Ok(optimized) => {
                let slot = self.pipes.built.get_mut(&id).map(|p| (p.n, &mut p.pipeline));
                match swap_in(slot, n, optimized) {
                    Ok(linked) => {
                        self.pipes.retired_linked.push(linked);
                        gpl.swapped.fetch_add(1, Relaxed);
                    }
                    // Never bound: nothing can hold it.
                    Err(unused) => unsafe { self.d.dev.destroy_pipeline(unused, None) },
                }
            }
            Err(e) => {
                gpl.upgrade_failed.fetch_add(1, Relaxed);
                self.note("optimized pipeline not made (the fast-linked one stays)", || format!("{id:#x}: {e}"));
            }
        }
    }

    /// Live: waits for `id` until it is made (or failed, or [`STUCK`]); nothing is dropped.
    pub(crate) fn wait_made(&mut self, id: u64) -> Result<(), NotMade> {
        loop {
            self.collect_made(Duration::ZERO);
            if self.pipes.built.contains_key(&id) {
                return Ok(());
            }
            if let Some(e) = self.pipes.pipe_failed.get(&id) {
                return Err(NotMade::Failed(e.clone()));
            }
            if !self.pipes.making.contains_key(&id) {
                // Refused with the rectangle geometry stage (`pipe_made`): `build_pipeline` makes
                // it again without.
                return Err(NotMade::Being(Being::AgainWithoutRect));
            }
            if self.wait_stuck() {
                return Err(NotMade::Being(Being::OnWorker));
            }
            self.overlay_tick();
            let t0 = crate::tick::Tick::now();
            self.collect_made(Duration::from_millis(5));
            self.pf("wait: pipeline being made", t0);
        }
    }

    /// Live, at each present: whether the frame is shown (not when a draw was given up); the
    /// stall's numbers; finished pipelines taken; the store's and the title's warm-ups started;
    /// the workers back to the play count once neither waits nor warms; the pipeline cache saved
    /// now and then (on a thread) when new pipelines were made.
    ///
    /// INVARIANT (#144, #150, #193): Present-time warm-up must stay strictly bounded per frame and
    /// share cached descriptor/pipeline layouts rather than creating/destroying samplers or running
    /// unbounded teardown on `vkback-live`.
    pub fn pipelines_at_present(&mut self, log: &mut dyn FnMut(&str)) -> bool {
        let dropped = std::mem::take(&mut self.pipes.hold.dropped);
        if let Some(began) = self.pipes.hold.stall_began.take() {
            let stalled = began.elapsed();
            self.pipes.hold.stats.0 += 1;
            self.pipes.hold.stats.3 += stalled;
            self.pipes.hold.stats.4 = self.pipes.hold.stats.4.max(stalled);
            if self.pipes.hold.last_line.is_some() {
                let (done, total) = self.hold_counts();
                log(&format!("vkback live: waited {:.2} s for pipelines before this present ({done}/{total} of the frame's made; {dropped} draws given up)", stalled.as_secs_f64()));
            }
        }
        // The line lingers after a wait that showed it; a wait while it lingers adds to it.
        let now = Instant::now();
        if self.pipes.hold.last_line.is_some() || (self.lingering(now) && !self.pipes.hold.batch.is_empty()) {
            let (done, total) = self.hold_counts();
            self.pipes.hold.tally = (self.pipes.hold.tally.0 + done, self.pipes.hold.tally.1 + total);
            self.pipes.hold.line_until = Some(now + LINGER);
        } else if !self.lingering(now) {
            self.pipes.hold.tally = (0, 0);
            self.pipes.hold.line_until = None;
        }
        self.pipes.hold.batch.clear();
        self.pipes.hold.last_line = None;
        self.res.frame_no += 1;
        if self.live && self.res.frame_no.is_multiple_of(4) {
            let t0 = crate::tick::Tick::now();
            self.rtas_maintain_at_present();
            self.pf("rtas: maintain at present", t0);
            self.let_go_idle();
            self.source_sweep();
        }
        self.collect_made(Duration::ZERO);
        if self.live {
            let t0 = crate::tick::Tick::now();
            let store_busy = self.store_warm_step();
            self.pf("warm: store step (starting recorded pipelines)", t0);
            let t0 = crate::tick::Tick::now();
            self.warm_step();
            self.workers_busy(store_busy);
            self.pf("warm: step (starting listed pipelines)", t0);
        }
        // Optimized pipelines swapped in are new in the cache too.
        let swapped = self.pipes.gpl.as_ref().map_or(0, |g| g.swapped.load(Relaxed)) as usize;
        let n = self.pipes.built.len() + self.sstore.made as usize + swapped;
        if n > self.pipes.pcache_saved.1 && self.pipes.pcache_saved.0.elapsed().as_secs() >= 30 {
            self.pipes.pcache_saved = (Instant::now(), n);
            if let Some(path) = self.pipes.pcache_path.clone().filter(|_| self.pipes.pcache_off.is_none()) {
                let (dev, cache) = (self.d.dev.clone(), self.pipes.pcache);
                let _ = std::thread::Builder::new().name("vkback-pcache".into()).spawn(move || {
                    let _ = pipejob::save_cache(&dev, cache, &path);
                });
            }
        }
        dropped == 0
    }
}

impl VulkanBackend {
    /// The workers were just made: all at work if the renderer is waiting or warming.
    pub(crate) fn hold_workers_made(&mut self) {
        if self.pipes.hold.busy
            && let Some(w) = self.pipes.workers.as_ref() {
                w.set_active(w.all);
            }
    }

    /// Finalizes a `build_pipeline` attempt: skips `gave_up` when an async
    /// non-screen graphics PSO (`!wait`) is still compiling in the background.
    pub(crate) fn finish_build_pipeline(
        &mut self,
        id: u64,
        wait: bool,
        r: Result<(), NotMade>,
    ) -> Result<(), NotMade> {
        if !wait {
            if r.is_ok() && self.pipes.built.contains_key(&id) {
                return Ok(());
            }
            if r.is_ok() || matches!(r, Err(NotMade::Being(_))) {
                return Err(NotMade::Being(Being::AsyncCompiling));
            }
            return r;
        }
        if let Err(NotMade::Being(_)) = r {
            self.gave_up(id);
        }
        r
    }
}

/// Puts `new` in the slot of request `n`: the handle it replaced, or `new` back when the slot is
/// gone or holds another request's pipeline.
fn swap_in(slot: Option<(u64, &mut ash::vk::Pipeline)>, n: u64, new: ash::vk::Pipeline) -> Result<ash::vk::Pipeline, ash::vk::Pipeline> {
    match slot {
        Some((held, pipeline)) if held == n => Ok(std::mem::replace(pipeline, new)),
        _ => Err(new),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::gfx::{GraphicsState, InputElement, RtBlend};
    use frame::objects::PipelineInfo;

    fn sample_gfx_state(inputs: usize, depth_enable: bool, depth_write_mask: u32, rt_count: u32) -> GraphicsState {
        let zero_blend = RtBlend {
            blend_enable: false,
            logic_enable: false,
            src: 0,
            dst: 0,
            op: 0,
            src_alpha: 0,
            dst_alpha: 0,
            op_alpha: 0,
            logic_op: 0,
            write_mask: 0xf,
        };
        GraphicsState {
            alpha_to_coverage: false,
            independent_blend: false,
            blend: [zero_blend; 8],
            sample_mask: u32::MAX,
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_bias: 0.0,
            depth_clip: true,
            multisample: false,
            aa_lines: false,
            forced_samples: 0,
            conservative: 0,
            depth_enable,
            depth_write_mask,
            depth_func: 4,
            depth_bounds: false,
            stencil_enable: false,
            stencil_read_mask: 0,
            stencil_write_mask: 0,
            stencil_faces: [[0; 4]; 2],
            inputs: (0..inputs)
                .map(|idx| InputElement {
                    name: format!("ATTR{idx}"),
                    semantic_index: idx as u32,
                    format: 6,
                    slot: 0,
                    offset: (idx as u32) * 12,
                    class: 0,
                    step_rate: 0,
                })
                .collect(),
            strip_cut: 0,
            topology: 3,
            rt_formats: [28; 8],
            rt_count,
            depth_format: if depth_enable { 45 } else { 0 },
            host_rt_formats: [28; 8],
            host_depth_format: if depth_enable { 45 } else { 0 },
            samples: 1,
            sample_quality: 0,
        }
    }

    #[test]
    fn cull_first_compute_and_screen_pass_classification() {
        assert!(is_cull_first_compute("CS_Visibility_Main"));
        assert!(is_cull_first_compute("DepthPyramidBuild"));
        assert!(is_cull_first_compute("BatchCullCS"));
        assert!(is_cull_first_compute("CullMaskPass"));
        assert!(!is_cull_first_compute("ShadowCompositeCS"));

        let compute_pipe = PipelineInfo { shaders: vec![], graphics: None, graphics_bad: false };
        assert!(is_screen_pass_gfx(&compute_pipe));

        let fullscreen_pipe = PipelineInfo {
            shaders: vec![],
            graphics: Some(Box::new(sample_gfx_state(0, false, 0, 1))),
            graphics_bad: false,
        };
        assert!(is_screen_pass_gfx(&fullscreen_pipe));

        let composite_no_depth = PipelineInfo {
            shaders: vec![],
            graphics: Some(Box::new(sample_gfx_state(2, false, 0, 1))),
            graphics_bad: false,
        };
        assert!(is_screen_pass_gfx(&composite_no_depth));

        let world_mesh_pipe = PipelineInfo {
            shaders: vec![],
            graphics: Some(Box::new(sample_gfx_state(3, true, 1, 4))),
            graphics_bad: false,
        };
        assert!(!is_screen_pass_gfx(&world_mesh_pipe));
        assert!(!is_lut_or_decor_pass(&world_mesh_pipe));

        let lut_pipe = PipelineInfo {
            shaders: vec![("ps_TonemapLUT".into(), 1)],
            graphics: Some(Box::new(sample_gfx_state(3, true, 1, 4))),
            graphics_bad: false,
        };
        assert!(is_lut_or_decor_pass(&lut_pipe));
        assert_eq!(NotMade::Being(Being::AsyncCompiling).to_string(), "compiling asynchronously in the background");
    }

    /// #262: an upgrade replaces only the pipeline of the request it was compiled from.
    #[test]
    fn an_optimized_pipeline_replaces_only_its_own_request() {
        use ash::vk::{Handle, Pipeline};
        let (linked, optimized) = (Pipeline::from_raw(1), Pipeline::from_raw(2));
        let mut held = linked;
        assert_eq!(swap_in(Some((7, &mut held)), 8, optimized), Err(optimized), "object made again meanwhile");
        assert_eq!(held, linked);
        assert_eq!(swap_in(None, 7, optimized), Err(optimized), "object gone");
        assert_eq!(swap_in(Some((7, &mut held)), 7, optimized), Ok(linked));
        assert_eq!(held, optimized);
    }

    /// Audit A26 (rule 3): what the renderer does with a pipeline that is not made hangs on
    /// [`NotMade`], not on the wording of a message.
    #[test]
    fn no_control_flow_on_message_text() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let needle = ["starts_with(\"being", " made"].concat();
        let mut files = vec![];
        let mut dirs = vec![src];
        while let Some(d) = dirs.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    dirs.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    files.push(p);
                }
            }
        }
        assert!(files.len() > 40, "sources not found");
        for f in files {
            let text = std::fs::read_to_string(&f).unwrap();
            assert!(!text.contains(&needle), "{}: matches a pipeline's state by its message text", f.display());
        }
    }

    #[test]
    fn a_plain_error_is_a_failure_and_reads_as_before() {
        let e: NotMade = format!("vertex {}: translate-dir: no", "00aa").into();
        assert_eq!(e, NotMade::Failed("vertex 00aa: translate-dir: no".into()));
        assert_eq!(e.to_string(), "vertex 00aa: translate-dir: no");
        assert_eq!(NotMade::from("pipeline object unknown").to_string(), "pipeline object unknown");
        assert_eq!(NotMade::Being(Being::Translating).to_string(), "being made (shaders translating in the background)");
    }
}
