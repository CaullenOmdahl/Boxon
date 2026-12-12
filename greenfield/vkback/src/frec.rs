//! Frame flight recorder (2026-11-29): one `frec` line per title present in the latency
//! trace (`VKB_LAT`, lat.rs), so that every frame of a run can be ranked and its slow ones explained
//! offline (`greenfield/tools/frec/frames.py`). Every frame gets a record rather than only frames past
//! a threshold kept in a ring: the goal is counted over all frames, a record costs ~0.3 KB, and the
//! offline pick needs no threshold chosen in advance.
//!
//! A frame here is the stretch from one renderer present step to the next (the record of present `n`
//! covers the work since present `n - 1`'s record, including the end of that present step). What
//! goes in it:
//! - the renderer's profile (`VulkanBackend::pf`) labels that moved, dictionary-coded: a `frlabel <id>
//!   <text>` line the first time a label shows, then `id:us:count:own_us` per frame (`own_us`: the
//!   label's time without the labels inside it, `lat::Label::own`, so groups of labels add up);
//! - the renderer's busy time (`Live::busy_us`) and its thread's CPU time (`rcpu`, us);
//! - counters other threads bump with one relaxed atomic add ([`add`]): pipelines made and their time
//!   (pipejob.rs, any thread), translation jobs and their time (xlate.rs pool threads), title bytes
//!   received (vkback-unix's call thread);
//! - the PE side's note for the same title present ([`pe_frame`], `OP_LIVE_FRAME`): title heap-sync
//!   time, the title thread's wall time between presents (its CPU time comes from schedsamp.py, by the thread id `ttid`), DirectStorage requests and bytes, and (#231) what the title's mapping calls cost: `mapus`, `maplockus`, `mapwrus`, `remapus`, `dsus` (`PE_WORDS`). Tied by the
//!   title's present number (the PE side counts Present calls as the renderer does).
//!
//! GPU time per frame is not here: the trace's `gpu`/`gpuend` pairs per submission already give it,
//! and with `execd` a split by the frame's Execute calls.
//!
//! Hot threads only add to atomics; the renderer formats one line per present into lat's buffer,
//! which lat's own writer thread writes (rule 31). On whenever `VKB_LAT` is (every scripted run).
//!
//! `VKB_FREC_ARM=<from_s>,<to_s>[,<min_ms>]` (debug): gpuprof (gpuprof.rs) on every frame whose
//! present step comes between `from_s` and `to_s` seconds after the first present; the report of a
//! profiled frame is logged only when that frame took at least `min_ms` (default 0). The profiled
//! frames run serialised (gpuprof's marks), so their times are upper bounds. Owner: frec (frame
//! latency spikes). Remove when every streamed frame is under 33.3 ms.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Counters other threads bump ([`add`]).
#[derive(Clone, Copy)]
pub enum C {
    /// Pipelines made (`pipejob::make`, any thread), and their microseconds.
    PipeN,
    PipeUs,
    /// Keyed translation jobs finished (xlate.rs pool), and their microseconds.
    XlateN,
    XlateUs,
    /// Title event bytes received (vkback-unix `live_events`).
    RecvBytes,
}

/// Names in the record, in [`C`] order.
const NAMES: [&str; 5] = ["pipe", "pipeus", "xl", "xlus", "recv"];
static CNT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[inline]
pub fn add(c: C, v: u64) {
    CNT[c as usize].fetch_add(v, Relaxed);
}

/// Words of a PE frame note (`OP_LIVE_FRAME` a1..a5 split into the low and high halves frame_note.rs
/// `note_pack` puts in each, and the Linux id of the title's presenting thread). `pexl`: shader
/// translations that missed the PE side's cache (fresh shader work: the frame is exempt from the goal,
/// frames.py). `mapus`: the title's mapping calls (`XMemMapPhysicalPages` / `...Scatter`) from entry to
/// return; `maplockus`: its wait for the mapping lock (`PHYSICAL`, any holder); `mapwrus`: its wait for the
/// change of mapping (`title_memory_remapping`); `remapus`: how long the GPU's page-mapping copies held the
/// mapping lock; `dsus`: time in the title's DirectStorage entry points (#231).
pub const PE_WORDS: usize = 11;
/// Names of the PE words in the record.
const PE_NAMES: [&str; PE_WORDS] =
    ["tframeus", "hsyncus", "dsreq", "dskb", "pexl", "ttid", "mapus", "maplockus", "mapwrus", "remapus", "dsus"];
const PE_RING: usize = 64;
/// (frame, words) by frame % PE_RING: written by the PE side's call thread, read by the renderer.
/// The frame word is stored last (Release) and checked again after the read, so a torn read is
/// dropped, never reported as another frame's.
static PE: [[AtomicU64; PE_WORDS + 1]; PE_RING] = [const { [const { AtomicU64::new(0) }; PE_WORDS + 1] }; PE_RING];

/// Packing of the frame note's words: one definition for both sides (greenfield/wine/frame_note.rs).
pub mod note {
    include!("../../wine/frame_note.rs");
}

/// The words of a PE frame note as `OP_LIVE_FRAME` carries them (`a1..a5`, each packing two counters,
/// [`note::note_pack`]) and the title thread's id, in [`PE_NAMES`] order: the five low halves, the id, then
/// the five high halves.
pub fn pe_words(a: [u64; 5], tid: u64) -> [u64; PE_WORDS] {
    let (lo, hi): (Vec<u64>, Vec<u64>) = a.iter().map(|&w| note::note_unpack(w)).unzip();
    let mut w = [0; PE_WORDS];
    w[..5].copy_from_slice(&lo);
    w[5] = tid;
    w[6..].copy_from_slice(&hi);
    w
}

/// The PE side's note of title present `frame`.
pub fn pe_frame(frame: u64, w: [u64; PE_WORDS]) {
    let s = &PE[(frame as usize) % PE_RING];
    s[0].store(0, std::sync::atomic::Ordering::Release);
    for (i, v) in w.iter().enumerate() {
        s[i + 1].store(*v, Relaxed);
    }
    s[0].store(frame, std::sync::atomic::Ordering::Release);
}

fn pe_take(frame: u64) -> Option<[u64; PE_WORDS]> {
    let s = &PE[(frame as usize) % PE_RING];
    if s[0].load(std::sync::atomic::Ordering::Acquire) != frame {
        return None;
    }
    let mut w = [0; PE_WORDS];
    for (i, v) in w.iter_mut().enumerate() {
        *v = s[i + 1].load(Relaxed);
    }
    (s[0].load(std::sync::atomic::Ordering::Acquire) == frame).then_some(w)
}

/// The renderer's side: last values and the label dictionary.
#[derive(Default)]
pub struct Rec {
    last_prof: crate::lat::Snap,
    last_cnt: [u64; 5],
    last_busy: u64,
    last_cpu: u64,
    last_at: u64,
    first_at: u64,
    labels: Vec<&'static str>,
    arm: Option<(f64, f64, f64)>,
    /// gpuprof runs for the current frame because of the window.
    pub profiling: bool,
}

/// What the present step does with gpuprof after [`Rec::at_present`].
pub struct Arm {
    /// Start gpuprof for the coming frame.
    pub start: bool,
    /// The frame just ended was profiled: log its report only if this is set.
    pub keep_report: bool,
}

impl Rec {
    pub fn new() -> Rec {
        let arm = crate::envc!("VKB_FREC_ARM").ok().and_then(|v| {
            let p: Vec<f64> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (p.len() >= 2).then(|| (p[0], p[1], p.get(2).copied().unwrap_or(0.0)))
        });
        Rec { arm, ..Default::default() }
    }

    /// The profile was cleared (`prof_report`): the next delta starts from nothing.
    pub fn prof_cleared(&mut self) {
        self.last_prof.clear();
    }

    /// The record of present `n` (renderer thread, at the start of its present step).
    pub fn at_present(&mut self, n: u64, busy_us: u64, prof: crate::lat::Snap) -> Arm {
        let now = crate::lat::now_ns();
        if self.first_at == 0 {
            self.first_at = now;
        }
        let frame_ms = if self.last_at == 0 { 0.0 } else { (now - self.last_at) as f64 / 1e6 };
        let was_profiling = self.profiling;
        let mut arm = Arm { start: false, keep_report: false };
        if let Some((from, to, min)) = self.arm {
            let s = (now - self.first_at) as f64 / 1e9;
            arm.keep_report = was_profiling && frame_ms >= min;
            arm.start = s >= from && s < to;
        }
        self.profiling = arm.start;
        self.last_at = now;
        if !crate::lat::on() {
            self.last_prof = prof;
            return arm;
        }
        use std::fmt::Write;
        // The renderer thread's own CPU time (one clock read; every other thread's is sampled from
        // outside, greenfield/tools/frec/schedsamp.py).
        let cpu = thread_cpu_us();
        let mut line = format!("{n} busy={} rcpu={}", busy_us.saturating_sub(self.last_busy), cpu.saturating_sub(self.last_cpu));
        self.last_busy = busy_us;
        self.last_cpu = cpu;
        if was_profiling {
            line.push_str(" prof=1");
        }
        for (i, c) in CNT.iter().enumerate() {
            let v = c.load(Relaxed);
            let d = v.wrapping_sub(self.last_cnt[i]);
            self.last_cnt[i] = v;
            if d != 0 {
                let _ = write!(line, " {}={d}", NAMES[i]);
            }
        }
        if let Some(w) = pe_take(n) {
            for (k, v) in PE_NAMES.iter().zip(w) {
                let _ = write!(line, " {k}={v}");
            }
        }
        line.push_str(" |");
        for &crate::lat::Label { k, t, n: cnt, own } in &prof {
            let (t0, n0, own0) = self.last_prof.iter().find(|e| std::ptr::eq(e.k, k)).map_or((std::time::Duration::ZERO, 0, std::time::Duration::ZERO), |e| (e.t, e.n, e.own));
            if cnt <= n0 {
                continue;
            }
            let id = match self.labels.iter().position(|l| std::ptr::eq(*l, k)) {
                Some(i) => i,
                None => {
                    self.labels.push(k);
                    crate::lat::ev_text("frlabel", &format!("{} {k}", self.labels.len() - 1));
                    self.labels.len() - 1
                }
            };
            let _ = write!(line, " {id}:{}:{}:{}", t.saturating_sub(t0).as_micros(), cnt - n0, own.saturating_sub(own0).as_micros());
        }
        self.last_prof = prof;
        crate::lat::ev_text("frec", &line);
        arm
    }
}

fn thread_cpu_us() -> u64 {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        ts.tv_sec as u64 * 1_000_000 + ts.tv_nsec as u64 / 1000
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
        let (mut cr, mut ex, mut k, mut u): (FILETIME, FILETIME, FILETIME, FILETIME) = unsafe { std::mem::zeroed() };
        if unsafe { GetThreadTimes(GetCurrentThread(), &mut cr, &mut ex, &mut k, &mut u) } == 0 {
            return 0;
        }
        let ft = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
        (ft(k) + ft(u)) / 10
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pe_notes_are_found_by_frame_only() {
        pe_frame(70, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        assert_eq!(pe_take(70), Some([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]));
        assert_eq!(pe_take(70 + PE_RING as u64), None);
        assert_eq!(pe_take(71), None);
    }

    #[test]
    fn the_window_arms_and_keeps_only_slow_reports() {
        let mut r = Rec { arm: Some((0.0, 1000.0, 1e9)), ..Default::default() };
        let a = r.at_present(1, 0, vec![]);
        assert!(a.start && !a.keep_report);
        let a = r.at_present(2, 0, vec![]);
        // Frame 1 was profiled but took far less than the minimum: its report is dropped.
        assert!(a.start && !a.keep_report);
        let mut r = Rec { arm: Some((0.0, 1000.0, 0.0)), ..Default::default() };
        r.at_present(1, 0, vec![]);
        assert!(r.at_present(2, 0, vec![]).keep_report);
    }

    /// #231: the five counters of the frame note ride in the high halves of the five old words; each
    /// half comes back as it went in, and a counter past 32 bits saturates instead of spilling.
    #[test]
    fn pe_note_words_round_trip_through_their_halves() {
        let old = [170_000, 4_300, 2_891, 41_000, 3];
        let new = [184_000, 60_000, 12, 22_300, 900];
        let a: [u64; 5] = std::array::from_fn(|i| note::note_pack(old[i], new[i]));
        let w = pe_words(a, 4242);
        assert_eq!(&w[..5], &old);
        assert_eq!(w[5], 4242);
        assert_eq!(&w[6..], &new);
        assert_eq!(PE_NAMES[5], "ttid");
        assert_eq!(&PE_NAMES[6..], ["mapus", "maplockus", "mapwrus", "remapus", "dsus"]);
        // Saturation: neither half can disturb the other.
        let big = note::note_pack(u64::MAX, 7);
        assert_eq!(note::note_unpack(big), (u32::MAX as u64, 7));
        let big = note::note_pack(5, u64::MAX);
        assert_eq!(note::note_unpack(big), (5, u32::MAX as u64));
        // And through the ring, as the renderer reads it.
        pe_frame(9001, w);
        assert_eq!(pe_take(9001), Some(w));
        assert_eq!(pe_take(9002), None);
    }
}
