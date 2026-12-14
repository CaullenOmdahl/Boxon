//! The impulse-response probe (#219, U27): one log line per distinct convolution stream
//! descriptor that lets a single live run judge the IR layout, and one line per guard that stops
//! a stream from convolving.
//!
//! Ownership and threading: pure functions plus a process-wide [`Probe`] behind a mutex, used by
//! `XDspActivate` on the title's audio thread, once per stream activation (never per block). The
//! summary scans the IR once, and only for a descriptor not logged before; the descriptor is the
//! dedup key, so a title that activates many identical streams pays for one scan and one line.
//!
//! What the line tells a reader. The guest's IR floats are either the packed spectrum of
//! `2N`-sample partitions (`N` taps then `N` zeros; [`IrLayout::Spectrum`], the default) or plain
//! taps ([`IrLayout::Time`]). Two measures separate them in one run:
//! * **zero-pad leak** (`pad_leak_db`): inverse-transform sampled partitions as spectra; if they
//!   are spectra the last `N` samples are the zero padding, so their energy relative to the whole
//!   is at the float noise floor (below `-60 dB`); data that is not a spectrum puts about half its
//!   energy there (`-3 dB`). Scale-invariant, so a quiet IR does not fool it.
//! * **energy envelope** (`env_*_db`): partition energies in dB relative to the loudest, sampled
//!   at up to 8 points, first to last. A room tail decays: loudest early, `-20 dB` or more by the
//!   end. `env_spectrum_db` reads partitions as `2N`-float spectra (energy by Parseval, no FFT),
//!   `env_time_db` as `N`-float runs of taps.
//!
//! A misread pointer or stride shows as `non_finite > 0`, a flat or rising envelope, a pad leak
//! near `-3 dB` under `layout=spectrum` with no decaying `env_time_db`, absurd peaks, or zero
//! energy. [`LayoutHint`] condenses this; the numbers stay in the line.
//!
//! No title data is printed beyond its own float values and sizes (asset policy, Rule 1).

use std::fmt::Write;
use std::sync::Mutex;

use super::conv::{IrLayout, has_footer_partition};
use super::fft::{RealFft, unpack};

/// Distinct descriptors (and guard reasons) logged per process at most.
pub const MAX_LINES: usize = 8;
/// IR floats shown at each end of a channel.
const EDGE: usize = 4;
/// Envelope points shown.
const ENV_POINTS: usize = 8;
/// Partitions inverse-transformed for the pad-leak measure, per channel.
/// Pad leak at or under this is a spectrum of zero-padded blocks (float noise is near `-100`).
const SPECTRUM_LEAK_DB: f64 = -60.0;
/// An envelope decays when its tail is at least this far under its peak.
const DECAY_DB: f64 = -20.0;

/// A stream descriptor as the probe keys it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Desc {
    pub kind: u32,
    pub options: u32,
    pub frames: u32,
    pub channels: u32,
    pub ir_floats: u32,
}

/// Which IR layout the numbers favour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutHint {
    /// Partitions are zero-padded spectra and the energy decays.
    Spectrum,
    /// The floats are taps that decay, and they are not spectra.
    Time,
    /// Neither reading gives a plausible reverb: a misread pointer or stride, or garbage (also
    /// non-finite floats and an all-zero IR).
    Neither,
    /// Too short to say (fewer than 4 partitions in the reading the leak points at).
    Inconclusive,
}

impl LayoutHint {
    fn name(self) -> &'static str {
        match self {
            Self::Spectrum => "spectrum",
            Self::Time => "time",
            Self::Neither => "neither",
            Self::Inconclusive => "inconclusive",
        }
    }
}

/// What the IR floats look like, per IR channel and overall.
#[derive(Clone, Debug, PartialEq)]
pub struct IrSummary {
    pub ir_floats: usize,
    pub ir_channels: usize,
    pub floats_per_channel: usize,
    /// Floats left over when the IR does not split evenly into channels.
    pub uneven: usize,
    pub non_finite: usize,
    pub channels: Vec<ChannelStats>,
    /// Partition energy in dB relative to the loudest, `N`-float runs of taps (channel 0).
    pub env_time_db: Vec<Option<i32>>,
    /// The same for `2N`-float spectra (channel 0), by Parseval.
    pub env_spectrum_db: Vec<Option<i32>>,
    /// Whole `2N`-float audio partitions per channel, and floats a spectrum read drops at the end.
    pub spectrum_partitions: usize,
    pub spectrum_dropped: usize,
    /// Whether Scarlett's trailing `0xfffface1` metadata partition was present and stripped.
    pub footer_magic: bool,
    /// Worst (highest) zero-pad / sliding-overlap leak (dB) over the sampled partitions; `None`
    /// when there is no partition or no energy to measure.
    pub pad_leak_db: Option<f64>,
    pub hint: LayoutHint,
}

/// One IR channel's floats.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelStats {
    pub first: Vec<f32>,
    pub last: Vec<f32>,
    pub peak_abs: f32,
    pub peak_index: usize,
    /// Sum of squares of the finite floats.
    pub energy: f64,
}

fn channel_stats(src: &[f32]) -> ChannelStats {
    let mut peak = (0.0f32, 0usize);
    let mut energy = 0.0f64;
    for (i, &v) in src.iter().enumerate() {
        if v.is_finite() {
            energy += f64::from(v) * f64::from(v);
            if v.abs() > peak.0 {
                peak = (v.abs(), i);
            }
        }
    }
    ChannelStats {
        first: src.iter().take(EDGE).copied().collect(),
        last: src[src.len().saturating_sub(EDGE)..].to_vec(),
        peak_abs: peak.0,
        peak_index: peak.1,
        energy,
    }
}

/// Energy of a `2N`-float packed spectrum `[X0.re, X(N).re, X1.re, X1.im, ...]` as the time
/// signal it transforms to (Parseval for the unscaled forward real FFT of `2N` samples).
pub fn spectrum_energy(packed: &[f32]) -> f64 {
    let sq = |v: &f32| {
        let v = if v.is_finite() { f64::from(*v) } else { 0.0 };
        v * v
    };
    let edges: f64 = packed.iter().take(2).map(sq).sum();
    let rest: f64 = packed.iter().skip(2).map(sq).sum();
    (edges + 2.0 * rest) / packed.len().max(1) as f64
}

fn time_energy(taps: &[f32]) -> f64 {
    taps.iter()
        .filter(|v| v.is_finite())
        .map(|&v| f64::from(v) * f64::from(v))
        .sum()
}

/// `count` indices spread evenly over `0..len`, first and last included, without repeats.
fn spread(len: usize, count: usize) -> Vec<usize> {
    if len == 0 {
        return Vec::new();
    }
    let count = count.min(len);
    let mut v: Vec<usize> = (0..count)
        .map(|i| {
            if count == 1 {
                0
            } else {
                i * (len - 1) / (count - 1)
            }
        })
        .collect();
    v.dedup();
    v
}

/// Energies at `points` of `energies`, in dB relative to the loudest of all of them.
fn envelope(energies: &[f64]) -> Vec<Option<i32>> {
    let max = energies.iter().copied().fold(0.0f64, f64::max);
    spread(energies.len(), ENV_POINTS)
        .into_iter()
        .map(|i| {
            (max > 0.0 && energies[i] > 0.0)
                .then(|| (10.0 * (energies[i] / max).log10()).round() as i32)
        })
        .collect()
}

/// Whether an energy list is a decaying tail: loudest in its first quarter and at least
/// [`DECAY_DB`] down by the mean of its last quarter. Needs 4 partitions.
fn decays(energies: &[f64]) -> bool {
    let n = energies.len();
    let max = energies.iter().copied().fold(0.0f64, f64::max);
    if n < 4 || max <= 0.0 {
        return false;
    }
    let peak = energies.iter().position(|&e| e == max).unwrap_or(0);
    let tail = &energies[n - n.div_ceil(4)..];
    let mean = tail.iter().sum::<f64>() / tail.len() as f64;
    peak < n.div_ceil(4) && (mean <= 0.0 || 10.0 * (mean / max).log10() <= DECAY_DB)
}

/// Decodes partition `p` of `src` (length `l = 2N`) into time domain `out`.
fn decode_partition(
    fft: &RealFft,
    src: &[f32],
    p: usize,
    re: &mut [f32],
    im: &mut [f32],
    window: &mut [f32],
    out: &mut [f32],
) {
    let l = fft.size();
    window.copy_from_slice(&src[p * l..(p + 1) * l]);
    window
        .iter_mut()
        .filter(|v| !v.is_finite())
        .for_each(|v| *v = 0.0);
    unpack(window, re, im);
    fft.inverse_unscaled(re, im, out);
}

/// The worst sliding-IR invariant leak (dB) of one channel read as `2N`-float spectra:
/// - partition `0` must be zero-padded in its first half `[0..N]` (`[zeros(N), h[0..N]]`);
/// - partition `1` (when present and non-silent, before late-partition band truncation) must match
///   partition `0`'s second half in its first half (`time(1)[0..N] == time(0)[N..2N]`).
///
/// Returns `None` when nothing could be measured.
fn pad_leak(fft: &RealFft, src: &[f32], parts: usize) -> Option<f64> {
    if parts == 0 {
        return None;
    }
    let l = fft.size();
    let n = l / 2;
    let (mut re, mut im) = (vec![0.0; fft.bins()], vec![0.0; fft.bins()]);
    let (mut window, mut time, mut prev) = (vec![0.0; l], vec![0.0; l], vec![0.0; l]);
    let mut worst: Option<f64> = None;
    decode_partition(fft, src, 0, &mut re, &mut im, &mut window, &mut prev);
    let (head, tail) = (time_energy(&prev[..n]), time_energy(&prev[n..]));
    if head + tail > 0.0 {
        let db = 10.0 * (head / (head + tail)).max(1e-30).log10();
        worst = Some(db);
    }
    if parts >= 2 {
        decode_partition(fft, src, 1, &mut re, &mut im, &mut window, &mut time);
        let (mut diff_e, mut ref_e) = (0.0f64, 0.0f64);
        for i in 0..n {
            let d = f64::from(time[i]) - f64::from(prev[n + i]);
            diff_e += d * d;
            ref_e += f64::from(time[i]) * f64::from(time[i])
                + f64::from(prev[n + i]) * f64::from(prev[n + i]);
        }
        if ref_e > 0.0 {
            let db = 10.0 * (diff_e / ref_e).max(1e-30).log10();
            worst = Some(worst.map_or(db, |w| w.max(db)));
        }
    }
    worst
}

/// Summarises an IR of `floats` (planar over `ir_channels`, partitions of `frames` taps).
///
/// Postcondition: allocation and work are proportional to the IR (one pass, at most
/// `8 * ir_channels` inverse transforms of `2 * frames` samples): activation time only.
pub fn summarize(floats: &[f32], ir_channels: usize, frames: usize) -> IrSummary {
    let ir_channels = ir_channels.max(1);
    let per = floats.len() / ir_channels;
    let (l, n) = (2 * frames, frames);
    let raw_slices: Vec<&[f32]> = (0..ir_channels)
        .map(|c| &floats[c * per..(c + 1) * per])
        .collect();
    let raw_parts = per.checked_div(l).unwrap_or(0);
    let footer_magic = raw_parts > 0
        && raw_slices
            .iter()
            .all(|s| has_footer_partition(s, l));
    let spectrum_partitions = if footer_magic {
        raw_parts - 1
    } else {
        raw_parts
    };
    let audio_per = if footer_magic {
        spectrum_partitions * l
    } else {
        per
    };
    let slices: Vec<&[f32]> = raw_slices.iter().map(|s| &s[..audio_per]).collect();
    let channels = slices.iter().map(|s| channel_stats(s)).collect();
    let first = slices.first().copied().unwrap_or(&[]);
    let env_time_e: Vec<f64> = first.chunks(n.max(1)).map(time_energy).collect();
    let env_spec_e: Vec<f64> = first.chunks_exact(l.max(1)).map(spectrum_energy).collect();
    let pad_leak_db = (spectrum_partitions > 0 && l.is_power_of_two() && l >= 2)
        .then(|| {
            let fft = RealFft::new(l);
            slices
                .iter()
                .filter_map(|s| pad_leak(&fft, s, spectrum_partitions))
                .fold(None, |w: Option<f64>, d| Some(w.map_or(d, |w| w.max(d))))
        })
        .flatten();
    let non_finite: usize = slices
        .iter()
        .map(|s| s.iter().filter(|v| !v.is_finite()).count())
        .sum();
    let total: f64 = slices.iter().map(|s| time_energy(s)).sum();
    // The zero-pad / sliding-overlap leak decides the layout (a decaying envelope is no evidence:
    // a decaying IR's spectra decay too, partition by partition); the envelope then says whether
    // it is a reverb.
    let hint = if non_finite > 0 || total <= 0.0 {
        LayoutHint::Neither
    } else if pad_leak_db.is_some_and(|d| d <= SPECTRUM_LEAK_DB) {
        match (env_spec_e.len() >= 4, decays(&env_spec_e)) {
            (_, true) => LayoutHint::Spectrum,
            (true, false) => LayoutHint::Neither,
            (false, false) => LayoutHint::Inconclusive,
        }
    } else {
        match (env_time_e.len() >= 4, decays(&env_time_e)) {
            (_, true) => LayoutHint::Time,
            (true, false) => LayoutHint::Neither,
            (false, false) => LayoutHint::Inconclusive,
        }
    };
    IrSummary {
        ir_floats: floats.len(),
        ir_channels,
        floats_per_channel: per,
        uneven: floats.len() - per * ir_channels,
        non_finite,
        channels,
        env_time_db: envelope(&env_time_e),
        env_spectrum_db: envelope(&env_spec_e),
        spectrum_partitions,
        spectrum_dropped: per - raw_parts * l,
        footer_magic,
        pad_leak_db,
        hint,
    }
}

fn db_list(v: &[Option<i32>]) -> String {
    let items: Vec<String> = v
        .iter()
        .map(|d| d.map_or("-inf".to_string(), |d| d.to_string()))
        .collect();
    format!("[{}]", items.join(","))
}

fn floats(v: &[f32]) -> String {
    let items: Vec<String> = v.iter().map(|f| format!("{f:.5}")).collect();
    format!("[{}]", items.join(","))
}

/// The log line for `desc`'s IR as read under `layout` (everything is numbers and sizes).
pub fn line(desc: Desc, layout: IrLayout, sample_rate: u32, s: &IrSummary) -> String {
    let mut out = String::new();
    let (kind, options, frames, channels, ir_floats) = (
        desc.kind,
        desc.options,
        desc.frames,
        desc.channels,
        desc.ir_floats,
    );
    let _ = write!(
        out,
        "kind={kind} options={options:#x} frames={frames} channels={channels} ir_floats={ir_floats} \
         ir_channels={} (planar halves: channel c at floats [c*{per}..(c+1)*{per}]) floats_per_channel={per} \
         uneven_tail={} sample_rate={sample_rate} (assumed) read_as={layout:?} non_finite={} \
         spectrum_partitions={} (2*{frames} floats each, {} left over) ",
        s.ir_channels,
        s.uneven,
        s.non_finite,
        s.spectrum_partitions,
        s.spectrum_dropped,
        per = s.floats_per_channel,
    );
    for (c, ch) in s.channels.iter().enumerate() {
        let _ = write!(
            out,
            "| ch{c}: first={} last={} peak={:.5}@{} energy={:.5e} ",
            floats(&ch.first),
            floats(&ch.last),
            ch.peak_abs,
            ch.peak_index,
            ch.energy
        );
    }
    let leak = s
        .pad_leak_db
        .map_or("n/a".to_string(), |d| format!("{d:.0}"));
    let footer = if s.footer_magic {
        " footer=0xfffface1"
    } else {
        ""
    };
    let _ = write!(
        out,
        "| env_spectrum_db={} env_time_db={} pad_leak_db={leak} layout_hint={}{footer}",
        db_list(&s.env_spectrum_db),
        db_list(&s.env_time_db),
        s.hint.name()
    );
    out
}

/// What the process has already logged.
#[derive(Default)]
pub struct Probe {
    descs: Vec<Desc>,
    guards: Vec<&'static str>,
}

impl Probe {
    /// Whether `desc` is new (and within [`MAX_LINES`]): the caller summarises and logs it.
    pub fn first_time(&mut self, desc: Desc) -> bool {
        if self.descs.len() >= MAX_LINES || self.descs.contains(&desc) {
            return false;
        }
        self.descs.push(desc);
        true
    }

    /// [`first_time`](Self::first_time) without recording `desc`.
    pub fn would_log(&self, desc: Desc) -> bool {
        self.descs.len() < MAX_LINES && !self.descs.contains(&desc)
    }

    /// Whether the guard `reason` has not been logged yet (and within [`MAX_LINES`]).
    pub fn first_guard(&mut self, reason: &'static str) -> bool {
        if self.guards.len() >= MAX_LINES || self.guards.contains(&reason) {
            return false;
        }
        self.guards.push(reason);
        true
    }
}

static PROBE: Mutex<Probe> = Mutex::new(Probe {
    descs: Vec::new(),
    guards: Vec::new(),
});

fn probe() -> std::sync::MutexGuard<'static, Probe> {
    PROBE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether `desc` still needs its summary line (process-wide).
pub fn wants_summary(desc: Desc) -> bool {
    probe().first_time(desc)
}

/// Whether `desc` would still get its summary line, without taking it: `XDspActivate` keeps the
/// drift probe's IR edges only for a descriptor the worker will log. Only the worker takes a
/// line, and a refusal never turns into an acceptance, so a `false` here stays `false`.
pub fn summary_pending(desc: Desc) -> bool {
    probe().would_log(desc)
}

/// Logs a guard that keeps a stream from convolving, once per `reason` (a stable key) with the
/// `detail` of the first occurrence. `outcome` says what the stream does instead.
pub fn log_guard(reason: &'static str, outcome: &str, detail: &str) {
    log_guard_with(reason, outcome, || detail.to_owned());
}

/// [`log_guard`] with the detail built only for the first occurrence, so a guard that is
/// already logged costs a lookup and no allocation (the per-command guards run on the
/// title's thread).
pub fn log_guard_with(reason: &'static str, outcome: &str, detail: impl FnOnce() -> String) {
    if probe().first_guard(reason) {
        tracing::warn!(
            "audio DSP convolution guard (U27): {reason}: {outcome}; {}",
            detail()
        );
    }
}

/// The guard conditions an IR can hit besides the ones that refuse activation, as `(reason,
/// outcome)` for the summary's numbers: floats zeroed, or too short to hold a partition.
pub fn summary_guards(
    s: &IrSummary,
    layout: IrLayout,
    frames: usize,
) -> Vec<(&'static str, String)> {
    let mut v = Vec::new();
    if s.non_finite > 0 {
        v.push((
            "non-finite IR floats",
            format!(
                "{} zeroed before decoding (a misread IR pointer or stride)",
                s.non_finite
            ),
        ));
    }
    if layout == IrLayout::Spectrum && s.floats_per_channel > 0 && s.spectrum_partitions == 0 {
        v.push((
            "IR shorter than one spectrum partition",
            format!(
                "{} floats per channel < {} (2 x frames): the stream convolves to silence",
                s.floats_per_channel,
                2 * frames
            ),
        ));
    } else if layout == IrLayout::Spectrum && s.spectrum_dropped > 0 {
        v.push((
            "partial trailing spectrum partition",
            format!("{} trailing floats dropped", s.spectrum_dropped),
        ));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::dsp::fft::pack;

    /// A decaying noise-like tap run of `taps` floats (deterministic).
    fn decaying(taps: usize, half_life: f32) -> Vec<f32> {
        let mut s = 12345u32;
        (0..taps)
            .map(|i| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let r = (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
                r * 0.5f32.powf(i as f32 / half_life)
            })
            .collect()
    }

    /// Scarlett's sliding-window spectrum layout of `taps`: partition `p` is the packed forward
    /// FFT of `[taps[(p-1)n..pn], taps[pn..(p+1)n]]` (`taps[-n..0] = 0`).
    fn spectrum_of(taps: &[f32], n: usize) -> Vec<f32> {
        let fft = RealFft::new(2 * n);
        let parts = taps.len().div_ceil(n);
        let mut out = Vec::new();
        for p in 0..parts {
            let mut w = vec![0.0f32; 2 * n];
            if p > 0 {
                let prev = &taps[(p - 1) * n..(p * n).min(taps.len())];
                w[..prev.len()].copy_from_slice(prev);
            }
            let cur = &taps[p * n..((p + 1) * n).min(taps.len())];
            w[n..n + cur.len()].copy_from_slice(cur);
            let (mut re, mut im) = (vec![0.0; n + 1], vec![0.0; n + 1]);
            fft.forward(&w, &mut re, &mut im);
            let mut packed = vec![0.0f32; 2 * n];
            pack(&re, &im, &mut packed);
            out.extend(packed);
        }
        out
    }

    #[test]
    fn scarlett_footer_partition_is_stripped_in_summary_219() {
        let n = 128;
        let taps = decaying(16 * n, 400.0);
        let mut spec = spectrum_of(&taps, n);
        let mut footer = vec![0.0f32; 2 * n];
        footer[0] = f32::from_bits(crate::modules::dsp::conv::FOOTER_MAGIC);
        footer[1] = f32::from_bits(0x0008_0280);
        spec.extend(footer);
        let s = summarize(&spec, 1, n);
        assert!(s.footer_magic);
        assert_eq!(s.non_finite, 0);
        assert_eq!(s.spectrum_partitions, 16);
        assert_eq!(s.hint, LayoutHint::Spectrum, "{s:?}");
        assert!(s.pad_leak_db.unwrap() < -80.0, "{:?}", s.pad_leak_db);
    }

    #[test]
    fn parseval_energy_of_a_packed_spectrum_is_the_energy_of_its_taps() {
        let n = 64;
        let taps = decaying(n, 20.0);
        let want = time_energy(&taps);
        let got = spectrum_energy(&spectrum_of(&taps, n));
        assert!((got - want).abs() < want * 1e-4, "{got} vs {want}");
    }

    #[test]
    fn a_spectrum_layout_ir_reads_as_spectrum_with_a_decaying_envelope() {
        let n = 128;
        let taps = decaying(16 * n, 400.0);
        let s = summarize(&spectrum_of(&taps, n), 1, n);
        assert_eq!(s.hint, LayoutHint::Spectrum, "{s:?}");
        assert!(s.pad_leak_db.unwrap() < -80.0, "{:?}", s.pad_leak_db);
        assert_eq!(s.spectrum_partitions, 16);
        assert!(
            s.env_spectrum_db[0].unwrap() >= -3,
            "the first partition is near the peak: {:?}",
            s.env_spectrum_db
        );
        let last = s.env_spectrum_db.last().unwrap().expect("a finite tail");
        assert!(last <= -20, "tail {last} dB");
        assert_eq!(s.non_finite, 0);
        assert_eq!(s.channels.len(), 1);
    }

    #[test]
    fn a_time_layout_ir_reads_as_time_and_not_as_spectrum() {
        let n = 128;
        let taps = decaying(32 * n, 300.0);
        let s = summarize(&taps, 1, n);
        assert_eq!(s.hint, LayoutHint::Time, "{s:?}");
        assert!(
            s.pad_leak_db.unwrap() > -10.0,
            "taps are not zero-padded spectra"
        );
        assert!(s.env_time_db.last().unwrap().unwrap() <= -20);
    }

    #[test]
    fn garbage_is_neither_and_non_finite_floats_are_counted() {
        let n = 128;
        // Flat noise: no decay, not a spectrum.
        let flat: Vec<f32> = decaying(16 * n, 1e9);
        assert_eq!(summarize(&flat, 1, n).hint, LayoutHint::Neither);
        // A decaying IR with a NaN and an infinity: counted, never trusted.
        let mut bad = spectrum_of(&decaying(8 * n, 200.0), n);
        bad[5] = f32::NAN;
        bad[9] = f32::INFINITY;
        let s = summarize(&bad, 1, n);
        assert_eq!((s.non_finite, s.hint), (2, LayoutHint::Neither));
        assert!(
            s.channels[0].energy.is_finite(),
            "non-finite floats are left out of the energy"
        );
        // All zeros: silent, nothing to judge.
        assert_eq!(
            summarize(&vec![0.0; 8 * 2 * n], 1, n).hint,
            LayoutHint::Neither
        );
        assert_eq!(summarize(&[], 1, n).hint, LayoutHint::Neither);
        // Too short to judge a decay.
        let short = summarize(&decaying(2 * n, 50.0), 1, n);
        assert_eq!(short.hint, LayoutHint::Inconclusive, "{short:?}");
    }

    #[test]
    fn stereo_ir_is_split_in_planar_halves_with_per_channel_edges() {
        let n = 64;
        let mut ir = vec![0.0f32; 2 * 8 * n];
        let per = ir.len() / 2;
        ir[0] = 1.0;
        ir[per] = 0.5;
        ir[per + 3] = -0.25;
        ir[2 * per - 1] = 0.125;
        let s = summarize(&ir, 2, n);
        assert_eq!((s.ir_channels, s.floats_per_channel, s.uneven), (2, per, 0));
        assert_eq!(s.channels[0].first[0], 1.0);
        assert_eq!((s.channels[1].peak_abs, s.channels[1].peak_index), (0.5, 0));
        assert_eq!(s.channels[1].last.last(), Some(&0.125));
        assert_eq!(s.channels[0].peak_index, 0);
        // An odd split leaves a tail that belongs to no channel.
        let odd = summarize(&ir[..ir.len() - 1], 2, n);
        assert_eq!((odd.floats_per_channel, odd.uneven), (per - 1, 1));
    }

    #[test]
    fn the_line_has_every_field_a_reader_needs() {
        let n = 128;
        let ir = spectrum_of(&decaying(8 * n, 150.0), n);
        let desc = Desc {
            kind: 1,
            options: 0xa,
            frames: n as u32,
            channels: 2,
            ir_floats: ir.len() as u32,
        };
        let text = line(desc, IrLayout::Spectrum, 48_000, &summarize(&ir, 1, n));
        for want in [
            "kind=1 options=0xa frames=128 channels=2 ir_floats=2048",
            "ir_channels=1",
            "sample_rate=48000 (assumed)",
            "read_as=Spectrum",
            "non_finite=0",
            "| ch0: first=[",
            " last=[",
            "peak=",
            "energy=",
            "env_spectrum_db=[",
            "env_time_db=[",
            "pad_leak_db=-",
            "layout_hint=spectrum",
        ] {
            assert!(text.contains(want), "missing {want:?} in {text}");
        }
        assert!(!text.contains('\n'), "one line");
    }

    #[test]
    fn envelope_is_relative_to_the_loudest_and_spread_keeps_both_ends() {
        let e = [4.0, 2.0, 1.0, 0.0];
        assert_eq!(envelope(&e), vec![Some(0), Some(-3), Some(-6), None]);
        assert_eq!(spread(100, 8), vec![0, 14, 28, 42, 56, 70, 84, 99]);
        assert_eq!(spread(3, 8), vec![0, 1, 2]);
        assert_eq!(spread(1, 8), vec![0]);
        assert!(spread(0, 8).is_empty());
        assert!(envelope(&[]).is_empty());
        assert_eq!(envelope(&[0.0, 0.0]), vec![None, None]);
    }

    #[test]
    fn probe_logs_each_descriptor_and_reason_once_within_budget() {
        let mut p = Probe::default();
        let d = Desc {
            kind: 1,
            options: 0,
            frames: 512,
            channels: 1,
            ir_floats: 1000,
        };
        assert!(p.first_time(d));
        assert!(
            !p.first_time(d),
            "the same descriptor again: no scan, no line"
        );
        assert!(p.first_time(Desc {
            ir_floats: 1001,
            ..d
        }));
        for i in 0..20 {
            let _ = p.first_time(Desc {
                ir_floats: 2000 + i,
                ..d
            });
        }
        assert_eq!(p.descs.len(), MAX_LINES, "bounded");
        assert!(p.first_guard("a") && !p.first_guard("a") && p.first_guard("b"));
    }

    #[test]
    fn guards_follow_the_numbers_of_the_summary() {
        let n = 128;
        let mut bad = spectrum_of(&decaying(8 * n, 200.0), n);
        bad[1] = f32::NAN;
        let s = summarize(&bad, 1, n);
        let g = summary_guards(&s, IrLayout::Spectrum, n);
        assert_eq!(g.len(), 1);
        assert!(g[0].0.contains("non-finite") && g[0].1.starts_with("1 zeroed"));
        // Shorter than one partition under the spectrum read: silence; under the time read: fine.
        let short = summarize(&decaying(n, 50.0), 1, n);
        assert_eq!(
            summary_guards(&short, IrLayout::Spectrum, n)[0].0,
            "IR shorter than one spectrum partition"
        );
        assert!(summary_guards(&short, IrLayout::Time, n).is_empty());
        // A cut trailing partition is dropped.
        let cut = summarize(
            &spectrum_of(&decaying(4 * n, 100.0), n)[..4 * 2 * n - 7],
            1,
            n,
        );
        let g = summary_guards(&cut, IrLayout::Spectrum, n);
        assert_eq!(g[0].0, "partial trailing spectrum partition");
        assert!(
            g[0].1.starts_with(&format!("{} trailing", 2 * n - 7)),
            "{g:?}"
        );
        // A clean IR trips nothing.
        let ok = summarize(&spectrum_of(&decaying(4 * n, 100.0), n), 1, n);
        assert!(summary_guards(&ok, IrLayout::Spectrum, n).is_empty());
    }
}
