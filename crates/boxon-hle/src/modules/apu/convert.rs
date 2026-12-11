//! The sample rate converter behind `xapu.dll`'s two converting process kinds:
//! a streaming windowed-sinc resampler with a per-output-frame pitch ramp.
//!
//! Ownership and threading: one [`Converter`] per active stream, only touched
//! under the connection's state lock. Dataflow: [`Converter::push`] takes the
//! decoded (or title) PCM, [`Converter::convert`] turns it into output frames
//! up to one block, [`Converter::take`] hands them out. What is not converted
//! or not yet handed out stays here until a later command.
//!
//! Pitch is input frames read per output frame (2.0 is an octave up).

use std::sync::OnceLock;

/// The converter's pitch range: the hardware sizes its processing buffer for
/// 1/8 to 8/1.
const MIN_PITCH: f64 = 0.125;
const MAX_PITCH: f64 = 8.0;
/// The documented ramp rate range, per output frame. A smaller rate does not
/// ramp at all.
const MIN_RAMP: f32 = 1.0 / 262_144.0;
const MAX_RAMP: f32 = 8.0;

/// Zero crossings of the sinc on each side, at full bandwidth.
const HALF: usize = 8;
/// Table points between two zero crossings.
const STEPS: usize = 512;
/// The most past input the widest kernel (pitch 8) reads.
const HISTORY: usize = HALF * MAX_PITCH as usize;

/// One side of the Blackman-windowed sinc, `STEPS` points per zero crossing,
/// with a zero after the end for the interpolation.
fn table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        use std::f64::consts::PI;
        (0..=HALF * STEPS + 1)
            .map(|i| {
                let x = i as f64 / STEPS as f64;
                if i == 0 {
                    1.0
                } else if i >= HALF * STEPS {
                    0.0
                } else {
                    let w = x / HALF as f64;
                    let window = 0.42 + 0.5 * (PI * w).cos() + 0.08 * (2.0 * PI * w).cos();
                    ((PI * x).sin() / (PI * x) * window) as f32
                }
            })
            .collect()
    })
}

/// The pitch a command asks for and how fast to get there.
#[derive(Clone, Copy)]
pub(super) struct Ramp {
    target: f64,
    /// Added to or subtracted from the pitch after each output frame.
    rate: f64,
}

impl Ramp {
    /// The rate is a magnitude; the direction follows from the target. A
    /// target that is not a positive number leaves the pitch alone.
    pub(super) fn new(target: f32, rate: f32) -> Self {
        // INVARIANT (#221): the pitch stays inside `MIN_PITCH..=MAX_PITCH`
        // and finite, whatever the title passes; `HISTORY` and the kernel
        // width are sized from that.
        let usable = target.is_finite() && target > 0.0 && rate >= MIN_RAMP;
        Self {
            target: f64::from(target).clamp(MIN_PITCH, MAX_PITCH),
            rate: if usable {
                f64::from(rate.min(MAX_RAMP))
            } else {
                0.0
            },
        }
    }

    fn step(self, pitch: f64) -> f64 {
        if self.rate == 0.0 {
            pitch
        } else if pitch < self.target {
            (pitch + self.rate).min(self.target)
        } else {
            (pitch - self.rate).max(self.target)
        }
    }
}

pub(super) struct Converter {
    channels: usize,
    start_pitch: f64,
    pitch: f64,
    /// The next output frame's position, in frames from the start of `input`.
    position: f64,
    /// Interleaved: up to `HISTORY` frames already read, then the unread ones.
    input: Vec<f32>,
    /// Converted frames not yet handed out.
    ready: Vec<f32>,
}

impl Converter {
    /// A converter for one or two channels. A start pitch that is not a
    /// positive number means 1.0.
    pub(super) fn new(channels: usize, start_pitch: f32) -> Self {
        debug_assert!((1..=2).contains(&channels));
        let start = if start_pitch.is_finite() && start_pitch > 0.0 {
            f64::from(start_pitch).clamp(MIN_PITCH, MAX_PITCH)
        } else {
            1.0
        };
        Self {
            channels,
            start_pitch: start,
            pitch: start,
            position: 0.0,
            input: Vec::new(),
            ready: Vec::new(),
        }
    }

    /// Back to the activated state: start pitch, no phase, no audio held.
    pub(super) fn reset(&mut self) {
        self.pitch = self.start_pitch;
        self.position = 0.0;
        self.input.clear();
        self.ready.clear();
    }

    pub(super) fn channels(&self) -> usize {
        self.channels
    }

    pub(super) fn pitch(&self) -> f32 {
        self.pitch as f32
    }

    fn input_frames(&self) -> usize {
        self.input.len() / self.channels
    }

    /// Input frames held and not yet read.
    pub(super) fn unread(&self) -> usize {
        let frames = self.input_frames();
        frames - (self.position as usize).min(frames)
    }

    /// Converted frames held for a later command.
    pub(super) fn ready(&self) -> usize {
        self.ready.len() / self.channels
    }

    /// Appends interleaved input.
    pub(super) fn push(&mut self, pcm: &[f32]) {
        self.input.extend_from_slice(pcm);
    }

    /// Whether the output frame at `position` can be made. Off unity the
    /// kernel reads ahead, so it waits for that input unless `flush` says
    /// none is coming (silence then).
    fn available(&self, position: f64, pitch: f64, flush: bool) -> bool {
        let frames = self.input_frames();
        if position as usize >= frames {
            false
        } else if flush || (pitch == 1.0 && position.fract() == 0.0) {
            true
        } else {
            position + HALF as f64 * pitch.max(1.0) <= frames as f64
        }
    }

    /// Converts until `block` frames are ready or the input runs out, moving
    /// the pitch along `ramp`. Returns how many input frames it read.
    // INVARIANT (#221): position, pitch and history carry over from command to
    // command; nothing here restarts at a packet boundary, so a split stream
    // converts to the same samples as an unsplit one.
    pub(super) fn convert(&mut self, ramp: Ramp, block: usize, flush: bool) -> usize {
        let before = self.unread();
        while self.ready() < block {
            // INVARIANT (#221): at pitch 1 on a whole frame the input is
            // copied bit for bit, with no filter and no delay.
            if self.pitch == 1.0 && ramp.step(1.0) == 1.0 && self.position.fract() == 0.0 {
                let from = self.position as usize;
                let n = (block - self.ready()).min(self.input_frames().saturating_sub(from));
                let samples = from * self.channels..(from + n) * self.channels;
                if n > 0 {
                    self.ready.extend_from_slice(&self.input[samples]);
                    self.position += n as f64;
                }
                break;
            }
            if !self.available(self.position, self.pitch, flush) {
                break;
            }
            self.interpolate();
            self.position += self.pitch;
            self.pitch = ramp.step(self.pitch);
        }
        before - self.unread()
    }

    /// Whether the held audio makes `block` frames with no further input.
    pub(super) fn holds(&self, ramp: Ramp, block: usize, flush: bool) -> bool {
        let (mut position, mut pitch) = (self.position, self.pitch);
        for _ in self.ready()..block {
            if !self.available(position, pitch, flush) {
                return false;
            }
            position += pitch;
            pitch = ramp.step(pitch);
        }
        true
    }

    /// Adds the output frame at the current position to `ready`.
    fn interpolate(&mut self) {
        let (channels, position) = (self.channels, self.position);
        if self.pitch == 1.0 && position.fract() == 0.0 {
            let at = position as usize * channels;
            self.ready.extend_from_slice(&self.input[at..at + channels]);
            return;
        }
        // Above unity the band narrows to the output's Nyquist, so the
        // kernel widens by the same factor.
        let cutoff = 1.0 / self.pitch.max(1.0);
        let reach = HALF as f64 / cutoff;
        let first = (position - reach).floor() as isize + 1;
        let last = (position + reach).ceil() as isize - 1;
        let table = table();
        let (mut sum, mut weight) = ([0.0f32; 2], 0.0f32);
        for k in first..=last {
            let x = (position - k as f64).abs() * cutoff * STEPS as f64;
            let i = (x as usize).min(HALF * STEPS);
            let w = table[i] + (table[i + 1] - table[i]) * (x - i as f64) as f32;
            weight += w;
            // Before the first frame and after the last one is silence.
            if k >= 0 && (k as usize) < self.input_frames() {
                let at = k as usize * channels;
                for (s, &v) in sum.iter_mut().zip(&self.input[at..at + channels]) {
                    *s += w * v;
                }
            }
        }
        self.ready
            .extend(sum[..channels].iter().map(|s| s / weight));
    }

    /// Hands the first `frames` ready frames to `sink` as interleaved samples,
    /// and forgets input no kernel will read again.
    pub(super) fn take(&mut self, frames: usize, sink: impl FnOnce(&[f32])) {
        let n = frames * self.channels;
        sink(&self.ready[..n]);
        self.ready.drain(..n);
        let spent = (self.position as usize)
            .saturating_sub(HISTORY)
            .min(self.input_frames());
        self.input.drain(..spent * self.channels);
        self.position -= spent as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mono tone of `cycles` per input frame.
    fn tone(position: f64, cycles: f64) -> f64 {
        0.5 * (position * cycles * std::f64::consts::TAU).sin()
    }

    /// Feeds a tone in 960-frame packets and drains every full block.
    fn run(c: &mut Converter, ramp: Ramp, packets: usize, block: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for p in 0..packets {
            let packet: Vec<f32> = (p * 960..(p + 1) * 960)
                .map(|i| tone(i as f64, 0.01) as f32)
                .collect();
            c.push(&packet);
            loop {
                c.convert(ramp, block, false);
                if c.ready() < block {
                    break;
                }
                c.take(block, |s| out.extend_from_slice(s));
            }
        }
        out
    }

    /// Signal to error ratio against the tone read at `positions`, past the
    /// start-up where the kernel still sees the silence before the stream.
    fn snr(out: &[f32], mut positions: impl FnMut() -> f64) -> f64 {
        let (mut signal, mut noise) = (0.0, 0.0);
        for (i, &s) in out.iter().enumerate() {
            let position = positions();
            if i >= 200 {
                let ideal = tone(position, 0.01);
                signal += ideal * ideal;
                noise += (f64::from(s) - ideal).powi(2);
            }
        }
        10.0 * (signal / noise).log10()
    }

    #[test]
    fn unity_pitch_is_a_bit_exact_copy_without_delay() {
        let pcm: Vec<f32> = (0..960 * 2).map(|i| tone(i as f64, 0.013) as f32).collect();
        let mut c = Converter::new(2, 1.0);
        c.push(&pcm);
        assert_eq!(c.convert(Ramp::new(1.0, 1.0), 960, false), 960);
        let mut out = Vec::new();
        c.take(960, |s| out.extend_from_slice(s));
        assert_eq!(out, pcm);
        assert_eq!((c.unread(), c.ready()), (0, 0));
    }

    #[test]
    fn constant_pitch_is_continuous_across_packets() {
        for pitch in [0.5f32, 1.5, 2.0] {
            let mut c = Converter::new(1, pitch);
            let out = run(&mut c, Ramp::new(pitch, 0.0), 8, 256);
            // All input but the kernel's look-ahead and a part block.
            let ideal = (8.0 * 960.0 / f64::from(pitch)) as usize;
            assert!(
                out.len() <= ideal && out.len() + 256 + HALF * 2 >= ideal,
                "{pitch}: {} of {ideal}",
                out.len()
            );
            let mut n = 0.0;
            let db = snr(&out, || {
                n += f64::from(pitch);
                n - f64::from(pitch)
            });
            assert!(db > 60.0, "{pitch}: {db} dB");
            assert_eq!(c.pitch(), pitch);
        }
    }

    #[test]
    fn ramps_one_step_per_output_frame_and_stops_at_the_target() {
        for (start, target) in [(1.0f32, 2.0f32), (2.0, 0.5)] {
            let rate = 1.0 / 2048.0;
            let ramp = Ramp::new(target, rate);
            let mut c = Converter::new(1, start);
            let out = run(&mut c, ramp, 8, 256);
            let (mut position, mut pitch) = (0.0, f64::from(start));
            let db = snr(&out, || {
                let at = position;
                position += pitch;
                pitch = ramp.step(pitch);
                at
            });
            assert!(db > 50.0, "{start} to {target}: {db} dB");
            assert_eq!(c.pitch(), target);
            // No step larger than the tone's own slope at the highest pitch.
            let steepest = 0.5 * 0.01 * std::f64::consts::TAU * 2.0;
            let jump = out
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0, f32::max);
            assert!(f64::from(jump) < steepest * 1.02, "click of {jump}");
        }
    }

    #[test]
    fn ramp_progress_is_linear_in_output_frames() {
        let mut c = Converter::new(1, 1.0);
        c.push(&[0.0; 960]);
        c.convert(Ramp::new(2.0, 1.0 / 256.0), 128, false);
        assert_eq!(c.pitch(), 1.5);
        c.take(128, |_| {});
        c.convert(Ramp::new(2.0, 1.0 / 256.0), 256, false);
        assert_eq!(c.pitch(), 2.0);
    }

    #[test]
    fn returning_to_unity_keeps_the_phase() {
        let mut c = Converter::new(1, 1.5);
        c.push(
            &(0..960)
                .map(|i| tone(f64::from(i), 0.01) as f32)
                .collect::<Vec<_>>(),
        );
        // One frame at 1.5 leaves the position between two input frames.
        c.convert(Ramp::new(1.0, 8.0), 101, false);
        assert_eq!(c.pitch(), 1.0);
        let mut out = Vec::new();
        c.take(101, |s| out.extend_from_slice(s));
        assert!((f64::from(out[100]) - tone(100.5, 0.01)).abs() < 1e-3);
    }

    #[test]
    fn clamps_what_the_title_passes() {
        for (given, kept) in [
            (0.0, 1.0),
            (-3.0, 1.0),
            (f32::NAN, 1.0),
            (f32::INFINITY, 1.0),
            (0.01, 0.125),
            (100.0, 8.0),
        ] {
            assert_eq!(Converter::new(1, given).pitch(), kept, "start {given}");
        }
        // A target or rate that cannot ramp holds the pitch.
        for (target, rate) in [
            (0.0, 1.0),
            (f32::NAN, 1.0),
            (2.0, 0.0),
            (2.0, -1.0),
            (2.0, f32::NAN),
            (2.0, MIN_RAMP / 2.0),
        ] {
            assert_eq!(Ramp::new(target, rate).step(1.25), 1.25, "{target} {rate}");
        }
        assert_eq!(Ramp::new(100.0, f32::INFINITY).step(1.0), 8.0);
        assert_eq!(Ramp::new(0.001, 100.0).step(1.0), 0.125);
        assert_eq!(
            Ramp::new(2.0, MIN_RAMP).step(1.0),
            1.0 + f64::from(MIN_RAMP)
        );
    }

    #[test]
    fn flush_converts_the_look_ahead_too_and_reset_restores_the_start() {
        let mut c = Converter::new(2, 0.5);
        c.push(&[0.25; 64 * 2]);
        let ramp = Ramp::new(0.5, 0.0);
        c.convert(ramp, 1024, false);
        let held = c.ready();
        assert!(held < 128, "kernel waits for input it has not seen: {held}");
        assert!(!c.holds(ramp, 1024, false));
        c.convert(ramp, 1024, true);
        assert_eq!((c.ready(), c.unread()), (128, 0));
        c.reset();
        assert_eq!((c.ready(), c.unread(), c.pitch()), (0, 0, 0.5));
    }

    #[test]
    fn widest_kernel_stays_inside_the_history_it_keeps() {
        let mut c = Converter::new(1, 8.0);
        let out = run(&mut c, Ramp::new(8.0, 0.0), 16, 256);
        let mut n = 0.0;
        let db = snr(&out, || {
            n += 8.0;
            n - 8.0
        });
        assert!(db > 50.0, "{db} dB");
        assert!(c.input.len() <= HISTORY + 960 + 256 * 8);
    }
}
