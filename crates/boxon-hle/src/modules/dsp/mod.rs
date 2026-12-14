//! The console's audio DSP (`chad.dll`, the `XDsp*` API): streams that
//! convolve blocks of float samples with an impulse response (reverb), or
//! run a block transform (FFT), on a coprocessor. Here both run on the host
//! CPU, inline in `XDspSubmitCommand` (#219); a convolution stream's impulse
//! response is read and decoded off the title's threads ([`prep`]).
//!
//! Ownership: a connection ([`Dsp`], from `XDspConnectWithMaximumStreamLimit`)
//! owns its settings and its active-stream count; each stream ([`Stream`],
//! from `XDspActivate`) owns its engine, an input copy buffer and its
//! [`Status`] block, all allocated at activation, except a convolution
//! engine, which the [`prep`] worker builds and hands over ([`Wet`]). The
//! title's memory block for the DSP (`base`) is validated but not used: host
//! buffers replace it.
//!
//! Threading: one thread submits to a stream at a time (the title's audio
//! thread); other title threads may poll the stream's status block. The
//! command runs to completion before `XDspSubmitCommand` returns, so a
//! command is never late and never overruns. `XDspActivate` never reads the
//! impulse response: the title's IR sits in memory that is slow for the CPU
//! to read (U27), so one worker thread copies and decodes it ([`prep`]) while
//! the stream runs dry (silent wet output, tickets completed as usual).
//!
//! Dataflow per command: guest input (`frames * channels` interleaved
//! floats) -> copied into the stream's buffer (input and output may be the
//! same memory) -> engine -> guest output -> status `result`, then
//! `completed` (release-ordered after the output, see the INVARIANT in
//! [`XDspSubmitCommand`]).
//!
//! Engines:
//! * **Convolution** (`kind == 1`, `frames` 512 or 1024, 1 or 2 channels):
//!   uniformly partitioned overlap-save ([`conv`]) with partitions of
//!   `frames` taps. Output channel `c` is scaled by `gains[c]` (mono:
//!   `gains[0]`). With a stereo option bit (`2 | 8`) the impulse response
//!   holds one IR per channel (planar: left's floats, then right's);
//!   otherwise one IR is shared by every channel.
//! * **Block transform** (`kind != 1`, mono, `frames` 512, 1024 or 2048):
//!   forward real FFT of `frames` samples into the packed spectrum layout of
//!   [`fft::pack`] (unscaled); option bit `4` selects the inverse (packed
//!   spectrum in, `1 / frames`-scaled samples out). Gains do not apply.
//!
//! The impulse response layout default ([`conv::IrLayout::Spectrum`]) is
//! Scarlett's sliding-window spectrum format (verified live in U27, `#219`):
//! partition `k` is the unscaled forward real FFT (`2 * frames` floats in
//! [`fft::pack`] order) of `[h[(k-1)N..kN], h[kN..(k+1)N]]` with
//! `h[-N..0] = 0`, optionally followed by one trailing `2 * frames`-float
//! metadata partition starting with [`conv::FOOTER_MAGIC`] (`0xfffface1`,
//! stripped at decode). Feeding zero-padded `[new_N, zeros(N)]` input blocks
//! produces exact alias-free linear convolution in `time[N..2N]`.
//! `BOXON_XDSP_IR_LAYOUT=time` reads plain time-domain taps into the same
//! sliding partition representation.
//!
//! The IR layout evidence (U27): [`probe`] logs, once per distinct
//! convolution descriptor, an `audio DSP impulse response summary` line (IR
//! size and channel split, first and last floats, peak, energy, partition
//! energy envelopes and the zero-pad leak that tells a spectrum from taps),
//! and once per reason a `convolution guard` line for everything that keeps
//! a stream from convolving (refused activation, no IR, floats zeroed, a cut
//! partition, bypass). One live run's log judges the layout.
//!
//! Cost evidence (U27): activation and each command are timed on the title's
//! thread; `XDspConnectWithMaximumStreamLimit` (`audio DSP connected`) and
//! `XDspActivate` (`audio DSP stream activated`) record `base_slow` /
//! `ir_slow` (`umem::is_cpu_read_slow`); the worker's `decoded` line carries the hand-off's phases
//! (`queued_us`, `copy_us`, `summary_us`, `decode_us`, `handoff_us`,
//! `cpu_read_slow`, `edge_us`: the activation's two edge reads; `ir_len_ms`
//! there is the IR's length, not a time; the summary line also ends with
//! `ir_drift=same|changed|unknown drift_delay_ms=N`, whether the IR's first
//! and last 16 bytes at activation equal the worker's copy), the
//! submitter's `convolving` line the dry blocks before the engine arrived,
//! and `CommandStats` logs
//! `audio DSP command cost` (total, `copy_*`, and `conv_*` mean/max us) at
//! the 64th, 128th, 256th, ... command of a
//! stream, and one `convolution guard` line each says when an activation
//! (`ACTIVATION_BUDGET`) or a command (`COMMAND_BUDGET`) ran over.
//!
//! `BOXON_XDSP=bypass` (the launcher's Custom "Hardware Convolution Reverb:
//! Bypass (Dry)") makes convolution streams output silence with the same
//! ticket completion and no IR decode or per-block work; the default (and
//! the Series S / Series X profiles) is `on`.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod conv;
pub mod fft;
pub mod prep;
pub mod probe;
#[cfg(test)]
mod tests;

use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use self::conv::{Convolver, IrLayout};
use self::fft::{RealFft, pack, unpack};
use self::prep::{Handoff, Job, Sink};
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
/// Refused by convolution; on a block transform, selects the inverse.
const NOT_FOR_CONVOLUTION: u32 = 4;
/// The audio engine's rate, for logging IR lengths in seconds.
const SAMPLE_RATE: u32 = 48_000;
/// Largest IR a stream may give: the connection's 128 s ceiling, two
/// channels, at the spectrum layout's two floats per tap.
const MAX_IR_FLOATS: u32 = 0x80 * SAMPLE_RATE * 2 * 2;
/// What activation may take on the title's thread before a guard line says
/// it did not (U27). Activation queues the IR's preparation and returns, so
/// it takes microseconds; the bound also caps the worker's CPU cost of
/// preparing a realistic IR from host memory (the offline tests).
pub const ACTIVATION_BUDGET: Duration = Duration::from_millis(10);
/// What one `XDspSubmitCommand` may take before a guard line says it did not
/// (U27): a block is `10.7` / `21.3 ms` of audio, and the title's presenting
/// thread must never wait on more than a small slice of that.
pub const COMMAND_BUDGET: Duration = Duration::from_millis(1);

/// Whether convolution streams compute their reverb (`BOXON_XDSP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Convolve (the console's behaviour; the Series profiles' setting).
    On,
    /// Output silence (a dry mix) with the same ticket completion.
    Bypass,
}

/// What a connection runs with, read once when it connects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub mode: Mode,
    pub layout: IrLayout,
}

impl Settings {
    /// Parses `BOXON_XDSP` (`on` | `bypass`, also `1`/`true`/`dry`/`off`/`0`/`false`)
    /// and `BOXON_XDSP_IR_LAYOUT` (`spectrum` | `time`). Unset or unknown
    /// values are `on` and `spectrum`.
    pub fn parse(mode: Option<&str>, layout: Option<&str>) -> Self {
        let lower = |v: Option<&str>| v.map(|v| v.trim().to_ascii_lowercase());
        let mode = match lower(mode).as_deref() {
            Some("bypass" | "dry" | "off" | "0" | "false") => Mode::Bypass,
            _ => Mode::On,
        };
        let layout = match lower(layout).as_deref() {
            Some("time") => IrLayout::Time,
            _ => IrLayout::Spectrum,
        };
        Self { mode, layout }
    }

    fn from_env() -> Self {
        Self::parse(
            boxon_core::env::var("BOXON_XDSP").as_deref(),
            boxon_core::env::var("BOXON_XDSP_IR_LAYOUT").as_deref(),
        )
    }
}

/// A connection to the DSP.
pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
    settings: Settings,
    /// Where its convolution streams' IR preparations go.
    sink: Sink,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls: four 32-bit words.
///
/// INVARIANT (#219): word 1 (`completed`, offset 4) is the ticket of the
/// last completed command and word 3 (`result`, offset 12) its result; the
/// title reads them with plain loads, so the layout is fixed (`repr(C)`,
/// atomics have their integer's layout). Asserted by
/// `tests::status_block_layout_is_four_words`.
#[repr(C)]
pub struct Status {
    submitted: AtomicU32,
    completed: AtomicU32,
    reserved: AtomicU32,
    result: AtomicI32,
}

/// A block transform stream's engine.
pub struct Transform {
    fft: RealFft,
    inverse: bool,
    re: Vec<f32>,
    im: Vec<f32>,
    time: Vec<f32>,
}

impl Transform {
    fn new(frames: usize, inverse: bool) -> Self {
        let fft = RealFft::new(frames);
        let bins = fft.bins();
        Self {
            fft,
            inverse,
            re: vec![0.0; bins],
            im: vec![0.0; bins],
            time: vec![0.0; frames],
        }
    }

    /// One block: forward (samples -> packed spectrum, unscaled) or inverse
    /// (packed spectrum -> samples, scaled by `1 / frames`).
    fn process(&mut self, input: &[f32], output: Option<&mut [f32]>) {
        let n = self.fft.size();
        if self.inverse {
            unpack(input, &mut self.re, &mut self.im);
            self.fft
                .inverse_unscaled(&mut self.re, &mut self.im, &mut self.time);
            if let Some(out) = output {
                let scale = 1.0 / n as f32;
                for (o, &t) in out[..n].iter_mut().zip(&self.time) {
                    *o = t * scale;
                }
            }
        } else {
            self.fft.forward(input, &mut self.re, &mut self.im);
            if let Some(out) = output {
                pack(&self.re, &self.im, &mut out[..n]);
            }
        }
    }
}

/// What a stream runs per command.
pub enum Engine {
    Convolution(Wet),
    Transform(Box<Transform>),
}

/// A convolution stream's wet path.
pub enum Wet {
    /// Silence for good: [`Mode::Bypass`], no IR, or a preparation that could
    /// not be queued or failed (each says so in a guard line).
    Dry,
    /// The worker prepares the engine; silence until it is handed over.
    Pending(Pending),
    Ready(Box<Convolver>),
}

/// A stream waiting for its engine.
pub struct Pending {
    handoff: Arc<Handoff>,
    /// Blocks completed dry so far.
    dry_blocks: u64,
}

impl Drop for Pending {
    /// A stream deactivated (or handed its engine) wants no more preparation.
    fn drop(&mut self) {
        self.handoff.cancel();
    }
}

impl Wet {
    /// Takes the engine if the worker has handed it over: one atomic load per
    /// block until then, and never a wait (see the INVARIANT on [`Handoff`]).
    fn poll(&mut self) {
        let Wet::Pending(p) = self else { return };
        if let Some(conv) = p.handoff.take() {
            tracing::info!(
                dry_blocks = p.dry_blocks,
                activation_to_wet_us = p.handoff.queued_at.elapsed().as_micros() as u64,
                "audio DSP stream convolving (U27)"
            );
            *self = Wet::Ready(conv);
        } else if p.handoff.failed() {
            *self = Wet::Dry;
        }
    }

    /// Whether this block convolves (and so reads the title's input).
    fn wet(&self) -> bool {
        matches!(self, Wet::Ready(_))
    }
}

/// What a stream's commands have cost the submitting thread (U27 evidence).
///
/// Ownership: one per stream, touched only by its submitter. Logging is
/// bounded: a stream logs at the commands numbered `64, 128, 256, ...` and
/// the process logs one over-budget guard line.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CommandStats {
    commands: u64,
    total: Duration,
    max: Duration,
    over_budget: u64,
    copy_total: Duration,
    copy_max: Duration,
    conv_total: Duration,
    conv_max: Duration,
}

impl CommandStats {
    /// Records one command that took `took`; returns whether it was over `budget`.
    pub fn record(&mut self, took: Duration, budget: Duration) -> bool {
        self.commands += 1;
        self.total += took;
        self.max = self.max.max(took);
        let over = took > budget;
        self.over_budget += u64::from(over);
        over
    }

    /// Records the input-copy and engine-convolution phase durations of the last command.
    pub fn record_phases(&mut self, copy: Duration, conv: Duration) {
        self.copy_total += copy;
        self.copy_max = self.copy_max.max(copy);
        self.conv_total += conv;
        self.conv_max = self.conv_max.max(conv);
    }

    /// Whether the command just recorded is one whose running totals are logged.
    pub fn due(&self) -> bool {
        self.commands >= 64 && self.commands.is_power_of_two()
    }

    /// Mean command cost in microseconds.
    pub fn mean_us(&self) -> u64 {
        (self.total.as_micros() as u64)
            .checked_div(self.commands)
            .unwrap_or(0)
    }

    /// Mean input-copy phase cost in microseconds.
    pub fn copy_mean_us(&self) -> u64 {
        (self.copy_total.as_micros() as u64)
            .checked_div(self.commands)
            .unwrap_or(0)
    }

    /// Mean convolution/engine phase cost in microseconds.
    pub fn conv_mean_us(&self) -> u64 {
        (self.conv_total.as_micros() as u64)
            .checked_div(self.commands)
            .unwrap_or(0)
    }
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    engine: Engine,
    /// One block of input, copied out of the title's buffer.
    input: Vec<f32>,
    stats: CommandStats,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

/// Connects to the DSP.
///
/// Preconditions: `base` non-null with `base_length` in
/// `0x1_0000..=0x1F40_0000`, `ir_seconds <= 128`, `max_streams <= 256`,
/// `max_channels <= 2` (else `E_INVALIDARG`); `out` non-null (else
/// `E_POINTER`). Postcondition: `*out` is a connection carrying the
/// `BOXON_XDSP` / `BOXON_XDSP_IR_LAYOUT` settings read now.
pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    connect(
        base,
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        out,
        Settings::from_env(),
    )
}

fn connect(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
    settings: Settings,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        mode = ?settings.mode,
        ir_layout = ?settings.layout,
        base = format_args!("{:#x}", base as usize),
        base_slow = prep::cpu_read_slow(base as usize, base_length as usize),
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
        settings,
        sink: Sink::Worker,
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

/// Disconnects. Precondition: every stream of `dsp` is deactivated.
pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

/// Builds a stream's engine; `Err` is the activation's failure code.
///
/// Runs on the title's thread and never reads the IR: a convolution stream
/// with an IR gets [`Wet::Pending`] and its preparation is queued on `sink`.
fn engine(desc: &StreamDesc, settings: Settings, sink: &Sink) -> Result<Engine, HRESULT> {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let (ir_floats, ir) = (desc.ir_floats, desc.ir);
    if kind != CONVOLUTION {
        let inverse = options & NOT_FOR_CONVOLUTION != 0;
        return Ok(Engine::Transform(Box::new(Transform::new(
            frames as usize,
            inverse,
        ))));
    }
    let desc_key = probe::Desc {
        kind,
        options,
        frames,
        channels,
        ir_floats,
    };
    if settings.mode == Mode::Bypass {
        probe::log_guard(
            "BOXON_XDSP=bypass",
            "convolution streams output silence with the usual ticket completion",
            &format!("first stream: {desc_key:?}, IR not decoded"),
        );
        return Ok(Engine::Convolution(Wet::Dry));
    }
    if ir_floats > MAX_IR_FLOATS {
        probe::log_guard(
            "ir_floats over MAX_IR_FLOATS",
            "activation refused (E_OUTOFMEMORY)",
            &format!("ir_floats {ir_floats} > {MAX_IR_FLOATS}; {desc_key:?}"),
        );
        return Err(E_OUTOFMEMORY);
    }
    if ir.is_null() || ir_floats == 0 {
        probe::log_guard(
            "no IR",
            "the stream's reverb is silence",
            &format!("ir null: {}, {desc_key:?}", ir.is_null()),
        );
        return Ok(Engine::Convolution(Wet::Dry));
    }
    let ir_channels = if options & STEREO_OPTIONS != 0 {
        channels
    } else {
        1
    } as usize;
    // INVARIANT (#219): the title's thread never reads the IR. It lives in
    // memory `umem` may place in VRAM or write-combined GTT, where the CPU
    // reads `1.2-12.6 MB/s` (U27: in-place passes held the title's audio
    // thread `6-15 s` per activation and the title stopped presenting). The
    // `prep` worker copies it once, summarizes and decodes the copy, and
    // hands the engine over; the stream is dry until then. Asserted by
    // `tests::activation_returns_before_preparation_and_blocks_stay_dry_until_the_handoff`
    // and `tests::the_title_thread_never_reads_the_ir`.
    // Drift probe (U27, read-only): the worker copies the IR some ms later; keep its two edges
    // now (one descriptor at a time, only while a summary line is still wanted) to compare. Two
    // tiny fault-safe reads, never retried; the time is part of `XDspActivate`'s own budget.
    let edge_started = Instant::now();
    let edges = if probe::summary_pending(desc_key) {
        prep::snapshot(ir as usize, ir_floats as usize)
    } else {
        None
    };
    let edge_us = edge_started.elapsed().as_micros() as u64;
    let handoff = Arc::new(Handoff::new());
    let job = Job {
        ir: ir as usize,
        ir_floats: ir_floats as usize,
        ir_channels,
        frames: frames as usize,
        channels: channels as usize,
        layout: settings.layout,
        desc: desc_key,
        edges,
        edge_us,
        handoff: Arc::clone(&handoff),
    };
    if sink.submit(job).is_err() {
        probe::log_guard(
            "XDsp IR preparation not queued",
            "the stream stays dry (the preparation queue is full or its thread could not start)",
            &format!("max queued {}; {desc_key:?}", prep::MAX_QUEUED),
        );
        return Ok(Engine::Convolution(Wet::Dry));
    }
    Ok(Engine::Convolution(Wet::Pending(Pending {
        handoff,
        dry_blocks: 0,
    })))
}

/// Activates a stream.
///
/// Preconditions: `status`/`stream` non-null (else `E_POINTER`); `dsp`,
/// `desc` non-null and `desc` a valid shape (see the module docs; else
/// `E_INVALIDARG`); the IR (`ir`, `ir_floats`) readable until the stream's
/// engine is handed over or the stream is deactivated (a page that is not
/// readable then leaves the stream dry, with a guard line; it never faults).
/// Fewer than `max_streams` active (else `E_OUTOFMEMORY`), and an IR the
/// host can hold (else `E_OUTOFMEMORY`). Postcondition: `*stream` is a
/// stream whose state starts silent and `*status` its status block (all
/// zero, `result` `S_OK`), valid until `XDspDeactivate`. The IR is not read
/// here: the [`prep`] worker copies it once, soon after (the `decoded`
/// line's `handoff_us`), and later writes to it do not change the stream.
/// Until the engine is handed over the stream's blocks are dry.
pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels, ir_floats, ir) = (
        desc.kind,
        desc.options,
        desc.frames,
        desc.channels,
        desc.ir_floats,
        desc.ir,
    );
    tracing::info!(
        kind,
        options,
        frames,
        channels,
        ir_floats,
        ir = format_args!("{:#x}", ir as usize),
        ir_slow = prep::cpu_read_slow(ir as usize, (ir_floats as usize).saturating_mul(4)),
        thread = ?std::thread::current().id(),
        "audio DSP stream activated"
    );
    // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
    let conn = unsafe { &*dsp };
    {
        let mut active = conn.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= conn.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let started = Instant::now();
    let engine = match engine(desc, conn.settings, &conn.sink) {
        Ok(engine) => engine,
        Err(hr) => {
            *conn.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
            return hr;
        }
    };
    let took = started.elapsed();
    if took > ACTIVATION_BUDGET {
        probe::log_guard(
            "XDspActivate over budget",
            "the title's thread waited on the activation (the IR is prepared off it)",
            &format!(
                "{} us > {} us; kind {kind}, frames {frames}, channels {channels}, ir_floats {ir_floats}",
                took.as_micros(),
                ACTIVATION_BUDGET.as_micros()
            ),
        );
    }
    let new = Box::new(Stream {
        dsp,
        frames,
        channels,
        status: Box::new(Status {
            submitted: AtomicU32::new(0),
            completed: AtomicU32::new(0),
            reserved: AtomicU32::new(0),
            result: AtomicI32::new(S_OK),
        }),
        engine,
        input: vec![0.0; (frames * channels) as usize],
        stats: CommandStats::default(),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

/// Deactivates a stream; its status block is gone afterwards.
pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once. Dropping a pending
    // engine cancels its preparation without waiting for the worker.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Runs one command to completion.
///
/// Preconditions: `stream` from `XDspActivate` and `command` non-null
/// (else `E_INVALIDARG`); one submitter per stream at a time; a non-null
/// `input` / `output` holds `frames * channels` floats (they may overlap).
/// A null input is silence; a null output still advances the stream.
/// Postconditions: the output block is written, then `result` is `S_OK`,
/// then `completed` equals the new ticket, which is also `*ticket`. A dry
/// convolution block (bypass, or the engine not yet handed over) writes
/// silence and does not read the input.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    let started = Instant::now();
    let status = &*stream.status;
    let next = status.submitted.load(Ordering::Relaxed).wrapping_add(1);
    status.submitted.store(next, Ordering::Release);
    let samples = (stream.frames * stream.channels) as usize;
    let reads_input = match &mut stream.engine {
        Engine::Convolution(wet) => {
            wet.poll();
            wet.wet()
        }
        Engine::Transform(_) => true,
    };
    let copy_started = Instant::now();
    if !reads_input {
        // A dry block: the title's input is not needed (and is slow to read, U27).
    } else if command.input.is_null() {
        stream.input.fill(0.0);
    } else {
        // SAFETY: the title's input block; copied before the output is
        // borrowed, so the two may be the same memory.
        unsafe { std::ptr::copy_nonoverlapping(command.input, stream.input.as_mut_ptr(), samples) };
    }
    let copy_took = copy_started.elapsed();
    let output = if command.output.is_null() {
        None
    } else {
        // SAFETY: the title's output buffer holds one block of the stream.
        Some(unsafe { std::slice::from_raw_parts_mut(command.output, samples) })
    };
    let conv_started = Instant::now();
    match &mut stream.engine {
        Engine::Convolution(Wet::Ready(conv)) => {
            conv.process(Some(&stream.input), output, command.gains)
        }
        Engine::Convolution(wet) => {
            if let Wet::Pending(p) = wet {
                p.dry_blocks += 1;
            }
            if let Some(out) = output {
                out.fill(0.0);
            }
        }
        Engine::Transform(t) => t.process(&stream.input, output),
    }
    let conv_took = conv_started.elapsed();
    // INVARIANT (#219): the title polls `completed` from other threads and
    // then reads the output block, so `completed` is stored last, with
    // release ordering, after every output sample and `result`. Never
    // complete a ticket before its output is written (a torn block) or
    // defer it past this return (the title counts that as an overrun).
    status.result.store(S_OK, Ordering::Release);
    status.completed.store(next, Ordering::Release);
    let took = started.elapsed();
    if stream.stats.record(took, COMMAND_BUDGET) {
        probe::log_guard_with(
            "XDspSubmitCommand over budget",
            "the submitting thread waited on one block (it still completes inline)",
            || {
                format!(
                    "{} us > {} us; frames {}, channels {}",
                    took.as_micros(),
                    COMMAND_BUDGET.as_micros(),
                    stream.frames,
                    stream.channels
                )
            },
        );
    }
    stream.stats.record_phases(copy_took, conv_took);
    if stream.stats.due() {
        tracing::info!(
            commands = stream.stats.commands,
            mean_us = stream.stats.mean_us(),
            max_us = stream.stats.max.as_micros() as u64,
            over_budget = stream.stats.over_budget,
            copy_mean_us = stream.stats.copy_mean_us(),
            copy_max_us = stream.stats.copy_max.as_micros() as u64,
            conv_mean_us = stream.stats.conv_mean_us(),
            conv_max_us = stream.stats.conv_max.as_micros() as u64,
            frames = stream.frames,
            channels = stream.channels,
            "audio DSP command cost (U27)"
        );
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}
