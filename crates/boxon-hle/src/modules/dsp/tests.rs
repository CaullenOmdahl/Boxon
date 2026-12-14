//! Synthetic tests for the audio DSP (#219): the convolution engine against
//! a direct (naive) convolution, the block transform, and the `XDsp*` ABI as
//! a title drives it, and the impulse response's preparation off the title's
//! thread (`prep`). All data is generated here.
//!
//! The ABI tests use a manual preparation sink: `Conn::activate` runs the
//! queued preparation at once (the engine is handed over at the first
//! block), `Conn::activate_pending` leaves it queued for the test to run.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use super::conv::{Convolver, Ir, IrLayout};
use super::fft::{RealFft, pack};
use super::prep::Queue;
use std::time::{Duration, Instant};

use super::*;

// --- Allocation counting (steady-state zero-allocation proof) -------------

struct Counting;

thread_local! {
    /// `Some(n)` while this thread counts its allocations.
    static ALLOCS: Cell<Option<usize>> = const { Cell::new(None) };
}

fn bump() {
    let _ = ALLOCS.try_with(|c| {
        if let Some(n) = c.get() {
            c.set(Some(n + 1));
        }
    });
}

// SAFETY: forwards to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bump();
        // SAFETY: forwarded.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        bump();
        // SAFETY: forwarded.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        bump();
        // SAFETY: forwarded.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// Allocations `f` makes on this thread.
fn allocations(f: impl FnOnce()) -> usize {
    ALLOCS.with(|c| c.set(Some(0)));
    f();
    ALLOCS.with(|c| c.replace(None)).unwrap_or(0)
}

// --- Signals and references ------------------------------------------------

fn noise(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

/// A linear sine sweep from 20 Hz to 16 kHz at 48 kHz.
fn sweep(len: usize) -> Vec<f32> {
    let rate = 48_000.0f64;
    let (f0, f1) = (20.0f64, 16_000.0f64);
    let t_end = len as f64 / rate;
    (0..len)
        .map(|i| {
            let t = i as f64 / rate;
            let phase = 2.0 * std::f64::consts::PI * (f0 * t + (f1 - f0) * t * t / (2.0 * t_end));
            (0.8 * phase.sin()) as f32
        })
        .collect()
}

/// Direct linear convolution, `x.len()` outputs.
fn naive(x: &[f32], h: &[f32]) -> Vec<f32> {
    (0..x.len())
        .map(|i| {
            let mut acc = 0.0f64;
            for (j, &hj) in h.iter().enumerate().take(i + 1) {
                acc += f64::from(hj) * f64::from(x[i - j]);
            }
            acc as f32
        })
        .collect()
}

/// `taps` as Scarlett's sliding-window spectrum layout for blocks of `n` frames:
/// partition `p` is the packed forward FFT of `[taps[(p-1)n..pn], taps[pn..(p+1)n]]`
/// (`taps[-n..0] = 0`), with one trailing tail partition `[taps[(raw-1)n..raw*n], zeros(n)]`
/// so the final `n - 1` samples of a finite tap IR ring out cleanly.
fn to_spectrum(taps: &[f32], n: usize) -> Vec<f32> {
    if taps.is_empty() {
        return Vec::new();
    }
    let fft = RealFft::new(2 * n);
    let (mut re, mut im) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    let parts = taps.len().div_ceil(n) + 1;
    let mut out = Vec::new();
    for p in 0..parts {
        let mut window = vec![0.0; 2 * n];
        if p > 0 {
            let prev_start = (p - 1) * n;
            if prev_start < taps.len() {
                let prev = &taps[prev_start..(p * n).min(taps.len())];
                window[..prev.len()].copy_from_slice(prev);
            }
        }
        let cur_start = p * n;
        if cur_start < taps.len() {
            let cur = &taps[cur_start..((p + 1) * n).min(taps.len())];
            window[n..n + cur.len()].copy_from_slice(cur);
        }
        fft.forward(&window, &mut re, &mut im);
        let mut packed = vec![0.0; 2 * n];
        pack(&re, &im, &mut packed);
        out.extend(packed);
    }
    out
}

fn ir_floats(taps: &[&[f32]], n: usize, layout: IrLayout) -> Vec<f32> {
    // Planar, every channel padded to whole partitions.
    let len = taps.iter().map(|t| t.len()).max().unwrap_or(0).div_ceil(n) * n;
    let mut out = Vec::new();
    for t in taps {
        let mut padded = t.to_vec();
        padded.resize(len, 0.0);
        match layout {
            IrLayout::Time => out.extend(padded),
            IrLayout::Spectrum => out.extend(to_spectrum(&padded, n)),
        }
    }
    out
}

fn convolver(n: usize, layout: IrLayout, taps: &[&[f32]], channels: usize) -> Convolver {
    let fft = RealFft::new(2 * n);
    let floats = ir_floats(taps, n, layout);
    let ir = Ir::decode(&fft, layout, &floats, taps.len()).unwrap();
    Convolver::new(fft, ir, channels).unwrap()
}

/// Runs `x` (interleaved) through `conv` block by block.
fn run(conv: &mut Convolver, x: &[f32], channels: usize, gains: [f32; 2]) -> Vec<f32> {
    let block = conv.frames() * channels;
    let mut out = vec![0.0; x.len()];
    for (i, o) in x.chunks(block).zip(out.chunks_mut(block)) {
        conv.process(Some(i), Some(o), gains);
    }
    out
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    let peak = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let tol = 2e-4 * peak;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "{what}: sample {i}: got {g}, want {w}"
        );
    }
}

// --- Engine ----------------------------------------------------------------

#[test]
fn convolution_matches_a_direct_convolution_across_partition_boundaries() {
    for n in [512usize, 1024] {
        for len in [1, n - 1, n, n + 1, 2 * n, 3 * n + 7] {
            for layout in [IrLayout::Spectrum, IrLayout::Time] {
                let h = noise(len, len as u32);
                let x = noise((len.div_ceil(n) + 3) * n, 99);
                let mut conv = convolver(n, layout, &[&h], 1);
                let got = run(&mut conv, &x, 1, [1.0, 1.0]);
                assert_close(&got, &naive(&x, &h), &format!("n {n} len {len} {layout:?}"));
            }
        }
    }
}

#[test]
fn dirac_impulse_is_recovered_with_gain_and_sample_accurate_delay() {
    let n = 512;
    for delay in [0usize, 1, n - 1, n, n + 37, 3 * n - 1] {
        let mut h = vec![0.0; delay + 1];
        h[delay] = 1.0;
        let x = sweep(6 * n * 2);
        let mut conv = convolver(n, IrLayout::Spectrum, &[&h], 2);
        let gains = [0.5, -2.0];
        let got = run(&mut conv, &x, 2, gains);
        for i in 0..x.len() / 2 {
            for c in 0..2 {
                let want = if i >= delay {
                    gains[c] * x[(i - delay) * 2 + c]
                } else {
                    0.0
                };
                let g = got[i * 2 + c];
                assert!(
                    (g - want).abs() < 1e-5,
                    "delay {delay} frame {i} ch {c}: {g} vs {want}"
                );
            }
        }
    }
}

#[test]
fn sine_sweep_has_no_discontinuity_at_block_seams() {
    let n = 1024;
    let blocks = 12;
    let x = sweep(blocks * n);
    // A short smoothing IR spanning a partition boundary.
    let h: Vec<f32> = (0..n + 64)
        .map(|i| (-(i as f32) / 200.0).exp() / 60.0)
        .collect();
    let mut conv = convolver(n, IrLayout::Spectrum, &[&h], 1);
    let got = run(&mut conv, &x, 1, [1.0, 1.0]);
    assert_close(&got, &naive(&x, &h), "sweep");
    let step = |i: usize| (got[i] - got[i - 1]).abs();
    let interior = (1..got.len())
        .filter(|i| i % n != 0)
        .map(step)
        .fold(0.0f32, f32::max);
    for b in 1..blocks {
        assert!(
            step(b * n) <= interior + 1e-4,
            "click at seam {b}: {} > {interior}",
            step(b * n)
        );
    }
}

#[test]
fn stereo_takes_one_ir_per_channel_or_shares_one() {
    let n = 512;
    let (hl, hr) = (noise(700, 1), noise(300, 2));
    let x = noise(5 * n * 2, 3);
    let (xl, xr): (Vec<f32>, Vec<f32>) = x.chunks(2).map(|f| (f[0], f[1])).unzip();
    let gains = [0.75, 1.5];
    let scaled = |v: Vec<f32>, g: f32| v.into_iter().map(|s| s * g).collect::<Vec<_>>();

    let mut two = convolver(n, IrLayout::Spectrum, &[&hl, &hr], 2);
    let got = run(&mut two, &x, 2, gains);
    let (gl, gr): (Vec<f32>, Vec<f32>) = got.chunks(2).map(|f| (f[0], f[1])).unzip();
    assert_close(&gl, &scaled(naive(&xl, &hl), gains[0]), "left, own IR");
    assert_close(&gr, &scaled(naive(&xr, &hr), gains[1]), "right, own IR");

    let mut shared = convolver(n, IrLayout::Spectrum, &[&hl], 2);
    let got = run(&mut shared, &x, 2, gains);
    let (gl, gr): (Vec<f32>, Vec<f32>) = got.chunks(2).map(|f| (f[0], f[1])).unzip();
    assert_close(&gl, &scaled(naive(&xl, &hl), gains[0]), "left, shared IR");
    assert_close(&gr, &scaled(naive(&xr, &hl), gains[1]), "right, shared IR");
}

#[test]
fn tail_rings_across_silent_and_unwritten_blocks_and_a_new_stream_starts_clean() {
    let n = 512;
    let h = noise(3 * n, 5);
    let mut x = noise(n, 6);
    x.resize(5 * n, 0.0);
    let want = naive(&x, &h);
    let mut conv = convolver(n, IrLayout::Spectrum, &[&h], 1);
    let mut got = vec![0.0; 5 * n];
    // Block 0's output is not written; blocks 1.. have no input.
    conv.process(Some(&x[..n]), None, [1.0, 1.0]);
    for b in 1..5 {
        conv.process(None, Some(&mut got[b * n..(b + 1) * n]), [1.0, 1.0]);
    }
    assert_close(&got[n..], &want[n..], "tail");
    assert!(
        got[4 * n..].iter().all(|v| v.abs() < 1e-5),
        "the tail ends with the IR"
    );

    // A fresh convolver for the same IR carries nothing over.
    let mut fresh = convolver(n, IrLayout::Spectrum, &[&h], 1);
    assert_close(&run(&mut fresh, &x, 1, [1.0, 1.0]), &want, "fresh");
}

#[test]
fn empty_ir_and_partial_spectrum_partitions() {
    let n = 512;
    let fft = RealFft::new(2 * n);
    let empty = Ir::decode(&fft, IrLayout::Spectrum, &[], 1).unwrap();
    assert_eq!(empty.partitions(), 0);
    let mut conv = Convolver::new(fft, empty, 2).unwrap();
    let mut out = vec![1.0; 2 * n];
    conv.process(Some(&noise(2 * n, 1)), Some(&mut out), [1.0, 1.0]);
    assert!(out.iter().all(|&v| v == 0.0));

    // A trailing partial spectrum partition is dropped; partial taps are padded.
    let fft = RealFft::new(2 * n);
    let floats = vec![0.25; 2 * 2 * n + 5];
    assert_eq!(
        Ir::decode(&fft, IrLayout::Spectrum, &floats, 1)
            .unwrap()
            .partitions(),
        2
    );
    assert_eq!(
        Ir::decode(&fft, IrLayout::Time, &floats, 1)
            .unwrap()
            .partitions(),
        6
    );
    // Planar stereo halves.
    assert_eq!(
        Ir::decode(&fft, IrLayout::Spectrum, &floats, 2)
            .unwrap()
            .partitions(),
        1
    );
}

#[test]
fn non_finite_input_and_ir_values_do_not_poison_the_stream() {
    let n = 512;
    let mut h = noise(n + 3, 1);
    h[10] = f32::NAN;
    let fft = RealFft::new(2 * n);
    let ir = Ir::decode(&fft, IrLayout::Time, &h, 1).unwrap();
    let mut conv = Convolver::new(fft, ir, 1).unwrap();
    let mut x = noise(4 * n, 2);
    x[5] = f32::INFINITY;
    x[n + 9] = f32::NAN;
    let got = run(&mut conv, &x, 1, [1.0, 1.0]);
    assert!(got.iter().all(|v| v.is_finite()));
    let (mut hc, mut xc) = (h.clone(), x.clone());
    conv::sanitize(&mut hc);
    assert_eq!(conv::sanitize(&mut xc), 2);
    assert_close(&got, &naive(&xc, &hc), "sanitized");
}

/// INVARIANT (#219) regression: a fading mix (samples in the denormal range,
/// or small enough that their products are) and an IR with denormal bins
/// never put a subnormal operand into the multiply-accumulate.
#[test]
fn tiny_input_and_ir_values_never_reach_the_delay_line_as_denormals() {
    let n = 512;
    for layout in [IrLayout::Spectrum, IrLayout::Time] {
        let mut h = noise(3 * n, 1);
        // Subnormal taps, and (spectrum layout) subnormal bins.
        for v in h.iter_mut().skip(n).step_by(3) {
            *v = 1e-40;
        }
        let fft = RealFft::new(2 * n);
        let mut floats = ir_floats(&[&h], n, layout);
        if layout == IrLayout::Spectrum {
            for v in floats.iter_mut().skip(2 * n).step_by(5) {
                *v = -3e-39;
            }
        }
        let ir = Ir::decode(&fft, layout, &floats, 1).unwrap();
        let mut conv = Convolver::new(fft, ir, 2).unwrap();
        assert_eq!(conv.subnormals(), 0, "{layout:?}: IR bins are flushed");
        let loud = noise(2 * n, 2);
        let mut out = vec![0.0; 2 * n];
        conv.process(Some(&loud), Some(&mut out), [1.0, 1.0]);
        for scale in [1e-39f32, 1e-30, 1e-20] {
            let tiny: Vec<f32> = noise(2 * n, 3).iter().map(|v| v * scale).collect();
            for _ in 0..4 {
                conv.process(Some(&tiny), Some(&mut out), [1.0, 1.0]);
                assert_eq!(conv.subnormals(), 0, "{layout:?}: input scale {scale}");
                assert!(out.iter().all(|v| v.is_finite()));
            }
        }
    }
    assert_eq!(conv::clean(f32::MIN_POSITIVE / 2.0), 0.0);
    assert_eq!(conv::clean(-1e-19), 0.0);
    assert_eq!(conv::clean(f32::NAN), 0.0);
    assert_eq!(conv::clean(f32::NEG_INFINITY), 0.0);
    assert_eq!(conv::clean(-0.25), -0.25);
    assert_eq!(conv::clean(conv::FLUSH_BELOW), conv::FLUSH_BELOW);
}

// --- ABI ---------------------------------------------------------------------

struct Conn {
    dsp: *mut Dsp,
    _base: Vec<u8>,
    /// The connection's preparation queue, run by the test.
    jobs: Arc<Queue>,
}

impl Conn {
    /// A connection whose IR preparations wait in `jobs` until the test runs them.
    fn new(mode: Mode, max_streams: u32) -> Self {
        let conn = Self::with_worker(mode, max_streams);
        // SAFETY: the connection was just made; no stream exists yet.
        unsafe { (*conn.dsp).sink = Sink::Manual(Arc::clone(&conn.jobs)) };
        conn
    }

    /// A connection as a title gets it: the process-wide worker thread prepares.
    fn with_worker(mode: Mode, max_streams: u32) -> Self {
        let mut base = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        let settings = Settings {
            mode,
            layout: IrLayout::Spectrum,
        };
        assert_eq!(
            connect(
                base.as_mut_ptr().cast(),
                0x1_0000,
                24,
                max_streams,
                2,
                &mut dsp,
                settings
            ),
            S_OK
        );
        Self {
            dsp,
            _base: base,
            jobs: Arc::new(Queue::new(prep::MAX_QUEUED)),
        }
    }

    /// Activates and runs the queued preparation (the engine is handed over at the first block).
    fn activate(&self, desc: &StreamDesc) -> Result<(*const Status, *mut Stream), HRESULT> {
        let r = self.activate_pending(desc);
        self.prepare();
        r
    }

    /// Activates and leaves the preparation queued.
    fn activate_pending(&self, desc: &StreamDesc) -> Result<(*const Status, *mut Stream), HRESULT> {
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        match XDspActivate(self.dsp, desc, &mut status, &mut stream) {
            S_OK => Ok((status, stream)),
            hr => Err(hr),
        }
    }

    /// Runs every queued preparation, as the worker would.
    fn prepare(&self) {
        while let Some(job) = self.jobs.try_pop() {
            prep::run(job);
        }
    }
}

impl Drop for Conn {
    fn drop(&mut self) {
        assert_eq!(XDspDisconnect(self.dsp), S_OK);
    }
}

fn desc(kind: u32, options: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
    StreamDesc {
        kind,
        options,
        frames,
        channels,
        ir_floats: ir.len() as u32,
        ir: if ir.is_empty() {
            std::ptr::null()
        } else {
            ir.as_ptr()
        },
    }
}

/// Submits one block; returns the ticket.
fn submit(
    stream: *mut Stream,
    gains: [f32; 2],
    input: Option<&[f32]>,
    output: Option<&mut [f32]>,
) -> u32 {
    let command = Command {
        gains,
        input: input.map_or(std::ptr::null(), <[f32]>::as_ptr),
        output: output.map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr),
        reserved: 0,
    };
    let mut ticket = 0;
    assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
    ticket
}

fn status_words(status: *const Status) -> (u32, u32, HRESULT) {
    // SAFETY: a live stream's status block.
    let s = unsafe { &*status };
    (
        s.submitted.load(Ordering::Acquire),
        s.completed.load(Ordering::Acquire),
        s.result.load(Ordering::Acquire),
    )
}

#[test]
fn status_block_layout_is_four_words() {
    assert_eq!(std::mem::size_of::<Status>(), 16);
    let s = Status {
        submitted: AtomicU32::new(0),
        completed: AtomicU32::new(0),
        reserved: AtomicU32::new(0),
        result: AtomicI32::new(0),
    };
    let base = &s as *const Status as usize;
    assert_eq!(&s.completed as *const AtomicU32 as usize - base, 4);
    assert_eq!(&s.result as *const AtomicI32 as usize - base, 12);
    assert_eq!(std::mem::size_of::<StreamDesc>(), 28);
    assert_eq!(std::mem::size_of::<Command>(), 32);
}

/// The title's path end to end: a forward block transform stream turns each
/// IR partition into the spectrum layout, a convolution stream takes it, and
/// a Dirac IR returns the input delayed and scaled by the gains.
#[test]
fn transform_prepared_ir_convolves_a_dirac_through_the_abi() {
    for (frames, channels, options) in [(0x400u32, 2u32, 2u32), (0x200, 1, 0), (0x400, 2, 8)] {
        let n = frames as usize;
        let conn = Conn::new(Mode::On, 8);
        let (_, fwd) = conn.activate(&desc(2, 0, 2 * frames, 1, &[])).unwrap();
        let delay = n + 37;
        let ir_channels = if options & STEREO_OPTIONS != 0 {
            channels as usize
        } else {
            1
        };
        let mut ir = Vec::new();
        for _ in 0..ir_channels {
            for p in 0..3 {
                // Scarlett sliding 2N window `[h[(p-1)N..pN], h[pN..(p+1)N]]` (`h[-N..0] = 0`).
                let mut window = vec![0.0; 2 * n];
                if p > 0 && p - 1 == delay / n {
                    window[delay % n] = 1.0;
                }
                if p == delay / n {
                    window[n + delay % n] = 1.0;
                }
                let mut spectrum = vec![0.0; 2 * n];
                submit(fwd, [0.0, 0.0], Some(&window), Some(&mut spectrum));
                ir.extend(spectrum);
            }
        }
        assert_eq!(XDspDeactivate(fwd), S_OK);
        let (status, conv) = conn
            .activate(&desc(CONVOLUTION, options, frames, channels, &ir))
            .unwrap();
        drop(ir); // The stream keeps its own copy.
        let ch = channels as usize;
        let x = sweep(5 * n * ch);
        let gains = [0.5, 0.25];
        let mut got = vec![0.0; x.len()];
        for (b, (i, o)) in x.chunks(n * ch).zip(got.chunks_mut(n * ch)).enumerate() {
            let ticket = submit(conv, gains, Some(i), Some(o));
            assert_eq!(ticket, b as u32 + 1);
            assert_eq!(status_words(status), (ticket, ticket, S_OK));
        }
        for i in 0..x.len() / ch {
            for c in 0..ch {
                let want = if i >= delay {
                    gains[c] * x[(i - delay) * ch + c]
                } else {
                    0.0
                };
                assert!(
                    (got[i * ch + c] - want).abs() < 1e-5,
                    "frames {frames} frame {i} ch {c}"
                );
            }
        }
        assert_eq!(XDspDeactivate(conv), S_OK);
    }
}

#[test]
fn block_transform_forward_and_inverse_round_trip() {
    let conn = Conn::new(Mode::Bypass, 4);
    for frames in [0x200u32, 0x400, 0x800] {
        let n = frames as usize;
        let (_, fwd) = conn.activate(&desc(2, 0, frames, 1, &[])).unwrap();
        let (_, inv) = conn
            .activate(&desc(2, NOT_FOR_CONVOLUTION, frames, 1, &[]))
            .unwrap();
        let x = noise(n, frames);
        let mut spectrum = vec![0.0; n];
        submit(fwd, [1.0, 1.0], Some(&x), Some(&mut spectrum));
        // Forward is the unscaled DFT in the packed layout; Bypass does not touch transforms.
        let fft = RealFft::new(n);
        let (mut re, mut im) = (vec![0.0; n / 2 + 1], vec![0.0; n / 2 + 1]);
        fft.forward(&x, &mut re, &mut im);
        let mut want = vec![0.0; n];
        pack(&re, &im, &mut want);
        assert_eq!(spectrum, want);
        let mut back = vec![0.0; n];
        submit(inv, [0.0, 0.0], Some(&spectrum), Some(&mut back));
        assert_close(&back, &x, "inverse");
        // In place: input and output are the same buffer.
        let mut buf = x.clone();
        let p = buf.as_mut_ptr();
        let command = Command {
            gains: [1.0, 1.0],
            input: p,
            output: p,
            reserved: 0,
        };
        assert_eq!(XDspSubmitCommand(fwd, &command, std::ptr::null_mut()), S_OK);
        assert_eq!(buf, want);
        assert_eq!(XDspDeactivate(fwd), S_OK);
        assert_eq!(XDspDeactivate(inv), S_OK);
    }
}

/// Custom "Bypass (Dry)": silence out, the same ticket completion as `On`.
#[test]
fn bypass_outputs_silence_with_identical_ticket_completion() {
    let n = 0x400usize;
    let ir = to_spectrum(&noise(2 * n, 4), n);
    let (on, bypass) = (Conn::new(Mode::On, 2), Conn::new(Mode::Bypass, 2));
    // The IR stays alive until its preparation has read it.
    let stereo_ir = [ir.clone(), ir].concat();
    let d = desc(CONVOLUTION, 2 | 8, 0x400, 2, &stereo_ir);
    let (s_on, on_stream) = on.activate(&d).unwrap();
    let (s_by, by_stream) = bypass.activate(&d).unwrap();
    let x = noise(2 * n, 9);
    for _ in 0..4 {
        let (mut out_on, mut out_by) = (vec![1.0; 2 * n], vec![1.0; 2 * n]);
        let t_on = submit(on_stream, [1.0, 1.0], Some(&x), Some(&mut out_on));
        let t_by = submit(by_stream, [1.0, 1.0], Some(&x), Some(&mut out_by));
        assert_eq!(t_on, t_by);
        assert_eq!(status_words(s_on), status_words(s_by));
        assert_eq!(status_words(s_by), (t_by, t_by, S_OK));
        assert!(out_by.iter().all(|&v| v == 0.0), "bypass is dry");
        assert!(out_on.iter().any(|&v| v != 0.0), "on is wet");
    }
    assert_eq!(XDspDeactivate(on_stream), S_OK);
    assert_eq!(XDspDeactivate(by_stream), S_OK);
}

#[test]
fn activation_validates_shapes_limits_and_pointers() {
    let conn = Conn::new(Mode::On, 2);
    let ir = vec![0.0f32; 0x800];
    let bad = |d: &StreamDesc| conn.activate(d).err();
    // Convolution: 512/1024 frames, 1-2 channels, no option 4, stereo options need stereo.
    assert_eq!(
        bad(&desc(CONVOLUTION, 0, 0x800, 1, &ir)),
        Some(E_INVALIDARG)
    );
    assert_eq!(
        bad(&desc(CONVOLUTION, 0, 0x300, 1, &ir)),
        Some(E_INVALIDARG)
    );
    assert_eq!(
        bad(&desc(CONVOLUTION, 0, 0x400, 3, &ir)),
        Some(E_INVALIDARG)
    );
    assert_eq!(
        bad(&desc(CONVOLUTION, 0, 0x400, 0, &ir)),
        Some(E_INVALIDARG)
    );
    assert_eq!(
        bad(&desc(CONVOLUTION, 4, 0x400, 1, &ir)),
        Some(E_INVALIDARG)
    );
    assert_eq!(
        bad(&desc(CONVOLUTION, 2, 0x400, 1, &ir)),
        Some(E_INVALIDARG)
    );
    assert_eq!(
        bad(&desc(CONVOLUTION, 8, 0x400, 1, &ir)),
        Some(E_INVALIDARG)
    );
    // Transforms: mono only.
    assert_eq!(bad(&desc(2, 0, 0x400, 2, &[])), Some(E_INVALIDARG));
    assert_eq!(bad(&desc(2, 0, 0x100, 1, &[])), Some(E_INVALIDARG));
    // An IR the host cannot hold, and the count stays right afterwards.
    let huge = StreamDesc {
        ir_floats: MAX_IR_FLOATS + 1,
        ..desc(CONVOLUTION, 0, 0x400, 1, &ir)
    };
    assert_eq!(bad(&huge), Some(E_OUTOFMEMORY));
    // Stream limit.
    let (_, a) = conn.activate(&desc(CONVOLUTION, 0, 0x400, 1, &ir)).unwrap();
    let (_, b) = conn.activate(&desc(CONVOLUTION, 0, 0x200, 1, &[])).unwrap();
    assert_eq!(bad(&desc(2, 0, 0x400, 1, &[])), Some(E_OUTOFMEMORY));
    assert_eq!(XDspDeactivate(b), S_OK);
    let (_, c) = conn.activate(&desc(2, 0, 0x400, 1, &[])).unwrap();
    // Null arguments.
    let d = desc(CONVOLUTION, 0, 0x400, 1, &ir);
    let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
    assert_eq!(
        XDspActivate(conn.dsp, &d, std::ptr::null_mut(), &mut stream),
        E_POINTER
    );
    assert_eq!(
        XDspActivate(conn.dsp, &d, &mut status, std::ptr::null_mut()),
        E_POINTER
    );
    assert_eq!(
        XDspActivate(std::ptr::null_mut(), &d, &mut status, &mut stream),
        E_INVALIDARG
    );
    assert_eq!(
        XDspActivate(conn.dsp, std::ptr::null(), &mut status, &mut stream),
        E_INVALIDARG
    );
    let command = Command {
        gains: [1.0, 1.0],
        input: std::ptr::null(),
        output: std::ptr::null_mut(),
        reserved: 0,
    };
    assert_eq!(
        XDspSubmitCommand(std::ptr::null_mut(), &command, std::ptr::null_mut()),
        E_INVALIDARG
    );
    assert_eq!(
        XDspSubmitCommand(a, std::ptr::null(), std::ptr::null_mut()),
        E_INVALIDARG
    );
    assert_eq!(XDspDeactivate(std::ptr::null_mut()), E_INVALIDARG);
    assert_eq!(XDspDisconnect(std::ptr::null_mut()), E_INVALIDARG);
    assert_eq!(XDspDeactivate(a), S_OK);
    assert_eq!(XDspDeactivate(c), S_OK);
}

#[test]
fn connect_validates_its_arguments() {
    let mut base = vec![0u8; 0x1_0000];
    let p = base.as_mut_ptr().cast();
    let mut dsp = std::ptr::null_mut();
    let s = Settings::parse(None, None);
    assert_eq!(
        connect(std::ptr::null_mut(), 0x1_0000, 24, 128, 2, &mut dsp, s),
        E_INVALIDARG
    );
    assert_eq!(connect(p, 0xFFFF, 24, 128, 2, &mut dsp, s), E_INVALIDARG);
    assert_eq!(
        connect(p, 0x1F40_0001, 24, 128, 2, &mut dsp, s),
        E_INVALIDARG
    );
    assert_eq!(
        connect(p, 0x1_0000, 0x81, 128, 2, &mut dsp, s),
        E_INVALIDARG
    );
    assert_eq!(
        connect(p, 0x1_0000, 24, 0x101, 2, &mut dsp, s),
        E_INVALIDARG
    );
    assert_eq!(connect(p, 0x1_0000, 24, 128, 3, &mut dsp, s), E_INVALIDARG);
    assert_eq!(
        connect(p, 0x1_0000, 24, 128, 2, std::ptr::null_mut(), s),
        E_POINTER
    );
}

#[test]
fn empty_or_missing_ir_is_silence_and_still_completes() {
    let conn = Conn::new(Mode::On, 2);
    let missing = StreamDesc {
        ir_floats: 0x800,
        ..desc(CONVOLUTION, 0, 0x400, 1, &[])
    };
    for d in [desc(CONVOLUTION, 0, 0x400, 1, &[]), missing] {
        let (status, s) = conn.activate(&d).unwrap();
        let mut out = vec![1.0; 0x400];
        let t = submit(s, [1.0, 1.0], Some(&noise(0x400, 1)), Some(&mut out));
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(status_words(status), (t, t, S_OK));
        // A null input and a null output still complete.
        let t2 = submit(s, [1.0, 1.0], None, None);
        assert_eq!((t2, status_words(status)), (t + 1, (t + 1, t + 1, S_OK)));
        assert_eq!(XDspDeactivate(s), S_OK);
    }
}

#[test]
fn steady_state_blocks_allocate_nothing() {
    // The counter sees an allocation when there is one.
    assert!(allocations(|| drop(std::hint::black_box(vec![0u8; 64]))) > 0);
    let n = 0x400usize;
    let conn = Conn::new(Mode::On, 2);
    let ir = to_spectrum(&noise(4 * n, 1), n);
    let stereo_ir = [ir.clone(), ir].concat();
    let (_, conv) = conn
        .activate(&desc(CONVOLUTION, 2, 0x400, 2, &stereo_ir))
        .unwrap();
    let (_, fwd) = conn.activate(&desc(2, 0, 0x800, 1, &[])).unwrap();
    let x = noise(2 * n, 2);
    let mut out = vec![0.0; 2 * n];
    // The first block takes the handed-over engine (and logs `convolving` once).
    submit(conv, [1.0, 1.0], Some(&x), Some(&mut out));
    // The one-time over-budget guard line (the unoptimised test build is slower than the
    // budget) may allocate once; it is a diagnostic, so log it before counting.
    probe::log_guard("XDspSubmitCommand over budget", "test", "pre-logged");
    let count = allocations(|| {
        for _ in 0..8 {
            submit(conv, [1.0, 1.0], Some(&x), Some(&mut out));
            submit(fwd, [1.0, 1.0], Some(&x), Some(&mut out));
        }
    });
    assert_eq!(count, 0, "XDspSubmitCommand allocated");
    assert_eq!(XDspDeactivate(conv), S_OK);
    assert_eq!(XDspDeactivate(fwd), S_OK);
}

#[test]
fn settings_parse_mode_and_layout() {
    assert_eq!(
        Settings::parse(None, None),
        Settings {
            mode: Mode::On,
            layout: IrLayout::Spectrum
        }
    );
    for v in ["bypass", " Dry ", "off", "0", "FALSE"] {
        assert_eq!(Settings::parse(Some(v), None).mode, Mode::Bypass, "{v}");
    }
    for v in ["on", "1", "true", "", "bogus"] {
        assert_eq!(Settings::parse(Some(v), None).mode, Mode::On, "{v}");
    }
    assert_eq!(Settings::parse(None, Some(" Time ")).layout, IrLayout::Time);
    assert_eq!(
        Settings::parse(None, Some("spectrum")).layout,
        IrLayout::Spectrum
    );
}

// --- Cost at realistic sizes ---------------------------------------------------

/// Whether the timing bounds below are the release ones (`cargo test --release`,
/// what `boxon-release.exe` runs) or the unoptimised test build's, `~30x` slower.
const SLACK: u32 = if cfg!(debug_assertions) { 40 } else { 1 };

/// A spectrum-layout IR of `secs` seconds per channel at `48 kHz`.
fn realistic_ir(n: usize, secs: usize, channels: usize) -> Vec<f32> {
    let taps = secs * 48_000;
    let noise = noise(taps * channels, 7);
    let per: Vec<&[f32]> = noise.chunks(taps).collect();
    ir_floats(&per, n, IrLayout::Spectrum)
}

/// The best of `reps` runs: the cost without a scheduler hiccup.
fn best_of(reps: u32, mut f: impl FnMut()) -> Duration {
    (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed()
        })
        .min()
        .unwrap()
}

#[test]
fn activation_cost_is_linear_in_the_ir_and_inside_its_budget() {
    // U27: the live log's `ir_ms = 1514..2026` is the IR's length. On the title's thread an
    // activation only queues the preparation; the worker's preparation of such an IR from
    // host memory (copy + scan + partition decode + every buffer) stays inside
    // `ACTIVATION_BUDGET` of CPU time.
    for (frames, secs) in [(1024u32, 2usize), (512, 2), (1024, 4)] {
        let floats = realistic_ir(frames as usize, secs, 2);
        let conn = Conn::new(Mode::On, 8);
        let d = desc(1, 2, frames, 2, &floats);
        // The first preparation of a descriptor is the cold one: it also runs the one-time
        // layout probe (`probe::summarize`) and first-touches every buffer.
        let activate = || {
            let t = Instant::now();
            let (_, stream) = conn.activate_pending(&d).unwrap();
            let title = t.elapsed();
            conn.prepare();
            let total = t.elapsed();
            assert_eq!(XDspDeactivate(stream), S_OK);
            (title, total)
        };
        let (first_title, first) = activate();
        let warm = best_of(5, || {
            activate();
        });
        eprintln!(
            "activate N={frames} {secs}s stereo ({} floats): title thread {first_title:?}, \
             first preparation {first:?}, warm {warm:?}",
            floats.len()
        );
        assert!(
            first_title <= Duration::from_millis(1) * SLACK,
            "the title's part of activating N={frames} {secs}s stereo took {first_title:?}"
        );
        for (what, took) in [("first", first), ("warm", warm)] {
            assert!(
                took <= ACTIVATION_BUDGET * SLACK,
                "{what} preparation of N={frames} {secs}s stereo took {took:?}"
            );
        }
    }
    // Linear, not quadratic: four times the IR costs about four times (an `O(P^2)` decode
    // would cost sixteen); the bound is machine independent.
    let cost = |secs| {
        let floats = realistic_ir(1024, secs, 2);
        let fft = RealFft::new(2048);
        best_of(5, || {
            Ir::decode(&fft, IrLayout::Spectrum, &floats, 2).unwrap();
        })
    };
    let (short, long) = (cost(2), cost(8));
    eprintln!("decode 2 s {short:?}, 8 s {long:?}");
    assert!(
        long < short * 8,
        "decode is not linear: 2 s {short:?}, 8 s {long:?}"
    );
}

#[test]
fn a_block_of_a_long_reverb_stays_inside_the_command_budget() {
    for (frames, secs) in [(1024u32, 2usize), (512, 2), (1024, 4)] {
        let floats = realistic_ir(frames as usize, secs, 2);
        let conn = Conn::new(Mode::On, 8);
        let (status, stream) = conn.activate(&desc(1, 2, frames, 2, &floats)).unwrap();
        let x = noise(frames as usize * 2, 3);
        let mut y = vec![0.0; frames as usize * 2];
        let blocks = 100;
        let total = best_of(3, || {
            for _ in 0..blocks {
                submit(stream, [1.0, 1.0], Some(&x), Some(&mut y));
            }
        });
        let per_block = total / blocks;
        eprintln!("block N={frames} {secs}s stereo: {per_block:?}");
        assert!(
            per_block <= COMMAND_BUDGET * SLACK,
            "N={frames} {secs}s block took {per_block:?}"
        );
        assert_eq!(
            status_words(status).0,
            status_words(status).1,
            "completed inline"
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
    }
}

#[test]
fn command_stats_count_over_budget_commands_and_log_at_powers_of_two() {
    let budget = Duration::from_millis(1);
    let mut stats = CommandStats::default();
    assert!(!stats.record(Duration::from_micros(200), budget));
    assert!(stats.record(Duration::from_millis(3), budget));
    assert!(
        !stats.record(budget, budget),
        "exactly the budget is inside it"
    );
    assert_eq!(
        (stats.commands, stats.over_budget, stats.max),
        (3, 1, Duration::from_millis(3))
    );
    assert_eq!(stats.mean_us(), (200 + 3000 + 1000) / 3);
    let mut logged = Vec::new();
    for _ in 3..1000 {
        stats.record(Duration::ZERO, budget);
        if stats.due() {
            logged.push(stats.commands);
        }
    }
    assert_eq!(logged, [64, 128, 256, 512]);
    assert_eq!(CommandStats::default().mean_us(), 0);
}

#[test]
fn command_stats_track_copy_and_conv_phases() {
    let budget = Duration::from_millis(1);
    let mut stats = CommandStats::default();
    assert_eq!((stats.copy_mean_us(), stats.conv_mean_us()), (0, 0));

    stats.record(Duration::from_micros(300), budget);
    stats.record_phases(Duration::from_micros(100), Duration::from_micros(200));
    stats.record(Duration::from_micros(500), budget);
    stats.record_phases(Duration::from_micros(200), Duration::from_micros(300));
    stats.record(Duration::from_micros(100), budget);
    stats.record_phases(Duration::from_micros(0), Duration::from_micros(100));

    assert_eq!(stats.copy_mean_us(), 100);
    assert_eq!(stats.copy_max, Duration::from_micros(200));
    assert_eq!(stats.conv_mean_us(), 200);
    assert_eq!(stats.conv_max, Duration::from_micros(300));
}

// --- Preparation off the title's thread (U27) ------------------------------------

/// The convolver a stream gets once its preparation is handed over: a fresh one built from the
/// same IR, fed only the blocks from the hand-off on.
fn fresh(n: usize, ir: &[f32], channels: usize, ir_channels: usize) -> Convolver {
    let fft = RealFft::new(2 * n);
    let ir = Ir::decode(&fft, IrLayout::Spectrum, ir, ir_channels).unwrap();
    Convolver::new(fft, ir, channels).unwrap()
}

#[test]
fn activation_returns_before_preparation_and_blocks_stay_dry_until_the_handoff() {
    let n = 0x400usize;
    let ir = to_spectrum(&noise(3 * n, 11), n);
    let conn = Conn::new(Mode::On, 4);
    let (status, stream) = conn.activate_pending(&desc(CONVOLUTION, 0, 0x400, 1, &ir)).unwrap();
    assert_eq!(conn.jobs.len(), 1, "activation queued the preparation");
    let x = noise(8 * n, 12);
    let blocks: Vec<&[f32]> = x.chunks(n).collect();
    // Dry while pending: every block completes inline with silence, none is skipped.
    for (b, block) in blocks[..3].iter().enumerate() {
        let mut out = vec![1.0; n];
        let t = submit(stream, [1.0, 1.0], Some(block), Some(&mut out));
        assert_eq!(t, b as u32 + 1);
        assert_eq!(status_words(status), (t, t, S_OK));
        assert!(out.iter().all(|&v| v == 0.0), "block {b} is dry while pending");
    }
    // SAFETY: the live stream; only this thread submits.
    match unsafe { &(*stream).engine } {
        Engine::Convolution(Wet::Pending(p)) => assert_eq!(p.dry_blocks, 3),
        _ => panic!("the stream is pending"),
    }
    conn.prepare();
    // From the first block after the hand-off on, the stream convolves exactly like a fresh
    // convolver fed those blocks.
    let mut want = fresh(n, &ir, 1, 1);
    for (b, block) in blocks[3..].iter().enumerate() {
        let mut out = vec![0.0; n];
        let t = submit(stream, [0.5, 0.5], Some(block), Some(&mut out));
        assert_eq!(t, b as u32 + 4);
        assert_eq!(status_words(status), (t, t, S_OK));
        let mut expect = vec![0.0; n];
        want.process(Some(block), Some(&mut expect), [0.5, 0.5]);
        assert_eq!(out, expect, "block {} after the hand-off", b + 3);
        assert!(out.iter().any(|&v| v != 0.0));
    }
    assert_eq!(XDspDeactivate(stream), S_OK);
}

#[test]
fn the_title_thread_never_reads_the_ir() {
    // The IR is read by the preparation, after activation returned: what the title writes
    // there in between is what the stream convolves with.
    let n = 0x200usize;
    let mut ir = to_spectrum(&noise(2 * n, 21), n);
    let conn = Conn::new(Mode::On, 2);
    let (_, stream) = conn.activate_pending(&desc(CONVOLUTION, 0, 0x200, 1, &ir)).unwrap();
    let later = to_spectrum(&noise(2 * n, 22), n);
    ir.copy_from_slice(&later);
    conn.prepare();
    let x = noise(n, 23);
    let mut out = vec![0.0; n];
    submit(stream, [1.0, 1.0], Some(&x), Some(&mut out));
    let mut expect = vec![0.0; n];
    fresh(n, &later, 1, 1).process(Some(&x), Some(&mut expect), [1.0, 1.0]);
    assert_eq!(out, expect);
    assert_eq!(XDspDeactivate(stream), S_OK);
    drop(ir);
}

#[test]
fn deactivating_a_pending_stream_cancels_its_preparation_without_waiting() {
    let n = 0x400usize;
    let ir = to_spectrum(&noise(2 * n, 31), n);
    let conn = Conn::new(Mode::On, 1);
    let (_, stream) = conn.activate_pending(&desc(CONVOLUTION, 0, 0x400, 1, &ir)).unwrap();
    // SAFETY: the live stream.
    let handoff = match unsafe { &(*stream).engine } {
        Engine::Convolution(Wet::Pending(p)) => Arc::clone(&p.handoff),
        _ => panic!("the stream is pending"),
    };
    let t = Instant::now();
    assert_eq!(XDspDeactivate(stream), S_OK);
    assert!(t.elapsed() < Duration::from_millis(50), "deactivation does not wait");
    assert!(handoff.cancelled());
    // The worker then skips it and publishes nothing; the stream slot is free again.
    conn.prepare();
    assert!(handoff.take().is_none() && !handoff.failed());
    let (_, again) = conn.activate(&desc(CONVOLUTION, 0, 0x400, 1, &ir)).unwrap();
    assert_eq!(XDspDeactivate(again), S_OK);
    // A result that arrives after cancellation is dropped, not handed over.
    let late = Handoff::new();
    late.cancel();
    assert!(late.take().is_none());
}

#[test]
fn the_preparation_queue_is_bounded_and_a_stream_it_cannot_take_stays_dry() {
    let n = 0x200usize;
    let ir = to_spectrum(&noise(2 * n, 41), n);
    let conn = Conn::new(Mode::On, 8);
    // SAFETY: no stream exists yet.
    unsafe { (*conn.dsp).sink = Sink::Manual(Arc::new(Queue::new(2))) };
    let d = desc(CONVOLUTION, 0, 0x200, 1, &ir);
    let streams: Vec<_> = (0..3).map(|_| conn.activate_pending(&d).unwrap().1).collect();
    // SAFETY: live streams.
    let kinds: Vec<bool> = streams
        .iter()
        .map(|&s| matches!(unsafe { &(*s).engine }, Engine::Convolution(Wet::Pending(_))))
        .collect();
    assert_eq!(kinds, [true, true, false], "the third does not fit and stays dry");
    let mut out = vec![1.0; n];
    let t = submit(streams[2], [1.0, 1.0], Some(&noise(n, 1)), Some(&mut out));
    assert_eq!(t, 1);
    assert!(out.iter().all(|&v| v == 0.0));
    for s in streams {
        assert_eq!(XDspDeactivate(s), S_OK);
    }
    // The queue itself.
    let q = Queue::new(1);
    let job = |h: &Arc<Handoff>| prep::Job {
        ir: ir.as_ptr() as usize,
        ir_floats: ir.len(),
        ir_channels: 1,
        frames: n,
        channels: 1,
        layout: IrLayout::Spectrum,
        desc: probe::Desc { kind: 1, options: 0, frames: n as u32, channels: 1, ir_floats: ir.len() as u32 },
        edges: None,
        edge_us: 0,
        handoff: Arc::clone(h),
    };
    let h = Arc::new(Handoff::new());
    assert!(q.push(job(&h)).is_ok());
    assert!(q.push(job(&h)).is_err(), "full");
    assert_eq!(q.len(), 1);
    assert!(q.try_pop().is_some() && q.is_empty());
}

#[test]
fn the_worker_thread_hands_the_engine_over() {
    // As a title runs it: the process-wide worker prepares while the title keeps submitting.
    let n = 0x400usize;
    let ir = realistic_ir(n, 2, 1);
    let conn = Conn::with_worker(Mode::On, 2);
    let t = Instant::now();
    let (status, stream) = conn.activate_pending(&desc(CONVOLUTION, 0, 0x400, 1, &ir)).unwrap();
    assert!(t.elapsed() <= Duration::from_millis(1) * SLACK, "activation took {:?}", t.elapsed());
    let x = noise(n, 51);
    let mut ticket;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let mut out = vec![0.0; n];
        ticket = submit(stream, [1.0, 1.0], Some(&x), Some(&mut out));
        assert_eq!(status_words(status), (ticket, ticket, S_OK));
        if out.iter().any(|&v| v != 0.0) {
            break;
        }
        assert!(Instant::now() < deadline, "the worker never handed the engine over");
        std::thread::sleep(Duration::from_millis(1));
    }
    // SAFETY: the live stream.
    assert!(matches!(unsafe { &(*stream).engine }, Engine::Convolution(Wet::Ready(_))));
    assert!(ticket >= 1);
    assert_eq!(XDspDeactivate(stream), S_OK);
}

#[test]
fn a_full_queue_makes_room_by_dropping_cancelled_jobs() {
    // Activate / deactivate churn while the worker is busy (one copy out of slow memory can take
    // seconds) must not keep a live stream out: the full queue drops its cancelled jobs first.
    let n = 0x200usize;
    let ir = to_spectrum(&noise(2 * n, 61), n);
    let conn = Conn::new(Mode::On, 8);
    let jobs = Arc::new(Queue::new(2));
    // SAFETY: no stream exists yet.
    unsafe { (*conn.dsp).sink = Sink::Manual(Arc::clone(&jobs)) };
    let d = desc(CONVOLUTION, 0, 0x200, 1, &ir);
    let pending = |s: *mut Stream| {
        // SAFETY: a live stream.
        matches!(unsafe { &(*s).engine }, Engine::Convolution(Wet::Pending(_)))
    };
    for _ in 0..2 {
        let (_, s) = conn.activate_pending(&d).unwrap();
        assert!(pending(s));
        assert_eq!(XDspDeactivate(s), S_OK);
    }
    assert_eq!(jobs.len(), 2, "both cancelled jobs still queued");
    let (_, live) = conn.activate_pending(&d).unwrap();
    assert!(pending(live), "a live stream takes a cancelled job's place");
    assert_eq!(jobs.len(), 1);
    // Live jobs are never dropped: with the queue full of them, the next stream stays dry.
    let (_, live2) = conn.activate_pending(&d).unwrap();
    let (_, dry) = conn.activate_pending(&d).unwrap();
    assert!(pending(live2) && !pending(dry));
    while let Some(job) = jobs.try_pop() {
        prep::run(job);
    }
    let x = noise(n, 62);
    let mut out = vec![0.0; n];
    submit(live, [1.0, 1.0], Some(&x), Some(&mut out));
    assert!(out.iter().any(|&v| v != 0.0), "the live stream got its engine");
    for s in [live, live2, dry] {
        assert_eq!(XDspDeactivate(s), S_OK);
    }
}

#[test]
fn a_panicking_preparation_fails_its_handoff_and_the_worker_goes_on() {
    // `frames = 1` is not a valid FFT length (activation never queues it): the preparation
    // panics, and the stream must end dry rather than pending forever.
    let ir = vec![0.5f32; 64];
    let h = Arc::new(Handoff::new());
    let job = prep::Job {
        ir: ir.as_ptr() as usize,
        ir_floats: ir.len(),
        ir_channels: 1,
        frames: 1,
        channels: 1,
        layout: IrLayout::Time,
        desc: probe::Desc { kind: 1, options: 0, frames: 1, channels: 1, ir_floats: ir.len() as u32 },
        edges: None,
        edge_us: 0,
        handoff: Arc::clone(&h),
    };
    prep::run_caught(job);
    assert!(h.failed() && h.take().is_none());
    let mut wet = Wet::Pending(Pending { handoff: Arc::clone(&h), dry_blocks: 0 });
    wet.poll();
    assert!(matches!(wet, Wet::Dry), "a failed preparation leaves the stream dry for good");
    // A late failure never takes back a published engine.
    let n = 0x40usize;
    let ready = Handoff::new();
    assert!(ready.publish(Box::new(fresh(n, &to_spectrum(&noise(n, 63), n), 1, 1))));
    ready.fail();
    assert!(!ready.failed() && ready.take().is_some());
}

// --- IR drift probe (U27) ----------------------------------------------------

#[test]
fn the_drift_probe_tells_same_changed_and_unknown() {
    let ir = noise(64, 71);
    let at = ir.as_ptr() as usize;
    let t = Instant::now();
    let edges = prep::snapshot(at, ir.len());
    assert!(edges.is_some());
    assert!(t.elapsed() <= Duration::from_millis(1) * SLACK, "the edge reads took {:?}", t.elapsed());
    // Same: the worker's copy equals the activation-time bytes.
    assert_eq!(prep::drift(edges.as_deref(), &ir), prep::Drift::Same);
    // Bytes between the edges are not part of the fingerprint.
    let mut middle = ir.clone();
    middle[20] += 1.0;
    assert_eq!(prep::drift(edges.as_deref(), &middle), prep::Drift::Same);
    // Changed: the title rewrote either edge between activation and the copy.
    for i in [0usize, 3, 60, 63] {
        let mut moved = ir.clone();
        moved[i] += 1.0;
        assert_eq!(prep::drift(edges.as_deref(), &moved), prep::Drift::Changed, "float {i}");
    }
    assert_eq!(prep::drift(edges.as_deref(), &vec![0.0; 64]), prep::Drift::Changed);
    // Unknown: an edge read failed at activation (each edge in turn); never retried.
    for failing in [0usize, 1] {
        let mut calls = 0;
        let none = prep::snapshot_with(at, ir.len(), |_, _| {
            calls += 1;
            calls - 1 != failing
        });
        assert!(none.is_none());
        assert_eq!(calls, failing + 1, "a failed edge is not retried");
        assert_eq!(prep::drift(none.as_deref(), &ir), prep::Drift::Unknown);
    }
    // The edges are the first and last 16 bytes.
    let mut seen = Vec::new();
    let _ = prep::snapshot_with(at, ir.len(), |src, dst| {
        seen.push((src - at, dst.len()));
        true
    });
    assert_eq!(seen, [(0, 16), (64 * 4 - 16, 16)]);
    // A short IR (under 16 bytes) is compared whole.
    let short = [1.5f32, -2.5];
    let e = prep::snapshot(short.as_ptr() as usize, 2);
    assert_eq!(prep::drift(e.as_deref(), &short), prep::Drift::Same);
    assert_eq!(prep::drift(e.as_deref(), &[1.5, 9.0]), prep::Drift::Changed);
}

#[test]
fn the_drift_log_fields_have_a_stable_format() {
    let ms = Duration::from_micros(953_400);
    assert_eq!(prep::drift_fields(prep::Drift::Same, ms), "ir_drift=same drift_delay_ms=953");
    assert_eq!(prep::drift_fields(prep::Drift::Changed, Duration::ZERO), "ir_drift=changed drift_delay_ms=0");
    assert_eq!(prep::drift_fields(prep::Drift::Unknown, Duration::from_millis(6)), "ir_drift=unknown drift_delay_ms=6");
}

#[test]
fn a_changed_ir_still_convolves_with_the_copy() {
    // Diagnostics only: the worker's copy is used whatever the edges say.
    let n = 0x200usize;
    let ir = to_spectrum(&noise(2 * n, 72), n);
    let edges = prep::snapshot(ir.as_ptr() as usize, ir.len());
    let mut moved = ir.clone();
    moved[0] += 1.0;
    let h = Arc::new(Handoff::new());
    prep::run(prep::Job {
        ir: moved.as_ptr() as usize,
        ir_floats: moved.len(),
        ir_channels: 1,
        frames: n,
        channels: 1,
        layout: IrLayout::Spectrum,
        desc: probe::Desc { kind: 1, options: 0, frames: n as u32, channels: 1, ir_floats: moved.len() as u32 },
        edges,
        edge_us: 3,
        handoff: Arc::clone(&h),
    });
    assert!(!h.failed() && h.take().is_some());
}

#[test]
fn footer_magic_partition_is_stripped_without_affecting_convolution_219() {
    let n = 512usize;
    let h = noise(2 * n + 13, 42);
    let x = noise(5 * n, 99);
    let mut spec = to_spectrum(&h, n);
    let base_parts = spec.len() / (2 * n);
    let mut footer = vec![0.0f32; 2 * n];
    footer[0] = f32::from_bits(conv::FOOTER_MAGIC);
    footer[1] = f32::from_bits(0x0008_0280);
    footer[2] = f32::from_bits(0x0021_0200);
    spec.extend(footer);

    let fft = RealFft::new(2 * n);
    let ir = Ir::decode(&fft, IrLayout::Spectrum, &spec, 1).unwrap();
    assert_eq!(ir.partitions(), base_parts, "trailing 0xfffface1 footer must be stripped");

    let mut conv = Convolver::new(fft, ir, 1).unwrap();
    let got = run(&mut conv, &x, 1, [1.0, 1.0]);
    let want = naive(&x, &h);
    assert_close(&got, &want, "footer-stripped Scarlett sliding IR");
}
