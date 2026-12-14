//! Uniformly partitioned overlap-save convolution (#219): the engine behind
//! convolution streams.
//!
//! Ownership and threading: one [`Convolver`] belongs to one stream and is
//! driven by that stream's submitter thread (`XDspSubmitCommand`). Every
//! buffer is allocated in [`Convolver::new`] (stream activation); a block
//! ([`Convolver::process`]) allocates nothing.
//!
//! Dataflow per block of `N` frames and per channel, with `L = 2N`:
//! 1. the `L`-sample input window holds `[new_N, zeros(N)]` (non-finite input
//!    samples become zero, so one bad sample cannot poison the delay line for
//!    the whole impulse response; samples below [`FLUSH_BELOW`] become zero
//!    too, see the INVARIANT there);
//! 2. its spectrum (`N + 1` bins, flushed like the samples) goes into slot
//!    `head` of the channel's frequency-domain delay line of `P` spectra;
//! 3. `Y = Σ_k X[head - k] · H_k` over the `P` sliding-window IR partitions
//!    `H_k = FFT([h[(k-1)N..kN], h[kN..(k+1)N]])` (`h[-N..0] = 0`, split
//!    re/im arrays: a straight multiply-accumulate loop);
//! 4. the inverse transform's last `N` samples, times `gain / L`, are the
//!    output block (dual overlap-save: zero-padded input × sliding IR puts
//!    the exact alias-free linear convolution in `[N..2N]`).
//!
//! The result is the linear convolution of the input stream with the
//! impulse response, continuous across blocks (exact but for the values
//! under [`FLUSH_BELOW`], hundreds of dB below anything audible).

use super::fft::{RealFft, unpack};

/// Leading sentinel word (`0xfffface1`) of Scarlett's trailing `2N`-float
/// frequency-band metadata partition at the end of a pre-baked `Spectrum` IR.
///
/// INVARIANT (#219): live Scarlett `chad.dll` IRs append one extra `2N`-float
/// partition starting with `0xfffface1` (a NaN bit pattern followed by packed
/// `(partition_count << 16) | bin_cutoff` band-truncation entries). Stripping
/// this trailing metadata partition prevents convolving metadata words as
/// audio and eliminates spurious `non_finite=1` warnings. Asserted by
/// `tests::footer_magic_partition_is_stripped_without_affecting_convolution_219`.
pub const FOOTER_MAGIC: u32 = 0xffff_ace1;

/// Whether `channel_floats` ends with Scarlett's `0xfffface1` metadata partition.
pub fn has_footer_partition(channel_floats: &[f32], l: usize) -> bool {
    if l == 0 || channel_floats.len() < l {
        return false;
    }
    let raw_parts = channel_floats.len() / l;
    channel_floats[(raw_parts - 1) * l].to_bits() == FOOTER_MAGIC
}

/// How the guest's impulse response floats are laid out (see `mod.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrLayout {
    /// Scarlett's sliding-window spectrum layout: partition `k` is the
    /// `2N`-float packed spectrum ([`super::fft::pack`]) of
    /// `[h[(k-1)N..kN], h[kN..(k+1)N]]` with `h[-N..0] = 0` (optionally
    /// followed by one trailing `0xfffface1` metadata partition).
    Spectrum,
    /// Plain taps (converted to sliding `2N`-sample partition spectra).
    Time,
}

/// One impulse response per IR channel, decoded into partition spectra.
pub struct Ir {
    /// `[ir_channel][partition][bin]`.
    re: Vec<f32>,
    im: Vec<f32>,
    channels: usize,
    partitions: usize,
}

/// Why an impulse response could not be taken.
#[derive(Debug, PartialEq, Eq)]
pub enum IrError {
    /// The host could not allocate the partitions.
    OutOfMemory,
}

fn zeroed(len: usize) -> Result<Vec<f32>, IrError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| IrError::OutOfMemory)?;
    v.resize(len, 0.0);
    Ok(v)
}

impl Ir {
    /// Decodes `floats` (planar: IR channel 0's floats, then channel 1's)
    /// into partition spectra for blocks of `fft.size() / 2` frames.
    ///
    /// `floats.len() / channels` floats belong to each IR channel. In
    /// [`IrLayout::Time`] they are taps, zero-padded up to whole partitions;
    /// in [`IrLayout::Spectrum`] they are whole `2N`-float partitions and a
    /// trailing partial partition is dropped (a cut spectrum is not a
    /// partition). Non-finite values become zero, and so do partition bins
    /// below [`FLUSH_BELOW`]. An empty IR has zero
    /// partitions and convolves to silence.
    pub fn decode(
        fft: &RealFft,
        layout: IrLayout,
        floats: &[f32],
        channels: usize,
    ) -> Result<Self, IrError> {
        let (l, bins) = (fft.size(), fft.bins());
        let n = l / 2;
        let channels = channels.max(1);
        let per = floats.len() / channels;
        let partitions = match layout {
            IrLayout::Time => {
                if per == 0 {
                    0
                } else {
                    // Sliding 2N windows `[h[(p-1)N..pN], h[pN..(p+1)N]]`:
                    // one extra tail partition `[h[(raw-1)N..raw*N], zeros(N)]`
                    // preserves the final N-1 samples of a finite tap IR.
                    per.div_ceil(n) + 1
                }
            }
            IrLayout::Spectrum => {
                let raw_parts = per / l;
                if raw_parts > 0
                    && (0..channels)
                        .all(|c| has_footer_partition(&floats[c * per..(c + 1) * per], l))
                {
                    raw_parts - 1
                } else {
                    raw_parts
                }
            }
        };
        let total = channels * partitions * bins;
        let (mut re, mut im) = (zeroed(total)?, zeroed(total)?);
        let mut window = zeroed(l)?;
        for c in 0..channels {
            let src = &floats[c * per..(c + 1) * per];
            for p in 0..partitions {
                let at = (c * partitions + p) * bins;
                let (hr, hi) = (&mut re[at..at + bins], &mut im[at..at + bins]);
                match layout {
                    IrLayout::Time => {
                        window.fill(0.0);
                        if p > 0 {
                            let prev_start = (p - 1) * n;
                            if prev_start < per {
                                let prev = &src[prev_start..(p * n).min(per)];
                                window[..prev.len()].copy_from_slice(prev);
                            }
                        }
                        let cur_start = p * n;
                        if cur_start < per {
                            let cur = &src[cur_start..((p + 1) * n).min(per)];
                            window[n..n + cur.len()].copy_from_slice(cur);
                        }
                        sanitize(&mut window);
                        fft.forward(&window, hr, hi);
                        flush(hr);
                        flush(hi);
                    }
                    IrLayout::Spectrum => {
                        window.copy_from_slice(&src[p * l..(p + 1) * l]);
                        sanitize(&mut window);
                        unpack(&window, hr, hi);
                        flush(hr);
                        flush(hi);
                    }
                }
            }
        }
        Ok(Self {
            re,
            im,
            channels,
            partitions,
        })
    }

    /// Number of partitions per IR channel.
    pub fn partitions(&self) -> usize {
        self.partitions
    }
}

/// Magnitude below which input samples and impulse-response bins are
/// flushed to zero (about -360 dBFS, far under any audible or 24-bit level).
///
/// INVARIANT (#219): denormal operands make every multiply-accumulate of the
/// delay line slow (measured 2.7x per block on Zen 3, worse on cores with a
/// microcode assist), and an input spectrum stays in the delay line for the
/// whole impulse response, so a fading guest mix would slow every block for
/// seconds. Flushing the operands keeps the products normal
/// (`FLUSH_BELOW^2 > f32::MIN_POSITIVE`). Do not change the thread's MXCSR
/// instead: it is the title's thread. Asserted by
/// `tests::tiny_input_and_ir_values_never_reach_the_delay_line_as_denormals`.
pub const FLUSH_BELOW: f32 = 1e-18;
const _: () = assert!(FLUSH_BELOW * FLUSH_BELOW > f32::MIN_POSITIVE);

/// A sample or bin as the convolver takes it: zero when non-finite or
/// smaller in magnitude than [`FLUSH_BELOW`], else unchanged.
#[inline]
pub fn clean(v: f32) -> f32 {
    if v.is_finite() && v.abs() >= FLUSH_BELOW {
        v
    } else {
        0.0
    }
}

/// Replaces non-finite samples with zero; returns how many there were.
pub fn sanitize(x: &mut [f32]) -> usize {
    let mut bad = 0;
    for v in x {
        if !v.is_finite() {
            *v = 0.0;
            bad += 1;
        }
    }
    bad
}

/// Applies [`clean`] to every value.
fn flush(x: &mut [f32]) {
    for v in x {
        *v = clean(*v);
    }
}

/// A running convolution of `channels` interleaved channels.
pub struct Convolver {
    fft: RealFft,
    ir: Ir,
    channels: usize,
    /// `[L]`: reusable zero-padded input window (`[new_N, zeros(N)]`); second half stays zero.
    window: Vec<f32>,
    /// `[channel][partition][bin]`: input spectra, newest at `head`.
    fdl_re: Vec<f32>,
    fdl_im: Vec<f32>,
    head: usize,
    acc_re: Vec<f32>,
    acc_im: Vec<f32>,
    time: Vec<f32>,
}

impl Convolver {
    /// A convolver for blocks of `fft.size() / 2` frames of `channels`
    /// interleaved channels. Stream channel `c` uses IR channel
    /// `min(c, ir.channels - 1)`: one IR is shared, two are per channel.
    ///
    /// Precondition: `1 <= ir.channels <= channels`.
    pub fn new(fft: RealFft, ir: Ir, channels: usize) -> Result<Self, IrError> {
        let (l, bins, p) = (fft.size(), fft.bins(), ir.partitions);
        Ok(Self {
            window: zeroed(l)?,
            fdl_re: zeroed(channels * p * bins)?,
            fdl_im: zeroed(channels * p * bins)?,
            head: 0,
            acc_re: zeroed(bins)?,
            acc_im: zeroed(bins)?,
            time: zeroed(l)?,
            fft,
            ir,
            channels,
        })
    }

    /// Subnormal values held in the delay line and the impulse response.
    #[cfg(test)]
    pub fn subnormals(&self) -> usize {
        [&self.fdl_re, &self.fdl_im, &self.ir.re, &self.ir.im]
            .iter()
            .flat_map(|v| v.iter())
            .filter(|v| v.is_subnormal())
            .count()
    }

    /// Frames per block, `N`.
    pub fn frames(&self) -> usize {
        self.fft.size() / 2
    }

    /// Convolves one block.
    ///
    /// `input` and `output` hold `N * channels` interleaved samples; a
    /// missing input is silence and a missing output still advances the
    /// state (the tail keeps ringing into later blocks). Channel `c`'s
    /// output is scaled by `gains[min(c, 1)]`. Allocates nothing.
    pub fn process(&mut self, input: Option<&[f32]>, output: Option<&mut [f32]>, gains: [f32; 2]) {
        let (l, bins, p, ch) = (
            self.fft.size(),
            self.fft.bins(),
            self.ir.partitions,
            self.channels,
        );
        let n = l / 2;
        if p == 0 {
            if let Some(out) = output {
                out[..n * ch].fill(0.0);
            }
            return;
        }
        let mut output = output;
        // INVARIANT (#219): Scarlett's `chad.dll` stores sliding `2N`-sample IR
        // partitions `[h[(k-1)N..kN], h[kN..(k+1)N]]` (`h[-N..0] = 0`). Feeding
        // a zero-padded `[new_N, zeros(N)]` input block into `X[head - k] * H_k`
        // places the exact alias-free linear convolution in `time[n..2n]`.
        for c in 0..ch {
            match input {
                Some(inp) => {
                    for (i, w) in self.window[..n].iter_mut().enumerate() {
                        *w = clean(inp[i * ch + c]);
                    }
                }
                None => self.window[..n].fill(0.0),
            }
            let fdl = c * p * bins;
            let slot = fdl + self.head * bins;
            self.fft.forward(
                &self.window,
                &mut self.fdl_re[slot..slot + bins],
                &mut self.fdl_im[slot..slot + bins],
            );
            flush(&mut self.fdl_re[slot..slot + bins]);
            flush(&mut self.fdl_im[slot..slot + bins]);
            self.acc_re.fill(0.0);
            self.acc_im.fill(0.0);
            let h = c.min(self.ir.channels - 1) * p * bins;
            for k in 0..p {
                let x = fdl + ((self.head + p - k) % p) * bins;
                let hk = h + k * bins;
                mac(
                    &mut self.acc_re,
                    &mut self.acc_im,
                    &self.fdl_re[x..x + bins],
                    &self.fdl_im[x..x + bins],
                    &self.ir.re[hk..hk + bins],
                    &self.ir.im[hk..hk + bins],
                );
            }
            self.fft
                .inverse_unscaled(&mut self.acc_re, &mut self.acc_im, &mut self.time);
            if let Some(out) = output.as_deref_mut() {
                let g = gains[c.min(1)] / l as f32;
                for (i, &y) in self.time[n..].iter().enumerate() {
                    out[i * ch + c] = y * g;
                }
            }
        }
        self.head = (self.head + 1) % p;
    }
}

/// `acc += x · h` over split complex arrays of one length.
#[inline]
fn mac(acc_re: &mut [f32], acc_im: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32]) {
    let len = acc_re.len();
    let (acc_im, xr, xi, hr, hi) = (
        &mut acc_im[..len],
        &xr[..len],
        &xi[..len],
        &hr[..len],
        &hi[..len],
    );
    for i in 0..len {
        acc_re[i] += xr[i] * hr[i] - xi[i] * hi[i];
        acc_im[i] += xr[i] * hi[i] + xi[i] * hr[i];
    }
}
