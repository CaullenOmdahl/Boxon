//! Real-input FFT for the audio DSP (#219): the block transform streams and
//! the convolution engine both run on it.
//!
//! Ownership and threading: a [`RealFft`] holds only immutable tables built
//! once (at stream activation, the only place that allocates); every call
//! takes the caller's buffers, so one stream's FFT is used by one submitter
//! thread at a time without locks and never allocates.
//!
//! Dataflow: `n` real samples -> half-size complex FFT of the packed
//! even/odd pairs -> split into the `n / 2 + 1` bins of the real spectrum
//! (`forward`), and the exact reverse (`inverse_unscaled`). Spectra are kept
//! split into real and imaginary arrays so the convolution's complex
//! multiply-accumulate is a straight loop the compiler vectorises.
//!
//! The guest-visible spectrum layout (block transform output, impulse
//! responses given as spectra) is the packed one of [`pack`] / [`unpack`].

use std::f64::consts::PI;

/// A real-input FFT of one power-of-two length.
pub struct RealFft {
    n: usize,
    /// `exp(-2πi k / (n / 2))` for `k < n / 4`: the half-size complex FFT's twiddles.
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
    /// `exp(-2πi k / n)` for `k <= n / 4`: the real split's twiddles.
    sp_re: Vec<f32>,
    sp_im: Vec<f32>,
    /// Bit-reversal permutation of the half-size complex FFT.
    rev: Vec<u32>,
}

impl RealFft {
    /// Tables for an `n`-point transform.
    ///
    /// Precondition: `n` is a power of two and at least 4.
    pub fn new(n: usize) -> Self {
        assert!(n >= 4 && n.is_power_of_two(), "real FFT length {n}");
        let half = n / 2;
        let tw = |k: usize, len: usize| {
            let a = -2.0 * PI * k as f64 / len as f64;
            (a.cos() as f32, a.sin() as f32)
        };
        let (tw_re, tw_im) = (0..half / 2).map(|k| tw(k, half)).unzip();
        let (sp_re, sp_im) = (0..=half / 2).map(|k| tw(k, n)).unzip();
        let bits = half.trailing_zeros();
        let rev = (0..half as u32)
            .map(|i| {
                if bits == 0 {
                    0
                } else {
                    i.reverse_bits() >> (32 - bits)
                }
            })
            .collect();
        Self {
            n,
            tw_re,
            tw_im,
            sp_re,
            sp_im,
            rev,
        }
    }

    /// The transform length `n` (never zero).
    pub fn size(&self) -> usize {
        self.n
    }

    /// Number of spectrum bins, `n / 2 + 1`.
    pub fn bins(&self) -> usize {
        self.n / 2 + 1
    }

    /// Unscaled forward DFT of `x` (`n` samples) into bins `0..=n/2`.
    ///
    /// Postcondition: `re[k] + i im[k] = Σ_j x[j] exp(-2πi jk / n)`;
    /// `im[0]` and `im[n/2]` are zero.
    pub fn forward(&self, x: &[f32], re: &mut [f32], im: &mut [f32]) {
        let half = self.n / 2;
        let (x, re, im) = (&x[..self.n], &mut re[..=half], &mut im[..=half]);
        for k in 0..half {
            re[k] = x[2 * k];
            im[k] = x[2 * k + 1];
        }
        self.complex(&mut re[..half], &mut im[..half], false);
        // Z = E + iO; X[k] = E[k] + W^k O[k], X[half - k] = conj(E[k] - W^k O[k]).
        let (z0r, z0i) = (re[0], im[0]);
        re[0] = z0r + z0i;
        im[0] = 0.0;
        re[half] = z0r - z0i;
        im[half] = 0.0;
        for k in 1..=half / 2 {
            let m = half - k;
            let (ar, ai, br, bi) = (re[k], im[k], re[m], im[m]);
            let (er, ei) = (0.5 * (ar + br), 0.5 * (ai - bi));
            let (or, oi) = (0.5 * (ai + bi), -0.5 * (ar - br));
            let (wr, wi) = (self.sp_re[k], self.sp_im[k]);
            let (tr, ti) = (wr * or - wi * oi, wr * oi + wi * or);
            re[k] = er + tr;
            im[k] = ei + ti;
            re[m] = er - tr;
            im[m] = -(ei - ti);
        }
    }

    /// Unscaled inverse DFT of bins `0..=n/2` into `x` (`n` samples).
    ///
    /// Postcondition: `x` is `n` times the real signal whose spectrum is
    /// `re`/`im` (imaginary parts of bins `0` and `n/2` are ignored).
    /// `re` and `im` are used as scratch and hold garbage afterwards.
    pub fn inverse_unscaled(&self, re: &mut [f32], im: &mut [f32], x: &mut [f32]) {
        let half = self.n / 2;
        let (re, im) = (&mut re[..=half], &mut im[..=half]);
        let (x0, xh) = (re[0], re[half]);
        re[0] = x0 + xh;
        im[0] = x0 - xh;
        for k in 1..=half / 2 {
            let m = half - k;
            let (ar, ai, br, bi) = (re[k], im[k], re[m], im[m]);
            // E = X[k] + conj(X[m]); W^k O = X[k] - conj(X[m]) (both doubled).
            let (er, ei) = (ar + br, ai - bi);
            let (dr, di) = (ar - br, ai + bi);
            let (wr, wi) = (self.sp_re[k], -self.sp_im[k]);
            let (or, oi) = (wr * dr - wi * di, wr * di + wi * dr);
            // Z[k] = E + iO, Z[m] = conj(E) + i conj(O).
            re[k] = er - oi;
            im[k] = ei + or;
            re[m] = er + oi;
            im[m] = -ei + or;
        }
        self.complex(&mut re[..half], &mut im[..half], true);
        let x = &mut x[..self.n];
        for k in 0..half {
            x[2 * k] = re[k];
            x[2 * k + 1] = im[k];
        }
    }

    /// In-place iterative radix-2 complex FFT of length `n / 2`
    /// (unscaled; `inverse` conjugates the twiddles).
    fn complex(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let len = re.len();
        for (i, &r) in self.rev.iter().enumerate() {
            let r = r as usize;
            if i < r {
                re.swap(i, r);
                im.swap(i, r);
            }
        }
        let sign = if inverse { -1.0 } else { 1.0 };
        let mut size = 2;
        while size <= len {
            let h = size / 2;
            let step = len / size;
            for start in (0..len).step_by(size) {
                for j in 0..h {
                    let (wr, wi) = (self.tw_re[j * step], sign * self.tw_im[j * step]);
                    let (a, b) = (start + j, start + j + h);
                    let (br, bi) = (re[b], im[b]);
                    let (tr, ti) = (wr * br - wi * bi, wr * bi + wi * br);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            size *= 2;
        }
    }
}

/// Packs bins `0..=n/2` into the `n`-float guest layout:
/// `[X0.re, X(n/2).re, X1.re, X1.im, …, X(n/2-1).re, X(n/2-1).im]`.
pub fn pack(re: &[f32], im: &[f32], out: &mut [f32]) {
    let half = out.len() / 2;
    out[0] = re[0];
    out[1] = re[half];
    for k in 1..half {
        out[2 * k] = re[k];
        out[2 * k + 1] = im[k];
    }
}

/// The reverse of [`pack`]: `packed` (`n` floats) into bins `0..=n/2`.
pub fn unpack(packed: &[f32], re: &mut [f32], im: &mut [f32]) {
    let half = packed.len() / 2;
    re[0] = packed[0];
    im[0] = 0.0;
    re[half] = packed[1];
    im[half] = 0.0;
    for k in 1..half {
        re[k] = packed[2 * k];
        im[k] = packed[2 * k + 1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
    }

    fn naive(x: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let n = x.len();
        (0..=n / 2)
            .map(|k| {
                x.iter().enumerate().fold((0.0, 0.0), |(r, i), (j, &v)| {
                    let a = -2.0 * PI * (j * k) as f64 / n as f64;
                    (r + v as f64 * a.cos(), i + v as f64 * a.sin())
                })
            })
            .unzip()
    }

    #[test]
    fn forward_matches_a_naive_dft_and_inverse_round_trips() {
        for n in [4usize, 8, 16, 64, 512, 1024, 2048] {
            let fft = RealFft::new(n);
            assert_eq!((fft.size(), fft.bins()), (n, n / 2 + 1));
            let x = signal(n, n as u32);
            let (mut re, mut im) = (vec![0.0; n / 2 + 1], vec![0.0; n / 2 + 1]);
            fft.forward(&x, &mut re, &mut im);
            let (nr, ni) = naive(&x);
            let tol = 1e-4 * n as f64;
            for k in 0..=n / 2 {
                assert!((re[k] as f64 - nr[k]).abs() < tol, "n {n} re[{k}]");
                assert!((im[k] as f64 - ni[k]).abs() < tol, "n {n} im[{k}]");
            }
            let mut back = vec![0.0; n];
            fft.inverse_unscaled(&mut re, &mut im, &mut back);
            for (a, b) in x.iter().zip(&back) {
                assert!((a - b / n as f32).abs() < 1e-5, "n {n} round trip");
            }
        }
    }

    #[test]
    fn packed_layout_round_trips() {
        let n = 16;
        let fft = RealFft::new(n);
        let x = signal(n, 7);
        let (mut re, mut im) = (vec![0.0; 9], vec![0.0; 9]);
        fft.forward(&x, &mut re, &mut im);
        let mut packed = vec![0.0; n];
        pack(&re, &im, &mut packed);
        assert_eq!(
            (packed[0], packed[1], packed[2], packed[3]),
            (re[0], re[8], re[1], im[1])
        );
        let (mut re2, mut im2) = (vec![1.0; 9], vec![1.0; 9]);
        unpack(&packed, &mut re2, &mut im2);
        assert_eq!((re2, im2), (re, im));
    }
}
