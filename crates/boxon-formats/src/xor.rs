//! Addresses inside the pipe/bank XOR swizzle mode `SW_64KB_R_X` (addrlib
//! `GFX10_SW_64K_R_X_1xaa_RBPLUS`, no extra base pipe XOR) on the Xbox Series
//! GPUs: per coordinate bit, the in-block byte offset that bit toggles.
//!
//! Tables derived from AMD addrlib (`Addr2ComputeSurfaceAddrFromCoord`, GFX10.3,
//! PAL c5e8000) for the target GPU pipe configurations: 32 pipes / 8 packers on
//! Series X, 8 / 4 on Series S. The test below checks FNV-1a hashes of every
//! address addrlib emits for 256x256 and 513x357 surfaces.
//!
//! Scope: 2D, one mip, one sample, one layer, uncompressed
//! one-, two-, four-, eight- or sixteen-byte elements. Other XOR modes (`_T`,
//! `S_X`, `D_X`, `Z_X`), mip chains and MSAA have no table here:
//! [`RenderXor::new`] returns `None` for them.
//!
//! The coordinate bits above the 64 KiB block (x/y bits 7-8 for four-byte
//! elements) also toggle in-block bits: that is the pipe XOR. The tables
//! therefore index by `x mod 2^len`, not by the in-block coordinate.

/// One block's size in bytes (64 KiB).
pub const BLOCK_BYTES: u64 = 1 << 16;

/// The in-block byte offset each x and y coordinate bit toggles, per console
/// and element size. `None` without a table.
fn basis(series_s: bool, element_bytes: u32) -> Option<(&'static [u16], &'static [u16])> {
    Some(match (series_s, element_bytes) {
        (false, 1) => (
            &[0x1, 0x2, 0x4, 0x8, 0x200, 0x800, 0x1400, 0x4100, 0x9000],
            &[0x10, 0x20, 0x40, 0x80, 0x300, 0x400, 0x2800, 0x8100, 0x1000],
        ),
        (false, 2) => (
            &[2, 4, 8, 0x80, 0x200, 0x800, 0x1400, 0x8100, 0x1000],
            &[0x10, 0x20, 0x40, 0x2000, 0x300, 0x400, 0x4800, 0x8100, 0x1000],
        ),
        (false, 4) => (
            &[4, 8, 0x40, 0x2000, 0x200, 0x800, 0x1400, 0x8100, 0x1000],
            &[0x10, 0x20, 0x80, 0x4000, 0x300, 0x400, 0x8800, 0x100, 0x1000],
        ),
        (false, 8) => (
            &[8, 0x20, 0x40, 0x4000, 0x200, 0x800, 0x1400, 0x8100, 0x1000],
            &[0x10, 0x80, 0x2000, 0x8000, 0x300, 0x400, 0x800, 0x100, 0x1000],
        ),
        (false, 16) => (
            &[0x10, 0x40, 0x2000, 0x1000, 0x200, 0x800, 0x8400, 0x100, 0x1000],
            &[0x20, 0x80, 0x4000, 0x8000, 0x300, 0x400, 0x800, 0x100, 0x1000],
        ),
        (true, 1) => (
            &[0x1, 0x2, 0x4, 0x8, 0x200, 0xc00, 0x1100, 0x4000, 0x8000, 0x2000],
            &[0x10, 0x20, 0x40, 0x80, 0x300, 0x400, 0x2100, 0x8000, 0x4000],
        ),
        (true, 2) => (
            &[2, 4, 8, 0x80, 0x200, 0x1400, 0x2100, 0x8000, 0x4000],
            &[0x10, 0x20, 0x40, 0x800, 0x300, 0x400, 0x4100, 0x8000, 0x2000],
        ),
        (true, 4) => (
            &[4, 8, 0x40, 0x800, 0x200, 0x2400, 0x4100, 0x8000],
            &[0x10, 0x20, 0x80, 0x1000, 0x300, 0x400, 0x8100, 0x4000, 0x2000],
        ),
        (true, 8) => (
            &[8, 0x20, 0x40, 0x1000, 0x200, 0x4400, 0x8100, 0x2000],
            &[0x10, 0x80, 0x800, 0x2000, 0x300, 0x400, 0x8100, 0x4000],
        ),
        (true, 16) => (
            &[0x10, 0x40, 0x800, 0x2000, 0x200, 0x8400, 0x4100],
            &[0x20, 0x80, 0x1000, 0x4000, 0x300, 0x400, 0x8100, 0x2000],
        ),
        _ => return None,
    })
}

/// Every combination of the basis offsets: entry `i` is the XOR of the
/// offsets of `i`'s set bits.
fn contributions(basis: &[u16]) -> Vec<u32> {
    let mut offsets = vec![0; 1 << basis.len()];
    for (bit, &value) in basis.iter().enumerate() {
        let n = 1 << bit;
        for i in 0..n {
            offsets[n + i] = offsets[i] ^ u32::from(value);
        }
    }
    offsets
}

/// The address equation of one `SW_64KB_R_X` surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderXor {
    pub element_bytes: u32,
    /// Block width and height in elements.
    pub block: [u32; 2],
    /// Row pitch in elements (a multiple of the block width).
    pub pitch: u32,
    /// Rows, padded to the block height.
    pub rows: u32,
    ox: Vec<u32>,
    oy: Vec<u32>,
}

impl RenderXor {
    /// The equation for a `width` x `height` surface of `element_bytes`
    /// elements; `None` for an element size without a table.
    pub fn new(series_s: bool, element_bytes: u32, width: u32, height: u32) -> Option<RenderXor> {
        let (x, y) = basis(series_s, element_bytes)?;
        // 64 KiB of elements, the extra bit going to the width (addrlib's
        // block shape for 2D): 4 bytes -> 128x128, 2 -> 256x128, 8 -> 128x64.
        let log2 = 16 - element_bytes.trailing_zeros();
        let block = [1 << log2.div_ceil(2), 1 << (log2 / 2)];
        Some(RenderXor {
            element_bytes,
            block,
            pitch: width.max(1).next_multiple_of(block[0]),
            rows: height.max(1).next_multiple_of(block[1]),
            ox: contributions(x),
            oy: contributions(y),
        })
    }

    /// Bytes the surface takes.
    pub fn size(&self) -> u64 {
        u64::from(self.pitch / self.block[0]) * u64::from(self.rows / self.block[1]) * BLOCK_BYTES
    }

    /// Byte offset of element (`x`, `y`).
    pub fn offset(&self, x: u32, y: u32) -> u64 {
        let [w, h] = self.block;
        let block = u64::from(y / h) * u64::from(self.pitch / w) + u64::from(x / w);
        block * BLOCK_BYTES + u64::from(self.ox[x as usize & (self.ox.len() - 1)] ^ self.oy[y as usize & (self.oy.len() - 1)])
    }

    /// Calls `run(tiled_offset, x)` for each run of elements of row `y` that
    /// lie next to each other in tiled memory: the low four address bits are
    /// x bits only for every table here, so 16 bytes (`16 / element_bytes`
    /// elements) are always one run; the last run of a row may be shorter
    /// (`width` elements per row).
    pub fn runs(&self, y: u32, width: u32, mut run: impl FnMut(u64, u32, u32)) {
        let step = 16 / self.element_bytes;
        for x in (0..width).step_by(step as usize) {
            run(self.offset(x, y), x, step.min(width - x));
        }
    }

    /// Copies the tiled surface to linear rows `row_pitch` bytes apart
    /// (`width` x `height` elements). False when a buffer is too small.
    pub fn detile(&self, tiled: &[u8], width: u32, height: u32, linear: &mut [u8], row_pitch: usize) -> bool {
        let n = self.element_bytes as usize;
        let row = width as usize * n;
        if (tiled.len() as u64) < self.size() || row_pitch < row || height == 0 || linear.len() < (height as usize - 1) * row_pitch + row {
            return false;
        }
        for y in 0..height {
            self.runs(y, width, |at, x, count| {
                let l = y as usize * row_pitch + x as usize * n;
                let len = count as usize * n;
                linear[l..][..len].copy_from_slice(&tiled[at as usize..][..len]);
            });
        }
        true
    }

    /// The reverse of [`RenderXor::detile`].
    pub fn tile(&self, tiled: &mut [u8], width: u32, height: u32, linear: &[u8], row_pitch: usize) -> bool {
        let n = self.element_bytes as usize;
        let row = width as usize * n;
        if (tiled.len() as u64) < self.size() || row_pitch < row || height == 0 || linear.len() < (height as usize - 1) * row_pitch + row {
            return false;
        }
        for y in 0..height {
            self.runs(y, width, |at, x, count| {
                let l = y as usize * row_pitch + x as usize * n;
                let len = count as usize * n;
                tiled[at as usize..][..len].copy_from_slice(&linear[l..][..len]);
            });
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks FNV-1a of all little-endian u32 addresses in row order, as AMD
    /// Addr2ComputeSurfaceAddrFromCoord (GFX10.3 PAL c5e8000) emits them.
    /// Odd sizes check the high coordinate bits and a short last run.
    #[test]
    fn matches_addrlib_offsets_and_round_trips_padded_rows() {
        for (series_s, n, hashes) in [
            (false, 1, [0xf4ccfa98d321fd25, 0x4aee407dc6975c1c]),
            (false, 2, [0x10514417061b8725, 0x11a55308ad39a7b9]),
            (false, 4, [0xd4556429b544c925, 0x7a2302116719e58f]),
            (false, 8, [0x30aa25589f795b25, 0xb5f483c6ddf11404]),
            (false, 16, [0xd5931d823f530725, 0x9b37de31831f5f0c]),
            (true, 1, [0x78135f18e64d4325, 0x3bce6d00beeee83b]),
            (true, 2, [0x67cde4ff6e728f25, 0x2eb48d52f015da36]),
            (true, 4, [0xce798e86f5ab1d25, 0x6cddf048fc97e768]),
            (true, 8, [0xe107baa89506c525, 0x7b7f2a812bdc611b]),
            (true, 16, [0x93d25cc323890725, 0x3a3b58f3451694bb]),
        ] {
            for ((w, h), expected) in [(256u32, 256u32), (513, 357)].into_iter().zip(hashes) {
                let l = RenderXor::new(series_s, n, w, h).unwrap();
                let pitch = w as usize * n as usize + 32;
                let mut linear = vec![0x55; pitch * h as usize];
                let mut tiled = vec![0xee; l.size() as usize];
                let mut reference = tiled.clone();
                let mut hash = 0xcbf29ce484222325u64;
                for y in 0..h {
                    for x in 0..w {
                        let at = l.offset(x, y) as u32;
                        for b in at.to_le_bytes() {
                            hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
                        }
                        let mut seed = [0u8; 16];
                        let s0 = u64::from(x + w * y).wrapping_mul(0x9e3779b97f4a7c15);
                        seed[..8].copy_from_slice(&s0.to_le_bytes());
                        seed[8..].copy_from_slice(&s0.rotate_left(17).to_le_bytes());
                        let src = y as usize * pitch + x as usize * n as usize;
                        linear[src..][..n as usize].copy_from_slice(&seed[..n as usize]);
                        reference[at as usize..][..n as usize].copy_from_slice(&seed[..n as usize]);
                    }
                }
                assert_eq!(hash, expected, "series_s {series_s} bytes {n} {w}x{h}");
                assert!(l.tile(&mut tiled, w, h, &linear, pitch));
                assert_eq!(tiled, reference);
                let mut output = vec![0x55; linear.len()];
                assert!(l.detile(&tiled, w, h, &mut output, pitch));
                assert_eq!(linear, output);
            }
        }
    }

    /// Every element of a block-aligned surface has its own address inside
    /// the surface (the equation is a bijection onto the padded size).
    #[test]
    fn addresses_are_a_bijection() {
        for series_s in [false, true] {
            for n in [1, 2, 4, 8, 16] {
                let l = RenderXor::new(series_s, n, 512, 512).unwrap();
                let mut seen = vec![false; (l.size() / u64::from(n)) as usize];
                for y in 0..l.rows {
                    for x in 0..l.pitch {
                        let at = l.offset(x, y);
                        assert_eq!(at % u64::from(n), 0);
                        let i = (at / u64::from(n)) as usize;
                        assert!(!seen[i], "series_s {series_s} bytes {n}: ({x},{y}) collides");
                        seen[i] = true;
                    }
                }
            }
        }
    }

    #[test]
    fn no_table_for_other_element_sizes() {
        for n in [0, 3, 12, 32] {
            assert!(RenderXor::new(false, n, 64, 64).is_none());
        }
    }
}
