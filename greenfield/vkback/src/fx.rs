//! A fast hasher for the maps the per-op paths look up (slot addresses, indices, object ids):
//! std's SipHash was a measurable share of live recording at about a million lookups a second.
//! The FxHash mix (rustc's); not DoS resistant, which nothing here needs.

use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default, Clone, Copy)]
pub struct Fx(u64);

impl Fx {
    #[inline]
    fn add(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl Hasher for Fx {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut a = [0u8; 8];
            a[..c.len()].copy_from_slice(c);
            self.add(u64::from_le_bytes(a));
        }
    }
    #[inline]
    fn write_u8(&mut self, x: u8) {
        self.add(u64::from(x));
    }
    #[inline]
    fn write_u16(&mut self, x: u16) {
        self.add(u64::from(x));
    }
    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.add(u64::from(x));
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.add(x);
    }
    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.add(x as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        // The multiply leaves the low bits of aligned keys (slot addresses are multiples of 32)
        // at zero, and the table indexes by the low bits: rotate the well-mixed high bits down
        // (as rustc-hash 2 does).
        self.0.rotate_left(26)
    }
}

pub type FxMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<Fx>>;
pub type FxSet<K> = std::collections::HashSet<K, BuildHasherDefault<Fx>>;

/// The maps and sets of the per-op paths: std's, with the Fx hasher. `HashMap::new()` keeps
/// working on them through [`FxNew`] (std's `new` is only for its own hasher).
pub type HashMap<K, V> = FxMap<K, V>;
pub type HashSet<K> = FxSet<K>;

pub trait FxNew {
    fn new() -> Self;
}

impl<K, V> FxNew for FxMap<K, V> {
    fn new() -> Self {
        Default::default()
    }
}

impl<K> FxNew for FxSet<K> {
    fn new() -> Self {
        Default::default()
    }
}
