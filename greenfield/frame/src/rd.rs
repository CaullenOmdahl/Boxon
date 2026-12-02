//! Argument reader with overrun tracking (the capture's `Args` reads zeros
//! past the end; a decoder must know when it did).

pub struct Rd<'a> {
    b: &'a [u8],
    pub over: bool,
}

impl<'a> Rd<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Rd { b, over: false }
    }
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let mut out = [0u8; N];
        if self.b.len() >= N {
            out.copy_from_slice(&self.b[..N]);
            self.b = &self.b[N..];
        } else {
            self.b = &[];
            self.over = true;
        }
        out
    }
    pub fn u8(&mut self) -> u8 {
        self.take::<1>()[0]
    }
    pub fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take())
    }
    pub fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }
    pub fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take())
    }
    pub fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take())
    }
    pub fn f32(&mut self) -> f32 {
        f32::from_le_bytes(self.take())
    }
    /// Memory a pointer argument named; `None` for null (`u32::MAX`).
    pub fn bytes(&mut self) -> Option<&'a [u8]> {
        let len = self.u32();
        if len == u32::MAX {
            return None;
        }
        let len = len as usize;
        if len > self.b.len() {
            self.over = true;
            let all = self.b;
            self.b = &[];
            return Some(all);
        }
        let (head, rest) = self.b.split_at(len);
        self.b = rest;
        Some(head)
    }
    /// Everything left, taken whole.
    pub fn raw(&mut self) -> &'a [u8] {
        std::mem::take(&mut self.b)
    }
    pub fn rest(&self) -> usize {
        self.b.len()
    }
}

/// Where a rule-32 error goes (AGENTS.md rule 32): vkback sets it to `umem::loud::fail` (frame links
/// no umem); unset (offline tools), errors are only counted in [`SHORT_READS`].
pub static FAIL: std::sync::OnceLock<fn(&str, String)> = std::sync::OnceLock::new();
/// Field reads past the end of a title struct ([`u32_at`], [`u64_at`]): each read 0.
pub static SHORT_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A field read past the end of the struct the title gave: it reads 0, counted and reported as a
/// rule-32 error (before 2026-11-29 silent; every decoder that reads fields by offset inherits it).
#[cold]
#[track_caller]
fn short(b: &[u8], at: usize, want: usize) {
    SHORT_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Some(f) = FAIL.get() {
        let l = std::panic::Location::caller();
        f("title struct field read past its end (reads 0)", format!("frame: {want} bytes at {at} of a {}-byte struct, read at {}:{}; struct {:02x?}", b.len(), l.file(), l.line(), &b[..b.len().min(64)]));
    }
}

/// Little-endian field readers over a byte slice (0 when out of range: a rule-32 error, [`short`]).
#[track_caller]
pub fn u32_at(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4).map_or_else(|| { short(b, at, 4); 0 }, |s| u32::from_le_bytes(s.try_into().unwrap()))
}
#[track_caller]
pub fn i32_at(b: &[u8], at: usize) -> i32 {
    u32_at(b, at) as i32
}
#[track_caller]
pub fn u64_at(b: &[u8], at: usize) -> u64 {
    b.get(at..at + 8).map_or_else(|| { short(b, at, 8); 0 }, |s| u64::from_le_bytes(s.try_into().unwrap()))
}
#[track_caller]
pub fn f32_at(b: &[u8], at: usize) -> f32 {
    f32::from_bits(u32_at(b, at))
}
