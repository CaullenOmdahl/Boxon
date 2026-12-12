//! Argument reader for call and creation payloads (copied from
//! `replay.rs` `Args`): little-endian integers; memory as a `u32` length
//! and the bytes, `u32::MAX` for a null pointer.

pub struct Args<'a>(pub &'a [u8]);

impl<'a> Args<'a> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let mut out = [0u8; N];
        if self.0.len() >= N {
            out.copy_from_slice(&self.0[..N]);
            self.0 = &self.0[N..];
        } else {
            self.0 = &[];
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
    /// Memory a pointer argument named; `None` for null.
    pub fn bytes(&mut self) -> Option<&'a [u8]> {
        let len = self.u32();
        if len == u32::MAX {
            return None;
        }
        let len = (len as usize).min(self.0.len());
        let (head, rest) = self.0.split_at(len);
        self.0 = rest;
        Some(head)
    }
    pub fn remaining(&self) -> usize {
        self.0.len()
    }
}
