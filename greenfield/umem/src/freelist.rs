//! First-fit range allocator with coalescing, for suballocating a chunk.

pub struct FreeList {
    /// Sorted, non-adjacent free ranges (offset, len).
    ranges: Vec<(u64, u64)>,
}

impl FreeList {
    pub fn new(size: u64) -> Self { FreeList { ranges: vec![(0, size)] } }

    pub fn alloc(&mut self, len: u64, align: u64) -> Option<u64> {
        for i in 0..self.ranges.len() {
            let (off, l) = self.ranges[i];
            let start = (off + align - 1) / align * align;
            if start + len > off + l { continue; }
            let mut repl = Vec::new();
            if start > off { repl.push((off, start - off)); }
            if start + len < off + l { repl.push((start + len, off + l - start - len)); }
            self.ranges.splice(i..=i, repl);
            return Some(start);
        }
        None
    }

    pub fn free(&mut self, off: u64, len: u64) {
        let i = self.ranges.partition_point(|r| r.0 < off);
        self.ranges.insert(i, (off, len));
        // merge with next, then previous
        if i + 1 < self.ranges.len() && self.ranges[i].0 + self.ranges[i].1 == self.ranges[i + 1].0 {
            self.ranges[i].1 += self.ranges[i + 1].1;
            self.ranges.remove(i + 1);
        }
        if i > 0 && self.ranges[i - 1].0 + self.ranges[i - 1].1 == self.ranges[i].0 {
            self.ranges[i - 1].1 += self.ranges[i].1;
            self.ranges.remove(i);
        }
    }

    pub fn free_bytes(&self) -> u64 { self.ranges.iter().map(|r| r.1).sum() }

    pub fn largest_free(&self) -> u64 { self.ranges.iter().map(|r| r.1).max().unwrap_or(0) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alloc_free_coalesce() {
        let mut f = FreeList::new(1 << 20);
        let a = f.alloc(4096, 4096).unwrap();
        let b = f.alloc(65536, 65536).unwrap();
        assert_eq!(b, 65536);
        let c = f.alloc(4096, 4096).unwrap();
        assert_eq!((a, c), (0, 4096));
        f.free(a, 4096);
        f.free(c, 4096);
        f.free(b, 65536);
        assert_eq!(f.free_bytes(), 1 << 20);
        assert_eq!(f.alloc(1 << 20, 4096), Some(0));
        assert_eq!(f.alloc(1, 1), None);
    }
}
