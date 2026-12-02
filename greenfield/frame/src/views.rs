//! `views.bin`: the host view table at the window's start (format from
//! `descriptor.rs` `views_bytes` / `set_views` on the capture branch).
//!
//! Title descriptor slots hold `[tag, i, generation]`; the tag is `vVIE`
//! and the top two bits of `generation` say how to read the rest:
//! 0 = table entry `i` (valid while `generation` is that entry's),
//! 1 = a constant buffer view named whole (address + size in the payload),
//! 2 = a view of placed memory (address + shape number in the payload).

use crate::rd::*;

pub const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");
pub const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
pub const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");
const KIND_SHIFT: u32 = 30;
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
const CONSTANT_ADDRESS_BITS: u32 = 47;
const PLACED_ADDRESS_BITS: u32 = 40;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum View {
    /// Constant buffer: GPU address and size.
    Constant { address: u64, size: u32 },
    /// Shader resource: resource object, description (none: the resource's own).
    Shader { resource: u64, desc: Option<[u32; 10]> },
    Unordered { resource: u64, counter: u64, desc: Option<[u32; 10]> },
    Sampler([u32; 13]),
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: unordered?, the resource
    /// description words, then the view's (words 10 and 11 are the address).
    Placed { unordered: bool, resource: [u32; 14], desc: [u32; 16] },
}

impl View {
    /// The resource objects the view names.
    pub fn resources(&self) -> Vec<u64> {
        match self {
            View::Shader { resource, .. } => vec![*resource],
            View::Unordered { resource, counter, .. } => vec![*resource, *counter],
            _ => vec![],
        }
    }
    /// The resource objects the view names without allocating (`0` = none).
    #[inline]
    pub fn resource_pair(&self) -> [u64; 2] {
        match self {
            View::Shader { resource, .. } => [*resource, 0],
            View::Unordered { resource, counter, .. } => [*resource, *counter],
            _ => [0, 0],
        }
    }
    /// The memory address of a placed view.
    pub fn placed_address(&self) -> Option<u64> {
        match self {
            View::Placed { desc, .. } => Some(u64::from(desc[10]) | u64::from(desc[11]) << 32),
            _ => None,
        }
    }
}

pub type Shape = (bool, [u32; 14], [u32; 14]);

#[derive(Default, Debug)]
pub struct ViewTable {
    pub entries: Vec<(View, u32)>,
    pub free: Vec<u32>,
    pub shapes: Vec<Shape>,
}

struct Cur<'a>(&'a [u8]);

impl Cur<'_> {
    fn u8(&mut self) -> Option<u8> {
        let (&b, r) = self.0.split_first()?;
        self.0 = r;
        Some(b)
    }
    fn u32(&mut self) -> Option<u32> {
        let (h, r) = self.0.split_at_checked(4)?;
        self.0 = r;
        Some(u32::from_le_bytes(h.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        let (h, r) = self.0.split_at_checked(8)?;
        self.0 = r;
        Some(u64::from_le_bytes(h.try_into().ok()?))
    }
    fn words<const N: usize>(&mut self) -> Option<[u32; N]> {
        let mut w = [0u32; N];
        for x in &mut w {
            *x = self.u32()?;
        }
        Some(w)
    }
}

impl ViewTable {
    /// Parses `views.bin`; `None` when it does not parse exactly.
    pub fn parse(data: &[u8]) -> Option<ViewTable> {
        let d = &mut Cur(data);
        let mut t = ViewTable::default();
        let n = d.u32()?;
        for _ in 0..n {
            let generation = d.u32()?;
            t.entries.push((Self::view(d)?, generation));
        }
        let free = d.u32()?;
        for _ in 0..free {
            t.free.push(d.u32()?);
        }
        let shapes = d.u32()?;
        for _ in 0..shapes {
            t.shapes.push(Self::shape(d)?);
        }
        d.0.is_empty().then_some(t)
    }

    /// One view in the `views.bin` encoding: a kind byte, then its fields.
    fn view(d: &mut Cur<'_>) -> Option<View> {
        Some(match d.u8()? {
            0 => View::Constant { address: d.u64()?, size: d.u32()? },
            1 => {
                let resource = d.u64()?;
                let some = d.u8()? != 0;
                let w = d.words::<10>()?;
                View::Shader { resource, desc: some.then_some(w) }
            }
            2 => {
                let resource = d.u64()?;
                let counter = d.u64()?;
                let some = d.u8()? != 0;
                let w = d.words::<10>()?;
                View::Unordered { resource, counter, desc: some.then_some(w) }
            }
            3 => View::Sampler(d.words::<13>()?),
            4 => View::ConsoleSampler(d.words::<27>()?),
            5 => {
                let unordered = d.u8()? != 0;
                View::Placed { unordered, resource: d.words::<14>()?, desc: d.words::<16>()? }
            }
            _ => return None,
        })
    }

    fn shape(d: &mut Cur<'_>) -> Option<Shape> {
        let u = d.u8()? != 0;
        Some((u, d.words::<14>()?, d.words::<14>()?))
    }

    /// Applies a live view-table event (`Call::ViewEntry`, `ViewShape`, `ViewForget`; boxon-gpu-vk
    /// sends them under its table's lock, so applied in stream order the table is boxon-gpu-vk's
    /// at that point and [`ViewTable::resolve`] answers as its `view_at` does). False for other
    /// calls and for events that do not parse.
    pub fn apply(&mut self, call: &crate::decode::Call<'_>) -> bool {
        use crate::decode::Call;
        match *call {
            Call::ViewEntry { i, generation, view: Some(b) } => {
                let d = &mut Cur(b);
                let Some(view) = Self::view(d).filter(|_| d.0.is_empty()) else { return false };
                let slot = self.slot(i);
                *slot = (view, generation);
                true
            }
            Call::ViewForget { i, generation } => {
                self.slot(i).1 = generation;
                true
            }
            Call::ViewShape { number, shape: Some(b) } => {
                let d = &mut Cur(b);
                let Some(shape) = Self::shape(d).filter(|_| d.0.is_empty()) else { return false };
                let n = number as usize;
                if self.shapes.len() <= n {
                    self.shapes.resize(n + 1, (false, [0; 14], [0; 14]));
                }
                self.shapes[n] = shape;
                true
            }
            _ => false,
        }
    }

    #[inline]
    fn decode_constant_payload(i: u32, generation: u32) -> (u64, u32) {
        let payload = u64::from(generation & GENERATIONS) << 32 | u64::from(i);
        let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
        let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
        (payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
    }

    /// Entry `i`, the table grown to hold it (filler entries match no record: their generation
    /// has the kind bits set).
    fn slot(&mut self, i: u32) -> &mut (View, u32) {
        let i = i as usize;
        if self.entries.len() <= i {
            self.entries.resize(i + 1, (View::Constant { address: 0, size: 0 }, u32::MAX));
        }
        &mut self.entries[i]
    }

    /// The view a slot's three words name, as a borrowed zero-copy reference for inline/placed fast paths.
    #[inline]
    pub fn resolve_ref(&self, slot: [u32; 3]) -> ResolvedRef<'_> {
        let [tag, i, generation] = slot;
        if tag != VIEW_TAG {
            return ResolvedRef::NotAView(tag);
        }
        match generation >> KIND_SHIFT {
            0 => match self.entries.get(i as usize) {
                None => ResolvedRef::BeyondTable,
                Some((v, current)) if *current == generation => ResolvedRef::Borrowed(v),
                Some(_) => ResolvedRef::Stale,
            },
            CONSTANT => {
                let (address, size) = Self::decode_constant_payload(i, generation);
                ResolvedRef::Constant { address, size }
            }
            PLACED => {
                let payload = u64::from(generation & GENERATIONS) << 32 | u64::from(i);
                let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
                match self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize) {
                    None => ResolvedRef::BadShape,
                    Some(&(unordered, ref resource, ref rest)) => ResolvedRef::Placed { unordered, resource, rest, address },
                }
            }
            _ => ResolvedRef::Stale,
        }
    }

    /// The view a slot's three words name, as the title's run would read it.
    pub fn resolve(&self, slot: [u32; 3]) -> Resolved {
        let [tag, i, generation] = slot;
        if tag != VIEW_TAG {
            return Resolved::NotAView(tag);
        }
        match generation >> KIND_SHIFT {
            0 => match self.entries.get(i as usize) {
                None => Resolved::BeyondTable,
                Some((v, current)) if *current == generation => Resolved::View(v.clone()),
                Some(_) => Resolved::Stale,
            },
            CONSTANT => {
                let (address, size) = Self::decode_constant_payload(i, generation);
                Resolved::View(View::Constant { address, size })
            }
            PLACED => {
                let payload = u64::from(generation & GENERATIONS) << 32 | u64::from(i);
                let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
                match self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize) {
                    None => Resolved::BadShape,
                    Some(&(unordered, resource, rest)) => {
                        let mut desc = [0u32; 16];
                        desc[..10].copy_from_slice(&rest[..10]);
                        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
                        desc[12..].copy_from_slice(&rest[10..]);
                        Resolved::View(View::Placed { unordered, resource, desc })
                    }
                }
            }
            _ => Resolved::Stale,
        }
    }
}

/// Decodes an inline constant-buffer descriptor `[tag, i, generation]` directly without constructing a `View`.
#[inline]
pub fn decode_constant_words(slot: [u32; 3]) -> Option<(u64, u32)> {
    let [tag, i, generation] = slot;
    if tag != VIEW_TAG || (generation >> KIND_SHIFT) != CONSTANT {
        return None;
    }
    Some(ViewTable::decode_constant_payload(i, generation))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedRef<'a> {
    Constant { address: u64, size: u32 },
    Placed { unordered: bool, resource: &'a [u32; 14], rest: &'a [u32; 14], address: u64 },
    Borrowed(&'a View),
    NotAView(u32),
    BeyondTable,
    Stale,
    BadShape,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Resolved {
    View(View),
    /// The slot's tag is not `vVIE` (a render target record, or empty).
    NotAView(u32),
    /// Table entry past the window-start table (made inside the window).
    BeyondTable,
    /// The entry's generation moved on (or an unknown kind).
    Stale,
    BadShape,
}

/// A render target or depth view record in descriptor memory (112 bytes at
/// most): tag, described flag, resource object, six description words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetRecord {
    pub tag: u32,
    pub described: bool,
    pub resource: u64,
    pub desc: [u32; 6],
}

impl TargetRecord {
    pub const SIZE: usize = 40;
    pub fn parse(b: &[u8]) -> Option<TargetRecord> {
        if b.len() < Self::SIZE {
            return None;
        }
        let tag = u32_at(b, 0);
        if tag != RTV_TAG && tag != DSV_TAG {
            return None;
        }
        let mut desc = [0u32; 6];
        for (i, d) in desc.iter_mut().enumerate() {
            *d = u32_at(b, 16 + 4 * i);
        }
        Some(TargetRecord { tag, described: u32_at(b, 4) != 0, resource: u64_at(b, 8), desc })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::Call;

    fn shader_view_bytes(resource: u64, desc: [u32; 10]) -> Vec<u8> {
        let mut b = vec![1];
        b.extend_from_slice(&resource.to_le_bytes());
        b.push(1);
        desc.iter().for_each(|w| b.extend_from_slice(&w.to_le_bytes()));
        b
    }

    /// The live table events, applied in order, resolve as boxon-gpu-vk's `view_at` does.
    #[test]
    fn table_events_resolve_like_view_at() {
        let mut t = ViewTable::default();
        let v = shader_view_bytes(0x1234, [28, 4, 0, 1, 0, 0, 0, 0, 0, 0]);
        // Entry 2 first (entries can arrive out of order across a gap).
        assert!(t.apply(&Call::ViewEntry { i: 2, generation: 1, view: Some(&v) }));
        assert!(matches!(t.resolve([VIEW_TAG, 2, 1]), Resolved::View(View::Shader { resource: 0x1234, .. })));
        // The gap matches no record.
        assert_eq!(t.resolve([VIEW_TAG, 0, 1]), Resolved::Stale);
        assert_eq!(t.resolve([VIEW_TAG, 9, 1]), Resolved::BeyondTable);
        // Freed: the old generation goes stale; reused with the new one, it names the new view.
        assert!(t.apply(&Call::ViewForget { i: 2, generation: 2 }));
        assert_eq!(t.resolve([VIEW_TAG, 2, 1]), Resolved::Stale);
        let w = shader_view_bytes(0x5678, [0; 10]);
        assert!(t.apply(&Call::ViewEntry { i: 2, generation: 2, view: Some(&w) }));
        assert!(matches!(t.resolve([VIEW_TAG, 2, 2]), Resolved::View(View::Shader { resource: 0x5678, .. })));
        // Trailing bytes: refused.
        let mut bad = w.clone();
        bad.push(0);
        assert!(!t.apply(&Call::ViewEntry { i: 3, generation: 1, view: Some(&bad) }));
    }

    #[test]
    fn shape_events_number_placed_views() {
        let mut t = ViewTable::default();
        let mut s = vec![1u8];
        (0..28u32).for_each(|w| s.extend_from_slice(&w.to_le_bytes()));
        assert!(t.apply(&Call::ViewShape { number: 0, shape: Some(&s) }));
        // A placed record: shape 0 at address 0x10000.
        let payload: u64 = 0x10000;
        let slot = [VIEW_TAG, payload as u32, PLACED << KIND_SHIFT | (payload >> 32) as u32];
        match t.resolve(slot) {
            Resolved::View(v @ View::Placed { unordered: true, .. }) => assert_eq!(v.placed_address(), Some(0x10000)),
            other => panic!("{other:?}"),
        }
        let other_shape = [VIEW_TAG, payload as u32, PLACED << KIND_SHIFT | (1 << (PLACED_ADDRESS_BITS - 32))];
        assert_eq!(t.resolve(other_shape), Resolved::BadShape);
    }
}
