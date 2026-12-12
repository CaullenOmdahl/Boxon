//! `regions.txt` (from `probe.rs`): `T base size kind` lines are the
//! title's reserved regions (to reserve at their addresses); `R base size
//! state protect type allocation_base` lines are the recording process's
//! whole address-space map (Windows VirtualQuery output).

use std::io;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Region {
    pub base: u64,
    pub size: u64,
    pub kind: String,
}

#[derive(Clone, Debug)]
pub struct Mapping {
    pub base: u64,
    pub size: u64,
    /// Windows MEM_* state: 0x1000 commit, 0x2000 reserve, 0x10000 free.
    pub state: u64,
    pub protect: u64,
    pub kind: u64,
    pub allocation_base: u64,
}

#[derive(Default, Debug)]
pub struct Regions {
    pub title: Vec<Region>,
    pub map: Vec<Mapping>,
}

fn hex(s: &str) -> Option<u64> {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).ok()
}

pub fn parse(text: &str) -> Regions {
    let mut out = Regions::default();
    for l in text.lines() {
        let f: Vec<&str> = l.split_whitespace().collect();
        match f.as_slice() {
            ["T", b, s, k] => {
                if let (Some(base), Some(size)) = (hex(b), hex(s)) {
                    out.title.push(Region { base, size, kind: (*k).to_owned() });
                }
            }
            ["R", b, s, st, pr, ty, ab] => {
                if let (Some(base), Some(size), Some(state), Some(protect), Some(kind), Some(allocation_base)) =
                    (hex(b), hex(s), hex(st), hex(pr), hex(ty), hex(ab))
                {
                    out.map.push(Mapping { base, size, state, protect, kind, allocation_base });
                }
            }
            _ => {}
        }
    }
    out
}

pub fn load(path: &Path) -> io::Result<Regions> {
    Ok(parse(&std::fs::read_to_string(path)?))
}

impl Regions {
    /// Title regions merged into disjoint spans at 64 KiB granularity (as
    /// the recorder's replay reserved them).
    pub fn merged(&self) -> Vec<(u64, u64)> {
        const G: u64 = 0x1_0000;
        let mut spans: Vec<(u64, u64)> =
            self.title.iter().map(|r| (r.base & !(G - 1), (r.base + r.size).next_multiple_of(G))).collect();
        spans.sort_unstable();
        let mut out: Vec<(u64, u64)> = Vec::new();
        for (s, e) in spans {
            match out.last_mut() {
                Some(l) if s <= l.1 => l.1 = l.1.max(e),
                _ => out.push((s, e)),
            }
        }
        out
    }
    /// The title region kind containing `addr`.
    pub fn kind_of(&self, addr: u64) -> Option<&Region> {
        self.title.iter().find(|r| addr >= r.base && addr < r.base + r.size)
    }
}
