//! One streaming pass over `events.bin`: builds the object table, the log of
//! the window's calls (with the descriptor slots the GPU layer read right
//! before each), the memory ranges each present reads and the descriptor
//! heap placements. Memory use: the call log (~10 MB of arguments, ~50 MB of
//! slot reads) and the object table (~100 MB for 84k pipelines); event
//! payloads are streamed through one reused buffer.

use crate::decode::{self, Call, DecodeError};
use crate::objects::{Kind, ObjectTable};
use crate::views::ViewTable;
use boxrec::event::{self, Event, Parsed, Reader};
use boxrec::regions::Regions;
use boxrec::restore::RangeSet;
use std::collections::{BTreeSet, HashMap};
use std::io;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug)]
pub struct SlotRead {
    pub addr: u64,
    pub words: [u32; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct LoggedCall {
    pub seq: u64,
    /// Which present (0-based) the call comes before.
    pub present: u32,
    pub entry: u16,
    pub this: u64,
    pub args: (u32, u32),
    pub slots: (u32, u32),
}

#[derive(Default)]
pub struct CallLog {
    pub data: Vec<u8>,
    pub slots: Vec<SlotRead>,
    pub calls: Vec<LoggedCall>,
}

impl CallLog {
    pub fn args(&self, c: &LoggedCall) -> &[u8] {
        &self.data[c.args.0 as usize..(c.args.0 + c.args.1) as usize]
    }
    pub fn slot_reads(&self, c: &LoggedCall) -> &[SlotRead] {
        &self.slots[c.slots.0 as usize..(c.slots.0 + c.slots.1) as usize]
    }
    pub fn decode(&self, c: &LoggedCall) -> Result<decode::CallRec<'_>, DecodeError> {
        decode::decode_call(c.entry, c.this, self.args(c))
    }
}

#[derive(Clone, Debug)]
pub struct PresentSpan {
    pub frame: u64,
    /// Index range into `CallLog::calls`.
    pub calls: std::ops::Range<usize>,
    /// Sequence number of the FRAME event.
    pub seq: u64,
}

#[derive(Default, Debug)]
pub struct Counts {
    pub calls: u64,
    pub creates: u64,
    pub gone: u64,
    pub memory_blocks: u64,
    pub memory_block_bytes: u64,
    pub slot_reads: u64,
    pub same: u64,
    pub same_bytes: u64,
    pub call_errors: u64,
    pub create_errors: u64,
    pub first_errors: Vec<String>,
    pub calls_by_entry: std::collections::BTreeMap<u16, u64>,
    pub creates_by_entry: std::collections::BTreeMap<u16, u64>,
}

pub struct Scan {
    pub folder: PathBuf,
    pub objects: ObjectTable,
    pub log: CallLog,
    pub presents: Vec<PresentSpan>,
    pub window_start_seq: u64,
    pub first_frame: u64,
    /// Memory (MEMORY blocks and SAME) read in each present, by present index.
    pub memory: Vec<RangeSet>,
    /// Render target / depth handles named in the window.
    pub target_handles: BTreeSet<u64>,
    pub regions: Regions,
    pub views: ViewTable,
    pub counts: Counts,
    /// Heaps whose placement was found again: heap id -> start.
    pub heap_starts: HashMap<u64, u64>,
}

struct Scanner {
    objects: ObjectTable,
    log: CallLog,
    presents: Vec<PresentSpan>,
    window_start_seq: u64,
    first_frame: u64,
    memory: Vec<RangeSet>,
    target_handles: BTreeSet<u64>,
    counts: Counts,
    pending: Vec<SlotRead>,
    present_first_call: usize,
    started: bool,
    regions: Regions,
    bound: HashMap<u64, Vec<u64>>,
    first_handle: HashMap<u64, u64>,
}

impl Scanner {
    fn err(&mut self, s: String) {
        if self.counts.first_errors.len() < 10 {
            self.counts.first_errors.push(s);
        }
    }

    fn event(&mut self, e: Event<'_>) {
        let seq = e.seq;
        match e.parse() {
            Parsed::Create { entry, this, made, addresses, args } => {
                self.counts.creates += 1;
                *self.counts.creates_by_entry.entry(entry).or_default() += 1;
                match decode::decode_create(entry, this, made, addresses, args) {
                    Ok(c) => self.objects.create(seq, &c),
                    Err(er) => {
                        self.counts.create_errors += 1;
                        self.err(format!("create {entry}: {er:?}"));
                    }
                }
            }
            Parsed::Gone(id) => {
                self.counts.gone += 1;
                self.objects.gone(seq, id);
            }
            Parsed::Start { frame, .. } => {
                self.started = true;
                self.window_start_seq = seq;
                self.first_frame = frame;
                self.objects.window_start = Some(seq);
                self.memory.push(RangeSet::default());
            }
            Parsed::Memory { addr, data } => {
                if data.len() == 12 {
                    self.counts.slot_reads += 1;
                    let w = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
                    self.pending.push(SlotRead { addr, words: [w(0), w(1), w(2)] });
                } else if let Some(m) = self.memory.last_mut() {
                    self.counts.memory_blocks += 1;
                    self.counts.memory_block_bytes += data.len() as u64;
                    m.insert(addr, addr + data.len() as u64);
                }
            }
            Parsed::Same { addr, len, .. } => {
                self.counts.same += 1;
                self.counts.same_bytes += u64::from(len);
                if let Some(m) = self.memory.last_mut() {
                    m.insert(addr, addr + u64::from(len));
                }
            }
            Parsed::Call { entry, this, args } => self.call(seq, entry, this, args),
            Parsed::Frame(frame) => {
                let end = self.log.calls.len();
                self.presents.push(PresentSpan { frame, calls: self.present_first_call..end, seq });
                self.present_first_call = end;
                self.memory.push(RangeSet::default());
            }
            Parsed::End(_) | Parsed::Unknown(_) => {}
        }
    }

    fn call(&mut self, seq: u64, entry: u16, this: u64, args: &[u8]) {
        self.counts.calls += 1;
        *self.counts.calls_by_entry.entry(entry).or_default() += 1;
        match decode::decode_call(entry, this, args) {
            Err(er) => {
                self.counts.call_errors += 1;
                self.err(format!("call {entry}: {er:?}"));
            }
            Ok(c) => match c.call {
                Call::Heaps(h) => {
                    self.bound.insert(this, h);
                }
                Call::GraphicsTable { handle, .. } | Call::ComputeTable { handle, .. } => {
                    for h in self.bound.get(&this).into_iter().flatten() {
                        self.first_handle.entry(*h).or_insert(handle);
                    }
                }
                Call::Targets { ref handles, depth, .. } => {
                    self.target_handles.extend(handles.iter().copied());
                    self.target_handles.extend(depth);
                }
                Call::ClearRtv { handle, .. } | Call::ClearDsv { handle, .. } => {
                    self.target_handles.insert(handle);
                }
                Call::SetName { utf16 } => {
                    let name = decode::decode_utf16le(utf16);
                    self.objects.set_name(seq, this, name.as_deref());
                }
                _ => {}
            },
        }
        let a0 = self.log.data.len() as u32;
        self.log.data.extend_from_slice(args);
        let s0 = self.log.slots.len() as u32;
        let n = self.pending.len() as u32;
        self.log.slots.append(&mut self.pending);
        self.log.calls.push(LoggedCall {
            seq,
            present: self.presents.len() as u32,
            entry,
            this,
            args: (a0, args.len() as u32),
            slots: (s0, n),
        });
    }
}

/// Descriptor heaps made without their placement start where the title's
/// reservation holding the first table handle named while they were bound
/// starts (`replay.rs` `PlacedHeaps`); `None` when none was named.
fn heap_start(regions: &Regions, kind: u32, count: u32, handle: u64) -> Option<u64> {
    let step = [32u64, 16, 128, 128].get(kind as usize)?;
    let size = step * u64::from(count.max(1));
    let r = regions.title.iter().find(|r| (r.base..r.base + r.size).contains(&handle))?;
    (handle < r.base + size && size <= r.size).then_some(r.base)
}

impl Scan {
    /// Scans `events.bin`, loads `regions.txt` and `views.bin`.
    pub fn open(folder: &Path) -> io::Result<Scan> {
        let regions = boxrec::regions::load(&folder.join("regions.txt"))?;
        let views = ViewTable::parse(&std::fs::read(folder.join("views.bin"))?)
            .ok_or_else(|| io::Error::other("views.bin does not parse"))?;
        let mut s = Scanner {
            objects: ObjectTable::default(),
            log: CallLog::default(),
            presents: Vec::new(),
            window_start_seq: 0,
            first_frame: 0,
            memory: Vec::new(),
            target_handles: BTreeSet::new(),
            counts: Counts::default(),
            pending: Vec::new(),
            present_first_call: 0,
            started: false,
            regions,
            bound: HashMap::new(),
            first_handle: HashMap::new(),
        };
        let mut r = Reader::open(&folder.join("events.bin"))?;
        r.for_each(|e| {
            s.event(e);
            true
        })?;
        let _ = event::CALL;
        // Descriptor heap placements found again.
        let mut heap_starts = HashMap::new();
        let ids: Vec<u64> = s.objects.by_id.keys().copied().collect();
        for id in ids {
            let Some(o) = s.objects.latest_mut(id) else { continue };
            if let Kind::DescriptorHeap { kind, count, start, .. } = &mut o.kind {
                if start.is_none()
                    && let Some(&h) = s.first_handle.get(&id)
                {
                    *start = heap_start(&s.regions, *kind, *count, h);
                }
                if let Some(st) = *start {
                    heap_starts.insert(id, st);
                }
            }
        }
        Ok(Scan {
            folder: folder.to_path_buf(),
            objects: s.objects,
            log: s.log,
            presents: s.presents,
            window_start_seq: s.window_start_seq,
            first_frame: s.first_frame,
            memory: s.memory,
            target_handles: s.target_handles,
            regions: s.regions,
            views,
            counts: s.counts,
            heap_starts,
        })
    }
}
