//! The replayer: walks a present of the capture in recorded order and drives
//! a [`Backend`].
//!
//! Order, as the capture's own `replay.rs` runs it: device and queue calls
//! as they occur; list calls are collected per list (from `ListReset` to
//! `ListClose`) and run when a queue `Execute` names the list (so a list
//! recorded in an earlier present and executed in this one replays whole).
//! Calls of the present before the chosen one run as a state pass only
//! (descriptor views, list logs), not forwarded to the backend.
//!
//! Descriptor handling: the 12-byte slot reads that precede a call (see
//! `scan`) are resolved through `views.bin` ([`Resolver`]); a slot whose
//! content changed is announced with [`Backend::write_view`] before the
//! call. Descriptor-creating calls of the window update the resolver (new
//! shapes of placed views, new direct views) so that slot reads of later
//! calls resolve.

use crate::backend::*;
use crate::d3d::*;
use crate::decode::Call;
use crate::issues::Issues;
use crate::objects::{Kind, Object};
use crate::scan::{LoggedCall, Scan};
use crate::snapshot::{self, SparseMemory};
use crate::views::{Resolved, Shape, TargetRecord, View, ViewTable};
use std::collections::{BTreeMap, HashMap, HashSet};
use crate::texture::{self, TexKey, TextureInfo};
use boxrec::event::Entry;
use boxrec::restore::RangeSet;

/// Views.bin plus what the window's descriptor calls add to it.
pub struct Resolver {
    table: ViewTable,
    shape_index: HashMap<Shape, u32>,
    /// Views made by calls of the window, by slot address.
    direct: HashMap<u64, View>,
}

fn words<const N: usize>(b: &[u8]) -> [u32; N] {
    let mut w = [0u32; N];
    for (i, x) in w.iter_mut().enumerate() {
        *x = crate::rd::u32_at(b, i * 4);
    }
    w
}

impl Resolver {
    pub fn new(table: ViewTable) -> Resolver {
        let shape_index = table.shapes.iter().enumerate().map(|(i, s)| (*s, i as u32)).collect();
        Resolver { table, shape_index, direct: HashMap::new() }
    }

    fn placed(&mut self, unordered: bool, resource: &[u8], desc: &[u8], handle: u64) {
        let (r, d) = (words::<14>(resource), words::<16>(desc));
        let mut rest = [0u32; 14];
        rest[..10].copy_from_slice(&d[..10]);
        rest[10..].copy_from_slice(&d[12..]);
        let shape = (unordered, r, rest);
        if !self.shape_index.contains_key(&shape) {
            self.shape_index.insert(shape, self.table.shapes.len() as u32);
            self.table.shapes.push(shape);
        }
        self.direct.insert(handle, View::Placed { unordered, resource: r, desc: d });
    }

    /// Applies a descriptor-creating or copying call.
    pub fn apply(&mut self, call: &Call<'_>) {
        match call {
            Call::CreateCbv { desc, handle } => {
                let d = desc.unwrap_or(&[]);
                self.direct.insert(*handle, View::Constant { address: crate::rd::u64_at(d, 0), size: crate::rd::u32_at(d, 8) });
            }
            Call::CreateSrv { resource, desc, handle } => {
                self.direct.insert(*handle, View::Shader { resource: *resource, desc: desc.filter(|d| d.len() >= 40).map(words::<10>) });
            }
            Call::CreateUav { resource, counter, desc, handle } => {
                self.direct.insert(
                    *handle,
                    View::Unordered { resource: *resource, counter: *counter, desc: desc.filter(|d| d.len() >= 40).map(words::<10>) },
                );
            }
            Call::CreateSampler { desc: Some(d), handle } => {
                self.direct.insert(*handle, View::Sampler(words::<13>(d)));
            }
            Call::CreateSamplerX { desc: Some(d), handle } => {
                self.direct.insert(*handle, View::ConsoleSampler(words::<27>(d)));
            }
            Call::CreatePlacedSrv { resource: Some(r), desc: Some(d), handle } => self.placed(false, r, d, *handle),
            Call::CreatePlacedUav { resource: Some(r), desc: Some(d), handle } => self.placed(true, r, d, *handle),
            Call::ViewEntry { .. } | Call::ViewForget { .. } => {
                self.table.apply(call);
            }
            Call::ViewShape { number, .. } => {
                if self.table.apply(call) {
                    let shape = self.table.shapes[*number as usize];
                    self.shape_index.insert(shape, *number);
                }
            }
            Call::CopyDescriptorsSimple { count, dst, src, kind } => {
                let stride = if *kind == 1 { 16 } else { 32 };
                for i in 0..u64::from(*count) {
                    if let Some(v) = self.direct.get(&(src + i * stride)).cloned() {
                        self.direct.insert(dst + i * stride, v);
                    }
                }
            }
            _ => {}
        }
    }

    pub fn resolve(&self, addr: u64, words: [u32; 3]) -> Resolved {
        match self.table.resolve(words) {
            r @ (Resolved::View(_) | Resolved::NotAView(_)) => r,
            other => match self.direct.get(&addr) {
                Some(v) => Resolved::View(v.clone()),
                None => other,
            },
        }
    }
}

/// What a replay did.
#[derive(Default, Debug)]
pub struct ReplayStats {
    pub calls_forwarded: u64,
    pub calls_by_entry: BTreeMap<String, u64>,
    pub lists_replayed: u64,
    pub list_calls_replayed: u64,
    pub executes: u64,
    pub lists_skipped: u64,
    /// Lists closed inside the replayed present and not executed by the end of the window.
    pub recorded_not_executed_lists: u64,
    pub recorded_not_executed_calls: u64,
    pub state_pass_calls: u64,
    pub slot_reads: u64,
    pub slot_writes_forwarded: u64,
    pub raw_by_class: BTreeMap<String, u64>,
    pub raw_with_full: u64,
    pub slots_by_class: BTreeMap<String, u64>,
    pub targets_resolved: u64,
    pub targets_unresolved: u64,
    pub objects_created: u64,
    pub objects_destroyed: u64,
}

pub struct Replayer<'a> {
    /// Textures the replayed presents reference, with how they are used.
    pub textures: BTreeMap<TexKey, TextureInfo>,
    host: Option<(crate::hostbin::HostIndex, HashMap<u64, usize>)>,
    /// Event sequence title-memory contents are restored up to (the start of
    /// the replayed present).
    pub contents_seq: u64,
    pub scan: &'a Scan,
    pub mem: SparseMemory,
    pub snapshot_ranges: RangeSet,
    pub resolver: Resolver,
    pub issues: Issues,
    pub stats: ReplayStats,
    slot_cache: HashMap<u64, [u32; 3]>,
    /// When set, only these lists are replayed (the others are skipped).
    pub only_lists: Option<HashSet<u64>>,
    /// Full 32-byte slots for reads that are no view record (by index into `log.slots`).
    pub full32: HashMap<usize, crate::rawdesc::Slot32>,
    addr: crate::addr::AddrIndex,
    created: HashSet<(u64, u64)>,
    due_gone: BTreeMap<u64, Vec<u64>>,
}

impl<'a> Replayer<'a> {
    /// Loads what a replay needs besides the scan: the sparse memory (only
    /// the render target and depth records the window names, from
    /// `memory.bin`) and the snapshot's ranges.
    pub fn new(scan: &'a Scan) -> std::io::Result<Replayer<'a>> {
        let mut mem = SparseMemory::default();
        for &h in &scan.target_handles {
            mem.want(h, TargetRecord::SIZE as u64);
        }
        let info = snapshot::walk(&scan.folder.join("memory.bin"), &mut mem)?;
        let table = ViewTable::parse(&std::fs::read(scan.folder.join("views.bin"))?).unwrap();
        // The main view heap, restored sparsely, for the reads that are no view record.
        let heap = scan
            .objects
            .iter()
            .filter_map(|o| match &o.kind {
                Kind::DescriptorHeap { kind: 0, count, start: Some(s), .. } => Some((*s, u64::from(*count) * 32)),
                _ => None,
            })
            .max_by_key(|h| h.1);
        let full32 = match heap {
            Some(h) => crate::rawdesc::collect(scan, h, |k| {
                matches!(table.resolve(scan.log.slots[k].words), Resolved::NotAView(t) if t != 0)
            })?,
            None => HashMap::new(),
        };
        let addr = crate::addr::AddrIndex::new(scan, info.ranges.clone(), scan.presents.len() as u32 - 1);
        let host = crate::hostbin::index(&scan.folder.join("host.bin")).ok().map(|i| {
            let l = texture::host_lookup(&i);
            (i, l)
        });
        Ok(Replayer {
            textures: BTreeMap::new(),
            host,
            contents_seq: scan.window_start_seq,
            full32,
            addr,
            scan,
            mem,
            snapshot_ranges: info.ranges,
            resolver: Resolver::new(ViewTable::parse(&std::fs::read(scan.folder.join("views.bin"))?).unwrap()),
            issues: Issues::default(),
            stats: ReplayStats::default(),
            slot_cache: HashMap::new(),
            only_lists: None,
            created: HashSet::new(),
            due_gone: BTreeMap::new(),
        })
    }

    /// Notes a reference to a texture (resource object or placed memory).
    fn note_tex(&mut self, key: TexKey, usage: u32, seq: u64) {
        if let Some(t) = self.textures.get_mut(&key) {
            t.usage |= usage;
            return;
        }
        let (desc, address) = match key {
            TexKey::Object(id) => {
                let Some(o) = self.scan.objects.get(id, seq) else { return };
                let Kind::Resource(r) = &o.kind else { return };
                (r.desc, r.address.or(o.addresses.first().copied()))
            }
            TexKey::Placed { address, desc } => {
                let mut b = [0u8; 56];
                for (i, w) in desc.iter().enumerate() {
                    b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }
                (ResourceDesc::parse(&b), Some(address))
            }
        };
        let Some(desc) = desc else { return };
        let host = match (&self.host, key) {
            (Some((idx, lookup)), TexKey::Object(id)) => lookup.get(&id).map(|&i| (i, &idx.textures[i])),
            _ => None,
        };
        if let Some(mut t) = TextureInfo::build(key, desc, address, host, seq) {
            t.usage = usage;
            self.textures.insert(key, t);
        }
    }

    /// The contents of a texture at the replayed present's start, as
    /// [`TextureInfo::subresources`] lays them out; `None` when the texture
    /// is unknown, has no recorded contents, or cannot be decoded. Title
    /// memory is restored sparsely (the texture's own pages only).
    pub fn texture_contents(&mut self, id: u64) -> Option<Vec<u8>> {
        self.texture_contents_key(&TexKey::Object(id))
    }

    pub fn texture_contents_key(&mut self, key: &TexKey) -> Option<Vec<u8>> {
        let info = self.textures.get(key)?.clone();
        match info.source {
            texture::Source::HostBin { index } => {
                let (idx, _) = self.host.as_ref()?;
                let t = &idx.textures[index];
                let data = crate::hostbin::read_data(&self.scan.folder.join("host.bin"), idx.packed, t).ok()?;
                info.pack_host(t, &data)
            }
            texture::Source::TitleMemory { address, tiled_bytes } => {
                let mem = crate::memrestore::restore_ranges(self.scan, &[(address, tiled_bytes)], self.contents_seq).ok()?;
                let mut tiled = vec![0u8; tiled_bytes as usize];
                if !mem.read(address, &mut tiled) {
                    return None;
                }
                info.detile(&tiled).ok()
            }
            texture::Source::None(_) => None,
        }
    }

    fn flush_gone(&mut self, be: &mut dyn Backend, seq: u64) {
        while let Some(e) = self.due_gone.first_entry() {
            if *e.key() > seq {
                break;
            }
            for id in e.remove() {
                be.destroy_object(id);
                self.stats.objects_destroyed += 1;
            }
        }
    }

    /// The object alive at `seq`, made known to the backend on first use.
    fn obj(&mut self, be: &mut dyn Backend, id: u64, seq: u64, what: &str) -> Option<&'a Object> {
        if id == 0 {
            return None;
        }
        match self.scan.objects.get(id, seq) {
            Some(o) => {
                if self.created.insert((id, o.created)) {
                    be.create_object(o);
                    if let Some(name) = o.name.as_deref() {
                        be.set_name(id, Some(name));
                    }
                    self.stats.objects_created += 1;
                    if let Some(g) = o.gone {
                        self.due_gone.entry(g).or_default().push(id);
                    }
                }
                Some(o)
            }
            None => {
                let cat = match self.scan.objects.latest(id) {
                    Some(o) if o.gone.is_some() => "object gone before use",
                    Some(_) => "object created after use",
                    None => "object never created in the capture",
                };
                self.issues.note(&format!("{cat} ({what})"), || format!("{id:#x}"));
                None
            }
        }
    }

    fn resource(&mut self, be: &mut dyn Backend, id: u64, seq: u64, what: &str) -> u64 {
        match self.obj(be, id, seq, what) {
            Some(o) if matches!(o.kind, Kind::Resource(_)) => id,
            Some(o) => {
                self.issues.note(&format!("object of the wrong kind ({what}: {})", o.kind.name()), || format!("{id:#x}"));
                id
            }
            None => id,
        }
    }

    fn target(&mut self, be: &mut dyn Backend, handle: u64, depth: bool, seq: u64) -> TargetRef {
        let mut rec = [0u8; TargetRecord::SIZE];
        let parsed = self.mem.read(handle, &mut rec).then(|| TargetRecord::parse(&rec)).flatten();
        match parsed {
            Some(r) => {
                self.stats.targets_resolved += 1;
                self.resource(be, r.resource, seq, "target record resource");
                self.note_tex(TexKey::Object(r.resource), if depth { texture::usage::DSV } else { texture::usage::RTV }, seq);
                TargetRef { handle, resource: r.resource, desc: r.described.then_some(r.desc), depth }
            }
            None => {
                self.stats.targets_unresolved += 1;
                let why = if self.mem.wants(handle, 1) { "target record empty or not a record (memory.bin)" } else { "target handle not loaded" };
                self.issues.note(why, || format!("{handle:#x}"));
                TargetRef { handle, resource: 0, desc: None, depth }
            }
        }
    }

    fn note_view_textures(&mut self, v: &View, seq: u64) {
        match v {
            View::Shader { resource, .. } if *resource != 0 => self.note_tex(TexKey::Object(*resource), texture::usage::SRV, seq),
            View::Unordered { resource, .. } if *resource != 0 => self.note_tex(TexKey::Object(*resource), texture::usage::UAV, seq),
            View::Placed { unordered, resource, .. } if resource[0] != 1 => {
                let address = v.placed_address().unwrap_or(0);
                self.note_tex(TexKey::Placed { address, desc: *resource }, if *unordered { texture::usage::UAV } else { texture::usage::SRV }, seq);
            }
            _ => {}
        }
    }

    fn raw_class(&self, c: &LoggedCall, addr: u64) -> RawClass {
        use crate::addr::AddrClass;
        match self.addr.classify(addr, 12, c.seq) {
            AddrClass::Resource(id) | AddrClass::ResourceEstimate(id) => {
                if c.entry == Entry::ExecuteIndirect as u16 {
                    RawClass::IndirectArguments { buffer: id }
                } else {
                    RawClass::BufferData { buffer: id }
                }
            }
            AddrClass::RestoredMemory | AddrClass::Upload => RawClass::Memory,
            _ => RawClass::Unknown,
        }
    }

    fn slot_reads(&mut self, be: &mut dyn Backend, c: &LoggedCall) {
        for (j, r) in self.scan.log.slot_reads(c).iter().enumerate() {
            self.stats.slot_reads += 1;
            let resolved = self.resolver.resolve(r.addr, r.words);
            let class = match &resolved {
                Resolved::View(v) => view_class(v).to_string(),
                Resolved::NotAView(0) => "empty slot (tag 0)".into(),
                Resolved::NotAView(t) if *t == crate::views::RTV_TAG || *t == crate::views::DSV_TAG => "target record".into(),
                Resolved::NotAView(_) => "other content (not a descriptor, see raw slots)".into(),
                Resolved::BeyondTable => "entry beyond the table".into(),
                Resolved::Stale => "stale generation".into(),
                Resolved::BadShape => "shape beyond the table".into(),
            };
            *self.stats.slots_by_class.entry(class.clone()).or_default() += 1;
            let sv = SlotView { addr: r.addr, words: r.words, resolved: resolved.clone() };
            be.slot_read(&sv);
            if self.slot_cache.get(&r.addr) == Some(&r.words) {
                continue;
            }
            self.slot_cache.insert(r.addr, r.words);
            self.stats.slot_writes_forwarded += 1;
            if let Resolved::View(v) = &resolved {
                for res in v.resources() {
                    // A view of a released resource is stale in the live run
                    // too; the backend reports it, so no complaint here.
                    if res != 0 && self.scan.objects.get(res, c.seq).is_some() {
                        self.resource(be, res, c.seq, "view resource");
                    }
                }
            }
            if let Resolved::NotAView(t) = &resolved
                && *t != 0
                && *t != crate::views::RTV_TAG
                && *t != crate::views::DSV_TAG
            {
                let class = self.raw_class(c, r.addr);
                *self.stats.raw_by_class.entry(format!("{class:?}").split(' ').next().unwrap().split('{').next().unwrap().trim().to_owned()).or_default() += 1;
                let full = self.full32.get(&(c.slots.0 as usize + j)).copied();
                if full.is_some() {
                    self.stats.raw_with_full += 1;
                }
                be.write_raw_slot(&RawSlot { addr: r.addr, words: r.words, full, class });
            }
            if let Resolved::View(v) = &resolved {
                self.note_view_textures(v, c.seq);
            }
            be.write_view(&SlotView { addr: r.addr, words: r.words, resolved });
        }
    }

    /// Replays present `index` (0-based) on `be`.
    pub fn run(&mut self, index: u32, be: &mut dyn Backend) {
        let scan = self.scan;
        let span = scan.presents[index as usize].clone();
        self.contents_seq = if index == 0 { scan.window_start_seq } else { scan.presents[index as usize - 1].seq };
        let info = PresentInfo { index, frame: span.frame, calls: span.calls.len() };
        let mut open: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut closed: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut began = false;
        let mut ran_first: HashSet<usize> = HashSet::new();
        for idx in 0..span.calls.end {
            let c = scan.log.calls[idx];
            let in_span = span.calls.contains(&idx);
            if in_span && !began {
                began = true;
                be.begin_present(&info);
            }
            if in_span {
                be.tick(c.seq);
                self.flush_gone(be, c.seq);
            } else {
                self.stats.state_pass_calls += 1;
            }
            let Ok(rec) = scan.log.decode(&c) else { continue };
            let e = rec.entry;
            if (e as u16) < 100 {
                match e {
                    Entry::ListReset => {
                        open.insert(c.this, vec![idx]);
                    }
                    Entry::ListClose => {
                        let mut v = open.remove(&c.this).unwrap_or_default();
                        v.push(idx);
                        closed.insert(c.this, v);
                    }
                    // The console variants are recorded next to the plain call.
                    Entry::ListResetX | Entry::DispatchX | Entry::CopyResourceX | Entry::CopyTextureRegionX => {}
                    _ => match open.get_mut(&c.this) {
                        Some(v) => v.push(idx),
                        None if in_span => self.issues.note("list call on a list not reset in the window", || format!("{e:?} on {:#x}", c.this)),
                        None => {}
                    },
                }
                continue;
            }
            // Device-level descriptor calls always update the resolver.
            self.resolver.apply(&rec.call);
            if !in_span {
                continue;
            }
            self.stats.calls_forwarded += 1;
            *self.stats.calls_by_entry.entry(format!("{e:?}")).or_default() += 1;
            let seq = c.seq;
            match &rec.call {
                Call::Execute { lists } => {
                    self.obj(be, c.this, seq, "execute queue");
                    self.stats.executes += 1;
                    let mut ran = Vec::new();
                    for &l in lists {
                        if self.only_lists.as_ref().is_some_and(|o| !o.contains(&l)) {
                            continue;
                        }
                        if self.obj(be, l, seq, "executed list").is_none() {
                            continue;
                        }
                        match closed.get(&l) {
                            Some(v) => {
                                ran_first.insert(v[0]);
                                self.run_list(be, l, v);
                                ran.push(l);
                            }
                            None => {
                                self.stats.lists_skipped += 1;
                                self.issues.note("executed list not recorded whole in the window", || format!("{l:#x}"));
                            }
                        }
                    }
                    be.submit(c.this, &ran);
                }
                Call::Signal { fence, value } => {
                    self.obj(be, c.this, seq, "queue");
                    self.obj(be, *fence, seq, "signal fence");
                    be.signal(c.this, *fence, *value);
                }
                Call::Wait { fence, value } => {
                    self.obj(be, c.this, seq, "queue");
                    self.obj(be, *fence, seq, "wait fence");
                    be.wait(c.this, *fence, *value);
                }
                Call::FenceSignal { value } => {
                    self.obj(be, c.this, seq, "fence");
                    be.fence_signal(c.this, *value);
                }
                Call::Present { resources, .. } => {
                    self.obj(be, c.this, seq, "present queue");
                    for &r in resources {
                        self.resource(be, r, seq, "present resource");
                        self.note_tex(TexKey::Object(r), texture::usage::PRESENT, seq);
                    }
                    be.present(c.this, resources);
                }
                Call::CopyPageMappings => {}
                Call::CopyPageMappingsRanges { count, pool, pool_pages, .. } => {
                    self.obj(be, c.this, seq, "queue");
                    be.copy_page_mappings(c.this, *count, *pool, *pool_pages);
                }
                Call::UnregisterPagePool { .. } => {}
                // The view table's own changes (applied by the resolver above).
                Call::ViewEntry { .. } | Call::ViewShape { .. } | Call::ViewForget { .. } => {}
                // Descriptor writes of the window (also seen as slot reads).
                Call::CreateCbv { .. }
                | Call::CreateSrv { .. }
                | Call::CreateUav { .. }
                | Call::CreateRtv { .. }
                | Call::CreateDsv { .. }
                | Call::CreateSampler { .. }
                | Call::CreateSamplerX { .. }
                | Call::CreatePlacedSrv { .. }
                | Call::CreatePlacedUav { .. }
                | Call::CopyDescriptorsSimple { .. }
                | Call::CopyDescriptors { .. } => {
                    for res in match &rec.call {
                        Call::CreateSrv { resource, .. } | Call::CreateRtv { resource, .. } | Call::CreateDsv { resource, .. } => vec![*resource],
                        Call::CreateUav { resource, counter, .. } => vec![*resource, *counter],
                        _ => vec![],
                    } {
                        if res != 0 {
                            self.resource(be, res, seq, "descriptor resource");
                        }
                    }
                }
                Call::SetName { utf16 } => {
                    let name = crate::decode::decode_utf16le(*utf16);
                    be.set_name(rec.this, name.as_deref());
                }
                other => self.issues.note("call not handled at device/queue level", || format!("{other:?}")),
            }
        }
        if !began {
            be.begin_present(&info);
        }
        be.end_present(&info);
        // Recordings closed in this present's range and not executed in the
        // window (the title records a frame ahead of its Execute).
        for v in closed.values() {
            if span.calls.contains(v.last().unwrap()) && !ran_first.contains(&v[0]) {
                self.stats.recorded_not_executed_lists += 1;
                self.stats.recorded_not_executed_calls += v.len() as u64;
            }
        }
    }

    fn run_list(&mut self, be: &mut dyn Backend, list: u64, calls: &[usize]) {
        self.stats.lists_replayed += 1;
        let scan = self.scan;
        for &idx in calls {
            let c = scan.log.calls[idx];
            let Ok(rec) = scan.log.decode(&c) else { continue };
            self.stats.list_calls_replayed += 1;
            let seq = c.seq;
            be.tick(seq);
            *self.stats.calls_by_entry.entry(format!("{:?}", rec.entry)).or_default() += 1;
            self.slot_reads(be, &c);
            use Stage::*;
            match rec.call {
                Call::ListReset { allocator, pipeline } => {
                    self.obj(be, list, seq, "list");
                    self.obj(be, allocator, seq, "list allocator");
                    if pipeline != 0 {
                        self.obj(be, pipeline, seq, "list initial pipeline");
                    }
                    be.begin_list(list, allocator, pipeline);
                }
                Call::ListClose => be.end_list(list),
                Call::ListResetX(_) | Call::DispatchX(_) | Call::CopyResourceX(_) | Call::CopyTextureRegionX(_) => {}
                Call::Draw { vertex_count, instance_count, start_vertex, start_instance } => {
                    be.draw(vertex_count, instance_count, start_vertex, start_instance)
                }
                Call::DrawIndexed { index_count, instance_count, start_index, base_vertex, start_instance } => {
                    be.draw_indexed(index_count, instance_count, start_index, base_vertex, start_instance)
                }
                Call::Dispatch { x, y, z } => be.dispatch(x, y, z),
                Call::DispatchMesh { x, y, z } => be.dispatch_mesh(x, y, z),
                Call::DispatchMeshX { groups, a, b, c } => be.dispatch_mesh_x(groups, a, b, c),
                Call::CopyBufferRegion { dst, dst_offset, src, src_offset, len } => {
                    self.resource(be, dst, seq, "copy dst");
                    self.resource(be, src, seq, "copy src");
                    be.copy_buffer_region(dst, dst_offset, src, src_offset, len)
                }
                Call::CopyTextureRegion { dst, x, y, z, src, src_box } => {
                    for (l, u) in [(dst, texture::usage::COPY_DST), (src, texture::usage::COPY_SRC)] {
                        if let Some(l) = l {
                            self.resource(be, l.resource, seq, "texture copy");
                            self.note_tex(TexKey::Object(l.resource), u, seq);
                        }
                    }
                    be.copy_texture_region(dst, x, y, z, src, src_box)
                }
                Call::CopyResource { dst, src } => {
                    self.resource(be, dst, seq, "copy dst");
                    self.resource(be, src, seq, "copy src");
                    self.note_tex(TexKey::Object(dst), texture::usage::COPY_DST, seq);
                    self.note_tex(TexKey::Object(src), texture::usage::COPY_SRC, seq);
                    be.copy_resource(dst, src)
                }
                Call::Resolve { dst, dst_sub, src, src_sub, format } => {
                    self.resource(be, dst, seq, "resolve dst");
                    self.resource(be, src, seq, "resolve src");
                    self.note_tex(TexKey::Object(dst), texture::usage::RESOLVE, seq);
                    self.note_tex(TexKey::Object(src), texture::usage::RESOLVE, seq);
                    be.resolve(dst, dst_sub, src, src_sub, format)
                }
                Call::Topology(t) => be.set_topology(t),
                Call::Viewports(v) => be.set_viewports(&v),
                Call::Scissors(r) => be.set_scissors(&r),
                Call::BlendFactor(f) => be.set_blend_factor(f),
                Call::StencilRef(r) => be.set_stencil_ref(r),
                Call::SetShadingRate(r, c0, c1) => be.set_shading_rate(r, c0, c1),
                Call::SetShadingRateImage(i) => be.set_shading_rate_image(i),
                Call::SetQuadSampleMask(m) => be.set_quad_sample_mask(m),
                Call::SetPipeline(p) => {
                    self.obj(be, p, seq, "set pipeline");
                    be.set_pipeline(p)
                }
                Call::Barrier(b) => {
                    for x in &b {
                        match *x {
                            ResBarrier::Transition { resource, .. } | ResBarrier::Uav { resource } => {
                                self.resource(be, resource, seq, "barrier");
                                self.note_tex(TexKey::Object(resource), texture::usage::BARRIER, seq);
                            }
                            ResBarrier::Aliasing { before, after } => {
                                for r in [before, after] {
                                    if r != 0 {
                                        self.resource(be, r, seq, "aliasing barrier");
                                    }
                                }
                            }
                            ResBarrier::Other(_) => {}
                        }
                    }
                    be.barrier(&b)
                }
                Call::BarrierGroupsFull { groups } => {
                    for g in &groups {
                        for b in &g.barriers {
                            match *b {
                                GroupBarrier::Texture { resource, .. } | GroupBarrier::Buffer { resource, .. } => {
                                    self.resource(be, resource, seq, "enhanced barrier");
                                    self.note_tex(TexKey::Object(resource), texture::usage::BARRIER, seq);
                                }
                                GroupBarrier::Global { .. } => {}
                            }
                        }
                    }
                    be.barrier_groups(&groups)
                }
                Call::BarrierGroups { .. } => {}
                Call::Heaps(h) => {
                    for &x in &h {
                        self.obj(be, x, seq, "bound heap");
                    }
                    be.set_heaps(&h)
                }
                Call::ComputeTable { slot, handle } => be.set_root_table(Compute, slot, handle),
                Call::GraphicsTable { slot, handle } => be.set_root_table(Graphics, slot, handle),
                Call::ComputeConstant { slot, value, offset } => be.set_root_constants(Compute, slot, offset, &[value]),
                Call::GraphicsConstant { slot, value, offset } => be.set_root_constants(Graphics, slot, offset, &[value]),
                Call::ComputeConstants { slot, count, values, offset } => {
                    let w = u32s_n(values, count);
                    be.set_root_constants(Compute, slot, offset, &w)
                }
                Call::GraphicsConstants { slot, count, values, offset } => {
                    let w = u32s_n(values, count);
                    be.set_root_constants(Graphics, slot, offset, &w)
                }
                Call::ComputeView { slot, address } => be.set_root_view(Compute, slot, address),
                Call::GraphicsView { slot, address } => be.set_root_view(Graphics, slot, address),
                Call::IndexBuffer(v) => be.set_index_buffer(v),
                Call::VertexBuffers { start, views, .. } => be.set_vertex_buffers(start, &views),
                Call::Targets { count, handles, single, depth } => {
                    let hs: Vec<u64> = if single && !handles.is_empty() {
                        (0..u64::from(count)).map(|i| handles[0] + i * 128).collect()
                    } else {
                        handles.iter().copied().take(count as usize).collect()
                    };
                    let rts: Vec<TargetRef> = hs.iter().map(|&h| self.target(be, h, false, seq)).collect();
                    let d = depth.map(|h| self.target(be, h, true, seq));
                    be.set_targets(&rts, d)
                }
                Call::ClearRtv { handle, color, rects } => {
                    let t = self.target(be, handle, false, seq);
                    be.clear_rtv(t, color, &rects)
                }
                Call::ClearUav { float, handle, words, resource, values, rects } => {
                    if resource != 0 {
                        self.resource(be, resource, seq, "clear uav resource");
                    }
                    let words = words.unwrap_or([0; 3]);
                    let resolved = if handle == 0 { Resolved::NotAView(0) } else { self.resolver.resolve(handle, words) };
                    if let Resolved::View(v) = &resolved {
                        for r in v.resource_pair().into_iter().filter(|&r| r != 0) {
                            self.resource(be, r, seq, "clear uav view resource");
                        }
                        self.note_view_textures(v, seq);
                    }
                    be.clear_uav(&UavRef { handle, words, resource, resolved }, values, float, &rects)
                }
                Call::ClearDsv { handle, flags, depth, stencil, rects } => {
                    let t = self.target(be, handle, true, seq);
                    be.clear_dsv(t, flags, depth, stencil, &rects)
                }
                Call::ExecuteIndirect { signature, max, args, offset, count, count_offset } => {
                    self.obj(be, signature, seq, "indirect signature");
                    self.resource(be, args, seq, "indirect args");
                    if count != 0 {
                        self.resource(be, count, seq, "indirect count");
                    }
                    be.execute_indirect(signature, max, args, offset, count, count_offset)
                }
                Call::CopyMemory { dst, src, len, flags } => be.copy_memory(dst, src, len, flags),
                Call::DepthBounds { min, max } => be.set_depth_bounds(min, max),
                Call::Write32 { address, value, .. } => be.write_value(address, u64::from(value), 32),
                Call::Write64 { address, value, .. } => be.write_value(address, value, 64),
                Call::WaitValue { address, op, value } => be.wait_value(address, op, value, 32),
                Call::WaitValue64 { address, op, value } => be.wait_value(address, op, value, 64),
                Call::QueryMark { heap, a, b } => {
                    self.obj(be, heap, seq, "query heap");
                    be.query_mark(heap, a, b)
                }
                Call::ResolveQueries { heap, kind, first, count, buffer, offset } => {
                    self.obj(be, heap, seq, "query heap");
                    self.resource(be, buffer, seq, "query buffer");
                    be.resolve_queries(heap, kind, first, count, buffer, offset)
                }
                Call::Sync { a, b, c, d } => be.sync(a, b, c, d),
                Call::AllocateUpload { size, alignment, address } => be.allocate_upload(size, alignment, address),
                other => self.issues.note("call not handled inside a list", || format!("{other:?}")),
            }
        }
    }
}

fn u32s_n(b: &[u8], n: u32) -> Vec<u32> {
    b.as_chunks::<4>().0.iter().take(n as usize).map(|c| u32::from_le_bytes(*c)).collect()
}

fn view_class(v: &View) -> &'static str {
    match v {
        View::Constant { .. } => "constant buffer view",
        View::Shader { .. } => "shader resource view",
        View::Unordered { .. } => "unordered view",
        View::Sampler(_) => "sampler",
        View::ConsoleSampler(_) => "console sampler",
        View::Placed { unordered: false, .. } => "placed shader view",
        View::Placed { unordered: true, .. } => "placed unordered view",
    }
}
