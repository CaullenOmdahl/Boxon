//! The draw state of a title list, for vkback: what the title set that decides which descriptor
//! slots a draw, dispatch or indirect execution reads (pipeline, descriptor heaps, root
//! arguments, topology). At each such call the slots its shaders read through their tables go to
//! vkback with the call (`record::slot`), as the title's words at that point; vkback runs the
//! work itself. (The D3D12 path that bound all of this on a host list went on 2026-11-29.)

use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "vklive")]
use boxon_vkshader::{ResourceType, RootType, UsedResource};

use crate::object::This;
use crate::pipeline::host::HostPipeline;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view (its address goes to vkback with the call; no slot read follows from it).
    View,
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The console's own topology for rectangle lists.
const RECTANGLES: u32 = 17;

/// A table of more slots than this is not read: a sanity bound on the slot count a shader's
/// constant offset or root-indexed views make (2^18, the dynamic slots the D3D12 path had for
/// such tables; no table of the title comes near it).
const TABLE_MOST: u32 = 1 << 18;

/// Draws (and mesh dispatches, indirect draws) that read their slots, so far.
static DRAWN: AtomicU64 = AtomicU64::new(0);
/// Dispatches (and indirect dispatches) that read their slots, so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);
/// Draws and dispatches that read no slots (no pipeline yet, another kind of pipeline, the
/// structure builder resting) since [`take_dropped`].
static DROPPED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}



/// A hash for addresses of ours: the bits that tell them apart, spread (the table it serves is
/// asked at every draw).
#[derive(Default)]
struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(usize::from(b));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
}

/// A table a list read, for the dedupe of repeated table reads ([`State::reads`]).
struct FreshTable {
    /// No entry acts on a depth twin: a repeat may be left out.
    twin_free: bool,
    /// The list's epoch ([`State::changed`]) when it was read.
    epoch: u64,
}

/// What one title list has set.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    /// The title's primitive topology.
    topology: u32,
    /// Tables read in this recording: (table, slot count, contents).
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<AddressHash>>,
    /// Another number each time something changes in the recording that a repeated table read
    /// depends on (a barrier, a copy, a pipeline sync: [`State::changed`]); the dedupe in
    /// [`State::reads`] leaves out a table only when it was read at the same epoch.
    epoch: u64,
    /// The last 2x2 quad sample mask the title set, inverted so the derived default (0) is the
    /// list's reset value, all ones ([`State::set_quad_sample_mask`]).
    quad_sample_mask_inv: u64,
}

impl State {
    /// Takes the title's 2x2 quad sample mask (list slot `0x470`) and says whether it differs from the
    /// list's current one: only a change is recorded, so unchanged draws add no tape bytes (#215). A
    /// list starts at, and `Reset` returns to, all ones.
    pub(crate) fn set_quad_sample_mask(&mut self, mask: u64) -> bool {
        let changed = self.quad_sample_mask_inv != !mask;
        self.quad_sample_mask_inv = !mask;
        changed
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// The title's topology (rectangles decide which draws read their slots).
    pub(crate) fn set_topology(&mut self, topology: u32) {
        self.topology = topology;
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        let _ = address;
        set(self.roots(compute), slot, Root::View);
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    /// Bound view and sampler heaps resolved once per draw/dispatch.
    fn bound_heaps(&self) -> [Option<&'static crate::descriptor::Heap>; 2] {
        [
            (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This)),
            (self.heaps[1] != 0).then(|| crate::descriptor::heap(self.heaps[1] as This)),
        ]
    }

    /// Something a repeated table read depends on changed (a barrier, a copy, a sync).
    pub(crate) fn changed(&mut self) {
        self.epoch += 1;
    }

    /// The slot reads of the tables the shaders of `p` read go to vkback (`record::slot`), as
    /// the title's words now; repeated tables are left out and counted (`record::add_deduped_reads`).
    #[cfg(feature = "vklive")]
    fn bind(&mut self, p: &HostPipeline, compute: bool) {
        thread_local! {
            static BIND_SCRATCH: std::cell::RefCell<Vec<u64>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        BIND_SCRATCH.with(|cell| {
            let mut out = cell.borrow_mut();
            out.clear();
            let skipped = self.reads_into(p, compute, &mut out);
            crate::record::add_deduped_reads(skipped);
            let heaps = self.bound_heaps();
            // SAFETY: every handle in `out` lies within a bound shader-visible heap (`reads_into`).
            unsafe {
                crate::record::slot_handles_batch_filtered(&out, |h| {
                    heaps.iter().flatten().any(|heap| heap.was_sent(h))
                });
            }
        });
    }

    /// Without vkback live (`vklive`) nothing receives the slot reads.
    #[cfg(not(feature = "vklive"))]
    fn bind(&mut self, p: &HostPipeline, compute: bool) {
        let _ = (p, compute);
    }

    /// Standalone: the slot handles a draw's shaders read through tables, as `tables` reads them:
    /// each used entry of a title table; the whole range of a constant-buffer table (made afresh
    /// on the host), with the entries picked by index; the entries host words take the address
    /// of (`USER_VIEW_ADDRESS`).
    /// `seen`: the list's epoch; a constant-buffer table this list read before with the same
    /// contents since its last change is left out (as `tables` makes it once, `fresh_tables`).
    #[cfg(feature = "vklive")]
    fn reads_into(&mut self, p: &HostPipeline, compute: bool, out: &mut Vec<u64>) -> u64 {
        let seen = Some(self.epoch);
        let heaps = self.bound_heaps();
        let in_heaps = |h: u64| heaps.iter().flatten().any(|heap| heap.index(h).is_some());
        let roots = if compute { &self.compute } else { &self.graphics };
        let user_value = |slot: u8, root: RootType, dword: u32| -> u32 {
            match (roots.get(usize::from(slot)), root) {
                (Some(Root::Table(handle)), RootType::Table) => {
                    match heaps.iter().flatten().find(|heap| heap.index(*handle).is_some()) {
                        Some(heap) => (*handle - heap.start) as u32,
                        None => {
                            once!(
                                handle = format_args!("{handle:#x}"),
                                "descriptor table outside the bound heaps"
                            );
                            0
                        }
                    }
                }
                (Some(Root::Constants(c)), RootType::Constants) => {
                    c.get(dword as usize).copied().unwrap_or(0)
                }
                (_, RootType::Other(_)) => 0,
                _ => {
                    once!(
                        slot,
                        ?root,
                        "a shader reads a root argument the title did not set"
                    );
                    0
                }
            }
        };
        let table_of = |slot: u8| match roots.get(usize::from(slot)) {
            Some(&Root::Table(table)) => Some(table),
            _ => None,
        };
        let mut skipped = 0u64;
        for stage in &p.stages {
            let t = stage.translated();
            let tables = |u: &&UsedResource| u.root == RootType::Table;
            let mut fresh: Few<u8, 16> = Few::default();
            for u in t.used.iter().filter(tables).filter(|u| u.kind == ResourceType::Cbv) {
                if !fresh.contains(&u.slot) {
                    fresh.push(u.slot);
                }
            }
            // INVARIANT (#143, #181): Emit per-draw SLOTS reads for `half_views` dwords that sit
            // past `UsedResource` range starts so companion-slot texel reads stay in sync.
            for u in t.used.iter().filter(tables).filter(|u| !fresh.contains(&u.slot)) {
                if let Some(table) = table_of(u.slot) {
                    out.push(table + u64::from(u.table_offset_dwords) * 4);
                }
            }
            for hv in t.host.half_views.iter().filter(|hv| !fresh.contains(&hv.slot)) {
                if let Some(table) = table_of(hv.slot) {
                    out.push(table + u64::from(hv.dword) * 4);
                }
            }
            for &slot in fresh.iter() {
                let Some(table) = table_of(slot) else { continue };
                let max_selected = t
                    .host
                    .root_indexed_views
                    .iter()
                    .filter(|index| index.table_slot == slot)
                    .map(|index| {
                        let constant = user_value(index.constant_slot, RootType::Constants, index.constant_dword);
                        index.byte_offset.wrapping_add(constant << index.shift) / 32
                    })
                    .max();
                let n = t
                    .used
                    .iter()
                    .filter(|u| tables(u) && u.slot == slot)
                    .map(|u| u.table_offset_dwords / 8)
                    .chain(t.host.half_views.iter().filter(|hv| hv.slot == slot).map(|hv| hv.dword / 8))
                    .chain(max_selected)
                    .max()
                    .unwrap_or(0)
                    + 1;
                if n > TABLE_MOST {
                    continue;
                }
                if let Some(epoch) = seen {
                    let mut h = RecordHash::default();
                    for k in 0..n {
                        // SAFETY: a descriptor slot in title memory.
                        h.add(unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() });
                    }
                    let key = (table, n, h.0);
                    // (`twin_free`: no entry acts on a depth twin, so a repeat may be left out, as
                    // the slot-read dedupe does, `record::slot`.)
                    if self.fresh_tables.get(&key).is_some_and(|f| f.epoch == epoch && f.twin_free) {
                        skipped += (0..n)
                            .filter(|&k| in_heaps(table + u64::from(k) * 32))
                            .count() as u64;
                        continue;
                    }
                    let twin_free = (0..n).all(|k| {
                        // SAFETY: as above.
                        let w = unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() };
                        w[0] != crate::descriptor::view_tag() || crate::descriptor::slot_dedupable(w)
                    });
                    self.fresh_tables.insert(key, FreshTable { twin_free, epoch });
                }
                out.extend((0..n).map(|k| table + u64::from(k) * 32));
            }
            for u in &t.host.user_data {
                if let RootType::Other(kind) = u.root
                    && (kind == boxon_vkshader::emit::USER_VIEW_ADDRESS || kind == boxon_vkshader::emit::USER_VIEW_ADDRESS + 1)
                    && let Some(table) = table_of(u.slot)
                {
                    out.push(table + u64::from(u.dword) * 4);
                }
            }
        }
        // Only slots of the title's heaps.
        out.retain(|&h| in_heaps(h));
        skipped
    }

    /// A draw (`mesh` false) or mesh dispatch: its slot reads, if the bound pipeline is one of
    /// that kind. False if it reads none.
    fn prepare_for(&mut self, mesh: bool) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        self.bind(p, false);
        true
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    pub(crate) fn draw(&mut self) {
        if self.prepare_for(false) {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        } else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn draw_indexed(&mut self) {
        // Indexed rectangles are drawn by the rectangle geometry stage alone: without it, the
        // draw reads no slots.
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles without the rectangle stage: no slot reads");
        }
        if !lost && self.prepare_for(false) {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        } else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn dispatch(&mut self) {
        // The ray-tracing structure builder's dispatches read no slots here (`pipeline::of_builder`).
        if crate::pipeline::is_builder(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            if self.pipeline == 0 {
                once!("a dispatch without a pipeline: no slot reads");
            } else if crate::pipeline::host_pipeline_failed(self.pipeline as This) {
                once!(pipeline = format_args!("{:#x}", self.pipeline), "a dispatch whose pipeline failed to translate: no slot reads");
            }
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        self.bind(p, true);
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn dispatch_mesh(&mut self) {
        if self.prepare_for(true) {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        } else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// An indirect execution of `kind` (`list::execute_indirect`): its slot reads, if the bound
    /// pipeline is one of that kind. False if it reads none.
    pub(crate) fn execute_indirect(&mut self, kind: u32) -> bool {
        if crate::pipeline::is_builder(self.pipeline as This) {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256 indirect draws a frame, makes
        // their corners from the vertex number) are completed by the pipeline's geometry stage.
        // In a pipeline without that stage, a rectangle with no per-vertex inputs still reads its
        // slots; one with vertex buffers does not.
        let made_rects = !p.rects && kind == DRAW && self.topology == RECTANGLES && !p.inputs.iter().any(|e| !e.per_instance);
        let matches_kind = match kind {
            DRAW | INDEXED => (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh,
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            return false;
        }
        self.bind(p, kind == DISPATCH);
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}


/// A few things, up to `N` of them without memory of the heap: the root slots of the
/// constant-buffer tables a stage reads.
struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

#[cfg(test)]
#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }
}
