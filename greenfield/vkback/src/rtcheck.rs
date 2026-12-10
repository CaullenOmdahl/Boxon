//! `VKB_RTCHECK=<file>`: the ray-tracing structures as the title's builder leaves them, looked at
//! once a frame, and every stage of the builder with the addresses it was given.
//!
//! The title builds its structures with compute programs that take addresses from root views and
//! root constants and follow more addresses out of the data (learnings gi-chain.md has the stages
//! and layouts). A stage that reads a wrong header stores anywhere, and the damage shows frames
//! later in another stage. This check writes down, per frame:
//! - `D`: each dispatch of a builder pipeline: program, groups, root views, root constants;
//! - `C`: each buffer copy that ends within 1 MiB before, or reaches over, an address a builder
//!   stage was given;
//! - `H`: each change of what the 64 bytes at such an address are ([`Class`], [`classify`]); a
//!   header that stops being one is read twice (rule 10, `h`); `N`: a structure the tree writer
//!   [`TREE`] was given that showed no header in the eight frames after;
//! - `T`: for each top-level build of the frame (program [`ENCODE`]), its instance descriptions:
//!   how many name a structure whose header is none, by memory region (the streamed structures lie
//!   in other regions than the ones built at run time), with the twelve named most; every 64th
//!   frame `t` lines list them all;
//! - `A`/`S`: a size the builder is asked for (program [`SIZE`]; boxon-gpu-vk memory.rs `asks_size`
//!   knows it by shape) with what its target held then, and the frame at
//!   which title memory has another value.
//!
//! Threads (rule 31): the renderer only fills a bounded queue (`try_send`; a full queue drops the
//! record and counts it, the count is in the file). The thread `vkb-rtcheck` reads title memory
//! through a pipe of its own ([`crate::selfread::Peeker`]) and writes the file.
//!
//! With `VKB_RTCHECK_OPS=<frames>[:<times>]` the check asks for per-op frames
//! ([`crate::watch::request_frames`]) when a header has stopped being one for two frames running,
//! at most `times` times (default 1). In per-op frames the renderer itself compares the known
//! headers around every builder stage and copy and names the op after which one changed
//! (`[rtcheck]` lines in the log; [`op_check`]).
//!
//! Why home-made (rule 19): the structures are plain title memory reached by address; no capture
//! tool decodes them, and the first bad write is hundreds of frames before the picture shows it.
//! Owner: greenfield/instance-node (struct-writer, parity plan 3.2). Removal: when the plan's
//! structure checker replaces it, or interior lighting passes and no structure is bad.
use crate::fx::{FxNew, HashMap};
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex, OnceLock};

/// The top-level build's instance encode: constants slot 3 = structure, instance descriptions, a
/// third address (two words each), then the instance count (gi-chain.md).
const ENCODE: &[u8; 8] = b"190fbf0e";
/// The tree writer of a full bottom-level build: root view 0 = the structure; it stores the header's
/// node count and root pointer last.
const TREE: &[u8; 8] = b"5552dac6";
/// The size program (one thread): constants slot 3 = structure address, mode (1: the size
/// `(nodes + 1) * 64`, 8 bytes, to root view 0); it reads the node count at the structure's +4 by address.
const SIZE: &[u8; 8] = b"162216b9";
/// A bottom-level header's words (64 bytes).
pub(crate) type Words = [u32; 16];

/// What the 64 bytes at an address a builder stage was given are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    /// Not mapped.
    Unreadable,
    Zero,
    /// A bottom-level header ([`classify`]) with fewer than 2^20 nodes.
    Header,
    /// The same relation with a node count of 2^20 or more (gi-chain.md: "extra bits above the count").
    Wide,
    Other,
}

impl Class {
    fn letter(self) -> char {
        match self {
            Class::Unreadable => 'U',
            Class::Zero => 'Z',
            Class::Header => 'H',
            Class::Wide => 'W',
            Class::Other => 'O',
        }
    }

    fn structure(self) -> bool {
        matches!(self, Class::Header | Class::Wide)
    }
}

/// Header layout (gi-chain.md, from [`ENCODE`], compact stage, [`SIZE`] and [`TREE`]'s last stores): +4 the
/// node count `n` (the structure is `(n + 1) * 64` bytes: [`SIZE`] stores that),
/// +48 the root pointer `index << 3 | kind`, its node at `index * 64`. [`TREE`] ends
/// with one of two forms: `(n - 1) << 3 | 5`, or `n << 3 | 4` (the root in the last 64 bytes; run r1:
/// the builds with flag 8, and the streamed structures with `0x8x020006` at +0 have kind 4 at `n - 1`).
/// Anything else at +48 is no root the top-level encode can use.
/// A third form is the streamed structures' unpacked one ([`UNPACKED`] at +0): kind 4 at `n - 2`.
/// Not derived from a program (what would: the walker's use of +48 on such a structure); taken as a
/// form because it is exact: wave-scan run u1 lists 2,001 instances on such structures, all in the
/// streamed regions (0x7, 0x8, 0xc), every one with kind 4 at exactly `n - 2` (struct-writer.md).
pub(crate) fn classify(w: &Words) -> Class {
    /// +0 of a streamed structure after unpacking (packed: 0x81020006). The init stage
    /// writes +0 from the title's record, so runtime builds carry format words too (0x80000006,
    /// 0x80040006, top levels 6; wave-scan.md).
    const UNPACKED: u32 = 0x8002_0006;
    if w.iter().all(|&x| x == 0) {
        return Class::Zero;
    }
    let (nodes, root) = (w[1], w[12]);
    let (index, kind) = (root >> 3, root & 7);
    let unpacked = w[0] == UNPACKED && kind == 4 && nodes >= 2 && index == nodes - 2;
    if nodes == 0 || !(kind == 4 || kind == 5) || !(index == nodes || index == nodes - 1 || unpacked) {
        return Class::Other;
    }
    if nodes < 1 << 20 { Class::Header } else { Class::Wide }
}

enum Msg {
    Dispatch { frame: u64, hash: [u8; 8], groups: [u32; 3], threads: u32, views: Vec<(u32, u64)>, consts: Vec<(u32, Vec<u32>)> },
    Copy { frame: u64, dst: u64, src: u64, len: u64 },
    Present { frame: u64 },
}

struct Shared {
    tx: SyncSender<Msg>,
    dropped: AtomicU64,
    frame: AtomicU64,
    /// Addresses whose bytes were a header at the last look (for the per-op comparison).
    heads: Mutex<Arc<Vec<u64>>>,
}

static SHARED: OnceLock<Option<Shared>> = OnceLock::new();

fn shared() -> Option<&'static Shared> {
    SHARED
        .get_or_init(|| {
            let path = crate::envc!("VKB_RTCHECK").ok()?;
            let (tx, rx) = sync_channel(1 << 16);
            let spawned = std::thread::Builder::new().name("vkb-rtcheck".into()).spawn(move || run(rx, path));
            if let Err(e) = spawned {
                eprintln!("[rtcheck] the checker thread did not start: {e}");
                return None;
            }
            Some(Shared { tx, dropped: AtomicU64::new(0), frame: AtomicU64::new(0), heads: Mutex::new(Arc::new(vec![])) })
        })
        .as_ref()
}

pub(crate) fn on() -> bool {
    shared().is_some()
}

fn send(m: Msg) {
    let Some(s) = shared() else { return };
    if s.tx.try_send(m).is_err() {
        s.dropped.fetch_add(1, Relaxed);
    }
}

/// A present: the checker looks at the structures (only at the newest present when it is behind).
pub(crate) fn present(frame: u64) {
    let Some(s) = shared() else { return };
    s.frame.store(frame, Relaxed);
    LATEST.store(frame, Relaxed);
    send(Msg::Present { frame });
}

/// A buffer copy of title memory.
pub(crate) fn copy(dst: u64, src: u64, len: u64) {
    let Some(s) = shared() else { return };
    send(Msg::Copy { frame: s.frame.load(Relaxed), dst, src, len });
}

impl crate::VulkanBackend {
    /// Before a dispatch of builder pipeline `id` is recorded: its record for the checker; in a
    /// per-op frame also the header comparison for the ops before it.
    pub(crate) fn rt_dispatch(&mut self, id: u64, direct: Option<(u32, u32, u32)>) {
        let Some(s) = shared() else { return };
        let hash = self.rt_hash(id);
        let stage = frame::backend::Stage::Compute;
        let mut views: Vec<(u32, u64)> = self.rec.iter_root_views().into_iter().filter(|(k, _)| k.0 == stage).map(|(k, a)| (k.1, a)).collect();
        views.sort_unstable();
        let mut consts: Vec<(u32, Vec<u32>)> = self.rec.iter_root_consts().into_iter().filter(|(k, _)| k.0 == stage).map(|(k, w)| (k.1, w)).collect();
        consts.sort_unstable();
        let (x, y, z) = direct.unwrap_or((0, 0, 0));
        send(Msg::Dispatch { frame: s.frame.load(Relaxed), hash, groups: [x, y, z], threads: self.rec.counted_threads.map_or(0, |t| t[0]), views, consts });
        if !self.sync.batch {
            self.rt_op_check("(before a builder stage)", true);
        }
    }

    /// Per-op frames: the known headers after the op `label` (all earlier ops are done).
    pub(crate) fn rt_after_op(&mut self, label: &str) {
        if !on() {
            return;
        }
        let stage = label.starts_with("memory copy") || (label.starts_with("dispatch") && self.pipes.builders.contains(&self.rec.cur_pipeline));
        self.rt_op_check(label, stage);
        // VKB_WATCH_ROOT_AT: a watched structure's stage, its views after it ran (dump.rs `watch_roots`).
        if let (true, Ok(dir)) = (stage && label.starts_with("dispatch"), crate::envc!("VKB_WATCH_SAVE")) {
            self.watch_roots(dir, true);
        }
        // The tree writer's own result: its structure's header right after it ran.
        if stage && self.rt_hash(self.rec.cur_pipeline) == *TREE {
            let a = self.rec.root_view(frame::backend::Stage::Compute, 0).unwrap_or(0);
            let Some(tm) = self.tm.as_ref() else { return };
            if a.is_multiple_of(64) && tm.locate(a).is_some() && tm.locate(a + 60).is_some() {
                // SAFETY: both ends of the 64 bytes are mapped title memory.
                let w: Words = std::array::from_fn(|i| unsafe { std::ptr::read_volatile((a as *const u32).add(i)) });
                eprintln!("[rtcheck] frame {} tree written: {a:#x} {} {} after {label}", shared().map_or(0, |s| s.frame.load(Relaxed)), classify(&w).letter(), hex(&w));
            }
        }
    }

    /// The first eight digits of a pipeline's first shader hash.
    fn rt_hash(&self, id: u64) -> [u8; 8] {
        let mut hash = [b'?'; 8];
        if let Some(h) = self.pipes.pipelines.get(&id).and_then(|p| p.shaders.first()).and_then(|(_, i)| self.cfg.shaders.get(*i as usize)) {
            for (o, b) in hash.iter_mut().zip(h.1.bytes()) {
                *o = b;
            }
        }
        hash
    }

    fn rt_op_check(&mut self, label: &str, now: bool) {
        let Some(s) = shared() else { return };
        let heads = umem::lockwait::lock(&s.heads).unwrap_or_else(|e| e.into_inner()).clone();
        let mut st = umem::lockwait::lock(&OPS).unwrap_or_else(|e| e.into_inner());
        let st = st.get_or_insert_with(|| OpState { last: HashMap::new(), since: vec![], more: 0 });
        if st.since.len() < 12 {
            st.since.push(label.to_string());
        } else {
            st.more += 1;
        }
        // Between builder stages a look every 64 ops: a change by another kind of op is then
        // narrowed to those.
        if !now && st.since.len() as u32 + st.more < 64 {
            return;
        }
        let Some(tm) = self.tm.as_ref() else { return };
        for &a in heads.iter() {
            // Read in place: the pages are the title's own mapping (umem).
            if tm.locate(a).is_none() || tm.locate(a + 60).is_none() {
                continue;
            }
            // SAFETY: both ends of the 64 bytes are mapped title memory (above); a structure address is a multiple of 64.
            let w: Words = std::array::from_fn(|i| unsafe { std::ptr::read_volatile((a as *const u32).add(i)) });
            let was = st.last.insert(a, w);
            let Some(was) = was else { continue };
            let (c0, c1) = (classify(&was), classify(&w));
            if c0.structure() && c1 != c0 {
                eprintln!(
                    "[rtcheck] frame {} header {a:#x} {} -> {} after {} op(s): {:?}{}; was {} now {}; last op's pipeline {} views {:x?} constants {:x?}",
                    s.frame.load(Relaxed),
                    c0.letter(),
                    c1.letter(),
                    st.since.len() as u32 + st.more,
                    st.since,
                    if st.more > 0 { format!(" and {} more", st.more) } else { String::new() },
                    hex(&was),
                    hex(&w),
                    self.pipeline_desc(self.rec.cur_pipeline),
                    self.rec.iter_root_views(),
                    self.rec.iter_root_consts(),
                );
            }
        }
        st.since.clear();
        st.more = 0;
    }
}

struct OpState {
    last: HashMap<u64, Words>,
    /// The ops since the last comparison (the first 12 by name).
    since: Vec<String>,
    more: u32,
}

static OPS: Mutex<Option<OpState>> = Mutex::new(None);

fn hex(w: &[u32]) -> String {
    w.iter().map(|x| format!("{x:x}")).collect::<Vec<_>>().join(",")
}

/// An address read from two words of constants: a title address at or above 4 GiB.
fn address(lo: u32, hi: u32) -> Option<u64> {
    ((1..0x20).contains(&hi) && lo != 0).then(|| u64::from(lo) | u64::from(hi) << 32)
}

#[derive(Clone, Copy)]
struct Known {
    class: Class,
    /// Node count and root pointer when last written down.
    key: (u32, u32),
    /// Whether it ever was a header: only those are structures.
    ever: bool,
    /// Looks left for an address that never was one.
    looks: u8,
    /// The frame at which a header was first seen to be none (0: it is one, or never was).
    bad_since: u64,
    asked: bool,
    /// The frame the tree writer was last given it (0: never).
    tree: u64,
}

struct Tlas {
    descs: u64,
    count: u32,
    flags: u32,
    frame: u64,
}

struct Ask {
    frame: u64,
    at: u64,
    structure: u64,
    was: u64,
}

struct Checker {
    out: std::io::BufWriter<std::fs::File>,
    peek: crate::selfread::Peeker,
    known: BTreeMap<u64, Known>,
    tlas: BTreeMap<u64, Tlas>,
    asks: Vec<Ask>,
    dropped: u64,
    /// Per-op bursts left to ask for, and their length in frames.
    bursts: u32,
    burst_frames: u32,
    skipped: u64,
}

static LATEST: AtomicU64 = AtomicU64::new(0);

fn run(rx: Receiver<Msg>, path: &'static str) {
    let Ok(file) = std::fs::File::create(path) else {
        eprintln!("[rtcheck] {path}: not created");
        return;
    };
    let Some(peek) = crate::selfread::Peeker::new() else { return };
    // VKB_RTCHECK_OPS=<frames>[:<times>]: owner, reason and removal as VKB_RTCHECK (module head).
    let (burst_frames, bursts) = crate::envc!("VKB_RTCHECK_OPS").ok().map_or((0, 0), |v| {
        let (f, t) = v.split_once(':').unwrap_or((v, "1"));
        (f.parse().unwrap_or(0), t.parse().unwrap_or(1))
    });
    let mut c = Checker { out: std::io::BufWriter::with_capacity(1 << 20, file), peek, known: BTreeMap::new(), tlas: BTreeMap::new(), asks: vec![], dropped: 0, bursts, burst_frames, skipped: 0 };
    for m in rx {
        match m {
            Msg::Dispatch { frame, hash, groups, threads, views, consts } => c.dispatch(frame, &hash, groups, threads, &views, &consts),
            Msg::Copy { frame, dst, src, len } => c.copy(frame, dst, src, len),
            Msg::Present { frame } => {
                // Behind the renderer: only the newest present is looked at.
                if frame < LATEST.load(Relaxed) {
                    c.skipped += 1;
                    continue;
                }
                c.look(frame);
            }
        }
    }
}

impl Checker {
    fn words(&self, a: u64) -> Option<Words> {
        let mut b = [0u8; 64];
        self.peek.peek(a, &mut b).then(|| std::array::from_fn(|i| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap())))
    }

    fn u64_at(&self, a: u64) -> Option<u64> {
        let mut b = [0u8; 8];
        self.peek.peek(a, &mut b).then(|| u64::from_le_bytes(b))
    }

    fn candidate(&mut self, a: u64) {
        if a >= 1 << 32 && a.is_multiple_of(64) {
            self.known.entry(a).or_insert(Known { class: Class::Unreadable, key: (0, 0), ever: false, looks: 8, bad_since: 0, asked: false, tree: 0 });
        }
    }

    fn dispatch(&mut self, frame: u64, hash: &[u8; 8], groups: [u32; 3], threads: u32, views: &[(u32, u64)], consts: &[(u32, Vec<u32>)]) {
        let name = std::str::from_utf8(hash).unwrap_or("?");
        let mut line = format!("D {frame} {name} g={},{},{} t={threads}", groups[0], groups[1], groups[2]);
        for &(slot, a) in views {
            line += &format!(" v{slot}={a:x}");
            self.candidate(a);
        }
        for (slot, w) in consts {
            line += &format!(" c{slot}={}", hex(w));
            for p in w.windows(2) {
                if let Some(a) = address(p[0], p[1]) {
                    self.candidate(a);
                }
            }
        }
        let _ = writeln!(self.out, "{line}");
        if hash == ENCODE
            && let Some(w) = consts.iter().find(|(slot, w)| *slot == 3 && w.len() >= 9).map(|(_, w)| w)
                && let (Some(structure), Some(descs)) = (address(w[0], w[1]), address(w[2], w[3])) {
                    self.tlas.insert(structure, Tlas { descs, count: w[6], flags: w[8], frame });
                }
        if hash == TREE
            && let Some(&(_, a)) = views.iter().find(|v| v.0 == 0) {
                self.candidate(a);
                if let Some(k) = self.known.get_mut(&a) {
                    k.tree = frame;
                }
            }
        if hash == SIZE {
            let w = consts.iter().find(|(slot, w)| *slot == 3 && w.len() >= 3).map(|(_, w)| w);
            let at = views.iter().find(|v| v.0 == 0).map(|v| v.1);
            if let (Some(w), Some(at)) = (w, at) {
                let structure = u64::from(w[0]) | u64::from(w[1]) << 32;
                let was = self.u64_at(at);
                let header = self.words(structure);
                let _ = writeln!(
                    self.out,
                    "A {frame} mode={} structure={structure:x} at={at:x} holds={} header_now={}",
                    w[2],
                    was.map_or("unreadable".into(), |v| format!("{v:x}")),
                    header.map_or("unreadable".into(), |h| format!("{:x},{:x},{:x}", h[1], h[3], h[12]))
                );
                if let (Some(was), 1) = (was, w[2]) {
                    self.asks.push(Ask { frame, at, structure, was });
                }
            }
        }
    }

    fn copy(&mut self, frame: u64, dst: u64, src: u64, len: u64) {
        if self.known.range(dst.saturating_sub(1 << 20)..dst.saturating_add(len)).next().is_some() || self.known.range(src.saturating_sub(1 << 20)..src.saturating_add(len)).next().is_some() {
            let _ = writeln!(self.out, "C {frame} dst={dst:x} src={src:x} len={len:x}");
        }
    }

    fn look(&mut self, frame: u64) {
        let dropped = shared().map_or(0, |s| s.dropped.load(Relaxed));
        if dropped != self.dropped || self.skipped > 0 {
            let _ = writeln!(self.out, "X {frame} records dropped so far {dropped}, presents not looked at since the last line {}", self.skipped);
            self.dropped = dropped;
            self.skipped = 0;
        }
        self.sizes(frame);
        self.instances(frame);
        self.headers(frame);
        if frame.is_multiple_of(16) {
            let _ = self.out.flush();
        }
    }

    fn sizes(&mut self, frame: u64) {
        let asks = std::mem::take(&mut self.asks);
        for a in asks {
            let now = self.u64_at(a.at);
            if now != Some(a.was) {
                let nodes = self.words(a.structure).map_or("unreadable".into(), |h| format!("{:x}", h[1]));
                let _ = writeln!(self.out, "S {frame} at={:x} structure={:x} asked={} {:x} -> {} (header nodes now {nodes})", a.at, a.structure, a.frame, a.was, now.map_or("unreadable".into(), |v| format!("{v:x}")));
            } else if frame > a.frame + 60 {
                let _ = writeln!(self.out, "S {frame} at={:x} structure={:x} asked={} still {:x}", a.at, a.structure, a.frame, a.was);
            } else {
                self.asks.push(a);
            }
        }
    }

    /// The instance descriptions of the top-level builds of the last two frames (64 bytes each:
    /// +48 id and mask byte, +56 the bottom-level structure's address).
    fn instances(&mut self, frame: u64) {
        self.tlas.retain(|_, t| t.frame + 600 > frame);
        let list: Vec<(u64, u64, u32, u32)> = self.tlas.iter().filter(|(_, t)| t.frame + 2 > frame).map(|(&s, t)| (s, t.descs, t.count, t.flags)).collect();
        for (structure, descs, count, flags) in list {
            let n = count.min(1 << 16) as usize;
            let mut bytes = vec![0u8; n * 64];
            let mut unread = 0;
            for (i, c) in bytes.chunks_mut(32768).enumerate() {
                if !self.peek.peek(descs + i as u64 * 32768, c) {
                    c.fill(0);
                    unread += c.len() / 64;
                }
            }
            let (mut masked, mut null) = (0u32, 0u32);
            // By structure address: instances naming it.
            let mut named: BTreeMap<u64, u32> = BTreeMap::new();
            for d in bytes.as_chunks::<64>().0.iter() {
                let a = u64::from_le_bytes(d[56..64].try_into().unwrap());
                if d[51] == 0 {
                    masked += 1;
                } else if a == 0 {
                    null += 1;
                } else {
                    *named.entry(a).or_insert(0) += 1;
                }
            }
            // By region (address >> 32): instances per class.
            let mut by: BTreeMap<u64, [u32; 5]> = BTreeMap::new();
            let mut total = [0u32; 5];
            let mut bad: Vec<(u32, u64, Option<Words>)> = vec![];
            for (&a, &k) in &named {
                let w = self.words(a);
                let class = w.as_ref().map_or(Class::Unreadable, classify);
                let i = "UZHWO".find(class.letter()).unwrap_or(0);
                by.entry(a >> 32).or_insert([0; 5])[i] += k;
                total[i] += k;
                if !class.structure() {
                    bad.push((k, a, w));
                }
                self.candidate(a);
            }
            bad.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
            let regions: Vec<String> = by.iter().map(|(r, c)| format!("r{r:x}=H{}/W{}/O{}/Z{}/U{}", c[2], c[3], c[4], c[1], c[0])).collect();
            let worst: Vec<String> = bad.iter().take(12).map(|(k, a, w)| format!("{a:x}x{k}:{}", w.map_or("unreadable".into(), |w| hex(&w[..13])))).collect();
            if frame.is_multiple_of(64) {
                for (k, a, w) in &bad {
                    let _ = writeln!(self.out, "t {frame} tlas={structure:x} {a:x} x{k} {}", w.map_or("unreadable".into(), |w| hex(&w)));
                }
            }
            let _ = writeln!(
                self.out,
                "T {frame} tlas={structure:x} descs={descs:x} n={n} flags={flags:x} unread={unread} masked={masked} null={null} structures={} bad_structures={} H={} W={} O={} Z={} U={} | {} | worst {}",
                named.len(),
                bad.len(),
                total[2],
                total[3],
                total[4],
                total[1],
                total[0],
                regions.join(" "),
                worst.join(" ")
            );
        }
    }

    fn headers(&mut self, frame: u64) {
        let addrs: Vec<u64> = self.known.keys().copied().collect();
        let mut heads = Vec::new();
        let mut ask = false;
        for a in addrs {
            let mut k = self.known[&a];
            let mut w = self.words(a);
            let mut class = w.as_ref().map_or(Class::Unreadable, classify);
            if k.class.structure() && !class.structure() {
                // A header that is none any more: read again before it is said (rule 10).
                let again = self.words(a);
                let _ = writeln!(self.out, "h {frame} {a:x} first read {} second {}", w.map_or("unreadable".into(), |w| hex(&w)), again.map_or("unreadable".into(), |w| hex(&w)));
                w = again;
                class = w.as_ref().map_or(Class::Unreadable, classify);
            }
            let key = w.map_or((0, 0), |w| (w[1], w[12]));
            if class.structure() {
                k.ever = true;
                k.bad_since = 0;
                heads.push(a);
            } else if !k.ever {
                k.looks = k.looks.saturating_sub(1);
                if k.looks == 0 {
                    if k.tree != 0 {
                        let _ = writeln!(self.out, "N {frame} {a:x} tree written in frame {}, no header: {}", k.tree, w.map_or("unreadable".into(), |w| hex(&w)));
                    }
                    self.known.remove(&a);
                    continue;
                }
            } else if k.bad_since == 0 {
                k.bad_since = frame;
            } else if !k.asked && frame > k.bad_since && class != Class::Unreadable {
                // None for two frames running: not a build caught half way.
                k.asked = true;
                ask = true;
                let _ = writeln!(self.out, "B {frame} {a:x} no header since frame {}", k.bad_since);
            }
            if k.ever && (class != k.class || (class.structure() && key != k.key)) {
                let _ = writeln!(self.out, "H {frame} {a:x} {}>{} {}", k.class.letter(), class.letter(), w.map_or("unreadable".into(), |w| hex(&w)));
            }
            k.class = class;
            k.key = key;
            self.known.insert(a, k);
        }
        if let Some(s) = shared() {
            *umem::lockwait::lock(&s.heads).unwrap_or_else(|e| e.into_inner()) = Arc::new(heads);
        }
        if ask && self.bursts > 0 {
            self.bursts -= 1;
            crate::watch::request_frames(self.burst_frames);
            let _ = writeln!(self.out, "P {frame} per-op mode asked for {} frames", self.burst_frames);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Header words of real structures (gi-chain.md, runs t2 and r1) and of what was found in their place.
    #[test]
    fn a_header_is_told_from_other_data() {
        let clean: Words = [0, 0x6cd, 0, 0x23f, 0x7f7fffff, 0x7f7fffff, 0x7f7fffff, 0xff7fffff, 0xff7fffff, 0xff7fffff, 0x12380, 0, 0x3665, 0x7bff7bff, 0xfbff7bff, 0xfbfffbff];
        assert_eq!(classify(&clean), Class::Header);
        // The second form: the root in the last 64 bytes, kind 4 (r1: a build with flag 8).
        let last: Words = [0, 0x4c5, 0, 0x1f3, 0xbd720000, 0xbe2d8000, 0, 0x3d760000, 0x3e2d8000, 0x3e0b0000, 0xf980, 0, 0x262c, 0, 0, 0];
        assert_eq!(classify(&last), Class::Header);
        // A streamed structure (r1, region 0x7).
        let streamed: Words = [0x81020006, 0x3d, 0x2b1417c2, 0x26, 0xbefec002, 0xbc52dc38, 0xbc52db53, 0x3f000000, 0x3c52dc37, 0x3c52daf3, 0xa80, 0, 0x1e4, 0, 0, 0];
        assert_eq!(classify(&streamed), Class::Header);
        // A streamed structure after unpacking: kind 4 at n - 2 (wave-scan u1, 35 instances);
        // the same root under another format word is none.
        let unpacked: Words = [0x80020006, 0x73f1, 0xee913a59, 0x3f87, 0xbda00000, 0xbf084000, 0xbe2e8000, 0x409fa800, 0x3f084000, 0x40c00000, 0x10a800, 0, 0x39f7c, 0xc600, 0xffff0240, 0x808c8f8c];
        assert_eq!(classify(&unpacked), Class::Header);
        let mut other_format = unpacked;
        other_format[0] = 0x80000006;
        assert_eq!(classify(&other_format), Class::Other);
        // A runtime build with its header initialised (wave-scan u1): format word, +52..+60 set.
        let built: Words = [0x80000006, 0x9d, 0, 0x57, 0xbdc20000, 0xbcf00000, 0xbc380000, 0x3dc40002, 0x3cf00002, 0x3c480000, 0x1c80, 0, 0x4ec, 0x680, 0x40, 0x7f7f7f];
        assert_eq!(classify(&built), Class::Header);
        let mut wide = clean;
        wide[1] = 0x3fe06d7;
        wide[12] = (0x3fe06d7 - 1) << 3 | 5;
        assert_eq!(classify(&wide), Class::Wide);
        // A build whose tree writer never stored the count and the root (r1).
        let unfinished: Words = [0, 0, 0, 0x240, 0xbf800000, 0xbf7fffff, 0xbf800000, 0x3f575758, 0x3f55ae4a, 0x3f800000, 0, 0, 0, 0, 0, 0];
        assert_eq!(classify(&unfinished), Class::Other);
        // Floats around a count of 42 million whose root pointer is still `n << 3 | 4` (t2, instance 102's
        // structure): written by the tree writer from a count that was none.
        let floats: Words = [0xbe803fc0, 0x0280429e, 0x3f2a8005, 0xbe803fc0, 0, 0, 0, 0, 0, 0, 0, 0, 0x140214f4, 0, 0, 0];
        assert_eq!(classify(&floats), Class::Wide);
        // A box with FLT_MAX at +48 (the structure 140 instances named).
        let mut boxed = clean;
        boxed[12] = 0x7f7fffff;
        assert_eq!(classify(&boxed), Class::Other);
        // A root pointer of another kind, or far from the count.
        let mut kind = clean;
        kind[12] = (0x6cd - 1) << 3 | 6;
        assert_eq!(classify(&kind), Class::Other);
        kind[12] = (0x6cd - 2) << 3 | 5;
        assert_eq!(classify(&kind), Class::Other);
        assert_eq!(classify(&[0; 16]), Class::Zero);
        assert!(Class::Header.structure() && Class::Wide.structure() && !Class::Other.structure() && !Class::Zero.structure());
    }

    #[test]
    fn constants_name_title_addresses_above_4_gib() {
        assert_eq!(address(0x5cd9cd00, 0xd), Some(0xd5cd9cd00));
        assert_eq!(address(0xcb7, 0x112a), None);
        assert_eq!(address(0, 0xd), None);
        assert_eq!(address(0x1000, 0), None);
    }
}
