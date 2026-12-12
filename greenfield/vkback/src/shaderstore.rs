//! The shader store: every console shader and every pipeline a draw used, kept in their original
//! form, independent of the build, the run and the version of Boxon, so a new build's caches can
//! be filled before (and while) it runs. Like Fossilize for D3D12/Vulkan titles, but one level
//! earlier: the console's own shader containers and the title's pipeline descriptions, not
//! SPIR-V or Vulkan state, so a changed translator or renderer still uses all of it.
//! User request 2026-11-27 ("like fossilize ... store all the shaders we come across in their
//! original form somewhere independent of the build and run and version of Boxon and then we can
//! warm up the cache before each run").
//!
//! Layout (`VKB_SHADER_STORE`, default `~/.local/share/boxon/shader-store/`), two kinds of
//! SQLite file (shaderdb.rs; until 2026-11-28 a file per container, state and translation, and
//! every run folder hard-linked ~12,000 of them):
//! - `source.sqlite`, what the title gave, independent of the translator, the renderer and the
//!   driver:
//!   - `containers`: each console shader container the title created, as it came, by stage and
//!     hash (the first 16 bytes of its BLAKE3, hex).
//!   - `states`: each graphics pipeline description the title passed (the PE side's
//!     graphics-state blob, `frame::gfx::GraphicsState::parse` reads it), by BLAKE3 too.
//!   - `pipelines`: one line per pipeline a draw or dispatch used, added by every run:
//!     `{"shaders":[["vertex","<hash>"],["pixel","<hash>"]],"state":"<hash>"}` (`state` null for
//!     compute).
//!   - `wanted`: shaders older runs translated (`vk-store seed`, for stores seeded from run
//!     caches that had no pipeline list).
//! - `db/<folder>.sqlite`, one per translator key (`shader::cache_folder`): the translations.
//!   Derived data, deletable; `vk-store warm` keeps the most recently used keys (shaderdb/prune.rs).
//!
//! Why the containers are in a database of their own and not in the translator's or left as
//! files (user question 2026-11-28): a file each is what the store was (19,112 containers and
//! 20,552 states: 40,000 inodes before any run linked them), and a copy in every translator's
//! database would be a second copy of the one thing a translator does not change (rule 3; 15
//! translator keys were on disk that day). So: one file for what only the game can give, one per
//! key for what is made of it.
//!
//! A run reads and writes the store directly: no run folder holds containers or a shader cache.
//!
//! Warm-up, two steps:
//! 1. Before the run, `vk-store warm` translates every shader the store names with the run's
//!    translate-dir and dxil-probe into the translator key's database, keyed as the live renderer
//!    keys it (`shader::cache_folder`: every translator switch, tool build).
//! 2. In the run, at renderer start, every recorded pipeline is queued (read on a translation
//!    thread, `read_start`; the renderer takes the result at a present); at each present
//!    `store_warm_step` starts them on the pipeline workers (all of them while it lasts) and drops
//!    each once made: the point is the driver's caches (Mesa's disk cache, vkback's
//!    `VkPipelineCache`) and the warm-up list (`warm.rs`), so the title's own pipeline objects are
//!    made from cache, early, when the title creates them.
//!
//! Why in the run and not an offline tool: `warm.rs` starts pipelines inside the run, on the
//! renderer's device, through `build_pipeline_inner` and the same workers. The pipelines Mesa caches
//! must be the very create infos the run makes later, on a device with the same features and
//! extensions (`Dev::from_umem`); an offline device made another way would key Mesa's cache
//! differently, and a second copy of the pipeline builder would drift (rule 3).
use crate::fx::{FxMap, FxSet};
use crate::shader::Tools;
use crate::shaderdb::{self, Kind, Write};
use crate::VulkanBackend;
use frame::objects::PipelineInfo;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The store's warm-up pipelines carry ids with this tag in the top 16 bits (title object ids are
/// user-space addresses, below 2^48).
const WARM_TAG: u64 = 0xC0DE_0000_0000_0000;

pub fn is_warm_id(id: u64) -> bool {
    id & 0xFFFF_0000_0000_0000 == WARM_TAG
}

fn resolve_host_path(p: PathBuf) -> PathBuf {
    #[cfg(windows)]
    if let Some(s) = p.to_str()
        && s.starts_with('/')
    {
        return PathBuf::from(format!("Z:{}", s.replace('/', "\\")));
    }
    p
}

/// The store's folder: `VKB_SHADER_STORE` (`0`: no store, nothing recorded or warmed), else
/// `$XDG_DATA_HOME/boxon/shader-store` or `~/.local/share/boxon/shader-store`.
/// Owner: cold-cache agent (2026-11-27). Reason: runs that must start cold (a cold-cache test)
/// and tools pointed at another store. Removal: not planned (a path, not an A/B switch).
pub fn dir() -> Option<PathBuf> {
    let vkb = std::env::var_os("VKB_SHADER_STORE");
    let xdg = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()).map(|v| resolve_host_path(PathBuf::from(v)));
    let home = std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|v| resolve_host_path(PathBuf::from(v)));
    let out = dir_from(vkb.as_deref(), xdg.as_deref(), home.as_deref());
    #[cfg(windows)]
    let out = out.or_else(|| {
        (vkb.as_deref() != Some(std::ffi::OsStr::new("0")))
            .then(|| std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(|l| PathBuf::from(l).join("Boxon/shader-store")))
            .flatten()
    });
    out
}

fn dir_from(vkb_shader_store: Option<&std::ffi::OsStr>, xdg_data_home: Option<&Path>, home: Option<&Path>) -> Option<PathBuf> {
    match vkb_shader_store {
        Some(v) if v == "0" => None,
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => xdg_data_home
            .map(Path::to_path_buf)
            .or_else(|| home.map(|h| h.join(".local/share")))
            .map(|d| d.join("boxon/shader-store")),
    }
}

/// Optional read-only legacy store when `VKB_SHADER_STORE` is unset.
/// Checks `$XDG_DATA_HOME` then `$HOME/.local/share` legacy directories
/// and returns the first existing directory.
pub fn legacy_dir() -> Option<PathBuf> {
    let vkb = std::env::var_os("VKB_SHADER_STORE");
    let xdg = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()).map(|v| resolve_host_path(PathBuf::from(v)));
    let home = std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|v| resolve_host_path(PathBuf::from(v)));
    legacy_dir_from(vkb.as_deref(), xdg.as_deref(), home.as_deref())
}

fn legacy_dir_from(vkb_shader_store: Option<&std::ffi::OsStr>, xdg_data_home: Option<&Path>, home: Option<&Path>) -> Option<PathBuf> {
    if vkb_shader_store.is_some_and(|v| !v.is_empty()) {
        return None;
    }
    [
        xdg_data_home.map(|d| d.join("victory/shader-store")),
        home.map(|h| h.join(".local/share/victory/shader-store")),
    ]
    .into_iter()
    .flatten()
    .find(|p| p.is_dir())
}

fn same_path(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(ca), Ok(cb)) if ca == cb)
}

/// Returns the legacy `source.sqlite` path corresponding to `primary` when `primary` is the
/// default `dir()` store and a legacy `source.sqlite` exists on disk.
pub fn legacy_source_for(primary: &Path) -> Option<PathBuf> {
    let expected = dir().map(|d| source_path(&d))?;
    if expected != primary {
        return None;
    }
    legacy_dir()
        .map(|d| source_path(&d))
        .filter(|p| p.is_file() && !same_path(p, primary))
}

pub fn hex(h: &[u8]) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}

/// The content address of a container or a state blob.
pub fn hash16(bytes: &[u8]) -> [u8; 16] {
    blake3::hash(bytes).as_bytes()[..16].try_into().unwrap()
}

/// One recorded pipeline: (stage, container hash) of each shader and its state blob's hash.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub shaders: Vec<(String, String)>,
    pub state: Option<String>,
}

impl Entry {
    pub fn key(&self) -> [u8; 16] {
        let mut h = blake3::Hasher::new();
        for (st, x) in &self.shaders {
            h.update(st.as_bytes());
            h.update(b":");
            h.update(x.as_bytes());
            h.update(b";");
        }
        h.update(self.state.as_deref().unwrap_or("-").as_bytes());
        h.finalize().as_bytes()[..16].try_into().unwrap()
    }

    pub fn line(&self) -> String {
        let sh: Vec<serde_json::Value> = self.shaders.iter().map(|(a, b)| serde_json::json!([a, b])).collect();
        serde_json::json!({ "shaders": sh, "state": self.state }).to_string()
    }

    pub fn parse(line: &str) -> Option<Entry> {
        let v: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
        let hexok = |s: &str| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit());
        let mut shaders = vec![];
        for s in v["shaders"].as_array()? {
            let (st, x) = (s[0].as_str()?, s[1].as_str()?);
            if st.is_empty() || !st.bytes().all(|b| b.is_ascii_alphanumeric()) || !hexok(x) {
                return None;
            }
            shaders.push((st.to_owned(), x.to_owned()));
        }
        let state = match &v["state"] {
            serde_json::Value::Null => None,
            s => Some(s.as_str().filter(|s| hexok(s))?.to_owned()),
        };
        (!shaders.is_empty()).then_some(Entry { shaders, state })
    }
}

/// The store's translator-independent database (`shaderdb::Kind::Source`).
pub fn source_path(dir: &Path) -> PathBuf {
    dir.join(shaderdb::SOURCE_FILE)
}

/// Where the store keeps the translations databases, one per translator key.
pub fn db_base(dir: &Path) -> PathBuf {
    dir.join("db")
}

/// The recorded pipelines of the store whose database is `source` (merging read-only legacy
/// fallback when `source` is the default primary store). Reads it: not on the renderer.
pub fn entries(source: &Path) -> Result<Vec<Entry>, String> {
    entries_with_legacy(source, legacy_source_for(source).as_deref())
}

/// Like [`entries`], with an explicit optional read-only `legacy` `source.sqlite` fallback.
pub fn entries_with_legacy(source: &Path, legacy: Option<&Path>) -> Result<Vec<Entry>, String> {
    let legacy = legacy.filter(|p| p.is_file() && !same_path(p, source));
    let mut seen = FxSet::default();
    let mut out = vec![];
    if let Some(leg) = legacy {
        match shaderdb::with_readonly(leg, Kind::Source, |d| d.pipelines()) {
            Ok(lines) => {
                for e in lines.iter().filter_map(|l| Entry::parse(l)) {
                    if seen.insert(e.key()) {
                        out.push(e);
                    }
                }
            }
            Err(e) => crate::shader::tools::db_error(&e),
        }
    }
    if source.is_file() || legacy.is_none() {
        for e in shaderdb::with(source, Kind::Source, |d| d.pipelines())?.iter().filter_map(|l| Entry::parse(l)) {
            if seen.insert(e.key()) {
                out.push(e);
            }
        }
    }
    Ok(out)
}

/// Every shader the store wants translated: those of the recorded pipelines and of the `wanted`
/// list, each once, as (stage, hash).
pub fn wanted_shaders(source: &Path) -> Result<Vec<(String, String)>, String> {
    wanted_shaders_with_legacy(source, legacy_source_for(source).as_deref())
}

/// Like [`wanted_shaders`], with an explicit optional read-only `legacy` `source.sqlite` fallback.
pub fn wanted_shaders_with_legacy(source: &Path, legacy: Option<&Path>) -> Result<Vec<(String, String)>, String> {
    let legacy = legacy.filter(|p| p.is_file() && !same_path(p, source));
    let mut seen = FxSet::default();
    let mut out = vec![];
    let mut listed = vec![];
    if let Some(leg) = legacy {
        match shaderdb::with_readonly(leg, Kind::Source, |d| d.wanted()) {
            Ok(w) => listed.extend(w),
            Err(e) => crate::shader::tools::db_error(&e),
        }
    }
    if source.is_file() || legacy.is_none() {
        listed.extend(shaderdb::with(source, Kind::Source, |d| d.wanted())?);
    }
    for s in entries_with_legacy(source, legacy)?.into_iter().flat_map(|e| e.shaders).chain(listed) {
        if seen.insert(s.clone()) {
            out.push(s);
        }
    }
    Ok(out)
}

/// Live, on the container thread at a pipeline's creation: its containers (`jobs`: stage, bytes)
/// are hashed; those the run does not know yet are kept in memory for the translation that reads
/// them (`shader::Mem`) and handed to the writer for the store, its state blob (hash, bytes) too.
/// No file is touched here; `record` is off in a run without a store.
pub fn write_created(tools: &Tools, record: bool, jobs: Vec<(String, Vec<u8>)>, state: Option<([u8; 16], Vec<u8>)>) {
    for (stage, code) in jobs {
        let hash = hex(&hash16(&code));
        if let Some(code) = tools.mem.container_new(&stage, &hash, code)
            && record {
                // Dropped when the writer is behind (counted there): the bytes stay in memory.
                let _ = tools.store(Write::Container { stage, hash, code });
            }
    }
    if let (true, Some((h, blob))) = (record, state)
        && tools.mem.state_new(h) {
            let _ = tools.store(Write::State { hash: hex(&h), blob });
        }
}

/// One recorded pipeline as the start read found it: its shaders (stage, hash, container length)
/// and its state.
pub struct StartPipe {
    pub shaders: Vec<(String, [u8; 16], u32)>,
    pub graphics: Option<Box<frame::gfx::GraphicsState>>,
}

/// What a run reads of the databases at its start (`read_start`).
pub struct StartData {
    pub pipes: Vec<StartPipe>,
    /// Keys of the recorded pipelines (`Entry::key`).
    pub known: Vec<[u8; 16]>,
    pub recorded: usize,
    pub no_container: u64,
    pub no_state: u64,
    /// Translations whose interface is in memory now, containers the store has.
    pub interfaces: usize,
    pub containers: usize,
    /// The pipeline warm-up list (warm.rs): `warm::key_of` each recorded pipeline.
    pub warm: Vec<[u8; 16]>,
    /// Scratch folders of killed runs removed.
    pub swept: usize,
    pub errors: Vec<String>,
    pub took: Duration,
}

/// The start read, on a translation thread (xlate.rs): every translation's interface and the
/// store's container list into memory (`shader::Mem`), the recorded pipelines with their
/// states, and their keys for the pipeline warm-up list (warm.rs). The renderer takes the result at a present (`Live::store_poll`); until then it treats
/// every shader as not known yet, which costs a job each and no more.
pub fn read_start(tools: &Tools, source: Option<&Path>) -> StartData {
    let t0 = Instant::now();
    let mut s = StartData { pipes: vec![], known: vec![], recorded: 0, no_container: 0, no_state: 0, interfaces: 0, containers: 0, warm: vec![], swept: tools.sweep_scratch(), errors: vec![], took: Duration::ZERO };
    match tools.preload() {
        Ok(n) => s.interfaces = n,
        Err(e) => s.errors.push(e),
    }
    let Some(source) = source else {
        s.took = t0.elapsed();
        return s;
    };
    let legacy = tools.legacy_source.as_deref().filter(|p| p.is_file() && !same_path(p, source));
    let (leg_containers, leg_lines, leg_states) = match legacy {
        Some(leg) => match shaderdb::with_readonly(leg, Kind::Source, |d| Ok((d.containers()?, d.pipelines()?, d.states()?))) {
            Ok(r) => r,
            Err(e) => {
                s.errors.push(e);
                Default::default()
            }
        },
        None => Default::default(),
    };
    let (pri_containers, pri_lines, pri_states) = if source.is_file() || legacy.is_none() {
        match shaderdb::with(source, Kind::Source, |d| Ok((d.containers()?, d.pipelines()?, d.states()?))) {
            Ok(r) => r,
            Err(e) => {
                s.errors.push(e);
                Default::default()
            }
        }
    } else {
        Default::default()
    };
    let mut len_of: FxMap<(&str, &str), u32> = FxMap::default();
    for (st, h, n) in leg_containers.iter().chain(pri_containers.iter()) {
        len_of.insert((st.as_str(), h.as_str()), *n);
    }
    s.containers = len_of.len();
    let mut state_of: FxMap<&str, &[u8]> = FxMap::default();
    for (h, b) in leg_states.iter().chain(pri_states.iter()) {
        state_of.insert(h.as_str(), b.as_slice());
    }
    tools.mem.containers_known(len_of.keys().map(|(st, h)| format!("{st}-{h}")));
    let mut seen_keys = FxSet::default();
    'entries: for e in leg_lines.iter().chain(pri_lines.iter()).filter_map(|l| Entry::parse(l)) {
        let key = e.key();
        if !seen_keys.insert(key) {
            continue;
        }
        s.recorded += 1;
        s.known.push(key);
        let mut shaders = Vec::with_capacity(e.shaders.len());
        for (stage, hash) in &e.shaders {
            let Some(&len) = len_of.get(&(stage.as_str(), hash.as_str())) else {
                s.no_container += 1;
                continue 'entries;
            };
            let mut h = [0u8; 16];
            for (i, b) in h.iter_mut().enumerate() {
                *b = u8::from_str_radix(&hash[2 * i..2 * i + 2], 16).unwrap_or(0);
            }
            shaders.push((stage.clone(), h, len));
        }
        let graphics = match &e.state {
            None => None,
            Some(st) => match state_of.get(st.as_str()).and_then(|b| frame::gfx::GraphicsState::parse(b)) {
                Some(g) => Some(Box::new(g)),
                None => {
                    s.no_state += 1;
                    continue;
                }
            },
        };
        s.warm.push(crate::warm::key_of(e.shaders.iter().map(|(st, h)| (st.as_str(), h.as_str())), graphics.as_deref()));
        s.pipes.push(StartPipe { shaders, graphics });
    }
    s.took = t0.elapsed();
    s
}

/// The store's part of the backend: recording and the warm-up.
#[derive(Default)]
pub struct Store {
    dir: Option<PathBuf>,
    /// Keys of the recorded pipelines (`Entry::key`): those the start read found and those this
    /// run handed to the writer.
    known: FxSet<[u8; 16]>,
    /// The start read's result, until the renderer has taken it (`Live::store_poll`).
    pub(crate) start: Option<std::sync::mpsc::Receiver<StartData>>,
    /// The state blob's hash of each graphics pipeline the title created (by object id).
    state_of: FxMap<u64, [u8; 16]>,
    /// Warm-up: pipelines to start, those on the workers, made, failed, not startable, all.
    todo: std::collections::VecDeque<(u64, u32)>,
    inflight: FxSet<u64>,
    pub made: u64,
    failed: u64,
    skipped: u64,
    total: usize,
    began: Option<Instant>,
    took: Option<Duration>,
    next_id: u64,
    /// The footprint sampler (`BOXON_FOOTPRINT`, footprint.rs) and the container release
    /// (`BOXON_SHADER_RELEASE`, shader/tools/release.rs), #275.
    pub(crate) foot: Option<std::sync::Arc<crate::footprint::Sampler>>,
    settle: Settle,
}

/// When the store's warm-up ended and the release passes since (#275).
#[derive(Default)]
struct Settle {
    /// Release passes are on (`BOXON_SHADER_RELEASE` is not `0`).
    on: bool,
    /// The first present after the warm-up was over, and the last pass queued.
    done: Option<Instant>,
    last_pass: Option<Instant>,
    /// A pass is on a translation thread: the next is not queued over it.
    busy: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// What `settle_step` says to do at a present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SettleStep {
    /// Nothing yet: the warm-up is not over, or the last pass was recent.
    Wait,
    /// The warm-up has just ended: mark it and pass.
    First,
    /// A later pass is due.
    Again,
}

/// The release schedule, pure: `warm_over` (the start read was taken and the warm-up queue is
/// empty), when the first pass was queued (`done`), when the last one was, and `now`.
pub(crate) fn settle_step(warm_over: bool, done: Option<Instant>, last_pass: Option<Instant>, now: Instant, every: Duration) -> SettleStep {
    if !warm_over {
        return SettleStep::Wait;
    }
    match (done, last_pass) {
        (None, _) => SettleStep::First,
        (Some(_), Some(l)) if now.duration_since(l) >= every => SettleStep::Again,
        (Some(_), None) => SettleStep::Again,
        _ => SettleStep::Wait,
    }
}

impl Store {
    /// The store at `dir` (none: nothing recorded). Reads nothing: its pipelines come with the
    /// start read (`read_start`, `started`).
    pub fn open(dir: Option<PathBuf>) -> Store {
        let on = crate::shader::tools::release_enabled(std::env::var("BOXON_SHADER_RELEASE").ok().as_deref());
        Store { dir, settle: Settle { on, ..Default::default() }, ..Default::default() }
    }

    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// The start read found these pipelines recorded.
    pub fn started(&mut self, known: Vec<[u8; 16]>) {
        self.known.extend(known);
    }

    /// The title created graphics pipeline `id` with state blob `state` (hashed).
    pub fn created(&mut self, id: u64, state: [u8; 16]) {
        if self.dir.is_some() {
            self.state_of.insert(id, state);
        }
    }

    /// The title released object `id`.
    pub fn gone(&mut self, id: u64) {
        self.state_of.remove(&id);
    }

    /// The warm-up's line for the 5-second report.
    pub fn report(&self) -> String {
        if self.total == 0 {
            return format!("shader store: {} pipelines recorded, no warm-up", self.known.len());
        }
        let state = match (self.took, self.began) {
            (Some(t), _) => format!("done in {:.1} s", t.as_secs_f64()),
            (None, Some(b)) => format!("running {:.0} s", b.elapsed().as_secs_f64()),
            _ => "not started".into(),
        };
        format!("shader store: {} pipelines recorded; warm-up {} of {} made, {} failed, {} not startable, {state}", self.known.len(), self.made, self.total, self.failed, self.skipped)
    }
}

impl VulkanBackend {
    /// A draw or dispatch wants pipeline `id`: recorded in the store if it is new there.
    pub(crate) fn store_used(&mut self, id: u64) {
        if self.sstore.dir.is_none() || is_warm_id(id) {
            return;
        }
        let Some(info) = self.pipes.pipelines.get(&id) else { return };
        let mut shaders = Vec::with_capacity(info.shaders.len());
        for (stage, idx) in &info.shaders {
            let Some((_, hash)) = self.cfg.shaders.get(*idx as usize) else { return };
            shaders.push((stage.clone(), hash.clone()));
        }
        let state = match (&info.graphics, self.sstore.state_of.get(&id)) {
            (None, _) => None,
            (Some(_), Some(h)) => Some(hex(h)),
            // A graphics pipeline whose blob was not seen (not from a CREATE event): not recordable.
            (Some(_), None) => return,
        };
        let e = Entry { shaders, state };
        let key = e.key();
        if self.sstore.known.insert(key) {
            // To the writer thread (the renderer appended to a file here at each present). Before
            // the start read is in, a pipeline the store has is handed over again and ignored there.
            if let Err(err) = self.cfg.tools.store(Write::Pipeline { key, line: e.line() }) {
                self.note("shader store: pipelines not recorded", || err);
            }
        }
    }

    /// Live, at renderer start: the store's pipelines to warm up (`infos`: built from the store
    /// by `Live`, which owns the shader table).
    pub fn store_warm_queue(&mut self, infos: Vec<PipelineInfo>) {
        let s = &mut self.sstore;
        s.total = infos.len();
        for info in infos {
            s.next_id += 1;
            let id = WARM_TAG | s.next_id;
            self.pipes.pipelines.insert(id, info);
            s.todo.push_back((id, 0));
        }
    }

    /// Live, at each present: starts warm-up pipelines for up to 8 ms.
    /// Whether the warm-up still runs (then every worker works).
    pub(crate) fn store_warm_step(&mut self) -> bool {
        if self.sstore.todo.is_empty() && self.sstore.inflight.is_empty() {
            if self.sstore.total > 0 && self.sstore.took.is_none() {
                self.sstore.took = self.sstore.began.map(|b| b.elapsed());
            }
            self.store_settle();
            return false;
        }
        let began = crate::tick::Tick::now();
        self.sstore.began.get_or_insert_with(Instant::now);
        let mut again = vec![];
        while let Some((id, tries)) = self.sstore.todo.pop_front() {
            if began.elapsed() > Duration::from_millis(8) {
                self.sstore.todo.push_front((id, tries));
                break;
            }
            match self.build_pipeline_inner(id, false) {
                Ok(()) if self.pipes.making.contains_key(&id) => {
                    self.sstore.inflight.insert(id);
                }
                // Made on the renderer (no workers): already dropped by `store_warm_made`.
                Ok(()) => {}
                // Shaders still translating in the background (not in the store's pre-run warm
                // step's cache): tried again at a later present, for at most ~10 s of presents.
                Err(crate::pipewait::NotMade::Being(b)) if b != crate::pipewait::Being::Stuck && tries < 600 => again.push((id, tries + 1)),
                Err(e) => {
                    self.sstore.skipped += 1;
                    self.pipes.pipelines.remove(&id);
                    self.pipes.pipe_failed.remove(&id);
                    self.note("shader store: recorded pipeline not startable", || e.to_string());
                }
            }
        }
        self.sstore.todo.extend(again);
        true
    }

    /// Live, at a present once the store's warm-up queue is empty (#275): marks the end of the warm-up
    /// for the footprint sampler (the baseline later samples are read against) and queues a release
    /// pass of the shader containers on a translation thread, then again every
    /// `RELEASE_EVERY`. Never blocks: the renderer does an `Instant` compare and a queue push.
    /// INVARIANT (#275): not before the start read was taken (`start` is `None`): until then the
    /// warm-up queue is empty only because it is not known yet.
    fn store_settle(&mut self) {
        let now = Instant::now();
        let s = &mut self.sstore;
        let step = settle_step(s.start.is_none(), s.settle.done, s.settle.last_pass, now, crate::shader::tools::RELEASE_EVERY);
        if step == SettleStep::Wait {
            return;
        }
        if step == SettleStep::First {
            s.settle.done = Some(now);
            if let Some(f) = &s.foot {
                f.mark_warm_done();
            }
        }
        let tools = self.cfg.tools.clone();
        if !s.settle.on || !tools.has_store() {
            // Nothing to release into (no store) or the A/B arm without releasing: do not ask again soon.
            s.settle.last_pass = Some(now);
            return;
        }
        if s.settle.busy.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        s.settle.last_pass = Some(now);
        let busy = s.settle.busy.clone();
        crate::xlate::queue(String::new(), false, Box::new(move || {
            let _ = tools.release_after_warmup();
            busy.store(false, std::sync::atomic::Ordering::Release);
        }));
    }

    /// The footprint sampler's lines for the log (`BOXON_FOOTPRINT`, footprint.rs); empty when off.
    pub fn footprint_lines(&self) -> Vec<String> {
        self.sstore.foot.as_ref().map_or_else(Vec::new, |f| f.drain())
    }

    /// A warm-up pipeline is made (or failed): dropped, its key on the warm-up list.
    pub(crate) fn store_warm_made(&mut self, id: u64, r: Result<ash::vk::Pipeline, String>, part: crate::PartPipe) {
        self.sstore.inflight.remove(&id);
        match r {
            Ok(p) => {
                self.sstore.made += 1;
                unsafe { self.d.dev.destroy_pipeline(p, None) };
                if let Some(k) = self.pipes.pipelines.get(&id).and_then(|info| crate::warm::key(info, &self.cfg.shaders)) {
                    self.warm_used(k);
                }
            }
            Err(e) => {
                self.sstore.failed += 1;
                self.note("shader store: recorded pipeline failed", || e);
            }
        }
        unsafe {
            self.d.dev.destroy_pipeline_layout(part.layout, None);
            self.d.dev.destroy_descriptor_set_layout(part.set2_layout, None);
            for s in part.samplers {
                self.d.dev.destroy_sampler(s, None);
            }
        }
        self.pipes.pipelines.remove(&id);
        self.pipes.rect_refused.remove(&id);
    }

    pub fn store_report(&self) -> String {
        format!("{}; {}", self.sstore.report(), self.cfg.tools.release_report())
    }
}

/// #150: Returns true when a recorded pipeline with `last_used_run` should be kept in
/// the startup pre-warm queue for `current_run` given `keep_runs` (`0` = keep all).
/// Legacy rows without a recorded run (`None`) are preserved until aged.
#[cfg(test)]
pub(crate) fn pipeline_run_is_fresh(last_used_run: Option<u64>, current_run: u64, keep_runs: u64) -> bool {
    if keep_runs == 0 {
        return true;
    }
    match last_used_run {
        None => true,
        Some(last) => current_run.saturating_sub(last) < keep_runs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_run_aging_preserves_legacy_and_prunes_stale_entries() {
        // Legacy rows (None) are always kept; keep_runs == 0 disables pruning.
        assert!(pipeline_run_is_fresh(None, 50, 10));
        assert!(pipeline_run_is_fresh(Some(1), 50, 0));
        // Fresh within window vs stale past window.
        assert!(pipeline_run_is_fresh(Some(41), 50, 10));
        assert!(!pipeline_run_is_fresh(Some(40), 50, 10));
        assert!(!pipeline_run_is_fresh(Some(5), 50, 10));
    }

    #[test]
    fn an_entry_survives_its_line() {
        let e = Entry { shaders: vec![("vertex".into(), "0123456789abcdef0123456789abcdef".into()), ("pixel".into(), "fedcba9876543210fedcba9876543210".into())], state: Some("00112233445566778899aabbccddeeff".into()) };
        assert_eq!(Entry::parse(&e.line()), Some(e.clone()));
        let c = Entry { shaders: vec![("compute".into(), "0123456789abcdef0123456789abcdef".into())], state: None };
        assert_eq!(Entry::parse(&c.line()), Some(c.clone()));
        assert_ne!(e.key(), c.key());
        // Not a path: a stage or hash that could name another file is refused.
        assert_eq!(Entry::parse(r#"{"shaders":[["../x","0123456789abcdef0123456789abcdef"]],"state":null}"#), None);
        assert_eq!(Entry::parse(r#"{"shaders":[["vertex","nothex"]],"state":null}"#), None);
        assert_eq!(Entry::parse("garbage"), None);
    }

    #[test]
    fn warm_ids_are_not_title_ids() {
        assert!(is_warm_id(WARM_TAG | 7));
        assert!(!is_warm_id(0x7fff_1234_5678));
    }
}

#[cfg(test)]
mod settle_tests {
    use super::*;

    /// INVARIANT (#275): the release schedule waits for the start read and the end of the warm-up,
    /// then runs once, then again every `every`.
    #[test]
    fn the_release_schedule_waits_for_the_warm_up_then_repeats() {
        let every = Duration::from_secs(30);
        let t0 = Instant::now();
        assert_eq!(settle_step(false, None, None, t0, every), SettleStep::Wait, "the warm-up is not over");
        assert_eq!(settle_step(true, None, None, t0, every), SettleStep::First);
        let first = Some(t0);
        assert_eq!(settle_step(true, first, first, t0 + Duration::from_secs(29), every), SettleStep::Wait);
        assert_eq!(settle_step(true, first, first, t0 + Duration::from_secs(30), every), SettleStep::Again);
        // A pass that was skipped (busy) leaves `last_pass` as it was and is asked again at once.
        assert_eq!(settle_step(true, first, None, t0, every), SettleStep::Again);
        // Once over, a later hiccup of the warm-up flag does not restart the first step.
        assert_eq!(settle_step(false, first, first, t0 + Duration::from_secs(99), every), SettleStep::Wait);
    }

    #[test]
    fn a_store_opens_with_the_release_per_the_environment_default() {
        // BOXON_SHADER_RELEASE is read by `open`; this test only needs the default to be on when unset.
        if std::env::var_os("BOXON_SHADER_RELEASE").is_none() {
            assert!(Store::open(None).settle.on);
        }
    }
}
