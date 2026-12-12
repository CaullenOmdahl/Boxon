//! The translator's tools over the shader databases: `Tools` (translate, look up, keep) and `Mem`
//! (what a live run knows in memory, so its renderer reads no file). shader.rs has the overview.
use super::*;
use crate::fx::{FxMap, FxSet};
use crate::shaderdb::{self, Kind, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use umem::derivatives::ComputeDerivatives;

pub(crate) mod release;
pub use release::{release_enabled, RELEASE_EVERY};

/// A lock of `Mem`'s, whatever panicked while holding it: its tables are single inserts and
/// removes, valid whatever happened beside them (as xlate.rs takes its job map).
#[track_caller]
fn lk<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    umem::lockwait::lock(m).unwrap_or_else(|e| e.into_inner())
}

/// What a run knows of the databases, in memory: what the renderer asks instead of the disk, and
/// what is not written yet. Filled by the translation threads, the container thread and the
/// writer; no lock of it is held across a file or database call.
#[derive(Default)]
pub struct Mem {
    /// Translated shaders' interfaces (`spirv` empty), by `stem`.
    shaders: Mutex<FxMap<String, Arc<Translated>>>,
    /// Meta of the database rows read at the start (`Tools::preload`) and not asked for yet, by
    /// `stem`: parsed at the first `Tools::ready`, which knows the stage.
    raw: Mutex<FxMap<String, Vec<u8>>>,
    /// SPIR-V translated in this run whose row is not committed yet, by `stem`: a maker reads it
    /// here. Stays when the write was dropped or lost (`shaderdb::Writer::push`).
    code: Mutex<FxMap<String, Arc<Vec<u8>>>>,
    /// Rectangle geometry stages, by `<vs>-<ps>` (a few KB each, some dozens a run).
    rect: Mutex<FxMap<String, Arc<Vec<u32>>>>,
    /// Containers by `<stage>-<hash>`: `None` when the store's database has it, `Some` its bytes
    /// while it does not (not committed yet, or a run without a store).
    containers: Mutex<FxMap<String, Option<Arc<Vec<u8>>>>>,
    /// State blobs handed to the writer in this run.
    states: Mutex<FxSet<[u8; 16]>>,
    /// Legacy cache keys found unusable in this run (skipped on subsequent lookups since the
    /// legacy DB is read-only; retranslated into primary).
    bad_legacy: Mutex<FxSet<String>>,
    /// Interface rows read at the start; rows looked up one by one; shaders translated in this
    /// run; SPIR-V a maker read from the database, and from memory.
    pub preloaded: AtomicU64,
    pub looked_up: AtomicU64,
    pub made: AtomicU64,
    pub code_db: AtomicU64,
    pub code_mem: AtomicU64,
    /// The container release passes' counters (release.rs, #275).
    pub(super) release: release::Counters,
}

impl Mem {
    /// On the writer thread, after `w` is committed: the copy kept for the run goes.
    ///
    /// INVARIANT (#275): the only place container bytes leave `containers` (the release pass in
    /// release.rs re-persists, never clears), and only for the very `Arc` that was committed.
    pub(crate) fn written(&self, w: &Write) {
        match w {
            Write::Shader { hash, base, spirv, .. } => {
                let key = if *base == 0 { hash.clone() } else { format!("{hash}.b{base}") };
                let mut code = lk(&self.code);
                if code.get(&key).is_some_and(|c| Arc::ptr_eq(c, spirv)) {
                    code.remove(&key);
                }
            }
            Write::Container { stage, hash, code } => {
                if let Some(slot) = lk(&self.containers).get_mut(&format!("{stage}-{hash}"))
                    && slot.as_ref().is_some_and(|c| Arc::ptr_eq(c, code)) {
                        *slot = None;
                    }
            }
            _ => {}
        }
    }

    /// The title created a shader with this container: kept if it is not known yet (then
    /// returned, for the writer).
    pub fn container_new(&self, stage: &str, hash: &str, code: Vec<u8>) -> Option<Arc<Vec<u8>>> {
        let mut c = lk(&self.containers);
        let key = format!("{stage}-{hash}");
        if c.contains_key(&key) {
            return None;
        }
        let code = Arc::new(code);
        c.insert(key, Some(code.clone()));
        Some(code)
    }

    /// The store's database has these containers (`<stage>-<hash>`).
    pub fn containers_known(&self, names: impl Iterator<Item = String>) {
        let mut c = lk(&self.containers);
        for n in names {
            c.entry(n).or_insert(None);
        }
    }

    /// Whether state blob `hash` was not seen in this run yet.
    pub fn state_new(&self, hash: [u8; 16]) -> bool {
        lk(&self.states).insert(hash)
    }
}

/// Where console shader containers come from.
#[derive(Clone)]
pub enum Containers {
    /// Files `<stage>-<hash>.bin` in a folder: a frame capture's shaders (vk-replay), tests.
    Dir(PathBuf),
    /// The shader store's database (`None`: a run without a store), and `Mem` for those the title
    /// created in this run that are not written yet.
    Store(Option<PathBuf>),
}

/// Database reads that failed (the file cannot be opened or read), since the start: the shader is
/// then translated as if it were not there.
pub static DB_ERRORS: AtomicU64 = AtomicU64::new(0);
static FIRST_DB_ERROR: std::sync::OnceLock<String> = std::sync::OnceLock::new();

pub(crate) fn db_error(e: &str) {
    DB_ERRORS.fetch_add(1, Relaxed);
    if FIRST_DB_ERROR.set(e.to_owned()).is_ok() {
        eprintln!("vkback: ERROR shader database not readable: {e} (counted; shaders are translated again)");
    }
}

/// The translator's tools and where their input and output live. Cheap to clone (jobs take one).
#[derive(Clone)]
pub struct Tools(Arc<ToolSet>);

#[derive(Clone)]
pub struct ToolSet {
    pub containers: Containers,
    /// Optional read-only legacy `source.sqlite`.
    pub legacy_source: Option<PathBuf>,
    /// The translations database of this translator key (`shaderdb::tr_path`).
    pub db: PathBuf,
    /// Optional read-only legacy `tr-<key>.sqlite` for this translator key.
    pub legacy_db: Option<PathBuf>,
    /// A folder for the tools' input and output files while they run (they are processes that
    /// read and write files); each call makes its own folder in it and removes it.
    pub scratch: PathBuf,
    pub translate_dir: PathBuf,
    pub probe: PathBuf,
    /// The GPU's compute-derivative support, as `cache_folder` keyed `db` ([`Tools::with_derivatives`];
    /// all of it unless said).
    pub derivatives: ComputeDerivatives,
    /// The GPU's PCI vendor, as `cache_folder` keyed `db` ([`Tools::with_vendor`]; `0`, not
    /// known, unless said): what translate-dir and the in-process translator are told (#261).
    pub vendor: u32,
    pub mem: Arc<Mem>,
    /// Live: the thread that writes. `None`: written by the caller (tools, the replayer).
    pub writer: Option<Arc<shaderdb::Writer>>,
    /// True in live runs with a native `translate-dir` binary so shader DXIL emission runs
    /// in-process via `boxon-vkshader` instead of spawning `translate-dir` subprocesses (#137).
    pub in_process: bool,
}

impl std::ops::Deref for Tools {
    type Target = ToolSet;
    fn deref(&self) -> &ToolSet {
        &self.0
    }
}

/// What may wait for the writer thread before writes are dropped (`shaderdb::Writer::push`):
/// about a thousand translations.
const WRITER_LIMIT: usize = 256 << 20;

/// One translation as the tools made it.
struct Made {
    meta: Vec<u8>,
    spirv: Vec<u8>,
    dxil: Option<Vec<u8>>,
}

/// `spirv_words`' check on a row without reading its SPIR-V: the length
/// (`shaderdb::Interface` says why no more). The words are checked by whoever reads them.
fn looks_whole(len: u64) -> Result<(), String> {
    if len < 20 || !len.is_multiple_of(4) {
        return Err(format!("SPIR-V of {len} bytes (cut?)"));
    }
    Ok(())
}

fn same_path(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(ca), Ok(cb)) if ca == cb)
}

fn is_script_binary(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 2];
    f.read_exact(&mut magic).is_ok() && &magic == b"#!"
}

/// The in-process translator's host settings, as translate-dir sets them for a child started
/// with `vendor` ([`super::apply_vendor_env`]).
// INVARIANT (#261): the vendor is set on every call, not once: it is the `Tools`' own value,
// and a process-wide default (not AMD) must not stand in for it.
fn init_inprocess_translator(vendor: u32) {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        boxon_vkshader::emit::set_vkback_host();
        boxon_vkshader::emit::set_early_depth(true);
    });
    boxon_vkshader::emit::set_host_vendor_amd(vendor == boxon_vkshader::emit::AMD_VENDOR_ID);
}

/// Returns the BLAKE3 digest of `boxon_vkshader::emit::translation_fingerprint()` after
/// initializing the in-process translator host settings for a GPU of PCI vendor `vendor` via
/// [`init_inprocess_translator`] and applying [`crate::shader::hw_rt_lift_wanted`].
///
/// INVARIANT (#196): In-process translation applies the exact same host settings
/// (`set_vkback_host`, `set_early_depth(true)`, `set_hw_rt_lift_override`, and the vendor, #261) as
/// `translate-dir --fingerprint` before reading `boxon_vkshader::emit::translation_fingerprint()`,
/// ensuring in-process translator keys match the subprocess `translate-dir` cache key.
pub(crate) fn in_process_translation_fingerprint(vendor: u32) -> [u8; 32] {
    init_inprocess_translator(vendor);
    boxon_vkshader::emit::set_hw_rt_lift_override(Some(crate::shader::hw_rt_lift_wanted()));
    *blake3::hash(&boxon_vkshader::emit::translation_fingerprint()).as_bytes()
}

fn stage_name(s: boxon_vkshader::HwStage) -> &'static str {
    use boxon_vkshader::HwStage;
    match s {
        HwStage::Ls => "LS",
        HwStage::Hs => "HS",
        HwStage::Es => "ES",
        HwStage::Gs => "GS",
        HwStage::Vs => "VS",
        HwStage::Ps => "PS",
        HwStage::Ms => "MS",
        HwStage::Cs => "CS",
    }
}

fn root_code(r: boxon_vkshader::RootType) -> u32 {
    use boxon_vkshader::RootType;
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn json_u8_list(v: &[u8]) -> String {
    format!("[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))
}

fn json_str(text: &str) -> String {
    format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}

fn format_meta_json(s: &boxon_vkshader::emit::HostShader, threads: Option<[u32; 3]>) -> String {
    use std::fmt::Write as _;
    let mut o = String::new();
    write!(o, "{{\"stage\":\"{}\",\"user_data\":[", stage_name(s.stage)).unwrap();
    o += &s
        .user_data
        .iter()
        .map(|u| format!("[{},{},{},{}]", u.index, u.slot, root_code(u.root), u.dword))
        .collect::<Vec<_>>()
        .join(",");
    write!(
        o,
        "],\"user_dwords\":{},\"root_cbvs\":{},\"root_srvs\":{},\"root_uavs\":{},\"root_indexed_views\":[",
        s.user_data_dwords(),
        json_u8_list(&s.root_cbvs),
        json_u8_list(&s.root_srvs),
        json_u8_list(&s.root_uavs)
    )
    .unwrap();
    o += &s
        .root_indexed_views
        .iter()
        .map(|v| {
            format!(
                "[{},{},{},{},{}]",
                v.table_slot, v.constant_slot, v.constant_dword, v.byte_offset, v.shift
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    write!(o, "],\"half_views\":[").unwrap();
    o += &s
        .half_views
        .iter()
        .map(|v| format!("[{},{}]", v.slot, v.dword))
        .collect::<Vec<_>>()
        .join(",");
    write!(o, "],\"static_samplers\":{},\"samplers\":[", s.static_samplers.len()).unwrap();
    o += &s
        .static_samplers
        .iter()
        .map(|q| {
            format!(
                "{{\"filter\":{},\"address\":[{},{},{}],\"bias\":{},\"aniso\":{},\"cmp\":{},\"border\":{},\"min_lod\":{},\"max_lod\":{}}}",
                q.filter_for_host(true),
                q.address[0],
                q.address[1],
                q.address[2],
                q.mip_lod_bias,
                q.max_anisotropy,
                q.comparison,
                q.border,
                q.min_lod,
                q.max_lod
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    o += "]";
    if let Some([x, y, z]) = threads {
        write!(o, ",\"threads\":[{x},{y},{z}]").unwrap();
    }
    if let Some(why) = s.kept_per_lane {
        write!(o, ",\"kept_per_lane\":{}", json_str(why)).unwrap();
    }
    o += "}";
    o
}

fn cs_threads(container: &[u8]) -> Option<[u32; 3]> {
    let c = boxon_vkshader::Container::parse(container).ok()?;
    let part = c.part(boxon_vkshader::FourCC::DXIL).or(c.part(boxon_vkshader::FourCC::ACCC))?;
    boxon_vkshader::native_programs(part.data).ok()?.iter().find_map(|p| match &p.io {
        boxon_vkshader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    })
}

fn translate_in_process(stage: &str, hash: &str, dir: &Path, container: &[u8], vendor: u32) -> Result<PathBuf, String> {
    init_inprocess_translator(vendor);
    boxon_vkshader::emit::set_hw_rt_lift_override(Some(crate::shader::hw_rt_lift_wanted()));
    let res = std::panic::catch_unwind(|| boxon_vkshader::emit::translate(container));
    let hs = match res {
        Ok(Ok(hs)) => hs,
        Ok(Err(e)) => return Err(format!("boxon-vkshader failed on {stage}-{hash}.bin: {e:?}")),
        Err(p) => {
            let msg = p
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| p.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("panic");
            return Err(format!("boxon-vkshader panicked on {stage}-{hash}.bin: {msg}"));
        }
    };
    let sname = stage_name(hs.stage);
    let out_dir = dir.join("out").join(sname);
    std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let threads = if hs.stage == boxon_vkshader::HwStage::Cs { cs_threads(container) } else { None };
    let meta = format_meta_json(&hs, threads);
    std::fs::write(out_dir.join(format!("{hash}.dxil")), &hs.dxil).map_err(|e| e.to_string())?;
    std::fs::write(out_dir.join(format!("{hash}.meta.json")), meta).map_err(|e| e.to_string())?;
    Ok(out_dir)
}

fn read_legacy<T>(path: Option<&PathBuf>, kind: Kind, f: impl FnOnce(&shaderdb::Db) -> Result<T, String>) -> Option<T> {
    let p = path.filter(|p| p.is_file())?;
    match shaderdb::with_readonly(p, kind, f) {
        Ok(v) => Some(v),
        Err(e) => {
            db_error(&e);
            None
        }
    }
}

fn preload_db(d: &shaderdb::Db, tool: &str, rows: &mut FxMap<String, Vec<u8>>, rect: &mut FxMap<String, Arc<Vec<u32>>>) -> Result<(), String> {
    d.interfaces(|hash, base, row| {
        if looks_whole(row.spirv_len).is_ok() {
            rows.insert(if base == 0 { hash.to_owned() } else { format!("{hash}.b{base}") }, row.meta);
        }
    })?;
    for (vs, ps, b) in d.rect_stages(tool)? {
        // A stage that is not SPIR-V is left out: `rect_gs` finds it, counts it and makes it again.
        if let Ok(w) = spirv_words(&b) {
            rect.insert(format!("{vs}-{ps}"), Arc::new(w));
        }
    }
    Ok(())
}

impl Tools {
    /// For a tool or the replayer: reads and writes on the caller's threads.
    pub fn offline(containers: Containers, db: PathBuf, translate_dir: PathBuf, probe: PathBuf) -> Tools {
        let scratch = db.with_file_name("tmp");
        Tools(Arc::new(ToolSet { containers, legacy_source: None, db, legacy_db: None, scratch, translate_dir, probe, derivatives: ComputeDerivatives::ALL, vendor: 0, mem: Arc::default(), writer: None, in_process: false }))
    }

    /// For the live renderer: containers from the store's database `source` (`None`: no store)
    /// and memory, writes through a writer thread started here.
    pub fn live(source: Option<PathBuf>, db: PathBuf, translate_dir: PathBuf, probe: PathBuf) -> Tools {
        let mem: Arc<Mem> = Arc::default();
        let m2 = mem.clone();
        let writer = shaderdb::Writer::start(Some(db.clone()), source.clone(), WRITER_LIMIT, Box::new(move |w| m2.written(w)));
        let scratch = db.with_file_name("tmp");
        let in_process = !is_script_binary(&translate_dir);
        if in_process {
            // Sets the translator's process-wide host settings; the vendor is the `Tools`' own,
            // set again before each translation (`translate_in_process`).
            let _fp = in_process_translation_fingerprint(0);
        }
        Tools(Arc::new(ToolSet { containers: Containers::Store(source), legacy_source: None, db, legacy_db: None, scratch, translate_dir, probe, derivatives: ComputeDerivatives::ALL, vendor: 0, mem, writer: Some(writer), in_process }))
    }

    /// Translates for a GPU with `host` of `VK_KHR_compute_shader_derivatives`
    /// (`shader::derivative_args`). `host` is the value `db`'s `cache_folder` key was made with.
    pub fn with_derivatives(self, host: ComputeDerivatives) -> Tools {
        let mut inner = (*self.0).clone();
        inner.derivatives = host;
        Tools(Arc::new(inner))
    }

    /// Translates for a GPU of PCI vendor `vendor` (`0x1002`: AMD; `0`: not known, so not AMD),
    /// the value `db`'s `cache_folder` key was made with: translate-dir children are told it
    /// (`shader::apply_vendor_env`) and the in-process translator is set to it (#261).
    pub fn with_vendor(self, vendor: u32) -> Tools {
        let mut inner = (*self.0).clone();
        inner.vendor = vendor;
        Tools(Arc::new(inner))
    }

    /// Attaches optional read-only legacy fallback databases (`source.sqlite` and `tr-<key>.sqlite`).
    /// All writes continue going exclusively to the primary store/db.
    pub fn with_legacy(self, legacy_source: Option<PathBuf>, legacy_db: Option<PathBuf>) -> Tools {
        let mut inner = (*self.0).clone();
        inner.legacy_source = match &inner.containers {
            Containers::Store(Some(primary)) => legacy_source.filter(|p| p.is_file() && !same_path(p, primary)),
            _ => None,
        };
        inner.legacy_db = legacy_db.filter(|p| p.is_file() && !same_path(p, &inner.db));
        Tools(Arc::new(inner))
    }

    /// The tool binaries a live run cannot do without, each with why: `translate-dir` and
    /// `dxil-probe` (no shader translates), and `rect-gs` beside translate-dir: without
    /// it every rectangle list quietly draws as triangles, the half-square grid over the screen
    /// (2026-11-27, faces f1: a copied translate-dir without rect-gs). Empty when all are there.
    pub fn missing(&self) -> Vec<String> {
        let rect = self.translate_dir.with_file_name(format!("rect-gs{}", std::env::consts::EXE_SUFFIX));
        [(&self.translate_dir, "translate-dir (no shader translates)"), (&self.probe, "dxil-probe (no shader translates)"), (&rect, "rect-gs beside translate-dir (rectangle lists would draw as triangles: the half-square grid; copy rect-gs with translate-dir)")]
            .into_iter()
            .filter(|(p, _)| !p.is_file())
            .map(|(p, why)| format!("{} missing: {why}", p.display()))
            .collect()
    }

    /// A new folder of this call's own in the scratch folder: two threads may make one shader,
    /// and a folder a killed run left must not be read as this call's output.
    fn scratch_new(&self, what: &str) -> Result<PathBuf, String> {
        static N: AtomicU64 = AtomicU64::new(0);
        let d = self.scratch.join(format!("{}-{}-{what}", std::process::id(), N.fetch_add(1, Relaxed)));
        std::fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
        Ok(d)
    }

    /// Removes the scratch folders of processes that are gone (a killed run's): how many.
    pub fn sweep_scratch(&self) -> usize {
        let mut n = 0;
        for e in std::fs::read_dir(&self.scratch).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let pid = name.split('-').next().and_then(|p| p.parse::<u32>().ok());
            if pid.is_some_and(|p| !pid_alive(p)) && std::fs::remove_dir_all(e.path()).is_ok() {
                n += 1;
            }
        }
        n
    }

    fn path_of(&self, kind: Kind) -> Option<&Path> {
        match (kind, &self.containers) {
            (Kind::Translations, _) => Some(&self.db),
            (Kind::Source, Containers::Store(Some(p))) => Some(p),
            (Kind::Source, _) => None,
        }
    }

    /// Writes `batch` on this thread, a transaction per database.
    fn write_now(&self, batch: &[Write]) -> Result<(), String> {
        for kind in [Kind::Source, Kind::Translations] {
            let part: Vec<&Write> = batch.iter().filter(|w| w.kind() == kind).collect();
            if part.is_empty() {
                continue;
            }
            let path = self.path_of(kind).ok_or_else(|| format!("no {kind:?} database"))?;
            shaderdb::with(path, kind, |d| d.write(part.iter().copied()))?;
        }
        Ok(())
    }

    /// Writes `w`: handed to the writer thread (live; dropped and counted there when it is
    /// behind), else written here.
    pub fn store(&self, w: Write) -> Result<(), String> {
        match &self.writer {
            Some(writer) => {
                writer.push(w);
                Ok(())
            }
            None => self.write_now(std::slice::from_ref(&w)),
        }
    }

    /// A shader's container. Live: from memory, else a database read (primary, then read-only
    /// legacy store): on a translation thread.
    pub fn container(&self, stage: &str, hash: &str) -> Result<Arc<Vec<u8>>, String> {
        let name = format!("{stage}-{hash}");
        match &self.containers {
            Containers::Dir(d) => {
                let p = d.join(format!("{name}.bin"));
                std::fs::read(&p).map(Arc::new).map_err(|e| format!("{}: {e}", p.display()))
            }
            Containers::Store(source) => {
                if let Some(Some(c)) = lk(&self.mem.containers).get(&name).cloned() {
                    return Ok(c);
                }
                let source = source.as_ref().ok_or_else(|| format!("container {name} not in memory and the run has no store"))?;
                if (source.is_file() || self.legacy_source.is_none())
                    && let Some(code) = shaderdb::with(source, Kind::Source, |d| d.container(stage, hash))? {
                        return Ok(Arc::new(code));
                    }
                if let Some(Some(code)) = read_legacy(self.legacy_source.as_ref(), Kind::Source, |d| d.container(stage, hash)) {
                    return Ok(Arc::new(code));
                }
                Err(format!("container {name} not in {}", source.display()))
            }
        }
    }

    /// Whether the shader's container can be had yet (live: the title's are hashed on a thread of
    /// their own, `live::container_queue`). Live this asks memory only.
    pub fn container_written(&self, stage: &str, hash: &str) -> bool {
        match &self.containers {
            Containers::Dir(d) => d.join(format!("{stage}-{hash}.bin")).exists(),
            Containers::Store(_) => lk(&self.mem.containers).contains_key(&format!("{stage}-{hash}")),
        }
    }

    fn keep(&self, key: String, t: Translated) -> Arc<Translated> {
        let t = Arc::new(t);
        lk(&self.mem.shaders).insert(key, t.clone());
        t
    }

    /// The interface of a translated shader (`spirv` empty), if memory has it: no file or database
    /// is read (the renderer's lookup). `None`: `obtain` on a translation thread brings it.
    pub fn ready(&self, stage: &str, hash: &str) -> Option<Arc<Translated>> {
        let key = stem(stage, hash);
        if let Some(t) = lk(&self.mem.shaders).get(&key) {
            return Some(t.clone());
        }
        let meta = lk(&self.mem.raw).remove(&key)?;
        // A row read at the start. One that does not parse, or a vertex shader's without its
        // signature, is left to `obtain`, which reads it again, counts it and makes it anew.
        let t = parse(stage, &meta).ok().filter(|t| !has_inputs(stage) || t.inputs.is_some())?;
        Some(self.keep(key, t))
    }

    /// Reads every translation's interface row and every rectangle geometry stage into memory, so
    /// `ready` and `rect_ready` answer for all of them without a job each (live and `vk-store warm`,
    /// once at the start): how many interfaces. Preloads legacy `db` before primary `db` so primary
    /// entries override legacy.
    ///
    /// // INVARIANT: Preload opens an existing primary DB strictly read-only (`with_readonly`) so
    /// // `vk-store warm` and live startup never acquire `READ_WRITE | CREATE` / WAL write locks,
    /// // propagate `Err` if an existing DB cannot be read (never silently reporting `0` cached),
    /// // and skip opening `!self.db.is_file()` so preload never creates an empty DB file.
    pub fn preload(&self) -> Result<usize, String> {
        let mut rows: FxMap<String, Vec<u8>> = FxMap::default();
        let mut rect_map: FxMap<String, Arc<Vec<u32>>> = FxMap::default();
        let tool = self.rect_tool();
        if let Some(legacy) = self.legacy_db.as_ref().filter(|p| p.is_file())
            && let Err(e) = shaderdb::with_readonly(legacy, Kind::Translations, |d| preload_db(d, tool, &mut rows, &mut rect_map)) {
                db_error(&e);
            }
        if self.db.is_file() {
            shaderdb::with_readonly(&self.db, Kind::Translations, |d| preload_db(d, tool, &mut rows, &mut rect_map))?;
        }
        lk(&self.mem.rect).extend(rect_map);
        let n = rows.len();
        lk(&self.mem.raw).extend(rows);
        self.mem.preloaded.store(n as u64, Relaxed);
        Ok(n)
    }

    /// A database row as an interface. `Err`: it is not what `make` writes.
    // reason: reads a database row through the shader tools `self`; it is not a `From`-style constructor.
    #[allow(clippy::wrong_self_convention)]
    fn from_row(&self, stage: &str, hash: &str, row: &shaderdb::Interface) -> Result<Translated, String> {
        looks_whole(row.spirv_len)?;
        let mut t = parse(stage, &row.meta)?;
        if has_inputs(stage) && t.inputs.is_none() {
            // A row without the signature (none is written so; the import adds it): from the container.
            t.inputs = Some(crate::fmt::input_signature(&self.container(stage, hash)?));
        }
        Ok(t)
    }

    /// Removes an unusable entry (counted), so it is made again.
    fn forget(&self, stage: &str, hash: &str, why: &str) {
        count_remade(hash, why);
        lk(&self.mem.shaders).remove(&stem(stage, hash));
        if let Err(e) = self.store(Write::ForgetShader { hash: hash.to_owned(), base: push_base_of(stage) }) {
            db_error(&e);
        }
    }

    /// Checks primary `db` then read-only `legacy_db` for a cached interface row.
    /// Returns `(Some(t), None)` on hit, or `(None, Some(why))` if an existing entry was unusable.
    fn lookup_cached(&self, stage: &str, hash: &str) -> (Option<Translated>, Option<String>) {
        let base = push_base_of(stage);
        if self.db.is_file() || self.legacy_db.is_none() {
            match shaderdb::with(&self.db, Kind::Translations, |d| d.interface(hash, base)) {
                Ok(Some(row)) => match self.from_row(stage, hash, &row) {
                    Ok(t) => return (Some(t), None),
                    Err(why) => {
                        self.forget(stage, hash, &why);
                        return (None, Some(why));
                    }
                },
                Ok(None) => {}
                // Deliberate: a database that cannot be read costs the translation, not the shader.
                Err(e) => db_error(&e),
            }
        }
        let key = stem(stage, hash);
        if !lk(&self.mem.bad_legacy).contains(&key)
            && let Some(Some(row)) = read_legacy(self.legacy_db.as_ref(), Kind::Translations, |d| d.interface(hash, base)) {
                match self.from_row(stage, hash, &row) {
                    Ok(t) => return (Some(t), None),
                    Err(why) => {
                        count_remade(hash, &why);
                        lk(&self.mem.bad_legacy).insert(key);
                        return (None, Some(why));
                    }
                }
            }
        (None, None)
    }

    /// The shader's interface: from memory, else from the database (primary, then read-only
    /// legacy), else translated now (and written to primary). Reads the database and runs the
    /// tools: on a translation thread (xlate.rs), or in a tool. An entry that is there and cannot
    /// be used is removed (primary) or ignored (legacy), counted (`CACHE_REMADE`) and made again
    /// once, here.
    pub fn obtain(&self, stage: &str, hash: &str) -> Result<Arc<Translated>, String> {
        if let Some(t) = self.ready(stage, hash) {
            return Ok(t);
        }
        let (hit, unusable) = self.lookup_cached(stage, hash);
        if let Some(t) = hit {
            self.mem.looked_up.fetch_add(1, Relaxed);
            return Ok(self.keep(stem(stage, hash), t));
        }
        let said = |e: String| match &unusable {
            Some(why) => format!("cache entry unusable ({why}); making it again failed: {e}"),
            None => e,
        };
        let made = self.make(stage, hash).map_err(&said)?;
        let t = parse(stage, &made.meta).map_err(&said)?;
        let spirv = Arc::new(made.spirv);
        let key = stem(stage, hash);
        if self.writer.is_some() {
            // Until the writer has committed the row, a maker reads the SPIR-V here.
            lk(&self.mem.code).insert(key.clone(), spirv.clone());
        }
        self.store(Write::Shader { hash: hash.to_owned(), base: push_base_of(stage), meta: made.meta, spirv, dxil: made.dxil }).map_err(&said)?;
        self.mem.made.fetch_add(1, Relaxed);
        Ok(self.keep(key, t))
    }

    /// A translated shader's SPIR-V: from memory while its row is not committed, else read from
    /// the database (primary, then read-only legacy), on the caller's thread: a pipeline maker's
    /// (pipejob.rs), never the renderer's. SPIR-V that is not whole is an error; its row is
    /// removed (primary) or ignored (legacy) and counted, so the shader is translated again at its
    /// next need.
    pub fn code(&self, stage: &str, hash: &str) -> Result<Vec<u32>, String> {
        let key = stem(stage, hash);
        let kept = lk(&self.mem.code).get(&key).cloned();
        if let Some(c) = kept {
            self.mem.code_mem.fetch_add(1, Relaxed);
            return spirv_words(&c);
        }
        let base = push_base_of(stage);
        if (self.db.is_file() || self.legacy_db.is_none())
            && let Some(b) = shaderdb::with(&self.db, Kind::Translations, |d| d.spirv(hash, base))? {
                return match spirv_words(&b) {
                    Ok(w) => {
                        self.mem.code_db.fetch_add(1, Relaxed);
                        Ok(w)
                    }
                    Err(why) => {
                        self.forget(stage, hash, &why);
                        Err(format!("{hash}: {why} (removed from the shader database)"))
                    }
                };
            }
        if !lk(&self.mem.bad_legacy).contains(&key)
            && let Some(Some(b)) = read_legacy(self.legacy_db.as_ref(), Kind::Translations, |d| d.spirv(hash, base)) {
                return match spirv_words(&b) {
                    Ok(w) => {
                        self.mem.code_db.fetch_add(1, Relaxed);
                        Ok(w)
                    }
                    Err(why) => {
                        count_remade(hash, &why);
                        lk(&self.mem.bad_legacy).insert(key.clone());
                        lk(&self.mem.shaders).remove(&key);
                        Err(format!("{hash}: {why} (ignored in legacy shader database)"))
                    }
                };
            }
        lk(&self.mem.shaders).remove(&key);
        Err(format!("{hash}: not in the shader database {}", self.db.display()))
    }

    /// The shader with its SPIR-V (the replayer and tools; live only for the mesh debug patch).
    pub fn translate(&self, stage: &str, hash: &str) -> Result<Translated, String> {
        let mut t = (*self.obtain(stage, hash)?).clone();
        t.spirv = match self.code(stage, hash) {
            Ok(w) => w,
            // Its row was unusable and is gone: made again once.
            Err(why) => {
                t = (*self.obtain(stage, hash).map_err(|e| format!("cache entry unusable ({why}); making it again failed: {e}"))?).clone();
                self.code(stage, hash).map_err(|e| format!("cache entry unusable ({why}) and again after it was made anew: {e}"))?
            }
        };
        Ok(t)
    }

    /// Whether the shader's cached entry can be used: checks preloaded in-memory interfaces first
    /// (`ready`), falling back to the database (`lookup_cached`, where an unusable entry is removed
    /// and counted via `CACHE_REMADE` so the caller makes it again). Used by `vk-store warm` /
    /// `prepare`.
    pub fn usable(&self, stage: &str, hash: &str) -> bool {
        // INVARIANT: Consult preloaded `ready()` before `lookup_cached()` so `vk-store warm`
        // resolves cached shaders in memory after a single read-only `preload()` scan instead of
        // issuing per-shader `READ_WRITE` SQLite queries.
        if self.ready(stage, hash).is_some() {
            return true;
        }
        self.lookup_cached(stage, hash).0.is_some()
    }

    /// Translates many shaders at once: translate-dir over a folder (parallel), then dxil-probe in
    /// threads; written by this process, some shaders a transaction, so another process's writes
    /// get their turn and a kill loses little. How many were made.
    pub fn prepare(&self, wanted: &[(String, String)]) -> usize {
        self.prepare_with_progress(wanted, &|_| {})
    }

    pub fn prepare_with_progress(
        &self,
        wanted: &[(String, String)],
        on_progress: &(dyn Fn(usize) + Sync),
    ) -> usize {
        // Not there, or there and unusable (made again, counted: `usable`).
        let todo: Vec<&(String, String)> = wanted.iter().filter(|(st, h)| !self.usable(st, h)).collect();
        if todo.is_empty() {
            return 0;
        }
        let mut total_ok = 0usize;
        for chunk in todo.chunks(512) {
            let Ok(dir) = self.scratch_new("batch") else { return total_ok };
            let (tin, tout) = (dir.join("in"), dir.join("out"));
            std::fs::create_dir_all(&tin).unwrap();
            let mut stage_of: FxMap<&str, &str> = FxMap::default();
            for (stage, hash) in chunk {
                if let Ok(c) = self.container(stage, hash)
                    && std::fs::write(tin.join(format!("{stage}-{hash}.bin")), &*c).is_ok() {
                        stage_of.insert(hash, stage);
                    }
            }
            let mut cmd = Command::new(&self.translate_dir);
            cmd.arg(&tin).arg(&tout);
            super::apply_rt_env(&mut cmd);
            super::apply_vendor_env(&mut cmd, self.vendor);
            let _ = cmd.output();
            // (dir, hash) of every translated shader
            let mut found = vec![];
            for d in std::fs::read_dir(&tout).into_iter().flatten().flatten() {
                for f in std::fs::read_dir(d.path()).into_iter().flatten().flatten() {
                    if let Some(h) = f.file_name().to_string_lossy().strip_suffix(".dxil") {
                        found.push((d.path(), h.to_owned()));
                    }
                }
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            let ok = std::sync::atomic::AtomicUsize::new(0);
            let waiting: Mutex<Vec<Write>> = Mutex::new(vec![]);
            let write = |batch: Vec<Write>| match self.write_now(&batch) {
                Ok(()) => {
                    let n = batch.len();
                    ok.fetch_add(n, Relaxed);
                    on_progress(n);
                }
                Err(e) => db_error(&e),
            };
            std::thread::scope(|sc| {
                for _ in 0..8 {
                    sc.spawn(|| loop {
                        let i = next.fetch_add(1, Relaxed);
                        let Some((d, hash)) = found.get(i) else { break };
                        let Some(stage) = stage_of.get(hash.as_str()) else { continue };
                        let Ok(raw) = std::fs::read(d.join(format!("{hash}.meta.json"))) else { continue };
                        let Ok(meta) = serde_json::from_slice::<serde_json::Value>(&raw) else { continue };
                        let Ok(container) = std::fs::read(tin.join(format!("{stage}-{hash}.bin"))) else { continue };
                        // The base as translate-dir's folder names the stage (the batch always did).
                        let base = push_base_of(&d.file_name().unwrap().to_string_lossy());
                        let spv = dir.join(format!("{hash}.b{base}.spv"));
                        let made = self.probe_one((stage, hash, base), d, meta, &container, &spv);
                        let _ = std::fs::remove_file(&spv);
                        let Ok(made) = made else { continue };
                        let batch = {
                            let mut w = lk(&waiting);
                            w.push(Write::Shader { hash: hash.clone(), base, meta: made.meta, spirv: Arc::new(made.spirv), dxil: made.dxil });
                            if w.len() >= 16 { std::mem::take(&mut *w) } else { vec![] }
                        };
                        if !batch.is_empty() {
                            write(batch);
                        }
                    });
                }
            });
            let rest = std::mem::take(&mut *lk(&waiting));
            if !rest.is_empty() {
                write(rest);
            }
            let _ = std::fs::remove_dir_all(&dir);
            total_ok += ok.load(Relaxed);
        }
        total_ok
    }

    /// Translates the shader: translate-dir, then dxil-probe, in a scratch folder of this call.
    fn make(&self, stage: &str, hash: &str) -> Result<Made, String> {
        let dir = self.scratch_new(hash)?;
        let r = self.make_in(stage, hash, &dir);
        let _ = std::fs::remove_dir_all(&dir);
        r
    }

    /// translate-dir over the one container in `dir`: the folder its output has the shader in.
    fn translate_one(&self, stage: &str, hash: &str, dir: &Path, container: &[u8]) -> Result<PathBuf, String> {
        if self.in_process {
            return translate_in_process(stage, hash, dir, container, self.vendor);
        }
        let (tmp_in, tmp_out) = (dir.join("in"), dir.join("out"));
        std::fs::create_dir_all(&tmp_in).map_err(|e| e.to_string())?;
        let name = format!("{stage}-{hash}.bin");
        std::fs::write(tmp_in.join(&name), container).map_err(|e| format!("{}: {e}", tmp_in.display()))?;
        let mut cmd = Command::new(&self.translate_dir);
        cmd.arg(&tmp_in).arg(&tmp_out);
        super::apply_rt_env(&mut cmd);
        super::apply_vendor_env(&mut cmd, self.vendor);
        let o = cmd.output().map_err(|e| e.to_string())?;
        if !o.status.success() {
            return Err(format!("translate-dir: {}", String::from_utf8_lossy(&o.stderr)));
        }
        let mut found = None;
        for d in std::fs::read_dir(&tmp_out).map_err(|e| e.to_string())?.flatten() {
            if d.path().join(format!("{hash}.dxil")).exists() {
                found = Some(d.path());
            }
        }
        found.ok_or_else(|| format!("boxon-vkshader failed on {name}: {}", std::fs::read_to_string(tmp_out.join("failures.tsv")).unwrap_or_default()))
    }

    fn make_in(&self, stage: &str, hash: &str, dir: &Path) -> Result<Made, String> {
        let container = self.container(stage, hash)?;
        let out = self.translate_one(stage, hash, dir, &container)?;
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(out.join(format!("{hash}.meta.json"))).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        self.probe_one((stage, hash, push_base_of(stage)), &out, meta, &container, &dir.join("out.spv"))
    }

    /// dxil-probe over the shader translate-dir left in `dir`, writing `spv`: the entry as it is
    /// kept. The meta is translate-dir's with the probe's wave sizes and, for a vertex shader, its
    /// container's input signature.
    fn probe_one(&self, (stage, hash, base): (&str, &str, u32), dir: &Path, mut meta: serde_json::Value, container: &[u8], spv: &Path) -> Result<Made, String> {
        let (dwords, roots) = interface(&meta)?;
        let root_arg = roots.iter().map(|(c, s)| format!("{c}:{s}")).collect::<Vec<_>>().join(",");
        let dxil = dir.join(format!("{hash}.dxil"));
        let mut cmd = Command::new(&self.probe);
        cmd.arg(&dxil).arg(spv).arg("--push-base").arg(base.to_string()).arg("--user-dwords").arg(dwords.to_string());
        cmd.args(crate::shader::derivative_args(self.derivatives));
        if !root_arg.is_empty() {
            cmd.arg("--root").arg(&root_arg);
        }
        let said = cmd.output().map_err(|e| e.to_string()).map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
        let out = match said {
            Ok(out) if out.contains("\"status\":\"ok\"") => out,
            other => return Err(format!("dxil-spirv: {}", other.unwrap_or_else(|e| e))),
        };
        if let Some(w) = Waves::from_probe(&out) {
            w.keep_in_meta(&mut meta);
        }
        if has_inputs(stage) {
            meta["vs_inputs"] = serde_json::json!(crate::fmt::input_signature(container));
        }
        let spirv = std::fs::read(spv).map_err(|e| format!("dxil-spirv: {}: {e}", spv.display()))?;
        spirv_words(&spirv).map_err(|e| format!("dxil-spirv: {e}"))?;
        // The DXIL too (the rectangle geometry stage reads it, `dxil`; else a second translate-dir
        // run per shader). Without it the shader still counts: `dxil` makes it again.
        Ok(Made { meta: serde_json::to_vec(&meta).unwrap(), spirv, dxil: std::fs::read(&dxil).ok() })
    }

    /// For the periodic line: where the run's shaders came from and what is not written yet.
    pub fn report(&self) -> String {
        let m = &self.mem;
        let (unwritten, containers) = (lk(&m.code).len(), lk(&m.containers).values().filter(|c| c.is_some()).count());
        let errors = match (DB_ERRORS.load(Relaxed), FIRST_DB_ERROR.get()) {
            (0, _) => String::new(),
            (n, first) => format!("; database reads failed {n} (first: {})", first.map_or("?", String::as_str)),
        };
        format!(
            "shader db {}: {} interfaces read at the start, {} looked up, {} shaders translated in this run; makers read SPIR-V {} from the database, {} from memory; not written yet {unwritten} shaders, {containers} containers{errors}; {}",
            self.db.file_name().unwrap_or_default().to_string_lossy(),
            m.preloaded.load(Relaxed),
            m.looked_up.load(Relaxed),
            m.made.load(Relaxed),
            m.code_db.load(Relaxed),
            m.code_mem.load(Relaxed),
            self.writer.as_ref().map_or_else(|| "written in place".into(), |w| w.report())
        )
    }
}

impl Tools {
    /// The DXIL boxon-vkshader makes of console shader `hash` (stage `stage`): kept in the
    /// database (primary, then read-only legacy) when the shader was translated, else made again
    /// from its container.
    fn dxil(&self, stage: &str, hash: &str) -> Result<Vec<u8>, String> {
        if self.db.is_file() || self.legacy_db.is_none() {
            match shaderdb::with(&self.db, Kind::Translations, |d| d.dxil(hash)) {
                Ok(Some(d)) => return Ok(d),
                Ok(None) => {}
                Err(e) => db_error(&e),
            }
        }
        if let Some(Some(d)) = read_legacy(self.legacy_db.as_ref(), Kind::Translations, |d| d.dxil(hash)) {
            return Ok(d);
        }
        let dir = self.scratch_new(&format!("dxil-{hash}"))?;
        let r = self.container(stage, hash).and_then(|c| self.translate_one(stage, hash, &dir, &c)).and_then(|out| std::fs::read(out.join(format!("{hash}.dxil"))).map_err(|e| e.to_string()));
        let _ = std::fs::remove_dir_all(&dir);
        let dxil = r.map_err(|e| format!("translate-dir made no DXIL of {stage}-{hash}: {e}"))?;
        if let Err(e) = self.store(Write::Dxil { hash: hash.to_owned(), dxil: dxil.clone() }) {
            db_error(&e);
        }
        Ok(dxil)
    }

    /// The build of the `rect-gs` tool (BLAKE3 of the binary, as `tools_fingerprint` keys the
    /// shader cache): part of a rectangle geometry stage's key, so a changed `rect_list_gs` is not
    /// hidden by stages an older tool made.
    pub(super) fn rect_tool(&self) -> &'static str {
        static TOOL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        TOOL.get_or_init(|| {
            let p = self.translate_dir.with_file_name(format!("rect-gs{}", std::env::consts::EXE_SUFFIX));
            std::fs::read(p).map_or_else(|_| "unknown".into(), |b| blake3::hash(&b).to_hex()[..16].to_owned())
        })
    }

    /// The rectangle-list geometry stage of vertex shader `vs` with pixel shader `ps`, if memory
    /// has it (the renderer's lookup: nothing is read). `None`: `rect_gs` brings it.
    pub fn rect_ready(&self, vs: &str, ps: Option<&str>) -> Option<Arc<Vec<u32>>> {
        lk(&self.mem.rect).get(&format!("{vs}-{}", ps.unwrap_or("none"))).cloned()
    }

    /// The geometry stage boxon-gpu-vk gives a pipeline made for rectangle lists (topology type 19,
    /// pipeline/host.rs `rect_gs`): boxon-vkshader's `rect_list_gs` over the translated vertex and
    /// pixel shaders' DXIL (the `rect-gs` tool beside translate-dir), through dxil-spirv like any
    /// stage. It completes each rectangle from the three vertices the vertex shader made, for
    /// every kind of draw. From memory, else the database (primary, then read-only legacy), else
    /// made (both shaders must be translated first): on a translation thread.
    pub fn rect_gs(&self, vs: (&str, &str), ps: Option<(&str, &str)>) -> Result<Arc<Vec<u32>>, String> {
        let psn = ps.map_or("none", |p| p.1);
        if let Some(c) = self.rect_ready(vs.1, ps.map(|p| p.1)) {
            return Ok(c);
        }
        let key = format!("{}-{psn}", vs.1);
        let keep = |words: Vec<u32>| {
            let c = Arc::new(words);
            lk(&self.mem.rect).insert(key.clone(), c.clone());
            c
        };
        let tool = self.rect_tool();
        let mut primary_unusable = false;
        if self.db.is_file() || self.legacy_db.is_none() {
            match shaderdb::with(&self.db, Kind::Translations, |d| d.rect_gs(tool, vs.1, psn)) {
                Ok(Some(b)) => match spirv_words(&b) {
                    Ok(w) => return Ok(keep(w)),
                    Err(why) => {
                        count_remade(&key, &why);
                        if let Err(e) = self.store(Write::ForgetRectGs { tool: tool.to_owned(), vs: vs.1.to_owned(), ps: psn.to_owned() }) {
                            db_error(&e);
                        }
                        primary_unusable = true;
                    }
                },
                Ok(None) => {}
                Err(e) => db_error(&e),
            }
        }
        let legacy_key = format!("rectgs:{key}");
        if !primary_unusable && !lk(&self.mem.bad_legacy).contains(&legacy_key)
            && let Some(Some(b)) = read_legacy(self.legacy_db.as_ref(), Kind::Translations, |d| d.rect_gs(tool, vs.1, psn)) {
                match spirv_words(&b) {
                    Ok(w) => return Ok(keep(w)),
                    Err(why) => {
                        count_remade(&key, &why);
                        lk(&self.mem.bad_legacy).insert(legacy_key);
                    }
                }
            }
        let dir = self.scratch_new(&format!("rectgs-{key}"))?;
        let r = self.rect_make(vs, ps, &dir);
        let _ = std::fs::remove_dir_all(&dir);
        let bytes = r?;
        let words = spirv_words(&bytes).map_err(|e| format!("dxil-spirv (rect gs): {e}"))?;
        // Kept in memory for the run either way; the row is for later runs.
        if let Err(e) = self.store(Write::RectGs { tool: tool.to_owned(), vs: vs.1.to_owned(), ps: psn.to_owned(), spirv: Arc::new(bytes) }) {
            db_error(&e);
        }
        Ok(keep(words))
    }

    fn rect_make(&self, vs: (&str, &str), ps: Option<(&str, &str)>, dir: &Path) -> Result<Vec<u8>, String> {
        let put = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).map(|_| p).map_err(|e| e.to_string())
        };
        let vs_dxil = put("vs.dxil", &self.dxil(vs.0, vs.1)?)?;
        let ps_dxil = match ps {
            Some((st, h)) => put("ps.dxil", &self.dxil(st, h)?)?.display().to_string(),
            None => "-".into(),
        };
        let gs_dxil = dir.join("gs.dxil");
        let tool = self.translate_dir.with_file_name(format!("rect-gs{}", std::env::consts::EXE_SUFFIX));
        let o = Command::new(&tool).arg(&vs_dxil).arg(&ps_dxil).arg(&gs_dxil).output().map_err(|e| format!("{}: {e}", tool.display()))?;
        if !o.status.success() {
            return Err(format!("rect-gs: {}", String::from_utf8_lossy(&o.stderr).trim()));
        }
        let spv = dir.join("gs.spv");
        let o = Command::new(&self.probe).arg(&gs_dxil).arg(&spv).arg("--push-base").arg("0").arg("--user-dwords").arg("0").args(crate::shader::derivative_args(self.derivatives)).output().map_err(|e| e.to_string())?;
        let said = String::from_utf8_lossy(&o.stdout);
        if !said.contains("\"status\":\"ok\"") {
            return Err(format!("dxil-spirv (rect gs): {said}"));
        }
        std::fs::read(&spv).map_err(|e| e.to_string())
    }
}

fn pid_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ACCESS_DENIED};
        use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
        const STILL_ACTIVE: u32 = 259;
        let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if h.is_null() {
            return unsafe { GetLastError() } == ERROR_ACCESS_DENIED;
        }
        let mut code = 0u32;
        let ok = unsafe { GetExitCodeProcess(h, &mut code) };
        unsafe { CloseHandle(h) };
        ok != 0 && code == STILL_ACTIVE
    }
}

#[cfg(test)]
mod inprocess_tests {
    use super::*;

    #[test]
    fn is_script_binary_distinguishes_shebang_from_elf() {
        let dir = std::env::temp_dir().join(format!("vkback-inproc-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("mock-translate");
        let elf = dir.join("real-translate");
        std::fs::write(&script, b"#!/bin/sh\necho ok\n").unwrap();
        std::fs::write(&elf, b"\x7fELF\x02\x01\x01").unwrap();
        assert!(is_script_binary(&script));
        assert!(!is_script_binary(&elf));
        assert!(!is_script_binary(&dir.join("missing")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The tests that set the in-process translator's vendor (process-wide in boxon-vkshader).
    static VENDOR_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn translate_in_process_returns_err_on_corrupt_container() {
        let _g = VENDOR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("vkback-inproc-err-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let err = translate_in_process("compute", "deadbeef", &dir, b"not a valid xbox container", 0)
            .expect_err("corrupt bytes must error cleanly");
        assert!(err.contains("boxon-vkshader failed"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn in_process_translation_fingerprint_is_deterministic() {
        let _g = VENDOR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let a = in_process_translation_fingerprint(0);
        let b = in_process_translation_fingerprint(0);
        assert_ne!(a, [0u8; 32]);
        assert_eq!(a, b);
    }

    /// INVARIANT (#261): the in-process translator is set to the `Tools`' vendor on every call
    /// (as translate-dir is told it), and without `F16STEP` the vendor leaves the key alone.
    #[test]
    fn the_in_process_translator_takes_the_tools_vendor() {
        use boxon_vkshader::emit::{host_vendor_amd, AMD_VENDOR_ID};
        let _g = VENDOR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let amd = in_process_translation_fingerprint(AMD_VENDOR_ID);
        assert!(host_vendor_amd());
        let nvidia = in_process_translation_fingerprint(0x10de);
        assert!(!host_vendor_amd());
        // `1 << 16`: boxon-vkshader's `bitcode::opt::F16STEP` (not public); unset in tests.
        if boxon_vkshader::emit::shader_opt() & (1 << 16) == 0 {
            assert_eq!(amd, nvidia, "the default key moved with the vendor");
        }
        let dir = std::env::temp_dir().join(format!("vkback-inproc-vendor-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let _ = translate_in_process("compute", "deadbeef", &dir, b"not a container", AMD_VENDOR_ID);
        assert!(host_vendor_amd(), "translate_in_process did not set the vendor");
        let _ = translate_in_process("compute", "deadbeef", &dir, b"not a container", 0);
        assert!(!host_vendor_amd());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
