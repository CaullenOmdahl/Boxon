//! Console container -> boxon-vkshader (translate-dir, native) -> DXIL ->
//! dxil-spirv (dxil-probe, the heap-lowering interface of greenfield/shaders).
//! Results are kept by container hash in the translator key's database (shaderdb.rs: one SQLite
//! file per `cache_folder` key, in the shader store), not as files: no run folder holds a cache.
//!
//! **Live, the renderer reads no file** (hard rule, user 2026-11-28). It asks [`Mem`], tables in
//! memory that the translation threads fill: `Tools::ready` (a translated shader's interface),
//! `Tools::container_written`, `Tools::rect_ready`. What is not there yet is a job on the
//! translation threads (xlate.rs): `Tools::obtain` reads the database or translates,
//! `Tools::rect_gs` likewise. A pipeline's maker reads its SPIR-V on its own thread
//! (`Tools::code`), as it read the cache file before. Writes go to the writer thread
//! (`shaderdb::Writer`); what a run still needs of an unwritten row stays in `Mem` until the row
//! is committed. shaderdb.rs names the thread of every database access.
use std::path::{Path, PathBuf};
use std::process::Command;
use umem::derivatives::{ComputeDerivatives, HostShaderProfile};

#[derive(Clone, Debug)]
pub struct UserWord {
    pub index: u32,
    pub slot: u32,
    /// 0 constants, 1 descriptor, 2 table, 3 immediate sampler, 4 res heap, 5 sampler heap, 6+ other (code - 6).
    pub root: u32,
    pub dword: u32,
}

#[derive(Clone, Debug)]
pub struct Translated {
    pub spirv: Vec<u32>,
    pub stage: String,
    pub user_words: Vec<UserWord>,
    pub user_dwords: u32,
    /// Root descriptors in push order: (class 'c'/'s'/'u', slot).
    pub roots: Vec<(char, u32)>,
    pub static_samplers: u32,
    pub samplers: Vec<SamplerDesc>,
    /// Word offset of this stage's push block (pixel shaders sit above the vertex/mesh block).
    pub push_base: u32,
    /// A compute program's group size (translate-dir's meta `threads`), for dispatches counted
    /// in threads; `None` from a cache made before translate-dir wrote it.
    pub threads: Option<[u32; 3]>,
    /// The wave sizes dxil-spirv reads from the DXIL (`Waves`); `None` from a cache made before
    /// vkback kept them in the meta.
    pub waves: Option<Waves>,
    /// A vertex shader's input signature, from its container (`fmt::input_signature`: semantic
    /// name, index, register, system value), for the pipeline's vertex input. Kept in the meta
    /// (`vs_inputs`) when the shader is translated, so the renderer needs no container.
    pub inputs: Option<Vec<(String, u32, u32, u32)>>,
    /// Root-table descriptors read via raw 16-bit integer typed views (`R16*_UINT` twins): `(slot, dword)`.
    pub half_views: Vec<(u8, u32)>,
    /// Why lane branches the console runs for every lane stayed per lane in this translation
    /// (translate-dir's meta `kept_per_lane`, boxon-vkshader `HostShader::kept_per_lane`): counted
    /// when a pipeline is made with it (lib.rs, rule 32).
    pub kept_per_lane: Option<String>,
}

/// A program's wave sizes as dxil-spirv reports them (dxil-probe's `wave` and `hwave`, from
/// `dxil_spv_converter_get_compute_wave_size_range` and `..._heuristic_{min,max}_wave_size`): the
/// `[WaveSize]` range the DXIL declares (boxon-vkshader sets it where the console's lanes matter,
/// lower.rs `s.wave_size`) and dxil-spirv's suggestion (wave32 for groups of up to 32 threads with
/// subgroup operations). vkd3d-proton picks the subgroup size from the same numbers
/// (vkd3d-shader dxil.c:1713-1765, state.c:3195-3283); `pipejob::subgroup_size` mirrors it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Waves {
    pub min: u32,
    pub max: u32,
    pub preferred: u32,
    pub heuristic_min: u32,
    pub heuristic_max: u32,
}

impl Waves {
    /// From dxil-probe's JSON line.
    pub fn from_probe(stdout: &str) -> Option<Waves> {
        let line = stdout.lines().find(|l| l.contains("\"status\""))?;
        let v: serde_json::Value = serde_json::from_str(line).ok()?;
        Self::from_meta(&serde_json::json!({ "waves": { "wave": v["wave"], "hwave": v["hwave"] } }))
    }

    /// From a cached meta file's `waves` (written by `keep_in_meta`).
    fn from_meta(meta: &serde_json::Value) -> Option<Waves> {
        let a = |k: &str, i: usize| meta["waves"][k][i].as_u64().map(|x| x as u32);
        Some(Waves { min: a("wave", 0)?, max: a("wave", 1)?, preferred: a("wave", 2)?, heuristic_min: a("hwave", 0)?, heuristic_max: a("hwave", 1)? })
    }

    /// Keeps the numbers in a meta file's JSON (the one place their format is written).
    fn keep_in_meta(self, meta: &mut serde_json::Value) {
        meta["waves"] = serde_json::json!({ "wave": [self.min, self.max, self.preferred], "hwave": [self.heuristic_min, self.heuristic_max] });
    }
}

/// Push block base (words) of a console stage.
pub fn push_base_of(stage: &str) -> u32 {
    if stage == "pixel" || stage == "PS" { 32 } else { 0 }
}

/// A translation's key in `Mem`: the hash, with the push base when it is not 0 (the stem of the
/// SPIR-V file's name while the cache was files).
fn stem(stage: &str, hash: &str) -> String {
    match push_base_of(stage) {
        0 => hash.to_owned(),
        base => format!("{hash}.b{base}"),
    }
}

/// A console stage whose container carries the input signature the pipeline needs.
fn has_inputs(stage: &str) -> bool {
    stage == "vertex"
}

#[derive(Clone, Copy, Debug)]
pub struct SamplerDesc {
    pub filter: u32,
    pub address: [u32; 3],
    pub bias: f32,
    pub aniso: u32,
    pub cmp: u32,
    pub border: u32,
    /// A heap sampler's BorderColor (static samplers have the enum `border` only).
    pub border_rgba: Option<[f32; 4]>,
    pub min_lod: f32,
    pub max_lod: f32,
}

/// Cache entries found unusable (a meta that does not parse or has another shape, SPIR-V that is
/// cut) and made again, since the start; and the first one's shader and reason, for the log. A
/// process killed in mid-write left such entries while the cache was files written in place
/// (audit A25). A database row is written whole or not at all (shaderdb.rs), so this now counts
/// rows of another shape (an older build's) and whatever else should not exist.
pub static CACHE_REMADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FIRST_REMADE: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// `"N (first: <hash>: <why>)"` for the periodic line and `vk-store warm`.
pub fn cache_remade_report() -> String {
    let n = CACHE_REMADE.load(std::sync::atomic::Ordering::Relaxed);
    match FIRST_REMADE.get() {
        Some(first) if n > 0 => format!("{n} (first: {first})"),
        _ => n.to_string(),
    }
}

fn count_remade(hash: &str, why: &str) {
    CACHE_REMADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _ = FIRST_REMADE.set(format!("{hash}: {why}"));
}

const SPIRV_MAGIC: u32 = 0x0723_0203;

/// A SPIR-V file's words. A file that is not whole words, shorter than a header or without the
/// magic number is an error (it was read with `chunks_exact(4)`: a cut word dropped silently).
pub fn spirv_words(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err(format!("SPIR-V of {} bytes (cut?)", bytes.len()));
    }
    let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    if words[0] != SPIRV_MAGIC {
        return Err(format!("SPIR-V starts with {:#010x}", words[0]));
    }
    Ok(words)
}

/// BLAKE3 (16 hex digits) of the translate-dir and dxil-probe binaries: one translator build.
/// Part of the shader cache's key (`cache_folder`) and the key of the warm-up list
/// (`warm::Warm::open`), so translations made by another build are not reused (they were, keyed
/// by the loop limit alone: the "stale translator trap" in docs/learnings/live-bridge.md). `None`
/// if either cannot be read.
pub fn tools_fingerprint(translate_dir: &std::path::Path, probe: &std::path::Path) -> Option<String> {
    let mut h = blake3::Hasher::new();
    for p in [translate_dir, probe] {
        h.update(&std::fs::read(p).ok()?);
    }
    Some(h.finalize().to_hex()[..16].to_owned())
}

/// Returns whether inline HW ray-query lifting should be enabled for `vkshader`: `hw_rt_enabled()`
/// (opt-in via `BOXON_HW_RT=1`, default off) and not disabled via `BOXON_HW_RT_LIFT=0`.
pub(crate) fn hw_rt_lift_wanted() -> bool {
    if !crate::rtas::hw_rt_enabled() {
        return false;
    }
    if let Ok(v) = crate::envc!("BOXON_HW_RT_LIFT") {
        let t = v.trim();
        if t.is_empty() || matches!(t.to_ascii_lowercase().as_str(), "0" | "false" | "off") {
            return false;
        }
    }
    true
}

/// INVARIANT (#137, audit-A24; v0.9.0 `BOXON_HW_RT` default): Propagates normalized hardware RT state
/// (`BOXON_RT` / `BOXON_HW_RT` / `BOXON_HW_RT_LIFT`) to `translate-dir` while preserving explicit
/// `BOXON_HW_RT_LIFT=0` opt-outs so SPIR-V caches never mix RT modes. Hardware RT is opt-in, so the
/// child gets an explicit `BOXON_HW_RT=1` only when `hw_rt_enabled()`, and `BOXON_HW_RT=0` otherwise
/// (a bare child would read "unset", which is also off, but the explicit value keeps the two ends'
/// fingerprints byte-identical).
pub(crate) fn apply_rt_env(cmd: &mut Command) {
    if crate::rtas::hw_rt_enabled() {
        cmd.env_remove("BOXON_RT");
        cmd.env("BOXON_HW_RT", "1");
        if hw_rt_lift_wanted() {
            cmd.env_remove("BOXON_HW_RT_LIFT");
        } else {
            cmd.env("BOXON_HW_RT_LIFT", "0");
        }
    } else {
        cmd.env("BOXON_RT", "0");
        cmd.env("BOXON_HW_RT", "0");
        cmd.env("BOXON_HW_RT_LIFT", "0");
    }
}

/// The shader cache's name for the tools and switches of this process: `tr-<key>`, the key
/// being BLAKE3 (16 hex digits) of what `translate-dir --fingerprint` prints in this environment
/// and of the two tool binaries (`tools_fingerprint`). Also: the tools' build, for the log. It
/// names the translations database (`shaderdb::tr_path`: `<store>/db/tr-<key>.sqlite`); it named
/// a folder of files until 2026-11-28, hence the function's name.
///
/// The one place that names it (rule 3): the live renderer (vkback-unix) and `vk-store
/// warm` both call it, so a warmed cache is the one the run reads. translate-dir is a child that
/// inherits this process's environment, and its `--fingerprint` is boxon-vkshader's
/// `emit::translation_fingerprint()`: the translator's source hash, the value of every `BOXON_*`
/// switch its source reads (collected by its build.rs), and the host's settings as translate-dir
/// sets them (the early depth test, the wave and heap facts). So a switch added to the
/// translator keys the cache without a change here. Until 2026-11-28 the name listed three
/// switches by hand (`loop-<limit><-memflat0><-early1>-<build>`) while the translator read about
/// twenty: a run with one of the others set filled the shared folder with its shaders and read
/// the default arm's (audit A24; before that prewarm.py put translations under another loop limit
/// than the name said, 435 of 2,589 world shaders differed, 2026-11-27).
///
/// `Err`: a tool cannot be read or translate-dir does not answer `--fingerprint` (a build from
/// before it). There is no key to fall back on that would not share a folder between translators,
/// so the callers refuse to start.
///
/// INVARIANT (#266, #497): `host` (the GPU's compute-derivative support) and the host wave/RDNA
/// profile (`cache_folder_for_profile`) change what `translate-dir` and `dxil-probe` emit, so both
/// are part of the key; an AMD RDNA2+ Wave64 GPU with full derivatives adds nothing to the key
/// (keeping Wave64 cache keys byte-for-byte identical).
pub fn cache_folder(translate_dir: &Path, probe: &Path, host: ComputeDerivatives) -> Result<(String, String), String> {
    cache_folder_for_profile(translate_dir, probe, HostShaderProfile { derivatives: host, ..HostShaderProfile::RDNA })
}

/// Constructs a [`Command`] for shader-toolchain subprocesses (`translate-dir`, `dxil-probe`,
/// `rect-gs`) with `CREATE_NO_WINDOW` (`0x0800_0000`) on Windows so headless `vk-store` and
/// GUI-launched `boxon` runs never flash transient console windows (`#522`).
///
/// // INVARIANT (#522): Every production subprocess spawn in `shader.rs`, `shader/tools.rs`,
/// // and `bin/vk-xlcost.rs` MUST route through `no_window_command`. Coupled with
/// // `boxon-gui::desktop::apply_no_window`: suppressing `vk-store.exe`'s console without
/// // setting `CREATE_NO_WINDOW` here causes tens of thousands of per-shader console flashes.
pub fn no_window_command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// [`cache_folder`] parameterized by the full [`HostShaderProfile`] (`derivatives`, `subgroup`,
/// `is_rdna`) so Wave32 and Wave64 caches never collide while AMD RDNA2+ Wave64 keeps an identical
/// cache key (`#497`).
///
/// // INVARIANT (#497): When `profile == HostShaderProfile::RDNA` (64-lane + RDNA + all
/// // derivatives), `translate_host_args`, `derivative_args`, and `subgroup_probe_args` are all
/// // empty, so the BLAKE3 input is byte-for-byte identical to the pre-#497 Wave64 key.
pub fn cache_folder_for_profile(translate_dir: &Path, probe: &Path, profile: HostShaderProfile) -> Result<(String, String), String> {
    let build = tools_fingerprint(translate_dir, probe).ok_or_else(|| format!("{} or {} cannot be read", translate_dir.display(), probe.display()))?;
    let mut cmd = no_window_command(translate_dir);
    cmd.arg("--fingerprint");
    cmd.args(translate_host_args(profile));
    apply_rt_env(&mut cmd);
    let o = cmd.output().map_err(|e| format!("{} --fingerprint: {e}", translate_dir.display()))?;
    let said = String::from_utf8_lossy(&o.stdout).trim().to_owned();
    if !o.status.success() || said.is_empty() || !said.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("{} does not answer --fingerprint (built before 2026-11-28? rebuild greenfield/vkback/translate): {}", translate_dir.display(), String::from_utf8_lossy(&o.stderr).lines().next().unwrap_or("no output")));
    }
    let mut h = blake3::Hasher::new();
    h.update(said.as_bytes());
    h.update(build.as_bytes());
    for arg in derivative_args(profile.derivatives) {
        h.update(arg.as_bytes());
    }
    for arg in subgroup_probe_args(profile) {
        h.update(arg.as_bytes());
    }
    Ok((format!("tr-{}", &h.finalize().to_hex()[..16]), build))
}

/// The `translate-dir` arguments for `profile`: empty on AMD RDNA2+ Wave64 (`64` + `is_rdna`),
/// `--host-max-wave 32` on 32-lane GPUs, and `--no-rdna` on non-AMD GPUs (`#497`).
///
/// // INVARIANT (#497): Must match the host settings applied in `Tools` (`apply_inprocess_host`)
/// // and `translate-dir` (`translate/src/main.rs`) so subprocess and in-process translations
/// // produce byte-identical fingerprints and DXIL.
pub fn translate_host_args(profile: HostShaderProfile) -> Vec<&'static str> {
    let mut args = Vec::new();
    if profile.host_max_wave() <= umem::gpusel::ENGINE_SUBGROUP_WAVE32 {
        args.push("--host-max-wave");
        args.push("32");
    }
    if !profile.is_rdna {
        args.push("--no-rdna");
    }
    args
}

/// The `dxil-probe` subgroup arguments for `profile`: empty on 64-lane hosts (`(32, 64)`, the
/// probe's default), or `["--subgroup-size", "<min>,<max>"]` on 32-lane hosts (`#497`).
pub fn subgroup_probe_args(profile: HostShaderProfile) -> Vec<String> {
    let (min, max) = profile.probe_subgroup_range();
    if (min, max) == (32, 64) {
        Vec::new()
    } else {
        vec!["--subgroup-size".into(), format!("{min},{max}")]
    }
}

/// The `dxil-probe` arguments for a GPU with `host` of `VK_KHR_compute_shader_derivatives`: none
/// when it has what the probe emits (the linear group, in mesh and task shaders too).
///
/// INVARIANT (#266): every `dxil-probe` run of a renderer's translations passes these, and the
/// device enables the extension from the same `umem::derivatives` query.
pub fn derivative_args(host: ComputeDerivatives) -> &'static [&'static str] {
    if !host.linear {
        &["--no-compute-derivatives"]
    } else if !host.mesh_task {
        &["--no-mesh-derivatives"]
    } else {
        &[]
    }
}

/// Full [`HostShaderProfile`] for a tool that translates before it has a device: the GPU a run
/// would open (`umem::derivatives::profile_of_selected_gpu`, asked once). A machine where it
/// cannot be asked (no usable GPU: no run either) translates for [`HostShaderProfile::RDNA`], and
/// says so.
pub fn selected_gpu_profile() -> HostShaderProfile {
    static HOST: std::sync::OnceLock<HostShaderProfile> = std::sync::OnceLock::new();
    *HOST.get_or_init(|| {
        umem::derivatives::profile_of_selected_gpu().unwrap_or_else(|e| {
            eprintln!("vkback: host shader profile: cannot ask the GPU ({e}); translating for default Wave64 RDNA");
            HostShaderProfile::RDNA
        })
    })
}

/// `host` for a tool that translates before it has a device: the GPU a run would open
/// (`umem::derivatives::of_selected_gpu`, asked once). A machine where it cannot be asked (no
/// usable GPU: no run either) translates for a GPU with all of it, and says so.
pub fn selected_gpu_derivatives() -> ComputeDerivatives {
    selected_gpu_profile().derivatives
}

/// A translation's interface from its meta (`spirv` empty). `Err`: the meta is not JSON of the
/// shape translate-dir writes.
fn parse(stage: &str, meta: &[u8]) -> Result<Translated, String> {
    let meta: serde_json::Value = serde_json::from_slice(meta).map_err(|e| format!("meta: {e}"))?;
    let (user_dwords, roots) = interface(&meta)?;
    let word = |u: &serde_json::Value, i: usize| u[i].as_u64().map(|v| v as u32).ok_or_else(|| format!("meta: user_data entry {u} is not four numbers"));
    let user_words = meta["user_data"]
        .as_array()
        .ok_or("meta: no user_data list")?
        .iter()
        .map(|u| Ok(UserWord { index: word(u, 0)?, slot: word(u, 1)?, root: word(u, 2)?, dword: word(u, 3)? }))
        .collect::<Result<Vec<_>, String>>()?;
    let user_dwords = meta["user_dwords"].as_u64().map_or(user_dwords, |v| v as u32);
    let samplers = samplers(&meta);
    let threads = meta["threads"].as_array().filter(|t| t.len() == 3).map(|t| std::array::from_fn(|i| t[i].as_u64().unwrap_or(1) as u32));
    let row = |r: &serde_json::Value| Some((r[0].as_str()?.to_owned(), r[1].as_u64()? as u32, r[2].as_u64()? as u32, r[3].as_u64()? as u32));
    let inputs = meta["vs_inputs"].as_array().map(|rows| {
        rows.iter()
            .filter_map(|r| {
                let v = row(r);
                if v.is_none() {
                    umem::loud::invariant("translator meta: vs_inputs row malformed (input left out)", || format!("vkback: {stage} row {r}"));
                }
                v
            })
            .collect()
    });
    let half_views = meta["half_views"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .filter_map(|r| Some((u8::try_from(r[0].as_u64()?).ok()?, u32::try_from(r[1].as_u64()?).ok()?)))
                .collect()
        })
        .unwrap_or_default();
    Ok(Translated { spirv: vec![], stage: stage.to_owned(), user_words, user_dwords, roots, static_samplers: samplers_len(&meta), samplers, push_base: push_base_of(stage), threads, waves: Waves::from_meta(&meta), inputs, half_views, kept_per_lane: meta["kept_per_lane"].as_str().map(str::to_owned) })
}

/// The static samplers of a translation's meta (s0, s1, ... as translate-dir lists them).
pub fn samplers(meta: &serde_json::Value) -> Vec<SamplerDesc> {
    // The meta is our translator's output: a missing static-sampler field is our invariant broken
    // (rule 32c; a missing max_lod of 0 would pin sampling to mip 0). 0 as before, loudly.
    let f = |v: &serde_json::Value| {
        v.as_f64().unwrap_or_else(|| {
            umem::loud::invariant("translator meta: static sampler field missing (0 taken)", || format!("vkback: sampler field {v}"));
            0.0
        }) as f32
    };
    let u = |v: &serde_json::Value| {
        v.as_u64().unwrap_or_else(|| {
            umem::loud::invariant("translator meta: static sampler field missing (0 taken)", || format!("vkback: sampler field {v}"));
            0
        }) as u32
    };
    meta["samplers"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|q| SamplerDesc {
                    filter: u(&q["filter"]),
                    address: [u(&q["address"][0]), u(&q["address"][1]), u(&q["address"][2])],
                    bias: f(&q["bias"]),
                    aniso: u(&q["aniso"]),
                    cmp: u(&q["cmp"]),
                    border: u(&q["border"]),
                    border_rgba: None,
                    min_lod: f(&q["min_lod"]),
                    max_lod: f(&q["max_lod"]),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// (user dwords, root descriptors in the order the probe numbers them). `Err`: the meta is not
/// of the shape translate-dir writes (an object with a `user_data` list of number rows and
/// number lists of roots); it was `unwrap`ped, a panic on the translation thread (audit A25).
pub fn interface(meta: &serde_json::Value) -> Result<(u32, Vec<(char, u32)>), String> {
    let rows = meta["user_data"].as_array().ok_or("meta: no user_data list")?;
    let mut max = 0u64;
    for u in rows {
        max = max.max(u[0].as_u64().ok_or_else(|| format!("meta: user_data entry {u} has no index"))? + 1);
    }
    let dwords = (max as u32).div_ceil(4) * 4;
    let mut roots = vec![];
    for (k, c) in [("root_cbvs", 'c'), ("root_srvs", 's'), ("root_uavs", 'u')] {
        for s in meta[k].as_array().into_iter().flatten() {
            roots.push((c, s.as_u64().ok_or_else(|| format!("meta: {k} entry {s} is not a number"))? as u32));
        }
    }
    Ok((dwords, roots))
}

/// An entry of the cache as it was kept in files (before 2026-11-28), checked as a row is checked
/// when it is read, for the import (`vk-store import`): its meta as a row holds it. A vertex
/// shader's (`vertex_container`) gets the container's input signature, which a translation made
/// now has from the start (`Tools::probe_one`).
pub fn checked_meta(meta: &[u8], spirv: &[u8], vertex_container: Option<&[u8]>) -> Result<Vec<u8>, String> {
    spirv_words(spirv)?;
    parse("", meta)?;
    let Some(container) = vertex_container else { return Ok(meta.to_vec()) };
    let mut v: serde_json::Value = serde_json::from_slice(meta).map_err(|e| format!("meta: {e}"))?;
    if v.get("vs_inputs").is_none() {
        v["vs_inputs"] = serde_json::json!(crate::fmt::input_signature(container));
    }
    Ok(serde_json::to_vec(&v).unwrap())
}

fn samplers_len(m: &serde_json::Value) -> u32 {
    m["static_samplers"].as_u64().unwrap_or(0) as u32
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

fn tool_candidates(xdg_data_home: Option<&Path>, home: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    // INVARIANT: Search `BOXON_BIN_DIR`, `BOXON_UMEM_SO`'s parent, and `current_exe().parent()`
    // before cache/system fallbacks so portable tarballs (`lib/boxon/`) and dev builds always
    // locate sibling `translate-dir` and `rect-gs` without requiring `/usr/lib/boxon`.
    if let Some(bin_dir) = std::env::var_os("BOXON_BIN_DIR").filter(|v| !v.is_empty()) {
        dirs.push(resolve_host_path(PathBuf::from(bin_dir)));
    }
    #[cfg(unix)]
    if let Some(umem_so) = std::env::var_os("BOXON_UMEM_SO").filter(|v| !v.is_empty()) {
        let p = resolve_host_path(PathBuf::from(umem_so));
        if let Some(dir) = p.parent()
            && !dirs.contains(&dir.to_path_buf())
        {
            dirs.push(dir.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && !dirs.contains(&dir.to_path_buf())
    {
        dirs.push(dir.to_path_buf());
    }
    if let Some(h) = home {
        dirs.push(h.join(".cache/boxon-vulkan/bin"));
    }
    if let Some(d) = xdg_data_home {
        dirs.push(d.join("boxon/vkback"));
    } else if let Some(h) = home {
        dirs.push(h.join(".local/share/boxon/vkback"));
    }
    #[cfg(windows)]
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(local).join("Boxon/vkback"));
    }
    // INVARIANT: Append `/usr/lib/boxon` and `/usr/local/lib/boxon` after `~/.cache/boxon-vulkan/bin`
    // and `$XDG_DATA_HOME/boxon/vkback` so developer builds always override system distro packages.
    #[cfg(unix)]
    {
        dirs.push(PathBuf::from("/usr/lib/boxon"));
        dirs.push(PathBuf::from("/usr/local/lib/boxon"));
    }
    dirs
}

/// Finds an installed shader tool (`translate-dir`, `dxil-probe`) across:
/// `~/.cache/boxon-vulkan/bin`, `$XDG_DATA_HOME/boxon/vkback` (or `~/.local/share/boxon/vkback`),
/// system `/usr/lib/boxon` & `/usr/local/lib/boxon` (Unix).
pub fn installed_tool(name: &str) -> Option<PathBuf> {
    let xdg = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()).map(|v| resolve_host_path(PathBuf::from(v)));
    let home = std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|v| resolve_host_path(PathBuf::from(v)));
    let bin = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    tool_candidates(xdg.as_deref(), home.as_deref())
        .into_iter()
        .map(|d| d.join(&bin))
        .find(|p| p.is_file())
}

/// Primary default path for an installed shader tool when none of the candidate paths exist yet.
pub fn default_tool_path(name: &str) -> PathBuf {
    let bin = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    let base = std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(|v| resolve_host_path(PathBuf::from(v)).join("boxon"))
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| resolve_host_path(PathBuf::from(h)).join(".local/share/boxon")));
    #[cfg(windows)]
    let base = base.or_else(|| std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(|l| PathBuf::from(l).join("Boxon")));
    base.map_or_else(|| PathBuf::from(&bin), |d| d.join("vkback").join(&bin))
}

pub(crate) mod tools;
pub use tools::{Containers, Mem, ToolSet, Tools, DB_ERRORS};

#[cfg(test)]
mod tests;
