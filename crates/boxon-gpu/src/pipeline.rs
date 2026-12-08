//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! large D3D12.X workloads can create tens of thousands of pipelines in startup
//! and draw with only a fraction of them (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
#[cfg(all(windows, feature = "diagnostics"))]
use std::sync::Mutex;
use std::sync::{Arc, LazyLock, OnceLock, RwLock};

use crate::object::{self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    full_hash: [u8; 32],
    container: Vec<u8>,
    /// It is left out: it animates or draws hair strands ([`hair_strands`]),
    /// or serves rays that do not run ([`idle_without_rays`]).
    #[cfg(windows)]
    hair: bool,
    /// Its role for the indirect-light / reflection stand-in (`crate::ambient`).
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
}

/// Whether a container's program only makes sense with the title's rays,
/// which do not run (`BOXON_RAYS` has them run, and it with them): the
/// screen-probe ray-activation pass that tells probes which rays to trace.
/// shortcut: left out. Once clean-up passes shorten it enough for the AMD
/// driver to compile, running it with no rays behind it loses lighting,
/// shadows and reflections.
#[cfg(windows)]
fn skip_rt_resolve_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::var_os("BOXON_SKIP_RT_RESOLVE").is_some_and(|v| v == "1"))
}

#[cfg(windows)]
const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    hash
}

#[cfg(windows)]
fn idle_without_rays(container: &[u8]) -> bool {
    const ACTIVATE_LEN: usize = 28;
    const ACTIVATE_FNV1A: u64 = 0x4a10_5f92_c2a3_8ecc;
    const RESOLVE: &[u8] = b"CS_RaytracingResolve";
    if boxon_shader::emit::rays() {
        return false;
    }
    container
        .windows(ACTIVATE_LEN)
        .any(|w| w[0] == b'C' && w[1] == b'S' && fnv1a_64(w) == ACTIVATE_FNV1A)
        || (skip_rt_resolve_enabled()
            && container.windows(RESOLVE.len()).any(|w| w == RESOLVE))
}

/// Whether a container's program is one of those that animate and draw hair
/// strands, by its name. Enabled by default; `BOXON_HAIR=0` skips them.
#[cfg(windows)]
fn hair_strands(container: &[u8]) -> bool {
    static RUN: OnceLock<bool> = OnceLock::new();
    const NAMES: [&[u8]; 18] = [
        b"InterpolateStrand",
        b"HairStrand",
        b"CS_VisHair",
        b"PS_Smh",
        b"CS_InitSimBuffer",
        b"CS_PreSkinSim",
        b"CS_SolvePer",
        b"CS_WavePerSpline",
        b"CS_EstimateStartPosition",
        b"CS_CachePrev",
        b"CS_RestoreSimVelocity",
        b"CS_UpdatePosePosition",
        b"CS_GenerateAccessories",
        b"CSGenerateHair",
        b"CS_CalculateFireVolumes",
        b"CS_ProjDecalCut",
        b"CS_CullMaskPass",
        b"CS_LodBlend",
    ];
    if *RUN.get_or_init(|| boxon_core::env::var_os("BOXON_HAIR").is_none_or(|v| v != "0")) {
        return false;
    }
    const END: &[u8] = b"_Wrapped";
    container
        .windows(END.len())
        .enumerate()
        .filter(|(_, w)| *w == END)
        .any(|(at, _)| {
            let before = &container[at.saturating_sub(100)..at];
            let name = before
                .rsplit(|b| !b.is_ascii_alphanumeric() && *b != b'_')
                .next()
                .unwrap_or_default();
            NAMES.iter().any(|n| name.windows(n.len()).any(|w| w == *n))
        })
}

impl Shader {
    /// The program's name, if its container tells.
    #[cfg(all(windows, feature = "diagnostics"))]
    pub(crate) fn name(&self) -> String {
        const END: &[u8] = b"_Wrapped";
        let at = self.container.windows(END.len()).position(|w| w == END);
        let before = &self.container[at.unwrap_or(0).saturating_sub(100)..at.unwrap_or(0)];
        let name = before
            .rsplit(|b| !b.is_ascii_alphanumeric() && *b != b'_')
            .next()
            .unwrap_or_default();
        String::from_utf8_lossy(name).into_owned()
    }
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
#[derive(Default, Clone, Copy)]
struct BuildHashKey;

struct DigestHasher(u64);

impl std::hash::BuildHasher for BuildHashKey {
    type Hasher = DigestHasher;

    fn build_hasher(&self) -> Self::Hasher {
        DigestHasher(0)
    }
}

impl std::hash::Hasher for DigestHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() >= 8 {
            self.0 = self.0.rotate_left(13) ^ u64::from_ne_bytes(bytes[..8].try_into().unwrap());
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

static SHADERS: LazyLock<RwLock<HashMap<[u8; 32], Arc<Shader>, BuildHashKey>>> =
    LazyLock::new(|| RwLock::new(HashMap::with_hasher(BuildHashKey)));

/// `BOXON_SHADER_SWAP=<folder>`: a container whose hash (16 digits, as
/// logged) names a file `<hash>.dxbc` there is replaced by that file's
/// container, of the same stage and root signature.
/// shortcut: for the distant trees' wind variants (`VS_Octa*Wind*`), whose
/// wind volumes nothing fills yet, so that they threw the trees' quads
/// across the screen; their variants without wind stand in for them.
fn swaps() -> &'static HashMap<String, Vec<u8>> {
    static SWAPS: OnceLock<HashMap<String, Vec<u8>>> = OnceLock::new();
    SWAPS.get_or_init(|| {
        let mut swaps = HashMap::new();
        let Some(folder) = boxon_core::env::var_os("BOXON_SHADER_SWAP") else { return swaps };
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "dxbc")
                && let (Some(name), Ok(bytes)) = (path.file_stem().and_then(|n| n.to_str()), std::fs::read(&path))
            {
                swaps.insert(name.to_owned(), bytes);
            }
        }
        tracing::info!(count = swaps.len(), "shader containers replaced");
        swaps
    })
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let swap_map = swaps();
    let (bytes, full) = if !swap_map.is_empty()
        && let Some(other) = swap_map.get(&full.to_hex()[..16])
    {
        (other.as_slice(), blake3::hash(other))
    } else {
        (bytes, full)
    };
    let key = *full.as_bytes();
    {
        let shaders = SHADERS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = shaders.get(&key) {
            return existing.clone();
        }
    }
    let candidate = Arc::new(Shader {
        stage,
        hash: full.to_hex()[..16].to_owned(),
        full_hash: key,
        container: bytes.to_vec(),
        #[cfg(windows)]
        hair: hair_strands(bytes) || idle_without_rays(bytes),
        #[cfg(windows)]
        ambient: (stage == "compute").then(|| crate::ambient::role(bytes)).flatten(),
        #[cfg(windows)]
        translated: OnceLock::new(),
    });
    let mut shaders = SHADERS.write().unwrap_or_else(|e| e.into_inner());
    shaders
        .entry(key)
        .or_insert(candidate)
        .clone()
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: boxon_shader::emit::HostShader,
    pub(crate) used: Vec<boxon_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    pub(crate) by_address: bool,
    /// Whether the shader indexes `ResourceDescriptorHeap[]` directly.
    pub(crate) resource_heap: bool,
    /// Whether the shader may write memory (buffer, image, or global stores
    /// and atomics); `true` when its code is not known.
    pub(crate) writes_memory: bool,
    pub(crate) writes_buffer: bool,
    pub(crate) writes_texture: bool,
}

#[cfg(windows)]
static COMPUTE_WAVE64: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static COMPUTE_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Compute shaders translated so far that declared `WaveSize(64)`, and total
/// compute shaders translated.
#[cfg(windows)]
pub(crate) fn compute_wave_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        COMPUTE_WAVE64.load(Relaxed),
        COMPUTE_TOTAL.load(Relaxed),
    )
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let done = translate(&self.container);
                #[cfg(feature = "diagnostics")]
                if done.is_err()
                    || boxon_core::env::var_result("BOXON_SHADER_HASHES")
                        .is_ok_and(|l| l.split(',').any(|h| h == self.hash))
                {
                    dump(self);
                }
                match &done {
                    Ok(t) => {
                        if t.host.stage == boxon_shader::HwStage::Cs {
                            use std::sync::atomic::Ordering::Relaxed;
                            COMPUTE_TOTAL.fetch_add(1, Relaxed);
                            if boxon_shader::emit::dxil_wave_size(&t.host.dxil) == Some(64) {
                                COMPUTE_WAVE64.fetch_add(1, Relaxed);
                            }
                        }
                        tracing::info!(
                            stage = self.stage,
                            hash = %self.hash,
                            user_data = t.host.user_data.len(),
                            samplers = t.host.samplers.len(),
                            "shader translated"
                        );
                    }
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }
}

/// Diagnostics (`BOXON_SHADER_DUMP=<dir>`, outside the repository): saves
/// a shader that does not translate, for `boxon translate`.
#[cfg(all(windows, feature = "diagnostics"))]
fn dump(shader: &Shader) {
    let Some(dir) = boxon_core::env::var_os("BOXON_SHADER_DUMP").map(std::path::PathBuf::from) else {
        return;
    };
    let path = dir.join(format!("{}-{}.dxbc", shader.stage, shader.hash));
    if let Err(error) = boxon_core::ensure_outside_repo(&path) {
        tracing::warn!(%error, "shader not saved");
    } else if let Err(error) = std::fs::write(&path, &shader.container) {
        tracing::warn!(%error, "shader not saved");
    }
}

#[cfg(windows)]
fn translate(container: &[u8]) -> Result<Translated, String> {
    use boxon_shader::{Container, FourCC, HwStage, RootType};
    let target = crate::host::host().map_or(boxon_shader::emit::Target::ANY, |h| h.target());
    let host = crate::shader_cache::host_shader(container, target)?;
    let dxil_heap = Container::parse(&host.dxil).is_ok_and(|c| {
        c.part(FourCC::SFI0)
            .and_then(|p| p.data.get(..8))
            .is_some_and(|b| {
                let flags = u64::from_le_bytes(b.try_into().unwrap_or_default());
                flags & (1 << 32) != 0
            })
    });
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = boxon_shader::container_programs(&c).unwrap_or_default();
    let ((writes_buffer, writes_texture), used, native_heap) = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| {
            let mw = memory_writes(&p);
            let rh = p.layout.iter().any(|rp| rp.root == RootType::ResourceHeap)
                || p.used.iter().any(|u| u.root == RootType::ResourceHeap);
            (mw, p.used, rh)
        })
        .unwrap_or(((true, true), Vec::new(), false));
    let writes_memory = writes_buffer || writes_texture;
    let by_address = host.user_data.iter().any(|u| u.root == RootType::MEMORY);
    let tables = crate::draw::TablePlan::new(&used, &host.half_views);
    Ok(Translated {
        host,
        used,
        tables,
        by_address,
        resource_heap: dxil_heap || native_heap,
        writes_memory,
        writes_buffer,
        writes_texture,
    })
}

/// Whether a native program may write buffer memory and/or texture memory:
/// buffer, flat, or global stores/atomics mark `writes_buffer`; `Mimg`
/// stores/atomics mark `writes_texture`; undecodable or unknown opcodes mark
/// both (note `boxon-shader` already rejects indirect `s_setpc_b64` jumps
/// and drops `s_swappc_b64` as a no-op across all stages).
#[cfg(windows)]
fn memory_writes(program: &boxon_shader::NativeProgram) -> (bool, bool) {
    use boxon_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return (true, true);
    };
    let mut writes_buf = false;
    let mut writes_tex = false;
    for i in &code {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf | Encoding::Mtbuf | Encoding::Flat | Encoding::Global => {
                if name.is_none_or(stores) {
                    writes_buf = true;
                }
            }
            Encoding::Mimg => {
                if name.is_none_or(stores) {
                    writes_tex = true;
                }
            }
            Encoding::Sop1 => {
                if name.is_none() {
                    return (true, true);
                }
            }
            _ => {}
        }
        if writes_buf && writes_tex {
            return (true, true);
        }
    }
    (writes_buf, writes_tex)
}

/// Whether a memory instruction (by name) writes memory.
#[cfg(windows)]
fn stores(name: &str) -> bool {
    name.contains("store") || name.contains("atomic")
}

#[cfg(windows)]
struct LinkedPair {
    mesh: Arc<Shader>,
    pixel: Option<Arc<Shader>>,
}

#[cfg(windows)]
type LinkedKey = ([u8; 32], Option<[u8; 32]>);

#[cfg(windows)]
impl Shader {
    fn from_translated(source: &Shader, translated: Translated) -> Arc<Shader> {
        let cell = OnceLock::new();
        let _ = cell.set(Some(translated));
        Arc::new(Shader {
            stage: source.stage,
            hash: source.hash.clone(),
            full_hash: source.full_hash,
            container: source.container.clone(),
            hair: source.hair,
            ambient: source.ambient,
            translated: cell,
        })
    }
}

/// Re-translates a mesh shader together with its paired pixel shader (if any)
/// so arbitrary mesh outputs unread by the pixel shader are pruned under
/// D3D12's 32 KiB mesh output limit (`boxon_shader::emit::MESH_OUTPUT_LIMIT`).
#[cfg(windows)]
pub(crate) fn translate_linked(
    ms: &Shader,
    ps: Option<&Shader>,
) -> Option<(Arc<Shader>, Option<Arc<Shader>>)> {
    static LINKED: LazyLock<RwLock<HashMap<LinkedKey, Option<LinkedPair>, BuildHashKey>>> =
        LazyLock::new(|| RwLock::new(HashMap::with_hasher(BuildHashKey)));
    let key: LinkedKey = (ms.full_hash, ps.map(|p| p.full_hash));
    if let Some(hit) = LINKED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
    {
        return hit
            .as_ref()
            .map(|pair| (pair.mesh.clone(), pair.pixel.clone()));
    }
    let target = crate::host::host().map_or(boxon_shader::emit::Target::ANY, |h| h.target());
    let result = match boxon_shader::emit::translate_linked(
        &ms.container,
        ps.map(|p| p.container.as_slice()),
        target,
    ) {
        Ok((ms_host, ps_host)) => {
            let ms_bytes = boxon_shader::emit::mesh_output_bytes(&ms_host.dxil);
            let ms_orig = ms.translated()?;
            let ms_tables = crate::draw::TablePlan::new(&ms_orig.used, &ms_host.half_views);
            let ms_by_address = ms_host
                .user_data
                .iter()
                .any(|u| u.root == boxon_shader::RootType::MEMORY);
            let mesh = Shader::from_translated(
                ms,
                Translated {
                    host: ms_host,
                    used: ms_orig.used.clone(),
                    tables: ms_tables,
                    by_address: ms_by_address,
                    resource_heap: ms_orig.resource_heap,
                    writes_memory: ms_orig.writes_memory,
                    writes_buffer: ms_orig.writes_buffer,
                    writes_texture: ms_orig.writes_texture,
                },
            );
            let pixel = match (ps, ps_host) {
                (Some(p), Some(host)) => {
                    let ps_orig = p.translated()?;
                    let ps_tables = crate::draw::TablePlan::new(&ps_orig.used, &host.half_views);
                    let ps_by_address = host
                        .user_data
                        .iter()
                        .any(|u| u.root == boxon_shader::RootType::MEMORY);
                    Some(Shader::from_translated(
                        p,
                        Translated {
                            host,
                            used: ps_orig.used.clone(),
                            tables: ps_tables,
                            by_address: ps_by_address,
                            resource_heap: ps_orig.resource_heap,
                            writes_memory: ps_orig.writes_memory,
                            writes_buffer: ps_orig.writes_buffer,
                            writes_texture: ps_orig.writes_texture,
                        },
                    ))
                }
                _ => None,
            };
            tracing::info!(
                mesh = %ms.hash,
                pixel = ps.map_or("none", |p| p.hash.as_str()),
                bytes = ms_bytes,
                "mesh and pixel linked under 32 KiB output budget"
            );
            Some(LinkedPair { mesh, pixel })
        }
        Err(e) => {
            tracing::warn!(
                mesh = %ms.hash,
                pixel = ps.map_or("none", |p| p.hash.as_str()),
                error = %e,
                "linked mesh/pixel translation failed; using standalone translation"
            );
            None
        }
    };
    let out = result
        .as_ref()
        .map(|pair| (pair.mesh.clone(), pair.pixel.clone()));
    LINKED
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, result);
    out
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// Whether any stage is skipped (`shader.hair` or `BOXON_SKIP_PIPELINES`).
    #[cfg(windows)]
    skipped: bool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// As [`host_pipeline`], for a draw into render target and depth views of
/// the formats `bound`: if a bound view has another format than the title's
/// pipeline declares for its slot (`host::formats_differ`), the host
/// pipeline of the same shaders and state made for the bound formats
/// (`make::for_formats`). A draw whose views are as declared pays one
/// comparison of the nine words.
#[cfg(windows)]
pub(crate) fn host_pipeline_for<'a>(
    this: This,
    bound: &host::TargetFormats,
) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = &pipeline(this).host;
    if p.formats != *bound && host::formats_differ(&p.formats, bound) {
        return make::for_formats(p, bound);
    }
    make::ready(p)
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Milliseconds in which a recording thread waited for a host pipeline
/// since the last call (see [`make::take_waited_ms`]).
#[cfg(windows)]
pub(crate) fn take_waited_ms() -> f64 {
    make::take_waited_ms()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(windows)]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "BOXON_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(windows)]
fn skip_hashes() -> &'static std::collections::HashSet<String> {
    static HASHES: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let value = boxon_core::env::var_result("BOXON_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value).into_iter().collect()
    })
}

#[cfg(windows)]
fn skipped_shader_in(shaders: &[Arc<Shader>]) -> Option<&str> {
    let hashes = skip_hashes();
    shaders
        .iter()
        .find(|shader| shader.hair || !hashes.is_empty() && hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    skipped_shader_in(&p.shaders)
}

#[cfg(windows)]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && pipeline(this).skipped
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// A title pipeline's shaders (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn names(this: This) -> String {
    if this.is_null() {
        return "none".into();
    }
    pipeline(this).shaders.iter().map(|s| format!("{} {}", s.name(), s.hash)).collect()
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    make::early(&host);
    #[cfg(windows)]
    let skipped = skipped_shader_in(&shaders).is_some();
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
        #[cfg(windows)]
        skipped,
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

#[cfg(windows)]
fn accc_disabled() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| boxon_core::env::var_os("BOXON_ACCC").is_some_and(|v| v == "0"))
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let shader = copy("compute", &desc.stage);
    // A container of another compiler's code only (`ACCC`: vendor-proprietary
    // shader containers) does not run here: the title is told, and does
    // without (`BOXON_ACCC=1` takes them, their dispatches are dropped).
    #[cfg(windows)]
    if accc_disabled()
        && let Some(s) = &shader
        && boxon_shader::Container::parse(&s.container)
            .is_ok_and(|c| c.part(boxon_shader::FourCC::DXIL).is_none())
    {
        tracing::warn!(hash = %s.hash, "a compute pipeline without DXIL is not made");
        if !out.is_null() {
            // SAFETY: the title's out pointer.
            unsafe { *out = std::ptr::null() };
        }
        return E_NOTIMPL;
    }
    hand_out(
        shader.into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Actual unpadded byte size of a stream subobject (type dword included).
fn subobject_data_size(kind: u32, padded_size: usize) -> usize {
    match kind {
        8 => 332,
        17 => 12,
        _ => padded_size,
    }
}

/// Validates that a subobject at `at` fits within `total` bytes and returns the next offset.
fn subobject_end(at: usize, padded_size: usize, data_size: usize, total: usize) -> Option<usize> {
    let data_end = at.checked_add(data_size)?;
    if data_end > total {
        return None;
    }
    let padded_end = at.checked_add(padded_size)?;
    if padded_end <= total {
        Some(padded_end)
    } else if data_end == total {
        Some(total)
    } else {
        None
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        let data_size = subobject_data_size(kind, size);
        let Some(next) = subobject_end(at, size, data_size, desc.size) else {
            tracing::warn!(
                kind,
                at,
                size,
                data_size,
                total = desc.size,
                "pipeline subobject truncated past stream end; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8 and `next <= desc.size`.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at = next;
    }
    if shaders.len() == 2
        && shaders[0].stage == "pixel"
        && matches!(shaders[1].stage, "vertex" | "mesh")
    {
        shaders.swap(0, 1);
    }
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;
mod recipes;

pub use recipes::needed_shader_hashes;

/// Summary of an offline `boxon warm` run.
#[derive(Debug, Default, Clone, Copy)]
pub struct WarmStats {
    pub recipes: usize,
    pub matched: usize,
    pub built: usize,
    pub loaded: usize,
    pub missing_shaders: usize,
    pub shader_hits: u64,
    pub shader_misses: u64,
}

#[cfg(windows)]
fn stage_str(stage: &str) -> Option<&'static str> {
    match stage {
        "vertex" => Some("vertex"),
        "pixel" => Some("pixel"),
        "compute" => Some("compute"),
        "mesh" => Some("mesh"),
        "domain" => Some("domain"),
        "hull" => Some("hull"),
        "geometry" => Some("geometry"),
        _ => None,
    }
}

/// Offline pipeline pre-compilation (`boxon warm --used`): warms DXIL from
/// `shader_cache_dir`, compiles each recorded recipe into `ID3D12PipelineLibrary1`
/// using up to 8 64 MiB-stack worker threads, and flushes `host-pipelines.bin`.
#[cfg(windows)]
pub fn warm_used(
    containers: &HashMap<String, Vec<u8>>,
    shader_cache_dir: std::path::PathBuf,
    pipeline_cache_dir: std::path::PathBuf,
) -> Result<WarmStats, String> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    crate::shader_cache::use_shader_cache(shader_cache_dir);
    library::use_pipeline_cache(pipeline_cache_dir.clone());
    if crate::host::host().is_none() {
        return Err("no host D3D12 device".into());
    }

    let recipes = recipes::load_used_recipes(&pipeline_cache_dir);
    let total_recipes = recipes.len();
    let mut work: Vec<(Vec<Arc<Shader>>, Option<Vec<u8>>)> = Vec::new();
    let mut missing_shaders = 0usize;

    for recipe in recipes {
        let mut shaders = Vec::with_capacity(recipe.stages.len());
        let mut complete = true;
        for (stage_name, hash) in &recipe.stages {
            let Some(stage) = stage_str(stage_name) else {
                complete = false;
                break;
            };
            let Some(bytes) = containers.get(hash) else {
                complete = false;
                break;
            };
            shaders.push(shader(stage, bytes));
        }
        if !complete {
            missing_shaders += 1;
            continue;
        }
        work.push((shaders, recipe.graphics));
    }

    let matched = work.len();
    let made_before = library::MADE.load(Ordering::Relaxed);
    let loaded_before = library::LOADED.load(Ordering::Relaxed);
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 8);
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for i in 0..threads.min(matched.max(1)) {
            let work = &work;
            let next = &next;
            let _ = std::thread::Builder::new()
                .name(format!("boxon-warm-{i}"))
                .stack_size(64 << 20)
                .spawn_scoped(s, move || {
                    while let Some((shaders, g_bytes)) =
                        work.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        let graphics = g_bytes.as_deref().and_then(host::GraphicsState::decode);
                        if g_bytes.is_some() && graphics.is_none() {
                            continue;
                        }
                        let _ = host::HostPipeline::new(shaders, graphics.as_ref());
                    }
                });
        }
    });
    library::save(true);
    let built = (library::MADE.load(Ordering::Relaxed) - made_before) as usize;
    let loaded = (library::LOADED.load(Ordering::Relaxed) - loaded_before) as usize;
    let (shader_hits, shader_misses) = crate::shader_cache::counts();
    Ok(WarmStats {
        recipes: total_recipes,
        matched,
        built,
        loaded,
        missing_shaders,
        shader_hits,
        shader_misses,
    })
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
}

#[cfg(test)]
mod tests {
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout modern D3D12.X targets build: root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }

    #[test]
    fn shader_reuses_cached_entry() {
        let bytes = b"unique-shader-container-for-dedup-test";
        let a = shader("pixel", bytes);
        let b = shader("pixel", bytes);
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(a.hash, blake3::hash(bytes).to_hex()[..16]);
    }

    #[cfg(windows)]
    #[test]
    fn reversed_graphics_stream_stages_produce_same_pipeline_key() {
        let make_stream = |first_kind: u64, first: &[u8], second_kind: u64, second: &[u8]| {
            let mut stream = vec![0u8; 0x2b0];
            let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
            for (at, kind) in [
                (0x10, first_kind),
                (0x28, second_kind),
                (0x40, 3),
                (0x58, 4),
                (0x70, 5),
                (0x88, 8),
                (0x1d8, 9),
                (0x1e0, 10),
                (0x210, 21),
                (0x250, 17),
                (0x260, 12),
                (0x278, 14 | 3 << 32),
                (0x280, 15 | 28 << 32),
                (0x2a0, 1 << 32),
                (0x2a8, 16),
            ] {
                put(at, kind);
            }
            put(0x18, first.as_ptr() as u64);
            put(0x20, first.len() as u64);
            put(0x30, second.as_ptr() as u64);
            put(0x38, second.len() as u64);
            let desc = StreamDesc {
                size: stream.len(),
                stream: stream.as_ptr(),
            };
            let mut p = std::ptr::null();
            assert_eq!(
                create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
                S_OK
            );
            p
        };

        let (vs, ms, ps) = (
            b"reversed-stream-vs",
            b"reversed-stream-ms",
            b"reversed-stream-ps",
        );
        for (kind, name, producer) in [(1, "vertex", vs.as_slice()), (24, "mesh", ms.as_slice())] {
            let forward = make_stream(kind, producer, 2, ps);
            let reversed = make_stream(2, ps, kind, producer);
            assert_eq!(shaders(forward), [(name, producer.to_vec()), ("pixel", ps.to_vec())]);
            assert_eq!(shaders(reversed), shaders(forward));
            assert_eq!(pipeline(reversed).host.key(), pipeline(forward).host.key());
        }
    }

    #[test]
    fn subobject_bounds_rejects_truncation_and_accepts_unpadded_tail() {
        assert_eq!(subobject_end(0, 24, subobject_data_size(1, 24), 16), None);
        assert_eq!(subobject_end(0, 336, subobject_data_size(8, 336), 332), Some(332));
        assert_eq!(subobject_end(0, 16, subobject_data_size(17, 16), 12), Some(12));
        assert_eq!(subobject_end(0, 16, subobject_data_size(17, 16), 14), None);
        assert_eq!(subobject_end(0, 16, subobject_data_size(17, 16), 32), Some(16));
        assert_eq!(subobject_end(0, 336, subobject_data_size(8, 336), 360), Some(336));
    }
}

#[cfg(all(test, windows))]
mod depth_bounds_test;
