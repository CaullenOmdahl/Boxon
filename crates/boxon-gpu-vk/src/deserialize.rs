//! `BOXON_DESERIALIZE_CENSUS=<dir>` (diagnostics builds): does every pipeline the title asks for
//! through device methods 0x1c8 `DeserializeGraphicsPipelineStateX` and 0x218
//! `DeserializeComputePipelineStateX` (both refused, `device::refused_deserialize`) get made the
//! normal way in the same run (0x50/0x58/0x1f0/stream), from containers of the same shaders?
//!
//! A shader is known by the hash the console compiler writes into the first six instructions of
//! its code ([`identity`]): the deserialized code and the container's native program carry the
//! same words there, while the code after them differs (the driver's own compilation: 3 more
//! instructions before `s_inst_prefetch 3`, other registers; 2026-11-29 up-ports-3, offline
//! comparison of 957 descriptions against the shader store's 19,120 programs: 1,950 of 1,952
//! graphics stages and 42 of 42 compute stages have a container program with the same identity,
//! none has the same code). The report line (every 1,024 creations) counts, per slot,
//! descriptions whose every stage has a program made in this run, whether they were made in one
//! pipeline together, and those with the same code too. At the first report every distinct
//! description goes to `<dir>/descriptions.bin`, and whenever the count of those with a stage not
//! made changes, those to `<dir>/missing.bin` (from a thread of its own, rule 31): per
//! description u16 slot, u8 stage count, then per stage u8 name length, name, u32 code length,
//! code, u32 metadata length, metadata.
//!
//! Owner: up-ports-3 (loosepipe, 2026-11-29). Reason: upstream forks showed a container fallback for
//! 0x218 and none was checked for 0x1c8.
//! Removal: once 0x1c8/0x218 are implemented, or the answer is in the learnings
//! (upstream-review-1129.md, loosepipe) and nobody asks again.
//!
//! The description layout: a root signature, the
//! driver packet (pointer, size), metadata (pointer, size), then per stage (graphics: PS, VS, GS,
//! ES, HS, LS, FS; compute: CS) its code (pointer, size) and metadata (pointer, size).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use crate::pipeline::Shader;

type Key = [u8; 16];

fn key(bytes: &[u8]) -> Key {
    blake3::hash(bytes).as_bytes()[..16].try_into().expect("16 bytes")
}

const STAGES: [&str; 7] = ["ps", "vs", "gs", "es", "hs", "ls", "fs"];

/// A shader's identity: the hash bits of its first six instruction words (bytes 0-1, 8-13 and
/// 20-23; the others hold opcodes and operands, which differ between the two compilations).
fn identity(code: &[u8]) -> Option<Key> {
    let c = code.get(..24)?;
    let mut sig = [0u8; 12];
    sig[..2].copy_from_slice(&c[0..2]);
    sig[2..8].copy_from_slice(&c[8..14]);
    sig[8..].copy_from_slice(&c[20..24]);
    Some(key(&sig))
}

struct Stage {
    name: &'static str,
    code: Vec<u8>,
    meta: Vec<u8>,
}

#[derive(Default)]
struct Census {
    calls: [u64; 2],
    descs: HashMap<Key, (usize, Vec<Stage>)>,
    /// Containers already looked at: their programs' identities.
    containers: HashMap<String, Vec<Key>>,
    /// Identity -> full code hashes of the programs with it.
    programs: HashMap<Key, Vec<Key>>,
    /// Identity -> pipelines (creation index, ascending) holding it.
    pipelines: HashMap<Key, Vec<u32>>,
    created: u32,
    dumped: bool,
    /// Descriptions with a stage not made, at the last report.
    missing: usize,
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

fn dir() -> Option<&'static std::path::Path> {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| boxon_core::env::var_os("BOXON_DESERIALIZE_CENSUS").map(Into::into)).as_deref()
}

fn read(at: u64, len: u64) -> Option<Vec<u8>> {
    if at == 0 || len == 0 || len > 1 << 20 {
        return None;
    }
    let mut bytes = vec![0u8; len as usize];
    crate::safecopy::read_into(at as *const u8, &mut bytes).then_some(bytes)
}

/// A refused 0x1c8/0x218 call: its description is kept once.
pub(crate) fn described(slot: usize, desc: *const u8) {
    if dir().is_none() {
        return;
    }
    let compute = slot == 0x218;
    let names: &[&'static str] = if compute { &["cs"] } else { &STAGES };
    let Some(fields) = read(desc as u64, (5 + 4 * names.len() as u64) * 8) else { return };
    let f = |i: usize| u64::from_le_bytes(fields[8 * i..8 * i + 8].try_into().expect("8"));
    let mut stages = Vec::new();
    let mut whole = blake3::Hasher::new();
    for (i, name) in names.iter().enumerate() {
        let at = 5 + 4 * i;
        let Some(code) = read(f(at), f(at + 1)) else { continue };
        let meta = read(f(at + 2), f(at + 3)).unwrap_or_default();
        whole.update(name.as_bytes());
        whole.update(&code);
        stages.push(Stage { name, code, meta });
    }
    let id: Key = whole.finalize().as_bytes()[..16].try_into().expect("16");
    let mut c = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = c.get_or_insert_with(Census::default);
    c.calls[usize::from(compute)] += 1;
    c.descs.entry(id).or_insert((slot, stages));
}

/// A pipeline made the normal way, with these containers.
pub(crate) fn created(shaders: &[Arc<Shader>]) {
    if dir().is_none() {
        return;
    }
    let mut guard = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = guard.get_or_insert_with(Census::default);
    let index = c.created;
    c.created += 1;
    let mut keys = Vec::new();
    for s in shaders {
        if !c.containers.contains_key(&s.hash) {
            let mut ids = Vec::new();
            for p in s.programs().unwrap_or_default() {
                let Some(id) = identity(&p.code) else { continue };
                c.programs.entry(id).or_default().push(key(&p.code));
                ids.push(id);
            }
            c.containers.insert(s.hash.clone(), ids);
        }
        keys.extend(c.containers[&s.hash].iter().copied());
    }
    keys.sort_unstable();
    keys.dedup();
    for k in keys {
        c.pipelines.entry(k).or_default().push(index);
    }
    if !c.descs.is_empty() && c.created % 1024 == 0 {
        let missing = report(c);
        if !c.dumped {
            c.dumped = true;
            dump(c, "descriptions.bin", |_| true);
        }
        if missing.len() != c.missing {
            c.missing = missing.len();
            dump(c, "missing.bin", |id| missing.contains(id));
        }
    }
}

/// Writes the descriptions `take` picks to `<dir>/<name>` on a thread of its own (rule 31).
fn dump(c: &Census, name: &str, take: impl Fn(&Key) -> bool) {
    let mut out = Vec::new();
    for (_, (slot, stages)) in c.descs.iter().filter(|(id, _)| take(id)) {
        out.extend_from_slice(&(*slot as u16).to_le_bytes());
        out.push(stages.len() as u8);
        for s in stages {
            out.push(s.name.len() as u8);
            out.extend_from_slice(s.name.as_bytes());
            for b in [&s.code, &s.meta] {
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(b);
            }
        }
    }
    let Some(dir) = dir() else { return };
    let path = dir.join(name);
    std::thread::spawn(move || {
        let r = std::fs::create_dir_all(path.parent().expect("a folder")).and_then(|()| std::fs::write(&path, &out));
        tracing::warn!(path = %path.display(), bytes = out.len(), ok = r.is_ok(), "deserialize census: descriptions written");
    });
}

/// The report line; returns the descriptions with a stage not made.
fn report(c: &Census) -> HashSet<Key> {
    // Per slot (0x1c8, 0x218): descriptions, every stage made, made in one pipeline together,
    // every stage with the same code too, some stage not made (yet) in this run.
    let mut t = [[0u32; 5]; 2];
    let mut missing = Vec::new();
    let mut not_made = HashSet::new();
    for (id, (slot, stages)) in &c.descs {
        let r = &mut t[usize::from(*slot == 0x218)];
        r[0] += 1;
        let ids: Vec<Option<Key>> = stages.iter().map(|s| identity(&s.code).filter(|i| c.programs.contains_key(i))).collect();
        if ids.iter().all(Option::is_some) && !ids.is_empty() {
            r[1] += 1;
            let ids: Vec<Key> = ids.into_iter().flatten().collect();
            let together = c.pipelines.get(&ids[0]).is_some_and(|ps| {
                ps.iter().any(|p| ids[1..].iter().all(|k| c.pipelines.get(k).is_some_and(|l| l.binary_search(p).is_ok())))
            });
            r[2] += u32::from(together);
            let same = stages.iter().zip(&ids).all(|(s, i)| c.programs[i].contains(&key(&s.code)));
            r[3] += u32::from(same);
        } else {
            r[4] += 1;
            not_made.insert(*id);
            if missing.len() < 8 {
                let what: Vec<String> = stages.iter().zip(&ids).map(|(s, i)| format!("{} {} B {}", s.name, s.code.len(), if i.is_some() { "made" } else { "not made" })).collect();
                missing.push(what.join(", "));
            }
        }
    }
    tracing::warn!(
        calls_1c8 = c.calls[0],
        calls_218 = c.calls[1],
        created = c.created,
        containers = c.containers.len(),
        graphics = ?t[0],
        compute = ?t[1],
        missing = ?missing,
        "deserialize census [descriptions, every stage made, in one pipeline, same code, some stage not made]"
    );
    not_made
}
