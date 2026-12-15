//! The shader store's tool (vkback shaderstore.rs, shaderdb.rs):
//!
//! `vk-store warm [--keep N | --no-prune] [--host-max-wave <32|64>] [--no-rdna]`: translates every shader the store names (recorded pipelines and the `wanted`
//! list) into the translator key's database, with the translate-dir and dxil-probe the run uses
//! (`VKB_TRANSLATE_DIR`, `VKB_DXIL_PROBE`) and the switches it runs with (every one the translator
//! reads, through `translate-dir --fingerprint`): the database's name comes from
//! `shader::cache_folder`, the function the live renderer names it with, and the translations from
//! `Tools::prepare`. Nothing is linked or copied into a run folder: the run reads the same
//! database. Safe beside a running game (shaderdb.rs). Pipelines themselves are made in the run
//! (shaderstore.rs says why). A run folder given after `warm` is ignored (scripts from before
//! 2026-11-28 pass one). Then it removes old keys' databases as `prune` does, keeping the one it
//! warmed; `--no-prune` leaves them all.
//!
//! `vk-store prune [--keep N] [--dry-run]`: removes translations databases (with `-wal` / `-shm`)
//! beyond the N (default 4) most recently used, never the active key's and never `source.sqlite`
//! (shaderdb/prune.rs). `gc` is the harsher form: everything but the active key.
//!
//! `vk-store seed <dir>...`: adds every console shader container found under each `<dir>` (any
//! `containers/` folder below it: old run folders' `vk/containers/`) to the store, and names the
//! shaders those runs translated (`*.meta.json` in any `shader-cache/<folder>/` beside them) in
//! the `wanted` list, so the warm step translates them too.
//!
//! `vk-store import [<cache folder>... | -]`: the store's files from before 2026-11-28
//! (`containers/`, `states/`, `pipelines.jsonl`, `shaders.txt`, `cache/<folder>/`) into the
//! databases. The translations of the named cache folders, of every `tr-*` folder when none is
//! named, of none for `-` (the `loop-*` folders are keyed by a rule no build uses any more). The
//! files stay; what is in the databases already is left alone, so it can be run again.
//!
//! `vk-store stat [--check]`: what the databases hold; with `--check`, SQLite's integrity check.
//!
//! `vk-store bake-compute [--jobs N] [--db <tr-*.sqlite>] [--limit N]`: pre-compiles every
//! compute shader in the store into the active device's `VkPipelineCache` using the exact same
//! `umem` device and `pipejob` pipeline layout/builder as live runs.
//!
//! `vk-store bake-pipelines [--jobs N] [--db <tr-*.sqlite>] [--merge <source.sqlite>] [--limit N]`:
//! optionally merges recorded entries from another `source.sqlite`, then pre-compiles every
//! recorded graphics and compute pipeline into `VkPipelineCache`.
//!
//! The store is `VKB_SHADER_STORE` or `~/.local/share/boxon/shader-store`.
use ash::vk;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use vkback::pipejob::{self, Code, Gfx, Job};
use vkback::shader::{Containers, Tools};
use vkback::shaderdb::{self, Db, Kind, Write, prune};
use vkback::{layout, pipestate, shaderstore};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(store) = shaderstore::dir() else {
        eprintln!("vk-store: VKB_SHADER_STORE=0: no store");
        std::process::exit(2);
    };
    let r = match args.first().map(String::as_str) {
        Some("seed") if args.len() > 1 => seed(&store, &args[1..]),
        Some("seed-game") if args.len() > 1 => seed_game(&store, &args[1..]),
        Some("warm") => parse_warm_args(&args[1..]).and_then(|w| warm(&store, w)),
        Some("prune") => prune_cmd(&store, &args[1..]),
        Some("import") => import(&store, &args[1..]),
        Some("stat") => stat(&store, args.get(1).is_some_and(|a| a == "--check")),
        Some("gc") => gc(&store, &args[1..]),
        Some("bake-compute") => bake_compute(&store, &args[1..]),
        Some("bake-pipelines") => bake_pipelines(&store, &args[1..]),
        _ => {
            eprintln!(
                "usage: vk-store warm [--keep N | --no-prune] [--host-max-wave <32|64>] [--no-rdna] | vk-store seed <dir>... | vk-store seed-game <path>... | vk-store import [<cache folder>... | -] | vk-store stat [--check] | \
                 vk-store gc [--dry-run] | vk-store prune [--keep N] [--dry-run] | \
                 vk-store bake-compute [--jobs N] [--db <tr-*.sqlite>] [--limit N] | \
                 vk-store bake-pipelines [--jobs N] [--db <tr-*.sqlite>] [--merge <source.sqlite>] [--limit N]"
            );
            std::process::exit(2);
        }
    };
    if let Err(e) = r {
        eprintln!("vk-store: {e}");
        std::process::exit(1);
    }
}

/// A container's file name: `<stage>-<32 hex>.bin`.
fn container_name(name: &str) -> Option<(&str, &str)> {
    let (stage, hash) = name.strip_suffix(".bin")?.split_once('-')?;
    (is_hash(hash) && stage.bytes().all(|b| b.is_ascii_alphanumeric())).then_some((stage, hash))
}

fn is_hash(h: &str) -> bool {
    h.len() == 32 && h.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Collects writes and writes them some MB a transaction: a kill loses little, and another
/// process's writes get their turn.
struct Batch {
    db: Db,
    waiting: Vec<Write>,
    bytes: usize,
}

impl Batch {
    fn new(path: &Path, kind: Kind) -> Result<Batch, String> {
        Ok(Batch { db: Db::open(path, kind)?, waiting: vec![], bytes: 0 })
    }

    fn add(&mut self, w: Write, bytes: usize) -> Result<(), String> {
        self.waiting.push(w);
        self.bytes += bytes;
        if self.bytes >= 8 << 20 || self.waiting.len() >= 512 { self.flush() } else { Ok(()) }
    }

    fn flush(&mut self) -> Result<(), String> {
        self.db.write(&self.waiting)?;
        self.waiting.clear();
        self.bytes = 0;
        Ok(())
    }
}

fn seed(store: &Path, dirs: &[String]) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let mut out = Batch::new(&shaderstore::source_path(store), Kind::Source)?;
    let mut stage_of: HashMap<String, String> = out.db.containers()?.into_iter().map(|(st, h, _)| (h, st)).collect();
    let (mut added, mut seen_files) = (0u64, 0u64);
    let mut translated: BTreeSet<String> = BTreeSet::new();
    let mut stack: Vec<PathBuf> = dirs.iter().map(PathBuf::from).collect();
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        let name = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let in_containers = name == "containers";
        let in_cache = d.parent().and_then(|p| p.file_name()).is_some_and(|n| n == "shader-cache");
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            let fname = e.file_name().to_string_lossy().into_owned();
            if ft.is_dir() {
                // Not into a store, translator scratch, or saves (<scratch>/saves/user is the user's).
                if !fname.starts_with('.') && fname != "shader-store" && fname != "saves" && fname != "dxil" && !fname.starts_with("rectgs-") {
                    stack.push(e.path());
                }
                continue;
            }
            if in_containers {
                if let Some((st, h)) = container_name(&fname) {
                    seen_files += 1;
                    if !stage_of.contains_key(h)
                        && let Ok(code) = std::fs::read(e.path()) {
                            let n = code.len();
                            out.add(Write::Container { stage: st.to_owned(), hash: h.to_owned(), code: Arc::new(code) }, n)?;
                            stage_of.insert(h.to_owned(), st.to_owned());
                            added += 1;
                        }
                }
            } else if in_cache
                && let Some(h) = fname.strip_suffix(".meta.json").filter(|h| h.len() == 32) {
                    translated.insert(h.to_owned());
                }
        }
    }
    let have: HashSet<(String, String)> = out.db.wanted()?.into_iter().collect();
    let (mut newly, mut no_container) = (0, 0);
    for h in &translated {
        match stage_of.get(h) {
            Some(st) if !have.contains(&(st.clone(), h.clone())) => {
                out.add(Write::Wanted { stage: st.clone(), hash: h.clone() }, 0)?;
                newly += 1;
            }
            Some(_) => {}
            None => no_container += 1,
        }
    }
    out.flush()?;
    println!(
        "vk-store seed: {seen_files} container files seen, {added} new in the store ({} in all); {} translated shaders found, {newly} new in the wanted list ({} in all, {no_container} without a container); {:.1} s",
        stage_of.len(),
        translated.len(),
        have.len() + newly,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn collect_game_files(paths: &[String]) -> Vec<PathBuf> {
    const MAX_FILE: u64 = 2 << 30;
    let mut files = Vec::new();
    let mut stack: Vec<PathBuf> = paths.iter().map(PathBuf::from).collect();
    while let Some(p) = stack.pop() {
        if p.is_file() {
            if std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0) <= MAX_FILE {
                files.push(p);
            }
            continue;
        }
        let Ok(rd) = std::fs::read_dir(&p) else { continue };
        for ent in rd.flatten() {
            let Ok(ft) = ent.file_type() else { continue };
            let name = ent.file_name().to_string_lossy().into_owned();
            if ft.is_dir() {
                if !name.starts_with('.') && name != "shader-store" && name != "saves" {
                    stack.push(ent.path());
                }
            } else if ft.is_file() && ent.metadata().map(|m| m.len()).unwrap_or(0) <= MAX_FILE {
                files.push(ent.path());
            }
        }
    }
    files.sort();
    files
}

fn extract_sgd5_containers(data: &[u8]) -> Vec<Vec<u8>> {
    const MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
    const MAX_UNPACKED: usize = 64 << 20;
    let u32_at = |o: usize| -> Option<usize> {
        data.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
    };
    let mut out = Vec::new();
    if memchr::memmem::find(data, b"SGD5").is_none() {
        return out;
    }
    for at in memchr::memmem::find_iter(data, &MARKER) {
        let Some(prev_at) = at.checked_sub(4) else { continue };
        let (Some(n), Some(n2), Some(unpacked_size)) = (u32_at(prev_at), u32_at(at + 4), u32_at(at + 8)) else {
            continue;
        };
        if n != n2 || n < 12 || unpacked_size > MAX_UNPACKED {
            continue;
        }
        let Some(packed) = data.get(at + 12..at + n) else { continue };
        if let Ok(unpacked) = miniz_oxide::inflate::decompress_to_vec_with_limit(packed, unpacked_size)
            && unpacked.len() == unpacked_size
        {
            out.push(unpacked);
        }
    }
    out
}

fn seed_game(store: &Path, paths: &[String]) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let source = shaderstore::source_path(store);
    let mut out = Batch::new(&source, Kind::Source)?;
    let mut known: HashSet<(String, String)> = shaderdb::with(&source, Kind::Source, |d| d.containers())?
        .into_iter()
        .map(|(st, h, _)| (st, h))
        .collect();

    let files = collect_game_files(paths);
    let total_files = files.len();
    let (mut seen, mut added) = (0u64, 0u64);
    eprintln!("vk-store seed-game: 0/{total_files}");

    let mut ingest = |bytes: &[u8]| -> Result<(), String> {
        let Some(stage) = vkback::fmt::container_stage(bytes) else {
            return Ok(());
        };
        seen += 1;
        let hash = shaderstore::hex(&shaderstore::hash16(bytes));
        if known.insert((stage.to_owned(), hash.clone())) {
            out.add(Write::Container { stage: stage.to_owned(), hash, code: Arc::new(bytes.to_vec()) }, bytes.len())?;
            added += 1;
        }
        Ok(())
    };

    for (idx, path) in files.iter().enumerate() {
        if let Ok(data) = std::fs::read(path) {
            for unpacked in extract_sgd5_containers(&data) {
                ingest(&unpacked)?;
            }
            for off in memchr::memmem::find_iter(&data, b"DXBC") {
                if let Some(sz) = vkback::fmt::container_size(&data[off..]) {
                    ingest(&data[off..off + sz])?;
                }
            }
        }
        eprintln!("vk-store seed-game: {}/{total_files}", idx + 1);
    }
    out.flush()?;
    println!(
        "vk-store seed-game: {seen} containers scanned -> {added} new ({} in store) in {:.1} s",
        known.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Where the translations databases are: `VKB_LIVE_CACHE` as the live renderer reads it
/// (vkback-unix), else the store's.
fn db_base(store: &Path) -> PathBuf {
    std::env::var_os("VKB_LIVE_CACHE").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| shaderstore::db_base(store))
}

fn parse_keep(value: Option<&String>) -> Result<usize, String> {
    let value = value.ok_or("missing value for --keep")?;
    value.parse().map_err(|_| format!("bad --keep: {value}"))
}

#[derive(Debug, PartialEq, Eq)]
struct WarmArgs {
    keep: Option<usize>,
    host_max_wave: Option<u32>,
    no_rdna: bool,
}

/// How many databases `warm` leaves (`keep`), plus optional host wave/RDNA overrides for
/// cross-warming (`#497`). One other word (an old script's run folder) is ignored.
fn parse_warm_args(args: &[String]) -> Result<WarmArgs, String> {
    let (mut keep, mut no_prune, mut folder) = (prune::KEEP, false, false);
    let mut host_max_wave: Option<u32> = None;
    let mut no_rdna = false;
    let mut args = args.iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--keep" => keep = parse_keep(args.next())?,
            "--no-prune" => no_prune = true,
            "--host-max-wave" => {
                let raw = args.next().ok_or("--host-max-wave requires 32 or 64")?;
                match raw.parse::<u32>() {
                    Ok(32) => host_max_wave = Some(32),
                    Ok(64) => host_max_wave = Some(64),
                    _ => return Err(format!("--host-max-wave expects 32 or 64, got {raw:?}")),
                }
            }
            "--no-rdna" => no_rdna = true,
            other if !other.starts_with('-') && !folder => folder = true,
            other => return Err(format!("unknown option for warm: {other}")),
        }
    }
    Ok(WarmArgs { keep: (!no_prune).then_some(keep), host_max_wave, no_rdna })
}

fn resolve_warm_profile(args: &WarmArgs) -> umem::derivatives::HostShaderProfile {
    let mut profile = vkback::shader::selected_gpu_profile();
    if let Some(w) = args.host_max_wave {
        profile.subgroup = if w == 32 {
            umem::gpusel::SubgroupLimits { min: 32, max: 32, stages: umem::gpusel::SubgroupLimits::ENGINE_STAGES }
        } else {
            umem::gpusel::SubgroupLimits::RDNA
        };
    }
    if args.no_rdna {
        profile.is_rdna = false;
    }
    profile
}

/// Applies retention to the translations folder, sparing `active`'s database.
fn prune_dbs(store: &Path, keep: usize, active: Option<&Path>, dry_run: bool) -> Result<(), String> {
    let base = db_base(store);
    let protect = active.and_then(|p| p.file_stem()).and_then(|s| s.to_str());
    let (databases, bytes) = prune::prune(&base, keep, protect, dry_run, &mut |line| println!("  {line}"))?;
    println!(
        "vk-store prune: {} {databases} old databases ({:.1} MB) in {}; keeping the {keep} newest and {}",
        if dry_run { "would remove" } else { "removed" },
        bytes as f64 / 1048576.0,
        base.display(),
        protect.unwrap_or("no active key (unresolved)")
    );
    Ok(())
}

fn prune_cmd(store: &Path, raw_args: &[String]) -> Result<(), String> {
    let (mut keep, mut dry_run) = (prune::KEEP, false);
    let mut args = raw_args.iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--keep" => keep = parse_keep(args.next())?,
            "--dry-run" => dry_run = true,
            other => return Err(format!("unknown option for prune: {other}")),
        }
    }
    // As in `warm`: the overlay's RT switch is part of the active key.
    vkback::config_overlay::init_once();
    let active = resolve_tr_db(store, None, vkback::shader::selected_gpu_profile()).ok().map(|(db, _, _)| db);
    prune_dbs(store, keep, active.as_deref(), dry_run)
}

/// Preloads and translates every shader in `store` into the active translator fingerprint's
/// `tr-*.sqlite` database, then keeps the `keep` most recently used databases (`None`: all).
fn warm(store: &Path, warm_args: WarmArgs) -> Result<(), String> {
    let keep = warm_args.keep;
    let t0 = std::time::Instant::now();
    // INVARIANT: Initialize `config_overlay` (`overlay.conf` / `BOXON_RT`) before `resolve_tr_db`
    // so `apply_rt_env` selects the exact same `RT=1` / `RT=0` translation DB as `BakeDevice::open`
    // and live runs, then read-only `preload()` once before `usable()` so locked/unreadable DBs
    // return `Err` instead of silently reporting `0/<total>` and re-querying read-write per shader.
    vkback::config_overlay::init_once();
    let profile = resolve_warm_profile(&warm_args);
    let (db, translate_dir, probe) = resolve_tr_db(store, None, profile)?;
    let source = shaderstore::source_path(store);
    let tools = Tools::offline(Containers::Store(Some(source.clone())), db.clone(), translate_dir, probe)
        .with_host_profile(profile);
    let missing = tools.missing();
    if !missing.is_empty() {
        return Err(format!("warm: {}", missing.join("; ")));
    }
    let swept = tools.sweep_scratch();
    let wanted = shaderstore::wanted_shaders(&source)?;
    let recorded = shaderstore::entries(&source)?.len();
    let containers = shaderdb::with(&source, Kind::Source, |d| d.containers())?;
    tools.mem.containers_known(containers.iter().map(|(st, h, _)| format!("{st}-{h}")));
    let mut all_wanted: BTreeSet<(String, String)> = wanted.into_iter().collect();
    for (st, h, _) in &containers {
        all_wanted.insert((st.clone(), h.clone()));
    }
    let have: Vec<(String, String)> = all_wanted.iter().filter(|(st, h)| tools.container_written(st, h)).cloned().collect();
    let total = have.len();
    let no_container = all_wanted.len() - total;
    tools.preload()?;
    let cached = have.iter().filter(|(st, h)| tools.usable(st, h)).count();
    eprintln!("vk-store warm: {cached}/{total}");
    let done = std::sync::atomic::AtomicUsize::new(cached);
    let last_reported = std::sync::atomic::AtomicUsize::new(cached);
    let ok = tools.prepare_with_progress(&have, &|added| {
        let cur = done.fetch_add(added, std::sync::atomic::Ordering::Relaxed) + added;
        let prev = last_reported.load(std::sync::atomic::Ordering::Relaxed);
        if (cur >= prev + 64 || cur >= total)
            && last_reported
                .compare_exchange(
                    prev,
                    cur,
                    std::sync::atomic::Ordering::Relaxed,
                    std::sync::atomic::Ordering::Relaxed,
                )
                .is_ok()
        {
            eprintln!("vk-store warm: {cur}/{total}");
        }
    });
    let t_translate = t0.elapsed();
    let failed = have.iter().filter(|(st, h)| !tools.usable(st, h)).count();
    if total > 0 {
        eprintln!("vk-store warm: {total}/{total}");
    }
    println!(
        "vk-store warm: {total} shaders -> {cached} cached, {ok} translated, {failed} failed, {no_container} missing ({recorded} pipelines) in {} ({:.1} s; remade {}, db_err {}, swept {swept}, {:.1} s total)",
        db.display(),
        t_translate.as_secs_f64(),
        vkback::shader::cache_remade_report(),
        vkback::shader::DB_ERRORS.load(std::sync::atomic::Ordering::Relaxed),
        t0.elapsed().as_secs_f64()
    );
    // INVARIANT (store-retention): the database just warmed is stamped as used and protected,
    // however old its rows are; a failed cleanup does not fail a warm that succeeded.
    if let Err(e) = prune::touch(&db) {
        eprintln!("vk-store: warning: cannot mark {} as used: {e}", db.display());
    }
    if let Some(keep) = keep
        && let Err(e) = prune_dbs(store, keep, Some(&db), false)
    {
        eprintln!("vk-store: warning: prune: {e}");
    }
    Ok(())
}

fn import(store: &Path, folders: &[String]) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let source = shaderstore::source_path(store);
    let mut out = Batch::new(&source, Kind::Source)?;
    // Containers and states: a file each.
    let known: HashSet<(String, String)> = out.db.containers()?.into_iter().map(|(st, h, _)| (st, h)).collect();
    let (mut containers, mut states, mut unreadable) = (0u64, 0u64, 0u64);
    let mut vertex: HashSet<String> = known.iter().filter(|(st, _)| st == "vertex").map(|(_, h)| h.clone()).collect();
    for e in std::fs::read_dir(store.join("containers")).into_iter().flatten().flatten() {
        let fname = e.file_name().to_string_lossy().into_owned();
        let Some((st, h)) = container_name(&fname) else { continue };
        if st == "vertex" {
            vertex.insert(h.to_owned());
        }
        if known.contains(&(st.to_owned(), h.to_owned())) {
            continue;
        }
        match std::fs::read(e.path()) {
            // The name is the content's hash: a file that does not match it is not that container.
            Ok(code) if shaderstore::hex(&shaderstore::hash16(&code)) == h => {
                let n = code.len();
                out.add(Write::Container { stage: st.to_owned(), hash: h.to_owned(), code: Arc::new(code) }, n)?;
                containers += 1;
            }
            _ => unreadable += 1,
        }
    }
    let known_states: HashSet<String> = out.db.states()?.into_iter().map(|(h, _)| h).collect();
    for e in std::fs::read_dir(store.join("states")).into_iter().flatten().flatten() {
        let fname = e.file_name().to_string_lossy().into_owned();
        let Some(h) = fname.strip_suffix(".bin").filter(|h| is_hash(h) && !known_states.contains(*h)) else { continue };
        match std::fs::read(e.path()) {
            Ok(blob) if shaderstore::hex(&shaderstore::hash16(&blob)) == h => {
                let n = blob.len();
                out.add(Write::State { hash: h.to_owned(), blob }, n)?;
                states += 1;
            }
            _ => unreadable += 1,
        }
    }
    let (mut pipelines, mut wanted) = (0u64, 0u64);
    for line in std::fs::read_to_string(store.join("pipelines.jsonl")).unwrap_or_default().lines() {
        if let Some(e) = shaderstore::Entry::parse(line) {
            out.add(Write::Pipeline { key: e.key(), line: e.line() }, line.len())?;
            pipelines += 1;
        }
    }
    for line in std::fs::read_to_string(store.join("shaders.txt")).unwrap_or_default().lines() {
        if let Some((st, h)) = line.trim().split_once('-').filter(|(_, h)| is_hash(h)) {
            out.add(Write::Wanted { stage: st.to_owned(), hash: h.to_owned() }, 0)?;
            wanted += 1;
        }
    }
    out.flush()?;
    println!(
        "vk-store import: {} read: {containers} containers and {states} states new ({unreadable} files unreadable or not their name's content), {pipelines} pipeline lines and {wanted} wanted shaders offered; now {} containers, {} states, {} pipelines, {} wanted; {:.1} s",
        store.display(),
        out.db.count("containers")?,
        out.db.count("states")?,
        out.db.count("pipelines")?,
        out.db.count("wanted")?,
        t0.elapsed().as_secs_f64()
    );
    // Translations: the named cache folders, every tr-* one, or none.
    let cache = store.join("cache");
    let names: Vec<String> = match folders {
        [one] if one == "-" => vec![],
        [] => std::fs::read_dir(&cache).into_iter().flatten().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.starts_with("tr-")).collect(),
        named => named.to_vec(),
    };
    for folder in names {
        import_translations(&cache.join(&folder), &shaderdb::tr_path(&shaderstore::db_base(store), &folder), &source, &vertex)?;
    }
    Ok(())
}

/// One cache folder of files (`<hash>.meta.json`, `<hash>.spv` or `<hash>.b32.spv`,
/// `dxil/<hash>.dxil`, `rectgs-<tool>/<vs>-<ps>.spv`) into the database `db`. Each entry is checked
/// as the renderer checks it; a vertex shader's meta gets its container's input signature, as a
/// translation made now has it (`shader::checked_meta`).
fn import_translations(dir: &Path, db: &Path, source: &Path, vertex: &HashSet<String>) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let mut out = Batch::new(db, Kind::Translations)?;
    let src = Db::open(source, Kind::Source)?;
    let (mut shaders, mut bad, mut have, mut rect) = (0u64, 0u64, 0u64, 0u64);
    let mut first_bad = None;
    for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten() {
        let fname = e.file_name().to_string_lossy().into_owned();
        if let Some(tool) = fname.strip_prefix("rectgs-") {
            for f in std::fs::read_dir(e.path()).into_iter().flatten().flatten() {
                let name = f.file_name().to_string_lossy().into_owned();
                let Some((vs, ps)) = name.strip_suffix(".spv").and_then(|n| n.split_once('-')) else { continue };
                // Not the stages' temporary files (`<tag>.<pid>.tmp.spv`).
                if !is_hash(vs) || !(is_hash(ps) || ps == "none") {
                    continue;
                }
                match std::fs::read(f.path()).map_err(|e| e.to_string()).and_then(|b| vkback::shader::spirv_words(&b).map(|_| b)) {
                    Ok(b) => {
                        let n = b.len();
                        out.add(Write::RectGs { tool: tool.to_owned(), vs: vs.to_owned(), ps: ps.to_owned(), spirv: Arc::new(b) }, n)?;
                        rect += 1;
                    }
                    Err(_) => bad += 1,
                }
            }
            continue;
        }
        let Some(hash) = fname.strip_suffix(".meta.json").filter(|h| is_hash(h)) else { continue };
        let Ok(meta) = std::fs::read(e.path()) else { continue };
        for (base, spv) in [(0u32, dir.join(format!("{hash}.spv"))), (32, dir.join(format!("{hash}.b32.spv")))] {
            let Ok(spirv) = std::fs::read(&spv) else { continue };
            if out.db.interface(hash, base)?.is_some() {
                have += 1;
                continue;
            }
            let container = if base == 0 && vertex.contains(hash) { src.container("vertex", hash)? } else { None };
            match vkback::shader::checked_meta(&meta, &spirv, container.as_deref()) {
                Ok(meta) => {
                    let dxil = std::fs::read(dir.join("dxil").join(format!("{hash}.dxil"))).ok();
                    let n = meta.len() + spirv.len() + dxil.as_ref().map_or(0, Vec::len);
                    out.add(Write::Shader { hash: hash.to_owned(), base, meta, spirv: Arc::new(spirv), dxil }, n)?;
                    shaders += 1;
                }
                Err(why) => {
                    bad += 1;
                    first_bad.get_or_insert(format!("{hash}: {why}"));
                }
            }
        }
    }
    out.flush()?;
    println!(
        "vk-store import: {} -> {}: {shaders} translations and {rect} rectangle stages offered, {have} already there, {bad} unusable left out{}; now {} translations, {} DXIL, {} rectangle stages; {:.1} s",
        dir.display(),
        db.display(),
        first_bad.map(|b| format!(" (first: {b})")).unwrap_or_default(),
        out.db.count("shaders")?,
        out.db.count("dxil")?,
        out.db.count("rectgs")?,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn stat(store: &Path, check: bool) -> Result<(), String> {
    let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len()) as f64 / (1 << 20) as f64;
    let checked = |d: &Db| if check { d.integrity().map(|r| format!(", integrity check: {r}")) } else { Ok(String::new()) };
    let source = shaderstore::source_path(store);
    if source.exists() {
        let d = Db::open(&source, Kind::Source)?;
        println!("{}: {:.1} MB, {} containers, {} states, {} pipelines, {} wanted{}", source.display(), size(&source), d.count("containers")?, d.count("states")?, d.count("pipelines")?, d.count("wanted")?, checked(&d)?);
    } else {
        println!("{}: not there", source.display());
    }
    let base = db_base(store);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&base).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "sqlite")).collect();
    files.sort();
    for p in files {
        let d = Db::open(&p, Kind::Translations)?;
        println!("{}: {:.1} MB, {} translations, {} DXIL, {} rectangle stages{}", p.display(), size(&p), d.count("shaders")?, d.count("dxil")?, d.count("rectgs")?, checked(&d)?);
    }
    Ok(())
}

struct BakeArgs {
    jobs: usize,
    db: Option<PathBuf>,
    merge: Option<PathBuf>,
    limit: Option<usize>,
}

fn parse_bake_args(args: &[String], allow_merge: bool) -> Result<BakeArgs, String> {
    let mut out = BakeArgs { jobs: pipejob::busy_threads().max(1), db: None, merge: None, limit: None };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let val = args.get(i + 1).ok_or_else(|| format!("missing value for {flag}"))?;
        match flag {
            "--jobs" => out.jobs = val.parse::<usize>().map_err(|_| format!("bad --jobs: {val}"))?.max(1),
            "--db" => out.db = Some(PathBuf::from(val)),
            "--limit" => out.limit = Some(val.parse::<usize>().map_err(|_| format!("bad --limit: {val}"))?),
            "--merge" if allow_merge => out.merge = Some(PathBuf::from(val)),
            other => return Err(format!("unknown option: {other}")),
        }
        i += 2;
    }
    Ok(out)
}

fn resolve_tr_db(
    store: &Path,
    explicit_db: Option<&Path>,
    profile: umem::derivatives::HostShaderProfile,
) -> Result<(PathBuf, PathBuf, PathBuf), String> {
    let translate_dir: PathBuf = std::env::var_os("VKB_TRANSLATE_DIR")
        .filter(|v| !v.is_empty())
        .map(Into::into)
        .or_else(|| vkback::shader::installed_tool("translate-dir"))
        .unwrap_or_else(|| {
            let bin = format!("translate-dir{}", std::env::consts::EXE_SUFFIX);
            let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
            let root = manifest.join("../../target/release").join(&bin);
            if root.is_file() {
                return root;
            }
            let legacy = manifest.join("translate/target/release").join(&bin);
            if legacy.is_file() { legacy } else { root }
        });
    let probe: PathBuf = std::env::var_os("VKB_DXIL_PROBE")
        .filter(|v| !v.is_empty())
        .map(Into::into)
        .or_else(|| vkback::shader::installed_tool("dxil-probe"))
        .unwrap_or_else(|| vkback::shader::default_tool_path("dxil-probe"));
    if let Some(p) = explicit_db {
        return Ok((p.to_path_buf(), translate_dir, probe));
    }
    match vkback::shader::cache_folder_for_profile(&translate_dir, &probe, profile) {
        Ok((folder, _)) => Ok((shaderdb::tr_path(&db_base(store), &folder), translate_dir, probe)),
        Err(e) => {
            let mut trs: Vec<PathBuf> = std::fs::read_dir(db_base(store))
                .into_iter()
                .flatten()
                .flatten()
                .map(|ent| ent.path())
                .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("tr-") && n.ends_with(".sqlite")))
                .collect();
            trs.sort();
            if trs.len() == 1 {
                eprintln!("vk-store: using sole translation db {} ({e})", trs[0].display());
                Ok((trs.pop().unwrap(), translate_dir, probe))
            } else {
                Err(format!("cannot resolve translation db ({e}); pass --db <tr-*.sqlite>"))
            }
        }
    }
}

struct BakeDevice {
    _mem: Arc<umem::Memory>,
    dev: vkback::dev::Dev,
    base_layout: layout::Layout,
    pcache: vk::PipelineCache,
    pcache_path: PathBuf,
    before_bytes: u64,
}

impl BakeDevice {
    fn open() -> Result<Self, String> {
        vkback::config_overlay::init_once();
        if let Some(reason) = pipejob::cache_skip_reason(
            std::env::var("MESA_VK_TRACE").ok().as_deref(),
            std::env::var("ENABLE_VULKAN_RENDERDOC_CAPTURE").ok().as_deref(),
        ) {
            return Err(format!("refusing to bake pipeline cache: {reason}"));
        }
        let mem = Arc::new(
            umem::Memory::new(umem::Config {
                full_features: true,
                vram_headroom: 512 << 20,
                ..Default::default()
            })
            .map_err(|e| format!("umem: {e}"))?,
        );
        let dev = vkback::dev::Dev::from_umem(mem.clone())?;
        let props = unsafe { dev.instance.get_physical_device_properties(dev.phys) };
        let pcache_path = pipejob::cache_path(&props).ok_or("cannot determine pipeline cache path ($HOME/$XDG_CACHE_HOME)")?;
        let (pcache, how) = pipejob::load_cache(&dev.dev, Some(&pcache_path), None);
        let before_bytes = match how {
            pipejob::CacheLoad::Loaded(n) => n,
            pipejob::CacheLoad::TooBig(n) => {
                eprintln!(
                    "vk-store: warning: existing pipeline cache {} is {:.1} MB (> {} MB limit); rebuilding fresh cache",
                    pcache_path.display(),
                    n as f64 / 1048576.0,
                    pipejob::MAX_CACHE_BYTES >> 20
                );
                0
            }
            pipejob::CacheLoad::Empty | pipejob::CacheLoad::Skipped(_) => 0,
        };
        let heap_slots = std::env::var("VKB_HEAP_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(1_245_184);
        let base_layout = layout::make(&dev, heap_slots)?;
        Ok(Self { _mem: mem, dev, base_layout, pcache, pcache_path, before_bytes })
    }

    fn save_and_close(self) -> Result<usize, String> {
        let bytes = pipejob::save_cache(&self.dev.dev, self.pcache, &self.pcache_path)?;
        unsafe {
            self.dev.dev.destroy_pipeline_cache(self.pcache, None);
            self.dev.dev.destroy_pipeline_layout(self.base_layout.pipe, None);
            for s in self.base_layout.sets {
                self.dev.dev.destroy_descriptor_set_layout(s, None);
            }
        }
        Ok(bytes)
    }
}

fn destroy_part(dev: &ash::Device, layout: vk::PipelineLayout, set2: vk::DescriptorSetLayout, samplers: Vec<vk::Sampler>) {
    unsafe {
        dev.destroy_pipeline_layout(layout, None);
        dev.destroy_descriptor_set_layout(set2, None);
        for s in samplers {
            dev.destroy_sampler(s, None);
        }
    }
}

fn merge_dbs(dst_path: &Path, src_path: &Path) -> Result<(u64, u64, u64, u64), String> {
    let src = Db::open(src_path, Kind::Source)?;
    let mut dst = Batch::new(dst_path, Kind::Source)?;
    let known_c: HashSet<(String, String)> = dst.db.containers()?.into_iter().map(|(st, h, _)| (st, h)).collect();
    let known_s: HashSet<String> = dst.db.states()?.into_iter().map(|(h, _)| h).collect();
    let mut known_p: HashSet<[u8; 16]> = dst.db.pipelines()?.iter().filter_map(|l| shaderstore::Entry::parse(l)).map(|e| e.key()).collect();
    let known_w: HashSet<(String, String)> = dst.db.wanted()?.into_iter().collect();

    let (mut ac, mut as_, mut ap, mut aw) = (0u64, 0u64, 0u64, 0u64);
    for (st, h, _) in src.containers()? {
        if known_c.contains(&(st.clone(), h.clone())) {
            continue;
        }
        if let Some(code) = src.container(&st, &h)? {
            let n = code.len();
            dst.add(Write::Container { stage: st, hash: h, code: Arc::new(code) }, n)?;
            ac += 1;
        }
    }
    for (h, blob) in src.states()? {
        if !known_s.contains(&h) {
            let n = blob.len();
            dst.add(Write::State { hash: h, blob }, n)?;
            as_ += 1;
        }
    }
    for line in src.pipelines()? {
        if let Some(e) = shaderstore::Entry::parse(&line) {
            let k = e.key();
            if known_p.insert(k) {
                let n = line.len();
                dst.add(Write::Pipeline { key: k, line: e.line() }, n)?;
                ap += 1;
            }
        }
    }
    for (st, h) in src.wanted()? {
        if !known_w.contains(&(st.clone(), h.clone())) {
            dst.add(Write::Wanted { stage: st, hash: h }, 0)?;
            aw += 1;
        }
    }
    dst.flush()?;
    Ok((ac, as_, ap, aw))
}

fn merge_source(store: &Path, other: &Path) -> Result<(), String> {
    let source = shaderstore::source_path(store);
    let (ac, as_, ap, aw) = merge_dbs(&source, other)?;
    println!(
        "vk-store merge: {} -> {}: +{ac} containers, +{as_} states, +{ap} pipelines, +{aw} wanted",
        other.display(),
        source.display()
    );
    Ok(())
}

fn bake_compute(store: &Path, raw_args: &[String]) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let args = parse_bake_args(raw_args, false)?;
    let profile = vkback::shader::selected_gpu_profile();
    let (db, translate_dir, probe) = resolve_tr_db(store, args.db.as_deref(), profile)?;
    let source = shaderstore::source_path(store);
    let tools = Tools::offline(Containers::Store(Some(source.clone())), db.clone(), translate_dir, probe)
        .with_host_profile(profile);
    tools.preload()?;
    let mut hashes: Vec<String> = shaderdb::with(&source, Kind::Source, |d| d.containers())?
        .into_iter()
        .filter(|(st, _, _)| st == "compute")
        .map(|(_, h, _)| h)
        .collect();
    hashes.sort();
    hashes.dedup();
    if let Some(limit) = args.limit {
        hashes.truncate(limit);
    }
    let bd = BakeDevice::open()?;
    let pcache_path = bd.pcache_path.clone();
    let before_mb = bd.before_bytes as f64 / 1048576.0;
    let total = hashes.len();
    let (next, compiled, untranslated, failed) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    eprintln!("vk-store bake-compute: {} ({total} compute shaders, {} jobs, cache {:.1} MB)", bd.dev.name, args.jobs, before_mb);

    std::thread::scope(|s| {
        for _ in 0..args.jobs {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(hash) = hashes.get(i) else { break };
                let Some(tr) = tools.ready("compute", hash).or_else(|| tools.obtain("compute", hash).ok()) else {
                    untranslated.fetch_add(1, Relaxed);
                    continue;
                };
                match layout::pipeline_layout_for(&bd.dev, bd.base_layout.sets, &[(*tr).clone()]) {
                    Ok((pipe_layout, set2, samplers)) => {
                        let job = Job {
                            id: 0,
                            n: 0,
                            stages: vec![(vk::ShaderStageFlags::COMPUTE, Code::Db(tools.clone(), "compute".into(), hash.clone()), tr.waves)],
                            layout: pipe_layout,
                            sampler_key: [0; 16],
                            gfx: None,
                        };
                        match pipejob::make(&bd.dev.dev, bd.pcache, &job) {
                            Ok(p) => {
                                unsafe { bd.dev.dev.destroy_pipeline(p, None) };
                                compiled.fetch_add(1, Relaxed);
                            }
                            Err(e) => {
                                failed.fetch_add(1, Relaxed);
                                first_err.lock().unwrap().get_or_insert_with(|| format!("{hash}: {e}"));
                            }
                        }
                        destroy_part(&bd.dev.dev, pipe_layout, set2, samplers);
                    }
                    Err(e) => {
                        failed.fetch_add(1, Relaxed);
                        first_err.lock().unwrap().get_or_insert_with(|| format!("{hash}: {e}"));
                    }
                }
                if (i + 1) % 250 == 0 {
                    eprintln!("vk-store bake-compute: {}/{total}", i + 1);
                }
            });
        }
    });

    if total > 0 {
        eprintln!("vk-store bake-compute: {total}/{total}");
    }
    let after_bytes = bd.save_and_close()?;
    if let Some(err) = first_err.into_inner().unwrap() {
        eprintln!("vk-store bake-compute: first failure: {err}");
    }
    println!(
        "vk-store bake-compute: {total} compute shaders -> {} compiled, {} untranslated, {} failed; cache {}: {:.1} -> {:.1} MB in {:.1} s",
        compiled.load(Relaxed),
        untranslated.load(Relaxed),
        failed.load(Relaxed),
        pcache_path.display(),
        before_mb,
        after_bytes as f64 / 1048576.0,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn vk_stage_of(stage: &str) -> Result<vk::ShaderStageFlags, String> {
    match stage {
        "compute" => Ok(vk::ShaderStageFlags::COMPUTE),
        "vertex" => Ok(vk::ShaderStageFlags::VERTEX),
        "pixel" => Ok(vk::ShaderStageFlags::FRAGMENT),
        "mesh" => Ok(vk::ShaderStageFlags::MESH_EXT),
        "amplification" | "task" => Ok(vk::ShaderStageFlags::TASK_EXT),
        other => Err(format!("stage {other} not supported")),
    }
}

fn bake_pipelines(store: &Path, raw_args: &[String]) -> Result<(), String> {
    const RECT_PIPELINE: u32 = 19;
    let t0 = std::time::Instant::now();
    let args = parse_bake_args(raw_args, true)?;
    if let Some(ref other) = args.merge {
        merge_source(store, other)?;
    }
    let profile = vkback::shader::selected_gpu_profile();
    let (db, translate_dir, probe) = resolve_tr_db(store, args.db.as_deref(), profile)?;
    let source = shaderstore::source_path(store);
    let tools = Tools::offline(Containers::Store(Some(source.clone())), db, translate_dir, probe)
        .with_host_profile(profile);
    tools.preload()?;
    let mut entries = shaderstore::entries(&source)?;
    if let Some(limit) = args.limit {
        entries.truncate(limit);
    }
    let state_map: HashMap<String, Vec<u8>> = shaderdb::with(&source, Kind::Source, |d| d.states())?.into_iter().collect();
    let bd = BakeDevice::open()?;
    let gpl = vkback::gpl::enabled(bd.dev.gpl_fast).then(vkback::gpl::GplCache::default);
    let pcache_path = bd.pcache_path.clone();
    let before_mb = bd.before_bytes as f64 / 1048576.0;
    let total = entries.len();
    let (next, gfx_ok, cs_ok, untranslated, failed) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    eprintln!("vk-store bake-pipelines: {} ({total} recorded pipelines, {} jobs, cache {:.1} MB)", bd.dev.name, args.jobs, before_mb);

    std::thread::scope(|s| {
        for _ in 0..args.jobs {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(entry) = entries.get(i) else { break };
                let mut trs = Vec::with_capacity(entry.shaders.len());
                let mut stages = Vec::with_capacity(entry.shaders.len() + 1);
                let mut missing = false;
                let mut bad_stage = None;
                for (st_name, hash) in &entry.shaders {
                    let Some(tr) = tools.ready(st_name, hash).or_else(|| tools.obtain(st_name, hash).ok()) else {
                        missing = true;
                        break;
                    };
                    match vk_stage_of(st_name) {
                        Ok(flag) => {
                            stages.push((flag, Code::Db(tools.clone(), st_name.clone(), hash.clone()), tr.waves));
                            trs.push((*tr).clone());
                        }
                        Err(e) => {
                            bad_stage = Some(e);
                            break;
                        }
                    }
                }
                if missing {
                    untranslated.fetch_add(1, Relaxed);
                    continue;
                }
                if let Some(e) = bad_stage {
                    failed.fetch_add(1, Relaxed);
                    first_err.lock().unwrap().get_or_insert(e);
                    continue;
                }
                let gfx = match &entry.state {
                    None => None,
                    Some(st_hash) => {
                        let Some(g) = state_map.get(st_hash).and_then(|b| frame::gfx::GraphicsState::parse(b)) else {
                            failed.fetch_add(1, Relaxed);
                            first_err.lock().unwrap().get_or_insert_with(|| format!("missing or bad state {st_hash}"));
                            continue;
                        };
                        if g.topology == RECT_PIPELINE
                            && let Some((_, vs_hash)) = entry.shaders.iter().find(|(st, _)| st == "vertex") {
                                let ps_hash = entry.shaders.iter().find(|(st, _)| st == "pixel").map(|(_, h)| h.as_str());
                                let rect = tools.rect_ready(vs_hash, ps_hash).or_else(|| {
                                    tools.rect_gs(("vertex", vs_hash), ps_hash.map(|p| ("pixel", p))).ok()
                                });
                                if let Some(gs) = rect {
                                    stages.push((vk::ShaderStageFlags::GEOMETRY, Code::Shared(gs), None));
                                }
                            }
                        let vs_sig = entry
                            .shaders
                            .iter()
                            .position(|(st, _)| st == "vertex")
                            .and_then(|idx| trs.get(idx)?.inputs.as_deref());
                        let (vbinds, vattrs, _, _) = pipestate::vertex_input_from(&g, vs_sig);
                        let (g, _) = pipestate::host_state(&g, bd.dev.depth_bounds, bd.dev.conservative);
                        Some(Gfx { g, vbinds, vattrs })
                    }
                };
                let is_gfx = gfx.is_some();
                let sampler_key = layout::samplers_key(&trs);
                match layout::pipeline_layout_for(&bd.dev, bd.base_layout.sets, &trs) {
                    Ok((pipe_layout, set2, samplers)) => {
                        let has_rect = stages.iter().any(|(f, _, _)| *f == vk::ShaderStageFlags::GEOMETRY);
                        let mut job = Job { id: 0, n: 0, stages, layout: pipe_layout, sampler_key, gfx };
                        let made = pipejob::make_gpl(&bd.dev.dev, bd.pcache, gpl.as_ref(), &job).or_else(|e| {
                            if is_gfx && has_rect {
                                job.stages.retain(|(f, _, _)| *f != vk::ShaderStageFlags::GEOMETRY);
                                pipejob::make_gpl(&bd.dev.dev, bd.pcache, gpl.as_ref(), &job)
                            } else {
                                Err(e)
                            }
                        });
                        match made {
                            Ok(p) => {
                                unsafe { bd.dev.dev.destroy_pipeline(p, None) };
                                if is_gfx { gfx_ok.fetch_add(1, Relaxed); } else { cs_ok.fetch_add(1, Relaxed); }
                            }
                            Err(e) => {
                                failed.fetch_add(1, Relaxed);
                                first_err.lock().unwrap().get_or_insert(e);
                            }
                        }
                        destroy_part(&bd.dev.dev, pipe_layout, set2, samplers);
                    }
                    Err(e) => {
                        failed.fetch_add(1, Relaxed);
                        first_err.lock().unwrap().get_or_insert(e);
                    }
                }
                if (i + 1) % 250 == 0 {
                    eprintln!("vk-store bake-pipelines: {}/{total}", i + 1);
                }
            });
        }
    });

    if total > 0 {
        eprintln!("vk-store bake-pipelines: {total}/{total}");
    }
    if let Some(ref g) = gpl {
        eprintln!("vk-store bake-pipelines: {}", g.summary());
        g.destroy(&bd.dev.dev);
    }
    let after_bytes = bd.save_and_close()?;
    if let Some(err) = first_err.into_inner().unwrap() {
        eprintln!("vk-store bake-pipelines: first failure: {err}");
    }
    println!(
        "vk-store bake-pipelines: {total} recorded pipelines -> {} graphics + {} compute compiled, {} untranslated, {} failed; cache {}: {:.1} -> {:.1} MB in {:.1} s",
        gfx_ok.load(Relaxed),
        cs_ok.load(Relaxed),
        untranslated.load(Relaxed),
        failed.load(Relaxed),
        pcache_path.display(),
        before_mb,
        after_bytes as f64 / 1048576.0,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn plan_gc(base: &Path, active_db: &Path) -> (Vec<(PathBuf, u64)>, u64) {
    let keep_prefix = active_db.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let mut out = Vec::new();
    let mut total = 0u64;
    for ent in std::fs::read_dir(base).into_iter().flatten().flatten() {
        let p = ent.path();
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else { continue };
        if name.starts_with("tr-")
            && (name.ends_with(".sqlite") || name.ends_with(".sqlite-wal") || name.ends_with(".sqlite-shm"))
            && name != keep_prefix
            && !name.starts_with(&format!("{keep_prefix}-"))
        {
            let bytes = ent.metadata().map_or(0, |m| m.len());
            total += bytes;
            out.push((p, bytes));
        }
    }
    let tmp = base.join("tmp");
    for ent in std::fs::read_dir(&tmp).into_iter().flatten().flatten() {
        let p = ent.path();
        if p.is_file() {
            let bytes = ent.metadata().map_or(0, |m| m.len());
            total += bytes;
            out.push((p, bytes));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    (out, total)
}

fn gc(store: &Path, raw_args: &[String]) -> Result<(), String> {
    let mut dry_run = false;
    for a in raw_args {
        match a.as_str() {
            "--dry-run" => dry_run = true,
            other => return Err(format!("unknown option for gc: {other}")),
        }
    }
    let (active_db, _, _) = resolve_tr_db(store, None, vkback::shader::selected_gpu_profile())?;
    let base = db_base(store);
    let (targets, total) = plan_gc(&base, &active_db);
    println!(
        "vk-store gc: active db {} ({} obsolete files, {:.1} MB)",
        active_db.display(),
        targets.len(),
        total as f64 / 1048576.0
    );
    for (p, bytes) in &targets {
        if dry_run {
            println!("  would remove {} ({:.1} MB)", p.display(), *bytes as f64 / 1048576.0);
        } else {
            std::fs::remove_file(p).map_err(|e| format!("remove {}: {e}", p.display()))?;
            println!("  removed {} ({:.1} MB)", p.display(), *bytes as f64 / 1048576.0);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_dbs_adds_only_missing_entries() {
        let dir = std::env::temp_dir().join(format!("vk-store-merge-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src_p = dir.join("src.sqlite");
        let dst_p = dir.join("dst.sqlite");

        let h1 = "0123456789abcdef0123456789abcdef".to_string();
        let h2 = "fedcba9876543210fedcba9876543210".to_string();
        let st = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string();
        let e_shared = shaderstore::Entry { shaders: vec![("compute".into(), h1.clone())], state: None };
        let e_new = shaderstore::Entry { shaders: vec![("vertex".into(), h2.clone())], state: Some(st.clone()) };

        {
            let mut b = Batch::new(&dst_p, Kind::Source).unwrap();
            b.add(Write::Container { stage: "compute".into(), hash: h1.clone(), code: Arc::new(vec![1, 2, 3, 4]) }, 4).unwrap();
            b.add(Write::Pipeline { key: e_shared.key(), line: e_shared.line() }, e_shared.line().len()).unwrap();
            b.add(Write::Wanted { stage: "compute".into(), hash: h1.clone() }, 0).unwrap();
            b.flush().unwrap();
        }
        {
            let mut b = Batch::new(&src_p, Kind::Source).unwrap();
            b.add(Write::Container { stage: "compute".into(), hash: h1.clone(), code: Arc::new(vec![1, 2, 3, 4]) }, 4).unwrap();
            b.add(Write::Container { stage: "vertex".into(), hash: h2.clone(), code: Arc::new(vec![5, 6, 7, 8]) }, 4).unwrap();
            b.add(Write::State { hash: st.clone(), blob: vec![9; 16] }, 16).unwrap();
            b.add(Write::Pipeline { key: e_shared.key(), line: e_shared.line() }, e_shared.line().len()).unwrap();
            b.add(Write::Pipeline { key: e_new.key(), line: e_new.line() }, e_new.line().len()).unwrap();
            b.add(Write::Wanted { stage: "compute".into(), hash: h1.clone() }, 0).unwrap();
            b.add(Write::Wanted { stage: "vertex".into(), hash: h2.clone() }, 0).unwrap();
            b.flush().unwrap();
        }

        let (ac, as_, ap, aw) = merge_dbs(&dst_p, &src_p).unwrap();
        assert_eq!((ac, as_, ap, aw), (1, 1, 1, 1));
        assert_eq!(merge_dbs(&dst_p, &src_p).unwrap(), (0, 0, 0, 0));

        let dst_db = Db::open(&dst_p, Kind::Source).unwrap();
        assert_eq!(dst_db.count("containers").unwrap(), 2);
        assert_eq!(dst_db.count("states").unwrap(), 1);
        assert_eq!(dst_db.count("pipelines").unwrap(), 2);
        assert_eq!(dst_db.count("wanted").unwrap(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_gc_keeps_active_db_and_sidecars_only() {
        let dir = std::env::temp_dir().join(format!("vk-store-gc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("tmp")).unwrap();
        let active = dir.join("tr-aaaa111122223333.sqlite");
        for name in [
            "tr-aaaa111122223333.sqlite",
            "tr-aaaa111122223333.sqlite-wal",
            "tr-aaaa111122223333.sqlite-shm",
            "tr-bbbb444455556666.sqlite",
            "tr-bbbb444455556666.sqlite-wal",
            "tr-bbbb444455556666.sqlite-shm",
            "unrelated.txt",
        ] {
            std::fs::write(dir.join(name), vec![1u8; 16]).unwrap();
        }
        std::fs::write(dir.join("tmp/stale.spv"), vec![2u8; 32]).unwrap();

        let (remove_files, total_bytes) = plan_gc(&dir, &active);
        let names: BTreeSet<String> = remove_files.iter().map(|(p, _)| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, BTreeSet::from([
            "stale.spv".to_string(),
            "tr-bbbb444455556666.sqlite".to_string(),
            "tr-bbbb444455556666.sqlite-shm".to_string(),
            "tr-bbbb444455556666.sqlite-wal".to_string(),
        ]));
        assert_eq!(total_bytes, 3 * 16 + 32);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn warm_args_choose_retention() {
        let parse = |a: &[&str]| parse_warm_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(parse(&[]), Ok(WarmArgs { keep: Some(prune::KEEP), host_max_wave: None, no_rdna: false }));
        assert_eq!(parse(&["--keep", "2"]), Ok(WarmArgs { keep: Some(2), host_max_wave: None, no_rdna: false }));
        assert_eq!(parse(&["--no-prune"]), Ok(WarmArgs { keep: None, host_max_wave: None, no_rdna: false }));
        assert_eq!(parse(&["run-folder"]), Ok(WarmArgs { keep: Some(prune::KEEP), host_max_wave: None, no_rdna: false }));
        assert_eq!(
            parse(&["--host-max-wave", "32", "--no-rdna"]),
            Ok(WarmArgs { keep: Some(prune::KEEP), host_max_wave: Some(32), no_rdna: true })
        );
        assert_eq!(
            parse(&["--host-max-wave", "64"]),
            Ok(WarmArgs { keep: Some(prune::KEEP), host_max_wave: Some(64), no_rdna: false })
        );
        assert!(parse(&["--host-max-wave", "16"]).is_err());
        assert!(parse(&["--host-max-wave"]).is_err());
        assert!(parse(&["--keep"]).is_err());
        assert!(parse(&["--keep", "-1"]).is_err());
        assert!(parse(&["--nope"]).is_err());
        assert!(parse(&["one", "two"]).is_err());
    }

    #[test]
    fn warm_progress_line_format_matches_gui_parser() {
        let line = format!("vk-store warm: {}/{}", 256, 1024);
        assert!(line.starts_with("vk-store warm:"));
        let body = line.strip_prefix("vk-store warm:").unwrap().trim();
        let (done_s, total_s) = body.split_once('/').unwrap();
        assert_eq!(done_s.trim().parse::<usize>().unwrap(), 256);
        assert_eq!(total_s.trim().parse::<usize>().unwrap(), 1024);
    }
}
