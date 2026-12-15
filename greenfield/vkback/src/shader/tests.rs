//! Unit tests for `crate::shader` cache fingerprinting, `translate-dir` worker
//! discovery, and `shaderdb` row handling.

use super::*;
#[cfg(unix)]
use crate::shaderdb::{self, Db, Kind, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::path::PathBuf;
#[cfg(unix)]
use std::sync::atomic::Ordering::Relaxed;
#[cfg(unix)]
use std::sync::Arc;
use umem::derivatives::ComputeDerivatives;
#[cfg(unix)]
use umem::derivatives::HostShaderProfile;
#[cfg(unix)]
use umem::gpusel::SubgroupLimits;

const ALL: ComputeDerivatives = ComputeDerivatives::ALL;
const NO_MESH: ComputeDerivatives = ComputeDerivatives { quads: true, linear: true, mesh_task: false };
const NO_LINEAR: ComputeDerivatives = ComputeDerivatives { quads: true, linear: false, mesh_task: true };

/// INVARIANT (#266): the probe is told exactly what the GPU lacks of what it would emit (the
/// linear group, in mesh shaders too).
#[test]
fn derivative_args_name_what_the_gpu_lacks() {
    assert!(derivative_args(ALL).is_empty());
    assert!(derivative_args(ComputeDerivatives { quads: false, ..ALL }).is_empty(), "the probe emits no quad group");
    assert_eq!(derivative_args(NO_MESH), ["--no-mesh-derivatives"]);
    assert_eq!(derivative_args(NO_LINEAR), ["--no-compute-derivatives"]);
    assert_eq!(derivative_args(ComputeDerivatives::default()), ["--no-compute-derivatives"]);
}

/// INVARIANT (#266): translations for GPUs the probe emits differently for are different databases.
#[cfg(unix)]
#[test]
fn the_cache_folder_follows_the_gpus_compute_derivatives() {
    let d = scratch("derivs-folder");
    let tool = script(&d, "translate-dir", "echo 00aa");
    let probe = script(&d, "dxil-probe", "exit 0");
    let name = |host| settled(|| cache_folder(&tool, &probe, host)).unwrap().0;
    let all = name(ALL);
    assert_eq!(name(ComputeDerivatives { quads: false, ..ALL }), all, "same probe arguments, same translations");
    assert_ne!(name(NO_MESH), all);
    assert_ne!(name(NO_LINEAR), all);
    assert_ne!(name(NO_LINEAR), name(NO_MESH));
    let _ = std::fs::remove_dir_all(&d);
}

/// INVARIANT (#497): Wave64 RDNA cache keys remain byte-for-byte identical to `cache_folder`,
/// while Wave32 (NVIDIA `32..=32`, Intel `8..=32`) cache keys are strictly isolated from Wave64
/// and pass `--host-max-wave 32 --no-rdna` / `--subgroup-size <min>,32` to the tools.
#[cfg(unix)]
#[test]
fn cache_folder_preserves_wave64_key_and_isolates_wave32_497() {
    let d = scratch("wave32-folder");
    let tool = script(
        &d,
        "translate-dir",
        "echo \"$@\" >> \"$(dirname \"$0\")/tr-args\"\n\
         case \" $* \" in\n\
           *\" --host-max-wave 32 \"*) echo 0032 ;;\n\
           *) echo 0064 ;;\n\
         esac",
    );
    let probe = script(&d, "dxil-probe", "exit 0");
    let rdna_legacy = settled(|| cache_folder(&tool, &probe, ALL)).unwrap().0;
    let rdna_profile = settled(|| cache_folder_for_profile(&tool, &probe, HostShaderProfile::RDNA)).unwrap().0;
    assert_eq!(rdna_legacy, rdna_profile, "Wave64 AMD RDNA2+ cache key must be unchanged");
    assert!(translate_host_args(HostShaderProfile::RDNA).is_empty());
    assert!(subgroup_probe_args(HostShaderProfile::RDNA).is_empty());

    let nv = HostShaderProfile {
        derivatives: ALL,
        subgroup: SubgroupLimits { min: 32, max: 32, stages: SubgroupLimits::ENGINE_STAGES },
        is_rdna: false,
    };
    let intel = HostShaderProfile {
        derivatives: ALL,
        subgroup: SubgroupLimits { min: 8, max: 32, stages: SubgroupLimits::ENGINE_STAGES },
        is_rdna: false,
    };
    assert_eq!(translate_host_args(nv), ["--host-max-wave", "32", "--no-rdna"]);
    assert_eq!(subgroup_probe_args(nv), ["--subgroup-size", "32,32"]);
    assert_eq!(subgroup_probe_args(intel), ["--subgroup-size", "8,32"]);

    let nv_key = settled(|| cache_folder_for_profile(&tool, &probe, nv)).unwrap().0;
    let intel_key = settled(|| cache_folder_for_profile(&tool, &probe, intel)).unwrap().0;
    assert_ne!(nv_key, rdna_profile, "Wave32 NVIDIA must not collide with Wave64 RDNA");
    assert_ne!(intel_key, rdna_profile, "Wave32 Intel must not collide with Wave64 RDNA");
    assert_ne!(nv_key, intel_key, "32,32 and 8,32 subgroup ranges must stay isolated");

    let tr_args = std::fs::read_to_string(d.join("tr-args")).unwrap();
    let lines: Vec<&str> = tr_args.lines().collect();
    assert_eq!(lines[0], "--fingerprint");
    assert_eq!(lines[1], "--fingerprint");
    assert_eq!(lines[2], "--fingerprint --host-max-wave 32 --no-rdna");
    assert_eq!(lines[3], "--fingerprint --host-max-wave 32 --no-rdna");
    let _ = std::fs::remove_dir_all(&d);
}

/// INVARIANT (#497): `Tools::with_host_profile` forwards `--host-max-wave 32 --no-rdna` to
/// `translate-dir` and `--subgroup-size 32,32` to `dxil-probe` on Wave32 GPUs, while passing
/// neither on AMD RDNA2+ Wave64.
#[cfg(unix)]
#[test]
fn tools_with_host_profile_forwards_wave32_args_to_translate_dir_and_probe_497() {
    let nv = HostShaderProfile {
        derivatives: ALL,
        subgroup: SubgroupLimits { min: 32, max: 32, stages: SubgroupLimits::ENGINE_STAGES },
        is_rdna: false,
    };
    for (name, profile, want_tr, want_probe) in [
        ("wave64-args", HostShaderProfile::RDNA, "", ""),
        ("wave32-args", nv, "--host-max-wave 32 --no-rdna", "--subgroup-size 32,32"),
    ] {
        let (d, tools) = offline(name);
        let _tr = script(
            &d,
            "translate-dir",
            &format!(
                "echo \"$@\" >> \"$(dirname \"$0\")/tr-args\"\n\
                 while [ $# -gt 2 ]; do shift; done\n\
                 for f in \"$1\"/*.bin; do n=$(basename \"$f\" .bin); h=${{n#*-}}; mkdir -p \"$2/VS\"; echo dxil > \"$2/VS/$h.dxil\"; echo '{META}' > \"$2/VS/$h.meta.json\"; done"
            ),
        );
        let _probe = script(
            &d,
            "dxil-probe",
            "echo \"$@\" >> \"$(dirname \"$0\")/probe-args\"\n\
             printf '\\003\\002\\043\\007\\000\\000\\001\\000\\000\\000\\000\\000\\010\\000\\000\\000\\000\\000\\000\\000' > \"$2\"\n\
             echo '{\"status\":\"ok\"}'",
        );
        let tools = tools.with_host_profile(profile);
        settled(|| tools.translate("vertex", HASH)).unwrap();
        let tr_args = std::fs::read_to_string(d.join("tr-args")).unwrap();
        let probe_args = std::fs::read_to_string(d.join("probe-args")).unwrap();
        if want_tr.is_empty() {
            assert!(!tr_args.contains("--host-max-wave") && !tr_args.contains("--no-rdna"), "{tr_args}");
        } else {
            assert!(tr_args.contains(want_tr), "{tr_args}");
        }
        if want_probe.is_empty() {
            assert!(!probe_args.contains("--subgroup-size"), "{probe_args}");
        } else {
            assert!(probe_args.contains(want_probe), "{probe_args}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }
}

/// INVARIANT (#266): [`Tools::with_derivatives`] reaches the probe's command line.
#[cfg(unix)]
#[test]
fn the_probe_is_run_with_the_gpus_derivative_arguments() {
    for (name, host, want) in [("derivs-all", ALL, None), ("derivs-no-mesh", NO_MESH, Some("--no-mesh-derivatives")), ("derivs-none", NO_LINEAR, Some("--no-compute-derivatives"))] {
        let (d, tools) = offline(name);
        let probe = script(&d, "dxil-probe", concat!(
            "echo \"$@\" >> \"$(dirname \"$0\")/probe-args\"\n",
            "printf '\\003\\002\\043\\007\\000\\000\\001\\000\\000\\000\\000\\000\\010\\000\\000\\000\\000\\000\\000\\000' > \"$2\"\n",
            "echo '{\"status\":\"ok\"}'"));
        assert_eq!(probe, tools.probe);
        let tools = tools.with_derivatives(host);
        settled(|| tools.translate("vertex", HASH)).unwrap();
        let args = std::fs::read_to_string(d.join("probe-args")).unwrap();
        let said: Vec<&str> = args.split_whitespace().filter(|a| a.ends_with("-derivatives")).collect();
        assert_eq!(said, want.into_iter().collect::<Vec<_>>(), "{args}");
        let _ = std::fs::remove_dir_all(&d);
    }
}

/// A folder of its own under the system's temporary folder.
#[cfg(unix)]
pub(super) fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("vkback-shader-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// An executable shell script standing in for a tool.
#[cfg(unix)]
pub(super) fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p
}

/// `f` again while the kernel says a script just written is still open for writing (another
/// test's fork inherited the descriptor for a moment).
#[cfg(unix)]
pub(super) fn settled<T>(mut f: impl FnMut() -> Result<T, String>) -> Result<T, String> {
    for _ in 0..50 {
        match f() {
            Err(e) if e.contains("Text file busy") => std::thread::sleep(std::time::Duration::from_millis(20)),
            r => return r,
        }
    }
    f()
}

/// Audit A24: the cache's name follows what the translator itself says a translation depends on
/// (`translate-dir --fingerprint`), not a list of switches kept here.
#[cfg(unix)]
#[test]
fn the_cache_folder_follows_the_translators_fingerprint() {
    let d = scratch("folder");
    // Says what the file beside it holds: the tool's bytes stay the same while its answer changes,
    // as translate-dir's does when a switch is set in the environment.
    let tool = script(&d, "translate-dir", "[ \"$1\" = --fingerprint ] || exit 2\ncat \"$0.says\"");
    let probe = script(&d, "dxil-probe", "exit 0");
    let says = d.join("translate-dir.says");
    std::fs::write(&says, "00aa").unwrap();
    let (a, build) = settled(|| cache_folder(&tool, &probe, ALL)).unwrap();
    assert!(a.starts_with("tr-") && a.len() == 3 + 16, "{a}");
    assert_eq!(Some(build), tools_fingerprint(&tool, &probe));
    assert_eq!(settled(|| cache_folder(&tool, &probe, ALL)).unwrap().0, a, "one answer, one name");
    std::fs::write(&says, "00ab").unwrap();
    let (b, _) = settled(|| cache_folder(&tool, &probe, ALL)).unwrap();
    assert_ne!(a, b, "another fingerprint, the same name");
    // Another build of a tool with the same answer: another name too.
    let probe2 = script(&d, "dxil-probe-2", "exit 0 # rebuilt");
    assert_ne!(settled(|| cache_folder(&tool, &probe2, ALL)).unwrap().0, b);
    // And so another database file (audit A24: the fingerprint keys everything).
    assert_ne!(shaderdb::tr_path(&d, &a), shaderdb::tr_path(&d, &b));
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(unix)]
const META: &str = r#"{"stage":"VS","user_data":[[8,0,2,0],[9,1,2,0]],"user_dwords":16,"root_cbvs":[],"root_srvs":[255,3],"root_uavs":[],"static_samplers":0,"samplers":[]}"#;
#[cfg(not(unix))]
const META: &str = r#"{"stage":"VS","user_data":[[8,0,2,0],[9,1,2,0]],"user_dwords":16,"root_cbvs":[],"root_srvs":[255,3],"root_uavs":[],"static_samplers":0,"samplers":[]}"#;
#[cfg(unix)]
const HASH: &str = "00aa11bb22cc33dd44ee55ff66778899";

/// Stand-ins for translate-dir and dxil-probe in a new folder: translate-dir's path, the probe's.
/// The probe fails while `<dir>/probe-fails` exists; each translate-dir run adds a line to
/// `<dir>/runs`.
#[cfg(unix)]
fn fake_tools(name: &str) -> (PathBuf, PathBuf, PathBuf) {
    let d = scratch(name);
    let translate_dir = script(&d, "translate-dir", &format!(
        "echo run >> \"$(dirname \"$0\")/runs\"\nfor f in \"$1\"/*.bin; do n=$(basename \"$f\" .bin); h=${{n#*-}}; mkdir -p \"$2/VS\"; echo dxil > \"$2/VS/$h.dxil\"; echo '{META}' > \"$2/VS/$h.meta.json\"; done"));
    let probe = script(&d, "dxil-probe", concat!(
        "[ -e \"$(dirname \"$0\")/probe-fails\" ] && { echo '{\"status\":\"error\"}'; exit 0; }\n",
        "printf '\\003\\002\\043\\007\\000\\000\\001\\000\\000\\000\\000\\000\\010\\000\\000\\000\\000\\000\\000\\000' > \"$2\"\n",
        "echo '{\"status\":\"ok\",\"wave\":[0,0,0],\"hwave\":[0,0]}'"));
    (d, translate_dir, probe)
}

/// Offline tools over a folder with one container (`vertex-<HASH>.bin`).
#[cfg(unix)]
fn offline(name: &str) -> (PathBuf, Tools) {
    let (d, translate_dir, probe) = fake_tools(name);
    std::fs::create_dir_all(d.join("containers")).unwrap();
    std::fs::write(d.join("containers").join(format!("vertex-{HASH}.bin")), b"container").unwrap();
    let tools = Tools::offline(Containers::Dir(d.join("containers")), d.join("db").join("tr-test.sqlite"), translate_dir, probe);
    (d, tools)
}

/// The same files and database as `t`, nothing in memory: what another run starts with.
#[cfg(unix)]
fn again(t: &Tools) -> Tools {
    Tools::offline(t.containers.clone(), t.db.clone(), t.translate_dir.clone(), t.probe.clone())
}

#[cfg(unix)]
fn files(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

#[cfg(unix)]
fn runs(d: &Path) -> usize {
    std::fs::read_to_string(d.join("runs")).unwrap_or_default().lines().count()
}

#[cfg(unix)]
fn rows(t: &Tools) -> (u64, u64) {
    let db = Db::open(&t.db, Kind::Translations).unwrap();
    (db.count("shaders").unwrap(), db.count("dxil").unwrap())
}

/// A translation is one row (and its DXIL's); no file stays, in the scratch folder or elsewhere.
/// A later run reads the row instead of translating.
#[cfg(unix)]
#[test]
fn a_translation_is_a_row_and_leaves_no_file() {
    let (d, tools) = offline("row");
    let t = settled(|| tools.translate("vertex", HASH)).unwrap();
    assert_eq!((t.spirv.len(), t.spirv[0], t.user_words.len(), t.user_dwords), (5, SPIRV_MAGIC, 2, 16));
    assert_eq!(t.roots, [('s', 255), ('s', 3)]);
    // The container is not DXBC: an empty signature, but known (the renderer reads no container).
    assert_eq!(t.inputs, Some(vec![]));
    assert_eq!(rows(&tools), (1, 1));
    assert_eq!(files(&tools.scratch), Vec::<String>::new());
    assert!(files(&d.join("db")).iter().all(|f| f.starts_with("tr-test.sqlite") || f == "tmp"), "{:?}", files(&d.join("db")));
    assert!(tools.usable("vertex", HASH) && tools.ready("vertex", HASH).is_some());
    assert_eq!(runs(&d), 1);
    // Another run: from the database, no tool runs, and the interface is the same.
    let later = again(&tools);
    assert!(later.ready("vertex", HASH).is_none(), "nothing in memory before the database is read");
    let t2 = later.translate("vertex", HASH).unwrap();
    assert_eq!((t2.spirv, t2.user_dwords, t2.inputs, later.mem.looked_up.load(Relaxed), later.mem.made.load(Relaxed)), (t.spirv, 16, Some(vec![]), 1, 0));
    assert_eq!(runs(&d), 1);
    // And with the start read, memory answers without a lookup (the renderer's path).
    let warm = again(&tools);
    assert_eq!(warm.preload().unwrap(), 1);
    assert!(warm.ready("vertex", HASH).is_some());
    assert_eq!(warm.mem.looked_up.load(Relaxed), 0);
    // A probe that fails leaves no row.
    let none = "ffaa11bb22cc33dd44ee55ff66778899";
    std::fs::write(d.join("containers").join(format!("vertex-{none}.bin")), b"other").unwrap();
    std::fs::write(d.join("probe-fails"), b"").unwrap();
    assert!(settled(|| tools.translate("vertex", none)).unwrap_err().contains("dxil-spirv"));
    assert_eq!(rows(&tools), (1, 1));
    assert!(!tools.usable("vertex", none) && tools.ready("vertex", none).is_none());
    assert_eq!(files(&tools.scratch), Vec::<String>::new());
    let _ = std::fs::remove_dir_all(&d);
}

/// Audit A25: an entry of another shape, or cut, is made again and counted; it failed its shader
/// for good while entries were files (and `unwrap`s panicked the thread).
#[cfg(unix)]
#[test]
fn an_unusable_entry_is_made_again_and_counted() {
    let (d, tools) = offline("remade");
    settled(|| tools.translate("vertex", HASH)).unwrap();
    let whole: Vec<u8> = [SPIRV_MAGIC, 0x10000, 0, 8, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    let count = || CACHE_REMADE.load(Relaxed);
    let put = |meta: &[u8], spirv: &[u8]| {
        let mut db = Db::open(&tools.db, Kind::Translations).unwrap();
        db.write(&[Write::ForgetShader { hash: HASH.into(), base: 0 }, Write::Shader { hash: HASH.into(), base: 0, meta: meta.to_vec(), spirv: Arc::new(spirv.to_vec()), dxil: None }]).unwrap();
    };
    let bad: [(&[u8], &[u8]); 6] = [
        (b"", &whole),                               // no meta
        (&META.as_bytes()[..40], &whole),            // cut
        (b"null", &whole),                           // JSON of another shape
        (br#"{"user_data":[["x",0,0,0]]}"#, &whole), // rows that are not numbers
        (META.as_bytes(), &whole[..7]),              // a cut word
        (META.as_bytes(), b""),                      // no SPIR-V
    ];
    for (i, (meta, spirv)) in bad.iter().enumerate() {
        put(meta, spirv);
        let before = (count(), runs(&d));
        // A run that finds it: the lookup (the job a renderer's question starts) makes it again.
        let t = again(&tools);
        let got = settled(|| t.obtain("vertex", HASH)).unwrap_or_else(|e| panic!("case {i}: {e}"));
        assert_eq!(got.user_words.len(), 2, "case {i}");
        assert!(count() > before.0, "case {i}: not counted");
        assert_eq!(runs(&d), before.1 + 1, "case {i}: not translated again");
        assert_eq!(t.code("vertex", HASH).unwrap(), [SPIRV_MAGIC, 0x10000, 0, 8, 0], "case {i}");
        assert_eq!(rows(&tools).0, 1, "case {i}");
        // The start read leaves such a row out of memory, so the renderer asks for it.
        put(meta, spirv);
        let t = again(&tools);
        t.preload().unwrap();
        assert!(t.ready("vertex", HASH).is_none(), "case {i}");
        // And the warm step goes by `usable`: made again there.
        let before = count();
        assert_eq!(settled(|| Ok(t.prepare(&[("vertex".to_string(), HASH.to_string())]))).unwrap(), 1, "case {i}");
        assert!(count() > before && t.usable("vertex", HASH), "case {i}");
        assert_eq!(t.prepare(&[("vertex".to_string(), HASH.to_string())]), 0, "a usable entry is left alone");
    }
    assert!(cache_remade_report().contains("first: "));
    // Whole words that are not SPIR-V: the lookup reads no SPIR-V (`shaderdb::Interface`), so it
    // passes there and at the start read; the maker's read finds it, the row goes, and the next
    // need makes it again.
    // (The meta as a vertex shader's row has it, with its signature: else memory leaves the row
    // to a lookup, which reads the container for it.)
    put(&checked_meta(META.as_bytes(), &whole, Some(b"container")).unwrap(), &[0u8; 20]);
    let t = again(&tools);
    t.preload().unwrap();
    let before = count();
    assert!(t.ready("vertex", HASH).is_some() && t.usable("vertex", HASH));
    assert_eq!(count(), before);
    assert!(t.code("vertex", HASH).unwrap_err().contains("removed"));
    assert!(count() > before && t.ready("vertex", HASH).is_none() && rows(&tools).0 == 0);
    assert_eq!(settled(|| t.translate("vertex", HASH)).unwrap().spirv[0], SPIRV_MAGIC);
    // When it cannot be made again, the error says both things.
    put(b"{", &whole);
    std::fs::write(d.join("probe-fails"), b"").unwrap();
    let e = again(&tools).translate("vertex", HASH).unwrap_err();
    assert!(e.contains("cache entry unusable") && e.contains("dxil-spirv"), "{e}");
    let _ = std::fs::remove_dir_all(&d);
}

/// Live: the title's container and the translation are in memory at once and reach the databases
/// through the writer thread; the caller's thread writes nothing, and what was written leaves
/// memory.
#[cfg(unix)]
#[test]
fn a_live_run_keeps_in_memory_what_is_not_written_yet() {
    let (d, translate_dir, probe) = fake_tools("live");
    let source = d.join("store").join(shaderdb::SOURCE_FILE);
    let db = d.join("store").join("db").join("tr-test.sqlite");
    let tools = Tools::live(Some(source.clone()), db.clone(), translate_dir.clone(), probe.clone());
    assert!(!tools.container_written("vertex", HASH), "not known before the title creates it");
    // The container thread's part (`shaderstore::write_created`).
    crate::shaderstore::write_created(&tools, true, vec![("vertex".into(), b"container".to_vec())], Some(([7; 16], b"state".to_vec())));
    let hash = crate::shaderstore::hex(&crate::shaderstore::hash16(b"container"));
    assert!(tools.container_written("vertex", &hash));
    // A translation job's part: the container from memory, the result in memory and to the writer.
    let t = settled(|| tools.obtain("vertex", &hash)).unwrap();
    assert_eq!((t.user_dwords, tools.mem.made.load(Relaxed)), (16, 1));
    assert!(tools.ready("vertex", &hash).is_some());
    assert_eq!(tools.code("vertex", &hash).unwrap()[0], SPIRV_MAGIC);
    let writer = tools.writer.as_ref().unwrap();
    assert!(writer.flush(std::time::Duration::from_secs(20)));
    assert_eq!((writer.dropped.load(Relaxed), writer.failed.load(Relaxed)), (0, 0), "{}", writer.report());
    // Written: the copies are gone from memory, the maker reads the database now.
    assert!(tools.report().contains("not written yet 0 shaders, 0 containers"), "{}", tools.report());
    let from_db = tools.mem.code_db.load(Relaxed);
    assert_eq!(tools.code("vertex", &hash).unwrap()[0], SPIRV_MAGIC);
    assert_eq!(tools.mem.code_db.load(Relaxed), from_db + 1);
    let src = Db::open(&source, Kind::Source).unwrap();
    assert_eq!(src.container("vertex", &hash).unwrap().as_deref(), Some(&b"container"[..]));
    assert_eq!(src.state(&crate::shaderstore::hex(&[7; 16])).unwrap().as_deref(), Some(&b"state"[..]));
    // The same container again (the title creates the same shader many times): nothing new.
    let pushed = writer.pushed.load(Relaxed);
    crate::shaderstore::write_created(&tools, true, vec![("vertex".into(), b"container".to_vec())], Some(([7; 16], b"state".to_vec())));
    assert_eq!(writer.pushed.load(Relaxed), pushed);
    // The next run's start read: everything from the databases, no tool run.
    let before = runs(&d);
    let next = Tools::live(Some(source.clone()), db, translate_dir, probe);
    // A recorded pipeline (a compute one: no state) comes back with its warm-up key.
    let e = crate::shaderstore::Entry { shaders: vec![("vertex".into(), hash.clone())], state: None };
    tools.store(Write::Pipeline { key: e.key(), line: e.line() }).unwrap();
    // And a rectangle geometry stage an earlier run made is in memory after the start read.
    let gs: Vec<u8> = [SPIRV_MAGIC, 0x10000, 0, 8, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    tools.store(Write::RectGs { tool: tools.rect_tool().into(), vs: hash.clone(), ps: "none".into(), spirv: Arc::new(gs) }).unwrap();
    assert!(next.rect_ready(&hash, None).is_none());
    assert!(writer.flush(std::time::Duration::from_secs(20)));
    let s = crate::shaderstore::read_start(&next, Some(&source));
    assert_eq!((s.interfaces, s.containers, s.pipes.len(), s.errors.len()), (1, 1, 1, 0), "{:?}", s.errors);
    assert_eq!(s.warm, [crate::warm::key_of([("vertex", hash.as_str())].into_iter(), None)]);
    assert_eq!(next.rect_ready(&hash, None).map(|c| c.len()), Some(5));
    assert!(next.container_written("vertex", &hash) && next.ready("vertex", &hash).is_some());
    assert_eq!(next.code("vertex", &hash).unwrap()[0], SPIRV_MAGIC);
    assert_eq!((runs(&d), next.mem.made.load(Relaxed)), (before, 0));
    let _ = std::fs::remove_dir_all(&d);
}

/// A run without a store (`VKB_SHADER_STORE=0`): containers stay in memory, translations go to
/// the run's own database.
#[cfg(unix)]
#[test]
fn a_run_without_a_store_translates_from_memory() {
    let (d, translate_dir, probe) = fake_tools("nostore");
    let tools = Tools::live(None, d.join("run").join("tr-test.sqlite"), translate_dir, probe);
    crate::shaderstore::write_created(&tools, false, vec![("vertex".into(), b"container".to_vec())], None);
    let hash = crate::shaderstore::hex(&crate::shaderstore::hash16(b"container"));
    assert_eq!(settled(|| tools.obtain("vertex", &hash)).unwrap().user_dwords, 16);
    let writer = tools.writer.as_ref().unwrap();
    assert!(writer.flush(std::time::Duration::from_secs(20)));
    assert_eq!((writer.failed.load(Relaxed), rows(&tools).0), (0, 1), "{}", writer.report());
    assert!(tools.report().contains("not written yet 0 shaders, 1 containers"), "{}", tools.report());
    let _ = std::fs::remove_dir_all(&d);
}

/// The import's check of an entry kept as files: what the renderer would refuse is refused, and a
/// vertex shader's meta gets the signature a new translation has.
#[test]
fn an_imported_entry_is_checked_and_gets_its_signature() {
    let whole: Vec<u8> = [SPIRV_MAGIC, 0x10000, 0, 8, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(checked_meta(META.as_bytes(), &whole, None).unwrap(), META.as_bytes());
    let with = checked_meta(META.as_bytes(), &whole, Some(b"not DXBC")).unwrap();
    assert_eq!(parse("vertex", &with).unwrap().inputs, Some(vec![]));
    assert_eq!(parse("vertex", META.as_bytes()).unwrap().inputs, None);
    assert!(checked_meta(b"null", &whole, None).is_err());
    assert!(checked_meta(META.as_bytes(), &whole[..7], None).is_err());
}

#[test]
fn spirv_that_is_not_whole_words_is_an_error() {
    let mut b = vec![0x03, 0x02, 0x23, 0x07];
    b.extend([0u8; 16]);
    assert_eq!(spirv_words(&b).unwrap().len(), 5);
    assert!(spirv_words(&b[..19]).is_err());
    assert!(spirv_words(&b[..16]).is_err());
    b[0] = 0;
    assert!(spirv_words(&b).is_err());
    assert!(spirv_words(&[]).is_err());
}

#[cfg(unix)]
#[test]
fn no_fingerprint_no_cache_folder() {
    let d = scratch("nokey");
    let probe = script(&d, "dxil-probe", "exit 0");
    // A translate-dir from before --fingerprint takes it for a folder and fails.
    let old = script(&d, "old", "echo 'thread main panicked' >&2\nexit 101");
    assert!(settled(|| cache_folder(&old, &probe, ALL)).unwrap_err().contains("--fingerprint"));
    let silent = script(&d, "silent", "exit 0");
    assert!(settled(|| cache_folder(&silent, &probe, ALL)).is_err());
    let words = script(&d, "words", "echo translated 0, failed 0");
    assert!(settled(|| cache_folder(&words, &probe, ALL)).is_err());
    assert!(cache_folder(&d.join("missing"), &probe, ALL).is_err());
    let ok = script(&d, "ok", "echo 1f");
    assert!(cache_folder(&ok, &d.join("missing"), ALL).is_err());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn half_views_meta_round_trip_parses_and_defaults_empty() {
    assert!(parse("vertex", META.as_bytes()).unwrap().half_views.is_empty());
    let with_halves = r#"{"stage":"CS","user_data":[[0,3,2,0]],"user_dwords":4,"root_cbvs":[],"root_srvs":[],"root_uavs":[],"root_indexed_views":[],"half_views":[[3,4],[5,12]],"static_samplers":0,"samplers":[]}"#;
    let tr = parse("compute", with_halves.as_bytes()).unwrap();
    assert_eq!(tr.half_views, vec![(3, 4), (5, 12)]);
}

#[test]
fn apply_rt_env_normalizes_and_reflects_hw_rt_lift_switch() {
    let mut cmd = std::process::Command::new("true");
    super::apply_rt_env(&mut cmd);
    let env = |k: &str| cmd.get_envs().find(|&(n, _)| n == k).map(|(_, v)| v.map(|s| s.to_os_string()));
    let wanted = super::hw_rt_lift_wanted();
    let lift = env("BOXON_HW_RT_LIFT");
    if crate::rtas::hw_rt_enabled() {
        // INVARIANT (v0.9.0 `BOXON_HW_RT` default): opted in -> the child is told `BOXON_HW_RT=1`.
        assert_eq!(env("BOXON_HW_RT").and_then(|v| v).as_deref(), Some(std::ffi::OsStr::new("1")));
        if wanted {
            assert_eq!(lift, Some(None));
        } else {
            assert_eq!(lift.and_then(|v| v).as_deref(), Some(std::ffi::OsStr::new("0")));
        }
    } else {
        // The default: software traversal, and the child keys its cache the same way.
        assert!(!wanted);
        assert_eq!(env("BOXON_HW_RT").and_then(|v| v).as_deref(), Some(std::ffi::OsStr::new("0")));
        assert_eq!(lift.and_then(|v| v).as_deref(), Some(std::ffi::OsStr::new("0")));
    }
}

#[cfg(unix)]
#[test]
fn preload_skips_missing_db_and_usable_hits_memory_without_rw_open() {
    let (d, tools) = offline("preload_ro");
    assert!(!tools.db.exists());
    assert_eq!(tools.preload().unwrap(), 0);
    assert!(!tools.db.exists(), "preload must not create an empty db when self.db does not exist");

    {
        let t2 = tools.clone();
        std::thread::spawn(move || settled(|| t2.translate("vertex", HASH)).unwrap()).join().unwrap();
    }
    assert!(tools.db.is_file());

    let ro_dir = d.join("ro_db");
    std::fs::create_dir_all(&ro_dir).unwrap();
    let ro_db = ro_dir.join("tr-readonly.sqlite");
    // Checkpoint WAL and switch `tools.db` to DELETE journal mode after the worker thread dropped
    // its thread-local connection, then copy into a strictly read-only directory/file (0555/0444).
    {
        let c = rusqlite::Connection::open(&tools.db).unwrap();
        let _: String = c.query_row("PRAGMA journal_mode=DELETE", [], |r| r.get(0)).unwrap();
    }
    std::fs::copy(&tools.db, &ro_db).unwrap();
    std::fs::set_permissions(&ro_db, std::fs::Permissions::from_mode(0o444)).unwrap();
    std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();

    let ro_tools = Tools::offline(tools.containers.clone(), ro_db.clone(), tools.translate_dir.clone(), tools.probe.clone());
    let errs_before = DB_ERRORS.load(Relaxed);
    assert_eq!(ro_tools.preload().unwrap(), 1);
    assert!(ro_tools.usable("vertex", HASH));
    assert_eq!(ro_tools.mem.looked_up.load(Relaxed), 0);
    assert_eq!(DB_ERRORS.load(Relaxed), errs_before);

    std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::set_permissions(&ro_db, std::fs::Permissions::from_mode(0o644)).unwrap();
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(unix)]
#[test]
fn tool_candidates_checks_user_dirs_before_system_lib_dirs() {
    let xdg = Path::new("/tmp/xdg-data");
    let home = Path::new("/tmp/home");
    let dirs = super::tool_candidates(Some(xdg), Some(home));
    let cache_idx = dirs.iter().position(|p| p == &home.join(".cache/boxon-vulkan/bin")).unwrap();
    let xdg_idx = dirs.iter().position(|p| p == &xdg.join("boxon/vkback")).unwrap();
    let sys_idx = dirs.iter().position(|p| p == Path::new("/usr/lib/boxon")).unwrap();
    let local_sys_idx = dirs.iter().position(|p| p == Path::new("/usr/local/lib/boxon")).unwrap();
    assert!(cache_idx < xdg_idx);
    assert!(xdg_idx < sys_idx);
    assert!(sys_idx < local_sys_idx);
}

// ---- #275: releasing the containers a run keeps in memory once the store has them ----

#[test]
fn the_container_release_is_on_unless_switched_off() {
    use crate::shader::tools::release_enabled;
    assert!(release_enabled(None) && release_enabled(Some("")) && release_enabled(Some("1")));
    for off in ["0", "off", "OFF", "false", " 0 "] {
        assert!(!release_enabled(Some(off)), "{off:?}");
    }
}

/// INVARIANT (#275): a container whose write was dropped (the writer was behind) stays in memory
/// until the store has it; the release pass hands it to the writer again and the commit frees it.
/// A late translation (a compile after the release) reads it back from the store.
#[cfg(unix)]
#[test]
fn a_release_pass_persists_a_stuck_container_then_frees_it_and_a_late_compile_reloads_it() {
    let (d, translate_dir, probe) = fake_tools("release");
    let source = d.join("store").join(shaderdb::SOURCE_FILE);
    let tools = Tools::live(Some(source.clone()), d.join("store").join("db").join("tr-test.sqlite"), translate_dir, probe);
    // The writer dropped this container's write: it is in memory only (what `write_created` leaves then).
    let bytes = b"console container bytes".to_vec();
    let hash = crate::shaderstore::hex(&crate::shaderstore::hash16(&bytes));
    assert!(tools.mem.container_new("vertex", &hash, bytes.clone()).is_some());
    let held = tools.mem.held();
    assert_eq!((held.entries, held.bytes, held.released), (1, bytes.len() as u64, 0));
    assert_eq!(tools.footprint_buckets().containers, bytes.len() as u64, "the footprint's container bucket");
    assert!(Db::open(&source, Kind::Source).map_or(true, |s| s.container("vertex", &hash).unwrap().is_none()), "not in the store yet");

    let pass = tools.release_after_warmup();
    assert_eq!((pass.resubmitted, pass.resubmitted_bytes, pass.in_use, pass.pinned, pass.refused), (1, bytes.len() as u64, 0, 0, 0));
    let writer = tools.writer.as_ref().unwrap();
    assert!(writer.flush(std::time::Duration::from_secs(20)));
    assert_eq!((writer.dropped.load(Relaxed), writer.failed.load(Relaxed)), (0, 0), "{}", writer.report());
    // Committed: the bytes left memory, the key stays (the store has it), the store has the bytes.
    let held = tools.mem.held();
    assert_eq!((held.entries, held.bytes, held.released), (0, 0, 1));
    assert!(tools.container_written("vertex", &hash));
    assert_eq!(Db::open(&source, Kind::Source).unwrap().container("vertex", &hash).unwrap().as_deref(), Some(&bytes[..]));
    // A late pipeline compile still works: the container comes back from the store.
    assert_eq!(&**tools.container("vertex", &hash).unwrap(), &bytes[..]);
    assert_eq!(settled(|| tools.obtain("vertex", &hash)).unwrap().user_dwords, 16);
    // A second pass has nothing to do.
    let again = tools.release_after_warmup();
    assert_eq!((again.resubmitted, again.in_use, again.refused), (0, 0, 0));
    assert!(tools.release_report().contains("2 passes, 1 handed to the writer again"), "{}", tools.release_report());
    let _ = std::fs::remove_dir_all(&d);
}

/// INVARIANT (#275): no release while a compile still references a container: a pass skips bytes
/// somebody else holds, leaves them in memory, and frees them in a later pass once they are let go.
#[cfg(unix)]
#[test]
fn a_container_a_compile_holds_is_not_released_until_it_lets_go() {
    let (d, translate_dir, probe) = fake_tools("release-held");
    let source = d.join("store").join(shaderdb::SOURCE_FILE);
    let tools = Tools::live(Some(source.clone()), d.join("store").join("db").join("tr-test.sqlite"), translate_dir, probe);
    let bytes = b"held by a translation".to_vec();
    let hash = crate::shaderstore::hex(&crate::shaderstore::hash16(&bytes));
    tools.mem.container_new("pixel", &hash, bytes.clone());
    // A translation job's own handle (`Tools::container` from memory).
    let job = tools.container("pixel", &hash).unwrap();
    let pass = tools.release_after_warmup();
    assert_eq!((pass.in_use, pass.resubmitted), (1, 0));
    let writer = tools.writer.as_ref().unwrap();
    assert!(writer.flush(std::time::Duration::from_secs(20)));
    assert_eq!(tools.mem.held().entries, 1, "still in memory while the job holds it");
    assert_eq!(&job[..], &bytes[..]);
    drop(job);
    let pass = tools.release_after_warmup();
    assert_eq!((pass.in_use, pass.resubmitted), (0, 1));
    assert!(writer.flush(std::time::Duration::from_secs(20)));
    assert_eq!(tools.mem.held(), crate::shader::tools::release::Held { entries: 0, bytes: 0, released: 1 });
    let _ = std::fs::remove_dir_all(&d);
}

/// A holder's bytes survive the commit that clears the map's slot.
#[cfg(unix)]
#[test]
fn a_holders_bytes_outlive_the_release() {
    let (d, translate_dir, probe) = fake_tools("release-outlive");
    let source = d.join("store").join(shaderdb::SOURCE_FILE);
    let tools = Tools::live(Some(source), d.join("store").join("db").join("tr-test.sqlite"), translate_dir, probe);
    let bytes = b"outlives the map".to_vec();
    let hash = crate::shaderstore::hex(&crate::shaderstore::hash16(&bytes));
    let kept = tools.mem.container_new("compute", &hash, bytes.clone()).unwrap();
    tools.store(Write::Container { stage: "compute".into(), hash: hash.clone(), code: kept.clone() }).unwrap();
    assert!(tools.writer.as_ref().unwrap().flush(std::time::Duration::from_secs(20)));
    assert_eq!(tools.mem.held().entries, 0);
    assert_eq!(&**kept, &bytes[..]);
    let _ = std::fs::remove_dir_all(&d);
}

/// A run without a store has no copy but the memory: nothing is released, counted as pinned.
#[cfg(unix)]
#[test]
fn a_run_without_a_store_pins_its_containers() {
    let (d, translate_dir, probe) = fake_tools("release-nostore");
    let tools = Tools::live(None, d.join("run").join("tr-test.sqlite"), translate_dir, probe);
    crate::shaderstore::write_created(&tools, false, vec![("vertex".into(), b"only copy".to_vec())], None);
    assert!(!tools.has_store());
    let pass = tools.release_after_warmup();
    assert_eq!((pass.pinned, pass.resubmitted, pass.in_use), (1, 0, 0));
    assert_eq!(tools.mem.held().entries, 1);
    let hash = crate::shaderstore::hex(&crate::shaderstore::hash16(b"only copy"));
    assert_eq!(settled(|| tools.obtain("vertex", &hash)).unwrap().user_dwords, 16);
    let _ = std::fs::remove_dir_all(&d);
}

/// A writer that refuses (its queue is full) leaves the bytes where they are; the next pass tries again.
#[test]
fn a_refused_write_keeps_the_bytes_for_the_next_pass() {
    // Not the module-level import: that one is `cfg(unix)` and this test also builds for Windows.
    use crate::shaderdb::Write;
    let mem = Mem::default();
    mem.container_new("vertex", "aa", vec![1, 2, 3]);
    let pass = mem.release_pass(true, u64::MAX, |_, _, _| false);
    assert_eq!((pass.refused, pass.resubmitted), (1, 0));
    assert_eq!(mem.held().entries, 1);
    // The retry persists; `written` (the writer's callback) is what clears the slot.
    let mut seen = vec![];
    let pass = mem.release_pass(true, u64::MAX, |stage, hash, bytes| {
        seen.push((stage.to_owned(), hash.to_owned(), bytes.len()));
        mem.written(&Write::Container { stage: stage.to_owned(), hash: hash.to_owned(), code: bytes.clone() });
        true
    });
    assert_eq!((pass.resubmitted, pass.resubmitted_bytes), (1, 3));
    assert_eq!(seen, [("vertex".to_owned(), "aa".to_owned(), 3)]);
    assert_eq!(mem.held(), crate::shader::tools::release::Held { entries: 0, bytes: 0, released: 1 });
}

/// A pass hands over no more than its budget (half the writer's limit less what waits); the rest
/// waits for the next pass, and nothing leaves memory before a commit.
#[test]
fn a_pass_hands_over_no_more_than_its_budget_and_defers_the_rest() {
    use crate::shader::tools::release::release_budget;
    assert_eq!(
        (
            release_budget(0, 100),
            release_budget(30, 100),
            release_budget(80, 100)
        ),
        (50, 20, 0)
    );
    let mem = Mem::default();
    for i in 0..4u8 {
        mem.container_new("pixel", &format!("{i:02x}"), vec![i; 10]);
    }
    let pass = mem.release_pass(true, 25, |_, _, _| true);
    assert_eq!(
        (pass.resubmitted, pass.resubmitted_bytes, pass.deferred),
        (2, 20, 2)
    );
    assert_eq!(mem.held().entries, 4, "nothing leaves before a commit");
    let pass = mem.release_pass(true, 0, |_, _, _| true);
    assert_eq!((pass.resubmitted, pass.deferred), (0, 4));
}

/// Live-like tools over a fresh store whose writer (limit `limit`) the test holds up: the callback
/// of its first commit waits until the returned sender sends (or is dropped). Returns with the
/// writer held up and its queue empty.
#[cfg(unix)]
fn held_up_writer(
    name: &str,
    limit: usize,
) -> (
    PathBuf,
    Tools,
    Arc<shaderdb::Writer>,
    std::sync::mpsc::Sender<()>,
) {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    let (d, translate_dir, probe) = fake_tools(name);
    let source = d.join("store").join(shaderdb::SOURCE_FILE);
    let db = d.join("store").join("db").join("tr-test.sqlite");
    let live = Tools::live(Some(source.clone()), db.clone(), translate_dir, probe);
    let (entered_tx, entered) = std::sync::mpsc::channel();
    let (go, go_rx) = std::sync::mpsc::channel::<()>();
    let (mem, first) = (live.mem.clone(), AtomicBool::new(true));
    let writer = shaderdb::Writer::start(
        Some(db),
        Some(source),
        limit,
        Box::new(move |w| {
            if first.swap(false, SeqCst) {
                let _ = entered_tx.send(());
                let _ = go_rx.recv();
            }
            mem.written(w);
        }),
    );
    let tools = live.with_writer(writer.clone());
    assert!(writer.push(Write::Wanted {
        stage: "vertex".into(),
        hash: "00".into()
    }));
    entered
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("the writer took its first write");
    (d, tools, writer, go)
}

/// INVARIANT (#275): a release pass never fills the writer's queue to its limit, so a write of the
/// run's own (here a translation) is still taken while a backlog of stuck containers goes out; the
/// pass returns while the writer is held up (it waits for nothing), and once the writer moves on,
/// later passes persist and free every container, each read back from the store.
#[cfg(unix)]
#[test]
fn a_release_pass_leaves_the_writer_room_for_the_runs_own_writes() {
    use std::time::Duration;
    const LIMIT: usize = 64 << 10;
    let (d, tools, writer, go) = held_up_writer("release-room", LIMIT);
    // Containers whose writes were dropped earlier: twice the writer's limit.
    let n = 16u8;
    for i in 0..n {
        tools
            .mem
            .container_new("vertex", &format!("{i:02x}"), vec![i; 8 << 10]);
    }
    let pass = tools.release_after_warmup();
    assert!(pass.resubmitted > 0 && pass.deferred > 0, "{pass:?}");
    assert!(pass.resubmitted_bytes <= (LIMIT / 2) as u64, "{pass:?}");
    let own = Write::Shader {
        hash: "ab".into(),
        base: 0,
        meta: vec![],
        spirv: Arc::new(vec![0; LIMIT / 4]),
        dxil: None,
    };
    assert!(
        writer.push(own),
        "the run's own write was dropped behind the release pass: {}",
        writer.report()
    );
    assert_eq!(writer.dropped.load(Relaxed), 0);
    go.send(()).unwrap();
    for _ in 0..2 * n {
        assert!(writer.flush(Duration::from_secs(20)));
        if tools.mem.held().entries == 0 {
            break;
        }
        tools.release_after_warmup();
    }
    assert_eq!(
        tools.mem.held(),
        crate::shader::tools::release::Held {
            entries: 0,
            bytes: 0,
            released: n as usize
        }
    );
    assert_eq!(
        (writer.dropped.load(Relaxed), writer.failed.load(Relaxed)),
        (0, 0),
        "{}",
        writer.report()
    );
    for i in 0..n {
        assert_eq!(
            &**tools.container("vertex", &format!("{i:02x}")).unwrap(),
            &vec![i; 8 << 10][..]
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// INVARIANT (#275): a container waiting in the writer's queue is the same `Arc` as the one in
/// `Mem::containers`: the footprint counts its bytes once (in `containers`), not again in the
/// writer bucket, so `named` / `unnamed` stay true while a release pass's writes wait.
#[cfg(unix)]
#[test]
fn footprint_buckets_count_a_queued_container_once() {
    let (d, tools, writer, go) = held_up_writer("release-foot", 1 << 20);
    let bytes = vec![7u8; 32 << 10];
    let code = tools
        .mem
        .container_new("vertex", "aa", bytes.clone())
        .unwrap();
    assert!(writer.push(Write::Container {
        stage: "vertex".into(),
        hash: "aa".into(),
        code
    }));
    let b = tools.footprint_buckets();
    assert_eq!(b.containers, bytes.len() as u64);
    assert!(writer.queued_bytes() > bytes.len(), "the queue holds it");
    assert!(
        b.writer_queue < bytes.len() as u64,
        "counted twice: writer bucket {} with the container's {} bytes in `containers` already",
        b.writer_queue,
        bytes.len()
    );
    drop(go);
    assert!(writer.flush(std::time::Duration::from_secs(20)));
    let b = tools.footprint_buckets();
    assert_eq!((b.containers, b.writer_queue), (0, 0));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn no_window_command_and_shader_tool_spawns_522() {
    #[cfg(unix)]
    let mut cmd = {
        let mut c = super::no_window_command("sh");
        c.args(["-c", "printf 'vkback-headless-ok'"]);
        c
    };
    #[cfg(windows)]
    let mut cmd = {
        let mut c = super::no_window_command("cmd");
        c.args(["/C", "echo vkback-headless-ok"]);
        c
    };
    let out = cmd.output().expect("spawn no_window_command");
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("vkback-headless-ok"));

    // Source-level regression guard (#522): ensure production spawns in `shader.rs` and
    // `shader/tools.rs` route through `no_window_command` rather than raw `Command::new`.
    let shader_src = include_str!("../shader.rs");
    let raw_in_shader = shader_src.matches("Command::new(").count();
    assert_eq!(
        raw_in_shader, 1,
        "only `no_window_command` itself may call `Command::new(` in shader.rs (found {raw_in_shader})"
    );
    let tools_src = include_str!("tools.rs");
    assert!(
        !tools_src.contains("Command::new("),
        "shader/tools.rs must route every subprocess spawn through `super::no_window_command` (#522)"
    );
}
