//! translate-dir [--host-max-wave <32|64>] [--no-rdna] IN_DIR OUT_DIR: every `<stage>-<hash>.bin`
//! console container in IN_DIR is translated with boxon-vkshader; OUT/<STAGE>/<hash>.dxil +
//! .meta.json (same schema as tools/extract_corpus.py) on success, OUT/failures.tsv (hash, stage,
//! error) otherwise. Defaults to 64-lane + RDNA (`emit::set_vkback_host()`) when flags are omitted.
//!
//! translate-dir --fingerprint [--host-max-wave <32|64>] [--no-rdna]: boxon-vkshader's
//! `emit::translation_fingerprint()` in hex, with this tool's settings and the environment's
//! switches applied: everything a translation made by this process environment depends on besides
//! the container. vkback keys its shader cache on it (`shader::cache_folder_for_profile`), so
//! every switch the translator reads is in the key (audit A24, `#497`).
use std::{fmt::Write as _, fs, path::PathBuf};
use rayon::prelude::*;
use boxon_vkshader::{HwStage, RootType};
use boxon_vkshader::emit::{self, HostShader};

fn stage_name(s: HwStage) -> &'static str {
    match s { HwStage::Ls => "LS", HwStage::Hs => "HS", HwStage::Es => "ES", HwStage::Gs => "GS", HwStage::Vs => "VS", HwStage::Ps => "PS", HwStage::Ms => "MS", HwStage::Cs => "CS" }
}
fn root_code(r: RootType) -> u32 {
    match r { RootType::Constants => 0, RootType::Descriptor => 1, RootType::Table => 2, RootType::ImmediateSampler => 3, RootType::ResourceHeap => 4, RootType::SamplerHeap => 5, RootType::Other(x) => 6 + x }
}
fn list(v: &[u8]) -> String { format!("[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")) }
fn meta(s: &HostShader, threads: Option<[u32; 3]>) -> String {
    let mut o = String::new();
    write!(o, "{{\"stage\":\"{}\",\"user_data\":[", stage_name(s.stage)).unwrap();
    o += &s.user_data.iter().map(|u| format!("[{},{},{},{}]", u.index, u.slot, root_code(u.root), u.dword)).collect::<Vec<_>>().join(",");
    write!(o, "],\"user_dwords\":{},\"root_cbvs\":{},\"root_srvs\":{},\"root_uavs\":{},\"root_indexed_views\":[", s.user_data_dwords(), list(&s.root_cbvs), list(&s.root_srvs), list(&s.root_uavs)).unwrap();
    o += &s.root_indexed_views.iter().map(|v| format!("[{},{},{},{},{}]", v.table_slot, v.constant_slot, v.constant_dword, v.byte_offset, v.shift)).collect::<Vec<_>>().join(",");
    o += "],\"half_views\":[";
    o += &s.half_views.iter().map(|v| format!("[{},{}]", v.slot, v.dword)).collect::<Vec<_>>().join(",");
    write!(o, "],\"static_samplers\":{},\"samplers\":[", s.static_samplers.len()).unwrap();
    o += &s.static_samplers.iter().map(|q| format!("{{\"filter\":{},\"address\":[{},{},{}],\"bias\":{},\"aniso\":{},\"cmp\":{},\"border\":{},\"min_lod\":{},\"max_lod\":{}}}", q.filter_for_host(true), q.address[0], q.address[1], q.address[2], q.mip_lod_bias, q.max_anisotropy, q.comparison, q.border, q.min_lod, q.max_lod)).collect::<Vec<_>>().join(",");
    o += "]";
    // A compute program's group size: a dispatch counted in threads (`DispatchX` flag 0x20) runs
    // the groups that hold them, as boxon-gpu-vk's `dispatch_groups` does. Taken from the native
    // programs as boxon-gpu-vk's `pipeline::translate` takes it.
    if let Some([x, y, z]) = threads {
        write!(o, ",\"threads\":[{x},{y},{z}]").unwrap();
    }
    // Lane branches the console runs for every lane that stayed per lane, and why (boxon-vkshader
    // `HostShader::kept_per_lane`): vkback counts the pipeline (rule 32).
    if let Some(why) = s.kept_per_lane {
        write!(o, ",\"kept_per_lane\":{}", json_str(why)).unwrap();
    }
    o += "}";
    o
}
/// `text` as a JSON string (the refusal texts are plain ASCII; quotes and backslashes escaped).
fn json_str(text: &str) -> String {
    format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}
/// A compute container's group size (boxon-gpu-vk `pipeline::translate`).
fn cs_threads(container: &[u8]) -> Option<[u32; 3]> {
    let c = boxon_vkshader::Container::parse(container).ok()?;
    let part = c.part(boxon_vkshader::FourCC::DXIL).or(c.part(boxon_vkshader::FourCC::ACCC))?;
    boxon_vkshader::native_programs(part.data).ok()?.iter().find_map(|p| match &p.io {
        boxon_vkshader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    })
}

fn main() {
    let mut a = std::env::args().skip(1);
    let mut fingerprint = false;
    let mut spilled = false;
    let mut host_max_wave: Option<u32> = None;
    let mut no_rdna = false;
    let mut pos: Vec<String> = Vec::new();
    while let Some(arg) = a.next() {
        match arg.as_str() {
            "--spilled" => spilled = true,
            "--fingerprint" => fingerprint = true,
            "--host-max-wave" => {
                let raw = a.next().unwrap_or_else(|| {
                    eprintln!("translate-dir: --host-max-wave requires 32 or 64");
                    std::process::exit(2);
                });
                match raw.parse::<u32>() {
                    Ok(32) | Ok(64) => host_max_wave = Some(raw.parse().unwrap()),
                    _ => {
                        eprintln!("translate-dir: --host-max-wave expects 32 or 64, got {raw:?}");
                        std::process::exit(2);
                    }
                }
            }
            "--no-rdna" => no_rdna = true,
            _ => pos.push(arg),
        }
    }
    if spilled {
        // translate-dir --spilled IN_DIR: hashes of the compute containers whose programs read a spilled
        // user-data table, i.e. the console's ray-tracing structure builder (boxon-gpu-vk's `of_builder`).
        let inp = PathBuf::from(pos.into_iter().next().unwrap());
        for e in fs::read_dir(&inp).unwrap().filter_map(|e| e.ok()) {
            let name = e.file_name().to_string_lossy().to_string();
            let Some(hash) = name.strip_prefix("compute-").and_then(|n| n.strip_suffix(".bin")) else { continue };
            let Ok(bytes) = fs::read(e.path()) else { continue };
            let Ok(c) = boxon_vkshader::Container::parse(&bytes) else { continue };
            let spilled = c.part(boxon_vkshader::FourCC::DXIL).and_then(|part| boxon_vkshader::native_programs(part.data).ok()).is_some_and(|ps| ps.iter().any(boxon_vkshader::spill::is_spilled));
            if spilled {
                println!("{hash}");
            }
        }
        return;
    }
    // vkback's host settings (one definition, shared with the PE side's translation).
    // INVARIANT (#497): Default is 64-lane + RDNA (`set_vkback_host()`) when flags are omitted so
    // AMD RDNA2+ fingerprints and translations stay byte-for-byte identical.
    emit::set_vkback_host();
    if let Some(w) = host_max_wave {
        emit::set_host_max_wave(w);
    }
    if no_rdna {
        emit::set_host_rdna(false);
    }
    // Pixel programs whose DB_SHADER_CONTROL has DEPTH_BEFORE_SHADER get the early depth-stencil
    // test, as the console runs them (boxon-vkshader `early_depth`). Was
    // VKB_EARLY_DEPTH=1; on for good since validate1 (2026-11-28: hair seam artifact gone).
    emit::set_early_depth(true);
    if fingerprint {
        // After every setting above: the fingerprint reads them.
        println!("{}", emit::translation_fingerprint().iter().map(|b| format!("{b:02x}")).collect::<String>());
        return;
    }
    let mut pos = pos.into_iter();
    let (inp, out) = (PathBuf::from(pos.next().unwrap()), PathBuf::from(pos.next().unwrap()));
    let files: Vec<_> = fs::read_dir(&inp).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
    let results: Vec<(String, String, Result<(), String>)> = files.par_iter().map(|p| {
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        let (stage, hash) = name.split_once('-').map(|(s, h)| (s.to_string(), h.to_string())).unwrap_or_default();
        let bytes = fs::read(p).unwrap();
        let r = std::panic::catch_unwind(|| emit::translate(&bytes));
        let r = match r {
            Ok(Ok(h)) => {
                let d = out.join(stage_name(h.stage));
                fs::create_dir_all(&d).unwrap();
                fs::write(d.join(format!("{hash}.dxil")), &h.dxil).unwrap();
                fs::write(d.join(format!("{hash}.meta.json")), meta(&h, cs_threads(&bytes))).unwrap();
                Ok(())
            }
            Ok(Err(e)) => Err(format!("{e}")),
            Err(_) => Err("PANIC".to_string()),
        };
        (hash, stage, r)
    }).collect();
    let mut tsv = String::new();
    let (mut ok, mut bad) = (0, 0);
    for (h, s, r) in &results { match r { Ok(()) => ok += 1, Err(e) => { bad += 1; writeln!(tsv, "{h}\t{s}\t{}", e.replace('\n', " ")).unwrap(); } } }
    fs::write(out.join("failures.tsv"), tsv).unwrap();
    println!("translated {ok}, failed {bad}");
}
