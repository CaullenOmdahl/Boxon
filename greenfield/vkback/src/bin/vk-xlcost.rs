//! vk-xlcost: what RADV makes of every translated compute shader, offline (no game run).
//!
//! For each `CS/<hash>.dxil` + `.meta.json` that `translate-dir` wrote into a folder (the whole-store
//! translation of `<scratch>/uprev/xl/ab.sh`), runs dxil-probe as a run does (`shader::interface`,
//! `shader::push_base_of`), makes the compute pipeline exactly as a run does (`layout::make` + `layout::with_samplers`,
//! `pipejob::make_with`: the same SPIR-V patches and console wave size) with
//! VK_KHR_pipeline_executable_properties' capture flags, and writes one TSV row per shader: RADV's
//! statistics (instructions, SGPRs, VGPRs, spills, scratch, ...) and counts read from the
//! compiled assembly: waterfall loops (`s_and_not1_wrexec` back edges, one per non-uniform
//! descriptor access), buffer loads, `s_wait_loadcnt` waits, `v_readfirstlane`.
//! `greenfield/tools/xlcost/rank.py` joins the rows with the console's own instruction counts and
//! measured GPU time into the ranking (docs/tools.md, "Translation cost ranking").
//!
//! Usage: `vk-xlcost <translate-dir out> <out.tsv> [--probe <dxil-probe>] [--jobs N]
//! [--only <file of hashes>] [--isa <dir>] [--wave 32|64]` (`--isa`: keep each shader's assembly as `<dir>/<hash>.s`;
//! `--wave`: force one required subgroup size on every shader, the what-if of the #228 Wave32/Wave64 audit).
//! The probe defaults to `~/.cache/boxon-vulkan/bin/dxil-probe` / `~/.local/share/boxon/vkback/dxil-probe` (with legacy fallback).
//!
//! Why home-made (rule 19): RGP and Fossilize need a run or a capture; this needs neither and covers
//! all ~2,700 compute shaders of the store in minutes. Cost: GPU-driver compiles only (no
//! dispatch), ~1-2 GB RAM at 6 jobs.
use ash::vk;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use vkback::dev::Dev;
use vkback::pipejob::{self, Code, Job};
use vkback::shader::{self, Waves};

struct Args {
    dir: PathBuf,
    out: PathBuf,
    probe: PathBuf,
    jobs: usize,
    only: Option<std::collections::HashSet<String>>,
    isa: Option<PathBuf>,
    /// `--wave 32|64`: compile every shader at this required subgroup size instead of the console's
    /// (a what-if for the Wave32/Wave64 audit of #228: a program whose lane code is only right at
    /// its own console wave size is measured, not made correct).
    wave: Option<u32>,
}

fn args() -> Result<Args, String> {
    parse_args(std::env::args().skip(1).collect())
}

fn parse_args(a: Vec<String>) -> Result<Args, String> {
    let usage = "usage: vk-xlcost <translate-dir out> <out.tsv> [--probe <dxil-probe>] [--jobs N] [--only <hash file>] [--isa <dir>]";
    if a.len() < 2 {
        return Err(usage.into());
    }
    let probe = vkback::shader::installed_tool("dxil-probe").unwrap_or_else(|| vkback::shader::default_tool_path("dxil-probe"));
    let mut r = Args { dir: a[0].clone().into(), out: a[1].clone().into(), probe, jobs: 6, only: None, isa: None, wave: None };
    let mut i = 2;
    while i < a.len() {
        let v = a.get(i + 1).ok_or(usage)?;
        match a[i].as_str() {
            "--probe" => r.probe = v.into(),
            "--jobs" => r.jobs = v.parse().map_err(|_| usage)?,
            "--only" => r.only = Some(std::fs::read_to_string(v).map_err(|e| format!("{v}: {e}"))?.split_whitespace().map(|h| h.to_ascii_lowercase()).collect()),
            "--isa" => r.isa = Some(v.into()),
            "--wave" => r.wave = Some(v.parse().ok().filter(|w| matches!(w, 32 | 64)).ok_or(usage)?),
            _ => return Err(usage.into()),
        }
        i += 2;
    }
    Ok(r)
}

/// Counts read from RADV's assembly text.
#[derive(Default)]
struct Asm {
    waterfalls: u32,
    buffer_loads: u32,
    buffer_stores: u32,
    load_waits_0: u32,
    readfirstlane: u32,
    global: u32,
}

fn count_asm(text: &str) -> Asm {
    let mut a = Asm::default();
    for l in text.lines() {
        let op = l.split_whitespace().next().unwrap_or("");
        match op {
            o if o.starts_with("s_and_not1_wrexec") || o.starts_with("s_andn2_wrexec") => a.waterfalls += 1,
            o if o.starts_with("buffer_load") => a.buffer_loads += 1,
            o if o.starts_with("buffer_store") || o.starts_with("buffer_atomic") => a.buffer_stores += 1,
            o if o.starts_with("global_") => a.global += 1,
            "v_readfirstlane_b32" => a.readfirstlane += 1,
            "s_wait_loadcnt" if l.contains("0x0") && !l.contains("0x0,") => a.load_waits_0 += 1,
            _ => {}
        }
    }
    a
}

/// One shader: probe, compile, read back. Returns the TSV row (without the hash).
fn one(d: &Dev, sets: [vk::DescriptorSetLayout; 2], a: &Args, hash: &str, tmp: &Path) -> Result<String, String> {
    let cs = a.dir.join("CS");
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(cs.join(format!("{hash}.meta.json"))).map_err(|e| format!("meta: {e}"))?).map_err(|e| format!("meta: {e}"))?;
    let (dwords, roots) = shader::interface(&meta)?;
    let spv = tmp.join(format!("{hash}.spv"));
    let mut cmd = std::process::Command::new(&a.probe);
    cmd.arg(cs.join(format!("{hash}.dxil"))).arg(&spv).arg("--push-base").arg(shader::push_base_of("compute").to_string()).arg("--user-dwords").arg(dwords.to_string());
    cmd.args(shader::derivative_args(d.compute_derivatives));
    if !roots.is_empty() {
        cmd.arg("--root").arg(roots.iter().map(|(c, s)| format!("{c}:{s}")).collect::<Vec<_>>().join(","));
    }
    let out = cmd.output().map_err(|e| format!("probe: {e}"))?;
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    if !said.contains("\"status\":\"ok\"") {
        return Err(format!("dxil-spirv: {}", said.lines().last().unwrap_or("").chars().take(200).collect::<String>()));
    }
    let waves = Waves::from_probe(&said).map(|w| match a.wave {
        Some(n) => Waves { min: n, max: n, preferred: n, heuristic_min: 0, heuristic_max: 0 },
        None => w,
    });
    let bytes = std::fs::read(&spv).map_err(|e| format!("spv: {e}"))?;
    let _ = std::fs::remove_file(&spv);
    let words = shader::spirv_words(&bytes)?;
    // Set 2 holds the shader's static samplers, as a run's `pipeline_layout` makes it.
    let mut descs: [Option<shader::SamplerDesc>; 9] = [None; 9];
    for (i, q) in shader::samplers(&meta).into_iter().enumerate().take(9) {
        descs[i] = Some(q);
    }
    let (layout, set2, samplers) = vkback::layout::with_samplers(d, sets, &descs)?;
    let free = || {
        // SAFETY: the pipeline using them is destroyed (or was never made).
        unsafe {
            d.dev.destroy_pipeline_layout(layout, None);
            d.dev.destroy_descriptor_set_layout(set2, None);
            for s in &samplers {
                d.dev.destroy_sampler(*s, None);
            }
        }
    };
    let job = Job { id: 0, n: 0, stages: vec![(vk::ShaderStageFlags::COMPUTE, Code::Words(words), waves)], layout, sampler_key: [0; 16], gfx: None };
    let flags = vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR | vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
    let pipe = match pipejob::make_with(&d.dev, vk::PipelineCache::null(), &job, flags) {
        Ok(p) => p,
        Err(e) => {
            free();
            return Err(e);
        }
    };
    let px = ash::khr::pipeline_executable_properties::Device::new(&d.instance, &d.dev);
    // SAFETY: `pipe` is a live pipeline made with the capture flags; the device has the extension
    // (Dev::new enables it when offered); each two-call query sizes its output first.
    let r = unsafe {
        let info = vk::PipelineInfoKHR::default().pipeline(pipe);
        let props = px.get_pipeline_executable_properties(&info).map_err(|e| e.to_string())?;
        let exec = vk::PipelineExecutableInfoKHR::default().pipeline(pipe).executable_index(0);
        let stats = px.get_pipeline_executable_statistics(&exec).map_err(|e| e.to_string())?;
        let mut cols = vec![];
        for s in &stats {
            let name = s.name_as_c_str().map(|c| c.to_string_lossy().replace(' ', "_")).unwrap_or_default();
            let v = match s.format {
                vk::PipelineExecutableStatisticFormatKHR::BOOL32 => u64::from(s.value.b32),
                vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64 as u64,
                vk::PipelineExecutableStatisticFormatKHR::UINT64 => s.value.u64,
                _ => s.value.f64 as u64,
            };
            cols.push(format!("{name}={v}"));
        }
        // Sizes first (ash's call), then the texts into our buffers through the raw entry point.
        let mut reps = px.get_pipeline_executable_internal_representations(&exec).map_err(|e| e.to_string())?;
        let mut bufs: Vec<Vec<u8>> = reps.iter().map(|r| vec![0u8; r.data_size]).collect();
        for (r, b) in reps.iter_mut().zip(bufs.iter_mut()) {
            r.p_data = b.as_mut_ptr().cast();
        }
        let mut count = reps.len() as u32;
        let res = (px.fp().get_pipeline_executable_internal_representations_khr)(d.dev.handle(), &exec, &mut count, reps.as_mut_ptr());
        if res != vk::Result::SUCCESS && res != vk::Result::INCOMPLETE {
            return Err(format!("internal representations: {res}"));
        }
        let mut asm = String::new();
        for (r, b) in reps.iter().zip(&bufs) {
            let name = r.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
            if name.contains("Assembly") || name.contains("Disassembly") {
                asm = String::from_utf8_lossy(&b[..b.iter().position(|&x| x == 0).unwrap_or(b.len())]).into_owned();
            }
        }
        let c = count_asm(&asm);
        if let Some(dir) = &a.isa {
            let _ = std::fs::write(dir.join(format!("{hash}.s")), &asm);
        }
        let subgroup = props.first().map_or(0, |p| p.subgroup_size);
        Ok(format!(
            "ok\t{subgroup}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            c.waterfalls,
            c.buffer_loads,
            c.buffer_stores,
            c.global,
            c.load_waits_0,
            c.readfirstlane,
            cols.join(" ")
        ))
    };
    // SAFETY: nothing else holds the pipeline.
    unsafe { d.dev.destroy_pipeline(pipe, None) };
    free();
    r
}

fn main() -> Result<(), String> {
    let a = args()?;
    let d = Dev::new()?;
    let layout = vkback::layout::make(&d, 0)?;
    let mut hashes: Vec<String> = std::fs::read_dir(a.dir.join("CS"))
        .map_err(|e| format!("{}: {e}", a.dir.display()))?
        .filter_map(|e| e.ok()?.file_name().to_str()?.strip_suffix(".dxil").map(str::to_owned))
        .filter(|h| a.only.as_ref().is_none_or(|o| o.contains(h)))
        .collect();
    hashes.sort();
    if let Some(dir) = &a.isa {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let tmp = std::env::temp_dir().join(format!("vk-xlcost-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let out = Mutex::new(std::fs::File::create(&a.out).map_err(|e| format!("{}: {e}", a.out.display()))?);
    writeln!(out.lock().unwrap(), "hash\tstatus\tsubgroup\twaterfalls\tbuffer_loads\tbuffer_stores\tglobal\tload_waits_0\treadfirstlane\tstats").map_err(|e| e.to_string())?;
    let next = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    eprintln!("vk-xlcost: {} on {}: {} compute shaders, {} jobs", d.name, a.dir.display(), hashes.len(), a.jobs);
    std::thread::scope(|s| {
        for _ in 0..a.jobs.max(1) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    let Some(h) = hashes.get(i) else { break };
                    let row = one(&d, layout.sets, &a, h, &tmp).unwrap_or_else(|e| {
                        failed.fetch_add(1, Relaxed);
                        format!("error\t\t\t\t\t\t\t\t{}", e.replace(['\t', '\n'], " "))
                    });
                    let _ = writeln!(out.lock().unwrap(), "{h}\t{row}");
                    if (i + 1).is_multiple_of(250) {
                        eprintln!("vk-xlcost: {}/{}", i + 1, hashes.len());
                    }
                }
            });
        }
    });
    let _ = std::fs::remove_dir_all(&tmp);
    eprintln!("vk-xlcost: done, {} failed", failed.load(Relaxed));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_args;

    fn args(extra: &[&str]) -> Result<super::Args, String> {
        parse_args(["tr", "out.tsv"].iter().chain(extra).map(|s| (*s).to_owned()).collect())
    }

    #[test]
    fn wave_asks_for_one_required_subgroup_size() {
        assert_eq!(args(&[]).unwrap().wave, None);
        assert_eq!(args(&["--wave", "32"]).unwrap().wave, Some(32));
        assert_eq!(args(&["--wave", "64", "--jobs", "2"]).unwrap().wave, Some(64));
        // a size no RDNA wave has, or none at all, is the usage line
        assert!(args(&["--wave", "16"]).is_err());
        assert!(args(&["--wave"]).is_err());
    }
}
