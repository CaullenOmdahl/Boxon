//! `boxon`: command-line front end for PE inspection, import census, shader translation, and
//! D3D12.X / RDNA2 workload execution.
//!
//! ## Ownership, Threading, and Dataflow
//! `main` initializes process-wide `tracing` logging on the primary thread, parses owned [`Cli`]
//! arguments via `clap`, and dispatches synchronously into the selected subcommand (`inspect`,
//! `census`, `shader`, `translate`, `run`, or `show_config`). Every command reads user-supplied
//! paths (including optional `--plugin-plan` lockfiles) and writes only to stdout or external
//! user cache/data directories outside the repository.

mod census;
mod inspect;
pub mod plugin_abi;
pub mod plugin_host;
mod run;
mod run_support;
mod shader;
#[cfg(all(windows, feature = "diagnostics"))]
mod title_patch;
mod translate;

/// Null-terminated relative directory pointer exported for the D3D12 Agility SDK loader.
#[cfg(windows)]
#[repr(transparent)]
pub struct AgilitySdkPath(*const core::ffi::c_char);

// SAFETY: `AgilitySdkPath` wraps a static NUL-terminated C string literal address.
#[cfg(windows)]
unsafe impl Sync for AgilitySdkPath {}

/// D3D12 Agility SDK version exported by the host executable.
#[cfg(windows)]
#[allow(non_upper_case_globals)]
#[unsafe(no_mangle)]
pub static D3D12SDKVersion: u32 = 614;

/// Relative directory searched for `D3D12Core.dll` by the D3D12 Agility SDK loader.
#[cfg(windows)]
#[allow(non_upper_case_globals)]
#[unsafe(no_mangle)]
pub static D3D12SDKPath: AgilitySdkPath = AgilitySdkPath(c".\\D3D12\\".as_ptr());

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "boxon",
    version,
    about = "Custom Software Runtime and proving ground for homebrew D3D12.X / RDNA2 workloads on Linux/Proton and Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// target software and homebrew test-workload directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`BOXON_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader
        /// (translated for this host's wave sizes unless --host-lanes says).
        #[arg(long)]
        pipelines: bool,
        /// Translate for a host whose waves are MIN-MAX lanes (32-32 for
        /// NVIDIA, 32-64 for AMD RDNA): shaders that need another wave size
        /// are listed as failures. Default: any wave size.
        #[arg(long, value_name = "MIN-MAX", value_parser = parse_lanes)]
        host_lanes: Option<(u32, u32)>,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Write translated shaders to the on-disk shader cache.
        #[arg(long)]
        cache: bool,
        /// Override shader cache directory (defaults to configured shaders cache dir).
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Disable native 16-bit shader ops when populating the offline cache.
        #[arg(long)]
        no_native16: bool,
        /// Use 1,000,000 view slots (PORTABLE_VIEWS) instead of VIEW_SLOTS when caching offline.
        #[arg(long)]
        portable_views: bool,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The hardware profile exposed to the target binary (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// Optional resolved `plugins.lock.json` launch plan produced by `boxon-plugins`.
        #[arg(long, value_name = "LOCKFILE")]
        plugin_plan: Option<PathBuf>,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the resolved configuration and check it, with the GPUs the direct
    /// Vulkan engine sees and the one it would run on (docs/gpu-selection.md).
    Config {
        /// Print only the GPU list and choice, as JSON (for a front end).
        #[arg(long)]
        gpu_json: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

fn main() -> Result<()> {
    boxon_core::logging::init("info");
    // The audio recorder `run` starts for `BOXON_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if boxon_hle::modules::audio::capture::child() {
        return Ok(());
    }
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            host_lanes,
            cache,
            cache_dir,
            no_native16,
            portable_views,
        } => translate::run(
            paths,
            validate,
            pipelines,
            list,
            jobs,
            host_lanes,
            cache,
            cache_dir,
            no_native16,
            portable_views,
        ),
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            plugin_plan,
            title_args,
        } => run::run(
            &exe,
            unimplemented,
            strict,
            execute,
            console,
            plugin_plan.as_deref(),
            &title_args,
        ),
        Command::Config { gpu_json } => show_config(gpu_json),
    }
}

/// `MIN-MAX` lanes per wave, or one size `N`.
fn parse_lanes(s: &str) -> Result<(u32, u32), String> {
    let (a, b) = s.split_once('-').unwrap_or((s, s));
    let n = |x: &str| {
        x.trim()
            .parse::<u32>()
            .ok()
            .filter(|n| n.is_power_of_two() && (4..=128).contains(n))
            .ok_or_else(|| format!("{x:?} is not a wave size (4 to 128, a power of two)"))
    };
    let (a, b) = (n(a)?, n(b)?);
    if a > b {
        return Err(format!("{a} is more than {b}"));
    }
    Ok((a, b))
}

fn show_config(gpu_json: bool) -> Result<()> {
    let cfg = boxon_core::Config::load()?;
    let gpu = cfg.gpu.as_ref().map(|g| g.selector.as_str());
    if gpu_json {
        let report =
            boxon_hle::gpu_report(gpu, true).map_err(|e| anyhow::anyhow!("GPU report: {e}"))?;
        print!("{report}");
        return Ok(());
    }
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    match &cfg.gpu {
        Some(g) => println!("gpu.device  : {}  (from {})", g.selector, g.from),
        None => println!(
            "gpu.device  : (not set: the first discrete GPU able to run the engine, else an integrated one)"
        ),
    }
    // Asks the engine's unix library: the same list and rule a run uses. Enumerating wakes a
    // runtime-suspended GPU for a few seconds.
    match boxon_hle::gpu_report(gpu, false) {
        Ok(report) => print!("{report}"),
        Err(e) => println!("gpu         : (list unavailable: {e})"),
    }
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = boxon_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the configured target software + test workloads.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = boxon_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see boxon.example.toml)"
    );
    Ok(all)
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn parses_run_plugin_plan_flag() {
        let parsed = Cli::try_parse_from([
            "boxon",
            "run",
            "target.exe",
            "--plugin-plan",
            "/tmp/plugins.lock.json",
            "--execute",
            "--",
            "-nosplash",
        ])
        .expect("valid run invocation");
        match parsed.command {
            Command::Run {
                exe,
                execute,
                plugin_plan,
                title_args,
                ..
            } => {
                assert_eq!(exe, PathBuf::from("target.exe"));
                assert!(execute);
                assert_eq!(plugin_plan, Some(PathBuf::from("/tmp/plugins.lock.json")));
                assert_eq!(title_args, vec!["-nosplash"]);
            }
            _ => panic!("expected Command::Run"),
        }
    }
}
