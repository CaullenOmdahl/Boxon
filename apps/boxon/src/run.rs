//! Title launch pipeline: PE preparation, virtual drives, HLE import binding, runtime hooks,
//! `.xmp` plugin lifecycle orchestration, and target main-thread execution.
//!
//! ## Ownership, Threading, and Dataflow
//! [`run`] executes single-threaded on the CLI main thread during setup: loading configuration,
//! reading `--plugin-plan` provenance, preparing and mapping the target PE32+ image, mounting
//! virtual drives `G:` / `T:` and pre-loader VFS overlays, binding imports, applying loader hooks
//! and two-phase plugin patches, initializing guest plugin DLLs, and finally spawning the target
//! entry thread (`LoadedImage::spawn_main`) while joining its exit code.

use std::path::Path;

use anyhow::Result;

use crate::{Console, Unimplemented};

/// Prepares, maps, binds, applies optional `--plugin-plan` overlays/patches/DLLs, and (when
/// `execute` is `true`) runs `exe`.
#[cfg(windows)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
    plugin_plan: Option<&Path>,
    title_args: &[String],
) -> Result<()> {
    use std::sync::Arc;
    use anyhow::Context;
    use boxon_hle::{HleResolver, HostPolicy};
    use boxon_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};
    use crate::run_support::{
        LateDlls, LoaderLock, check_startup_archive, descriptor_sites_for, frame_rate_for,
        prepared_image_name, resolution_for, title_dll,
    };

    fn on_process_exit() {
        crate::plugin_host::shutdown_all();
        boxon_gpu_vk::unixgate::close();
    }

    // A target binary that relaunched itself: the old process must be gone first.
    boxon_hle::modules::lifecycle::wait_for_previous();
    boxon_loader::before_threads_end(on_process_exit);
    let cfg = boxon_core::Config::load()?;
    // Resolved now: umem starts at the title's first GPU allocation, possibly in another directory.
    boxon_hle::set_gpu_selector(cfg.gpu.as_ref().map(|g| g.selector.clone()));
    let plan = crate::plugin_host::load_plan(plugin_plan)?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = boxon_loader::prepare(&original)?;
    let pristine_rva = plan
        .has_patches()
        .then(|| crate::plugin_host::build_pristine_rva_image(&original, &prepared.info));
    // Large PE images can be hundreds of MiB: drop the raw copy immediately.
    drop(original);
    let hash = prepared.original_hash.to_hex();
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = boxon_hle::runtime::Title::from_manifest(&manifest);
    let profile = match boxon_game::load_profile((title.id != 0).then_some(title.id), &hash) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("profile        ignoring invalid external title profile: {err:#}");
            None
        }
    };
    match &profile {
        Some(p) => {
            println!("profile        {} ({hash})", p.label);
            if execute && let Some(startup) = &p.startup {
                check_startup_archive(&title_dir.join(&startup.archive), startup.magic)?;
            }
        }
        None => println!("profile        none ({hash})"),
    }

    let images = cfg.cache_subdir("images")?;
    let shader_dir = cfg.cache_subdir("shaders")?;
    boxon_hle::modules::vk_hle::d3d12x::use_shader_cache(shader_dir);
    let image = boxon_loader::load(&prepared, &images)?;
    drop(prepared);
    let image_size = image.info().size_of_image as usize;
    if boxon_loader::hooks::no_watchdog_requested()
        && let Some(p) = &profile
        && !p.watchdog_patches.is_empty()
    {
        let patches: Vec<boxon_loader::hooks::CodePatch> = p
            .watchdog_patches
            .iter()
            .map(|w| boxon_loader::hooks::CodePatch {
                what: w.what.clone(),
                rva: w.rva,
                expect: w.expect.clone(),
                new: w.new.clone(),
            })
            .collect();
        // SAFETY: image just mapped, and no target code has run yet.
        let applied =
            unsafe { boxon_loader::hooks::apply_patches(image.base(), image_size, &patches) };
        println!(
            "watchdog       {applied} patch(es) applied ({})",
            boxon_loader::hooks::NO_WATCHDOG_ENV
        );
    }

    boxon_hle::runtime::set_main_image(image.base());
    boxon_hle::runtime::set_image_path(image.base(), exe);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let image_name = prepared_image_name(exe);
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // Console fixed drives: package root as `G:`, temporary files `T:`.
    boxon_hle::modules::files::mount_at('G', title_dir);
    crate::plugin_host::apply_pre_loader(&plan)?;
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    boxon_hle::modules::files::mount_at('T', &temp);
    let title_id = title.id;
    boxon_hle::runtime::set_title(boxon_hle::runtime::Title { storage, ..title });
    boxon_hle::set_console(match console {
        Console::SeriesX => boxon_hle::console::Console::SeriesX,
        Console::SeriesS => boxon_hle::console::Console::SeriesS,
    });
    println!("console        {}", boxon_hle::console::current().name());
    let dlls = boxon_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        boxon_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    struct BvhHookResolver<'a>(&'a dyn boxon_loader::ImportResolver);
    impl boxon_loader::ImportResolver for BvhHookResolver<'_> {
        fn resolve(&self, dll: &str, symbol: &boxon_pe::ImportSymbol) -> boxon_loader::Resolution {
            let found = self.0.resolve(dll, symbol);
            if let boxon_loader::Resolution::Found {
                address,
                provenance: boxon_loader::Provenance::Title,
            } = found
                && let boxon_pe::ImportSymbol::Name { name, .. } = symbol
                && let Some(hook) = boxon_gpu_vk::bvh_hook::resolve(dll, name, address)
            {
                return boxon_loader::Resolution::Found {
                    address: hook,
                    provenance: boxon_loader::Provenance::Hle,
                };
            }
            found
        }
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    boxon_hle::runtime::set_command_line(&format!("G:\\{exe_name}"), title_args);
    show(
        &exe_name,
        image.bind_imports(&BvhHookResolver(&with_dlls), policy)?,
    );
    if execute {
        // SAFETY: the image stays mapped, and nothing of it has run yet.
        unsafe { boxon_loader::write_sites::apply_asked(&image_name, image.base(), image_size) };
    }
    if execute && boxon_hle::port_descriptors::on() {
        use boxon_loader::descriptor_sites::{
            Hooked, analyze_store_at, apply, cache_path_for, last_stub_range, load_cached_sites,
            save_cached_sites,
        };
        let profile_sites = profile
            .as_ref()
            .map(|p| descriptor_sites_for(&p.descriptor_sites))
            .unwrap_or_default();
        let cache_path = cache_path_for(&hash);
        let (sites, source) = if !profile_sites.is_empty() {
            (profile_sites, "profile")
        } else if let Some(ref path) = cache_path {
            let cached = load_cached_sites(path);
            if !cached.is_empty() {
                (cached, "cached")
            } else {
                (Vec::new(), "none")
            }
        } else {
            (Vec::new(), "none")
        };

        if sites.is_empty() {
            println!(
                "renderer port 2: no descriptor sites in profile or cache; discovering at runtime"
            );
            boxon_hle::port_descriptors::hooked(image.base(), image_size, 0);
        } else {
            // SAFETY: the image stays mapped and nothing of it has run yet.
            let done = unsafe {
                apply(
                    image.base(),
                    image_size,
                    boxon_hle::port_descriptors::marks_address(),
                    &sites,
                )
            };
            let patched = done.iter().filter(|d| **d == Hooked::Done).count();
            println!(
                "renderer port 2: {patched} of {} descriptor record stores patched ({source})",
                sites.len()
            );
            boxon_hle::port_descriptors::hooked(image.base(), image_size, patched);
            if let Some((s, l)) = last_stub_range() {
                boxon_hle::port_descriptors::set_stub_range(s, l);
            }
        }

        if source != "profile"
            && let Some(path) = cache_path
        {
            let base = image.base();
            let initial_sites = sites;
            boxon_hle::port_descriptors::set_discovery_handler(Box::new(move |rvas| {
                // SAFETY: the mapped image `[base..base + image_size)` outlives title threads.
                let image_bytes =
                    unsafe { std::slice::from_raw_parts(base as *const u8, image_size) };
                let mut merged = initial_sites.clone();
                let mut analyzed = 0usize;
                for &rva in rvas {
                    if let Some(site) = analyze_store_at(image_bytes, rva) {
                        analyzed += 1;
                        merged.push(site);
                    }
                }
                if analyzed > 0 {
                    if let Err(err) = save_cached_sites(&path, &merged) {
                        eprintln!(
                            "renderer port 2: failed to save discovered descriptor sites to {}: {err:#}",
                            path.display()
                        );
                    } else {
                        println!(
                            "renderer port 2: saved {analyzed} clean-room discovered descriptor site(s) ({} total, {} observed RVA(s)) to {}",
                            merged.len(),
                            rvas.len(),
                            path.display()
                        );
                    }
                } else if !rvas.is_empty() {
                    println!(
                        "renderer port 2: {} observed view writer RVA(s) did not match supported 256-bit VEX store forms",
                        rvas.len()
                    );
                }
            }));
        }
    }
    // Frame rate (`BOXON_FRAME_INTERVAL_MS`, off without it or overlay `fps_limit`):
    // our frame clock ticks at that interval (`boxon-gpu-vk`), and
    // profile-supplied frame-rate reads receive the matching rate (`BOXON_TITLE_FPS`
    // overrides it; `off` leaves the target alone).
    let fr_spec = profile
        .as_ref()
        .and_then(|p| p.frame_rate.as_ref())
        .map(frame_rate_for);
    let title_fps = execute
        .then(|| boxon_core::env::var_result("BOXON_TITLE_FPS").ok())
        .flatten();
    let title_fps_off = title_fps_disabled(title_fps.as_deref());
    if execute && let Some(ms) = boxon_loader::frame_rate::asked_interval_ms() {
        use boxon_loader::frame_rate::{Patched, apply, title_interval_us, title_rate};
        match title_rate(ms, title_fps.as_deref()) {
            Some(rate) => {
                if let Some((sites, frame_us_rva, _)) = &fr_spec
                    && !sites.is_empty()
                {
                    // SAFETY: the image stays mapped and nothing of it has run yet.
                    let done = unsafe {
                        apply(image.base(), image_size, rate, sites, *frame_us_rva, true)
                    };
                    let patched = done.iter().filter(|d| **d == Patched::Done).count();
                    println!(
                        "frame rate: our clock {ms} ms; target rate {rate} ({patched} of {} reads patched; {} us at 60 Hz)",
                        sites.len(),
                        title_interval_us(rate, false)
                    );
                } else {
                    println!(
                        "frame rate: our clock {ms} ms; target rate {rate} (no frame-rate profile loaded)"
                    );
                }
            }
            None => println!("frame rate: our clock {ms} ms; target rate left as configured"),
        }
    }
    // Output size and render scale (`BOXON_OUTPUT`, `BOXON_RENDER_SCALE`, `BOXON_UPSCALER`).
    if execute {
        let res_spec = profile
            .as_ref()
            .and_then(|p| p.resolution.as_ref())
            .map(resolution_for);
        let fr_arg = (!title_fps_off)
            .then_some(fr_spec.as_ref())
            .flatten()
            .map(|(sites, frame_us_rva, default_fps)| {
                (sites.as_slice(), *frame_us_rva, *default_fps)
            });
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe {
            boxon_loader::resolution::apply_asked(
                image.base(),
                image_size,
                res_spec.as_ref(),
                fr_arg,
            );
        }
    }
    if !execute {
        if let Some(ref pristine) = pristine_rva {
            let _ = crate::plugin_host::resolve_declarative_patches(&plan, pristine, image_size)?;
        }
        println!("not executing (pass --execute to start the target)");
        return Ok(());
    }
    boxon_loader::report_crashes();
    boxon_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    boxon_hle::runtime::use_console_timers();
    #[cfg(feature = "diagnostics")]
    diagnostics(&image, &cfg, profile.as_ref())?;
    crate::plugin_host::apply_post_loader(&plan, &image, pristine_rva.as_deref(), title_id)?;
    drop(pristine_rva);
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    boxon_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    boxon_hle::runtime::set_on_title_exit(|code| {
        use std::io::Write;
        println!("title exited with {code}");
        let _ = std::io::stdout().flush();
    });
    // SAFETY: imports are bound; from here on we run target code.
    let main = unsafe { Arc::new(image).spawn_main(dlls)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("target main thread panicked"))??;
    crate::plugin_host::shutdown_all();
    println!("title exited with {code}");
    Ok(())
}

/// Debugging aids: target code patches, scheduled stack dumps, watched values,
/// and memory saved on a crash. An error stops the launch.
#[cfg(all(windows, feature = "diagnostics"))]
fn diagnostics(
    image: &boxon_loader::LoadedImage,
    cfg: &boxon_core::Config,
    profile: Option<&boxon_game::TitleProfile>,
) -> Result<()> {
    // First, before any thread started below can read or write the image.
    crate::title_patch::apply(image, profile)?;
    boxon_loader::dump_stacks_on_schedule();
    boxon_hle::modules::audio::capture::start();
    watch(image.base(), image.info().size_of_image as usize);
    timers(
        image.base(),
        image.info().size_of_image as usize,
        profile.and_then(|p| p.frame_rate.as_ref()),
    );
    // Debugging aid: `BOXON_CRASH_SAVE=<rva>:<len>,...` (hex) writes those
    // target ranges to `crash-<rva>.bin` in the cache dir on a crash.
    let size = image.info().size_of_image as usize;
    let ranges = boxon_core::env::var_result("BOXON_CRASH_SAVE").unwrap_or_default();
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    boxon_loader::save_on_crash(
        ranges
            .split(',')
            .filter_map(|r| r.split_once(':'))
            .filter_map(|(rva, len)| Some((hex(rva)?, hex(len)?)))
            .filter(|&(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size))
            .map(|(rva, len)| {
                let file = cfg.cache_dir.join(format!("crash-{rva:x}.bin"));
                (image.base() + rva, len, file)
            })
            .collect(),
    );
    Ok(())
}

/// Debugging aid: `BOXON_WATCH=<rva>,...` (hex) logs the u32 at each
/// `target+rva` whenever it changes, polled every 5 ms.
#[cfg(all(windows, feature = "diagnostics"))]
fn watch(base: usize, size: usize) {
    let Ok(list) = boxon_core::env::var_result("BOXON_WATCH") else {
        return;
    };
    let rvas: Vec<usize> = list
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .filter(|&rva| rva.checked_add(4).is_some_and(|end| end <= size))
        .collect();
    std::thread::spawn(move || {
        let mut seen = vec![None; rvas.len()];
        loop {
            for (&rva, seen) in rvas.iter().zip(&mut seen) {
                // SAFETY: four bytes inside the mapped image, checked above.
                let value = unsafe { ((base + rva) as *const u32).read_volatile() };
                if *seen != Some(value) {
                    eprintln!("Boxon: target+{rva:#x} = {value:#x}");
                    *seen = Some(value);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// Debugging aid: `BOXON_TIMER_LOG=1` logs profile-configured timer cells once
/// a second: frame time, limiter flag, and each timer's fields.
#[cfg(all(windows, feature = "diagnostics"))]
fn timers(base: usize, size: usize, frame_rate: Option<&boxon_game::FrameRateSpec>) {
    if boxon_core::env::var_result("BOXON_TIMER_LOG").ok().as_deref() != Some("1") {
        return;
    }
    let Some(fr) = frame_rate else {
        return;
    };
    let (Some(frame_us_rva), Some(limiter_on_rva)) = (fr.frame_us_rva, fr.limiter_on_rva) else {
        return;
    };
    let timers_rvas = fr.timers.clone();
    if timers_rvas
        .iter()
        .chain([&frame_us_rva, &limiter_on_rva])
        .any(|&rva| rva.checked_add(0x14).is_none_or(|end| end > size))
    {
        return;
    }
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let u32_at = |rva: usize| {
            // SAFETY: inside the mapped image (checked above), target data.
            unsafe { ((base + rva) as *const u32).read_volatile() }
        };
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let timers: Vec<String> = timers_rvas
                .iter()
                .map(|&t| {
                    let step = f32::from_bits(u32_at(t + 0xc));
                    format!(
                        "{} {} {step:.4} {}",
                        u32_at(t),
                        u32_at(t + 4),
                        u32_at(t + 0x10)
                    )
                })
                .collect();
            eprintln!(
                "Boxon: target timers at {} ms: frame_us {} limiter {} frames {}; timers (time ms, frames, step s, step ms): {}",
                start.elapsed().as_millis(),
                u32_at(frame_us_rva),
                u32_at(limiter_on_rva) & 0xff,
                boxon_hle::frames_begun(),
                timers.join(" | ")
            );
        }
    });
}

#[cfg(any(windows, test))]
fn title_fps_disabled(val: Option<&str>) -> bool {
    val.is_some_and(|v| v.trim().eq_ignore_ascii_case("off"))
}

/// Stub for non-Windows hosts: validates `--plugin-plan` provenance if provided, then reports that
/// target PE32+ execution requires Windows / Wine.
#[cfg(not(windows))]
pub fn run(
    _: &Path,
    _: Unimplemented,
    _: bool,
    _: bool,
    _: Console,
    plugin_plan: Option<&Path>,
    _: &[String],
) -> Result<()> {
    let _plan = crate::plugin_host::load_plan(plugin_plan)?;
    anyhow::bail!("running target binaries requires Windows")
}

#[cfg(test)]
mod title_fps_tests {
    use super::title_fps_disabled;

    #[test]
    fn recognizes_off_case_insensitively() {
        assert!(title_fps_disabled(Some("off")));
        assert!(title_fps_disabled(Some(" OFF ")));
        assert!(!title_fps_disabled(Some("60")));
        assert!(!title_fps_disabled(Some("")));
        assert!(!title_fps_disabled(None));
    }
}
