//! Title launch: PE preparation, HLE binding, patches, and Vulkan GPU runtime setup.

use std::path::Path;

use anyhow::Result;

use crate::{Console, Unimplemented};

#[cfg(windows)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
    title_args: &[String],
) -> Result<()> {
    use std::sync::Arc;
    use anyhow::Context;
    use boxon_hle::{HleResolver, HostPolicy};
    use boxon_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    boxon_loader::patch_wait_on_address_race();
    // A target binary that relaunched itself: the old process must be gone first.
    boxon_hle::modules::lifecycle::wait_for_previous();
    boxon_loader::before_threads_end(boxon_hle::modules::before_process_end);
    let cfg = boxon_core::Config::load()?;
    // Resolved now: umem starts at the title's first GPU allocation, possibly in another directory.
    boxon_hle::set_gpu_selector(cfg.gpu.as_ref().map(|g| g.selector.clone()));
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = boxon_loader::prepare(&original)?;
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
        let applied = unsafe { boxon_loader::hooks::apply_patches(image.base(), image_size, &patches) };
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
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    boxon_hle::modules::files::mount_at('T', &temp);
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
    show(&exe_name, image.bind_imports(&BvhHookResolver(&with_dlls), policy)?);
    #[cfg(windows)]
    if execute {
        // SAFETY: the image stays mapped, and nothing of it has run yet.
        unsafe { boxon_loader::write_sites::apply_asked(&image_name, image.base(), image_size) };
    }
    #[cfg(windows)]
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
                let image_bytes = unsafe { std::slice::from_raw_parts(base as *const u8, image_size) };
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
                        "renderer port 2: {} observed view writer RVA(s) did not match supported vector store forms",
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
    if execute {
        // INVARIANT (#218): Seed `live_config::FRAME_INTERVAL_NS` from `BOXON_FPS_LIMIT` /
        // `BOXON_FRAME_INTERVAL_MS` / `overlay.conf` before executing target code so frame-1
        // `SetFrameIntervalX(33333)` honors uncapped (`0 ns`) or custom FPS caps immediately.
        boxon_core::live_config::init_frame_interval_from_env_or_conf();
    }
    #[cfg(windows)]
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
    #[cfg(windows)]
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
        let console_native_output = match console {
            Console::SeriesX => (3840, 2160),
            Console::SeriesS => (1920, 1080),
        };
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe {
            boxon_loader::resolution::apply_asked(
                image.base(),
                image_size,
                res_spec.as_ref(),
                fr_arg,
                console_native_output,
            );
        }
    }
    if !execute {
        println!("not executing (pass --execute to start the target)");
        return Ok(());
    }
    boxon_loader::report_crashes();
    boxon_loader::on_crash(boxon_hle::modules::quiet_controllers);
    boxon_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    boxon_hle::runtime::use_console_timers();
    #[cfg(feature = "diagnostics")]
    diagnostics(&image, &cfg, profile.as_ref())?;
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
    println!("title exited with {code}");
    Ok(())
}

#[cfg(windows)]
fn descriptor_sites_for(
    specs: &[boxon_game::DescriptorSiteSpec],
) -> Vec<boxon_loader::descriptor_sites::Site> {
    specs
        .iter()
        .map(|s| boxon_loader::descriptor_sites::Site {
            window: s.window_rva,
            store: s.store_offset,
            len: s.store_len,
            kind: match s.kind {
                boxon_game::DescriptorStoreKind::SingleSib => {
                    boxon_loader::descriptor_sites::StoreKind::SingleSib
                }
                boxon_game::DescriptorStoreKind::FourUnrolled => {
                    boxon_loader::descriptor_sites::StoreKind::FourUnrolled {
                        base_reg: s.base_reg,
                    }
                }
            },
            bytes: s.expect.clone(),
        })
        .collect()
}

#[cfg(windows)]
fn frame_rate_for(
    spec: &boxon_game::FrameRateSpec,
) -> (Vec<boxon_loader::frame_rate::Site>, Option<usize>, u32) {
    let sites = spec
        .sites
        .iter()
        .map(|s| boxon_loader::frame_rate::Site {
            at: s.rva,
            kind: match s.kind {
                boxon_game::FrameRateSiteKind::Load => boxon_loader::frame_rate::Kind::Load,
                boxon_game::FrameRateSiteKind::SimRate => boxon_loader::frame_rate::Kind::SimRate,
            },
            bytes: s.expect.clone(),
            sim_resume_offset: s.sim_resume_offset,
        })
        .collect();
    (sites, spec.frame_us_rva, spec.default_fps)
}

#[cfg(windows)]
fn resolution_for(spec: &boxon_game::ResolutionSpec) -> boxon_loader::resolution::ResolutionSpec {
    use boxon_loader::resolution::{
        FfxScaleSpec, OutputSpec, OwnScaleSpec, PoolCheckSpec, ResolutionSpec, Site,
    };
    ResolutionSpec {
        modes: spec.modes.clone(),
        valid_upscaler_kinds: spec.valid_upscaler_kinds.clone(),
        output: spec.output_site.as_ref().and_then(|o| {
            Some(OutputSpec {
                site: Site {
                    at: o.rva,
                    what: o.what.clone(),
                    bytes: o.expect.clone(),
                },
                set_screen_size_rva: spec.set_screen_size_rva?,
                screen_height_rva: spec.screen_height_rva?,
                height_changed_rva: spec.height_changed_rva?,
                settings_width_offset: o.settings_width_offset,
                settings_height_offset: o.settings_height_offset,
            })
        }),
        pool_check: spec.pool_check_site.as_ref().map(|p| PoolCheckSpec {
            site: Site {
                at: p.rva,
                what: p.what.clone(),
                bytes: p.expect.clone(),
            },
            jump_byte_offset: p.jump_byte_offset,
            jump_opcode: p.jump_opcode,
            patch_len: p.patch_len,
        }),
        own_scale: spec.own_scale_site.as_ref().map(|s| OwnScaleSpec {
            site: Site {
                at: s.rva,
                what: s.what.clone(),
                bytes: s.expect.clone(),
            },
            prefix_len: s.prefix_len,
            scale_field_offset: spec.upscaler_scale_field_offset,
            max_field_offset: spec.upscaler_max_field_offset,
        }),
        ffx_scale: spec.ffx_scale_site.as_ref().map(|f| FfxScaleSpec {
            site: Site {
                at: f.rva,
                what: f.what.clone(),
                bytes: f.expect.clone(),
            },
            load_offsets: f.load_offsets,
            slot_offset: f.slot_offset,
            live_window: f.live_window,
            min_scale: spec.ffx_min_scale,
        }),
        picker: spec.picker_site.as_ref().map(|p| Site {
            at: p.rva,
            what: p.what.clone(),
            bytes: p.expect.clone(),
        }),
        ffx_min_scale: spec.ffx_min_scale,
        upscaler_scale_field_offset: spec.upscaler_scale_field_offset,
    }
}

#[cfg(windows)]
fn prepared_image_name(exe: &Path) -> String {
    exe.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

#[cfg(windows)]
fn check_startup_archive(path: &Path, expected_magic: Option<[u8; 4]>) -> Result<()> {
    use std::io::Read;
    use anyhow::Context;

    let mut magic = [0; 4];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .with_context(|| {
            format!(
                "Cannot read startup archive {}. Check that the file from your package is present and readable.",
                path.display()
            )
        })?;
    if let Some(expected) = expected_magic {
        anyhow::ensure!(
            magic == expected,
            "Invalid archive header in {}. Restore the startup archive from your package.",
            path.display()
        );
    }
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

/// DLLs the host or our runtime provide are never taken from the title.
#[cfg(windows)]
fn title_dll(host: &boxon_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !boxon_hle::registry().iter().any(|m| m.serves(dll))
}

/// Target DLLs loaded dynamically (`LoadLibrary`) that nothing imports directly,
/// e.g. a target's upscaler plugin behind its FidelityFX loader.
#[cfg(windows)]
struct LateDlls {
    host: boxon_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: boxon_loader::UnimplementedPolicy,
    /// Every target DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, boxon_loader::LoadedImage)>>,
    lock: LoaderLock,
}

#[cfg(windows)]
impl LateDlls {
    /// Every `LoadLibrary` of the target comes here first. Returns a target
    /// image called `file`, mapping it and the target DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no target image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, boxon_loader::BindReport),
    ) -> Result<Option<usize>> {
        use boxon_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = boxon_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = boxon_hle::HleResolver::new(self.host.clone());
                let old = boxon_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = boxon_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the target)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no target code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(windows)]
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(windows)]
impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        struct Guard<'a>(&'a LoaderLock);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let mut owner = self.0.owner.lock().unwrap_or_else(|e| e.into_inner());
                owner.1 -= 1;
                if owner.1 == 0 {
                    owner.0 = None;
                    self.0.free.notify_one();
                }
            }
        }
        let me = std::thread::current().id();
        {
            let mut owner = self.owner.lock().unwrap_or_else(|e| e.into_inner());
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let _guard = Guard(self);
        f()
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::sync::{Arc, Mutex};

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }

    #[test]
    fn loader_lock_releases_on_panic_and_reentrant_unwind() {
        let lock = Arc::new(super::LoaderLock::default());
        let first = lock.clone();
        assert!(
            std::thread::spawn(move || {
                first.hold(|| first.hold(|| panic!("unwind under loader lock")));
            })
            .join()
            .is_err()
        );
        let (tx, rx) = std::sync::mpsc::channel();
        let second = lock.clone();
        std::thread::spawn(move || {
            let value = second.hold(|| 42);
            let _ = tx.send(value);
        });
        assert_eq!(
            rx.recv_timeout(std::time::Duration::from_secs(2)),
            Ok(42),
            "loader lock stayed held after a panicking closure unwound"
        );
    }
}

#[cfg(any(windows, test))]
fn title_fps_disabled(val: Option<&str>) -> bool {
    val.is_some_and(|v| v.trim().eq_ignore_ascii_case("off"))
}

#[cfg(not(windows))]
pub fn run(_: &Path, _: Unimplemented, _: bool, _: bool, _: Console, _: &[String]) -> Result<()> {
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
