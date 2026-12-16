//! GPU discovery (`boxon config --gpu-json` + sysfs fallback), Rev 3 setup health checks,
//! and multi-stage headless Vulkan GPU benchmark + auto-tuning (#339, #483).
//!
//! The same `--gpu-json` report carries the host display's HDR10 answer (#217: vkback's
//! throwaway-surface probe, top-level `"hdr10"`), which gates the launcher's HDR10 choice.
//!
//! Each adapter also carries its Vulkan device-local heap (`local_heap_bytes` → `vram_mb`), the
//! only VRAM source auto-tune uses; unknown VRAM is read as a small (<= 8 GB) card (`O75`).
//!
//! [`probe_gpu_throughput`] and [`probe_gpu_throughput_with_progress`] delegate to
//! [`crate::gpu_bench::run_vulkan_benchmark`], which dynamically loads `libvulkan.so.1` /
//! `vulkan-1.dll` via `ash::Entry::load()`, runs a multi-stage GPU-timestamped Vulkan benchmark
//! (sustained compute after >= 500 ms clock warmup, LLC-exceeding VRAM bandwidth, offscreen
//! anisotropic raster fillrate, optional RT/BVH ray-query traversal, and host->GPU upload), and
//! feeds [`recommend_settings_measured`] alongside VRAM tier and [`TuneGoal`].
//!
//! On Linux the report comes from the Windows build under the runner (`runner::query_gpu_report`),
//! the host `boxon` being unable to enumerate; the sysfs list is only the last, unverified fallback.

use std::path::Path;
use std::process::Command;
use std::time::Instant;

use serde::{Deserialize, Serialize};

#[cfg(any(target_os = "linux", test))]
use crate::runner::check_x11_display;
use crate::runner::{RuntimePaths, RuntimeProbe, missing_runtime_tools, query_gpu_report};

/// Minimum recommended Linux `vm.max_map_count` for guard-page and sparse-memory workloads (#372).
#[cfg(any(target_os = "linux", test))]
pub const MIN_VM_MAX_MAP_COUNT: u64 = 524_288;

/// One-click copyable fix command shown when Linux `vm.max_map_count` is below [`MIN_VM_MAX_MAP_COUNT`].
pub const VM_MAX_MAP_COUNT_FIX_CMD: &str = "sudo sysctl -w vm.max_map_count=1048576";

/// Parses `/proc/sys/vm/max_map_count` text into a `u64`.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_vm_max_map_count(raw: &str) -> Option<u64> {
    raw.trim().parse::<u64>().ok()
}

/// Evaluates a parsed Linux `vm.max_map_count` reading into a [`SetupHealthCheck`] (#372).
#[cfg(any(target_os = "linux", test))]
pub(crate) fn vm_max_map_count_check_from_value(value: Option<u64>) -> Option<SetupHealthCheck> {
    let v = value?;
    if v >= MIN_VM_MAX_MAP_COUNT {
        Some(SetupHealthCheck {
            id: "vm_max_map_count".to_owned(),
            label: "Linux virtual memory map limit".to_owned(),
            ok: true,
            why: format!("vm.max_map_count is {v} (meets >= {MIN_VM_MAX_MAP_COUNT})."),
            steps: Vec::new(),
        })
    } else {
        Some(SetupHealthCheck {
            id: "vm_max_map_count".to_owned(),
            label: "Linux virtual memory map limit".to_owned(),
            ok: false,
            why: format!(
                "vm.max_map_count is {v} (recommended at least {MIN_VM_MAX_MAP_COUNT}). Titles can crash mid-load when virtual memory mappings run out. Run: {VM_MAX_MAP_COUNT_FIX_CMD}"
            ),
            steps: vec![
                format!("Run `{VM_MAX_MAP_COUNT_FIX_CMD}` in a terminal to raise the limit immediately."),
                "To make it permanent across reboots, add `vm.max_map_count = 1048576` to `/etc/sysctl.d/99-boxon.conf` and run `sudo sysctl --system`."
                    .to_owned(),
            ],
        })
    }
}

/// Evaluates whether an X11/XWayland `DISPLAY` is exported on Linux before launching Wine/Proton (#372).
#[cfg(any(target_os = "linux", test))]
pub(crate) fn x11_display_check_from_env(
    display: Option<&str>,
    has_wine_runner: bool,
) -> Option<SetupHealthCheck> {
    if !has_wine_runner {
        return None;
    }
    match check_x11_display(display) {
        Ok(()) => Some(SetupHealthCheck {
            id: "x11_display".to_owned(),
            label: "X11 / XWayland display".to_owned(),
            ok: true,
            why: format!(
                "X11 display `{}` is available for Wine/Proton presentation.",
                display.unwrap_or_default().trim()
            ),
            steps: Vec::new(),
        }),
        Err(why) => Some(SetupHealthCheck {
            id: "x11_display".to_owned(),
            label: "X11 / XWayland display".to_owned(),
            ok: false,
            why,
            steps: vec![
                "On Wayland, enable XWayland in your compositor and launch Boxon from a session that exports `DISPLAY`."
                    .to_owned(),
                "Alternatively, log in to an X11 desktop session or launch inside Gamescope."
                    .to_owned(),
            ],
        }),
    }
}

#[cfg(target_os = "linux")]
fn read_linux_vm_max_map_count() -> Option<u64> {
    std::fs::read_to_string("/proc/sys/vm/max_map_count")
        .ok()
        .and_then(|raw| parse_vm_max_map_count(&raw))
}

/// One graphics adapter reported to the launcher UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DetectedGpu {
    pub name: String,
    pub kind: String,
    pub selector: String,
    pub usable: bool,
    pub detail: String,
    /// `VK_KHR_fragment_shading_rate` is available on this adapter (`boxon config --gpu-json`, #214); `None` when
    /// the enumerator could not say (the launcher then leaves the VRS control enabled).
    pub vrs: Option<bool>,
    /// Size in MiB of the adapter's largest `DEVICE_LOCAL` Vulkan heap (`local_heap_bytes` of
    /// `boxon config --gpu-json`, the engine's own VRAM rule); `None` when the enumerator did not
    /// say (older runtime, sysfs fallback). Auto-tune reads unknown as a small (<= 8 GB) card.
    pub vram_mb: Option<u64>,
    /// Raw `local_heap_bytes` reported by `boxon config --gpu-json` (#362, #369).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_heap_bytes: Option<u64>,
    /// Raw `effective_budget_bytes` (carve-out + unified GTT pool on UMA APUs) reported by
    /// `boxon config --gpu-json` (#362, #369).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_budget_bytes: Option<u64>,
}

/// One setup health check powering the sidebar status pill and Problems view.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SetupHealthCheck {
    pub id: String,
    pub label: String,
    pub ok: bool,
    pub why: String,
    pub steps: Vec<String>,
}

/// Aggregated hardware and runtime health snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HardwareReport {
    pub gpus: Vec<DetectedGpu>,
    pub selected_gpu: Option<String>,
    pub checks: Vec<SetupHealthCheck>,
    /// The display offers an HDR10 (`HDR10_ST2084_EXT`, 10-bit) surface (#217, top-level
    /// `"hdr10"` of `boxon config --gpu-json`); `None` when the probe could not say (older
    /// runtime, no X display, sysfs fallback). Only `Some(false)` disables the HDR10 choice.
    pub hdr10: Option<bool>,
}

impl HardwareReport {
    #[allow(dead_code)]
    pub fn all_ok(&self) -> bool {
        self.checks.iter().all(|c| c.ok)
    }

    pub fn active_gpu_name(&self) -> String {
        if let Some(ref sel) = self.selected_gpu
            && let Some(g) = self
                .gpus
                .iter()
                .find(|g| g.selector == *sel || g.name == *sel)
        {
            return g.name.clone();
        }
        if let Some(g) = self.gpus.iter().find(|g| g.usable) {
            return g.name.clone();
        }
        if let Some(g) = self.gpus.first() {
            return g.name.clone();
        }
        "No graphics card detected".to_owned()
    }
}

/// Finds the adapter matching `selected` (case-insensitive selector/name or legacy numeric index).
pub(crate) fn find_selected_gpu<'a>(
    gpus: &'a [DetectedGpu],
    selected: Option<&str>,
) -> Option<&'a DetectedGpu> {
    let pref = selected.map(str::trim).filter(|s| !s.is_empty())?;
    if let Some(g) = gpus
        .iter()
        .find(|g| g.selector.eq_ignore_ascii_case(pref) || g.name.eq_ignore_ascii_case(pref))
    {
        return Some(g);
    }
    if let Ok(idx) = pref.parse::<usize>() {
        return gpus.get(idx);
    }
    None
}

/// Returns `true` for unverified Linux DRM sysfs fallback adapters (`kind == "Detected"`,
/// `usable == false`) discovered before the runtime Vulkan enumerator (`--gpu-json`) can run
/// (e.g., before first-time Proton prefix bootstrap) (`#538`).
pub(crate) fn is_unverified_sysfs_gpu(g: &DetectedGpu) -> bool {
    !g.usable && g.kind.eq_ignore_ascii_case("Detected")
}

/// Display label for an adapter in the GPU selector dropdown (`#532`, `#538`).
pub(crate) fn gpu_choice_label(g: &DetectedGpu) -> String {
    if g.usable {
        g.name.clone()
    } else if is_unverified_sysfs_gpu(g) {
        format!("{} (unverified)", g.name)
    } else {
        format!("{} (unsupported)", g.name)
    }
}

/// Validates that an explicitly selected GPU adapter can run Boxon before spawning `vk-store` (`#532`).
///
/// INVARIANT (#532, #538): Selecting an adapter reported as `usable == false` by
/// `boxon config --gpu-json` must fail `graphics_check` and fail fast before `vk-store` launch,
/// naming the missing extensions and any available usable GPU. Unverified Linux DRM sysfs
/// fallback entries (`kind == "Detected"`) are allowed through so first-time Proton prefix
/// bootstrap is never deadlocked before `--gpu-json` can run.
pub(crate) fn validate_selected_gpu(
    gpus: &[DetectedGpu],
    selected: Option<&str>,
) -> Result<(), String> {
    let Some(g) = find_selected_gpu(gpus, selected) else {
        return Ok(());
    };
    if g.usable || is_unverified_sysfs_gpu(g) {
        return Ok(());
    }
    let detail = if g.detail.starts_with(LACKS_MARK) {
        format!("Selected graphics adapter {} {}.", g.name, g.detail)
    } else {
        format!(
            "Selected graphics adapter {} cannot run Boxon (missing required Vulkan 1.3 capabilities).",
            g.name
        )
    };
    let hint = if let Some(usable) = gpus.iter().find(|u| u.usable) {
        format!(
            " Switch Settings > System > Graphics card to Automatic or {} and retry.",
            usable.name
        )
    } else {
        " Install or update your Vulkan 1.3 driver and retry.".to_owned()
    };
    Err(format!("{detail}{hint}"))
}

/// The "Graphics adapter" setup check: fails if the explicitly selected adapter is unusable (`#532`),
/// otherwise reports the selected/first usable adapter (with its non-fatal warnings), else why no
/// adapter can run Boxon.
fn graphics_check(gpus: &[DetectedGpu], selected_gpu: Option<&str>) -> SetupHealthCheck {
    // INVARIANT (#532, #538): An explicitly selected verified-unusable adapter must fail the health
    // check even when another usable GPU exists on a dual-GPU system. Unverified sysfs placeholders
    // fall through to the standard "could not confirm Vulkan 1.3" diagnostic below.
    if let Some(g) = find_selected_gpu(gpus, selected_gpu)
        && !g.usable
        && !is_unverified_sysfs_gpu(g)
    {
        let usable = gpus.iter().find(|u| u.usable);
        let why = match validate_selected_gpu(gpus, selected_gpu) {
            Err(msg) => msg,
            Ok(()) => unreachable!(),
        };
        let steps = if let Some(u) = usable {
            vec![
                format!(
                    "Open Settings > System > Graphics card and select Automatic or {}.",
                    u.name
                ),
                "Then click Detect graphics again or launch your title.".to_owned(),
            ]
        } else {
            vec![
                "Install or update Mesa RADV / AMD, Intel, or NVIDIA Vulkan 1.3 drivers."
                    .to_owned(),
                "Reconnect your external GPU if one was detached, then click Detect graphics again."
                    .to_owned(),
            ]
        };
        return SetupHealthCheck {
            id: "graphics".to_owned(),
            label: "Graphics adapter".to_owned(),
            ok: false,
            why,
            steps,
        };
    }
    if let Some(g) = find_selected_gpu(gpus, selected_gpu)
        .filter(|g| g.usable)
        .or_else(|| gpus.iter().find(|g| g.usable))
    {
        // A non-fatal warning (resizable BAR off) stays in the line: the adapter works, slower.
        let warn = g.detail.split_once(WARNING_MARK).map_or(String::new(), |(_, w)| format!(" Warning: {w}"));
        SetupHealthCheck {
            id: "graphics".to_owned(),
            label: "Graphics adapter".to_owned(),
            ok: true,
            why: format!("{} is available.{warn}", g.name),
            steps: Vec::new(),
        }
    } else {
        // The enumerator's own reasons (`missing`: e.g. 64-lane subgroups on a 32-lane NVIDIA/Intel GPU) when it gave any.
        let reasons: Vec<String> = gpus.iter().filter(|g| g.detail.starts_with(LACKS_MARK)).map(|g| format!("{} {}", g.name, g.detail)).collect();
        SetupHealthCheck {
            id: "graphics".to_owned(),
            label: "Graphics adapter".to_owned(),
            ok: false,
            why: if !reasons.is_empty() {
                format!("No graphics card can run Boxon: {}", reasons.join("; "))
            } else if let Some(first) = gpus.first() {
                // Adapters exist (kernel DRM sysfs fallback) but none is confirmed Vulkan 1.3 capable.
                format!("{} was found, but Boxon could not confirm that it supports Vulkan 1.3.", first.name)
            } else {
                "No Vulkan 1.3 capable graphics card was reported.".to_owned()
            },
            steps: if reasons.is_empty() && !gpus.is_empty() {
                vec![
                    "Install or update the Vulkan driver (Mesa RADV / ANV, or the NVIDIA proprietary driver) and check `vulkaninfo --summary`."
                        .to_owned(),
                    "Make sure the Boxon runtime is installed (see Boxon runtime & tools), then click Detect graphics again."
                        .to_owned(),
                ]
            } else {
                vec![
                    "Install or update Mesa RADV / AMD, Intel, or NVIDIA Vulkan 1.3 drivers."
                        .to_owned(),
                    "Reconnect your external GPU if one was detached, then click Detect graphics again."
                        .to_owned(),
                ]
            },
        }
    }
}

/// Resolves the active GPU selector from `gpus`, honoring a non-empty user `preferred_gpu`
/// selector or adapter name before falling back to the first usable adapter.
///
/// INVARIANT (#320): `detect_hardware` and `auto_tune_system` honor `cfg.gpu_selector` so
/// multi-GPU hosts inspect and tune against the user-selected adapter rather than always GPU #1.
pub fn resolve_selected_gpu(gpus: &[DetectedGpu], preferred_gpu: Option<&str>) -> Option<String> {
    let pref = preferred_gpu.map(str::trim).filter(|s| !s.is_empty());
    if let Some(pref) = pref {
        if let Some(g) = gpus
            .iter()
            .find(|g| g.selector.eq_ignore_ascii_case(pref) || g.name.eq_ignore_ascii_case(pref))
        {
            return Some(g.selector.clone());
        }
        // INVARIANT (#385): Accept legacy numeric indices ("0", "1", ...) saved by the removed
        // `dev.raw-gpu` control so existing configs resolve cleanly through `system.graphics-card`.
        if let Ok(idx) = pref.parse::<usize>()
            && let Some(g) = gpus.get(idx)
        {
            return Some(g.selector.clone());
        }
    }
    gpus.iter().find(|g| g.usable).map(|g| g.selector.clone())
}

/// Detects available graphics adapters and evaluates setup readiness without panicking.
pub fn detect_hardware(
    runtime_override: Option<&Path>,
    wine_override: Option<&Path>,
    library_root: &Path,
    data_dir: &Path,
    preferred_gpu: Option<&str>,
) -> HardwareReport {
    let runtime_res = RuntimeProbe::find_runtime(runtime_override, wine_override);
    let (gpus, hdr10) = query_gpus(runtime_res.as_ref().ok());
    let selected_gpu = resolve_selected_gpu(&gpus, preferred_gpu);

    let mut checks = Vec::new();
    checks.push(graphics_check(&gpus, selected_gpu.as_deref()));

    let lib_ok = library_root.as_os_str().is_empty() || library_root.is_dir();
    checks.push(SetupHealthCheck {
        id: "library".to_owned(),
        label: "Library folder readable".to_owned(),
        ok: lib_ok,
        why: if library_root.as_os_str().is_empty() {
            "No library folder chosen yet (configure one in Setup or Settings).".to_owned()
        } else if lib_ok {
            format!("Library folder {} is accessible.", library_root.display())
        } else {
            format!(
                "Library folder {} could not be read.",
                library_root.display()
            )
        },
        steps: if lib_ok {
            Vec::new()
        } else {
            vec![
                "Check that the drive containing your unpacked title folder is mounted."
                    .to_owned(),
                "Select an existing directory in Settings > Library folder.".to_owned(),
            ]
        },
    });

    let saves_ok = check_dir_writable(data_dir);
    checks.push(SetupHealthCheck {
        id: "saves".to_owned(),
        label: "Saves folder writable".to_owned(),
        ok: saves_ok,
        why: if saves_ok {
            "Save storage directory is writable.".to_owned()
        } else {
            format!("Cannot write to save directory {}.", data_dir.display())
        },
        steps: if saves_ok {
            Vec::new()
        } else {
            vec![
                "Verify free disk space and directory permissions on your saves path.".to_owned(),
                "Choose another writable saves folder in Settings > Paths.".to_owned(),
            ]
        },
    });

    checks.push(match &runtime_res {
        Ok(rt) => {
            let missing = missing_runtime_tools(rt);
            let mut parts = vec![format!("Found runtime at {}.", rt.boxon_bin.display())];
            if let Some(ref runner) = rt.runner_bin {
                parts.push(format!("Runner: {}.", runner.display()));
            }
            if let Some(ref umem) = rt.umem_so {
                parts.push(format!("Vulkan bridge: {}.", umem.display()));
            }
            if let Some(ref vk_store) = rt.vk_store_bin {
                parts.push(format!("Pipeline baker: {}.", vk_store.display()));
            }
            if missing.is_empty() {
                SetupHealthCheck {
                    id: "runtime".to_owned(),
                    label: "Boxon runtime & runner".to_owned(),
                    ok: true,
                    why: parts.join(" "),
                    steps: Vec::new(),
                }
            } else {
                parts.push(format!("Missing: {}.", missing.join(", ")));
                SetupHealthCheck {
                    id: "runtime".to_owned(),
                    label: "Boxon runtime & runner".to_owned(),
                    ok: false,
                    why: parts.join(" "),
                    steps: vec![
                        format!(
                            "Reinstall Boxon so {} sit next to `boxon-release.exe` (for example in `/usr/lib/boxon`).",
                            missing.join(", ")
                        ),
                        "A launch without them would shade nothing or end on a black screen, so the launcher flags it here instead.".to_owned(),
                    ],
                }
            }
        }
        Err(e) => SetupHealthCheck {
            id: "runtime".to_owned(),
            label: "Boxon runtime & runner".to_owned(),
            ok: false,
            why: e.to_string(),
            steps: vec![
                "Install the Boxon package, or unpack the release folder so `boxon-release.exe`, `libvkback_unix.so`, `vk-store`, `translate-dir`, `dxil-probe` and `rect-gs` sit together; or choose `boxon-release.exe` in Settings -> Developer options."
                    .to_owned(),
                "To run it on Linux, install Steam and a Proton build from Steam (Library -> Tools -> Proton), or install Wine, and pick its runner in Settings -> Developer options if it is not detected."
                    .to_owned(),
            ],
        },
    });

    #[cfg(target_os = "linux")]
    {
        // INVARIANT (#372): Surface Linux host preflight checks (X11/XWayland DISPLAY and
        // vm.max_map_count) upfront in `HardwareReport::checks` so the launcher can show a
        // plain-English banner before the user attempts a launch.
        let has_wine_runner = runtime_res
            .as_ref()
            .ok()
            .is_some_and(|rt| rt.runner_bin.is_some());
        if let Some(check) =
            x11_display_check_from_env(std::env::var("DISPLAY").ok().as_deref(), has_wine_runner)
        {
            checks.push(check);
        }
        if let Some(check) = vm_max_map_count_check_from_value(read_linux_vm_max_map_count()) {
            checks.push(check);
        }
    }

    #[cfg(windows)]
    {
        // INVARIANT (#527): Surface missing Microsoft Visual C++ 2015-2022 Redistributable (x64)
        // DLLs upfront in `HardwareReport::checks` so clean Windows hosts get actionable install
        // guidance before launching a title into `0xC0000409`.
        let missing = probe_missing_vc_redist_dlls();
        checks.push(vc_redist_check_from_missing(&missing));
    }

    HardwareReport {
        gpus,
        selected_gpu,
        checks,
        hdr10,
    }
}

/// Copyable command to install Microsoft Visual C++ 2015–2022 Redistributable (x64) on Windows (`#527`, `#538`).
pub(crate) const VC_REDIST_FIX_CMD: &str = "winget install Microsoft.VCRedist.2015+.x64";

/// Required x64 Microsoft Visual C++ 2015–2022 Redistributable runtime DLLs for Windows titles (`#527`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const REQUIRED_VC_REDIST_DLLS: &[&str] = &[
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "msvcp140.dll",
];

/// Formats an actionable launch error when required VC++ 2015–2022 Redistributable DLLs are absent (`#527`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn format_missing_vc_redist_error(missing: &[&str]) -> String {
    format!(
        "Missing Microsoft Visual C++ 2015-2022 Redistributable (x64) DLLs ({}). \
         Install it via `winget install Microsoft.VCRedist.2015+.x64` or \
         https://aka.ms/vs/17/release/vc_redist.x64.exe and try again.",
        missing.join(", ")
    )
}

/// Builds the Windows Visual C++ 2015–2022 Redistributable [`SetupHealthCheck`] from `missing` (`#527`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn vc_redist_check_from_missing(missing: &[&str]) -> SetupHealthCheck {
    if missing.is_empty() {
        SetupHealthCheck {
            id: "vc_redist".to_owned(),
            label: "Visual C++ 2015-2022 Redistributable (x64)".to_owned(),
            ok: true,
            why: "Microsoft Visual C++ 2015-2022 Redistributable (x64) is installed.".to_owned(),
            steps: Vec::new(),
        }
    } else {
        SetupHealthCheck {
            id: "vc_redist".to_owned(),
            label: "Visual C++ 2015-2022 Redistributable (x64)".to_owned(),
            ok: false,
            why: format!(
                "Missing required Windows runtime DLL(s): {}. Titles linked against MSVC will fail to start without the x64 Visual C++ 2015-2022 Redistributable.",
                missing.join(", ")
            ),
            steps: vec![
                "Install it in PowerShell or Terminal: `winget install Microsoft.VCRedist.2015+.x64`."
                    .to_owned(),
                "Or download and run Microsoft's official installer: https://aka.ms/vs/17/release/vc_redist.x64.exe"
                    .to_owned(),
                "Restart Boxon (or click Detect graphics) after installation completes.".to_owned(),
            ],
        }
    }
}

/// Probes `System32` (and narrowly `LOAD_LIBRARY_SEARCH_APPLICATION_DIR`) for each required
/// Microsoft Visual C++ 2015–2022 Redistributable DLL on Windows (`#527`).
#[cfg(windows)]
pub(crate) fn probe_missing_vc_redist_dlls() -> Vec<&'static str> {
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::{
        LOAD_LIBRARY_SEARCH_APPLICATION_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };

    let mut missing = Vec::new();
    for &dll in REQUIRED_VC_REDIST_DLLS {
        let wide: Vec<u16> = dll.encode_utf16().chain(Some(0)).collect();
        // SAFETY: `wide` is NUL-terminated; probing System32 first then app dir only (no CWD/PATH).
        let mut handle = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if handle.is_null() {
            // SAFETY: NUL-terminated VC++ redistributable DLL name restricted to app dir.
            handle = unsafe {
                LoadLibraryExW(
                    wide.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_APPLICATION_DIR,
                )
            };
        }
        if handle.is_null() {
            missing.push(dll);
        } else {
            // SAFETY: `handle` was just returned by `LoadLibraryExW`.
            unsafe {
                FreeLibrary(handle);
            }
        }
    }
    missing
}

/// Pre-launch Windows gate ensuring VC++ 2015–2022 Redistributable DLLs are present (`#527`).
#[cfg(windows)]
pub(crate) fn check_windows_vc_redist() -> Result<(), String> {
    let missing = probe_missing_vc_redist_dlls();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format_missing_vc_redist_error(&missing))
    }
}

fn check_dir_writable(dir: &Path) -> bool {
    if dir.as_os_str().is_empty() {
        return true;
    }
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(format!(".boxon-write-probe-{}", std::process::id()));
    let ok = std::fs::write(&probe, b"ok").is_ok();
    let _ = std::fs::remove_file(&probe);
    ok
}

/// The adapters, plus the display's HDR10 answer when the GPU enumerator gave one.
///
/// The enumerator is the engine's own (`boxon config --gpu-json`): the host `boxon` when it can
/// answer (a Windows host), else the Windows build under the Wine/Proton runner (every Linux host,
/// [`query_gpu_report`]). Only when neither answers does the kernel's sysfs list stand in, as
/// not-yet-usable adapters (`O75`).
fn query_gpus(runtime: Option<&RuntimePaths>) -> (Vec<DetectedGpu>, Option<bool>) {
    if let Some(rt) = runtime {
        let host = rt.host_boxon_bin.as_deref().and_then(|bin| {
            let mut cmd = Command::new(bin);
            crate::desktop::apply_no_window(&mut cmd);
            cmd.args(["config", "--gpu-json"]);
            #[cfg(windows)]
            if let Some((k, v)) = crate::runner::default_windows_vk_layer_env(
                |k| std::env::var_os(k),
                &[],
            ) {
                cmd.env(k, v);
            }
            cmd.output()
                .ok()
                .filter(|out| out.status.success())
                .map(|out| String::from_utf8_lossy(&out.stdout).into_owned())
        });
        if let Some(text) = host.or_else(|| query_gpu_report(rt)) {
            let parsed = parse_gpu_json_minimal(&text);
            if !parsed.is_empty() {
                return (parsed, parse_hdr10(&text));
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        let sysfs = probe_linux_drm_sysfs();
        if !sysfs.is_empty() {
            return (sysfs, None);
        }
    }

    let auto = DetectedGpu {
        name: "System Vulkan Adapter (Auto)".to_owned(),
        kind: "Auto".to_owned(),
        selector: String::new(),
        usable: true,
        detail: "Managed automatically by Boxon (`BOXON_GPU` unset).".to_owned(),
        vrs: None,
        vram_mb: None,
        local_heap_bytes: None,
        effective_budget_bytes: None,
    };
    (vec![auto], None)
}

/// The top-level `"hdr10"` of `boxon config --gpu-json` (#217): appended after `"chosen"`, so the
/// last occurrence is the report's own. `null` or absent → `None`.
pub(crate) fn parse_hdr10(raw: &str) -> Option<bool> {
    let (_, rest) = raw.rsplit_once("\"hdr10\"")?;
    let v = rest.trim_start_matches([':', ' ']);
    if v.starts_with("true") {
        Some(true)
    } else if v.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

/// What [`DetectedGpu::detail`] starts with for an adapter the enumerator cannot use, followed by what it lacks.
const LACKS_MARK: &str = "cannot run Boxon, it lacks ";
/// Separates a usable adapter's detail from the enumerator's non-fatal warnings.
const WARNING_MARK: &str = " | warning: ";

/// Lightweight parser for `boxon config --gpu-json` device entries without pulling in `serde_json`.
pub(crate) fn parse_gpu_json_minimal(raw: &str) -> Vec<DetectedGpu> {
    let mut out = Vec::new();
    for chunk in raw.split("\"name\"").skip(1) {
        let name = extract_json_str(chunk).unwrap_or_default();
        if name.is_empty() {
            continue;
        }
        let kind = chunk
            .split_once("\"type\"")
            .and_then(|(_, rest)| extract_json_str(rest))
            .unwrap_or_else(|| "Gpu".to_owned());
        let selector = chunk
            .split_once("\"pci\"")
            .and_then(|(_, rest)| extract_json_str(rest))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| name.clone());
        let usable = chunk
            .split_once("\"able\"")
            .and_then(|(_, rest)| rest.trim_start_matches([':', ' ']).strip_prefix("true"))
            .is_some();
        let vrs = chunk.split_once("\"vrs\"").and_then(|(_, rest)| {
            let v = rest.trim_start_matches([':', ' ']);
            if v.starts_with("true") {
                Some(true)
            } else if v.starts_with("false") {
                Some(false)
            } else {
                None
            }
        });
        // `missing` (why an adapter cannot run the engine) and `warnings` (it can, with a caveat), as text.
        let list = |key: &str| chunk.split_once(key).and_then(|(_, rest)| extract_json_str_array(rest)).unwrap_or_default();
        let (missing, warnings) = (list("\"missing\""), list("\"warnings\""));
        let mut detail = if !usable && !missing.is_empty() {
            format!("{LACKS_MARK}{}", missing.join(", "))
        } else {
            "Reported by Boxon GPU enumerator".to_owned()
        };
        if usable && !warnings.is_empty() {
            detail += &format!("{WARNING_MARK}{}", warnings.join("; "));
        }
        let parse_bytes = |key: &str| {
            chunk
                .split_once(key)
                .and_then(|(_, rest)| {
                    let digits: String = rest
                        .trim_start_matches([':', ' '])
                        .chars()
                        .take_while(char::is_ascii_digit)
                        .collect();
                    digits.parse::<u64>().ok()
                })
                .filter(|bytes| *bytes > 0)
        };
        let local_heap_bytes = parse_bytes("\"local_heap_bytes\"");
        let effective_budget_bytes = parse_bytes("\"effective_budget_bytes\"");
        let local_mb = local_heap_bytes.map(|b| b >> 20).filter(|mb| *mb > 0);
        let effective_mb = effective_budget_bytes.map(|b| b >> 20).filter(|mb| *mb > 0);
        // INVARIANT (#362): on integrated UMA APUs, prefer `effective_budget_bytes` (carve-out +
        // unified GTT pool from `umem::gpusel::effective_gpu_budget`) so high-RAM APUs are not
        // misclassified as low-VRAM cards by a small BIOS carve-out; discrete GPUs always use
        // `local_heap_bytes`.
        let vram_mb = if kind.eq_ignore_ascii_case("integrated") {
            effective_mb.or(local_mb)
        } else {
            local_mb
        };
        out.push(DetectedGpu {
            name: name.clone(),
            kind,
            selector,
            usable,
            detail,
            vrs,
            vram_mb,
            local_heap_bytes,
            effective_budget_bytes,
        });
    }
    out
}

/// The strings of the JSON array after a key (`: ["a","b"]`), up to its closing bracket; `None` when no array follows.
fn extract_json_str_array(after_key: &str) -> Option<Vec<String>> {
    let rest = after_key.trim_start().strip_prefix(':')?.trim_start().strip_prefix('[')?;
    let (mut out, mut cur, mut in_str, mut esc) = (Vec::new(), String::new(), false, false);
    for c in rest.chars() {
        match (in_str, esc, c) {
            (true, true, c) => {
                cur.push(c);
                esc = false;
            }
            (true, false, '\\') => esc = true,
            (true, false, '"') => {
                in_str = false;
                out.push(std::mem::take(&mut cur));
            }
            (true, false, c) => cur.push(c),
            (false, _, '"') => in_str = true,
            (false, _, ']') => return Some(out),
            _ => {}
        }
    }
    None
}

fn extract_json_str(after_key: &str) -> Option<String> {
    let colon = after_key.find(':')?;
    let after = after_key[colon + 1..].trim_start();
    let rest = after.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_owned())
}

#[cfg(target_os = "linux")]
fn probe_linux_drm_sysfs() -> Vec<DetectedGpu> {
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return Vec::new();
    };
    let mut seen = Vec::new();
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let name_str = fname.to_string_lossy();
        if !name_str.starts_with("card") || name_str.contains('-') {
            continue;
        }
        let dev_dir = entry.path().join("device");
        let vendor = std::fs::read_to_string(dev_dir.join("vendor"))
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
        if vendor.is_empty() {
            continue;
        }
        let device = std::fs::read_to_string(dev_dir.join("device"))
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
        let slot = std::fs::read_link(&dev_dir)
            .ok()
            .and_then(|p| p.file_name().map(|f| f.to_string_lossy().into_owned()))
            .unwrap_or_default();
        let vendor_label = match vendor.as_str() {
            "0x1002" => "AMD Radeon Graphics",
            "0x10de" => "NVIDIA GeForce Graphics",
            "0x8086" => "Intel Graphics",
            _ => "Vulkan Graphics Adapter",
        };
        let label = format!("{vendor_label} ({vendor}:{device})");
        seen.push(DetectedGpu {
            name: label.clone(),
            kind: "Detected".to_owned(),
            selector: if slot.is_empty() { label } else { slot.clone() },
            // The kernel only says an adapter is there, not that it runs Vulkan 1.3: not
            // usable until the Boxon runtime's own enumerator (`--gpu-json`) confirms it.
            usable: false,
            detail: if slot.is_empty() {
                "PCI adapter detected; Vulkan 1.3 support not verified".to_owned()
            } else {
                format!("PCI slot {slot}; Vulkan 1.3 support not verified")
            },
            vrs: None,
            vram_mb: None,
            local_heap_bytes: None,
            effective_budget_bytes: None,
        });
    }
    seen
}

/// Snapshot of host hardware and display capabilities used by auto-tuning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SystemProfile {
    pub gpu_name: String,
    pub gpu_discrete: bool,
    pub vram_mb: Option<u64>,
    pub cpu_threads: usize,
    pub ram_mb: Option<u64>,
    pub display_width: u32,
    pub display_height: u32,
    pub display_hz: u32,
    pub vrr_capable: bool,
    pub mailbox_supported: bool,
    pub gamescope_available: bool,
}

/// User tuning preference balancing frame rate smoothness against higher visual fidelity (#339).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TuneGoal {
    Smoothness60,
    Visuals30,
}

/// Measured headless Vulkan GPU throughput and capability snapshot (#339, #483).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MeasuredGpuProbe {
    pub compute_gflops: f64,
    pub bandwidth_gbps: f64,
    /// Offscreen anisotropic raster & texture fillrate in gigapixels/sec (#483).
    #[serde(default)]
    pub raster_gpix_s: f64,
    /// Host->GPU staging copy bandwidth in GB/s (#483).
    #[serde(default)]
    pub upload_gbps: f64,
    /// Ray-query BVH traversal throughput in gigarays/sec when RT was benchmarked (#483).
    #[serde(default)]
    pub rt_grays_s: f64,
    /// Total VRAM streaming working set (MiB) used in Stage 2 (`src + dst`) (#483).
    #[serde(default)]
    pub vram_bench_mb: u32,
    /// Usable device-local VRAM headroom (MiB) reported by `VK_EXT_memory_budget` or heap size (#483).
    #[serde(default)]
    pub usable_vram_mb: u64,
    /// True when every benchmark stage used Vulkan GPU timestamps (`vkCmdWriteTimestamp`) (#483).
    #[serde(default)]
    pub used_gpu_timestamps: bool,
    pub rt_supported: bool,
    pub vrs_supported: bool,
    pub measured: bool,
    pub elapsed_ms: u64,
}

/// Returns whether measured ray-tracing traversal throughput is viable for `goal`, or `None` when
/// RT was not benchmarked (#483).
pub fn rt_viable_for_goal(probe: &MeasuredGpuProbe, goal: TuneGoal) -> Option<bool> {
    if !probe.measured || !probe.rt_supported || !probe.rt_grays_s.is_finite() || probe.rt_grays_s <= 0.0 {
        return None;
    }
    let min_grays = match goal {
        TuneGoal::Smoothness60 => 2.50,
        TuneGoal::Visuals30 => 1.00,
    };
    Some(probe.rt_grays_s >= min_grays)
}

/// Formats an honest single-line summary of the latest Auto-Tune benchmark or hardware quick-check (#483).
pub fn format_probe_breakdown(probe: &MeasuredGpuProbe) -> String {
    if !probe.measured {
        return "Hardware Quick-Check (heuristic estimate — run Full Benchmark for measured GPU throughput)"
            .to_owned();
    }
    let mut parts = vec![format!("{:.1} TFLOP/s compute", probe.compute_gflops / 1000.0)];
    if probe.vram_bench_mb > 0 {
        parts.push(format!(
            "{:.0} GB/s VRAM ({} MiB)",
            probe.bandwidth_gbps, probe.vram_bench_mb
        ));
    } else {
        parts.push(format!("{:.0} GB/s VRAM", probe.bandwidth_gbps));
    }
    if probe.raster_gpix_s > 0.0 {
        parts.push(format!("{:.1} GPix/s raster", probe.raster_gpix_s));
    }
    if probe.upload_gbps > 0.0 {
        parts.push(format!("{:.1} GB/s upload", probe.upload_gbps));
    }
    if probe.rt_supported {
        if probe.rt_grays_s > 0.0 {
            parts.push(format!("{:.2} GRays/s RT", probe.rt_grays_s));
        } else {
            parts.push("RT supported (unmeasured)".to_owned());
        }
    } else {
        parts.push("RT unsupported".to_owned());
    }
    let timing = if probe.used_gpu_timestamps {
        "GPU timestamps"
    } else {
        "wall-clock fallback"
    };
    let secs = (probe.elapsed_ms as f64) / 1000.0;
    format!("Measured ({secs:.1}s, {timing}): {}", parts.join(" · "))
}

/// Human-readable performance/latency consequence line for one settings knob (#339).
#[allow(dead_code)] // Stage 3 Slint settings consumer
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SettingConsequence {
    pub key: &'static str,
    pub measured: bool,
    pub text: String,
}

/// Actionable post-session tuning recommendation derived from measured frame times (#339).
#[allow(dead_code)] // Stage 3 Slint post-session consumer
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionTuneSuggestion {
    pub title: String,
    pub detail: String,
    pub recommended_scale: f32,
    pub recommended_rt: Option<bool>,
    pub recommended_fps_limit: Option<u32>,
}

/// Video memory (MiB) from which auto-tune offers Series X at all; below it, or unknown,
/// it keeps the safe Series S profile.
const SERIES_X_BALANCED_VRAM_MB: u64 = 10240;

/// Video memory (MiB) from which auto-tune permits Series X up to 1.00x when throughput supports it.
const SERIES_X_FULL_VRAM_MB: u64 = 12288;

/// Recommended configuration paired with the detected system profile and rationales.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AutoTuneReport {
    pub config: crate::config::GlobalConfig,
    pub profile: SystemProfile,
    pub notes: Vec<String>,
}

/// Probes host CPU, RAM, VRAM, VRR, Gamescope availability, and active GPU details.
pub fn probe_system_profile(
    hw: &HardwareReport,
    display_hint: Option<(u32, u32, u32)>,
) -> SystemProfile {
    let active_gpu = hw
        .selected_gpu
        .as_ref()
        .and_then(|sel| {
            hw.gpus
                .iter()
                .find(|g| g.selector == *sel || g.name == *sel)
        })
        .or_else(|| hw.gpus.iter().find(|g| g.usable))
        .or_else(|| hw.gpus.first());

    let gpu_name = active_gpu
        .map(|g| g.name.clone())
        .unwrap_or_else(|| hw.active_gpu_name());
    let gpu_kind_lower = active_gpu
        .map(|g| g.kind.to_ascii_lowercase())
        .unwrap_or_default();
    let gpu_name_lower = gpu_name.to_ascii_lowercase();

    // The Vulkan device-local heap of the active adapter (the engine's own VRAM rule); never the
    // amdgpu-only sysfs counter, which says nothing for NVIDIA / Intel or for the selected card.
    let vram_mb = active_gpu.and_then(|g| g.vram_mb);
    let is_integrated = gpu_kind_lower.contains("integrated")
        || gpu_name_lower.contains("integrated")
        || gpu_name_lower.contains("uhd graphics")
        || gpu_name_lower.contains("iris");
    let gpu_discrete = gpu_kind_lower.contains("discrete")
        || (!is_integrated
            && (vram_mb.is_some_and(|mb| mb >= 4096)
                || gpu_name_lower.contains("rx ")
                || gpu_name_lower.contains("rtx ")
                || gpu_name_lower.contains("gtx ")
                || gpu_name_lower.contains("arc ")
                || gpu_name_lower.contains("radeon pro")));

    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let ram_mb = probe_linux_ram_mb();
    let (raw_w, raw_h, raw_hz) = display_hint.unwrap_or((1920, 1080, 60));
    let display_width = if raw_w == 0 { 1920 } else { raw_w };
    let display_height = if raw_h == 0 { 1080 } else { raw_h };
    let display_hz = if raw_hz == 0 { 60 } else { raw_hz };

    let vrr_capable = probe_linux_vrr_capable();
    let mailbox_supported = gpu_discrete;
    let gamescope_available = find_exe_in_path("gamescope");

    SystemProfile {
        gpu_name,
        gpu_discrete,
        vram_mb,
        cpu_threads,
        ram_mb,
        display_width,
        display_height,
        display_hz,
        vrr_capable,
        mailbox_supported,
        gamescope_available,
    }
}

/// Computes recommended overlay and performance defaults while preserving user preferences.
///
/// Delegates to [`recommend_settings_measured`] with an unmeasured conservative fallback probe
/// and [`TuneGoal::Smoothness60`].
#[cfg(test)]
pub fn recommend_settings(
    base: &crate::config::GlobalConfig,
    p: &SystemProfile,
) -> AutoTuneReport {
    recommend_settings_measured(base, p, &MeasuredGpuProbe::default(), TuneGoal::Smoothness60)
}

/// Monotonic quality ladder step (`0..=5`) shared by [`recommend_settings_measured`].
///
/// INVARIANT (#503): Steps 0–2 target low-VRAM playability (`<= 8 GiB` physical / `<= 6 GiB`
/// usable) with RT off and texture/shadow headroom (`max_tex_dim`, `mip_drop`, `shadow_scale`),
/// while Steps 3–5 (`>= 10–16 GiB`) preserve full fidelity (`rt_enabled = true`, `max_tex_dim = 0`,
/// `mip_drop = 0`, `shadow_scale = "native"`).
#[derive(Debug, Clone, Copy)]
struct QualityStepSpec {
    console_profile: &'static str,
    rt_enabled: bool,
    render_scale: f32,
    shadow_scale: &'static str,
    mip_drop: u8,
    max_tex_dim: u32,
    aniso_discrete: &'static str,
    aniso_integrated: &'static str,
}

const QUALITY_LADDER: [QualityStepSpec; 6] = [
    // Step 0: iGPU / < 6 GB VRAM / very low measured throughput — low-VRAM playability tier (#503)
    QualityStepSpec {
        console_profile: "series-s",
        rt_enabled: false,
        render_scale: 0.50,
        shadow_scale: "quarter",
        mip_drop: 2,
        max_tex_dim: 512,
        aniso_discrete: "4x",
        aniso_integrated: "4x",
    },
    // Step 1: 6 GB discrete / 8 GB or unknown VRAM conservative / entry throughput — playability tier (#503)
    QualityStepSpec {
        console_profile: "series-s",
        rt_enabled: false,
        render_scale: 0.67,
        shadow_scale: "half",
        mip_drop: 1,
        max_tex_dim: 1024,
        aniso_discrete: "8x",
        aniso_integrated: "4x",
    },
    // Step 2: 8 GB discrete with strong measured throughput or Visuals30
    QualityStepSpec {
        console_profile: "series-s",
        rt_enabled: false,
        render_scale: 0.75,
        shadow_scale: "native",
        mip_drop: 0,
        max_tex_dim: 0,
        aniso_discrete: "16x",
        aniso_integrated: "8x",
    },
    // Step 3: >= 10 GB discrete at midrange throughput (or unmeasured 10–12 GB)
    QualityStepSpec {
        console_profile: "series-x",
        rt_enabled: true,
        render_scale: 0.75,
        shadow_scale: "native",
        mip_drop: 0,
        max_tex_dim: 0,
        aniso_discrete: "16x",
        aniso_integrated: "8x",
    },
    // Step 4: >= 10 GB discrete at high throughput (or unmeasured 16+ GB)
    QualityStepSpec {
        console_profile: "series-x",
        rt_enabled: true,
        render_scale: 0.90,
        shadow_scale: "native",
        mip_drop: 0,
        max_tex_dim: 0,
        aniso_discrete: "16x",
        aniso_integrated: "8x",
    },
    // Step 5: >= 12 GB discrete with flagship measured throughput (or high + Visuals30)
    QualityStepSpec {
        console_profile: "series-x",
        rt_enabled: true,
        render_scale: 1.00,
        shadow_scale: "native",
        mip_drop: 0,
        max_tex_dim: 0,
        aniso_discrete: "16x",
        aniso_integrated: "8x",
    },
];

/// Classifies GPU VRAM + discreteness into a strictly monotonic capability tier (`0..=5`).
fn classify_vram_tier(p: &SystemProfile) -> u8 {
    // INVARIANT (#gui-defaults, #339): Unknown VRAM is treated conservatively as <= 8 GB discrete
    // (tier 2), never as a >= 10 GB card, and iGPU / < 6 GB is strictly tier 0 so it can never
    // receive a higher render scale than an 8 GB discrete GPU.
    if !p.gpu_discrete || p.vram_mb.is_some_and(|v| v < 6144) {
        return 0;
    }
    match p.vram_mb {
        Some(v) if v < 7680 => 1,
        None => 2,
        Some(v) if v < SERIES_X_BALANCED_VRAM_MB => 2,
        Some(v) if v < SERIES_X_FULL_VRAM_MB => 3,
        Some(v) if v < 15360 => 4,
        Some(_) => 5,
    }
}

/// Computes a strictly monotonically non-decreasing composite GPU score from all measured
/// throughput dimensions (`compute_gflops`, true `bandwidth_gbps`, `raster_gpix_s`) (#339, #483).
fn composite_perf_score(probe: &MeasuredGpuProbe) -> f64 {
    let gflops = if probe.compute_gflops.is_finite() && probe.compute_gflops > 0.0 {
        probe.compute_gflops
    } else {
        0.0
    };
    let bw = if probe.bandwidth_gbps.is_finite() && probe.bandwidth_gbps > 0.0 {
        probe.bandwidth_gbps
    } else {
        0.0
    };
    let raster = if probe.raster_gpix_s.is_finite() && probe.raster_gpix_s > 0.0 {
        probe.raster_gpix_s
    } else {
        0.0
    };
    // INVARIANT (#339, #483): Positive linear weights keep `composite_perf_score` strictly
    // monotonically non-decreasing across every measured throughput dimension.
    gflops * 0.70 + bw * 15.0 + raster * 30.0
}

/// Classifies measured GPU compute/bandwidth/raster throughput into a strictly monotonic tier (`0..=4`).
/// When `probe.measured == false`, derives a conservative fallback from `vram_tier` that never
/// blindly promotes `>= 12 GB` cards to `Series X @ 1.00x`.
fn classify_perf_tier(vram_tier: u8, probe: &MeasuredGpuProbe) -> u8 {
    if !probe.measured {
        return match vram_tier {
            0 => 0,
            1 | 2 => 1,
            3 | 4 => 2,
            _ => 3,
        };
    }
    let score = composite_perf_score(probe);
    if score < 3_500.0 {
        0
    } else if score < 7_500.0 {
        1
    } else if score < 14_000.0 {
        2
    } else if score < 22_000.0 {
        3
    } else {
        4
    }
}

/// Computes recommended settings combining VRAM tier, measured GPU throughput (`probe`), and
/// user [`TuneGoal`] while preserving unrelated user preferences (#339).
///
/// INVARIANT (#339): Output fidelity (`console_profile`, `render_scale`, `shadow_scale`,
/// `mip_drop`, `aniso`, `refresh_mb`) is strictly monotonically non-decreasing across both
/// VRAM tier (`iGPU 4 GB <= dGPU 6 GB <= dGPU 8 GB <= dGPU 12 GB <= dGPU 16 GB`) and measured
/// throughput (`low <= mid <= high`) for each [`TuneGoal`].
pub fn recommend_settings_measured(
    base: &crate::config::GlobalConfig,
    p: &SystemProfile,
    probe: &MeasuredGpuProbe,
    goal: TuneGoal,
) -> AutoTuneReport {
    let mut cfg = base.clone();
    let mut notes = Vec::new();

    let vram_tier = classify_vram_tier(p);
    let perf_tier = classify_perf_tier(vram_tier, probe);

    let vram_cap: usize = match vram_tier {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 4,
        _ => 5,
    };
    let perf_cap: usize = match goal {
        TuneGoal::Smoothness60 => match perf_tier {
            0 => 0,
            1 => 1,
            2 => 3,
            3 => 4,
            _ => 5,
        },
        TuneGoal::Visuals30 => match perf_tier {
            0 => 1,
            1 => 2,
            2 => 4,
            _ => 5,
        },
    };
    let step_idx = vram_cap.min(perf_cap);
    let spec = QUALITY_LADDER[step_idx];

    cfg.console_profile = spec.console_profile.to_owned();
    cfg.rt_enabled = spec.rt_enabled;
    cfg.render_scale = spec.render_scale;
    cfg.shadow_scale = spec.shadow_scale.to_owned();
    cfg.mip_drop = spec.mip_drop;
    cfg.max_tex_dim = spec.max_tex_dim;

    let goal_label = match goal {
        TuneGoal::Smoothness60 => "Smoothness (60 FPS)",
        TuneGoal::Visuals30 => "Visuals (30 FPS)",
    };
    let vram_label = p
        .vram_mb
        .map_or("unknown VRAM".to_owned(), |v| format!("{} GB VRAM", (v + 512) / 1024));
    let probe_label = if probe.measured {
        let mut s = format!(
            "measured {:.1} TFLOPS, {:.0} GB/s VRAM",
            probe.compute_gflops / 1000.0,
            probe.bandwidth_gbps
        );
        if probe.raster_gpix_s > 0.0 {
            s.push_str(&format!(", {:.1} GPix/s raster", probe.raster_gpix_s));
        }
        s
    } else {
        "hardware quick-check heuristic".to_owned()
    };
    let profile_pretty = if spec.console_profile == "series-x" {
        "Series X"
    } else {
        "Series S"
    };
    notes.push(format!(
        "Console & scale: {profile_pretty} @ {:.2}x for {goal_label} ({vram_label}, {probe_label}).",
        cfg.render_scale
    ));
    if !cfg.rt_enabled || cfg.shadow_scale != "native" || cfg.mip_drop > 0 || cfg.max_tex_dim > 0 {
        let rt_str = if cfg.rt_enabled { "on" } else { "off" };
        let tex_str = if cfg.max_tex_dim > 0 {
            format!("{} px", cfg.max_tex_dim)
        } else {
            "native".to_owned()
        };
        notes.push(format!(
            "Low-VRAM playability headroom: RT {rt_str}, shadows {}, mip drop {}, max texture {tex_str}.",
            cfg.shadow_scale, cfg.mip_drop
        ));
    }

    let capped_720p = step_idx == 0;
    let capped_1080p = step_idx < 3;
    let preset = if capped_720p {
        "1280x720"
    } else if capped_1080p {
        if p.display_height >= 1080 {
            "1920x1080"
        } else if p.display_height >= 900 {
            "1664x936"
        } else {
            "1280x720"
        }
    } else if p.display_height >= 2160 {
        "3840x2160"
    } else if p.display_height >= 1440 {
        "2560x1440"
    } else if p.display_height >= 1080 {
        "1920x1080"
    } else if p.display_height >= 900 {
        "1664x936"
    } else {
        "1280x720"
    };
    cfg.output_resolution = preset.to_owned();
    notes.push(format!(
        "Output resolution: {preset} matched to {}x{}@{}Hz{}.",
        p.display_width,
        p.display_height,
        p.display_hz,
        if capped_720p && p.display_height > 720 {
            " (capped at 720p for low-VRAM playability)"
        } else if capped_1080p && p.display_height > 1080 {
            " (capped at 1080p for GPU/VRAM budget)"
        } else {
            ""
        }
    ));

    cfg.window_mode = "borderless".to_owned();
    notes.push("Display mode: Borderless fullscreen for instant Alt+Tab and clean edge fill.".to_owned());

    cfg.present_mode = if p.vrr_capable {
        "immediate".to_owned()
    } else if p.mailbox_supported {
        "mailbox".to_owned()
    } else {
        "fifo".to_owned()
    };
    notes.push(format!(
        "Present mode: {} ({}).",
        cfg.present_mode,
        if p.vrr_capable {
            "VRR display detected — lowest latency"
        } else if p.mailbox_supported {
            "low-latency triple-buffered without tearing"
        } else {
            "synced to display refresh to prevent tearing"
        }
    ));

    cfg.fps_limit = match goal {
        TuneGoal::Visuals30 => 30,
        TuneGoal::Smoothness60 => {
            if p.vrr_capable || p.display_hz >= 120 {
                0
            } else {
                60
            }
        }
    };
    notes.push(format!(
        "FPS target: {} ({}Hz panel{}).",
        if cfg.fps_limit == 0 {
            "Uncapped".to_owned()
        } else {
            format!("{} FPS", cfg.fps_limit)
        },
        p.display_hz,
        if p.vrr_capable { ", VRR active" } else { "" }
    ));

    let base_aniso = if p.gpu_discrete {
        spec.aniso_discrete
    } else {
        spec.aniso_integrated
    };
    cfg.aniso = if probe.measured && probe.raster_gpix_s.is_finite() && probe.raster_gpix_s > 0.0 {
        // Cap anisotropic filtering when measured texture/raster fillrate is constrained (#483).
        let cap_level = if probe.raster_gpix_s < 12.0 {
            4
        } else if probe.raster_gpix_s < 28.0 {
            8
        } else {
            16
        };
        let base_level = match base_aniso {
            "16x" => 16,
            "8x" => 8,
            _ => 4,
        };
        match base_level.min(cap_level) {
            16 => "16x",
            8 => "8x",
            _ => "4x",
        }
        .to_owned()
    } else {
        base_aniso.to_owned()
    };
    notes.push(format!(
        "Anisotropic filtering: {} ({}).",
        cfg.aniso.to_uppercase(),
        if probe.measured && probe.raster_gpix_s > 0.0 {
            format!("calibrated to {:.1} GPix/s raster fillrate", probe.raster_gpix_s)
        } else if p.gpu_discrete {
            "matched to discrete GPU tier".to_owned()
        } else {
            "moderate bandwidth for integrated graphics".to_owned()
        }
    ));

    cfg.sharpen = if cfg.render_scale < 0.99 { 0.2 } else { 0.0 };
    notes.push(if cfg.sharpen > 0.05 {
        format!(
            "Present sharpening: {:.1} to restore crispness after {:.2}x scaling.",
            cfg.sharpen, cfg.render_scale
        )
    } else {
        "Present sharpening: Off at native 1.00x render scale.".to_owned()
    });

    let base_refresh = if step_idx >= 4
        && p.cpu_threads >= 12
        && p.ram_mb.unwrap_or(0) >= 24576
    {
        128
    } else if step_idx == 0 || p.cpu_threads <= 4 {
        32
    } else {
        64
    };
    cfg.refresh_mb = if probe.measured && probe.upload_gbps.is_finite() && probe.upload_gbps > 0.0 {
        // Calibrate per-frame streaming upload budget against measured host->GPU copy rate (#483).
        let upload_cap = if probe.upload_gbps < 4.0 {
            32
        } else if probe.upload_gbps < 10.0 {
            64
        } else {
            128
        };
        base_refresh.min(upload_cap)
    } else {
        base_refresh
    };
    notes.push(format!(
        "Streaming detile budget: {} MB/frame based on {} CPU threads, {} RAM{}.",
        cfg.refresh_mb,
        p.cpu_threads,
        p.ram_mb
            .map(|m| format!("{} GB", (m + 512) / 1024))
            .unwrap_or_else(|| "unknown".to_owned()),
        if probe.measured && probe.upload_gbps > 0.0 {
            format!(", and {:.1} GB/s host->GPU upload", probe.upload_gbps)
        } else {
            String::new()
        }
    ));

    if let Some(viable) = rt_viable_for_goal(probe, goal) {
        notes.push(format!(
            "Ray tracing probe: {:.2} GRays/s — {} for {goal_label}.",
            probe.rt_grays_s,
            if viable {
                "viable with headroom"
            } else {
                "recommend keeping RT Off"
            }
        ));
    } else if probe.measured && !probe.rt_supported {
        notes.push("Ray tracing probe: hardware RT extensions not reported by this adapter.".to_owned());
    }

    notes.push(if p.gamescope_available {
        "Gamescope: detected on PATH (Stream capture toggle ready for OBS).".to_owned()
    } else {
        "Gamescope: not found on PATH (Stream capture toggle remains optional).".to_owned()
    });

    AutoTuneReport {
        config: cfg,
        profile: p.clone(),
        notes,
    }
}

/// Estimates per-setting FPS and frame-time impact lines for Render Scale steps and Ray Tracing (#339).
#[allow(dead_code)] // Stage 3 Slint settings consumer
pub fn consequence_estimates(
    profile: &SystemProfile,
    probe: &MeasuredGpuProbe,
    cfg: &crate::config::GlobalConfig,
) -> Vec<SettingConsequence> {
    let measured = probe.measured;
    let vram_tier = classify_vram_tier(profile);
    let eff_gflops = if measured && probe.compute_gflops > 0.0 {
        composite_perf_score(probe)
    } else {
        match vram_tier {
            0 => 2_200.0,
            1 => 5_500.0,
            2 => 7_500.0,
            3 => 12_000.0,
            4 => 14_500.0,
            _ => 18_500.0,
        }
    };
    let is_series_x = cfg.console_profile.eq_ignore_ascii_case("series-x");
    // Reference 60 FPS throughput at 0.75x scale (Series X draws ~1.6x pixels vs Series S).
    let ref_gflops_at_075 = if is_series_x { 14_000.0 } else { 7_500.0 };
    let rt_penalty_factor = if measured && probe.rt_supported && probe.rt_grays_s > 0.0 {
        // Stronger measured RT traversal reduces the estimated RT frame-time tax (#483).
        (0.68 + (probe.rt_grays_s * 0.14)).clamp(0.68, 0.90)
    } else {
        0.80
    };
    let estimate_fps = |scale: f32, rt: bool| -> f64 {
        let s = scale.clamp(0.5, 1.0) as f64;
        // Blend pixel-bound (s^2) and fixed geometry/CPU cost (0.25 floor).
        let load_ratio = 0.25 + 0.75 * (s / 0.75).powi(2);
        let rt_factor = if rt { rt_penalty_factor } else { 1.0 };
        ((eff_gflops / ref_gflops_at_075) * 60.0 / load_ratio * rt_factor).clamp(12.0, 240.0)
    };

    let tag = if measured { "Measured est." } else { "VRAM est." };
    let mut out = Vec::with_capacity(5);
    for (key, scale) in [
        ("render_scale_067", 0.67_f32),
        ("render_scale_075", 0.75_f32),
        ("render_scale_090", 0.90_f32),
        ("render_scale_100", 1.00_f32),
    ] {
        let fps = estimate_fps(scale, cfg.rt_enabled);
        let ms = 1000.0 / fps;
        out.push(SettingConsequence {
            key,
            measured,
            text: format!("{tag} at {:.0}% scale: ~{fps:.0} FPS ({ms:.1} ms/frame).", scale * 100.0),
        });
    }

    let rt_text = if measured && !probe.rt_supported {
        "Hardware ray tracing extensions were not reported by this Vulkan adapter; keep RT Off."
            .to_owned()
    } else {
        let fps_off = estimate_fps(cfg.render_scale, false);
        let fps_on = estimate_fps(cfg.render_scale, true);
        let delta_ms = (1000.0 / fps_on) - (1000.0 / fps_off);
        let rt_rate = if measured && probe.rt_grays_s > 0.0 {
            format!(" ({:.2} GRays/s measured)", probe.rt_grays_s)
        } else {
            String::new()
        };
        format!(
            "{tag} for Ray Tracing{rt_rate} at {:.0}% scale: ~{fps_on:.0} FPS vs ~{fps_off:.0} FPS Off (+{delta_ms:.1} ms/frame).",
            cfg.render_scale * 100.0
        )
    };
    out.push(SettingConsequence {
        key: "rt_enabled",
        measured,
        text: rt_text,
    });
    out
}

/// Suggests a post-session tuning adjustment when measured frame times miss the target goal or
/// leave substantial unused GPU headroom (#339).
#[allow(dead_code)] // Stage 3 Slint post-session consumer
pub fn suggest_from_session(
    cfg: &crate::config::GlobalConfig,
    goal: TuneGoal,
    metrics: &crate::telemetry::SessionMetrics,
) -> Option<SessionTuneSuggestion> {
    if metrics.frames.is_some_and(|f| f < 30) {
        return None;
    }
    let fps_p50 = metrics.fps_p50?;
    if !fps_p50.is_finite() || fps_p50 <= 0.0 {
        return None;
    }

    const SCALE_STEPS: [f32; 5] = [0.50, 0.67, 0.75, 0.90, 1.00];
    let target_fps = match goal {
        TuneGoal::Smoothness60 => 60.0,
        TuneGoal::Visuals30 => 30.0,
    };
    let severe_low = metrics
        .fps_1pct_low
        .is_some_and(|low| low.is_finite() && low < target_fps * 0.60);
    let below_target = fps_p50 < target_fps * 0.85;

    if below_target || severe_low {
        let lower_scale = SCALE_STEPS
            .iter()
            .rev()
            .copied()
            .find(|&s| s < cfg.render_scale - 0.02);

        if cfg.rt_enabled && (fps_p50 < target_fps * 0.75 || lower_scale.is_none()) {
            let next_scale = lower_scale.unwrap_or(cfg.render_scale);
            return Some(SessionTuneSuggestion {
                title: "Disable Ray Tracing for smoother frame times".to_owned(),
                detail: format!(
                    "Last session averaged {fps_p50:.1} FPS (target {target_fps:.0} FPS). Turning off Ray Tracing{} will recover GPU headroom.",
                    if (next_scale - cfg.render_scale).abs() > 0.01 {
                        format!(" and stepping render scale to {:.0}%", next_scale * 100.0)
                    } else {
                        String::new()
                    }
                ),
                recommended_scale: next_scale,
                recommended_rt: Some(false),
                recommended_fps_limit: None,
            });
        }

        if let Some(next_scale) = lower_scale {
            return Some(SessionTuneSuggestion {
                title: format!("Lower render scale to {:.0}%", next_scale * 100.0),
                detail: format!(
                    "Last session ran at {fps_p50:.1} FPS{} (below {target_fps:.0} FPS goal). Stepping down from {:.0}% to {:.0}% improves frame pacing.",
                    metrics
                        .fps_1pct_low
                        .map(|l| format!(" (1% low {l:.1} FPS)"))
                        .unwrap_or_default(),
                    cfg.render_scale * 100.0,
                    next_scale * 100.0
                ),
                recommended_scale: next_scale,
                recommended_rt: None,
                recommended_fps_limit: None,
            });
        }

        if goal == TuneGoal::Smoothness60 && cfg.fps_limit != 30 {
            return Some(SessionTuneSuggestion {
                title: "Switch to a steady 30 FPS cap".to_owned(),
                detail: format!(
                    "Last session ran at {fps_p50:.1} FPS at minimum render scale. Capping to 30 FPS removes frame-time jitter."
                ),
                recommended_scale: cfg.render_scale,
                recommended_rt: None,
                recommended_fps_limit: Some(30),
            });
        }
        return None;
    }

    let steady_lows = metrics
        .fps_1pct_low
        .is_none_or(|low| low.is_finite() && low >= target_fps * 0.95);
    if fps_p50 > target_fps * 1.35 && steady_lows {
        let higher_scale = SCALE_STEPS
            .iter()
            .copied()
            .find(|&s| s > cfg.render_scale + 0.02);
        if let Some(next_scale) = higher_scale {
            return Some(SessionTuneSuggestion {
                title: format!("Raise render scale to {:.0}%", next_scale * 100.0),
                detail: format!(
                    "Last session held {fps_p50:.1} FPS with plenty of headroom above {target_fps:.0} FPS. Raising render scale to {:.0}% sharpens image clarity.",
                    next_scale * 100.0
                ),
                recommended_scale: next_scale,
                recommended_rt: None,
                recommended_fps_limit: None,
            });
        }
    }

    None
}

// ---------------------------------------------------------------------------
// Multi-stage headless Vulkan GPU benchmark (#339, #483)
// ---------------------------------------------------------------------------

/// Runs the multi-stage headless Vulkan GPU benchmark on the selected adapter while streaming
/// stage progress strings to `on_progress` (#483). Returns `measured: false` cleanly (< 5 ms)
/// whenever Vulkan cannot be loaded or no compute-capable GPU is available.
pub fn probe_gpu_throughput_with_progress(
    gpu_selector: Option<&str>,
    mut on_progress: impl FnMut(&str),
) -> MeasuredGpuProbe {
    let t0 = Instant::now();
    match crate::gpu_bench::run_vulkan_benchmark(gpu_selector, &mut on_progress) {
        Some(mut res) => {
            res.elapsed_ms = t0.elapsed().as_millis() as u64;
            res
        }
        None => MeasuredGpuProbe {
            elapsed_ms: t0.elapsed().as_millis() as u64,
            ..MeasuredGpuProbe::default()
        },
    }
}

/// Runs the multi-stage headless Vulkan GPU benchmark on the selected adapter without progress
/// callbacks (#339, #483). Returns `measured: false` cleanly (< 5 ms) if Vulkan is unavailable.
#[allow(dead_code)] // Live GPU benchmark test & headless CLI callers
pub fn probe_gpu_throughput(gpu_selector: Option<&str>) -> MeasuredGpuProbe {
    probe_gpu_throughput_with_progress(gpu_selector, |_| {})
}

fn find_exe_in_path(name: &str) -> bool {
    let Some(paths) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&paths).any(|dir| dir.join(name).is_file())
}

#[cfg(target_os = "linux")]
fn probe_linux_ram_mb() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|n| n.parse().ok())?;
            return Some(kb / 1024);
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn probe_linux_ram_mb() -> Option<u64> {
    None
}

#[cfg(target_os = "linux")]
fn probe_linux_vrr_capable() -> bool {
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with("card") || !name_str.contains('-') {
            continue;
        }
        let vrr_path = entry.path().join("vrr_capable");
        if let Ok(raw) = std::fs::read_to_string(vrr_path)
            && raw.trim() == "1"
        {
            return true;
        }
    }
    false
}

#[cfg(not(target_os = "linux"))]
fn probe_linux_vrr_capable() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_detection_and_health_checks_return_structured_report() {
        let dir = tempfile::tempdir().unwrap();
        let lib = dir.path().join("lib");
        std::fs::create_dir_all(&lib).unwrap();
        let saves = dir.path().join("saves");
        let report = detect_hardware(
            Some(Path::new("/nonexistent/boxon")),
            None,
            &lib,
            &saves,
            None,
        );
        assert!(!report.gpus.is_empty());
        assert!(report.checks.len() >= 4);
        assert!(report.checks.iter().any(|c| c.id == "graphics"));
        assert!(report.checks.iter().any(|c| c.id == "library" && c.ok));
        assert!(report.checks.iter().any(|c| c.id == "saves" && c.ok));
        assert!(report.checks.iter().any(|c| c.id == "runtime" && !c.ok));
        #[cfg(target_os = "linux")]
        if std::path::Path::new("/proc/sys/vm/max_map_count").is_file() {
            assert!(report.checks.iter().any(|c| c.id == "vm_max_map_count"));
        }

        let parsed = parse_gpu_json_minimal(
            r#"{"devices":[{"name":"AMD Radeon RX 6800","type":"Discrete","pci":"0000:0c:00.0","able":true}]}"#,
        );
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "AMD Radeon RX 6800");
        assert_eq!(parsed[0].selector, "0000:0c:00.0");
        assert!(parsed[0].usable);
        assert_eq!(parsed[0].vrs, None, "older enumerators do not say");

        // The VRS support flag (#214) is per device and gates the launcher's control.
        let vrs = parse_gpu_json_minimal(
            r#"{"devices":[{"name":"A","type":"Discrete","pci":"0000:01:00.0","able":true,"missing":[],"vrs":true},{"name":"B","type":"Integrated","pci":"0000:02:00.0","able":true,"missing":[],"vrs":false}]}"#,
        );
        assert_eq!(vrs.iter().map(|g| g.vrs).collect::<Vec<_>>(), vec![Some(true), Some(false)]);

        // A 32-lane GPU is reported `able:false` with the reason; the setup check says so instead of showing green
        // (greenfield/umem gpusel.rs), and a resizable-BAR warning rides along on a usable adapter.
        let nv = parse_gpu_json_minimal(
            r#"{"devices":[{"name":"RTX 4060","type":"discrete","pci":"0000:01:00.0","able":false,"missing":["64-lane subgroups (AMD RDNA2+ RADV required; device max is 32)","CPU mmap of exported Vulkan dma-buf"],"rebar":true,"warnings":[],"vrs":true},{"name":"RX 6600","type":"discrete","pci":"0000:02:00.0","able":true,"missing":[],"rebar":false,"warnings":["Resizable BAR is off (window)"],"vrs":true}]}"#,
        );
        assert_eq!(nv.len(), 2);
        assert!(!nv[0].usable && nv[1].usable);
        assert_eq!(
            nv[0].detail,
            "cannot run Boxon, it lacks 64-lane subgroups (AMD RDNA2+ RADV required; device max is 32), CPU mmap of exported Vulkan dma-buf"
        );
        assert!(nv[1].detail.ends_with(" | warning: Resizable BAR is off (window)"), "{}", nv[1].detail);
        assert_eq!(nv[0].vrs, Some(true));
        assert_eq!(extract_json_str_array(r#": ["a\"b","c"], "x":["no"]"#), Some(vec!["a\"b".to_owned(), "c".to_owned()]));
        assert_eq!(extract_json_str_array(": []"), Some(vec![]));
        assert_eq!(extract_json_str_array(": null"), None);
        let bad = graphics_check(&nv[..1], None);
        assert!(!bad.ok);
        assert!(bad.why.contains("RTX 4060 cannot run Boxon, it lacks 64-lane subgroups (AMD RDNA2+ RADV required; device max is 32)"), "{}", bad.why);
        let good = graphics_check(&nv, None);
        assert!(good.ok && good.why.starts_with("RX 6600 is available. Warning: Resizable BAR is off"), "{}", good.why);
        assert!(!graphics_check(&[], None).ok);

        // The display's HDR10 answer (#217) is report-wide and does not disturb the devices.
        let hdr = r#"{"devices":[{"name":"A","type":"Discrete","pci":"0000:01:00.0","able":true,"vrs":true}],"chosen":0,"hdr10":true}"#;
        assert_eq!(parse_gpu_json_minimal(hdr).len(), 1);
        assert_eq!(parse_gpu_json_minimal(hdr)[0].vrs, Some(true));
        assert_eq!(parse_hdr10(hdr), Some(true));
        assert_eq!(parse_hdr10(&hdr.replace("true}", "false}")), Some(false));
        assert_eq!(
            parse_hdr10(&hdr.replace(",\"hdr10\":true", ",\"hdr10\":null")),
            None
        );
        assert_eq!(
            parse_hdr10(r#"{"devices":[],"chosen":0}"#),
            None,
            "older runtimes do not say"
        );
    }

    #[test]
    fn auto_tune_recommends_scaled_profiles_and_preserves_user_prefs() {
        let base = crate::config::GlobalConfig {
            library_root: "/games".to_owned(),
            mini_hud: "compact".to_owned(),
            diagnostic_log: true,
            use_gamescope: true,
            dark_theme: false,
            extra_args: vec!["--flag".to_owned()],
            ..Default::default()
        };

        let desktop = SystemProfile {
            gpu_name: "AMD Radeon RX 7900 XT".to_owned(),
            gpu_discrete: true,
            vram_mb: Some(16384),
            cpu_threads: 16,
            ram_mb: Some(32768),
            display_width: 2560,
            display_height: 1440,
            display_hz: 144,
            vrr_capable: true,
            mailbox_supported: true,
            gamescope_available: true,
        };
        let high = recommend_settings(&base, &desktop);
        assert_eq!(high.config.output_resolution, "2560x1440");
        assert_eq!(high.config.present_mode, "immediate");
        assert_eq!(high.config.aniso, "16x");
        assert_eq!(high.config.refresh_mb, 128);
        assert_eq!(high.config.console_profile, "series-x");
        // Conservative unmeasured fallback stays at 0.90x until measured throughput confirms 1.00x (#339).
        assert!((high.config.render_scale - 0.90).abs() < 0.001);
        assert_eq!(high.config.fps_limit, 0);
        assert!((high.config.sharpen - 0.2).abs() < 0.001);
        assert_eq!(high.config.window_mode, "borderless");
        assert_eq!(high.config.mini_hud, "compact");
        assert!(high.config.diagnostic_log);
        assert!(high.config.use_gamescope);
        assert!(!high.config.dark_theme);
        assert_eq!(high.config.library_root, "/games");
        assert_eq!(high.config.extra_args, vec!["--flag"]);

        let measured_high = recommend_settings_measured(
            &base,
            &desktop,
            &MeasuredGpuProbe {
                compute_gflops: 28_000.0,
                bandwidth_gbps: 720.0,
                rt_supported: true,
                vrs_supported: true,
                measured: true,
                elapsed_ms: 180,
                ..MeasuredGpuProbe::default()
            },
            TuneGoal::Smoothness60,
        );
        assert_eq!(measured_high.config.console_profile, "series-x");
        assert_eq!(measured_high.config.render_scale, 1.0);
        assert_eq!(measured_high.config.sharpen, 0.0);

        let laptop = SystemProfile {
            gpu_name: "Intel UHD Graphics".to_owned(),
            gpu_discrete: false,
            vram_mb: Some(2048),
            cpu_threads: 4,
            ram_mb: Some(8192),
            display_width: 1920,
            display_height: 1080,
            display_hz: 60,
            vrr_capable: false,
            mailbox_supported: false,
            gamescope_available: false,
        };
        let low = recommend_settings(&base, &laptop);
        assert_eq!(low.config.console_profile, "series-s");
        // Low-VRAM playability tier (#339, #503): iGPU / < 6 GB uses 0.50x, RT off, quarter
        // shadows, mip_drop 2, max_tex_dim 512, and 720p output — never above 8 GB dGPU.
        assert!(!low.config.rt_enabled);
        assert!((low.config.render_scale - 0.50).abs() < 0.001);
        assert_eq!(low.config.shadow_scale, "quarter");
        assert_eq!(low.config.mip_drop, 2);
        assert_eq!(low.config.max_tex_dim, 512);
        assert!((low.config.sharpen - 0.2).abs() < 0.001);
        assert_eq!(low.config.aniso, "4x");
        assert_eq!(low.config.refresh_mb, 32);
        assert_eq!(low.config.present_mode, "fifo");
        assert_eq!(low.config.output_resolution, "1280x720");
        assert_eq!(low.config.fps_limit, 60);
    }

    /// The report the engine's enumerator printed for a 16 GB discrete adapter with resizable BAR on
    /// (the runner's `config --gpu-json`): usable, with its VRAM and no warning.
    #[test]
    fn a_runner_report_makes_the_adapter_usable_with_its_vram() {
        let parsed = parse_gpu_json_minimal(
            r#"{"selector":null,"devices":[{"name":"AMD Radeon RX 6800 (RADV NAVI21)","type":"discrete","vendor_id":"1002","device_id":"73bf","driver":"radv","pci":"0000:0b:00.0","local_heap_bytes":17163091968,"select_with":"pci:0000:0b:00.0","able":true,"missing":[],"rebar":true,"warnings":[],"vrs":true}],"chosen":0,"hdr10":null}"#,
        );
        assert_eq!(parsed.len(), 1);
        assert!(parsed[0].usable);
        assert_eq!(parsed[0].vram_mb, Some(16368));
        assert_eq!(parsed[0].vrs, Some(true));
        assert!(!parsed[0].detail.contains(WARNING_MARK));
        assert!(graphics_check(&parsed, None).ok);
    }

    #[test]
    fn unsupported_selected_gpu_fails_graphics_check_and_launch_guard_532() {
        let gpus = vec![
            DetectedGpu {
                selector: "name:AMD Radeon(TM) Graphics".to_owned(),
                name: "AMD Radeon(TM) Graphics".to_owned(),
                kind: "Integrated".to_owned(),
                detail: "cannot run Boxon, it lacks VK_EXT_descriptor_buffer, VK_EXT_mesh_shader".to_owned(),
                usable: false,
                vram_mb: Some(512),
                local_heap_bytes: Some(512 << 20),
                effective_budget_bytes: Some(512 << 20),
                vrs: Some(false),
            },
            DetectedGpu {
                selector: "name:NVIDIA GeForce RTX 2060 Max-Q".to_owned(),
                name: "NVIDIA GeForce RTX 2060 Max-Q".to_owned(),
                kind: "Discrete".to_owned(),
                detail: "Discrete".to_owned(),
                usable: true,
                vram_mb: Some(6144),
                local_heap_bytes: Some(6144 << 20),
                effective_budget_bytes: Some(6144 << 20),
                vrs: Some(true),
            },
        ];

        // Auto / usable discrete GPU succeeds.
        assert!(graphics_check(&gpus, None).ok);
        assert!(validate_selected_gpu(&gpus, None).is_ok());
        assert!(graphics_check(&gpus, Some("name:NVIDIA GeForce RTX 2060 Max-Q")).ok);
        assert!(validate_selected_gpu(&gpus, Some("name:NVIDIA GeForce RTX 2060 Max-Q")).is_ok());

        // Explicitly selecting the unsupported iGPU fails both health check and pre-launch guard.
        let check = graphics_check(&gpus, Some("name:AMD Radeon(TM) Graphics"));
        assert!(!check.ok);
        assert!(check.why.contains("AMD Radeon(TM) Graphics"), "{}", check.why);
        assert!(check.why.contains("VK_EXT_descriptor_buffer"), "{}", check.why);
        assert!(check.why.contains("NVIDIA GeForce RTX 2060 Max-Q"), "{}", check.why);
        let err = validate_selected_gpu(&gpus, Some("name:AMD Radeon(TM) Graphics")).unwrap_err();
        assert!(err.contains("VK_EXT_mesh_shader"), "{err}");
        assert!(err.contains("NVIDIA GeForce RTX 2060 Max-Q"), "{err}");

        // Dropdown label clearly marks unsupported adapters only.
        assert_eq!(gpu_choice_label(&gpus[0]), "AMD Radeon(TM) Graphics (unsupported)");
        assert_eq!(gpu_choice_label(&gpus[1]), "NVIDIA GeForce RTX 2060 Max-Q");
    }

    #[test]
    fn vram_comes_from_the_vulkan_device_local_heap() {
        let parsed = parse_gpu_json_minimal(
            r#"{"devices":[{"name":"A","type":"Discrete","vendor_id":"1002","pci":"0000:03:00.0","local_heap_bytes":8573157376,"select_with":"pci:0000:03:00.0","able":true},{"name":"B","type":"Integrated","pci":"0000:04:00.0","local_heap_bytes":0,"able":true}]}"#,
        );
        assert_eq!(parsed[0].vram_mb, Some(8176));
        assert_eq!(parsed[1].vram_mb, None, "0 bytes is unknown");
        let old = parse_gpu_json_minimal(r#"{"devices":[{"name":"A","type":"Discrete","pci":"x","able":true}]}"#);
        assert_eq!(old[0].vram_mb, None, "older enumerators do not say");
    }

    #[test]
    fn uma_apu_uses_effective_budget_bytes_over_small_carveout_362() {
        let parsed = parse_gpu_json_minimal(
            r#"{"devices":[{"name":"AMD Radeon 8060S","type":"integrated","pci":"0000:c5:00.0","local_heap_bytes":536870912,"effective_budget_bytes":51539607552,"able":true},{"name":"Discrete Card","type":"discrete","pci":"0000:0b:00.0","local_heap_bytes":8589934592,"effective_budget_bytes":34359738368,"able":true}]}"#,
        );
        assert_eq!(parsed.len(), 2);
        // Integrated UMA APU reads the 48 GiB unified pool instead of the 512 MiB BIOS carve-out.
        assert_eq!(parsed[0].vram_mb, Some(49152));
        // Discrete GPU stays strictly on `local_heap_bytes` (8 GiB).
        assert_eq!(parsed[1].vram_mb, Some(8192));

        // Older enumerator without `effective_budget_bytes` falls back cleanly to `local_heap_bytes`.
        let legacy_apu = parse_gpu_json_minimal(
            r#"{"devices":[{"name":"Old APU","type":"integrated","pci":"0000:04:00.0","local_heap_bytes":4294967296,"able":true}]}"#,
        );
        assert_eq!(legacy_apu[0].vram_mb, Some(4096));
    }

    #[test]
    fn unknown_or_eight_gb_vram_gets_the_safe_series_s_profile() {
        let base = crate::config::GlobalConfig::default();
        let card = |vram_mb: Option<u64>| SystemProfile {
            gpu_name: "Discrete GPU".to_owned(),
            gpu_discrete: true,
            vram_mb,
            cpu_threads: 12,
            ram_mb: Some(32768),
            display_width: 3840,
            display_height: 2160,
            display_hz: 60,
            vrr_capable: false,
            mailbox_supported: true,
            gamescope_available: false,
        };
        for vram in [None, Some(8176), Some(8192)] {
            let r = recommend_settings(&base, &card(vram));
            assert_eq!(r.config.console_profile, "series-s", "vram {vram:?}");
            assert!((r.config.render_scale - 0.67).abs() < 0.001, "vram {vram:?}");
            assert_eq!(r.config.output_resolution, "1920x1080", "vram {vram:?}: capped to 1080p");
        }
        let mid = recommend_settings(&base, &card(Some(10240)));
        assert_eq!(mid.config.console_profile, "series-x");
        assert!((mid.config.render_scale - 0.75).abs() < 0.001);
        let big = recommend_settings(&base, &card(Some(16384)));
        assert_eq!(big.config.console_profile, "series-x");
        assert!((big.config.render_scale - 0.90).abs() < 0.001);
        assert_eq!(big.config.output_resolution, "3840x2160");
    }

    #[test]
    fn probe_reads_vram_from_the_active_adapter_only() {
        let gpu = |name: &str, vram_mb: Option<u64>| DetectedGpu {
            name: name.to_owned(),
            kind: "Discrete".to_owned(),
            selector: name.to_owned(),
            usable: true,
            detail: String::new(),
            vrs: None,
            vram_mb,
            local_heap_bytes: vram_mb.map(|mb| mb << 20),
            effective_budget_bytes: None,
        };
        let hw = HardwareReport {
            gpus: vec![gpu("small", Some(8176)), gpu("big", Some(24576))],
            selected_gpu: Some("small".to_owned()),
            checks: Vec::new(),
            hdr10: None,
        };
        assert_eq!(probe_system_profile(&hw, None).vram_mb, Some(8176));
        let unknown = HardwareReport {
            gpus: vec![gpu("x", None)],
            selected_gpu: None,
            checks: Vec::new(),
            hdr10: None,
        };
        assert_eq!(probe_system_profile(&unknown, None).vram_mb, None);
    }

    #[test]
    fn runtime_health_hints_no_longer_point_at_the_legacy_toolchain() {
        let dir = tempfile::tempdir().unwrap();
        let report = detect_hardware(
            Some(Path::new("/nonexistent/boxon")),
            None,
            dir.path(),
            dir.path(),
            None,
        );
        let rt = report.checks.iter().find(|c| c.id == "runtime").unwrap();
        assert!(!rt.ok);
        let text = format!("{} {}", rt.why, rt.steps.join(" "));
        assert!(!text.contains("build-boxon-vulkan"), "{text}");
        assert!(text.contains("Steam") && text.contains("dxil-probe") && text.contains("rect-gs"), "{text}");
    }

    #[test]
    fn resolve_selected_gpu_honors_user_selector_before_first_usable() {
        let gpus = vec![
            DetectedGpu {
                selector: "0000:01:00.0".to_owned(),
                name: "Integrated GPU".to_owned(),
                kind: "Integrated".to_owned(),
                usable: true,
                detail: String::new(),
                vrs: None,
                vram_mb: Some(2048),
                local_heap_bytes: Some(2048 << 20),
                effective_budget_bytes: None,
            },
            DetectedGpu {
                selector: "0000:0c:00.0".to_owned(),
                name: "Discrete GPU".to_owned(),
                kind: "Discrete".to_owned(),
                usable: true,
                detail: String::new(),
                vrs: None,
                vram_mb: Some(16384),
                local_heap_bytes: Some(16384 << 20),
                effective_budget_bytes: None,
            },
        ];
        assert_eq!(
            resolve_selected_gpu(&gpus, None).as_deref(),
            Some("0000:01:00.0")
        );
        assert_eq!(
            resolve_selected_gpu(&gpus, Some("0000:0c:00.0")).as_deref(),
            Some("0000:0c:00.0")
        );
        assert_eq!(
            resolve_selected_gpu(&gpus, Some("discrete gpu")).as_deref(),
            Some("0000:0c:00.0")
        );
        assert_eq!(
            resolve_selected_gpu(&gpus, Some("missing-gpu")).as_deref(),
            Some("0000:01:00.0")
        );
    }

    #[test]
    fn measured_auto_tune_is_strictly_monotonic_across_vram_compute_and_goals() {
        let base = crate::config::GlobalConfig::default();
        let make_profile = |discrete: bool, vram_mb: u64| SystemProfile {
            gpu_name: format!("GPU {}GB", vram_mb / 1024),
            gpu_discrete: discrete,
            vram_mb: Some(vram_mb),
            cpu_threads: 12,
            ram_mb: Some(32768),
            display_width: 3840,
            display_height: 2160,
            display_hz: 60,
            vrr_capable: false,
            mailbox_supported: discrete,
            gamescope_available: false,
        };
        let tiers = [
            make_profile(false, 4096),  // iGPU 4 GB
            make_profile(true, 6144),   // dGPU 6 GB
            make_profile(true, 8192),   // dGPU 8 GB
            make_profile(true, 12288),  // dGPU 12 GB
            make_profile(true, 16384),  // dGPU 16 GB
        ];
        let probes = [
            MeasuredGpuProbe::default(), // unmeasured fallback
            MeasuredGpuProbe {
                compute_gflops: 2_500.0,
                bandwidth_gbps: 90.0,
                rt_supported: false,
                vrs_supported: false,
                measured: true,
                elapsed_ms: 170,
                ..MeasuredGpuProbe::default()
            },
            MeasuredGpuProbe {
                compute_gflops: 12_000.0,
                bandwidth_gbps: 320.0,
                rt_supported: true,
                vrs_supported: true,
                measured: true,
                elapsed_ms: 170,
                ..MeasuredGpuProbe::default()
            },
            MeasuredGpuProbe {
                compute_gflops: 26_000.0,
                bandwidth_gbps: 680.0,
                rt_supported: true,
                vrs_supported: true,
                measured: true,
                elapsed_ms: 170,
                ..MeasuredGpuProbe::default()
            },
        ];

        let quality_rank =
            |cfg: &crate::config::GlobalConfig| -> (u8, u8, i32, u8, i8, u32, u32) {
                let prof = if cfg.console_profile == "series-x" { 1 } else { 0 };
                let rt = u8::from(cfg.rt_enabled);
                let scale_bp = (cfg.render_scale * 1000.0).round() as i32;
                let shadow = match cfg.shadow_scale.as_str() {
                    "quarter" => 0,
                    "half" => 1,
                    _ => 2,
                };
                let mip = -(cfg.mip_drop as i8);
                let max_tex = if cfg.max_tex_dim == 0 {
                    u32::MAX
                } else {
                    cfg.max_tex_dim
                };
                (prof, rt, scale_bp, shadow, mip, max_tex, cfg.refresh_mb)
            };

        for goal in [TuneGoal::Smoothness60, TuneGoal::Visuals30] {
            // Monotonic across VRAM tiers for every fixed probe.
            for probe in &probes {
                let mut prev = None;
                for p in &tiers {
                    let rep = recommend_settings_measured(&base, p, probe, goal);
                    let rank = quality_rank(&rep.config);
                    if let Some(prev_rank) = prev {
                        assert!(
                            rank >= prev_rank,
                            "VRAM non-monotonic for goal={goal:?} probe={probe:?}: prev={prev_rank:?} > cur={rank:?} on {}",
                            p.gpu_name
                        );
                    }
                    if goal == TuneGoal::Visuals30 {
                        assert_eq!(rep.config.fps_limit, 30);
                    }
                    prev = Some(rank);
                }
            }

            // Monotonic across low -> mid -> high measured GFLOPS for every fixed VRAM tier.
            for p in &tiers {
                let mut prev = None;
                for probe in &probes[1..] {
                    let rep = recommend_settings_measured(&base, p, probe, goal);
                    let rank = quality_rank(&rep.config);
                    if let Some(prev_rank) = prev {
                        assert!(
                            rank >= prev_rank,
                            "GFLOPS non-monotonic for goal={goal:?} gpu={}: prev={prev_rank:?} > cur={rank:?}",
                            p.gpu_name
                        );
                    }
                    prev = Some(rank);
                }
            }
        }

        // A 12 GB card with low measured throughput must NOT blindly receive Series X @ 1.00x.
        let slow_12g = recommend_settings_measured(
            &base,
            &tiers[3],
            &probes[1],
            TuneGoal::Smoothness60,
        );
        assert_eq!(slow_12g.config.console_profile, "series-s");
        assert!(slow_12g.config.render_scale <= 0.671);

        // Consequence lines report measured vs unmeasured honestly.
        let lines = consequence_estimates(&tiers[4], &probes[2], &base);
        assert!(lines.len() >= 5);
        assert!(lines.iter().all(|l| l.measured));
        assert!(lines.iter().any(|l| l.key == "rt_enabled" && l.text.contains("Ray Tracing")));
    }

    #[test]
    fn suggest_from_session_detects_pressure_and_headroom() {
        let mut cfg = crate::config::GlobalConfig {
            render_scale: 0.90,
            rt_enabled: true,
            ..Default::default()
        };

        // Severe pressure with RT enabled -> suggests turning off RT.
        let low_metrics = crate::telemetry::SessionMetrics {
            frames: Some(600),
            fps_p50: Some(38.0),
            fps_1pct_low: Some(24.0),
            ..Default::default()
        };
        let s1 = suggest_from_session(&cfg, TuneGoal::Smoothness60, &low_metrics).unwrap();
        assert_eq!(s1.recommended_rt, Some(false));
        assert!(s1.recommended_scale < cfg.render_scale);

        // Moderate pressure with RT off -> suggests stepping render scale down.
        cfg.rt_enabled = false;
        let mod_metrics = crate::telemetry::SessionMetrics {
            frames: Some(600),
            fps_p50: Some(48.0),
            fps_1pct_low: Some(40.0),
            ..Default::default()
        };
        let s2 = suggest_from_session(&cfg, TuneGoal::Smoothness60, &mod_metrics).unwrap();
        assert_eq!(s2.recommended_rt, None);
        assert!((s2.recommended_scale - 0.75).abs() < 0.001);

        // Huge headroom -> suggests raising render scale.
        cfg.render_scale = 0.67;
        let high_metrics = crate::telemetry::SessionMetrics {
            frames: Some(600),
            fps_p50: Some(95.0),
            fps_1pct_low: Some(72.0),
            ..Default::default()
        };
        let s3 = suggest_from_session(&cfg, TuneGoal::Smoothness60, &high_metrics).unwrap();
        assert!((s3.recommended_scale - 0.75).abs() < 0.001);

        // On-target run -> no suggestion.
        let ok_metrics = crate::telemetry::SessionMetrics {
            frames: Some(600),
            fps_p50: Some(60.0),
            fps_1pct_low: Some(54.0),
            ..Default::default()
        };
        assert!(suggest_from_session(&cfg, TuneGoal::Smoothness60, &ok_metrics).is_none());
    }

    #[test]
    fn probe_gpu_throughput_handles_unavailable_vulkan_gracefully() {
        // Offline test runs under VK_ICD_FILENAMES=/nonexistent; must return cleanly without panic.
        if std::env::var("VK_ICD_FILENAMES").as_deref() == Ok("/nonexistent") {
            let probe = probe_gpu_throughput(None);
            assert!(!probe.measured);
            assert_eq!(probe.compute_gflops, 0.0);
            assert_eq!(probe.bandwidth_gbps, 0.0);
        }
    }

    #[test]
    fn linux_vm_max_map_count_parsing_and_threshold_372() {
        assert_eq!(parse_vm_max_map_count("65530\n"), Some(65_530));
        assert_eq!(parse_vm_max_map_count("  1048576  "), Some(1_048_576));
        assert_eq!(parse_vm_max_map_count("not-a-number"), None);
        assert!(vm_max_map_count_check_from_value(None).is_none());

        let low = vm_max_map_count_check_from_value(Some(65_530)).expect("low check");
        assert!(!low.ok);
        assert!(low.why.contains("65530"));
        assert!(low.why.contains(VM_MAX_MAP_COUNT_FIX_CMD));

        let at_floor = vm_max_map_count_check_from_value(Some(MIN_VM_MAX_MAP_COUNT)).expect("floor");
        assert!(at_floor.ok);

        let high = vm_max_map_count_check_from_value(Some(1_048_576)).expect("high");
        assert!(high.ok);
    }

    #[test]
    fn multi_stage_probe_calibrates_aniso_upload_rt_and_breakdown_483() {
        let base = crate::config::GlobalConfig::default();
        let profile = SystemProfile {
            gpu_name: "Test Discrete 16GB".to_owned(),
            gpu_discrete: true,
            vram_mb: Some(16384),
            cpu_threads: 16,
            ram_mb: Some(32768),
            display_width: 3840,
            display_height: 2160,
            display_hz: 60,
            vrr_capable: true,
            mailbox_supported: true,
            gamescope_available: false,
        };

        // Low upload bandwidth (< 4 GB/s) and low raster fillrate (< 12 GPix/s) cap refresh_mb & aniso.
        let constrained = MeasuredGpuProbe {
            compute_gflops: 18_000.0,
            bandwidth_gbps: 420.0,
            raster_gpix_s: 8.0,
            upload_gbps: 2.5,
            rt_grays_s: 0.25,
            vram_bench_mb: 512,
            usable_vram_mb: 15_000,
            used_gpu_timestamps: true,
            rt_supported: true,
            vrs_supported: true,
            measured: true,
            elapsed_ms: 5200,
        };
        let rep_low = recommend_settings_measured(&base, &profile, &constrained, TuneGoal::Smoothness60);
        assert_eq!(rep_low.config.aniso, "4x");
        assert_eq!(rep_low.config.refresh_mb, 32);
        assert_eq!(rt_viable_for_goal(&constrained, TuneGoal::Smoothness60), Some(false));
        assert!(rep_low.notes.iter().any(|n| n.contains("0.25 GRays/s") && n.contains("RT Off")));

        // High raster fillrate, fast PCIe upload, and strong RT traversal unlock full 16x / 128 MB/f / viable RT.
        let flagship = MeasuredGpuProbe {
            raster_gpix_s: 95.0,
            upload_gbps: 22.0,
            rt_grays_s: 6.50,
            ..constrained.clone()
        };
        let rep_high = recommend_settings_measured(&base, &profile, &flagship, TuneGoal::Smoothness60);
        assert_eq!(rep_high.config.aniso, "16x");
        assert_eq!(rep_high.config.refresh_mb, 128);
        assert_eq!(rt_viable_for_goal(&flagship, TuneGoal::Smoothness60), Some(true));
        assert!(rep_high.notes.iter().any(|n| n.contains("6.50 GRays/s") && n.contains("viable")));

        // Breakdown string honestly distinguishes measured multi-stage probe vs quick-check fallback.
        let measured_txt = format_probe_breakdown(&flagship);
        assert!(measured_txt.contains("GPU timestamps"));
        assert!(measured_txt.contains("512 MiB"));
        assert!(measured_txt.contains("95.0 GPix/s raster"));
        assert!(measured_txt.contains("22.0 GB/s upload"));
        assert!(measured_txt.contains("6.50 GRays/s RT"));

        let quick_txt = format_probe_breakdown(&MeasuredGpuProbe::default());
        assert!(quick_txt.contains("Hardware Quick-Check"));
        assert!(quick_txt.contains("heuristic"));
    }

    #[test]
    fn linux_x11_display_preflight_check_372() {
        assert!(x11_display_check_from_env(None, false).is_none());

        let missing = x11_display_check_from_env(None, true).expect("missing display");
        assert!(!missing.ok);
        assert!(missing.why.contains("XWayland"));

        let present = x11_display_check_from_env(Some(":0"), true).expect("present display");
        assert!(present.ok);
    }

    #[test]
    fn windows_vc_redist_preflight_check_527() {
        let ok_check = vc_redist_check_from_missing(&[]);
        assert_eq!(ok_check.id, "vc_redist");
        assert!(ok_check.ok);
        assert!(ok_check.steps.is_empty());

        let bad_check = vc_redist_check_from_missing(&[
            "vcruntime140.dll",
            "vcruntime140_1.dll",
            "msvcp140.dll",
        ]);
        assert_eq!(bad_check.id, "vc_redist");
        assert!(!bad_check.ok);
        assert!(bad_check.why.contains("vcruntime140.dll"));
        assert!(bad_check.why.contains("msvcp140.dll"));
        assert!(
            bad_check
                .steps
                .iter()
                .any(|s| s.contains("winget install Microsoft.VCRedist.2015+.x64"))
        );
        assert!(
            bad_check
                .steps
                .iter()
                .any(|s| s.contains("https://aka.ms/vs/17/release/vc_redist.x64.exe"))
        );

        let err = format_missing_vc_redist_error(&["vcruntime140.dll", "msvcp140.dll"]);
        assert!(err.contains("Visual C++ 2015-2022 Redistributable"));
        assert!(err.contains("winget install Microsoft.VCRedist.2015+.x64"));
    }

    #[test]
    fn low_vram_auto_tune_tiers_preserve_16gb_and_scale_6gb_8gb_503() {
        let base = crate::config::GlobalConfig::default();
        let make = |discrete: bool, vram_mb: u64| SystemProfile {
            gpu_name: format!("GPU {vram_mb} MiB"),
            gpu_discrete: discrete,
            vram_mb: Some(vram_mb),
            cpu_threads: 12,
            ram_mb: Some(16384),
            display_width: 3840,
            display_height: 2160,
            display_hz: 60,
            vrr_capable: false,
            mailbox_supported: true,
            gamescope_available: false,
        };

        // < 6 GiB discrete / iGPU -> Step 0 low-VRAM playability tier.
        let low = recommend_settings(&base, &make(true, 4096));
        assert_eq!(low.config.console_profile, "series-s");
        assert!(!low.config.rt_enabled);
        assert!((low.config.render_scale - 0.50).abs() < 0.001);
        assert_eq!(low.config.shadow_scale, "quarter");
        assert_eq!(low.config.mip_drop, 2);
        assert_eq!(low.config.max_tex_dim, 512);
        assert_eq!(low.config.output_resolution, "1280x720");

        // 6–8 GiB discrete (conservative unmeasured) -> Step 1 playability tier.
        for vram in [6144, 8192] {
            let mid = recommend_settings(&base, &make(true, vram));
            assert_eq!(mid.config.console_profile, "series-s", "vram {vram}");
            assert!(!mid.config.rt_enabled, "vram {vram}");
            assert!((mid.config.render_scale - 0.67).abs() < 0.001, "vram {vram}");
            assert_eq!(mid.config.shadow_scale, "half", "vram {vram}");
            assert_eq!(mid.config.mip_drop, 1, "vram {vram}");
            assert_eq!(mid.config.max_tex_dim, 1024, "vram {vram}");
            assert_eq!(mid.config.output_resolution, "1920x1080", "vram {vram}");
        }

        // 16 GiB discrete stays strictly untouched (full Series X + RT on + native textures/shadows).
        let big = recommend_settings(&base, &make(true, 16384));
        assert_eq!(big.config.console_profile, "series-x");
        assert!(big.config.rt_enabled);
        assert!((big.config.render_scale - 0.90).abs() < 0.001);
        assert_eq!(big.config.shadow_scale, "native");
        assert_eq!(big.config.mip_drop, 0);
        assert_eq!(big.config.max_tex_dim, 0);
        assert_eq!(big.config.output_resolution, "3840x2160");
    }

    #[test]
    fn unverified_sysfs_gpu_does_not_block_launch_and_labels_unverified_538() {
        let sysfs_gpu = DetectedGpu {
            name: "AMD Radeon Graphics (0x1002:0x73bf)".to_owned(),
            kind: "Detected".to_owned(),
            selector: "0000:03:00.0".to_owned(),
            usable: false,
            detail: "PCI slot 0000:03:00.0; Vulkan 1.3 support not verified".to_owned(),
            vrs: None,
            vram_mb: None,
            local_heap_bytes: None,
            effective_budget_bytes: None,
        };
        let verified_bad = DetectedGpu {
            name: "Legacy iGPU".to_owned(),
            kind: "Integrated".to_owned(),
            selector: "name:Legacy iGPU".to_owned(),
            usable: false,
            detail: "lacks: mesh shaders".to_owned(),
            vrs: None,
            vram_mb: Some(512),
            local_heap_bytes: None,
            effective_budget_bytes: None,
        };
        assert!(is_unverified_sysfs_gpu(&sysfs_gpu));
        assert!(!is_unverified_sysfs_gpu(&verified_bad));
        assert_eq!(
            gpu_choice_label(&sysfs_gpu),
            "AMD Radeon Graphics (0x1002:0x73bf) (unverified)"
        );
        assert_eq!(gpu_choice_label(&verified_bad), "Legacy iGPU (unsupported)");

        let gpus = vec![sysfs_gpu, verified_bad];
        assert!(
            validate_selected_gpu(&gpus, Some("0000:03:00.0")).is_ok(),
            "unverified Linux DRM sysfs fallback must not deadlock first-time prefix bootstrap (#538)"
        );
        assert!(
            validate_selected_gpu(&gpus, Some("name:Legacy iGPU")).is_err(),
            "verified unusable adapter must still fail fast (#532)"
        );
    }
}
