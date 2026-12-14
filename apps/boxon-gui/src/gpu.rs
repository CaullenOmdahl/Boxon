//! GPU discovery (`boxon config --gpu-json` + sysfs fallback) and Rev 3 setup health checks.
//!
//! The same `--gpu-json` report carries the host display's HDR10 answer (#217: vkback's
//! throwaway-surface probe, top-level `"hdr10"`), which gates the launcher's HDR10 choice.
//!
//! Each adapter also carries its Vulkan device-local heap (`local_heap_bytes` → `vram_mb`), the
//! only VRAM source auto-tune uses; unknown VRAM is read as a small (<= 8 GB) card (`O75`).
//!
//! On Linux the report comes from the Windows build under the runner (`runner::query_gpu_report`),
//! the host `boxon` being unable to enumerate; the sysfs list is only the last, unverified fallback.

use std::path::Path;
use std::process::Command;

use serde::Serialize;

use crate::runner::{RuntimePaths, RuntimeProbe, missing_runtime_tools, query_gpu_report};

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

/// The "Graphics adapter" setup check: the first usable adapter (with its non-fatal warnings), else why no adapter can run Boxon.
fn graphics_check(gpus: &[DetectedGpu]) -> SetupHealthCheck {
    if let Some(g) = gpus.iter().find(|g| g.usable) {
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
    if let Some(pref) = pref
        && let Some(g) = gpus
            .iter()
            .find(|g| g.selector.eq_ignore_ascii_case(pref) || g.name.eq_ignore_ascii_case(pref))
    {
        return Some(g.selector.clone());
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
    checks.push(graphics_check(&gpus));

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

    HardwareReport {
        gpus,
        selected_gpu,
        checks,
        hdr10,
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
            Command::new(bin)
                .args(["config", "--gpu-json"])
                .output()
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
        let vram_mb = chunk
            .split_once("\"local_heap_bytes\"")
            .and_then(|(_, rest)| {
                let digits: String = rest
                    .trim_start_matches([':', ' '])
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect();
                digits.parse::<u64>().ok()
            })
            .map(|bytes| bytes >> 20)
            .filter(|mb| *mb > 0);
        out.push(DetectedGpu {
            name: name.clone(),
            kind,
            selector,
            usable,
            detail,
            vrs,
            vram_mb,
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

/// Video memory (MiB) from which auto-tune offers Series X at all (0.90x); below it, or unknown,
/// it keeps the safe Series S 0.67x profile.
const SERIES_X_BALANCED_VRAM_MB: u64 = 10240;

/// Video memory (MiB) from which auto-tune offers Series X at the full 1.00x render scale.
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
pub fn recommend_settings(
    base: &crate::config::GlobalConfig,
    p: &SystemProfile,
) -> AutoTuneReport {
    let mut cfg = base.clone();
    let mut notes = Vec::new();

    // INVARIANT (#gui-defaults): VRAM that the Vulkan enumerator did not report is read as a
    // small (<= 8 GB) card, never as a big one: Series X at 1.00x exhausts an 8 GB GPU.
    let vram = p.vram_mb;
    if !p.gpu_discrete || vram.is_some_and(|v| v < 6144) {
        cfg.console_profile = "series-s".to_owned();
        cfg.render_scale = 0.85;
        notes.push(
            "Console & scale: Series S @ 0.85x to keep GPU memory and shader bandwidth comfortable."
                .to_owned(),
        );
    } else if vram.is_none_or(|v| v < SERIES_X_BALANCED_VRAM_MB) {
        cfg.console_profile = "series-s".to_owned();
        cfg.render_scale = 0.67;
        notes.push(format!(
            "Console & scale: Series S @ 0.67x ({} of video memory; Series X would not fit).",
            vram.map_or("unknown amount".to_owned(), |v| format!("{} GB", (v + 512) / 1024))
        ));
    } else if vram.is_some_and(|v| v < SERIES_X_FULL_VRAM_MB) {
        cfg.console_profile = "series-x".to_owned();
        cfg.render_scale = 0.90;
        notes.push(
            "Console & scale: Series X @ 0.90x for balanced visual fidelity and headroom."
                .to_owned(),
        );
    } else {
        cfg.console_profile = "series-x".to_owned();
        cfg.render_scale = 1.0;
        notes.push(format!(
            "Console & scale: Series X @ 1.00x ({} handles full 4K target cleanly).",
            p.gpu_name
        ));
    }

    let capped_1080p = !p.gpu_discrete || vram.is_none_or(|v| v < SERIES_X_BALANCED_VRAM_MB);
    let preset = if capped_1080p {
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
        if capped_1080p && p.display_height > 1080 {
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

    cfg.fps_limit = if p.vrr_capable || p.display_hz >= 120 {
        0
    } else {
        60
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

    cfg.aniso = if p.gpu_discrete {
        "16x".to_owned()
    } else {
        "4x".to_owned()
    };
    notes.push(format!(
        "Anisotropic filtering: {} ({}).",
        cfg.aniso.to_uppercase(),
        if p.gpu_discrete {
            "virtually free on discrete GPU"
        } else {
            "moderate bandwidth for integrated graphics"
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

    cfg.refresh_mb = if p.cpu_threads >= 12
        && p.ram_mb.unwrap_or(0) >= 24576
        && p.vram_mb.unwrap_or(8192) >= 10240
    {
        128
    } else if p.cpu_threads <= 4 || (!p.gpu_discrete && p.vram_mb.unwrap_or(0) < 6144) {
        32
    } else {
        64
    };
    notes.push(format!(
        "Streaming detile budget: {} MB/frame based on {} CPU threads and {} RAM.",
        cfg.refresh_mb,
        p.cpu_threads,
        p.ram_mb
            .map(|m| format!("{} GB", (m + 512) / 1024))
            .unwrap_or_else(|| "unknown".to_owned())
    ));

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
        assert_eq!(report.checks.len(), 4);
        assert!(report.checks.iter().any(|c| c.id == "library" && c.ok));
        assert!(report.checks.iter().any(|c| c.id == "saves" && c.ok));
        assert!(report.checks.iter().any(|c| c.id == "runtime" && !c.ok));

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
        let bad = graphics_check(&nv[..1]);
        assert!(!bad.ok);
        assert!(bad.why.contains("RTX 4060 cannot run Boxon, it lacks 64-lane subgroups (AMD RDNA2+ RADV required; device max is 32)"), "{}", bad.why);
        let good = graphics_check(&nv);
        assert!(good.ok && good.why.starts_with("RX 6600 is available. Warning: Resizable BAR is off"), "{}", good.why);
        assert!(!graphics_check(&[]).ok);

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
        assert_eq!(high.config.render_scale, 1.0);
        assert_eq!(high.config.fps_limit, 0);
        assert_eq!(high.config.sharpen, 0.0);
        assert_eq!(high.config.window_mode, "borderless");
        assert_eq!(high.config.mini_hud, "compact");
        assert!(high.config.diagnostic_log);
        assert!(high.config.use_gamescope);
        assert!(!high.config.dark_theme);
        assert_eq!(high.config.library_root, "/games");
        assert_eq!(high.config.extra_args, vec!["--flag"]);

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
        assert!((low.config.render_scale - 0.85).abs() < 0.001);
        assert!((low.config.sharpen - 0.2).abs() < 0.001);
        assert_eq!(low.config.aniso, "4x");
        assert_eq!(low.config.refresh_mb, 32);
        assert_eq!(low.config.present_mode, "fifo");
        assert_eq!(low.config.output_resolution, "1920x1080");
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
        assert!(graphics_check(&parsed).ok);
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
        assert!((mid.config.render_scale - 0.90).abs() < 0.001);
        let big = recommend_settings(&base, &card(Some(16384)));
        assert_eq!(big.config.console_profile, "series-x");
        assert_eq!(big.config.render_scale, 1.0);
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
            },
            DetectedGpu {
                selector: "0000:0c:00.0".to_owned(),
                name: "Discrete GPU".to_owned(),
                kind: "Discrete".to_owned(),
                usable: true,
                detail: String::new(),
                vrs: None,
                vram_mb: Some(16384),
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
}
