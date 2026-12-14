//! GPU discovery (`boxon config --gpu-json` + sysfs fallback), Rev 3 setup health checks,
//! and measured Vulkan compute/bandwidth auto-tuning (#339).
//!
//! The same `--gpu-json` report carries the host display's HDR10 answer (#217: vkback's
//! throwaway-surface probe, top-level `"hdr10"`), which gates the launcher's HDR10 choice.
//!
//! Each adapter also carries its Vulkan device-local heap (`local_heap_bytes` → `vram_mb`), the
//! only VRAM source auto-tune uses; unknown VRAM is read as a small (<= 8 GB) card (`O75`).
//!
//! [`probe_gpu_throughput`] dynamically loads `libvulkan.so.1` / `vulkan-1.dll` without linking
//! `ash`, runs a short (~150–250 ms) headless Vulkan 1.0 compute + bandwidth burst from embedded
//! SPIR-V words, and feeds [`recommend_settings_measured`] alongside VRAM tier and [`TuneGoal`].
//!
//! On Linux the report comes from the Windows build under the runner (`runner::query_gpu_report`),
//! the host `boxon` being unable to enumerate; the sysfs list is only the last, unverified fallback.

use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::process::Command;
use std::ptr;
use std::time::{Duration, Instant};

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

/// Measured headless Vulkan GPU throughput and capability snapshot (#339).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MeasuredGpuProbe {
    pub compute_gflops: f64,
    pub bandwidth_gbps: f64,
    pub rt_supported: bool,
    pub vrs_supported: bool,
    pub measured: bool,
    pub elapsed_ms: u64,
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
#[derive(Debug, Clone, Copy)]
struct QualityStepSpec {
    console_profile: &'static str,
    render_scale: f32,
    shadow_scale: &'static str,
    mip_drop: u8,
    aniso_discrete: &'static str,
    aniso_integrated: &'static str,
}

const QUALITY_LADDER: [QualityStepSpec; 6] = [
    // Step 0: iGPU / < 6 GB VRAM / very low measured throughput
    QualityStepSpec {
        console_profile: "series-s",
        render_scale: 0.67,
        shadow_scale: "half",
        mip_drop: 1,
        aniso_discrete: "4x",
        aniso_integrated: "4x",
    },
    // Step 1: 6 GB discrete / 8 GB or unknown VRAM conservative / entry throughput
    QualityStepSpec {
        console_profile: "series-s",
        render_scale: 0.67,
        shadow_scale: "native",
        mip_drop: 0,
        aniso_discrete: "8x",
        aniso_integrated: "4x",
    },
    // Step 2: 8 GB discrete with strong measured throughput or Visuals30
    QualityStepSpec {
        console_profile: "series-s",
        render_scale: 0.75,
        shadow_scale: "native",
        mip_drop: 0,
        aniso_discrete: "16x",
        aniso_integrated: "8x",
    },
    // Step 3: >= 10 GB discrete at midrange throughput (or unmeasured 10–12 GB)
    QualityStepSpec {
        console_profile: "series-x",
        render_scale: 0.75,
        shadow_scale: "native",
        mip_drop: 0,
        aniso_discrete: "16x",
        aniso_integrated: "8x",
    },
    // Step 4: >= 10 GB discrete at high throughput (or unmeasured 16+ GB)
    QualityStepSpec {
        console_profile: "series-x",
        render_scale: 0.90,
        shadow_scale: "native",
        mip_drop: 0,
        aniso_discrete: "16x",
        aniso_integrated: "8x",
    },
    // Step 5: >= 12 GB discrete with flagship measured throughput (or high + Visuals30)
    QualityStepSpec {
        console_profile: "series-x",
        render_scale: 1.00,
        shadow_scale: "native",
        mip_drop: 0,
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

/// Classifies measured GPU compute/bandwidth into a strictly monotonic throughput tier (`0..=4`).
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
    let gflops = if probe.compute_gflops.is_finite() && probe.compute_gflops > 0.0 {
        probe.compute_gflops
    } else {
        0.0
    };
    let score = if probe.bandwidth_gbps.is_finite() && probe.bandwidth_gbps > 0.0 {
        // Strictly monotonic in both compute GFLOPS and memory bandwidth GB/s.
        gflops * 0.75 + (probe.bandwidth_gbps * 50.0) * 0.25
    } else {
        gflops
    };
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
    cfg.render_scale = spec.render_scale;
    cfg.shadow_scale = spec.shadow_scale.to_owned();
    cfg.mip_drop = spec.mip_drop;

    let goal_label = match goal {
        TuneGoal::Smoothness60 => "Smoothness (60 FPS)",
        TuneGoal::Visuals30 => "Visuals (30 FPS)",
    };
    let vram_label = p
        .vram_mb
        .map_or("unknown VRAM".to_owned(), |v| format!("{} GB VRAM", (v + 512) / 1024));
    let probe_label = if probe.measured {
        format!(
            "measured {:.1} TFLOPS, {:.0} GB/s",
            probe.compute_gflops / 1000.0,
            probe.bandwidth_gbps
        )
    } else {
        "conservative unmeasured fallback".to_owned()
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
    if cfg.shadow_scale != "native" || cfg.mip_drop > 0 {
        notes.push(format!(
            "Memory & shader headroom: shadows {}, mip drop {} to keep frame times steady.",
            cfg.shadow_scale, cfg.mip_drop
        ));
    }

    let capped_1080p = step_idx < 3;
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

    cfg.aniso = if p.gpu_discrete {
        spec.aniso_discrete.to_owned()
    } else {
        spec.aniso_integrated.to_owned()
    };
    notes.push(format!(
        "Anisotropic filtering: {} ({}).",
        cfg.aniso.to_uppercase(),
        if p.gpu_discrete {
            "matched to discrete GPU tier"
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

    cfg.refresh_mb = if step_idx >= 4
        && p.cpu_threads >= 12
        && p.ram_mb.unwrap_or(0) >= 24576
    {
        128
    } else if step_idx == 0 || p.cpu_threads <= 4 {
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
        if probe.bandwidth_gbps > 0.0 {
            probe.compute_gflops * 0.75 + (probe.bandwidth_gbps * 50.0) * 0.25
        } else {
            probe.compute_gflops
        }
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
    let estimate_fps = |scale: f32, rt: bool| -> f64 {
        let s = scale.clamp(0.5, 1.0) as f64;
        // Blend pixel-bound (s^2) and fixed geometry/CPU cost (0.25 floor).
        let load_ratio = 0.25 + 0.75 * (s / 0.75).powi(2);
        let rt_factor = if rt { 0.80 } else { 1.0 };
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
        format!(
            "{tag} for Ray Tracing at {:.0}% scale: ~{fps_on:.0} FPS vs ~{fps_off:.0} FPS Off (+{delta_ms:.1} ms/frame).",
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
// Headless Vulkan 1.0 compute/bandwidth micro-benchmark (#339)
// ---------------------------------------------------------------------------

/// Runs a short (~150–250 ms) headless Vulkan 1.0 compute + memory-bandwidth probe on the
/// selected adapter without linking `ash`. Returns `measured: false` cleanly (< 5 ms) whenever
/// Vulkan cannot be loaded or no compute-capable GPU is available.
#[allow(dead_code)] // Stage 3 Slint auto-tune consumer
pub fn probe_gpu_throughput(gpu_selector: Option<&str>) -> MeasuredGpuProbe {
    let t0 = Instant::now();
    match vk_probe::run_vulkan_probe(gpu_selector) {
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

#[allow(dead_code)] // Stage 3 Slint auto-tune consumer
mod vk_probe {
    use super::*;

    type VkHandle = *mut c_void;
    type VkNonDispatchable = u64;
    type VkResult = i32;
    type VkFlags = u32;
    type PfnVoid = Option<unsafe extern "system" fn()>;

    const VK_SUCCESS: VkResult = 0;
    const VK_MAKE_VERSION_1_0: u32 = 1 << 22;
    const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
    const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
    const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
    const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
    const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
    const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
    const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
    const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
    const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
    const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
    const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
    const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
    const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
    const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
    const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
    const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
    const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;

    const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
    const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
    const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;
    const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
    const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;
    const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
    const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
    const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
    const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
    const VK_WHOLE_SIZE: u64 = u64::MAX;

    /// 1 MiB storage buffer = 65,536 `vec4` elements = 1,024 workgroups of 64 invocations.
    const BUF_BYTES: u64 = 1024 * 1024;
    const INVOCATIONS: u64 = BUF_BYTES / 16;
    const WORKGROUPS: u32 = (INVOCATIONS / 64) as u32;
    const DISPATCHES_PER_SUBMIT: u32 = 32;
    /// 64 loop iterations * 40 FLOPs/iteration = 2,560 FLOPs per invocation in `BENCH_COMPUTE_SPIRV`.
    const FLOPS_PER_INVOCATION: f64 = 2_560.0;
    /// 16 B read + 16 B write per invocation in `BENCH_BANDWIDTH_SPIRV`.
    const BYTES_PER_INVOCATION: f64 = 32.0;

    /// Validated Vulkan 1.0 SPIR-V compute shader (`local_size_x = 64`):
    /// loads `vec4`, performs 64 iterations of bounded FMA arithmetic (2,560 FLOPs/thread), stores back.
    const BENCH_COMPUTE_SPIRV: &[u32] = &[
        0x07230203, 0x00010000, 0x0008000b, 0x00000056, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
        0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
        0x0006000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00060010, 0x00000004,
        0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00030003, 0x00000002, 0x000001c2, 0x00040005,
        0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000008, 0x00786469, 0x00080005, 0x0000000b,
        0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69, 0x00000044, 0x00030005, 0x00000013,
        0x00000061, 0x00030005, 0x00000015, 0x00667542, 0x00050006, 0x00000015, 0x00000000, 0x61746164,
        0x00000000, 0x00030005, 0x00000017, 0x00000000, 0x00030005, 0x0000001e, 0x00000062, 0x00030005,
        0x00000029, 0x00000069, 0x00040047, 0x0000000b, 0x0000000b, 0x0000001c, 0x00040047, 0x00000014,
        0x00000006, 0x00000010, 0x00030047, 0x00000015, 0x00000003, 0x00050048, 0x00000015, 0x00000000,
        0x00000023, 0x00000000, 0x00040047, 0x00000017, 0x00000021, 0x00000000, 0x00040047, 0x00000017,
        0x00000022, 0x00000000, 0x00040047, 0x00000055, 0x0000000b, 0x00000019, 0x00020013, 0x00000002,
        0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040020,
        0x00000007, 0x00000007, 0x00000006, 0x00040017, 0x00000009, 0x00000006, 0x00000003, 0x00040020,
        0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001, 0x0004002b,
        0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d, 0x00000001, 0x00000006, 0x00030016,
        0x00000010, 0x00000020, 0x00040017, 0x00000011, 0x00000010, 0x00000004, 0x00040020, 0x00000012,
        0x00000007, 0x00000011, 0x0003001d, 0x00000014, 0x00000011, 0x0003001e, 0x00000015, 0x00000014,
        0x00040020, 0x00000016, 0x00000002, 0x00000015, 0x0004003b, 0x00000016, 0x00000017, 0x00000002,
        0x00040015, 0x00000018, 0x00000020, 0x00000001, 0x0004002b, 0x00000018, 0x00000019, 0x00000000,
        0x00040020, 0x0000001b, 0x00000002, 0x00000011, 0x0004002b, 0x00000010, 0x00000020, 0x3f000000,
        0x0007002c, 0x00000011, 0x00000021, 0x00000020, 0x00000020, 0x00000020, 0x00000020, 0x0004002b,
        0x00000010, 0x00000023, 0x3e000000, 0x0004002b, 0x00000010, 0x00000024, 0x3e800000, 0x0004002b,
        0x00000010, 0x00000025, 0x3ec00000, 0x0007002c, 0x00000011, 0x00000026, 0x00000023, 0x00000024,
        0x00000025, 0x00000020, 0x00040020, 0x00000028, 0x00000007, 0x00000018, 0x0004002b, 0x00000018,
        0x00000030, 0x00000040, 0x00020014, 0x00000031, 0x0004002b, 0x00000010, 0x00000034, 0x3f7ff972,
        0x0007002c, 0x00000011, 0x00000035, 0x00000034, 0x00000034, 0x00000034, 0x00000034, 0x0004002b,
        0x00000010, 0x00000037, 0x38d1b717, 0x0007002c, 0x00000011, 0x00000038, 0x00000037, 0x00000037,
        0x00000037, 0x00000037, 0x0004002b, 0x00000010, 0x0000003b, 0x3f7ff2e5, 0x0007002c, 0x00000011,
        0x0000003c, 0x0000003b, 0x0000003b, 0x0000003b, 0x0000003b, 0x0004002b, 0x00000010, 0x0000003e,
        0x3951b717, 0x0007002c, 0x00000011, 0x0000003f, 0x0000003e, 0x0000003e, 0x0000003e, 0x0000003e,
        0x0004002b, 0x00000018, 0x0000004c, 0x00000001, 0x0004002b, 0x00000006, 0x00000053, 0x00000040,
        0x0004002b, 0x00000006, 0x00000054, 0x00000001, 0x0006002c, 0x00000009, 0x00000055, 0x00000053,
        0x00000054, 0x00000054, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
        0x00000005, 0x0004003b, 0x00000007, 0x00000008, 0x00000007, 0x0004003b, 0x00000012, 0x00000013,
        0x00000007, 0x0004003b, 0x00000012, 0x0000001e, 0x00000007, 0x0004003b, 0x00000028, 0x00000029,
        0x00000007, 0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006,
        0x0000000f, 0x0000000e, 0x0003003e, 0x00000008, 0x0000000f, 0x0004003d, 0x00000006, 0x0000001a,
        0x00000008, 0x00060041, 0x0000001b, 0x0000001c, 0x00000017, 0x00000019, 0x0000001a, 0x0004003d,
        0x00000011, 0x0000001d, 0x0000001c, 0x0003003e, 0x00000013, 0x0000001d, 0x0004003d, 0x00000011,
        0x0000001f, 0x00000013, 0x00050085, 0x00000011, 0x00000022, 0x0000001f, 0x00000021, 0x00050081,
        0x00000011, 0x00000027, 0x00000022, 0x00000026, 0x0003003e, 0x0000001e, 0x00000027, 0x0003003e,
        0x00000029, 0x00000019, 0x000200f9, 0x0000002a, 0x000200f8, 0x0000002a, 0x000400f6, 0x0000002c,
        0x0000002d, 0x00000000, 0x000200f9, 0x0000002e, 0x000200f8, 0x0000002e, 0x0004003d, 0x00000018,
        0x0000002f, 0x00000029, 0x000500b1, 0x00000031, 0x00000032, 0x0000002f, 0x00000030, 0x000400fa,
        0x00000032, 0x0000002b, 0x0000002c, 0x000200f8, 0x0000002b, 0x0004003d, 0x00000011, 0x00000033,
        0x00000013, 0x00050085, 0x00000011, 0x00000036, 0x00000033, 0x00000035, 0x00050081, 0x00000011,
        0x00000039, 0x00000036, 0x00000038, 0x0003003e, 0x00000013, 0x00000039, 0x0004003d, 0x00000011,
        0x0000003a, 0x0000001e, 0x00050085, 0x00000011, 0x0000003d, 0x0000003a, 0x0000003c, 0x00050081,
        0x00000011, 0x00000040, 0x0000003d, 0x0000003f, 0x0003003e, 0x0000001e, 0x00000040, 0x0004003d,
        0x00000011, 0x00000041, 0x00000013, 0x00050085, 0x00000011, 0x00000042, 0x00000041, 0x00000021,
        0x0004003d, 0x00000011, 0x00000043, 0x0000001e, 0x00050085, 0x00000011, 0x00000044, 0x00000043,
        0x00000021, 0x00050081, 0x00000011, 0x00000045, 0x00000042, 0x00000044, 0x0003003e, 0x00000013,
        0x00000045, 0x0004003d, 0x00000011, 0x00000046, 0x0000001e, 0x00050085, 0x00000011, 0x00000047,
        0x00000046, 0x00000021, 0x0004003d, 0x00000011, 0x00000048, 0x00000013, 0x00050085, 0x00000011,
        0x00000049, 0x00000048, 0x00000021, 0x00050081, 0x00000011, 0x0000004a, 0x00000047, 0x00000049,
        0x0003003e, 0x0000001e, 0x0000004a, 0x000200f9, 0x0000002d, 0x000200f8, 0x0000002d, 0x0004003d,
        0x00000018, 0x0000004b, 0x00000029, 0x00050080, 0x00000018, 0x0000004d, 0x0000004b, 0x0000004c,
        0x0003003e, 0x00000029, 0x0000004d, 0x000200f9, 0x0000002a, 0x000200f8, 0x0000002c, 0x0004003d,
        0x00000006, 0x0000004e, 0x00000008, 0x0004003d, 0x00000011, 0x0000004f, 0x00000013, 0x0004003d,
        0x00000011, 0x00000050, 0x0000001e, 0x00050081, 0x00000011, 0x00000051, 0x0000004f, 0x00000050,
        0x00060041, 0x0000001b, 0x00000052, 0x00000017, 0x00000019, 0x0000004e, 0x0003003e, 0x00000052,
        0x00000051, 0x000100fd, 0x00010038,
    ];

    /// Validated Vulkan 1.0 SPIR-V compute shader (`local_size_x = 64`):
    /// streams `vec4` read + write (32 B/thread) to measure device-local memory bandwidth.
    const BENCH_BANDWIDTH_SPIRV: &[u32] = &[
        0x07230203, 0x00010000, 0x0008000b, 0x0000002a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
        0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
        0x0006000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00060010, 0x00000004,
        0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00030003, 0x00000002, 0x000001c2, 0x00040005,
        0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000008, 0x00786469, 0x00080005, 0x0000000b,
        0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69, 0x00000044, 0x00030005, 0x00000013,
        0x00000076, 0x00030005, 0x00000015, 0x00667542, 0x00050006, 0x00000015, 0x00000000, 0x61746164,
        0x00000000, 0x00030005, 0x00000017, 0x00000000, 0x00040047, 0x0000000b, 0x0000000b, 0x0000001c,
        0x00040047, 0x00000014, 0x00000006, 0x00000010, 0x00030047, 0x00000015, 0x00000003, 0x00050048,
        0x00000015, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000017, 0x00000021, 0x00000000,
        0x00040047, 0x00000017, 0x00000022, 0x00000000, 0x00040047, 0x00000029, 0x0000000b, 0x00000019,
        0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020,
        0x00000000, 0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x00040017, 0x00000009, 0x00000006,
        0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b,
        0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d, 0x00000001,
        0x00000006, 0x00030016, 0x00000010, 0x00000020, 0x00040017, 0x00000011, 0x00000010, 0x00000004,
        0x00040020, 0x00000012, 0x00000007, 0x00000011, 0x0003001d, 0x00000014, 0x00000011, 0x0003001e,
        0x00000015, 0x00000014, 0x00040020, 0x00000016, 0x00000002, 0x00000015, 0x0004003b, 0x00000016,
        0x00000017, 0x00000002, 0x00040015, 0x00000018, 0x00000020, 0x00000001, 0x0004002b, 0x00000018,
        0x00000019, 0x00000000, 0x00040020, 0x0000001b, 0x00000002, 0x00000011, 0x0004002b, 0x00000010,
        0x00000020, 0x3f000000, 0x0007002c, 0x00000011, 0x00000021, 0x00000020, 0x00000020, 0x00000020,
        0x00000020, 0x0004002b, 0x00000010, 0x00000023, 0x3e800000, 0x0007002c, 0x00000011, 0x00000024,
        0x00000023, 0x00000023, 0x00000023, 0x00000023, 0x0004002b, 0x00000006, 0x00000027, 0x00000040,
        0x0004002b, 0x00000006, 0x00000028, 0x00000001, 0x0006002c, 0x00000009, 0x00000029, 0x00000027,
        0x00000028, 0x00000028, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
        0x00000005, 0x0004003b, 0x00000007, 0x00000008, 0x00000007, 0x0004003b, 0x00000012, 0x00000013,
        0x00000007, 0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006,
        0x0000000f, 0x0000000e, 0x0003003e, 0x00000008, 0x0000000f, 0x0004003d, 0x00000006, 0x0000001a,
        0x00000008, 0x00060041, 0x0000001b, 0x0000001c, 0x00000017, 0x00000019, 0x0000001a, 0x0004003d,
        0x00000011, 0x0000001d, 0x0000001c, 0x0003003e, 0x00000013, 0x0000001d, 0x0004003d, 0x00000006,
        0x0000001e, 0x00000008, 0x0004003d, 0x00000011, 0x0000001f, 0x00000013, 0x00050085, 0x00000011,
        0x00000022, 0x0000001f, 0x00000021, 0x00050081, 0x00000011, 0x00000025, 0x00000022, 0x00000024,
        0x00060041, 0x0000001b, 0x00000026, 0x00000017, 0x00000019, 0x0000001e, 0x0003003e, 0x00000026,
        0x00000025, 0x000100fd, 0x00010038,
    ];

    #[repr(C)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_application_name: *const c_char,
        application_version: u32,
        p_engine_name: *const c_char,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    #[repr(C, align(8))]
    struct VkPhysicalDevicePropertiesBuf {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        device_name: [u8; 256],
        _limits_and_sparse: [u8; 1024],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkQueueFamilyProperties {
        queue_flags: VkFlags,
        queue_count: u32,
        timestamp_valid_bits: u32,
        min_image_transfer_granularity: [u32; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkExtensionProperties {
        extension_name: [u8; 256],
        spec_version: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkMemoryType {
        property_flags: VkFlags,
        heap_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkMemoryHeap {
        size: u64,
        flags: VkFlags,
    }

    #[repr(C)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [VkMemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [VkMemoryHeap; 16],
    }

    #[repr(C)]
    struct VkDeviceQueueCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_family_index: u32,
        queue_count: u32,
        p_queue_priorities: *const f32,
    }

    #[repr(C)]
    struct VkDeviceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_create_info_count: u32,
        p_queue_create_infos: *const VkDeviceQueueCreateInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
        p_enabled_features: *const c_void,
    }

    #[repr(C)]
    struct VkBufferCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        size: u64,
        usage: VkFlags,
        sharing_mode: u32,
        queue_family_index_count: u32,
        p_queue_family_indices: *const u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct VkMemoryRequirements {
        size: u64,
        alignment: u64,
        memory_type_bits: u32,
    }

    #[repr(C)]
    struct VkMemoryAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        allocation_size: u64,
        memory_type_index: u32,
    }

    #[repr(C)]
    struct VkShaderModuleCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        code_size: usize,
        p_code: *const u32,
    }

    #[repr(C)]
    struct VkDescriptorSetLayoutBinding {
        binding: u32,
        descriptor_type: u32,
        descriptor_count: u32,
        stage_flags: VkFlags,
        p_immutable_samplers: *const VkNonDispatchable,
    }

    #[repr(C)]
    struct VkDescriptorSetLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        binding_count: u32,
        p_bindings: *const VkDescriptorSetLayoutBinding,
    }

    #[repr(C)]
    struct VkPipelineLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        set_layout_count: u32,
        p_set_layouts: *const VkNonDispatchable,
        push_constant_range_count: u32,
        p_push_constant_ranges: *const c_void,
    }

    #[repr(C)]
    struct VkPipelineShaderStageCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        stage: VkFlags,
        module: VkNonDispatchable,
        p_name: *const c_char,
        p_specialization_info: *const c_void,
    }

    #[repr(C)]
    struct VkComputePipelineCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        stage: VkPipelineShaderStageCreateInfo,
        layout: VkNonDispatchable,
        base_pipeline_handle: VkNonDispatchable,
        base_pipeline_index: i32,
    }

    #[repr(C)]
    struct VkDescriptorPoolSize {
        ty: u32,
        descriptor_count: u32,
    }

    #[repr(C)]
    struct VkDescriptorPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        max_sets: u32,
        pool_size_count: u32,
        p_pool_sizes: *const VkDescriptorPoolSize,
    }

    #[repr(C)]
    struct VkDescriptorSetAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        descriptor_pool: VkNonDispatchable,
        descriptor_set_count: u32,
        p_set_layouts: *const VkNonDispatchable,
    }

    #[repr(C)]
    struct VkDescriptorBufferInfo {
        buffer: VkNonDispatchable,
        offset: u64,
        range: u64,
    }

    #[repr(C)]
    struct VkWriteDescriptorSet {
        s_type: u32,
        p_next: *const c_void,
        dst_set: VkNonDispatchable,
        dst_binding: u32,
        dst_array_element: u32,
        descriptor_count: u32,
        descriptor_type: u32,
        p_image_info: *const c_void,
        p_buffer_info: *const VkDescriptorBufferInfo,
        p_texel_buffer_view: *const VkNonDispatchable,
    }

    #[repr(C)]
    struct VkCommandPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_family_index: u32,
    }

    #[repr(C)]
    struct VkCommandBufferAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        command_pool: VkNonDispatchable,
        level: u32,
        command_buffer_count: u32,
    }

    #[repr(C)]
    struct VkCommandBufferBeginInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        p_inheritance_info: *const c_void,
    }

    #[repr(C)]
    struct VkSubmitInfo {
        s_type: u32,
        p_next: *const c_void,
        wait_semaphore_count: u32,
        p_wait_semaphores: *const VkNonDispatchable,
        p_wait_dst_stage_mask: *const VkFlags,
        command_buffer_count: u32,
        p_command_buffers: *const VkHandle,
        signal_semaphore_count: u32,
        p_signal_semaphores: *const VkNonDispatchable,
    }

    type PfnVkGetInstanceProcAddr =
        unsafe extern "system" fn(VkHandle, *const c_char) -> PfnVoid;
    type PfnVkGetDeviceProcAddr =
        unsafe extern "system" fn(VkHandle, *const c_char) -> PfnVoid;
    type PfnVkCreateInstance =
        unsafe extern "system" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkHandle) -> VkResult;
    type PfnVkDestroyInstance = unsafe extern "system" fn(VkHandle, *const c_void);
    type PfnVkEnumeratePhysicalDevices =
        unsafe extern "system" fn(VkHandle, *mut u32, *mut VkHandle) -> VkResult;
    type PfnVkGetPhysicalDeviceProperties =
        unsafe extern "system" fn(VkHandle, *mut VkPhysicalDevicePropertiesBuf);
    type PfnVkGetPhysicalDeviceQueueFamilyProperties =
        unsafe extern "system" fn(VkHandle, *mut u32, *mut VkQueueFamilyProperties);
    type PfnVkGetPhysicalDeviceMemoryProperties =
        unsafe extern "system" fn(VkHandle, *mut VkPhysicalDeviceMemoryProperties);
    type PfnVkEnumerateDeviceExtensionProperties = unsafe extern "system" fn(
        VkHandle,
        *const c_char,
        *mut u32,
        *mut VkExtensionProperties,
    ) -> VkResult;
    type PfnVkCreateDevice = unsafe extern "system" fn(
        VkHandle,
        *const VkDeviceCreateInfo,
        *const c_void,
        *mut VkHandle,
    ) -> VkResult;
    type PfnVkDestroyDevice = unsafe extern "system" fn(VkHandle, *const c_void);
    type PfnVkGetDeviceQueue = unsafe extern "system" fn(VkHandle, u32, u32, *mut VkHandle);
    type PfnVkCreateBuffer = unsafe extern "system" fn(
        VkHandle,
        *const VkBufferCreateInfo,
        *const c_void,
        *mut VkNonDispatchable,
    ) -> VkResult;
    type PfnVkDestroyBuffer = unsafe extern "system" fn(VkHandle, VkNonDispatchable, *const c_void);
    type PfnVkGetBufferMemoryRequirements =
        unsafe extern "system" fn(VkHandle, VkNonDispatchable, *mut VkMemoryRequirements);
    type PfnVkAllocateMemory = unsafe extern "system" fn(
        VkHandle,
        *const VkMemoryAllocateInfo,
        *const c_void,
        *mut VkNonDispatchable,
    ) -> VkResult;
    type PfnVkFreeMemory = unsafe extern "system" fn(VkHandle, VkNonDispatchable, *const c_void);
    type PfnVkBindBufferMemory =
        unsafe extern "system" fn(VkHandle, VkNonDispatchable, VkNonDispatchable, u64) -> VkResult;
    type PfnVkCreateShaderModule = unsafe extern "system" fn(
        VkHandle,
        *const VkShaderModuleCreateInfo,
        *const c_void,
        *mut VkNonDispatchable,
    ) -> VkResult;
    type PfnVkDestroyShaderModule =
        unsafe extern "system" fn(VkHandle, VkNonDispatchable, *const c_void);
    type PfnVkCreateDescriptorSetLayout = unsafe extern "system" fn(
        VkHandle,
        *const VkDescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut VkNonDispatchable,
    ) -> VkResult;
    type PfnVkDestroyDescriptorSetLayout =
        unsafe extern "system" fn(VkHandle, VkNonDispatchable, *const c_void);
    type PfnVkCreatePipelineLayout = unsafe extern "system" fn(
        VkHandle,
        *const VkPipelineLayoutCreateInfo,
        *const c_void,
        *mut VkNonDispatchable,
    ) -> VkResult;
    type PfnVkDestroyPipelineLayout =
        unsafe extern "system" fn(VkHandle, VkNonDispatchable, *const c_void);
    type PfnVkCreateComputePipelines = unsafe extern "system" fn(
        VkHandle,
        VkNonDispatchable,
        u32,
        *const VkComputePipelineCreateInfo,
        *const c_void,
        *mut VkNonDispatchable,
    ) -> VkResult;
    type PfnVkDestroyPipeline =
        unsafe extern "system" fn(VkHandle, VkNonDispatchable, *const c_void);
    type PfnVkCreateDescriptorPool = unsafe extern "system" fn(
        VkHandle,
        *const VkDescriptorPoolCreateInfo,
        *const c_void,
        *mut VkNonDispatchable,
    ) -> VkResult;
    type PfnVkDestroyDescriptorPool =
        unsafe extern "system" fn(VkHandle, VkNonDispatchable, *const c_void);
    type PfnVkAllocateDescriptorSets = unsafe extern "system" fn(
        VkHandle,
        *const VkDescriptorSetAllocateInfo,
        *mut VkNonDispatchable,
    ) -> VkResult;
    type PfnVkUpdateDescriptorSets =
        unsafe extern "system" fn(VkHandle, u32, *const VkWriteDescriptorSet, u32, *const c_void);
    type PfnVkCreateCommandPool = unsafe extern "system" fn(
        VkHandle,
        *const VkCommandPoolCreateInfo,
        *const c_void,
        *mut VkNonDispatchable,
    ) -> VkResult;
    type PfnVkDestroyCommandPool =
        unsafe extern "system" fn(VkHandle, VkNonDispatchable, *const c_void);
    type PfnVkAllocateCommandBuffers = unsafe extern "system" fn(
        VkHandle,
        *const VkCommandBufferAllocateInfo,
        *mut VkHandle,
    ) -> VkResult;
    type PfnVkBeginCommandBuffer =
        unsafe extern "system" fn(VkHandle, *const VkCommandBufferBeginInfo) -> VkResult;
    type PfnVkEndCommandBuffer = unsafe extern "system" fn(VkHandle) -> VkResult;
    type PfnVkCmdBindPipeline = unsafe extern "system" fn(VkHandle, u32, VkNonDispatchable);
    type PfnVkCmdBindDescriptorSets = unsafe extern "system" fn(
        VkHandle,
        u32,
        VkNonDispatchable,
        u32,
        u32,
        *const VkNonDispatchable,
        u32,
        *const u32,
    );
    type PfnVkCmdDispatch = unsafe extern "system" fn(VkHandle, u32, u32, u32);
    type PfnVkQueueSubmit =
        unsafe extern "system" fn(VkHandle, u32, *const VkSubmitInfo, VkNonDispatchable) -> VkResult;
    type PfnVkQueueWaitIdle = unsafe extern "system" fn(VkHandle) -> VkResult;

    struct VulkanLib {
        handle: *mut c_void,
        get_instance_proc_addr: PfnVkGetInstanceProcAddr,
    }

    impl VulkanLib {
        #[cfg(unix)]
        fn open() -> Option<Self> {
            for lib_name in [c"libvulkan.so.1", c"libvulkan.so"] {
                // SAFETY: `lib_name` is a valid NUL-terminated C string; `dlopen` returns null on failure.
                let handle = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if handle.is_null() {
                    continue;
                }
                // SAFETY: `handle` is a valid open shared library handle and symbol name is NUL-terminated.
                let sym = unsafe { libc::dlsym(handle, c"vkGetInstanceProcAddr".as_ptr()) };
                if sym.is_null() {
                    // SAFETY: `handle` was successfully returned by `dlopen`.
                    unsafe { libc::dlclose(handle) };
                    continue;
                }
                // SAFETY: Vulkan loader exports `vkGetInstanceProcAddr` with this exact ABI signature.
                let get_instance_proc_addr: PfnVkGetInstanceProcAddr = unsafe { std::mem::transmute(sym) };
                return Some(Self {
                    handle,
                    get_instance_proc_addr,
                });
            }
            None
        }

        #[cfg(windows)]
        fn open() -> Option<Self> {
            use windows_sys::Win32::Foundation::FreeLibrary;
            use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
            // SAFETY: NUL-terminated ASCII DLL name.
            let handle = unsafe { LoadLibraryA(c"vulkan-1.dll".as_ptr().cast()) };
            if handle.is_null() {
                return None;
            }
            // SAFETY: `handle` is a valid loaded HMODULE and symbol name is NUL-terminated.
            let sym = unsafe {
                GetProcAddress(handle, c"vkGetInstanceProcAddr".as_ptr().cast())
            };
            let Some(sym_fn) = sym else {
                // SAFETY: `handle` was returned by `LoadLibraryA`.
                unsafe { FreeLibrary(handle) };
                return None;
            };
            // SAFETY: Vulkan loader exports `vkGetInstanceProcAddr` with this exact ABI signature.
            let get_instance_proc_addr: PfnVkGetInstanceProcAddr = unsafe { std::mem::transmute(sym_fn) };
            Some(Self {
                handle,
                get_instance_proc_addr,
            })
        }

        #[cfg(not(any(unix, windows)))]
        fn open() -> Option<Self> {
            None
        }

        unsafe fn load_instance_fn<T: Copy>(&self, instance: VkHandle, name: &CStr) -> Option<T> {
            // SAFETY: Caller supplies a valid `VkInstance` (or null for global commands) and NUL-terminated name.
            let pfn = unsafe { (self.get_instance_proc_addr)(instance, name.as_ptr()) }?;
            // SAFETY: Caller matches `T` to the Vulkan specification prototype for `name`.
            Some(unsafe { std::mem::transmute_copy(&pfn) })
        }
    }

    impl Drop for VulkanLib {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                #[cfg(unix)]
                // SAFETY: `self.handle` was returned by `dlopen` and has not been closed yet.
                unsafe {
                    libc::dlclose(self.handle);
                }
                #[cfg(windows)]
                // SAFETY: `self.handle` was returned by `LoadLibraryA` and has not been freed yet.
                unsafe {
                    windows_sys::Win32::Foundation::FreeLibrary(self.handle as _);
                }
            }
        }
    }

    unsafe fn load_device_fn<T: Copy>(
        get_device_proc_addr: PfnVkGetDeviceProcAddr,
        device: VkHandle,
        name: &CStr,
    ) -> Option<T> {
        // SAFETY: Caller supplies a live `VkDevice` and valid NUL-terminated Vulkan command name.
        let pfn = unsafe { get_device_proc_addr(device, name.as_ptr()) }?;
        // SAFETY: Caller matches `T` to the Vulkan specification prototype for `name`.
        Some(unsafe { std::mem::transmute_copy(&pfn) })
    }

    fn cstr_from_buf(buf: &[u8]) -> String {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..len]).into_owned()
    }

    struct InstanceGuard {
        instance: VkHandle,
        destroy: PfnVkDestroyInstance,
    }

    impl Drop for InstanceGuard {
        fn drop(&mut self) {
            if !self.instance.is_null() {
                // SAFETY: `self.instance` was created by `vkCreateInstance` and all child devices are already destroyed.
                unsafe { (self.destroy)(self.instance, ptr::null()) };
            }
        }
    }

    struct DeviceGuard {
        device: VkHandle,
        destroy_device: PfnVkDestroyDevice,
        cmd_pool: VkNonDispatchable,
        destroy_cmd_pool: PfnVkDestroyCommandPool,
        desc_pool: VkNonDispatchable,
        destroy_desc_pool: PfnVkDestroyDescriptorPool,
        pipe_compute: VkNonDispatchable,
        pipe_bw: VkNonDispatchable,
        destroy_pipeline: PfnVkDestroyPipeline,
        pipe_layout: VkNonDispatchable,
        destroy_pipe_layout: PfnVkDestroyPipelineLayout,
        desc_layout: VkNonDispatchable,
        destroy_desc_layout: PfnVkDestroyDescriptorSetLayout,
        shader_compute: VkNonDispatchable,
        shader_bw: VkNonDispatchable,
        destroy_shader: PfnVkDestroyShaderModule,
        buffer: VkNonDispatchable,
        destroy_buffer: PfnVkDestroyBuffer,
        memory: VkNonDispatchable,
        free_memory: PfnVkFreeMemory,
    }

    impl Drop for DeviceGuard {
        fn drop(&mut self) {
            // SAFETY: Destroy every created device child handle in reverse dependency order before `vkDestroyDevice`.
            unsafe {
                if self.cmd_pool != 0 {
                    (self.destroy_cmd_pool)(self.device, self.cmd_pool, ptr::null());
                }
                if self.desc_pool != 0 {
                    (self.destroy_desc_pool)(self.device, self.desc_pool, ptr::null());
                }
                if self.pipe_bw != 0 {
                    (self.destroy_pipeline)(self.device, self.pipe_bw, ptr::null());
                }
                if self.pipe_compute != 0 {
                    (self.destroy_pipeline)(self.device, self.pipe_compute, ptr::null());
                }
                if self.pipe_layout != 0 {
                    (self.destroy_pipe_layout)(self.device, self.pipe_layout, ptr::null());
                }
                if self.desc_layout != 0 {
                    (self.destroy_desc_layout)(self.device, self.desc_layout, ptr::null());
                }
                if self.shader_bw != 0 {
                    (self.destroy_shader)(self.device, self.shader_bw, ptr::null());
                }
                if self.shader_compute != 0 {
                    (self.destroy_shader)(self.device, self.shader_compute, ptr::null());
                }
                if self.buffer != 0 {
                    (self.destroy_buffer)(self.device, self.buffer, ptr::null());
                }
                if self.memory != 0 {
                    (self.free_memory)(self.device, self.memory, ptr::null());
                }
                if !self.device.is_null() {
                    (self.destroy_device)(self.device, ptr::null());
                }
            }
        }
    }

    pub(super) fn run_vulkan_probe(gpu_selector: Option<&str>) -> Option<MeasuredGpuProbe> {
        let lib = VulkanLib::open()?;

        // SAFETY: Loading global Vulkan 1.0 `vkCreateInstance` with exact spec signature.
        let create_instance: PfnVkCreateInstance =
            unsafe { lib.load_instance_fn(ptr::null_mut(), c"vkCreateInstance") }?;

        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: c"boxon-gpu-probe".as_ptr(),
            application_version: 1,
            p_engine_name: c"boxon".as_ptr(),
            engine_version: 1,
            api_version: VK_MAKE_VERSION_1_0,
        };
        let inst_ci = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut instance: VkHandle = ptr::null_mut();
        // SAFETY: `inst_ci` is a valid Vulkan 1.0 `VkInstanceCreateInfo`.
        if unsafe { create_instance(&inst_ci, ptr::null(), &mut instance) } != VK_SUCCESS
            || instance.is_null()
        {
            return None;
        }
        // SAFETY: Loading `vkDestroyInstance` for the live `instance`.
        let destroy_instance: PfnVkDestroyInstance =
            unsafe { lib.load_instance_fn(instance, c"vkDestroyInstance") }?;
        let _inst_guard = InstanceGuard {
            instance,
            destroy: destroy_instance,
        };

        // SAFETY: Loading core Vulkan 1.0 instance commands on the live `instance` with exact spec prototypes.
        let (
            enum_phys,
            get_props,
            get_qfam,
            get_mem_props,
            enum_exts,
            create_device,
            get_dev_proc,
        ): (
            PfnVkEnumeratePhysicalDevices,
            PfnVkGetPhysicalDeviceProperties,
            PfnVkGetPhysicalDeviceQueueFamilyProperties,
            PfnVkGetPhysicalDeviceMemoryProperties,
            PfnVkEnumerateDeviceExtensionProperties,
            PfnVkCreateDevice,
            PfnVkGetDeviceProcAddr,
        ) = unsafe {
            (
                lib.load_instance_fn(instance, c"vkEnumeratePhysicalDevices")?,
                lib.load_instance_fn(instance, c"vkGetPhysicalDeviceProperties")?,
                lib.load_instance_fn(instance, c"vkGetPhysicalDeviceQueueFamilyProperties")?,
                lib.load_instance_fn(instance, c"vkGetPhysicalDeviceMemoryProperties")?,
                lib.load_instance_fn(instance, c"vkEnumerateDeviceExtensionProperties")?,
                lib.load_instance_fn(instance, c"vkCreateDevice")?,
                lib.load_instance_fn(instance, c"vkGetDeviceProcAddr")?,
            )
        };

        let mut dev_count = 0u32;
        // SAFETY: Standard two-call Vulkan enumeration pattern.
        if unsafe { enum_phys(instance, &mut dev_count, ptr::null_mut()) } != VK_SUCCESS
            || dev_count == 0
        {
            return None;
        }
        let mut phys_devs = vec![ptr::null_mut(); dev_count as usize];
        // SAFETY: `phys_devs` has capacity `dev_count`.
        if unsafe { enum_phys(instance, &mut dev_count, phys_devs.as_mut_ptr()) } != VK_SUCCESS {
            return None;
        }
        phys_devs.truncate(dev_count as usize);

        let selector_norm = gpu_selector
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());

        let mut chosen: Option<(VkHandle, u32, bool, bool)> = None;
        let mut chosen_rank: u8 = 0;

        for phys in phys_devs {
            let mut qcount = 0u32;
            // SAFETY: Querying queue family count for valid physical device `phys`.
            unsafe { get_qfam(phys, &mut qcount, ptr::null_mut()) };
            if qcount == 0 {
                continue;
            }
            let mut qfams = vec![VkQueueFamilyProperties::default(); qcount as usize];
            // SAFETY: `qfams` has length `qcount`.
            unsafe { get_qfam(phys, &mut qcount, qfams.as_mut_ptr()) };
            let Some(qfam_idx) = qfams
                .iter()
                .position(|q| q.queue_count > 0 && (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            else {
                continue;
            };

            let mut props = VkPhysicalDevicePropertiesBuf {
                api_version: 0,
                driver_version: 0,
                vendor_id: 0,
                device_id: 0,
                device_type: 0,
                device_name: [0u8; 256],
                _limits_and_sparse: [0u8; 1024],
            };
            // SAFETY: `props` is aligned and larger than `VkPhysicalDeviceProperties`.
            unsafe { get_props(phys, &mut props) };
            let name_lower = cstr_from_buf(&props.device_name).to_ascii_lowercase();

            let rank = if let Some(ref sel) = selector_norm {
                if name_lower == *sel || name_lower.contains(sel.as_str()) {
                    3
                } else if props.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU {
                    2
                } else {
                    1
                }
            } else if props.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU {
                2
            } else {
                1
            };

            if rank > chosen_rank {
                let (rt_supported, vrs_supported) = query_rt_vrs(enum_exts, phys);
                chosen = Some((phys, qfam_idx as u32, rt_supported, vrs_supported));
                chosen_rank = rank;
            }
        }

        let (phys, qfam_idx, rt_supported, vrs_supported) = chosen?;

        let prio = 1.0f32;
        let qci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: qfam_idx,
            queue_count: 1,
            p_queue_priorities: &prio,
        };
        let dci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &qci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: ptr::null(),
        };
        let mut device: VkHandle = ptr::null_mut();
        // SAFETY: Creating a headless Vulkan 1.0 logical device with 1 compute queue.
        if unsafe { create_device(phys, &dci, ptr::null(), &mut device) } != VK_SUCCESS
            || device.is_null()
        {
            return None;
        }

        struct DeviceFns {
            destroy_device: PfnVkDestroyDevice,
            get_queue: PfnVkGetDeviceQueue,
            create_buffer: PfnVkCreateBuffer,
            destroy_buffer: PfnVkDestroyBuffer,
            get_buf_reqs: PfnVkGetBufferMemoryRequirements,
            alloc_mem: PfnVkAllocateMemory,
            free_mem: PfnVkFreeMemory,
            bind_buf_mem: PfnVkBindBufferMemory,
            create_shader: PfnVkCreateShaderModule,
            destroy_shader: PfnVkDestroyShaderModule,
            create_dsl: PfnVkCreateDescriptorSetLayout,
            destroy_dsl: PfnVkDestroyDescriptorSetLayout,
            create_pipe_layout: PfnVkCreatePipelineLayout,
            destroy_pipe_layout: PfnVkDestroyPipelineLayout,
            create_compute_pipes: PfnVkCreateComputePipelines,
            destroy_pipeline: PfnVkDestroyPipeline,
            create_desc_pool: PfnVkCreateDescriptorPool,
            destroy_desc_pool: PfnVkDestroyDescriptorPool,
            alloc_desc_sets: PfnVkAllocateDescriptorSets,
            update_desc_sets: PfnVkUpdateDescriptorSets,
            create_cmd_pool: PfnVkCreateCommandPool,
            destroy_cmd_pool: PfnVkDestroyCommandPool,
            alloc_cmd_bufs: PfnVkAllocateCommandBuffers,
            begin_cmd: PfnVkBeginCommandBuffer,
            end_cmd: PfnVkEndCommandBuffer,
            cmd_bind_pipe: PfnVkCmdBindPipeline,
            cmd_bind_desc: PfnVkCmdBindDescriptorSets,
            cmd_dispatch: PfnVkCmdDispatch,
            queue_submit: PfnVkQueueSubmit,
            queue_wait_idle: PfnVkQueueWaitIdle,
        }

        // SAFETY: Loading core Vulkan 1.0 device commands on the live `device` with exact spec prototypes.
        let fns = unsafe {
            DeviceFns {
                destroy_device: load_device_fn(get_dev_proc, device, c"vkDestroyDevice")?,
                get_queue: load_device_fn(get_dev_proc, device, c"vkGetDeviceQueue")?,
                create_buffer: load_device_fn(get_dev_proc, device, c"vkCreateBuffer")?,
                destroy_buffer: load_device_fn(get_dev_proc, device, c"vkDestroyBuffer")?,
                get_buf_reqs: load_device_fn(get_dev_proc, device, c"vkGetBufferMemoryRequirements")?,
                alloc_mem: load_device_fn(get_dev_proc, device, c"vkAllocateMemory")?,
                free_mem: load_device_fn(get_dev_proc, device, c"vkFreeMemory")?,
                bind_buf_mem: load_device_fn(get_dev_proc, device, c"vkBindBufferMemory")?,
                create_shader: load_device_fn(get_dev_proc, device, c"vkCreateShaderModule")?,
                destroy_shader: load_device_fn(get_dev_proc, device, c"vkDestroyShaderModule")?,
                create_dsl: load_device_fn(get_dev_proc, device, c"vkCreateDescriptorSetLayout")?,
                destroy_dsl: load_device_fn(get_dev_proc, device, c"vkDestroyDescriptorSetLayout")?,
                create_pipe_layout: load_device_fn(get_dev_proc, device, c"vkCreatePipelineLayout")?,
                destroy_pipe_layout: load_device_fn(get_dev_proc, device, c"vkDestroyPipelineLayout")?,
                create_compute_pipes: load_device_fn(get_dev_proc, device, c"vkCreateComputePipelines")?,
                destroy_pipeline: load_device_fn(get_dev_proc, device, c"vkDestroyPipeline")?,
                create_desc_pool: load_device_fn(get_dev_proc, device, c"vkCreateDescriptorPool")?,
                destroy_desc_pool: load_device_fn(get_dev_proc, device, c"vkDestroyDescriptorPool")?,
                alloc_desc_sets: load_device_fn(get_dev_proc, device, c"vkAllocateDescriptorSets")?,
                update_desc_sets: load_device_fn(get_dev_proc, device, c"vkUpdateDescriptorSets")?,
                create_cmd_pool: load_device_fn(get_dev_proc, device, c"vkCreateCommandPool")?,
                destroy_cmd_pool: load_device_fn(get_dev_proc, device, c"vkDestroyCommandPool")?,
                alloc_cmd_bufs: load_device_fn(get_dev_proc, device, c"vkAllocateCommandBuffers")?,
                begin_cmd: load_device_fn(get_dev_proc, device, c"vkBeginCommandBuffer")?,
                end_cmd: load_device_fn(get_dev_proc, device, c"vkEndCommandBuffer")?,
                cmd_bind_pipe: load_device_fn(get_dev_proc, device, c"vkCmdBindPipeline")?,
                cmd_bind_desc: load_device_fn(get_dev_proc, device, c"vkCmdBindDescriptorSets")?,
                cmd_dispatch: load_device_fn(get_dev_proc, device, c"vkCmdDispatch")?,
                queue_submit: load_device_fn(get_dev_proc, device, c"vkQueueSubmit")?,
                queue_wait_idle: load_device_fn(get_dev_proc, device, c"vkQueueWaitIdle")?,
            }
        };
        let DeviceFns {
            destroy_device,
            get_queue,
            create_buffer,
            destroy_buffer,
            get_buf_reqs,
            alloc_mem,
            free_mem,
            bind_buf_mem,
            create_shader,
            destroy_shader,
            create_dsl,
            destroy_dsl,
            create_pipe_layout,
            destroy_pipe_layout,
            create_compute_pipes,
            destroy_pipeline,
            create_desc_pool,
            destroy_desc_pool,
            alloc_desc_sets,
            update_desc_sets,
            create_cmd_pool,
            destroy_cmd_pool,
            alloc_cmd_bufs,
            begin_cmd,
            end_cmd,
            cmd_bind_pipe,
            cmd_bind_desc,
            cmd_dispatch,
            queue_submit,
            queue_wait_idle,
        } = fns;

        let mut g = DeviceGuard {
            device,
            destroy_device,
            cmd_pool: 0,
            destroy_cmd_pool,
            desc_pool: 0,
            destroy_desc_pool,
            pipe_compute: 0,
            pipe_bw: 0,
            destroy_pipeline,
            pipe_layout: 0,
            destroy_pipe_layout,
            desc_layout: 0,
            destroy_desc_layout: destroy_dsl,
            shader_compute: 0,
            shader_bw: 0,
            destroy_shader,
            buffer: 0,
            destroy_buffer,
            memory: 0,
            free_memory: free_mem,
        };

        let mut queue: VkHandle = ptr::null_mut();
        // SAFETY: Queue index 0 in `qfam_idx` was requested in `VkDeviceCreateInfo`.
        unsafe { get_queue(device, qfam_idx, 0, &mut queue) };
        if queue.is_null() {
            return None;
        }

        let buf_ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: BUF_BYTES,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        // SAFETY: Creating a 1 MiB storage buffer on `device`.
        if unsafe { create_buffer(device, &buf_ci, ptr::null(), &mut g.buffer) } != VK_SUCCESS {
            return None;
        }

        let mut mem_reqs = VkMemoryRequirements::default();
        // SAFETY: Querying memory requirements for live `g.buffer`.
        unsafe { get_buf_reqs(device, g.buffer, &mut mem_reqs) };
        let mut mem_props = VkPhysicalDeviceMemoryProperties {
            memory_type_count: 0,
            memory_types: [VkMemoryType::default(); 32],
            memory_heap_count: 0,
            memory_heaps: [VkMemoryHeap::default(); 16],
        };
        // SAFETY: Querying memory properties for valid `phys`.
        unsafe { get_mem_props(phys, &mut mem_props) };

        let count = (mem_props.memory_type_count as usize).min(32);
        let mem_type_idx = (0..count)
            .find(|&i| {
                (mem_reqs.memory_type_bits & (1u32 << i)) != 0
                    && (mem_props.memory_types[i].property_flags
                        & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                        != 0
            })
            .or_else(|| (0..count).find(|&i| (mem_reqs.memory_type_bits & (1u32 << i)) != 0))?
            as u32;

        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: mem_reqs.size,
            memory_type_index: mem_type_idx,
        };
        // SAFETY: Allocating compatible device memory for `g.buffer`.
        if unsafe { alloc_mem(device, &alloc_info, ptr::null(), &mut g.memory) } != VK_SUCCESS {
            return None;
        }
        // SAFETY: Binding allocated memory at offset 0 to `g.buffer`.
        if unsafe { bind_buf_mem(device, g.buffer, g.memory, 0) } != VK_SUCCESS {
            return None;
        }

        g.shader_compute = create_shader_mod(create_shader, device, BENCH_COMPUTE_SPIRV)?;
        g.shader_bw = create_shader_mod(create_shader, device, BENCH_BANDWIDTH_SPIRV)?;

        let binding = VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: ptr::null(),
        };
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 1,
            p_bindings: &binding,
        };
        // SAFETY: Valid single-binding storage buffer descriptor set layout.
        if unsafe { create_dsl(device, &dsl_ci, ptr::null(), &mut g.desc_layout) } != VK_SUCCESS {
            return None;
        }

        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &g.desc_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        // SAFETY: Valid single-set pipeline layout.
        if unsafe { create_pipe_layout(device, &pl_ci, ptr::null(), &mut g.pipe_layout) }
            != VK_SUCCESS
        {
            return None;
        }

        g.pipe_compute =
            create_compute_pipe(create_compute_pipes, device, g.shader_compute, g.pipe_layout)?;
        g.pipe_bw =
            create_compute_pipe(create_compute_pipes, device, g.shader_bw, g.pipe_layout)?;

        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
        };
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        // SAFETY: Valid single-set descriptor pool.
        if unsafe { create_desc_pool(device, &dp_ci, ptr::null(), &mut g.desc_pool) } != VK_SUCCESS
        {
            return None;
        }

        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: g.desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &g.desc_layout,
        };
        let mut desc_set: VkNonDispatchable = 0;
        // SAFETY: Allocating 1 descriptor set from `g.desc_pool`.
        if unsafe { alloc_desc_sets(device, &ds_ai, &mut desc_set) } != VK_SUCCESS {
            return None;
        }

        let buf_info = VkDescriptorBufferInfo {
            buffer: g.buffer,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let write_ds = VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: desc_set,
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            p_image_info: ptr::null(),
            p_buffer_info: &buf_info,
            p_texel_buffer_view: ptr::null(),
        };
        // SAFETY: Writing live `g.buffer` binding to `desc_set`.
        unsafe { update_desc_sets(device, 1, &write_ds, 0, ptr::null()) };

        let cp_ci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: qfam_idx,
        };
        // SAFETY: Creating command pool for compute queue family `qfam_idx`.
        if unsafe { create_cmd_pool(device, &cp_ci, ptr::null(), &mut g.cmd_pool) } != VK_SUCCESS {
            return None;
        }

        let cb_ai = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: g.cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 2,
        };
        let mut cmd_bufs = [ptr::null_mut(); 2];
        // SAFETY: Allocating 2 primary command buffers (compute + bandwidth) from `g.cmd_pool`.
        if unsafe { alloc_cmd_bufs(device, &cb_ai, cmd_bufs.as_mut_ptr()) } != VK_SUCCESS {
            return None;
        }

        record_burst(
            cmd_bufs[0],
            g.pipe_compute,
            g.pipe_layout,
            desc_set,
            begin_cmd,
            end_cmd,
            cmd_bind_pipe,
            cmd_bind_desc,
            cmd_dispatch,
        )?;
        record_burst(
            cmd_bufs[1],
            g.pipe_bw,
            g.pipe_layout,
            desc_set,
            begin_cmd,
            end_cmd,
            cmd_bind_pipe,
            cmd_bind_desc,
            cmd_dispatch,
        )?;

        let (compute_submits, compute_secs) =
            run_timed_burst(queue, cmd_bufs[0], queue_submit, queue_wait_idle)?;
        let (bw_submits, bw_secs) =
            run_timed_burst(queue, cmd_bufs[1], queue_submit, queue_wait_idle)?;

        // SAFETY: Ensure queue is idle before `DeviceGuard::drop` destroys resources.
        let _ = unsafe { queue_wait_idle(queue) };

        let total_flops =
            (compute_submits as f64) * (DISPATCHES_PER_SUBMIT as f64) * (INVOCATIONS as f64) * FLOPS_PER_INVOCATION;
        let total_bytes =
            (bw_submits as f64) * (DISPATCHES_PER_SUBMIT as f64) * (INVOCATIONS as f64) * BYTES_PER_INVOCATION;

        Some(MeasuredGpuProbe {
            compute_gflops: (total_flops / compute_secs / 1e9 * 10.0).round() / 10.0,
            bandwidth_gbps: (total_bytes / bw_secs / 1e9 * 10.0).round() / 10.0,
            rt_supported,
            vrs_supported,
            measured: true,
            elapsed_ms: 0,
        })
    }

    fn query_rt_vrs(
        enum_exts: PfnVkEnumerateDeviceExtensionProperties,
        phys: VkHandle,
    ) -> (bool, bool) {
        let mut count = 0u32;
        // SAFETY: Standard two-call Vulkan extension enumeration on valid `phys`.
        if unsafe { enum_exts(phys, ptr::null(), &mut count, ptr::null_mut()) } != VK_SUCCESS
            || count == 0
        {
            return (false, false);
        }
        let mut exts = vec![
            VkExtensionProperties {
                extension_name: [0u8; 256],
                spec_version: 0,
            };
            count as usize
        ];
        // SAFETY: `exts` has length `count`.
        if unsafe { enum_exts(phys, ptr::null(), &mut count, exts.as_mut_ptr()) } != VK_SUCCESS {
            return (false, false);
        }
        let mut has_accel = false;
        let mut has_rt = false;
        let mut has_vrs = false;
        for ext in &exts[..(count as usize).min(exts.len())] {
            let name = cstr_from_buf(&ext.extension_name);
            match name.as_str() {
                "VK_KHR_acceleration_structure" => has_accel = true,
                "VK_KHR_ray_tracing_pipeline" | "VK_KHR_ray_query" => has_rt = true,
                "VK_KHR_fragment_shading_rate" => has_vrs = true,
                _ => {}
            }
        }
        (has_accel && has_rt, has_vrs)
    }

    fn create_shader_mod(
        create_shader: PfnVkCreateShaderModule,
        device: VkHandle,
        words: &[u32],
    ) -> Option<VkNonDispatchable> {
        let ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: std::mem::size_of_val(words),
            p_code: words.as_ptr(),
        };
        let mut module: VkNonDispatchable = 0;
        // SAFETY: `words` is a validated Vulkan 1.0 SPIR-V word slice with `code_size = 4 * words.len()`.
        if unsafe { create_shader(device, &ci, ptr::null(), &mut module) } == VK_SUCCESS
            && module != 0
        {
            Some(module)
        } else {
            None
        }
    }

    fn create_compute_pipe(
        create_compute_pipes: PfnVkCreateComputePipelines,
        device: VkHandle,
        module: VkNonDispatchable,
        layout: VkNonDispatchable,
    ) -> Option<VkNonDispatchable> {
        let ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module,
                p_name: c"main".as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipe: VkNonDispatchable = 0;
        // SAFETY: `ci` references live shader module `module` and pipeline layout `layout`.
        if unsafe { create_compute_pipes(device, 0, 1, &ci, ptr::null(), &mut pipe) } == VK_SUCCESS
            && pipe != 0
        {
            Some(pipe)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_burst(
        cmd: VkHandle,
        pipeline: VkNonDispatchable,
        layout: VkNonDispatchable,
        desc_set: VkNonDispatchable,
        begin_cmd: PfnVkBeginCommandBuffer,
        end_cmd: PfnVkEndCommandBuffer,
        cmd_bind_pipe: PfnVkCmdBindPipeline,
        cmd_bind_desc: PfnVkCmdBindDescriptorSets,
        cmd_dispatch: PfnVkCmdDispatch,
    ) -> Option<()> {
        let bi = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_inheritance_info: ptr::null(),
        };
        // SAFETY: Recording valid compute bind + dispatch commands into `cmd`.
        unsafe {
            if begin_cmd(cmd, &bi) != VK_SUCCESS {
                return None;
            }
            cmd_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            cmd_bind_desc(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                layout,
                0,
                1,
                &desc_set,
                0,
                ptr::null(),
            );
            for _ in 0..DISPATCHES_PER_SUBMIT {
                cmd_dispatch(cmd, WORKGROUPS, 1, 1);
            }
            if end_cmd(cmd) != VK_SUCCESS {
                return None;
            }
        }
        Some(())
    }

    fn run_timed_burst(
        queue: VkHandle,
        cmd: VkHandle,
        queue_submit: PfnVkQueueSubmit,
        queue_wait_idle: PfnVkQueueWaitIdle,
    ) -> Option<(u32, f64)> {
        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        // Warmup submit to wake GPU clocks and JIT caches.
        // SAFETY: `cmd` is recorded and valid for submission to `queue`.
        unsafe {
            if queue_submit(queue, 1, &submit, 0) != VK_SUCCESS {
                return None;
            }
            if queue_wait_idle(queue) != VK_SUCCESS {
                return None;
            }
        }

        let target = Duration::from_millis(80);
        let hard_cap = Duration::from_millis(120);
        let start = Instant::now();
        let mut submits = 0u32;
        while submits < 2048 {
            // SAFETY: Re-submitting immutable recorded `cmd` after previous `vkQueueWaitIdle`.
            unsafe {
                if queue_submit(queue, 1, &submit, 0) != VK_SUCCESS {
                    return None;
                }
                if queue_wait_idle(queue) != VK_SUCCESS {
                    return None;
                }
            }
            submits += 1;
            let elapsed = start.elapsed();
            if elapsed >= target || elapsed >= hard_cap {
                break;
            }
        }
        let secs = start.elapsed().as_secs_f64();
        if submits == 0 || !secs.is_finite() || secs <= 0.0 {
            return None;
        }
        Some((submits, secs))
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
        // Fixed VRAM tier inversion (#339): iGPU / < 6 GB stays at safe 0.67x, never above 8 GB dGPU.
        assert!((low.config.render_scale - 0.67).abs() < 0.001);
        assert_eq!(low.config.shadow_scale, "half");
        assert_eq!(low.config.mip_drop, 1);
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
            },
            MeasuredGpuProbe {
                compute_gflops: 12_000.0,
                bandwidth_gbps: 320.0,
                rt_supported: true,
                vrs_supported: true,
                measured: true,
                elapsed_ms: 170,
            },
            MeasuredGpuProbe {
                compute_gflops: 26_000.0,
                bandwidth_gbps: 680.0,
                rt_supported: true,
                vrs_supported: true,
                measured: true,
                elapsed_ms: 170,
            },
        ];

        let quality_rank = |cfg: &crate::config::GlobalConfig| -> (u8, i32, u8, i8, u32) {
            let prof = if cfg.console_profile == "series-x" { 1 } else { 0 };
            let scale_bp = (cfg.render_scale * 1000.0).round() as i32;
            let shadow = if cfg.shadow_scale == "native" { 1 } else { 0 };
            let mip = -(cfg.mip_drop as i8);
            (prof, scale_bp, shadow, mip, cfg.refresh_mb)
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
    fn linux_x11_display_preflight_check_372() {
        assert!(x11_display_check_from_env(None, false).is_none());

        let missing = x11_display_check_from_env(None, true).expect("missing display");
        assert!(!missing.ok);
        assert!(missing.why.contains("XWayland"));

        let present = x11_display_check_from_env(Some(":0"), true).expect("present display");
        assert!(present.ok);
    }
}
