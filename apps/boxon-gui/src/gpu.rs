//! GPU discovery (`boxon config --gpu-json` + sysfs fallback) and Rev 3 setup health checks.

use std::path::Path;
use std::process::Command;

use crate::runner::RuntimeProbe;

/// One graphics adapter reported to the launcher UI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedGpu {
    pub name: String,
    pub kind: String,
    pub selector: String,
    pub usable: bool,
    pub detail: String,
}

/// One setup health check powering the sidebar status pill and Problems view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetupHealthCheck {
    pub id: String,
    pub label: String,
    pub ok: bool,
    pub why: String,
    pub steps: Vec<String>,
}

/// Aggregated hardware and runtime health snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareReport {
    pub gpus: Vec<DetectedGpu>,
    pub selected_gpu: Option<String>,
    pub checks: Vec<SetupHealthCheck>,
}

impl HardwareReport {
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

/// Detects available graphics adapters and evaluates setup readiness without panicking.
pub fn detect_hardware(
    runtime_override: Option<&Path>,
    wine_override: Option<&Path>,
    library_root: &Path,
    data_dir: &Path,
) -> HardwareReport {
    let runtime_res = RuntimeProbe::find_runtime(runtime_override, wine_override);
    let gpus = query_gpus(runtime_res.as_ref().ok().map(|r| r.boxon_bin.as_path()));
    let usable_gpu = gpus.iter().any(|g| g.usable);
    let selected_gpu = gpus.iter().find(|g| g.usable).map(|g| g.selector.clone());

    let mut checks = Vec::new();
    checks.push(if usable_gpu {
        SetupHealthCheck {
            id: "graphics".to_owned(),
            label: "Graphics adapter".to_owned(),
            ok: true,
            why: format!("{} is available.", gpus[0].name),
            steps: Vec::new(),
        }
    } else {
        SetupHealthCheck {
            id: "graphics".to_owned(),
            label: "Graphics adapter".to_owned(),
            ok: false,
            why: "No Vulkan 1.3 capable graphics card was reported.".to_owned(),
            steps: vec![
                "Install or update Mesa RADV / AMD, Intel, or NVIDIA Vulkan 1.3 drivers."
                    .to_owned(),
                "Reconnect your external GPU if one was detached, then click Detect graphics again."
                    .to_owned(),
            ],
        }
    });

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
        Ok(rt) => SetupHealthCheck {
            id: "runtime".to_owned(),
            label: "Boxon runtime & runner".to_owned(),
            ok: true,
            why: format!("Found runtime at {}.", rt.boxon_bin.display()),
            steps: Vec::new(),
        },
        Err(e) => SetupHealthCheck {
            id: "runtime".to_owned(),
            label: "Boxon runtime & runner".to_owned(),
            ok: false,
            why: e.to_string(),
            steps: vec![
                "Ensure `boxon` (or `boxon.exe`) is in PATH or set its path in Settings."
                    .to_owned(),
                "On Linux running Windows binaries, install Wine or Proton and configure its runner path."
                    .to_owned(),
            ],
        },
    });

    HardwareReport {
        gpus,
        selected_gpu,
        checks,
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

fn query_gpus(boxon_bin: Option<&Path>) -> Vec<DetectedGpu> {
    if let Some(bin) = boxon_bin
        && let Ok(out) = Command::new(bin).args(["config", "--gpu-json"]).output()
        && out.status.success()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        let parsed = parse_gpu_json_minimal(&text);
        if !parsed.is_empty() {
            return parsed;
        }
    }

    #[cfg(target_os = "linux")]
    {
        let sysfs = probe_linux_drm_sysfs();
        if !sysfs.is_empty() {
            return sysfs;
        }
    }

    vec![DetectedGpu {
        name: "System Vulkan Adapter (Auto)".to_owned(),
        kind: "Auto".to_owned(),
        selector: String::new(),
        usable: true,
        detail: "Managed automatically by Boxon (`BOXON_GPU` unset).".to_owned(),
    }]
}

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
        out.push(DetectedGpu {
            name: name.clone(),
            kind,
            selector,
            usable,
            detail: "Reported by Boxon GPU enumerator".to_owned(),
        });
    }
    out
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
            usable: true,
            detail: if slot.is_empty() {
                "PCI adapter detected".to_owned()
            } else {
                format!("PCI slot {slot}")
            },
        });
    }
    seen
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
    }
}
