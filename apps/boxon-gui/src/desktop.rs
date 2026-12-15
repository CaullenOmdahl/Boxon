//! Cross-platform desktop helpers (native folder/file pickers and file-manager launchers)
//! using built-in OS tools without external crate dependencies.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Win32 process creation flag `CREATE_NO_WINDOW` (`0x0800_0000`): suppresses console-window
/// allocation for console-subsystem children while preserving `Stdio::piped()` handles and
/// Win32 GUI windows (`#522`).
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Marks `cmd` headless (`CREATE_NO_WINDOW`) on Windows so GUI-spawned console tools
/// (`vk-store.exe`, `boxon.exe`, `powershell`, `explorer`, `rundll32`) never flash or leave
/// blank `conhost.exe` / Windows Terminal windows behind. No-op on Unix.
///
/// // INVARIANT (#522): Coupled with `vkback::shader::no_window_command`: suppressing
/// // `vk-store.exe`'s console without also setting `CREATE_NO_WINDOW` on its child
/// // `translate-dir.exe` / `dxil-probe.exe` / `rect-gs.exe` spawns would cause per-shader
/// // console flashes across the desktop.
pub(crate) fn apply_no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

/// Opens a native OS folder selection dialog, returning `None` if cancelled or unavailable.
pub fn pick_folder(title: &str, start_dir: Option<&Path>) -> Option<PathBuf> {
    pick_native(true, title, start_dir)
}

/// Opens a native OS file selection dialog, returning `None` if cancelled or unavailable.
pub fn pick_file(title: &str, start_dir: Option<&Path>) -> Option<PathBuf> {
    pick_native(false, title, start_dir)
}

/// Opens an existing file or folder in the user's system file manager.
pub fn open_in_file_manager(path: &Path) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err("No folder path is set yet.".to_owned());
    }
    if !path.exists() {
        return Err(format!("Folder does not exist yet: {}", path.display()));
    }
    let target = if path.is_file() {
        path.parent().unwrap_or(path)
    } else {
        path
    };

    #[cfg(target_os = "linux")]
    let mut cmd = {
        let mut c = Command::new("xdg-open");
        c.arg(target);
        c
    };

    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = Command::new("explorer");
        c.arg(target);
        apply_no_window(&mut c);
        c
    };

    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = Command::new("open");
        c.arg(target);
        c
    };

    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    return Err(format!(
        "Opening folders is not supported on this platform ({}).",
        target.display()
    ));

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    cmd.spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not open {}: {e}", target.display()))
}

/// Builds the Windows URL-opener command spec without invoking `cmd.exe`, so `&` and other
/// query-string metacharacters in pre-filled GitHub issue URLs are never split by the shell.
#[cfg(any(target_os = "windows", test))]
fn windows_open_url_spec(url: &str) -> (&'static str, Vec<String>) {
    // INVARIANT (#378): never route URLs through `cmd /C start`, which splits on unquoted `&`
    // and drops query parameters such as `&body=...` on GitHub issue drafts.
    ("rundll32", vec!["url.dll,FileProtocolHandler".to_owned(), url.to_owned()])
}

/// Validates that `url` is a clean `https://` URL and opens it in the user's browser.
pub fn open_external_url(url: &str) -> Result<(), String> {
    let clean = url.trim();
    if clean.is_empty()
        || !clean.starts_with("https://")
        || clean.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err("Only valid https:// URLs can be opened externally.".to_owned());
    }

    #[cfg(target_os = "linux")]
    let mut cmd = {
        let mut c = Command::new("xdg-open");
        c.arg(clean);
        c
    };

    #[cfg(target_os = "windows")]
    let mut cmd = {
        let (prog, args) = windows_open_url_spec(clean);
        let mut c = Command::new(prog);
        c.args(args);
        apply_no_window(&mut c);
        c
    };

    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = Command::new("open");
        c.arg(clean);
        c
    };

    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    return Err("Opening external links is not supported on this platform.".to_owned());

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    cmd.spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not open URL: {e}"))
}

#[cfg(target_os = "linux")]
fn pick_native(is_dir: bool, title: &str, start_dir: Option<&Path>) -> Option<PathBuf> {
    pick_native_with_bins(
        std::ffi::OsStr::new("zenity"),
        std::ffi::OsStr::new("kdialog"),
        is_dir,
        title,
        start_dir,
    )
}

// INVARIANT (#384): Zenity exit code 1 means the user explicitly cancelled or closed the dialog;
// return `None` immediately instead of falling back to `kdialog` and popping up a second picker.
#[cfg(target_os = "linux")]
fn pick_native_with_bins(
    zenity_bin: &std::ffi::OsStr,
    kdialog_bin: &std::ffi::OsStr,
    is_dir: bool,
    title: &str,
    start_dir: Option<&Path>,
) -> Option<PathBuf> {
    let mut zenity = Command::new(zenity_bin);
    zenity.arg("--file-selection").arg("--title").arg(title);
    if is_dir {
        zenity.arg("--directory");
    }
    if let Some(dir) = start_dir.filter(|p| p.exists()) {
        let mut formatted = dir.display().to_string();
        if dir.is_dir() && !formatted.ends_with('/') {
            formatted.push('/');
        }
        zenity.arg("--filename").arg(formatted);
    }
    match zenity.output() {
        Ok(out) if out.status.success() => {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            return (!s.is_empty()).then(|| PathBuf::from(s));
        }
        Ok(out) if out.status.code() == Some(1) => return None,
        Ok(_) | Err(_) => {}
    }

    let mut kdialog = Command::new(kdialog_bin);
    kdialog.arg("--title").arg(title);
    if is_dir {
        kdialog.arg("--getexistingdirectory");
    } else {
        kdialog.arg("--getopenfilename");
    }
    if let Some(dir) = start_dir.filter(|p| p.exists()) {
        kdialog.arg(dir);
    }
    if let Ok(out) = kdialog.output()
        && out.status.success()
    {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !s.is_empty() {
            return Some(PathBuf::from(s));
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn pick_native(is_dir: bool, title: &str, start_dir: Option<&Path>) -> Option<PathBuf> {
    let script = if is_dir {
        "Add-Type -AssemblyName System.Windows.Forms; \
         $d = New-Object System.Windows.Forms.FolderBrowserDialog; \
         $d.Description = $env:BOXON_PICKER_TITLE; \
         if ($env:BOXON_PICKER_START -and (Test-Path $env:BOXON_PICKER_START)) { $d.SelectedPath = $env:BOXON_PICKER_START }; \
         if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Out.Write($d.SelectedPath) }"
    } else {
        "Add-Type -AssemblyName System.Windows.Forms; \
         $d = New-Object System.Windows.Forms.OpenFileDialog; \
         $d.Title = $env:BOXON_PICKER_TITLE; \
         if ($env:BOXON_PICKER_START -and (Test-Path $env:BOXON_PICKER_START)) { $d.InitialDirectory = $env:BOXON_PICKER_START }; \
         if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Out.Write($d.FileName) }"
    };

    let mut cmd = Command::new("powershell");
    cmd.args(["-NoProfile", "-STA", "-Command", script])
        .env("BOXON_PICKER_TITLE", title);
    apply_no_window(&mut cmd);
    if let Some(dir) = start_dir {
        cmd.env("BOXON_PICKER_START", dir);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!s.is_empty()).then(|| PathBuf::from(s))
}

#[cfg(target_os = "macos")]
fn pick_native(is_dir: bool, title: &str, start_dir: Option<&Path>) -> Option<PathBuf> {
    let verb = if is_dir { "choose folder" } else { "choose file" };
    let script = format!(
        "POSIX path of ({verb} with prompt \"{}\"{})",
        title.replace('"', "\\\""),
        start_dir
            .filter(|d| d.exists())
            .map(|d| format!(
                " default location POSIX file \"{}\"",
                d.display().to_string().replace('"', "\\\"")
            ))
            .unwrap_or_default()
    );
    let out = Command::new("osascript")
        .args(["-e", &script])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!s.is_empty()).then(|| PathBuf::from(s))
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
fn pick_native(_is_dir: bool, _title: &str, _start_dir: Option<&Path>) -> Option<PathBuf> {
    None
}

/// Replaces any occurrence of the active user's home directory path with `~` before sharing.
pub fn sanitize_home_in_text(text: &str, home_dir: Option<&str>) -> String {
    let Some(home) = home_dir.map(str::trim).filter(|s| !s.is_empty()) else {
        return text.to_owned();
    };
    let clean_home = home.trim_end_matches(['/', '\\']);
    if clean_home.is_empty() {
        return text.to_owned();
    }
    text.replace(clean_home, "~")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_in_file_manager_rejects_empty_or_missing_paths() {
        let err_empty = open_in_file_manager(Path::new("")).expect_err("empty path should fail");
        assert!(err_empty.contains("No folder path"));

        let missing = Path::new("/nonexistent-boxon-desktop-test-dir-12345");
        let err_missing = open_in_file_manager(missing).expect_err("missing path should fail");
        assert!(err_missing.contains("does not exist"));
    }

    #[test]
    fn diagnostics_report_sanitizes_home_directory() {
        let raw = "OS: linux\nLibrary: /home/exampleuser/Games/Library\nSaves: /home/exampleuser/.local/share/boxon/saves";
        let sanitized = sanitize_home_in_text(raw, Some("/home/exampleuser/"));
        assert!(!sanitized.contains("exampleuser"));
        assert!(sanitized.contains("~/Games/Library"));
        assert!(sanitized.contains("~/.local/share/boxon/saves"));
    }

    #[test]
    fn open_external_url_rejects_non_https_and_control_chars() {
        for bad in [
            "",
            "http://example.com",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "https://example.com/with space",
            "https://example.com/\necho bad",
        ] {
            assert!(open_external_url(bad).is_err(), "expected rejection for {bad:?}");
        }
    }

    #[test]
    fn windows_open_url_preserves_ampersands_without_cmd_shell_378() {
        let url = "https://github.com/CaullenOmdahl/Boxon/issues/new?title=Crash+report&body=Steps+to+reproduce&labels=bug";
        let (prog, args) = windows_open_url_spec(url);
        assert_eq!(prog, "rundll32", "must bypass cmd.exe so & is not treated as a command separator");
        assert_eq!(args, vec!["url.dll,FileProtocolHandler", url]);
        assert!(args[1].contains("&body=Steps+to+reproduce&labels=bug"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_zenity_cancel_does_not_open_kdialog_fallback_384() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let write_script = |name: &str, body: &str| {
            let p = dir.path().join(name);
            std::fs::write(&p, body).unwrap();
            let mut perms = std::fs::metadata(&p).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&p, perms).unwrap();
            p
        };

        let kdialog_marker = dir.path().join("kdialog-invoked");
        let fake_kdialog = write_script(
            "kdialog",
            &format!(
                "#!/bin/sh\ntouch \"{}\"\nprintf '/tmp/from-kdialog\\n'\nexit 0\n",
                kdialog_marker.display()
            ),
        );

        // 1. Zenity exit code 1 (Cancel) -> return None and never spawn kdialog.
        let fake_zenity_cancel = write_script("zenity-cancel", "#!/bin/sh\nexit 1\n");
        let picked = pick_native_with_bins(
            fake_zenity_cancel.as_os_str(),
            fake_kdialog.as_os_str(),
            true,
            "Choose folder",
            None,
        );
        assert_eq!(picked, None, "zenity Cancel must return None");
        assert!(
            !kdialog_marker.exists(),
            "zenity Cancel (exit 1) must not fall back to kdialog"
        );

        // 2. Zenity missing (ENOENT) -> fall back to kdialog.
        let missing_zenity = dir.path().join("no-such-zenity");
        let picked_fallback = pick_native_with_bins(
            missing_zenity.as_os_str(),
            fake_kdialog.as_os_str(),
            true,
            "Choose folder",
            None,
        );
        assert_eq!(picked_fallback, Some(PathBuf::from("/tmp/from-kdialog")));
        assert!(kdialog_marker.exists());

        // 3. Zenity exit code 255 (error, not Cancel) -> fall back to kdialog.
        std::fs::remove_file(&kdialog_marker).unwrap();
        let fake_zenity_err = write_script("zenity-err", "#!/bin/sh\nexit 255\n");
        let picked_err_fallback = pick_native_with_bins(
            fake_zenity_err.as_os_str(),
            fake_kdialog.as_os_str(),
            false,
            "Choose file",
            None,
        );
        assert_eq!(picked_err_fallback, Some(PathBuf::from("/tmp/from-kdialog")));
        assert!(kdialog_marker.exists());
    }

    #[test]
    fn apply_no_window_preserves_piped_stdout_and_gui_spawns_522() {
        #[cfg(unix)]
        let mut cmd = {
            let mut c = Command::new("sh");
            c.args(["-c", "printf 'headless-ok'"]);
            c
        };
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("cmd");
            c.args(["/C", "echo headless-ok"]);
            c
        };
        apply_no_window(&mut cmd);
        let out = cmd.output().expect("spawn test command");
        assert!(out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("headless-ok"),
            "apply_no_window must preserve piped stdout"
        );

        // Source-level regression guard (#522): ensure Windows GUI child spawns route through
        // `apply_no_window` so `vk-store.exe` and `boxon.exe` never allocate console windows.
        let runner_src = include_str!("runner.rs");
        assert!(
            runner_src.contains("crate::desktop::apply_no_window(&mut cmd)"),
            "runner.rs::run_isolated_child_streaming must apply CREATE_NO_WINDOW (#522)"
        );
        let gpu_src = include_str!("gpu.rs");
        assert!(
            gpu_src.contains("crate::desktop::apply_no_window(&mut cmd)"),
            "gpu.rs::query_gpus must apply CREATE_NO_WINDOW (#522)"
        );
    }
}
