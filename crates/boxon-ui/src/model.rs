//! Default row models for the Tune, System and Overlay surfaces (#339).
//!
//! Ownership: these builders define the *shape* of every settings row the Pit wall UI renders
//! (ids, labels, consequence lines, disabled reasons). `boxon-gui` calls them, overwrites values from
//! its live config, and republishes through `AppState` / `OverlayState`. Row ids are the contract for
//! `AppState.activate(id)` / `step(id, delta)` / `hold-confirmed(id)`.

use slint::{ModelRc, SharedString, VecModel};

use crate::{SettingItem, SettingKind, SettingSection, StatusTone};

fn base(id: &str, label: &str, consequence: &str, kind: SettingKind) -> SettingItem {
    SettingItem {
        id: id.into(),
        label: label.into(),
        consequence: consequence.into(),
        kind,
        value_label: SharedString::default(),
        index: 0,
        count: 0,
        checked: false,
        disabled: false,
        disabled_reason: SharedString::default(),
        action_label: SharedString::default(),
        tone: StatusTone::None,
    }
}

/// A `‹ value ›` selector row.
#[must_use]
pub fn selector(
    id: &str,
    label: &str,
    consequence: &str,
    options: &[&str],
    index: usize,
) -> SettingItem {
    let index = index.min(options.len().saturating_sub(1));
    let mut item = base(id, label, consequence, SettingKind::Selector);
    item.value_label = options.get(index).copied().unwrap_or_default().into();
    item.index = i32::try_from(index).unwrap_or(0);
    item.count = i32::try_from(options.len()).unwrap_or(0);
    item
}

/// An on / off toggle row.
#[must_use]
pub fn toggle(id: &str, label: &str, consequence: &str, checked: bool) -> SettingItem {
    let mut item = base(id, label, consequence, SettingKind::Toggle);
    item.checked = checked;
    item
}

/// A row with a single action button (optionally showing a value such as a path).
#[must_use]
pub fn button(id: &str, label: &str, consequence: &str, action: &str, value: &str) -> SettingItem {
    let mut item = base(id, label, consequence, SettingKind::Button);
    item.action_label = action.into();
    item.value_label = value.into();
    item
}

/// A hold-to-confirm destructive row.
#[must_use]
pub fn hold(id: &str, label: &str, consequence: &str, action: &str) -> SettingItem {
    let mut item = base(id, label, consequence, SettingKind::Hold);
    item.action_label = action.into();
    item
}

/// A read-only value row with an optional crisp status icon.
#[must_use]
pub fn readout(
    id: &str,
    label: &str,
    consequence: &str,
    value: &str,
    tone: StatusTone,
) -> SettingItem {
    let mut item = base(id, label, consequence, SettingKind::Readout);
    item.value_label = value.into();
    item.tone = tone;
    item
}

/// Marks a row disabled with a visible plain-English reason (never a silent grey-out).
#[must_use]
pub fn disabled(mut item: SettingItem, reason: &str) -> SettingItem {
    item.disabled = true;
    item.disabled_reason = reason.into();
    item
}

/// Builds a section.
#[must_use]
pub fn section(
    id: &str,
    title: &str,
    collapsible: bool,
    open: bool,
    items: Vec<SettingItem>,
) -> SettingSection {
    SettingSection {
        id: id.into(),
        title: title.into(),
        collapsible,
        open,
        items: ModelRc::new(VecModel::from(items)),
    }
}

/// Inputs that change which Tune rows are disabled.
#[derive(Debug, Clone, Copy, Default)]
pub struct TuneOptions {
    /// Display mode is Windowed (enables Window resolution).
    pub windowed: bool,
    /// HDR is on (enables Peak brightness).
    pub hdr: bool,
}

/// Tune: **Everyday** rows and the collapsible **Advanced graphics** rows.
#[must_use]
pub fn tune_sections(opts: TuneOptions) -> Vec<SettingSection> {
    let resolution = selector(
        "tune.window-resolution",
        "Window resolution",
        "How large the game window is when it is not full screen.",
        &[
            "1280 x 720",
            "1664 x 936",
            "1920 x 1080",
            "2560 x 1440",
            "3840 x 2160",
        ],
        2,
    );
    let peak = selector(
        "tune.peak-brightness",
        "Peak brightness",
        "The brightest highlight HDR will use, in nits.",
        &["400", "600", "800", "1000", "1200", "1500", "2000"],
        3,
    );
    let everyday = vec![
        selector(
            "tune.display-mode",
            "Display mode",
            "Windowed is easiest to switch away from; Fullscreen gives the smoothest frame pacing.",
            &["Windowed", "Borderless", "Fullscreen"],
            if opts.windowed { 0 } else { 1 },
        ),
        if opts.windowed {
            resolution
        } else {
            disabled(resolution, "Only available when Display mode is Windowed.")
        },
        selector(
            "tune.fps-limit",
            "Frame rate limit",
            "Lower limits use less power and keep frame times steadier.",
            &[
                "Game default",
                "30",
                "40",
                "45",
                "48",
                "60",
                "90",
                "120",
                "Unlimited",
            ],
            5,
        ),
        toggle(
            "tune.hdr",
            "HDR",
            "Wider brightness range on HDR displays. Turn off if colours look washed out.",
            opts.hdr,
        ),
        if opts.hdr {
            peak
        } else {
            disabled(peak, "Turn on HDR to set peak brightness.")
        },
        readout(
            "tune.performance",
            "Performance",
            "Measured while the game runs; shown after your first session.",
            "No session yet",
            StatusTone::None,
        ),
        readout(
            "tune.shaders",
            "Shaders",
            "Prepared shaders avoid stutter the first time effects appear.",
            "Not prepared",
            StatusTone::Info,
        ),
    ];
    let advanced = vec![
        selector(
            "tune.console-profile",
            "Profile",
            "Series S (1:1 1080p), Series X (1:1 4K), or Whiskey — Max FPS (non-1:1 960×544 internal, RT off, half shadows, mip drop 1).",
            &["Series S", "Series X", "Whiskey — Max FPS (non-1:1)"],
            0,
        ),
        selector(
            "tune.render-scale",
            "Render scale",
            "Draws the game at this share of the output size, then scales it up.",
            &["50%", "67%", "75%", "85%", "90%", "100%"],
            1,
        ),
        selector(
            "tune.scaling-filter",
            "Scaling filter",
            "How a lower render scale is stretched to your screen.",
            &["Console default", "Sharp spatial (RCAS)", "Bilinear"],
            0,
        ),
        selector(
            "tune.dynamic-governor",
            "Dynamic governor",
            "Auto-adjusts render scale, RCAS sharpening, and detile budget to hold target FPS.",
            &["Off", "Target 30 FPS", "Target 45 FPS", "Target 60 FPS"],
            0,
        ),
        toggle(
            "tune.ray-tracing",
            "Ray tracing",
            "More accurate lighting and shadows. Needs a ray-tracing capable graphics card.",
            true,
        ),
        selector(
            "tune.vsync",
            "Screen tearing",
            "Sync removes tearing; Mailbox lowers latency without tearing.",
            &[
                "Sync (VSync)",
                "Low-latency (Mailbox)",
                "Off (Immediate)",
            ],
            2,
        ),
        selector(
            "tune.anisotropic",
            "Anisotropic filtering",
            "Keeps textures sharp at steep viewing angles.",
            &["Off", "4x", "8x", "16x"],
            0,
        ),
        selector(
            "tune.sharpening",
            "Sharpening",
            "Adds contrast to fine detail after scaling.",
            &["Off", "Low", "Medium", "High"],
            0,
        ),
        selector(
            "tune.shadow-quality",
            "Shadow quality",
            "Higher settings draw sharper, more detailed shadows.",
            &["Quarter (fastest)", "Half (faster)", "Native (100%)"],
            2,
        ),
        toggle(
            "tune.vrs",
            "Variable rate shading",
            "Uses hardware shading-rate tiers when your GPU supports them.",
            true,
        ),
    ];
    vec![
        section("everyday", "EVERYDAY", false, true, everyday),
        section("advanced", "ADVANCED GRAPHICS", true, false, advanced),
    ]
}

/// Inputs that change which System rows exist or are disabled.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemOptions {
    /// Leanback layout is active (Appearance is locked to Dark).
    pub leanback: bool,
    /// Installed from a system package (self-update and roll back are unavailable).
    pub system_package: bool,
    /// Developer tools are switched on.
    pub developer: bool,
}

/// System: General, Controls & Audio, Storage & Cache, Updates, Support and (optionally) Developer tools.
#[must_use]
pub fn system_sections(opts: SystemOptions) -> Vec<SettingSection> {
    let appearance = selector(
        "system.appearance",
        "Appearance",
        "Light or dark menus on Desktop.",
        &["Dark", "Light"],
        0,
    );
    let general = vec![
        selector(
            "system.layout",
            "Layout",
            "Desktop is compact for a monitor; Leanback is large for a TV and controller.",
            &["Desktop", "Leanback"],
            usize::from(opts.leanback),
        ),
        if opts.leanback {
            disabled(appearance, "Leanback is always dark.")
        } else {
            appearance
        },
        selector(
            "system.graphics-card",
            "Graphics card",
            "Which graphics card runs the game.",
            &["Automatic"],
            0,
        ),
        // INVARIANT (#382): do not expose a no-op `system.sounds` toggle (Rule 15).
        toggle(
            "system.vibration",
            "Controller vibration",
            "Rumble in menus and in game.",
            true,
        ),
        toggle(
            "system.reduced-motion",
            "Reduced motion",
            "Replaces sliding and assembly animations with simple fades.",
            false,
        ),
        selector(
            "system.menu-brightness",
            "Menu brightness",
            "How bright the in-game menu is on HDR displays, in nits.",
            &["80", "120", "160", "203", "300", "400"],
            3,
        ),
        toggle(
            "system.gamescope",
            "Stream capture",
            "Runs inside Gamescope so streaming and capture tools can see the game.",
            false,
        ),
    ];
    let controls = vec![
        button(
            "system.controllers",
            "Controllers",
            "See connected controllers and remap buttons.",
            "Open",
            "",
        ),
        button(
            "system.keyboard",
            "Keyboard",
            "See and change keyboard bindings.",
            "Open",
            "",
        ),
        selector(
            "system.trigger-resistance",
            "Trigger resistance",
            "Adaptive trigger strength on supported controllers.",
            &["Off", "Light", "Medium", "Strong"],
            2,
        ),
        selector(
            "system.lightbar",
            "Lightbar",
            "Lets the game colour the controller lightbar, or pins a fixed colour.",
            &[
                "Dynamic",
                "Off",
                "Blue",
                "Red",
                "Green",
                "White",
                "Purple",
            ],
            0,
        ),
        selector(
            "system.rumble-gain",
            "Rumble strength",
            "Scales every rumble effect up or down.",
            &[
                "25% (-12 dB)",
                "50% (-6 dB)",
                "75% (-3 dB)",
                "100% (0 dB)",
                "Boost (+3 dB)",
            ],
            3,
        ),
        toggle(
            "system.audio-reverb",
            "Audio reverb",
            "Hardware convolution room echo (XDsp).",
            true,
        ),
    ];
    let storage = vec![
        button(
            "system.library-folder",
            "Library folder",
            "Where Boxon looks for your games.",
            "Change",
            "",
        ),
        button(
            "system.saves-folder",
            "Saves folder",
            "Where save slots are kept.",
            "Change",
            "",
        ),
        button(
            "system.cache-folder",
            "Cache folder",
            "Prepared shaders and downloads live here.",
            "Change",
            "",
        ),
        hold(
            "system.clear-shader-cache",
            "Clear shader cache",
            "Deletes prepared shaders. They are rebuilt the next time you play.",
            "Clear",
        ),
    ];
    let rollback = hold(
        "updates.rollback",
        "Roll back",
        "Return to the previous version if this one causes problems.",
        "Roll back",
    );
    let updates = vec![
        readout(
            "updates.installed",
            "Installed version",
            "",
            "",
            StatusTone::None,
        ),
        readout("updates.status", "Status", "", "Up to date", StatusTone::Ok),
        selector(
            "updates.channel",
            "Update channel",
            "Stable is tested; Beta gets new features first.",
            &["Stable", "Beta"],
            0,
        ),
        toggle(
            "updates.auto-check",
            "Check automatically",
            "Looks for updates in the background.",
            true,
        ),
        button("updates.check-now", "Check now", "", "Check", ""),
        button(
            "updates.whats-new",
            "What's new",
            "Release notes for the installed version.",
            "Open",
            "",
        ),
        if opts.system_package {
            disabled(
                rollback,
                "Installed from a system package; use your package manager to roll back.",
            )
        } else {
            rollback
        },
    ];
    let support = vec![
        button(
            "support.report",
            "Report a problem",
            "Sends what you describe plus a short log.",
            "Report",
            "",
        ),
        // INVARIANT (#369, O80): Help Development opens the explicit-consent sanitized report
        // sheet pre-selected to hardware & performance verification; never uploads silently.
        button(
            "support.help-development",
            "Help development",
            "Send sanitized hardware, controller, and framerate diagnostics.",
            "Send diagnostics",
            "",
        ),
        readout(
            "support.vulkan",
            "Vulkan driver",
            "",
            "Ready",
            StatusTone::Ok,
        ),
        readout("support.wine", "Wine runtime", "", "Ready", StatusTone::Ok),
        button(
            "support.runtime-install",
            "Boxon runtime",
            "Managed Linux Proton runtime with Boxon performance patches.",
            "Install",
            "",
        ),
        readout(
            "support.gamepad",
            "Controller access",
            "",
            "Ready",
            StatusTone::Ok,
        ),
        toggle(
            "dev.enabled",
            "Developer tools",
            "Shows diagnostic and low-level options. Leave off unless you were asked to turn it on.",
            opts.developer,
        ),
    ];
    let mut sections = vec![
        section("general", "GENERAL", false, true, general),
        section("controls", "CONTROLS AND AUDIO", false, true, controls),
        section("storage", "STORAGE AND CACHE", false, true, storage),
        section("updates", "UPDATES", false, true, updates),
        section("support", "SUPPORT", false, true, support),
    ];
    if opts.developer {
        sections.push(section(
            "developer",
            "DEVELOPER TOOLS",
            false,
            true,
            developer_items(),
        ));
    }
    sections
}

fn developer_items() -> Vec<SettingItem> {
    vec![
        selector(
            "dev.launch-mode",
            "Launch mode",
            "Diagnostic and PortWatch record extra information while the game runs.",
            &[
                "Normal",
                "Diagnostic",
                "PortWatch (RT On)",
                "PortWatch (RT Off)",
            ],
            0,
        ),
        selector(
            "dev.mini-hud",
            "Performance HUD",
            "In-game frame-time and memory counter strip.",
            &["Off", "Compact", "Detailed"],
            0,
        ),
        toggle(
            "dev.live-log",
            "Live frame log",
            "Writes a detailed Vulkan frame log next to the session log.",
            false,
        ),
        button(
            "dev.session-log",
            "Session log",
            "Open the diagnostic log folder for the last session.",
            "Open",
            "",
        ),
        button(
            "dev.frame-trace",
            "Frame trace capture",
            "Captures one frame for offline inspection.",
            "Capture",
            "",
        ),
        button(
            "dev.copy-diagnostics",
            "Copy diagnostics",
            "Copies a diagnostic summary to the clipboard.",
            "Copy",
            "",
        ),
        selector(
            "dev.streaming-pool",
            "Streaming pool",
            "Texture streaming memory budget in MB.",
            &["Auto", "512 MB", "1024 MB", "2048 MB", "4096 MB"],
            0,
        ),
        selector(
            "dev.detile-budget",
            "Detile budget",
            "Per-frame detile work budget in MB.",
            &["32 MB", "64 MB", "128 MB", "256 MB"],
            1,
        ),
        selector(
            "dev.mip-drop",
            "Mip drop",
            "Skips the largest texture levels.",
            &["0 (Native)", "1", "2", "3 (Lowest)"],
            0,
        ),
        selector(
            "dev.max-tex-dim",
            "Max texture size",
            "Caps large streamed textures while keeping small UI/HUD sharp.",
            &["Off (Native)", "2048 px", "1024 px", "512 px", "256 px"],
            0,
        ),
        toggle(
            "dev.lod-dither",
            "LOD dither fades",
            "Cross-fades between levels of detail.",
            true,
        ),
        // INVARIANT (#385): `system.graphics-card` is the sole GPU selector control (Rule 14);
        // do not re-add a duplicate `dev.raw-gpu` row writing a conflicting format to `gpu_selector`.
        button(
            "dev.binary-path",
            "Custom binary",
            "Use your own build of the translation layer.",
            "Choose",
            "",
        ),
        button(
            "dev.wine-path",
            "Wine path",
            "Use your own Wine build.",
            "Choose",
            "",
        ),
        button(
            "dev.extra-args",
            "Extra arguments",
            "Passed to the game after the launcher arguments.",
            "Edit",
            "",
        ),
    ]
}

/// Quick Menu rows: graphics/display, controller vibration, and live KB+M controls (#515).
#[must_use]
pub fn overlay_items() -> Vec<SettingItem> {
    vec![
        selector(
            "overlay.preset",
            "Preset",
            "Switches graphics settings right away.",
            &["Couch 4K", "Smooth 1080p"],
            0,
        ),
        selector(
            "overlay.fps-limit",
            "Frame rate limit",
            "Lower limits keep frame times steadier.",
            &[
                "Game default",
                "30",
                "40",
                "45",
                "48",
                "60",
                "90",
                "120",
                "Unlimited",
            ],
            5,
        ),
        selector(
            "overlay.dynamic-governor",
            "Dynamic governor",
            "Auto-adjusts render scale, RCAS sharpening, and detile budget to hold target FPS.",
            &["Off", "Target 30 FPS", "Target 45 FPS", "Target 60 FPS"],
            0,
        ),
        selector(
            "overlay.menu-brightness",
            "Menu brightness",
            "How bright this menu is, in nits.",
            &["80", "120", "160", "203", "300", "400"],
            3,
        ),
        toggle(
            "overlay.vibration",
            "Controller vibration",
            "Rumble in game.",
            true,
        ),
        toggle(
            "overlay.mouse-camera",
            "Mouse camera look",
            "Capture mouse to steer the camera.",
            true,
        ),
        selector(
            "overlay.mouse-sens",
            "Mouse sensitivity",
            "Adjusts camera look speed live.",
            &[
                "0.25x", "0.50x", "0.75x", "1.00x", "1.25x", "1.50x", "2.00x", "2.50x", "3.00x",
            ],
            3,
        ),
        selector(
            "overlay.mouse-ads-scale",
            "Mouse ADS scale",
            "Aim-down-sights sensitivity multiplier.",
            &["0.25x", "0.40x", "0.50x", "0.65x", "0.80x", "1.00x", "1.25x"],
            3,
        ),
        toggle(
            "overlay.mouse-invert-y",
            "Invert mouse Y",
            "Flips vertical mouse camera look live.",
            false,
        ),
        selector(
            "overlay.sprint-mode",
            "Sprint mode",
            "Hold or toggle Left Stick Click (Shift) for sprint.",
            &["Hold", "Toggle"],
            0,
        ),
        toggle(
            "overlay.control-legend",
            "Control legend (F8)",
            "Compact bottom-left KB+M binding reference.",
            false,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use slint::Model;

    #[test]
    fn dynamic_governor_defaults_are_wired_in_tune_and_overlay_models_443() {
        let tune_gov = tune_sections(TuneOptions::default())
            .into_iter()
            .flat_map(|sec| sec.items.iter().collect::<Vec<_>>())
            .find(|i| i.id.as_str() == "tune.dynamic-governor")
            .expect("tune.dynamic-governor");
        assert!(
            !tune_gov.disabled,
            "tune.dynamic-governor must not ship disabled (#443)"
        );
        assert!(!tune_gov.consequence.as_str().contains("FSR"));

        let ov_gov = overlay_items()
            .into_iter()
            .find(|i| i.id.as_str() == "overlay.dynamic-governor")
            .expect("overlay.dynamic-governor");
        assert!(
            !ov_gov.disabled,
            "overlay.dynamic-governor must not ship disabled (#443)"
        );
        assert!(!ov_gov.consequence.as_str().contains("FSR"));
    }
}
