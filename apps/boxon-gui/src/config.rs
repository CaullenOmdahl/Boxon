//! Global launcher settings and per-title override inheritance.

use std::path::Path;

use anyhow::{Context, Result};
use boxon_core::controller::ControllerSettings;
use boxon_core::controller::calibrate::{ALL_DEVICES, PadCal};
use boxon_core::key_bindings::{BindingPreset, Bindings, Layout, Overrides};
use boxon_core::mouse_stick::MouseStickConfig;
use serde::{Deserialize, Serialize};

/// Default runtime configuration shared across all discovered titles.
///
/// Vulkan is the sole graphics backend; legacy `backend = "..."` keys in saved TOML
/// files are accepted for backward compatibility and normalized to `"vulkan"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GlobalConfig {
    pub library_root: String,
    pub runtime_path: String,
    pub wine_path: String,
    #[serde(
        default = "default_vulkan_backend",
        deserialize_with = "deserialize_vulkan_backend"
    )]
    pub backend: String,
    pub console_profile: String,
    pub gpu_selector: String,
    pub render_scale: f32,
    pub fps_limit: u32,
    #[serde(default)]
    pub fps_title_native: bool,
    pub cache_dir: String,
    pub data_dir: String,
    pub dark_theme: bool,
    pub setup_completed: bool,
    pub developer_mode: bool,
    pub extra_args: Vec<String>,
    pub mini_hud: String,
    pub shader_overlay: bool,
    pub present_mode: String,
    pub output_resolution: String,
    pub aniso: String,
    pub sharpen: f32,
    pub refresh_mb: u32,
    pub diagnostic_log: bool,
    pub use_gamescope: bool,
    pub window_mode: String,
    pub launch_mode: String,
    /// Unified present-scaling filter (#339, replaces the old `upscaler` + `present_filter` pair):
    /// `scale` (Linear Area / Catmull-Rom, the console-native filter the Series S/X profiles lock),
    /// `spatial` (Catmull-Rom + RCAS sharpening) or `blit` (Bilinear Blit). Unknown values read as
    /// `scale`. Legacy `upscaler` / `present_filter` keys are migrated by [`GlobalConfig::migrate`].
    #[serde(deserialize_with = "deserialize_scaling_filter")]
    pub scaling_filter: String,
    /// Number of top texture mip levels to skip (`0..=3`, #129, #503). `0` is native.
    pub mip_drop: u8,
    /// Optional cap on the longest texture dimension in pixels (`0` = off/native, or `256..=8192`,
    /// #129, #503). Preserves small UI/HUD textures (`<= max_tex_dim`) at full resolution while
    /// capping large streamed textures. `"off"` / `"auto"` are accepted in TOML as well as `0`.
    #[serde(default, deserialize_with = "deserialize_max_tex_dim")]
    pub max_tex_dim: u32,
    /// Texture streaming budget in MiB; `0` is `auto` (sized from the card's VRAM tier by
    /// `vkback`, #272). `auto` is accepted in the TOML as well as `0`.
    #[serde(deserialize_with = "deserialize_streaming_budget_mb")]
    pub streaming_budget_mb: u32,
    /// Shadow map resolution scale (`"quarter"`, `"half"`, or `"native"`, #129, #503).
    pub shadow_scale: String,
    pub rt_enabled: bool,
    /// Variable Rate Shading (#214): `native` (the title's own rates) or `off` (forced 1x1). Series profiles lock `native`.
    pub vrs_mode: String,
    /// Closed-loop Dynamic Profile governor (#211): `off`, `30`, `45`, or `60` (Target FPS). Series profiles lock `off`.
    pub dynamic_profile: String,
    /// `LOD Dither Fades (Quad Mask)`: the title's 2x2 quad sample masks (`OMSetSampleMaskX`, #215)
    /// apply. On is the console's behaviour and what the locked Series S/X profiles require;
    /// Custom may turn it off. Written to `overlay.conf` and `VKB_QUAD_SAMPLE_FADES`.
    pub quad_sample_fades: bool,
    /// Controller trigger haptics (#222): `strong`, `medium`, `weak` or `off`. A DualSense plays the
    /// title's trigger levels as adaptive-trigger resistance at this strength, and on native Windows
    /// an Xbox One / Series / Elite pad on its impulse trigger motors (#284, `wgi_triggers`; not under
    /// Wine); `off` leaves the triggers still and folds the cues into the grip motors (and into
    /// XInput's high-frequency motor on other pads). Medium is what the locked Series S/X profiles
    /// require. Exported as `BOXON_DS_TRIGGER_STRENGTH`.
    pub trigger_haptics: String,
    /// Controller lightbar (#222; since #284 every pad with one: DualSense, DualShock 4): `dynamic`
    /// (the runtime's own blue), `off`, or a fixed `blue`, `red`, `green`, `white` or `purple`. Dynamic is
    /// what the locked profiles require. Exported as `BOXON_DS_LIGHTBAR`.
    pub controller_lightbar: String,
    /// `Hardware Convolution Reverb (XDsp)` (#219): the audio DSP's convolution streams compute
    /// their reverb (`true`, the console's behaviour and what the locked Series S/X profiles
    /// require) or output silence, a dry mix (`false`, Custom only). Exported as
    /// `BOXON_XDSP=on|bypass`, read by `boxon-hle::modules::dsp` when the title connects.
    pub xdsp_reverb: bool,
    /// Dynamic range (#217): `auto` (HDR10 when the display offers it: what Series S / X lock),
    /// `hdr10` (HDR10 (ST.2084 PQ) whenever the display offers it, refused otherwise) or `sdr` (Force
    /// SDR; PortWatch). Exported as `BOXON_HDR` and written to `overlay.conf` `hdr_mode`.
    pub hdr_mode: String,
    /// HDR peak brightness in nits (400..=2000, step 100; #217): what the title is told as its
    /// tone-map peak and the HDR10 mastering metadata. `BOXON_HDR_NITS`, `overlay.conf`
    /// `hdr_peak_nits`. Series profiles lock 1000.
    pub hdr_peak_nits: u32,
    /// Rumble gain in dB on every pad's motors (#284), `-30` to `6`, `0` unchanged. Exported as
    /// `BOXON_HAPTICS_GAIN_DB`, which `dualsense_output::Haptics` reads for HID and XInput rumble alike.
    pub rumble_gain_db: f32,
    /// Whether `boxon-gui` automatically checks GitHub Releases for newer versions on startup (#318).
    pub auto_check_updates: bool,
    /// Release tag skipped by the user (empty when none; `#318`). Host-local: never part of a
    /// portable preset.
    pub skipped_update_version: String,
    /// Optional override URL for telemetry report submission; empty uses the built-in endpoint (#318).
    pub telemetry_endpoint: String,
    /// Launcher shell (#339): `auto` (leanback when a gamepad drives and the window is a TV-sized
    /// fullscreen, else desktop), `desktop` or `leanback`. Normalized by [`normalize_shell_mode`].
    pub shell_mode: String,
    /// Launcher UI controller haptics (#339).
    pub ui_haptics: bool,
    /// Launcher reduced motion (#339): no slide / scale animations.
    pub reduced_motion: bool,
    /// UI white level in nits on an HDR display (#339), `80..=400`; `203` is the SDR reference white.
    pub ui_nits: u32,
    /// Update channel (#339): `stable` or `beta`. Normalized by [`normalize_update_channel`].
    pub update_channel: String,
    /// Id of the preset last applied (#339, `presets.rs`): `series-s`, `series-x` or a user slug.
    /// Informational: the preset in force is whichever one matches the live tuning fields.
    pub active_preset_id: String,
    /// Legacy `upscaler` key of pre-#339 files, read once by [`GlobalConfig::migrate`] and never
    /// written (always `None` after a load). Not a setting.
    #[serde(
        rename = "upscaler",
        default,
        deserialize_with = "deserialize_legacy_text",
        skip_serializing
    )]
    #[doc(hidden)]
    pub legacy_upscaler: Option<String>,
    /// Legacy `present_filter` key of pre-#339 files; see [`GlobalConfig::legacy_upscaler`].
    #[serde(
        rename = "present_filter",
        default,
        deserialize_with = "deserialize_legacy_text",
        skip_serializing
    )]
    #[doc(hidden)]
    pub legacy_present_filter: Option<String>,
    /// Keyboard layout (`auto`, `qwerty`, `azerty`, `qwertz`, #274): picks the
    /// keycap labels and which physical keys the *mnemonic* defaults (X, Y, left
    /// trigger) use; the positional defaults (WASD, IJKL, ...) and everything
    /// the user rebound never move. `auto` is the host's layout.
    pub key_layout: String,
    /// Keyboard & mouse default binding preset (`universal` | `legacy`, #515).
    pub key_preset: String,
    /// Enable virtual right-stick mouse camera look & raw mouse capture (`#515`).
    pub mouse_camera: bool,
    /// Mouse camera sensitivity multiplier (`0.10..=5.00`, default `1.0`, `#515`).
    pub mouse_sensitivity: f32,
    /// Mouse camera ADS sensitivity multiplier (`0.10..=2.00`, default `0.65`, `#515`).
    pub mouse_ads_scale: f32,
    /// Inner deadzone compensation (`0.00..=0.45`, default `0.18`, `#515`).
    pub mouse_deadzone: f32,
    /// Mouse stick response curve exponent (`0.40..=2.00`, default `0.85`, `#515`).
    pub mouse_curve: f32,
    /// Mouse stick EMA smoothing window in ms (`0.0..=50.0`, default `12.0`, `#515`).
    pub mouse_smoothing_ms: f32,
    /// Invert vertical mouse look (`#515`).
    pub mouse_invert_y: bool,
    /// Sprint mode (`hold` | `toggle`, `#515`).
    pub sprint_mode: String,
    /// Show the compact on-screen KB+M Control Legend HUD (`F8`, `#515`).
    pub control_legend: bool,
    /// Stand-in gamepad key bindings the user chose, by physical scancode
    /// (#274). Absent actions follow the layout's default keys. A table: TOML
    /// writes tables after plain values, so these stay last. Read leniently: see
    /// [`deserialize_key_bindings`].
    #[serde(deserialize_with = "deserialize_key_bindings")]
    pub key_bindings: Overrides,
    /// Physical controllers (#284): remap profiles, Nintendo labels, player LEDs, prompt style,
    /// the user's mapping file, and per-device stick / trigger calibration (#297). Exported by `ControllerSettings::to_env`, which
    /// `boxon-hle` `pad_map::settings` reads with `ControllerSettings::from_vars`. Read
    /// leniently: see [`deserialize_controller`].
    #[serde(deserialize_with = "deserialize_controller")]
    pub controller: ControllerSettings,
}

/// HDR10 default (#217): the Series profiles' peak, matching vkback `hdr.rs`. SDR white is not a
/// setting (fixed 203 nits, `hdr::SDR_REFERENCE_WHITE_NITS`); a `hdr_paper_white_nits` key left in an
/// older `boxon-gui.toml` is ignored on load (serde skips unknown fields) and dropped at the next save.
pub const HDR_PEAK_NITS_DEFAULT: u32 = 1000;

/// Default launcher UI white level (#339): the SDR reference white, matching vkback
/// `hdr::SDR_REFERENCE_WHITE_NITS`.
pub const UI_NITS_DEFAULT: u32 = 203;

/// Internal render scale the locked Series S/X profiles require: the title's FSR Quality mode
/// (1.5x upscale = 0.67 internal).
pub const LOCKED_RENDER_SCALE: f32 = 0.67;

/// Internal render scale the non-1:1 Whiskey max-FPS profile requires (`960×544` at 1080p, #457).
pub const WHISKEY_RENDER_SCALE: f32 = 0.50;

/// The locked console profiles and the external output mode each one requires. Single source of
/// truth for [`locked_profile`], [`canonical_profile_summary`] and
/// [`GlobalConfig::apply_locked_profile`].
const LOCKED_PROFILES: [(&str, &str); 2] = [("series-s", "1920x1080"), ("series-x", "3840x2160")];

impl Default for GlobalConfig {
    fn default() -> Self {
        Self {
            library_root: String::new(),
            runtime_path: String::new(),
            wine_path: String::new(),
            backend: "vulkan".to_owned(),
            // Safe first-run profile (#gui-defaults): Series S at 0.67x fits an 8 GB GPU; Series X
            // at 1.00x ("Max") exhausts its VRAM. Auto-tune raises it for bigger cards.
            console_profile: "series-s".to_owned(),
            gpu_selector: String::new(),
            render_scale: 0.67,
            fps_limit: 60,
            fps_title_native: false,
            cache_dir: String::new(),
            data_dir: String::new(),
            dark_theme: true,
            setup_completed: false,
            developer_mode: false,
            extra_args: Vec::new(),
            mini_hud: "off".to_owned(),
            shader_overlay: true,
            present_mode: "immediate".to_owned(),
            output_resolution: "1920x1080".to_owned(),
            aniso: "off".to_owned(),
            sharpen: 0.0,
            refresh_mb: 64,
            diagnostic_log: false,
            use_gamescope: false,
            window_mode: "borderless".to_owned(),
            launch_mode: "normal".to_owned(),
            scaling_filter: "scale".to_owned(),
            mip_drop: 0,
            max_tex_dim: 0,
            streaming_budget_mb: 0,
            shadow_scale: "native".to_owned(),
            rt_enabled: true,
            vrs_mode: "native".to_owned(),
            dynamic_profile: "off".to_owned(),
            quad_sample_fades: true,
            trigger_haptics: "medium".to_owned(),
            controller_lightbar: "dynamic".to_owned(),
            xdsp_reverb: true,
            hdr_mode: "auto".to_owned(),
            hdr_peak_nits: HDR_PEAK_NITS_DEFAULT,
            rumble_gain_db: 0.0,
            auto_check_updates: true,
            skipped_update_version: String::new(),
            telemetry_endpoint: String::new(),
            shell_mode: "auto".to_owned(),
            ui_haptics: true,
            reduced_motion: false,
            ui_nits: UI_NITS_DEFAULT,
            update_channel: "stable".to_owned(),
            active_preset_id: "series-s".to_owned(),
            legacy_upscaler: None,
            legacy_present_filter: None,
            key_layout: "auto".to_owned(),
            key_preset: "universal".to_owned(),
            mouse_camera: true,
            mouse_sensitivity: MouseStickConfig::default().sensitivity,
            mouse_ads_scale: MouseStickConfig::default().ads_sensitivity_scale,
            mouse_deadzone: MouseStickConfig::default().deadzone_comp,
            mouse_curve: MouseStickConfig::default().exponent,
            mouse_smoothing_ms: MouseStickConfig::default().smoothing_ms,
            mouse_invert_y: false,
            sprint_mode: "hold".to_owned(),
            control_legend: false,
            key_bindings: Overrides::new(),
            controller: ControllerSettings::default(),
        }
    }
}

impl GlobalConfig {
    /// The `BOXON_KEY_BINDINGS` value for this configuration (#274):
    /// `Bindings::to_env_spec` of the layout setting and the user's bindings,
    /// empty for `auto` with no rebinds. This is the one place the launcher
    /// turns saved bindings into what the runtime reads.
    ///
    /// INVARIANT (#274): `auto` is exported as no `layout=` token (not as the
    /// layout the launcher detected), so the runtime asks its own host exactly
    /// like a CLI run without the variable; an explicit layout is forwarded.
    pub fn key_bindings_env(&self) -> String {
        let setting = Layout::parse(&self.key_layout);
        let preset = BindingPreset::parse(&self.key_preset);
        Bindings::resolve_with_preset(&self.key_bindings, setting, preset)
            .bindings
            .to_env_spec(setting)
    }

    /// Returns the clamped [`MouseStickConfig`] represented by this config (`#515`).
    pub fn mouse_stick_config(&self) -> MouseStickConfig {
        MouseStickConfig {
            enabled: self.mouse_camera,
            sensitivity: self.mouse_sensitivity,
            ads_sensitivity_scale: self.mouse_ads_scale,
            deadzone_comp: self.mouse_deadzone,
            exponent: self.mouse_curve,
            smoothing_ms: self.mouse_smoothing_ms,
            invert_y: self.mouse_invert_y,
            sprint_toggle: normalize_sprint_mode(&self.sprint_mode) == "toggle",
        }
        .sanitized()
    }

    /// Every load/save normalization: key bindings as scancodes (#274), controller settings in
    /// their canonical form and the rumble gain in range (#284). Idempotent.
    pub fn migrate(&mut self) {
        self.migrate_key_bindings();
        self.controller = self.controller.normalized();
        self.rumble_gain_db = normalize_rumble_gain(self.rumble_gain_db);
        self.migrate_scaling_filter();
        self.shell_mode = normalize_shell_mode(&self.shell_mode).to_owned();
        self.update_channel = normalize_update_channel(&self.update_channel).to_owned();
        self.ui_nits = normalize_ui_nits(self.ui_nits);
        self.dynamic_profile = normalize_dynamic_profile(&self.dynamic_profile).to_owned();
        // INVARIANT (#433): migrate legacy `"pw_rt_on"`/`"pw_rt_off"` launch modes and legacy
        // `"custom"` console_profile values to canonical tokens so runtime and GUI never diverge.
        self.launch_mode = normalize_launch_mode(&self.launch_mode).to_owned();
        self.console_profile = normalize_console_profile(&self.console_profile).to_owned();
    }

    /// Folds the legacy `upscaler` / `present_filter` keys (read into [`Self::legacy_upscaler`] /
    /// [`Self::legacy_present_filter`]) into `scaling_filter` and clears them. Idempotent.
    ///
    /// INVARIANT (#339): an explicit non-default `scaling_filter` always wins over legacy keys, so
    /// a file saved by this version (which never writes the legacy keys) is never rewritten by a
    /// stale key.
    pub fn migrate_scaling_filter(&mut self) {
        self.scaling_filter = self.resolved_scaling_filter().to_owned();
        self.legacy_upscaler = None;
        self.legacy_present_filter = None;
    }

    /// The canonical scaling filter (`scale`, `spatial`, `blit`) this configuration means, folding
    /// in legacy keys that [`Self::migrate`] has not consumed yet (a config built by
    /// `toml::from_str` rather than [`load_global_config`]).
    pub fn resolved_scaling_filter(&self) -> &'static str {
        let own = normalize_scaling_filter(&self.scaling_filter);
        if own != "scale"
            || (self.legacy_upscaler.is_none() && self.legacy_present_filter.is_none())
        {
            return own;
        }
        migrate_legacy_scaling_filter(
            self.legacy_upscaler.as_deref(),
            self.legacy_present_filter.as_deref(),
        )
    }

    /// Sets every tuning field a built-in profile fixes (`series-s`, `series-x`, or `whiskey`),
    /// leaving host-local paths, GPU choice and launcher preferences alone. Returns `false` (and
    /// changes nothing) for any other id. The result satisfies [`Self::locked_profile`].
    pub fn apply_locked_profile(&mut self, profile: &str) -> bool {
        if profile.trim() == "whiskey" {
            self.apply_whiskey_profile();
            return true;
        }
        let Some(&(id, output)) = LOCKED_PROFILES.iter().find(|(id, _)| *id == profile.trim())
        else {
            return false;
        };
        self.console_profile = id.to_owned();
        self.output_resolution = output.to_owned();
        self.render_scale = LOCKED_RENDER_SCALE;
        self.fps_title_native = true;
        self.present_mode = "mailbox".to_owned();
        self.shadow_scale = "native".to_owned();
        self.mip_drop = 0;
        self.max_tex_dim = 0;
        self.streaming_budget_mb = 0;
        self.sharpen = 0.0;
        self.aniso = "off".to_owned();
        self.scaling_filter = "scale".to_owned();
        self.legacy_upscaler = None;
        self.legacy_present_filter = None;
        self.rt_enabled = true;
        self.vrs_mode = "native".to_owned();
        self.dynamic_profile = "off".to_owned();
        self.quad_sample_fades = true;
        self.trigger_haptics = "medium".to_owned();
        self.controller_lightbar = "dynamic".to_owned();
        self.xdsp_reverb = true;
        self.hdr_mode = "auto".to_owned();
        self.hdr_peak_nits = HDR_PEAK_NITS_DEFAULT;
        true
    }

    /// Sets all 15 tuning knobs for the non-1:1 `Whiskey` max-FPS profile (#457) atomically,
    /// leaving host-local paths, GPU choice and launcher preferences alone.
    ///
    /// INVARIANT (#457): `Whiskey` uses general-purpose emulated knobs only (`series-s` console
    /// target, `1920x1080` @ `0.50` internal `960×544`, RT off, half shadows, mip drop 1,
    /// bilinear blit, immediate uncapped present, dry XDsp bypass, quad-sample fades off, native
    /// VRS). `series-s` and `series-x` 1:1 console profiles remain untouched.
    pub fn apply_whiskey_profile(&mut self) {
        self.console_profile = "series-s".to_owned();
        self.output_resolution = "1920x1080".to_owned();
        self.render_scale = WHISKEY_RENDER_SCALE;
        self.fps_title_native = false;
        self.fps_limit = 0;
        self.present_mode = "immediate".to_owned();
        self.shadow_scale = "half".to_owned();
        self.mip_drop = 1;
        self.max_tex_dim = 0;
        self.streaming_budget_mb = 0;
        self.sharpen = 0.0;
        self.aniso = "off".to_owned();
        self.scaling_filter = "blit".to_owned();
        self.legacy_upscaler = None;
        self.legacy_present_filter = None;
        self.rt_enabled = false;
        self.vrs_mode = "native".to_owned();
        self.dynamic_profile = "off".to_owned();
        self.quad_sample_fades = false;
        self.trigger_haptics = "medium".to_owned();
        self.controller_lightbar = "dynamic".to_owned();
        self.xdsp_reverb = false;
        self.hdr_mode = "auto".to_owned();
        self.hdr_peak_nits = HDR_PEAK_NITS_DEFAULT;
    }

    /// Rewrites `key_bindings` as plain scancodes, resolving legacy label-based
    /// spellings (`vk:0x57`, `"W"`) through `key_layout` (`auto` = QWERTY
    /// labels, the only layout the old defaults were right for), and normalizes
    /// the layout id. Idempotent; run when a config is loaded. Existing
    /// `key_layout` values keep their meaning; only the defaults they pick
    /// changed (#274).
    pub fn migrate_key_bindings(&mut self) {
        let layout = Layout::parse(&self.key_layout);
        self.key_layout = layout.as_str().to_owned();
        self.key_bindings = Bindings::resolve(&self.key_bindings, layout)
            .bindings
            .to_overrides();
    }

    /// The built-in profile this configuration represents (`series-s`, `series-x`, or `whiskey`),
    /// or `None` for Custom.
    ///
    /// `series-s` and `series-x` are locked 1:1 console profiles; `whiskey` is the non-1:1
    /// max-FPS profile (#457). Any tuning knob moved from those values means the user is in Custom.
    pub fn locked_profile(&self) -> Option<&'static str> {
        if normalize_dynamic_profile(&self.dynamic_profile) != "off" {
            return None;
        }
        locked_profile(
            &self.console_profile,
            self.rt_enabled,
            self.render_scale,
            self.fps_title_native,
            self.fps_limit,
            &self.present_mode,
            &self.shadow_scale,
            self.mip_drop,
            self.max_tex_dim,
            self.streaming_budget_mb,
            self.sharpen,
            &self.aniso,
            self.resolved_scaling_filter(),
            &self.output_resolution,
            &self.vrs_mode,
            self.quad_sample_fades,
            controller_native(&self.trigger_haptics, &self.controller_lightbar),
            self.xdsp_reverb,
            HdrChoice::of(&self.hdr_mode, self.hdr_peak_nits),
        )
    }
}

/// Optional per-title overrides layered over [`GlobalConfig`].
///
/// Legacy `backend = "..."` keys in saved override TOML files are accepted on read and
/// ignored so Vulkan remains the sole backend.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TitleOverrideConfig {
    #[serde(
        default,
        deserialize_with = "deserialize_ignored_backend",
        skip_serializing
    )]
    pub backend: Option<String>,
    pub console_profile: Option<String>,
    pub render_scale: Option<f32>,
    pub fps_limit: Option<u32>,
    #[serde(default)]
    pub fps_title_native: Option<bool>,
    pub cache_dir: Option<String>,
    pub data_dir: Option<String>,
    pub extra_args: Option<Vec<String>>,
}

/// Resolved launch configuration computed from global defaults and per-title overrides.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveConfig {
    pub backend: String,
    pub console_profile: String,
    pub gpu_selector: String,
    pub render_scale: f32,
    pub fps_limit: u32,
    pub fps_title_native: bool,
    pub cache_dir: String,
    pub data_dir: String,
    pub extra_args: Vec<String>,
    pub mini_hud: String,
    pub shader_overlay: bool,
    pub present_mode: String,
    pub output_resolution: String,
    pub diagnostic_log: bool,
    pub use_gamescope: bool,
    pub window_mode: String,
    pub launch_mode: String,
    /// Global-only (no per-title override): the unified present scaling filter (#339):
    /// `scale`, `spatial` or `blit`, normalized.
    pub scaling_filter: String,
    /// Global-only (no per-title override): present sharpening and anisotropy.
    pub sharpen: f32,
    pub aniso: String,
    pub mip_drop: u8,
    pub max_tex_dim: u32,
    pub streaming_budget_mb: u32,
    pub shadow_scale: String,
    pub rt_enabled: bool,
    pub vrs_mode: String,
    /// Global-only (no per-title override): closed-loop Dynamic Profile governor (#211).
    pub dynamic_profile: String,
    /// Global-only (no per-title override): the 2x2 quad sample fades (#215).
    pub quad_sample_fades: bool,
    /// Global-only (no per-title override): controller trigger haptics and lightbar (#222).
    pub trigger_haptics: String,
    pub controller_lightbar: String,
    /// Global-only (no per-title override): the audio DSP's convolution reverb (#219).
    pub xdsp_reverb: bool,
    /// Global-only: `BOXON_KEY_BINDINGS` for the run (#274, #515), empty for the defaults.
    pub key_bindings_env: String,
    /// Global-only: mouse camera look & sprint tuning (`#515`).
    pub mouse_stick: MouseStickConfig,
    /// Global-only: on-screen KB+M Control Legend HUD (`F8`, `#515`).
    pub control_legend: bool,
    /// Global-only: the controller variables for the run (#284, `ControllerSettings::to_env`).
    pub controller_env: Vec<(&'static str, String)>,
    /// Global-only: rumble gain in dB (#284), exported as `BOXON_HAPTICS_GAIN_DB`.
    pub rumble_gain_db: f32,
    /// Where the runtime publishes the resolved prompt style (`BOXON_PROMPT_STYLE_FILE`, #284);
    /// set by the launcher to a file in its config directory, empty for none.
    pub prompt_style_file: String,
    /// Global-only (no per-title override): dynamic range and peak (#217), normalized.
    pub hdr_mode: String,
    pub hdr_peak_nits: u32,
    pub monitor_size: Option<(u32, u32)>,
}

impl EffectiveConfig {
    /// Resolves effective runtime settings, letting non-empty per-title overrides win over global values.
    ///
    /// Always normalizes `backend` to `"vulkan"`.
    pub fn resolve(global: &GlobalConfig, per_title: Option<&TitleOverrideConfig>) -> Self {
        let ov = per_title.cloned().unwrap_or_default();
        let fps_title_native = if ov.fps_limit.is_some() {
            ov.fps_title_native.unwrap_or(false)
        } else {
            ov.fps_title_native.unwrap_or(global.fps_title_native)
        };
        Self {
            backend: default_vulkan_backend(),
            console_profile: normalize_console_profile(
                ov.console_profile
                    .as_deref()
                    .unwrap_or(&global.console_profile),
            )
            .to_owned(),
            gpu_selector: global.gpu_selector.clone(),
            render_scale: ov
                .render_scale
                .unwrap_or(global.render_scale)
                .clamp(0.5, 1.0),
            fps_limit: ov.fps_limit.unwrap_or(global.fps_limit),
            fps_title_native,
            cache_dir: ov.cache_dir.unwrap_or_else(|| global.cache_dir.clone()),
            data_dir: ov.data_dir.unwrap_or_else(|| global.data_dir.clone()),
            extra_args: ov.extra_args.unwrap_or_else(|| global.extra_args.clone()),
            mini_hud: global.mini_hud.clone(),
            shader_overlay: global.shader_overlay,
            present_mode: global.present_mode.clone(),
            output_resolution: global.output_resolution.clone(),
            diagnostic_log: global.diagnostic_log,
            use_gamescope: global.use_gamescope,
            window_mode: global.window_mode.clone(),
            launch_mode: normalize_launch_mode(&global.launch_mode).to_owned(),
            scaling_filter: global.resolved_scaling_filter().to_owned(),
            sharpen: global.sharpen,
            aniso: global.aniso.clone(),
            // INVARIANT (#503): `mip_drop` passes `0..=3`, `max_tex_dim` passes `0 | 256..=8192`,
            // and `shadow_scale` preserves `"quarter"` alongside `"half"` and `"native"`,
            // matching `vkback::config_overlay::apply_conf_text`.
            mip_drop: global.mip_drop.min(3),
            max_tex_dim: normalize_max_tex_dim(global.max_tex_dim),
            streaming_budget_mb: global.streaming_budget_mb.min(16384),
            shadow_scale: normalize_shadow_scale(&global.shadow_scale).to_owned(),
            rt_enabled: global.rt_enabled,
            vrs_mode: normalize_vrs_mode(&global.vrs_mode).to_owned(),
            dynamic_profile: normalize_dynamic_profile(&global.dynamic_profile).to_owned(),
            quad_sample_fades: global.quad_sample_fades,
            trigger_haptics: normalize_trigger_haptics(&global.trigger_haptics).to_owned(),
            controller_lightbar: normalize_controller_lightbar(&global.controller_lightbar)
                .to_owned(),
            xdsp_reverb: global.xdsp_reverb,
            key_bindings_env: global.key_bindings_env(),
            mouse_stick: global.mouse_stick_config(),
            control_legend: global.control_legend,
            controller_env: global.controller.to_env(),
            rumble_gain_db: normalize_rumble_gain(global.rumble_gain_db),
            prompt_style_file: String::new(),
            hdr_mode: normalize_hdr_mode(&global.hdr_mode).to_owned(),
            hdr_peak_nits: normalize_hdr_peak_nits(global.hdr_peak_nits),
            monitor_size: None,
        }
    }
}

impl EffectiveConfig {
    /// The built-in profile this configuration represents (`series-s`, `series-x`, or `whiskey`),
    /// or `None` for Custom.
    pub fn locked_profile(&self) -> Option<&'static str> {
        if normalize_dynamic_profile(&self.dynamic_profile) != "off" {
            return None;
        }
        locked_profile(
            &self.console_profile,
            self.rt_enabled,
            self.render_scale,
            self.fps_title_native,
            self.fps_limit,
            &self.present_mode,
            &self.shadow_scale,
            self.mip_drop,
            self.max_tex_dim,
            self.streaming_budget_mb,
            self.sharpen,
            &self.aniso,
            &self.scaling_filter,
            &self.output_resolution,
            &self.vrs_mode,
            self.quad_sample_fades,
            controller_native(&self.trigger_haptics, &self.controller_lightbar),
            self.xdsp_reverb,
            HdrChoice::of(&self.hdr_mode, self.hdr_peak_nits),
        )
    }

    /// Returns `true` only for the locked 1:1 console profiles (`series-s` / `series-x`),
    /// excluding the non-1:1 `whiskey` profile (#457).
    pub fn is_console_locked_profile(&self) -> bool {
        matches!(self.locked_profile(), Some("series-s" | "series-x"))
    }
}

/// Applies per-title overrides (`eff`) and non-persistent per-launch overrides (Diagnostic /
/// PortWatch modes) before writing `overlay.conf`.
///
/// INVARIANT (#320): Every per-title override field resolved into [`EffectiveConfig`] must be
/// reflected in `overlay.conf` so `overlay.conf` never diverges from `LaunchPlan` env vars, and
/// PortWatch modes normalize every benchmark-affecting knob deterministically.
pub fn effective_overlay_config(global: &GlobalConfig, eff: &EffectiveConfig) -> GlobalConfig {
    let mut out = global.clone();
    out.backend = default_vulkan_backend();
    out.console_profile = eff.console_profile.clone();
    out.render_scale = eff.render_scale;
    out.fps_limit = eff.fps_limit;
    out.fps_title_native = eff.fps_title_native;
    out.cache_dir = eff.cache_dir.clone();
    out.data_dir = eff.data_dir.clone();
    out.extra_args = eff.extra_args.clone();
    out.scaling_filter = eff.scaling_filter.clone();
    out.legacy_upscaler = None;
    out.legacy_present_filter = None;
    out.mip_drop = eff.mip_drop;
    out.max_tex_dim = eff.max_tex_dim;
    out.streaming_budget_mb = eff.streaming_budget_mb;
    out.shadow_scale = eff.shadow_scale.clone();
    out.vrs_mode = eff.vrs_mode.clone();
    out.dynamic_profile = eff.dynamic_profile.clone();
    out.trigger_haptics = eff.trigger_haptics.clone();
    out.controller_lightbar = eff.controller_lightbar.clone();
    out.hdr_mode = eff.hdr_mode.clone();
    out.hdr_peak_nits = eff.hdr_peak_nits;
    if eff.launch_mode.eq_ignore_ascii_case("diagnostic") {
        out.mini_hud = "detailed".to_owned();
    } else if eff.launch_mode.eq_ignore_ascii_case("portwatch_rt_on")
        || eff.launch_mode.eq_ignore_ascii_case("portwatch_rt_off")
    {
        out.console_profile = "series-x".to_owned();
        out.output_resolution = "3840x2160".to_owned();
        out.render_scale = LOCKED_RENDER_SCALE;
        out.present_mode = "immediate".to_owned();
        // ... and the console's own present scaling (#216, #339).
        out.scaling_filter = "scale".to_owned();
        out.sharpen = 0.0;
        out.aniso = "off".to_owned();
        out.mip_drop = 0;
        out.max_tex_dim = 0;
        out.streaming_budget_mb = 0;
        out.shadow_scale = "native".to_owned();
        out.rt_enabled = eff.launch_mode.eq_ignore_ascii_case("portwatch_rt_on");
        // PortWatch measures the console's own shading (#214): VRS stays native.
        out.vrs_mode = "native".to_owned();
        // INVARIANT (#211): Dynamic Profile governor is force-disabled in PortWatch runs.
        out.dynamic_profile = "off".to_owned();
        out.quad_sample_fades = true;
        out.trigger_haptics = "medium".to_owned();
        out.controller_lightbar = "dynamic".to_owned();
        out.xdsp_reverb = true;
        // INVARIANT (#217): PortWatch captures stay deterministic 8-bit sRGB on every host.
        out.hdr_mode = "sdr".to_owned();
        // INVARIANT (#218): PortWatch benchmark runs execute uncapped (`fps_limit = 0`) so guest
        // frame-token waits never throttle benchmark throughput.
        out.fps_limit = 0;
        out.fps_title_native = false;
        if out.mini_hud.trim().is_empty() || out.mini_hud.eq_ignore_ascii_case("off") {
            out.mini_hud = "compact".to_owned();
        }
    }
    out
}

/// Returns the canonical launch mode (`normal`, `diagnostic`, `portwatch_rt_on`,
/// `portwatch_rt_off`), migrating legacy `"pw_rt_on"` / `"pw_rt_off"` spellings (`#433`).
pub fn normalize_launch_mode(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "diagnostic" => "diagnostic",
        "portwatch_rt_on" | "pw_rt_on" => "portwatch_rt_on",
        "portwatch_rt_off" | "pw_rt_off" => "portwatch_rt_off",
        _ => "normal",
    }
}

/// Returns the canonical console hardware target (`series-s` or `series-x`); `"custom"` is never
/// a valid console target (locked vs Custom mode is determined by [`GlobalConfig::locked_profile`],
/// `#433`).
pub fn normalize_console_profile(raw: &str) -> &'static str {
    if raw.trim().eq_ignore_ascii_case("series-s") {
        "series-s"
    } else {
        "series-x"
    }
}

/// Returns the canonical dynamic-range mode (`auto`, `hdr10`, `sdr`); unknown values become `auto`
/// (vkback `hdr::Mode::parse` reads the same words).
pub fn normalize_hdr_mode(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "hdr10" | "hdr" | "pq" => "hdr10",
        "sdr" | "off" => "sdr",
        _ => "auto",
    }
}

/// HDR peak nits on the GUI's grid: 400..=2000 in steps of 100.
pub fn normalize_hdr_peak_nits(v: u32) -> u32 {
    (v.clamp(400, 2000) + 50) / 100 * 100
}

/// The HDR settings a locked profile checks (#217).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HdrChoice<'a> {
    pub mode: &'a str,
    pub peak_nits: u32,
}

impl<'a> HdrChoice<'a> {
    pub fn of(mode: &'a str, peak_nits: u32) -> Self {
        HdrChoice { mode, peak_nits }
    }

    /// The Series S / X values: `auto` at 1000 nits peak (#217).
    fn native(self) -> bool {
        normalize_hdr_mode(self.mode) == "auto"
            && normalize_hdr_peak_nits(self.peak_nits) == HDR_PEAK_NITS_DEFAULT
    }
}

/// Returns the canonical scaling filter id (`scale`, `spatial`, `blit`); unknown values (including
/// the retired `fsr`) become `scale`, the console-native filter. `bilinear` reads as `blit`.
pub fn normalize_scaling_filter(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "spatial" => "spatial",
        "blit" | "bilinear" => "blit",
        _ => "scale",
    }
}

/// Maps the pre-#339 `upscaler` / `present_filter` pair to the unified `scaling_filter`:
/// `upscaler = spatial` -> `spatial`; `upscaler = bilinear` or `present_filter = blit` -> `blit`;
/// everything else (`auto`, the retired `fsr`, missing) -> `scale`.
pub fn migrate_legacy_scaling_filter(
    upscaler: Option<&str>,
    present_filter: Option<&str>,
) -> &'static str {
    let up = upscaler.map(|u| u.trim().to_ascii_lowercase());
    let pf = present_filter.map(|p| p.trim().to_ascii_lowercase());
    match (up.as_deref(), pf.as_deref()) {
        (Some("spatial"), _) => "spatial",
        (Some("bilinear" | "blit"), _) | (_, Some("blit" | "bilinear")) => "blit",
        _ => "scale",
    }
}

/// Returns the canonical launcher shell mode (`auto`, `desktop`, `leanback`); unknown values become
/// `auto`.
pub fn normalize_shell_mode(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "desktop" => "desktop",
        "leanback" => "leanback",
        _ => "auto",
    }
}

/// Returns the canonical update channel (`stable`, `beta`); unknown values become `stable`.
pub fn normalize_update_channel(raw: &str) -> &'static str {
    if raw.trim().eq_ignore_ascii_case("beta") {
        "beta"
    } else {
        "stable"
    }
}

/// Clamps the launcher UI white level to `80..=400` nits.
pub fn normalize_ui_nits(v: u32) -> u32 {
    v.clamp(80, 400)
}

/// Returns the canonical VRS mode id (`native`, `off`); unknown values become `native`.
pub fn normalize_vrs_mode(raw: &str) -> &'static str {
    if raw.trim().eq_ignore_ascii_case("off") {
        "off"
    } else {
        "native"
    }
}

/// Returns the canonical closed-loop Dynamic Profile governor mode (`off`, `30`, `45`, `60`).
pub fn normalize_dynamic_profile(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "30" => "30",
        "45" => "45",
        "60" | "on" | "true" | "1" => "60",
        _ => "off",
    }
}

/// Returns the canonical trigger haptics id (`strong`, `medium`, `weak`, `off`) as
/// `BOXON_DS_TRIGGER_STRENGTH` reads it; unknown values become `medium`, the console default.
pub fn normalize_trigger_haptics(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "strong" => "strong",
        "weak" | "low" => "weak",
        "off" | "0" | "none" | "false" => "off",
        _ => "medium",
    }
}

/// Returns the canonical lightbar id (`dynamic`, `off`, `blue`, `red`, `green`, `white`, `purple`) as
/// `BOXON_DS_LIGHTBAR` reads it; unknown values become `dynamic`.
pub fn normalize_controller_lightbar(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "0" | "none" => "off",
        "blue" => "blue",
        "red" => "red",
        "green" => "green",
        "white" => "white",
        "purple" => "purple",
        _ => "dynamic",
    }
}

/// The rumble gain in dB the runtime accepts (`-30` to `6`); anything else is `0`, unchanged.
pub fn normalize_rumble_gain(db: f32) -> f32 {
    if db.is_finite() {
        db.clamp(-30.0, 6.0)
    } else {
        0.0
    }
}

/// Whether the controller settings are the console's own: medium trigger haptics, dynamic lightbar.
/// A locked Series S/X profile requires it.
pub fn controller_native(trigger_haptics: &str, controller_lightbar: &str) -> bool {
    normalize_trigger_haptics(trigger_haptics) == "medium"
        && normalize_controller_lightbar(controller_lightbar) == "dynamic"
}

/// Human-readable summary of a built-in profile (`series-s`, `series-x`, or `whiskey`), derived
/// from the same invariants [`locked_profile`] checks. `None` for anything else (`custom`, unknown).
pub fn canonical_profile_summary(profile: &str) -> Option<String> {
    if profile.trim() == "whiskey" {
        return Some(format!(
            "Whiskey — Max FPS (non-1:1) · 1920x1080 ({WHISKEY_RENDER_SCALE:.2}× / 960×544 internal) · \
             RT Off · Half Shadows · Mip Drop 1 · Bilinear Blit · Dry XDsp · Uncapped Immediate"
        ));
    }
    let (_, output) = LOCKED_PROFILES
        .iter()
        .find(|(id, _)| *id == profile.trim())?;
    Some(format!(
        "{output} · {LOCKED_RENDER_SCALE:.2}× scale · Title Native pacing · RT On · \
         HDR10 Auto ({HDR_PEAK_NITS_DEFAULT} nits) · Mailbox"
    ))
}

/// Largest explicit `streaming_budget_mb` (mirrors `vkback::streambudget::MAX_EXPLICIT_MB`).
const MAX_STREAMING_BUDGET_MB: u32 = 16384;

/// Parses `streaming_budget_mb`: `auto` (any case) or `0` is auto (`0`), a number is MiB clamped to
/// [`MAX_STREAMING_BUDGET_MB`]. Same grammar as `vkback::streambudget::parse_mb` (#272).
fn parse_streaming_budget_mb(v: &str) -> Option<u32> {
    let v = v.trim();
    if v.eq_ignore_ascii_case("auto") {
        Some(0)
    } else {
        v.parse::<u32>()
            .ok()
            .map(|mb| mb.min(MAX_STREAMING_BUDGET_MB))
    }
}

pub(crate) fn deserialize_streaming_budget_mb<'de, D>(
    deserializer: D,
) -> std::result::Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Repr {
        Num(i64),
        Text(String),
    }
    match Repr::deserialize(deserializer)? {
        Repr::Num(n) => {
            Ok(u32::try_from(n.clamp(0, i64::from(MAX_STREAMING_BUDGET_MB))).unwrap_or(0))
        }
        Repr::Text(t) => parse_streaming_budget_mb(&t).ok_or_else(|| {
            serde::de::Error::custom(format!(
                "streaming_budget_mb must be `auto` or a number of MiB, got `{t}`"
            ))
        }),
    }
}

/// Normalizes `shadow_scale` to `"quarter"`, `"half"`, or `"native"` (#503),
/// matching `vkback::config_overlay::apply_conf_text`.
pub fn normalize_shadow_scale(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "quarter" | "25" => "quarter",
        "half" | "50" => "half",
        _ => "native",
    }
}

/// Normalizes `max_tex_dim` (`0` = off/native, or `256..=8192` px, #503),
/// matching `vkback::config_overlay::apply_conf_text`.
pub fn normalize_max_tex_dim(raw: u32) -> u32 {
    if (256..=8192).contains(&raw) { raw } else { 0 }
}

pub(crate) fn deserialize_max_tex_dim<'de, D>(
    deserializer: D,
) -> std::result::Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Repr {
        Num(i64),
        Text(String),
    }
    match Repr::deserialize(deserializer)? {
        Repr::Num(n) => Ok(u32::try_from(n).map_or(0, normalize_max_tex_dim)),
        Repr::Text(t) => {
            let trimmed = t.trim();
            if trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("auto")
                || trimmed == "0"
            {
                Ok(0)
            } else if let Ok(dim) = trimmed.parse::<u32>() {
                Ok(normalize_max_tex_dim(dim))
            } else {
                Err(serde::de::Error::custom(format!(
                    "max_tex_dim must be `off` or a pixel dimension (256..=8192), got `{t}`"
                )))
            }
        }
    }
}

fn deserialize_scaling_filter<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = Option::<String>::deserialize(deserializer)?;
    Ok(normalize_scaling_filter(raw.as_deref().unwrap_or("scale")).to_owned())
}

/// Reads a retired string key (`upscaler`, `present_filter`) without ever failing the whole file:
/// anything that is not a string is ignored.
fn deserialize_legacy_text<'de, D>(deserializer: D) -> std::result::Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Legacy {
        Text(String),
        Other(serde::de::IgnoredAny),
    }
    Ok(match Legacy::deserialize(deserializer)? {
        Legacy::Text(text) => Some(text),
        Legacy::Other(_) => None,
    })
}

/// Reads `[key_bindings]` without ever failing the whole file (#274).
///
/// INVARIANT (#274): `backend::get_bootstrap` loads the config with
/// `unwrap_or_default()`, so one value `KeyEntry` cannot hold (`a = [70000]`,
/// `a = [-1]`, `a = [true]`, `key_bindings = 5`) would otherwise reset *every*
/// launcher setting, and the next save would write the defaults over the file.
/// A bad key becomes an entry `Bindings::resolve` cannot use (the action keeps
/// its defaults and the view reports it); a value that is not a list, or a
/// `key_bindings` that is not a table, is ignored.
fn deserialize_key_bindings<'de, D>(deserializer: D) -> std::result::Result<Overrides, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use boxon_core::key_bindings::KeyEntry;
    use serde::de::IgnoredAny;

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Entry {
        Key(KeyEntry),
        Other(IgnoredAny),
    }
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum List {
        Keys(Vec<Entry>),
        Other(IgnoredAny),
    }
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Table {
        Actions(std::collections::BTreeMap<String, List>),
        Other(IgnoredAny),
    }

    let Table::Actions(actions) = Table::deserialize(deserializer)? else {
        return Ok(Overrides::new());
    };
    Ok(actions
        .into_iter()
        .filter_map(|(id, list)| match list {
            List::Keys(entries) => Some((
                id,
                entries
                    .into_iter()
                    .map(|e| match e {
                        Entry::Key(key) => key,
                        Entry::Other(_) => KeyEntry::Legacy("(not a key)".to_owned()),
                    })
                    .collect(),
            )),
            List::Other(_) => None,
        })
        .collect())
}

/// Reads `[controller]` without ever failing the whole file (#284).
///
/// INVARIANT (#284): as for `[key_bindings]` (#274), `backend::get_bootstrap`
/// loads the config with `unwrap_or_default()`, so one value
/// `ControllerSettings` cannot hold (`player_leds = "blink"`,
/// `deadzone = "x"`, a remap entry that is not a string) would otherwise
/// reset every launcher setting. Each field that does not read keeps its
/// default, a remap entry that is not a string is dropped (unknown ids are
/// reported by `ControllerSettings::notes` and dropped by `normalized`), and
/// a `controller` that is not a table is ignored.
///
/// INVARIANT (#297): `calibration` is read value by value ([`prune`]): a bad
/// value keeps its default and its device's other values, and a device entry
/// that is not a table is dropped, never the whole `[controller]`. `#284`'s
/// `deadzone` / `outer_threshold` become both sticks' dead zone and outer
/// range of the `all` calibration unless one is already set.
fn deserialize_controller<'de, D>(
    deserializer: D,
) -> std::result::Result<ControllerSettings, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let Ok(toml::Value::Table(table)) = toml::Value::deserialize(deserializer) else {
        return Ok(ControllerSettings::default());
    };
    let mut table = table;
    migrate_stick_shape(&mut table);
    let mut usable = toml::Table::new();
    for (key, mut value) in table {
        if key == "calibration" {
            if let toml::Value::Table(devices) = value {
                let kept: toml::Table = devices
                    .into_iter()
                    .filter_map(|(device, cal)| {
                        let parses = |v: toml::Value| v.try_into::<PadCal>().is_ok();
                        Some((device, prune(cal, &parses)?))
                    })
                    .collect();
                usable.insert(key, toml::Value::Table(kept));
            }
            continue;
        }
        if key == "profiles"
            && let toml::Value::Table(profiles) = &mut value
        {
            profiles.retain(|_, profile| profile.is_table());
            for (_, profile) in profiles.iter_mut() {
                if let toml::Value::Table(parts) = profile {
                    parts.retain(|_, part| part.is_table());
                    for (_, part) in parts.iter_mut() {
                        if let toml::Value::Table(entries) = part {
                            entries.retain(|_, v| v.is_str());
                        }
                    }
                }
            }
        }
        let one = toml::Table::from_iter([(key.clone(), value.clone())]);
        if toml::Value::Table(one)
            .try_into::<ControllerSettings>()
            .is_ok()
        {
            usable.insert(key, value);
        }
    }
    Ok(toml::Value::Table(usable).try_into().unwrap_or_default())
}

/// What of `value` a type reads, value by value: `parses` says whether a
/// candidate (placed where `value` sits in the whole) reads. A table keeps
/// each entry that reads with the ones kept before it (recursively, so a
/// nested bad value drops alone); anything else is kept whole or dropped.
fn prune(value: toml::Value, parses: &dyn Fn(toml::Value) -> bool) -> Option<toml::Value> {
    if parses(value.clone()) {
        return Some(value);
    }
    let toml::Value::Table(table) = value else {
        return None;
    };
    let mut kept = toml::Table::new();
    for (key, entry) in table {
        let base = kept.clone();
        let with = |v: toml::Value| {
            let mut t = base.clone();
            t.insert(key.clone(), v);
            parses(toml::Value::Table(t))
        };
        if let Some(entry) = prune(entry, &with) {
            kept.insert(key, entry);
        }
    }
    let kept = toml::Value::Table(kept);
    parses(kept.clone()).then_some(kept)
}

/// `#284` kept one dead zone and outer threshold for both sticks of every
/// pad (`controller.deadzone`, `controller.outer_threshold`); `#297` keeps
/// them in the `all` calibration. Moved there unless `all` already has
/// sticks of its own; a value that is not a number is dropped.
fn migrate_stick_shape(table: &mut toml::Table) {
    let number = |v: Option<toml::Value>| match v {
        Some(toml::Value::Float(f)) => Some(f),
        Some(toml::Value::Integer(i)) => Some(i as f64),
        _ => None,
    };
    let deadzone = number(table.remove("deadzone"));
    let outer = number(table.remove("outer_threshold"));
    if deadzone.is_none() && outer.is_none() {
        return;
    }
    let calibration = table
        .entry("calibration")
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    let Some(calibration) = calibration.as_table_mut() else {
        return;
    };
    let all = calibration
        .entry(ALL_DEVICES)
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    let Some(all) = all.as_table_mut() else {
        return;
    };
    if all.contains_key("left") || all.contains_key("right") {
        return;
    }
    let mut stick = toml::Table::new();
    if let Some(d) = deadzone {
        stick.insert("deadzone".into(), toml::Value::Float(d));
    }
    if let Some(o) = outer {
        stick.insert("outer".into(), toml::Value::Float(o));
    }
    all.insert("left".into(), toml::Value::Table(stick.clone()));
    all.insert("right".into(), toml::Value::Table(stick));
}

fn default_vulkan_backend() -> String {
    "vulkan".to_owned()
}

fn deserialize_vulkan_backend<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let _ = Option::<String>::deserialize(deserializer)?;
    Ok(default_vulkan_backend())
}

fn deserialize_ignored_backend<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let _ = Option::<String>::deserialize(deserializer)?;
    Ok(None)
}

/// Loads [`GlobalConfig`] from TOML, returning defaults if the file is absent.
pub fn load_global_config(path: &Path) -> Result<GlobalConfig> {
    match std::fs::read_to_string(path) {
        Ok(text) => {
            let mut cfg: GlobalConfig = toml::from_str(&text)
                .with_context(|| format!("parsing global config {}", path.display()))?;
            cfg.migrate();
            Ok(cfg)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(GlobalConfig::default()),
        Err(e) => Err(e).with_context(|| format!("reading global config {}", path.display())),
    }
}

/// Atomically writes [`GlobalConfig`] as TOML.
pub fn save_global_config(path: &Path, cfg: &GlobalConfig) -> Result<()> {
    write_toml_atomic(path, cfg)
}

/// Loads per-title overrides for `title_id` from `<dir>/<TITLE_ID>.toml`.
pub fn load_title_override(dir: &Path, title_id: &str) -> Result<TitleOverrideConfig> {
    let path = dir.join(format!("{title_id}.toml"));
    match std::fs::read_to_string(&path) {
        Ok(text) => toml::from_str(&text)
            .with_context(|| format!("parsing title override {}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(TitleOverrideConfig::default()),
        Err(e) => Err(e).with_context(|| format!("reading title override {}", path.display())),
    }
}

/// Atomically writes per-title overrides for `title_id` into `<dir>/<TITLE_ID>.toml`.
pub fn save_title_override(dir: &Path, title_id: &str, ov: &TitleOverrideConfig) -> Result<()> {
    let path = dir.join(format!("{title_id}.toml"));
    write_toml_atomic(&path, ov)
}

/// Deletes any saved per-title override file so `title_id` inherits global defaults again.
pub fn reset_title_override(dir: &Path, title_id: &str) -> Result<()> {
    let path = dir.join(format!("{title_id}.toml"));
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("removing title override {}", path.display())),
    }
}

fn write_toml_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let text = toml::to_string_pretty(value)?;
    write_text_atomic(path, &text)
}

pub(crate) fn write_text_atomic(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, text)
        .and_then(|()| std::fs::rename(&tmp, path))
        .with_context(|| format!("writing {}", path.display()))
}

/// Whether these settings are exactly one of the built-in profiles (`series-s`, `series-x`, or
/// `whiskey`).
///
/// `series-s` and `series-x` are locked 1:1 console profiles; `whiskey` is the non-1:1 max-FPS
/// profile (#457). Changing any tuning knob moves the user to Custom (`None`).
#[allow(clippy::too_many_arguments)]
pub fn locked_profile(
    console: &str,
    rt_enabled: bool,
    render_scale: f32,
    fps_title_native: bool,
    fps_limit: u32,
    present_mode: &str,
    shadow_scale: &str,
    mip_drop: u8,
    max_tex_dim: u32,
    streaming_budget_mb: u32,
    sharpen: f32,
    aniso: &str,
    scaling_filter: &str,
    output_resolution: &str,
    vrs_mode: &str,
    quad_sample_fades: bool,
    controller_native: bool,
    xdsp_reverb: bool,
    hdr: HdrChoice<'_>,
) -> Option<&'static str> {
    let native = rt_enabled
        && quad_sample_fades
        && controller_native
        && hdr.native()
        && xdsp_reverb
        && normalize_scaling_filter(scaling_filter) == "scale"
        && fps_title_native
        && present_mode.trim().eq_ignore_ascii_case("mailbox")
        && normalize_shadow_scale(shadow_scale) == "native"
        && mip_drop == 0
        && normalize_max_tex_dim(max_tex_dim) == 0
        && streaming_budget_mb == 0
        && sharpen <= 0.05
        && aniso.trim().eq_ignore_ascii_case("off")
        && normalize_vrs_mode(vrs_mode) == "native";
    if native {
        // Internal render scale and external display output are separate. The game's
        // FSR DLL measures Quality as a 1.5x upscale (0.67 internal): 1280x720 ->
        // 1920x1080 on Series S, 2560x1440 -> 3840x2160 on Series X. The `max`
        // preset (4K internal) is a benchmark, not the console's native mode.
        let quality = (render_scale - LOCKED_RENDER_SCALE).abs() <= 0.015;
        return LOCKED_PROFILES
            .iter()
            .find(|(id, output)| *id == console.trim() && *output == output_resolution.trim())
            .filter(|_| quality)
            .map(|(id, _)| *id);
    }
    // INVARIANT (#457): `whiskey` is the non-1:1 max-FPS profile; mutating any single knob below
    // transitions cleanly to Custom (`None`).
    let is_whiskey = console.trim() == "series-s"
        && output_resolution.trim() == "1920x1080"
        && (render_scale - WHISKEY_RENDER_SCALE).abs() <= 0.015
        && !rt_enabled
        && !fps_title_native
        && fps_limit == 0
        && present_mode.trim().eq_ignore_ascii_case("immediate")
        && normalize_shadow_scale(shadow_scale) == "half"
        && mip_drop == 1
        && normalize_max_tex_dim(max_tex_dim) == 0
        && streaming_budget_mb == 0
        && sharpen <= 0.05
        && aniso.trim().eq_ignore_ascii_case("off")
        && normalize_scaling_filter(scaling_filter) == "blit"
        && normalize_vrs_mode(vrs_mode) == "native"
        && !quad_sample_fades
        && controller_native
        && !xdsp_reverb
        && hdr.native();
    is_whiskey.then_some("whiskey")
}

/// Atomically writes `<config_dir>/overlay.conf` in the `vkback` overlay format.
pub fn write_overlay_conf(config_dir: &Path, cfg: &GlobalConfig) -> Result<()> {
    let present_mode = match cfg.present_mode.trim().to_ascii_lowercase().as_str() {
        "mailbox" => "mailbox",
        "fifo" => "fifo",
        _ => "immediate",
    };
    let aniso = match cfg.aniso.trim().to_ascii_lowercase().as_str() {
        "4x" => "4x",
        "8x" => "8x",
        "16x" => "16x",
        _ => "off",
    };
    let sharpen = if cfg.sharpen <= 0.05 {
        "off".to_owned()
    } else {
        format!("{:.1}", cfg.sharpen.clamp(0.1, 1.0))
    };
    let refresh_mb = match cfg.refresh_mb {
        32 | 64 | 128 | 256 => cfg.refresh_mb,
        _ => 64,
    };
    let mini_hud = match cfg.mini_hud.trim().to_ascii_lowercase().as_str() {
        "compact" => "compact",
        "detailed" => "detailed",
        _ => "off",
    };
    let output_res = if cfg.output_resolution.trim().is_empty() {
        "1920x1080"
    } else {
        cfg.output_resolution.trim()
    };
    let console = if cfg.console_profile == "series-s" {
        "series-s"
    } else {
        "series-x"
    };
    let fps_str = if cfg.fps_title_native {
        "native".to_owned()
    } else if cfg.fps_limit == 0 {
        "uncapped".to_owned()
    } else {
        cfg.fps_limit.to_string()
    };
    let profile_mode = cfg.locked_profile().unwrap_or("custom");
    let scale = format!("{:.2}", cfg.render_scale.clamp(0.5, 1.0));
    let mip_drop = cfg.mip_drop.min(3);
    let max_tex_dim = match normalize_max_tex_dim(cfg.max_tex_dim) {
        0 => "off".to_owned(),
        dim => dim.to_string(),
    };
    let streaming_budget_mb = match cfg.streaming_budget_mb.min(16384) {
        0 => "auto".to_owned(),
        mb => mb.to_string(),
    };
    let shadow_scale = normalize_shadow_scale(&cfg.shadow_scale);
    let rt_enabled = if cfg.rt_enabled { "true" } else { "false" };
    let vrs_mode = normalize_vrs_mode(&cfg.vrs_mode);
    let quad_sample_fades = if cfg.quad_sample_fades { "on" } else { "off" };
    // INVARIANT (#339): vkback only reads `present_filter` (`scale` | `blit`) from `overlay.conf`;
    // `spatial` (Catmull-Rom + RCAS) is the `scale` present plus the `VKB_UPSCALER` env the
    // launcher exports, so it is written as `scale`.
    let present_filter = if cfg.resolved_scaling_filter() == "blit" {
        "blit"
    } else {
        "scale"
    };
    let hdr_mode = normalize_hdr_mode(&cfg.hdr_mode);
    let hdr_peak_nits = normalize_hdr_peak_nits(cfg.hdr_peak_nits);
    let mouse = cfg.mouse_stick_config();
    let mouse_camera = if mouse.enabled { "true" } else { "false" };
    let mouse_invert_y = if mouse.invert_y { "true" } else { "false" };
    let sprint_mode = if mouse.sprint_toggle { "toggle" } else { "hold" };
    let rumble_gain_db = normalize_rumble_gain(cfg.rumble_gain_db);
    let control_legend = if cfg.control_legend { "true" } else { "false" };
    let dyn_norm = if profile_mode != "custom" {
        "off"
    } else {
        normalize_dynamic_profile(&cfg.dynamic_profile)
    };
    let (dynamic_profile, dynamic_target_line) = match dyn_norm {
        "30" | "45" | "60" => ("on", format!("dynamic_target_fps = {dyn_norm}\n")),
        _ => ("off", String::new()),
    };
    let body = format!(
        "# Boxon in-game overlay configuration\n\
         present_mode = {present_mode}\n\
         aniso = {aniso}\n\
         mip_lod_bias = 0.00\n\
         sharpen = {sharpen}\n\
         refresh_mb = {refresh_mb}\n\
         mini_hud = {mini_hud}\n\
         control_legend = {control_legend}\n\
         mouse_camera = {mouse_camera}\n\
         mouse_sensitivity = {:.2}\n\
         mouse_ads_scale = {:.2}\n\
         mouse_deadzone = {:.2}\n\
         mouse_curve = {:.2}\n\
         mouse_smoothing_ms = {:.1}\n\
         mouse_invert_y = {mouse_invert_y}\n\
         sprint_mode = {sprint_mode}\n\
         rumble_gain_db = {:.1}\n\
         render_scale = {scale}\n\
         output_resolution = {output_res}\n\
         console_profile = {console}\n\
         profile_mode = {profile_mode}\n\
         fps_limit = {fps_str}\n\
         mip_drop = {mip_drop}\n\
         max_tex_dim = {max_tex_dim}\n\
         streaming_budget_mb = {streaming_budget_mb}\n\
         shadow_scale = {shadow_scale}\n\
         rt_enabled = {rt_enabled}\n\
         vrs_mode = {vrs_mode}\n\
         quad_sample_fades = {quad_sample_fades}\n\
         present_filter = {present_filter}\n\
         dynamic_profile = {dynamic_profile}\n\
         {dynamic_target_line}\
         hdr_mode = {hdr_mode}\n\
         hdr_peak_nits = {hdr_peak_nits}\n",
        mouse.sensitivity,
        mouse.ads_sensitivity_scale,
        mouse.deadzone_comp,
        mouse.exponent,
        mouse.smoothing_ms,
        rumble_gain_db,
    );
    write_text_atomic(&config_dir.join("overlay.conf"), &body)
}

/// Normalizes keyboard binding preset to `"universal"` or `"legacy"` (`#515`).
pub fn normalize_key_preset(s: &str) -> &'static str {
    if s.trim().eq_ignore_ascii_case("legacy") {
        "legacy"
    } else {
        "universal"
    }
}

/// Normalizes sprint mode to `"hold"` or `"toggle"` (`#515`).
pub fn normalize_sprint_mode(s: &str) -> &'static str {
    if s.trim().eq_ignore_ascii_case("toggle") {
        "toggle"
    } else {
        "hold"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inheritance_global_defaults_and_per_title_overrides_and_reset() {
        let dir = tempfile::tempdir().unwrap();
        let global_path = dir.path().join("boxon-gui.toml");
        let titles_dir = dir.path().join("titles");

        let global = GlobalConfig {
            backend: "vulkan".to_owned(),
            console_profile: "series-x".to_owned(),
            render_scale: 0.85,
            fps_limit: 60,
            extra_args: vec!["--global-flag".to_owned()],
            ..GlobalConfig::default()
        };
        save_global_config(&global_path, &global).unwrap();
        let loaded_global = load_global_config(&global_path).unwrap();
        assert_eq!(loaded_global, global);

        let ov = TitleOverrideConfig {
            fps_limit: Some(120),
            console_profile: Some("series-s".to_owned()),
            ..TitleOverrideConfig::default()
        };
        save_title_override(&titles_dir, "CAFE1111", &ov).unwrap();
        let loaded_ov = load_title_override(&titles_dir, "CAFE1111").unwrap();

        let eff = EffectiveConfig::resolve(&loaded_global, Some(&loaded_ov));
        assert_eq!(eff.backend, "vulkan");
        assert_eq!(eff.render_scale, 0.85);
        assert_eq!(eff.fps_limit, 120);
        assert_eq!(eff.console_profile, "series-s");
        assert_eq!(eff.extra_args, vec!["--global-flag"]);

        reset_title_override(&titles_dir, "CAFE1111").unwrap();
        let after_reset = load_title_override(&titles_dir, "CAFE1111").unwrap();
        let eff_reset = EffectiveConfig::resolve(&loaded_global, Some(&after_reset));
        assert_eq!(eff_reset.fps_limit, 60);
        assert_eq!(eff_reset.console_profile, "series-x");
    }

    #[test]
    fn write_overlay_conf_formats_keys_and_uncapped_fps() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig {
            mini_hud: "detailed".to_owned(),
            present_mode: "mailbox".to_owned(),
            output_resolution: "2560x1440".to_owned(),
            aniso: "8x".to_owned(),
            sharpen: 0.4,
            refresh_mb: 128,
            fps_limit: 0,
            render_scale: 0.85,
            console_profile: "series-s".to_owned(),
            ..GlobalConfig::default()
        };
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("present_mode = mailbox"));
        assert!(body.contains("aniso = 8x"));
        assert!(body.contains("sharpen = 0.4"));
        assert!(body.contains("refresh_mb = 128"));
        assert!(body.contains("mini_hud = detailed"));
        assert!(body.contains("render_scale = 0.85"));
        assert!(body.contains("output_resolution = 2560x1440"));
        assert!(body.contains("console_profile = series-s"));
        assert!(body.contains("fps_limit = uncapped"));
        assert!(body.contains("profile_mode = custom"));
        assert!(body.contains("quad_sample_fades = on"));

        cfg.sharpen = 0.0;
        cfg.fps_limit = 60;
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body_off = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body_off.contains("sharpen = off"));
        assert!(body_off.contains("fps_limit = 60"));

        cfg.fps_title_native = true;
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body_native = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body_native.contains("fps_limit = native"));
    }

    #[test]
    fn locked_console_profiles_write_native_scale_and_profile_mode() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig {
            console_profile: "series-s".to_owned(),
            output_resolution: "1920x1080".to_owned(),
            present_mode: "mailbox".to_owned(),
            shadow_scale: "native".to_owned(),
            render_scale: 0.67,
            fps_title_native: true,
            sharpen: 0.0,
            aniso: "off".to_owned(),
            ..GlobalConfig::default()
        };
        assert_eq!(cfg.locked_profile(), Some("series-s"));
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("render_scale = 0.67"));
        assert!(body.contains("fps_limit = native"));
        assert!(body.contains("profile_mode = series-s"));
        assert!(body.contains("sharpen = off"));
        assert!(body.contains("aniso = off"));

        // Changing any native knob moves the user to Custom.
        cfg.sharpen = 0.3;
        assert_eq!(cfg.locked_profile(), None);
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("profile_mode = custom"));
        assert!(body.contains("sharpen = 0.3"));

        cfg.sharpen = 0.0;
        cfg.output_resolution = "3840x2160".to_owned();
        assert_eq!(cfg.locked_profile(), None);
        cfg.console_profile = "series-x".to_owned();
        assert_eq!(cfg.locked_profile(), Some("series-x"));
        cfg.render_scale = 1.0;
        assert_eq!(
            cfg.locked_profile(),
            None,
            "4K internal is the max preset, not native"
        );
        cfg.render_scale = 0.67;
        assert_eq!(cfg.locked_profile(), Some("series-x"));
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("render_scale = 0.67"));
        assert!(body.contains("profile_mode = series-x"));
        assert!(body.contains("vrs_mode = native"));

        // VRS (#214): `off` is a Custom-only choice; the Series profiles lock `native`.
        cfg.vrs_mode = "off".to_owned();
        assert_eq!(cfg.locked_profile(), None);
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("vrs_mode = off") && body.contains("profile_mode = custom"));
        cfg.vrs_mode = "bogus".to_owned();
        assert_eq!(
            cfg.locked_profile(),
            Some("series-x"),
            "an unknown value is native"
        );
        assert_eq!(normalize_vrs_mode(" OFF "), "off");
    }

    #[test]
    fn portwatch_forces_vrs_native() {
        let global = GlobalConfig {
            launch_mode: "portwatch_rt_on".to_owned(),
            vrs_mode: "off".to_owned(),
            ..GlobalConfig::default()
        };
        let eff = EffectiveConfig::resolve(&global, None);
        assert_eq!(eff.vrs_mode, "off");
        assert_eq!(effective_overlay_config(&global, &eff).vrs_mode, "native");
    }

    /// #215: the locked Series S/X profiles carry the quad sample fades on; turning them off is Custom
    /// and `overlay.conf` says so.
    #[test]
    fn quad_sample_fades_is_locked_on_by_a_profile_and_off_means_custom() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig {
            console_profile: "series-s".to_owned(),
            output_resolution: "1920x1080".to_owned(),
            present_mode: "mailbox".to_owned(),
            shadow_scale: "native".to_owned(),
            render_scale: 0.67,
            fps_title_native: true,
            sharpen: 0.0,
            aniso: "off".to_owned(),
            ..GlobalConfig::default()
        };
        assert!(cfg.quad_sample_fades, "on by default");
        assert_eq!(cfg.locked_profile(), Some("series-s"));
        cfg.quad_sample_fades = false;
        assert_eq!(cfg.locked_profile(), None);
        assert_eq!(EffectiveConfig::resolve(&cfg, None).locked_profile(), None);
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("quad_sample_fades = off") && body.contains("profile_mode = custom"));
        // An older config file without the key loads as on.
        let old: GlobalConfig = toml::from_str("console_profile = \"series-s\"\n").unwrap();
        assert!(old.quad_sample_fades);
    }

    /// #222: the locked Series S/X profiles carry medium trigger haptics and the dynamic lightbar;
    /// anything else is Custom, and an older config file without the keys loads as the default.
    #[test]
    fn controller_haptics_default_to_the_console_and_leave_a_locked_profile_when_changed() {
        let mut cfg = GlobalConfig {
            console_profile: "series-x".to_owned(),
            output_resolution: "3840x2160".to_owned(),
            present_mode: "mailbox".to_owned(),
            render_scale: 0.67,
            fps_title_native: true,
            ..GlobalConfig::default()
        };
        assert_eq!(cfg.trigger_haptics, "medium");
        assert_eq!(cfg.controller_lightbar, "dynamic");
        assert_eq!(cfg.locked_profile(), Some("series-x"));
        for haptics in ["strong", "weak", "off"] {
            cfg.trigger_haptics = haptics.to_owned();
            let eff = EffectiveConfig::resolve(&cfg, None);
            assert_eq!(cfg.locked_profile(), None, "{haptics}");
            assert_eq!(eff.locked_profile(), None, "{haptics}");
        }
        cfg.trigger_haptics = "Medium ".to_owned();
        assert_eq!(cfg.locked_profile(), Some("series-x"), "case is ignored");
        cfg.controller_lightbar = "red".to_owned();
        assert_eq!(cfg.locked_profile(), None);
        let eff = EffectiveConfig::resolve(&cfg, None);
        assert_eq!(eff.trigger_haptics, "medium");
        assert_eq!(eff.controller_lightbar, "red");

        let toml = "console_profile = \"series-s\"\n";
        let old: GlobalConfig = toml::from_str(toml).unwrap();
        assert_eq!(old.trigger_haptics, "medium");
        assert_eq!(old.controller_lightbar, "dynamic");
    }

    /// #284: a config written by the #222 / #274 launchers (haptics, lightbar, scancode and legacy
    /// key bindings, no `[controller]` table, no rumble gain) loads unchanged with controller defaults,
    /// and a saved controller table round-trips through TOML in canonical form.
    #[test]
    fn configs_from_before_284_migrate_and_controller_settings_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("boxon-gui.toml");
        std::fs::write(
            &path,
            "trigger_haptics = \"weak\"\ncontroller_lightbar = \"red\"\nkey_layout = \"azerty\"\n\
             [key_bindings]\na = [57]\nx = [\"M\"]\n",
        )
        .unwrap();
        let mut cfg = load_global_config(&path).unwrap();
        assert_eq!(
            (
                cfg.trigger_haptics.as_str(),
                cfg.controller_lightbar.as_str()
            ),
            ("weak", "red")
        );
        assert_eq!(cfg.controller, ControllerSettings::default());
        assert_eq!(cfg.rumble_gain_db, 0.0);
        assert_eq!(cfg.key_bindings_env(), "layout=azerty;a=39;x=27");
        let eff = EffectiveConfig::resolve(&cfg, None);
        assert_eq!(eff.controller_env, ControllerSettings::default().to_env());

        cfg.rumble_gain_db = -99.0;
        cfg.controller.bind("all", "paddle1", "a").unwrap();
        cfg.controller.bind("switch_pro", "misc1", "view").unwrap();
        cfg.controller.nintendo_labels = true;
        let mut cal = PadCal::default();
        cal.left.deadzone = 0.15;
        cal.right.gate = boxon_core::controller::calibrate::Gate::Octagon;
        cfg.controller.set_calibration("all", cal).unwrap();
        cfg.controller
            .reset_calibration("057e:2009:a0ab51123456")
            .unwrap();
        cfg.controller.prompt_style = boxon_core::controller::PromptStyle::Nintendo;
        cfg.controller.mapping_db = "/home/u/pads.txt".to_owned();
        cfg.migrate();
        assert_eq!(cfg.rumble_gain_db, -30.0);
        save_global_config(&path, &cfg).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("[controller.profiles.all.buttons]"), "{text}");
        assert!(text.contains("[controller.calibration.all.left]"), "{text}");
        let back = load_global_config(&path).unwrap();
        assert_eq!(back, cfg);
        // A hand-edited unknown profile is dropped on load.
        std::fs::write(
            &path,
            format!("{text}\n[controller.profiles.wii.buttons]\na = \"b\"\n"),
        )
        .unwrap();
        assert_eq!(
            load_global_config(&path).unwrap().controller,
            cfg.controller
        );
    }

    /// #284: a bad `[controller]` value keeps that field's default and never resets the other
    /// launcher settings (the same rule as `[key_bindings]`, #274).
    #[test]
    fn a_bad_controller_value_never_resets_the_config() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("boxon-gui.toml");
        std::fs::write(
            &path,
            "fps_limit = 30\n\
             [controller]\nplayer_leds = \"blink\"\ndeadzone = \"x\"\nnintendo_labels = true\n\
             prompt_style = \"playstation\"\nmapping_db = 7\n\
             [controller.profiles.all.buttons]\na = 3\nb = \"a\"\n\
             [controller.profiles.dualsense]\nbuttons = \"touchpad\"\n",
        )
        .unwrap();
        let cfg = load_global_config(&path).unwrap();
        assert_eq!(cfg.fps_limit, 30);
        let c = &cfg.controller;
        assert_eq!(c.player_leds, ControllerSettings::default().player_leds);
        assert!(
            c.calibration.is_empty(),
            "a bad legacy dead zone is dropped"
        );
        assert!(c.nintendo_labels);
        assert_eq!(
            c.prompt_style,
            boxon_core::controller::PromptStyle::PlayStation
        );
        assert_eq!(c.mapping_db, "");
        assert_eq!(c.profiles.len(), 1);
        assert_eq!(c.profiles["all"].buttons.len(), 1);
        assert_eq!(c.profiles["all"].buttons["b"], "a");

        std::fs::write(&path, "fps_limit = 30\ncontroller = 5\n").unwrap();
        let cfg = load_global_config(&path).unwrap();
        assert_eq!(
            (cfg.fps_limit, cfg.controller),
            (30, ControllerSettings::default())
        );
    }

    /// #222: what the launcher exports is what `dualsense_output` parses.
    #[test]
    fn controller_haptics_ids_are_the_ones_the_runtime_parses() {
        for (raw, id) in [
            ("strong", "strong"),
            ("Weak", "weak"),
            ("low", "weak"),
            ("OFF", "off"),
            ("none", "off"),
            ("medium", "medium"),
            ("bogus", "medium"),
            ("", "medium"),
        ] {
            assert_eq!(normalize_trigger_haptics(raw), id, "{raw:?}");
        }
        for (raw, id) in [
            ("dynamic", "dynamic"),
            ("off", "off"),
            ("Blue", "blue"),
            ("red", "red"),
            ("green", "green"),
            ("white", "white"),
            ("PURPLE", "purple"),
            ("bogus", "dynamic"),
        ] {
            assert_eq!(normalize_controller_lightbar(raw), id, "{raw:?}");
        }
    }

    /// #219: the locked Series S/X profiles carry the hardware convolution reverb on; bypassing it
    /// (a dry mix) is Custom, and an older config file without the key loads as on.
    #[test]
    fn xdsp_reverb_is_locked_on_by_a_profile_and_bypass_means_custom() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig {
            console_profile: "series-x".to_owned(),
            output_resolution: "3840x2160".to_owned(),
            present_mode: "mailbox".to_owned(),
            shadow_scale: "native".to_owned(),
            render_scale: 0.67,
            fps_title_native: true,
            sharpen: 0.0,
            aniso: "off".to_owned(),
            ..GlobalConfig::default()
        };
        assert!(cfg.xdsp_reverb, "on by default");
        assert_eq!(cfg.locked_profile(), Some("series-x"));
        cfg.xdsp_reverb = false;
        assert_eq!(cfg.locked_profile(), None);
        let eff = EffectiveConfig::resolve(&cfg, None);
        assert!(!eff.xdsp_reverb);
        assert_eq!(eff.locked_profile(), None);
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("profile_mode = custom"));
        let old: GlobalConfig = toml::from_str("console_profile = \"series-x\"\n").unwrap();
        assert!(old.xdsp_reverb);
        let saved: GlobalConfig = toml::from_str(&toml::to_string(&cfg).unwrap()).unwrap();
        assert!(!saved.xdsp_reverb, "the choice round-trips");
    }

    /// #217: `hdr_mode` / peak: `auto` / 1000 by default and locked by the Series profiles, anything
    /// else is Custom, PortWatch forces SDR, both go to `overlay.conf` normalized, and an older config
    /// file without the keys loads as the defaults. The retired paper-white key is ignored on load and
    /// never written.
    #[test]
    fn hdr_settings_lock_normalize_and_reach_overlay_conf() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig {
            console_profile: "series-x".to_owned(),
            output_resolution: "3840x2160".to_owned(),
            present_mode: "mailbox".to_owned(),
            render_scale: 0.67,
            fps_title_native: true,
            ..GlobalConfig::default()
        };
        assert_eq!((cfg.hdr_mode.as_str(), cfg.hdr_peak_nits), ("auto", 1000));
        assert_eq!(cfg.locked_profile(), Some("series-x"));
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(
            body.contains("hdr_mode = auto\nhdr_peak_nits = 1000\n")
                && !body.contains("paper_white"),
            "{body}"
        );
        for (mode, peak) in [("hdr10", 1000), ("sdr", 1000), ("auto", 1400)] {
            cfg.hdr_mode = mode.to_owned();
            cfg.hdr_peak_nits = peak;
            assert_eq!(cfg.locked_profile(), None, "{mode} {peak} is Custom");
        }
        cfg.hdr_mode = "PQ".to_owned();
        cfg.hdr_peak_nits = 1449;
        let eff = EffectiveConfig::resolve(&cfg, None);
        assert_eq!((eff.hdr_mode.as_str(), eff.hdr_peak_nits), ("hdr10", 1400));
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(
            body.contains("hdr_mode = hdr10\nhdr_peak_nits = 1400\n")
                && !body.contains("paper_white"),
            "{body}"
        );
        assert_eq!(normalize_hdr_mode("nonsense"), "auto");
        assert_eq!(
            (normalize_hdr_peak_nits(0), normalize_hdr_peak_nits(99_999)),
            (400, 2000)
        );
        // PortWatch is SDR whatever the setting.
        cfg.launch_mode = "portwatch_rt_on".to_owned();
        let eff = EffectiveConfig::resolve(&cfg, None);
        assert_eq!(effective_overlay_config(&cfg, &eff).hdr_mode, "sdr");
        // An older config file without the keys loads as the defaults.
        let old: GlobalConfig = toml::from_str("console_profile = \"series-s\"\n").unwrap();
        assert_eq!((old.hdr_mode.as_str(), old.hdr_peak_nits), ("auto", 1000));
        // Migration: a config saved while the paper-white control existed still loads (the key is
        // ignored), keeps its other HDR choices, is still the locked profile, and is not re-saved
        // with the key.
        let migrated: GlobalConfig = toml::from_str(
            "console_profile = \"series-x\"\nhdr_mode = \"sdr\"\nhdr_peak_nits = 1400\nhdr_paper_white_nits = 250\n",
        )
        .unwrap();
        assert_eq!(
            (migrated.hdr_mode.as_str(), migrated.hdr_peak_nits),
            ("sdr", 1400)
        );
        assert!(
            !toml::to_string(&migrated).unwrap().contains("paper_white"),
            "a re-saved config drops the retired key"
        );
    }

    /// `scaling_filter` (#216, #339): `scale` by default and locked by the Series profiles (and
    /// PortWatch); `spatial` / `blit` mean Custom. `overlay.conf` carries only what vkback reads:
    /// `present_filter = scale` for `scale` and `spatial`, `blit` for `blit`.
    #[test]
    fn scaling_filter_is_locked_scale_by_a_profile_and_written_to_overlay_conf() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig::default();
        assert!(cfg.apply_locked_profile("series-x"));
        assert_eq!(cfg.scaling_filter, "scale");
        assert_eq!(cfg.locked_profile(), Some("series-x"));
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(
            body.contains("present_filter = scale\n") && body.contains("profile_mode = series-x")
        );
        assert!(!body.contains("upscaler"), "{body}");

        cfg.scaling_filter = "blit".to_owned();
        assert_eq!(cfg.locked_profile(), None, "bilinear is a Custom choice");
        assert_eq!(EffectiveConfig::resolve(&cfg, None).scaling_filter, "blit");
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("present_filter = blit\n") && body.contains("profile_mode = custom"));

        cfg.scaling_filter = "spatial".to_owned();
        assert_eq!(cfg.locked_profile(), None, "RCAS is a Custom choice");
        assert_eq!(
            EffectiveConfig::resolve(&cfg, None).scaling_filter,
            "spatial"
        );
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(
            body.contains("present_filter = scale\n") && body.contains("profile_mode = custom")
        );

        cfg.scaling_filter = "nonsense".to_owned();
        assert_eq!(EffectiveConfig::resolve(&cfg, None).scaling_filter, "scale");
        cfg.scaling_filter = "fsr".to_owned();
        assert_eq!(
            EffectiveConfig::resolve(&cfg, None).scaling_filter,
            "scale",
            "the retired FSR upscaler is dropped"
        );

        // PortWatch runs the console's own present scaling.
        cfg.scaling_filter = "blit".to_owned();
        cfg.launch_mode = "portwatch_rt_on".to_owned();
        let eff = EffectiveConfig::resolve(&cfg, None);
        assert_eq!(effective_overlay_config(&cfg, &eff).scaling_filter, "scale");
        // An older config file without the key loads as scale.
        let old: GlobalConfig = toml::from_str("console_profile = \"series-s\"\n").unwrap();
        assert_eq!(old.scaling_filter, "scale");
    }

    /// #339: pre-#339 `upscaler` / `present_filter` keys fold into `scaling_filter` on load, a
    /// re-saved file drops them, and `render_scale_auto` is silently ignored.
    #[test]
    fn legacy_upscaler_and_present_filter_migrate_to_scaling_filter() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("boxon-gui.toml");
        for (text, want) in [
            ("upscaler = \"spatial\"\n", "spatial"),
            (
                "upscaler = \"spatial\"\npresent_filter = \"blit\"\n",
                "spatial",
            ),
            ("upscaler = \"bilinear\"\n", "blit"),
            ("present_filter = \"blit\"\n", "blit"),
            ("upscaler = \"auto\"\npresent_filter = \"scale\"\n", "scale"),
            ("upscaler = \"fsr\"\n", "scale"),
            ("upscaler = 7\npresent_filter = true\n", "scale"),
            ("", "scale"),
            // An explicit new key wins over stale legacy ones.
            (
                "scaling_filter = \"blit\"\nupscaler = \"spatial\"\n",
                "blit",
            ),
            ("scaling_filter = \"bilinear\"\n", "blit"),
            ("scaling_filter = \"fsr\"\n", "scale"),
        ] {
            // Not yet migrated: the resolved value is already right for `EffectiveConfig`.
            let raw: GlobalConfig = toml::from_str(text).unwrap();
            assert_eq!(raw.resolved_scaling_filter(), want, "{text:?}");
            assert_eq!(
                EffectiveConfig::resolve(&raw, None).scaling_filter,
                want,
                "{text:?}"
            );

            std::fs::write(&path, text).unwrap();
            let cfg = load_global_config(&path).unwrap();
            assert_eq!(cfg.scaling_filter, want, "{text:?}");
            assert!(cfg.legacy_upscaler.is_none() && cfg.legacy_present_filter.is_none());
            save_global_config(&path, &cfg).unwrap();
            let saved = std::fs::read_to_string(&path).unwrap();
            assert!(!saved.contains("upscaler"), "{saved}");
            assert!(!saved.contains("present_filter"), "{saved}");
            assert!(
                saved.contains(&format!("scaling_filter = \"{want}\"")),
                "{saved}"
            );
            assert_eq!(load_global_config(&path).unwrap(), cfg, "{text:?}");
        }

        std::fs::write(&path, "render_scale_auto = true\nrender_scale = 0.8\n").unwrap();
        let cfg = load_global_config(&path).unwrap();
        assert_eq!(cfg.render_scale, 0.8);
        save_global_config(&path, &cfg).unwrap();
        assert!(
            !std::fs::read_to_string(&path)
                .unwrap()
                .contains("render_scale_auto")
        );

        assert_eq!(migrate_legacy_scaling_filter(None, None), "scale");
        assert_eq!(normalize_scaling_filter(" Spatial "), "spatial");
        assert_eq!(normalize_scaling_filter("BILINEAR"), "blit");
    }

    /// #339: the persisted shell / update / UI fields default cleanly, normalize on load and
    /// survive a save; the existing updater fields are kept.
    #[test]
    fn shell_ui_and_update_fields_default_normalize_and_round_trip() {
        let d = GlobalConfig::default();
        assert_eq!(
            (
                d.shell_mode.as_str(),
                d.ui_haptics,
                d.reduced_motion,
                d.ui_nits
            ),
            ("auto", true, false, 203)
        );
        assert_eq!(
            (
                d.update_channel.as_str(),
                d.auto_check_updates,
                d.active_preset_id.as_str()
            ),
            ("stable", true, "series-s")
        );
        assert!(d.skipped_update_version.is_empty());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("boxon-gui.toml");
        // INVARIANT (#382): legacy `ui_sounds` key in pre-fix configs is ignored cleanly on load
        // and omitted on re-save now that the no-op toggle is removed (Rule 15).
        std::fs::write(
            &path,
            "shell_mode = \"Leanback\"\nui_nits = 9000\nupdate_channel = \"nightly\"\n\
             ui_sounds = false\nreduced_motion = true\nactive_preset_id = \"mine\"\n",
        )
        .unwrap();
        let cfg = load_global_config(&path).unwrap();
        assert_eq!(cfg.shell_mode, "leanback");
        assert_eq!(cfg.ui_nits, 400);
        assert_eq!(cfg.update_channel, "stable");
        assert!(cfg.ui_haptics && cfg.reduced_motion);
        assert_eq!(cfg.active_preset_id, "mine");
        save_global_config(&path, &cfg).unwrap();
        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(
            !saved.contains("ui_sounds"),
            "legacy ui_sounds key must not be re-written: {saved}"
        );
        assert_eq!(load_global_config(&path).unwrap(), cfg);
        for (raw, want) in [
            ("desktop", "desktop"),
            ("LEANBACK", "leanback"),
            ("x", "auto"),
        ] {
            assert_eq!(normalize_shell_mode(raw), want);
        }
        assert_eq!(normalize_update_channel(" Beta "), "beta");
        assert_eq!(
            (
                normalize_ui_nits(0),
                normalize_ui_nits(203),
                normalize_ui_nits(999)
            ),
            (80, 203, 400)
        );
    }

    /// #339: a configuration matching the built-in Series S / X preset is the locked profile, and
    /// its summary is derived from the same invariants (never an FPS claim).
    #[test]
    fn locked_profiles_match_their_canonical_summary() {
        for (id, res) in [("series-s", "1920x1080"), ("series-x", "3840x2160")] {
            let mut cfg = GlobalConfig::default();
            assert!(cfg.apply_locked_profile(id));
            assert_eq!(cfg.locked_profile(), Some(id));
            assert_eq!(
                EffectiveConfig::resolve(&cfg, None).locked_profile(),
                Some(id)
            );
            let summary = canonical_profile_summary(id).unwrap();
            assert_eq!(
                summary,
                format!(
                    "{res} · 0.67× scale · Title Native pacing · RT On · HDR10 Auto (1000 nits) · Mailbox"
                )
            );
            assert!(
                !summary.contains("60 FPS") && !summary.contains("FPS"),
                "{summary}"
            );
        }
        assert_eq!(canonical_profile_summary("custom"), None);
        assert_eq!(canonical_profile_summary(""), None);
        let mut cfg = GlobalConfig::default();
        assert!(!cfg.apply_locked_profile("custom"));
        assert_eq!(
            cfg,
            GlobalConfig::default(),
            "an unknown id changes nothing"
        );
    }

    #[test]
    fn portwatch_overlay_config_forces_aniso_off_and_preserves_non_off_hud() {
        let global = GlobalConfig {
            launch_mode: "portwatch_rt_on".to_owned(),
            console_profile: "series-s".to_owned(),
            output_resolution: "1280x720".to_owned(),
            render_scale: 1.0,
            aniso: "16x".to_owned(),
            sharpen: 0.5,
            mini_hud: "off".to_owned(),
            ..GlobalConfig::default()
        };
        let eff = EffectiveConfig::resolve(&global, None);
        let ov_compact = effective_overlay_config(&global, &eff);
        assert_eq!(ov_compact.console_profile, "series-x");
        assert_eq!(ov_compact.output_resolution, "3840x2160");
        assert_eq!(ov_compact.render_scale, 0.67);
        assert_eq!(ov_compact.aniso, "off");
        assert_eq!(ov_compact.sharpen, 0.0);
        assert_eq!(ov_compact.mini_hud, "compact");

        let mut detailed_global = global.clone();
        detailed_global.mini_hud = "detailed".to_owned();
        let ov_detailed = effective_overlay_config(&detailed_global, &eff);
        assert_eq!(ov_detailed.mini_hud, "detailed");
    }

    #[test]
    fn overlay_conf_writes_low_vram_and_rt_keys() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = GlobalConfig {
            mip_drop: 1,
            streaming_budget_mb: 1024,
            shadow_scale: "half".to_owned(),
            rt_enabled: false,
            ..GlobalConfig::default()
        };
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("mip_drop = 1"));
        assert!(body.contains("streaming_budget_mb = 1024"));
        assert!(body.contains("shadow_scale = half"));
        assert!(body.contains("rt_enabled = false"));
    }

    #[test]
    fn streaming_budget_auto_and_numeric_forms_parse_and_write() {
        for (text, want) in [
            ("streaming_budget_mb = \"auto\"", 0),
            ("streaming_budget_mb = \"AUTO\"", 0),
            ("streaming_budget_mb = 0", 0),
            ("streaming_budget_mb = 1024", 1024),
            ("streaming_budget_mb = \"2048\"", 2048),
            ("streaming_budget_mb = 99999", 16384),
            ("streaming_budget_mb = -5", 0),
        ] {
            let cfg: GlobalConfig = toml::from_str(text).unwrap();
            assert_eq!(cfg.streaming_budget_mb, want, "{text}");
        }
        assert!(toml::from_str::<GlobalConfig>("streaming_budget_mb = \"lots\"").is_err());
        // The default is auto, and auto is written as the word, a number as the number.
        assert_eq!(GlobalConfig::default().streaming_budget_mb, 0);
        let dir = tempfile::tempdir().unwrap();
        write_overlay_conf(dir.path(), &GlobalConfig::default()).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("streaming_budget_mb = auto"));
        // A saved config round-trips (serialized as the number `0`, read back as auto).
        let saved = toml::to_string(&GlobalConfig::default()).unwrap();
        let back: GlobalConfig = toml::from_str(&saved).unwrap();
        assert_eq!(back.streaming_budget_mb, 0);
    }

    #[test]
    fn portwatch_effective_overlay_forces_matching_rt_enabled() {
        let global_on = GlobalConfig {
            launch_mode: "portwatch_rt_off".to_owned(),
            rt_enabled: true,
            ..GlobalConfig::default()
        };
        let eff_off = EffectiveConfig::resolve(&global_on, None);
        let ov_off = effective_overlay_config(&global_on, &eff_off);
        assert!(!ov_off.rt_enabled);

        let global_off = GlobalConfig {
            launch_mode: "portwatch_rt_on".to_owned(),
            rt_enabled: false,
            ..GlobalConfig::default()
        };
        let eff_on = EffectiveConfig::resolve(&global_off, None);
        let ov_on = effective_overlay_config(&global_off, &eff_on);
        assert!(ov_on.rt_enabled);
    }

    #[test]
    fn legacy_d3d12_backend_toml_normalizes_to_vulkan() {
        let dir = tempfile::tempdir().unwrap();
        let global_path = dir.path().join("boxon-gui.toml");
        std::fs::write(&global_path, "backend = \"d3d12\"\nfps_limit = 90\n").unwrap();
        let loaded = load_global_config(&global_path).unwrap();
        assert_eq!(loaded.backend, "vulkan");
        assert_eq!(loaded.fps_limit, 90);

        let titles_dir = dir.path().join("titles");
        std::fs::create_dir_all(&titles_dir).unwrap();
        std::fs::write(
            titles_dir.join("CAFE2222.toml"),
            "backend = \"d3d12\"\nfps_limit = 120\n",
        )
        .unwrap();
        let ov = load_title_override(&titles_dir, "CAFE2222").unwrap();
        assert_eq!(ov.backend, None);
        assert_eq!(ov.fps_limit, Some(120));

        let eff = EffectiveConfig::resolve(&loaded, Some(&ov));
        assert_eq!(eff.backend, "vulkan");
        assert_eq!(eff.fps_limit, 120);
    }

    /// #297: a bad calibration value drops alone (its device keeps every other value, other
    /// devices and settings are untouched), and #284's single dead zone / outer threshold become
    /// the `all` calibration's sticks.
    #[test]
    fn calibration_reads_leniently_and_the_284_dead_zone_migrates() {
        use boxon_core::controller::calibrate::Gate;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("boxon-gui.toml");
        std::fs::write(
            &path,
            "fps_limit = 30\n\
             [controller]\nnintendo_labels = true\ndeadzone = 0.12\nouter_threshold = 0.9\n\
             [controller.calibration.\"054c:0ce6\".left]\ndeadzone = \"lots\"\nanti_deadzone = 0.2\n\
             gate = \"hexagon\"\nx = { center = 0.03, min = \"low\" }\n\
             [controller.calibration.\"054c:0ce6\".right_trigger]\ndeadzone = 0.1\n\
             [controller.calibration.\"057e:2009\".right]\ngate = \"octagon\"\n\
             [controller.calibration.bogus]\nleft = 3\n",
        )
        .unwrap();
        let cfg = load_global_config(&path).unwrap();
        assert_eq!(cfg.fps_limit, 30);
        let c = &cfg.controller;
        assert!(c.nintendo_labels);
        let ds = c.calibration["054c:0ce6"];
        assert_eq!(ds.left.deadzone, 0.0, "the bad value keeps its default");
        assert_eq!(ds.left.anti_deadzone, 0.2);
        assert_eq!(ds.left.gate, Gate::Circle);
        assert_eq!((ds.left.x.center, ds.left.x.min), (0.03, -1.0));
        assert_eq!(ds.right_trigger.deadzone, 0.1);
        assert_eq!(c.calibration["057e:2009"].right.gate, Gate::Octagon);
        assert!(
            !c.calibration.contains_key("bogus"),
            "unknown device dropped"
        );
        let all = c.calibration["all"];
        assert_eq!((all.left.deadzone, all.left.outer), (0.12, 0.9));
        assert_eq!(all.right, all.left);
        // The run gets it through BOXON_PAD_CAL.
        let env = EffectiveConfig::resolve(&cfg, None).controller_env;
        let cal = &env.iter().find(|(k, _)| *k == "BOXON_PAD_CAL").unwrap().1;
        assert!(
            cal.contains("all=ls:0.12/0/0.9/circle,rs:0.12/0/0.9/circle"),
            "{cal}"
        );

        // An `all` with sticks of its own wins over the legacy keys.
        std::fs::write(
            &path,
            "[controller]\ndeadzone = 0.3\n[controller.calibration.all.left]\ndeadzone = 0.05\n",
        )
        .unwrap();
        let c = load_global_config(&path).unwrap().controller;
        assert_eq!(c.calibration["all"].left.deadzone, 0.05);
        assert_eq!(c.calibration["all"].right.deadzone, 0.0);
        std::fs::write(
            &path,
            "[controller]\ncalibration = 7\nnintendo_labels = true\n",
        )
        .unwrap();
        let c = load_global_config(&path).unwrap().controller;
        assert!(c.nintendo_labels && c.calibration.is_empty());
    }

    #[test]
    fn new_profiles_default_to_the_safe_series_s_profile() {
        let d = GlobalConfig::default();
        assert_eq!(d.console_profile, "series-s");
        assert!((d.render_scale - 0.67).abs() < 0.001);
        assert_eq!(d.output_resolution, "1920x1080");
        let eff = EffectiveConfig::resolve(&d, None);
        assert_eq!(eff.console_profile, "series-s");
    }

    #[test]
    fn legacy_config_without_telemetry_or_updater_keys_loads_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("boxon-gui.toml");
        std::fs::write(&path, "console_profile = \"series-x\"\n").unwrap();
        let cfg = load_global_config(&path).unwrap();
        assert_eq!(cfg.console_profile, "series-x");
        assert!(cfg.auto_check_updates);
        assert!(cfg.skipped_update_version.is_empty());
        assert!(cfg.telemetry_endpoint.is_empty());
    }

    #[test]
    fn effective_overlay_config_applies_title_overrides_and_portwatch_locks() {
        let global = GlobalConfig {
            console_profile: "series-s".to_owned(),
            render_scale: 0.67,
            fps_limit: 60,
            fps_title_native: true,
            present_mode: "fifo".to_owned(),
            scaling_filter: "spatial".to_owned(),
            quad_sample_fades: false,
            trigger_haptics: "off".to_owned(),
            controller_lightbar: "off".to_owned(),
            xdsp_reverb: false,
            ..GlobalConfig::default()
        };
        let ov = TitleOverrideConfig {
            console_profile: Some("series-x".to_owned()),
            render_scale: Some(0.85),
            fps_limit: Some(120),
            fps_title_native: Some(false),
            cache_dir: Some("/tmp/title-cache".to_owned()),
            ..TitleOverrideConfig::default()
        };
        let eff = EffectiveConfig::resolve(&global, Some(&ov));
        let overlay = effective_overlay_config(&global, &eff);
        assert_eq!(overlay.console_profile, "series-x");
        assert!((overlay.render_scale - 0.85).abs() < 0.001);
        assert_eq!(overlay.fps_limit, 120);
        assert!(!overlay.fps_title_native);
        assert_eq!(overlay.cache_dir, "/tmp/title-cache");

        // PortWatch normalizes every benchmark-affecting knob deterministically.
        let pw_global = GlobalConfig {
            launch_mode: "portwatch_rt_on".to_owned(),
            ..global
        };
        let pw_eff = EffectiveConfig::resolve(&pw_global, Some(&ov));
        let pw_overlay = effective_overlay_config(&pw_global, &pw_eff);
        assert_eq!(pw_overlay.console_profile, "series-x");
        assert_eq!(pw_overlay.present_mode, "immediate");
        assert_eq!(pw_overlay.scaling_filter, "scale");
        assert!(pw_overlay.quad_sample_fades);
        assert_eq!(pw_overlay.trigger_haptics, "medium");
        assert_eq!(pw_overlay.controller_lightbar, "dynamic");
        assert!(pw_overlay.xdsp_reverb);
        assert_eq!(pw_overlay.dynamic_profile, "off");
    }

    #[test]
    fn dynamic_profile_normalizes_writes_overlay_conf_and_locks_off_in_series_and_portwatch_211() {
        assert_eq!(normalize_dynamic_profile("30"), "30");
        assert_eq!(normalize_dynamic_profile("45"), "45");
        assert_eq!(normalize_dynamic_profile("on"), "60");
        assert_eq!(normalize_dynamic_profile("60"), "60");
        assert_eq!(normalize_dynamic_profile("bogus"), "off");

        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig::default();
        assert!(cfg.apply_locked_profile("series-x"));
        assert_eq!(cfg.dynamic_profile, "off");
        assert_eq!(cfg.locked_profile(), Some("series-x"));
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let locked_body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(locked_body.contains("dynamic_profile = off\n"));
        assert!(!locked_body.contains("dynamic_target_fps"));

        // Turning Dynamic Governor on automatically exits the locked Series X profile.
        cfg.dynamic_profile = "45".to_owned();
        assert_eq!(cfg.locked_profile(), None);
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let custom_body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(custom_body.contains("profile_mode = custom\n"));
        assert!(custom_body.contains("dynamic_profile = on\n"));
        assert!(custom_body.contains("dynamic_target_fps = 45\n"));

        // PortWatch always forces the governor off.
        let mut pw = cfg.clone();
        pw.launch_mode = "portwatch_rt_on".to_owned();
        let pw_eff = EffectiveConfig::resolve(&pw, None);
        let pw_ov = effective_overlay_config(&pw, &pw_eff);
        assert_eq!(pw_ov.dynamic_profile, "off");
    }

    #[test]
    fn migrate_normalizes_legacy_portwatch_and_custom_console_profile_433() {
        assert_eq!(normalize_launch_mode("pw_rt_on"), "portwatch_rt_on");
        assert_eq!(normalize_launch_mode("pw_rt_off"), "portwatch_rt_off");
        assert_eq!(normalize_launch_mode("portwatch_rt_on"), "portwatch_rt_on");
        assert_eq!(normalize_launch_mode("diagnostic"), "diagnostic");
        assert_eq!(normalize_launch_mode("bogus"), "normal");

        assert_eq!(normalize_console_profile("series-s"), "series-s");
        assert_eq!(normalize_console_profile("series-x"), "series-x");
        assert_eq!(normalize_console_profile("custom"), "series-x");

        let mut cfg = GlobalConfig {
            launch_mode: "pw_rt_off".to_owned(),
            console_profile: "custom".to_owned(),
            ..Default::default()
        };
        cfg.migrate();
        assert_eq!(cfg.launch_mode, "portwatch_rt_off");
        assert_eq!(cfg.console_profile, "series-x");
    }

    #[test]
    fn whiskey_profile_round_trip_overlay_conf_and_custom_transition_457() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig::default();
        assert!(cfg.apply_locked_profile("whiskey"));
        assert_eq!(cfg.locked_profile(), Some("whiskey"));
        let eff = EffectiveConfig::resolve(&cfg, None);
        assert_eq!(eff.locked_profile(), Some("whiskey"));
        assert!(!eff.is_console_locked_profile());

        // TOML round-trip preserves Whiskey recognition.
        let path = dir.path().join("boxon-gui.toml");
        save_global_config(&path, &cfg).unwrap();
        let loaded = load_global_config(&path).unwrap();
        assert_eq!(loaded.locked_profile(), Some("whiskey"));

        // overlay.conf emits every Whiskey knob accurately.
        write_overlay_conf(dir.path(), &loaded).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        for expected in [
            "profile_mode = whiskey\n",
            "console_profile = series-s\n",
            "output_resolution = 1920x1080\n",
            "render_scale = 0.50\n",
            "fps_limit = uncapped\n",
            "present_mode = immediate\n",
            "present_filter = blit\n",
            "rt_enabled = false\n",
            "shadow_scale = half\n",
            "mip_drop = 1\n",
            "quad_sample_fades = off\n",
            "vrs_mode = native\n",
            "dynamic_profile = off\n",
        ] {
            assert!(body.contains(expected), "missing `{expected}` in:\n{body}");
        }

        // Mutating any single Whiskey knob transitions cleanly to Custom (`None`).
        type Mutator = (&'static str, fn(&mut GlobalConfig));
        let mutations: &[Mutator] = &[
            ("console_profile", |c| c.console_profile = "series-x".into()),
            ("output_resolution", |c| c.output_resolution = "2560x1440".into()),
            ("render_scale", |c| c.render_scale = 0.67),
            ("rt_enabled", |c| c.rt_enabled = true),
            ("shadow_scale", |c| c.shadow_scale = "native".into()),
            ("mip_drop", |c| c.mip_drop = 0),
            ("max_tex_dim", |c| c.max_tex_dim = 512),
            ("quad_sample_fades", |c| c.quad_sample_fades = true),
            ("xdsp_reverb", |c| c.xdsp_reverb = true),
            ("scaling_filter", |c| c.scaling_filter = "scale".into()),
            ("present_mode", |c| c.present_mode = "mailbox".into()),
            ("fps_title_native", |c| c.fps_title_native = true),
            ("fps_limit", |c| c.fps_limit = 60),
            ("vrs_mode", |c| c.vrs_mode = "off".into()),
            ("aniso", |c| c.aniso = "4x".into()),
            ("sharpen", |c| c.sharpen = 0.5),
            ("streaming_budget_mb", |c| c.streaming_budget_mb = 2048),
            ("dynamic_profile", |c| c.dynamic_profile = "60".into()),
        ];
        for &(label, mutate) in mutations {
            let mut m = cfg.clone();
            mutate(&mut m);
            assert_eq!(
                m.locked_profile(),
                None,
                "mutating {label} on Whiskey must transition to Custom"
            );
        }
    }

    #[test]
    fn low_vram_playability_knobs_serialize_and_lock_cleanly_503() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = GlobalConfig {
            mip_drop: 3,
            max_tex_dim: 512,
            shadow_scale: "quarter".to_owned(),
            rt_enabled: false,
            ..GlobalConfig::default()
        };

        let eff = EffectiveConfig::resolve(&cfg, None);
        assert_eq!(eff.mip_drop, 3);
        assert_eq!(eff.max_tex_dim, 512);
        assert_eq!(eff.shadow_scale, "quarter");

        write_overlay_conf(dir.path(), &effective_overlay_config(&cfg, &eff)).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("mip_drop = 3\n"), "overlay.conf:\n{body}");
        assert!(body.contains("max_tex_dim = 512\n"), "overlay.conf:\n{body}");
        assert!(body.contains("shadow_scale = quarter\n"), "overlay.conf:\n{body}");

        // PortWatch resets all three low-VRAM playability knobs deterministically.
        let mut pw_cfg = cfg.clone();
        pw_cfg.launch_mode = "portwatch_rt_on".to_owned();
        let pw_eff = EffectiveConfig::resolve(&pw_cfg, None);
        let pw_ov = effective_overlay_config(&pw_cfg, &pw_eff);
        assert_eq!(pw_ov.mip_drop, 0);
        assert_eq!(pw_ov.max_tex_dim, 0);
        assert_eq!(pw_ov.shadow_scale, "native");

        // TOML deserializes `"off"` / `"auto"` / numeric / out-of-range max_tex_dim cleanly.
        let parsed_off: GlobalConfig = toml::from_str("max_tex_dim = \"off\"\n").unwrap();
        assert_eq!(parsed_off.max_tex_dim, 0);
        let parsed_auto: GlobalConfig = toml::from_str("max_tex_dim = \"auto\"\n").unwrap();
        assert_eq!(parsed_auto.max_tex_dim, 0);
        let parsed_num: GlobalConfig = toml::from_str("max_tex_dim = 1024\n").unwrap();
        assert_eq!(parsed_num.max_tex_dim, 1024);
        let parsed_oob: GlobalConfig = toml::from_str("max_tex_dim = 64\n").unwrap();
        assert_eq!(parsed_oob.max_tex_dim, 0);

        // Mutating max_tex_dim on locked console profiles transitions cleanly to Custom.
        for id in ["series-s", "series-x"] {
            let mut locked = GlobalConfig::default();
            assert!(locked.apply_locked_profile(id));
            assert_eq!(locked.locked_profile(), Some(id));
            locked.max_tex_dim = 1024;
            assert_eq!(locked.locked_profile(), None, "{id} with max_tex_dim must be Custom");
        }
    }

    #[test]
    fn kbm_phase4_config_overlay_conf_and_preset_env_parity_515() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig::default();
        assert_eq!(cfg.key_preset, "universal");
        assert!(cfg.mouse_camera);
        assert!(!cfg.control_legend);
        assert_eq!(cfg.key_bindings_env(), "");

        cfg.key_preset = "legacy".to_owned();
        cfg.mouse_camera = false;
        cfg.mouse_sensitivity = 1.50;
        cfg.mouse_ads_scale = 0.50;
        cfg.mouse_deadzone = 0.25;
        cfg.mouse_curve = 1.25;
        cfg.mouse_invert_y = true;
        cfg.sprint_mode = "toggle".to_owned();
        cfg.control_legend = true;

        assert!(
            cfg.key_bindings_env().contains("preset=legacy"),
            "legacy preset must serialize into BOXON_KEY_BINDINGS"
        );
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let text = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        for needle in [
            "control_legend = true",
            "mouse_camera = false",
            "mouse_sensitivity = 1.50",
            "mouse_ads_scale = 0.50",
            "mouse_deadzone = 0.25",
            "mouse_curve = 1.25",
            "mouse_invert_y = true",
            "sprint_mode = toggle",
        ] {
            assert!(text.contains(needle), "overlay.conf missing `{needle}`:\n{text}");
        }
        let parsed = boxon_core::live_config::parse_mouse_overlay_conf(
            &text,
            boxon_core::mouse_stick::MouseStickConfig::default(),
        );
        assert_eq!(parsed, cfg.mouse_stick_config());
    }
}
