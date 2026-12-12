//! HDR10 output (#217): the run's dynamic-range settings, what the title is told by
//! `XDisplayTryEnableHdrMode`, the swapchain colour-space negotiation, the HDR10 mastering metadata,
//! and the SMPTE ST.2084 (PQ) / BT.709 -> BT.2020 reference math that `shaders/present_scale.comp`
//! is held to (`present/compose/tests.rs`).
//!
//! Ownership and dataflow:
//! - [`Settings`] come from the launcher's environment (`BOXON_HDR` = `auto` | `hdr10` | `sdr`,
//!   `BOXON_HDR_NITS` = peak nits; boxon-gui `runner.rs` always exports both), read once
//!   ([`Settings::get`]). SDR white is not a setting: [`SDR_REFERENCE_WHITE_NITS`].
//! - The title asks through boxon-hle `display.rs` -> boxon-gpu-vk `vklive` -> `OP_LIVE_HDR` ->
//!   [`title_query`], on the title's thread. The first answer is latched (a title is never told HDR
//!   and then SDR): with `auto` / `hdr10` it probes the display once ([`display_probe`], a throwaway
//!   surface on the same WSI path the presenter uses) and reports HDR10 only when an HDR10 surface
//!   format the compositor can present is offered ([`hdr10_path_format`]) and the presenter has not
//!   reported its HDR compositor missing ([`set_compositor`]).
//! - The presenter (`present/swapchain.rs`, the renderer thread) reads the latch ([`title_state`]) when
//!   it makes a swapchain: [`want_hdr10_swapchain`] + [`pick_surface_format`] pick the format (HDR10 only on a device that can blit into it, [`hdr10_path_format`]), and an
//!   HDR10 swapchain gets [`metadata`]. The compositor then encodes PQ (`present/compose.rs`
//!   `Output::Pq`).
//!
//! INVARIANT (#217): the title is told HDR10 only if a probe found an HDR10 surface format, and the
//! SDR (`SRGB_NONLINEAR`) path is unchanged whenever the mode is `sdr` or `auto` resolved to SDR.
use ash::vk;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// `BOXON_HDR`: the dynamic-range mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// HDR10 when the display offers it (the Series S / X profile setting), else SDR.
    #[default]
    Auto,
    /// HDR10 whenever the display offers it, also for a title that stays SDR (its frames are then
    /// PQ-encoded at [`SDR_REFERENCE_WHITE_NITS`]); refused with a log line when the display offers none.
    Hdr10,
    /// SDR always (PortWatch, and the `Force SDR` choice).
    Sdr,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Mode::Auto),
            "hdr10" | "hdr" | "pq" => Some(Mode::Hdr10),
            "sdr" | "off" => Some(Mode::Sdr),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Auto => "auto",
            Mode::Hdr10 => "hdr10",
            Mode::Sdr => "sdr",
        }
    }
}

/// Peak brightness range and default (nits; the GUI's slider: 400..=2000 step 100).
pub const PEAK_NITS_MIN: f32 = 400.0;
pub const PEAK_NITS_MAX: f32 = 2000.0;
pub const PEAK_NITS_DEFAULT: f32 = 1000.0;
/// Where SDR white lands in HDR10: 203 nits, the ITU-R BT.2408 HDR reference white (SDR content, the
/// UI plane and the overlays composited into PQ; the clip point of a PQ scene shown on an SDR
/// swapchain). Deliberately not configurable: a title calibrates its own brightness from the peak
/// nits Boxon reports (`BOXON_HDR_NITS`), so a paper-white slider would only fight it.
///
/// INVARIANT (#217): the one definition of SDR white in the absolute (1.0 = 10000 nits) working
/// space. `present_scale.comp` (`p.hdr.x`), `blend.frag` (`pq_white`), the live-shot PQ decode and the
/// CPU reference (`compose.rs`) all derive from it; there is no second source (the former
/// `BOXON_HDR_PAPER_WHITE` / `hdr_paper_white_nits` control is gone; old configs that still hold the
/// key are ignored). Pinned by `hdr::tests::sdr_reference_white_is_bt2408`.
pub const SDR_REFERENCE_WHITE_NITS: f32 = 203.0;
/// Minimum display luminance reported to the title and in the metadata: the GDK's own default
/// `minToneMapLuminance` (0.01 nits; public `XDisplayTryEnableHdrMode` documentation).
pub const MIN_NITS: f32 = 0.01;
/// scRGB's reference white: 1.0 in an scRGB (linear BT.709, FP16) image is 80 nits.
pub const SCRGB_WHITE_NITS: f32 = 80.0;
/// PQ's absolute range: code 1.0 is 10000 nits.
pub const PQ_MAX_NITS: f32 = 10000.0;

/// The run's HDR settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub mode: Mode,
    pub peak_nits: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            mode: Mode::Auto,
            peak_nits: PEAK_NITS_DEFAULT,
        }
    }
}

fn nits(raw: Option<&str>, lo: f32, hi: f32, default: f32) -> f32 {
    raw.and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map_or(default, |v| v.clamp(lo, hi))
}

impl Settings {
    /// From the two variables' values: an unset or unknown mode is `auto` (the GUI default, so a
    /// CLI run without the launcher behaves as the GUI's default, rule 10); the peak is clamped to its
    /// range, an unparsable one takes the default.
    pub fn parse(mode: Option<&str>, peak: Option<&str>) -> Settings {
        Settings {
            mode: mode.and_then(Mode::parse).unwrap_or_default(),
            peak_nits: nits(peak, PEAK_NITS_MIN, PEAK_NITS_MAX, PEAK_NITS_DEFAULT),
        }
    }

    /// The process's settings (read once): each `BOXON_HDR*` variable, else its `overlay.conf` key
    /// (`hdr_mode`, `hdr_peak_nits`; boxon-gui writes both the same, so a CLI
    /// run reading only `overlay.conf` gets the GUI's choice, rule 10), else the default.
    pub fn get() -> &'static Settings {
        static S: OnceLock<Settings> = OnceLock::new();
        S.get_or_init(|| {
            let [mode, peak] = crate::config_overlay::hdr_conf();
            Settings::parse(
                crate::envc!("BOXON_HDR").ok().or(mode.as_deref()),
                crate::envc!("BOXON_HDR_NITS").ok().or(peak.as_deref()),
            )
        })
    }
}

/// `XDisplayHdrModeResult` (public GDK `XDisplay.h`: `enum class XDisplayHdrModeResult : uint32_t
/// { Unknown = 0, Enabled = 1, Disabled = 2 }`).
pub const HDR_RESULT_UNKNOWN: u32 = 0;
pub const HDR_RESULT_ENABLED: u32 = 1;
pub const HDR_RESULT_DISABLED: u32 = 2;

/// What `XDisplayTryEnableHdrMode` returns: the result and, when enabled, the
/// `XDisplayHdrModeInfo` (`minToneMapLuminance`, `maxToneMapLuminance`,
/// `maxFullFrameToneMapLuminance`, nits).
#[derive(Clone, Debug, PartialEq)]
pub struct TitleAnswer {
    pub result: u32,
    pub info: [f32; 3],
    pub reason: String,
}

/// Whether the presenter's HDR compositor (the `rgba16f` PQ pipeline; the only thing that can
/// encode PQ or decode an HDR scene) is known to exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compositor {
    /// The presenter has not been made yet (the usual state at the title's first query): the display
    /// probe has already required what the compositor needs ([`hdr10_path_format`]).
    Unknown,
    Available,
    /// The presenter could not make it: HDR10 would show black for the whole run.
    Unavailable,
}

static COMPOSITOR: AtomicU8 = AtomicU8::new(0);

/// The presenter's report (`Presenter::new`, and when its HDR pipeline cannot be built): whether the
/// HDR compositor exists. Read by [`title_query`], so a title not yet asked is told SDR when it does not.
pub fn set_compositor(ok: bool) {
    COMPOSITOR.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
}

fn compositor() -> Compositor {
    match COMPOSITOR.load(Ordering::Relaxed) {
        1 => Compositor::Available,
        2 => Compositor::Unavailable,
        _ => Compositor::Unknown,
    }
}

/// The answer for `s` given what the display probe found (`Ok(offers HDR10 with a path the
/// compositor can write)`, or why it could not tell) and the compositor's state. Pure;
/// [`title_query`] latches it.
///
/// INVARIANT (#217): the title is never told HDR10 when the presenter's compositor is known not to
/// exist: its frames would be shown black for the whole run (`compose::Frame::blit_may_copy_source`).
pub fn answer(s: &Settings, display: Result<bool, String>, comp: Compositor) -> TitleAnswer {
    let disabled = |reason: String| TitleAnswer {
        result: HDR_RESULT_DISABLED,
        info: [0.0; 3],
        reason,
    };
    match (s.mode, display) {
        (Mode::Sdr, _) => disabled("BOXON_HDR=sdr".into()),
        (m, Ok(true)) if comp == Compositor::Unavailable => disabled(format!(
            "{}: the display offers HDR10 but the presenter's HDR compositor could not be made",
            m.as_str()
        )),
        (_, Ok(true)) => TitleAnswer {
            result: HDR_RESULT_ENABLED,
            info: [MIN_NITS, s.peak_nits, s.peak_nits],
            reason: format!(
                "{}: the display offers HDR10 (ST.2084, BT.2020)",
                s.mode.as_str()
            ),
        },
        (Mode::Hdr10, Ok(false)) => disabled(
            "BOXON_HDR=hdr10 refused: the display/compositor offers no HDR10 surface format".into(),
        ),
        (Mode::Auto, Ok(false)) => {
            disabled("auto: the display/compositor offers no HDR10 surface format".into())
        }
        (m, Err(e)) => disabled(format!("{}: the HDR10 probe failed ({e})", m.as_str())),
    }
}

/// What the title was told, as the presenter needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TitleHdr {
    /// The title never asked (it renders SDR).
    NotAsked,
    Sdr,
    Hdr10,
}

static TITLE: OnceLock<TitleAnswer> = OnceLock::new();

/// The title's `XDisplayTryEnableHdrMode` (`OP_LIVE_HDR`): the first answer, latched. Logs it once.
pub fn title_query() -> &'static TitleAnswer {
    TITLE.get_or_init(|| {
        let s = Settings::get();
        let display = if s.mode == Mode::Sdr {
            Ok(false)
        } else {
            display_probe()
        };
        let a = answer(s, display, compositor());
        eprintln!(
            "vkback hdr: the title is told {} ({}; peak {} nits, SDR white {} nits)",
            if a.result == HDR_RESULT_ENABLED {
                "HDR10 enabled"
            } else {
                "HDR disabled"
            },
            a.reason,
            s.peak_nits,
            SDR_REFERENCE_WHITE_NITS
        );
        a
    })
}

/// What the title was told so far.
pub fn title_state() -> TitleHdr {
    state_of(TITLE.get())
}

fn state_of(a: Option<&TitleAnswer>) -> TitleHdr {
    match a {
        None => TitleHdr::NotAsked,
        Some(a) if a.result == HDR_RESULT_ENABLED => TitleHdr::Hdr10,
        Some(_) => TitleHdr::Sdr,
    }
}

/// Whether the display (the presenter's WSI path) offers an HDR10 surface format; probed once.
pub fn display_probe() -> Result<bool, String> {
    static P: OnceLock<Result<bool, String>> = OnceLock::new();
    P.get_or_init(crate::present::hdr10_display_probe).clone()
}

/// `boxon config` (`OP_GPU_REPORT`, #217): the GPU report with the display probe's answer added, so
/// boxon-gui can disable forced HDR10 on a display without it. JSON gets a top-level `"hdr10"`
/// (`true` / `false`, `null` when the probe failed); text gets a `display` line.
pub fn annotate_report(report: &str, json: bool, probe: &Result<bool, String>) -> String {
    if json {
        let v = match probe {
            Ok(b) => b.to_string(),
            Err(_) => "null".to_owned(),
        };
        return match report.rfind('}') {
            Some(at) => format!("{},\"hdr10\":{v}{}", &report[..at], &report[at..]),
            None => report.to_owned(),
        };
    }
    let what = match probe {
        Ok(true) => "HDR10 (ST.2084, BT.2020) offered".to_owned(),
        Ok(false) => "SDR only (no HDR10 surface format)".to_owned(),
        Err(e) => format!("HDR10 unknown ({e})"),
    };
    format!("{report}{:<11} : {what}\n", "display")
}

/// The format of the compositor's HDR intermediate ([`present::scale::inter_format`] for PQ output).
pub const HDR_INTERMEDIATE_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// Whether the HDR compositor's `rgba16f` intermediate can be written by the shader (storage image)
/// and blitted from (`vkCmdBlitImage` source), per the device's optimal-tiling format features.
pub fn hdr_intermediate_ok(props: &dyn Fn(vk::Format) -> vk::FormatProperties) -> bool {
    props(HDR_INTERMEDIATE_FORMAT)
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::BLIT_SRC)
}

/// The HDR10 surface format among `formats` that the whole HDR path can use: `HDR10_ST2084_EXT` with a
/// 10-bit UNORM format (`A2B10G10R10` preferred, as `present_scale` writes RGBA order, then
/// `A2R10G10B10`) that the device can blit into (`BLIT_DST`: the compositor's `rgba16f` intermediate
/// is blitted into the swapchain image), and an intermediate it can write and blit from
/// ([`hdr_intermediate_ok`]). `None` means HDR10 is not usable on this device: SDR then.
///
/// INVARIANT (#217): format support is checked from the device's format properties, never assumed
/// (the fallback `A2R10G10B10` is not guaranteed a blit destination); the display probe and the
/// swapchain share this one decision, so the title is never told HDR10 for a path the presenter
/// cannot present (`hdr::tests::hdr10_format_needs_blit_support`).
pub fn hdr10_path_format(
    formats: &[vk::SurfaceFormatKHR],
    props: &dyn Fn(vk::Format) -> vk::FormatProperties,
) -> Option<vk::SurfaceFormatKHR> {
    if !hdr_intermediate_ok(props) {
        return None;
    }
    [
        vk::Format::A2B10G10R10_UNORM_PACK32,
        vk::Format::A2R10G10B10_UNORM_PACK32,
    ]
    .iter()
    .find_map(|&want| {
        formats.iter().copied().find(|f| {
            f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
                && f.format == want
                && props(want)
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::BLIT_DST)
        })
    })
}

/// The SDR surface format: `B8G8R8A8_UNORM` in `SRGB_NONLINEAR`, else any `SRGB_NONLINEAR` one,
/// else the first (with `VK_EXT_swapchain_colorspace` the list also holds other colour spaces,
/// which the SDR path never takes).
pub fn sdr_format(formats: &[vk::SurfaceFormatKHR]) -> Option<vk::SurfaceFormatKHR> {
    let srgb = |f: &&vk::SurfaceFormatKHR| f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR;
    formats
        .iter()
        .filter(srgb)
        .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
        .or_else(|| formats.iter().find(srgb))
        .or(formats.first())
        .copied()
}

/// The swapchain format: HDR10 when wanted and usable ([`hdr10_path_format`]), else SDR.
pub fn pick_surface_format(
    formats: &[vk::SurfaceFormatKHR],
    want_hdr10: bool,
    props: &dyn Fn(vk::Format) -> vk::FormatProperties,
) -> Option<vk::SurfaceFormatKHR> {
    want_hdr10
        .then(|| hdr10_path_format(formats, props))
        .flatten()
        .or_else(|| sdr_format(formats))
}

/// Whether the presenter asks for an HDR10 swapchain: never without `VK_EXT_swapchain_colorspace`
/// or in `sdr`; in `hdr10` whenever offered (a title left in SDR is PQ-encoded at SDR white); in
/// `auto` only for a title that was told HDR10, so an SDR title keeps the unchanged SDR path.
pub fn want_hdr10_swapchain(mode: Mode, title: TitleHdr, colorspace_ext: bool) -> bool {
    colorspace_ext
        && match mode {
            Mode::Sdr => false,
            Mode::Hdr10 => true,
            Mode::Auto => title == TitleHdr::Hdr10,
        }
}

/// The HDR10 mastering metadata (`vkSetHdrMetadataEXT`): BT.2020 primaries, D65 white, the
/// configured peak as max mastering luminance and MaxCLL / MaxFALL (the same values the title was
/// told as its tone-map targets).
pub fn metadata(s: &Settings) -> vk::HdrMetadataEXT<'static> {
    let xy = |x, y| vk::XYColorEXT { x, y };
    vk::HdrMetadataEXT::default()
        .display_primary_red(xy(0.708, 0.292))
        .display_primary_green(xy(0.170, 0.797))
        .display_primary_blue(xy(0.131, 0.046))
        .white_point(xy(0.3127, 0.3290))
        .max_luminance(s.peak_nits)
        .min_luminance(MIN_NITS)
        .max_content_light_level(s.peak_nits)
        .max_frame_average_light_level(s.peak_nits)
}

/// SMPTE ST.2084 constants and transfer functions (`y` = luminance / 10000 nits).
pub mod pq {
    pub const M1: f32 = 2610.0 / 16384.0;
    pub const M2: f32 = 2523.0 / 4096.0 * 128.0;
    pub const C1: f32 = 3424.0 / 4096.0;
    pub const C2: f32 = 2413.0 / 4096.0 * 32.0;
    pub const C3: f32 = 2392.0 / 4096.0 * 32.0;

    /// Normalized linear luminance -> PQ code value (the inverse EOTF).
    pub fn oetf(y: f32) -> f32 {
        let p = y.clamp(0.0, 1.0).powf(M1);
        ((C1 + C2 * p) / (1.0 + C3 * p)).powf(M2)
    }

    /// PQ code value -> normalized linear luminance (the EOTF).
    pub fn eotf(e: f32) -> f32 {
        let p = e.clamp(0.0, 1.0).powf(1.0 / M2);
        ((p - C1).max(0.0) / (C2 - C3 * p)).powf(1.0 / M1)
    }
}

/// Linear BT.709 -> linear BT.2020 (both D65; ITU-R BT.2087), row-major.
pub const BT709_TO_BT2020: [[f32; 3]; 3] = [
    [0.627_403_9, 0.329_283_04, 0.043_313_066],
    [0.069_097_29, 0.919_540_4, 0.011_362_316],
    [0.016_391_44, 0.088_013_31, 0.895_595_25],
];
/// Linear BT.2020 -> linear BT.709, row-major (the inverse of [`BT709_TO_BT2020`]).
pub const BT2020_TO_BT709: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641_1, -0.072_849_86],
    [-0.124_550_48, 1.132_899_9, -0.008_349_423],
    [-0.018_150_763, -0.100_578_9, 1.118_729_7],
];

pub fn mul3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    /// ST.2084 code values at the reference luminances (computed from the standard's constants in
    /// f64: 100 nits = 0.508078, 203 nits = 0.580689 (BT.2408's 58%), 1000 nits = 0.751827).
    #[test]
    fn pq_matches_st2084_reference_values() {
        for (n, code) in [
            (0.0, 0.000_000_73),
            (100.0, 0.508_078_4),
            (203.0, 0.580_688_9),
            (1000.0, 0.751_827_1),
            (10000.0, 1.0),
        ] {
            let e = pq::oetf(n / PQ_MAX_NITS);
            assert!(close(e, code, 5e-6), "{n} nits: {e} vs {code}");
            assert!(
                close(pq::eotf(code) * PQ_MAX_NITS, n, n * 1e-4 + 1e-3),
                "{n} nits back: {}",
                pq::eotf(code) * PQ_MAX_NITS
            );
        }
        // The ST.2084 constants are exact binary fractions.
        assert_eq!((pq::M1 as f64, pq::M2 as f64), (0.1593017578125, 78.84375));
        assert_eq!(
            (pq::C1 as f64, pq::C2 as f64, pq::C3 as f64),
            (0.8359375, 18.8515625, 18.6875)
        );
    }

    /// #217: SDR white is the fixed BT.2408 reference white, 58% PQ (the constant has no override).
    #[test]
    fn sdr_reference_white_is_bt2408() {
        assert_eq!(SDR_REFERENCE_WHITE_NITS, 203.0);
        let e = pq::oetf(SDR_REFERENCE_WHITE_NITS / PQ_MAX_NITS);
        assert!(close(e, 0.580_688_9, 5e-6), "{e}");
        // The settings no longer carry a white level: an old `BOXON_HDR_PAPER_WHITE` is not read.
        let s = Settings::default();
        assert_eq!((s.mode, s.peak_nits), (Mode::Auto, PEAK_NITS_DEFAULT));
    }

    #[test]
    fn pq_round_trips_every_10bit_code() {
        for i in 0..=1023u32 {
            let e = i as f32 / 1023.0;
            assert!(close(pq::oetf(pq::eotf(e)), e, 2e-4), "code {i}");
        }
    }

    /// The matrices against BT.709 / BT.2020 primaries and D65 (derived here in f64), white is
    /// preserved and they are each other's inverse.
    #[test]
    fn bt709_to_bt2020_matches_the_primaries() {
        fn inv(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
            let [[a, b, c], [d, e, f], [g, h, i]] = m;
            let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
            [
                [
                    (e * i - f * h) / det,
                    (c * h - b * i) / det,
                    (b * f - c * e) / det,
                ],
                [
                    (f * g - d * i) / det,
                    (a * i - c * g) / det,
                    (c * d - a * f) / det,
                ],
                [
                    (d * h - e * g) / det,
                    (b * g - a * h) / det,
                    (a * e - b * d) / det,
                ],
            ]
        }
        fn mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
            std::array::from_fn(|r| {
                std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum())
            })
        }
        fn rgb_to_xyz(p: [(f64, f64); 3]) -> [[f64; 3]; 3] {
            let (wx, wy) = (0.3127, 0.3290);
            let m = [
                p.map(|(x, y)| x / y),
                [1.0; 3],
                p.map(|(x, y)| (1.0 - x - y) / y),
            ];
            let mi = inv(m);
            let w = [wx / wy, 1.0, (1.0 - wx - wy) / wy];
            let s: [f64; 3] = std::array::from_fn(|r| (0..3).map(|k| mi[r][k] * w[k]).sum());
            std::array::from_fn(|r| std::array::from_fn(|c| m[r][c] * s[c]))
        }
        let a = rgb_to_xyz([(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)]);
        let b = rgb_to_xyz([(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)]);
        let m = mul(inv(b), a);
        let mi = inv(m);
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    close(BT709_TO_BT2020[r][c], m[r][c] as f32, 1e-6),
                    "709->2020 [{r}][{c}]"
                );
                assert!(
                    close(BT2020_TO_BT709[r][c], mi[r][c] as f32, 1e-6),
                    "2020->709 [{r}][{c}]"
                );
            }
            assert!(
                close(BT709_TO_BT2020[r].iter().sum(), 1.0, 1e-6),
                "white is white"
            );
        }
        for v in [[1.0, 0.0, 0.0], [0.2, 0.5, 0.9], [0.0, 0.0, 1.0]] {
            let back = mul3(&BT2020_TO_BT709, mul3(&BT709_TO_BT2020, v));
            assert!(
                back.iter().zip(v).all(|(a, b)| close(*a, b, 1e-5)),
                "{v:?} -> {back:?}"
            );
        }
    }

    #[test]
    fn settings_parse_defaults_clamps_and_modes() {
        assert_eq!(Settings::parse(None, None), Settings::default());
        assert_eq!(Settings::default().mode, Mode::Auto);
        let s = Settings::parse(Some("HDR10"), Some("1500"));
        assert_eq!((s.mode, s.peak_nits), (Mode::Hdr10, 1500.0));
        let s = Settings::parse(Some("sdr"), Some("99999"));
        assert_eq!((s.mode, s.peak_nits), (Mode::Sdr, PEAK_NITS_MAX));
        let s = Settings::parse(Some("bogus"), Some("nan"));
        assert_eq!(s, Settings::default());
        for m in [Mode::Auto, Mode::Hdr10, Mode::Sdr] {
            assert_eq!(Mode::parse(m.as_str()), Some(m));
        }
    }

    fn sf(format: vk::Format, color_space: vk::ColorSpaceKHR) -> vk::SurfaceFormatKHR {
        vk::SurfaceFormatKHR {
            format,
            color_space,
        }
    }

    /// Negotiation with injected surface capabilities: HDR10 offered, not offered, partial (an
    /// HDR10 colour space only with a format we do not write, a 10-bit format only in sRGB), and an
    /// SDR list that starts with a non-sRGB colour space.
    #[test]
    fn surface_format_negotiation() {
        use vk::ColorSpaceKHR as C;
        use vk::Format as F;
        let sdr = sf(F::B8G8R8A8_UNORM, C::SRGB_NONLINEAR);
        let hdr = sf(F::A2B10G10R10_UNORM_PACK32, C::HDR10_ST2084_EXT);
        let hdr_bgr = sf(F::A2R10G10B10_UNORM_PACK32, C::HDR10_ST2084_EXT);
        // Offered.
        let all = &all_formats;
        assert_eq!(
            pick_surface_format(&[sdr, hdr_bgr, hdr], true, all),
            Some(hdr),
            "A2B10G10R10 first"
        );
        assert_eq!(
            pick_surface_format(&[sdr, hdr_bgr], true, all),
            Some(hdr_bgr)
        );
        assert_eq!(
            pick_surface_format(&[sdr, hdr], false, all),
            Some(sdr),
            "not wanted: SDR"
        );
        // Not offered.
        assert_eq!(pick_surface_format(&[sdr], true, all), Some(sdr));
        // Partial: HDR10 only as FP16, 10-bit only in sRGB.
        let partial = [
            sf(F::R16G16B16A16_SFLOAT, C::HDR10_ST2084_EXT),
            sf(F::A2B10G10R10_UNORM_PACK32, C::SRGB_NONLINEAR),
            sdr,
        ];
        assert_eq!(hdr10_path_format(&partial, all), None);
        assert_eq!(pick_surface_format(&partial, true, all), Some(sdr));
        // SDR never takes another colour space even when it is listed first.
        let ext_first = [
            sf(F::B8G8R8A8_UNORM, C::EXTENDED_SRGB_LINEAR_EXT),
            sf(F::R8G8B8A8_UNORM, C::SRGB_NONLINEAR),
        ];
        assert_eq!(
            pick_surface_format(&ext_first, false, all),
            Some(ext_first[1])
        );
        assert_eq!(pick_surface_format(&[], true, all), None);
    }

    /// Injected format properties: every format supports everything.
    fn all_formats(_: vk::Format) -> vk::FormatProperties {
        let f = vk::FormatFeatureFlags::STORAGE_IMAGE
            | vk::FormatFeatureFlags::BLIT_SRC
            | vk::FormatFeatureFlags::BLIT_DST;
        vk::FormatProperties {
            optimal_tiling_features: f,
            ..Default::default()
        }
    }

    /// Properties where `A2B10G10R10` / `A2R10G10B10` have `dst` features and the `rgba16f`
    /// intermediate has `inter` ones.
    fn props_with(
        a2b10: vk::FormatFeatureFlags,
        a2r10: vk::FormatFeatureFlags,
        inter: vk::FormatFeatureFlags,
    ) -> impl Fn(vk::Format) -> vk::FormatProperties {
        move |f| vk::FormatProperties {
            optimal_tiling_features: match f {
                vk::Format::A2B10G10R10_UNORM_PACK32 => a2b10,
                vk::Format::A2R10G10B10_UNORM_PACK32 => a2r10,
                vk::Format::R16G16B16A16_SFLOAT => inter,
                _ => vk::FormatFeatureFlags::empty(),
            },
            ..Default::default()
        }
    }

    /// #217 (review r217 #5): the HDR10 format is chosen from the device's format properties. A
    /// swapchain format that is not a `BLIT_DST` (the `A2R10G10B10` fallback in particular) is skipped
    /// for one that is, or HDR10 is not used at all; so is a missing `rgba16f` intermediate
    /// (`STORAGE_IMAGE` + `BLIT_SRC`). The presenter and the display probe share this decision.
    #[test]
    fn hdr10_format_needs_blit_support() {
        use vk::ColorSpaceKHR as C;
        use vk::Format as F;
        use vk::FormatFeatureFlags as Ff;
        let sdr = sf(F::B8G8R8A8_UNORM, C::SRGB_NONLINEAR);
        let a2b = sf(F::A2B10G10R10_UNORM_PACK32, C::HDR10_ST2084_EXT);
        let a2r = sf(F::A2R10G10B10_UNORM_PACK32, C::HDR10_ST2084_EXT);
        let inter = Ff::STORAGE_IMAGE | Ff::BLIT_SRC;
        let offered = [sdr, a2r, a2b];
        // The preferred format blits: chosen.
        let p = props_with(Ff::BLIT_DST, Ff::BLIT_DST, inter);
        assert_eq!(hdr10_path_format(&offered, &p), Some(a2b));
        // The preferred one cannot be blitted into, the fallback can: the fallback.
        let p = props_with(Ff::empty(), Ff::BLIT_DST, inter);
        assert_eq!(hdr10_path_format(&offered, &p), Some(a2r));
        // Only the fallback is offered and it cannot be blitted into: no HDR10, SDR is picked.
        let p = props_with(Ff::BLIT_DST, Ff::empty(), inter);
        assert_eq!(hdr10_path_format(&[sdr, a2r], &p), None);
        assert_eq!(pick_surface_format(&[sdr, a2r], true, &p), Some(sdr));
        // Nothing blits: SDR.
        let p = props_with(Ff::empty(), Ff::empty(), inter);
        assert_eq!(pick_surface_format(&offered, true, &p), Some(sdr));
        // Other (non-blit) features do not count.
        let p = props_with(Ff::COLOR_ATTACHMENT | Ff::BLIT_SRC, Ff::empty(), inter);
        assert_eq!(hdr10_path_format(&offered, &p), None);
        // The intermediate must be a storage image and a blit source.
        for bad in [Ff::STORAGE_IMAGE, Ff::BLIT_SRC, Ff::empty()] {
            let p = props_with(Ff::BLIT_DST, Ff::BLIT_DST, bad);
            assert!(!hdr_intermediate_ok(&p), "{bad:?}");
            assert_eq!(hdr10_path_format(&offered, &p), None, "{bad:?}");
            assert_eq!(pick_surface_format(&offered, true, &p), Some(sdr));
        }
        assert!(hdr_intermediate_ok(&props_with(
            Ff::empty(),
            Ff::empty(),
            inter
        )));
        // SDR is unaffected by any of it.
        let p = props_with(Ff::empty(), Ff::empty(), Ff::empty());
        assert_eq!(pick_surface_format(&offered, false, &p), Some(sdr));
    }

    #[test]
    fn swapchain_wants_hdr10_only_when_the_mode_and_title_allow() {
        use TitleHdr::*;
        for t in [NotAsked, Sdr, Hdr10] {
            assert!(!want_hdr10_swapchain(Mode::Sdr, t, true));
            assert!(
                !want_hdr10_swapchain(Mode::Hdr10, t, false),
                "no colour-space extension"
            );
            assert!(want_hdr10_swapchain(Mode::Hdr10, t, true));
            assert_eq!(
                want_hdr10_swapchain(Mode::Auto, t, true),
                t == Hdr10,
                "auto follows the title"
            );
        }
    }

    #[test]
    fn title_answer_per_mode_and_probe() {
        let s = Settings {
            mode: Mode::Auto,
            peak_nits: 1200.0,
        };
        let a = answer(&s, Ok(true), Compositor::Unknown);
        assert_eq!(
            (a.result, a.info),
            (HDR_RESULT_ENABLED, [MIN_NITS, 1200.0, 1200.0])
        );
        assert_eq!(state_of(Some(&a)), TitleHdr::Hdr10);
        let a = answer(&s, Ok(false), Compositor::Unknown);
        assert_eq!((a.result, a.info), (HDR_RESULT_DISABLED, [0.0; 3]));
        assert_eq!(state_of(Some(&a)), TitleHdr::Sdr);
        assert_eq!(
            answer(&s, Err("no X".into()), Compositor::Unknown).result,
            HDR_RESULT_DISABLED
        );
        let forced = Settings {
            mode: Mode::Hdr10,
            ..s
        };
        let a = answer(&forced, Ok(false), Compositor::Unknown);
        assert!(a.result == HDR_RESULT_DISABLED && a.reason.contains("refused"));
        assert_eq!(
            answer(&forced, Ok(true), Compositor::Unknown).result,
            HDR_RESULT_ENABLED
        );
        let sdr = Settings {
            mode: Mode::Sdr,
            ..s
        };
        assert_eq!(
            answer(&sdr, Ok(true), Compositor::Available).result,
            HDR_RESULT_DISABLED,
            "sdr is never HDR"
        );
        assert_eq!(state_of(None), TitleHdr::NotAsked);
        assert_eq!(
            (HDR_RESULT_UNKNOWN, HDR_RESULT_ENABLED, HDR_RESULT_DISABLED),
            (0, 1, 2)
        );
    }

    /// #217 (review r217 #3): a display that offers HDR10 is not enough: when the presenter's HDR
    /// compositor could not be made, the title is told SDR (else it would render HDR10 into a
    /// presenter that shows black for the whole run). The reason says why; an available or not yet
    /// known compositor changes nothing.
    #[test]
    fn the_title_is_told_hdr10_only_with_an_hdr_compositor() {
        for mode in [Mode::Auto, Mode::Hdr10] {
            let s = Settings {
                mode,
                ..Settings::default()
            };
            for comp in [Compositor::Unknown, Compositor::Available] {
                let a = answer(&s, Ok(true), comp);
                assert_eq!(a.result, HDR_RESULT_ENABLED, "{mode:?} {comp:?}");
            }
            let a = answer(&s, Ok(true), Compositor::Unavailable);
            assert_eq!(
                (a.result, a.info),
                (HDR_RESULT_DISABLED, [0.0; 3]),
                "{mode:?}"
            );
            assert!(a.reason.contains("compositor"), "{}", a.reason);
            assert_eq!(state_of(Some(&a)), TitleHdr::Sdr);
            // The other answers keep their reasons.
            assert!(
                answer(&s, Ok(false), Compositor::Unavailable)
                    .reason
                    .contains("no HDR10 surface format")
            );
        }
        // The process-wide report feeds the same answer (this test is the only writer).
        assert_eq!(compositor(), Compositor::Unknown);
        set_compositor(true);
        assert_eq!(compositor(), Compositor::Available);
        set_compositor(false);
        assert_eq!(compositor(), Compositor::Unavailable);
        COMPOSITOR.store(0, Ordering::Relaxed);
    }

    #[test]
    fn gpu_report_carries_the_display_probe() {
        let json = r#"{"devices":[{"name":"A","vrs":true}],"chosen":0}"#;
        assert_eq!(
            annotate_report(json, true, &Ok(true)),
            r#"{"devices":[{"name":"A","vrs":true}],"chosen":0,"hdr10":true}"#
        );
        assert!(annotate_report(json, true, &Ok(false)).ends_with(r#","hdr10":false}"#));
        assert!(annotate_report(json, true, &Err("no X".into())).ends_with(r#","hdr10":null}"#));
        let text = annotate_report("gpu         : A\n", false, &Ok(false));
        assert_eq!(
            text,
            "gpu         : A\ndisplay     : SDR only (no HDR10 surface format)\n"
        );
    }

    #[test]
    fn metadata_is_bt2020_d65_at_the_configured_peak() {
        let m = metadata(&Settings {
            peak_nits: 1400.0,
            ..Settings::default()
        });
        assert_eq!(
            (m.display_primary_red.x, m.display_primary_red.y),
            (0.708, 0.292)
        );
        assert_eq!(
            (m.display_primary_green.x, m.display_primary_green.y),
            (0.170, 0.797)
        );
        assert_eq!(
            (m.display_primary_blue.x, m.display_primary_blue.y),
            (0.131, 0.046)
        );
        assert_eq!((m.white_point.x, m.white_point.y), (0.3127, 0.3290));
        assert_eq!((m.max_luminance, m.min_luminance), (1400.0, MIN_NITS));
        assert_eq!(
            (m.max_content_light_level, m.max_frame_average_light_level),
            (1400.0, 1400.0)
        );
        assert_eq!(m.s_type, vk::StructureType::HDR_METADATA_EXT);
    }
}
