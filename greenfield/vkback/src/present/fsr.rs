//! AMD FidelityFX FSR 3.1 Vulkan upscaler hook (`BOXON_FSR_PATH` / `VKB_FSR_PATH`) and
//! built-in edge-adaptive spatial + RCAS fallback for enlarging lower internal renders (e.g.
//! `2560x1440 -> 3840x2160`) in [`super::scale`].
//!
//! Ownership/threading: [`FsrHook::cached`] initializes once via [`std::sync::OnceLock`] on first
//! present/swapchain query and is read lock-free on every present frame.

use std::path::{Path, PathBuf};

/// Default RCAS sharpening strength applied when the user explicitly selects `"Sharp spatial (RCAS)"`
/// (`VKB_UPSCALER=spatial`, #539) while the manual sharpening slider is left at `Off` (`0.0`).
pub const SPATIAL_DEFAULT_RCAS: f32 = 0.25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpscalerMode {
    /// Use external FidelityFX FSR 3.1 SDK when present, else built-in 4x4 Catmull-Rom (no default RCAS).
    Auto,
    /// Prefer FSR 3.1 / EASU-style spatial upscaling.
    Fsr,
    /// Force built-in spatial upscaling even if an external SDK folder is configured (no default RCAS).
    Builtin,
    /// Force built-in spatial upscaling + default RCAS sharpening (`VKB_UPSCALER=spatial`, #539).
    Spatial,
    /// Disable spatial upscaler hook and fall back to hardware bilinear blit.
    Blit,
}

impl UpscalerMode {
    /// Parses `VKB_UPSCALER` / `BOXON_UPSCALER` into a canonical [`UpscalerMode`].
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "blit" | "bilinear" | "none" => Self::Blit,
            "spatial" | "rcas" => Self::Spatial,
            "builtin" | "easu" | "bicubic" => Self::Builtin,
            "fsr" | "fsr3" | "fsr3.1" | "7" => Self::Fsr,
            _ => Self::Auto,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FsrBackend {
    /// External AMD FidelityFX FSR 3.1 Vulkan library discovered at runtime.
    ExternalSdk(PathBuf),
    /// Built-in compute edge-clamped 4x4 Catmull-Rom upscaler (`present_scale.comp`, user RCAS only).
    BuiltinEasuRcas,
    /// Built-in compute 4x4 Catmull-Rom upscaler + default RCAS (`VKB_UPSCALER=spatial`, #539).
    BuiltinSpatialRcas,
    /// Hardware bilinear blit (`VKB_UPSCALER=blit`).
    BilinearBlit,
}

#[derive(Clone, Debug)]
pub struct FsrHook {
    pub backend: FsrBackend,
}

const FSR_CANDIDATE_NAMES: &[&str] = &[
    "libffx_fsr3upscaler_vk.so",
    "libamd_fidelityfx_vk.so",
    "ffx_fsr3upscaler_x64.dll",
    "amd_fidelityfx_vk.dll",
];

impl FsrHook {
    /// Cached process-wide upscaler discovery result for zero-overhead per-frame queries.
    pub fn cached() -> &'static Self {
        static HOOK: std::sync::OnceLock<FsrHook> = std::sync::OnceLock::new();
        HOOK.get_or_init(Self::discover)
    }

    /// Probes environment configuration and optional external FidelityFX FSR 3.1 library paths.
    pub fn discover() -> Self {
        let mode_str = crate::envc!("VKB_UPSCALER")
            .ok()
            .or_else(|| crate::envc!("BOXON_UPSCALER").ok());
        let mode = mode_str.map_or(UpscalerMode::Auto, UpscalerMode::parse);
        let dir = crate::envc!("VKB_FSR_PATH")
            .ok()
            .or_else(|| crate::envc!("BOXON_FSR_PATH").ok())
            .filter(|v| !v.trim().is_empty() && v.trim() != "0")
            .map(PathBuf::from);
        let sdk = dir.as_deref().and_then(find_fsr_library);
        Self::from_probe(mode, sdk)
    }

    pub(crate) fn from_probe(mode: UpscalerMode, sdk: Option<PathBuf>) -> Self {
        let backend = match mode {
            UpscalerMode::Blit => FsrBackend::BilinearBlit,
            UpscalerMode::Builtin => FsrBackend::BuiltinEasuRcas,
            UpscalerMode::Spatial => FsrBackend::BuiltinSpatialRcas,
            UpscalerMode::Auto | UpscalerMode::Fsr => match sdk {
                Some(p) => FsrBackend::ExternalSdk(p),
                None => FsrBackend::BuiltinEasuRcas,
            },
        };
        Self { backend }
    }

    /// True if compute scaling (`present_scale.comp` or FSR SDK) should run on enlargement.
    pub fn allow_compute_upscale(&self) -> bool {
        !matches!(self.backend, FsrBackend::BilinearBlit)
    }

    /// Effective RCAS sharpening for one presented frame (#246, #539).
    ///
    /// INVARIANT (#246, #539):
    /// - Console-default (`Auto`/`Fsr`/`Builtin`) and `Blit` never add implicit sharpening on
    ///   enlargement (`0.0` when `user_sharpen == 0.0`).
    /// - Explicit `VKB_UPSCALER=spatial` (`BuiltinSpatialRcas`) enables [`SPATIAL_DEFAULT_RCAS`]
    ///   (`0.25`) whenever `user_sharpen <= 0.0`, `filter == PresentFilter::Scale`, and no locked
    ///   Series S/X profile is active, while honoring any explicit non-zero `user_sharpen`.
    #[inline]
    pub(crate) fn effective_rcas_sharpness(
        &self,
        enlarge: bool,
        user_sharpen: f32,
        filter: crate::config_overlay::PresentFilter,
        profile_locked: bool,
    ) -> f32 {
        let clamped = default_rcas_sharpness(enlarge, user_sharpen);
        if clamped > 0.0 {
            return clamped;
        }
        if matches!(self.backend, FsrBackend::BuiltinSpatialRcas)
            && filter == crate::config_overlay::PresentFilter::Scale
            && !profile_locked
        {
            SPATIAL_DEFAULT_RCAS
        } else {
            0.0
        }
    }

    pub fn summary(&self) -> String {
        match &self.backend {
            FsrBackend::ExternalSdk(p) => format!("External FSR 3.1 SDK ({})", p.display()),
            FsrBackend::BuiltinEasuRcas => "Built-in linear Catmull-Rom + RCAS".to_owned(),
            FsrBackend::BuiltinSpatialRcas => "Built-in linear Catmull-Rom + RCAS (spatial)".to_owned(),
            FsrBackend::BilinearBlit => "Hardware bilinear blit".to_owned(),
        }
    }
}

/// Resolves an external AMD FidelityFX FSR 3.1 library path from a file or directory.
pub(crate) fn find_fsr_library(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    if path.is_dir() {
        for name in FSR_CANDIDATE_NAMES {
            let p = path.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// RCAS sharpening for the present pass: only what the user asked for.
///
/// An enlargement used to add a default `0.25` RCAS pass. Scarlett's display
/// scaler adds no sharpening of its own, and on a 1080p Series S frame shown
/// on a 1440p/4K display that pass exaggerated stair-stepping and thin-edge
/// shimmer, so an unset (`0.0`) sharpen now stays off (#246). `enlarge` is
/// kept in the signature for the call site's clarity; it no longer implies a
/// default.
#[inline]
pub(crate) fn default_rcas_sharpness(_enlarge: bool, user_sharpen: f32) -> f32 {
    user_sharpen.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_upscaler_modes_and_prefers_sdk_when_present() {
        assert_eq!(UpscalerMode::parse("fsr"), UpscalerMode::Fsr);
        assert_eq!(UpscalerMode::parse("7"), UpscalerMode::Fsr);
        assert_eq!(UpscalerMode::parse("blit"), UpscalerMode::Blit);
        assert_eq!(UpscalerMode::parse("bilinear"), UpscalerMode::Blit);
        assert_eq!(UpscalerMode::parse("builtin"), UpscalerMode::Builtin);
        assert_eq!(UpscalerMode::parse("spatial"), UpscalerMode::Spatial);
        assert_eq!(UpscalerMode::parse("RCAS"), UpscalerMode::Spatial);
        assert_eq!(UpscalerMode::parse(""), UpscalerMode::Auto);

        let fake_sdk = PathBuf::from("/opt/fsr/libffx_fsr3upscaler_vk.so");
        let h_sdk = FsrHook::from_probe(UpscalerMode::Auto, Some(fake_sdk.clone()));
        assert_eq!(h_sdk.backend, FsrBackend::ExternalSdk(fake_sdk.clone()));
        assert!(h_sdk.allow_compute_upscale());

        let h_spatial = FsrHook::from_probe(UpscalerMode::Spatial, Some(fake_sdk));
        assert_eq!(h_spatial.backend, FsrBackend::BuiltinSpatialRcas);
        assert!(h_spatial.allow_compute_upscale());

        let h_fallback = FsrHook::from_probe(UpscalerMode::Fsr, None);
        assert_eq!(h_fallback.backend, FsrBackend::BuiltinEasuRcas);
        assert!(h_fallback.allow_compute_upscale());

        let h_blit = FsrHook::from_probe(UpscalerMode::Blit, None);
        assert_eq!(h_blit.backend, FsrBackend::BilinearBlit);
        assert!(!h_blit.allow_compute_upscale());
    }

    #[test]
    fn spatial_mode_enables_default_rcas_only_when_unlocked_and_scale_539() {
        use crate::config_overlay::PresentFilter;

        let spatial = FsrHook::from_probe(UpscalerMode::Spatial, None);
        let auto = FsrHook::from_probe(UpscalerMode::Auto, None);
        let blit = FsrHook::from_probe(UpscalerMode::Blit, None);

        // #539: Explicit `spatial` enables default RCAS when user sharpen is Off (0.0), unlocked,
        // and filter is Scale — both when enlarging and at 1:1.
        assert_eq!(
            spatial.effective_rcas_sharpness(true, 0.0, PresentFilter::Scale, false),
            SPATIAL_DEFAULT_RCAS
        );
        assert_eq!(
            spatial.effective_rcas_sharpness(false, 0.0, PresentFilter::Scale, false),
            SPATIAL_DEFAULT_RCAS
        );
        // Explicit user sharpen overrides the spatial default.
        assert_eq!(
            spatial.effective_rcas_sharpness(true, 0.6, PresentFilter::Scale, false),
            0.6
        );
        // Locked console profiles and Blit filter (e.g. mid-session Quick Menu switch) suppress default RCAS.
        assert_eq!(
            spatial.effective_rcas_sharpness(true, 0.0, PresentFilter::Scale, true),
            0.0
        );
        assert_eq!(
            spatial.effective_rcas_sharpness(true, 0.0, PresentFilter::Blit, false),
            0.0
        );
        // #246: Console default (`Auto`) and `Blit` never add implicit sharpening when sharpen is 0.0.
        assert_eq!(
            auto.effective_rcas_sharpness(true, 0.0, PresentFilter::Scale, false),
            0.0
        );
        assert_eq!(
            blit.effective_rcas_sharpness(true, 0.0, PresentFilter::Scale, false),
            0.0
        );
    }

    #[test]
    fn finds_fsr_library_in_temp_dir_and_picks_rcas_sharpness() {
        let dir = std::env::temp_dir().join(format!("boxon_fsr_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(find_fsr_library(&dir), None);

        let lib = dir.join("libffx_fsr3upscaler_vk.so");
        std::fs::write(&lib, b"stub").unwrap();
        assert_eq!(find_fsr_library(&dir), Some(lib));
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(default_rcas_sharpness(true, 0.0), 0.0);
        assert_eq!(default_rcas_sharpness(false, 0.0), 0.0);
        assert_eq!(default_rcas_sharpness(true, 0.7), 0.7);
    }
}
