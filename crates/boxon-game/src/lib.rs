//! External title profile registry and container helpers for the Boxon
//! Custom Software Runtime.
//!
//! Boxon is a proving ground for homebrew development and testing on the
//! D3D12.X / unified-memory / RDNA2 shader framework. Standard GDK and
//! custom-software D3D12.X target binaries run without any profile (`Ok(None)`).
//! Optional user-supplied TOML profiles (modeled on Xenia `.patch.toml` /
//! RPCS3 `patch.yml`) live outside the repository and are keyed by
//! `(title_id, pe_blake3)`.

pub mod profile;
pub mod sgd5;

pub use profile::{
    CodePatchSpec, DescriptorSiteSpec, DescriptorStoreKind, FfxScaleAobSpec, FfxScaleSiteSpec,
    FrameRateSiteKind, FrameRateSiteSpec, FrameRateSpec, OutputSiteSpec, PickerAobSpec,
    PoolCheckSiteSpec, ProfileError, ResolutionSpec, SiteBytesSpec, StartupSpec, TitlePatchSpec,
    TitleProfile, default_profiles_dir, load_profile,
};
