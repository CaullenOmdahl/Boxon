//! XMP v1.0 plugin packaging, verification, binary linting, declarative patching, store
//! management, and launch-time `plugins.lock.json` resolution for Boxon.
//!
//! # Ownership & Threading
//! All domain models ([`Manifest`], [`XmpArchive`], [`LintReport`], [`PatchFile`], [`PluginStore`],
//! [`PluginLockfile`]) are self-contained owned values (`Clone + Send + Sync`) without global
//! registries or background threads. Filesystem mutations inside [`PluginStore`] use sibling
//! temporary staging files/directories and atomic renames on the caller's thread.
//!
//! # Dataflow
//! 1. **Authoring / Packing ([`archive`]):** [`pack_dir_to_xmp`] or [`XmpWriter`] packages a
//!    directory containing `manifest.toml`, binaries, declarative `patches/*.toml`, and optional
//!    `config.schema.json` into a deterministic Store/Deflate `.xmp` archive.
//! 2. **Ingestion & Verification ([`manifest`], [`linter`], [`store`]):**
//!    [`PluginStore::install_xmp`] rejects traversal paths, validates `manifest.toml`, verifies
//!    every entrypoint SHA-256 digest, lints PE64/ELF64 exports and DLL imports via `object`,
//!    validates declarative patch files, and atomically extracts into `store/<id>@<version>/`.
//! 3. **Configuration & Resolution ([`store`], [`resolver`]):** Per-title state lives in
//!    `profiles/<title_id>/plugins.toml` and isolated writable data in
//!    `data/<title_id>/<plugin_id>/`. [`PluginStore::resolve_lockfile`] selects winning per-slot
//!    entrypoints, topologically orders `(stage, after/before, id)`, flags keybind collisions,
//!    and emits [`PluginLockfile`] (`VANILLA` vs `MODDED` + `state_sha256`), with
//!    [`guest_visible_path`] translating Unix `/home/...` paths to `Z:\home\...` inside Wine PE64.
//! 4. **Two-Phase Patching ([`patch`]):** [`PatchFile::resolve_against`] scans pristine image
//!    bytes via AOB/RVA, and [`check_patch_intervals`] detects overlapping byte writes before
//!    [`apply_resolved_patches`] mutates memory.

#![warn(missing_docs)]

pub mod archive;
pub mod compat;
pub mod linter;
pub mod lockfile;
pub mod manifest;
pub mod patch;
pub mod profile;
pub mod resolver;
pub mod store;

pub use archive::{
    ArchiveError, CompressionMethod, XmpArchive, XmpWriter, pack_dir_to_xmp, sha256_hex,
    validate_archive_path,
};
pub use linter::{
    BinaryFormat, LintCode, LintFinding, LintReport, LintSeverity, lint_entrypoint_binary,
};
pub use manifest::{
    CompatReport, CompatStatus, Compatibility, Entrypoint, EntrypointKind, EntrypointPlane,
    KeybindSpec, LoadOrder, LoadStage, Manifest, ManifestError, PackageMeta, Permissions,
    PluginAbi, RunnerContext, SCHEMA_VERSION_V1, SettingsSpec, TitleCompatibility,
};
pub use patch::{
    PatchConflict, PatchError, PatchFile, PatchSpec, ResolvedPatch, apply_resolved_patches,
    check_patch_intervals, find_patch_conflicts, parse_aob_pattern, parse_hex_bytes, resolve_patch,
    scan_aob,
};
pub use resolver::{
    EffectiveKeybind, KeybindClaimant, KeybindConflictWarning, LockedEntrypoint, LockedPlugin,
    PluginLockfile, PluginState, ResolutionCandidate, ResolveError, detect_keybind_conflicts,
    guest_visible_path, resolve_plugins_to_lockfile, select_entrypoints_for_plugin,
    unix_to_wine_z_path_str,
};
pub use store::{
    InstalledPlugin, KeybindOverride, PluginStore, StoreError, TitlePluginEntry,
    TitlePluginProfile, TitlePluginsView,
};
