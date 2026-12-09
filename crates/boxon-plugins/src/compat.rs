//! Runner environment context and three-state (`Compatible` / `Untested` / `Incompatible`)
//! XMP manifest compatibility evaluation.
//!
//! # Ownership & Threading
//! [`RunnerContext`], [`CompatStatus`], and [`CompatReport`] are owned value types
//! (`Clone + Send + Sync`) with no interior mutability or global state.
//!
//! # Dataflow
//! Callers construct a [`RunnerContext`] (typically via [`RunnerContext::boxon_default`]) and
//! pass it to [`crate::manifest::Manifest::evaluate_compatibility`] or
//! [`crate::manifest::Entrypoint::matches_context`], producing a [`CompatReport`] or per-slot
//! specificity score consumed by [`crate::store`] and [`crate::resolver`].

use semver::{Version, VersionReq};
use serde::{Deserialize, Serialize};

use crate::manifest::{Entrypoint, EntrypointPlane, Manifest, PluginAbi, TitleCompatibility};

/// Runtime environment capabilities used for compatibility checks and slot resolution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerContext {
    /// Runner identifier (default: `"boxon"`).
    pub runner_name: String,
    /// Runner semantic version.
    pub runner_version: Version,
    /// Supported XMP plugin ABI semantic version.
    pub plugin_abi_version: Version,
    /// Supported binary ABI tags.
    pub supported_abis: Vec<String>,
    /// Active presentation/rendering backend (`"vulkan"`, `"d3d12_swapchain"`, etc.).
    pub graphics_api: String,
    /// Host operating system and architecture tag (e.g. `"linux-x86_64"`).
    pub host_platform: String,
    /// Host native binary target tag (e.g. `"elf-x86_64"`).
    pub host_target: String,
    /// Guest binary target tag (e.g. `"pe-x86_64"`).
    pub guest_target: String,
    /// Guest OS/runtime tags matched against entrypoint `platforms`.
    pub guest_platforms: Vec<String>,
    /// Execution planes enabled by this runner instance.
    pub allowed_planes: Vec<EntrypointPlane>,
    /// Optional active title ID for evaluation.
    pub title_id: Option<String>,
    /// Optional active title build version string.
    pub game_version: Option<String>,
    /// Optional active title executable SHA-256 hex digest.
    pub image_sha256: Option<String>,
}

impl Default for RunnerContext {
    fn default() -> Self {
        Self::boxon_default()
    }
}

impl RunnerContext {
    /// Returns the canonical Boxon runner context (`guest` PE64 + `portable` on `"vulkan"`).
    pub fn boxon_default() -> Self {
        Self {
            runner_name: "boxon".to_string(),
            runner_version: Version::new(0, 1, 0),
            plugin_abi_version: Version::new(1, 0, 0),
            supported_abis: vec![
                "xmp-c11-v1".to_string(),
                "vise-v1.1".to_string(),
                "raw-pe-dll".to_string(),
                "none".to_string(),
            ],
            graphics_api: "vulkan".to_string(),
            host_platform: "linux-x86_64".to_string(),
            host_target: "elf-x86_64".to_string(),
            guest_target: "pe-x86_64".to_string(),
            guest_platforms: vec![
                "windows-x86_64".to_string(),
                "windows".to_string(),
                "wine".to_string(),
            ],
            allowed_planes: vec![EntrypointPlane::Guest, EntrypointPlane::Portable],
            title_id: None,
            game_version: None,
            image_sha256: None,
        }
    }

    /// Returns a cloned context scoped to `title_id` and optional `game_version`.
    pub fn with_title(&self, title_id: &str, game_version: Option<&str>) -> Self {
        let mut out = self.clone();
        out.title_id = Some(title_id.to_string());
        if let Some(ver) = game_version {
            out.game_version = Some(ver.to_string());
        }
        out
    }
}

/// Three-state compatibility verdict produced by [`Manifest::evaluate_compatibility`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompatStatus {
    /// All hard requirements and title/version checks explicitly match.
    Compatible,
    /// Hard runner/ABI/graphics constraints pass, but title version or image hash is unverified.
    Untested,
    /// One or more hard constraints fail (e.g. `d3d12_swapchain` on a `vulkan` runner).
    Incompatible,
}

/// Detailed compatibility verdict and human-readable diagnostic reasons.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompatReport {
    /// Verdict classification.
    pub status: CompatStatus,
    /// Explanatory notes when `status` is [`CompatStatus::Untested`] or [`CompatStatus::Incompatible`].
    pub reasons: Vec<String>,
}

impl CompatReport {
    /// Returns `true` if `self.status == CompatStatus::Compatible`.
    pub fn is_compatible(&self) -> bool {
        self.status == CompatStatus::Compatible
    }

    /// Returns `true` if `self.status == CompatStatus::Incompatible`.
    pub fn is_incompatible(&self) -> bool {
        self.status == CompatStatus::Incompatible
    }
}

pub(crate) fn evaluate_manifest_compatibility(
    manifest: &Manifest,
    ctx: &RunnerContext,
) -> CompatReport {
    let mut hard_errors = Vec::new();
    let mut untested_reasons = Vec::new();

    if let Some(req_gfx) = &manifest.compatibility.requires_graphics_api {
        let req = req_gfx.trim();
        if !req.is_empty()
            && !req.eq_ignore_ascii_case("any")
            && !req.eq_ignore_ascii_case(&ctx.graphics_api)
        {
            hard_errors.push(format!(
                "requires graphics API '{req}', but runner provides '{}'",
                ctx.graphics_api
            ));
        }
    }

    if let Some(abi_str) = &manifest.compatibility.plugin_abi {
        let trimmed = abi_str.trim();
        if !trimmed.is_empty() {
            if let Ok(req) = VersionReq::parse(trimmed) {
                if !req.matches(&ctx.plugin_abi_version) {
                    hard_errors.push(format!(
                        "requires plugin_abi '{trimmed}', runner provides '{}'",
                        ctx.plugin_abi_version
                    ));
                }
            } else if !ctx
                .supported_abis
                .iter()
                .any(|a| a.eq_ignore_ascii_case(trimmed))
            {
                hard_errors.push(format!("requires unsupported plugin_abi '{trimmed}'"));
            }
        }
    }

    if !manifest.compatibility.runners.is_empty() {
        let matched = manifest
            .compatibility
            .runners
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(&ctx.runner_name) || *name == "*");
        match matched {
            None => hard_errors.push(format!(
                "runner '{}' is not listed in compatibility.runners",
                ctx.runner_name
            )),
            Some((name, req)) if !req.matches(&ctx.runner_version) => hard_errors.push(format!(
                "runner '{name}' version {} does not satisfy '{req}'",
                ctx.runner_version
            )),
            Some(_) => {}
        }
    }

    if !manifest.entrypoints.is_empty()
        && !manifest
            .entrypoints
            .iter()
            .any(|ep| matches_entrypoint(ep, ctx).is_some())
    {
        hard_errors.push(format!(
            "no entrypoint matches runner '{}' (guest='{}', graphics='{}')",
            ctx.runner_name, ctx.guest_target, ctx.graphics_api
        ));
    }

    if !hard_errors.is_empty() {
        return CompatReport {
            status: CompatStatus::Incompatible,
            reasons: hard_errors,
        };
    }

    if let Some(ctx_title) = &ctx.title_id {
        if manifest.compatibility.titles.is_empty() {
            untested_reasons.push(format!(
                "manifest lists no tested titles (untested on '{ctx_title}')"
            ));
        } else {
            let matching: Vec<&TitleCompatibility> = manifest
                .compatibility
                .titles
                .iter()
                .filter(|t| t.title_id == "*" || t.title_id.eq_ignore_ascii_case(ctx_title))
                .collect();
            if matching.is_empty() {
                return CompatReport {
                    status: CompatStatus::Incompatible,
                    reasons: vec![format!("plugin does not support title_id '{ctx_title}'")],
                };
            }
            let mut exact_verified = false;
            let mut notes = Vec::new();
            for entry in matching {
                let is_wild = entry.title_id == "*";
                let ver_ok = check_version_match(&entry.game_versions, ctx.game_version.as_deref());
                let sha_ok = check_sha_match(&entry.image_sha256, ctx.image_sha256.as_deref());
                if !is_wild && ver_ok.is_ok() && sha_ok.is_ok() {
                    exact_verified = true;
                    break;
                }
                if is_wild {
                    notes.push(format!(
                        "matched wildcard title '*' (not explicitly verified on '{ctx_title}')"
                    ));
                }
                if let Err(n) = ver_ok {
                    notes.push(n);
                }
                if let Err(n) = sha_ok {
                    notes.push(n);
                }
            }
            if !exact_verified {
                untested_reasons.extend(notes);
            }
        }
    }

    let status = if untested_reasons.is_empty() {
        CompatStatus::Compatible
    } else {
        CompatStatus::Untested
    };
    CompatReport {
        status,
        reasons: untested_reasons,
    }
}

pub(crate) fn matches_entrypoint(ep: &Entrypoint, ctx: &RunnerContext) -> Option<i32> {
    if !ctx.allowed_planes.contains(&ep.plane) {
        return None;
    }
    let mut specificity = 0i32;

    if !ep.runners.is_empty() {
        if ep
            .runners
            .iter()
            .any(|r| r.eq_ignore_ascii_case(&ctx.runner_name))
        {
            specificity += 4;
        } else if ep
            .runners
            .iter()
            .any(|r| r == "*" || r.eq_ignore_ascii_case("any"))
        {
            specificity += 1;
        } else {
            return None;
        }
    }

    if ep.abi != PluginAbi::None
        && !ctx
            .supported_abis
            .iter()
            .any(|a| a.eq_ignore_ascii_case(ep.abi.as_str()))
    {
        return None;
    }

    if !ep.targets.is_empty() {
        let expected = match ep.plane {
            EntrypointPlane::Guest => Some(ctx.guest_target.as_str()),
            EntrypointPlane::Host => Some(ctx.host_target.as_str()),
            EntrypointPlane::Portable => None,
        };
        let exact = expected.is_some_and(|e| ep.targets.iter().any(|t| t.eq_ignore_ascii_case(e)));
        let portable = ep.targets.iter().any(|t| {
            t == "*" || t.eq_ignore_ascii_case("any") || t.eq_ignore_ascii_case("portable")
        });
        if exact {
            specificity += 4;
        } else if portable {
            specificity += 1;
        } else {
            return None;
        }
    }

    if !ep.platforms.is_empty() {
        let (gfx_tags, os_tags): (Vec<&String>, Vec<&String>) =
            ep.platforms.iter().partition(|p| is_graphics_api_tag(p));
        if !gfx_tags.is_empty() {
            if gfx_tags
                .iter()
                .any(|g| g.eq_ignore_ascii_case(&ctx.graphics_api))
            {
                specificity += 4;
            } else {
                return None;
            }
        }
        if !os_tags.is_empty() {
            let active_os: &[String] = match ep.plane {
                EntrypointPlane::Guest | EntrypointPlane::Portable => &ctx.guest_platforms,
                EntrypointPlane::Host => std::slice::from_ref(&ctx.host_platform),
            };
            let os_exact = os_tags.iter().any(|tag| {
                active_os.iter().any(|p| p.eq_ignore_ascii_case(tag))
                    || (ep.plane == EntrypointPlane::Portable
                        && tag.eq_ignore_ascii_case(&ctx.host_platform))
            });
            let os_any = os_tags.iter().any(|tag| {
                *tag == "*"
                    || tag.eq_ignore_ascii_case("any")
                    || tag.eq_ignore_ascii_case("portable")
            });
            if os_exact {
                specificity += 2;
            } else if os_any {
                specificity += 1;
            } else {
                return None;
            }
        }
    }

    Some(specificity)
}

fn is_graphics_api_tag(tag: &str) -> bool {
    matches!(
        tag.to_ascii_lowercase().as_str(),
        "vulkan" | "d3d12" | "d3d12_swapchain" | "d3d11" | "dxgi" | "opengl"
    )
}

fn check_version_match(allowed: &[String], current: Option<&str>) -> Result<(), String> {
    if allowed.is_empty() || allowed.iter().any(|v| v == "*") {
        return Ok(());
    }
    let Some(cur) = current else {
        return Err(format!(
            "active game version is unknown (tested: {})",
            allowed.join(", ")
        ));
    };
    let cur_semver = Version::parse(cur).ok();
    for pat in allowed {
        if pat.eq_ignore_ascii_case(cur) {
            return Ok(());
        }
        if let (Some(ver), Ok(req)) = (&cur_semver, VersionReq::parse(pat))
            && req.matches(ver)
        {
            return Ok(());
        }
    }
    Err(format!(
        "game version '{cur}' is not in tested versions [{}]",
        allowed.join(", ")
    ))
}

fn check_sha_match(allowed: &[String], current: Option<&str>) -> Result<(), String> {
    if allowed.is_empty() {
        return Ok(());
    }
    let Some(cur) = current else {
        return Err("active executable image_sha256 was not provided for verification".to_string());
    };
    if allowed.iter().any(|h| h.eq_ignore_ascii_case(cur)) {
        Ok(())
    } else {
        Err(format!(
            "executable image_sha256 '{cur}' does not match tested hashes"
        ))
    }
}
