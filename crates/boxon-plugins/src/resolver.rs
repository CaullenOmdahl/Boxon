//! Multi-platform entrypoint slot selection and stage-aware topological dependency solver.
//!
//! # Ownership & Threading
//! All resolution inputs and errors are owned value types (`Clone + Send + Sync`). The solver
//! borrows candidate metadata on the caller's thread and emits an immutable [`PluginLockfile`].
//!
//! # Dataflow
//! Enabled plugins for a title flow through [`resolve_plugins_to_lockfile`]:
//! 1. Compatibility, `[dependencies]`, `[optional_dependencies]`, and `[conflicts]` are verified.
//! 2. Per-`slot` multi-platform entrypoints are selected for [`crate::manifest::RunnerContext`]
//!    (e.g. Boxon guest: `plane = "guest"`, `target = "pe-x86_64"`, `graphics_api = "vulkan"`, plus
//!    `"portable"` entrypoints).
//! 3. Plugins are topologically sorted across `(stage, after/before, id)` and packaged into
//!    [`PluginLockfile`] (`crate::lockfile`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use semver::{Version, VersionReq};
use thiserror::Error;

use crate::lockfile::compute_lockfile_sha256;
pub use crate::lockfile::{
    EffectiveKeybind, KeybindClaimant, KeybindConflictWarning, LockedEntrypoint, LockedPlugin,
    PluginLockfile, PluginState, detect_keybind_conflicts, guest_visible_path,
    unix_to_wine_z_path_str,
};
use crate::manifest::{LoadStage, Manifest, RunnerContext, SCHEMA_VERSION_V1};

/// Errors produced when resolving enabled plugins into a [`PluginLockfile`].
#[derive(Debug, Error)]
pub enum ResolveError {
    /// An enabled plugin ID in `plugins.toml` is not installed in the plugin store.
    #[error("enabled plugin '{0}' is not installed in the plugin store")]
    PluginNotInstalled(String),
    /// An enabled plugin failed hard runner/title compatibility checks.
    #[error("enabled plugin '{id}' is incompatible with runner/title: {}", reasons.join("; "))]
    IncompatiblePlugin {
        /// Incompatible plugin ID.
        id: String,
        /// Compatibility failure reasons.
        reasons: Vec<String>,
    },
    /// Required dependency is not enabled for the title.
    #[error(
        "plugin '{plugin_id}' requires dependency '{dependency_id}' ({req}), which is not enabled"
    )]
    MissingDependency {
        /// Dependent plugin ID.
        plugin_id: String,
        /// Missing dependency ID.
        dependency_id: String,
        /// Required semver range.
        req: VersionReq,
    },
    /// Enabled dependency version does not satisfy the required semver range.
    #[error(
        "plugin '{plugin_id}' requires '{dependency_id}' matching '{req}', but enabled version is {found}"
    )]
    DependencyVersionMismatch {
        /// Dependent plugin ID.
        plugin_id: String,
        /// Dependency plugin ID.
        dependency_id: String,
        /// Required semver range.
        req: VersionReq,
        /// Enabled version that failed the range check.
        found: Version,
    },
    /// Two mutually conflicting plugins are enabled simultaneously.
    #[error(
        "plugin '{plugin_id}' conflicts with enabled plugin '{conflicting_id}@{conflicting_version}' (rule '{req}')"
    )]
    ConflictingPlugins {
        /// Declaring plugin ID.
        plugin_id: String,
        /// Conflicting enabled plugin ID.
        conflicting_id: String,
        /// Conflicting enabled plugin version.
        conflicting_version: Version,
        /// Matching conflict semver range.
        req: VersionReq,
    },
    /// No entrypoint in a required slot matched the active [`RunnerContext`].
    #[error("plugin '{plugin_id}' has no compatible entrypoint for slot '{slot}'")]
    NoMatchingEntrypointForSlot {
        /// Plugin ID.
        plugin_id: String,
        /// Unsatisfied slot name.
        slot: String,
    },
    /// `before` / `after` / dependency constraint contradicts declared `LoadStage` ordering.
    #[error(
        "unsatisfiable cross-stage load order: '{earlier_id}' ({earlier_stage:?}) must load before '{later_id}' ({later_stage:?})"
    )]
    CrossStageOrderConflict {
        /// Plugin required to run earlier.
        earlier_id: String,
        /// Stage of `earlier_id`.
        earlier_stage: LoadStage,
        /// Plugin required to run later.
        later_id: String,
        /// Stage of `later_id`.
        later_stage: LoadStage,
    },
    /// Cycle detected among `before` / `after` / dependency edges within a load stage.
    #[error("cyclic load_order dependency detected among plugins: {}", .0.join(", "))]
    LoadOrderCycle(Vec<String>),
}

/// Input candidate fed into [`resolve_plugins_to_lockfile`].
#[derive(Debug, Clone)]
pub struct ResolutionCandidate {
    /// Validated package manifest.
    pub manifest: Manifest,
    /// Immutable store directory (`store/<id>@<version>`).
    pub install_dir: PathBuf,
    /// Writable per-title plugin data directory (`data/<title_id>/<id>`).
    pub data_dir: PathBuf,
    /// Effective merged settings for this title.
    pub effective_settings: BTreeMap<String, serde_json::Value>,
    /// Effective merged keybinds for this title.
    pub effective_keybinds: Vec<EffectiveKeybind>,
}

/// Selects the highest-priority compatible entrypoint per `slot` for `manifest` under `ctx`.
pub fn select_entrypoints_for_plugin(
    install_dir: &Path,
    manifest: &Manifest,
    ctx: &RunnerContext,
) -> Result<Vec<LockedEntrypoint>, ResolveError> {
    if manifest.entrypoints.is_empty() {
        return Ok(Vec::new());
    }
    let mut slot_order = Vec::new();
    let mut by_slot: BTreeMap<String, Vec<(usize, &crate::manifest::Entrypoint)>> = BTreeMap::new();
    for (idx, ep) in manifest.entrypoints.iter().enumerate() {
        if !by_slot.contains_key(&ep.slot) {
            slot_order.push(ep.slot.clone());
        }
        by_slot.entry(ep.slot.clone()).or_default().push((idx, ep));
    }

    let mut selected = Vec::new();
    for slot in slot_order {
        let candidates = &by_slot[&slot];
        let any_in_allowed_plane = candidates
            .iter()
            .any(|(_, ep)| ctx.allowed_planes.contains(&ep.plane));

        let mut best: Option<(i32, i32, usize, &crate::manifest::Entrypoint)> = None;
        for &(decl_idx, ep) in candidates {
            let Some(specificity) = ep.matches_context(ctx) else {
                continue;
            };
            let replace = match best {
                None => true,
                Some((b_prio, b_spec, b_idx, _)) => {
                    (ep.priority, specificity, std::cmp::Reverse(decl_idx))
                        > (b_prio, b_spec, std::cmp::Reverse(b_idx))
                }
            };
            if replace {
                best = Some((ep.priority, specificity, decl_idx, ep));
            }
        }

        match best {
            Some((_, _, _, winner)) => {
                let mut resolved_path = install_dir.to_path_buf();
                for seg in winner.path.split('/') {
                    resolved_path.push(seg);
                }
                selected.push(LockedEntrypoint {
                    slot,
                    kind: winner.kind.clone(),
                    abi: winner.abi.clone(),
                    plane: winner.plane,
                    relative_path: winner.path.clone(),
                    resolved_path,
                    sha256: winner.sha256.to_ascii_lowercase(),
                    priority: winner.priority,
                });
            }
            None if !any_in_allowed_plane => {}
            None => {
                return Err(ResolveError::NoMatchingEntrypointForSlot {
                    plugin_id: manifest.package.id.clone(),
                    slot,
                });
            }
        }
    }

    if selected.is_empty() {
        return Err(ResolveError::NoMatchingEntrypointForSlot {
            plugin_id: manifest.package.id.clone(),
            slot: manifest.entrypoints[0].slot.clone(),
        });
    }
    Ok(selected)
}

/// Resolves a map of enabled [`ResolutionCandidate`]s into a deterministic [`PluginLockfile`].
pub fn resolve_plugins_to_lockfile(
    title_id: &str,
    game_version: Option<&str>,
    ctx: &RunnerContext,
    candidates: BTreeMap<String, ResolutionCandidate>,
) -> Result<PluginLockfile, ResolveError> {
    let eval_ctx = ctx.with_title(title_id, game_version);

    if candidates.is_empty() {
        let state_sha256 =
            compute_lockfile_sha256(title_id, game_version, PluginState::Vanilla, &[]);
        return Ok(PluginLockfile {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            title_id: title_id.to_string(),
            game_version: game_version.map(str::to_string),
            plugin_state: PluginState::Vanilla,
            state_sha256,
            plugins: Vec::new(),
            keybind_warnings: Vec::new(),
        });
    }

    let mut compat_map = BTreeMap::new();
    for (id, cand) in &candidates {
        let report = cand.manifest.evaluate_compatibility(&eval_ctx);
        if report.is_incompatible() {
            return Err(ResolveError::IncompatiblePlugin {
                id: id.clone(),
                reasons: report.reasons,
            });
        }
        compat_map.insert(id.clone(), report.status);
    }

    let edges = build_dependency_and_order_edges(&candidates)?;
    let ordered_ids = topo_sort_by_stage(&candidates, &edges)?;

    let mut locked_plugins = Vec::with_capacity(ordered_ids.len());
    let mut bind_inputs = Vec::with_capacity(ordered_ids.len());
    for id in ordered_ids {
        let cand = &candidates[&id];
        let selected_eps =
            select_entrypoints_for_plugin(&cand.install_dir, &cand.manifest, &eval_ctx)?;
        bind_inputs.push((id.clone(), cand.effective_keybinds.clone()));
        locked_plugins.push(LockedPlugin {
            id: id.clone(),
            name: cand.manifest.package.name.clone(),
            version: cand.manifest.package.version.clone(),
            stage: cand.manifest.load_order.stage,
            compat_status: compat_map[&id],
            install_dir: cand.install_dir.clone(),
            data_dir: cand.data_dir.clone(),
            permissions: cand.manifest.permissions.clone(),
            entrypoints: selected_eps,
            settings: cand.effective_settings.clone(),
            keybinds: cand.effective_keybinds.clone(),
        });
    }

    let keybind_warnings = detect_keybind_conflicts(&bind_inputs);
    let state_sha256 =
        compute_lockfile_sha256(title_id, game_version, PluginState::Modded, &locked_plugins);

    Ok(PluginLockfile {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        title_id: title_id.to_string(),
        game_version: game_version.map(str::to_string),
        plugin_state: PluginState::Modded,
        state_sha256,
        plugins: locked_plugins,
        keybind_warnings,
    })
}

fn build_dependency_and_order_edges(
    candidates: &BTreeMap<String, ResolutionCandidate>,
) -> Result<BTreeMap<String, BTreeSet<String>>, ResolveError> {
    let mut edges: BTreeMap<String, BTreeSet<String>> = candidates
        .keys()
        .map(|k| (k.clone(), BTreeSet::new()))
        .collect();

    for (id, cand) in candidates {
        let m = &cand.manifest;
        for (dep_id, req) in &m.dependencies {
            let Some(dep_cand) = candidates.get(dep_id) else {
                return Err(ResolveError::MissingDependency {
                    plugin_id: id.clone(),
                    dependency_id: dep_id.clone(),
                    req: req.clone(),
                });
            };
            if !req.matches(&dep_cand.manifest.package.version) {
                return Err(ResolveError::DependencyVersionMismatch {
                    plugin_id: id.clone(),
                    dependency_id: dep_id.clone(),
                    req: req.clone(),
                    found: dep_cand.manifest.package.version.clone(),
                });
            }
            if dep_id != id {
                edges.get_mut(dep_id).unwrap().insert(id.clone());
            }
        }

        for (opt_id, req) in &m.optional_dependencies {
            if let Some(opt_cand) = candidates.get(opt_id) {
                if !req.matches(&opt_cand.manifest.package.version) {
                    return Err(ResolveError::DependencyVersionMismatch {
                        plugin_id: id.clone(),
                        dependency_id: opt_id.clone(),
                        req: req.clone(),
                        found: opt_cand.manifest.package.version.clone(),
                    });
                }
                if opt_id != id && !m.load_order.before.iter().any(|b| b == opt_id) {
                    edges.get_mut(opt_id).unwrap().insert(id.clone());
                }
            }
        }

        for (conf_id, req) in &m.conflicts {
            if let Some(conf_cand) = candidates.get(conf_id)
                && req.matches(&conf_cand.manifest.package.version)
            {
                return Err(ResolveError::ConflictingPlugins {
                    plugin_id: id.clone(),
                    conflicting_id: conf_id.clone(),
                    conflicting_version: conf_cand.manifest.package.version.clone(),
                    req: req.clone(),
                });
            }
        }

        for after_id in &m.load_order.after {
            if after_id != id && candidates.contains_key(after_id) {
                edges.get_mut(after_id).unwrap().insert(id.clone());
            }
        }
        for before_id in &m.load_order.before {
            if before_id != id && candidates.contains_key(before_id) {
                edges.get_mut(id).unwrap().insert(before_id.clone());
            }
        }
    }

    for (u, targets) in &edges {
        let u_stage = candidates[u].manifest.load_order.stage;
        for v in targets {
            let v_stage = candidates[v].manifest.load_order.stage;
            if u_stage > v_stage {
                return Err(ResolveError::CrossStageOrderConflict {
                    earlier_id: u.clone(),
                    earlier_stage: u_stage,
                    later_id: v.clone(),
                    later_stage: v_stage,
                });
            }
        }
    }
    Ok(edges)
}

fn topo_sort_by_stage(
    candidates: &BTreeMap<String, ResolutionCandidate>,
    edges: &BTreeMap<String, BTreeSet<String>>,
) -> Result<Vec<String>, ResolveError> {
    let mut ordered_ids = Vec::with_capacity(candidates.len());
    for stage in [
        LoadStage::PreLoader,
        LoadStage::PostLoader,
        LoadStage::PostInit,
        LoadStage::Runtime,
    ] {
        let stage_nodes: BTreeSet<String> = candidates
            .iter()
            .filter(|(_, c)| c.manifest.load_order.stage == stage)
            .map(|(id, _)| id.clone())
            .collect();
        if stage_nodes.is_empty() {
            continue;
        }
        let mut indegree: BTreeMap<String, usize> =
            stage_nodes.iter().map(|id| (id.clone(), 0usize)).collect();
        for u in &stage_nodes {
            for v in &edges[u] {
                if stage_nodes.contains(v) {
                    *indegree.get_mut(v).unwrap() += 1;
                }
            }
        }
        let mut ready: BTreeSet<String> = indegree
            .iter()
            .filter(|&(_, &deg)| deg == 0)
            .map(|(id, _)| id.clone())
            .collect();
        let mut stage_out = Vec::with_capacity(stage_nodes.len());
        while let Some(u) = ready.pop_first() {
            stage_out.push(u.clone());
            for v in &edges[&u] {
                if let Some(deg) = indegree.get_mut(v) {
                    *deg -= 1;
                    if *deg == 0 {
                        ready.insert(v.clone());
                    }
                }
            }
        }
        if stage_out.len() != stage_nodes.len() {
            let cycle_nodes: Vec<String> = indegree
                .into_iter()
                .filter(|(_, deg)| *deg > 0)
                .map(|(id, _)| id)
                .collect();
            return Err(ResolveError::LoadOrderCycle(cycle_nodes));
        }
        ordered_ids.extend(stage_out);
    }
    Ok(ordered_ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_candidate(id: &str, extra_toml: &str) -> (String, ResolutionCandidate) {
        let raw = format!(
            r#"
schema_version = "1.0"
[package]
id = "{id}"
name = "{id}"
version = "1.0.0"
{extra_toml}
"#
        );
        let manifest = Manifest::from_toml_str(&raw).unwrap();
        (
            id.to_string(),
            ResolutionCandidate {
                manifest,
                install_dir: PathBuf::from(format!("/tmp/store/{id}@1.0.0")),
                data_dir: PathBuf::from(format!("/tmp/data/00000001/{id}")),
                effective_settings: BTreeMap::new(),
                effective_keybinds: Vec::new(),
            },
        )
    }

    #[test]
    fn maps_unix_paths_to_wine_z_drive() {
        assert_eq!(
            unix_to_wine_z_path_str("/home/user/plugins/store/acme.mod@1.0.0/bin/mod.dll"),
            Some(r"Z:\home\user\plugins\store\acme.mod@1.0.0\bin\mod.dll".to_string())
        );
        assert_eq!(unix_to_wine_z_path_str("/"), Some(r"Z:\".to_string()));
        assert_eq!(unix_to_wine_z_path_str(r"C:\mods\mod.dll"), None);
    }

    #[test]
    fn detects_keyboard_and_gamepad_keybind_collisions() {
        let binds = vec![
            (
                "acme.cam".to_string(),
                vec![EffectiveKeybind {
                    id: "toggle".to_string(),
                    label: "Toggle Cam".to_string(),
                    key: "ctrl + f4".to_string(),
                    default_key: "Ctrl+F4".to_string(),
                    chord_gamepad: Some("L3+R3".to_string()),
                    default_chord_gamepad: Some("L3+R3".to_string()),
                    description: None,
                }],
            ),
            (
                "acme.hud".to_string(),
                vec![EffectiveKeybind {
                    id: "hide".to_string(),
                    label: "Hide HUD".to_string(),
                    key: "CTRL+F4".to_string(),
                    default_key: "F5".to_string(),
                    chord_gamepad: Some("l3 + r3".to_string()),
                    default_chord_gamepad: None,
                    description: None,
                }],
            ),
        ];
        let warnings = detect_keybind_conflicts(&binds);
        assert_eq!(warnings.len(), 2);
    }

    #[test]
    fn enforces_conflicts_missing_deps_and_detects_cycles() {
        let ctx = RunnerContext::boxon_default();

        // Missing dependency
        let cands = BTreeMap::from([minimal_candidate(
            "acme.consumer",
            "[dependencies]\n\"acme.base\" = \"^1.0\"",
        )]);
        assert!(matches!(
            resolve_plugins_to_lockfile("00000001", None, &ctx, cands),
            Err(ResolveError::MissingDependency { .. })
        ));

        // Mutual conflict
        let cands = BTreeMap::from([
            minimal_candidate("acme.alpha", "[conflicts]\n\"acme.beta\" = \"*\""),
            minimal_candidate("acme.beta", ""),
        ]);
        assert!(matches!(
            resolve_plugins_to_lockfile("00000001", None, &ctx, cands),
            Err(ResolveError::ConflictingPlugins { .. })
        ));

        // Load-order cycle within same stage
        let cands = BTreeMap::from([
            minimal_candidate("acme.one", "[load_order]\nafter = [\"acme.two\"]"),
            minimal_candidate("acme.two", "[load_order]\nafter = [\"acme.one\"]"),
        ]);
        assert!(matches!(
            resolve_plugins_to_lockfile("00000001", None, &ctx, cands),
            Err(ResolveError::LoadOrderCycle(_))
        ));
    }
}
