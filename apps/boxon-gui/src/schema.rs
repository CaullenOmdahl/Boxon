//! Declarative title profile & Tier 3 overlay schema editor model.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use boxon_game::profile::PROFILE_SCHEMA_VERSION;
use serde::{Deserialize, Serialize};

/// Editable field constraint kinds mirroring Tier 3 `vkback` external config schemas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SchemaFieldKind {
    Bool,
    Int { min: i64, max: i64, step: i64 },
    Float { min: f32, max: f32, step: f32 },
    Enum { choices: Vec<String> },
}

/// One Tier 3 overlay setting exposed in the launcher schema UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SchemaFieldUi {
    pub key: String,
    pub label: String,
    pub spec: SchemaFieldKind,
    pub value: String,
    #[serde(default)]
    pub restart_required: bool,
}

/// Declarative per-title profile document combining header metadata and Tier 3 knobs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TitleProfileDocument {
    pub schema_version: u32,
    pub label: String,
    pub title_id: String,
    pub pe_blake3: String,
    pub default_fps: u32,
    #[serde(default)]
    pub descriptor_patch_sites: usize,
    #[serde(default)]
    pub fields: Vec<SchemaFieldUi>,
    #[serde(default)]
    pub notes: BTreeMap<String, String>,
}

impl TitleProfileDocument {
    /// Creates an empty declarative profile template for `title_id`.
    #[cfg(test)]
    pub fn empty_for(title_id: &str, label: &str) -> Self {
        Self {
            schema_version: PROFILE_SCHEMA_VERSION,
            label: label.to_owned(),
            title_id: title_id.to_owned(),
            pe_blake3: String::new(),
            default_fps: 60,
            descriptor_patch_sites: 0,
            fields: Vec::new(),
            notes: BTreeMap::new(),
        }
    }

    /// Validates the document schema version and every Tier 3 field value against its spec.
    ///
    /// INVARIANT (#320): All profile writes pass through `validate()` so unvalidated UI input can
    /// never be persisted to TOML.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != PROFILE_SCHEMA_VERSION {
            bail!(
                "unsupported profile schema_version {} (expected {})",
                self.schema_version,
                PROFILE_SCHEMA_VERSION
            );
        }
        for field in &self.fields {
            validate_field_value(&field.spec, &field.value)
                .with_context(|| format!("invalid value for field {:?}", field.key))?;
        }
        Ok(())
    }

    /// Validates and updates a Tier 3 field value by key.
    #[cfg(test)]
    pub fn set_field_value(&mut self, key: &str, raw_value: &str) -> Result<()> {
        let Some(field) = self.fields.iter_mut().find(|f| f.key == key) else {
            bail!("unknown schema field key: {key}");
        };
        validate_field_value(&field.spec, raw_value)?;
        field.value = raw_value.to_owned();
        Ok(())
    }
}

/// Validates a string representation against `kind`.
pub fn validate_field_value(kind: &SchemaFieldKind, raw: &str) -> Result<()> {
    match kind {
        SchemaFieldKind::Bool => {
            if !matches!(raw.trim(), "true" | "false" | "0" | "1") {
                bail!("invalid boolean value: {raw:?}");
            }
        }
        SchemaFieldKind::Int { min, max, .. } => {
            let v: i64 = raw
                .trim()
                .parse()
                .with_context(|| format!("invalid int value: {raw:?}"))?;
            if !(min..=max).contains(&&v) {
                bail!("int value {v} outside range {min}..={max}");
            }
        }
        SchemaFieldKind::Float { min, max, .. } => {
            let v: f32 = raw
                .trim()
                .parse()
                .with_context(|| format!("invalid float value: {raw:?}"))?;
            if !v.is_finite() || !(min..=max).contains(&&v) {
                bail!("float value {v} outside range {min}..={max}");
            }
        }
        SchemaFieldKind::Enum { choices } => {
            if !choices.iter().any(|c| c == raw) {
                bail!("value {raw:?} is not one of {:?}", choices);
            }
        }
    }
    Ok(())
}

/// Loads a declarative [`TitleProfileDocument`] TOML file.
pub fn load_profile_doc(path: &Path) -> Result<TitleProfileDocument> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let doc: TitleProfileDocument =
        toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    if doc.schema_version != PROFILE_SCHEMA_VERSION {
        bail!(
            "unsupported profile schema_version {} (expected {})",
            doc.schema_version,
            PROFILE_SCHEMA_VERSION
        );
    }
    Ok(doc)
}

/// Atomically persists a validated [`TitleProfileDocument`] to TOML.
pub fn save_profile_doc(path: &Path, doc: &TitleProfileDocument) -> Result<()> {
    doc.validate()?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let text = toml::to_string_pretty(doc)?;
    let tmp = path.with_extension(format!("toml.tmp.{}", std::process::id()));
    std::fs::write(&tmp, text)
        .and_then(|()| std::fs::rename(&tmp, path))
        .with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_declarative_profile_and_tier3_fields_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profile.toml");

        let mut doc = TitleProfileDocument::empty_for("CAFE1111", "Sample Workload Profile");
        doc.default_fps = 120;
        doc.fields = vec![
            SchemaFieldUi {
                key: "ambient_occlusion".to_owned(),
                label: "Ambient Occlusion".to_owned(),
                spec: SchemaFieldKind::Bool,
                value: "true".to_owned(),
                restart_required: false,
            },
            SchemaFieldUi {
                key: "render_scale".to_owned(),
                label: "Render Scale".to_owned(),
                spec: SchemaFieldKind::Float {
                    min: 0.5,
                    max: 1.0,
                    step: 0.05,
                },
                value: "0.85".to_owned(),
                restart_required: false,
            },
            SchemaFieldUi {
                key: "compute_tier".to_owned(),
                label: "Compute Tier".to_owned(),
                spec: SchemaFieldKind::Enum {
                    choices: vec!["low".to_owned(), "medium".to_owned(), "high".to_owned()],
                },
                value: "medium".to_owned(),
                restart_required: true,
            },
        ];

        assert!(doc.set_field_value("render_scale", "0.90").is_ok());
        assert!(doc.set_field_value("render_scale", "1.75").is_err());
        assert!(doc.set_field_value("compute_tier", "ultra").is_err());
        assert!(doc.set_field_value("compute_tier", "high").is_ok());

        save_profile_doc(&path, &doc).unwrap();
        let loaded = load_profile_doc(&path).unwrap();
        assert_eq!(loaded, doc);
        assert_eq!(loaded.fields[1].value, "0.90");
        assert_eq!(loaded.fields[2].value, "high");

        // INVARIANT (#320): save_profile_doc rejects invalid field values and bad schema_version
        // before touching disk.
        let mut bad_doc = doc.clone();
        bad_doc.fields[1].value = "9.99".to_owned();
        let bad_path = dir.path().join("bad-profile.toml");
        assert!(save_profile_doc(&bad_path, &bad_doc).is_err());
        assert!(!bad_path.exists());

        let mut bad_ver = doc;
        bad_ver.schema_version = PROFILE_SCHEMA_VERSION + 1;
        assert!(save_profile_doc(&bad_path, &bad_ver).is_err());
        assert!(!bad_path.exists());
    }
}
