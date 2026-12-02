//! External configuration schema model, discovery, and field stepping for Tier 3
//! overlay customization of D3D12.X custom software and homebrew test workloads.

use std::path::{Path, PathBuf};

use super::target::{
    apply_to_ini, apply_to_json, apply_to_xml, extract_xml_value, json_value_to_string, parse_ini_section,
};
use super::toml_parse::parse_toml_schema;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TargetFormat {
    XmlValueAttr,
    XmlTag,
    Ini,
    Json,
}

impl TargetFormat {
    pub(crate) fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "xml_value_attr" | "xml-value-attr" => Ok(Self::XmlValueAttr),
            "xml_tag" | "xml-tag" => Ok(Self::XmlTag),
            "ini" => Ok(Self::Ini),
            "json" => Ok(Self::Json),
            other => Err(format!("unknown target format: {other}")),
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum FieldKind {
    Bool,
    Int { min: i64, max: i64, step: i64 },
    Float { min: f32, max: f32, step: f32, precision: usize },
    Enum { choices: Vec<String> },
}

#[derive(Clone, PartialEq, Debug)]
pub struct SchemaField {
    pub key: String,
    pub label: String,
    pub kind: FieldKind,
    pub default: String,
    pub restart_required: bool,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SchemaPreset {
    pub name: String,
    pub overrides: Vec<(String, String)>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExternalConfigSchema {
    pub title: String,
    pub format: TargetFormat,
    pub target_rel_path: PathBuf,
    pub target_path: Option<PathBuf>,
    pub root_tag: String,
    pub section_tag: Option<String>,
    pub presets: Vec<SchemaPreset>,
    pub fields: Vec<SchemaField>,
}

#[derive(Default)]
pub(crate) struct RawField {
    pub key: Option<String>,
    pub label: Option<String>,
    pub kind: Option<String>,
    pub default: Option<String>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub step: Option<f64>,
    pub precision: Option<usize>,
    pub choices: Vec<String>,
    pub restart_required: Option<bool>,
}

impl RawField {
    pub(crate) fn build(self) -> Result<SchemaField, String> {
        let key = self.key.filter(|k| !k.is_empty()).ok_or("field missing key")?;
        let label = self.label.filter(|l| !l.is_empty()).unwrap_or_else(|| key.clone());
        let kind_str = self.kind.unwrap_or_else(|| "bool".to_owned());
        let kind = match kind_str.trim().to_ascii_lowercase().as_str() {
            "bool" => FieldKind::Bool,
            "int" => {
                if self.min.is_some_and(|v| !v.is_finite())
                    || self.max.is_some_and(|v| !v.is_finite())
                    || self.step.is_some_and(|v| !v.is_finite())
                {
                    return Err(format!("int field {key} has non-finite bounds"));
                }
                let min = self.min.map_or(0, |v| v as i64);
                let max = self.max.map_or(100, |v| v as i64);
                if min > max {
                    return Err(format!("int field {key} has min ({min}) > max ({max})"));
                }
                FieldKind::Int {
                    min,
                    max,
                    step: self.step.map_or(1, |v| (v as i64).max(1)),
                }
            }
            "float" => {
                let min = self.min.map_or(0.0_f32, |v| v as f32);
                let max = self.max.map_or(1.0_f32, |v| v as f32);
                let step = self.step.map_or(0.1_f32, |v| v as f32);
                if !min.is_finite() || !max.is_finite() || !step.is_finite() {
                    return Err(format!("float field {key} has non-finite bounds"));
                }
                if min > max {
                    return Err(format!("float field {key} has min ({min}) > max ({max})"));
                }
                FieldKind::Float {
                    min,
                    max,
                    step,
                    precision: self.precision.unwrap_or(2).min(6),
                }
            }
            "enum" => {
                if self.choices.is_empty() {
                    return Err(format!("enum field {key} has empty choices"));
                }
                FieldKind::Enum { choices: self.choices }
            }
            other => return Err(format!("unknown field kind: {other}")),
        };
        let default = self.default.unwrap_or_else(|| fallback_for_kind(&kind));
        Ok(SchemaField {
            key,
            label,
            kind,
            default,
            restart_required: self.restart_required.unwrap_or(true),
        })
    }
}

impl ExternalConfigSchema {
    pub fn parse_str(text: &str, is_json: bool) -> Result<Self, String> {
        if is_json || text.trim_start().starts_with('{') {
            parse_json_schema(text)
        } else {
            parse_toml_schema(text)
        }
    }

    pub fn default_values(&self) -> Vec<String> {
        self.fields.iter().map(|f| normalize_or_default(f, &f.default)).collect()
    }

    pub fn apply_preset(&self, preset_idx: usize) -> Vec<String> {
        let mut vals = self.default_values();
        let Some(preset) = self.presets.get(preset_idx) else {
            return vals;
        };
        for (k, raw) in &preset.overrides {
            if let Some(pos) = self.fields.iter().position(|f| f.key == *k) {
                vals[pos] = normalize_or_default(&self.fields[pos], raw);
            }
        }
        vals
    }

    pub fn load_values(&self, text: &str) -> Vec<String> {
        let mut vals = self.default_values();
        match self.format {
            TargetFormat::XmlValueAttr | TargetFormat::XmlTag => {
                for (i, f) in self.fields.iter().enumerate() {
                    if let Some(raw) = extract_xml_value(text, self.section_tag.as_deref(), &f.key) {
                        vals[i] = normalize_or_default(f, &raw);
                    }
                }
            }
            TargetFormat::Ini => {
                let parsed = parse_ini_section(text, self.section_tag.as_deref());
                for (i, f) in self.fields.iter().enumerate() {
                    if let Some((_, raw)) = parsed.iter().rfind(|(k, _)| k == &f.key) {
                        vals[i] = normalize_or_default(f, raw);
                    }
                }
            }
            TargetFormat::Json => {
                if let Ok(root) = serde_json::from_str::<serde_json::Value>(text) {
                    let obj = match self.section_tag.as_deref() {
                        Some(sec) => root.get(sec).and_then(|v| v.as_object()),
                        None => root.as_object(),
                    };
                    if let Some(map) = obj {
                        for (i, f) in self.fields.iter().enumerate() {
                            if let Some(v) = map.get(&f.key) {
                                vals[i] = normalize_or_default(f, &json_value_to_string(v));
                            }
                        }
                    }
                }
            }
        }
        vals
    }

    pub fn apply_to_target(&self, existing: Option<&str>, values: &[String]) -> String {
        let pairs: Vec<(&str, String)> = self
            .fields
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let v = values
                    .get(i)
                    .map_or_else(|| normalize_or_default(f, &f.default), |s| normalize_or_default(f, s));
                (f.key.as_str(), v)
            })
            .collect();
        match self.format {
            TargetFormat::XmlValueAttr | TargetFormat::XmlTag => apply_to_xml(self, existing, &pairs),
            TargetFormat::Ini => apply_to_ini(self.section_tag.as_deref(), existing, &pairs),
            TargetFormat::Json => apply_to_json(self, existing, &pairs),
        }
    }
}

pub fn step_value(field: &SchemaField, current: &str, dir: i32) -> String {
    match &field.kind {
        FieldKind::Bool => {
            let cur = parse_bool_strict(current).unwrap_or_else(|| parse_bool_strict(&field.default).unwrap_or(false));
            if if dir == 0 { cur } else { !cur } { "true".to_owned() } else { "false".to_owned() }
        }
        FieldKind::Int { min, max, step } => {
            let step = (*step).max(1);
            let cur = current
                .trim()
                .parse::<i64>()
                .ok()
                .or_else(|| field.default.trim().parse::<i64>().ok())
                .unwrap_or(*min);
            let next = if dir < 0 { cur.saturating_sub(step) } else if dir > 0 { cur.saturating_add(step) } else { cur };
            next.clamp(*min, *max).to_string()
        }
        FieldKind::Float { min, max, step, precision } => {
            let step = if *step > 0.0 && step.is_finite() { *step } else { 0.1 };
            let cur = current
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .or_else(|| field.default.trim().parse::<f32>().ok().filter(|v| v.is_finite()))
                .unwrap_or(*min);
            let snapped = (((cur + step * (dir as f32)) / step).round() * step).clamp(*min, *max);
            let clean = if snapped.abs() < 1e-6 { 0.0 } else { snapped };
            format!("{clean:.precision$}")
        }
        FieldKind::Enum { choices } => {
            if choices.is_empty() {
                return current.to_owned();
            }
            let pos = choices
                .iter()
                .position(|c| c == current)
                .or_else(|| choices.iter().position(|c| c.eq_ignore_ascii_case(current)))
                .unwrap_or(0);
            let next = if dir < 0 {
                (pos + choices.len() - 1) % choices.len()
            } else if dir > 0 {
                (pos + 1) % choices.len()
            } else {
                pos
            };
            choices[next].clone()
        }
    }
}

pub(crate) fn parse_bool_strict(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn normalize_or_default(field: &SchemaField, raw: &str) -> String {
    normalize_opt(field, raw).unwrap_or_else(|| normalize_opt(field, &field.default).unwrap_or_else(|| fallback_for_kind(&field.kind)))
}

fn fallback_for_kind(kind: &FieldKind) -> String {
    match kind {
        FieldKind::Bool => "false".to_owned(),
        FieldKind::Int { min, .. } => min.to_string(),
        FieldKind::Float { min, precision, .. } => format!("{min:.precision$}"),
        FieldKind::Enum { choices } => choices.first().cloned().unwrap_or_default(),
    }
}

fn normalize_opt(field: &SchemaField, raw: &str) -> Option<String> {
    match &field.kind {
        FieldKind::Bool => parse_bool_strict(raw).map(|b| if b { "true".to_owned() } else { "false".to_owned() }),
        FieldKind::Int { min, max, .. } => raw.trim().parse::<i64>().ok().map(|v| v.clamp(*min, *max).to_string()),
        FieldKind::Float { min, max, precision, .. } => raw
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| {
                let c = v.clamp(*min, *max);
                let clean = if c.abs() < 1e-6 { 0.0 } else { c };
                format!("{clean:.precision$}")
            }),
        FieldKind::Enum { choices } => choices
            .iter()
            .find(|c| c.as_str() == raw.trim())
            .or_else(|| choices.iter().find(|c| c.eq_ignore_ascii_case(raw.trim())))
            .cloned(),
    }
}

pub fn discover_and_load_schema(
    storage_hint: Option<&str>,
    override_path: Option<&Path>,
) -> Option<(PathBuf, ExternalConfigSchema)> {
    if let Some(p) = override_path {
        return load_schema_file(p);
    }
    if let Some(env_path) = std::env::var_os("BOXON_OVERLAY_SCHEMA").filter(|v| !v.is_empty()) {
        return load_schema_file(Path::new(&env_path));
    }
    if cfg!(test) {
        return None;
    }
    let title_id = std::env::var_os("BOXON_TITLE_ID")
        .filter(|v| !v.is_empty())
        .map(|v| v.to_string_lossy().into_owned())
        .or_else(|| infer_title_id(storage_hint))?;
    for dir in profile_search_dirs() {
        for ext in ["overlay.toml", "overlay.json"] {
            let cand = dir.join(format!("{title_id}.{ext}"));
            if cand.is_file()
                && let Some(loaded) = load_schema_file(&cand)
            {
                return Some(loaded);
            }
        }
    }
    None
}

fn load_schema_file(path: &Path) -> Option<(PathBuf, ExternalConfigSchema)> {
    let text = std::fs::read_to_string(path).ok()?;
    let is_json = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let schema = ExternalConfigSchema::parse_str(&text, is_json).ok()?;
    Some((path.to_path_buf(), schema))
}

fn resolve_host_path(p: PathBuf) -> PathBuf {
    #[cfg(windows)]
    if let Some(s) = p.to_str()
        && s.starts_with('/')
    {
        return PathBuf::from(format!("Z:{}", s.replace('/', "\\")));
    }
    p
}

fn profile_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(d) = std::env::var_os("BOXON_DATA_DIR").filter(|v| !v.is_empty()) {
        dirs.push(resolve_host_path(PathBuf::from(d)).join("profiles"));
    }
    let xdg_data = std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(|v| resolve_host_path(PathBuf::from(v)))
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| resolve_host_path(PathBuf::from(h)).join(".local/share")));
    if let Some(d) = xdg_data {
        dirs.push(d.join("boxon/profiles"));
    }
    let xdg_cfg = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(|v| resolve_host_path(PathBuf::from(v)))
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| resolve_host_path(PathBuf::from(h)).join(".config")));
    if let Some(c) = xdg_cfg {
        dirs.push(c.join("boxon/profiles"));
    }
    #[cfg(windows)]
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(local).join("Boxon/profiles"));
    }
    dirs
}

pub fn translate_storage_hint(raw: &str) -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if (raw.len() >= 3 && raw.as_bytes()[1] == b':') || raw.starts_with('/') {
            return Some(resolve_host_path(PathBuf::from(raw)));
        }
        return None;
    }
    #[cfg(not(windows))]
    if raw.len() >= 3 && raw.as_bytes()[1] == b':' {
        let drive = raw.as_bytes()[0].to_ascii_lowercase() as char;
        let rest = raw[2..].replace('\\', "/");
        if drive == 'z' {
            Some(PathBuf::from(rest))
        } else if drive == 'c' {
            std::env::var_os("WINEPREFIX")
                .filter(|v| !v.is_empty())
                .map(|wp| PathBuf::from(wp).join("drive_c").join(rest.trim_start_matches('/')))
        } else {
            None
        }
    } else if raw.starts_with('/') {
        Some(PathBuf::from(raw))
    } else {
        None
    }
}

fn infer_title_id(storage_hint: Option<&str>) -> Option<String> {
    let path = translate_storage_hint(storage_hint?)?;
    if path.file_name()?.to_str()?.eq_ignore_ascii_case("storage") {
        path.parent()?.file_name()?.to_str().map(str::to_owned)
    } else {
        None
    }
}

pub fn resolve_target_path(schema: &ExternalConfigSchema, storage_hint: Option<&str>) -> Option<PathBuf> {
    if let Some(p) = &schema.target_path {
        return Some(p.clone());
    }
    if let Some(raw) = storage_hint
        && let Some(storage) = translate_storage_hint(raw)
    {
        return Some(storage.join(&schema.target_rel_path));
    }
    if cfg!(test) {
        return None;
    }
    let mut data_roots = Vec::new();
    if let Some(d) = std::env::var_os("BOXON_DATA_DIR").filter(|v| !v.is_empty()) {
        data_roots.push(resolve_host_path(PathBuf::from(d)));
    }
    if let Some(wp) = std::env::var_os("WINEPREFIX").filter(|v| !v.is_empty()) {
        let users = resolve_host_path(PathBuf::from(wp)).join("drive_c/users");
        if let Ok(rd) = std::fs::read_dir(users) {
            for e in rd.flatten() {
                data_roots.push(e.path().join("AppData/Local/boxon/data"));
            }
        }
    }
    if let Some(d) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        data_roots.push(resolve_host_path(PathBuf::from(d)).join("boxon/data"));
    } else if let Some(h) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        data_roots.push(resolve_host_path(PathBuf::from(h)).join(".local/share/boxon/data"));
    }
    #[cfg(windows)]
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        data_roots.push(PathBuf::from(local).join("Boxon/data"));
    }
    let title_id = std::env::var_os("BOXON_TITLE_ID").filter(|v| !v.is_empty()).map(|v| v.to_string_lossy().into_owned());
    resolve_target_in_roots(&data_roots, title_id.as_deref(), &schema.target_rel_path)
}

fn resolve_target_in_roots(
    data_roots: &[PathBuf],
    title_id: Option<&str>,
    target_rel_path: &Path,
) -> Option<PathBuf> {
    for root in data_roots {
        if let Some(id) = title_id {
            let cand = root.join(id).join("storage").join(target_rel_path);
            if cand.is_file() {
                return Some(cand);
            }
        } else if let Ok(rd) = std::fs::read_dir(root) {
            for e in rd.flatten() {
                let cand = e.path().join("storage").join(target_rel_path);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn parse_json_schema(text: &str) -> Result<ExternalConfigSchema, String> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("invalid schema JSON: {e}"))?;
    let root = v.as_object().ok_or("schema JSON root must be an object")?;
    let schema_obj = root.get("schema").and_then(|s| s.as_object()).unwrap_or(root);
    let title = schema_obj.get("title").and_then(|s| s.as_str()).unwrap_or("External Config").to_owned();
    let format = schema_obj
        .get("format")
        .and_then(|s| s.as_str())
        .map(TargetFormat::parse)
        .transpose()?
        .unwrap_or(TargetFormat::XmlValueAttr);
    let target_rel_path = match schema_obj.get("target_rel_path") {
        None | Some(serde_json::Value::Null) => PathBuf::from("config.xml"),
        Some(serde_json::Value::String(s)) => {
            if s.trim().is_empty() {
                return Err("target_rel_path must not be empty".to_owned());
            }
            PathBuf::from(s)
        }
        Some(_) => return Err("target_rel_path must be a string".to_owned()),
    };
    let target_path = schema_obj
        .get("target_path")
        .and_then(|s| s.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let root_tag = schema_obj.get("root_tag").and_then(|s| s.as_str()).unwrap_or("Settings").to_owned();
    let section_tag = schema_obj.get("section_tag").and_then(|s| s.as_str()).filter(|s| !s.is_empty()).map(str::to_owned);

    let mut presets = Vec::new();
    if let Some(arr) = root.get("presets").and_then(|p| p.as_array()) {
        for item in arr {
            let Some(obj) = item.as_object() else { continue };
            let name = obj.get("name").and_then(|s| s.as_str()).unwrap_or("Preset").to_owned();
            let mut overrides = Vec::new();
            if let Some(vals) = obj.get("values").and_then(|v| v.as_object()) {
                for (k, val) in vals {
                    overrides.push((k.clone(), json_value_to_string(val)));
                }
            }
            presets.push(SchemaPreset { name, overrides });
        }
    }
    let mut fields = Vec::new();
    if let Some(arr) = root.get("fields").and_then(|f| f.as_array()) {
        for item in arr {
            let Some(obj) = item.as_object() else { continue };
            let raw = RawField {
                key: obj.get("key").and_then(|v| v.as_str()).map(str::to_owned),
                label: obj.get("label").and_then(|v| v.as_str()).map(str::to_owned),
                kind: obj.get("kind").and_then(|v| v.as_str()).map(str::to_owned),
                default: obj.get("default").map(json_value_to_string).filter(|s| !s.is_empty()),
                min: obj.get("min").and_then(|v| v.as_f64()),
                max: obj.get("max").and_then(|v| v.as_f64()),
                step: obj.get("step").and_then(|v| v.as_f64()),
                precision: obj.get("precision").and_then(|v| v.as_u64()).map(|u| u as usize),
                choices: obj
                    .get("choices")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().map(json_value_to_string).filter(|s| !s.is_empty()).collect())
                    .unwrap_or_default(),
                restart_required: obj.get("restart_required").and_then(|v| v.as_bool()),
            };
            fields.push(raw.build()?);
        }
    }
    if fields.is_empty() {
        return Err("schema defines no fields".to_owned());
    }
    Ok(ExternalConfigSchema {
        title,
        format,
        target_rel_path,
        target_path,
        root_tag,
        section_tag,
        presets,
        fields,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_TOML: &str = r#"
# Custom Software Runtime external config schema
[schema]
title = "Homebrew Workload Config"
format = "xml_value_attr"
target_rel_path = "config/workload.xml"
root_tag = "Config"
section_tag = "render"

[[presets]]
name = "Baseline"
values = { dynamicShadows = false, lodScale = 1.0, sampleCount = "4" }

[[presets]]
name = "Stress"
values = { dynamicShadows = true, lodScale = 1.5, sampleCount = "8" }

[[fields]]
key = "dynamicShadows"
label = "Dynamic Shadows"
kind = "bool"
default = "true"
restart_required = true

[[fields]]
key = "lodScale"
label = "LOD Scale"
kind = "float"
default = "1.0"
min = 0.5
max = 2.0
step = 0.25
precision = 2

[[fields]]
key = "sampleCount"
label = "Sample Count"
kind = "enum"
default = "4"
choices = ["1", "2", "4", "8"]
"#;

    #[test]
    fn toml_schema_and_xml_roundtrip_preserve_unknown_tags() {
        let schema = ExternalConfigSchema::parse_str(SAMPLE_TOML, false).unwrap();
        assert_eq!(schema.title, "Homebrew Workload Config");
        assert_eq!(schema.format, TargetFormat::XmlValueAttr);
        assert_eq!(schema.presets.len(), 2);
        assert_eq!(schema.fields.len(), 3);

        let existing = "\
<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<Config>
  <version value=\"3\" />
  <render>
    <dynamicShadows value=\"false\" />
    <lodScale value=\"0.75\" />
    <customUnknown value=\"keep_me\" />
  </render>
</Config>
";
        assert_eq!(schema.load_values(existing), vec!["false", "0.75", "4"]);
        let stress = schema.apply_preset(1);
        assert_eq!(stress, vec!["true", "1.50", "8"]);

        let written = schema.apply_to_target(Some(existing), &stress);
        assert!(written.contains("<customUnknown value=\"keep_me\" />"));
        assert!(written.contains("<version value=\"3\" />"));
        assert!(written.contains("<dynamicShadows value=\"true\" />"));
        assert!(written.contains("<lodScale value=\"1.50\" />"));
        assert!(written.contains("<sampleCount value=\"8\" />"));
        assert_eq!(schema.load_values(&written), vec!["true", "1.50", "8"]);
    }

    #[test]
    fn json_schema_ini_and_json_targets_preserve_unknown_entries() {
        let json_schema = r#"
        {
          "schema": {
            "title": "INI Workload",
            "format": "ini",
            "target_rel_path": "cfg/user.ini",
            "section_tag": "Graphics"
          },
          "presets": [
            { "name": "Low", "values": { "aniso": 2, "vsync": false } }
          ],
          "fields": [
            { "key": "vsync", "label": "VSync", "kind": "bool", "default": true },
            { "key": "aniso", "label": "Aniso", "kind": "int", "default": 4, "min": 1, "max": 16, "step": 2 }
          ]
        }
        "#;
        let schema = ExternalConfigSchema::parse_str(json_schema, true).unwrap();
        let existing_ini = "# header comment\n[Audio]\nvolume = 80\n\n[Graphics]\nvsync = true\nkeep_ini = 42\n";
        assert_eq!(schema.load_values(existing_ini), vec!["true", "4"]);

        let low = schema.apply_preset(0);
        let updated_ini = schema.apply_to_target(Some(existing_ini), &low);
        assert!(updated_ini.contains("# header comment"));
        assert!(updated_ini.contains("[Audio]\nvolume = 80"));
        assert!(updated_ini.contains("keep_ini = 42"));
        assert!(updated_ini.contains("vsync = false"));
        assert!(updated_ini.contains("aniso = 2"));

        let mut json_target_schema = schema.clone();
        json_target_schema.format = TargetFormat::Json;
        let existing_json = "{\"Graphics\":{\"vsync\":true,\"preserveMe\":123},\"other\":true}";
        let updated_json = json_target_schema.apply_to_target(Some(existing_json), &low);
        let parsed: serde_json::Value = serde_json::from_str(&updated_json).unwrap();
        assert_eq!(parsed["Graphics"]["preserveMe"], 123);
        assert_eq!(parsed["Graphics"]["vsync"], false);
        assert_eq!(parsed["Graphics"]["aniso"], 2);
        assert_eq!(parsed["other"], true);
    }

    #[test]
    fn step_value_clamps_and_cycles_all_field_kinds() {
        let schema = ExternalConfigSchema::parse_str(SAMPLE_TOML, false).unwrap();
        assert_eq!(step_value(&schema.fields[0], "true", 1), "false");
        assert_eq!(step_value(&schema.fields[1], "2.00", 1), "2.00");
        assert_eq!(step_value(&schema.fields[1], "1.00", -1), "0.75");
        assert_eq!(step_value(&schema.fields[2], "8", 1), "1");
        assert_eq!(step_value(&schema.fields[2], "1", -1), "8");
    }

    #[test]
    fn infer_title_id_and_storage_hint_paths() {
        assert_eq!(
            infer_title_id(Some("Z:\\home\\user\\.local\\share\\boxon\\data\\ABCD1234\\storage")),
            Some("ABCD1234".to_owned())
        );
        assert_eq!(
            infer_title_id(Some("/data/boxon/0000CAFE/storage")),
            Some("0000CAFE".to_owned())
        );
        assert_eq!(infer_title_id(Some("/data/custom")), None);
    }

    #[test]
    fn xml_tag_format_and_preset_subtable_roundtrip() {
        let toml = r#"
[schema]
title = "Tag Workload"
format = "xml_tag"
target_rel_path = "cfg/tags.xml"
root_tag = "Root"

[[presets]]
name = "Quiet"
[presets.values]
threads = 2
hdr = false

[[fields]]
key = "threads"
kind = "int"
default = 4
min = 1
max = 8
step = 1

[[fields]]
key = "hdr"
kind = "bool"
default = true
"#;
        let schema = ExternalConfigSchema::parse_str(toml, false).unwrap();
        let vals = schema.apply_preset(0);
        assert_eq!(vals, vec!["2", "false"]);
        let fresh = schema.apply_to_target(None, &vals);
        assert!(fresh.contains("<Root>"));
        assert!(fresh.contains("<threads>2</threads>"));
        assert!(fresh.contains("<hdr>false</hdr>"));
        assert_eq!(schema.load_values(&fresh), vec!["2", "false"]);
    }

    #[test]
    fn rejects_invalid_numeric_bounds_nan_and_empty_target_rel_path() {
        let cases = [
            // int explicit min > max
            "[[fields]]\nkey=\"a\"\nkind=\"int\"\nmin=10\nmax=5\n",
            // int implicit max=100 with min=200
            "[[fields]]\nkey=\"a\"\nkind=\"int\"\nmin=200\n",
            // float explicit min > max
            "[[fields]]\nkey=\"a\"\nkind=\"float\"\nmin=2.0\nmax=1.0\n",
            // float implicit max=1.0 with min=2.0
            "[[fields]]\nkey=\"a\"\nkind=\"float\"\nmin=2.0\n",
            // NaN and Inf literals in TOML
            "[[fields]]\nkey=\"a\"\nkind=\"float\"\nmin=nan\nmax=1.0\n",
            "[[fields]]\nkey=\"a\"\nkind=\"float\"\nmin=0.0\nmax=inf\n",
            "[[fields]]\nkey=\"a\"\nkind=\"float\"\nstep=-inf\n",
            // empty target_rel_path in TOML
            "[schema]\ntarget_rel_path=\"\"\n[[fields]]\nkey=\"a\"\nkind=\"bool\"\n",
        ];
        for c in cases {
            assert!(
                ExternalConfigSchema::parse_str(c, false).is_err(),
                "expected Err for TOML:\n{c}"
            );
        }
        // JSON invalid bounds, f32 overflow, and empty target_rel_path
        let json_cases = [
            r#"{"schema":{"target_rel_path":""},"fields":[{"key":"a","kind":"bool"}]}"#,
            r#"{"fields":[{"key":"a","kind":"int","min":10,"max":5}]}"#,
            r#"{"fields":[{"key":"a","kind":"float","min":2.0}]}"#,
            r#"{"fields":[{"key":"a","kind":"float","max":1e100}]}"#,
        ];
        for c in json_cases {
            assert!(
                ExternalConfigSchema::parse_str(c, true).is_err(),
                "expected Err for JSON:\n{c}"
            );
        }
    }

    #[test]
    fn xml_comments_section_scoping_attr_boundaries_and_escaping() {
        let toml = r#"
[schema]
title = "Scoped XML"
format = "xml_value_attr"
target_rel_path = "cfg.xml"
root_tag = "Config"
section_tag = "graphics"

[[fields]]
key = "shadows"
kind = "bool"
default = false

[[fields]]
key = "quality"
kind = "enum"
default = "med"
choices = ["low", "med", "high"]

[[fields]]
key = "aspect"
kind = "enum"
default = "16:9"
choices = ["16:9", "1\"x&<2'>"]
"#;
        let schema = ExternalConfigSchema::parse_str(toml, false).unwrap();
        let existing = "\
<?xml version=\"1.0\"?>
<Config>
  <!-- <shadows value=\"true\" /> -->
  <?ignore <quality value=\"low\" /> ?>
  <![CDATA[ <shadows value=\"true\" /> ]]>
  <audio>
    <quality value=\"low\" />
    <shadows myvalue=\"true\" value=\"false\" />
  </audio>
  <graphics>
    <shadows myvalue=\"false\" value=\"true\" />
    <quality value=\"high\" />
    <aspect value=\"1&quot;x&amp;&lt;2&apos;&gt;\" />
  </graphics>
</Config>
";
        assert_eq!(
            schema.load_values(existing),
            vec!["true", "high", "1\"x&<2'>"]
        );

        let updated = schema.apply_to_target(
            Some(existing),
            &["false".to_owned(), "med".to_owned(), "1\"x&<2'>".to_owned()],
        );
        // Audio section and comments must remain untouched
        assert!(updated.contains("<!-- <shadows value=\"true\" /> -->"));
        assert!(updated.contains("<audio>\n    <quality value=\"low\" />\n    <shadows myvalue=\"true\" value=\"false\" />\n  </audio>"));
        assert!(updated.contains("<shadows myvalue=\"false\" value=\"false\" />"));
        assert!(updated.contains("<quality value=\"med\" />"));
        assert!(updated.contains("<aspect value=\"1&quot;x&amp;&lt;2&apos;&gt;\" />"));
        assert_eq!(
            schema.load_values(&updated),
            vec!["false", "med", "1\"x&<2'>"]
        );

        // Missing section_tag: must not read from <audio> and must create <graphics> inside <Config> on write
        let no_sec = "<Config>\n  <audio>\n    <quality value=\"low\" />\n  </audio>\n</Config>\n";
        assert_eq!(schema.load_values(no_sec), vec!["false", "med", "16:9"]);
        let created = schema.apply_to_target(
            Some(no_sec),
            &["true".to_owned(), "high".to_owned(), "1\"x&<2'>".to_owned()],
        );
        assert!(created.contains("<audio>\n    <quality value=\"low\" />\n  </audio>"));
        assert!(created.contains("<graphics>"));
        assert_eq!(
            schema.load_values(&created),
            vec!["true", "high", "1\"x&<2'>"]
        );

        // xml_tag escaping roundtrip with section_tag
        let mut tag_schema = schema;
        tag_schema.format = TargetFormat::XmlTag;
        let tag_doc = tag_schema.apply_to_target(
            None,
            &["true".to_owned(), "high".to_owned(), "1\"x&<2'>".to_owned()],
        );
        assert!(tag_doc.contains("<aspect>1&quot;x&amp;&lt;2&apos;&gt;</aspect>"));
        assert_eq!(
            tag_schema.load_values(&tag_doc),
            vec!["true", "high", "1\"x&<2'>"]
        );
    }

    #[test]
    fn ini_section_comments_write_atomic_cleanup_and_title_id_scoping() {
        let toml = r#"
[schema]
format = "ini"
target_rel_path = "cfg/user.ini"
section_tag = "Graphics"

[[fields]]
key = "vsync"
kind = "bool"
default = false

[[fields]]
key = "aniso"
kind = "int"
default = 4
min = 1
max = 16
"#;
        let schema = ExternalConfigSchema::parse_str(toml, false).unwrap();
        let ini = "[Graphics] # trailing comment\nvsync = true\n[Audio] ; another\naniso = 16\n[Graphics] ; second block\naniso = 8\n";
        assert_eq!(schema.load_values(ini), vec!["true", "8"]);
        let updated = schema.apply_to_target(Some(ini), &["false".to_owned(), "4".to_owned()]);
        assert!(updated.contains("[Audio] ; another\naniso = 16"));
        assert!(updated.contains("vsync = false"));
        assert!(updated.contains("aniso = 4"));

        // write_atomic cleanup when rename fails (target path is an existing directory)
        let dir = std::env::temp_dir().join(format!("vkback-atomic-err-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let target_dir = dir.join("storage");
        std::fs::create_dir_all(&target_dir).unwrap();
        assert!(super::super::target::write_atomic(&target_dir, "hello").is_err());
        let entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["storage"]);

        // BOXON_TITLE_ID scoping: must NOT leak across titles when title_id is Some
        let title_b_cfg = dir.join("TITLE_B/storage/cfg/user.ini");
        std::fs::create_dir_all(title_b_cfg.parent().unwrap()).unwrap();
        std::fs::write(&title_b_cfg, "[Graphics]\nvsync = true\n").unwrap();
        assert_eq!(
            resolve_target_in_roots(std::slice::from_ref(&dir), Some("TITLE_A"), Path::new("cfg/user.ini")),
            None
        );
        assert_eq!(
            resolve_target_in_roots(std::slice::from_ref(&dir), Some("TITLE_B"), Path::new("cfg/user.ini")),
            Some(title_b_cfg.clone())
        );
        assert_eq!(
            resolve_target_in_roots(std::slice::from_ref(&dir), None, Path::new("cfg/user.ini")),
            Some(title_b_cfg)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
