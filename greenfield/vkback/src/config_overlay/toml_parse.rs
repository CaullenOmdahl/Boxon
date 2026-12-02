//! Zero-dependency TOML-subset parser for `.overlay.toml` manifests (`[schema]`,
//! `[[presets]]`, `[[fields]]`) used by the Tier 3 external configuration overlay.

use std::path::PathBuf;

use super::schema::{ExternalConfigSchema, RawField, SchemaField, SchemaPreset, TargetFormat};

enum TomlVal {
    Str(String),
    Bool(bool),
    Num(f64, String),
    Arr(Vec<String>),
    Table(Vec<(String, String)>),
}

pub(crate) fn parse_toml_schema(text: &str) -> Result<ExternalConfigSchema, String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Root,
        Schema,
        Preset,
        PresetValues,
        Field,
    }
    let mut section = Section::Root;
    let mut title = String::from("External Config");
    let mut format = TargetFormat::XmlValueAttr;
    let mut target_rel_path = PathBuf::from("config.xml");
    let mut target_path: Option<PathBuf> = None;
    let mut root_tag = String::from("Settings");
    let mut section_tag: Option<String> = None;
    let mut presets: Vec<SchemaPreset> = Vec::new();
    let mut raw_fields: Vec<RawField> = Vec::new();

    for stmt in split_toml_statements(text)? {
        let s = stmt.trim();
        if s.is_empty() {
            continue;
        }
        if s.starts_with("[[") && s.ends_with("]]") {
            match s[2..s.len() - 2].trim() {
                "presets" => {
                    presets.push(SchemaPreset {
                        name: format!("Preset {}", presets.len() + 1),
                        overrides: Vec::new(),
                    });
                    section = Section::Preset;
                }
                "fields" => {
                    raw_fields.push(RawField::default());
                    section = Section::Field;
                }
                other => return Err(format!("unsupported TOML array table [[{other}]]")),
            }
            continue;
        }
        if s.starts_with('[') && s.ends_with(']') {
            section = match s[1..s.len() - 1].trim() {
                "schema" => Section::Schema,
                "presets.values" if !presets.is_empty() => Section::PresetValues,
                other => return Err(format!("unsupported TOML table [{other}]")),
            };
            continue;
        }
        let Some((k_raw, v_raw)) = split_kv(s) else {
            return Err(format!("invalid TOML statement: {s}"));
        };
        let key = unquote_key(k_raw.trim());
        let val = parse_toml_value(v_raw.trim())?;
        match section {
            Section::Root | Section::Schema => match (key.as_str(), val) {
                ("title", TomlVal::Str(v)) => title = v,
                ("format", TomlVal::Str(v)) => format = TargetFormat::parse(&v)?,
                ("target_rel_path", TomlVal::Str(v)) => {
                    if v.trim().is_empty() {
                        return Err("target_rel_path must not be empty".to_owned());
                    }
                    target_rel_path = PathBuf::from(v);
                }
                ("target_path", TomlVal::Str(v)) if !v.trim().is_empty() => target_path = Some(PathBuf::from(v)),
                ("root_tag", TomlVal::Str(v)) => root_tag = v,
                ("section_tag", TomlVal::Str(v)) if !v.is_empty() => section_tag = Some(v),
                _ => {}
            },
            Section::Preset => {
                let p = presets.last_mut().ok_or("preset entry without [[presets]]")?;
                match (key.as_str(), val) {
                    ("name", TomlVal::Str(v)) => p.name = v,
                    ("values", TomlVal::Table(pairs)) => p.overrides.extend(pairs),
                    (k, other) => {
                        let clean_k = k.strip_prefix("values.").unwrap_or(k).to_owned();
                        if let Some(str_v) = toml_val_as_scalar(&other) {
                            p.overrides.push((clean_k, str_v));
                        }
                    }
                }
            }
            Section::PresetValues => {
                let p = presets.last_mut().ok_or("preset values without [[presets]]")?;
                if let Some(str_v) = toml_val_as_scalar(&val) {
                    p.overrides.push((key, str_v));
                }
            }
            Section::Field => {
                let f = raw_fields.last_mut().ok_or("field entry without [[fields]]")?;
                match (key.as_str(), val) {
                    ("key", TomlVal::Str(v)) => f.key = Some(v),
                    ("label", TomlVal::Str(v)) => f.label = Some(v),
                    ("kind", TomlVal::Str(v)) => f.kind = Some(v),
                    ("default", other) => f.default = toml_val_as_scalar(&other),
                    ("min", TomlVal::Num(n, _)) => f.min = Some(n),
                    ("max", TomlVal::Num(n, _)) => f.max = Some(n),
                    ("step", TomlVal::Num(n, _)) => f.step = Some(n),
                    ("precision", TomlVal::Num(n, _)) if n >= 0.0 => f.precision = Some(n as usize),
                    ("choices", TomlVal::Arr(arr)) => f.choices = arr,
                    ("restart_required", TomlVal::Bool(b)) => f.restart_required = Some(b),
                    _ => {}
                }
            }
        }
    }
    let fields: Vec<SchemaField> = raw_fields.into_iter().map(RawField::build).collect::<Result<_, _>>()?;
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

fn split_toml_statements(text: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut esc = false;
    let mut depth = 0i32;

    for raw_line in text.lines() {
        let mut line_clean = String::new();
        for ch in raw_line.chars() {
            if let Some(q) = quote {
                line_clean.push(ch);
                if esc {
                    esc = false;
                } else if q == '"' && ch == '\\' {
                    esc = true;
                } else if ch == q {
                    quote = None;
                }
                continue;
            }
            if ch == '#' {
                break;
            }
            if ch == '"' || ch == '\'' {
                quote = Some(ch);
            } else if ch == '[' || ch == '{' {
                depth += 1;
            } else if ch == ']' || ch == '}' {
                depth -= 1;
            }
            line_clean.push(ch);
        }
        if quote.is_some() {
            return Err("unterminated string in TOML".to_owned());
        }
        let trimmed = line_clean.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(trimmed);
        if depth <= 0 {
            depth = 0;
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    Ok(out)
}

fn split_kv(s: &str) -> Option<(&str, &str)> {
    let mut quote: Option<char> = None;
    let mut esc = false;
    for (i, ch) in s.char_indices() {
        if let Some(q) = quote {
            if esc {
                esc = false;
            } else if q == '"' && ch == '\\' {
                esc = true;
            } else if ch == q {
                quote = None;
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch == '=' {
            return Some((&s[..i], &s[i + 1..]));
        }
    }
    None
}

fn unquote_key(k: &str) -> String {
    if ((k.starts_with('"') && k.ends_with('"')) || (k.starts_with('\'') && k.ends_with('\''))) && k.len() >= 2 {
        k[1..k.len() - 1].to_owned()
    } else {
        k.to_owned()
    }
}

fn toml_val_as_scalar(v: &TomlVal) -> Option<String> {
    match v {
        TomlVal::Str(s) => Some(s.clone()),
        TomlVal::Bool(b) => Some(b.to_string()),
        TomlVal::Num(_, raw) => Some(raw.clone()),
        _ => None,
    }
}

fn parse_toml_value(raw: &str) -> Result<TomlVal, String> {
    let s = raw.trim();
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        return Ok(TomlVal::Str(unescape_basic_str(&s[1..s.len() - 1])?));
    }
    if s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2 {
        return Ok(TomlVal::Str(s[1..s.len() - 1].to_owned()));
    }
    if s == "true" {
        return Ok(TomlVal::Bool(true));
    }
    if s == "false" {
        return Ok(TomlVal::Bool(false));
    }
    if s.starts_with('[') && s.ends_with(']') {
        let mut items = Vec::new();
        for part in split_top_level(&s[1..s.len() - 1], ',') {
            let p = part.trim();
            if !p.is_empty() {
                let v = parse_toml_value(p)?;
                items.push(toml_val_as_scalar(&v).ok_or("nested array not supported")?);
            }
        }
        return Ok(TomlVal::Arr(items));
    }
    if s.starts_with('{') && s.ends_with('}') {
        let mut pairs = Vec::new();
        for part in split_top_level(&s[1..s.len() - 1], ',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let (k, v) = split_kv(p).ok_or_else(|| format!("invalid inline table entry: {p}"))?;
            let val = parse_toml_value(v.trim())?;
            if let Some(sv) = toml_val_as_scalar(&val) {
                pairs.push((unquote_key(k.trim()), sv));
            }
        }
        return Ok(TomlVal::Table(pairs));
    }
    let clean_num = s.replace('_', "");
    let n = clean_num.parse::<f64>().map_err(|_| format!("invalid TOML value: {s}"))?;
    if !n.is_finite() {
        return Err(format!("non-finite numeric literal in TOML: {s}"));
    }
    Ok(TomlVal::Num(n, clean_num))
}

fn unescape_basic_str(s: &str) -> Result<String, String> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next().ok_or("trailing backslash")? {
            '\\' => out.push('\\'),
            '"' => out.push('"'),
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'r' => out.push('\r'),
            other => return Err(format!("unsupported escape \\{other}")),
        }
    }
    Ok(out)
}

fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut quote: Option<char> = None;
    let mut esc = false;
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        if let Some(q) = quote {
            if esc {
                esc = false;
            } else if q == '"' && ch == '\\' {
                esc = true;
            } else if ch == q {
                quote = None;
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch == '[' || ch == '{' {
            depth += 1;
        } else if ch == ']' || ch == '}' {
            depth -= 1;
        } else if ch == sep && depth == 0 {
            out.push(&s[start..i]);
            start = i + 1;
        }
    }
    out.push(&s[start..]);
    out
}
