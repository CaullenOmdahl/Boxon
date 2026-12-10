//! Target configuration file readers, updaters, and atomic writers (`xml_value_attr`,
//! `xml_tag`, `ini`, `json`) preserving unknown tags, sections, comments, and keys.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use super::schema::{ExternalConfigSchema, FieldKind, TargetFormat, parse_bool_strict};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) fn write_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("tmp");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!(".{name}.tmp.{}.{seq}", std::process::id()));
    if let Err(e) = std::fs::write(&tmp, content) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn unescape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < s.len() {
        if s.as_bytes()[i] == b'&'
            && let Some(semi) = s[i..].find(';')
        {
            let ent = &s[i + 1..i + semi];
            let decoded = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                    u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
                }
                _ if ent.starts_with('#') => ent[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                i += semi + 1;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

struct XmlTag<'a> {
    start: usize,
    end: usize,
    name: &'a str,
    attrs: &'a str,
    is_close: bool,
    self_closing: bool,
}

fn find_tag_gt(xml: &str, from: usize) -> Option<usize> {
    let mut quote: Option<u8> = None;
    for (off, b) in xml[from..].bytes().enumerate() {
        match quote {
            Some(q) if b == q => quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => quote = Some(b),
            None if b == b'>' => return Some(from + off),
            None => {}
        }
    }
    None
}

fn next_xml_tag(xml: &str, mut pos: usize) -> Option<XmlTag<'_>> {
    while pos < xml.len() {
        let rel_lt = xml[pos..].find('<')?;
        let lt = pos + rel_lt;
        let rest = &xml[lt..];
        if let Some(after) = rest.strip_prefix("<!--") {
            let end = after.find("-->")?;
            pos = lt + 4 + end + 3;
            continue;
        }
        if let Some(after) = rest.strip_prefix("<![CDATA[") {
            let end = after.find("]]>")?;
            pos = lt + 9 + end + 3;
            continue;
        }
        if let Some(after) = rest.strip_prefix("<?") {
            let end = after.find("?>")?;
            pos = lt + 2 + end + 2;
            continue;
        }
        if rest.starts_with("<!") {
            let gt = find_tag_gt(xml, lt + 2)?;
            pos = gt + 1;
            continue;
        }
        let gt = find_tag_gt(xml, lt + 1)?;
        let inside = &xml[lt + 1..gt];
        let (is_close, name_start_rel) = if let Some(after) = inside.strip_prefix('/') {
            let trimmed_len = after.len() - after.trim_start().len();
            (true, 1 + trimmed_len)
        } else {
            (false, 0)
        };
        let name_slice = &inside[name_start_rel..];
        let name_len = name_slice
            .find(|c: char| c.is_ascii_whitespace() || c == '/' || c == '>')
            .unwrap_or(name_slice.len());
        if name_len == 0 {
            pos = gt + 1;
            continue;
        }
        let name = &name_slice[..name_len];
        let attrs = &name_slice[name_len..];
        let self_closing = !is_close && attrs.trim_end().ends_with('/');
        return Some(XmlTag {
            start: lt,
            end: gt + 1,
            name,
            attrs,
            is_close,
            self_closing,
        });
    }
    None
}

fn find_attr_span(attrs: &str, target: &str) -> Option<(usize, usize)> {
    let bytes = attrs.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let name_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && !matches!(bytes[i], b'=' | b'/' | b'"' | b'\'') {
            i += 1;
        }
        let name = &attrs[name_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let q = bytes[i];
                i += 1;
                let val_start = i;
                while i < bytes.len() && bytes[i] != q {
                    i += 1;
                }
                if i >= bytes.len() {
                    break;
                }
                let val_end = i;
                i += 1;
                if name == target {
                    return Some((val_start, val_end));
                }
            }
        }
    }
    None
}

fn find_closing_tag(xml: &str, mut pos: usize, tag_name: &str) -> Option<(usize, usize)> {
    let mut depth = 1usize;
    while let Some(tag) = next_xml_tag(xml, pos) {
        pos = tag.end;
        if tag.name == tag_name {
            if tag.is_close {
                depth -= 1;
                if depth == 0 {
                    return Some((tag.start, tag.end));
                }
            } else if !tag.self_closing {
                depth += 1;
            }
        }
    }
    None
}

fn find_closing_tag_in_doc(xml: &str, tag_name: &str) -> Option<usize> {
    let mut pos = 0usize;
    let mut last = None;
    while let Some(tag) = next_xml_tag(xml, pos) {
        pos = tag.end;
        if tag.is_close && tag.name == tag_name {
            last = Some(tag.start);
        }
    }
    last
}

enum SectionSpan {
    Open { inner_start: usize, close_start: usize },
    SelfClosing { tag_start: usize, tag_end: usize },
}

fn find_section_span(xml: &str, section: &str) -> Option<SectionSpan> {
    let mut pos = 0usize;
    while let Some(tag) = next_xml_tag(xml, pos) {
        pos = tag.end;
        if !tag.is_close && tag.name == section {
            if tag.self_closing {
                return Some(SectionSpan::SelfClosing {
                    tag_start: tag.start,
                    tag_end: tag.end,
                });
            }
            let (close_start, _) = find_closing_tag(xml, tag.end, section)?;
            return Some(SectionSpan::Open {
                inner_start: tag.end,
                close_start,
            });
        }
    }
    None
}

pub(crate) fn extract_xml_value(xml: &str, section_tag: Option<&str>, key: &str) -> Option<String> {
    let scope = match section_tag {
        Some(sec) => match find_section_span(xml, sec)? {
            SectionSpan::Open { inner_start, close_start } => &xml[inner_start..close_start],
            SectionSpan::SelfClosing { .. } => return None,
        },
        None => xml,
    };
    let mut pos = 0usize;
    while let Some(tag) = next_xml_tag(scope, pos) {
        pos = tag.end;
        if tag.is_close || tag.name != key {
            continue;
        }
        if let Some((vs, ve)) = find_attr_span(tag.attrs, "value") {
            return Some(unescape_xml(&tag.attrs[vs..ve]));
        }
        if !tag.self_closing
            && let Some((close_start, _)) = find_closing_tag(scope, tag.end, key)
        {
            return Some(unescape_xml(scope[tag.end..close_start].trim()));
        }
    }
    None
}

fn replace_xml_value(doc: &mut String, key: &str, value: &str, prefer_attr: bool) -> bool {
    let esc = escape_xml(value);
    let mut pos = 0usize;
    while let Some(tag) = next_xml_tag(doc, pos) {
        pos = tag.end;
        if tag.is_close || tag.name != key {
            continue;
        }
        let attrs_base = tag.start + 1 + tag.name.len();
        if let Some((vs, ve)) = find_attr_span(tag.attrs, "value")
            && (prefer_attr || tag.self_closing)
        {
            doc.replace_range(attrs_base + vs..attrs_base + ve, &esc);
            return true;
        }
        if !tag.self_closing
            && let Some((close_start, _)) = find_closing_tag(doc, tag.end, key)
        {
            doc.replace_range(tag.end..close_start, &esc);
            return true;
        }
    }
    false
}

fn format_xml_entry(fmt: TargetFormat, key: &str, val: &str, indent: &str) -> String {
    let esc = escape_xml(val);
    match fmt {
        TargetFormat::XmlTag => format!("{indent}<{key}>{esc}</{key}>\n"),
        _ => format!("{indent}<{key} value=\"{esc}\" />\n"),
    }
}

fn insert_before_indent(doc: &mut String, close_start: usize, block: &str) {
    let line_start = doc[..close_start].rfind('\n').map_or(0, |n| n + 1);
    let before_close = &doc[line_start..close_start];
    let pos = if before_close.chars().all(|c| c == ' ' || c == '\t') {
        line_start
    } else {
        close_start
    };
    let mut ins = String::new();
    if pos > 0 && !doc[..pos].ends_with('\n') {
        ins.push('\n');
    }
    ins.push_str(block);
    doc.insert_str(pos, &ins);
}

pub(crate) fn apply_to_xml(
    schema: &ExternalConfigSchema,
    existing: Option<&str>,
    pairs: &[(&str, String)],
) -> String {
    let root = &schema.root_tag;
    let Some(src) = existing.filter(|t| !t.trim().is_empty()) else {
        let mut out = format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<{root}>\n");
        let indent = if let Some(sec) = &schema.section_tag {
            out.push_str(&format!("  <{sec}>\n"));
            "    "
        } else {
            "  "
        };
        for (k, v) in pairs {
            out.push_str(&format_xml_entry(schema.format, k, v, indent));
        }
        if let Some(sec) = &schema.section_tag {
            out.push_str(&format!("  </{sec}>\n"));
        }
        out.push_str(&format!("</{root}>\n"));
        return out;
    };
    let mut doc = src.to_owned();
    let prefer_attr = schema.format == TargetFormat::XmlValueAttr;
    if let Some(sec) = &schema.section_tag {
        match find_section_span(&doc, sec) {
            Some(SectionSpan::Open { inner_start, close_start }) => {
                let mut inner = doc[inner_start..close_start].to_owned();
                let mut missing = Vec::new();
                for (k, v) in pairs {
                    if !replace_xml_value(&mut inner, k, v, prefer_attr) {
                        missing.push((*k, v.as_str()));
                    }
                }
                if !missing.is_empty() {
                    let mut block = String::new();
                    for (k, v) in missing {
                        block.push_str(&format_xml_entry(schema.format, k, v, "    "));
                    }
                    let inner_len = inner.len();
                    insert_before_indent(&mut inner, inner_len, &block);
                }
                doc.replace_range(inner_start..close_start, &inner);
            }
            Some(SectionSpan::SelfClosing { tag_start, tag_end }) => {
                let mut block = String::new();
                for (k, v) in pairs {
                    block.push_str(&format_xml_entry(schema.format, k, v, "    "));
                }
                let expanded = format!("<{sec}>\n{block}  </{sec}>");
                doc.replace_range(tag_start..tag_end, &expanded);
            }
            None => {
                let mut block = String::new();
                for (k, v) in pairs {
                    block.push_str(&format_xml_entry(schema.format, k, v, "    "));
                }
                let wrapped = format!("  <{sec}>\n{block}  </{sec}>\n");
                if let Some(pos) = find_closing_tag_in_doc(&doc, root) {
                    insert_before_indent(&mut doc, pos, &wrapped);
                } else {
                    if !doc.ends_with('\n') {
                        doc.push('\n');
                    }
                    doc.push_str(&wrapped);
                }
            }
        }
        return doc;
    }

    let mut missing = Vec::new();
    for (k, v) in pairs {
        if !replace_xml_value(&mut doc, k, v, prefer_attr) {
            missing.push((*k, v.as_str()));
        }
    }
    if !missing.is_empty() {
        let mut block = String::new();
        for (k, v) in missing {
            block.push_str(&format_xml_entry(schema.format, k, v, "  "));
        }
        if let Some(pos) = find_closing_tag_in_doc(&doc, root) {
            insert_before_indent(&mut doc, pos, &block);
        } else {
            if !doc.ends_with('\n') {
                doc.push('\n');
            }
            doc.push_str(&block);
        }
    }
    doc
}

fn parse_ini_section_header(trimmed: &str) -> Option<&str> {
    let rest = trimmed.strip_prefix('[')?;
    let close = rest.find(']')?;
    let after = rest[close + 1..].trim();
    if after.is_empty() || after.starts_with(['#', ';']) {
        Some(rest[..close].trim())
    } else {
        None
    }
}

pub(crate) fn parse_ini_section(text: &str, target_section: Option<&str>) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cur_section: Option<String> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with(['#', ';']) {
            continue;
        }
        if let Some(sec) = parse_ini_section_header(line) {
            cur_section = Some(sec.to_owned());
            continue;
        }
        if cur_section.as_deref() == target_section
            && let Some((k, v)) = line.split_once('=')
        {
            let val = v.split(['#', ';']).next().unwrap_or("").trim().to_owned();
            out.push((k.trim().to_owned(), val));
        }
    }
    out
}

pub(crate) fn apply_to_ini(
    target_section: Option<&str>,
    existing: Option<&str>,
    pairs: &[(&str, String)],
) -> String {
    let Some(src) = existing.filter(|t| !t.trim().is_empty()) else {
        let mut out = String::new();
        if let Some(sec) = target_section {
            out.push_str(&format!("[{sec}]\n"));
        }
        for (k, v) in pairs {
            out.push_str(&format!("{k} = {v}\n"));
        }
        return out;
    };
    let mut lines: Vec<String> = src.lines().map(str::to_owned).collect();
    let mut written = vec![false; pairs.len()];
    let mut cur_section: Option<String> = None;
    let mut target_end_idx: Option<usize> = None;

    for (idx, line) in lines.iter_mut().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(['#', ';']) {
            continue;
        }
        if let Some(sec) = parse_ini_section_header(trimmed) {
            if cur_section.as_deref() == target_section {
                target_end_idx = Some(idx);
            }
            cur_section = Some(sec.to_owned());
            continue;
        }
        if cur_section.as_deref() == target_section
            && let Some((k, _)) = trimmed.split_once('=')
        {
            let key = k.trim();
            if let Some(pos) = pairs.iter().position(|(pk, _)| *pk == key) {
                *line = format!("{key} = {}", pairs[pos].1);
                written[pos] = true;
            }
            target_end_idx = Some(idx + 1);
        }
    }
    if cur_section.as_deref() == target_section {
        target_end_idx = Some(lines.len());
    }
    let missing: Vec<String> = pairs
        .iter()
        .enumerate()
        .filter(|(i, _)| !written[*i])
        .map(|(_, (k, v))| format!("{k} = {v}"))
        .collect();
    if !missing.is_empty() {
        if let Some(ins) = target_end_idx {
            for (offset, row) in missing.into_iter().enumerate() {
                lines.insert(ins + offset, row);
            }
        } else {
            if let Some(sec) = target_section {
                if !lines.is_empty() && !lines.last().is_some_and(String::is_empty) {
                    lines.push(String::new());
                }
                lines.push(format!("[{sec}]"));
            }
            lines.extend(missing);
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

pub(crate) fn json_value_to_string(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Bool(b) => b.to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => s.clone(),
        _ => String::new(),
    }
}

fn field_json_value(kind: &FieldKind, val: &str) -> serde_json::Value {
    match kind {
        FieldKind::Bool => serde_json::Value::Bool(parse_bool_strict(val).unwrap_or(false)),
        FieldKind::Int { .. } => val
            .trim()
            .parse::<i64>()
            .map(serde_json::Value::from)
            .unwrap_or_else(|_| serde_json::Value::String(val.to_owned())),
        FieldKind::Float { .. } => val
            .trim()
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(serde_json::Value::Number)
            .unwrap_or_else(|| serde_json::Value::String(val.to_owned())),
        FieldKind::Enum { .. } => serde_json::Value::String(val.to_owned()),
    }
}

pub(crate) fn apply_to_json(
    schema: &ExternalConfigSchema,
    existing: Option<&str>,
    pairs: &[(&str, String)],
) -> String {
    let mut root = existing
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
        .filter(|v| v.is_object())
        .unwrap_or_else(|| serde_json::json!({}));
    if let Some(sec) = &schema.section_tag {
        if !root.get(sec).is_some_and(|v| v.is_object()) {
            root[sec] = serde_json::json!({});
        }
        if let Some(obj) = root.get_mut(sec).and_then(|v| v.as_object_mut()) {
            for (i, (k, v)) in pairs.iter().enumerate() {
                obj.insert((*k).to_owned(), field_json_value(&schema.fields[i].kind, v));
            }
        }
    } else if let Some(obj) = root.as_object_mut() {
        for (i, (k, v)) in pairs.iter().enumerate() {
            obj.insert((*k).to_owned(), field_json_value(&schema.fields[i].kind, v));
        }
    }
    let mut out = serde_json::to_string_pretty(&root).unwrap_or_else(|_| "{}".to_owned());
    out.push('\n');
    out
}
