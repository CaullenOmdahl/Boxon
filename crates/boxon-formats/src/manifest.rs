//! Pure parser for GDK `MicrosoftGame.config` package manifests.
//!
//! No filesystem I/O: takes manifest XML text and extracts package identity,
//! title/store/MSA/SCID identifiers, shell visuals, executable entrypoints,
//! target device family, virtual memory hints, storage quota, and language tags.

/// Package `<Identity>` attributes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Identity {
    pub name: String,
    pub publisher: String,
    pub version: String,
}

/// An entry under `<ExecutableList><Executable .../>`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecutableEntry {
    pub name: String,
    pub id: String,
    pub target_device_family: String,
}

/// Visual asset metadata from `<ShellVisuals .../>`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShellVisuals {
    pub default_display_name: String,
    pub splash_screen_image: String,
    pub square_480x480_logo: String,
    pub square_150x150_logo: String,
    pub square_44x44_logo: String,
    pub store_logo: String,
}

/// Parsed metadata from a GDK `MicrosoftGame.config` file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GameManifest {
    pub identity: Identity,
    pub title_id: u32,
    pub store_id: String,
    pub msa_app_id: String,
    pub scid: String,
    pub visuals: ShellVisuals,
    pub executables: Vec<ExecutableEntry>,
    pub storage_mb: u64,
    pub languages: Vec<String>,
    pub target_device_family: String,
    pub virtual_memory_mb: Option<u64>,
}

impl GameManifest {
    /// Parses `MicrosoftGame.config` XML text.
    ///
    /// Missing, empty, or truncated/malformed manifests never panic and leave
    /// unparsed fields at their defaults.
    pub fn parse(text: &str) -> Self {
        let mut manifest = Self::default();
        let text = text.trim_start_matches('\u{feff}');
        let mut path: Vec<String> = Vec::new();
        let mut rest = text;

        while let Some(open) = rest.find('<') {
            rest = &rest[open..];
            if rest.starts_with("<!--") {
                let Some(end) = rest.find("-->") else { break };
                rest = &rest[end + 3..];
                continue;
            }
            if rest.starts_with("<![CDATA[") {
                let Some(end) = rest.find("]]>") else { break };
                rest = &rest[end + 3..];
                continue;
            }
            let Some(end) = find_tag_end(rest) else {
                break;
            };
            let raw_tag = rest[1..end].trim();
            rest = &rest[end + 1..];
            if raw_tag.is_empty() || raw_tag.starts_with(['!', '?']) {
                continue;
            }
            if let Some(close_name) = raw_tag.strip_prefix('/') {
                let target = close_name.trim();
                if let Some(at) = path.iter().rposition(|n| n.eq_ignore_ascii_case(target)) {
                    path.truncate(at);
                }
                continue;
            }

            let closed = raw_tag.ends_with('/');
            let tag_body = raw_tag.strip_suffix('/').unwrap_or(raw_tag).trim();
            let (name, attr_str) = split_tag_name_and_attrs(tag_body);
            if name.is_empty() {
                continue;
            }
            path.push(name.to_ascii_lowercase());
            let attrs = parse_attrs(attr_str);

            let body_raw = if closed {
                ""
            } else {
                let next_tag = rest.find('<').unwrap_or(rest.len());
                rest[..next_tag].trim()
            };
            let body = decode_xml_entities(body_raw);

            apply_element(&mut manifest, &path, &attrs, &body);

            if closed {
                path.pop();
            }
        }

        if manifest.target_device_family.is_empty()
            && let Some(first_tdf) = manifest
                .executables
                .iter()
                .find_map(|e| (!e.target_device_family.is_empty()).then_some(&e.target_device_family))
        {
            manifest.target_device_family = first_tdf.clone();
        }

        manifest
    }

    /// Returns the primary executable entry, if any.
    pub fn primary_executable(&self) -> Option<&ExecutableEntry> {
        self.executables.first()
    }

    /// Returns the best available display name (`DefaultDisplayName`, or `Identity.Name`).
    pub fn display_name(&self) -> &str {
        if !self.visuals.default_display_name.is_empty() {
            &self.visuals.default_display_name
        } else {
            &self.identity.name
        }
    }
}

fn apply_element(
    manifest: &mut GameManifest,
    path: &[String],
    attrs: &[(String, String)],
    body: &str,
) {
    let attr = |key: &str| -> Option<String> {
        attrs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.clone())
    };
    match path.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["game", "identity"] => {
            if let Some(v) = attr("Name") {
                manifest.identity.name = v;
            }
            if let Some(v) = attr("Publisher") {
                manifest.identity.publisher = v;
            }
            if let Some(v) = attr("Version") {
                manifest.identity.version = v;
            }
        }
        ["game", "titleid"] => {
            let trimmed = body
                .trim()
                .trim_start_matches("0x")
                .trim_start_matches("0X");
            if let Ok(id) = u32::from_str_radix(trimmed, 16)
                && manifest.title_id == 0
            {
                manifest.title_id = id;
            }
        }
        ["game", "storeid"] => {
            if manifest.store_id.is_empty() && !body.is_empty() {
                manifest.store_id = body.to_owned();
            }
        }
        ["game", "msaappid"] => {
            if manifest.msa_app_id.is_empty() && !body.is_empty() {
                manifest.msa_app_id = body.to_owned();
            }
        }
        ["game", "scid"] => {
            if manifest.scid.is_empty() && !body.is_empty() {
                manifest.scid = body.to_owned();
            }
        }
        ["game", "extendedproperties", "extendedproperty"] => {
            if attr("Name").is_some_and(|n| n.eq_ignore_ascii_case("Scid"))
                && let Some(val) = attr("Value")
                && !val.is_empty()
            {
                manifest.scid = val;
            }
        }
        ["game", "shellvisuals"] => {
            if let Some(v) = attr("DefaultDisplayName") {
                manifest.visuals.default_display_name = v;
            }
            if let Some(v) = attr("SplashScreenImage") {
                manifest.visuals.splash_screen_image = v;
            }
            if let Some(v) = attr("Square480x480Logo") {
                manifest.visuals.square_480x480_logo = v;
            }
            if let Some(v) = attr("Square150x150Logo") {
                manifest.visuals.square_150x150_logo = v;
            }
            if let Some(v) = attr("Square44x44Logo") {
                manifest.visuals.square_44x44_logo = v;
            }
            if let Some(v) = attr("StoreLogo") {
                manifest.visuals.store_logo = v;
            }
        }
        ["game", "executablelist", "executable"] => {
            let entry = ExecutableEntry {
                name: attr("Name").unwrap_or_default(),
                id: attr("Id").unwrap_or_default(),
                target_device_family: attr("TargetDeviceFamily").unwrap_or_default(),
            };
            if !entry.name.is_empty()
                || !entry.id.is_empty()
                || !entry.target_device_family.is_empty()
            {
                manifest.executables.push(entry);
            }
        }
        ["game", "persistentlocalstorage", "sizemb"] => {
            if let Ok(mb) = body.trim().parse::<u64>() {
                manifest.storage_mb = mb;
            }
        }
        ["game", "resources", "resource"] => {
            if let Some(lang) = attr("Language")
                && !lang.is_empty()
                && !manifest.languages.contains(&lang)
            {
                manifest.languages.push(lang);
            }
        }
        ["game", "targetdevicefamily"] => {
            if !body.is_empty() {
                manifest.target_device_family = body.to_owned();
            }
        }
        ["game", "virtualmachine", "virtualmachinememorymb"]
        | ["game", "advancedusermodel", "virtualmemorymb"]
        | ["game", "virtualmemorymb"] => {
            if let Ok(mb) = body.trim().parse::<u64>() {
                manifest.virtual_memory_mb = Some(mb);
            }
        }
        _ => {}
    }
}

/// Finds the closing `>` of a tag starting with `<`, ignoring `>` inside quotes.
fn find_tag_end(s: &str) -> Option<usize> {
    let mut quote: Option<u8> = None;
    for (i, b) in s.bytes().enumerate() {
        if i == 0 {
            continue;
        }
        match (quote, b) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), _) => {}
            (None, b'"' | b'\'') => quote = Some(b),
            (None, b'>') => return Some(i),
            _ => {}
        }
    }
    None
}

fn split_tag_name_and_attrs(tag_body: &str) -> (&str, &str) {
    match tag_body.find(char::is_whitespace) {
        Some(idx) => (&tag_body[..idx], tag_body[idx..].trim_start()),
        None => (tag_body, ""),
    }
}

fn parse_attrs(mut input: &str) -> Vec<(String, String)> {
    let mut attrs = Vec::new();
    while !input.is_empty() {
        input = input.trim_start();
        if input.is_empty() {
            break;
        }
        let Some(eq) = input.find('=') else {
            break;
        };
        let key = input[..eq].trim();
        let after_eq = input[eq + 1..].trim_start();
        let mut chars = after_eq.chars();
        let Some(quote) = chars.next().filter(|&c| c == '"' || c == '\'') else {
            // Unquoted or malformed value: skip token cleanly without panicking.
            let next = after_eq.find(char::is_whitespace).unwrap_or(after_eq.len());
            input = &after_eq[next..];
            continue;
        };
        let quoted_rest = &after_eq[quote.len_utf8()..];
        let Some(end_quote) = quoted_rest.find(quote) else {
            break;
        };
        let val = decode_xml_entities(&quoted_rest[..end_quote]);
        if !key.is_empty() {
            attrs.push((key.to_owned(), val));
        }
        input = &quoted_rest[end_quote + quote.len_utf8()..];
    }
    attrs
}

/// Decodes standard XML predefined entities, keeping `&amp;` last so double-escaped
/// sequences such as `&amp;lt;` decode once to `&lt;`.
pub fn decode_xml_entities(text: &str) -> String {
    if !text.contains('&') {
        return text.to_owned();
    }
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_full_gdk_manifest_with_bom_traps_and_entities() {
        let xml = "\u{feff}<?xml version=\"1.0\" encoding=\"utf-8\"?>\n\
            <Game configVersion=\"1\">\n\
              <!-- <TitleId>00000000</TitleId> -->\n\
              <![CDATA[ <TitleId>BAD00000</TitleId> ]]>\n\
              <Identity Name=\"Boxon.CustomWorkload\" Publisher=\"CN=Boxon &amp; Co\" Version=\"1.2.3.4\"/>\n\
              <TitleId>BEEF4444</TitleId>\n\
              <StoreId>9&amp;C&lt;1</StoreId>\n\
              <MSAAppId>0000000040123456</MSAAppId>\n\
              <ExtendedProperties>\n\
                <ExtendedProperty Name=\"Scid\" Value=\"00000000-0000-0000-0000-0000BEEF4444\"/>\n\
              </ExtendedProperties>\n\
              <ShellVisuals DefaultDisplayName=\"Homebrew &amp; GDK\" SplashScreenImage=\"Assets\\Splash.png\" Square480x480Logo=\"Assets\\Logo480.png\" Square150x150Logo=\"Assets\\Logo.png\" Square44x44Logo=\"Assets\\Small.png\" StoreLogo=\"Assets\\Store.png\"/>\n\
              <ExecutableList>\n\
                <Executable Name=\"app.exe\" Id=\"Game\" TargetDeviceFamily=\"Scarlett\"/>\n\
                <Executable Name=\"tools.exe\" Id=\"Tools\" TargetDeviceFamily=\"XboxOne\"/>\n\
              </ExecutableList>\n\
              <Other><SizeMB>7</SizeMB></Other>\n\
              <PersistentLocalStorage>\n\
                <SizeMB>512</SizeMB> <!-- inline comment -->\n\
              </PersistentLocalStorage>\n\
              <Resources>\n\
                <Resource Language=\"en-us\"/>\n\
                <Resource Language=\"ja-jp\"/>\n\
              </Resources>\n\
            </Game>";
        let m = GameManifest::parse(xml);
        assert_eq!(m.title_id, 0xBEEF_4444);
        assert_eq!(m.store_id, "9&C<1");
        assert_eq!(m.msa_app_id, "0000000040123456");
        assert_eq!(m.scid, "00000000-0000-0000-0000-0000BEEF4444");
        assert_eq!(m.identity.name, "Boxon.CustomWorkload");
        assert_eq!(m.identity.publisher, "CN=Boxon & Co");
        assert_eq!(m.identity.version, "1.2.3.4");
        assert_eq!(m.visuals.default_display_name, "Homebrew & GDK");
        assert_eq!(m.visuals.splash_screen_image, "Assets\\Splash.png");
        assert_eq!(m.visuals.square_480x480_logo, "Assets\\Logo480.png");
        assert_eq!(m.visuals.square_150x150_logo, "Assets\\Logo.png");
        assert_eq!(m.visuals.square_44x44_logo, "Assets\\Small.png");
        assert_eq!(m.visuals.store_logo, "Assets\\Store.png");
        assert_eq!(m.display_name(), "Homebrew & GDK");
        assert_eq!(m.executables.len(), 2);
        assert_eq!(m.primary_executable().unwrap().name, "app.exe");
        assert_eq!(m.target_device_family, "Scarlett");
        assert_eq!(m.storage_mb, 512);
        assert_eq!(m.languages, vec!["en-us", "ja-jp"]);
    }

    #[test]
    fn empty_and_truncated_manifests_never_panic() {
        assert_eq!(GameManifest::parse(""), GameManifest::default());
        for bad in [
            "<Game><TitleId>1234",
            "<Game><TitleId>GGGG</TitleId><!-- unclosed",
            "<Game><![CDATA[ unclosed",
            "<Game><Identity Name=\"unterminated",
            "<Game><ShellVisuals DefaultDisplayName='a>b",
        ] {
            let _ = GameManifest::parse(bad);
        }
        assert_eq!(decode_xml_entities("&amp;lt;"), "&lt;");
    }
}
