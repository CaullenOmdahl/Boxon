//! Universal XGameSave container browser, backup, export, import, and ASAV inspection, plus the
//! #339 "effortless saves" layer: friendly container listings, dated backup snapshots, and
//! import / restore operations that always take a safety snapshot before overwriting anything.
//!
//! # Ownership and data flow
//!
//! * `boxon-hle`'s `xgamesave` module owns the on-disk container format; this module reads it only
//!   through its public API (`inspect_save_dir`, `read_container_blobs`, `import_container_blob`,
//!   `SaveDecoderRegistry`). The single exception is [`restore_backup_safe`], which has to commit a
//!   *multi-blob* container and `import_container_blob` can only write one blob; see its docs.
//! * A **backup snapshot** is a folder `<backups_root>/<unix_ts>-<tag>/` holding `meta.json` and
//!   one `c<N>/` folder per container with that container's committed files. It is built under a
//!   `.partial` name and renamed into place, so a listed snapshot is always complete.
//! * Everything is synchronous file I/O on the caller's thread. Do not run it while the title is
//!   running: the runtime keeps no lock this module can see.
//!
//! INVARIANT (#339): no operation here overwrites a container without first snapshotting it
//! (`restore_backup_safe` -> `pre-restore`, `import_save_safe` -> `pre-import`), and a failed
//! preflight (bad snapshot, bad name) happens before any change. Covered by
//! `restore_takes_a_pre_restore_snapshot_and_can_be_undone` and
//! `safe_import_snapshots_the_container_it_overwrites`.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use boxon_formats::asav;
use boxon_hle::modules::xgamesave::{
    DecodedSaveMetadata, SaveContainerSummary, SaveDecoderRegistry, import_container_blob,
    inspect_save_dir, is_valid_container_name, read_container_blobs,
};
use serde::{Deserialize, Serialize};

/// Lists all committed containers in an XGameSave root directory.
pub fn list_containers(root: &Path) -> Result<Vec<SaveContainerSummary>> {
    inspect_save_dir(root).with_context(|| format!("inspecting save directory {}", root.display()))
}

/// Exports every committed container's blobs into `<out_dir>/<sanitized_container>/<blob>`.
#[cfg(test)]
pub fn backup_save_root(root: &Path, backup_dir: &Path) -> Result<usize> {
    let containers = list_containers(root)?;
    let mut exported = 0usize;
    for c in containers {
        let dest = backup_dir.join(c.name.replace('/', "_"));
        std::fs::create_dir_all(&dest)?;
        for (bname, data) in read_container_blobs(root, &c.name)? {
            std::fs::write(dest.join(bname), &data)?;
            exported += 1;
        }
    }
    Ok(exported)
}

/// Exports a single named container's blobs into `out_dir`, returning written file paths.
pub fn export_container(root: &Path, container: &str, out_dir: &Path) -> Result<Vec<PathBuf>> {
    if !is_valid_container_name(container) {
        bail!("invalid XGameSave container name: {container:?}");
    }
    std::fs::create_dir_all(out_dir)?;
    let blobs = read_container_blobs(root, container)
        .with_context(|| format!("reading container {container:?} from {}", root.display()))?;
    let mut paths = Vec::with_capacity(blobs.len());
    for (bname, data) in blobs {
        // INVARIANT (#538): Reject manifest blob names containing path separators, `..`, or
        // drive/root prefixes so corrupt/crafted containers cannot write outside `out_dir`.
        if !is_plain_name(&bname) {
            bail!("unsafe blob name {bname:?} in container {container:?}");
        }
        let out_file = out_dir.join(bname);
        std::fs::write(&out_file, &data)?;
        paths.push(out_file);
    }
    Ok(paths)
}

/// Imports a save file into `container`/`blob_name` under `root`, optionally re-signing `ASAV\x02`.
#[cfg(test)]
pub fn import_container(
    root: &Path,
    container: &str,
    blob_name: &str,
    src_file: &Path,
    target_xuid: Option<u64>,
) -> Result<u64> {
    if !is_valid_container_name(container) {
        bail!("invalid XGameSave container name: {container:?}");
    }
    let bytes = prepare_import_bytes(src_file, target_xuid)?;
    import_container_blob(root, container, container, blob_name, &bytes)
        .with_context(|| format!("importing into container {container:?}"))
}

/// Reads `src_file`; a verified `ASAV\x02` blob is re-signed for `target_xuid` when one is given,
/// and one that fails verification is refused.
fn prepare_import_bytes(src_file: &Path, target_xuid: Option<u64>) -> Result<Vec<u8>> {
    let mut bytes =
        std::fs::read(src_file).with_context(|| format!("reading {}", src_file.display()))?;
    if bytes.starts_with(asav::MAGIC) {
        let parsed = asav::parse_and_verify(&bytes)
            .map_err(|e| anyhow::anyhow!("ASAV verification failed: {e}"))?;
        if let Some(xuid) = target_xuid {
            bytes = asav::build(&parsed.payload, xuid, &parsed.title);
        }
    }
    Ok(bytes)
}

/// Decodes metadata for a save blob using `SaveDecoderRegistry` (built-in ASAV + generic fallback).
pub fn inspect_blob_metadata(
    title_id: Option<u32>,
    data: &[u8],
) -> Result<DecodedSaveMetadata, String> {
    SaveDecoderRegistry::with_defaults().decode(title_id, data)
}

/// One save slot as the launcher shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnrichedSaveContainer {
    /// Exact `XGameSave` container name (the key for export / import).
    pub container_name: String,
    /// What to show: the title's own display name, else the save's embedded title, else the name.
    pub display_name: String,
    /// Committed version number (counts up with every write).
    pub version: u64,
    /// Number of files (blobs) in the slot.
    pub file_count: usize,
    /// Total size of those files in bytes.
    pub total_bytes: u64,
    /// When the slot was last written (seconds since the Unix epoch), if the filesystem says.
    pub modified_unix_secs: Option<u64>,
    /// `modified_unix_secs` in words ("just now", "5 min ago", "3 days ago", "unknown").
    pub age_label: String,
    /// Format of the slot's first file: `asav2`, `generic`, `corrupt` (fails verification) or
    /// `unknown` (unreadable).
    pub format_tag: String,
}

/// A dated backup folder under the backups root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackupSnapshot {
    /// The snapshot folder (pass it back to [`restore_backup_safe`]).
    pub path: PathBuf,
    /// Creation time, seconds since the Unix epoch.
    pub created_unix_secs: u64,
    /// The tag it was taken with (`manual`, `pre-restore`, `pre-import`, ...).
    pub label: String,
    /// Number of save slots (containers) inside.
    pub slot_count: usize,
    /// Total number of files inside.
    pub file_count: usize,
}

/// What importing a save file would do, produced by [`inspect_incoming_save`] before anything is
/// written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncomingSavePlan {
    /// The file being imported.
    pub source_path: PathBuf,
    /// Container it would be written to (derived from the save's title or the file name).
    pub target_container: String,
    /// File name inside that container.
    pub target_blob: String,
    /// Name to show for the slot.
    pub display_name: String,
    /// Detected format (`asav2` or `generic`).
    pub format: String,
    /// Payload size in bytes (decompressed, for `asav2`).
    pub payload_len: usize,
    /// Whether a container of that name already exists (it will be replaced, after a backup).
    pub will_overwrite: bool,
}

/// Largest save file the importer accepts: the runtime's own per-update limit (16 MiB).
const MAX_IMPORT_BYTES: u64 = 16 << 20;

/// Name of the snapshot index file.
const SNAPSHOT_META: &str = "meta.json";

/// `meta.json` of a backup snapshot.
#[derive(Debug, Serialize, Deserialize)]
struct SnapshotMeta {
    format: u32,
    created_unix_secs: u64,
    label: String,
    containers: Vec<SnapshotContainer>,
}

/// One container inside a snapshot: its files are in the snapshot's `c<index>/` folder.
#[derive(Debug, Serialize, Deserialize)]
struct SnapshotContainer {
    name: String,
    display: String,
    /// The container's folder name under the save root (a plain file name).
    folder: String,
    files: usize,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// `modified` in words, relative to `now` (both Unix seconds).
pub fn age_label(modified: Option<u64>, now: u64) -> String {
    let Some(modified) = modified else {
        return "unknown".to_owned();
    };
    let plural = |n: u64, unit: &str| format!("{n} {unit}{} ago", if n == 1 { "" } else { "s" });
    let secs = now.saturating_sub(modified);
    match secs {
        0..60 => "just now".to_owned(),
        60..3600 => format!("{} min ago", secs / 60),
        3600..86_400 => format!("{} h ago", secs / 3600),
        86_400..604_800 => plural(secs / 86_400, "day"),
        604_800..5_184_000 => plural(secs / 604_800, "week"),
        _ => plural(secs / 2_592_000, "month"),
    }
}

/// Lists the slots under `root` with sizes, age and format, ready to show. `title_id` selects
/// title-specific save decoders for the format tag. An absent folder is an empty list.
pub fn list_containers_enriched(
    root: &Path,
    title_id: Option<u32>,
) -> Result<Vec<EnrichedSaveContainer>> {
    let now = now_secs();
    let registry = SaveDecoderRegistry::with_defaults();
    let mut out = Vec::new();
    for c in list_containers(root)? {
        let modified = std::fs::metadata(&c.dir)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs());
        let first = read_container_blobs(root, &c.name)
            .ok()
            .and_then(|blobs| blobs.into_iter().next());
        let (format_tag, title) = match first {
            Some((_, data)) => match registry.decode(title_id, &data) {
                Ok(meta) => (meta.format, meta.title),
                Err(_) => ("corrupt".to_owned(), None),
            },
            None => ("unknown".to_owned(), None),
        };
        let display_name = [
            Some(c.display.trim().to_owned()),
            title.map(|t| t.trim().to_owned()),
        ]
        .into_iter()
        .flatten()
        .find(|d| !d.is_empty() && *d != c.name)
        .unwrap_or_else(|| c.name.clone());
        out.push(EnrichedSaveContainer {
            display_name,
            version: c.version,
            file_count: c.blobs.len(),
            total_bytes: c.blobs.iter().map(|(_, len)| len).sum(),
            modified_unix_secs: modified,
            age_label: age_label(modified, now),
            format_tag,
            container_name: c.name,
        });
    }
    Ok(out)
}

/// Keeps ASCII letters and digits, turns every other run into one `_`, trims `_`, and cuts to
/// `max` characters: a name that always satisfies the container grammar. `fallback` when empty.
fn sanitize_name(raw: &str, max: usize, fallback: &str) -> String {
    let mut out = String::new();
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else if !out.is_empty() && !out.ends_with('_') {
            out.push('_');
        }
    }
    let cut: String = out.trim_end_matches('_').chars().take(max).collect();
    let cut = cut.trim_end_matches('_');
    if cut.is_empty() {
        fallback.to_owned()
    } else {
        cut.to_owned()
    }
}

/// Copies the regular files of `src` (recursing into folders, skipping symlinks) into `dst`.
fn copy_tree(src: &Path, dst: &Path) -> Result<usize> {
    std::fs::create_dir_all(dst)?;
    let mut files = 0;
    for entry in std::fs::read_dir(src).with_context(|| format!("reading {}", src.display()))? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let to = dst.join(entry.file_name());
        if kind.is_dir() {
            files += copy_tree(&entry.path(), &to)?;
        } else if kind.is_file() {
            std::fs::copy(entry.path(), &to)
                .with_context(|| format!("copying {}", entry.path().display()))?;
            files += 1;
        }
    }
    Ok(files)
}

/// Whether `name` is one plain path component (no separators, no `..`).
fn is_plain_name(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    matches!(
        (parts.next(), parts.next()),
        (Some(std::path::Component::Normal(_)), None)
    )
}

/// Snapshots `containers` (current versions) into a new `<unix_ts>-<tag>` folder under
/// `backups_root`. Built as `<name>.partial` and renamed, so it is complete or absent.
fn snapshot_containers(
    backups_root: &Path,
    tag: &str,
    containers: &[SaveContainerSummary],
) -> Result<BackupSnapshot> {
    if containers.is_empty() {
        bail!("there are no saves to back up yet");
    }
    let created = now_secs();
    let label = tag.trim().to_owned();
    let tag_part: String = label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(40)
        .collect();
    let tag_part = if tag_part.is_empty() {
        "backup".to_owned()
    } else {
        tag_part
    };
    std::fs::create_dir_all(backups_root)
        .with_context(|| format!("creating {}", backups_root.display()))?;
    let mut name = format!("{created}-{tag_part}");
    let mut n = 1;
    while backups_root.join(&name).exists() || backups_root.join(format!("{name}.partial")).exists()
    {
        n += 1;
        name = format!("{created}-{tag_part}-{n}");
    }
    let partial = backups_root.join(format!("{name}.partial"));
    let build = || -> Result<SnapshotMeta> {
        let mut meta = SnapshotMeta {
            format: 1,
            created_unix_secs: created,
            label: label.clone(),
            containers: Vec::with_capacity(containers.len()),
        };
        for (i, c) in containers.iter().enumerate() {
            let folder = c
                .dir
                .file_name()
                .and_then(|f| f.to_str())
                .filter(|f| is_plain_name(f))
                .with_context(|| format!("unexpected save folder {}", c.dir.display()))?;
            copy_tree(
                &c.dir.join(format!("v{}", c.version)),
                &partial.join(format!("c{i}")),
            )?;
            let files = c.blobs.len();
            meta.containers.push(SnapshotContainer {
                name: c.name.clone(),
                display: c.display.clone(),
                folder: folder.to_owned(),
                files,
            });
        }
        std::fs::write(
            partial.join(SNAPSHOT_META),
            serde_json::to_vec_pretty(&meta)?,
        )?;
        Ok(meta)
    };
    let meta = match build() {
        Ok(meta) => meta,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&partial);
            return Err(e).context("backing up saves");
        }
    };
    let path = backups_root.join(&name);
    std::fs::rename(&partial, &path).with_context(|| format!("finishing {}", path.display()))?;
    Ok(BackupSnapshot {
        path,
        created_unix_secs: created,
        label,
        slot_count: meta.containers.len(),
        file_count: meta.containers.iter().map(|c| c.files).sum(),
    })
}

/// Backs up every slot under `root` into a new dated snapshot `<backups_root>/<unix_ts>-<tag>`
/// (a numeric suffix keeps two backups in the same second apart). Fails if there is nothing to
/// back up, leaving no folder behind.
pub fn backup_all_dated(root: &Path, backups_root: &Path, tag: &str) -> Result<BackupSnapshot> {
    let containers = list_containers(root)?;
    snapshot_containers(backups_root, tag, &containers)
}

/// Backs up a single named save container under `root` into a new dated snapshot
/// `<backups_root>/<unix_ts>-<tag>` (#401). Fails if the container name is invalid or missing.
pub fn backup_container_dated(
    root: &Path,
    container_name: &str,
    backups_root: &Path,
    tag: &str,
) -> Result<BackupSnapshot> {
    if !is_valid_container_name(container_name) {
        bail!("invalid XGameSave container name: {container_name:?}");
    }
    let matched = list_containers(root)?
        .into_iter()
        .find(|c| c.name == container_name)
        .ok_or_else(|| anyhow::anyhow!("save slot {container_name:?} not found"))?;
    snapshot_containers(backups_root, tag, &[matched])
}

/// Normalizes a title or container label into lowercase ASCII alphanumeric words separated by
/// single spaces so `"Alpha Rally"`, `"alpha_rally_slot1"`, and `"Alpha-Rally: Auto"` match.
fn normalize_title_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim_end().to_owned()
}

fn label_matches_title(display: &str, name: &str, title_key: &str) -> bool {
    if title_key.is_empty() {
        return false;
    }
    normalize_title_key(display).contains(title_key)
        || normalize_title_key(name).contains(title_key)
}

/// Filters enriched save containers to those belonging to `title_name` (#401).
///
/// INVARIANT (#401): When containers carry title metadata or naming, only the running title's
/// saves are returned; containers belonging to another known title in `other_titles` are always
/// excluded. Generic untagged containers in a single-title save root are retained as fallback.
pub fn filter_containers_for_title(
    containers: Vec<EnrichedSaveContainer>,
    title_name: &str,
    other_titles: &[String],
) -> Vec<EnrichedSaveContainer> {
    let running_key = normalize_title_key(title_name);
    if running_key.is_empty() {
        return containers;
    }
    let other_keys: Vec<String> = other_titles
        .iter()
        .map(|t| normalize_title_key(t))
        .filter(|k| !k.is_empty() && k != &running_key)
        .collect();
    let any_matches_running = containers
        .iter()
        .any(|c| label_matches_title(&c.display_name, &c.container_name, &running_key));
    containers
        .into_iter()
        .filter(|c| {
            if label_matches_title(&c.display_name, &c.container_name, &running_key) {
                return true;
            }
            if other_keys
                .iter()
                .any(|ok| label_matches_title(&c.display_name, &c.container_name, ok))
            {
                return false;
            }
            !any_matches_running
        })
        .collect()
}

/// Returns `true` when a dated backup snapshot belongs to `title_name` (or is untagged and does
/// not belong exclusively to another known title) (#401).
pub fn backup_matches_title(backup_dir: &Path, title_name: &str, other_titles: &[String]) -> bool {
    let running_key = normalize_title_key(title_name);
    if running_key.is_empty() {
        return true;
    }
    let Ok(meta) = read_snapshot_meta(backup_dir) else {
        return false;
    };
    if meta.containers.is_empty() {
        return false;
    }
    if meta
        .containers
        .iter()
        .any(|c| label_matches_title(&c.display, &c.name, &running_key))
    {
        return true;
    }
    let other_keys: Vec<String> = other_titles
        .iter()
        .map(|t| normalize_title_key(t))
        .filter(|k| !k.is_empty() && k != &running_key)
        .collect();
    let all_other = meta.containers.iter().all(|c| {
        other_keys
            .iter()
            .any(|ok| label_matches_title(&c.display, &c.name, ok))
    });
    !all_other
}

fn read_snapshot_meta(dir: &Path) -> Result<SnapshotMeta> {
    let bytes = std::fs::read(dir.join(SNAPSHOT_META))
        .with_context(|| format!("{} is not a Boxon save backup", dir.display()))?;
    let meta: SnapshotMeta = serde_json::from_slice(&bytes)
        .with_context(|| format!("{} has a damaged backup index", dir.display()))?;
    if meta.format != 1 {
        bail!("{} was made by a newer Boxon", dir.display());
    }
    Ok(meta)
}

fn snapshot_summary(path: PathBuf, meta: &SnapshotMeta) -> BackupSnapshot {
    BackupSnapshot {
        path,
        created_unix_secs: meta.created_unix_secs,
        label: meta.label.clone(),
        slot_count: meta.containers.len(),
        file_count: meta.containers.iter().map(|c| c.files).sum(),
    }
}

/// The backups under `backups_root`, newest first. A missing folder is an empty list; folders that
/// are not complete Boxon backups (unfinished `.partial`, foreign) are skipped.
pub fn list_backups(backups_root: &Path) -> Result<Vec<BackupSnapshot>> {
    let entries = match std::fs::read_dir(backups_root) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("listing {}", backups_root.display())),
    };
    let mut out: Vec<BackupSnapshot> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && !p.to_string_lossy().ends_with(".partial"))
        .filter_map(|p| read_snapshot_meta(&p).ok().map(|m| snapshot_summary(p, &m)))
        .collect();
    out.sort_by(|a, b| {
        b.created_unix_secs
            .cmp(&a.created_unix_secs)
            .then_with(|| b.path.cmp(&a.path))
    });
    Ok(out)
}

/// Puts the container `c<index>` of a snapshot back under `root/<folder>` as a new committed
/// version (one above the highest present), so it wins over whatever is there.
///
/// INVARIANT (#339): mirrors `boxon-hle` `xgamesave`'s commit protocol: files staged in
/// `v<N>.new`, published by one `rename` to `v<N>`, the highest `v<N>` is current and older ones
/// are pruned by the runtime on its next read. Change both together.
fn restore_container(root: &Path, snapshot_dir: &Path, index: usize, folder: &str) -> Result<()> {
    let dest = root.join(folder);
    std::fs::create_dir_all(&dest)?;
    let newest = std::fs::read_dir(&dest)?
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.strip_prefix('v')?.parse::<u64>().ok()
        })
        .max()
        .unwrap_or(0);
    let next = newest + 1;
    let staged = dest.join(format!("v{next}.new"));
    if staged.exists() {
        std::fs::remove_dir_all(&staged)?;
    }
    copy_tree(&snapshot_dir.join(format!("c{index}")), &staged)?;
    std::fs::rename(&staged, dest.join(format!("v{next}")))
        .with_context(|| format!("committing restored save {folder}"))
}

/// Restores every slot in the backup `snapshot_dir` into `root`, replacing the slots of the same
/// name. If `root` holds any saves they are first snapshotted into `backups_root` as
/// `pre-restore` (returned), so a restore can itself be undone by restoring that snapshot.
/// Returns how many slots were restored.
///
/// The snapshot is validated completely (index readable, every folder present, names plain)
/// before anything is touched. Slots in `root` that the backup does not contain are left alone.
pub fn restore_backup_safe(
    root: &Path,
    snapshot_dir: &Path,
    backups_root: &Path,
) -> Result<(usize, Option<BackupSnapshot>)> {
    let meta = read_snapshot_meta(snapshot_dir)?;
    for (i, c) in meta.containers.iter().enumerate() {
        if !is_plain_name(&c.folder) {
            bail!(
                "the backup {} names an unsafe folder",
                snapshot_dir.display()
            );
        }
        if !snapshot_dir.join(format!("c{i}")).is_dir() {
            bail!(
                "the backup {} is incomplete (slot {:?} is missing)",
                snapshot_dir.display(),
                c.name
            );
        }
    }
    let current = list_containers(root)?;
    let safety = if current.is_empty() {
        None
    } else {
        Some(snapshot_containers(backups_root, "pre-restore", &current)?)
    };
    for (i, c) in meta.containers.iter().enumerate() {
        restore_container(root, snapshot_dir, i, &c.folder)
            .with_context(|| format!("restoring slot {:?}", c.name))?;
    }
    Ok((meta.containers.len(), safety))
}

/// Reads a save file and says where it would land, without writing anything.
///
/// The container is named after the save's embedded title (`ASAV\x02`) or, for any other file,
/// its name, cut down to letters, digits and `_`. Files that start like an `ASAV\x02` save but fail
/// verification, and files over 16 MiB, are refused.
pub fn inspect_incoming_save(root: &Path, src_file: &Path) -> Result<IncomingSavePlan> {
    let len = std::fs::metadata(src_file)
        .with_context(|| format!("couldn't open {}", src_file.display()))?
        .len();
    if len > MAX_IMPORT_BYTES {
        bail!("this file is too large to be a save (limit 16 MiB)");
    }
    let bytes =
        std::fs::read(src_file).with_context(|| format!("reading {}", src_file.display()))?;
    let meta = inspect_blob_metadata(None, &bytes)
        .map_err(|e| anyhow::anyhow!("this isn't a valid save file: {e}"))?;
    let stem = src_file
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let title = meta
        .title
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty());
    let display_name = title.map_or_else(|| stem.trim().to_owned(), str::to_owned);
    let mut container = sanitize_name(&display_name, 64, "imported_save");
    if !is_valid_container_name(&container) {
        container = "imported_save".to_owned();
    }
    let target_blob = if meta.format == "asav2" {
        "save.asav".to_owned()
    } else {
        let ext: String = src_file
            .extension()
            .map(|e| {
                e.to_string_lossy()
                    .chars()
                    .filter(char::is_ascii_alphanumeric)
                    .take(8)
                    .collect()
            })
            .unwrap_or_default();
        let base = sanitize_name(&stem, 64, "save");
        if ext.is_empty() {
            base
        } else {
            format!("{base}.{}", ext.to_ascii_lowercase())
        }
    };
    let will_overwrite = list_containers(root)?.iter().any(|c| c.name == container);
    Ok(IncomingSavePlan {
        source_path: src_file.to_path_buf(),
        target_container: container,
        target_blob,
        display_name: if display_name.is_empty() {
            "Imported save".to_owned()
        } else {
            display_name
        },
        format: meta.format,
        payload_len: meta.payload_len,
        will_overwrite,
    })
}

/// Imports the file a plan describes. If the target container exists *now* (the plan's
/// `will_overwrite` may be stale) it is snapshotted first as `pre-import` into `backups_root`.
/// A verified `ASAV\x02` save is re-signed for `target_xuid` when given. Returns the container's new
/// version and the safety snapshot, if one was needed.
///
/// Note: the runtime commits one file per write, so importing replaces *all* files of an existing
/// container; the snapshot is what makes that reversible ([`restore_backup_safe`]).
pub fn import_save_safe(
    root: &Path,
    plan: &IncomingSavePlan,
    backups_root: &Path,
    target_xuid: Option<u64>,
) -> Result<(u64, Option<BackupSnapshot>)> {
    if !is_valid_container_name(&plan.target_container) {
        bail!(
            "invalid XGameSave container name: {:?}",
            plan.target_container
        );
    }
    let bytes = prepare_import_bytes(&plan.source_path, target_xuid)?;
    let existing: Vec<SaveContainerSummary> = list_containers(root)?
        .into_iter()
        .filter(|c| c.name == plan.target_container)
        .collect();
    let safety = if existing.is_empty() {
        None
    } else {
        Some(snapshot_containers(backups_root, "pre-import", &existing)?)
    };
    let display = if plan.display_name.trim().is_empty() {
        plan.target_container.as_str()
    } else {
        plan.display_name.as_str()
    };
    let version = import_container_blob(
        root,
        &plan.target_container,
        display,
        &plan.target_blob,
        &bytes,
    )
    .with_context(|| format!("importing into container {:?}", plan.target_container))?;
    Ok((version, safety))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_universal_xgamesave_backup_export_import_and_asav_decode() {
        let dir = tempfile::tempdir().unwrap();
        let save_root = dir.path().join("saves");
        let backup_dir = dir.path().join("backup");
        let export_dir = dir.path().join("export");
        let import_src = dir.path().join("incoming.asav");

        assert!(import_container(&save_root, "../escape", "blob", &import_src, None).is_err());

        let blob = asav::build(b"checkpoint-payload", 0x0009_0000_0000_0001, "Slot 1");
        std::fs::write(&import_src, &blob).unwrap();

        let ver = import_container(
            &save_root,
            "slot_01",
            "save.asav",
            &import_src,
            Some(0x0009_0000_0000_0002),
        )
        .unwrap();
        assert_eq!(ver, 1);

        let list = list_containers(&save_root).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "slot_01");

        let count = backup_save_root(&save_root, &backup_dir).unwrap();
        assert_eq!(count, 1);
        assert!(backup_dir.join("slot_01").join("save.asav").is_file());

        let exported = export_container(&save_root, "slot_01", &export_dir).unwrap();
        assert_eq!(exported.len(), 1);
        let raw = std::fs::read(&exported[0]).unwrap();
        let meta = inspect_blob_metadata(None, &raw).unwrap();
        assert_eq!(meta.format, "asav2");
        assert_eq!(meta.xuid, Some(0x0009_0000_0000_0002));
        assert_eq!(meta.payload_len, b"checkpoint-payload".len());
    }

    fn seed(root: &Path, container: &str, blob: &str, data: &[u8]) -> u64 {
        import_container_blob(root, container, container, blob, data).unwrap()
    }

    fn blobs(root: &Path, container: &str) -> Vec<(String, Vec<u8>)> {
        read_container_blobs(root, container).unwrap()
    }

    #[test]
    fn age_labels_read_naturally() {
        let now = 10_000_000;
        for (ago, want) in [
            (0, "just now"),
            (59, "just now"),
            (60, "1 min ago"),
            (3599, "59 min ago"),
            (3600, "1 h ago"),
            (86_399, "23 h ago"),
            (86_400, "1 day ago"),
            (3 * 86_400, "3 days ago"),
            (7 * 86_400, "1 week ago"),
            (21 * 86_400, "3 weeks ago"),
            (90 * 86_400, "3 months ago"),
        ] {
            assert_eq!(age_label(Some(now - ago), now), want, "{ago}s");
        }
        assert_eq!(
            age_label(Some(now + 500), now),
            "just now",
            "clock skew never goes negative"
        );
        assert_eq!(age_label(None, now), "unknown");
    }

    #[test]
    fn enriched_listing_shows_size_age_and_format() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("saves");
        assert!(
            list_containers_enriched(&root, None).unwrap().is_empty(),
            "no folder yet"
        );

        let asav_blob = asav::build(b"checkpoint-payload", 0x0009_0000_0000_0001, "Slot 1");
        seed(&root, "slot_01", "save.asav", &asav_blob);
        seed(&root, "slot_01", "save.asav", &asav_blob); // second write: version 2
        seed(&root, "profile", "profile.dat", b"opaque bytes");

        let list = list_containers_enriched(&root, Some(0x1234)).unwrap();
        assert_eq!(list.len(), 2);
        let slot = list.iter().find(|c| c.container_name == "slot_01").unwrap();
        assert_eq!(slot.version, 2);
        assert_eq!(
            (slot.file_count, slot.total_bytes),
            (1, asav_blob.len() as u64)
        );
        assert_eq!(slot.format_tag, "asav2");
        assert_eq!(
            slot.display_name, "Slot 1",
            "the save's own title beats the container name"
        );
        assert_eq!(slot.age_label, "just now");
        assert!(slot.modified_unix_secs.is_some_and(|t| t > 1_600_000_000));
        let profile = list.iter().find(|c| c.container_name == "profile").unwrap();
        assert_eq!(profile.format_tag, "generic");
        assert_eq!(profile.display_name, "profile");
        assert_eq!(profile.total_bytes, b"opaque bytes".len() as u64);

        // A slot whose ASAV file fails verification is called out, not hidden.
        let mut bad = asav_blob.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0xff;
        seed(&root, "damaged", "save.asav", &bad);
        let damaged = list_containers_enriched(&root, None).unwrap();
        assert_eq!(
            damaged
                .iter()
                .find(|c| c.container_name == "damaged")
                .unwrap()
                .format_tag,
            "corrupt"
        );
    }

    #[test]
    fn dated_backups_are_complete_listed_newest_first_and_never_collide() {
        let dir = tempfile::tempdir().unwrap();
        let (root, backups) = (dir.path().join("saves"), dir.path().join("backups"));
        assert!(
            list_backups(&backups).unwrap().is_empty(),
            "no backups folder yet"
        );
        assert!(
            backup_all_dated(&root, &backups, "manual").is_err(),
            "nothing to back up"
        );
        assert!(!backups.exists() || list_backups(&backups).unwrap().is_empty());

        seed(&root, "slot_01", "save.dat", b"one");
        seed(&root, "slot_02", "save.dat", b"two");
        let a = backup_all_dated(&root, &backups, "manual").unwrap();
        let b = backup_all_dated(&root, &backups, "manual").unwrap();
        let c = backup_all_dated(&root, &backups, "weird tag/../x").unwrap();
        assert_ne!(
            a.path, b.path,
            "two backups in one second get separate folders"
        );
        assert_eq!(
            (a.slot_count, a.file_count, a.label.as_str()),
            (2, 2, "manual")
        );
        assert!(a.path.starts_with(&backups) && a.path.is_dir());
        assert!(
            a.path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(&format!("{}-manual", a.created_unix_secs))
        );
        assert_eq!(
            c.path.parent(),
            Some(backups.as_path()),
            "a tag can't escape the backups folder"
        );

        // Stray and unfinished folders are not backups.
        std::fs::create_dir_all(backups.join("123-unfinished.partial/c0")).unwrap();
        std::fs::create_dir_all(backups.join("notes")).unwrap();
        std::fs::write(backups.join("readme.txt"), "x").unwrap();
        let listed = list_backups(&backups).unwrap();
        assert_eq!(listed.len(), 3);
        assert!(
            listed.windows(2).all(|w| {
                (w[0].created_unix_secs, &w[0].path) >= (w[1].created_unix_secs, &w[1].path)
            }),
            "newest first"
        );
        assert!(
            listed.iter().any(|s| s == &a)
                && listed.iter().any(|s| s == &b)
                && listed.iter().any(|s| s == &c)
        );
        assert_eq!(
            listed.iter().find(|s| s.path == c.path).unwrap().label,
            "weird tag/../x"
        );
    }

    #[test]
    fn restore_takes_a_pre_restore_snapshot_and_can_be_undone() {
        let dir = tempfile::tempdir().unwrap();
        let (root, backups) = (dir.path().join("saves"), dir.path().join("backups"));
        seed(&root, "slot_01", "save.dat", b"original");
        let good = backup_all_dated(&root, &backups, "manual").unwrap();

        // The player carries on: slot 1 changes, slot 2 appears.
        seed(&root, "slot_01", "save.dat", b"newer progress");
        seed(&root, "slot_02", "save.dat", b"second");

        let (restored, safety) = restore_backup_safe(&root, &good.path, &backups).unwrap();
        assert_eq!(restored, 1);
        assert_eq!(
            blobs(&root, "slot_01"),
            [("save.dat".to_owned(), b"original".to_vec())]
        );
        assert_eq!(
            blobs(&root, "slot_02")[0].1,
            b"second",
            "slots the backup lacks are left alone"
        );
        let safety = safety.expect("current saves exist, so they are snapshotted first");
        assert_eq!(
            (safety.label.as_str(), safety.slot_count),
            ("pre-restore", 2)
        );
        assert!(safety.path.starts_with(&backups));
        let listed = list_containers(&root).unwrap();
        assert_eq!(
            listed.iter().find(|c| c.name == "slot_01").unwrap().version,
            3,
            "restored as a new version"
        );

        // Undo: restoring the safety snapshot brings back the newer progress.
        let (_, again) = restore_backup_safe(&root, &safety.path, &backups).unwrap();
        assert_eq!(blobs(&root, "slot_01")[0].1, b"newer progress");
        assert_eq!(again.unwrap().label, "pre-restore");

        // Restoring into an empty save folder needs no safety snapshot.
        let fresh = dir.path().join("fresh");
        let (n, none) = restore_backup_safe(&fresh, &good.path, &backups).unwrap();
        assert_eq!((n, none), (1, None));
        assert_eq!(blobs(&fresh, "slot_01")[0].1, b"original");
    }

    #[test]
    fn restore_keeps_every_file_of_a_multi_file_container() {
        let dir = tempfile::tempdir().unwrap();
        let (root, backups) = (dir.path().join("saves"), dir.path().join("backups"));
        seed(&root, "world", "a.dat", b"seed");
        // Make the committed version a two-file one the way the runtime does.
        let c = list_containers(&root).unwrap().remove(0);
        let v2 = c.dir.join("v2");
        std::fs::create_dir_all(&v2).unwrap();
        std::fs::write(v2.join("0"), b"alpha").unwrap();
        std::fs::write(v2.join("1"), b"beta").unwrap();
        let mut manifest = Vec::new();
        for part in ["world", "World Save", "a.dat", "b.dat"] {
            manifest.extend_from_slice(&(part.len() as u32).to_le_bytes());
            manifest.extend_from_slice(part.as_bytes());
        }
        std::fs::write(v2.join("manifest"), manifest).unwrap();
        let before = blobs(&root, "world");
        assert_eq!(before.len(), 2);

        let snap = backup_all_dated(&root, &backups, "manual").unwrap();
        assert_eq!((snap.slot_count, snap.file_count), (1, 2));
        std::fs::remove_dir_all(&c.dir).unwrap();
        seed(&root, "world", "other.dat", b"unrelated");
        let (n, _) = restore_backup_safe(&root, &snap.path, &backups).unwrap();
        assert_eq!(n, 1);
        // The restored folder is the original one, so the runtime finds it by name again.
        assert_eq!(blobs(&root, "world"), before);
        let listed = list_containers_enriched(&root, None).unwrap();
        assert_eq!(listed[0].display_name, "World Save");
        assert_eq!(listed[0].file_count, 2);
    }

    #[test]
    fn a_damaged_backup_is_refused_before_anything_changes() {
        let dir = tempfile::tempdir().unwrap();
        let (root, backups) = (dir.path().join("saves"), dir.path().join("backups"));
        seed(&root, "slot_01", "save.dat", b"keep me");
        let snap = backup_all_dated(&root, &backups, "manual").unwrap();
        let count = || list_backups(&backups).unwrap().len();
        assert_eq!(count(), 1);

        // Not a backup at all.
        assert!(restore_backup_safe(&root, dir.path(), &backups).is_err());
        // A missing slot folder.
        std::fs::remove_dir_all(snap.path.join("c0")).unwrap();
        let e = restore_backup_safe(&root, &snap.path, &backups)
            .unwrap_err()
            .to_string();
        assert!(e.contains("incomplete"), "{e}");
        // A hostile folder name.
        let meta = std::fs::read_to_string(snap.path.join("meta.json")).unwrap();
        std::fs::create_dir_all(snap.path.join("c0")).unwrap();
        std::fs::write(
            snap.path.join("meta.json"),
            meta.replace(r#""folder": ""#, r#""folder": "../../escaped/"#),
        )
        .unwrap();
        let e = restore_backup_safe(&root, &snap.path, &backups)
            .unwrap_err()
            .to_string();
        assert!(e.contains("unsafe"), "{e}");
        // Garbage index.
        std::fs::write(snap.path.join("meta.json"), "{").unwrap();
        assert!(restore_backup_safe(&root, &snap.path, &backups).is_err());

        assert_eq!(
            blobs(&root, "slot_01")[0].1,
            b"keep me",
            "nothing was touched"
        );
        assert!(!dir.path().join("escaped").exists());
        assert_eq!(
            std::fs::read_dir(&backups).unwrap().count(),
            1,
            "no safety snapshot was made either"
        );
    }

    #[test]
    fn incoming_saves_are_inspected_without_writing() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("saves");

        let asav_file = dir.path().join("whatever.bin");
        std::fs::write(&asav_file, asav::build(b"checkpoint-payload", 7, "Slot 1")).unwrap();
        let plan = inspect_incoming_save(&root, &asav_file).unwrap();
        assert_eq!(plan.source_path, asav_file);
        assert_eq!(plan.target_container, "Slot_1");
        assert_eq!(plan.target_blob, "save.asav");
        assert_eq!(plan.display_name, "Slot 1");
        assert_eq!(
            (plan.format.as_str(), plan.payload_len),
            ("asav2", b"checkpoint-payload".len())
        );
        assert!(!plan.will_overwrite);
        assert!(!root.exists(), "inspecting writes nothing");

        let generic = dir.path().join("My Save (final).DAT");
        std::fs::write(&generic, b"opaque").unwrap();
        let plan = inspect_incoming_save(&root, &generic).unwrap();
        assert_eq!(plan.target_container, "My_Save_final");
        assert_eq!(plan.target_blob, "My_Save_final.dat");
        assert_eq!(plan.display_name, "My Save (final)");
        assert_eq!((plan.format.as_str(), plan.payload_len), ("generic", 6));
        assert!(is_valid_container_name(&plan.target_container));

        let odd = dir.path().join("日本語.sav");
        std::fs::write(&odd, b"x").unwrap();
        let plan = inspect_incoming_save(&root, &odd).unwrap();
        assert_eq!(
            (plan.target_container.as_str(), plan.target_blob.as_str()),
            ("imported_save", "save.sav")
        );
        assert!(is_valid_container_name(&plan.target_container));

        // A name that already exists is flagged.
        seed(&root, "My_Save_final", "old.dat", b"old");
        assert!(
            inspect_incoming_save(&root, &generic)
                .unwrap()
                .will_overwrite
        );

        // Refused: damaged ASAV, missing file, oversized file.
        let mut damaged = asav::build(b"p", 7, "T");
        let last = damaged.len() - 1;
        damaged[last] ^= 0xff;
        let bad = dir.path().join("damaged.asav");
        std::fs::write(&bad, damaged).unwrap();
        let e = inspect_incoming_save(&root, &bad).unwrap_err().to_string();
        assert!(e.contains("isn't a valid save"), "{e}");
        assert!(inspect_incoming_save(&root, &dir.path().join("nope")).is_err());
        let big = dir.path().join("big.bin");
        std::fs::File::create(&big)
            .unwrap()
            .set_len(MAX_IMPORT_BYTES + 1)
            .unwrap();
        assert!(
            inspect_incoming_save(&root, &big)
                .unwrap_err()
                .to_string()
                .contains("too large")
        );
    }

    #[test]
    fn safe_import_snapshots_the_container_it_overwrites() {
        let dir = tempfile::tempdir().unwrap();
        let (root, backups) = (dir.path().join("saves"), dir.path().join("backups"));
        seed(
            &root,
            "Slot_1",
            "save.asav",
            &asav::build(b"old-progress", 1, "Slot 1"),
        );
        seed(&root, "bystander", "save.dat", b"untouched");

        let incoming = dir.path().join("incoming.asav");
        std::fs::write(&incoming, asav::build(b"new-progress", 1, "Slot 1")).unwrap();
        let plan = inspect_incoming_save(&root, &incoming).unwrap();
        assert!(plan.will_overwrite);

        let (version, safety) =
            import_save_safe(&root, &plan, &backups, Some(0x0009_0000_0000_0002)).unwrap();
        assert_eq!(version, 2);
        let safety = safety.expect("an overwrite is preceded by a backup");
        assert_eq!(
            (safety.label.as_str(), safety.slot_count, safety.file_count),
            ("pre-import", 1, 1)
        );
        // The new save is in, re-signed for the target profile, displayed under its own title.
        let now = blobs(&root, "Slot_1");
        let meta = inspect_blob_metadata(None, &now[0].1).unwrap();
        assert_eq!(
            (meta.payload_len, meta.xuid),
            (b"new-progress".len(), Some(0x0009_0000_0000_0002))
        );
        assert_eq!(
            list_containers(&root)
                .unwrap()
                .iter()
                .find(|c| c.name == "Slot_1")
                .unwrap()
                .display,
            "Slot 1"
        );
        assert_eq!(blobs(&root, "bystander")[0].1, b"untouched");

        // The snapshot is exactly the old save: restoring it undoes the import.
        let (n, _) = restore_backup_safe(&root, &safety.path, &backups).unwrap();
        assert_eq!(n, 1);
        let back = inspect_blob_metadata(None, &blobs(&root, "Slot_1")[0].1).unwrap();
        assert_eq!(
            (back.payload_len, back.xuid),
            (b"old-progress".len(), Some(1))
        );

        // A fresh container needs no snapshot.
        std::fs::write(&incoming, b"generic save").unwrap();
        let plan = inspect_incoming_save(&root, &incoming).unwrap();
        assert!(!plan.will_overwrite);
        let count = list_backups(&backups).unwrap().len();
        let (version, safety) = import_save_safe(&root, &plan, &backups, None).unwrap();
        assert_eq!((version, safety), (1, None));
        assert_eq!(list_backups(&backups).unwrap().len(), count);
        assert_eq!(blobs(&root, &plan.target_container)[0].1, b"generic save");

        // A stale plan (the container appeared since inspection) still gets its snapshot.
        let (version, safety) = import_save_safe(&root, &plan, &backups, None).unwrap();
        assert_eq!(version, 2);
        assert_eq!(safety.unwrap().label, "pre-import");

        // A plan with a hostile container name is refused before any write.
        let evil = IncomingSavePlan {
            target_container: "../escape".to_owned(),
            ..plan.clone()
        };
        assert!(import_save_safe(&root, &evil, &backups, None).is_err());
        assert!(!dir.path().join("escape").exists());
        // A damaged ASAV source is refused too.
        let mut damaged = asav::build(b"p", 7, "T");
        let last = damaged.len() - 1;
        damaged[last] ^= 0xff;
        std::fs::write(&incoming, damaged).unwrap();
        let broken = IncomingSavePlan {
            source_path: incoming.clone(),
            ..plan
        };
        let before = list_backups(&backups).unwrap().len();
        assert!(import_save_safe(&root, &broken, &backups, None).is_err());
        assert_eq!(
            list_backups(&backups).unwrap().len(),
            before,
            "no snapshot for a refused import"
        );
    }

    #[test]
    fn export_container_rejects_unsafe_blob_names_538() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("saves");
        let out_dir = tmp.path().join("export");
        import_container_blob(&root, "slot0", "slot0", "../escape.bin", b"payload").unwrap();
        let err = export_container(&root, "slot0", &out_dir).unwrap_err();
        assert!(
            err.to_string().contains("unsafe blob name"),
            "export_container must reject traversal blob names (#538): {err}"
        );
        assert!(
            !tmp.path().join("escape.bin").exists(),
            "unsafe blob name must never write outside out_dir"
        );
    }
}
