//! Universal XGameSave container browser, backup, export, import, and ASAV inspection.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use boxon_formats::asav;
use boxon_hle::modules::xgamesave::{
    DecodedSaveMetadata, SaveContainerSummary, SaveDecoderRegistry, import_container_blob,
    inspect_save_dir, is_valid_container_name, read_container_blobs,
};

/// Lists all committed containers in an XGameSave root directory.
pub fn list_containers(root: &Path) -> Result<Vec<SaveContainerSummary>> {
    inspect_save_dir(root)
        .with_context(|| format!("inspecting save directory {}", root.display()))
}

/// Exports every committed container's blobs into `<out_dir>/<sanitized_container>/<blob>`.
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
        let out_file = out_dir.join(bname);
        std::fs::write(&out_file, &data)?;
        paths.push(out_file);
    }
    Ok(paths)
}

/// Imports a save file into `container`/`blob_name` under `root`, optionally re-signing `ASAV\x02`.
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
    let mut bytes =
        std::fs::read(src_file).with_context(|| format!("reading {}", src_file.display()))?;
    if bytes.starts_with(asav::MAGIC) {
        let parsed = asav::parse_and_verify(&bytes)
            .map_err(|e| anyhow::anyhow!("ASAV verification failed: {e}"))?;
        if let Some(xuid) = target_xuid {
            bytes = asav::build(&parsed.payload, xuid, &parsed.title);
        }
    }
    import_container_blob(root, container, container, blob_name, &bytes)
        .with_context(|| format!("importing into container {container:?}"))
}

/// Decodes metadata for a save blob using `SaveDecoderRegistry` (built-in ASAV + generic fallback).
pub fn inspect_blob_metadata(
    title_id: Option<u32>,
    data: &[u8],
) -> Result<DecodedSaveMetadata, String> {
    SaveDecoderRegistry::with_defaults().decode(title_id, data)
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
}
