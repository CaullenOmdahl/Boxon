use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use boxon_formats::asav;
use boxon_hle::modules::xgamesave::{
    SaveDecoderRegistry, import_container_blob, inspect_save_dir, is_valid_container_name,
    read_container_blobs,
};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "boxon-save-tool",
    about = "Verify, re-sign, inspect, and import ASAV and XGameSave containers"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Parses and verifies an ASAV\x02 container header, stream length, and BLAKE2b digest.
    Verify { path: PathBuf },
    /// Re-signs a verified ASAV\x02 container to a new hex XUID.
    Resign {
        input: PathBuf,
        #[arg(long)]
        xuid: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Lists containers, versions, and blobs under an XGameSave root directory.
    InspectSaves { dir: PathBuf },
    /// Imports a save file into an XGameSave container directory (re-signing if --xuid is given).
    ImportSave {
        src: PathBuf,
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        container: String,
        #[arg(long, default_value = "save.dat")]
        blob: String,
        #[arg(long)]
        xuid: Option<String>,
    },
}

fn parse_xuid(raw: &str) -> Result<u64> {
    let trimmed = raw.trim().strip_prefix("0x").or_else(|| raw.trim().strip_prefix("0X")).unwrap_or(raw.trim());
    u64::from_str_radix(trimmed, 16)
        .with_context(|| format!("invalid hex XUID: {raw:?}"))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Verify { path } => {
            let bytes = std::fs::read(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            let parsed = asav::parse_and_verify(&bytes)
                .map_err(|e| anyhow::anyhow!("ASAV verification failed for {}: {e}", path.display()))?;
            println!(
                "OK xuid={:016x} title={:?} bytes={}",
                parsed.xuid,
                parsed.title,
                parsed.payload.len()
            );
        }
        Cmd::Resign { input, xuid, out } => {
            let new_xuid = parse_xuid(&xuid)?;
            let bytes = std::fs::read(&input)
                .with_context(|| format!("reading {}", input.display()))?;
            let resigned = asav::resign(&bytes, new_xuid)
                .map_err(|e| anyhow::anyhow!("ASAV resign failed for {}: {e}", input.display()))?;
            if let Some(parent) = out.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let tmp = out.with_extension(format!("tmp.{}", std::process::id()));
            std::fs::write(&tmp, &resigned)
                .and_then(|()| std::fs::rename(&tmp, &out))
                .with_context(|| format!("writing {}", out.display()))?;
            println!("resigned {} -> {} (xuid={new_xuid:016x})", input.display(), out.display());
        }
        Cmd::InspectSaves { dir } => {
            let registry = SaveDecoderRegistry::with_defaults();
            let containers = inspect_save_dir(&dir)
                .with_context(|| format!("inspecting save directory {}", dir.display()))?;
            for c in containers {
                println!("container={:?} display={:?} v{}", c.name, c.display, c.version);
                let blobs = read_container_blobs(&dir, &c.name)?;
                for (bname, bbytes) in blobs {
                    let meta = registry.decode(None, &bbytes).unwrap_or_else(|_| {
                        boxon_hle::modules::xgamesave::DecodedSaveMetadata {
                            format: "corrupt-asav".to_owned(),
                            xuid: None,
                            title: None,
                            payload_len: bbytes.len(),
                        }
                    });
                    println!(
                        "  blob={bname:?} raw={} format={} payload={} xuid={:?}",
                        bbytes.len(),
                        meta.format,
                        meta.payload_len,
                        meta.xuid.map(|x| format!("{x:016x}"))
                    );
                }
            }
        }
        Cmd::ImportSave {
            src,
            dir,
            container,
            blob,
            xuid,
        } => {
            if !is_valid_container_name(&container) {
                bail!("invalid XGameSave container name: {container:?}");
            }
            let mut data = std::fs::read(&src)
                .with_context(|| format!("reading {}", src.display()))?;
            if let Some(ref raw_xuid) = xuid
                && data.starts_with(asav::MAGIC)
            {
                let target_xuid = parse_xuid(raw_xuid)?;
                data = asav::resign(&data, target_xuid)
                    .map_err(|e| anyhow::anyhow!("ASAV resign during import failed: {e}"))?;
            }
            let ver = import_container_blob(&dir, &container, &container, &blob, &data)?;
            println!(
                "imported {} -> {}/{} v{ver} ({} bytes)",
                src.display(),
                container,
                blob,
                data.len()
            );
        }
    }
    Ok(())
}
