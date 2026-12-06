use std::path::PathBuf;

use anyhow::{Context, Result};
use boxon_bench::{compare_runs, init_schema, list_builtin_routes, list_scenes, run_sweep};
use clap::{Parser, Subcommand};
use rusqlite::Connection;

#[derive(Parser)]
#[command(name = "boxon-bench", about = "Multi-title benchmark sweep & comparison tool")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Lists built-in deterministic scripted benchmark routes.
    Routes,
    /// Runs a benchmark sweep matrix for a single title ID into benchmarks.sqlite.
    Sweep {
        #[arg(long)]
        title_id: String,
        #[arg(long, default_value = "benchmarks.sqlite")]
        db: PathBuf,
        #[arg(long, default_value = "HEAD")]
        commit: String,
        #[arg(long = "variant")]
        variants: Vec<String>,
    },
    /// Lists registered scenes for a title ID.
    List {
        #[arg(long)]
        title_id: String,
        #[arg(long, default_value = "benchmarks.sqlite")]
        db: PathBuf,
    },
    /// Compares two benchmark variants for a title ID.
    Compare {
        #[arg(long)]
        title_id: String,
        #[arg(long, default_value = "benchmarks.sqlite")]
        db: PathBuf,
        #[arg(long, default_value = "baseline")]
        base: String,
        #[arg(long, default_value = "vkback")]
        head: String,
    },
}

fn open_db(path: &PathBuf) -> Result<Connection> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating parent directory for {}", path.display()))?;
    }
    let conn = Connection::open(path)
        .with_context(|| format!("opening SQLite database {}", path.display()))?;
    init_schema(&conn)?;
    Ok(conn)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Routes => {
            for r in list_builtin_routes() {
                println!("{}\t{}s\t{}\tsteps={}", r.route_key, r.duration_secs, r.label, r.steps.len());
            }
        }
        Cmd::Sweep {
            title_id,
            db,
            commit,
            variants,
        } => {
            let conn = open_db(&db)?;
            let var_refs: Vec<&str> = variants.iter().map(String::as_str).collect();
            let summary = run_sweep(&conn, &title_id, &commit, &var_refs)?;
            println!(
                "sweep title={} scenes={} runs={}",
                summary.title_id, summary.scenes_swept, summary.runs_recorded
            );
        }
        Cmd::List { title_id, db } => {
            let conn = open_db(&db)?;
            for s in list_scenes(&conn, &title_id)? {
                println!("{}\t{}\t{}\t{}", s.title_id, s.scene_key, s.kind, s.label);
            }
        }
        Cmd::Compare {
            title_id,
            db,
            base,
            head,
        } => {
            let conn = open_db(&db)?;
            let rows = compare_runs(&conn, &title_id, &base, &head)?;
            for r in rows {
                println!(
                    "{}: {}={:.2} fps -> {}={:.2} fps ({:+.1}%) | p99 {:.1}->{:.1} ms | prep {:.1}->{:.1} ms | vram {:.0}->{:.0} MB",
                    r.scene_key,
                    r.base_variant,
                    r.base_fps,
                    r.head_variant,
                    r.head_fps,
                    r.fps_delta_pct,
                    r.base_p99_ms,
                    r.head_p99_ms,
                    r.base_cpu_prep_ms,
                    r.head_cpu_prep_ms,
                    r.base_vram_peak_mb,
                    r.head_vram_peak_mb
                );
            }
        }
    }
    Ok(())
}
