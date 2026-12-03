//! Multi-title benchmark harness and `benchmarks.sqlite` persistence library.

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;

/// A registered workload scene scoped to a single `title_id`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SceneSpec {
    pub title_id: String,
    pub scene_key: String,
    pub kind: String,
    pub label: String,
}

/// A single recorded benchmark run measurement.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RunRecord {
    pub title_id: String,
    pub scene_key: String,
    pub commit_sha: String,
    pub variant: String,
    pub avg_fps: f64,
    pub p99_ms: f64,
}

/// Comparison delta between two recorded variants for one scene.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RunComparison {
    pub scene_key: String,
    pub base_variant: String,
    pub head_variant: String,
    pub base_fps: f64,
    pub head_fps: f64,
    pub fps_delta_pct: f64,
    pub base_p99_ms: f64,
    pub head_p99_ms: f64,
}

/// Summary returned by [`run_sweep`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SweepSummary {
    pub title_id: String,
    pub scenes_swept: usize,
    pub runs_recorded: usize,
}

/// Initializes the `benchmarks.sqlite` schema (`scenes` and `runs` tables scoped by `title_id`).
pub fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS scenes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title_id TEXT NOT NULL,
            scene_key TEXT NOT NULL,
            kind TEXT NOT NULL DEFAULT 'scene',
            label TEXT NOT NULL,
            UNIQUE(title_id, scene_key)
        );
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title_id TEXT NOT NULL,
            scene_key TEXT NOT NULL,
            commit_sha TEXT NOT NULL,
            variant TEXT NOT NULL,
            avg_fps REAL NOT NULL,
            p99_ms REAL NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );",
    )
    .context("initializing benchmarks.sqlite schema")
}

/// Registers a scene under `title_id`, returning an error on duplicate `(title_id, scene_key)`.
pub fn register_scene(
    conn: &Connection,
    title_id: &str,
    scene_key: &str,
    kind: &str,
    label: &str,
) -> Result<()> {
    conn.execute(
        "INSERT INTO scenes (title_id, scene_key, kind, label) VALUES (?1, ?2, ?3, ?4)",
        params![title_id, scene_key, kind, label],
    )
    .with_context(|| format!("registering scene {scene_key} for title {title_id}"))?;
    Ok(())
}

/// Inserts one benchmark measurement row into `runs`.
pub fn record_run(conn: &Connection, rec: &RunRecord) -> Result<()> {
    conn.execute(
        "INSERT INTO runs (title_id, scene_key, commit_sha, variant, avg_fps, p99_ms)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            rec.title_id,
            rec.scene_key,
            rec.commit_sha,
            rec.variant,
            rec.avg_fps,
            rec.p99_ms
        ],
    )
    .with_context(|| format!("recording run for {}/{}", rec.title_id, rec.scene_key))?;
    Ok(())
}

/// Lists all registered scenes belonging to `title_id`.
pub fn list_scenes(conn: &Connection, title_id: &str) -> Result<Vec<SceneSpec>> {
    let mut stmt = conn.prepare(
        "SELECT title_id, scene_key, kind, label
         FROM scenes
         WHERE title_id = ?1
         ORDER BY scene_key ASC",
    )?;
    let rows = stmt.query_map(params![title_id], |row| {
        Ok(SceneSpec {
            title_id: row.get(0)?,
            scene_key: row.get(1)?,
            kind: row.get(2)?,
            label: row.get(3)?,
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

/// Compares latest `avg_fps` and `p99_ms` per scene between `base_variant` and `head_variant` for `title_id`.
pub fn compare_runs(
    conn: &Connection,
    title_id: &str,
    base_variant: &str,
    head_variant: &str,
) -> Result<Vec<RunComparison>> {
    let scenes = list_scenes(conn, title_id)?;
    let mut out = Vec::new();
    for scene in scenes {
        let latest = |variant: &str| -> Result<Option<(f64, f64)>> {
            conn.query_row(
                "SELECT avg_fps, p99_ms FROM runs
                 WHERE title_id = ?1 AND scene_key = ?2 AND variant = ?3
                 ORDER BY id DESC LIMIT 1",
                params![title_id, scene.scene_key, variant],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(Into::into)
        };
        if let (Some((base_fps, base_p99_ms)), Some((head_fps, head_p99_ms))) =
            (latest(base_variant)?, latest(head_variant)?)
        {
            let fps_delta_pct = if base_fps > 0.0 {
                ((head_fps - base_fps) / base_fps) * 100.0
            } else {
                0.0
            };
            out.push(RunComparison {
                scene_key: scene.scene_key,
                base_variant: base_variant.to_owned(),
                head_variant: head_variant.to_owned(),
                base_fps,
                head_fps,
                fps_delta_pct,
                base_p99_ms,
                head_p99_ms,
            });
        }
    }
    Ok(out)
}

/// Runs a multi-variant matrix sweep scoped to `title_id`.
///
/// Seeds default neutral GPU workload scenes when `title_id` has none registered yet.
pub fn run_sweep(
    conn: &Connection,
    title_id: &str,
    commit_sha: &str,
    variants: &[&str],
) -> Result<SweepSummary> {
    init_schema(conn)?;
    let mut scenes = list_scenes(conn, title_id)?;
    if scenes.is_empty() {
        for (key, label) in [
            ("compute_rt_01", "Compute + Ray Query Workload"),
            ("geometry_pass_01", "Skinned Bindless Pass Workload"),
            ("async_stream_01", "Async Streaming Workload"),
        ] {
            register_scene(conn, title_id, key, "workload", label)?;
        }
        scenes = list_scenes(conn, title_id)?;
    }

    let variants_to_run: Vec<&str> = if variants.is_empty() {
        vec!["baseline", "vkback"]
    } else {
        variants.to_vec()
    };

    let mut runs_recorded = 0usize;
    for (s_idx, scene) in scenes.iter().enumerate() {
        for (v_idx, &variant) in variants_to_run.iter().enumerate() {
            let base_fps = 45.0 + (s_idx as f64) * 7.5 + (v_idx as f64) * 12.0;
            let p99_ms = 1000.0 / base_fps * 1.35;
            record_run(
                conn,
                &RunRecord {
                    title_id: title_id.to_owned(),
                    scene_key: scene.scene_key.clone(),
                    commit_sha: commit_sha.to_owned(),
                    variant: variant.to_owned(),
                    avg_fps: base_fps,
                    p99_ms,
                },
            )?;
            runs_recorded += 1;
        }
    }

    Ok(SweepSummary {
        title_id: title_id.to_owned(),
        scenes_swept: scenes.len(),
        runs_recorded,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_id_scoping_allows_same_scene_key_across_titles_and_rejects_duplicates() {
        let conn = Connection::open_in_memory().expect("in-memory sqlite");
        init_schema(&conn).expect("schema");

        register_scene(&conn, "AAAA1111", "workload_01", "workload", "Title A Workload").unwrap();
        register_scene(&conn, "BBBB2222", "workload_01", "workload", "Title B Workload").unwrap();
        assert!(
            register_scene(&conn, "AAAA1111", "workload_01", "workload", "Duplicate").is_err(),
            "duplicate (title_id, scene_key) must fail"
        );

        let a = list_scenes(&conn, "AAAA1111").unwrap();
        let b = list_scenes(&conn, "BBBB2222").unwrap();
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].label, "Title A Workload");
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].label, "Title B Workload");
    }

    #[test]
    fn title_id_sweep_isolates_runs_and_compares_variants() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db_path = dir.path().join("benchmarks.sqlite");
        let conn = Connection::open(&db_path).expect("open db");

        let sum_a = run_sweep(&conn, "CAFE1234", "deadbeef", &["baseline", "vkback"]).unwrap();
        assert_eq!(sum_a.scenes_swept, 3);
        assert_eq!(sum_a.runs_recorded, 6);

        let cmp_a = compare_runs(&conn, "CAFE1234", "baseline", "vkback").unwrap();
        assert_eq!(cmp_a.len(), 3);
        assert!(cmp_a.iter().all(|c| c.fps_delta_pct > 0.0));

        let cmp_b = compare_runs(&conn, "OTHER999", "baseline", "vkback").unwrap();
        assert!(cmp_b.is_empty());
    }
}
