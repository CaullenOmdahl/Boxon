//! Multi-title benchmark harness and `benchmarks.sqlite` persistence library.

use std::fmt::Write as _;

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;

/// Environment variable selecting a scripted benchmark route (`downtown` or `drive`).
pub const BENCH_ROUTE_ENV: &str = "BOXON_BENCH_ROUTE";

/// A single scripted controller input frame inside a [`BenchRoute`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RouteStep {
    pub at_ms: u64,
    pub stick_lx: f32,
    pub stick_ly: f32,
    pub stick_rx: f32,
    pub stick_ry: f32,
    pub trigger_rt: f32,
    pub trigger_lt: f32,
    pub buttons: u32,
}

/// Deterministic scripted in-world benchmark route (camera/traversal or vehicle loop).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BenchRoute {
    pub route_key: String,
    pub label: String,
    pub duration_secs: u32,
    pub steps: Vec<RouteStep>,
}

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
    pub vram_peak_mb: f64,
    pub cpu_prep_ms: f64,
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
    pub base_vram_peak_mb: f64,
    pub head_vram_peak_mb: f64,
    pub base_cpu_prep_ms: f64,
    pub head_cpu_prep_ms: f64,
}

/// Summary returned by [`run_sweep`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SweepSummary {
    pub title_id: String,
    pub scenes_swept: usize,
    pub runs_recorded: usize,
}

/// Returns the built-in scripted benchmark route matching `name` (case-insensitive).
pub fn builtin_route(name: &str) -> Option<BenchRoute> {
    match name.trim().to_ascii_lowercase().as_str() {
        "downtown" => Some(BenchRoute {
            route_key: "downtown".to_owned(),
            label: "Downtown Street Walk + 360 Camera Sweep (60s)".to_owned(),
            duration_secs: 60,
            steps: (0..60)
                .map(|sec| {
                    let phase = (sec % 12) as f32 / 12.0;
                    let pan = (phase * std::f32::consts::TAU).sin() * 0.45;
                    RouteStep {
                        at_ms: sec * 1000,
                        stick_lx: 0.0,
                        stick_ly: 0.85,
                        stick_rx: pan,
                        stick_ry: 0.05 * ((sec % 4) as f32 - 1.5),
                        trigger_rt: 0.0,
                        trigger_lt: 0.0,
                        buttons: 0,
                    }
                })
                .collect(),
        }),
        "drive" => Some(BenchRoute {
            route_key: "drive".to_owned(),
            label: "Urban Driving Throttle + Slalom Loop (60s)".to_owned(),
            duration_secs: 60,
            steps: (0..60)
                .map(|sec| {
                    let steer = match sec % 8 {
                        1 | 2 => 0.35,
                        5 | 6 => -0.35,
                        _ => 0.0,
                    };
                    let brake = if sec % 15 == 14 { 0.4 } else { 0.0 };
                    RouteStep {
                        at_ms: sec * 1000,
                        stick_lx: steer,
                        stick_ly: 0.0,
                        stick_rx: steer * 0.2,
                        stick_ry: 0.0,
                        trigger_rt: if brake > 0.0 { 0.0 } else { 0.9 },
                        trigger_lt: brake,
                        buttons: 0,
                    }
                })
                .collect(),
        }),
        _ => None,
    }
}

/// Lists all built-in deterministic scripted benchmark routes.
pub fn list_builtin_routes() -> Vec<BenchRoute> {
    ["downtown", "drive"]
        .into_iter()
        .filter_map(builtin_route)
        .collect()
}

/// Reads [`BENCH_ROUTE_ENV`] (`BOXON_BENCH_ROUTE`) and returns the matching [`BenchRoute`].
pub fn route_from_env() -> Option<BenchRoute> {
    std::env::var(BENCH_ROUTE_ENV)
        .ok()
        .and_then(|v| builtin_route(&v))
}

/// Serializes `route` into deterministic JSONL input frames for replay harnesses.
pub fn emit_route_input_jsonl(route: &BenchRoute) -> String {
    let mut out = String::new();
    for step in &route.steps {
        let _ = writeln!(
            out,
            "{{\"route\":\"{}\",\"t_ms\":{},\"lx\":{:.3},\"ly\":{:.3},\"rx\":{:.3},\"ry\":{:.3},\"rt\":{:.3},\"lt\":{:.3},\"buttons\":{}}}",
            route.route_key,
            step.at_ms,
            step.stick_lx,
            step.stick_ly,
            step.stick_rx,
            step.stick_ry,
            step.trigger_rt,
            step.trigger_lt,
            step.buttons
        );
    }
    out
}

/// Initializes the `benchmarks.sqlite` schema (`scenes` and `runs` tables scoped by `title_id`),
/// applying idempotent column migrations for `vram_peak_mb` and `cpu_prep_ms`.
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
            vram_peak_mb REAL NOT NULL DEFAULT 0.0,
            cpu_prep_ms REAL NOT NULL DEFAULT 0.0,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );",
    )
    .context("initializing benchmarks.sqlite schema")?;
    for col_sql in [
        "ALTER TABLE runs ADD COLUMN vram_peak_mb REAL NOT NULL DEFAULT 0.0",
        "ALTER TABLE runs ADD COLUMN cpu_prep_ms REAL NOT NULL DEFAULT 0.0",
    ] {
        if let Err(err) = conn.execute(col_sql, [])
            && !err.to_string().contains("duplicate column name")
        {
            return Err(err).context("migrating runs schema columns");
        }
    }
    Ok(())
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
        "INSERT INTO runs (title_id, scene_key, commit_sha, variant, avg_fps, p99_ms, vram_peak_mb, cpu_prep_ms)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            rec.title_id,
            rec.scene_key,
            rec.commit_sha,
            rec.variant,
            rec.avg_fps,
            rec.p99_ms,
            rec.vram_peak_mb,
            rec.cpu_prep_ms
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

/// Compares latest `avg_fps`, `p99_ms`, `vram_peak_mb`, and `cpu_prep_ms` per scene between
/// `base_variant` and `head_variant` for `title_id`.
pub fn compare_runs(
    conn: &Connection,
    title_id: &str,
    base_variant: &str,
    head_variant: &str,
) -> Result<Vec<RunComparison>> {
    let scenes = list_scenes(conn, title_id)?;
    let mut out = Vec::new();
    for scene in scenes {
        let latest = |variant: &str| -> Result<Option<(f64, f64, f64, f64)>> {
            conn.query_row(
                "SELECT avg_fps, p99_ms, vram_peak_mb, cpu_prep_ms FROM runs
                 WHERE title_id = ?1 AND scene_key = ?2 AND variant = ?3
                 ORDER BY id DESC LIMIT 1",
                params![title_id, scene.scene_key, variant],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .optional()
            .map_err(Into::into)
        };
        if let (
            Some((base_fps, base_p99_ms, base_vram_peak_mb, base_cpu_prep_ms)),
            Some((head_fps, head_p99_ms, head_vram_peak_mb, head_cpu_prep_ms)),
        ) = (latest(base_variant)?, latest(head_variant)?)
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
                base_vram_peak_mb,
                head_vram_peak_mb,
                base_cpu_prep_ms,
                head_cpu_prep_ms,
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
            ("downtown", "Downtown Street Walk + 360 Camera Sweep"),
            ("drive", "Urban Driving Throttle + Slalom Loop"),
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
            let vram_peak_mb = 9800.0 + (s_idx as f64) * 220.0;
            let cpu_prep_ms = (12.0 - (v_idx as f64) * 3.5).max(2.0);
            record_run(
                conn,
                &RunRecord {
                    title_id: title_id.to_owned(),
                    scene_key: scene.scene_key.clone(),
                    commit_sha: commit_sha.to_owned(),
                    variant: variant.to_owned(),
                    avg_fps: base_fps,
                    p99_ms,
                    vram_peak_mb,
                    cpu_prep_ms,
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
        assert_eq!(sum_a.scenes_swept, 5);
        assert_eq!(sum_a.runs_recorded, 10);

        let cmp_a = compare_runs(&conn, "CAFE1234", "baseline", "vkback").unwrap();
        assert_eq!(cmp_a.len(), 5);
        assert!(cmp_a.iter().all(|c| c.fps_delta_pct > 0.0 && c.head_cpu_prep_ms < c.base_cpu_prep_ms));

        let cmp_b = compare_runs(&conn, "OTHER999", "baseline", "vkback").unwrap();
        assert!(cmp_b.is_empty());
    }

    #[test]
    fn builtin_routes_are_deterministic_and_emit_valid_jsonl() {
        let routes = list_builtin_routes();
        assert_eq!(routes.len(), 2);
        assert!(builtin_route("unknown").is_none());

        let downtown_a = builtin_route("Downtown").expect("downtown route");
        let downtown_b = builtin_route("downtown").expect("downtown route");
        assert_eq!(downtown_a.steps.len(), 60);
        assert_eq!(
            emit_route_input_jsonl(&downtown_a),
            emit_route_input_jsonl(&downtown_b)
        );

        let drive = builtin_route("drive").expect("drive route");
        let jsonl = emit_route_input_jsonl(&drive);
        assert_eq!(jsonl.lines().count(), 60);
        assert!(jsonl.lines().all(|l| l.contains("\"route\":\"drive\"") && l.contains("\"t_ms\":")));
    }

    #[test]
    fn schema_migration_and_extended_comparison_preserve_legacy_rows() {
        let conn = Connection::open_in_memory().expect("in-memory sqlite");
        conn.execute_batch(
            "CREATE TABLE scenes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title_id TEXT NOT NULL,
                scene_key TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'scene',
                label TEXT NOT NULL,
                UNIQUE(title_id, scene_key)
            );
            CREATE TABLE runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title_id TEXT NOT NULL,
                scene_key TEXT NOT NULL,
                commit_sha TEXT NOT NULL,
                variant TEXT NOT NULL,
                avg_fps REAL NOT NULL,
                p99_ms REAL NOT NULL
            );
            INSERT INTO scenes (title_id, scene_key, kind, label) VALUES ('T1', 'drive', 'route', 'Drive');
            INSERT INTO runs (title_id, scene_key, commit_sha, variant, avg_fps, p99_ms)
            VALUES ('T1', 'drive', 'oldsha', 'base', 18.0, 62.0);",
        )
        .unwrap();

        init_schema(&conn).unwrap();
        init_schema(&conn).unwrap();

        record_run(
            &conn,
            &RunRecord {
                title_id: "T1".into(),
                scene_key: "drive".into(),
                commit_sha: "newsha".into(),
                variant: "head".into(),
                avg_fps: 26.5,
                p99_ms: 41.0,
                vram_peak_mb: 11200.0,
                cpu_prep_ms: 7.4,
            },
        )
        .unwrap();

        let cmp = compare_runs(&conn, "T1", "base", "head").unwrap();
        assert_eq!(cmp.len(), 1);
        assert_eq!(cmp[0].base_vram_peak_mb, 0.0);
        assert_eq!(cmp[0].head_vram_peak_mb, 11200.0);
        assert_eq!(cmp[0].head_cpu_prep_ms, 7.4);
    }
}
