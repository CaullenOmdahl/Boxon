CREATE TABLE IF NOT EXISTS reports (
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  kind TEXT NOT NULL,
  app_version TEXT NOT NULL,
  os TEXT NOT NULL,
  arch TEXT NOT NULL,
  distro TEXT,
  cpu_model TEXT,
  gpu_name TEXT,
  gpu_vendor TEXT,
  gpu_driver TEXT,
  vram_mb INTEGER,
  rebar INTEGER,
  console_profile TEXT,
  render_scale REAL,
  rt_enabled INTEGER,
  fps_mean REAL,
  fps_p50 REAL,
  fps_p95 REAL,
  fps_1pct_low REAL,
  faults INTEGER,
  dropped_lists INTEGER,
  exit_kind TEXT,
  exit_code INTEGER,
  summary TEXT,
  r2_key TEXT NOT NULL,
  bundle_bytes INTEGER NOT NULL,
  ip_hash TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reports_created_at ON reports (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_reports_kind ON reports (kind);
CREATE INDEX IF NOT EXISTS idx_reports_gpu ON reports (gpu_name);
CREATE INDEX IF NOT EXISTS idx_reports_os ON reports (os);

CREATE TABLE IF NOT EXISTS rate_limits (
  ip_hash TEXT NOT NULL,
  bucket TEXT NOT NULL,
  count INTEGER NOT NULL,
  PRIMARY KEY (ip_hash, bucket)
);
