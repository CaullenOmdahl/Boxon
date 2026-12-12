#!/usr/bin/env bash
# Release benchmark sweep driver: runs one smoke-gate.sh measurement per (scenario, preset) in
# the manifest's plan and writes results.json / results.md.
#
# Before the first timed run it builds once (unless --no-build) and warms every shader-cache key
# the plan needs. The translator's database is keyed by the translator build plus the switches it
# reads (vkback::shader::cache_folder), so a rebuild starts with an empty database and a run would
# measure shader translation instead of the game. Ray tracing is the only switch that differs
# between presets, so each distinct BOXON_RT value in the plan gets its own `vk-store warm`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MANIFEST="$HOME/.config/boxon/bench-scenarios.json"
DATA_DIR=""
SCENARIOS="all"
PRESETS=""
OUTPUT_RES=""
RENDER_SCALE=""
FPS_LIMIT="0"
RT_OFF=0
CONSOLE_PROFILE=""
WORLD_SECS="80"
WORLD_SECS_SET=0
SETTLE_SECS="24"
SETTLE_SECS_SET=0
MINI_HUD="off"
WINDOW_FRAMES="600"
WINDOW_FRAMES_SET=0
STRICT_PSO=1
STRICT_PSO_SET=0
PORTWATCH=1
NO_BUILD=0
FAST=0
SKIP_WARM=0
BAKE_PIPELINES=0
NO_TEXCHECK=1
NO_SHOT=0
GPUPROF=0
NO_EARLY_EXIT=0
KEEP_WINESERVER=1
RELEASE=0
RELEASE_MAX_BUSY="${BOXON_RELEASE_MAX_BUSY:-10}"
TESTING_FLAGS=()
DISPLAY_INDEX=""
GAMESCOPE_BACKEND=""
OUT_DIR="/tmp/boxon-bench-scenarios"
BIN_DIR="${BOXON_BIN_DIR:-$HOME/.cache/boxon-vulkan/bin}"

usage() {
  cat <<EOF
Usage: $0 [options]
  --manifest PATH      Scenario manifest JSON (default: \$HOME/.config/boxon/bench-scenarios.json;
                       example: tools/bench-scenarios.example.json)
  --data-dir PATH      Override manifest data_dir
  --scenarios LIST     Comma-separated scenario names, or 'all' (default: all)
  --presets LIST       Comma-separated presets (e.g. bare,series-s,series-x,max)
  --output WxH         Output resolution override (1280x720, 1920x1080, 2560x1440, 3840x2160)
  --render-scale F     Render scale override (0.50..1.00)
  --fps-limit N        FPS limit (default: 0 = uncapped)
  --rt-off             Disable ray tracing (BOXON_RT=0)
  --console PROFILE    Console profile override (series-s or series-x)
  --world-secs N       Default seconds after world entry (default: 80; Portwatch >=55s steady)
  --settle-secs N      Default settle seconds before input/capture (default: 24)
  --mini-hud MODE      In-game overlay HUD: off (default), compact, detailed
  --no-hud             Disable in-game overlay HUD (default)
  --hud                Enable detailed in-game overlay HUD
  --window-frames N    Steady frame window for percentiles (default: 600, 0 = all settled)
  --allow-cold-pso     Warn instead of failing on shader translations (overrides Portwatch strict PSO)
  --quick              Disable Portwatch defaults (40s world, all frames, allow cold PSO)
  --release            Release-gate sweep (docs/release-benchmark-policy.md): 80 s world, 600-frame window,
                       strict PSO, --bake-pipelines, full --world-secs (no early exit), a fresh wineserver per run,
                       an idle machine (CPU and GPU busy <= BOXON_RELEASE_MAX_BUSY %, default 10, over a 5 s
                       sample; not the load average, which still carries the previous run). Refuses the testing
                       flags (--stage1, --quick, --allow-cold-pso, --skip-warm, --no-shot, --gpuprof, --window-frames,
                       --world-secs < 80). Without --release a sweep is a testing run: results.md says so.
  --stage1             Fast 1-run T2 kill-switch probe (outside, series-x, 300 settled frames, early exit, --no-shot)
  --no-shot            Skip screenshot capture & shot-presence gate in smoke-gate.sh
  --no-early-exit      Wait full --world-secs even after --window-frames settled frames are captured
  --no-keep-wineserver Kill wineserver after every individual run instead of once at sweep end
  --no-build           Skip rebuilding libvkback_unix.so
  --fast               Use [profile.fast] when rebuilding
  --skip-warm          Skip the pre-sweep shader-cache warm (manual debugging)
  --bake-pipelines     After warming, pre-compile recorded pipelines into the device pipeline cache
  --texcheck           Enable shot.texcheck during sweep (off by default)
  --no-texcheck        Disable shot.texcheck (default)
  --gpuprof            Capture one serialized shot.gpuprof pass/pipeline report per run (smoke-gate --gpuprof)
  --display-index N    Run visibly on monitor index N via SDL fullscreen
  --gamescope-backend M Gamescope backend: headless (default), sdl, wayland
  --out-dir DIR        Output directory (default: /tmp/boxon-bench-scenarios)
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --manifest) MANIFEST="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --scenarios) SCENARIOS="$2"; shift 2 ;;
    --presets) PRESETS="$2"; shift 2 ;;
    --output) OUTPUT_RES="$2"; shift 2 ;;
    --render-scale) RENDER_SCALE="$2"; shift 2 ;;
    --fps-limit) FPS_LIMIT="$2"; shift 2 ;;
    --rt-off) RT_OFF=1; shift ;;
    --console) CONSOLE_PROFILE="$2"; shift 2 ;;
    --world-secs) WORLD_SECS="$2"; WORLD_SECS_SET=1; shift 2 ;;
    --settle-secs) SETTLE_SECS="$2"; SETTLE_SECS_SET=1; shift 2 ;;
    --mini-hud) MINI_HUD="$2"; shift 2 ;;
    --no-hud) MINI_HUD="off"; shift ;;
    --hud) MINI_HUD="detailed"; shift ;;
    --window-frames) TESTING_FLAGS+=("$1 $2"); WINDOW_FRAMES="$2"; WINDOW_FRAMES_SET=1; shift 2 ;;
    --release) RELEASE=1; shift ;;
    --allow-cold-pso) TESTING_FLAGS+=("$1"); STRICT_PSO=0; STRICT_PSO_SET=1; shift ;;
    --quick)
      TESTING_FLAGS+=("$1")
      PORTWATCH=0
      [[ "$WINDOW_FRAMES_SET" -eq 0 ]] && WINDOW_FRAMES="0"
      [[ "$STRICT_PSO_SET" -eq 0 ]] && STRICT_PSO=0
      [[ "$WORLD_SECS_SET" -eq 0 ]] && WORLD_SECS="40"
      shift
      ;;
    --stage1)
      TESTING_FLAGS+=("$1")
      [[ "$SCENARIOS" == "all" ]] && SCENARIOS="outside"
      [[ -z "$PRESETS" ]] && PRESETS="series-x"
      [[ "$WINDOW_FRAMES_SET" -eq 0 ]] && WINDOW_FRAMES="300"
      NO_TEXCHECK=1
      NO_SHOT=1
      shift
      ;;
    --no-shot) TESTING_FLAGS+=("$1"); NO_SHOT=1; shift ;;
    --no-early-exit) NO_EARLY_EXIT=1; shift ;;
    --no-keep-wineserver) KEEP_WINESERVER=0; shift ;;
    --no-build) NO_BUILD=1; shift ;;
    --fast) FAST=1; shift ;;
    --skip-warm) TESTING_FLAGS+=("$1"); SKIP_WARM=1; shift ;;
    --bake-pipelines) BAKE_PIPELINES=1; shift ;;
    --texcheck) NO_TEXCHECK=0; shift ;;
    --no-texcheck) NO_TEXCHECK=1; shift ;;
    --gpuprof) TESTING_FLAGS+=("$1"); GPUPROF=1; shift ;;
    --display-index) DISPLAY_INDEX="$2"; shift 2 ;;
    --gamescope-backend) GAMESCOPE_BACKEND="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# One GPU run lock for the whole sweep (#306): the build's install, the warm and bake steps and every
# run, so another agent's run cannot land between the arms of an A/B sweep, swap the binaries or share
# this sweep's wineserver. The runs below find BOXON_GPU_LOCK_HELD=1 and pass through. Taken before
# the release idle check, which must sample the machine after the previous holder is done.
# shellcheck source=tools/lib/gpu-lock.sh
. "$SCRIPT_DIR/lib/gpu-lock.sh"
boxon_gpu_lock bench-scenarios || exit 1

# Testing runs and release-gate runs are different measurements: the fast loop (early exit at
# --window-frames settled frames, one wineserver for the sweep) measures the first seconds after the
# world settles and carries wineserver state between runs, which a release number must not.
if [[ "$RELEASE" -eq 1 ]]; then
  if [[ "$WORLD_SECS_SET" -eq 1 && "$WORLD_SECS" -lt 80 ]]; then TESTING_FLAGS+=("--world-secs $WORLD_SECS"); fi
  if [[ "${#TESTING_FLAGS[@]}" -gt 0 ]]; then
    echo "[bench-scenarios] ERROR: --release refuses testing flags: ${TESTING_FLAGS[*]}" >&2
    exit 2
  fi
  WINDOW_FRAMES=600; STRICT_PSO=1; PORTWATCH=1; BAKE_PIPELINES=1
  NO_EARLY_EXIT=1; KEEP_WINESERVER=0
  [[ "$WORLD_SECS_SET" -eq 0 ]] && WORLD_SECS=80
  # Busy now, sampled: the load average would still count a run that just ended.
  read -r _ u1 n1 s1 i1 w1 q1 sq1 st1 _ < /proc/stat
  sleep 5
  read -r _ u2 n2 s2 i2 w2 q2 sq2 st2 _ < /proc/stat
  T=$(( (u2+n2+s2+i2+w2+q2+sq2+st2) - (u1+n1+s1+i1+w1+q1+sq1+st1) ))
  CPU_BUSY=$(( T > 0 ? 100 * (T - (i2 + w2 - i1 - w1)) / T : 0 ))
  GPU_BUSY=0
  for g in /sys/class/drm/card*/device/gpu_busy_percent; do
    [[ -r "$g" ]] && v="$(cat "$g")" && (( v > GPU_BUSY )) && GPU_BUSY="$v"
  done
  if (( CPU_BUSY > RELEASE_MAX_BUSY || GPU_BUSY > RELEASE_MAX_BUSY )); then
    echo "[bench-scenarios] ERROR: --release needs an idle machine: CPU ${CPU_BUSY}% / GPU ${GPU_BUSY}% busy > ${RELEASE_MAX_BUSY}% (BOXON_RELEASE_MAX_BUSY)." >&2
    echo "[bench-scenarios] Busy processes:" >&2
    ps -eo pcpu,pid,comm --sort=-pcpu | sed -n '2,6p' >&2
    exit 2
  fi
  echo "[bench-scenarios] release-gate sweep: world ${WORLD_SECS}s, window ${WINDOW_FRAMES} frames, strict PSO, baked pipelines, no early exit, fresh wineserver per run, idle (CPU ${CPU_BUSY}%, GPU ${GPU_BUSY}%)"
fi
MODE_LINE="testing"
[[ "$RELEASE" -eq 1 ]] && MODE_LINE="release-gate"

if [[ ! -f "$MANIFEST" ]]; then
  echo "[bench-scenarios] ERROR: manifest not found: $MANIFEST" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
OUT_DIR="$(realpath "$OUT_DIR")"
rm -f "$OUT_DIR/results.json" "$OUT_DIR/results.md"

PLAN_TSV="$OUT_DIR/.plan.tsv"
python3 - "$MANIFEST" "$DATA_DIR" "$SCENARIOS" "$PRESETS" "$WORLD_SECS" "$WORLD_SECS_SET" "$SETTLE_SECS" "$SETTLE_SECS_SET" "$PORTWATCH" "$PLAN_TSV" <<'PY'
import json, os, sys

manifest_path, data_dir_override, scenarios_arg, presets_arg, def_world, world_set, def_settle, settle_set, portwatch, plan_tsv = sys.argv[1:11]
with open(manifest_path) as f:
    manifest = json.load(f)

data_dir = os.path.expanduser(data_dir_override or manifest.get("data_dir", ""))
if not data_dir:
    print("[bench-scenarios] ERROR: no data_dir in manifest or --data-dir", file=sys.stderr)
    sys.exit(2)

raw_scenarios = manifest.get("scenarios", {})
if not raw_scenarios:
    print("[bench-scenarios] ERROR: manifest contains no scenarios", file=sys.stderr)
    sys.exit(2)

if scenarios_arg == "all":
    selected = list(raw_scenarios.keys())
else:
    selected = [s.strip() for s in scenarios_arg.split(",") if s.strip()]
    for s in selected:
        if s not in raw_scenarios:
            print(f"[bench-scenarios] ERROR: unknown scenario '{s}' in manifest", file=sys.stderr)
            sys.exit(2)

preset_list = [p.strip() for p in presets_arg.split(",") if p.strip()] if presets_arg else [""]

with open(plan_tsv, "w") as out:
    for s_name in selected:
        cfg = raw_scenarios[s_name]
        slot = cfg.get("save_slot", "")
        inp = cfg.get("input_action", "none")
        st_secs = int(def_settle) if settle_set == "1" else int(cfg.get("settle_secs", def_settle))
        if world_set == "1":
            w_secs = int(def_world)
        else:
            w_secs = int(cfg.get("world_secs", def_world))
            if portwatch == "1":
                w_secs = max(w_secs, st_secs + 55)
        for p_name in preset_list:
            out.write("|".join([s_name, p_name, data_dir, slot, inp, str(w_secs), str(st_secs)]) + "\n")
PY

# Build once, before the warm step, so the sweep measures the binaries it just built.
if [[ "$NO_BUILD" -eq 0 ]]; then
  BUILD_ARGS=(--vkback-only)
  [[ "$FAST" -eq 1 ]] && BUILD_ARGS+=(--fast)
  echo "[bench-scenarios] === Building (${BUILD_ARGS[*]}) ==="
  "$SCRIPT_DIR/build-boxon-vulkan.sh" "${BUILD_ARGS[@]}"
fi

# Distinct shader-cache keys the plan needs: ray tracing off for the `bare` preset and for
# --rt-off, on otherwise (smoke-gate.sh maps the preset and --rt-off to BOXON_RT the same way).
# Hardware RT is opt-in (BOXON_HW_RT=1; default 0): warm and bake with the same value smoke-gate.sh runs.
# shellcheck source=tools/run-env.sh
. "$SCRIPT_DIR/run-env.sh"
HW_RT_KEY="$(boxon_hw_rt_value)"
declare -A WARM_RT=()
while IFS='|' read -r S_NAME P_NAME _REST; do
  RT_KEY="1"
  if [[ "$RT_OFF" -eq 1 || "$P_NAME" == "bare" ]]; then
    RT_KEY="0"
  fi
  WARM_RT["$RT_KEY"]=1
done < "$PLAN_TSV"

if [[ "$SKIP_WARM" -eq 1 ]]; then
  echo "[bench-scenarios] === Skipping shader-cache warm (--skip-warm) ==="
elif [[ "$STRICT_PSO" -eq 0 ]]; then
  echo "[bench-scenarios] === Skipping shader-cache warm: a cold shader cache is allowed (--allow-cold-pso / --quick) ==="
else
  VK_STORE="$BIN_DIR/vk-store"
  if [[ ! -x "$VK_STORE" ]]; then
    echo "[bench-scenarios] ERROR: vk-store not found at $VK_STORE (build it with tools/build-boxon-vulkan.sh --shader-only) or pass --skip-warm" >&2
    exit 2
  fi
  for RT_KEY in $(printf '%s\n' "${!WARM_RT[@]}" | sort); do
    echo "[bench-scenarios] === Warming shader cache (BOXON_RT=$RT_KEY) ==="
    # BOXON_BIN_DIR pins translate-dir / dxil-probe to the same directory smoke-gate.sh runs from.
    if ! WARM_OUT="$(BOXON_BIN_DIR="$BIN_DIR" BOXON_RT="$RT_KEY" BOXON_HW_RT="$HW_RT_KEY" "$VK_STORE" warm 2>&1)"; then
      echo "$WARM_OUT" >&2
      echo "[bench-scenarios] ERROR: vk-store warm failed for BOXON_RT=$RT_KEY; the sweep would measure shader translation. Fix the warm step or pass --skip-warm." >&2
      exit 2
    fi
    echo "$WARM_OUT"
    if grep -q '^vk-store warm: 0 shaders' <<<"$WARM_OUT"; then
      echo "[bench-scenarios] WARNING: the shader store names no shaders (seed it with 'vk-store seed <dir>' or 'vk-store seed-game <path>'); runs will translate shaders and fail --strict-pso." >&2
    fi
    if [[ "$BAKE_PIPELINES" -eq 1 ]]; then
      echo "[bench-scenarios] === Baking recorded pipelines (BOXON_RT=$RT_KEY) ==="
      if ! BOXON_BIN_DIR="$BIN_DIR" BOXON_RT="$RT_KEY" BOXON_HW_RT="$HW_RT_KEY" "$VK_STORE" bake-pipelines; then
        echo "[bench-scenarios] ERROR: vk-store bake-pipelines failed for BOXON_RT=$RT_KEY" >&2
        exit 2
      fi
    fi
  done
fi

ANY_FAIL=0
RUNS_TSV="$OUT_DIR/.runs.tsv"
: > "$RUNS_TSV"

NUM_PLANNED="$(wc -l < "$PLAN_TSV" 2>/dev/null || echo 0)"
SWEEP_KEEP_WS=0
[[ "$KEEP_WINESERVER" -eq 1 && "$NUM_PLANNED" -gt 1 ]] && SWEEP_KEEP_WS=1
# At sweep exit: stop the sweep's wineserver, then reap what this sweep's runs left behind. A run
# whose wineserver was kept leaves its gamescopereaper waiting on a winedevice.exe that outlives
# the server (rule 16: no orphan processes). Only reapers whose command names this sweep's run
# directories are touched.
cleanup_sweep() {
  local run_prefix="${WINEPREFIX:-${STEAM_COMPAT_DATA_PATH:-$HOME/.local/share/victory-proton-custom}/pfx}"
  if [[ "$SWEEP_KEEP_WS" -eq 1 ]]; then
    WINEPREFIX="$run_prefix" "$HOME/.local/share/victory-proton/proton-custom/files/bin/wineserver" -k 2>/dev/null || true
  fi
  local reapers r
  reapers="$(pgrep -f "^gamescopereaper -- $OUT_DIR/" || true)"
  [[ -z "$reapers" ]] && return 0
  for r in $reapers; do pkill -TERM -P "$r" 2>/dev/null || true; done
  sleep 2
  for r in $reapers; do pkill -KILL -P "$r" 2>/dev/null || true; kill "$r" 2>/dev/null || true; done
  echo "[bench-scenarios] reaped $(wc -w <<< "$reapers") leftover gamescopereaper(s) of this sweep" >&2
}
trap cleanup_sweep EXIT INT TERM

while IFS='|' read -r S_NAME P_NAME S_DATA_DIR S_SLOT S_INPUT S_WORLD S_SETTLE; do
  TAG="${P_NAME:-custom}"
  RUN_DIR="$OUT_DIR/${S_NAME}_${TAG}"
  printf '%s\t%s\t%s\n' "$S_NAME" "$TAG" "$RUN_DIR" >> "$RUNS_TSV"

  CMD=("$SCRIPT_DIR/smoke-gate.sh"
    --data-dir "$S_DATA_DIR"
    --world-secs "$S_WORLD"
    --settle-secs "$S_SETTLE"
    --fps-limit "$FPS_LIMIT"
    --mini-hud "$MINI_HUD"
    --window-frames "$WINDOW_FRAMES"
    --out-dir "$RUN_DIR"
  )
  if [[ "$STRICT_PSO" -eq 1 ]]; then
    CMD+=(--strict-pso)
  else
    CMD+=(--allow-cold-pso)
  fi
  [[ -n "$S_SLOT" ]] && CMD+=(--save-slot "$S_SLOT")
  [[ -n "$S_INPUT" && "$S_INPUT" != "none" ]] && CMD+=(--input-action "$S_INPUT")
  [[ -n "$P_NAME" ]] && CMD+=(--preset "$P_NAME")
  [[ -n "$OUTPUT_RES" ]] && CMD+=(--output "$OUTPUT_RES")
  [[ -n "$RENDER_SCALE" ]] && CMD+=(--render-scale "$RENDER_SCALE")
  [[ -n "$CONSOLE_PROFILE" ]] && CMD+=(--console "$CONSOLE_PROFILE")
  [[ "$RT_OFF" -eq 1 ]] && CMD+=(--rt-off)
  [[ "$NO_TEXCHECK" -eq 1 ]] && CMD+=(--no-texcheck)
  [[ "$NO_SHOT" -eq 1 ]] && CMD+=(--no-shot)
  [[ "$GPUPROF" -eq 1 ]] && CMD+=(--gpuprof)
  [[ "$NO_EARLY_EXIT" -eq 1 ]] && CMD+=(--no-early-exit)
  [[ "$SWEEP_KEEP_WS" -eq 1 ]] && CMD+=(--keep-wineserver)
  [[ -n "$DISPLAY_INDEX" ]] && CMD+=(--display-index "$DISPLAY_INDEX")
  [[ -n "$GAMESCOPE_BACKEND" ]] && CMD+=(--gamescope-backend "$GAMESCOPE_BACKEND")

  # The sweep builds once, before the warm step, so no run rebuilds.
  CMD+=(--no-build)

  echo "[bench-scenarios] === Running scenario='$S_NAME' preset='$TAG' slot='${S_SLOT:-default}' input='${S_INPUT}' ==="
  if ! "${CMD[@]}"; then
    echo "[bench-scenarios] WARNING: run failed for scenario='$S_NAME' preset='$TAG'" >&2
    ANY_FAIL=1
  fi
done < "$PLAN_TSV"

python3 - "$OUT_DIR" "$RUNS_TSV" "$MODE_LINE" "world=${WORLD_SECS}s window=${WINDOW_FRAMES} early_exit=$((1 - NO_EARLY_EXIT)) keep_wineserver=${KEEP_WINESERVER} strict_pso=${STRICT_PSO} bake=${BAKE_PIPELINES}" <<'PY'
import json, os, sys

out_dir, runs_tsv, mode, params = sys.argv[1:5]
run_entries = []
with open(runs_tsv) as rf:
    for line in rf:
        line = line.rstrip("\n")
        if line:
            scenario, tag, rdir = line.split("\t")
            run_entries.append((scenario, tag, rdir))

rows = []
for scenario, tag, rdir in run_entries:
    sfile = os.path.join(rdir, "summary.json")
    if os.path.exists(sfile):
        with open(sfile) as f:
            data = json.load(f)
        cfg = data.get("config", {})
        met = data.get("metrics", {})
        rows.append({
            "scenario": scenario,
            "preset": cfg.get("preset") or tag,
            "output": cfg.get("output", "-"),
            "render_scale": cfg.get("render_scale", 0.0),
            "input_action": cfg.get("input_action", "none"),
            "frames": met.get("frames", 0),
            "mean_fps": met.get("mean_fps", 0.0),
            "p50_fps": met.get("p50_fps", 0.0),
            "low1_fps": met.get("low1_fps", 0.0),
            "p95_ms": met.get("p95_ms", 0.0),
            "p99_ms": met.get("p99_ms", 0.0),
            "status": "PASS" if met.get("passed") else "FAIL",
            "run_dir": rdir,
        })
    else:
        rows.append({
            "scenario": scenario,
            "preset": tag,
            "output": "-",
            "render_scale": 0.0,
            "input_action": "-",
            "frames": 0,
            "mean_fps": 0.0,
            "p50_fps": 0.0,
            "low1_fps": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "status": "ERROR",
            "run_dir": rdir,
        })

with open(os.path.join(out_dir, "results.json"), "w") as jf:
    json.dump([dict(r, mode=mode, params=params) for r in rows], jf, indent=2)
    jf.write("\n")

lines = [
    f"Mode: **{mode}** ({params})" + ("" if mode == "release-gate" else " — not a release-gate measurement"),
    "",
    "| Scenario | Preset | Output | Scale | Input | Mean FPS | p50 FPS | 1% Low FPS | p95 ms | p99 ms | Frames | Status |",
    "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
]
for r in rows:
    lines.append(
        f"| {r['scenario']} | {r['preset']} | {r['output']} | {r['render_scale']:.2f} | {r['input_action']} | "
        f"{r['mean_fps']:.1f} | {r['p50_fps']:.1f} | {r['low1_fps']:.1f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | "
        f"{r['frames']} | {r['status']} |"
    )

md = "\n".join(lines) + "\n"
with open(os.path.join(out_dir, "results.md"), "w") as mf:
    mf.write(md)

print()
print(md, end="")
PY

exit "$ANY_FAIL"
