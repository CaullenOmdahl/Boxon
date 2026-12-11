#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

NO_BUILD=0
FAST=0
WORLD_SECS=25
WORLD_SECS_SET=0
SETTLE_SECS=3
SETTLE_SECS_SET=0
TEXCHECK_LIMIT=64
NO_TEXCHECK=0
NO_SHOT=0
GPUPROF=0
MAX_TEXCHECK_DIFF=""
GOLDEN_PNG=""
MAX_DIFF="5.0"
OUT_DIR="/tmp/boxon-smoke-gate"
PRESET=""
DATA_DIR="${BOXON_DATA_DIR:-}"
SAVE_SLOT=""
INPUT_ACTION="none"
INPUT_REPLAY_PATH=""
DISPLAY_INDEX=""
GAMESCOPE_BACKEND=""
MINI_HUD="off"
MINI_HUD_SET=0
WINDOW_FRAMES="0"
WINDOW_FRAMES_SET=0
STOP_ON_FRAMES=1
KEEP_WINESERVER=0
STRICT_PSO=0
STRICT_PSO_SET=0
PORTWATCH=0

# Configurable rendering / pacing parameters (explicit flags override --preset)
RT_OFF=0
RT_OFF_SET=0
OUTPUT_RES="3840x2160"
OUTPUT_RES_SET=0
RENDER_SCALE="0.67"
RENDER_SCALE_SET=0
CONSOLE_PROFILE="series-x"
CONSOLE_PROFILE_SET=0
FPS_LIMIT="60"
FPS_LIMIT_SET=0
MIP_DROP="0"
MIP_DROP_SET=0
SHADOW_SCALE="native"
SHADOW_SCALE_SET=0
STREAMING_BUDGET="0"
STREAMING_BUDGET_SET=0

usage() {
  cat <<EOF
Usage: $0 [options]
  --no-build               Skip rebuilding libvkback_unix.so
  --fast                   Use [profile.fast] when rebuilding libvkback_unix.so
  --preset NAME            Preset defaults: bare, series-s, series-x, max
  --data-dir PATH          Source BOXON_DATA_DIR (staged into out-dir when set)
  --save-slot SLOT         Stage only save slot SLOT (e.g. SARC0006) + Player/Settings
  --output WxH             Output resolution (1280x720, 1920x1080, 2560x1440, 3840x2160)
  --render-scale F         Render scale 0.50..1.00 (default: 0.67)
  --console PROFILE        Console profile: series-s or series-x (default: series-x)
  --fps-limit N            FPS cap (0 = uncapped, default: 60)
  --mip-drop N             Mip drop 0..2 (default: 0)
  --shadow-scale MODE      Shadow scale: native or half (default: native)
  --streaming-budget MB    Streaming budget in MB (0 = auto, default: 0)
  --world-secs N           Seconds to run after 3D world entry (default: 25)
  --settle-secs N          Seconds after world entry before input/measurement (default: 3)
  --mini-hud MODE          In-game overlay HUD: off (default), compact, detailed
  --no-hud                 Disable in-game overlay HUD (alias for --mini-hud off)
  --hud                    Enable detailed in-game overlay HUD (alias for --mini-hud detailed)
  --window-frames N        Steady frame window for percentiles (0 = all settled, default: 0)
  --no-early-exit          Wait full --world-secs even after --window-frames settled frames are captured
  --keep-wineserver        Do not kill wineserver at run end (caller must run wineserver -k on sweep exit)
  --strict-pso             Fail if any shaders translate during run (warm PSO cache required)
  --allow-cold-pso         Warn instead of failing on shader translations (overrides --portwatch)
  --portwatch              Apply release-benchmark defaults (>=55s steady, 600-frame window, 0 FPS cap, strict PSO, no HUD)
  --input-action ACTION    Input during bench window: none, accelerate, enter-and-drive, hold:<key>
  --input-replay PATH      Custom BOXON_INPUT_REPLAY JSONL file (gated at settle-secs)
  --texcheck-limit N       Max textures for shot.texcheck (default: 64, 0 = all)
  --no-texcheck            Skip shot.texcheck (faster visual/bisect runs)
  --no-shot                Skip screenshot capture & shot-presence gate (for pure perf/gpuprof runs)
  --gpuprof                Capture one serialized shot.gpuprof pass/pipeline report after settle
  --max-texcheck-diff N    Fail if non-dirty texcheck differ count exceeds N
  --golden PATH            Reference PNG for automated mean-abs-diff check
  --max-diff PCT           Max allowed mean-abs pixel diff % vs --golden (default: 5.0)
  --out-dir DIR            Output directory for logs and shots (default: /tmp/boxon-smoke-gate)
  --display-index N        Run visibly on monitor index N via SDL fullscreen (e.g. 1)
  --gamescope-backend M    Gamescope backend: headless (default), sdl, wayland
  --rt-off                 Disable ray tracing (BOXON_RT=0)
  --title PATH             Path to guest executable (or set BOXON_TITLE_EXE)
  -h, --help               Show this help
EOF
}

TITLE_EXE="${BOXON_TITLE_EXE:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-build) NO_BUILD=1; shift ;;
    --fast) FAST=1; shift ;;
    --preset) PRESET="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --save-slot) SAVE_SLOT="$2"; shift 2 ;;
    --output) OUTPUT_RES="$2"; OUTPUT_RES_SET=1; shift 2 ;;
    --render-scale) RENDER_SCALE="$2"; RENDER_SCALE_SET=1; shift 2 ;;
    --console) CONSOLE_PROFILE="$2"; CONSOLE_PROFILE_SET=1; shift 2 ;;
    --fps-limit) FPS_LIMIT="$2"; FPS_LIMIT_SET=1; shift 2 ;;
    --mip-drop) MIP_DROP="$2"; MIP_DROP_SET=1; shift 2 ;;
    --shadow-scale) SHADOW_SCALE="$2"; SHADOW_SCALE_SET=1; shift 2 ;;
    --streaming-budget) STREAMING_BUDGET="$2"; STREAMING_BUDGET_SET=1; shift 2 ;;
    --world-secs) WORLD_SECS="$2"; WORLD_SECS_SET=1; shift 2 ;;
    --settle-secs) SETTLE_SECS="$2"; SETTLE_SECS_SET=1; shift 2 ;;
    --mini-hud) MINI_HUD="$2"; MINI_HUD_SET=1; shift 2 ;;
    --no-hud) MINI_HUD="off"; MINI_HUD_SET=1; shift ;;
    --hud) MINI_HUD="detailed"; MINI_HUD_SET=1; shift ;;
    --window-frames) WINDOW_FRAMES="$2"; WINDOW_FRAMES_SET=1; shift 2 ;;
    --no-early-exit) STOP_ON_FRAMES=0; shift ;;
    --keep-wineserver) KEEP_WINESERVER=1; shift ;;
    --strict-pso) STRICT_PSO=1; STRICT_PSO_SET=1; shift ;;
    --allow-cold-pso) STRICT_PSO=0; STRICT_PSO_SET=1; shift ;;
    --portwatch) PORTWATCH=1; shift ;;
    --input-action) INPUT_ACTION="$2"; shift 2 ;;
    --input-replay) INPUT_REPLAY_PATH="$2"; shift 2 ;;
    --texcheck-limit) TEXCHECK_LIMIT="$2"; shift 2 ;;
    --no-texcheck) NO_TEXCHECK=1; shift ;;
    --no-shot) NO_SHOT=1; shift ;;
    --gpuprof) GPUPROF=1; shift ;;
    --max-texcheck-diff) MAX_TEXCHECK_DIFF="$2"; shift 2 ;;
    --golden) GOLDEN_PNG="$2"; shift 2 ;;
    --max-diff) MAX_DIFF="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --display-index) DISPLAY_INDEX="$2"; shift 2 ;;
    --gamescope-backend) GAMESCOPE_BACKEND="$2"; shift 2 ;;
    --rt-off) RT_OFF=1; RT_OFF_SET=1; shift ;;
    --title) TITLE_EXE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -n "$PRESET" ]]; then
  # Preset defaults: bare (1080p@0.50, BOXON_RT=0), series-s (1080p@0.67, BOXON_RT=1),
  # series-x (4K@0.67, BOXON_RT=1), max (4K@1.00, BOXON_RT=1).
  case "$PRESET" in
    bare)
      [[ "$CONSOLE_PROFILE_SET" -eq 0 ]] && CONSOLE_PROFILE="series-s"
      [[ "$OUTPUT_RES_SET" -eq 0 ]] && OUTPUT_RES="1920x1080"
      [[ "$RENDER_SCALE_SET" -eq 0 ]] && RENDER_SCALE="0.50"
      [[ "$RT_OFF_SET" -eq 0 ]] && RT_OFF=1
      [[ "$MIP_DROP_SET" -eq 0 ]] && MIP_DROP="2"
      [[ "$SHADOW_SCALE_SET" -eq 0 ]] && SHADOW_SCALE="half"
      [[ "$STREAMING_BUDGET_SET" -eq 0 ]] && STREAMING_BUDGET="1024"
      [[ "$FPS_LIMIT_SET" -eq 0 ]] && FPS_LIMIT="0"
      ;;
    series-s)
      [[ "$CONSOLE_PROFILE_SET" -eq 0 ]] && CONSOLE_PROFILE="series-s"
      [[ "$OUTPUT_RES_SET" -eq 0 ]] && OUTPUT_RES="1920x1080"
      [[ "$RENDER_SCALE_SET" -eq 0 ]] && RENDER_SCALE="0.67"
      [[ "$RT_OFF_SET" -eq 0 ]] && RT_OFF=0
      [[ "$MIP_DROP_SET" -eq 0 ]] && MIP_DROP="0"
      [[ "$SHADOW_SCALE_SET" -eq 0 ]] && SHADOW_SCALE="native"
      [[ "$STREAMING_BUDGET_SET" -eq 0 ]] && STREAMING_BUDGET="0"
      [[ "$FPS_LIMIT_SET" -eq 0 ]] && FPS_LIMIT="0"
      ;;
    series-x)
      [[ "$CONSOLE_PROFILE_SET" -eq 0 ]] && CONSOLE_PROFILE="series-x"
      [[ "$OUTPUT_RES_SET" -eq 0 ]] && OUTPUT_RES="3840x2160"
      [[ "$RENDER_SCALE_SET" -eq 0 ]] && RENDER_SCALE="0.67"
      [[ "$RT_OFF_SET" -eq 0 ]] && RT_OFF=0
      [[ "$MIP_DROP_SET" -eq 0 ]] && MIP_DROP="0"
      [[ "$SHADOW_SCALE_SET" -eq 0 ]] && SHADOW_SCALE="native"
      [[ "$STREAMING_BUDGET_SET" -eq 0 ]] && STREAMING_BUDGET="0"
      [[ "$FPS_LIMIT_SET" -eq 0 ]] && FPS_LIMIT="0"
      ;;
    max)
      [[ "$CONSOLE_PROFILE_SET" -eq 0 ]] && CONSOLE_PROFILE="series-x"
      [[ "$OUTPUT_RES_SET" -eq 0 ]] && OUTPUT_RES="3840x2160"
      [[ "$RENDER_SCALE_SET" -eq 0 ]] && RENDER_SCALE="1.00"
      [[ "$RT_OFF_SET" -eq 0 ]] && RT_OFF=0
      [[ "$MIP_DROP_SET" -eq 0 ]] && MIP_DROP="0"
      [[ "$SHADOW_SCALE_SET" -eq 0 ]] && SHADOW_SCALE="native"
      [[ "$STREAMING_BUDGET_SET" -eq 0 ]] && STREAMING_BUDGET="0"
      [[ "$FPS_LIMIT_SET" -eq 0 ]] && FPS_LIMIT="0"
      ;;
    *)
      echo "[smoke-gate] ERROR: unknown --preset '$PRESET' (expected bare, series-s, series-x, max)" >&2
      exit 2
      ;;
  esac
fi

if [[ "$PORTWATCH" -eq 1 ]]; then
  [[ "$SETTLE_SECS_SET" -eq 0 ]] && SETTLE_SECS="24"
  [[ "$WORLD_SECS_SET" -eq 0 ]] && WORLD_SECS="$((SETTLE_SECS + 56))"
  [[ "$FPS_LIMIT_SET" -eq 0 ]] && FPS_LIMIT="0"
  [[ "$WINDOW_FRAMES_SET" -eq 0 ]] && WINDOW_FRAMES="600"
  [[ "$STRICT_PSO_SET" -eq 0 ]] && STRICT_PSO=1
  [[ "$MINI_HUD_SET" -eq 0 ]] && MINI_HUD="off"
fi

case "$MINI_HUD" in
  off|compact|detailed) ;;
  *)
    echo "[smoke-gate] ERROR: invalid --mini-hud '$MINI_HUD' (expected off, compact, or detailed)" >&2
    exit 2
    ;;
esac

case "$OUTPUT_RES" in
  1280x720|1920x1080|2560x1440|3840x2160)
    OUT_W="${OUTPUT_RES%x*}"
    OUT_H="${OUTPUT_RES#*x}"
    ;;
  *)
    echo "[smoke-gate] ERROR: invalid --output '$OUTPUT_RES' (expected 1280x720, 1920x1080, 2560x1440, or 3840x2160)" >&2
    exit 2
    ;;
esac

case "$CONSOLE_PROFILE" in
  series-s|series-x) ;;
  *)
    echo "[smoke-gate] ERROR: invalid --console '$CONSOLE_PROFILE' (expected series-s or series-x)" >&2
    exit 2
    ;;
esac

INPUT_KEY=""
INPUT_VK=""
ENTER_VEHICLE_FIRST=0
case "$INPUT_ACTION" in
  none|"")
    INPUT_ACTION="none"
    ;;
  accelerate)
    INPUT_KEY="c"
    INPUT_VK=67
    ;;
  enter-and-drive)
    INPUT_KEY="c"
    INPUT_VK=67
    ENTER_VEHICLE_FIRST=1
    ;;
  hold:*)
    INPUT_KEY="${INPUT_ACTION#hold:}"
    if [[ -z "$INPUT_KEY" ]]; then
      echo "[smoke-gate] ERROR: --input-action hold:<key> requires a key name" >&2
      exit 2
    fi
    INPUT_VK="$(python3 - "$INPUT_KEY" <<'PY'
import sys
k = sys.argv[1]
named = {"enter": 0x0D, "esc": 0x1B, "tab": 0x09, "back": 0x08, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27}
if k.lower() in named:
    print(named[k.lower()])
elif len(k) == 1 and k.isascii() and k.isalnum():
    print(ord(k.upper()))
else:
    sys.exit(1)
PY
)" || {
      echo "[smoke-gate] ERROR: unsupported hold key '$INPUT_KEY' (expected ASCII alphanumeric or Enter/Esc/Tab/Back/Up/Down/Left/Right)" >&2
      exit 2
    }
    ;;
  *)
    echo "[smoke-gate] ERROR: invalid --input-action '$INPUT_ACTION' (expected none, accelerate, enter-and-drive, or hold:<key>)" >&2
    exit 2
    ;;
esac

if [[ -z "$GAMESCOPE_BACKEND" ]]; then
  if [[ -n "$DISPLAY_INDEX" ]]; then
    GAMESCOPE_BACKEND="sdl"
  else
    GAMESCOPE_BACKEND="headless"
  fi
fi

case "$GAMESCOPE_BACKEND" in
  headless|sdl|wayland) ;;
  *)
    echo "[smoke-gate] ERROR: invalid --gamescope-backend '$GAMESCOPE_BACKEND' (expected headless, sdl, or wayland)" >&2
    exit 2
    ;;
esac

if [[ -n "$INPUT_REPLAY_PATH" && ! -f "$INPUT_REPLAY_PATH" ]]; then
  echo "[smoke-gate] ERROR: --input-replay file not found: $INPUT_REPLAY_PATH" >&2
  exit 2
fi

if [[ -n "$GOLDEN_PNG" && ! -f "$GOLDEN_PNG" ]]; then
  echo "[smoke-gate] ERROR: --golden file not found: $GOLDEN_PNG" >&2
  exit 2
fi

if [[ -z "$TITLE_EXE" && -f "$HOME/.config/boxon/boxon-gui.toml" ]]; then
  LIB_ROOT="$(sed -n 's/^library_root = "\(.*\)"/\1/p' "$HOME/.config/boxon/boxon-gui.toml" | head -1 || true)"
  if [[ -n "$LIB_ROOT" && -d "$LIB_ROOT" ]]; then
    CANDIDATE="$(find -L "$LIB_ROOT" -maxdepth 1 -type f -name '*.exe' ! -iname '*crash*' -printf '%s %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2- || true)"
    if [[ -n "$CANDIDATE" ]]; then
      TITLE_EXE="Z:${CANDIDATE//\//\\}"
    fi
  fi
fi

if [[ -z "$TITLE_EXE" ]]; then
  echo "[smoke-gate] ERROR: no title executable found. Pass --title PATH or set BOXON_TITLE_EXE." >&2
  exit 2
fi

if [[ "$NO_BUILD" -eq 0 ]]; then
  BUILD_ARGS=(--vkback-only)
  [[ "$FAST" -eq 1 ]] && BUILD_ARGS+=(--fast)
  "$SCRIPT_DIR/build-boxon-vulkan.sh" "${BUILD_ARGS[@]}"
fi

LIVE_DIR="$OUT_DIR/live"
mkdir -p "$LIVE_DIR" "$OUT_DIR"
rm -f "$LIVE_DIR/vk.log" "$LIVE_DIR/portwatch-frametimes.csv" "$LIVE_DIR/shot"* "$LIVE_DIR/texcheck-"*
rm -rf "$OUT_DIR/vk.log" "$OUT_DIR/proton.log" "$OUT_DIR/gamescope.log" "$OUT_DIR/portwatch-frametimes.csv" \
  "$OUT_DIR/shot"* "$OUT_DIR/texcheck-"* "$OUT_DIR/.done" "$OUT_DIR/.world_line" "$OUT_DIR/.measure_start_sec" \
  "$OUT_DIR/summary.json" "$OUT_DIR/staged-data" "$OUT_DIR/input-replay.jsonl" "$OUT_DIR/replay.gate"

EFFECTIVE_DATA_DIR="${DATA_DIR:-$HOME/.local/share/boxon/saves}"
if [[ -n "$DATA_DIR" || -n "$SAVE_SLOT" ]]; then
  if [[ ! -d "$EFFECTIVE_DATA_DIR" ]]; then
    echo "[smoke-gate] ERROR: data directory not found: $EFFECTIVE_DATA_DIR" >&2
    exit 2
  fi
  STAGED_DATA="$OUT_DIR/staged-data"
  mkdir -p "$STAGED_DATA"
  cp -a "$EFFECTIVE_DATA_DIR"/. "$STAGED_DATA"/
  rm -rf "$STAGED_DATA"/*/settings.ini "$STAGED_DATA"/*/menu_style.ini "$STAGED_DATA"/*/crashes.log "$STAGED_DATA"/*/temp
  if [[ -n "$SAVE_SLOT" ]]; then
    python3 - "$STAGED_DATA" "$SAVE_SLOT" <<'PY'
import glob, os, shutil, sys

staged_data, save_slot = sys.argv[1:3]
save_roots = glob.glob(os.path.join(staged_data, "*", "saves", "*", "*"))
if not save_roots:
    print(f"[smoke-gate] ERROR: no saves directory found under {staged_data}", file=sys.stderr)
    sys.exit(2)

found = False
for root in save_roots:
    if not os.path.isdir(root):
        continue
    for entry in os.listdir(root):
        full = os.path.join(root, entry)
        if not os.path.isdir(full):
            continue
        if entry.startswith(save_slot + "~") or entry == save_slot:
            found = True
        elif entry.startswith("SARC"):
            shutil.rmtree(full)

if not found:
    print(f"[smoke-gate] ERROR: save slot '{save_slot}' not found under {staged_data}", file=sys.stderr)
    sys.exit(2)
PY
  fi
  EFFECTIVE_DATA_DIR="$STAGED_DATA"
fi

LOCK_FILE="/tmp/boxon-smoke-gate.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[smoke-gate] Waiting for existing smoke-gate run ($LOCK_FILE)..."
  flock -w 600 9 || {
    echo "[smoke-gate] ERROR: timed out waiting for $LOCK_FILE" >&2
    exit 1
  }
fi

OVERLAY_CONF="$HOME/.config/boxon/overlay.conf"
OVERLAY_BAK=""
if [[ -f "$OVERLAY_CONF" ]]; then
  OVERLAY_BAK="$(mktemp)"
  cp -f "$OVERLAY_CONF" "$OVERLAY_BAK"
fi
restore_overlay() {
  if [[ "${KEEP_WINESERVER}" -eq 0 ]]; then
    local run_prefix="${WINEPREFIX:-${STEAM_COMPAT_DATA_PATH:-$HOME/.local/share/victory-proton-custom}/pfx}"
    WINEPREFIX="$run_prefix" "$HOME/.local/share/victory-proton/proton-custom/files/bin/wineserver" -k 2>/dev/null || true
  fi
  if [[ -n "$OVERLAY_BAK" && -f "$OVERLAY_BAK" ]]; then
    mv -f "$OVERLAY_BAK" "$OVERLAY_CONF"
  fi
}

RT_BOOL="true"
RT_ENV="1"
if [[ "$RT_OFF" -eq 1 ]]; then
  RT_BOOL="false"
  RT_ENV="0"
fi

mkdir -p "$(dirname "$OVERLAY_CONF")"
cat > "$OVERLAY_CONF" <<EOF
# Boxon in-game overlay configuration
present_mode = mailbox
aniso = off
mip_lod_bias = 0.00
sharpen = off
refresh_mb = 128
mini_hud = ${MINI_HUD}
render_scale = ${RENDER_SCALE}
output_resolution = ${OUTPUT_RES}
console_profile = ${CONSOLE_PROFILE}
fps_limit = ${FPS_LIMIT}
mip_drop = ${MIP_DROP}
streaming_budget_mb = ${STREAMING_BUDGET}
shadow_scale = ${SHADOW_SCALE}
rt_enabled = ${RT_BOOL}
EOF

PROTON="$HOME/.local/share/victory-proton/proton-custom/proton"
BIN_DIR="${BOXON_BIN_DIR:-$HOME/.cache/boxon-vulkan/bin}"
EXE="$BIN_DIR/boxon-release.exe"

export BOXON_BACKEND="vulkan"
export BOXON_CONSOLE="$CONSOLE_PROFILE"
export BOXON_FPS_LIMIT="$FPS_LIMIT"
export BOXON_RENDER_SCALE="$RENDER_SCALE"
export VKB_PRESENT_MODE="mailbox"
export BOXON_OUTPUT="$OUTPUT_RES"
if [[ "$FPS_LIMIT" == "0" ]]; then
  export BOXON_FRAME_INTERVAL_MS="0"
else
  export BOXON_FRAME_INTERVAL_MS="$(python3 -c "print(f'{1000.0 / float($FPS_LIMIT):.3f}')")"
fi
export VKB_LIVE_LOG="$LIVE_DIR/vk.log"
if [[ "${VKB_STATS:-0}" == "1" ]]; then
  export VKB_STATS="1"
else
  unset VKB_STATS
fi
export VKB_MARKS="${VKB_MARKS:-0}"
export VKB_LIVE_SHOT="$LIVE_DIR/shot"
export VKB_TEXCHECK_LIMIT="$TEXCHECK_LIMIT"
export BOXON_RT="$RT_ENV"
export VKB_PORTWATCH_CSV="$LIVE_DIR/portwatch-frametimes.csv"
export BOXON_WINDOW_MODE="borderless"
export BOXON_DATA_DIR="$EFFECTIVE_DATA_DIR"
export STEAM_COMPAT_DATA_PATH="$HOME/.local/share/victory-proton-custom"
export STEAM_COMPAT_CLIENT_INSTALL_PATH="$HOME/.local/share/victory-proton"
export PROTON_NO_PROTONFIXES="${PROTON_NO_PROTONFIXES:-1}"
export PROTONFIXES_DISABLE="${PROTONFIXES_DISABLE:-1}"
export PROTON_FSR4_UPGRADE="${PROTON_FSR4_UPGRADE:-0}"
export WINE_UPSCALER_REPLACE="${WINE_UPSCALER_REPLACE:-0}"
export SteamAppId="0"
export BOXON_VKBACK="2"
export UMEM_LAZY_UNBIND="0"
export BOXON_UMEM_SO="$BIN_DIR/libvkback_unix.so"

REPLAY_FILE=""
REPLAY_GATE="$OUT_DIR/replay.gate"
if [[ -n "$INPUT_REPLAY_PATH" ]]; then
  REPLAY_FILE="$INPUT_REPLAY_PATH"
elif [[ "$INPUT_ACTION" == "accelerate" ]]; then
  REPLAY_FILE="$OUT_DIR/input-replay.jsonl"
  cat > "$REPLAY_FILE" <<EOF
{"t_ms":0,"keys":[{"sc":0,"cp":0,"vk":67,"dk":false}]}
{"t_ms":180000,"keys":[{"sc":0,"cp":0,"vk":67,"dk":false}]}
EOF
elif [[ "$INPUT_ACTION" == "enter-and-drive" ]]; then
  REPLAY_FILE="$OUT_DIR/input-replay.jsonl"
  cat > "$REPLAY_FILE" <<EOF
{"t_ms":0,"keys":[{"sc":0,"cp":0,"vk":89,"dk":false}]}
{"t_ms":400,"keys":[]}
{"t_ms":4500,"keys":[{"sc":0,"cp":0,"vk":67,"dk":false}]}
{"t_ms":180000,"keys":[{"sc":0,"cp":0,"vk":67,"dk":false}]}
EOF
elif [[ "$INPUT_ACTION" == hold:* ]]; then
  REPLAY_FILE="$OUT_DIR/input-replay.jsonl"
  cat > "$REPLAY_FILE" <<EOF
{"t_ms":0,"keys":[{"sc":0,"cp":0,"vk":${INPUT_VK},"dk":false}]}
{"t_ms":180000,"keys":[{"sc":0,"cp":0,"vk":${INPUT_VK},"dk":false}]}
EOF
fi

if [[ -n "$REPLAY_FILE" ]]; then
  export BOXON_INPUT_REPLAY="$REPLAY_FILE"
  export BOXON_INPUT_REPLAY_GATE="$REPLAY_GATE"
  export BOXON_INPUT_MENU_SKIP="1"
fi

INNER_SCRIPT="$OUT_DIR/inner.sh"
cat > "$INNER_SCRIPT" <<INNER
#!/usr/bin/env bash
set -euo pipefail
echo "[smoke-gate] gamescope backend=${GAMESCOPE_BACKEND} display_index=${DISPLAY_INDEX:-headless} DISPLAY=\$DISPLAY output=${OUTPUT_RES} scale=${RENDER_SCALE} fps_limit=${FPS_LIMIT} console=${CONSOLE_PROFILE} rt=${RT_BOOL} slot=${SAVE_SLOT:-default} input=${INPUT_ACTION} world_secs=${WORLD_SECS}"
"$PROTON" runinprefix "$EXE" run --execute --console "$CONSOLE_PROFILE" "$TITLE_EXE" >"$OUT_DIR/proton.log" 2>&1 &
PID=\$!
cleanup() {
  if kill -0 "\$PID" 2>/dev/null; then
    kill -TERM "\$PID" 2>/dev/null || true
    sleep 2
    kill -KILL "\$PID" 2>/dev/null || true
  fi
  if [[ "${KEEP_WINESERVER}" -eq 0 ]]; then
    WINEPREFIX="\${WINEPREFIX:-\${STEAM_COMPAT_DATA_PATH}/pfx}" "$HOME/.local/share/victory-proton/proton-custom/files/bin/wineserver" -k 2>/dev/null || true
  fi
  cp -f "$LIVE_DIR/vk.log" "$OUT_DIR/vk.log" 2>/dev/null || true
  cp -f "$LIVE_DIR/portwatch-frametimes.csv" "$OUT_DIR/portwatch-frametimes.csv" 2>/dev/null || true
  cp -f "$LIVE_DIR"/shot*.ppm "$OUT_DIR/" 2>/dev/null || true
  cp -f "$LIVE_DIR"/shot*.png "$OUT_DIR/" 2>/dev/null || true
  cp -f "$LIVE_DIR"/texcheck-*.bin "$OUT_DIR/" 2>/dev/null || true
  touch "$OUT_DIR/.done"
}
trap cleanup EXIT

request_shot() {
  echo 1 > "$LIVE_DIR/shot.req"
  for _ in \$(seq 1 20); do
    [[ ! -f "$LIVE_DIR/shot.req" ]] && break
    sleep 0.5
  done
}

WORLD_ENTERED_TS=0
SETTLED=0
SETTLE_CSV_LINES=0
LAST_PRESS_TS=0
SHOT_DONE=0
TEXCHECK_SENT_TS=0
START_TS=\$(date +%s)
CSV_START_TS=0
while kill -0 "\$PID" 2>/dev/null; do
  NOW=\$(date +%s)
  ELAPSED=\$((NOW - START_TS))
  if [[ "\$CSV_START_TS" -eq 0 && -f "$VKB_PORTWATCH_CSV" ]]; then
    CSV_START_TS=\$NOW
  fi
  if [[ "\$WORLD_ENTERED_TS" -eq 0 && -f "$VKB_LIVE_LOG" ]]; then
    if grep -qE 'pipelines built [3456][0-9]{3}' "$VKB_LIVE_LOG"; then
      WORLD_ENTERED_TS=\$NOW
      wc -l < "$VKB_LIVE_LOG" > "$OUT_DIR/.world_line"
      echo "[smoke-gate] Entered 3D world after \${ELAPSED}s"
    elif [[ "\$ELAPSED" -ge 15 && \$((NOW - LAST_PRESS_TS)) -ge 3 && "\$ELAPSED" -le 90 ]]; then
      if [[ -z "${REPLAY_FILE}" ]]; then
        xdotool key Return || true
        echo "[smoke-gate] Sent Enter on \$DISPLAY at \${ELAPSED}s"
      fi
      LAST_PRESS_TS=\$NOW
    elif [[ "\$ELAPSED" -gt 90 ]]; then
      echo "[smoke-gate] Timed out waiting to enter world after \${ELAPSED}s" >&2
      exit 1
    fi
  elif [[ "\$WORLD_ENTERED_TS" -gt 0 ]]; then
    WORLD_ELAPSED=\$((NOW - WORLD_ENTERED_TS))
    if [[ "\$SETTLED" -eq 0 && "\$WORLD_ELAPSED" -ge "${SETTLE_SECS}" ]]; then
      SETTLED=1
      BASE_TS=\$CSV_START_TS
      [[ "\$BASE_TS" -eq 0 ]] && BASE_TS=\$START_TS
      if [[ -n "${REPLAY_FILE}" ]]; then
        request_shot
        echo "[smoke-gate] Captured pre-action screenshot at world+\${WORLD_ELAPSED}s"
        touch "${REPLAY_GATE}"
        echo "[smoke-gate] Opened input replay gate (${INPUT_ACTION}) at world+\${WORLD_ELAPSED}s"
        if [[ "${ENTER_VEHICLE_FIRST}" -eq 1 ]]; then
          sleep 5
        fi
      fi
      LAST_CSV_T=""
      if [[ -f "$VKB_PORTWATCH_CSV" ]]; then
        SETTLE_CSV_LINES=\$(wc -l < "$VKB_PORTWATCH_CSV" 2>/dev/null || echo 0)
        LAST_CSV_T=\$(tail -n 1 "$VKB_PORTWATCH_CSV" 2>/dev/null | cut -d',' -f1 || true)
      fi
      if [[ "\$LAST_CSV_T" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
        echo "\$LAST_CSV_T" > "$OUT_DIR/.measure_start_sec"
      else
        echo \$((\$(date +%s) - BASE_TS)) > "$OUT_DIR/.measure_start_sec"
      fi
    fi
    READY_TO_SHOT=0
    if [[ "\$WORLD_ELAPSED" -ge "${WORLD_SECS}" ]]; then
      READY_TO_SHOT=1
    elif [[ "\$SETTLED" -eq 1 && "${STOP_ON_FRAMES}" -eq 1 && "${WINDOW_FRAMES}" -gt 0 && -f "$VKB_PORTWATCH_CSV" ]]; then
      CUR_CSV_LINES=\$(wc -l < "$VKB_PORTWATCH_CSV" 2>/dev/null || echo 0)
      SETTLED_FRAMES=\$((CUR_CSV_LINES - SETTLE_CSV_LINES))
      if [[ "\$SETTLED_FRAMES" -ge \$((${WINDOW_FRAMES} + 15)) ]]; then
        READY_TO_SHOT=1
        echo "[smoke-gate] Reached \${SETTLED_FRAMES} settled frames (>= ${WINDOW_FRAMES}+15) at world+\${WORLD_ELAPSED}s; early exit"
      fi
    fi
    if [[ "\$READY_TO_SHOT" -eq 1 && "\$SHOT_DONE" -eq 0 ]]; then
      if [[ "${GPUPROF}" -eq 1 ]]; then
        rm -f "$LIVE_DIR/shot.gpuprof"
        touch "$LIVE_DIR/shot.gpuprof"
        echo "[smoke-gate] Triggered shot.gpuprof at world+\${WORLD_ELAPSED}s"
        for _ in \$(seq 1 40); do
          [[ ! -f "$LIVE_DIR/shot.gpuprof" ]] && break
          sleep 0.25
        done
      fi
      if [[ "${NO_SHOT}" -eq 1 ]]; then
        SHOT_DONE=1
        echo "[smoke-gate] Skipping screenshot (--no-shot) at world+\${WORLD_ELAPSED}s"
      else
        request_shot
        SHOT_DONE=1
        echo "[smoke-gate] Requested screenshot at world+\${WORLD_ELAPSED}s"
      fi
      if [[ "${NO_TEXCHECK}" -eq 1 ]]; then
        echo "[smoke-gate] Capture complete (--no-texcheck), stopping cleanly"
        break
      fi
      touch "$LIVE_DIR/shot.texcheck"
      TEXCHECK_SENT_TS=\$(date +%s)
      echo "[smoke-gate] Triggered shot.texcheck"
    fi
    if [[ "\$TEXCHECK_SENT_TS" -gt 0 ]]; then
      TC_WAIT=\$((NOW - TEXCHECK_SENT_TS))
      TC_TIMEOUT=15
      [[ "${TEXCHECK_LIMIT}" -eq 0 ]] && TC_TIMEOUT=120
      if grep -qE 'texcheck: .* textures shown' "$VKB_LIVE_LOG" 2>/dev/null; then
        echo "[smoke-gate] texcheck completed in \${TC_WAIT}s, stopping cleanly"
        break
      elif [[ "\$TC_WAIT" -ge "\$TC_TIMEOUT" ]]; then
        echo "[smoke-gate] Warning: texcheck timed out after \${TC_TIMEOUT}s, stopping" >&2
        break
      fi
    fi
  fi
  sleep 1
done
cleanup
trap - EXIT
INNER
chmod +x "$INNER_SCRIPT"

trap restore_overlay EXIT INT TERM
GS_ARGS=(--backend "$GAMESCOPE_BACKEND")
if [[ -n "$DISPLAY_INDEX" ]]; then
  GS_ARGS+=(--display-index "$DISPLAY_INDEX" -f)
fi
if [[ "$GAMESCOPE_BACKEND" == "sdl" ]]; then
  SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-x11}" gamescope "${GS_ARGS[@]}" -w "$OUT_W" -h "$OUT_H" -W "$OUT_W" -H "$OUT_H" -r 60 -- "$INNER_SCRIPT" 2>"$OUT_DIR/gamescope.log" &
else
  gamescope "${GS_ARGS[@]}" -w "$OUT_W" -h "$OUT_H" -W "$OUT_W" -H "$OUT_H" -r 60 -- "$INNER_SCRIPT" 2>"$OUT_DIR/gamescope.log" &
fi
GS_PID=$!
while kill -0 "$GS_PID" 2>/dev/null; do
  if [[ -f "$OUT_DIR/.done" ]]; then
    sleep 1
    kill -TERM "$GS_PID" 2>/dev/null || true
    sleep 1
    kill -KILL "$GS_PID" 2>/dev/null || true
    break
  fi
  sleep 1
done
wait "$GS_PID" 2>/dev/null || true

if [[ ! -s "$OUT_DIR/vk.log" ]]; then
  echo "[smoke-gate] FAIL: vk.log is missing or empty" >&2
  exit 1
fi

for ppm in "$OUT_DIR"/shot-*.ppm; do
  [[ -e "$ppm" ]] || continue
  png="${ppm%.ppm}.png"
  if python3 -c "from PIL import Image; Image.open('$ppm').save('$png')" 2>/dev/null; then
    :
  elif command -v ffmpeg >/dev/null 2>&1; then
    ffmpeg -y -loglevel error -i "$ppm" "$png"
  fi
done

python3 - "$OUT_DIR" "$NO_TEXCHECK" "$NO_SHOT" "$MAX_TEXCHECK_DIFF" "$GOLDEN_PNG" "$MAX_DIFF" \
  "$OUTPUT_RES" "$RENDER_SCALE" "$CONSOLE_PROFILE" "$FPS_LIMIT" "$RT_BOOL" \
  "${SAVE_SLOT:-}" "$INPUT_ACTION" "$WORLD_SECS" "$PRESET" "$WINDOW_FRAMES" "$STRICT_PSO" "$MINI_HUD" <<'PY'
import csv, glob, json, math, os, re, statistics, sys

(
    out_dir, no_texcheck, no_shot, max_tc_diff_s, golden_png, max_diff_s,
    output_res, render_scale, console_profile, fps_limit, rt_bool,
    save_slot, input_action, world_secs, preset, window_frames_s, strict_pso, mini_hud
) = sys.argv[1:19]
window_frames = int(window_frames_s)

vk_log = os.path.join(out_dir, "vk.log")
proton_log = os.path.join(out_dir, "proton.log")
csv_path = os.path.join(out_dir, "portwatch-frametimes.csv")
world_line_file = os.path.join(out_dir, ".world_line")
measure_file = os.path.join(out_dir, ".measure_start_sec")
world_line = int(open(world_line_file).read().strip()) if os.path.exists(world_line_file) else 0
measure_start_sec = float(open(measure_file).read().strip()) if os.path.exists(measure_file) else None

lines = open(vk_log, errors="replace").readlines()
world_lines = lines[world_line:] if world_line < len(lines) else lines

fps_vals = []
dropped_max = 0
unresolved_max = 0
translated_max = 0
texcheck_lines = []

for line in world_lines:
    m = re.search(r"vkback live:\s+([0-9.]+)\s+fps\b", line)
    if m:
        fps_vals.append(float(m.group(1)))

for line in lines:
    m_drop = re.search(r"lists run \d+ dropped (\d+)", line)
    if m_drop:
        dropped_max = max(dropped_max, int(m_drop.group(1)))
    m_unres = re.search(r"targets unresolved (\d+)", line)
    if m_unres:
        unresolved_max = max(unresolved_max, int(m_unres.group(1)))
    m_tr = re.search(r"(\d+) shaders translated in this run", line)
    if m_tr:
        translated_max = max(translated_max, int(m_tr.group(1)))
    if line.startswith("texcheck:"):
        texcheck_lines.append(line.strip())

texcheck_differ = None
texcheck_dirty = None
for tl in texcheck_lines:
    m_tc = re.search(r"differ (\d+) \(not dirty\) \+ (\d+) \(dirty", tl)
    if m_tc:
        texcheck_differ = int(m_tc.group(1))
        texcheck_dirty = int(m_tc.group(2))

fault_hits = []
for path in (vk_log, proton_log):
    if os.path.exists(path):
        for i, line in enumerate(open(path, errors="replace"), 1):
            if re.search(r"GPUVM fault|VK_ERROR_DEVICE_LOST|device lost", line, re.I):
                fault_hits.append(f"{os.path.basename(path)}:{i}: {line.strip()}")

# Parse portwatch-frametimes.csv over steady-state benchmark window
csv_rows = []
if os.path.exists(csv_path):
    with open(csv_path, newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                t = float(row["TimeInSeconds"])
                ms = float(row["MsBetweenPresents"])
            except (KeyError, TypeError, ValueError):
                continue
            if ms > 0.0:
                csv_rows.append((t, ms))

window_ms = []
if csv_rows:
    if measure_start_sec is not None:
        window_ms = [ms for t, ms in csv_rows if t >= measure_start_sec]
    if not window_ms:
        cut = int(len(csv_rows) * 0.4)
        window_ms = [ms for _, ms in csv_rows[cut:]]

settled_frames_total = len(window_ms)
steady_secs = (csv_rows[-1][0] - measure_start_sec) if (csv_rows and measure_start_sec is not None) else 0.0
if window_frames > 0 and len(window_ms) > window_frames:
    window_ms = window_ms[-window_frames:]

def percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)

frames_count = len(window_ms)
if frames_count > 0:
    sorted_ms = sorted(window_ms)
    mean_ms = statistics.mean(window_ms)
    p50_ms = percentile(sorted_ms, 50.0)
    p95_ms = percentile(sorted_ms, 95.0)
    p99_ms = percentile(sorted_ms, 99.0)
    slow_n = max(1, math.ceil(frames_count * 0.01))
    low1_ms = statistics.mean(sorted_ms[-slow_n:])
    csv_mean_fps = 1000.0 / mean_ms
    p50_fps = 1000.0 / p50_ms
    low1_fps = 1000.0 / low1_ms
else:
    mean_ms = p50_ms = p95_ms = p99_ms = low1_ms = 0.0
    csv_mean_fps = p50_fps = low1_fps = 0.0

log_mean_fps = statistics.mean(fps_vals) if fps_vals else 0.0
pngs = sorted(glob.glob(os.path.join(out_dir, "shot-*.png")))
ppms = sorted(glob.glob(os.path.join(out_dir, "shot-*.ppm")))

tc_extra = f" texcheck_differ={texcheck_differ} texcheck_dirty={texcheck_dirty}" if texcheck_differ is not None else ""
print(f"[smoke-gate] mean_fps={log_mean_fps:.1f} (samples={len(fps_vals)}) dropped={dropped_max} unresolved={unresolved_max} translated={translated_max} faults={len(fault_hits)}{tc_extra}")
if frames_count > 0:
    print(f"[smoke-gate] frametimes: frames={frames_count} mean={csv_mean_fps:.1f}fps p50={p50_fps:.1f}fps 1%low={low1_fps:.1f}fps p95={p95_ms:.2f}ms p99={p99_ms:.2f}ms")
if translated_max > 0:
    print(f"[smoke-gate] WARNING: {translated_max} shaders translated in this run (shader cache miss/cold)", file=sys.stderr)
for tl in texcheck_lines:
    print(f"[smoke-gate] {tl}")
for shot in (pngs or ppms):
    print(f"[smoke-gate] shot: {shot}")

failed = False
if world_line == 0:
    print("[smoke-gate] FAIL: never detected 3D world entry", file=sys.stderr)
    failed = True
if dropped_max > 0:
    print(f"[smoke-gate] FAIL: dropped lists = {dropped_max}", file=sys.stderr)
    failed = True
if unresolved_max > 0:
    print(f"[smoke-gate] FAIL: unresolved targets = {unresolved_max}", file=sys.stderr)
    failed = True
if fault_hits:
    print("[smoke-gate] FAIL: device loss / GPUVM fault detected:", file=sys.stderr)
    for h in fault_hits[:5]:
        print(f"  {h}", file=sys.stderr)
    failed = True
if no_shot == "0" and not (pngs or ppms):
    print("[smoke-gate] FAIL: no screenshot captured", file=sys.stderr)
    failed = True
if no_texcheck == "0" and not any("textures shown" in t for t in texcheck_lines):
    print("[smoke-gate] FAIL: texcheck summary missing from vk.log", file=sys.stderr)
    failed = True
if max_tc_diff_s and texcheck_differ is not None and texcheck_differ > int(max_tc_diff_s):
    print(f"[smoke-gate] FAIL: texcheck non-dirty differ = {texcheck_differ} > max {max_tc_diff_s}", file=sys.stderr)
    failed = True
if strict_pso == "1" and translated_max > 0:
    print(f"[smoke-gate] FAIL: {translated_max} shaders translated (warm PSO cache required; pass --allow-cold-pso to override)", file=sys.stderr)
    failed = True

golden_mad_pct = None
if golden_png and pngs:
    from PIL import Image, ImageChops
    shot_img = Image.open(pngs[-1]).convert("RGB")
    ref_img = Image.open(golden_png).convert("RGB")
    if ref_img.size != shot_img.size:
        resample = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
        ref_img = ref_img.resize(shot_img.size, resample)
    hist = ImageChops.difference(shot_img, ref_img).histogram()
    w, h = shot_img.size
    golden_mad_pct = (sum(hist[i] * (i % 256) for i in range(len(hist))) / (w * h * 3 * 255.0)) * 100.0
    max_diff = float(max_diff_s)
    print(f"[smoke-gate] golden_mad_pct={golden_mad_pct:.2f}% (max={max_diff:.2f}%, ref={golden_png})")
    if golden_mad_pct > max_diff:
        print(f"[smoke-gate] FAIL: golden diff {golden_mad_pct:.2f}% > max {max_diff:.2f}%", file=sys.stderr)
        failed = True

summary = {
    "config": {
        "preset": preset or None,
        "output": output_res,
        "render_scale": float(render_scale),
        "console": console_profile,
        "fps_limit": int(fps_limit),
        "rt_enabled": rt_bool == "true",
        "save_slot": save_slot or None,
        "input_action": input_action,
        "world_secs": int(world_secs),
        "mini_hud": mini_hud,
        "window_frames": window_frames,
        "strict_pso": strict_pso == "1",
    },
    "metrics": {
        "frames": frames_count,
        "settled_frames_total": settled_frames_total,
        "steady_secs": round(steady_secs, 2),
        "mean_fps": round(csv_mean_fps, 2),
        "p50_fps": round(p50_fps, 2),
        "low1_fps": round(low1_fps, 2),
        "p95_ms": round(p95_ms, 3),
        "p99_ms": round(p99_ms, 3),
        "log_mean_fps": round(log_mean_fps, 2),
        "dropped": dropped_max,
        "unresolved": unresolved_max,
        "translated": translated_max,
        "faults": len(fault_hits),
        "texcheck_differ": texcheck_differ,
        "texcheck_dirty": texcheck_dirty,
        "golden_mad_pct": round(golden_mad_pct, 3) if golden_mad_pct is not None else None,
        "shots": pngs or ppms,
        "passed": not failed,
    },
}
with open(os.path.join(out_dir, "summary.json"), "w") as sf:
    json.dump(summary, sf, indent=2)
    sf.write("\n")

sys.exit(1 if failed else 0)
PY
