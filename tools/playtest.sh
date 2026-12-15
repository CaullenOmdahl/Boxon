#!/usr/bin/env bash
# A person playing, recorded for greenfield/tools/frec/frames.py: smoke-gate.sh's preset and
# environment (tools/run-env.sh) in a fullscreen gamescope window, with no input replay, no menu
# skip, no screenshot, texcheck or gpuprof (nothing that drains or serializes a queue) and no time
# limit. The run ends when the title exits, its window is closed, or Ctrl-C in this terminal.
#
# Usage: tools/playtest.sh --preset series-x|series-s|whiskey|bare [options]; --help lists them.
#
# Run directory: ~/.cache/boxon-vulkan/playtest/<YYYYMMDD-HHMMSS>-<preset>/
#   lat.txt (VKB_LAT), autorun.txt (world clock), vk.log, portwatch.csv, sched.txt (schedsamp.py),
#   maps.txt and, where perf is installed, perf.data (perfrun.sh), boxon.exe (the binary that ran),
#   log.txt (the samplers stop at its EXIT line), proton.log, gamescope.log, warm.log.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=tools/run-env.sh
. "$SCRIPT_DIR/run-env.sh"
# shellcheck source=tools/lib/gpu-lock.sh
. "$SCRIPT_DIR/lib/gpu-lock.sh"

PRESET=""
OUTPUT_OVERRIDE=""
DATA_DIR="${BOXON_DATA_DIR:-$HOME/.local/share/boxon/saves}"
TITLE_EXE="${BOXON_TITLE_EXE:-}"
MINI_HUD="off"
GAMESCOPE_BACKEND="sdl"
DISPLAY_INDEX=""
WARM=1
OUT_ROOT="$HOME/.cache/boxon-vulkan/playtest"

usage() {
  cat <<EOF
Usage: $0 --preset series-x|series-s|whiskey|bare [options]
  --preset NAME          series-x (4K@0.67), series-s (1080p@0.67), whiskey (non-1:1 max-FPS 960x544), bare (1080p@0.50, RT off)
  --output WxH           Override output resolution (e.g. 2560x1440, 1920x1080)
  --data-dir PATH        Saves to play with, written to as you play (default: $DATA_DIR)
  --title PATH           Path to the guest executable (default: BOXON_TITLE_EXE, else the launcher's library)
  --mini-hud MODE        In-game HUD: off (default), compact, detailed
  --display-index N      Monitor to use
  --gamescope-backend M  sdl (default), wayland, headless
  --no-warm              Skip the shader-cache warm before launch
  --out-root DIR         Where run directories go (default: $OUT_ROOT)
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --output) OUTPUT_OVERRIDE="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --title) TITLE_EXE="$2"; shift 2 ;;
    --mini-hud) MINI_HUD="$2"; shift 2 ;;
    --display-index) DISPLAY_INDEX="$2"; shift 2 ;;
    --gamescope-backend) GAMESCOPE_BACKEND="$2"; shift 2 ;;
    --no-warm) WARM=0; shift ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

die() { echo "[playtest] ERROR: $*" >&2; exit 2; }

case "$PRESET" in
  series-x|series-s|whiskey|bare) ;;
  *) die "--preset must be series-x, series-s, whiskey or bare" ;;
esac
case "$MINI_HUD" in
  off|compact|detailed) ;;
  *) die "--mini-hud must be off, compact or detailed" ;;
esac
case "$GAMESCOPE_BACKEND" in
  sdl|wayland|headless) ;;
  *) die "--gamescope-backend must be sdl, wayland or headless" ;;
esac
boxon_apply_preset "$PRESET"
if [[ -n "$OUTPUT_OVERRIDE" ]]; then
  [[ "$OUTPUT_OVERRIDE" =~ ^[0-9]+x[0-9]+$ ]] || die "--output must be WxH (e.g. 2560x1440)"
  OUTPUT_RES="$OUTPUT_OVERRIDE"
fi
OUT_W="${OUTPUT_RES%x*}"
OUT_H="${OUTPUT_RES#*x}"

boxon_find_title
[[ -n "$TITLE_EXE" ]] || die "no title executable found. Pass --title PATH or set BOXON_TITLE_EXE."
[[ -d "$DATA_DIR" ]] || die "data directory not found: $DATA_DIR"

BIN_DIR="${BOXON_BIN_DIR:-$HOME/.cache/boxon-vulkan/bin}"
for f in boxon-release.exe libvkback_unix.so vk-store; do
  [[ -f "$BIN_DIR/$f" ]] || die "$BIN_DIR/$f is missing (tools/build-boxon-vulkan.sh)"
done

# Started outside the desktop session (SSH): use the session's display.
if [[ "$GAMESCOPE_BACKEND" != "headless" && -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
  while IFS='=' read -r name value; do
    case "$name" in
      DISPLAY|WAYLAND_DISPLAY|XAUTHORITY) export "$name=$value" ;;
    esac
  done < <(systemctl --user show-environment 2>/dev/null || true)
  [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] || die "no desktop display found; run this from the desktop session"
fi

# One title run at a time: the same lock as smoke-gate.sh. A person is at the keyboard, so a held
# lock fails at once with the holder named; BOXON_GPU_LOCK_WAIT=<seconds> waits for it instead.
BOXON_GPU_LOCK_WAIT="${BOXON_GPU_LOCK_WAIT:-0}" boxon_gpu_lock playtest || exit 1

RUN="$OUT_ROOT/$(date +%Y%m%d-%H%M%S)-$PRESET"
mkdir -p "$RUN"
RUN="$(realpath "$RUN")"
# frames.py and the samplers know the run's process by this copy (BOXON_EXE) and read the exe from it.
cp "$BIN_DIR/boxon-release.exe" "$RUN/boxon.exe"
echo "playtest preset=$PRESET launched at $(date +%H:%M:%S)" > "$RUN/autorun.txt"
echo "[playtest] $(date -Is) preset=$PRESET" > "$RUN/log.txt"

if [[ "$WARM" -eq 1 ]]; then
  echo "[playtest] warming the shader cache (--no-warm skips)..."
  warm_rt=1
  [[ "$RT_OFF" -eq 1 ]] && warm_rt=0
  if BOXON_BIN_DIR="$BIN_DIR" BOXON_RT="$warm_rt" BOXON_HW_RT="$(boxon_hw_rt_value)" "$BIN_DIR/vk-store" warm > "$RUN/warm.log" 2>&1; then
    tail -n 1 "$RUN/warm.log"
  else
    echo "[playtest] WARNING: shader warm failed (see $RUN/warm.log); expect hitches" >&2
  fi
fi

GS_PID=""
HELPERS=()
FINISHED=0

# Processes of this run carry its BOXON_EXE.
run_pids() {
  local p
  for p in $(pgrep -f 'winedevice|wineserver|wine64|\.exe|gamescope' 2>/dev/null || true); do
    if tr '\0' '\n' 2>/dev/null < "/proc/$p/environ" | grep -qxF "BOXON_EXE=$RUN/boxon.exe"; then
      echo "$p"
    fi
  done
}

# The process rendering the title: of this run, with vkback's renderer thread.
title_pid() {
  local p
  for p in $(run_pids); do
    if grep -qx vkback-live /proc/"$p"/task/*/comm 2>/dev/null; then
      echo "$p"
      return 0
    fi
  done
  return 1
}

finish() {
  [[ "$FINISHED" -eq 0 ]] || return 0
  FINISHED=1
  trap '' INT TERM HUP
  set +e
  if [[ -n "$GS_PID" ]] && kill -0 "$GS_PID" 2>/dev/null; then
    kill -TERM "$GS_PID" 2>/dev/null
    sleep 1
    kill -KILL "$GS_PID" 2>/dev/null
  fi
  boxon_kill_wineserver
  sleep 2
  local left p
  left="$(run_pids)"
  for p in $left; do kill -TERM "$p" 2>/dev/null; done
  if [[ -n "$left" ]]; then
    sleep 2
    for p in $(run_pids); do kill -KILL "$p" 2>/dev/null; done
  fi
  for p in $(pgrep -f "^gamescopereaper -- $RUN/" 2>/dev/null); do kill -KILL "$p" 2>/dev/null; done
  boxon_restore_overlay
  local rc="0"
  [[ -s "$RUN/.done" ]] && rc="$(cat "$RUN/.done")"
  echo "EXIT $rc" >> "$RUN/log.txt"
  # The samplers end at the EXIT line; perf needs a while to write a long session out.
  for p in "${HELPERS[@]}"; do
    for _ in $(seq 1 240); do
      kill -0 "$p" 2>/dev/null || break
      sleep 0.5
    done
    kill -TERM "$p" 2>/dev/null
  done
  rm -f "$RUN/.done" "$RUN/inner.sh" "$RUN/inner.pid" "$RUN/nested-display"
  local faults dropped
  faults="$(cat "$RUN/vk.log" "$RUN/proton.log" 2>/dev/null | grep -ciE 'GPUVM fault|VK_ERROR_DEVICE_LOST|device lost')"
  dropped="$(grep -oE 'lists run [0-9]+ dropped [0-9]+' "$RUN/vk.log" 2>/dev/null | awk '{ if ($5 > m) m = $5 } END { print m + 0 }')"
  echo
  echo "[playtest] GPU faults: $faults, dropped lists: $dropped"
  grep -q 'in the world at' "$RUN/autorun.txt" || echo "[playtest] note: the 3D world was never detected; frames.py counts from the first event"
  [[ -f "$RUN/perf.data" ]] || echo "[playtest] note: no perf.data (is perf installed?); frames.py reports without CPU samples"
  echo "[playtest] run directory: $RUN"
  echo "[playtest] analyse with:  python3 $REPO_ROOT/greenfield/tools/frec/frames.py $RUN"
}
boxon_check_runner playtest
trap finish EXIT
trap 'exit 130' INT TERM HUP

boxon_write_overlay
DATA_DIR_EFFECTIVE="$DATA_DIR"
boxon_export_env
export VKB_LIVE_LOG="$RUN/vk.log"
export VKB_PORTWATCH_CSV="$RUN/portwatch.csv"
export VKB_LAT="$RUN/lat.txt"
export BOXON_EXE="$RUN/boxon.exe"
# Nothing that drains, serializes or drives the title, whatever the caller's shell holds.
unset VKB_LIVE_SHOT VKB_TEXCHECK_LIMIT VKB_GPUPROF_MODE VKB_FREC_ARM VKB_STATS
unset BOXON_INPUT_REPLAY BOXON_INPUT_REPLAY_GATE BOXON_INPUT_MENU_SKIP

# World clock: the first time the pipeline count of a 3D scene shows.
(
  while ! grep -q '^EXIT ' "$RUN/log.txt"; do
    if grep -qE 'pipelines built [3456][0-9]{3}' "$RUN/vk.log" 2>/dev/null; then
      echo "in the world at $(date +%H:%M:%S)" >> "$RUN/autorun.txt"
      break
    fi
    sleep 1
  done
) 9>&- &
HELPERS+=($!)

TITLE_NAME="${TITLE_EXE##*\\}"
TITLE_NAME="${TITLE_NAME##*/}"
BOXON_TITLE_EXE="$TITLE_NAME" python3 "$REPO_ROOT/greenfield/tools/frec/schedsamp.py" "$RUN" > "$RUN/schedsamp.log" 2>&1 9>&- &
HELPERS+=($!)
PERF_BIN="${PERF_PKG:+$PERF_PKG/root/usr/bin/}perf"
if ! command -v "$PERF_BIN" >/dev/null 2>&1; then
  echo "[playtest] note: perf not found: no CPU profile (perf.data); everything else is recorded"
fi
# perfrun.sh also writes maps.txt, with or without perf.
BOXON_TITLE_EXE="$TITLE_NAME" bash "$REPO_ROOT/greenfield/tools/frec/perfrun.sh" "$RUN" > "$RUN/perfrun.log" 2>&1 9>&- &
HELPERS+=($!)

cat > "$RUN/inner.sh" <<INNER
#!/usr/bin/env bash
echo "\$DISPLAY" > "$RUN/nested-display"
echo \$\$ > "$RUN/inner.pid"
"$RUNENV_PROTON" runinprefix "$RUN/boxon.exe" run --execute --console "$CONSOLE_PROFILE" "\$1" > "$RUN/proton.log" 2>&1
echo \$? > "$RUN/.done"
INNER
chmod +x "$RUN/inner.sh"

GS_ARGS=(--backend "$GAMESCOPE_BACKEND")
if [[ "$GAMESCOPE_BACKEND" != "headless" ]]; then
  GS_ARGS+=(-f)
  [[ -n "$DISPLAY_INDEX" ]] && GS_ARGS+=(--display-index "$DISPLAY_INDEX")
fi
echo "[playtest] preset=$PRESET output=$OUTPUT_RES scale=$RENDER_SCALE console=$CONSOLE_PROFILE"
echo "[playtest] recording to $RUN; quit the title, close its window or press Ctrl-C to end"
if [[ "$GAMESCOPE_BACKEND" == "sdl" ]]; then
  export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-x11}"
fi
gamescope "${GS_ARGS[@]}" -w "$OUT_W" -h "$OUT_H" -W "$OUT_W" -H "$OUT_H" -r 60 -- "$RUN/inner.sh" "$TITLE_EXE" \
  > "$RUN/gamescope.log" 2>&1 9>&- &
GS_PID=$!
# The title's exit ends the run, not gamescope's: gamescope can outlive its child (wine's helpers), and
# closing its window kills the title but can leave gamescope hung.
TITLE_PID=""
GONE=0
while kill -0 "$GS_PID" 2>/dev/null; do
  [[ -f "$RUN/.done" ]] && break
  if [[ -s "$RUN/inner.pid" ]] && ! kill -0 "$(cat "$RUN/inner.pid")" 2>/dev/null; then
    break
  fi
  # (A zombie keeps /proc/<pid> but not its renderer thread.)
  if [[ -z "$TITLE_PID" ]] || ! grep -qx vkback-live /proc/"$TITLE_PID"/task/*/comm 2>/dev/null; then
    if found="$(title_pid)"; then
      TITLE_PID="$found"
      GONE=0
    elif [[ -n "$TITLE_PID" ]]; then
      GONE=$((GONE + 1))
      [[ "$GONE" -ge 10 ]] && break
    fi
  fi
  sleep 1
done
