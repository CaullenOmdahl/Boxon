#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

NO_BUILD=0
FAST=0
WORLD_SECS=25
TEXCHECK_LIMIT=64
NO_TEXCHECK=0
MAX_TEXCHECK_DIFF=""
GOLDEN_PNG=""
MAX_DIFF="5.0"
OUT_DIR="/tmp/boxon-smoke-gate"
RT_OFF=0
TITLE_EXE="${BOXON_TITLE_EXE:-}"

usage() {
  cat <<EOF
Usage: $0 [options]
  --no-build             Skip rebuilding libvkback_unix.so
  --fast                 Use [profile.fast] when rebuilding libvkback_unix.so
  --world-secs N         Seconds to run after 3D world entry (default: 25)
  --texcheck-limit N     Max textures for shot.texcheck (default: 64, 0 = all)
  --no-texcheck          Skip shot.texcheck (faster visual/bisect runs)
  --max-texcheck-diff N  Fail if non-dirty texcheck differ count exceeds N
  --golden PATH          Reference PNG for automated mean-abs-diff check
  --max-diff PCT         Max allowed mean-abs pixel diff % vs --golden (default: 5.0)
  --out-dir DIR          Output directory for logs and shots (default: /tmp/boxon-smoke-gate)
  --rt-off               Disable ray tracing (BOXON_RT=0)
  --title PATH           Path to guest executable (or set BOXON_TITLE_EXE)
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-build) NO_BUILD=1; shift ;;
    --fast) FAST=1; shift ;;
    --world-secs) WORLD_SECS="$2"; shift 2 ;;
    --texcheck-limit) TEXCHECK_LIMIT="$2"; shift 2 ;;
    --no-texcheck) NO_TEXCHECK=1; shift ;;
    --max-texcheck-diff) MAX_TEXCHECK_DIFF="$2"; shift 2 ;;
    --golden) GOLDEN_PNG="$2"; shift 2 ;;
    --max-diff) MAX_DIFF="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --rt-off) RT_OFF=1; shift ;;
    --title) TITLE_EXE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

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

LIVE_DIR="/tmp/vkback-live"
mkdir -p "$LIVE_DIR" "$OUT_DIR"
rm -f "$LIVE_DIR/vk.log" "$LIVE_DIR/portwatch-frametimes.csv" "$LIVE_DIR/shot"*
rm -rf "$OUT_DIR/vk.log" "$OUT_DIR/proton.log" "$OUT_DIR/gamescope.log" "$OUT_DIR/shot"* "$OUT_DIR/.done" "$OUT_DIR/.world_line"

OVERLAY_CONF="$HOME/.config/boxon/overlay.conf"
OVERLAY_BAK=""
if [[ -f "$OVERLAY_CONF" ]]; then
  OVERLAY_BAK="$(mktemp)"
  cp -f "$OVERLAY_CONF" "$OVERLAY_BAK"
fi
restore_overlay() {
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
mini_hud = detailed
render_scale = 0.67
output_resolution = 3840x2160
console_profile = series-x
fps_limit = 60
mip_drop = 0
streaming_budget_mb = 0
shadow_scale = native
rt_enabled = ${RT_BOOL}
EOF

PROTON="$HOME/.local/share/victory-proton/proton-custom/proton"
BIN_DIR="${BOXON_BIN_DIR:-$HOME/.cache/boxon-vulkan/bin}"
EXE="$BIN_DIR/boxon-release.exe"

export BOXON_BACKEND="vulkan"
export BOXON_CONSOLE="series-x"
export BOXON_FPS_LIMIT="60"
export BOXON_RENDER_SCALE="0.67"
export VKB_PRESENT_MODE="mailbox"
export BOXON_OUTPUT="3840x2160"
export BOXON_FRAME_INTERVAL_MS="16.667"
export VKB_LIVE_LOG="$LIVE_DIR/vk.log"
export VKB_STATS="1"
export VKB_MARKS="1"
export VKB_LIVE_SHOT="$LIVE_DIR/shot"
export VKB_TEXCHECK_LIMIT="$TEXCHECK_LIMIT"
export BOXON_RT="$RT_ENV"
export VKB_PORTWATCH_CSV="$LIVE_DIR/portwatch-frametimes.csv"
export BOXON_WINDOW_MODE="borderless"
export BOXON_DATA_DIR="$HOME/.local/share/boxon/saves"
export STEAM_COMPAT_DATA_PATH="$HOME/.local/share/victory-proton-custom"
export STEAM_COMPAT_CLIENT_INSTALL_PATH="$HOME/.local/share/victory-proton"
export VKD3D_SHADER_CACHE_PATH="$HOME/.local/share/victory-proton-custom/vkd3d-cache"
export SteamAppId="0"
export BOXON_VKBACK="2"
export UMEM_LAZY_UNBIND="0"
export BOXON_UMEM_SO="$BIN_DIR/libvkback_unix.so"
export WINEDLLOVERRIDES="d3d12,d3d12core,dxgi,d3dcompiler_47=n"

INNER_SCRIPT="$OUT_DIR/inner.sh"
cat > "$INNER_SCRIPT" <<INNER
#!/usr/bin/env bash
set -euo pipefail
echo "[smoke-gate] gamescope DISPLAY=\$DISPLAY rt=${RT_BOOL} world_secs=${WORLD_SECS} texcheck_limit=${TEXCHECK_LIMIT}"
"$PROTON" runinprefix "$EXE" run --execute --console series-x "$TITLE_EXE" >"$OUT_DIR/proton.log" 2>&1 &
PID=\$!
cleanup() {
  if kill -0 "\$PID" 2>/dev/null; then
    kill -TERM "\$PID" 2>/dev/null || true
    sleep 2
    kill -KILL "\$PID" 2>/dev/null || true
  fi
  "$HOME/.local/share/victory-proton/proton-custom/dist/bin/wineserver" -k 2>/dev/null || true
  cp -f "$LIVE_DIR/vk.log" "$OUT_DIR/vk.log" 2>/dev/null || true
  cp -f "$LIVE_DIR/portwatch-frametimes.csv" "$OUT_DIR/portwatch-frametimes.csv" 2>/dev/null || true
  cp -f "$LIVE_DIR"/shot*.ppm "$OUT_DIR/" 2>/dev/null || true
  cp -f "$LIVE_DIR"/shot*.png "$OUT_DIR/" 2>/dev/null || true
  cp -f "$LIVE_DIR"/texcheck-*.bin "$OUT_DIR/" 2>/dev/null || true
  touch "$OUT_DIR/.done"
}
trap cleanup EXIT

WORLD_ENTERED_TS=0
LAST_PRESS_TS=0
SHOT_DONE=0
TEXCHECK_SENT_TS=0
START_TS=\$(date +%s)
while kill -0 "\$PID" 2>/dev/null; do
  NOW=\$(date +%s)
  ELAPSED=\$((NOW - START_TS))
  if [[ "\$WORLD_ENTERED_TS" -eq 0 && -f "$VKB_LIVE_LOG" ]]; then
    if grep -qE 'pipelines built [3456][0-9]{3}' "$VKB_LIVE_LOG"; then
      WORLD_ENTERED_TS=\$NOW
      wc -l < "$VKB_LIVE_LOG" > "$OUT_DIR/.world_line"
      echo "[smoke-gate] Entered 3D world after \${ELAPSED}s"
    elif [[ "\$ELAPSED" -ge 15 && \$((NOW - LAST_PRESS_TS)) -ge 3 && "\$ELAPSED" -le 90 ]]; then
      xdotool key Return || true
      LAST_PRESS_TS=\$NOW
      echo "[smoke-gate] Sent Enter on \$DISPLAY at \${ELAPSED}s"
    elif [[ "\$ELAPSED" -gt 90 ]]; then
      echo "[smoke-gate] Timed out waiting to enter world after \${ELAPSED}s" >&2
      exit 1
    fi
  elif [[ "\$WORLD_ENTERED_TS" -gt 0 ]]; then
    WORLD_ELAPSED=\$((NOW - WORLD_ENTERED_TS))
    if [[ "\$WORLD_ELAPSED" -ge "${WORLD_SECS}" && "\$SHOT_DONE" -eq 0 ]]; then
      echo 1 > "$LIVE_DIR/shot.req"
      SHOT_DONE=1
      echo "[smoke-gate] Requested screenshot at world+\${WORLD_ELAPSED}s"
      for _ in \$(seq 1 20); do
        [[ ! -f "$LIVE_DIR/shot.req" ]] && break
        sleep 0.5
      done
      if [[ "${NO_TEXCHECK}" -eq 1 ]]; then
        echo "[smoke-gate] Screenshot captured (--no-texcheck), stopping cleanly"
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
gamescope --backend headless -w 3840 -h 2160 -W 3840 -H 2160 -r 60 -- "$INNER_SCRIPT" 2>"$OUT_DIR/gamescope.log" &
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

python3 - "$OUT_DIR" "$NO_TEXCHECK" "$MAX_TEXCHECK_DIFF" "$GOLDEN_PNG" "$MAX_DIFF" <<'PY'
import glob, os, re, statistics, sys

out_dir, no_texcheck, max_tc_diff_s, golden_png, max_diff_s = sys.argv[1:6]
vk_log = os.path.join(out_dir, "vk.log")
proton_log = os.path.join(out_dir, "proton.log")
world_line_file = os.path.join(out_dir, ".world_line")
world_line = int(open(world_line_file).read().strip()) if os.path.exists(world_line_file) else 0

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

mean_fps = statistics.mean(fps_vals) if fps_vals else 0.0
pngs = sorted(glob.glob(os.path.join(out_dir, "shot-*.png")))
ppms = sorted(glob.glob(os.path.join(out_dir, "shot-*.ppm")))

tc_extra = f" texcheck_differ={texcheck_differ} texcheck_dirty={texcheck_dirty}" if texcheck_differ is not None else ""
print(f"[smoke-gate] mean_fps={mean_fps:.1f} (samples={len(fps_vals)}) dropped={dropped_max} unresolved={unresolved_max} translated={translated_max} faults={len(fault_hits)}{tc_extra}")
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
if not (pngs or ppms):
    print("[smoke-gate] FAIL: no screenshot captured", file=sys.stderr)
    failed = True
if no_texcheck == "0" and not any("textures shown" in t for t in texcheck_lines):
    print("[smoke-gate] FAIL: texcheck summary missing from vk.log", file=sys.stderr)
    failed = True
if max_tc_diff_s and texcheck_differ is not None and texcheck_differ > int(max_tc_diff_s):
    print(f"[smoke-gate] FAIL: texcheck non-dirty differ = {texcheck_differ} > max {max_tc_diff_s}", file=sys.stderr)
    failed = True
if golden_png and pngs:
    from PIL import Image, ImageChops
    shot_img = Image.open(pngs[0]).convert("RGB")
    ref_img = Image.open(golden_png).convert("RGB")
    if ref_img.size != shot_img.size:
        resample = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
        ref_img = ref_img.resize(shot_img.size, resample)
    hist = ImageChops.difference(shot_img, ref_img).histogram()
    w, h = shot_img.size
    mad_pct = (sum(hist[i] * (i % 256) for i in range(len(hist))) / (w * h * 3 * 255.0)) * 100.0
    max_diff = float(max_diff_s)
    print(f"[smoke-gate] golden_mad_pct={mad_pct:.2f}% (max={max_diff:.2f}%, ref={golden_png})")
    if mad_pct > max_diff:
        print(f"[smoke-gate] FAIL: golden diff {mad_pct:.2f}% > max {max_diff:.2f}%", file=sys.stderr)
        failed = True

sys.exit(1 if failed else 0)
PY
