# shellcheck shell=bash
# Preset, title, overlay and Wine environment setup shared by tools/smoke-gate.sh (measurement) and
# tools/playtest.sh (a person playing), so both run the same configuration. Source it; do not run it.
#
# The functions read and set the caller's variables: CONSOLE_PROFILE, OUTPUT_RES, RENDER_SCALE,
# RT_OFF, MIP_DROP, SHADOW_SCALE, STREAMING_BUDGET, FPS_LIMIT (each with a *_SET flag: 1 keeps an
# explicit command-line value over the preset), MINI_HUD, TITLE_EXE, DATA_DIR_EFFECTIVE and BIN_DIR.

# The runner is `BOXON_PROTON` (the same variable scripts/boxon-steam-launch.sh and the launcher
# read), else `~/.local/share/boxon-proton/proton-custom/proton`; its wineserver sits beside it.
RUNENV_PROTON_ROOT="$HOME/.local/share/boxon-proton"
RUNENV_PROTON="${BOXON_PROTON:-$RUNENV_PROTON_ROOT/proton-custom/proton}"
RUNENV_WINESERVER="$(dirname "$RUNENV_PROTON")/files/bin/wineserver"
# The Proton compat-data folder (the Wine prefix is its `pfx`): its title-side caches and data live
# inside it, so a different folder is a cold run.
RUNENV_COMPAT_DATA="$HOME/.local/share/boxon-proton-custom"
RUNENV_OVERLAY_CONF="$HOME/.config/boxon/overlay.conf"
RUNENV_OVERLAY_BAK=""

# boxon_hw_rt_value: the BOXON_HW_RT value every run and every `vk-store warm` uses (`1` or `0`).
# Hardware ray query / RTAS is opt-in since v0.9.0 (the title's own ray tracing, BOXON_RT, stays on):
# only an explicit on (1/true/on) in VKB_HW_RT or BOXON_HW_RT, with no explicit off (0/false/off) in
# either, gives `1`. Mirrors vkback::rtas::hw_rt_enabled and the launcher's runner.rs (Rule 10), so
# the shell tools, the GUI and the backend key the same shader cache.
boxon_hw_rt_value() {
  local v on=0 off=0
  for v in "${VKB_HW_RT:-}" "${BOXON_HW_RT:-}"; do
    v="$(printf '%s' "$v" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
    case "$v" in
      1|true|on) on=1 ;;
      0|false|off) off=1 ;;
    esac
  done
  if [[ "$on" -eq 1 && "$off" -eq 0 ]]; then echo 1; else echo 0; fi
}

# boxon_preset_default VAR VALUE: VAR=VALUE unless VAR_SET is 1.
boxon_preset_default() {
  local set_flag="$1_SET"
  [[ "${!set_flag:-0}" -eq 0 ]] && printf -v "$1" '%s' "$2"
  return 0
}

# bare (1080p@0.50, RT off), whiskey (non-1:1 max-FPS: 1080p@0.50 / 960x544, RT off, half shadows,
# mip_drop 1, bilinear blit, immediate uncapped, dry XDsp), series-s (1080p@0.67), series-x (4K@0.67),
# max (4K@1.00).
boxon_apply_preset() {
  local console output scale rt_off=0 mip=0 shadow=native streaming=0
  local profile_mode="" present_mode=mailbox present_filter=scale quad_fades=on xdsp=on
  case "$1" in
    bare)     console=series-s output=1920x1080 scale=0.50 rt_off=1 mip=2 shadow=half streaming=1024 ;;
    whiskey)  console=series-s output=1920x1080 scale=0.50 rt_off=1 mip=1 shadow=half streaming=0 \
              profile_mode=whiskey present_mode=immediate present_filter=blit quad_fades=off xdsp=bypass ;;
    series-s) console=series-s output=1920x1080 scale=0.67 ;;
    series-x) console=series-x output=3840x2160 scale=0.67 ;;
    max)      console=series-x output=3840x2160 scale=1.00 ;;
    *) return 2 ;;
  esac
  boxon_preset_default CONSOLE_PROFILE "$console"
  boxon_preset_default OUTPUT_RES "$output"
  boxon_preset_default RENDER_SCALE "$scale"
  boxon_preset_default RT_OFF "$rt_off"
  boxon_preset_default MIP_DROP "$mip"
  boxon_preset_default SHADOW_SCALE "$shadow"
  boxon_preset_default STREAMING_BUDGET "$streaming"
  boxon_preset_default FPS_LIMIT 0
  boxon_preset_default PROFILE_MODE "$profile_mode"
  boxon_preset_default PRESENT_MODE "$present_mode"
  boxon_preset_default PRESENT_FILTER "$present_filter"
  boxon_preset_default QUAD_SAMPLE_FADES "$quad_fades"
  boxon_preset_default XDSP_REVERB "$xdsp"
}

# Sets TITLE_EXE from the launcher's library folder (its largest executable) when it is empty.
boxon_find_title() {
  local conf="$HOME/.config/boxon/boxon-gui.toml" root candidate
  [[ -z "${TITLE_EXE:-}" && -f "$conf" ]] || return 0
  root="$(sed -n 's/^library_root = "\(.*\)"/\1/p' "$conf" | head -1 || true)"
  [[ -n "$root" && -d "$root" ]] || return 0
  candidate="$(find -L "$root" -maxdepth 1 -type f -name '*.exe' ! -iname '*crash*' -printf '%s %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2- || true)"
  if [[ -n "$candidate" ]]; then
    TITLE_EXE="Z:${candidate//\//\\}"
  fi
}

# Writes the in-game overlay file for this run, keeping the user's for boxon_restore_overlay.
boxon_write_overlay() {
  local rt=true pm="${PRESENT_MODE:-mailbox}" pf="${PRESENT_FILTER:-scale}" qf="${QUAD_SAMPLE_FADES:-on}"
  # INVARIANT (#339, #539): `overlay.conf` `present_filter` only accepts `scale` | `blit`;
  # `spatial` writes `present_filter = scale` and exports `VKB_UPSCALER=spatial` (Rule 10 parity).
  [[ "$pf" == "spatial" ]] && pf="scale"
  local fps_conf="${FPS_LIMIT}"
  [[ "$fps_conf" == "0" ]] && fps_conf="uncapped"
  [[ "$RT_OFF" -eq 1 ]] && rt=false
  if [[ -f "$RUNENV_OVERLAY_CONF" ]]; then
    RUNENV_OVERLAY_BAK="$(mktemp)"
    cp -f "$RUNENV_OVERLAY_CONF" "$RUNENV_OVERLAY_BAK"
  fi
  mkdir -p "$(dirname "$RUNENV_OVERLAY_CONF")"
  cat > "$RUNENV_OVERLAY_CONF" <<CONF
# Boxon in-game overlay configuration
present_mode = ${pm}
aniso = off
mip_lod_bias = 0.00
sharpen = off
refresh_mb = 128
mini_hud = ${MINI_HUD}
render_scale = ${RENDER_SCALE}
output_resolution = ${OUTPUT_RES}
console_profile = ${CONSOLE_PROFILE}
fps_limit = ${fps_conf}
mip_drop = ${MIP_DROP}
streaming_budget_mb = ${STREAMING_BUDGET}
shadow_scale = ${SHADOW_SCALE}
rt_enabled = ${rt}
present_filter = ${pf}
quad_sample_fades = ${qf}
vrs_mode = native
CONF
  if [[ -n "${PROFILE_MODE:-}" ]]; then
    printf 'profile_mode = %s\n' "$PROFILE_MODE" >> "$RUNENV_OVERLAY_CONF"
  fi
}

boxon_restore_overlay() {
  if [[ -n "$RUNENV_OVERLAY_BAK" && -f "$RUNENV_OVERLAY_BAK" ]]; then
    mv -f "$RUNENV_OVERLAY_BAK" "$RUNENV_OVERLAY_CONF"
    RUNENV_OVERLAY_BAK=""
  fi
}

# boxon_check_runner TAG: stops the caller (exit 2) before anything runs when the runner is missing
# (the default runner path is a Boxon-named folder, #267: a machine that still has its Proton under
# another name must set BOXON_PROTON or link the folder, see docs/wiki/unknowns.md U-TBD(#267)), and
# warns when the compat-data folder does not exist yet: Proton then makes a new prefix, and every
# title-side cache in it starts cold (a run that cannot be compared with a cached baseline).
boxon_check_runner() {
  if [[ ! -x "$RUNENV_PROTON" ]]; then
    echo "[$1] ERROR: Proton runner not found at $RUNENV_PROTON. Set BOXON_PROTON to a Proton 'proton' script or install one at $RUNENV_PROTON_ROOT/proton-custom (docs/wiki/unknowns.md U-TBD(#267))." >&2
    exit 2
  fi
  if [[ ! -d "$RUNENV_COMPAT_DATA/pfx" ]]; then
    echo "[$1] WARNING: no Wine prefix at $RUNENV_COMPAT_DATA/pfx: Proton creates a new one and every title-side cache in it starts cold." >&2
  fi
}

boxon_kill_wineserver() {
  local prefix="${WINEPREFIX:-${STEAM_COMPAT_DATA_PATH:-$RUNENV_COMPAT_DATA}/pfx}"
  WINEPREFIX="$prefix" "$RUNENV_WINESERVER" -k 2>/dev/null || true
}

# The environment of a Vulkan run (the log, shot and trace paths are the caller's).
boxon_export_env() {
  export BOXON_BACKEND="vulkan"
  export BOXON_CONSOLE="$CONSOLE_PROFILE"
  export BOXON_FPS_LIMIT="$FPS_LIMIT"
  export BOXON_RENDER_SCALE="$RENDER_SCALE"
  export VKB_PRESENT_MODE="${PRESENT_MODE:-mailbox}"
  export BOXON_OUTPUT="$OUTPUT_RES"
  export VKB_QUAD_SAMPLE_FADES="${QUAD_SAMPLE_FADES:-on}"
  export BOXON_XDSP="${XDSP_REVERB:-on}"
  export VKB_VRS_MODE="native"
  if [[ "${PRESENT_FILTER:-scale}" == "blit" ]]; then
    export VKB_UPSCALER="bilinear"
  elif [[ "${PRESENT_FILTER:-scale}" == "spatial" ]]; then
    export VKB_UPSCALER="spatial"
  else
    unset VKB_UPSCALER
  fi
  if [[ -n "${PROFILE_MODE:-}" ]]; then
    export BOXON_PROFILE_MODE="$PROFILE_MODE"
  else
    unset BOXON_PROFILE_MODE
  fi
  if [[ "$FPS_LIMIT" == "0" ]]; then
    export BOXON_FRAME_INTERVAL_MS="0"
  else
    BOXON_FRAME_INTERVAL_MS="$(python3 -c "print(f'{1000.0 / float($FPS_LIMIT):.3f}')")"
    export BOXON_FRAME_INTERVAL_MS
  fi
  if [[ "${VKB_STATS:-0}" == "1" ]]; then
    export VKB_STATS="1"
  else
    unset VKB_STATS
  fi
  export VKB_MARKS="${VKB_MARKS:-0}"
  if [[ "$RT_OFF" -eq 1 ]]; then
    export BOXON_RT="0"
  else
    export BOXON_RT="1"
  fi
  # Hardware RT (RTAS + ray query) is opt-in: default 0 = software BVH traversal; BOXON_HW_RT=1 opts in.
  BOXON_HW_RT="$(boxon_hw_rt_value)"
  export BOXON_HW_RT
  export BOXON_WINDOW_MODE="borderless"
  # HDR10 (#217, Rule 10): these runs are SDR, as the launcher's PortWatch mode forces (runner.rs):
  # their Gamescope gets no --hdr-enabled and their VKB_LIVE_SHOT captures must stay deterministic
  # 8-bit sRGB on every host. Explicit, so neither vkback's `auto` default nor a stale shell
  # BOXON_HDR* decides it; the peak nits are the launcher's default. This is the deterministic-
  # capture default (docs/wiki/diagnosis-and-visual-gates.md); SDR white is a fixed constant.
  export BOXON_HDR="sdr"
  export BOXON_HDR_NITS="1000"
  export BOXON_DATA_DIR="$DATA_DIR_EFFECTIVE"
  export STEAM_COMPAT_DATA_PATH="$RUNENV_COMPAT_DATA"
  export STEAM_COMPAT_CLIENT_INSTALL_PATH="$RUNENV_PROTON_ROOT"
  export PROTON_NO_PROTONFIXES="${PROTON_NO_PROTONFIXES:-1}"
  export PROTONFIXES_DISABLE="${PROTONFIXES_DISABLE:-1}"
  export PROTON_FSR4_UPGRADE="${PROTON_FSR4_UPGRADE:-0}"
  export WINE_UPSCALER_REPLACE="${WINE_UPSCALER_REPLACE:-0}"
  # INVARIANT (#310): Give Wine's pulse/PipeWire audio sink 60 ms headroom by default so 10-38 ms
  # scheduler run-queue delays on the XMA/WASAPI threads do not trigger host buffer xruns.
  export PULSE_LATENCY_MSEC="${PULSE_LATENCY_MSEC:-60}"
  export SteamAppId="0"
  export BOXON_VKBACK="2"
  export UMEM_LAZY_UNBIND="0"
  export BOXON_UMEM_SO="$BIN_DIR/libvkback_unix.so"
  # #296: the SDL3 input library and the backend choice, as the launcher exports them (Rule 10).
  # `auto` uses the library under Wine when it and SDL3 load, else Wine's HID path.
  export BOXON_INPUT_SO="$BIN_DIR/libboxon_input_unix.so"
  export BOXON_INPUT_BACKEND="${BOXON_INPUT_BACKEND:-auto}"
  # #297: per-device stick / trigger calibration, the launcher's `[controller.calibration]` as it
  # exports it (`all=ls:0.1/0/1/circle|057e:2009=...`); empty = identity (raw readings unchanged).
  export BOXON_PAD_CAL="${BOXON_PAD_CAL:-}"
}
