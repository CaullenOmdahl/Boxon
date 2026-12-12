#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
LAUNCH_ENV="${XDG_CONFIG_HOME:-$HOME/.config}/boxon/launch.env"
if [[ -f "$LAUNCH_ENV" ]]; then
    # shellcheck source=/dev/null
    source "$LAUNCH_ENV"
fi

BOXON_REPO="${BOXON_REPO:-$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)}"
BIN_DIR="${BOXON_BIN_DIR:-$HOME/.cache/boxon-vulkan/bin}"
PROTON="${BOXON_PROTON:-$HOME/.local/share/boxon-proton/proton-custom/proton}"
TITLE_EXE="${BOXON_TITLE_EXE:-}"
# INVARIANT (#267): no default flags file; baseline flags load only when `BOXON_FLAGS_FILE` is set
# explicitly (AGENTS.md rule 10: GUI and CLI runs share identical default flags).
FLAGS_FILE="${BOXON_FLAGS_FILE:-}"

CONSOLE="series-s"
UPSCALER_DEFAULT="6"
PROFILE="release"
REBUILD=0
BAKE=0
DRY_RUN=0
FPS_HZ=""
RES=""
VIRTUAL=0
VIRTUAL_RES=""
FULLSCREEN_VIRTUAL=0
EXTRA_ARGS=()

is_title_mode() {
    case "$1" in
        1280x720|1664x936|1920x1080|2560x1440|3840x2160) return 0 ;;
        *) return 1 ;;
    esac
}

while (($#)); do
    case "$1" in
        --series-s-taa)
            CONSOLE="series-s"
            UPSCALER_DEFAULT="6"
            ;;
        --series-x)
            CONSOLE="series-x"
            UPSCALER_DEFAULT=""
            ;;
        --d3d12)
            export BOXON_BACKEND="d3d12"
            ;;
        --vulkan)
            export BOXON_BACKEND="vulkan"
            ;;
        --fps30)
            export BOXON_FRAME_INTERVAL_MS="33"
            FPS_HZ="30"
            ;;
        --fps60)
            export BOXON_FRAME_INTERVAL_MS="16"
            FPS_HZ="60"
            ;;
        --vsync)
            export VKB_PRESENT_MODE="mailbox"
            ;;
        --present=*)
            export VKB_PRESENT_MODE="${1#--present=}"
            ;;
        --res=*)
            RES="${1#--res=}"
            RES="${RES,,}"
            if is_title_mode "$RES"; then
                export BOXON_OUTPUT="$RES"
            else
                echo "[boxon-proxy] WARNING: --res=$RES is not one of the title's modes (1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160); leaving BOXON_OUTPUT untouched" >&2
            fi
            ;;
        --res)
            if (($# < 2)); then
                echo "[boxon-proxy] ERROR: --res requires <WxH>" >&2
                exit 2
            fi
            shift
            RES="${1,,}"
            if is_title_mode "$RES"; then
                export BOXON_OUTPUT="$RES"
            else
                echo "[boxon-proxy] WARNING: --res $RES is not one of the title's modes (1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160); leaving BOXON_OUTPUT untouched" >&2
            fi
            ;;
        --virtual)
            VIRTUAL=1
            ;;
        --virtual=*)
            VIRTUAL=1
            VIRTUAL_RES="${1#--virtual=}"
            VIRTUAL_RES="${VIRTUAL_RES,,}"
            ;;
        --fullscreen-virtual)
            FULLSCREEN_VIRTUAL=1
            ;;
        --diag)
            PROFILE="diag"
            ;;
        --rebuild)
            REBUILD=1
            ;;
        --bake)
            BAKE=1
            ;;
        --dry-run)
            DRY_RUN=1
            ;;
        *)
            EXTRA_ARGS+=("$1")
            ;;
    esac
    shift
done

if [[ -z "$TITLE_EXE" && ${#EXTRA_ARGS[@]} -eq 0 ]]; then
    echo "[boxon-proxy] ERROR: set BOXON_TITLE_EXE (e.g. in ~/.config/boxon/launch.env) or pass <title.exe>" >&2
    exit 2
fi

TITLE_ARGS=()
if [[ -n "$TITLE_EXE" ]]; then
    TITLE_ARGS=("$TITLE_EXE")
fi

mkdir -p "$BIN_DIR"

if [[ "$REBUILD" == "1" ]]; then
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[boxon-proxy] dry-run: would rebuild boxon (xwin $PROFILE) and vkback-unix in $BOXON_REPO"
    else
        CARGO_TARGET_DIR="$HOME/.cache/cargo-target/boxon-pe" \
            cargo xwin build --manifest-path "$BOXON_REPO/Cargo.toml" --release --target x86_64-pc-windows-msvc -p boxon
        CARGO_TARGET_DIR="$HOME/.cache/cargo-target/boxon-wine" \
            cargo build --manifest-path "$BOXON_REPO/Cargo.toml" -p vkback-unix --release
    fi
fi

# Auto-sync newer artifacts from cargo-target caches into $BIN_DIR so every run stays up to date.
sync_if_newer() {
    local src="$1" dst="$2"
    if [[ -f "$src" ]] && { [[ ! -f "$dst" ]] || [[ "$src" -nt "$dst" ]]; }; then
        if [[ "$DRY_RUN" == "1" ]]; then
            echo "[boxon-proxy] dry-run: would sync $src -> $dst"
        else
            cp "$src" "$dst.tmp.$$" && mv -f "$dst.tmp.$$" "$dst"
            echo "[boxon-proxy] synced $src -> $dst" >&2
        fi
    fi
}

sync_if_newer "$HOME/.cache/cargo-target/boxon-pe/x86_64-pc-windows-msvc/release/boxon.exe" "$BIN_DIR/boxon-release.exe"
sync_if_newer "$HOME/.cache/cargo-target/boxon-pe/x86_64-pc-windows-msvc/diag/boxon.exe" "$BIN_DIR/boxon-diag.exe"
sync_if_newer "$HOME/.cache/cargo-target/boxon-wine/release/libvkback_unix.so" "$BIN_DIR/libvkback_unix.so"
sync_if_newer "$HOME/.cache/cargo-target/boxon-wine/release/libboxon_input_unix.so" "$BIN_DIR/libboxon_input_unix.so"
sync_if_newer "$HOME/.cache/cargo-target/boxon-greenfield/release/vk-store" "$BIN_DIR/vk-store"

if [[ "$PROFILE" == "diag" ]]; then
    EXE="$BIN_DIR/boxon-diag.exe"
else
    EXE="$BIN_DIR/boxon-release.exe"
fi

if [[ "$BAKE" == "1" ]]; then
    if [[ -x "$BIN_DIR/vk-store" ]]; then
        if [[ "$DRY_RUN" == "1" ]]; then
            echo "[boxon-proxy] dry-run: would run $BIN_DIR/vk-store bake-compute && bake-pipelines"
        else
            "$BIN_DIR/vk-store" bake-compute
            "$BIN_DIR/vk-store" bake-pipelines
        fi
    else
        echo "[boxon-proxy] WARNING: vk-store not found at $BIN_DIR/vk-store" >&2
    fi
fi

# Load baseline_flags.env defaults without clobbering user/Steam Launch Options overrides.
if [[ -n "$FLAGS_FILE" && -f "$FLAGS_FILE" ]]; then
    while IFS= read -r raw || [[ -n "$raw" ]]; do
        line="${raw#"${raw%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [[ -z "$line" || "$line" == \#* ]] && continue
        line="${line#export }"
        [[ "$line" != *=* ]] && continue
        key="${line%%=*}"
        val="${line#*=}"
        key="${key// /}"
        # Strip surrounding quotes if present.
        if [[ "$val" =~ ^\"(.*)\"$ || "$val" =~ ^\'(.*)\'$ ]]; then
            val="${BASH_REMATCH[1]}"
        fi
        if [[ -z "${!key+x}" ]]; then
            export "$key=$val"
        fi
    done < "$FLAGS_FILE"
fi

export STEAM_COMPAT_DATA_PATH="${STEAM_COMPAT_DATA_PATH:-$HOME/.local/share/boxon-proton-custom}"
export STEAM_COMPAT_CLIENT_INSTALL_PATH="${STEAM_COMPAT_CLIENT_INSTALL_PATH:-$HOME/.local/share/boxon-proton}"
export SteamAppId=0
export BOXON_BACKEND="${BOXON_BACKEND:-vulkan}"
if [[ "$BOXON_BACKEND" == "vulkan" ]]; then
    export BOXON_VKBACK="${BOXON_VKBACK:-2}"
    export BOXON_UMEM_SO="${BOXON_UMEM_SO:-$BIN_DIR/libvkback_unix.so}"
else
    unset BOXON_VKBACK || true
fi
export UMEM_LAZY_UNBIND="${UMEM_LAZY_UNBIND:-0}"
# #296: the SDL3 input library (optional; without it `auto` reads pads through Wine's HID path).
export BOXON_INPUT_SO="${BOXON_INPUT_SO:-$BIN_DIR/libboxon_input_unix.so}"
export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:-d3d12,d3d12core,dxgi,d3dcompiler_47=n}"
export VKD3D_SHADER_CACHE_PATH="${VKD3D_SHADER_CACHE_PATH:-$HOME/.local/share/boxon-proton-custom/vkd3d-cache}"
if [[ -n "$UPSCALER_DEFAULT" && -z "${BOXON_UPSCALER+x}" ]]; then
    export BOXON_UPSCALER="$UPSCALER_DEFAULT"
fi
export VKB_LIVE_LOG="${VKB_LIVE_LOG:-/tmp/vkback-live-steam/vk.log}"
export VKB_LIVE_SHOT="${VKB_LIVE_SHOT:-/tmp/vkback-live-steam/shot}"

[[ -x "$PROTON" ]] || { echo "[boxon-proxy] ERROR: Proton not found at $PROTON" >&2; exit 1; }
[[ -f "$EXE" ]] || { echo "[boxon-proxy] ERROR: Boxon exe not found at $EXE" >&2; exit 1; }
if [[ "$BOXON_BACKEND" == "vulkan" ]]; then
    [[ -f "$BOXON_UMEM_SO" ]] || { echo "[boxon-proxy] ERROR: vkback/umem .so not found at $BOXON_UMEM_SO" >&2; exit 1; }
fi

VIRTUAL_DISPLAY="off"
LAUNCH_PREFIX=()
if [[ "$VIRTUAL" == "1" ]]; then
    VRES="${VIRTUAL_RES:-${RES:-1920x1080}}"
    VW="${VRES%%[xX]*}"
    VH="${VRES#*[xX]}"
    VHZ="${FPS_HZ:-60}"
    if [[ ! "$VW" =~ ^[0-9]+$ || ! "$VH" =~ ^[0-9]+$ ]]; then
        echo "[boxon-proxy] ERROR: invalid --virtual resolution '$VRES' (expected <WxH>)" >&2
        exit 2
    fi
    if [[ -n "$VIRTUAL_RES" && -z "$RES" ]] && is_title_mode "${VW}x${VH}"; then
        export BOXON_OUTPUT="${VW}x${VH}"
    fi
    if command -v gamescope >/dev/null 2>&1; then
        VIRTUAL_DISPLAY="gamescope windowed ${VW}x${VH}@${VHZ}Hz"
        LAUNCH_PREFIX=(gamescope -e -W "$VW" -H "$VH" -r "$VHZ" --)
    else
        VIRTUAL_DISPLAY="unavailable (missing gamescope)"
        echo "[boxon-proxy] --virtual requires gamescope (install with: sudo pacman -S gamescope); falling back to normal window" >&2
    fi
fi

if [[ "$DRY_RUN" == "1" ]]; then
    echo "PROTON=$PROTON"
    echo "EXE=$EXE"
    echo "CONSOLE=$CONSOLE"
    echo "BOXON_BACKEND=$BOXON_BACKEND"
    echo "BOXON_VKBACK=${BOXON_VKBACK:-<unset>}"
    echo "UMEM_LAZY_UNBIND=$UMEM_LAZY_UNBIND"
    echo "BOXON_UPSCALER=${BOXON_UPSCALER:-<unset>}"
    echo "BOXON_OUTPUT=${BOXON_OUTPUT:-<unset>}"
    echo "BOXON_FRAME_INTERVAL_MS=${BOXON_FRAME_INTERVAL_MS:-<unset>}"
    echo "VKB_PRESENT_MODE=${VKB_PRESENT_MODE:-<unset>}"
    echo "VIRTUAL_DISPLAY=$VIRTUAL_DISPLAY"
    echo "BOXON_UMEM_SO=${BOXON_UMEM_SO:-<unset>}"
    echo "STEAM_COMPAT_DATA_PATH=$STEAM_COMPAT_DATA_PATH"
    echo "STEAM_COMPAT_CLIENT_INSTALL_PATH=$STEAM_COMPAT_CLIENT_INSTALL_PATH"
    echo "VKB_LIVE_LOG=$VKB_LIVE_LOG"
    echo "VKB_LIVE_SHOT=$VKB_LIVE_SHOT"
    printf 'CMD:'
    printf ' %q' "${LAUNCH_PREFIX[@]}" "$PROTON" runinprefix "$EXE" run --execute --console "$CONSOLE" "${EXTRA_ARGS[@]}" "${TITLE_ARGS[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "$(dirname "$VKB_LIVE_LOG")" "$(dirname "$VKB_LIVE_SHOT")"
rm -f "$VKB_LIVE_LOG"
if [[ -d "$VKD3D_SHADER_CACHE_PATH" ]]; then
    rm -f "$VKD3D_SHADER_CACHE_PATH"/*.cache.write
fi

if [[ "$FULLSCREEN_VIRTUAL" == "1" && -x "$HOME/.local/bin/sunshine-virtual-display" ]]; then
    (
        for _ in $(seq 1 120); do
            if [[ -f "$VKB_LIVE_LOG" ]]; then
                wid="$(grep -oE 'presenting into the game window 0x[0-9a-fA-F]+' "$VKB_LIVE_LOG" | tail -n 1 | awk '{print $NF}' || true)"
                if [[ -n "$wid" ]]; then
                    "$HOME/.local/bin/sunshine-virtual-display" place "$wid" 0 || true
                    break
                fi
            fi
            sleep 0.5
        done
    ) >/dev/null 2>&1 &
fi

exec > /tmp/boxon_steam.log 2>&1
exec "${LAUNCH_PREFIX[@]}" "$PROTON" runinprefix "$EXE" run --execute --console "$CONSOLE" "${EXTRA_ARGS[@]}" "${TITLE_ARGS[@]}"
