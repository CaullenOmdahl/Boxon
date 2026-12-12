#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

CACHE_ROOT="${CARGO_TARGET_ROOT:-$HOME/.cache/cargo-target}"
TARGET_VULKAN="$CACHE_ROOT/boxon-vulkan"
TARGET_WINE="$CACHE_ROOT/boxon-wine"
TARGET_GREENFIELD="$CACHE_ROOT/boxon-greenfield"
BIN_DIR="${BOXON_BIN_DIR:-$HOME/.cache/boxon-vulkan/bin}"
# shellcheck source=tools/lib/gpu-lock.sh
. "$SCRIPT_DIR/lib/gpu-lock.sh"

MODE="all"
FAST=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --vkback-only) MODE="vkback"; shift ;;
        --boxon-only) MODE="boxon"; shift ;;
        --shader-only) MODE="shader"; shift ;;
        --input-only) MODE="input"; shift ;;
        --fast) FAST=1; shift ;;
        -h|--help)
            echo "Usage: $0 [--vkback-only | --boxon-only | --shader-only | --input-only] [--fast]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            echo "Usage: $0 [--vkback-only | --boxon-only | --shader-only | --input-only] [--fast]" >&2
            exit 2
            ;;
    esac
done

# Replaces $dst while no run is using $BIN_DIR: the GPU run lock (#306) is held for the copy only,
# never for a cargo build, so a long build does not stall a run and a run never loses its binaries.
# A sweep (bench-scenarios.sh) that already holds the lock passes straight through.
install_bin() {
    local src="$1"
    local dst="$2"
    if ! boxon_gpu_lock build-boxon-vulkan; then
        echo "[build-boxon-vulkan] $src is built but not installed; re-run once the run ends, or set BOXON_GPU_LOCK_WAIT=<seconds> to wait longer" >&2
        return 1
    fi
    cp "$src" "${dst}.tmp"
    mv -f "${dst}.tmp" "$dst"
    boxon_gpu_unlock
}

# The build host's libSDL3.so.0 as its real file (symlinks resolved), or nothing: $BOXON_SDL3_SRC,
# else the dynamic linker's cache, else the usual x86_64 library directories.
find_host_sdl3() {
    local cand="${BOXON_SDL3_SRC:-}"
    if [ -z "$cand" ]; then
        cand="$(ldconfig -p 2>/dev/null | awk '/libSDL3\.so\.0 .*x86-64/ {print $NF; exit}' || true)"
    fi
    if [ -z "$cand" ]; then
        local dir
        for dir in /usr/lib64 /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib; do
            if [ -e "$dir/libSDL3.so.0" ]; then
                cand="$dir/libSDL3.so.0"
                break
            fi
        done
    fi
    if [ -n "$cand" ] && [ -e "$cand" ]; then
        readlink -f "$cand"
    fi
}

mkdir -p "$TARGET_VULKAN" "$TARGET_WINE" "$TARGET_GREENFIELD" "$BIN_DIR"

if [ "$MODE" = "all" ] && { [ ! -x "$BIN_DIR/dxil-probe" ] || [ ! -f "$BIN_DIR/libdxil-spirv-c-shared.so.2" ]; }; then
    "$SCRIPT_DIR/build-dxil-probe.sh"
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "boxon" ]; then
    echo "==> Building boxon.exe (diag + release) -> $BIN_DIR"
    (
        cd "$REPO_ROOT"
        CARGO_TARGET_DIR="$TARGET_VULKAN" cargo +1.98.1 xwin build --profile diag --features diagnostics --target x86_64-pc-windows-msvc -p boxon
        install_bin "$TARGET_VULKAN/x86_64-pc-windows-msvc/diag/boxon.exe" "$BIN_DIR/boxon.exe"
        install_bin "$TARGET_VULKAN/x86_64-pc-windows-msvc/diag/boxon.exe" "$BIN_DIR/boxon-diag.exe"

        CARGO_TARGET_DIR="$TARGET_VULKAN" cargo +1.98.1 xwin build --release --target x86_64-pc-windows-msvc -p boxon
        install_bin "$TARGET_VULKAN/x86_64-pc-windows-msvc/release/boxon.exe" "$BIN_DIR/boxon-release.exe"
    )
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "vkback" ]; then
    WINE_PROFILE="release"
    if [ "$FAST" -eq 1 ]; then
        WINE_PROFILE="fast"
    fi
    echo "==> Building libvkback_unix.so ($WINE_PROFILE profile) -> $BIN_DIR"
    (
        cd "$REPO_ROOT"
        CARGO_TARGET_DIR="$TARGET_WINE" cargo build --profile "$WINE_PROFILE" -p vkback-unix
        install_bin "$TARGET_WINE/$WINE_PROFILE/libvkback_unix.so" "$BIN_DIR/libvkback_unix.so"
    )
fi

# The SDL3 input library (#296): a Wine unix library like libvkback_unix.so, built in its own
# cargo invocation. SDL3 itself is loaded at run time, nothing is linked or vendored: the library
# tries $BOXON_SDL3_LIB, then a libSDL3.so.0 next to itself, then the system's. The build host's
# SDL3 (the real file) is copied next to it when there is one, because Steam's pressure-vessel
# runtime container may not expose the host's; its zlib licence ships with the packages
# (packaging/licenses/SDL3-LICENSE.txt, staged by packaging/stage-release.sh).
if [ "$MODE" = "all" ] || [ "$MODE" = "input" ]; then
    WINE_PROFILE="release"
    if [ "$FAST" -eq 1 ]; then
        WINE_PROFILE="fast"
    fi
    echo "==> Building libboxon_input_unix.so ($WINE_PROFILE profile) -> $BIN_DIR"
    (
        cd "$REPO_ROOT"
        CARGO_TARGET_DIR="$TARGET_WINE" cargo build --profile "$WINE_PROFILE" -p input-unix
        install_bin "$TARGET_WINE/$WINE_PROFILE/libboxon_input_unix.so" "$BIN_DIR/libboxon_input_unix.so"
        SDL3_SRC="$(find_host_sdl3)"
        if [ -n "$SDL3_SRC" ]; then
            install_bin "$SDL3_SRC" "$BIN_DIR/libSDL3.so.0"
            echo "    bundled SDL3: $SDL3_SRC -> $BIN_DIR/libSDL3.so.0"
        else
            echo "    no libSDL3.so.0 on this machine: nothing bundled; runs use the system's SDL3" >&2
        fi
    )
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "shader" ]; then
    echo "==> Building vk-store -> $BIN_DIR"
    (
        cd "$REPO_ROOT"
        CARGO_TARGET_DIR="$TARGET_GREENFIELD" cargo build --release -p vkback --bin vk-store
        install_bin "$TARGET_GREENFIELD/release/vk-store" "$BIN_DIR/vk-store"
    )

    # Keep translate-dir in its own cargo invocation so boxon-vkshader/diagnostics
    # does not unify into vkback.
    echo "==> Building translate-dir & rect-gs -> $BIN_DIR"
    (
        cd "$REPO_ROOT"
        CARGO_TARGET_DIR="$TARGET_GREENFIELD" cargo build --release -p translate-dir --bins
        install_bin "$TARGET_GREENFIELD/release/translate-dir" "$BIN_DIR/translate-dir"
        install_bin "$TARGET_GREENFIELD/release/rect-gs" "$BIN_DIR/rect-gs"
    )
fi

echo "==> Staged binaries in $BIN_DIR:"
ls -lh "$BIN_DIR"
