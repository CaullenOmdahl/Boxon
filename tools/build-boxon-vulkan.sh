#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

CACHE_ROOT="${CARGO_TARGET_ROOT:-$HOME/.cache/cargo-target}"
TARGET_VULKAN="$CACHE_ROOT/boxon-vulkan"
TARGET_WINE="$CACHE_ROOT/boxon-wine"
TARGET_GREENFIELD="$CACHE_ROOT/boxon-greenfield"
BIN_DIR="${BOXON_BIN_DIR:-$HOME/.cache/boxon-vulkan/bin}"

MODE="all"
FAST=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --vkback-only) MODE="vkback"; shift ;;
        --boxon-only) MODE="boxon"; shift ;;
        --shader-only) MODE="shader"; shift ;;
        --fast) FAST=1; shift ;;
        -h|--help)
            echo "Usage: $0 [--vkback-only | --boxon-only | --shader-only] [--fast]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            echo "Usage: $0 [--vkback-only | --boxon-only | --shader-only] [--fast]" >&2
            exit 2
            ;;
    esac
done

install_bin() {
    local src="$1"
    local dst="$2"
    cp "$src" "${dst}.tmp"
    mv -f "${dst}.tmp" "$dst"
}

mkdir -p "$TARGET_VULKAN" "$TARGET_WINE" "$TARGET_GREENFIELD" "$BIN_DIR"

if [ "$MODE" = "all" ] && [ ! -x "$BIN_DIR/dxil-probe" ]; then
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
    if [ "$FAST" -eq 1 ]; then
        echo "==> Building libvkback_unix.so (fast profile) -> $BIN_DIR"
        (
            cd "$REPO_ROOT/greenfield/wine"
            CARGO_TARGET_DIR="$TARGET_WINE" cargo build --profile fast -p vkback-unix
            install_bin "$TARGET_WINE/fast/libvkback_unix.so" "$BIN_DIR/libvkback_unix.so"
        )
    else
        echo "==> Building libvkback_unix.so -> $BIN_DIR"
        (
            cd "$REPO_ROOT/greenfield/wine"
            CARGO_TARGET_DIR="$TARGET_WINE" cargo build --release -p vkback-unix
            install_bin "$TARGET_WINE/release/libvkback_unix.so" "$BIN_DIR/libvkback_unix.so"
        )
    fi
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "shader" ]; then
    echo "==> Building vk-store -> $BIN_DIR"
    (
        cd "$REPO_ROOT/greenfield"
        CARGO_TARGET_DIR="$TARGET_GREENFIELD" cargo build --release -p vkback --bin vk-store
        install_bin "$TARGET_GREENFIELD/release/vk-store" "$BIN_DIR/vk-store"
    )

    echo "==> Building translate-dir & rect-gs -> $BIN_DIR"
    (
        cd "$REPO_ROOT/greenfield/vkback/translate"
        CARGO_TARGET_DIR="$TARGET_GREENFIELD" cargo build --release --bins
        install_bin "$TARGET_GREENFIELD/release/translate-dir" "$BIN_DIR/translate-dir"
        install_bin "$TARGET_GREENFIELD/release/rect-gs" "$BIN_DIR/rect-gs"
    )
fi

echo "==> Staged binaries in $BIN_DIR:"
ls -lh "$BIN_DIR"
