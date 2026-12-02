#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

CACHE_ROOT="${CARGO_TARGET_ROOT:-$HOME/.cache/cargo-target}"
TARGET_VULKAN="$CACHE_ROOT/boxon-vulkan"
TARGET_WINE="$CACHE_ROOT/boxon-wine"
TARGET_GREENFIELD="$CACHE_ROOT/boxon-greenfield"
BIN_DIR="${BOXON_BIN_DIR:-$HOME/.cache/boxon-vulkan/bin}"

mkdir -p "$TARGET_VULKAN" "$TARGET_WINE" "$TARGET_GREENFIELD" "$BIN_DIR"

if [ ! -x "$BIN_DIR/dxil-probe" ]; then
    "$SCRIPT_DIR/build-dxil-probe.sh"
fi

echo "==> Building boxon.exe (diag + release) -> $BIN_DIR"
(
    cd "$REPO_ROOT"
    CARGO_TARGET_DIR="$TARGET_VULKAN" cargo +1.98.1 xwin build --profile diag --features diagnostics --target x86_64-pc-windows-msvc -p boxon
    cp "$TARGET_VULKAN/x86_64-pc-windows-msvc/diag/boxon.exe" "$BIN_DIR/boxon.exe"
    cp "$TARGET_VULKAN/x86_64-pc-windows-msvc/diag/boxon.exe" "$BIN_DIR/boxon-diag.exe"

    CARGO_TARGET_DIR="$TARGET_VULKAN" cargo +1.98.1 xwin build --release --target x86_64-pc-windows-msvc -p boxon
    cp "$TARGET_VULKAN/x86_64-pc-windows-msvc/release/boxon.exe" "$BIN_DIR/boxon-release.exe"
)

echo "==> Building libvkback_unix.so -> $BIN_DIR"
(
    cd "$REPO_ROOT/greenfield/wine"
    CARGO_TARGET_DIR="$TARGET_WINE" cargo build --release -p vkback-unix
    cp "$TARGET_WINE/release/libvkback_unix.so" "$BIN_DIR/libvkback_unix.so"
)

echo "==> Building vk-store -> $BIN_DIR"
(
    cd "$REPO_ROOT/greenfield"
    CARGO_TARGET_DIR="$TARGET_GREENFIELD" cargo build --release -p vkback --bin vk-store
    cp "$TARGET_GREENFIELD/release/vk-store" "$BIN_DIR/vk-store"
)

echo "==> Building translate-dir & rect-gs -> $BIN_DIR"
(
    cd "$REPO_ROOT/greenfield/vkback/translate"
    CARGO_TARGET_DIR="$TARGET_GREENFIELD" cargo build --release --bins
    cp "$TARGET_GREENFIELD/release/translate-dir" "$BIN_DIR/translate-dir"
    cp "$TARGET_GREENFIELD/release/rect-gs" "$BIN_DIR/rect-gs"
)

echo "==> Staged binaries in $BIN_DIR:"
ls -lh "$BIN_DIR"
