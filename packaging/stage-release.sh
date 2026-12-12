#!/usr/bin/env bash
# Builds every release target from this checkout and lays them out as the FHS stage that
# build-release-packages.sh packages. Nothing is copied from an earlier build: every binary is
# rebuilt here (release profile, --locked), so a release can never ship a stale target.
#
#   packaging/stage-release.sh <stage-dir>
#
# Targets:
#   usr/bin/{boxon,boxon-gui,boxon-bench,boxon-save-tool}          native Linux (cargo --release)
#   usr/lib/boxon/boxon-release.exe                                  Windows guest runtime (xwin)
#   usr/lib/boxon/{libvkback_unix.so,libboxon_input_unix.so,vk-store,translate-dir,rect-gs} tools/build-boxon-vulkan.sh
#   windows/boxon-windows-x86_64.exe, windows/boxon-gui-windows-x86_64.exe  Windows (xwin)
# The Wine builtin stub (usr/lib/boxon/wine/...) is made by build-release-packages.sh.
set -euo pipefail

if [[ "$#" -ne 1 ]]; then
  echo "Usage: $0 <stage-dir>" >&2
  exit 2
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="$(realpath -m "$1")"
if [[ -e "$STAGE" && -n "$(ls -A "$STAGE" 2>/dev/null)" ]]; then
  echo "stage dir $STAGE is not empty; use a fresh one" >&2
  exit 2
fi
TOOLCHAIN_XWIN="${TOOLCHAIN_XWIN:-+1.98.1}"
TARGET_ROOT="${CARGO_TARGET_ROOT:-$HOME/.cache/cargo-target/release-stage}"
RUNTIME_BIN="$(mktemp -d)"
trap 'rm -rf "$RUNTIME_BIN"' EXIT

cd "$REPO"
mkdir -p "$STAGE/usr/bin" "$STAGE/usr/lib/boxon" "$STAGE/windows" \
  "$STAGE/usr/share/applications" "$STAGE/usr/share/icons/hicolor/scalable/apps" \
  "$STAGE/usr/share/licenses/boxon"

echo "==> native Linux apps"
CARGO_TARGET_DIR="$TARGET_ROOT/linux" cargo build --release --locked \
  -p boxon -p boxon-gui -p boxon-bench -p boxon-save-tool
for b in boxon boxon-gui boxon-bench boxon-save-tool; do
  install -Dm755 "$TARGET_ROOT/linux/release/$b" "$STAGE/usr/bin/$b"
done

echo "==> Windows apps (xwin)"
CARGO_TARGET_DIR="$TARGET_ROOT/windows" cargo $TOOLCHAIN_XWIN xwin build --release --locked \
  --target x86_64-pc-windows-msvc -p boxon -p boxon-gui
WIN="$TARGET_ROOT/windows/x86_64-pc-windows-msvc/release"
install -Dm755 "$WIN/boxon.exe" "$STAGE/windows/boxon-windows-x86_64.exe"
install -Dm755 "$WIN/boxon-gui.exe" "$STAGE/windows/boxon-gui-windows-x86_64.exe"

echo "==> guest runtime + vkback (build-boxon-vulkan.sh, release profile)"
BOXON_BIN_DIR="$RUNTIME_BIN" CARGO_TARGET_ROOT="$TARGET_ROOT/runtime" ./tools/build-boxon-vulkan.sh
for b in boxon-release.exe libvkback_unix.so libboxon_input_unix.so vk-store translate-dir rect-gs; do
  install -Dm755 "$RUNTIME_BIN/$b" "$STAGE/usr/lib/boxon/$b"
done

echo "==> desktop entry, icon, licence"
install -Dm644 packaging/boxon.desktop.in "$STAGE/usr/share/applications/boxon.desktop"
install -Dm644 brand/logos/boxon-icon-16.svg "$STAGE/usr/share/icons/hicolor/scalable/apps/boxon.svg"
install -Dm644 LICENSE "$STAGE/usr/share/licenses/boxon/LICENSE"

echo "==> staged from $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (dirty tree)')"
find "$STAGE" -type f -printf '%10s  %P\n' | sort -k2
