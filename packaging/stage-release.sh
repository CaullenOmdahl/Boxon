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
#   usr/lib/boxon/{dxil-probe,libdxil-spirv-c-shared.so.2}           the shader translator (RUNPATH $ORIGIN, no build-host path)
#   usr/lib/boxon/libSDL3.so.0 + usr/share/licenses/boxon/SDL3-LICENSE.txt   the build host's SDL3 (#296), when it has one
#   windows/boxon-windows-x86_64.exe, windows/boxon-gui-windows-x86_64.exe  Windows (xwin)
#   windows/{vk-store.exe,translate-dir.exe,rect-gs.exe,dxil-probe.exe,dxil-spirv-c-shared.dll} Windows shader toolchain (#370)
# Every staged Linux ELF is checked against a glibc symbol floor (packaging/check-glibc-floor.sh,
# BOXON_GLIBC_FLOOR, default 2.35): a warning on a developer machine, a failure under
# BOXON_GLIBC_FLOOR_STRICT=1 (packaging/build-linux-portable.sh sets it in the 22.04 container).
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

echo "==> Windows apps + vk-store (xwin)"
CARGO_TARGET_DIR="$TARGET_ROOT/windows" cargo $TOOLCHAIN_XWIN xwin build --release --locked \
  --target x86_64-pc-windows-msvc -p boxon -p boxon-gui -p vkback --bin boxon --bin boxon-gui --bin vk-store
WIN="$TARGET_ROOT/windows/x86_64-pc-windows-msvc/release"
install -Dm755 "$WIN/boxon.exe" "$STAGE/windows/boxon-windows-x86_64.exe"
install -Dm755 "$WIN/boxon-gui.exe" "$STAGE/windows/boxon-gui-windows-x86_64.exe"
install -Dm755 "$WIN/vk-store.exe" "$STAGE/windows/vk-store.exe"

# Rule 3 / INVARIANT (#370): build `-p translate-dir` in its own separate cargo invocation so
# `boxon-vkshader/diagnostics` does not unify into `boxon` / `vkback`.
echo "==> Windows translate-dir & rect-gs (xwin, isolated invocation)"
CARGO_TARGET_DIR="$TARGET_ROOT/windows" cargo $TOOLCHAIN_XWIN xwin build --release --locked \
  --target x86_64-pc-windows-msvc -p translate-dir --bins
install -Dm755 "$WIN/translate-dir.exe" "$STAGE/windows/translate-dir.exe"
install -Dm755 "$WIN/rect-gs.exe" "$STAGE/windows/rect-gs.exe"

# INVARIANT (#370): Ubuntu 22.04's apt clang-14 cannot compile C++23 MSVC STL headers in modern
# cargo-xwin SDKs (STL1000 requires Clang 19+). Windows PE32+ binaries carry no glibc dependency,
# so `build-linux-portable.sh` sets BOXON_SKIP_WIN_DXIL_PROBE=1 in the container and runs
# `tools/build-dxil-probe.sh --windows` on the host immediately afterward.
if [[ "${BOXON_SKIP_WIN_DXIL_PROBE:-0}" != "1" ]]; then
  echo "==> Windows dxil-probe + dxil-spirv-c-shared.dll (#370)"
  BOXON_BIN_DIR="$STAGE/windows" ./tools/build-dxil-probe.sh --windows
fi

echo "==> guest runtime + vkback (build-boxon-vulkan.sh, release profile)"
BOXON_BIN_DIR="$RUNTIME_BIN" CARGO_TARGET_ROOT="$TARGET_ROOT/runtime" ./tools/build-boxon-vulkan.sh
for b in boxon-release.exe libvkback_unix.so libboxon_input_unix.so vk-store translate-dir rect-gs \
  dxil-probe libdxil-spirv-c-shared.so.2; do
  install -Dm755 "$RUNTIME_BIN/$b" "$STAGE/usr/lib/boxon/$b"
done
# #296: the build host's SDL3, bundled next to libboxon_input_unix.so (which loads it before the
# system's), with its zlib licence. Without one on the build host the packages rely on the system's.
if [[ -f "$RUNTIME_BIN/libSDL3.so.0" ]]; then
  install -Dm755 "$RUNTIME_BIN/libSDL3.so.0" "$STAGE/usr/lib/boxon/libSDL3.so.0"
  install -Dm644 packaging/licenses/SDL3-LICENSE.txt "$STAGE/usr/share/licenses/boxon/SDL3-LICENSE.txt"
else
  rm -f "$STAGE/usr/lib/boxon/libSDL3.so.0" "$STAGE/usr/share/licenses/boxon/SDL3-LICENSE.txt"
  echo "==> no SDL3 on the build host: the packages use the system's libSDL3.so.0" >&2
fi

echo "==> desktop entry, icon, licence"
install -Dm644 packaging/boxon.desktop.in "$STAGE/usr/share/applications/boxon.desktop"
install -Dm644 brand/logos/boxon-icon-16.svg "$STAGE/usr/share/icons/hicolor/scalable/apps/boxon.svg"
install -Dm644 LICENSE "$STAGE/usr/share/licenses/boxon/LICENSE"
# #405: the brand typefaces are compiled into boxon-gui; the OFL 1.1 asks their licence to travel with them.
for ofl in crates/boxon-ui/ui/fonts/*-OFL.txt; do
  install -Dm644 "$ofl" "$STAGE/usr/share/licenses/boxon/fonts/$(basename "$ofl")"
done

echo "==> glibc symbol floor"
"$REPO/packaging/check-glibc-floor.sh" "${BOXON_GLIBC_FLOOR:-2.35}" "$STAGE/usr/bin" "$STAGE/usr/lib/boxon"

# INVARIANT (#479): every staged Windows PE binary must statically link the MSVC CRT (+crt-static / /MT)
# with zero dynamic imports on VCRUNTIME140*.dll or MSVCP140*.dll.
echo "==> Windows static CRT check"
"$REPO/packaging/check-win-crt.sh" "$STAGE/windows" "$STAGE/usr/lib/boxon/boxon-release.exe"

echo "==> staged from $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (dirty tree)')"
find "$STAGE" -type f -printf '%10s  %P\n' | sort -k2
