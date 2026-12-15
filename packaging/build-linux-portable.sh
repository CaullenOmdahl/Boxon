#!/usr/bin/env bash
# Local release build for Linux: every Linux binary is compiled in an Ubuntu 22.04 container
# (glibc 2.35), so the .AppImage, .deb, .rpm, .pkg.tar.zst and portable .tar.gz run on glibc 2.35
# and newer. Runs on this machine with podman or docker; no cloud CI, no cloud compute.
#
#   packaging/build-linux-portable.sh [--version X.Y.Z] [--out DIR] [--no-image-build]
#
# Steps:
#   1. builds packaging/Dockerfile.ubuntu2204 (cached after the first run);
#   2. runs packaging/stage-release.sh in it with BOXON_GLIBC_FLOOR_STRICT=1: any staged ELF that
#      imports a glibc symbol newer than 2.35 fails the build (packaging/check-glibc-floor.sh);
#   3. assembles the packages from that stage with packaging/build-release-packages.sh (host side:
#      winegcc builds the Wine builtin stub, makepkg the Arch package, nfpm the .deb / .rpm,
#      appimagetool the AppImage), re-checks the floor on the finished tarball's binaries.
#
# Environment:
#   CONTAINER_ENGINE   podman | docker (default: podman when installed, else docker)
#   BOXON_CACHE        build cache (cargo registry, targets, xwin SDK); default ~/.cache/boxon-release
#   BOXON_GLIBC_FLOOR  glibc floor the check enforces (default 2.35)
#   BUILD_JOBS         parallel jobs inside the container (default 5)
#   APPIMAGETOOL       path to appimagetool; unset: PATH, else downloaded into $BOXON_CACHE
#   APPIMAGETOOL_URL   where to download it from (default: the pinned release below)
#   BOXON_REQUIRE_APPIMAGE=1   fail instead of skipping when no AppImage can be built
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE="${BOXON_CACHE:-$HOME/.cache/boxon-release}"
FLOOR="${BOXON_GLIBC_FLOOR:-2.35}"
JOBS="${BUILD_JOBS:-5}"
IMAGE="boxon-build-ubuntu2204"
APPIMAGETOOL_URL="${APPIMAGETOOL_URL:-https://github.com/AppImage/appimagetool/releases/download/1.9.0/appimagetool-x86_64.AppImage}"
VERSION="$(sed -n '/^\[workspace.package\]/,/^\[/{s/^version *= *"\(.*\)"/\1/p}' "$REPO/Cargo.toml" | head -n 1)"
OUT="$REPO/dist/linux"
BUILD_IMAGE=1

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --version) VERSION="${2:?--version needs a value}"; shift 2 ;;
    --out) OUT="$(realpath -m "${2:?--out needs a value}")"; shift 2 ;;
    --no-image-build) BUILD_IMAGE=0; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$VERSION" ]] || { echo "no version: pass --version" >&2; exit 2; }

ENGINE="${CONTAINER_ENGINE:-}"
if [[ -z "$ENGINE" ]]; then
  if command -v podman >/dev/null 2>&1; then ENGINE=podman
  elif command -v docker >/dev/null 2>&1; then ENGINE=docker
  else echo "neither podman nor docker is installed" >&2; exit 2
  fi
fi
export CONTAINER_ENGINE="$ENGINE"

TOOLCHAIN="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$REPO/rust-toolchain.toml")"
mkdir -p "$CACHE"/{cargo-registry,cargo-git,target,xwin} "$OUT"
STAGE="$CACHE/stage-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$STAGE"

echo "==> $ENGINE image $IMAGE (Ubuntu 22.04, glibc 2.35, Rust $TOOLCHAIN)"
if [[ "$BUILD_IMAGE" -eq 1 ]]; then
  "$ENGINE" build -f "$REPO/packaging/Dockerfile.ubuntu2204" -t "$IMAGE" \
    --build-arg "RUST_TOOLCHAIN=$TOOLCHAIN" --build-arg "BUILD_JOBS=$JOBS" "$REPO/packaging"
fi

# The container runs as the invoking user so nothing it writes is root-owned. Podman rootless maps
# that user with keep-id; Docker takes --user directly.
USER_ARGS=(--user "$(id -u):$(id -g)")
[[ "$ENGINE" == "podman" ]] && USER_ARGS=(--userns=keep-id --user "$(id -u):$(id -g)")

echo "==> stage-release.sh in the container -> $STAGE"
"$ENGINE" run --rm "${USER_ARGS[@]}" \
  -v "$REPO:/src" \
  -v "$STAGE:/stage" \
  -v "$CACHE/cargo-registry:/opt/cargo/registry" \
  -v "$CACHE/cargo-git:/opt/cargo/git" \
  -v "$CACHE/target:/cache/target" \
  -v "$CACHE/xwin:/cache/xwin" \
  -e CARGO_TARGET_ROOT=/cache/target \
  -e CARGO_BUILD_JOBS="$JOBS" \
  -e BOXON_GLIBC_FLOOR="$FLOOR" \
  -e BOXON_GLIBC_FLOOR_STRICT=1 \
  -e BOXON_SKIP_WIN_DXIL_PROBE=1 \
  -e HOME=/tmp/boxon-home \
  -w /src \
  "$IMAGE" \
  bash -c 'mkdir -p "$HOME" && git config --global --add safe.directory /src && exec packaging/stage-release.sh /stage'

# INVARIANT (#370): build Windows C++ dxil-probe.exe + dxil-spirv-c-shared.dll on the host so
# modern Clang 19+ compiles the cargo-xwin MSVC STL headers (PE32+ binaries have no glibc deps).
echo "==> Windows dxil-probe + dxil-spirv-c-shared.dll (host clang-cl)"
BOXON_BIN_DIR="$STAGE/windows" "$REPO/tools/build-dxil-probe.sh" --windows
"$REPO/packaging/check-win-crt.sh" "$STAGE/windows"

# appimagetool: $APPIMAGETOOL, else PATH, else a pinned release downloaded once into the cache.
if [[ -z "${APPIMAGETOOL:-}" ]]; then
  APPIMAGETOOL="$(command -v appimagetool || true)"
fi
if [[ -z "$APPIMAGETOOL" ]]; then
  APPIMAGETOOL="$CACHE/appimagetool-x86_64.AppImage"
  if [[ ! -x "$APPIMAGETOOL" ]]; then
    echo "==> downloading appimagetool ($APPIMAGETOOL_URL)"
    if curl -fsSL -o "$APPIMAGETOOL.tmp" "$APPIMAGETOOL_URL"; then
      chmod +x "$APPIMAGETOOL.tmp"
      mv -f "$APPIMAGETOOL.tmp" "$APPIMAGETOOL"
    else
      rm -f "$APPIMAGETOOL.tmp"
      APPIMAGETOOL=""
      echo "    download failed: no AppImage unless APPIMAGETOOL is set" >&2
    fi
  fi
fi
export APPIMAGETOOL

echo "==> packages -> $OUT"
"$REPO/packaging/build-release-packages.sh" "$VERSION" "$STAGE" "$OUT"

# The floor was enforced on the stage inside the container; assert it on the portable tarball too,
# so what users download is what was checked.
CHECK="$(mktemp -d)"
trap 'rm -rf "$CHECK"' EXIT
tar -C "$CHECK" -xzf "$OUT/boxon-linux-x86_64.tar.gz"
BOXON_GLIBC_FLOOR_STRICT=1 "$REPO/packaging/check-glibc-floor.sh" "$FLOOR" "$CHECK"

echo "==> done: $OUT (stage kept in $STAGE; delete it when finished)"
