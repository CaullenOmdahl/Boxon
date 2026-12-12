#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 3 ]]; then
  echo "Usage: $0 <version> <stage-dir> <out-dir>" >&2
  exit 2
fi

VERSION="$1"
STAGE_DIR="$(realpath "$2")"
OUT_DIR="$(realpath -m "$3")"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$OUT_DIR"

# 0. Ensure the Wine builtin stub DLLs + unix symlinks are staged for universal
#    `MemoryWineLoadUnixLib` (class 1000) fallback on Wine 8/9/10 & Steam/UMU Proton:
#    `boxon_vkback.dll` -> `libvkback_unix.so` and (#296) `boxon_input.dll` ->
#    `libboxon_input_unix.so`. Both stubs are the same empty DllMain under their own name.
stage_wine_stub() {
  local name="$1" unix_lib="$2"
  local dll="$STAGE_DIR/usr/lib/boxon/wine/x86_64-windows/$name.dll"
  local unix="$STAGE_DIR/usr/lib/boxon/wine/x86_64-unix/$name.so"
  mkdir -p "$(dirname "$dll")" "$(dirname "$unix")"
  if [[ ! -f "$dll" ]]; then
    local tmp
    tmp="$(mktemp -d)"
    cp "$SCRIPT_DIR/wine/boxon_vkback.spec.in" "$tmp/$name.spec"
    winegcc -shared -b x86_64-windows -mno-cygwin \
      "$SCRIPT_DIR/wine/boxon_vkback.c" "$tmp/$name.spec" \
      -o "$dll"
    winebuild --builtin "$dll"
    rm -rf "$tmp"
  fi
  ln -sfn "../../$unix_lib" "$unix"
}
stage_wine_stub boxon_vkback libvkback_unix.so
stage_wine_stub boxon_input libboxon_input_unix.so

# 1. Portable Linux tarball
TAR_ROOT="$(mktemp -d)"
trap 'rm -rf "$TAR_ROOT"' EXIT
TAR_STAGE="$TAR_ROOT/boxon-linux-x86_64"
mkdir -p "$TAR_STAGE/bin" "$TAR_STAGE/lib/boxon"
cp -a "$STAGE_DIR/usr/bin/." "$TAR_STAGE/bin/"
cp -a "$STAGE_DIR/usr/lib/boxon/." "$TAR_STAGE/lib/boxon/"
cp -a "$STAGE_DIR/usr/share/licenses/boxon/LICENSE" "$TAR_STAGE/LICENSE"
# #296: the bundled SDL3's zlib licence (lib/boxon/libSDL3.so.0 came with lib/boxon above).
SDL3_LICENSE="$STAGE_DIR/usr/share/licenses/boxon/SDL3-LICENSE.txt"
if [[ -f "$STAGE_DIR/usr/lib/boxon/libSDL3.so.0" && -f "$SDL3_LICENSE" ]]; then
  cp -a "$SDL3_LICENSE" "$TAR_STAGE/SDL3-LICENSE.txt"
fi
cp -a "$SCRIPT_DIR/boxon.desktop.in" "$TAR_STAGE/boxon.desktop"
cp -a "$STAGE_DIR/usr/share/icons/hicolor/scalable/apps/boxon.svg" "$TAR_STAGE/boxon.svg"
tar -C "$TAR_ROOT" -czf "$OUT_DIR/boxon-linux-x86_64.tar.gz" "boxon-linux-x86_64"

# 2. Arch Linux (.pkg.tar.zst) via native makepkg
ARCH_BUILD="$(mktemp -d)"
cp "$SCRIPT_DIR/arch/PKGBUILD.in" "$ARCH_BUILD/PKGBUILD"
(
  cd "$ARCH_BUILD"
  BOXON_VERSION="$VERSION" BOXON_STAGE_DIR="$STAGE_DIR" PKGDEST="$OUT_DIR" \
    makepkg -f --nodeps --skipinteg --noconfirm
)
rm -rf "$ARCH_BUILD"

# 3. Ubuntu 24.04+ (.deb) and Fedora 40+ (.rpm) via nfpm
NFPM_WORK="$(mktemp -d)"
# #296: the bundled SDL3 and its licence go in at the `@BUNDLED_SDL3@` marker when staged.
: > "$NFPM_WORK/sdl3.yaml"
if [[ -f "$STAGE_DIR/usr/lib/boxon/libSDL3.so.0" && -f "$SDL3_LICENSE" ]]; then
  cat > "$NFPM_WORK/sdl3.yaml" <<'YAML'
  - src: "/stage/usr/lib/boxon/libSDL3.so.0"
    dst: "/usr/lib/boxon/libSDL3.so.0"
    file_info:
      mode: 0755
  - src: "/stage/usr/share/licenses/boxon/SDL3-LICENSE.txt"
    dst: "/usr/share/licenses/boxon/SDL3-LICENSE.txt"
    file_info:
      mode: 0644
YAML
fi
sed -e "s|\${VERSION}|${VERSION}|g" -e "s|\${STAGE_DIR}|/stage|g" \
  -e "/@BUNDLED_SDL3@/r $NFPM_WORK/sdl3.yaml" \
  "$SCRIPT_DIR/nfpm.yaml" > "$NFPM_WORK/nfpm.yaml"
docker run --rm \
  -v "$STAGE_DIR:/stage:ro" \
  -v "$NFPM_WORK:/work:ro" \
  -v "$OUT_DIR:/out:rw" \
  ghcr.io/goreleaser/nfpm:v2.45.0 \
  package --config /work/nfpm.yaml --packager deb --target /out/
docker run --rm \
  -v "$STAGE_DIR:/stage:ro" \
  -v "$NFPM_WORK:/work:ro" \
  -v "$OUT_DIR:/out:rw" \
  ghcr.io/goreleaser/nfpm:v2.45.0 \
  package --config /work/nfpm.yaml --packager rpm --target /out/
rm -rf "$NFPM_WORK"

# 4. Copy staged Windows executables when present
if [[ -f "$STAGE_DIR/windows/boxon-windows-x86_64.exe" ]]; then
  cp -a "$STAGE_DIR/windows/boxon-windows-x86_64.exe" "$OUT_DIR/"
fi
if [[ -f "$STAGE_DIR/windows/boxon-gui-windows-x86_64.exe" ]]; then
  cp -a "$STAGE_DIR/windows/boxon-gui-windows-x86_64.exe" "$OUT_DIR/"
fi

# 5. Checksums manifest
(
  cd "$OUT_DIR"
  rm -f SHA256SUMS.txt
  sha256sum * > SHA256SUMS.txt
)
ls -lh "$OUT_DIR"
