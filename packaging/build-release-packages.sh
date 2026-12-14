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
# #405: the OFL licences of the brand typefaces compiled into boxon-gui.
cp -a "$STAGE_DIR/usr/share/licenses/boxon/fonts" "$TAR_STAGE/font-licenses"
# #296: the bundled SDL3's zlib licence (lib/boxon/libSDL3.so.0 came with lib/boxon above).
SDL3_LICENSE="$STAGE_DIR/usr/share/licenses/boxon/SDL3-LICENSE.txt"
if [[ -f "$STAGE_DIR/usr/lib/boxon/libSDL3.so.0" && -f "$SDL3_LICENSE" ]]; then
  cp -a "$SDL3_LICENSE" "$TAR_STAGE/SDL3-LICENSE.txt"
fi
# A tarball has no fixed install path, so it ships no desktop file with a hardcoded Exec: the
# installer script writes the entry (absolute path of the extracted folder) on request.
cp -a "$SCRIPT_DIR/install-desktop-entry.sh" "$TAR_STAGE/install-desktop-entry.sh"
cp -a "$STAGE_DIR/usr/share/icons/hicolor/scalable/apps/boxon.svg" "$TAR_STAGE/boxon.svg"
tar -C "$TAR_ROOT" -czf "$OUT_DIR/boxon-linux-x86_64.tar.gz" "boxon-linux-x86_64"

# 1b. AppImage: the same FHS stage as an AppDir. It bundles Boxon's own files (including the
#     SDL3 and dxil-spirv libraries) and relies on the host's fontconfig / XKB / EGL /
#     Vulkan loader, like the packages do. Needs appimagetool ($APPIMAGETOOL or on PATH);
#     BOXON_REQUIRE_APPIMAGE=1 turns a missing one into an error.
APPIMAGETOOL="${APPIMAGETOOL:-$(command -v appimagetool || true)}"
if [[ -n "$APPIMAGETOOL" ]]; then
  APPDIR="$(mktemp -d)/Boxon.AppDir"
  mkdir -p "$APPDIR/usr"
  cp -a "$STAGE_DIR/usr/bin" "$STAGE_DIR/usr/lib" "$STAGE_DIR/usr/share" "$APPDIR/usr/"
  install -Dm644 "$SCRIPT_DIR/boxon.desktop.in" "$APPDIR/boxon.desktop"
  install -Dm644 "$STAGE_DIR/usr/share/icons/hicolor/scalable/apps/boxon.svg" "$APPDIR/boxon.svg"
  ln -sf boxon.svg "$APPDIR/.DirIcon"
  # AppRun runs boxon-gui from the mounted image; the guest runtime, vk-store, translate-dir,
  # dxil-probe, the Wine builtin stub and SDL3 are in usr/lib/boxon, the layout the packages
  # install under /usr/lib/boxon.
  cat > "$APPDIR/AppRun" <<'APPRUN'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
export PATH="$HERE/usr/bin:$PATH"
export BOXON_BIN_DIR="${BOXON_BIN_DIR:-$HERE/usr/lib/boxon}"
exec "$HERE/usr/bin/boxon-gui" "$@"
APPRUN
  chmod 755 "$APPDIR/AppRun"
  ARCH=x86_64 "$APPIMAGETOOL" --appimage-extract-and-run "$APPDIR" "$OUT_DIR/Boxon-$VERSION-x86_64.AppImage"
  rm -rf "$(dirname "$APPDIR")"
elif [[ "${BOXON_REQUIRE_APPIMAGE:-0}" == "1" ]]; then
  echo "appimagetool not found (set APPIMAGETOOL or put it on PATH)" >&2
  exit 1
else
  echo "==> no appimagetool: skipping the AppImage" >&2
fi

# 2. Arch Linux (.pkg.tar.zst) via native makepkg
ARCH_BUILD="$(mktemp -d)"
cp "$SCRIPT_DIR/arch/PKGBUILD.in" "$ARCH_BUILD/PKGBUILD"
(
  cd "$ARCH_BUILD"
  BOXON_VERSION="$VERSION" BOXON_STAGE_DIR="$STAGE_DIR" PKGDEST="$OUT_DIR" \
    makepkg -f --nodeps --skipinteg --noconfirm
)
rm -rf "$ARCH_BUILD"

# 3. Ubuntu 22.04+ (.deb) and Fedora 40+ (.rpm) via nfpm: a local nfpm when there is one (the
#    release container has it), else its container image under podman or docker.
if command -v nfpm >/dev/null 2>&1; then
  NFPM_STAGE_REF="$STAGE_DIR"
  NFPM_RUN() { (cd "$NFPM_WORK" && nfpm "$@"); }
else
  ENGINE="${CONTAINER_ENGINE:-$(command -v podman >/dev/null 2>&1 && echo podman || echo docker)}"
  NFPM_STAGE_REF="/stage"
  NFPM_RUN() {
    "$ENGINE" run --rm \
      -v "$STAGE_DIR:/stage:ro" \
      -v "$NFPM_WORK:/work:ro" \
      -v "$OUT_DIR:/out:rw" \
      ghcr.io/goreleaser/nfpm:v2.45.0 "$@"
  }
fi
NFPM_WORK="$(mktemp -d)"
NFPM_TARGET="/out/"
[[ "$NFPM_STAGE_REF" == "$STAGE_DIR" ]] && NFPM_TARGET="$OUT_DIR/"
NFPM_CONFIG="/work/nfpm.yaml"
[[ "$NFPM_STAGE_REF" == "$STAGE_DIR" ]] && NFPM_CONFIG="$NFPM_WORK/nfpm.yaml"
# #296: the bundled SDL3 and its licence go in at the `@BUNDLED_SDL3@` marker when staged.
: > "$NFPM_WORK/sdl3.yaml"
if [[ -f "$STAGE_DIR/usr/lib/boxon/libSDL3.so.0" && -f "$SDL3_LICENSE" ]]; then
  cat > "$NFPM_WORK/sdl3.yaml" <<YAML
  - src: "$NFPM_STAGE_REF/usr/lib/boxon/libSDL3.so.0"
    dst: "/usr/lib/boxon/libSDL3.so.0"
    file_info:
      mode: 0755
  - src: "$NFPM_STAGE_REF/usr/share/licenses/boxon/SDL3-LICENSE.txt"
    dst: "/usr/share/licenses/boxon/SDL3-LICENSE.txt"
    file_info:
      mode: 0644
YAML
fi
sed -e "s|\${VERSION}|${VERSION}|g" -e "s|\${STAGE_DIR}|$NFPM_STAGE_REF|g" \
  -e "/@BUNDLED_SDL3@/r $NFPM_WORK/sdl3.yaml" \
  "$SCRIPT_DIR/nfpm.yaml" > "$NFPM_WORK/nfpm.yaml"
NFPM_RUN package --config "$NFPM_CONFIG" --packager deb --target "$NFPM_TARGET"
NFPM_RUN package --config "$NFPM_CONFIG" --packager rpm --target "$NFPM_TARGET"
rm -rf "$NFPM_WORK"

# 4. Copy staged Windows executables and assemble self-contained boxon-windows-x86_64.zip (#370)
if [[ -f "$STAGE_DIR/windows/boxon-windows-x86_64.exe" ]]; then
  cp -a "$STAGE_DIR/windows/boxon-windows-x86_64.exe" "$OUT_DIR/"
fi
if [[ -f "$STAGE_DIR/windows/boxon-gui-windows-x86_64.exe" ]]; then
  cp -a "$STAGE_DIR/windows/boxon-gui-windows-x86_64.exe" "$OUT_DIR/"
  # #405: the bare Windows GUI download carries the brand typefaces compiled in; their OFL 1.1
  # licences go out beside it as one text asset.
  cat "$STAGE_DIR"/usr/share/licenses/boxon/fonts/*-OFL.txt > "$OUT_DIR/boxon-gui-font-licenses.txt"
fi
if [[ -f "$STAGE_DIR/windows/boxon-gui-windows-x86_64.exe" && -f "$STAGE_DIR/windows/boxon-windows-x86_64.exe" ]]; then
  WIN_ZIP_ROOT="$(mktemp -d)"
  WIN_BUNDLE="$WIN_ZIP_ROOT/boxon-windows-x86_64"
  mkdir -p "$WIN_BUNDLE"
  cp -a "$STAGE_DIR/windows/boxon-gui-windows-x86_64.exe" "$WIN_BUNDLE/boxon-gui.exe"
  cp -a "$STAGE_DIR/windows/boxon-windows-x86_64.exe" "$WIN_BUNDLE/boxon.exe"
  for tool in vk-store.exe translate-dir.exe rect-gs.exe dxil-probe.exe dxil-spirv-c-shared.dll; do
    if [[ -f "$STAGE_DIR/windows/$tool" ]]; then
      cp -a "$STAGE_DIR/windows/$tool" "$WIN_BUNDLE/$tool"
    fi
  done
  cp -a "$STAGE_DIR/usr/share/licenses/boxon/LICENSE" "$WIN_BUNDLE/LICENSE"
  cp -a "$OUT_DIR/boxon-gui-font-licenses.txt" "$WIN_BUNDLE/boxon-gui-font-licenses.txt"
  cp -a "$SCRIPT_DIR/README-Windows.txt" "$WIN_BUNDLE/README-Windows.txt"
  python3 - "$WIN_ZIP_ROOT" "$OUT_DIR/boxon-windows-x86_64.zip" <<'PY'
import os, sys, zipfile

root, out_zip = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root)
            zf.write(full, rel)
PY
  rm -rf "$WIN_ZIP_ROOT"
fi

# 5. Checksums manifest
(
  cd "$OUT_DIR"
  rm -f SHA256SUMS.txt
  sha256sum * > SHA256SUMS.txt
)
ls -lh "$OUT_DIR"
