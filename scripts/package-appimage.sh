#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

STAGE_ONLY=0
CACHE_ROOT="${XDG_CACHE_HOME:-${HOME:-/tmp}/.cache}"
OUT_DIR="${BOXON_APPIMAGE_OUT:-${CACHE_ROOT}/boxon-appimage}"
TARGET_DIR="${CARGO_TARGET_DIR:-${CACHE_ROOT}/cargo-target/boxon-host}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage-only)
      STAGE_ONLY=1
      shift
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

echo "[boxon-appimage] Building release boxon and boxon-gui binaries..."
CARGO_TARGET_DIR="${TARGET_DIR}" cargo build \
    --manifest-path "${REPO_ROOT}/Cargo.toml" \
    --release -p boxon -p boxon-gui

APPDIR="${OUT_DIR}/Boxon.AppDir"
rm -rf "${APPDIR}"
mkdir -p "${APPDIR}/usr/bin" \
    "${APPDIR}/usr/share/applications" \
    "${APPDIR}/usr/share/icons/hicolor/scalable/apps"

install -m 0755 "${TARGET_DIR}/release/boxon" "${APPDIR}/usr/bin/boxon"
install -m 0755 "${TARGET_DIR}/release/boxon-gui" "${APPDIR}/usr/bin/boxon-gui"

ICON_SRC="${REPO_ROOT}/brand/logos/boxon-icon-256.svg"
if [[ -f "${ICON_SRC}" ]]; then
    install -m 0644 "${ICON_SRC}" "${APPDIR}/boxon.svg"
    install -m 0644 "${ICON_SRC}" "${APPDIR}/usr/share/icons/hicolor/scalable/apps/boxon.svg"
fi

cat > "${APPDIR}/boxon.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=Boxon
Comment=Custom Software Runtime Launcher for D3D12.X / Vulkan 1.3
Exec=boxon-gui
Icon=boxon
Categories=Development;System;
Terminal=false
DESKTOP
cp "${APPDIR}/boxon.desktop" "${APPDIR}/usr/share/applications/boxon.desktop"

cat > "${APPDIR}/AppRun" <<'APPRUN'
#!/usr/bin/env bash
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PATH="${HERE}/usr/bin:${PATH}"
exec "${HERE}/usr/bin/boxon-gui" "$@"
APPRUN
chmod 0755 "${APPDIR}/AppRun"

echo "[boxon-appimage] Staged AppDir at ${APPDIR}"

if [[ "${STAGE_ONLY}" -eq 1 ]]; then
    exit 0
fi

if command -v appimagetool >/dev/null 2>&1; then
    ARCH="${ARCH:-x86_64}" appimagetool "${APPDIR}" "${OUT_DIR}/Boxon-${ARCH:-x86_64}.AppImage"
    echo "[boxon-appimage] Built ${OUT_DIR}/Boxon-${ARCH:-x86_64}.AppImage"
else
    echo "[boxon-appimage] 'appimagetool' not found on PATH; AppDir staged cleanly at ${APPDIR}."
    echo "[boxon-appimage] Install appimagetool or re-run with --stage-only to prepare AppDir."
fi
