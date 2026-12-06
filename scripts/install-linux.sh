#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PREFIX_BIN="${XDG_BIN_HOME:-${HOME}/.local/bin}"
DATA_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}"
UNINSTALL=0

usage() {
  cat <<'USAGE'
Install or uninstall Boxon desktop binaries, icon, and launcher entry.

Options:
  --prefix <bin-dir>   Install executables into <bin-dir> (default: ~/.local/bin)
  --uninstall          Remove previously installed binaries, icon, and desktop entry
  -h, --help           Show this help message
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)
      PREFIX_BIN="$2"
      shift 2
      ;;
    --uninstall)
      UNINSTALL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

APPS_DIR="${DATA_DIR}/applications"
ICONS_DIR="${DATA_DIR}/icons/hicolor/scalable/apps"
BINS=(boxon boxon-gui boxon-bench boxon-save-tool)

if [[ "${UNINSTALL}" -eq 1 ]]; then
  for bin in "${BINS[@]}"; do
    rm -f "${PREFIX_BIN}/${bin}"
  done
  rm -f "${ICONS_DIR}/boxon.svg" "${APPS_DIR}/boxon.desktop"
  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${APPS_DIR}" >/dev/null 2>&1 || true
  fi
  echo "[boxon] Uninstalled binaries from ${PREFIX_BIN} and desktop entry from ${APPS_DIR}"
  exit 0
fi

mkdir -p "${PREFIX_BIN}" "${APPS_DIR}" "${ICONS_DIR}"

for bin in "${BINS[@]}"; do
  if [[ -f "${SCRIPT_DIR}/${bin}" ]]; then
    install -m 0755 "${SCRIPT_DIR}/${bin}" "${PREFIX_BIN}/${bin}"
  fi
done

if [[ -f "${SCRIPT_DIR}/boxon.svg" ]]; then
  install -m 0644 "${SCRIPT_DIR}/boxon.svg" "${ICONS_DIR}/boxon.svg"
fi

cat > "${APPS_DIR}/boxon.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Boxon
Comment=Custom Software Runtime Launcher for D3D12.X / Vulkan 1.3
Exec=${PREFIX_BIN}/boxon-gui
Icon=boxon
Categories=Game;Utility;
Terminal=false
DESKTOP

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${APPS_DIR}" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q "${DATA_DIR}/icons/hicolor" >/dev/null 2>&1 || true
fi

echo "[boxon] Installed Boxon into ${PREFIX_BIN}"
echo "[boxon] Desktop launcher written to ${APPS_DIR}/boxon.desktop"
case ":${PATH}:" in
  *":${PREFIX_BIN}:"*) ;;
  *) echo "[boxon] Tip: add ${PREFIX_BIN} to your PATH to launch 'boxon-gui' from a terminal." ;;
esac
