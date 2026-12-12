#!/usr/bin/env bash
# Portable tarball only: registers boxon-gui from this extracted folder in the desktop menu.
#
#   ./install-desktop-entry.sh            # writes ~/.local/share/applications/boxon.desktop
#   ./install-desktop-entry.sh --remove
#
# The packages (.deb / .rpm / .pkg.tar.zst) install /usr/share/applications/boxon.desktop with
# `Exec=boxon-gui` on PATH; a tarball has no fixed install path, so the entry is written here with
# the absolute path of the folder it was extracted to. Move the folder, run this again.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ENTRY="$APPS/boxon.desktop"

if [[ "${1:-}" == "--remove" ]]; then
  rm -f "$ENTRY"
  echo "removed $ENTRY"
  exit 0
fi
if [[ ! -x "$HERE/bin/boxon-gui" ]]; then
  echo "bin/boxon-gui not found next to this script ($HERE)" >&2
  exit 1
fi

mkdir -p "$APPS"
cat > "$ENTRY" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Boxon
Comment=Custom Xbox Series X|S Software Runtime
Exec="$HERE/bin/boxon-gui"
Icon=$HERE/boxon.svg
Terminal=false
Categories=Game;Emulator;
DESKTOP
chmod 644 "$ENTRY"
echo "wrote $ENTRY (Exec=$HERE/bin/boxon-gui)"
