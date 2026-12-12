#!/usr/bin/env bash
# Reports the highest GLIBC_x.y symbol version each ELF binary needs and compares it with a floor.
#
#   packaging/check-glibc-floor.sh <floor> <file-or-dir>...
#   packaging/check-glibc-floor.sh 2.35 stage/usr/bin stage/usr/lib/boxon
#
# <floor> is the oldest glibc the packages must run on (2.35 = Ubuntu 22.04). Directories are
# searched recursively for ELF files (symlinks and non-ELF files are skipped). A binary that needs
# a newer glibc than the floor is a violation: it prints a warning and the script exits 0, unless
# BOXON_GLIBC_FLOOR_STRICT=1, which makes any violation exit 1. Releases must be built in the
# glibc-2.35 container (packaging/build-linux-portable.sh), which sets the strict mode; a build on
# a rolling-release host (CachyOS, Arch, Fedora) will report its own, newer glibc here.
set -euo pipefail

if [[ "$#" -lt 2 ]]; then
  echo "Usage: $0 <floor, e.g. 2.35> <file-or-dir>..." >&2
  exit 2
fi
FLOOR="$1"
shift
if ! [[ "$FLOOR" =~ ^[0-9]+(\.[0-9]+)+$ ]]; then
  echo "floor must look like 2.35, got '$FLOOR'" >&2
  exit 2
fi
STRICT="${BOXON_GLIBC_FLOOR_STRICT:-0}"
command -v objdump >/dev/null || { echo "objdump (binutils) is required" >&2; exit 2; }

# Highest GLIBC_x.y version the undefined (imported) symbols of an ELF file are bound to.
max_glibc() {
  objdump -T "$1" 2>/dev/null \
    | awk '/\*UND\*/ { if (match($0, /GLIBC_[0-9][0-9.]*/)) print substr($0, RSTART + 6, RLENGTH - 6) }' \
    | sort -uV | tail -n 1
}

is_elf() {
  [[ -f "$1" && ! -L "$1" ]] && [[ "$(head -c 4 "$1" 2>/dev/null | od -An -c | tr -d ' ')" == '177ELF' ]]
}

files=()
for target in "$@"; do
  if [[ -d "$target" ]]; then
    while IFS= read -r -d '' f; do files+=("$f"); done < <(find "$target" -type f -print0 | sort -z)
  elif [[ -e "$target" ]]; then
    files+=("$target")
  else
    echo "no such path: $target" >&2
    exit 2
  fi
done

checked=0
violations=0
for f in "${files[@]}"; do
  is_elf "$f" || continue
  checked=$((checked + 1))
  need="$(max_glibc "$f")"
  if [[ -z "$need" ]]; then
    printf '  %-10s %s\n' "-" "$f"
  elif [[ "$(printf '%s\n%s\n' "$need" "$FLOOR" | sort -V | tail -n 1)" != "$FLOOR" ]]; then
    printf '  %-10s %s  (> floor %s)\n' "GLIBC_$need" "$f" "$FLOOR"
    violations=$((violations + 1))
  else
    printf '  %-10s %s\n' "GLIBC_$need" "$f"
  fi
done

if [[ "$violations" -gt 0 ]]; then
  msg="$violations of $checked binaries need a glibc newer than $FLOOR; build in the glibc-$FLOOR container (packaging/build-linux-portable.sh)"
  if [[ "$STRICT" = "1" ]]; then
    echo "FAIL: $msg" >&2
    exit 1
  fi
  echo "WARN: $msg" >&2
else
  echo "glibc floor $FLOOR ok ($checked binaries checked)"
fi
