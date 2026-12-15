#!/usr/bin/env bash
# Verifies that staged Windows PE binaries (.exe / .dll) statically link the MSVC CRT (+crt-static / /MT)
# and do not dynamically import redistributable runtime DLLs (VCRUNTIME140*.dll, MSVCP140*.dll, etc.).
#
#   packaging/check-win-crt.sh <file-or-dir>...
#   packaging/check-win-crt.sh stage/windows stage/usr/lib/boxon/boxon-release.exe
#
# INVARIANT (#479): Windows release binaries must run on a clean Windows install without
# Visual C++ Redistributable pre-installed. Any dynamic import of VCRUNTIME140*.dll or
# MSVCP140*.dll causes 0xC0000135 (STATUS_DLL_NOT_FOUND) before main() and fails this gate.
set -euo pipefail

if [[ "$#" -lt 1 ]]; then
  echo "Usage: $0 <file-or-dir>..." >&2
  exit 2
fi

if command -v objdump >/dev/null 2>&1; then
  OBJDUMP=objdump
elif command -v llvm-objdump >/dev/null 2>&1; then
  OBJDUMP=llvm-objdump
else
  echo "objdump or llvm-objdump is required to inspect PE imports" >&2
  exit 2
fi

is_pe() {
  [[ -f "$1" && ! -L "$1" ]] && [[ "$(head -c 2 "$1" 2>/dev/null | od -An -tx1 | tr -d ' \n')" == "4d5a" ]]
}

bad_crt_imports() {
  "$OBJDUMP" -p "$1" 2>/dev/null \
    | awk '
      /DLL Name:/ {
        dll = $NF
        low = tolower(dll)
        if (low ~ /^(vcruntime140|msvcp140|concrt140|vccorlib140)/) {
          print dll
        }
      }
    ' | sort -u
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
  is_pe "$f" || continue
  checked=$((checked + 1))
  bad="$(bad_crt_imports "$f")"
  if [[ -n "$bad" ]]; then
    printf '  FAIL  %s  imports: %s\n' "$f" "$(echo "$bad" | paste -sd ', ' -)" >&2
    violations=$((violations + 1))
  else
    printf '  ok    %s\n' "$f"
  fi
done

if [[ "$checked" -eq 0 ]]; then
  echo "FAIL: no Windows PE binaries found in $*" >&2
  exit 1
fi

if [[ "$violations" -gt 0 ]]; then
  echo "FAIL: $violations of $checked Windows PE binaries dynamically import MSVC redistributable DLLs (expected +crt-static / /MT; #479)" >&2
  exit 1
fi

echo "Windows static CRT check ok ($checked PE binaries checked)"
