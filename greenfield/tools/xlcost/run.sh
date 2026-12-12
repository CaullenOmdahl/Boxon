#!/usr/bin/env bash
# run.sh <worktree> <out dir>: the translation-cost data of one translator build, offline.
#  1. builds translate-dir and vk-xlcost from <worktree> (build lock),
#  2. translates every store container (<scratch>/known-wrong/xl/all, 19,112) into <out>/tr (build lock, 6 jobs),
#  3. compiles every compute shader with RADV and writes <out>/host.tsv (vk-xlcost, 6 jobs, GPU driver compiles only;
#     a build's worth of CPU, so under the build lock too: it waits while the user plays; and under the GPU run
#     lock, /tmp/boxon-smoke-gate.lock, since RADV compiles on the GPU device).
# Then: python3 greenfield/tools/xlcost/rank.py <out> > rank.md (console counts, GPU ms). SKIP_TR=1 reuses <out>/tr.
set -euo pipefail
W=$(realpath "$1"); OUT=$(realpath -m "$2"); mkdir -p "$OUT"
# Build lock: one heavy build/translate at a time on this host (a CPU courtesy, separate from the GPU run lock).
# `B <name> <cmd...>` runs <cmd> under it; <name> only labels the wait message.
B() { local name=$1; shift; flock -n /tmp/boxon-build.lock true 2>/dev/null || echo "[xlcost] $name waiting for /tmp/boxon-build.lock" >&2; flock /tmp/boxon-build.lock "$@"; }
ALL=${ALL:?ALL=<folder of the shader containers>}
N=$(basename "$OUT")
TARGET="${CARGO_TARGET_DIR:-$W/target}"
( cd "$W" && B xlcost-td-$N cargo build --release -p translate-dir --bins -j 6 ) > "$OUT/build-td.log" 2>&1 || { tail -20 "$OUT/build-td.log"; exit 1; }
( cd "$W" && B xlcost-vk-$N cargo build --release -p vkback --bin vk-xlcost -j 6 ) > "$OUT/build-vk.log" 2>&1 || { tail -20 "$OUT/build-vk.log"; exit 1; }
if [ -z "${SKIP_TR:-}" ]; then
  rm -rf "$OUT/tr"
  B xlcost-xl-$N env RAYON_NUM_THREADS=6 BOXON_SHADER_LOOP_LIMIT=4096 "$TARGET/release/translate-dir" "$ALL" "$OUT/tr" > "$OUT/translate.log" 2>&1
  echo "translate: $(tail -n 1 "$OUT/translate.log"); failures $(wc -l < "$OUT/tr/failures.tsv")"
fi
# RADV compiles on the GPU device: the GPU run lock (#306) is taken inside the build-locked command, so
# the lock is never held while this script waits for the build lock.
B xlcost-xc-$N bash -c '. "$1"; boxon_gpu_lock xlcost || exit 1; shift; exec nice -n 10 "$@"' _ \
  "$(dirname "$0")/../../../tools/lib/gpu-lock.sh" \
  "$TARGET/release/vk-xlcost" "$OUT/tr" "$OUT/host.tsv" --jobs ${JOBS:-6} ${ISA:+--isa "$OUT/isa"} 2> "$OUT/xlcost.log" \
  || { tail -n 3 "$OUT/xlcost.log" >&2; exit 1; } # a GPU-lock timeout or a vk-xlcost failure, not a silent exit
tail -n 1 "$OUT/xlcost.log"
