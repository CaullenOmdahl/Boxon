#!/usr/bin/env bash
# run.sh <worktree> <out dir>: the translation-cost data of one translator build, offline.
#  1. builds translate-dir and vk-xlcost from <worktree> (build lock),
#  2. translates every store container (<scratch>/known-wrong/xl/all, 19,112) into <out>/tr (build lock, 6 jobs),
#  3. compiles every compute shader with RADV and writes <out>/host.tsv (vk-xlcost, 6 jobs, GPU driver compiles only;
#     a build's worth of CPU, so under the build lock too: it waits while the user plays).
# Then: python3 greenfield/tools/xlcost/rank.py <out> > rank.md (console counts, GPU ms). SKIP_TR=1 reuses <out>/tr.
set -euo pipefail
W=$(realpath "$1"); OUT=$(realpath -m "$2"); mkdir -p "$OUT"
B="$(cd "$(dirname "$0")/../../.." && pwd)/tools/lock.sh build"
ALL=${ALL:?ALL=<folder of the shader containers>}
N=$(basename "$OUT")
( cd "$W/greenfield/vkback/translate" && $B xlcost-td-$N cargo build --release --bins -j 6 ) > "$OUT/build-td.log" 2>&1 || { tail -20 "$OUT/build-td.log"; exit 1; }
( cd "$W/greenfield/vkback" && $B xlcost-vk-$N cargo build --release --bin vk-xlcost -j 6 ) > "$OUT/build-vk.log" 2>&1 || { tail -20 "$OUT/build-vk.log"; exit 1; }
if [ -z "${SKIP_TR:-}" ]; then
  rm -rf "$OUT/tr"
  $B xlcost-xl-$N env RAYON_NUM_THREADS=6 BOXON_SHADER_LOOP_LIMIT=4096 "$W/greenfield/vkback/translate/target/release/translate-dir" "$ALL" "$OUT/tr" > "$OUT/translate.log" 2>&1
  echo "translate: $(tail -n 1 "$OUT/translate.log"); failures $(wc -l < "$OUT/tr/failures.tsv")"
fi
$B xlcost-xc-$N nice -n 10 "$W/greenfield/target/release/vk-xlcost" "$OUT/tr" "$OUT/host.tsv" --jobs ${JOBS:-6} ${ISA:+--isa "$OUT/isa"} 2> "$OUT/xlcost.log"
tail -n 1 "$OUT/xlcost.log"
