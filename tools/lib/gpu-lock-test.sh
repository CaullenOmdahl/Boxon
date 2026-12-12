#!/usr/bin/env bash
# Offline test of tools/lib/gpu-lock.sh (#306): a temporary lock path (BOXON_GPU_LOCK_FILE), no GPU,
# no Wine. Covers held -> wait -> acquire, timeout, fail-fast, the BOXON_GPU_LOCK_HELD pass-through
# (and the deadlock it prevents) and the .owner note. Usage: tools/lib/gpu-lock-test.sh
set -uo pipefail

LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpu-lock.sh"
DIR="$(mktemp -d)"
trap 'kill $(jobs -p) 2>/dev/null; rm -rf "$DIR"' EXIT
export BOXON_GPU_LOCK_FILE="$DIR/gate.lock"
unset BOXON_GPU_LOCK_HELD BOXON_GPU_LOCK_WAIT
FAILS=0

check() { # check <name> <condition exit status>
  if [[ "$2" -eq 0 ]]; then echo "ok   $1"; else echo "FAIL $1"; FAILS=$((FAILS + 1)); fi
}
# run <snippet>: the snippet runs in a fresh bash that has sourced the helper.
run() { bash -c ". '$LIB'; $1"; }

# 1. A free lock is taken at once, exports HELD and writes the owner note.
OUT="$(cd "$DIR" && run 'boxon_gpu_lock t-free && echo "held=$BOXON_GPU_LOCK_HELD pid=$$"; cat "$BOXON_GPU_LOCK_FILE.owner"' 2>&1)"
check "free lock: acquired, HELD=1" "$(grep -q '^held=1 ' <<<"$OUT"; echo $?)"
PID="$(sed -n 's/^held=1 pid=//p' <<<"$OUT")"
check "owner note: pid, tool, start, cwd" "$(grep -qx "pid=$PID tool=t-free start=[0-9T:+-]* cwd=$DIR" <<<"$OUT"; echo $?)"
check "the lock file itself holds no note" "$([[ ! -s "$BOXON_GPU_LOCK_FILE" ]]; echo $?)"

# 2. Held by another process: wait, then acquire once it lets go.
flock "$BOXON_GPU_LOCK_FILE" sleep 2 &
sleep 0.3
START=$SECONDS
OUT="$(run 'BOXON_GPU_LOCK_WAIT=10 boxon_gpu_lock t-wait && echo acquired' 2>&1)"
WAITED=$((SECONDS - START))
check "held -> wait -> acquire (waited ${WAITED}s)" "$([[ "$OUT" == *"Waiting up to 10s"* && "$OUT" == *acquired* && "$WAITED" -ge 1 && "$WAITED" -lt 8 ]]; echo $?)"
wait

# 3. Timeout: still held when BOXON_GPU_LOCK_WAIT runs out; the owner note stays the holder's.
{ BOXON_GPU_LOCK_WAIT=0 run 'boxon_gpu_lock t-holder; sleep 6' & } 2>/dev/null
sleep 0.5
START=$SECONDS
OUT="$(run 'BOXON_GPU_LOCK_WAIT=2 boxon_gpu_lock t-late; echo "rc=$?"' 2>&1)"
WAITED=$((SECONDS - START))
check "timeout: rc=1 after the wait (${WAITED}s)" "$([[ "$OUT" == *"timed out after 2s"* && "$OUT" == *rc=1* && "$WAITED" -ge 2 && "$WAITED" -lt 6 ]]; echo $?)"
check "timeout: the message names the holder" "$([[ "$OUT" == *"tool=t-holder"* ]]; echo $?)"
check "timeout: the holder's note is untouched" "$(grep -q 'tool=t-holder' "$BOXON_GPU_LOCK_FILE.owner"; echo $?)"

# 4. BOXON_GPU_LOCK_WAIT=0 fails at once (playtest.sh's mode).
START=$SECONDS
OUT="$(run 'BOXON_GPU_LOCK_WAIT=0 boxon_gpu_lock t-now; echo "rc=$?"' 2>&1)"
check "wait 0: fails at once" "$([[ "$OUT" == *"another Boxon run holds"* && "$OUT" == *rc=1* && $((SECONDS - START)) -lt 2 ]]; echo $?)"
OUT="$(run 'BOXON_GPU_LOCK_WAIT=abc boxon_gpu_lock t-bad; echo "rc=$?"' 2>&1)"
check "a non-numeric wait is refused" "$([[ "$OUT" == *"whole number"* && "$OUT" == *rc=1* ]]; echo $?)"
wait

# 5. The pass-through: a holder's child must not wait on its parent's lock. The control child
#    (HELD unset) is the deadlock the pass-through exists to prevent.
printf '. "%s"\nBOXON_GPU_LOCK_WAIT=2 boxon_gpu_lock t-child\necho "rc=$?"\n' "$LIB" > "$DIR/child.sh"
START=$SECONDS
OUT="$(run "boxon_gpu_lock t-parent && bash '$DIR/child.sh'" 2>&1)"
check "held pass-through: the child does not deadlock" "$([[ "$OUT" == *rc=0* && "$OUT" != *Waiting* && $((SECONDS - START)) -lt 2 ]]; echo $?)"
OUT="$(run "boxon_gpu_lock t-parent && env -u BOXON_GPU_LOCK_HELD bash '$DIR/child.sh'" 2>&1)"
check "control: without HELD the child conflicts with its parent" "$([[ "$OUT" == *"timed out after 2s"* && "$OUT" == *rc=1* ]]; echo $?)"

# 6. The lock is released when the holder exits, and a dead holder pid is called out.
check "released on exit" "$(flock -n "$BOXON_GPU_LOCK_FILE" true; echo $?)"
printf 'pid=999999 tool=gone start=x cwd=/\n' > "$BOXON_GPU_LOCK_FILE.owner"
{ flock "$BOXON_GPU_LOCK_FILE" sleep 3 & } 2>/dev/null
sleep 0.3
OUT="$(run 'BOXON_GPU_LOCK_WAIT=0 boxon_gpu_lock t-stale 2>&1; true')"
check "a dead holder pid is reported as a leftover child" "$([[ "$OUT" == *"has exited"* ]]; echo $?)"
wait

echo
if [[ "$FAILS" -eq 0 ]]; then echo "gpu-lock: all checks passed"; else echo "gpu-lock: $FAILS check(s) FAILED"; fi
exit "$FAILS"
