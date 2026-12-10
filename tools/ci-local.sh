#!/usr/bin/env bash
# Boxon's CI: the check suite, run on this machine (GitHub Actions is disabled on purpose).
#
# Usage: tools/ci-local.sh [--wine-tests]
#
#   --wine-tests   also build boxon-hle's Windows test target with cargo xwin and run it under
#                  Wine, each test in its own process with a 120 s timeout (the vk_hle tests
#                  share process-global state: run after other tests in one process, the
#                  dstorage ones fail and the run can hang). Skips xgamesave's crash_child /
#                  a_kill_at_any_step: they kill a child process and hang under Wine. Uses the
#                  GPU: do not run beside a benchmark.
#
# Every step runs even after a failure. Prints PASS/FAIL per step and exits non-zero when any step fails. Each step's output is in
# $LOG_DIR/<step>.log.
#
# Target dirs: $CARGO_TARGET_ROOT (default ~/.cache/cargo-target) / {clippy, clippy-win, test,
# xwin-test}, so the clippy runs do not invalidate the test build and vice versa.
# Windows steps use the pinned toolchain $TOOLCHAIN_XWIN (default +1.98.1) with cargo-xwin.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CACHE_ROOT="${CARGO_TARGET_ROOT:-$HOME/.cache/cargo-target}"
TOOLCHAIN_XWIN="${TOOLCHAIN_XWIN:-+1.98.1}"
WIN_TARGET="x86_64-pc-windows-msvc"
LOG_DIR="${LOG_DIR:-$CACHE_ROOT/ci-local-logs}"

WINE_TESTS=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --wine-tests) WINE_TESTS=1; shift ;;
        -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$LOG_DIR"
cd "$REPO_ROOT"

RESULTS=()
FAILED=0

# step NAME COMMAND...: runs COMMAND, logs to $LOG_DIR/NAME.log, records PASS/FAIL.
step() {
    local name="$1"; shift
    local log="$LOG_DIR/$name.log"
    local start=$SECONDS
    echo "[ci-local] >>> $name"
    if "$@" >"$log" 2>&1; then
        RESULTS+=("PASS  $name ($((SECONDS - start)) s)")
        echo "[ci-local] PASS $name"
    else
        RESULTS+=("FAIL  $name ($((SECONDS - start)) s)  log: $log")
        FAILED=1
        echo "[ci-local] FAIL $name (log: $log)"
        tail -n 15 "$log" | sed 's/^/    /'
    fi
}

linux_clippy() {
    CARGO_TARGET_DIR="$CACHE_ROOT/clippy" cargo clippy --workspace --all-targets --locked "$@" -- -D warnings
}

win_clippy() {
    CARGO_TARGET_DIR="$CACHE_ROOT/clippy-win" cargo "$TOOLCHAIN_XWIN" xwin clippy --target "$WIN_TARGET" \
        --workspace --all-targets --locked "$@" -- -D warnings
}

linux_test() {
    # umem-pe's test binaries import kernel32 and only link for Windows (its clippy runs above).
    CARGO_TARGET_DIR="$CACHE_ROOT/test" cargo test --workspace --locked --no-fail-fast --exclude umem-pe
}

policy_test() {
    CARGO_TARGET_DIR="$CACHE_ROOT/test" cargo test -p vkback --locked --test policy
}

wine_hle_tests() {
    local target="$CACHE_ROOT/xwin-test" exe
    exe=$(CARGO_TARGET_DIR="$target" cargo "$TOOLCHAIN_XWIN" xwin test --target "$WIN_TARGET" -p boxon-hle \
        --locked --lib --no-run --message-format=json 2>/dev/null \
        | python3 -c 'import json,sys
for l in sys.stdin:
    try: m = json.loads(l)
    except ValueError: continue
    if m.get("reason") == "compiler-artifact" and m.get("executable") and m["target"]["name"] == "boxon_hle":
        print(m["executable"])' | tail -n 1)
    if [ -z "$exe" ]; then
        echo "could not build the boxon-hle Windows test target"
        return 1
    fi
    echo "test binary: $exe"
    local tests name rc failed=0 passed=0
    tests=$(cd crates/boxon-hle && WINEDEBUG=-all wine "$exe" --list 2>/dev/null | tr -d '\r' \
        | sed -n 's/: test$//p' | grep -v -e crash_child -e a_kill_at_any_step)
    for name in $tests; do
        (cd crates/boxon-hle && WINEDEBUG=-all timeout 120 wine "$exe" --exact "$name" --test-threads=1) \
            >"$LOG_DIR/wine-test.tmp" 2>&1
        rc=$?
        if [ "$rc" -eq 0 ]; then
            passed=$((passed + 1))
        else
            failed=$((failed + 1))
            echo "FAILED ($rc): $name"
            grep -E "panicked|left:|right:|assert" "$LOG_DIR/wine-test.tmp" | head -n 5 | sed 's/^/    /'
        fi
    done
    rm -f "$LOG_DIR/wine-test.tmp"
    echo "wine boxon-hle: $passed passed, $failed failed (rc 124 = timed out)"
    [ "$failed" -eq 0 ]
}

step clippy-linux linux_clippy
step clippy-linux-all-features linux_clippy --all-features
step clippy-windows win_clippy
step clippy-windows-all-features win_clippy --all-features
step test-workspace linux_test
step test-policy policy_test
step xtask-policy cargo xtask policy
if [ "$WINE_TESTS" -eq 1 ]; then
    step wine-boxon-hle wine_hle_tests
fi

echo
echo "[ci-local] summary"
printf '  %s\n' "${RESULTS[@]}"
exit "$FAILED"
