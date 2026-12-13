#!/usr/bin/env bash
# Boxon's CI: the check suite, run on this machine (GitHub Actions is disabled on purpose).
#
# Usage: tools/ci-local.sh [--fast] [--wine-tests]
#
#   --fast         inner-loop check: parallel Linux+Windows default clippy, policy test,
#                  xtask validator tests, and xtask policy (skips --all-features clippy and
#                  the full workspace test).
#   --wine-tests   also build boxon-hle's Windows test target with cargo xwin and run every test
#                  under Wine, each in its own process with a 120 s timeout (the vk_hle tests share
#                  process-global state: run after other tests in one process, the dstorage ones
#                  fail and the run can hang). A test that cannot run under Wine skips itself and
#                  says so; a crash into WineDbg is killed at once instead of burning the timeout.
#                  Uses the GPU: do not run beside a benchmark.
#
# Every step runs even after a failure. Prints PASS/FAIL per step and exits non-zero when any step
# fails. Each step's output is in $LOG_DIR/<step>.log; the Wine step's per-test verdicts are in
# $LOG_DIR/wine-boxon-hle.summary and are printed after the step.
#
# Target dirs: $CARGO_TARGET_ROOT (default ~/.cache/cargo-target) / {clippy, clippy-win, test,
# xwin-test}, so the clippy runs do not invalidate the test build and vice versa.
# Windows steps use the pinned toolchain $TOOLCHAIN_XWIN (default +1.98.1) with cargo-xwin.
# The Wine step runs in its own prefix ($CACHE_ROOT/wine-ci-prefix) and kills every process it
# started when a test ends and when the script exits.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CACHE_ROOT="${CARGO_TARGET_ROOT:-$HOME/.cache/cargo-target}"
TOOLCHAIN_XWIN="${TOOLCHAIN_XWIN:-+1.98.1}"
WIN_TARGET="x86_64-pc-windows-msvc"
LOG_DIR="${LOG_DIR:-$CACHE_ROOT/ci-local-logs}"
# The Windows tests run in a Wine prefix of their own, so a run cannot leave processes in the
# user's prefix and cleanup can name exactly what it started.
WINE_PREFIX="$CACHE_ROOT/wine-ci-prefix"
# Carried by every Wine process this run starts; cleanup only ever kills processes that have it.
WINE_TOKEN="boxon-ci-$$-$(date +%s)"

# The Wine processes that could be ours (the token check below decides).
wine_pids() {
    pgrep -f 'winedevice\.exe|wineserver|boxon_hle-|wine64' 2>/dev/null
}

has_wine_token() {
    # The token marks this run; the prefix marks everything that ever ran in this CI prefix (a
    # wineserver left by an earlier run spawns helpers that carry the prefix but not this token).
    tr '\0' '\n' <"/proc/$1/environ" 2>/dev/null \
        | grep -qx -e "BOXON_CI_WINE_TOKEN=$WINE_TOKEN" -e "WINEPREFIX=$WINE_PREFIX"
}

# Kills every Wine process this run started: a timeout or a crash leaves the test process, its
# winedevice and the prefix's wineserver behind otherwise.
kill_wine_leftovers() {
    local pid
    for pid in $(wine_pids); do
        if has_wine_token "$pid"; then kill -TERM "$pid" 2>/dev/null; fi
    done
    WINEPREFIX="$WINE_PREFIX" timeout 30 wineserver -k 2>/dev/null
    sleep 1
    for pid in $(wine_pids); do
        if has_wine_token "$pid"; then kill -KILL "$pid" 2>/dev/null; fi
    done
    return 0
}

count_wine_leftovers() {
    local pid n=0
    for pid in $(wine_pids); do
        if has_wine_token "$pid"; then n=$((n + 1)); fi
    done
    echo "$n"
}

ensure_wine_prefix() {
    if [ -d "$WINE_PREFIX/drive_c" ]; then return 0; fi
    echo "creating Wine prefix $WINE_PREFIX"
    if ! WINEPREFIX="$WINE_PREFIX" WINEDEBUG=-all WINEDLLOVERRIDES="mscoree,mshtml=" \
        BOXON_CI_WINE_TOKEN="$WINE_TOKEN" timeout 300 wineboot -i >"$LOG_DIR/wineboot.log" 2>&1; then
        echo "wineboot failed (log: $LOG_DIR/wineboot.log)"
        return 1
    fi
}

FAST_MODE=0
WINE_TESTS=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --fast) FAST_MODE=1; shift ;;
        --wine-tests) WINE_TESTS=1; shift ;;
        -h|--help) sed -n '2,/^[^#]/p' "$0" | sed 's/^# \{0,1\}//' | sed '$d'; exit 0 ;;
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
    if cargo nextest --version >/dev/null 2>&1; then
        CARGO_TARGET_DIR="$CACHE_ROOT/test" cargo nextest run --workspace --locked --no-fail-fast --exclude umem-pe
    else
        CARGO_TARGET_DIR="$CACHE_ROOT/test" cargo test --workspace --locked --no-fail-fast --exclude umem-pe
    fi
}

policy_test() {
    CARGO_TARGET_DIR="$CACHE_ROOT/test" cargo test -p vkback --locked --test policy
}

xtask_tests() {
    CARGO_TARGET_DIR="$CACHE_ROOT/test" cargo test -p xtask --locked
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
    ensure_wine_prefix || return 1

    local summary="$LOG_DIR/wine-boxon-hle.summary"
    local faildir="$LOG_DIR/wine-failures"
    local log="$LOG_DIR/wine-test.tmp"
    rm -f "$summary" "$log"
    rm -rf "$faildir"
    mkdir -p "$faildir"

    local tests name
    tests=$(cd crates/boxon-hle && WINEPREFIX="$WINE_PREFIX" WINEDEBUG=-all BOXON_CI_WINE_TOKEN="$WINE_TOKEN" \
        wine "$exe" --list 2>/dev/null | tr -d '\r' | sed -n 's/: test$//p')
    if [ -z "$tests" ]; then
        echo "no tests listed by $exe"
        return 1
    fi

    local total=0 passed=0 failed=0 timed_out=0 crashed=0 skipped=0
    for name in $tests; do
        total=$((total + 1))
        : >"$log"
        (
            cd crates/boxon-hle || exit 1
            exec env WINEPREFIX="$WINE_PREFIX" WINEDEBUG=-all BOXON_CI_WINE_TOKEN="$WINE_TOKEN" \
                timeout --kill-after=5 120 wine "$exe" --exact "$name" --test-threads=1 --nocapture
        ) >"$log" 2>&1 &
        local pid=$! crashed_here=0
        # A crash hands the process to WineDbg, which waits for a human: kill it as soon as it
        # attaches instead of letting it burn the per-test timeout.
        while kill -0 "$pid" 2>/dev/null; do
            if grep -q 'WineDbg attached' "$log" 2>/dev/null; then
                crashed_here=1
                kill -TERM "$pid" 2>/dev/null
                sleep 1
                kill -KILL "$pid" 2>/dev/null
                break
            fi
            sleep 0.5
        done
        wait "$pid" 2>/dev/null
        local rc=$?
        kill_wine_leftovers

        local verdict
        if [ "$crashed_here" -eq 1 ]; then
            verdict="CRASH"; crashed=$((crashed + 1))
        elif [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
            verdict="TIMEOUT"; timed_out=$((timed_out + 1))
        elif [ "$rc" -eq 0 ] && grep -q 'SKIPPED: ' "$log"; then
            verdict="SKIP"; skipped=$((skipped + 1))
        elif [ "$rc" -eq 0 ]; then
            verdict="PASS"; passed=$((passed + 1))
        else
            verdict="FAIL"; failed=$((failed + 1))
        fi
        if [ "$verdict" = "PASS" ] || [ "$verdict" = "SKIP" ]; then
            printf '%-8s %s\n' "$verdict" "$name" >>"$summary"
        else
            cp -f "$log" "$faildir/$name.log"
            printf '%-8s %s (rc %s, log: %s)\n' "$verdict" "$name" "$rc" "$faildir/$name.log" >>"$summary"
            echo "$verdict ($rc): $name"
            grep -E "panicked|left:|right:|assert" "$log" | head -n 5 | sed 's/^/    /'
        fi
    done
    rm -f "$log"
    echo "wine boxon-hle: $total tests, $passed passed, $failed failed, $timed_out timed out, $crashed crashed, $skipped skipped"
    local left
    left=$(count_wine_leftovers)
    if [ "$left" -ne 0 ]; then
        echo "wine boxon-hle: $left Wine process(es) of this run still alive after cleanup"
        return 1
    fi
    [ $((failed + timed_out + crashed)) -eq 0 ]
}

trap kill_wine_leftovers EXIT

# Run Linux and Windows clippy chains in parallel (disjoint CARGO_TARGET_DIRs: clippy vs clippy-win).
step_bg_record() {
    local out_file="$1" name="$2"; shift 2
    local log="$LOG_DIR/$name.log"
    local start=$SECONDS
    if "$@" >"$log" 2>&1; then
        printf 'PASS\t%s\t%d\t%s\n' "$name" "$((SECONDS - start))" "$log" >>"$out_file"
    else
        printf 'FAIL\t%s\t%d\t%s\n' "$name" "$((SECONDS - start))" "$log" >>"$out_file"
    fi
}

CLIPPY_LIN_RES="$LOG_DIR/.clippy-linux.res"
CLIPPY_WIN_RES="$LOG_DIR/.clippy-win.res"
: >"$CLIPPY_LIN_RES"
: >"$CLIPPY_WIN_RES"

echo "[ci-local] >>> clippy (linux + windows in parallel)"
(
    step_bg_record "$CLIPPY_LIN_RES" clippy-linux linux_clippy
    if [ "$FAST_MODE" -eq 0 ]; then
        step_bg_record "$CLIPPY_LIN_RES" clippy-linux-all-features linux_clippy --all-features
    fi
) &
PID_LIN=$!
(
    step_bg_record "$CLIPPY_WIN_RES" clippy-windows win_clippy
    if [ "$FAST_MODE" -eq 0 ]; then
        step_bg_record "$CLIPPY_WIN_RES" clippy-windows-all-features win_clippy --all-features
    fi
) &
PID_WIN=$!
wait "$PID_LIN" || true
wait "$PID_WIN" || true

for res_file in "$CLIPPY_LIN_RES" "$CLIPPY_WIN_RES"; do
    while IFS=$'\t' read -r st name dur log; do
        [ -n "$name" ] || continue
        if [ "$st" = "PASS" ]; then
            RESULTS+=("PASS  $name ($dur s)")
            echo "[ci-local] PASS $name ($dur s)"
        else
            RESULTS+=("FAIL  $name ($dur s)  log: $log")
            FAILED=1
            echo "[ci-local] FAIL $name (log: $log)"
            tail -n 15 "$log" | sed 's/^/    /'
        fi
    done <"$res_file"
done
rm -f "$CLIPPY_LIN_RES" "$CLIPPY_WIN_RES"

if [ "$FAST_MODE" -eq 0 ]; then
    step test-workspace linux_test
fi
step test-policy policy_test
step test-xtask xtask_tests
step xtask-policy cargo xtask policy
if [ "$WINE_TESTS" -eq 1 ]; then
    step wine-boxon-hle wine_hle_tests
    if [ -s "$LOG_DIR/wine-boxon-hle.summary" ]; then
        echo "[ci-local] wine-boxon-hle per-test verdicts"
        sed 's/^/    /' "$LOG_DIR/wine-boxon-hle.summary"
    fi
fi

echo
echo "[ci-local] summary"
printf '  %s\n' "${RESULTS[@]}"
exit "$FAILED"
