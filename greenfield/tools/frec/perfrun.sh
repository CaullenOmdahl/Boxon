#!/usr/bin/env bash
# perfrun.sh <run-dir> [hz=500]: retroactive CPU profile for the frame flight recorder (vkback frec.rs, frames.py):
# perf record of every thread of the title process (user space, frame-pointer call chains, task-clock) from the moment
# the process is up until the run's log has EXIT, sample times on CLOCK_MONOTONIC (--clockid mono) like the lat trace,
# so frames.py can slice the samples to any slow frame. Writes <run>/perf.data, perfrun.hz, maps.txt (once, when the
# process is up: frames.py names the title's anonymous code and boxon.exe's from it; perf tracks later mappings
# itself). User space only (perf_event_paranoid 2): frames.py shows a thread's kernel time as on-CPU (sched.txt)
# minus the samples. Cost (2026-11-29): 500 Hz with fp chains moved a synthetic 8-thread load by <1 %
# (36.9M vs 36.5-36.8M iterations in 8 s, interleaved, within the spread); no lost samples (554k).
# Same perf package as <scratch>/cpu-perf-1/tools/perfall.sh (that one: a fixed window).
D=$(realpath -m "$1"); HZ=${2:-500}
# PERF_PKG: a user-space perf package (<dir>/root/usr/bin/perf); default: perf from PATH.
PK=${PERF_PKG:-}; PERF=${PK:+$PK/root/usr/bin/}perf
# The title executable's file name (tools/boxon.conf: BOXON_TITLE_EXE).
EXE_NAME=$(basename "${BOXON_TITLE_EXE:?perfrun.sh: BOXON_TITLE_EXE not set}")
pid=""
until [ -n "$pid" ]; do
  grep -aq 'EXIT [0-9]' $D/log.txt 2>/dev/null && exit 0
  for p in $(pgrep -f "$EXE_NAME"); do
    tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "BOXON_EXE=$D/boxon.exe" && grep -qx vkback-live /proc/$p/task/*/comm 2>/dev/null && pid=$p
  done
  [ -z "$pid" ] && sleep 1
done
cat /proc/$pid/maps > $D/maps.txt
echo $HZ > $D/perfrun.hz
LD_LIBRARY_PATH=${PK:+$PK/root/usr/lib} $PERF record -e task-clock:u -F $HZ --clockid mono --user-callchains \
  --proc-map-timeout 60000 --call-graph fp -p $pid -o $D/perf.data > $D/perfrun.txt 2>&1 &
pp=$!
until grep -aq 'EXIT [0-9]' $D/log.txt 2>/dev/null || ! kill -0 $pid 2>/dev/null; do sleep 2; done
kill -INT $pp 2>/dev/null; wait $pp
