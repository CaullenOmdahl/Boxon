# shellcheck shell=bash
# The one GPU run lock (#306), sourced by every script that uses the GPU or the display, or that
# changes what a run uses (~/.cache/boxon-vulkan/bin, the Wine prefix, ~/.config/boxon/overlay.conf,
# the Proton / data folders): tools/smoke-gate.sh, playtest.sh, bench-scenarios.sh,
# build-boxon-vulkan.sh and build-dxil-probe.sh (install step) and greenfield/tools/xlcost/run.sh.
#
#   . "$SCRIPT_DIR/lib/gpu-lock.sh"
#   boxon_gpu_lock <tool-name> || exit 1
#
# Two runs that overlap share wineserver, overwrite overlay.conf or exhaust VRAM, so they queue here.
#
# Environment:
#   BOXON_GPU_LOCK_FILE   lock path (default /tmp/boxon-smoke-gate.lock: that path is a compatibility
#                         contract with running sessions and with other agents; override it only to test)
#   BOXON_GPU_LOCK_WAIT   seconds to wait for a holder (default 600; 0 = fail at once if held)
#   BOXON_GPU_LOCK_HELD   set to 1 (and exported) by the process that holds the lock; trusted only when
#                         this process really carries the held lock (an inherited fd, checked in /proc)
#
# INVARIANT (#306): a holder exports BOXON_GPU_LOCK_HELD=1 and every callee below it takes the pass-through.
# A callee that re-opened the lock file and flocked again would get a new open file description, which
# conflicts with its parent's lock and waits out the full timeout for a lock its own parent holds.
# The same applies to `flock <file> <repo script>`: the scripts lock themselves, so run them as is.
# INVARIANT (#306): BOXON_GPU_LOCK_HELD=1 alone never skips the lock. The pass-through is taken only when
# this process has an fd that carries the flock on the lock file (inherited from the holder: fd 9 from
# boxon_gpu_lock, or flock(1)'s fd for `flock <lock> env BOXON_GPU_LOCK_HELD=1 <script>`). A HELD=1
# leaked into a shell, or into a child started with `9>&-`, falls back to taking the lock, so it can
# never silently unserialize a run. (gpu-lock-test.sh: "leaked HELD")
#
# The lock is flock(2) on fd 9, held until the last process that inherited fd 9 exits. A long-lived
# child that must outlive the run (a kept wineserver, a sampler) is started with `9>&-`, as
# playtest.sh does, or it would keep the lock held after the run ends.
#
# Holder note: "$BOXON_GPU_LOCK_FILE.owner" (a sidecar, never the lock file itself) says
# "pid=<pid> tool=<name> start=<iso time> cwd=<dir>". It is not removed on exit, and an ad-hoc
# `flock <lock> <cmd>` or an older checkout's script writes none, so it can name a past holder. A waiter
# therefore names the processes that really carry the lock (from /proc/<pid>/fdinfo) and shows the note
# only when its pid is one of them.

# _boxon_gpu_lock_carriers <lock> [<pid>]
# Post: prints "<pid>(<comm>)" for every process (only <pid> when given) with an open fd on <lock> that
# carries its flock: the holder and every child that inherited the fd (a kept wineserver, a sampler).
# A waiter has the file open but carries no lock, so it is never listed.
_boxon_gpu_lock_carriers() {
  local lock="$1" glob="/proc/[0-9]*/fd/*" f pid out=""
  [[ -n "${2:-}" ]] && glob="/proc/$2/fd/*"
  for f in $glob; do
    [[ "$f" -ef "$lock" ]] || continue
    pid="${f#/proc/}"
    pid="${pid%%/*}"
    grep -q '^lock:.*FLOCK' "/proc/$pid/fdinfo/${f##*/}" 2>/dev/null || continue
    [[ ", $out," == *", $pid("* ]] && continue
    out+="${out:+, }$pid($(cat "/proc/$pid/comm" 2>/dev/null))"
  done 2>/dev/null
  printf '%s' "$out"
}

# boxon_gpu_lock <tool-name>
# Pre: <tool-name> names the caller for the holder note and for waiters' messages.
# Post: returns 0 holding the lock (or, with BOXON_GPU_LOCK_HELD=1 set by a holder above, carrying that
# holder's inherited lock fd), with BOXON_GPU_LOCK_HELD=1 exported; returns 1, holding nothing, when the lock stays held for
# BOXON_GPU_LOCK_WAIT seconds or its file cannot be opened.
boxon_gpu_lock() {
  local tool="${1:-unknown}"
  local lock="${BOXON_GPU_LOCK_FILE:-/tmp/boxon-smoke-gate.lock}"
  local wait="${BOXON_GPU_LOCK_WAIT:-600}"
  local owner="$lock.owner"
  if [[ "${BOXON_GPU_LOCK_HELD:-}" == "1" ]]; then
    local me="$BASHPID"
    # Without /proc the claim cannot be checked; trust it as before.
    if [[ ! -r "/proc/$me/fdinfo" || -n "$(_boxon_gpu_lock_carriers "$lock" "$me")" ]]; then
      return 0
    fi
    echo "[$tool] WARNING: BOXON_GPU_LOCK_HELD=1, but this process does not carry $lock (a leaked setting); taking the lock" >&2
    unset BOXON_GPU_LOCK_HELD
  fi
  if [[ ! "$wait" =~ ^[0-9]+$ ]]; then
    echo "[$tool] ERROR: BOXON_GPU_LOCK_WAIT must be a whole number of seconds, got '$wait'" >&2
    return 1
  fi
  exec 9>"$lock" || {
    echo "[$tool] ERROR: cannot open $lock" >&2
    return 1
  }
  if ! flock -n 9; then
    local note="" pid="" carriers
    [[ -r "$owner" ]] && note="$(head -n 1 "$owner" 2>/dev/null)"
    pid="${note#pid=}"
    pid="${pid%% *}"
    carriers="$(_boxon_gpu_lock_carriers "$lock")"
    if [[ -z "$carriers" ]]; then
      note="${note:-holder unknown} (no holder visible in /proc)"
    elif [[ -n "$pid" && ", $carriers," == *", $pid("* ]]; then
      note="$note [held by $carriers]"
    elif [[ -n "$note" ]]; then
      note="held by $carriers; the owner note is stale (${note}): an ad-hoc flock, an older script or a leftover child holds it"
    else
      note="held by $carriers (no owner note: an ad-hoc flock or an older script)"
    fi
    if [[ "$wait" -eq 0 ]]; then
      echo "[$tool] ERROR: another Boxon run holds $lock: $note" >&2
      exec 9>&-
      return 1
    fi
    echo "[$tool] Waiting up to ${wait}s for the GPU run lock $lock: $note"
    if ! flock -w "$wait" 9; then
      echo "[$tool] ERROR: timed out after ${wait}s waiting for $lock: $note" >&2
      exec 9>&-
      return 1
    fi
  fi
  # Written after the lock is ours, so the note always names the current holder; the rename keeps a
  # reader from seeing a half-written line.
  printf 'pid=%s tool=%s start=%s cwd=%s\n' "$$" "$tool" "$(date -Is)" "$PWD" > "$owner.$$" 2>/dev/null \
    && mv -f "$owner.$$" "$owner" 2>/dev/null || rm -f "$owner.$$" 2>/dev/null || true
  export BOXON_GPU_LOCK_HELD=1
  _BOXON_GPU_LOCK_TAKEN=1 # not exported: only this shell (and its subshells) may release the lock
  return 0
}

# boxon_gpu_unlock
# Pre: none. Post: when this shell took the lock itself with boxon_gpu_lock, releases it and clears
# BOXON_GPU_LOCK_HELD; a no-op when a parent holds it (pass-through) or nothing was taken. Used where
# a script must hold the lock only for one step (build-boxon-vulkan.sh: the install, not the cargo build).
boxon_gpu_unlock() {
  if [[ "${_BOXON_GPU_LOCK_TAKEN:-}" == "1" ]]; then
    exec 9>&-
    unset BOXON_GPU_LOCK_HELD _BOXON_GPU_LOCK_TAKEN
  fi
  return 0
}
