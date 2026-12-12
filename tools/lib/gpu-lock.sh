# shellcheck shell=bash
# The one GPU run lock (#306), sourced by every script that uses the GPU or the display, or that
# changes what a run uses (~/.cache/boxon-vulkan/bin, the Wine prefix, ~/.config/boxon/overlay.conf,
# the Proton / data folders): tools/smoke-gate.sh, playtest.sh, bench-scenarios.sh,
# build-boxon-vulkan.sh (install step) and greenfield/tools/xlcost/run.sh.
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
#   BOXON_GPU_LOCK_HELD   set to 1 (and exported) by the process that holds the lock
#
# INVARIANT (#306): a holder exports BOXON_GPU_LOCK_HELD=1 and every callee below it takes the pass-through.
# A callee that re-opened the lock file and flocked again would get a new open file description, which
# conflicts with its parent's lock and waits out the full timeout for a lock its own parent holds.
# The same applies to `flock <file> <repo script>`: the scripts lock themselves, so run them as is.
#
# The lock is flock(2) on fd 9, held until the last process that inherited fd 9 exits. A long-lived
# child that must outlive the run (a kept wineserver, a sampler) is started with `9>&-`, as
# playtest.sh does, or it would keep the lock held after the run ends.
#
# Holder note: "$BOXON_GPU_LOCK_FILE.owner" (a sidecar, never the lock file itself) says
# "pid=<pid> tool=<name> start=<iso time> cwd=<dir>". It is not removed on exit: when the lock is free it
# is stale, so read it only after `flock -n <lock> true` fails, and treat a dead pid as a leftover child
# that still holds fd 9.

# boxon_gpu_lock <tool-name>
# Pre: <tool-name> names the caller for the holder note and for waiters' messages.
# Post: returns 0 holding the lock (or with BOXON_GPU_LOCK_HELD=1 already set by a holder above), with
# BOXON_GPU_LOCK_HELD=1 exported; returns 1, holding nothing, when the lock stays held for
# BOXON_GPU_LOCK_WAIT seconds or its file cannot be opened.
boxon_gpu_lock() {
  local tool="${1:-unknown}"
  if [[ "${BOXON_GPU_LOCK_HELD:-}" == "1" ]]; then
    return 0
  fi
  local lock="${BOXON_GPU_LOCK_FILE:-/tmp/boxon-smoke-gate.lock}"
  local wait="${BOXON_GPU_LOCK_WAIT:-600}"
  local owner="$lock.owner"
  if [[ ! "$wait" =~ ^[0-9]+$ ]]; then
    echo "[$tool] ERROR: BOXON_GPU_LOCK_WAIT must be a whole number of seconds, got '$wait'" >&2
    return 1
  fi
  exec 9>"$lock" || {
    echo "[$tool] ERROR: cannot open $lock" >&2
    return 1
  }
  if ! flock -n 9; then
    local note="holder unknown" pid=""
    if [[ -r "$owner" ]]; then
      note="$(head -n 1 "$owner")"
      pid="${note#pid=}"
      pid="${pid%% *}"
      if [[ "$pid" =~ ^[0-9]+$ ]] && ! kill -0 "$pid" 2>/dev/null; then
        note="$note (that pid has exited: a leftover child still holds the lock)"
      fi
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
