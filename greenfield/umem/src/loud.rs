//! Rule-32 error paths (AGENTS.md rule 32): title data or a call that breaks what our code expects
//! fails loudly instead of being made to work by a guess.
//!
//! [`fail`] is the one place such an error goes, for umem and vkback (vkback links umem, so both
//! share these statics in vkback-unix.so). Per kind: the first [`FULL`] hits are logged in full
//! (the caller's detail: raw words, hash, queue, frame; plus the call site and thread), every hit
//! is counted, and [`summary`] gives the counts for the renderer's stats line, so nothing is
//! silent. [`invariant`] is the same for our own bookkeeping (rule 32c).
//!
//! `VKB_STRICT=1` turns every hit into an abort: the line and a stack go to stderr (the run's
//! log.txt) and to the warn sink (vk.log), then the process is killed. A strict abort is a finding
//! to report, not a run to retry. Owner: loud-fail agent (greenfield/loud-fail, 2026-11-29).
//! Reason: rule 32d, the gates run once per branch with it. Removal: not planned (a kept option).
//! boxon-hle (PE side, no umem) has its own copy reading the same variable: `boxon_hle::loud`.
//!
//! Thread: any caller's. The full lines go through the warn sink (vkback-unix: its log writer
//! thread, rule 31); only a strict abort writes in place, as the process ends anyway.

use std::panic::Location;
use std::sync::Mutex;

/// Hits per kind logged in full; later ones are counted only.
pub const FULL: u64 = 16;

/// `VKB_STRICT` as read once: rule-32 errors abort.
pub fn strict() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("VKB_STRICT").is_ok_and(|v| v.trim() != "0" && !v.trim().is_empty()))
}

/// Counts per kind, first seen first: (kind, hits, hits at the last summary).
static KINDS: Mutex<Vec<(String, u64, u64)>> = Mutex::new(Vec::new());

/// What a strict abort does after logging (tests replace it).
static ON_STRICT: Mutex<Option<fn(&str)>> = Mutex::new(None);

std::thread_local! {
    static THREAD_STRICT: std::cell::Cell<Option<fn(&str)>> = const { std::cell::Cell::new(None) };
}

struct StrictHookGuard(Option<fn(&str)>);

impl Drop for StrictHookGuard {
    fn drop(&mut self) {
        THREAD_STRICT.with(|c| c.set(self.0));
    }
}

/// Test-only RAII thread-local strict-abort hook so invariant-counting tests can verify strict
/// aborts without killing the test process or weakening `VKB_STRICT=1` on other threads.
#[doc(hidden)]
pub fn with_strict_hook<R>(hook: fn(&str), body: impl FnOnce() -> R) -> R {
    let prev = THREAD_STRICT.with(|c| c.replace(Some(hook)));
    let _guard = StrictHookGuard(prev);
    body()
}

/// One rule-32 error of kind `kind` (a fixed text naming what was unexpected; no numbers in it, so
/// hits of one kind count together). `detail` gives the full context (raw words, hash, queue,
/// frame) and is called only for a hit that is logged in full. Returns the hit's number in its kind.
#[track_caller]
pub fn fail(kind: &str, detail: impl FnOnce() -> String) -> u64 {
    report("ERROR rule32", kind, detail, Location::caller())
}

/// Our own invariant broken (rule 32c): bookkeeping, sizes or indices we computed. Logged and
/// counted like [`fail`]; aborts under `VKB_STRICT=1` like every rule-32 error.
#[track_caller]
pub fn invariant(kind: &str, detail: impl FnOnce() -> String) -> u64 {
    report("ERROR invariant", kind, detail, Location::caller())
}

fn report(tag: &str, kind: &str, detail: impl FnOnce() -> String, at: &'static Location<'static>) -> u64 {
    let n = {
        let mut k = KINDS.lock().unwrap_or_else(|e| e.into_inner());
        match k.iter_mut().find(|e| e.0 == kind) {
            Some(e) => {
                e.1 += 1;
                e.1
            }
            None => {
                k.push((kind.to_owned(), 1, 0));
                1
            }
        }
    };
    let strict = strict();
    if n > FULL && !strict {
        return n;
    }
    let th = std::thread::current();
    let line = format!("{tag} {kind}: {} [at {}:{}, thread {}, hit {n}{}]", detail(), at.file(), at.line(), th.name().unwrap_or("?"), if n == FULL { "; later hits of this kind are counted only" } else { "" });
    if strict {
        abort(&line);
    }
    crate::warn(&line);
    n
}

/// `VKB_STRICT=1`: the line plus a stack, then the end of the process.
fn abort(line: &str) {
    let bt = std::backtrace::Backtrace::force_capture();
    let text = format!("VKB_STRICT abort: {line}\nstack:\n{bt}");
    if let Some(f) = THREAD_STRICT.with(|c| c.get()) {
        f(&text);
        return;
    }
    if let Some(f) = *ON_STRICT.lock().unwrap_or_else(|e| e.into_inner()) {
        f(&text);
        return;
    }
    // stderr first and in place: it is the run's log.txt and needs no thread.
    eprintln!("{text}");
    crate::warn(&format!("VKB_STRICT abort: {line} (stack in log.txt)"));
    // Give the log writer thread a moment to put the line into vk.log.
    std::thread::sleep(std::time::Duration::from_millis(300));
    crate::os::abort_process();
}

/// The counts for a stats line: every kind hit since the last summary with its window and total,
/// None when nothing new came. Marks the window as summarised.
pub fn summary() -> Option<String> {
    let mut k = KINDS.lock().unwrap_or_else(|e| e.into_inner());
    let mut parts = vec![];
    for e in k.iter_mut() {
        if e.1 != e.2 {
            parts.push(format!("{} (+{}, {} total)", e.0, e.1 - e.2, e.1));
            e.2 = e.1;
        }
    }
    (!parts.is_empty()).then(|| format!("  rule-32 errors this window: {}", parts.join("; ")))
}

/// Hits of `kind` so far (tests, checks).
pub fn count(kind: &str) -> u64 {
    KINDS.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|e| e.0 == kind).map_or(0, |e| e.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_hits_in_full_then_counted() {
        let mut formed = 0;
        for _ in 0..40 {
            fail("loud test kind a", || {
                formed += 1;
                "words [1, 2]".into()
            });
        }
        assert_eq!(count("loud test kind a"), 40);
        if !strict() {
            assert_eq!(formed, FULL);
        }
        let s = summary().unwrap();
        assert!(s.contains("loud test kind a (+40, 40 total)"), "{s}");
    }

    #[test]
    fn strict_hook_sees_line_and_stack() {
        static SEEN: Mutex<String> = Mutex::new(String::new());
        fn hook(t: &str) {
            *SEEN.lock().unwrap() = t.to_owned();
        }
        *ON_STRICT.lock().unwrap() = Some(hook);
        abort("ERROR rule32 test: words [7]");
        let s = SEEN.lock().unwrap().clone();
        assert!(s.starts_with("VKB_STRICT abort: ERROR rule32 test: words [7]") && s.contains("stack:"), "{s}");
    }
}
