//! Rule-32 error paths on the PE side (AGENTS.md rule 32): title arguments or data that break what
//! our services expect fail loudly instead of being made to work by a guess.
//!
//! The PE-side twin of `umem::loud` (greenfield/umem/src/loud.rs), which boxon-hle can't link:
//! the same contract and the same switch. Per kind the first [`FULL`] hits are logged in full
//! (raw arguments, call site, thread), every hit is counted; `VKB_STRICT=1` aborts on the first hit
//! with the line and a stack. [`invariant`] is the same for our own bookkeeping; it also panics in
//! diagnostics builds (rule 32c). Owner, reason and removal of `VKB_STRICT`: at `umem::loud`.
//!
//! Thread: any caller's; lines go through `tracing` (the launcher's log writer).

use std::panic::Location;
use std::sync::Mutex;

/// Hits per kind logged in full; later ones are counted only.
pub const FULL: u64 = 16;

/// `VKB_STRICT` as read once (umem loud.rs reads the same variable).
pub fn strict() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("VKB_STRICT").is_ok_and(|v| v.trim() != "0" && !v.trim().is_empty()))
}

static KINDS: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

/// One rule-32 error of kind `kind` (fixed text, no numbers); `detail` gives the raw arguments and
/// is called only for a hit logged in full. Returns the hit's number in its kind.
#[track_caller]
pub fn fail(kind: &str, detail: impl FnOnce() -> String) -> u64 {
    report("ERROR rule32", kind, detail, Location::caller())
}

/// Our own invariant broken (rule 32c): logged like [`fail`], a panic in diagnostics builds.
#[track_caller]
pub fn invariant(kind: &str, detail: impl FnOnce() -> String) -> u64 {
    let at = Location::caller();
    let n = report("ERROR invariant", kind, detail, at);
    if cfg!(feature = "diagnostics") {
        panic!("invariant broken: {kind} at {}:{}", at.file(), at.line());
    }
    n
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
                k.push((kind.to_owned(), 1));
                1
            }
        }
    };
    let strict = strict();
    // Powers of two past FULL keep a counted kind visible in the log without a stats line.
    if n > FULL && !strict {
        if n.is_power_of_two() {
            tracing::error!("{tag} {kind}: {n} hits so far (counted only)");
        }
        return n;
    }
    let th = std::thread::current();
    let line = format!("{tag} {kind}: {} [at {}:{}, thread {}, hit {n}{}]", detail(), at.file(), at.line(), th.name().unwrap_or("?"), if n == FULL { "; later hits of this kind are counted only" } else { "" });
    if strict {
        let bt = std::backtrace::Backtrace::force_capture();
        eprintln!("VKB_STRICT abort: {line}\nstack:\n{bt}");
        tracing::error!("VKB_STRICT abort: {line} (stack on stderr)");
        std::process::abort();
    }
    tracing::error!("{line}");
    n
}

/// Hits of `kind` so far.
pub fn count(kind: &str) -> u64 {
    KINDS.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|e| e.0 == kind).map_or(0, |e| e.1)
}
