//! One tracing setup for every binary.
//!
//! Filter with `BOXON_LOG` (falls back to `RUST_LOG`),
//! e.g. `BOXON_LOG=boxon_loader=trace,info`. Debug and trace output exist
//! only in builds with the `diagnostics` feature; a plain release build
//! logs info and above. The build's cap follows the configured filter: a
//! diagnostics build at the default `info` must not enable debug/trace
//! callsites the filter would drop (their field formatting is not free).

use std::io::IsTerminal;

use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::EnvFilter;

/// The most verbose level this build can log: `TRACE` in diagnostics builds,
/// `INFO` otherwise.
fn build_cap() -> LevelFilter {
    if cfg!(feature = "diagnostics") {
        LevelFilter::TRACE
    } else {
        LevelFilter::INFO
    }
}

/// The global maximum tracing may enable: the configured filter, capped by
/// what this build contains. `tracing::enabled!` consults this union, so a
/// `TRACE` cap layer over an `info` filter would make every `DEBUG` callsite
/// active (and format its fields) even though the filter drops the event.
// INVARIANT (#252): the cap never exceeds the configured filter; otherwise a
// diagnostics build at `info` pays for every debug callsite it discards.
fn cap_for(filtered: LevelFilter) -> LevelFilter {
    let build = build_cap();
    if filtered > build {
        build
    } else {
        filtered
    }
}

/// Whether `tracing_subscriber` should emit ANSI color escape sequences on `stderr`.
///
/// Interactive terminal sessions keep colorized output unless `NO_COLOR` is set; piped
/// GUI/log sessions always emit plain text so raw `\x1b[...m` sequences never leak into
/// crash modals or telemetry reports (`#528`).
// INVARIANT (#528): Non-TTY tracing output in `boxon-core::logging` never emits ANSI escapes.
fn ansi_enabled(is_terminal: bool, no_color_set: bool) -> bool {
    is_terminal && !no_color_set
}

pub fn init(default_level: &str) {
    let filter = crate::env::var("BOXON_LOG")
        .or_else(|| std::env::var("RUST_LOG").ok())
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(default_level));
    let filtered = filter.max_level_hint().unwrap_or(LevelFilter::INFO);
    let cap = cap_for(filtered);
    let threads = crate::env::flag("BOXON_LOG_THREADS");
    let ansi = ansi_enabled(
        std::io::stderr().is_terminal(),
        std::env::var_os("NO_COLOR").is_some(),
    );
    let _ = tracing_subscriber::registry()
        .with(cap)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_ansi(ansi)
                .with_target(true)
                .with_thread_ids(threads)
                .with_thread_names(threads)
                .with_writer(std::io::stderr),
        )
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracing::Level;

    fn with_filter(filter: EnvFilter, f: impl FnOnce()) {
        let cap = cap_for(filter.max_level_hint().unwrap_or(LevelFilter::INFO));
        let subscriber = tracing_subscriber::registry().with(cap).with(filter);
        tracing::subscriber::with_default(subscriber, f);
    }

    #[test]
    fn info_filter_does_not_enable_debug_callsites() {
        with_filter(EnvFilter::new("info"), || {
            assert!(!tracing::enabled!(Level::DEBUG));
            assert!(!tracing::enabled!(Level::TRACE));
            assert!(tracing::enabled!(Level::INFO));
        });
    }

    #[test]
    fn debug_filter_is_enabled_only_in_diagnostics_builds() {
        with_filter(EnvFilter::new("debug"), || {
            assert_eq!(
                tracing::enabled!(Level::DEBUG),
                cfg!(feature = "diagnostics")
            );
            assert!(tracing::enabled!(Level::INFO));
        });
    }

    #[test]
    fn ansi_is_disabled_when_piped_or_no_color_set_528() {
        assert!(ansi_enabled(true, false));
        assert!(!ansi_enabled(false, false));
        assert!(!ansi_enabled(true, true));
        assert!(!ansi_enabled(false, true));
    }
}
