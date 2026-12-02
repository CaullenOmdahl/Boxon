//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod awake;
#[cfg(windows)]
mod card;
#[cfg_attr(not(windows), allow(dead_code))]
mod cold_skip;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(all(windows, feature = "diagnostics"))]
mod profile;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
pub mod fence;
pub mod frame;
#[cfg(windows)]
mod fx;
#[cfg(windows)]
mod heap_worker;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
pub mod list;
#[cfg(windows)]
mod marks;
#[cfg(windows)]
mod memwait;
#[cfg(windows)]
mod memory;
mod timeline;
pub mod memstat;
pub mod object;
#[cfg_attr(not(windows), allow(dead_code))]
mod overlay;
pub mod pipeline;
#[cfg(windows)]
mod port_cbv;
#[cfg(windows)]
pub mod port_placed;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(windows)]
mod rects;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod sampler;
pub mod shader_cache;
#[cfg(windows)]
mod shadow;
pub mod signature;
#[cfg(windows)]
mod ambient;
#[cfg(windows)]
mod compose;
#[cfg(windows)]
mod twin;
#[cfg(windows)]
mod texpool;
#[cfg(windows)]
mod texture;
#[cfg(windows)]
mod texback;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod wc;

#[cfg(windows)]
pub use host::on_failure;
/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}
pub use memstat::report as memory_report;
#[cfg(windows)]
pub use pipeline::warm_used;
pub use pipeline::{WarmStats, needed_shader_hashes};
#[cfg(windows)]
pub use texture::{PageGenOracle, set_page_gen_oracle};
#[cfg(windows)]
pub use watch::{
    PageWriter, ask_once_wrote, kernel_did_write, release_title_allocation,
    title_memory_committed, title_memory_recycled, title_memory_remapped, title_memory_view,
    title_memory_view_gone, title_memory_written, use_page_writer, writing as kernel_will_write,
};
#[cfg(windows)]
pub use wc::{title_memory_protection, title_memory_reserved};

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn format_boxon_caption(raw: &str) -> String {
    const DEFAULT_CAPTION: &str = "Boxon — Custom Software Runtime";
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("boxon") {
        return DEFAULT_CAPTION.to_owned();
    }
    for prefix in ["boxon \u{2014}", "boxon -"] {
        if trimmed.len() >= prefix.len() && trimmed.is_char_boundary(prefix.len()) {
            let (head, tail) = trimmed.split_at(prefix.len());
            if head.eq_ignore_ascii_case(prefix)
                && (tail.is_empty() || tail.starts_with(char::is_whitespace))
            {
                let rest = tail.trim();
                return if rest.is_empty() {
                    DEFAULT_CAPTION.to_owned()
                } else {
                    format!("Boxon — {rest}")
                };
            }
        }
    }
    format!("Boxon — {trimmed}")
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn format_meter_caption(current: &str, fps: f64, ms: f64, draws: f64) -> String {
    let metrics = format!("{fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame");
    let base = format_boxon_caption(current);
    if base == "Boxon — Custom Software Runtime" {
        format!("Boxon — {metrics}")
    } else {
        format!("{base} | {metrics}")
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn is_fullscreen_hotkey(message: u32, wparam: usize, lparam: isize) -> bool {
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_SYSKEYDOWN: u32 = 0x0104;
    const VK_RETURN: usize = 0x0D;
    const VK_F11: usize = 0x7A;
    let was_down = (lparam & (1 << 30)) != 0;
    if was_down {
        return false;
    }
    match message {
        WM_SYSKEYDOWN => {
            let alt_down = (lparam & (1 << 29)) != 0;
            wparam == VK_RETURN && alt_down
        }
        WM_KEYDOWN => wparam == VK_F11,
        _ => false,
    }
}

#[cfg(test)]
mod chrome_tests {
    use super::*;

    #[test]
    fn caption_formatting_is_prefixed_and_idempotent() {
        assert_eq!(format_boxon_caption(""), "Boxon — Custom Software Runtime");
        assert_eq!(format_boxon_caption("   "), "Boxon — Custom Software Runtime");
        assert_eq!(format_boxon_caption("Boxon"), "Boxon — Custom Software Runtime");
        assert_eq!(format_boxon_caption("boxon"), "Boxon — Custom Software Runtime");
        assert_eq!(
            format_boxon_caption("Boxon —"),
            "Boxon — Custom Software Runtime"
        );
        assert_eq!(
            format_boxon_caption("Boxon — "),
            "Boxon — Custom Software Runtime"
        );
        assert_eq!(
            format_boxon_caption("Boxon -"),
            "Boxon — Custom Software Runtime"
        );
        assert_eq!(
            format_boxon_caption("Boxon - "),
            "Boxon — Custom Software Runtime"
        );
        assert_eq!(
            format_boxon_caption("  boxon —   "),
            "Boxon — Custom Software Runtime"
        );
        assert_eq!(format_boxon_caption("My Test App"), "Boxon — My Test App");
        assert_eq!(format_boxon_caption("Boxon — My Test App"), "Boxon — My Test App");
        assert_eq!(format_boxon_caption("boxon — Foo"), "Boxon — Foo");
        assert_eq!(format_boxon_caption("Boxon - Legacy"), "Boxon — Legacy");
        assert_eq!(format_boxon_caption("boxon -   Legacy  "), "Boxon — Legacy");
    }

    #[test]
    fn meter_caption_avoids_double_prefix() {
        assert_eq!(
            format_meter_caption("Boxon — Custom Software Runtime", 60.0, 16.7, 120.0),
            "Boxon — 60 fps 16.7 ms/frame 120 draws/frame"
        );
        assert_eq!(
            format_meter_caption("Boxon — ", 60.0, 16.7, 120.0),
            "Boxon — 60 fps 16.7 ms/frame 120 draws/frame"
        );
        assert_eq!(
            format_meter_caption("boxon - ", 60.0, 16.7, 120.0),
            "Boxon — 60 fps 16.7 ms/frame 120 draws/frame"
        );
        assert_eq!(
            format_meter_caption("Boxon — Sample App", 120.0, 8.3, 45.0),
            "Boxon — Sample App | 120 fps 8.3 ms/frame 45 draws/frame"
        );
        assert_eq!(
            format_meter_caption("boxon - Sample App", 120.0, 8.3, 45.0),
            "Boxon — Sample App | 120 fps 8.3 ms/frame 45 draws/frame"
        );
    }

    #[test]
    fn fullscreen_hotkey_predicate_handles_alt_enter_and_f11() {
        const WM_KEYDOWN: u32 = 0x0100;
        const WM_SYSKEYDOWN: u32 = 0x0104;
        const VK_RETURN: usize = 0x0D;
        const VK_F11: usize = 0x7A;

        // Alt+Enter (bit 29 set, bit 30 clear)
        assert!(is_fullscreen_hotkey(WM_SYSKEYDOWN, VK_RETURN, 1 << 29));
        // Auto-repeat Alt+Enter rejected
        assert!(!is_fullscreen_hotkey(
            WM_SYSKEYDOWN,
            VK_RETURN,
            (1 << 29) | (1 << 30)
        ));
        // Plain Enter without Alt rejected
        assert!(!is_fullscreen_hotkey(WM_SYSKEYDOWN, VK_RETURN, 0));
        assert!(!is_fullscreen_hotkey(WM_KEYDOWN, VK_RETURN, 0));
        // F11 press accepted, repeat rejected
        assert!(is_fullscreen_hotkey(WM_KEYDOWN, VK_F11, 0));
        assert!(!is_fullscreen_hotkey(WM_KEYDOWN, VK_F11, 1 << 30));
    }
}
