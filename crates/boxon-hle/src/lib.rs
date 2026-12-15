//! Our implementation of the Xbox system API surface.
//!
//! A title imports from three kinds of DLLs, and each gets its own policy:
//!
//! | kind | examples | handled by |
//! |------|----------|------------|
//! | Windows API sets the console shares with PC | `api-ms-win-core-synch-*`, `ws2_32.dll` | host pass-through, overridden here where console behaviour differs (paths, memory) |
//! | console-only system APIs | `xgameruntime.dll`, `xmem.dll`, `d3d12_xs.dll` | implemented here, in [`modules`] |
//! | anything else | | an unimplemented-import stub from the loader |
//!
//! Resolution order for every import: an implementation in [`modules`],
//! then the host if [`HostPolicy`] allows that DLL, then `Missing`.

mod host;
#[cfg(windows)]
pub mod loud;
pub mod modules;
mod registry;
pub mod runtime;

pub use boxon_gpu_vk::console;
pub use host::HostPolicy;
pub use registry::{HleExport, HleModule, registry};

/// The direct Vulkan engine's GPU list and the device it would run on for `selector` (boxon-core
/// `Config::gpu`; None: `BOXON_GPU`), as text or JSON, for `boxon config` (docs/gpu-selection.md).
/// Err when it cannot be asked: off Wine, or without a current unix library.
pub fn gpu_report(selector: Option<&str>, json: bool) -> Result<String, String> {
    #[cfg(windows)]
    {
        modules::vk_hle::umem::gpu_report(selector, json)
    }
    #[cfg(not(windows))]
    {
        let _ = (selector, json);
        Err("the direct Vulkan engine runs only in the Windows build, under Wine/Proton".into())
    }
}

/// The GPU selector `boxon run` resolved at start (boxon-core `Config::gpu`). umem starts later, at the
/// title's first GPU allocation, when the title may have changed the current directory that boxon.toml
/// is found in, so it takes this rather than reading the config again.
static GPU_SELECTOR: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

/// Records the GPU selector for umem's init (call once, before the title runs).
pub fn set_gpu_selector(selector: Option<String>) {
    let _ = GPU_SELECTOR.set(selector);
}

/// The selector [`set_gpu_selector`] recorded; None when nothing was recorded (not `boxon run`).
#[cfg(windows)]
pub(crate) fn recorded_gpu_selector() -> Option<Option<String>> {
    GPU_SELECTOR.get().cloned()
}

/// Sets the active console profile on the Vulkan GPU crate.
pub fn set_console(c: console::Console) {
    boxon_gpu_vk::console::set(c);
}

/// Frames the title has begun on the Vulkan backend.
pub fn frames_begun() -> u64 {
    boxon_gpu_vk::frames_begun()
}

#[cfg(windows)]
pub use boxon_gpu_vk::port_descriptors;

use boxon_loader::{ImportResolver, Provenance, Resolution};
use boxon_pe::ImportSymbol;

/// Resolves a title's imports against our runtime and the host.
#[derive(Debug, Default)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl HleResolver {
    pub fn new(host: HostPolicy) -> Self {
        HleResolver { host }
    }

    /// Where an import would come from, without binding anything.
    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        // Ordinal imports look up `#n`.
        if let Some(address) = registry::lookup(dll, &symbol.to_string()) {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        match self.host.resolve(dll, symbol) {
            Some(address) => Resolution::Found {
                address,
                provenance: Provenance::Host,
            },
            None => Resolution::Missing,
        }
    }
}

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

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn is_overlay_toggle_hotkey(message: u32, wparam: usize, lparam: isize) -> bool {
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_SYSKEYDOWN: u32 = 0x0104;
    const VK_F10: usize = 0x79;
    let was_down = (lparam & (1 << 30)) != 0;
    if was_down {
        return false;
    }
    matches!(message, WM_SYSKEYDOWN | WM_KEYDOWN) && wparam == VK_F10
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn should_dispatch_poll_hotkey(vk: u8, wndproc_f10_recent: bool) -> bool {
    !(vk == 0x79 && wndproc_f10_recent)
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn is_overlay_swallowed_key_msg(message: u32) -> bool {
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_CHAR: u32 = 0x0102;
    const WM_SYSKEYDOWN: u32 = 0x0104;
    const WM_SYSCHAR: u32 = 0x0106;
    matches!(message, WM_KEYDOWN | WM_CHAR | WM_SYSKEYDOWN | WM_SYSCHAR)
}

// The registry is code-only, so the "Missing" outcome can be checked on any
// host; host pass-through itself needs Windows.
#[cfg(test)]
mod tests {
    use super::*;

    fn name(n: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: n.into(),
        }
    }

    #[test]
    fn console_api_resolves_to_hle() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("XGameRuntime.dll", &name("XGameRuntimeInitialize")),
            Some(Provenance::Hle)
        );
    }

    #[test]
    fn strict_policy_reports_missing() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("api-ms-win-core-synch-l1-1-0.dll", &name("Sleep")),
            None
        );
    }

    #[cfg(windows)]
    #[test]
    fn shared_api_sets_pass_through_to_host() {
        let r = HleResolver::default();
        assert_eq!(
            r.classify("api-ms-win-core-synch-l1-2-0.dll", &name("Sleep")),
            Some(Provenance::Host)
        );
        // Console-only DLLs never pass through.
        assert_eq!(
            r.classify("xmem.dll", &name("XMemSetAllocationHooks")),
            None
        );
    }

    #[cfg(windows)]
    #[test]
    fn overrides_win_over_host() {
        let r = HleResolver::default();
        assert_eq!(
            r.classify(
                "api-ms-win-core-libraryloader-l1-2-0.dll",
                &name("GetModuleHandleW")
            ),
            Some(Provenance::Hle)
        );
    }

    #[test]
    fn caption_formatting_and_hotkey_predicate() {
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
            format_boxon_caption("  boxon —  "),
            "Boxon — Custom Software Runtime"
        );
        assert_eq!(format_boxon_caption("Homebrew App"), "Boxon — Homebrew App");
        assert_eq!(
            format_boxon_caption("Boxon — Homebrew App"),
            "Boxon — Homebrew App"
        );
        assert_eq!(format_boxon_caption("boxon — Foo"), "Boxon — Foo");
        assert_eq!(format_boxon_caption("Boxon - Dash"), "Boxon — Dash");
        assert_eq!(format_boxon_caption("boxon -   Dash  "), "Boxon — Dash");

        const WM_KEYDOWN: u32 = 0x0100;
        const WM_SYSKEYDOWN: u32 = 0x0104;
        const VK_RETURN: usize = 0x0D;
        const VK_F11: usize = 0x7A;
        assert!(is_fullscreen_hotkey(WM_SYSKEYDOWN, VK_RETURN, 1 << 29));
        assert!(!is_fullscreen_hotkey(
            WM_SYSKEYDOWN,
            VK_RETURN,
            (1 << 29) | (1 << 30)
        ));
        assert!(!is_fullscreen_hotkey(WM_SYSKEYDOWN, VK_RETURN, 0));
        assert!(is_fullscreen_hotkey(WM_KEYDOWN, VK_F11, 0));
        assert!(!is_fullscreen_hotkey(WM_KEYDOWN, VK_F11, 1 << 30));

        assert!(is_overlay_swallowed_key_msg(WM_KEYDOWN));
        assert!(is_overlay_swallowed_key_msg(0x0102)); // WM_CHAR
        assert!(is_overlay_swallowed_key_msg(WM_SYSKEYDOWN));
        assert!(is_overlay_swallowed_key_msg(0x0106)); // WM_SYSCHAR
        assert!(!is_overlay_swallowed_key_msg(0x0101)); // WM_KEYUP passes through
    }

    #[test]
    fn f10_wndproc_hotkey_and_poll_dedup_514() {
        const WM_KEYDOWN: u32 = 0x0100;
        const WM_KEYUP: u32 = 0x0101;
        const WM_SYSKEYDOWN: u32 = 0x0104;
        const VK_F10: usize = 0x79;
        const VK_F9: usize = 0x78;

        // Non-repeat WM_SYSKEYDOWN and WM_KEYDOWN for VK_F10 trigger overlay toggle.
        assert!(is_overlay_toggle_hotkey(WM_SYSKEYDOWN, VK_F10, 0));
        assert!(is_overlay_toggle_hotkey(WM_KEYDOWN, VK_F10, 0));
        // Auto-repeat (bit 30) and non-F10 / key-up messages must not trigger.
        assert!(!is_overlay_toggle_hotkey(WM_SYSKEYDOWN, VK_F10, 1 << 30));
        assert!(!is_overlay_toggle_hotkey(WM_KEYDOWN, VK_F10, 1 << 30));
        assert!(!is_overlay_toggle_hotkey(WM_KEYUP, VK_F10, 0));
        assert!(!is_overlay_toggle_hotkey(WM_SYSKEYDOWN, VK_F9, 0));

        // Hub::poll deduplicates VK_F10 only when window_proc handled it recently; other F-keys stay unaffected.
        assert!(!should_dispatch_poll_hotkey(0x79, true));
        assert!(should_dispatch_poll_hotkey(0x79, false));
        assert!(should_dispatch_poll_hotkey(0x78, true));
        assert!(should_dispatch_poll_hotkey(0x7A, true));
    }
}
