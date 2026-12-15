//! Value types, navigation constants, and snapshot payloads for `config_overlay`.
//!
//! Ownership: pure data types and choice tables shared between `config_overlay`, `present::menu`,
//! and `present::ext_overlay`. Threading: immutable values only.

pub const NAV_TOGGLE: u64 = 1;
pub const NAV_UP: u64 = 2;
pub const NAV_DOWN: u64 = 3;
pub const NAV_LEFT: u64 = 4;
pub const NAV_RIGHT: u64 = 5;
pub const NAV_CONFIRM: u64 = 6;
pub const NAV_BACK: u64 = 7;
pub const NAV_PREV_TAB: u64 = 8;
pub const NAV_NEXT_TAB: u64 = 9;
pub const NAV_CONFIRM_RELEASE: u64 = 10;
/// Bit 16 tags overlay navigation actions originated from keyboard rather than gamepad (#515).
pub const NAV_ORIGIN_KEYBOARD: u64 = 1 << 16;
/// Bitmask for the base `NAV_*` code (`1..=10`), stripping any origin flag.
pub const NAV_CODE_MASK: u64 = 0xFFFF;

pub const OUTPUT_MODES: [(u32, u32); 5] = [
    (1280, 720),
    (1664, 936),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
];
pub const FPS_CHOICES: [u32; 9] = [30, 40, 45, 48, 60, 90, 120, 0, u32::MAX];
pub const ANISO_CHOICES: [u8; 4] = [0, 4, 8, 16];
pub const REFRESH_MB_CHOICES: [u32; 4] = [32, 64, 128, 256];
pub const DYNAMIC_TARGET_CHOICES: [u32; 3] = [30, 45, 60];
pub const RENDER_SCALE_STEPS: [u32; 12] = [50, 55, 60, 65, 67, 70, 75, 80, 85, 90, 95, 100];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PresentModeChoice {
    Immediate = 0,
    Mailbox = 1,
    Fifo = 2,
}

impl PresentModeChoice {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Immediate => "immediate",
            Self::Mailbox => "mailbox",
            Self::Fifo => "fifo",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Immediate => "Immediate",
            Self::Mailbox => "Mailbox",
            Self::Fifo => "Fifo",
        }
    }
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Mailbox,
            2 => Self::Fifo,
            _ => Self::Immediate,
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "immediate" => Some(Self::Immediate),
            "mailbox" => Some(Self::Mailbox),
            "fifo" => Some(Self::Fifo),
            _ => None,
        }
    }
}

/// The present scaling filter (#216, `overlay.conf` `present_filter`): how the scene plane is
/// resampled into the window. Locked to [`PresentFilter::Scale`] in a Series S/X profile.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PresentFilter {
    /// Linear-light area filter (shrink) / Catmull-Rom (enlarge): the console-authentic default.
    #[default]
    Scale = 0,
    /// One bilinear tap: `vkCmdBlitImage` when nothing else needs the compositor, else the
    /// compositor's bilinear mode (the UI plane is composited either way).
    Blit = 1,
}

impl PresentFilter {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scale => "scale",
            Self::Blit => "blit",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Scale => "Linear Area / Catmull-Rom",
            Self::Blit => "Bilinear Blit",
        }
    }
    pub fn from_u8(v: u8) -> Self {
        if v == 1 { Self::Blit } else { Self::Scale }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "scale" | "area" | "linear" => Some(Self::Scale),
            "blit" | "bilinear" => Some(Self::Blit),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MiniHudMode {
    Off = 0,
    Compact = 1,
    Detailed = 2,
}

impl MiniHudMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Compact,
            2 => Self::Detailed,
            _ => Self::Off,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Compact => "Compact",
            Self::Detailed => "Detailed",
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Compact => "compact",
            Self::Detailed => "detailed",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" => Some(Self::Off),
            "compact" | "1" => Some(Self::Compact),
            "detailed" | "2" => Some(Self::Detailed),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tab {
    Renderer = 0,
    Display = 1,
    ExternalConfig = 2,
}

impl Tab {
    pub fn title(self) -> &'static str {
        match self {
            Self::Renderer => "[1] Renderer",
            Self::Display => "[2] Display & Pacing",
            Self::ExternalConfig => "[3] External Config",
        }
    }
    pub fn from_usize(i: usize) -> Self {
        match i % 3 {
            1 => Self::Display,
            2 => Self::ExternalConfig,
            _ => Self::Renderer,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MenuRow {
    pub label: String,
    pub value: String,
    pub restart_required: bool,
}

#[derive(Clone, Debug)]
pub struct MenuSnapshot {
    pub open: bool,
    pub tab: Tab,
    pub selected: usize,
    pub scroll: usize,
    pub rows: Vec<MenuRow>,
    pub status: Option<String>,
    pub epoch: u64,
    pub last_input_keyboard: bool,
}
