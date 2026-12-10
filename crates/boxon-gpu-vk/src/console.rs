//! Which console the title runs on. Titles pick settings (resolution,
//! memory budgets) by it, so the user chooses; Series X unless told.

use std::sync::atomic::{AtomicBool, Ordering};

const GIB: usize = 1 << 30;
/// Series S title memory in MiB (see [`Console::title_memory`]).
const SERIES_S_TITLE_MIB: usize = 8_000;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Console {
    #[default]
    SeriesX,
    SeriesS,
}

impl Console {
    /// Title memory in bytes: (GPU-optimal, standard). The single source
    /// of the figure: `IDXGIAdapter::GetDesc` ([`crate::dxgi`]) and
    /// `XMemGetWorkingSetStatistics` (`boxon-hle` `xmem`) both read it here.
    ///
    /// Series X in the advanced configuration: 10 GiB GPU-optimal and
    /// 3.5 GiB standard. Series S has one range, counted as standard:
    /// 8,000 MiB, the figure of current system software (the launch-era
    /// 7,776 MiB plus the 224 MiB later updates gave titles).
    ///
    /// INVARIANT (#223): do not copy these numbers anywhere else; the
    /// adapter description and the working-set limit must never disagree.
    pub const fn title_memory(self) -> (usize, usize) {
        match self {
            Console::SeriesX => (10 * GIB, 7 * GIB / 2),
            Console::SeriesS => (0, SERIES_S_TITLE_MIB << 20),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Console::SeriesX => "Xbox Series X",
            Console::SeriesS => "Xbox Series S",
        }
    }
}

static SERIES_S: AtomicBool = AtomicBool::new(false);

/// Set before the title starts.
pub fn set(console: Console) {
    boxon_formats::texture::set_series_s_tiling(console == Console::SeriesS);
    SERIES_S.store(console == Console::SeriesS, Ordering::Relaxed);
}

pub fn current() -> Console {
    if SERIES_S.load(Ordering::Relaxed) {
        Console::SeriesS
    } else {
        Console::SeriesX
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #223: Series S reports 8,000 MiB (one standard range), Series X is
    /// unchanged (10 GiB GPU-optimal, 3.5 GiB standard).
    #[test]
    fn title_memory_budgets() {
        assert_eq!(Console::SeriesS.title_memory(), (0, 8_000 * 1024 * 1024));
        assert_eq!(Console::SeriesX.title_memory(), (10 << 30, 7 << 29));
    }
}
