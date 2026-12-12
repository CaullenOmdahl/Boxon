//! vkback's runtime switches and the `<VKB_LIVE_SHOT>.toggle` file that sets them mid-run
//! (`umem::switches` has the type and the steps for adding one).
//!
//! The file holds `NAME=VALUE` lines (blank lines and `#` comments skipped). Each line is applied
//! and logged as `vkback live: toggle t=<unix s> present <n> NAME=VALUE (was OLD)`, or refused with
//! the reason; then the file is deleted. From the first toggle on, a `vkback live: toggle mark
//! t=<unix s> present <n>` line follows once a second, so a parser (`<scratch>/coord/toggle-seg.py`)
//! can cut each arm into segments with exact present counts and drop the first seconds after a
//! switch.
use umem::switches::Switch;

/// vkback's runtime switches (see umem/src/switches.rs for adding one).
pub static ALL: &[&Switch] = &[&crate::tape::REC_THREADS, &crate::live::LIST_THREADS, &crate::live::STAGE1_MEMO];

/// Every runtime switch the toggle file may set: vkback's and umem's.
pub fn all() -> [&'static [&'static Switch]; 2] {
    [ALL, umem::switches::ALL]
}

fn unix_now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// The toggle file's state in the live renderer.
#[derive(Default)]
pub struct Toggles {
    /// When the last mark line was written (None before the first toggle file).
    last_mark: Option<std::time::Instant>,
}

impl Toggles {
    /// At each present: applies `<base>.toggle` if it exists and writes the mark line once a second.
    pub fn at_present(&mut self, base: &std::path::Path, present: u64, log: &mut dyn FnMut(&str)) {
        let path = base.with_extension("toggle");
        if let Ok(text) = std::fs::read_to_string(&path) {
            let _ = std::fs::remove_file(&path);
            for line in apply(&text, unix_now(), present) {
                log(&line);
            }
            self.last_mark = Some(std::time::Instant::now());
        }
        if self.last_mark.is_some_and(|t| t.elapsed().as_secs() >= 1) {
            log(&format!("vkback live: toggle mark t={:.3} present {present}", unix_now()));
            self.last_mark = Some(std::time::Instant::now());
        }
    }
}

/// The log lines for applying a toggle file's text at time `t` (unix seconds) and present `present`.
pub fn apply(text: &str, t: f64, present: u64) -> Vec<String> {
    let all = all();
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| match umem::switches::apply_line(&all, l) {
            Ok((name, old, new)) => format!("vkback live: toggle t={t:.3} present {present} {name}={new} (was {old})"),
            Err(e) => format!("vkback live: toggle t={t:.3} present {present} refused: {e}"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn toggle_file_lines() {
        // VKB_REC_THREADS: no other unit test reads it.
        let lines = super::apply("# arm B\nVKB_REC_THREADS=1\n\nVKB_NOPE=1\nVKB_REC_THREADS=6\n", 12.5, 7);
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], "vkback live: toggle t=12.500 present 7 VKB_REC_THREADS=1 (was 8)");
        assert!(lines[1].contains("refused: VKB_NOPE: not a runtime switch"), "{}", lines[1]);
        assert_eq!(lines[2], "vkback live: toggle t=12.500 present 7 VKB_REC_THREADS=6 (was 1)");
        assert_eq!(crate::tape::REC_THREADS.get(), 6);
    }
}
