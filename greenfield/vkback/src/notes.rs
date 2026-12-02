//! Counted drops, fallbacks and oddities (AGENTS.md rule 5): per kind a count, and its distinct
//! examples per log window.
//!
//! One example per kind hid that three uploads were dropped each frame, not one (64x128, 64x150
//! and 64x320, textures-5; rule 14): a kind that comes N times a frame is usually N different
//! operations. So each kind keeps up to [`EXAMPLES`] distinct examples with their own counts, and
//! the log line shows them all, with how many distinct ones did not fit.
//!
//! Cost: the example closure runs for the first [`DENSE`] hits of a kind in a window and then for
//! every [`STRIDE`]th, so a kind hit 20,000 times a present formats a few hundred strings per window,
//! spread over the whole window, not only its start. Counts of examples are counts among those
//! sampled, not of all hits.

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Distinct examples kept per kind and window.
pub const EXAMPLES: usize = 8;
/// Hits of a kind per window whose example is always formed.
pub const DENSE: u64 = 64;
/// After [`DENSE`]: every STRIDE-th hit's example is formed.
pub const STRIDE: u64 = 64;

#[derive(Default, Debug, Clone)]
pub struct Issue {
    /// Hits since the start.
    pub n: u64,
    /// `n` at the last log line.
    pub at_line: u64,
    /// This window's distinct examples, first seen first, with their counts among the sampled hits.
    pub examples: Vec<(String, u64)>,
    /// Sampled hits whose example was not kept (more than [`EXAMPLES`] distinct ones).
    pub other: u64,
}

impl Issue {
    /// Hits since the last log line.
    pub fn window(&self) -> u64 {
        self.n - self.at_line
    }

    /// One hit of the kind; `ex` is called only when this hit is sampled.
    pub fn hit(&mut self, ex: impl FnOnce() -> String) {
        let k = self.window();
        self.n += 1;
        if k == 0 {
            // The first hit of a window: the previous window's examples are not this one's.
            self.examples.clear();
            self.other = 0;
        }
        if k >= DENSE && !(k - DENSE).is_multiple_of(STRIDE) {
            return;
        }
        let s = ex();
        if let Some(e) = self.examples.iter_mut().find(|e| e.0 == s) {
            e.1 += 1;
        } else if self.examples.len() < EXAMPLES {
            self.examples.push((s, 1));
        } else {
            self.other += 1;
        }
    }

    /// `count` hits counted elsewhere (descjob's helper thread), with one example for them all.
    pub fn add(&mut self, count: u64, example: String) {
        if count == 0 {
            return;
        }
        if self.window() == 0 {
            self.examples.clear();
            self.other = 0;
        }
        self.n += count;
        if let Some(e) = self.examples.iter_mut().find(|e| e.0 == example) {
            e.1 += count;
        } else if self.examples.len() < EXAMPLES {
            self.examples.push((example, count));
        } else {
            self.other += count;
        }
    }

    /// The examples as one string: `a (x3); b (x1); +2 sampled not shown`.
    pub fn examples_line(&self) -> String {
        let mut out = String::new();
        for (i, (s, c)) in self.examples.iter().enumerate() {
            if i > 0 {
                out.push_str("; ");
            }
            let _ = write!(out, "{s} (x{c})");
        }
        if self.other > 0 {
            let _ = write!(out, "; +{} sampled with other examples", self.other);
        }
        out
    }
}

/// Every kind's issue, by kind.
pub type Issues = BTreeMap<String, Issue>;

impl crate::VulkanBackend {
    /// One hit of kind `cat`, with its example (`Issue::hit`).
    pub(crate) fn note(&mut self, cat: &str, ex: impl FnOnce() -> String) {
        // Looked up first: the key is allocated only for a new kind (hot kinds come ~20k times a present).
        if let Some(e) = self.issues.get_mut(cat) {
            e.hit(ex);
            return;
        }
        self.issues.entry(cat.to_owned()).or_default().hit(ex);
    }
}

impl crate::VulkanBackend {
    /// A rule-32 error (AGENTS.md rule 32; `umem::loud::fail`): unexpected title data or call. The
    /// first 16 per kind are logged in full with `detail` (raw words, hash, queue) plus the current
    /// pipeline and present; all are counted, also in the issue lines; `VKB_STRICT=1` aborts.
    /// `kind` is fixed text (no numbers). The caller keeps today's behaviour unless the console's is
    /// quoted at the site.
    #[track_caller]
    pub(crate) fn fail(&mut self, kind: &str, detail: impl FnOnce() -> String) {
        let (pipe, present) = (self.rec.cur_pipeline, self.present_no);
        umem::loud::fail(kind, || format!("vkback: {} (current pipeline {pipe:#x}, present {present})", detail()));
        self.note(kind, String::new);
    }
}

/// The log lines for one window: each kind hit in it with its window count, total and examples,
/// then one line naming the quiet kinds (hit before, not in this window) with their totals.
/// Marks the window as logged.
pub fn window_lines(issues: &mut Issues) -> Vec<String> {
    let mut lines = vec![];
    let mut quiet = vec![];
    for (k, i) in issues.iter_mut() {
        let w = i.window();
        if w == 0 {
            quiet.push(format!("{k} ({})", i.n));
            continue;
        }
        lines.push(format!("  issue {:>7} {k}: +{w} this window, {} distinct sampled: {}", i.n, i.examples.len() + usize::from(i.other > 0), i.examples_line()));
        i.at_line = i.n;
    }
    if !quiet.is_empty() {
        lines.push(format!("  issues quiet this window: {}", quiet.join(", ")));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_examples_are_kept_and_counted() {
        let mut i = Issue::default();
        for _frame in 0..3 {
            for e in ["64x128", "64x150", "64x320"] {
                i.hit(|| format!("{e} frame-independent"));
            }
        }
        assert_eq!(i.n, 9);
        assert_eq!(i.examples.len(), 3);
        assert!(i.examples.iter().all(|e| e.1 == 3));
        assert!(i.examples_line().contains("64x150 frame-independent (x3)"));
    }

    #[test]
    fn overflow_is_counted_and_sampling_thins_out() {
        let mut i = Issue::default();
        let mut formed = 0;
        for n in 0..(DENSE + 10 * STRIDE) {
            i.hit(|| {
                formed += 1;
                format!("e{n}")
            });
        }
        assert_eq!(formed, DENSE + 10);
        assert_eq!(i.examples.len(), EXAMPLES);
        assert_eq!(i.other, formed - EXAMPLES as u64);
    }

    #[test]
    fn a_window_starts_with_its_own_examples() {
        let mut m = Issues::new();
        m.entry("k".into()).or_default().hit(|| "old".into());
        let l = window_lines(&mut m);
        assert!(l[0].contains("+1 this window") && l[0].contains("old (x1)"));
        assert_eq!(window_lines(&mut m), vec!["  issues quiet this window: k (1)".to_string()]);
        m.get_mut("k").unwrap().hit(|| "new".into());
        let l = window_lines(&mut m);
        assert!(l[0].contains("new (x1)") && !l[0].contains("old"));
    }
}
