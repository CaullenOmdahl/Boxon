//! Pipelines skipped on purpose (`VKB_SKIP_FILE`, and `<VKB_LIVE_SHOT>.skip` during a run): to bisect a
//! wrong picture by pass, as RenderDoc replay of a world capture does not fit in RAM yet
//! (running-the-game.md). Entries are pipeline ids (the title's handles: valid within one run only) or
//! shader hashes (stable across runs): a pipeline is skipped if its id or any of its shaders is listed.

use crate::{HashSet, VulkanBackend};

/// The entries of a skip list: whitespace-separated, lower-case hex, `0x` and a `stage:` prefix dropped.
pub(crate) fn parse(t: &str) -> HashSet<String> {
    t.split_whitespace().map(|x| x.rsplit(':').next().unwrap_or(x).trim_start_matches("0x").to_ascii_lowercase()).collect()
}

impl VulkanBackend {
    /// `<shot>.skip`: the pipelines (hex ids) skipped from now on, replacing `VKB_SKIP_FILE`'s, for
    /// bisecting a wrong picture within one run (pass-level shots); an empty file skips none.
    pub(crate) fn skip_file_at_present(&mut self, base: &std::path::Path, log: &mut dyn FnMut(&str)) {
        let sk = base.with_extension("skip");
        if let Ok(t) = std::fs::read_to_string(&sk) {
            self.pipes.skip_pipes = parse(&t);
            log(&format!("vkback live: skipping {} pipelines from now on", self.pipes.skip_pipes.len()));
            let _ = std::fs::remove_file(&sk);
        }
    }

    /// Whether pipeline `id` is on the skip list (by id or by one of its shaders' hashes).
    pub(crate) fn skip_listed(&self, id: u64) -> bool {
        if self.pipes.skip_pipes.is_empty() {
            return false;
        }
        self.pipes.skip_pipes.contains(&format!("{id:x}"))
            || self.pipes.pipelines.get(&id).is_some_and(|p| p.shaders.iter().any(|(_, i)| self.cfg.shaders.get(*i as usize).is_some_and(|x| self.pipes.skip_pipes.contains(&x.1.to_ascii_lowercase()))))
    }
}
