//! What the ExecuteIndirect clamp (shaders/clamp.comp) changed in the title's records, reported
//! (AGENTS.md rule 32: unexpected input fails loudly). The clamp runs on the GPU; each record it
//! changes other than by its count buffer goes into a small host-visible report buffer (its count, and
//! the last 64 entries: tag, kind and reason, the five words read). At each present the new entries
//! are read; each is a rule-32 error (`umem::loud::fail`: the first 16 of each kind/reason logged in
//! full with the op's pipeline and frame, the tag indexing [`Tags`], filled when the clamp is
//! recorded; an abort under VKB_STRICT=1), and counted per kind in the issue lines (`note`). Owner shore-jar (greenfield/shore-jar), after the mesh records whose y/z
//! of 0 ran 0 groups unseen (black shore, 2026-11-29). Thread: the renderer, at a present.

use crate::VulkanBackend;

/// Entries the report buffer keeps (clamp.comp: `i % 64`), 8 words each after the count word.
const KEPT: u32 = 64;
/// Bytes of the report buffer.
pub(crate) const BYTES: u64 = 4 + KEPT as u64 * 32;
/// Ops remembered for their tag (pipeline, frame): more than a frame's clamps between two presents.
const TAGS: usize = 1 << 16;

#[derive(Default)]
pub(crate) struct Tags {
    of: Vec<(u64, u64)>,
    /// Report entries read so far (the buffer's count word when last looked at).
    seen: u32,
    pub(crate) job_head: u64,
}

impl Tags {
    /// The tag for the op being recorded now (pipeline `pipe`, frame `frame`).
    pub(crate) fn tag(&mut self, n: u64, pipe: u64, frame: u64) -> u32 {
        if self.of.len() < TAGS {
            self.of.resize(TAGS, (0, 0));
        }
        self.of[n as usize % TAGS] = (pipe, frame);
        n as u32
    }
}

/// The text of a reason bit set (clamp.comp's `why`).
fn why_text(kind: u32, why: u32) -> String {
    let kinds = ["Draw", "DrawIndexed", "Dispatch", "DispatchMesh"];
    let mut r = vec![];
    for (bit, t) in [(1, "mesh x over 65,535: run empty"), (2, "mesh y or z neither 0 nor 1: run as (x, 1, 1)"), (4, "draw count 2^23 or more: run empty"), (8, "draw instances capped under 2^26"), (16, "dispatch dimensions capped"), (32, "dispatch over 2^26 groups: run empty"), (64, "arguments changed after the epoch prologue's clamp read them (VKB_CLAMP_VERIFY)")] {
        if why & bit != 0 {
            r.push(t);
        }
    }
    format!("{} record changed by the clamp ({})", kinds.get(kind as usize).copied().unwrap_or("?"), r.join(", "))
}

impl VulkanBackend {
    /// At a present (live.rs): the new report entries. Returns the lines to log (the first 16 of each
    /// kind/reason); every entry is also counted with `note`.
    pub(crate) fn clamp_reports(&mut self) -> Vec<String> {
        let Some(ptr) = self.pipes.clamp_rep.as_ref().map(|b| b.ptr as *const u32) else { return vec![] };
        let n = unsafe { std::ptr::read_volatile(ptr) };
        let seen = self.pipes.clamp_tags.seen;
        if n == seen {
            return vec![];
        }
        self.pipes.clamp_tags.seen = n;
        let new = n.wrapping_sub(seen);
        let mut out = vec![];
        if new > KEPT {
            out.push(format!("vkback live: clamp report: {} records changed since the last present, the last {KEPT} kept", new));
        }
        for i in n.wrapping_sub(new.min(KEPT))..n {
            let s = 1 + (i % KEPT) as usize * 8;
            let w: Vec<u32> = (0..8).map(|k| unsafe { std::ptr::read_volatile(ptr.add(s + k)) }).collect();
            let (kind, why) = (w[1] & 0xff, w[1] >> 8);
            let (pipe, frame) = self.pipes.clamp_tags.of.get(w[0] as usize % TAGS).copied().unwrap_or((0, 0));
            let text = why_text(kind, why);
            // The first 16 per kind/reason in full, all counted; aborts under VKB_STRICT=1 (umem loud.rs).
            umem::loud::fail(&text, || format!("vkback live: words {:x?} (prologue's first word {:#x}) pipeline {pipe:#x} ({}) frame {frame} (GPU clamp report)", &w[2..7], w[7], self.pipeline_desc(pipe)));
            self.note(&text, || format!("{:x?} pipeline {pipe:#x} frame {frame}", &w[2..7]));
        }
        // Entries past the 64 kept are counted under one kind, never dropped silently.
        if new > KEPT {
            umem::loud::fail("clamp report entries past the 64 kept between two presents (records changed, words lost)", || format!("vkback live: {} entries lost, {new} since the last present", new - KEPT));
        }
        for _ in KEPT..new.max(KEPT) {
            self.note("clamp report entries past the 64 kept between two presents", String::new);
        }
        out
    }
}

#[cfg(test)]
pub(crate) fn clamp_dispatch_bounds(a0: u32, b0: u32, c0: u32, max_wg: [u32; 3], counted_out: bool) -> ([u32; 3], u32) {
    const MAX_TOTAL_GROUPS: u64 = 1 << 26;
    let mut a = a0.min(max_wg[0]);
    let mut b = b0.min(max_wg[1]);
    let mut c = c0.min(max_wg[2]);
    let mut why = if a != a0 || b != b0 || c != c0 { 16 } else { 0 };
    let over = u64::from(a) * u64::from(b) * u64::from(c) > MAX_TOTAL_GROUPS;
    if over && !counted_out {
        why |= 32;
    }
    if over || counted_out {
        a = 0;
        b = 0;
        c = 0;
    }
    ([a, b, c], why)
}

#[cfg(test)]
mod tests {
    #[test]
    fn reasons_are_named() {
        assert!(super::why_text(3, 1).contains("mesh x over 65,535"));
        assert!(super::why_text(0, 12).contains("instances capped"));
        assert!(super::why_text(2, 32).contains("over 2^26 groups"));
    }

    #[test]
    fn dispatch_clamp_allows_large_2d_dispatches_and_blocks_garbage_without_u32_overflow() {
        let radv = [u32::MAX, 65535, 65535];
        assert_eq!(super::clamp_dispatch_bounds(6786, 165, 1, radv, false), ([6786, 165, 1], 0));
        assert_eq!(super::clamp_dispatch_bounds(5810, 227, 1, radv, false), ([5810, 227, 1], 0));
        assert_eq!(super::clamp_dispatch_bounds(65536, 1, 1, radv, false), ([65536, 1, 1], 0));
        assert_eq!(super::clamp_dispatch_bounds(65535, 65535, 65535, radv, false), ([0, 0, 0], 32));
        assert_eq!(super::clamp_dispatch_bounds(u32::MAX, u32::MAX, 1, radv, false), ([0, 0, 0], 16 | 32));
    }
}
