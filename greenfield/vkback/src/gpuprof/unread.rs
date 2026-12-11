//! Census of GPU work whose results nothing reads (`#276`), part of the `gpuprof` report
//! (`gpuprof unread *` lines).
//!
//! The window is three consecutive frames, all recorded serially: a **lead** frame (hashes only),
//! the **profiled** frame (the one `gpuprof` times, `mode=op` for per-op ms) and an **ahead** frame
//! (what a result written in the profiled frame could still be read by). The report comes one
//! present after the profiled frame's, from [`VulkanBackend::gpu_unread_report`].
//!
//! What the backend can and cannot prove (T0 audit, `docs/wiki/unknowns.md`):
//! - It sees every draw's and clear's attachments, every copy, resolve and present, every fill and
//!   upload, and every BLAS/TLAS build. It does **not** see what a draw or dispatch reads or what a
//!   dispatch writes: the title indexes its descriptor heap from the shader, and the PE side leaves
//!   out slot reads it already sent, so no per-op read set exists. A dispatch's UAV writes are
//!   therefore *unattributed*, never counted as dead.
//! - So "dead" here means **provably unreadable**: an attachment no descriptor slot shows (and no
//!   depth twin), never named by a copy, resolve or present in the window. A written resource with a
//!   view is *unproven*: some op may have sampled it.
//! - Fills, uploads and BLAS/TLAS builds have no per-piece GPU time (the setup spans are per run of a
//!   kind), so their ms are the kind's span ms scaled by bytes (fills, uploads), triangles (BLAS) or
//!   count (TLAS): estimates, marked `est`.
//!
//! Ownership and threading: owned by [`super::ProfTags`], renderer thread only. Every hook returns
//! at once while [`Phase::Off`] (a field load and compare); nothing runs outside a `gpuprof` request.
//! INVARIANT (#276): a hook may only *read* backend state and append here; it must never change what
//! is recorded or submitted, and the frames of the window record serially (`live/execpar.rs`) so
//! that the hooks see every op.

use crate::fx::{HashMap, HashSet};

/// Where the window is. Frames are numbered `Lead` 0, `Profile` 1, `Ahead` 2 in the records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Phase {
    #[default]
    Off,
    Lead,
    Profile,
    Ahead,
}

impl Phase {
    fn frame(self) -> u8 {
        match self {
            Phase::Off | Phase::Lead => 0,
            Phase::Profile => 1,
            Phase::Ahead => 2,
        }
    }
}

/// Most bytes of title memory hashed per window (BLAS inputs); builds past it count as unhashed.
const HASH_CAP: u64 = 256 << 20;
/// Largest piece read from title memory at once while hashing.
const HASH_CHUNK: usize = 1 << 20;
/// Listed rows per report line group.
const TOP: usize = 6;

/// A draw's or clear's attachment writes in the profiled or ahead frame.
#[derive(Clone, Copy, Debug)]
struct OpWrite {
    frame: u8,
    /// The op's timestamp index in `marks` (profiled frame only; its ms is `Timing::op_us`).
    mark: usize,
    clear: bool,
    resources: [u64; 9],
    n: u8,
}

/// A texture fill or upload recorded into the setup buffers.
#[derive(Clone, Copy, Debug)]
struct SetupItem {
    frame: u8,
    /// `vk::Image` raw handle: `res.shown` counts the slots showing it.
    image: u64,
    bytes: u64,
}

/// A BLAS build or refit.
#[derive(Clone, Copy, Debug)]
struct BlasBuild {
    frame: u8,
    tris: u64,
    /// Input hash equals the previous build of the same guest address.
    same: bool,
    hashed: bool,
}

/// GPU time of the profiled frame, set at its report (`mode=op` gives per-op ms).
#[derive(Debug, Default)]
pub(crate) struct Timing {
    /// Per recorded op of the profiled frame, in `ops` order (`None` in `mode=pass`).
    op_us: Vec<Option<f64>>,
    fills_ms: f64,
    uploads_ms: f64,
    blas_ms: f64,
    tlas_ms: f64,
    dispatch_ms: f64,
    draw_ms: f64,
    clear_ms: f64,
}

/// What the final report asks the backend about the world at the end of the window.
pub(crate) trait World {
    /// Descriptor slots showing the image of `resource` (a depth twin of it counts as one).
    fn slots(&self, resource: u64) -> u32;
    /// `fmt WxH`, and whether it is a placed (aliasing) resource.
    fn describe(&self, resource: u64) -> (String, bool);
    /// Slots showing the image with raw handle `image`.
    fn image_shown(&self, image: u64) -> bool;
    /// Structure-view slots naming the TLAS built for guest address `va`.
    fn tlas_slots(&self, va: u64) -> usize;
}

/// The census of one window.
#[derive(Debug, Default)]
pub(crate) struct Unread {
    pub(crate) phase: Phase,
    ops: Vec<OpWrite>,
    /// Resources a copy, resolve or present names in the profiled or ahead frame.
    touched: HashSet<u64>,
    fills: Vec<SetupItem>,
    uploads: Vec<SetupItem>,
    blas: Vec<BlasBuild>,
    /// `(frame, guest address)` per TLAS build.
    tlas: Vec<(u8, u64)>,
    last_blas: HashMap<u64, u64>,
    hashed: u64,
    pub(crate) timing: Timing,
}

impl Unread {
    /// Any hook should record now.
    #[inline(always)]
    pub(crate) fn armed(&self) -> bool {
        self.phase != Phase::Off
    }

    /// Starts a window with its lead frame.
    pub(crate) fn begin(&mut self) {
        *self = Unread { phase: Phase::Lead, ..Default::default() };
    }

    /// Frames of the window record serially while it is open.
    pub(crate) fn serial(&self) -> bool {
        self.armed()
    }

    pub(crate) fn op(&mut self, mark: usize, clear: bool, resources: &[u64]) {
        let phase = self.phase;
        if !matches!(phase, Phase::Profile | Phase::Ahead) {
            return;
        }
        let mut o = OpWrite { frame: phase.frame(), mark, clear, resources: [0; 9], n: 0 };
        for &r in resources.iter().filter(|&&r| r != 0).take(9) {
            o.resources[o.n as usize] = r;
            o.n += 1;
        }
        self.ops.push(o);
    }

    /// A copy, resolve or present names these resources.
    pub(crate) fn named(&mut self, resources: &[u64]) {
        if matches!(self.phase, Phase::Profile | Phase::Ahead) {
            self.touched.extend(resources.iter().copied().filter(|&r| r != 0));
        }
    }

    pub(crate) fn fill(&mut self, image: u64, bytes: u64) {
        if matches!(self.phase, Phase::Profile | Phase::Ahead) {
            self.fills.push(SetupItem { frame: self.phase.frame(), image, bytes });
        }
    }

    pub(crate) fn upload(&mut self, image: u64, bytes: u64) {
        if matches!(self.phase, Phase::Profile | Phase::Ahead) {
            self.uploads.push(SetupItem { frame: self.phase.frame(), image, bytes });
        }
    }

    /// Bytes of title memory the window may still hash.
    pub(crate) fn hash_budget(&self) -> u64 {
        HASH_CAP.saturating_sub(self.hashed)
    }

    /// A BLAS build of `tris` triangles into guest address `va`, its inputs hashing to `hash`
    /// (`None`: not hashed). `same` when the previous build of `va` (any frame of the window) had the
    /// same hash.
    pub(crate) fn blas_build(&mut self, va: u64, tris: u64, hash: Option<u64>, hashed_bytes: u64) {
        self.hashed += hashed_bytes;
        let same = hash.is_some_and(|h| self.last_blas.insert(va, h) == Some(h));
        if hash.is_none() {
            self.last_blas.remove(&va);
        }
        if self.phase != Phase::Lead {
            self.blas.push(BlasBuild { frame: self.phase.frame(), tris, same, hashed: hash.is_some() });
        }
    }

    pub(crate) fn tlas_build(&mut self, va: u64) {
        if matches!(self.phase, Phase::Profile | Phase::Ahead) {
            self.tlas.push((self.phase.frame(), va));
        }
    }

    /// The report lines, and the window closes.
    pub(crate) fn report(&mut self, world: &impl World) -> Vec<String> {
        let mut out = vec![];
        let t = std::mem::take(&mut self.timing);
        let have_ms = t.op_us.len() == self.ops.iter().filter(|o| o.frame == 1).count() && t.op_us.iter().any(Option::is_some);
        out.push(format!(
            "gpuprof unread window: lead+profile+ahead frames, {} op writes, {} copies/resolves/presents named, {:.1} MiB of title memory hashed; per-op ms {}",
            self.ops.len(),
            self.touched.len(),
            self.hashed as f64 / (1 << 20) as f64,
            if have_ms { "yes (mode=op)" } else { "no (mode=pass)" },
        ));
        // dead_write: per written resource of the profiled frame.
        #[derive(Default)]
        struct Row {
            ops: u32,
            clears: u32,
            us: f64,
        }
        let mut rows: HashMap<u64, Row> = HashMap::default();
        let mut k = 0usize;
        for o in &self.ops {
            if o.frame != 1 {
                continue;
            }
            let us = t.op_us.get(k).copied().flatten().unwrap_or(0.0);
            k += 1;
            for &r in &o.resources[..o.n as usize] {
                let row = rows.entry(r).or_default();
                row.ops += 1;
                row.clears += u32::from(o.clear);
                // An op's time is shared by its attachments.
                row.us += us / f64::from(o.n.max(1));
            }
        }
        let (mut dead, mut unproven) = ((0u32, 0u32, 0.0f64), (0u32, 0u32, 0.0f64));
        let mut dead_rows: Vec<(u64, u32, u32, f64)> = vec![];
        let mut unproven_rows: Vec<(u64, u32, u32, f64)> = vec![];
        for (&r, row) in &rows {
            let provable = !self.touched.contains(&r) && world.slots(r) == 0;
            let acc = if provable { &mut dead } else { &mut unproven };
            acc.0 += row.ops;
            acc.1 += row.clears;
            acc.2 += row.us;
            let v = (r, row.ops, row.clears, row.us);
            if provable { dead_rows.push(v) } else { unproven_rows.push(v) }
        }
        let ms = |us: f64| us / 1e3;
        out.push(format!(
            "gpuprof unread dead_write: provable (no slot, twin, copy, resolve or present) {} resources {} writes ({} clears) {:.2} ms | unproven (has a view; readers of a draw or dispatch are not observable) {} resources {} writes ({} clears) {:.2} ms | of draw {:.2} ms, clear {:.2} ms",
            dead_rows.len(), dead.0, dead.1, ms(dead.2),
            rows.len() - dead_rows.len(), unproven.0, unproven.1, ms(unproven.2),
            t.draw_ms, t.clear_ms,
        ));
        out.push(format!(
            "gpuprof unread dead_write unattributed: dispatch {:.2} ms (UAV writes and reads are not observable; never counted dead)",
            t.dispatch_ms,
        ));
        dead_rows.sort_by(|a, b| b.3.total_cmp(&a.3).then(b.1.cmp(&a.1)));
        for (r, ops, clears, us) in dead_rows.into_iter().take(TOP) {
            let (what, placed) = world.describe(r);
            out.push(format!(
                "gpuprof unread dead_write top {r:#x} {what}{}: {ops} writes ({clears} clears), {:.2} ms",
                if placed { " placed (an alias could read it)" } else { "" },
                ms(us),
            ));
        }
        unproven_rows.sort_by(|a, b| b.3.total_cmp(&a.3).then(b.1.cmp(&a.1)));
        for (r, ops, clears, us) in unproven_rows.into_iter().take(TOP) {
            let (what, placed) = world.describe(r);
            out.push(format!(
                "gpuprof unread unproven top {r:#x} {what}{}: {ops} writes ({clears} clears), {:.2} ms, shown by {} slots{}",
                if placed { " placed" } else { "" },
                ms(us),
                world.slots(r),
                if self.touched.contains(&r) { ", named by a copy/resolve/present" } else { "" },
            ));
        }
        // dead_setup.
        for (name, items, span_ms) in [("fills", &self.fills, t.fills_ms), ("uploads", &self.uploads, t.uploads_ms)] {
            let prof: Vec<&SetupItem> = items.iter().filter(|i| i.frame == 1).collect();
            let bytes: u64 = prof.iter().map(|i| i.bytes).sum();
            let unbound: Vec<&&SetupItem> = prof.iter().filter(|i| !world.image_shown(i.image)).collect();
            let ub_bytes: u64 = unbound.iter().map(|i| i.bytes).sum();
            let ahead: HashSet<u64> = items.iter().filter(|i| i.frame == 2).map(|i| i.image).collect();
            let refilled = prof.iter().filter(|i| ahead.contains(&i.image)).count();
            let est = |b: u64| if bytes == 0 { 0.0 } else { span_ms * b as f64 / bytes as f64 };
            out.push(format!(
                "gpuprof unread dead_setup {name}: {} in the profiled frame, {:.1} MiB, {:.2} ms (span) | never bound (no slot shows the image at the end) {} {:.1} MiB est {:.2} ms | filled again in the ahead frame {}",
                prof.len(), bytes as f64 / (1 << 20) as f64, span_ms,
                unbound.len(), ub_bytes as f64 / (1 << 20) as f64, est(ub_bytes), refilled,
            ));
        }
        // rtas_redundant.
        let blas: Vec<&BlasBuild> = self.blas.iter().filter(|b| b.frame == 1).collect();
        let tris: u64 = blas.iter().map(|b| b.tris).sum();
        let same: Vec<&&BlasBuild> = blas.iter().filter(|b| b.same).collect();
        let same_tris: u64 = same.iter().map(|b| b.tris).sum();
        let unhashed = blas.iter().filter(|b| !b.hashed).count();
        let est_blas = if tris == 0 { 0.0 } else { t.blas_ms * same_tris as f64 / tris as f64 };
        out.push(format!(
            "gpuprof unread rtas_redundant BLAS: {} builds/refits {} tris, {:.2} ms (span) | input bytes equal to the previous build of the same BLAS {} ({} tris) est {:.2} ms | unhashed {}",
            blas.len(), tris, t.blas_ms, same.len(), same_tris, est_blas, unhashed,
        ));
        let tlas: Vec<&(u8, u64)> = self.tlas.iter().filter(|b| b.0 == 1).collect();
        let dead_tlas = tlas.iter().filter(|b| world.tlas_slots(b.1) == 0).count();
        let est_tlas = if tlas.is_empty() { 0.0 } else { t.tlas_ms * dead_tlas as f64 / tlas.len() as f64 };
        out.push(format!(
            "gpuprof unread rtas_redundant TLAS: {} builds, {:.2} ms (span) | no structure-view slot names it at the end (no ray query can trace it) {} est {:.2} ms",
            tlas.len(), t.tlas_ms, dead_tlas, est_tlas,
        ));
        self.phase = Phase::Off;
        out
    }

    /// Records the profiled frame's times: `op_us` per recorded op of the profiled frame in order.
    pub(crate) fn set_timing(&mut self, op_us: Vec<Option<f64>>, class_ms: impl Fn(&str) -> f64) {
        self.timing = Timing {
            op_us,
            fills_ms: class_ms(super::SETUP_FILLS),
            uploads_ms: class_ms(super::SETUP_UPLOADS),
            blas_ms: class_ms(super::SETUP_BLAS),
            tlas_ms: class_ms(super::SETUP_TLAS),
            dispatch_ms: class_ms("op: dispatch") + class_ms(crate::INDIRECT_CLASS),
            draw_ms: class_ms("op: draw"),
            clear_ms: class_ms("op: clear"),
        };
    }

    /// The profiled frame's op marks, in recording order.
    pub(crate) fn profile_marks(&self) -> Vec<usize> {
        self.ops.iter().filter(|o| o.frame == 1).map(|o| o.mark).collect()
    }
}

/// A 64-bit mix of `bytes` into `h` (the census only compares hashes of one run).
pub(crate) fn mix(mut h: u64, bytes: &[u8]) -> u64 {
    let (words, rest) = bytes.as_chunks::<8>();
    for w in words {
        h = (h ^ u64::from_le_bytes(*w)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 29;
    }
    for &b in rest {
        h = (h ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
    }
    h
}

impl crate::VulkanBackend {
    /// A draw's or clear's attachments, from `pre_op` (the op's mark is `mark`).
    pub(crate) fn unread_op(&mut self, class: &'static str, mark: usize, clear_att: Option<u64>) {
        let mut res = [0u64; 9];
        let mut n = 0;
        match class {
            "op: draw" => {
                for t in self.rec.targets.iter().chain(self.rec.depth_target.iter()).take(9) {
                    res[n] = t.resource;
                    n += 1;
                }
            }
            "op: clear" => {
                // INVARIANT (#276): `pre_op_precise` takes `sync.clear_att`; the caller read it first.
                if let Some(a) = clear_att {
                    res[0] = a;
                    n = 1;
                }
            }
            _ => return,
        }
        self.prof_tags.unread.op(mark, class == "op: clear", &res[..n]);
    }

    /// Copies, resolves and presents name resources the census must not call dead.
    #[inline]
    pub(crate) fn unread_named(&mut self, resources: &[u64]) {
        if self.prof_tags.unread.armed() {
            self.prof_tags.unread.named(resources);
        }
    }

    /// The setup work about to be recorded: its texture fills.
    pub(crate) fn unread_fills(&mut self, fills: &[crate::FillWork]) {
        use ash::vk::Handle;
        for f in fills {
            self.prof_tags.unread.fill(f.image.as_raw(), f.bytes);
        }
    }

    /// A BLAS build into guest address `va`: hashes its inputs (`spans`: title address and length of
    /// vertex, index and transform data) and notes it.
    pub(crate) fn unread_blas(&mut self, va: u64, guest_flags: u32, spans: &[(u64, u64)], tris: u64) {
        let budget = self.prof_tags.unread.hash_budget();
        let total: u64 = spans.iter().map(|s| s.1).sum();
        let Some(tm) = self.tm.as_ref().filter(|_| total <= budget) else {
            self.prof_tags.unread.blas_build(va, tris, None, 0);
            return;
        };
        let mut h = mix(0xcbf2_9ce4_8422_2325, &guest_flags.to_le_bytes());
        let mut buf = vec![0u8; HASH_CHUNK];
        let mut read = 0u64;
        for &(addr, len) in spans {
            h = mix(h, &len.to_le_bytes());
            let mut at = 0u64;
            while at < len {
                let n = ((len - at) as usize).min(HASH_CHUNK);
                if tm.m.read_backing((addr + at) as usize, &mut buf[..n]).is_err() {
                    self.prof_tags.unread.blas_build(va, tris, None, read);
                    return;
                }
                h = mix(h, &buf[..n]);
                at += n as u64;
                read += n as u64;
            }
        }
        self.prof_tags.unread.blas_build(va, tris, Some(h), read);
    }

    /// The report one present after the profiled frame's: closes the window.
    pub fn gpu_unread_report(&mut self) -> Vec<String> {
        let mut un = std::mem::take(&mut self.prof_tags.unread);
        let lines = un.report(&BackendWorld { be: self });
        self.prof_tags.unread = un;
        lines
    }
}

/// The backend as the census's [`World`].
struct BackendWorld<'a> {
    be: &'a crate::VulkanBackend,
}

impl World for BackendWorld<'_> {
    fn slots(&self, resource: u64) -> u32 {
        use ash::vk::Handle;
        let shown = self.be.res.images.get(&resource).map_or(0, |i| self.be.res.shown.1.get(&i.image.as_raw()).copied().unwrap_or(0));
        shown + u32::from(self.be.has_twin(resource))
    }

    fn describe(&self, resource: u64) -> (String, bool) {
        let what = self.be.res.images.get(&resource).map_or("?".to_string(), |i| format!("{:?} {}x{}", i.fmt, i.desc.width, i.desc.height));
        (what, self.be.res.placed_keys.contains_key(&resource))
    }

    fn image_shown(&self, image: u64) -> bool {
        self.be.res.shown.1.contains_key(&image)
    }

    fn tlas_slots(&self, va: u64) -> usize {
        self.be.rtas.slots_for_guest_tlas(va).len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Fake {
        viewed: HashSet<u64>,
        shown: HashSet<u64>,
        tlas: HashSet<u64>,
    }

    impl World for Fake {
        fn slots(&self, r: u64) -> u32 {
            u32::from(self.viewed.contains(&r)) * 2
        }
        fn describe(&self, r: u64) -> (String, bool) {
            (format!("fake{r}"), false)
        }
        fn image_shown(&self, i: u64) -> bool {
            self.shown.contains(&i)
        }
        fn tlas_slots(&self, va: u64) -> usize {
            usize::from(self.tlas.contains(&va))
        }
    }

    fn line<'a>(out: &'a [String], key: &str) -> &'a str {
        out.iter().find(|l| l.contains(key)).unwrap_or_else(|| panic!("no {key} in {out:?}"))
    }

    #[test]
    fn hooks_do_nothing_while_the_window_is_closed() {
        let mut u = Unread::default();
        assert!(!u.armed());
        u.op(0, false, &[1]);
        u.named(&[1]);
        u.fill(1, 10);
        u.upload(1, 10);
        u.tlas_build(1);
        assert!(u.ops.is_empty() && u.touched.is_empty() && u.fills.is_empty() && u.uploads.is_empty() && u.tlas.is_empty());
    }

    #[test]
    fn a_target_nothing_shows_or_copies_is_provably_dead_and_a_viewed_one_is_not() {
        let mut u = Unread::default();
        u.begin();
        u.phase = Phase::Profile;
        u.op(3, false, &[10]); // never viewed
        u.op(5, false, &[11, 12]); // 11 viewed, 12 copied
        u.op(7, true, &[10]);
        u.named(&[12]);
        u.set_timing(vec![Some(100.0), Some(200.0), Some(50.0)], |c| if c == "op: draw" { 0.3 } else { 0.0 });
        let w = Fake { viewed: [11].into_iter().collect(), ..Default::default() };
        let out = u.report(&w);
        let dw = line(&out, "dead_write: provable");
        assert!(dw.contains("provable (no slot, twin, copy, resolve or present) 1 resources 2 writes (1 clears) 0.15 ms"), "{dw}");
        assert!(dw.contains("unproven (has a view; readers of a draw or dispatch are not observable) 2 resources 2 writes (0 clears) 0.20 ms"), "{dw}");
        assert!(line(&out, "dead_write top 0xa").contains("2 writes (1 clears), 0.15 ms"));
        assert_eq!(u.phase, Phase::Off, "the report closes the window");
        // The viewed resource with the most time is listed, with its slot count; the copied one says so.
        assert!(line(&out, "unproven top 0xc").contains("shown by 0 slots, named by a copy/resolve/present"));
        assert!(line(&out, "unproven top 0xb").contains("shown by 2 slots"));
    }

    #[test]
    fn a_resource_copied_in_the_ahead_frame_is_not_dead() {
        let mut u = Unread::default();
        u.begin();
        u.phase = Phase::Profile;
        u.op(1, false, &[20]);
        u.phase = Phase::Ahead;
        u.named(&[20]);
        u.set_timing(vec![Some(10.0)], |_| 0.0);
        let out = u.report(&Fake::default());
        assert!(line(&out, "dead_write: provable").contains("provable (no slot, twin, copy, resolve or present) 0 resources"));
    }

    #[test]
    fn dead_setup_counts_unbound_fills_and_refills_in_the_ahead_frame() {
        let mut u = Unread::default();
        u.begin();
        u.phase = Phase::Profile;
        u.fill(1, 1 << 20);
        u.fill(2, 3 << 20);
        u.upload(9, 1 << 10);
        u.phase = Phase::Ahead;
        u.fill(2, 3 << 20);
        u.set_timing(vec![], |c| if c == super::super::SETUP_FILLS { 4.0 } else { 0.0 });
        let w = Fake { shown: [2].into_iter().collect(), ..Default::default() };
        let out = u.report(&w);
        let f = line(&out, "dead_setup fills");
        assert!(f.contains("2 in the profiled frame, 4.0 MiB, 4.00 ms (span)"), "{f}");
        assert!(f.contains("never bound (no slot shows the image at the end) 1 1.0 MiB est 1.00 ms"), "{f}");
        assert!(f.contains("filled again in the ahead frame 1"), "{f}");
        assert!(line(&out, "dead_setup uploads").contains("never bound (no slot shows the image at the end) 1"));
    }

    #[test]
    fn a_blas_build_with_the_previous_input_hash_is_redundant_and_the_lead_frame_seeds_it() {
        let mut u = Unread::default();
        u.begin();
        // Lead frame: BLAS 1 and 2 built.
        u.blas_build(1, 100, Some(0xaa), 64);
        u.blas_build(2, 300, Some(0xbb), 64);
        u.phase = Phase::Profile;
        u.blas_build(1, 100, Some(0xaa), 64); // same input
        u.blas_build(2, 300, Some(0xcc), 64); // changed
        u.blas_build(3, 700, None, 0); // unhashed: never same
        u.blas_build(3, 700, None, 0);
        u.set_timing(vec![], |c| if c == super::super::SETUP_BLAS { 10.0 } else { 0.0 });
        let out = u.report(&Fake::default());
        let b = line(&out, "rtas_redundant BLAS");
        assert!(b.contains("4 builds/refits 1800 tris, 10.00 ms (span)"), "{b}");
        assert!(b.contains("equal to the previous build of the same BLAS 1 (100 tris) est 0.56 ms | unhashed 2"), "{b}");
    }

    #[test]
    fn a_tlas_no_structure_view_names_is_untraceable() {
        let mut u = Unread::default();
        u.begin();
        u.tlas_build(7); // lead: not counted
        u.phase = Phase::Profile;
        u.tlas_build(7);
        u.tlas_build(8);
        u.set_timing(vec![], |c| if c == super::super::SETUP_TLAS { 2.0 } else { 0.0 });
        let w = Fake { tlas: [7].into_iter().collect(), ..Default::default() };
        let out = u.report(&w);
        assert!(line(&out, "rtas_redundant TLAS").contains("2 builds, 2.00 ms (span) | no structure-view slot names it at the end (no ray query can trace it) 1 est 1.00 ms"));
    }

    #[test]
    fn mix_tells_different_bytes_apart_and_is_stable() {
        let a = mix(1, b"vertex data 0123");
        assert_eq!(a, mix(1, b"vertex data 0123"));
        assert_ne!(a, mix(1, b"vertex data 0124"));
        assert_ne!(mix(1, b"abc"), mix(1, b"abd"));
    }

    #[test]
    fn the_hash_budget_runs_out() {
        let mut u = Unread::default();
        u.begin();
        assert_eq!(u.hash_budget(), HASH_CAP);
        u.blas_build(1, 1, Some(1), HASH_CAP);
        assert_eq!(u.hash_budget(), 0);
    }

    #[test]
    fn pre_op_reads_the_clear_target_before_the_precise_sync_takes_it() {
        // INVARIANT (#276): `pre_op_precise` does `sync.clear_att.take()`; the census read comes first.
        let src = include_str!("../backend_init.rs");
        let read = src.find("let clear_att = if self.prof_tags.unread.armed()").expect("clear_att read");
        let take = src.find("self.pre_op_precise(cb, class)").expect("precise sync call");
        assert!(read < take, "backend_init.rs `pre_op` must read the clear target before pre_op_precise");
    }

    #[test]
    fn the_window_forces_serial_recording_and_the_report_closes_it() {
        // INVARIANT (#276): `live/execpar.rs` must keep recording serially while the window is open.
        let src = include_str!("../live/execpar.rs");
        assert!(src.contains("prof_tags.unread.serial()"), "execpar.rs lost the #276 serial guard");
        let mut u = Unread::default();
        assert!(!u.serial());
        u.begin();
        assert!(u.serial());
        u.report(&Fake::default());
        assert!(!u.serial());
    }
}
