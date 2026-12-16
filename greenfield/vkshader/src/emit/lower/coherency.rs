//! Coherent UAV detection (`find_coherent`, `barrier_raw_sites`, `entry`, `is_counter`, and
//! `image_load_is_integer`).
//!
//! # Ownership & Dataflow
//! Stateless per-shader analysis executed once per lowered program inside [`Lower::find_coherent`]
//! before instruction lowering emits resource handles. Populates [`Lower::coherent`] (static
//! root-table `(param, byte_offset)` slots) and [`Lower::coherent_loads`] (dynamic/`ResourceHeap`
//! descriptor loads `(site, first_dword)`):
//! - Explicit console `glc` `buffer_load_dword` UAVs are always marked coherent.
//! - Intra-workgroup cross-barrier UAV read-after-write hazards (`#154`, `#166`, `#207`, `#228`)
//!   are identified via two-pass CFG reachability ([`barrier_raw_sites`]: `write -> s_barrier ->
//!   read`, handling same-block ordering and loop back-edges) so genuine cross-barrier UAVs stay
//!   globally coherent while epilogue-only stores keep read-only loop loads on L0/L1 caches.

use super::*;

/// Computes exact CFG instruction sites participating in an intra-workgroup
/// `write -> ... -> s_barrier -> ... -> read` chain across `blocks` (including same-block
/// ordering and loop back-edges).
///
/// Returns `(pre_barrier_writes, post_barrier_reads)`:
/// - `post_barrier_reads`: every `Site` matching `is_read` reachable from some `is_write` site
///   along a CFG path passing through at least one `s_barrier`.
/// - `pre_barrier_writes`: every `Site` matching `is_write` that can reach an `s_barrier`
///   followed by a site in `post_barrier_reads`.
///
/// INVARIANT (#207, #228): Genuine cross-barrier RAW paths (including aliased table UAVs and
/// loop-carried `store -> back-edge -> s_barrier -> load`) retain both write and read sites;
/// epilogue-only stores (`load -> s_barrier -> store`) return empty sets so read-only loop
/// inputs avoid false-positive `glc`/`dlc` L0+L1 cache bypasses.
fn barrier_raw_sites(
    blocks: &[crate::ir::Block],
    is_write: impl Fn(&str) -> bool,
    is_read: impl Fn(&str) -> bool,
) -> (HashSet<Site>, HashSet<Site>) {
    let n = blocks.len();
    if n == 0 {
        return (HashSet::new(), HashSet::new());
    }

    // Forward fixpoint: track whether a write (w) or write-then-s_barrier (ab) reaches block entry.
    let mut has_write_in = vec![false; n];
    let mut after_bar_in = vec![false; n];
    loop {
        let mut changed = false;
        for (b, blk) in blocks.iter().enumerate() {
            let mut w = has_write_in[b];
            let mut ab = after_bar_in[b];
            for inst in &blk.insts {
                let name = inst.name();
                if is_write(name) {
                    w = true;
                }
                if name == "s_barrier" && w {
                    ab = true;
                }
            }
            if w || ab {
                for succ in blk.exit.successors() {
                    if succ < n {
                        if w && !has_write_in[succ] {
                            has_write_in[succ] = true;
                            changed = true;
                        }
                        if ab && !after_bar_in[succ] {
                            after_bar_in[succ] = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut post_barrier_reads = HashSet::new();
    for (b, blk) in blocks.iter().enumerate() {
        let mut w = has_write_in[b];
        let mut ab = after_bar_in[b];
        for (i, inst) in blk.insts.iter().enumerate() {
            let name = inst.name();
            if ab && is_read(name) {
                post_barrier_reads.insert((b, i));
            }
            if is_write(name) {
                w = true;
            }
            if name == "s_barrier" && w {
                ab = true;
            }
        }
    }
    if post_barrier_reads.is_empty() {
        return (HashSet::new(), HashSet::new());
    }

    // Build reverse CFG adjacency directly from `exit.successors()`.
    let mut preds = vec![Vec::new(); n];
    for (b, blk) in blocks.iter().enumerate() {
        for succ in blk.exit.successors() {
            if succ < n {
                preds[succ].push(b);
            }
        }
    }

    // Backward fixpoint: track whether a post-barrier read (r) or s_barrier-before-read (bb)
    // is reachable from block exit.
    let mut has_read_out = vec![false; n];
    let mut before_bar_out = vec![false; n];
    loop {
        let mut changed = false;
        for (b, blk) in blocks.iter().enumerate() {
            let mut r = has_read_out[b];
            let mut bb = before_bar_out[b];
            for (i, inst) in blk.insts.iter().enumerate().rev() {
                let name = inst.name();
                if post_barrier_reads.contains(&(b, i)) {
                    r = true;
                }
                if name == "s_barrier" && r {
                    bb = true;
                }
            }
            if r || bb {
                for &p in &preds[b] {
                    if r && !has_read_out[p] {
                        has_read_out[p] = true;
                        changed = true;
                    }
                    if bb && !before_bar_out[p] {
                        before_bar_out[p] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut pre_barrier_writes = HashSet::new();
    for (b, blk) in blocks.iter().enumerate() {
        let mut r = has_read_out[b];
        let mut bb = before_bar_out[b];
        for (i, inst) in blk.insts.iter().enumerate().rev() {
            let name = inst.name();
            if bb && is_write(name) {
                pre_barrier_writes.insert((b, i));
            }
            if post_barrier_reads.contains(&(b, i)) {
                r = true;
            }
            if name == "s_barrier" && r {
                bb = true;
            }
        }
    }
    (pre_barrier_writes, post_barrier_reads)
}

impl<'a> Lower<'a> {
    /// Whether some instruction reads `v` as a number (or may, through a
    /// join), rather than in a descriptor operand.
    pub(super) fn read_as_number(&self, v: Value) -> bool {
        self.x.p.blocks.iter().any(|b| {
            b.phis.iter().any(|p| p.args.contains(&v))
                || b.insts.iter().any(|i| {
                    matches!(i.fields, Fields::Sop { .. } | Fields::Valu(_))
                        && i.reads.iter().any(|r| r.1 == v)
                })
        })
    }

    /// Whether some instruction computes with `v` (scalar or vector
    /// arithmetic), rather than only naming it in a descriptor operand,
    /// moving it (at most `depth` moves are followed) or comparing it: a
    /// waterfall loop keeps a descriptor's dwords per lane, reads the first
    /// lane's back and compares the lanes' with them.
    pub(super) fn computed_with(&self, v: Value, depth: u32) -> bool {
        self.x.p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            if !i.reads.iter().any(|r| r.1 == v) {
                return false;
            }
            let name = i.name();
            let moves = matches!(
                name,
                "s_mov_b32"
                    | "s_mov_b64"
                    | "v_mov_b32"
                    | "v_readfirstlane_b32"
                    | "v_readlane_b32"
                    | "v_writelane_b32"
                    | "v_cndmask_b32"
            );
            match &i.fields {
                Fields::Sop { .. } | Fields::Valu(_) if moves => {
                    depth > 0 && i.writes.iter().any(|w| self.computed_with(w.1, depth - 1))
                }
                Fields::Sop { .. } | Fields::Valu(_) => {
                    !(name.starts_with("v_cmp") || name.starts_with("s_cmp"))
                }
                _ => false,
            }
        })
    }

    /// Whether the image `src` names is one of 32-bit integers (one channel):
    /// the program has an integer atomic on the same table entry, which
    /// takes no other view.
    pub(super) fn is_counter(&self, src: &Source) -> bool {
        let Some(this) = self.entry(src) else {
            return false;
        };
        self.x.res.descriptors.iter().any(|d| {
            let i = &self.x.p.blocks[d.site.0].insts[d.site.1];
            d.role == Role::Resource
                && matches!(i.fields, Fields::Image { dmask: 1, .. })
                && matches!(
                    i.name(),
                    "image_atomic_add"
                        | "image_atomic_sub"
                        | "image_atomic_and"
                        | "image_atomic_or"
                        | "image_atomic_xor"
                        | "image_atomic_smin"
                        | "image_atomic_smax"
                        | "image_atomic_umin"
                        | "image_atomic_umax"
                )
                && self.entry(&d.source) == Some(this)
        })
    }

    /// Which table entry `src` is loaded from: its root parameter and byte.
    pub(super) fn entry(&self, src: &Source) -> Option<(usize, u32)> {
        let Source::Loaded { load, first } = src else {
            return None;
        };
        let a = self.scalar.get(load).filter(|a| a.dynamic.is_none())?;
        Some((a.param, a.offset + 4 * u32::from(*first)))
    }

    /// #146: Returns true when every consumer of `inst`'s loaded VGPR channels
    /// treats them strictly as integer/bitwise values (never float ops/exports/samples),
    /// allowing `image_load`/`image_load_mip` to emit `textureLoad.i32` + `ElementType::U32`.
    pub(super) fn image_load_is_integer(&self, inst: &Inst) -> bool {
        let mut queue: Vec<Value> = inst
            .writes
            .iter()
            .filter_map(|&(r, v)| matches!(r, Reg::V(_)).then_some(v))
            .collect();
        if queue.is_empty() {
            return false;
        }
        let mut seen = HashSet::new();
        let mut saw_int_consumer = false;
        while let Some(v) = queue.pop() {
            if !seen.insert(v) || seen.len() > 64 {
                continue;
            }
            for blk in &self.x.p.blocks {
                for phi in &blk.phis {
                    if phi.args.contains(&v) {
                        queue.push(phi.value);
                    }
                }
                for consumer in &blk.insts {
                    if !consumer.reads.iter().any(|&(_, rv)| rv == v) {
                        continue;
                    }
                    let n = consumer.name();
                    if matches!(n, "v_mov_b32" | "v_cndmask_b32") {
                        for &(wr, wv) in &consumer.writes {
                            if matches!(wr, Reg::V(_)) {
                                queue.push(wv);
                            }
                        }
                        continue;
                    }
                    // #165: Strictly unambiguous integer arithmetic/compare/shift ops only
                    // (exclude `_b32`/`_b16`/`v_and`/`v_or`/`v_xor`/`v_bfi` since GCN/RDNA
                    // lowers float `fabs`/`fneg`/`copysign` through bitwise ops).
                    let is_int_op = (n.contains("_u32")
                        || n.contains("_i32")
                        || n.contains("_u16")
                        || n.contains("_i16")
                        || n.starts_with("v_lsh")
                        || n.starts_with("v_ash")
                        || n.starts_with("v_bfe_"))
                        && !n.contains("_f32")
                        && !n.contains("_f16")
                        && !n.contains("_f64")
                        && !n.contains("_b32")
                        && !n.contains("_b16")
                        && !n.starts_with("exp")
                        && !n.starts_with("image_")
                        && !n.starts_with("buffer_store");
                    if !is_int_op {
                        return false;
                    }
                    saw_int_consumer = true;
                }
            }
        }
        saw_int_consumer
    }

    /// Returns whether `src` is a coherent UAV descriptor (either via a static root-table slot in
    /// [`Self::coherent`] or via a `ResourceHeap`/dynamic descriptor load in [`Self::coherent_loads`]).
    pub(super) fn is_coherent(&self, src: &Source) -> bool {
        self.entry(src).is_some_and(|e| self.coherent.contains(&e))
            || matches!(
                src,
                Source::Loaded { load, first } if self.coherent_loads.contains(&(*load, *first))
            )
    }

    pub(super) fn has_resource_heap_load(&self, src: &Source) -> bool {
        let Source::Loaded { load, .. } = src else {
            return false;
        };
        self.scalar
            .get(load)
            .and_then(|a| self.x.native.layout.get(a.param))
            .is_some_and(|p| p.root == RootType::ResourceHeap)
    }

    /// Marks static table UAVs and `ResourceHeap` / dynamic descriptor loads participating in
    /// CFG-reachable `write -> s_barrier -> read` instruction sites (`writes`, `reads`) as
    /// globally coherent (`0x4000`).
    ///
    /// INVARIANT (#207): Aliased table UAV slots (e.g. an `R16G16B16A16_UINT` store alias paired
    /// with an `R16_UINT` load alias over the same GPUVA) have distinct table entries, so
    /// intersection by entry alone misses cross-alias `s_barrier` hazards. Both `written` and
    /// `read` are filtered to `ResourceType::Uav` and restricted to CFG-reachable
    /// `write -> s_barrier -> read` sites, so marking `written ∪ read` preserves aliased UAV
    /// coherency while excluding epilogue-only stores and pre-barrier read-only inputs.
    fn mark_cross_barrier_uavs(&mut self, writes: &HashSet<Site>, reads: &HashSet<Site>) {
        if writes.is_empty() || reads.is_empty() {
            return;
        }
        let mut written = HashSet::new();
        let mut read = HashSet::new();
        let mut heap_written = HashSet::new();
        let mut heap_read = HashSet::new();
        for d in &self.x.res.descriptors {
            if d.role != Role::Resource {
                continue;
            }
            let is_write = writes.contains(&d.site);
            let is_read = reads.contains(&d.site);
            if !is_write && !is_read {
                continue;
            }
            if self.used_kind(&d.source).is_some_and(|u| u.kind == ResourceType::Uav) {
                if let Some(e) = self.entry(&d.source) {
                    if is_write {
                        written.insert(e);
                    } else {
                        read.insert(e);
                    }
                } else if let Source::Loaded { load, first } = d.source {
                    if is_write {
                        heap_written.insert((load, first));
                    } else {
                        heap_read.insert((load, first));
                    }
                }
            } else if self.has_resource_heap_load(&d.source)
                && let Source::Loaded { load, first } = d.source
            {
                if is_write {
                    heap_written.insert((load, first));
                } else {
                    heap_read.insert((load, first));
                }
            }
        }
        if (!written.is_empty() || !heap_written.is_empty())
            && (!read.is_empty() || !heap_read.is_empty())
        {
            for e in written.iter().chain(read.iter()) {
                self.coherent.insert(*e);
            }
            for key in heap_written.iter().chain(heap_written.intersection(&heap_read)) {
                self.coherent_loads.insert(*key);
            }
        }
    }

    /// See [`Lower::coherent`] and [`Lower::coherent_loads`].
    pub(super) fn find_coherent(&mut self) {
        let found: Vec<_> = self
            .x
            .res
            .descriptors
            .iter()
            .filter(|d| {
                let i = &self.x.p.blocks[d.site.0].insts[d.site.1];
                matches!(&i.fields, Fields::Buffer { cache, .. } if cache.glc)
                    && i.name().starts_with("buffer_load_dword")
                    && self.used_kind(&d.source).is_some_and(|u| u.kind == ResourceType::Uav)
            })
            .filter_map(|d| self.entry(&d.source))
            .collect();
        self.coherent.extend(found);

        // INVARIANT (#154, #166, #207, #228): On PC RDNA WGPs (2 CUs with separate L0 caches),
        // compute shaders that read-after-write a UAV across `s_barrier` omit console GLC/DLC
        // bits. Use exact CFG reachability (`write -> s_barrier -> read`, including loop
        // back-edges) so genuine cross-barrier RAW UAVs (including aliased table slots like #207)
        // stay globally coherent, while epilogue-only stores (`load -> s_barrier -> store`) avoid
        // false-positive `glc`/`dlc` L0+L1 cache bypasses on read-only loop inputs.
        let cv_mode = crate::env_var("BOXON_COHERENT_VIEWS").unwrap_or_default();
        let cv_off = cv_mode.trim() == "0";
        let cv_all = cv_mode.trim().eq_ignore_ascii_case("all");
        if !cv_off && self.s.threads.is_some() {
            if cv_all {
                let mut has_barrier = false;
                let mut has_uav_write = false;
                let mut has_uav_read = false;
                for blk in &self.x.p.blocks {
                    for inst in &blk.insts {
                        let n = inst.name();
                        if n == "s_barrier" {
                            has_barrier = true;
                        } else if n.starts_with("image_store")
                            || n.starts_with("image_atomic_")
                            || n.starts_with("buffer_store_")
                            || n.starts_with("buffer_atomic_")
                        {
                            has_uav_write = true;
                        } else if n.starts_with("image_load") || n.starts_with("buffer_load_") {
                            has_uav_read = true;
                        }
                    }
                }
                if has_barrier && has_uav_write && has_uav_read {
                    let mut img_heap_written = HashSet::new();
                    let mut img_heap_read = HashSet::new();
                    for d in &self.x.res.descriptors {
                        if d.role != Role::Resource {
                            continue;
                        }
                        let n = self.x.p.blocks[d.site.0].insts[d.site.1].name();
                        if self.used_kind(&d.source).is_some_and(|u| u.kind == ResourceType::Uav) {
                            if let Some(e) = self.entry(&d.source) {
                                self.coherent.insert(e);
                            } else if let Source::Loaded { load, first } = d.source {
                                self.coherent_loads.insert((load, first));
                            }
                        } else if self.has_resource_heap_load(&d.source)
                            && let Source::Loaded { load, first } = d.source
                        {
                            if n.starts_with("image_store") || n.starts_with("image_atomic_") {
                                self.coherent_loads.insert((load, first));
                                img_heap_written.insert((load, first));
                            } else if n.starts_with("image_load") {
                                img_heap_read.insert((load, first));
                            } else if n.starts_with("buffer_store_")
                                || n.starts_with("buffer_atomic_")
                                || n.starts_with("buffer_load_")
                            {
                                self.coherent_loads.insert((load, first));
                            }
                        }
                    }
                    for key in img_heap_written.intersection(&img_heap_read) {
                        self.coherent_loads.insert(*key);
                    }
                }
            } else {
                // 1. Image UAV cross-barrier RAW paths (`image_store/atomic -> s_barrier -> image_load`).
                let (img_writes, img_reads) = barrier_raw_sites(
                    &self.x.p.blocks,
                    |n| n.starts_with("image_store") || n.starts_with("image_atomic_"),
                    |n| n.starts_with("image_load"),
                );
                self.mark_cross_barrier_uavs(&img_writes, &img_reads);

                // 2. Buffer UAV cross-barrier RAW paths (`buffer_store/atomic -> s_barrier -> buffer_load`).
                let (buf_writes, buf_reads) = barrier_raw_sites(
                    &self.x.p.blocks,
                    |n| n.starts_with("buffer_store_") || n.starts_with("buffer_atomic_"),
                    |n| n.starts_with("buffer_load_"),
                );
                self.mark_cross_barrier_uavs(&buf_writes, &buf_reads);
            }
        }
    }
}
