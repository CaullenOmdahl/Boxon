//! Live texture residency, the D3D12 path's budget (resource.rs `room`, `let_go_idle`): when
//! textures filled from title memory may be made, which idle ones are let go, and making them
//! again when a slot or a copy names them; and what holds the card's memory (`mem_report`).

use crate::{img_bytes, residency, VulkanBackend};
use ash::vk;
use umem::switches::{Kind, Switch};

/// `VKB_POOL_TRIM_MS` (debug, cmdpool-fault 2026-11-29): how often `trim_pool` gives the command pool's
/// free list back; 0 = at every `retire`, the stress mode for the device loss of dstor/runs/m2 (a GPU
/// read of command-buffer memory the trim had destroyed). Safe to change mid-run: the trim only drops
/// buffers already freed. Removal: once that loss is explained and fixed, back to the plain 1 s.
pub static TRIM_MS: Switch = Switch::new("VKB_POOL_TRIM_MS", Kind::Num, 1000);

/// How `ensure_image_or` ended: a slot refused for want of room waits for room
/// (`refused_slots`), one whose image could not be made is tried again (`slotwrite::Exit::Retry`).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Ensured {
    Made,
    /// The card or the PC is over its line (or the texture is not one let go or refused).
    NoRoom,
    /// The image could not be made (noted).
    Failed,
}

/// Hysteresis gap (bytes) between tripping the residency spill/refuse line (`ov >= 0` or `og >= 0`)
/// and draining `refused_slots` once memory drops back under the line.
const ROOM_HYSTERESIS: i64 = 384 << 20;

/// Computes `(over_vram, over_gtt)` in bytes (negative means under the line / headroom remains).
///
/// Uses a single budget-relative VRAM headroom (`max(budget / 8, 1.5 GiB)`) and a scaled
/// render-target reserve (`min(budget / 10, 1.5 GiB)` minus existing render-target bytes), crediting
/// all usable free device-local arena bytes across allocated blocks.
pub(crate) fn compute_over_line(
    vram_usage: u64,
    vram_budget: u64,
    gtt_usage: u64,
    gtt_budget: u64,
    targets: u64,
    arena_free: u64,
) -> (i64, i64) {
    let vram_headroom = (vram_budget / 8).max(1536 << 20);
    let vram_line = vram_budget.saturating_sub(vram_headroom);
    let rt_reserve = (vram_budget / 10).min(1536 << 20);
    let kept = rt_reserve.saturating_sub(targets);
    let ov = (vram_usage + kept).saturating_sub(arena_free) as i64 - vram_line as i64;
    let gtt_headroom = (gtt_budget / 10).max(2 << 30);
    let gtt_line = gtt_budget.saturating_sub(gtt_headroom);
    let og = if gtt_budget == 0 {
        i64::MIN / 2
    } else {
        gtt_usage as i64 - gtt_line as i64
    };
    (ov, og)
}

/// Evaluates whether there is room for new VRAM textures, requiring `hysteresis` extra headroom to
/// re-enable VRAM placement after having tripped the line.
#[inline]
pub(crate) fn room_with_hysteresis(was_room: bool, ov: i64, og: i64, hysteresis: i64) -> bool {
    if was_room {
        ov < 0 && og < 0
    } else {
        ov < -hysteresis && og < -hysteresis
    }
}

/// Computes `(idle_ms, to_free_bytes, max_evict)` for [`VulkanBackend::let_go_idle`], returning
/// `None` when memory pressure is safely below both the buffered line and the 88% raw-VRAM
/// threshold for gentle reclamation of long-idle unnamed textures.
pub(crate) fn idle_evict_plan(
    ov: i64,
    og: i64,
    raw_vram_usage: u64,
    eff_vram_budget: u64,
) -> Option<(u128, i64, usize)> {
    let pct = (eff_vram_budget / 100) as i64;
    let over = ov.max(og);
    if over > 5 * pct {
        return Some((1500, over + 5 * pct, 256));
    }
    if over >= -2 * pct && !(eff_vram_budget >= (20 << 30) && over < 0) {
        return Some((5000, over + 5 * pct, if over > 0 { 256 } else { 64 }));
    }
    let high_water = eff_vram_budget.saturating_mul(88) / 100;
    if eff_vram_budget > 0 && raw_vram_usage >= high_water {
        let target = eff_vram_budget.saturating_mul(85) / 100;
        let to_free = raw_vram_usage.saturating_sub(target).max(1) as i64;
        return Some((5000, to_free, 128));
    }
    None
}

impl VulkanBackend {
    /// Makes the image of a texture let go or refused, if there is room (or `force`: a copy needs
    /// it). False if it has none.
    pub(crate) fn ensure_image(&mut self, id: u64, force: bool) -> bool {
        self.ensure_image_or(id, force) == Ensured::Made
    }

    /// `ensure_image`, telling a refusal for want of room from a creation that failed.
    pub(crate) fn ensure_image_or(&mut self, id: u64, force: bool) -> Ensured {
        if self.images.contains_key(&id) {
            return Ensured::Made;
        }
        let Some(&(d, k)) = self.lazy.get(&id) else { return Ensured::NoRoom };
        if !force && self.texture_place() == crate::srclife::Place::None {
            return Ensured::NoRoom;
        }
        match self.make_image(&d, id, Some(k)) {
            Ok(i) => {
                self.images.insert(id, i);
                self.lazy.remove(&id);
                self.unnamed.insert(id, (std::time::Instant::now(), self.frame_no));
                Ensured::Made
            }
            Err(e) => {
                self.note("image creation failed", || format!("{id:#x}: {e}"));
                Ensured::Failed
            }
        }
    }

    /// How far the card's memory and the PC's (GTT) stand from their lines, in bytes (negative:
    /// under), and the VRAM budget: the D3D12 path's `room`.
    pub(crate) fn over_line(&self) -> Option<(i64, i64, u64)> {
        let tm = self.tm.as_ref()?;
        let v = tm.m.budget(umem::Kind::Vram);
        let g = gtt_budget(tm);
        if v.heap_budget == 0 {
            return None;
        }
        // The bytes of render targets, depth and UAV textures, summed over every image at most once
        // a second (the sum per call was 1.4 % of the renderer in the world, p28).
        let targets = match self.target_bytes.get() {
            (Some(at), b) if at.elapsed() < std::time::Duration::from_secs(1) => b,
            _ => {
                let b: u64 = self.images.iter().filter(|(_, i)| i.desc.flags & 7 != 0).map(|(_, i)| img_bytes(i)).sum();
                self.target_bytes.set((Some(std::time::Instant::now()), b));
                b
            }
        };
        // Credit all usable free bytes in device-local arena blocks (GTT blocks hold spilled textures).
        let arena_free = self.arena.free_where(|ty| self.device_local(ty));
        let eff_vram_budget = match crate::config_overlay::streaming_budget_mb() {
            0 => v.heap_budget,
            mb => v.heap_budget.min(u64::from(mb) << 20),
        };
        let (ov, og) = compute_over_line(v.heap_usage, eff_vram_budget, g.heap_usage, g.heap_budget, targets, arena_free);
        Some((ov, og, eff_vram_budget))
    }

    /// Whether textures filled from title memory may be made now (under both lines). Asked at most
    /// every 100 ms. `VKB_TEXTURE_ROOM=0`: always.
    pub(crate) fn room_for_textures(&mut self) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| crate::envc!("VKB_TEXTURE_ROOM").is_ok_and(|v| v == "0")) {
            return true;
        }
        if self.room_at.0.elapsed().as_millis() < 100 {
            return self.room_at.1;
        }
        self.arena.reclaim_empty(&self.d.dev, self.completed_serial());
        self.life.gtt_room_at = None;
        let was_room = self.room_at.1;
        let room = self.over_line().is_none_or(|(v, g, _)| room_with_hysteresis(was_room, v, g, ROOM_HYSTERESIS));
        // Room again: the refused slots are forgotten in Live's slot cache and written again from
        // title memory at the next Execute (`retry_slots`; not before: each refusal is a write,
        // tex-r25 refused 3 million).
        if room && !was_room {
            let refused: Vec<u64> = self.refused_slots.drain().collect();
            self.uncache.extend_from_slice(&refused);
            self.retry_slots.extend(refused);
        }
        self.room_at = (std::time::Instant::now(), room);
        room
    }

    /// The D3D12 path's `let_go_idle` with its keep rule (`vram_keep`), at each present. Only
    /// images of textures filled from title memory that no slot names, idle 4 frames and:
    /// - under the line less 2 % of the budget: none go;
    /// - up to the line plus 5 %: those idle 5 s, oldest first, until 5 % under the line;
    /// - beyond: those idle 1.5 s, the same way.
    /// They are retired once the GPU is past them and made again from title memory when a slot or
    /// a copy names them (`ensure_image`). `VKB_TEXTURE_SWEEP=0`: none go.
    pub(crate) fn let_go_idle(&mut self) {
        if self.arena.reclaim_empty(&self.d.dev, self.completed_serial()) > 0 {
            self.room_at.0 = std::time::Instant::now() - std::time::Duration::from_secs(1);
            self.life.gtt_room_at = None;
        }
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| crate::envc!("VKB_TEXTURE_SWEEP").is_ok_and(|v| v == "0")) || self.unnamed.is_empty() {
            return;
        }
        let sweep_ms = if self.room_at.1 { 250u128 } else { 100u128 };
        if self.life.sweep_at.is_some_and(|t| t.elapsed().as_millis() < sweep_ms) {
            return;
        }
        self.life.sweep_at = Some(std::time::Instant::now());
        let Some((ov, og, budget)) = self.over_line() else { return };
        let raw_vram_usage = self.tm.as_ref().map_or(0, |t| t.m.budget(umem::Kind::Vram).heap_usage);
        let Some((ms, mut to_free, max_evict)) = idle_evict_plan(ov, og, raw_vram_usage, budget) else { return };
        let t0 = crate::tick::Tick::now();
        let frame = self.frame_no;
        let mut idle: Vec<(std::time::Instant, u64)> = self
            .unnamed
            .iter()
            .filter(|&(_, &(at, f))| frame.saturating_sub(f) >= 4 && at.elapsed().as_millis() >= ms)
            .map(|(&id, &(at, _))| (at, id))
            .collect();
        if idle.len() > max_evict {
            idle.select_nth_unstable(max_evict);
            idle.truncate(max_evict);
        }
        idle.sort_unstable();
        let mut evicted = false;
        for (_, id) in idle {
            if to_free <= 0 {
                break;
            }
            self.unnamed.remove(&id);
            if !self.evictable(id) || self.naming.contains_key(&id) {
                continue;
            }
            let Some(img) = self.images.remove(&id) else { continue };
            to_free -= img_bytes(&img) as i64;
            let key = self.tex_key_of(id);
            self.lazy.insert(id, (img.desc, key));
            let views = self.take_views(img.image);
            self.retire_image(img, views, "image let go idle while descriptors show it");
            if self.texw.watched(id) {
                self.texw.remove(id);
            }
            self.tex_keys.remove(&id);
            self.fill_info.remove(&id);
            self.img_slots.remove(&id);
            self.let_go.0 += 1;
            evicted = true;
        }
        if evicted {
            self.texw.publish();
            self.room_at.0 = std::time::Instant::now() - std::time::Duration::from_secs(1);
            self.life.gtt_room_at = None;
        }
        self.pf("tex: let go idle (sweep)", t0);
    }
}

impl VulkanBackend {
    /// Live: what holds GPU memory (diagnostics): images by their own or arena memory, their
    /// approximate bytes (top mip, all layers, x4/3 with mips), images retired and not yet freed,
    /// arena blocks and their free bytes.
    pub fn mem_report(&self) -> String {
        let approx = img_bytes;
        let (mut own, mut own_b, mut ar, mut ar_b) = (0u64, 0u64, 0u64, 0u64);
        // Of the arena's images: GPU-written ones (render target, depth, UAV: desc flags & 7), count and bytes; the
        // rest are copies of title textures (VRAM breakdown, 2026-11-29).
        let (mut ar_t, mut ar_t_b) = (0u64, 0u64);
        for i in self.images.values() {
            if self.arena_of.contains_key(&i.image) {
                ar += 1;
                ar_b += approx(i);
                if i.desc.flags & 7 != 0 {
                    ar_t += 1;
                    ar_t_b += approx(i);
                }
            } else { own += 1; own_b += approx(i); }
        }
        let retired = self.retired.iter().filter(|r| r.2.is_some()).count();
        let retired_b: u64 = self.retired.iter().filter_map(|r| r.2.as_ref()).map(approx).sum();
        let (blocks, free) = self.arena.usage();
        let (empty, largest) = self.arena.empty_and_largest();
        let heaps = self.tm.as_ref().map(|t| {
            let (v, g) = (t.m.budget(umem::Kind::Vram), residency::gtt_budget(t));
            format!("; VRAM {}/{} MB, GTT {}/{} MB (use/budget)", v.heap_usage >> 20, v.heap_budget >> 20, g.heap_usage >> 20, g.heap_budget >> 20)
        }).unwrap_or_default();
        let kept_b: u64 = self.kept_shown.values().map(|(_, i)| approx(i)).sum();
        let temps: u64 = self.inflight_temps.iter().flat_map(|(_, b)| b.iter()).map(|b| b.size).sum();
        let report = umem::memreport::summary();
        let report = if report.is_empty() { report } else { format!("; device memory by owner: {report}") };
        // Placement census (row 5a, with UMEM_MEMREPORT): placed textures live now by 256 MiB of title address,
        // GPU-written (render target, depth, UAV: desc flags & 7) and sampled, in MB. Says which objects sit in which
        // of the title's view spaces (boxon-hle viewspace.rs).
        let report = if report.is_empty() { report } else {
            let mut by: std::collections::BTreeMap<u64, [u64; 2]> = Default::default();
            for (&(at, id), &end) in &self.placed_at {
                let written = self.placed_keys.get(&id).and_then(|(_, w)| {
                    let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                    frame::d3d::ResourceDesc::parse(&b)
                }).is_some_and(|d| d.flags & 7 != 0);
                by.entry(at >> 28).or_default()[usize::from(!written)] += end.saturating_sub(at);
            }
            let parts: Vec<String> = by.iter().map(|(b, [w, r])| format!("{:#x}: written {} sampled {}", b << 28, w >> 20, r >> 20)).collect();
            format!("{report}; placed textures by address (MB): {}", parts.join(", "))
        };
        format!("images own memory {own} (~{} MB), in the arena {ar} (~{} MB; GPU-written {ar_t} ~{} MB, texture copies {} ~{} MB); retired, not freed yet {retired} (~{} MB); kept for the slots showing them {} (~{} MB); depth twins {}; temporary buffers ~{} MB; arena blocks {blocks} ({} MB free, {empty} empty, largest free range {} MB){heaps}; CPU uploads {} ({} MB); copies of views not on 4 bytes: {} held ({} KB), {} made, {} written back{report}", own_b >> 20, ar_b >> 20, ar_t_b >> 20, ar - ar_t, (ar_b - ar_t_b) >> 20, retired_b >> 20, self.kept_shown.len(), kept_b >> 20, self.twins.len(), temps >> 20, free >> 20, largest >> 20, self.cpu_uploads.0, self.cpu_uploads.1 >> 20, self.exact.usage().0, self.exact.usage().1 >> 10, self.exact_copies, self.exact_backs)
    }

    /// Gives the command pool's free list back once a second (`retire`).
    pub(crate) fn trim_pool(&mut self) {
        // Freed command buffers go to the pool's free list with their command-stream memory, which
        // RADV places in VRAM here and keeps at the largest size each buffer reached (probe
        // <scratch>/vram/probe/cbmem.c: 128 buffers of 20k fills hold 171 MB after vkFreeCommandBuffers,
        // 11 MB after vkTrimCommandPool). Not proven yet: which share of the VRAM no allocation of ours
        // names (2.8 GB after 211 world s in vram/m1, growing with the streaming) this is; a run with and
        // without the trim proves it (vram.md). Once a second: a buffer made fresh costs ~30 us against
        // 0.4 us recycled (cbcost.c), so only the buffers of the next second are made fresh. Every pool
        // call is on the renderer thread (the submission thread only submits), as the trim needs.
        if self.pool_trimmed.elapsed() >= std::time::Duration::from_millis(TRIM_MS.get()) {
            self.pool_trimmed = std::time::Instant::now();
            self.sentinel_check();
            // Once a second in the latency trace: the pool's command buffers (made fresh, reused,
            // freed into the pool since the last line; recording, pending, kept, on the free list).
            let st = self.vk.ledger.take_stats();
            let (rec, pending) = self.vk.ledger.counts();
            let (spare, free) = self.vk.ledger.kept();
            crate::lat::ev_text("cbpool", &format!("fresh={} reused={} pooled={} rec={rec} pending={pending} spare={spare} poolfree={free}", st[0], st[1], st[2]));
            // With every buffer recycled (cbpool.rs) the free list holds only the overflow past
            // `cbpool::SPARE_ALL`; nothing there, nothing to trim.
            if free == 0 {
                return;
            }
            let t0 = crate::tick::Tick::now();
            umem::bindlog_line(format_args!("pool trim free={free}"));
            unsafe { self.d.dev.trim_command_pool(self.d.pool, vk::CommandPoolTrimFlags::empty()) };
            self.vk.ledger.trimmed();
            self.pf("retire: command pool trimmed (free list memory)", t0);
        }
    }
}

/// umem's GTT budget, with `heap_budget` cut at `VKB_GTT_BUDGET_GB` when set. The driver's GTT budget follows the
/// PC's free memory: it moved from 14.6 to 15.9 GB between runs on 2026-11-27 (streaming.md), which moved the GTT
/// line and switched the let-go sweep off, so A/B arms measured different texture churn. Owner: the streaming
/// work. Reason: A/B runs at one line. Remove when the GTT line no longer follows the driver's moving budget (a line
/// of vkback's own) or no A/B needs it. A user-space cut only, never kernel tuning.
pub(crate) fn gtt_budget(tm: &crate::tmem::TitleMemory) -> umem::Budget {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| crate::envc!("VKB_GTT_BUDGET_GB").ok().and_then(|v| v.parse::<f64>().ok()).map(|gb| (gb * (1u64 << 30) as f64) as u64));
    let mut g = tm.m.budget(umem::Kind::GttCached);
    if let Some(c) = cap {
        g.heap_budget = g.heap_budget.min(c);
    }
    g
}

#[cfg(test)]
mod tests {
    use super::{compute_over_line, idle_evict_plan, room_with_hysteresis, ROOM_HYSTERESIS};

    const MIB: u64 = 1 << 20;

    #[test]
    fn budget_16gb_credits_arena_free_without_premature_spill() {
        let (ov, og) = compute_over_line(
            11_232 * MIB,
            14_256 * MIB,
            12_287 * MIB,
            31_980 * MIB,
            500 * MIB,
            2_405 * MIB,
        );
        assert!(ov < 0, "16 GB GPU with 2.4 GB arena free must remain under VRAM line (ov={ov})");
        assert!(og < 0, "GTT with ~20 GB headroom must remain under GTT line (og={og})");
    }

    #[test]
    fn multi_block_arena_free_is_not_clamped_to_single_block() {
        let single_block = compute_over_line(12_000 * MIB, 14_256 * MIB, 0, 31_980 * MIB, 1_536 * MIB, 256 * MIB).0;
        let multi_block = compute_over_line(12_000 * MIB, 14_256 * MIB, 0, 31_980 * MIB, 1_536 * MIB, 2_048 * MIB).0;
        assert_eq!(single_block - multi_block, ((2_048 - 256) * MIB) as i64);
        assert!(multi_block < 0);
    }

    #[test]
    fn hysteresis_prevents_retry_oscillation() {
        assert!(room_with_hysteresis(true, -1, -1, ROOM_HYSTERESIS));
        assert!(!room_with_hysteresis(true, 0, -1_000_000, ROOM_HYSTERESIS));
        assert!(!room_with_hysteresis(false, -(100 * MIB as i64), -1_000_000_000, ROOM_HYSTERESIS));
        assert!(!room_with_hysteresis(false, -ROOM_HYSTERESIS, -1_000_000_000, ROOM_HYSTERESIS));
        assert!(room_with_hysteresis(false, -ROOM_HYSTERESIS - 1, -ROOM_HYSTERESIS - 1, ROOM_HYSTERESIS));
    }

    #[test]
    fn idle_evict_plan_reclaims_smoothly_above_88pct_and_scales_above_line() {
        let budget = 14_000 * MIB;
        let pct = (budget / 100) as i64;
        // Under line and under 88% raw VRAM -> no eviction.
        assert_eq!(idle_evict_plan(-5 * pct, -5 * pct, 11_000 * MIB, budget), None);
        // Under buffered line due to arena_free, but raw VRAM >= 88% -> gentle 5s / 128-cap sweep.
        assert_eq!(
            idle_evict_plan(-5 * pct, -5 * pct, 13_000 * MIB, budget),
            Some((5000, (13_000 * MIB - budget * 85 / 100) as i64, 128))
        );
        // Slightly over line -> 256 cap.
        assert_eq!(idle_evict_plan(2 * pct, -pct, 13_500 * MIB, budget), Some((5000, 7 * pct, 256)));
        // Well over line (> 5%) -> aggressive 1.5s / 256 cap.
        assert_eq!(idle_evict_plan(6 * pct, -pct, 14_000 * MIB, budget), Some((1500, 11 * pct, 256)));
    }
}
