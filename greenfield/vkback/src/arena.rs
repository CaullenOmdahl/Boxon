//! Image memory suballocated from large device-local blocks: one `vkAllocateMemory` per block,
//! not per image. The title places thousands of textures anew a second during the intro, and an
//! allocation each was most of an image's creation (tex-r10).
//!
//! Placement inside a block is the least padded of the first fitting free ranges by address (`take_fit`,
//! bounded window). Every take also reports the alignment padding (`gap`) in front of the piece;
//! `PadStats` / `Arena::pad_report` count it for `mem_report` (`#273`). Threading: `Arena` and its blocks
//! are the renderer's; thread `vkback-arena` only calls `vkAllocateMemory` for blocks made ahead.
use ash::vk;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

static AUTO_VRAM: AtomicU64 = AtomicU64::new(0);
static AUTO_BLOCK: AtomicU64 = AtomicU64::new(256 << 20);
static MAX_ALLOC_COUNT: AtomicU64 = AtomicU64::new(4096);

/// Computes the default target-pool arena block size in bytes from total device-local VRAM:
/// 32 MiB for <= 8 GiB, 64 MiB for < 12 GiB, 128 MiB for 12–18 GiB (#194), and 256 MiB for > 18 GiB (or unknown 0).
pub(crate) fn auto_block_bytes(vram_bytes: u64) -> u64 {
    if vram_bytes == 0 || vram_bytes > (18 << 30) {
        256 << 20
    } else if vram_bytes <= (8 << 30) {
        32 << 20
    } else if vram_bytes < (12 << 30) {
        64 << 20
    } else {
        128 << 20
    }
}

/// Computes the streamed-texture arena block size (`is_target == false`) so short-lived textures
/// drain cleanly to 0% for `reclaim_empty()`, while falling back to `auto_block_bytes` if active
/// block count reaches 25% of `maxMemoryAllocationCount`.
pub(crate) fn streamed_block_bytes(vram_bytes: u64, active_blocks: usize, max_alloc_count: u64) -> u64 {
    if max_alloc_count > 0 && (active_blocks as u64) >= (max_alloc_count / 4).max(1) {
        return auto_block_bytes(vram_bytes);
    }
    if vram_bytes > 0 && vram_bytes <= (6 << 30) {
        16 << 20
    } else if vram_bytes > 0 && vram_bytes < (12 << 30) {
        32 << 20
    } else {
        64 << 20
    }
}

/// Returns the detected device-local VRAM size in bytes (0 if uninitialized).
pub(crate) fn detected_vram_bytes() -> u64 {
    AUTO_VRAM.load(Ordering::Relaxed)
}

/// Configures the automatic arena block sizes from detected physical-device VRAM and
/// `VkPhysicalDeviceLimits::maxMemoryAllocationCount`.
pub fn init_device_limits(vram_bytes: u64, max_memory_allocation_count: u32) {
    AUTO_VRAM.store(vram_bytes, Ordering::Relaxed);
    AUTO_BLOCK.store(auto_block_bytes(vram_bytes), Ordering::Relaxed);
    MAX_ALLOC_COUNT.store(u64::from(max_memory_allocation_count.max(1)), Ordering::Relaxed);
}

/// Configures the automatic arena block size from detected physical-device VRAM.
#[allow(dead_code)]
pub fn init_block_for_vram(vram_bytes: u64) {
    init_device_limits(vram_bytes, 4096);
}

/// Size of one target-pool block; images larger than a quarter of it get memory of their own.
/// Defaults to 32 MiB on <= 8 GiB VRAM GPUs, 64 MiB on < 12 GiB, 128 MiB on 12-18 GiB, and 256 MiB on > 18 GiB.
pub fn block() -> u64 {
    AUTO_BLOCK.load(Ordering::Relaxed)
}

/// Size of one block for the streamed-texture pool (`16-64 MiB` unless active blocks reach 25% of
/// `maxMemoryAllocationCount`).
pub fn streamed_block(active_blocks: usize) -> u64 {
    streamed_block_bytes(
        AUTO_VRAM.load(Ordering::Relaxed),
        active_blocks,
        MAX_ALLOC_COUNT.load(Ordering::Relaxed),
    )
}

struct Block {
    memory: vk::DeviceMemory,
    ty: u32,
    is_target: bool,
    size: u64,
    /// Cached sum of `free.values()`, maintained in O(1) by `take_block` / `give_block` (#194).
    free_bytes: u64,
    /// The timeline serial the GPU must have passed before the block's memory is handed out: the
    /// first submission after its allocation (`Got::Wait`).
    ready: u64,
    /// Free ranges: offset -> length.
    free: BTreeMap<u64, u64>,
    /// The same ranges' lengths, counted: the largest free range without a scan.
    sizes: BTreeMap<u64, u32>,
    /// Alignment-padding telemetry of this block's takes (`#273`), folded into `Arena::pad_retired`
    /// when the block is tombstoned.
    pad: PadStats,
}

impl Block {
    fn largest(&self) -> u64 {
        self.sizes.last_key_value().map_or(0, |(&l, _)| l)
    }

    #[inline]
    fn take_piece(&mut self, size: u64, align: u64) -> Option<u64> {
        let (off, gap) = take_fit(&mut self.free, &mut Some(&mut self.sizes), size, align)?;
        self.free_bytes = self.free_bytes.saturating_sub(size);
        self.pad.record(size, align, gap);
        Some(off)
    }

    #[inline]
    fn give_piece(&mut self, off: u64, size: u64) {
        give_counted(&mut self.free, &mut Some(&mut self.sizes), off, size);
        self.free_bytes = (self.free_bytes + size).min(self.size);
    }
}

// Free range lengths counted per block (`Block::sizes`): every image's memory asked for the largest free
// range of every block (`Arena::alloc`'s "next block" check) by scanning all their free ranges, and the
// first fit scanned blocks that could not hold it: 13 us of an image's 44 us in stream-in runs,
// ~800 ms per 45 s on the renderer (image-create m1). Now each block counts its free ranges by
// length (largest in O(log n)) and the first fit skips blocks whose largest range is too short. The
// placement was the same first fit by address (boxon-gpu-vk pool.rs `Ranges::take`), now the least
// padded of a bounded window of fits (`take_fit`, `#273`). It was the A/B switch
// `VKB_ARENA_SIZES`, removed in the merge (rule 28; image-create ABBA: arena + bind 180-222 against
// 927-970 ms per 45 s of stream-in, learnings image-create.md).

/// Free ranges by offset and their lengths counted (`Block::sizes`), kept together.
fn size_add(sizes: &mut Option<&mut BTreeMap<u64, u32>>, len: u64) {
    if let Some(sizes) = sizes {
        *sizes.entry(len).or_insert(0) += 1;
    }
}

fn size_sub(sizes: &mut Option<&mut BTreeMap<u64, u32>>, len: u64) {
    let Some(sizes) = sizes else { return };
    if let Some(n) = sizes.get_mut(&len) {
        *n -= 1;
        if *n == 0 {
            sizes.remove(&len);
        }
    }
}

#[derive(Default)]
pub struct Arena {
    blocks: Vec<Block>,
    /// Images made while batches submitted before them may still run: image -> the renderer serial
    /// when made (`made`, `VulkanBackend::hold_new`).
    fresh: std::collections::HashMap<vk::Image, u64>,
    /// Subset of `fresh` images whose backing VkDeviceMemory block itself is still unready
    /// (`Got::FreshPiece` or `own_memory`): image -> block readiness serial (`#201`).
    fresh_mem: std::collections::HashMap<vk::Image, u64>,
    /// Title slot addresses held back by `hold_new`, with the serial the GPU must pass first.
    later: Vec<(u64, u64)>,
    /// Deduplication set for `later` so repeated uncached writes do not push duplicate retry entries (#203).
    later_set: crate::fx::HashSet<u64>,
    /// The thread that makes blocks ahead ([`Maker`]), started at the first block asked for ahead.
    maker: Option<Maker>,
    /// Memory pools `(ty, is_target)` asked of the maker and not taken yet.
    pending: Vec<(u32, bool)>,
    /// Last time a block of each `(ty, is_target)` pool was allocated or adopted (for burst 2-spare pre-warming).
    last_new_block: std::collections::HashMap<(u32, bool), std::time::Instant>,
    /// Latest submission serial known to the renderer, read by `vkback-arena` after `vkAllocateMemory`.
    serial: std::sync::Arc<AtomicU64>,
    /// Padding telemetry of blocks already freed (`#273`), so the totals outlive `reclaim_empty`.
    pad_retired: PadStats,
}

/// Blocks made ahead on thread `vkback-arena` (2026-11-29): a 256 MiB vkAllocateMemory took
/// the renderer ~57 ms in GTT (the kernel clears the pages on the CPU; b2-b1: 514 ms in 9 slow frames of
/// stream-in, "img:    of which a new arena block in GTT"), and the spare block was
/// made on the renderer inside the image creation that asked for it. Now the spare is asked of this
/// thread and taken (`adopt`) at a later `alloc`; the thread records `serial + 1` as soon as
/// `vkAllocateMemory` returns so blocks completed ahead are usable as soon as that submission retires.
struct Maker {
    ask: std::sync::mpsc::Sender<(u32, bool, u64)>,
    made: std::sync::mpsc::Receiver<(u32, bool, u64, Option<vk::DeviceMemory>, u64)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Maker {
    fn start(dev: &ash::Device, serial: std::sync::Arc<AtomicU64>) -> Option<Maker> {
        let (ask, asked) = std::sync::mpsc::channel::<(u32, bool, u64)>();
        let (done, made) = std::sync::mpsc::channel();
        let dev = dev.clone();
        let thread = std::thread::Builder::new()
            .name("vkback-arena".into())
            .spawn(move || {
                for (ty, is_target, size) in asked {
                    let _tag = umem::memreport::tag("vkback arena block");
                    let m = unsafe { dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty), None) }.ok();
                    let ready = serial.load(Ordering::Acquire) + 1;
                    if done.send((ty, is_target, size, m, ready)).is_err() {
                        if let Some(m) = m {
                            unsafe { dev.free_memory(m, None) };
                        }
                        return;
                    }
                }
            })
            .ok()?;
        Some(Maker { ask, made, thread: Some(thread) })
    }
}

fn spare_target(is_target: bool, burst: bool) -> usize {
    match (is_target, burst) {
        (true, _) => 1,
        (false, false) => 1,
        (false, true) => 2,
    }
}

fn spare_limit(
    last_new_block: &std::collections::HashMap<(u32, bool), std::time::Instant>,
    ty: u32,
    is_target: bool,
    high_pressure: bool,
    vram_blk: bool,
) -> usize {
    if vram_blk && high_pressure {
        0
    } else if !vram_blk && !is_target {
        1
    } else {
        let burst = last_new_block
            .get(&(ty, is_target))
            .is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(2));
        spare_target(is_target, burst)
    }
}

impl Arena {
    /// Updates the submission serial visible to `vkback-arena` for post-allocation readiness checks.
    pub fn set_serial(&self, s: u64) {
        self.serial.store(s, Ordering::Release);
    }

    /// Block size used for the target (`true`) or streamed-texture (`false`) pool.
    pub fn block_for(&self, is_target: bool) -> u64 {
        if is_target { block() } else { streamed_block(self.blocks()) }
    }

    /// Snapshot of currently used bytes per arena block so `let_go_idle` can empty sparse blocks
    /// to 0% for full BO reclamation back to RADV (#194).
    pub fn block_used_bytes_snapshot(&self) -> Vec<u64> {
        self.blocks
            .iter()
            .map(|b| {
                if b.memory == vk::DeviceMemory::null() {
                    u64::MAX
                } else {
                    b.size.saturating_sub(b.free_bytes)
                }
            })
            .collect()
    }

    /// Returns the GPU readiness serial of live block `blk`, or `None` if out of bounds or tombstoned.
    #[allow(dead_code)]
    pub(crate) fn block_ready(&self, blk: usize) -> Option<u64> {
        self.blocks.get(blk).filter(|b| b.memory != vk::DeviceMemory::null()).map(|b| b.ready)
    }

    /// Returns the Vulkan memory type index of live block `blk`, or `None` if out of bounds or tombstoned.
    #[allow(dead_code)]
    pub(crate) fn block_ty(&self, blk: usize) -> Option<u32> {
        self.blocks.get(blk).filter(|b| b.memory != vk::DeviceMemory::null()).map(|b| b.ty)
    }

    /// Returns whether live block `blk` belongs to the target-image pool, or `None` if out of bounds or tombstoned.
    #[allow(dead_code)]
    pub(crate) fn block_is_target(&self, blk: usize) -> Option<bool> {
        self.blocks.get(blk).filter(|b| b.memory != vk::DeviceMemory::null()).map(|b| b.is_target)
    }

    /// Image `image` was made with the renderer at `draw_serial`: batches up to it may still run.
    pub fn made(&mut self, image: vk::Image, draw_serial: u64) {
        // INVARIANT (#195): Reusing a pre-bound pooled VkImage clears any stale `fresh_mem`
        // entry from its previous backing block while gating descriptor publication behind
        // `draw_serial` (`O5`).
        self.fresh_mem.remove(&image);
        self.fresh.insert(image, draw_serial);
    }

    /// Records an image whose backing memory block itself requires `done >= mem_ready` before
    /// GPU access (`Got::FreshPiece` or `own_memory`), alongside draw-serial freshness (#201).
    pub fn made_unready(&mut self, image: vk::Image, draw_serial: u64, mem_ready: u64) {
        self.fresh.insert(image, draw_serial.max(mem_ready));
        if mem_ready > 0 {
            self.fresh_mem.insert(image, mem_ready);
        }
    }

    /// Image `image` was made while batches up to its serial may still run (`made`).
    pub fn is_fresh(&self, image: vk::Image) -> bool {
        self.fresh.contains_key(&image)
    }

    /// Read-only view of newly created images awaiting GPU batch completion.
    pub fn fresh_images(&self) -> &std::collections::HashMap<vk::Image, u64> {
        &self.fresh
    }

    /// Blocks held and bytes free in them (diagnostics).
    pub fn usage(&self) -> (usize, u64) {
        (self.blocks(), self.blocks.iter().filter(|b| b.memory != vk::DeviceMemory::null()).map(|b| b.free_bytes).sum())
    }

    /// Blocks held and bytes free split by predicate (VRAM vs GTT diagnostics, #194).
    pub fn usage_where(&self, keep: impl Fn(u32) -> bool) -> (usize, u64) {
        let mut count = 0usize;
        let mut free = 0u64;
        for b in &self.blocks {
            if b.memory != vk::DeviceMemory::null() && keep(b.ty) {
                count += 1;
                free += b.free_bytes;
            }
        }
        (count, free)
    }

    /// Maximum suballocation size allowed in `is_target` arena blocks (#194: streamed 64 MiB blocks allow up to 32 MiB so 4K BC7 mips stay suballocated).
    #[inline]
    pub fn max_piece_for(&self, is_target: bool) -> u64 {
        let blk = self.block_for(is_target);
        if is_target { blk / 4 } else { blk / 2 }
    }

    /// True when an existing ready block (`b.ready <= done`) of pool `(ty, is_target)` already has a
    /// fitting free hole for `req` without allocating a new block (0 new physical VRAM bytes, #194).
    pub fn has_ready_fit(&self, ty: u32, is_target: bool, req: vk::MemoryRequirements, done: u64) -> bool {
        if req.size > self.max_piece_for(is_target) {
            return false;
        }
        let align = req.alignment.max(1);
        self.blocks.iter().any(|b| {
            b.memory != vk::DeviceMemory::null()
                && b.ty == ty
                && b.is_target == is_target
                && b.ready <= done
                && b.largest() >= req.size
                && b.free.iter().any(|(&s, &l)| {
                    let at = s.next_multiple_of(align);
                    at + req.size <= s + l
                })
        })
    }

    /// Alignment-padding telemetry of every take (`#273`) and the dust in the free ranges now.
    pub fn pad_report(&self) -> PadReport {
        let mut r = PadReport {
            stats: self.pad_retired,
            ..PadReport::default()
        };
        for b in self
            .blocks
            .iter()
            .filter(|b| b.memory != vk::DeviceMemory::null())
        {
            r.stats.add(&b.pad);
            for &l in b.free.values().filter(|&&l| l < DUST_BELOW) {
                r.dust_ranges += 1;
                r.dust_bytes += l;
            }
        }
        r
    }

    /// The free bytes of the blocks whose memory type `keep` takes.
    pub fn free_where(&self, keep: impl Fn(u32) -> bool) -> u64 {
        self.blocks.iter().filter(|b| b.memory != vk::DeviceMemory::null() && keep(b.ty)).map(|b| b.free_bytes).sum()
    }

    /// Blocks with nothing in them, and the largest free range of any block (diagnostics: what
    /// freeing empty blocks would give back, and how fragmented the free bytes are).
    pub fn empty_and_largest(&self) -> (usize, u64) {
        let empty = self.blocks.iter().filter(|b| b.memory != vk::DeviceMemory::null() && b.free.get(&0) == Some(&b.size)).count();
        let largest = self.blocks.iter().filter(|b| b.memory != vk::DeviceMemory::null()).flat_map(|b| b.free.values().copied()).max().unwrap_or(0);
        (empty, largest)
    }
}

/// Where an image's memory came from: (block, offset, length).
pub type Piece = (usize, u64, u64);

/// What `Arena::alloc` found.
pub enum Got {
    /// (memory, offset, piece) from a block whose readiness serial already passed (`b.ready <= done`).
    Piece(vk::DeviceMemory, u64, Piece),
    /// (memory, offset, piece, block_ready_serial) from a freshly allocated block (`b.ready > done`);
    /// caller must gate descriptor publication on `block_ready_serial` via `arena.made` + `hold_new_keep_prev`
    /// rather than blocking the renderer on `vkWaitSemaphores` (#192).
    FreshPiece(vk::DeviceMemory, u64, Piece, u64),
    /// Too large for a block, or no block could be had: memory of its own.
    Own,
    /// Room only in a block the GPU may not see yet: once the timeline passed this serial.
    #[allow(dead_code)]
    Wait(u64),
}

/// Fitting free ranges `take_fit` weighs before it settles for the least padded one (`#273`).
const FIT_CANDIDATES: usize = 16;

/// Free ranges `take_fit` looks at past the first fit, fitting or not (`#273`): the window ends here even
/// when fewer than [`FIT_CANDIDATES`] fits were seen, so one early padded fit followed by thousands of
/// ranges that do not hold the piece costs `1 + FIT_WINDOW` visits, not the whole free list.
const FIT_WINDOW: usize = 64;

/// [`take_fit`]'s placement (the least padded fit of a bounded window, not the first fit by address) in
/// `free` for `size` bytes at `align`; the offset, taken out of `free`. Besides the arena blocks,
/// `exact.rs` places its homes with it (256 B aligned), so they follow the same rule (`#273`).
pub fn take(free: &mut BTreeMap<u64, u64>, size: u64, align: u64) -> Option<u64> {
    take_fit(free, &mut None, size, align).map(|(off, _)| off)
}

/// `take`, with the lengths counted in `sizes` (`Block::sizes`) when given.
pub fn take_counted(free: &mut BTreeMap<u64, u64>, sizes: &mut Option<&mut BTreeMap<u64, u32>>, size: u64, align: u64) -> Option<u64> {
    take_fit(free, sizes, size, align).map(|(off, _)| off)
}

/// The placement `take_fit` takes: `(range start, range length, gap, ranges visited)`.
///
/// Walks `free` by address up to the first range that holds `size` bytes at `align` (the first fit, the
/// same walk as before `#273`), then keeps weighing for at most [`FIT_CANDIDATES`] fits in all and at
/// most [`FIT_WINDOW`] further ranges (fitting or not). The fit with the smallest `gap` wins, the lowest
/// address on a tie; a gap-free fit ends the scan at once.
///
/// // INVARIANT (#273): the walk to the first fit is the first fit's own and the window after it is
/// // bounded by `FIT_WINDOW`, so the scan visits at most `first fit's index + 1 + FIT_WINDOW` ranges
/// // (an unbounded "16 fits" loop walked the whole free list when no second fit existed: ~5.7 us
/// // against ~7 ns per take on 4001 ranges, release). It answers `Some` exactly when the first fit
/// // does, and never pads more than it. `arena::tests::padding_scan_is_bounded_273` pins the bound.
fn pick_fit(free: &BTreeMap<u64, u64>, size: u64, align: u64) -> Option<(u64, u64, u64, usize)> {
    // (range start, range length, gap)
    let mut best: Option<(u64, u64, u64)> = None;
    let (mut seen, mut visited, mut past_first) = (0usize, 0usize, 0usize);
    for (&s, &l) in free.iter() {
        visited += 1;
        if best.is_some() {
            past_first += 1;
        }
        let at = s.next_multiple_of(align);
        if at + size <= s + l {
            let gap = at - s;
            if best.is_none_or(|b| gap < b.2) {
                best = Some((s, l, gap));
            }
            seen += 1;
            if gap == 0 || seen >= FIT_CANDIDATES {
                break;
            }
        }
        if past_first >= FIT_WINDOW {
            break;
        }
    }
    best.map(|(s, l, gap)| (s, l, gap, visited))
}

/// Takes `size` bytes at `align` out of `free` (and its length out of `sizes`, the remainders' in) and
/// returns `(offset, gap)`: the offset and the alignment padding in front of it, which goes back into
/// `free` as a hole of its own (no byte is lost, a later smaller piece fills it).
///
/// Placement: [`pick_fit`], the least padded fit of a bounded window after the first fit. Before `#273`
/// this was the first fit by address, which put a 64 KiB aligned piece 60 KiB into a range that a few
/// ranges later held it with no gap, cutting every such range into a hole and a rest.
///
/// // INVARIANT (#273): returns `Some` exactly when some free range holds `size` bytes at `align` (the
/// // same answer as the first fit, so `Arena::has_ready_fit` and `take_ready` agree), `offset` is a
/// // multiple of `align`, `[offset, offset + size)` is removed from `free` and nothing else is, the
/// // padding (`gap`) stays in `free`. `arena::tests::padding_*_273` pin all four.
pub fn take_fit(
    free: &mut BTreeMap<u64, u64>,
    sizes: &mut Option<&mut BTreeMap<u64, u32>>,
    size: u64,
    align: u64,
) -> Option<(u64, u64)> {
    let align = align.max(1);
    let (start, len, gap, _) = pick_fit(free, size, align)?;
    let at = start + gap;
    free.remove(&start);
    size_sub(sizes, len);
    if at > start {
        free.insert(start, at - start);
        size_add(sizes, at - start);
    }
    if at + size < start + len {
        free.insert(at + size, start + len - at - size);
        size_add(sizes, start + len - at - size);
    }
    Some((at, gap))
}

/// Alignment classes of [`PadStats`]: `<= 256 B`, `<= 4 KiB`, `<= 64 KiB`, larger.
pub const PAD_CLASSES: usize = 4;

/// Alignment padding of the arena's takes (`#273`): per `Piece`, the bytes asked of
/// `vkGetImageMemoryRequirements` (`requested`: the piece is exactly `req.size` long, the arena adds
/// no rounding of its own) against the `gap` the placement left in front of it to reach `req.alignment`.
/// The gap returns to the free ranges, so it is a placement cost (a hole to refill), not lost memory;
/// what stays lost are the holes too small for any piece (`Arena::pad_report`, `dust`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PadStats {
    /// Pieces taken.
    pub takes: u64,
    /// Bytes asked for (`req.size`, summed).
    pub requested: u64,
    /// Alignment padding in front of the pieces, summed.
    pub gap: u64,
    /// Takes with a non-zero gap.
    pub padded_takes: u64,
    /// Largest single gap.
    pub max_gap: u64,
    /// Takes per alignment class (`PAD_CLASSES`).
    pub class_takes: [u64; PAD_CLASSES],
    /// Gap bytes per alignment class.
    pub class_gap: [u64; PAD_CLASSES],
}

impl PadStats {
    /// The class of alignment `align` (`<= 256 B`, `<= 4 KiB`, `<= 64 KiB`, larger).
    pub fn class_of(align: u64) -> usize {
        match align {
            0..=256 => 0,
            257..=4096 => 1,
            4097..=65536 => 2,
            _ => 3,
        }
    }

    /// Counts one take of `size` bytes at `align` that left `gap` bytes of padding.
    pub fn record(&mut self, size: u64, align: u64, gap: u64) {
        let c = Self::class_of(align);
        self.takes += 1;
        self.requested += size;
        self.gap += gap;
        self.padded_takes += u64::from(gap > 0);
        self.max_gap = self.max_gap.max(gap);
        self.class_takes[c] += 1;
        self.class_gap[c] += gap;
    }

    /// Adds `o` to `self`.
    pub fn add(&mut self, o: &PadStats) {
        self.takes += o.takes;
        self.requested += o.requested;
        self.gap += o.gap;
        self.padded_takes += o.padded_takes;
        self.max_gap = self.max_gap.max(o.max_gap);
        for c in 0..PAD_CLASSES {
            self.class_takes[c] += o.class_takes[c];
            self.class_gap[c] += o.class_gap[c];
        }
    }

    /// The gap as a share of the requested bytes, in percent.
    pub fn gap_percent(&self) -> f64 {
        if self.requested == 0 {
            0.0
        } else {
            self.gap as f64 * 100.0 / self.requested as f64
        }
    }
}

/// Free ranges shorter than this ("dust", `Arena::pad_report`) cannot take a 4 KiB-aligned piece, the
/// usual alignment of RADV's small images. A piece at a smaller alignment (`<= 256 B`, `PAD_CLASSES`
/// class 0) can still fill one, so the dust is an upper bound of what alignment padding wastes.
pub const DUST_BELOW: u64 = 4096;

/// What `Arena::pad_report` found: the padding of every take so far and the dust now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PadReport {
    /// Takes of live blocks plus those of blocks freed since (`Arena::pad_retired`).
    pub stats: PadStats,
    /// Free ranges shorter than [`DUST_BELOW`] in live blocks, and their bytes.
    pub dust_ranges: u64,
    pub dust_bytes: u64,
}

impl PadReport {
    /// One line for `mem_report` (vk.log), `; arena padding ...`.
    pub fn line(&self) -> String {
        let s = &self.stats;
        let kb = |b: u64| b >> 10;
        format!(
            "; arena padding {} takes, {} MB asked, alignment gaps {} KB ({:.3}%), {} padded, max gap {} KB; gap KB by alignment <=256 B/<=4 KiB/<=64 KiB/larger {}/{}/{}/{} (takes {}/{}/{}/{}); free dust <4 KiB {} ranges {} B",
            s.takes,
            s.requested >> 20,
            kb(s.gap),
            s.gap_percent(),
            s.padded_takes,
            kb(s.max_gap),
            kb(s.class_gap[0]),
            kb(s.class_gap[1]),
            kb(s.class_gap[2]),
            kb(s.class_gap[3]),
            s.class_takes[0],
            s.class_takes[1],
            s.class_takes[2],
            s.class_takes[3],
            self.dust_ranges,
            self.dust_bytes
        )
    }
}

/// Gives `[off, off + size)` back to `free`, joined with its neighbours (`sizes` kept with it).
pub fn give(free: &mut BTreeMap<u64, u64>, off: u64, size: u64) {
    give_counted(free, &mut None, off, size)
}

/// `give`, with the lengths counted in `sizes` when given.
pub fn give_counted(free: &mut BTreeMap<u64, u64>, sizes: &mut Option<&mut BTreeMap<u64, u32>>, off: u64, size: u64) {
    let (mut s, mut l) = (off, size);
    if let Some((&ps, &pl)) = free.range(..s).next_back()
        && ps + pl == s {
            free.remove(&ps);
            size_sub(sizes, pl);
            (s, l) = (ps, pl + l);
        }
    if let Some(nl) = free.remove(&(off + size)) {
        size_sub(sizes, nl);
        l += nl;
    }
    free.insert(s, l);
    size_add(sizes, l);
}

impl Arena {
    /// Memory for `req` (memory type `ty`), from a block the GPU may already see (`Block::ready`
    /// passed by `done`, the timeline value reached). `next`: the serial the next submission will
    /// signal, the readiness of a block allocated now.
    ///
    /// Why: a fresh vkAllocateMemory is mapped in the GPU's page tables by an asynchronous kernel
    /// job, and only command buffers submitted after it are ordered behind it. Work submitted
    /// before reads the descriptor buffer in place (direct descriptors) and can reach an image made
    /// in the new block at once: devlost3/bt1 faulted on the first page of an image bound 19 ms
    /// earlier in a 256 MiB block allocated 29 ms earlier, and every device loss of 2026-11-27 fell
    /// in a phase of new blocks (devlost-3.md). A spare block per memory type is made ahead, so
    /// the renderer rarely waits. vkd3d-proton has no counterpart: D3D12 makes the application
    /// keep a descriptor's resource alive and resident for the work that reads it, and there the
    /// heap memory exists before any descriptor names it.
    fn take_ready_excluding(
        blocks: &mut [Block],
        ty: u32,
        is_target: bool,
        req: vk::MemoryRequirements,
        done: u64,
        exclude_blk: Option<usize>,
        allow_empty: bool,
    ) -> Option<(vk::DeviceMemory, u64, Piece)> {
        // INVARIANT (#194): Pack into the most-occupied ready block (`free_bytes < size` sorted by
        // ascending `free_bytes`, touching completely empty `free_bytes == size` blocks only last)
        // so sparse `<25%`-occupied blocks drain to 0% instead of being continuously refilled.
        let mut cands: Vec<(bool, u64, usize)> = blocks
            .iter()
            .enumerate()
            .filter(|&(i, b)| {
                Some(i) != exclude_blk
                    && b.memory != vk::DeviceMemory::null()
                    && b.ty == ty
                    && b.is_target == is_target
                    && b.ready <= done
                    && b.largest() >= req.size
                    && (allow_empty || b.free_bytes < b.size)
            })
            .map(|(i, b)| (b.free_bytes == b.size, b.free_bytes, i))
            .collect();
        cands.sort_unstable();
        for (_, _, i) in cands {
            let b = &mut blocks[i];
            if let Some(off) = b.take_piece(req.size, req.alignment) {
                return Some((b.memory, off, (i, off, req.size)));
            }
        }
        None
    }

    fn take_ready(blocks: &mut [Block], ty: u32, is_target: bool, req: vk::MemoryRequirements, done: u64) -> Option<(vk::DeviceMemory, u64, Piece)> {
        Self::take_ready_excluding(blocks, ty, is_target, req, done, None, true)
    }

    /// Suballocates from an existing ready, already-non-empty block of `(ty, is_target)` other than
    /// `exclude_blk` without ever touching empty blocks or allocating new BOs (`#194` compaction).
    pub(crate) fn alloc_existing_excluding(
        &mut self,
        ty: u32,
        is_target: bool,
        req: vk::MemoryRequirements,
        done: u64,
        exclude_blk: usize,
    ) -> Option<(vk::DeviceMemory, u64, Piece)> {
        if req.size > self.max_piece_for(is_target) {
            return None;
        }
        Self::take_ready_excluding(&mut self.blocks, ty, is_target, req, done, Some(exclude_blk), false)
    }

    /// Picks the sparsest ready streamed-texture (`is_target == false`) VRAM block with
    /// `0 < live_used <= b.size / 2` whenever other ready partially-occupied streamed VRAM blocks
    /// collectively hold `>= live_used + 16 MiB` free bytes to absorb its surviving images (`#194`).
    pub(crate) fn sparsest_streamed_vram_block(
        &self,
        done: u64,
        is_vram: impl Fn(u32) -> bool,
        pooled_in: impl Fn(usize) -> u64,
    ) -> Option<usize> {
        let mut total_partial_free = 0u64;
        let mut best: Option<(u64, usize)> = None;
        for (idx, b) in self.blocks.iter().enumerate() {
            if b.memory == vk::DeviceMemory::null() || b.is_target || b.ready > done || !is_vram(b.ty) {
                continue;
            }
            if b.free_bytes < b.size {
                total_partial_free += b.free_bytes;
            }
            let used = b.size.saturating_sub(b.free_bytes);
            let live_used = used.saturating_sub(pooled_in(idx));
            if live_used > 0 && live_used <= (b.size * 3) / 4 && best.is_none_or(|(bu, _)| live_used < bu) {
                best = Some((live_used, idx));
            }
        }
        let (live_used, idx) = best?;
        let other_free = total_partial_free.saturating_sub(self.blocks[idx].free_bytes);
        (other_free >= live_used.saturating_add(live_used.min(16 << 20))).then_some(idx)
    }

    fn queue_maker_spare(&mut self, dev: Option<&ash::Device>, ty: u32, is_target: bool, blk_size: u64) -> bool {
        if self.maker.is_none()
            && let Some(d) = dev {
                self.maker = Maker::start(d, std::sync::Arc::clone(&self.serial));
            }
        match &self.maker {
            Some(mk) if mk.ask.send((ty, is_target, blk_size)).is_ok() => {
                self.pending.push((ty, is_target));
                true
            }
            _ => false,
        }
    }

    /// Fallback suballocation from a freshly allocated block whose `b.ready > done`, picking the
    /// earliest-ready block that fits so descriptor gating clears as soon as possible (#192).
    fn take_unready(blocks: &mut [Block], ty: u32, is_target: bool, req: vk::MemoryRequirements, done: u64) -> Option<(vk::DeviceMemory, u64, Piece, u64)> {
        let idx = blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b.memory != vk::DeviceMemory::null()
                    && b.ty == ty
                    && b.is_target == is_target
                    && b.ready > done
                    && b.largest() >= req.size
            })
            .min_by_key(|(_, b)| b.ready)
            .map(|(i, _)| i)?;
        let b = &mut blocks[idx];
        let off = b.take_piece(req.size, req.alignment)?;
        Some((b.memory, off, (idx, off, req.size), b.ready))
    }

    #[allow(clippy::too_many_arguments)]
    fn replenish_spares(
        &mut self,
        dev: Option<&ash::Device>,
        ty: u32,
        is_target: bool,
        is_vram: bool,
        high_pressure: bool,
        blk_size: u64,
        done: u64,
        next: u64,
    ) {
        // INVARIANT (#194): Respect `spare_limit(..., high_pressure, is_vram)` and skip allocating
        // an extra 100%-empty VRAM spare block whenever existing partially-occupied ready blocks
        // of `(ty, is_target)` already hold `>= blk_size` free bytes with a `>= blk_size / 4` hole.
        let mut partial_free = 0u64;
        let mut partial_largest = 0u64;
        for b in &self.blocks {
            if b.memory != vk::DeviceMemory::null()
                && b.ty == ty
                && b.is_target == is_target
                && b.ready <= done
                && b.free_bytes < b.size
            {
                partial_free += b.free_bytes;
                partial_largest = partial_largest.max(b.largest());
            }
        }
        let ample_vram_holes = is_vram && partial_free >= blk_size && partial_largest >= (4 << 20);
        let want_spares = spare_limit(&self.last_new_block, ty, is_target, high_pressure || ample_vram_holes, is_vram);
        if want_spares == 0 {
            return;
        }
        let room: u64 = self.blocks.iter().filter(|b| b.memory != vk::DeviceMemory::null() && b.ty == ty && b.is_target == is_target && b.ready <= done).map(Block::largest).max().unwrap_or(0);
        let burst = self.last_new_block.get(&(ty, is_target)).is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(2));
        let empty_ready = self
            .blocks
            .iter()
            .filter(|b| b.memory != vk::DeviceMemory::null() && b.ty == ty && b.is_target == is_target && b.ready <= done && b.free_bytes == b.size)
            .count();
        let ready_spares = self.blocks.iter().filter(|b| b.memory != vk::DeviceMemory::null() && b.ty == ty && b.is_target == is_target && b.ready > done).count();
        let mut pending_spares = self.pending.iter().filter(|&&k| k == (ty, is_target)).count();
        let mut have_spares = empty_ready + ready_spares + pending_spares;
        if have_spares < want_spares && (empty_ready == 0 || room < blk_size * 3 / 4 || burst) {
            while have_spares < want_spares && pending_spares < 2 {
                if self.queue_maker_spare(dev, ty, is_target, blk_size) {
                    have_spares += 1;
                    pending_spares += 1;
                } else {
                    if let Some(d) = dev {
                        self.new_block(d, ty, is_target, blk_size, next);
                    }
                    break;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alloc(&mut self, dev: &ash::Device, ty: u32, is_target: bool, is_vram: bool, high_pressure: bool, req: vk::MemoryRequirements, done: u64, next: u64) -> Got {
        self.alloc_with(Some(dev), ty, is_target, is_vram, high_pressure, req, done, next)
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_with(&mut self, dev: Option<&ash::Device>, ty: u32, is_target: bool, is_vram: bool, high_pressure: bool, req: vk::MemoryRequirements, done: u64, next: u64) -> Got {
        let blk_size = self.block_for(is_target);
        if req.size > self.max_piece_for(is_target) {
            return Got::Own;
        }
        if let Some((m, off, piece)) = Self::take_ready(&mut self.blocks, ty, is_target, req, done) {
            self.replenish_spares(dev, ty, is_target, is_vram, high_pressure, blk_size, done, next);
            return Got::Piece(m, off, piece);
        }
        // Drain any background maker blocks that already finished before falling back to unready spares.
        self.take_made(next);
        if let Some((m, off, piece)) = Self::take_ready(&mut self.blocks, ty, is_target, req, done) {
            self.replenish_spares(dev, ty, is_target, is_vram, high_pressure, blk_size, done, next);
            return Got::Piece(m, off, piece);
        }
        if let Some((m, off, piece, b_ready)) = Self::take_unready(&mut self.blocks, ty, is_target, req, done) {
            self.replenish_spares(dev, ty, is_target, is_vram, high_pressure, blk_size, done, next);
            return Got::FreshPiece(m, off, piece, b_ready);
        }
        // Wait briefly for an already in-flight maker block rather than duplicating allocations on the main thread.
        if self.pending.contains(&(ty, is_target)) && self.adopt(next, Some((ty, is_target))) {
            if let Some((m, off, piece)) = Self::take_ready(&mut self.blocks, ty, is_target, req, done) {
                self.replenish_spares(dev, ty, is_target, is_vram, high_pressure, blk_size, done, next);
                return Got::Piece(m, off, piece);
            }
            if let Some((m, off, piece, b_ready)) = Self::take_unready(&mut self.blocks, ty, is_target, req, done) {
                self.replenish_spares(dev, ty, is_target, is_vram, high_pressure, blk_size, done, next);
                return Got::FreshPiece(m, off, piece, b_ready);
            }
        }
        if !(is_vram && high_pressure) && !self.pending.contains(&(ty, is_target)) {
            let _ = self.queue_maker_spare(dev, ty, is_target, blk_size);
        }
        match dev {
            Some(d) if self.new_block(d, ty, is_target, blk_size, next) => {
                if let Some((m, off, piece, b_ready)) = Self::take_unready(&mut self.blocks, ty, is_target, req, done) {
                    self.replenish_spares(dev, ty, is_target, is_vram, high_pressure, blk_size, done, next);
                    Got::FreshPiece(m, off, piece, b_ready)
                } else {
                    Got::Wait(next)
                }
            }
            _ => Got::Own,
        }
    }

    /// Takes the blocks the maker made, keeping each block's post-allocation `ready` serial (`<= next`).
    /// With `wait_for`: blocks until that `(ty, is_target)` pool's block came. Whether a block of `wait_for` was taken.
    fn adopt(&mut self, next: u64, wait_for: Option<(u32, bool)>) -> bool {
        let Some(mk) = &self.maker else { return false };
        let mut got = Vec::new();
        while let Ok(x) = mk.made.try_recv() {
            got.push(x);
        }
        if let Some((wty, wtgt)) = wait_for {
            while !got.iter().any(|g| g.0 == wty && g.1 == wtgt) {
                match mk.made.recv() {
                    Ok(x) => got.push(x),
                    Err(_) => break,
                }
            }
        }
        let mut found = false;
        for (ty, is_target, size, m, ready) in got {
            if let Some(pos) = self.pending.iter().position(|&k| k == (ty, is_target)) {
                self.pending.swap_remove(pos);
            }
            if let Some(memory) = m {
                found |= Some((ty, is_target)) == wait_for;
                self.push_block(memory, ty, is_target, size, ready.min(next));
            }
        }
        found
    }

    /// Takes what the maker finished, without waiting (`VulkanBackend::arena_memory`, before a fit).
    pub fn take_made(&mut self, next: u64) {
        if !self.pending.is_empty() {
            self.adopt(next, None);
        }
    }

    fn push_block(&mut self, memory: vk::DeviceMemory, ty: u32, is_target: bool, size: u64, ready: u64) {
        self.last_new_block.insert((ty, is_target), std::time::Instant::now());
        let mut free = BTreeMap::new();
        free.insert(0, size);
        let b = Block {
            memory,
            ty,
            is_target,
            size,
            free_bytes: size,
            ready,
            free,
            sizes: BTreeMap::from([(size, 1)]),
            pad: PadStats::default(),
        };
        if let Some(slot) = self.blocks.iter_mut().find(|b| b.memory == vk::DeviceMemory::null()) {
            *slot = b;
        } else {
            self.blocks.push(b);
        }
    }

    fn new_block(&mut self, dev: &ash::Device, ty: u32, is_target: bool, size: u64, ready: u64) -> bool {
        let _tag = umem::memreport::tag("vkback arena block");
        let Ok(memory) = (unsafe { dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty), None) }) else {
            return false;
        };
        self.push_block(memory, ty, is_target, size, ready);
        true
    }

    pub fn free(&mut self, p: Piece) {
        if let Some(b) = self.blocks.get_mut(p.0).filter(|b| b.memory != vk::DeviceMemory::null()) {
            b.give_piece(p.1, p.2);
        }
    }

    /// Frees excess empty blocks whose `ready <= done`, keeping at most 1 per `(ty, is_target)` pool
    /// (or 2 if a block of that pool was allocated within the last 2 s), or `0` for VRAM blocks when
    /// `high_pressure` is set (#163, #194: GTT blocks keep 1 spare to avoid page-zeroing oscillation).
    /// Tombstones freed slots so existing `Piece.0` indices remain stable.
    #[allow(dead_code)]
    pub fn reclaim_empty(&mut self, dev: &ash::Device, done: u64) -> usize {
        self.reclaim_empty_under_pressure(dev, done, false, |_| true)
    }

    pub fn reclaim_empty_under_pressure(
        &mut self,
        dev: &ash::Device,
        done: u64,
        high_pressure: bool,
        is_vram: impl Fn(u32) -> bool,
    ) -> usize {
        self.reclaim_empty_with(done, high_pressure, is_vram, |m| unsafe { dev.free_memory(m, None) })
    }

    fn reclaim_empty_with(
        &mut self,
        done: u64,
        high_pressure: bool,
        is_vram: impl Fn(u32) -> bool,
        mut free_mem: impl FnMut(vk::DeviceMemory),
    ) -> usize {
        let mut partial_stats: std::collections::HashMap<(u32, bool), (u64, u64)> = std::collections::HashMap::new();
        for b in &self.blocks {
            if b.memory != vk::DeviceMemory::null() && b.ready <= done && b.free_bytes < b.size {
                let e = partial_stats.entry((b.ty, b.is_target)).or_insert((0, 0));
                e.0 += b.free_bytes;
                e.1 = e.1.max(b.largest());
            }
        }
        let mut kept: std::collections::HashMap<(u32, bool), usize> = std::collections::HashMap::new();
        let mut freed = 0usize;
        for b in &mut self.blocks {
            if b.memory == vk::DeviceMemory::null() || b.ready > done || b.free.get(&0) != Some(&b.size) {
                continue;
            }
            let key = (b.ty, b.is_target);
            let vram = is_vram(b.ty);
            let &(pf, pl) = partial_stats.get(&key).unwrap_or(&(0, 0));
            let ample = vram && pf >= b.size && pl >= (4 << 20);
            let max_keep = spare_limit(&self.last_new_block, b.ty, b.is_target, high_pressure || ample, vram);
            let count = kept.entry(key).or_insert(0);
            if *count < max_keep {
                *count += 1;
                continue;
            }
            let mem = std::mem::replace(&mut b.memory, vk::DeviceMemory::null());
            b.ready = 0;
            b.free_bytes = 0;
            b.free.clear();
            b.sizes.clear();
            self.pad_retired.add(&std::mem::take(&mut b.pad));
            free_mem(mem);
            freed += 1;
        }
        freed
    }

    /// Returns live block indices whose only remaining allocations are pooled images
    /// (`live_used > 0 && live_used == pooled_in(blk)`) whenever the pool's combined count of
    /// already-empty and emptyable-pooled blocks exceeds its spare limit (or `high_pressure`
    /// requires freeing VRAM blocks), so `VulkanBackend::reclaim_arena_with_pool` can drain their
    /// pooled images and free the BOs (`#195`, `O7`).
    #[allow(dead_code)]
    pub(crate) fn emptyable_pooled_blocks(
        &self,
        pooled_in: impl Fn(usize) -> u64,
        high_pressure: bool,
        is_vram: impl Fn(u32) -> bool,
    ) -> Vec<usize> {
        let mut already_empty: std::collections::HashMap<(u32, bool), usize> = std::collections::HashMap::new();
        let mut emptyable: std::collections::HashMap<(u32, bool), Vec<usize>> = std::collections::HashMap::new();
        let mut partial_stats: std::collections::HashMap<(u32, bool), (u64, u64, u64)> = std::collections::HashMap::new();
        for (blk, b) in self.blocks.iter().enumerate() {
            if b.memory == vk::DeviceMemory::null() {
                continue;
            }
            let live_used = b.size.saturating_sub(b.free_bytes);
            let key = (b.ty, b.is_target);
            let pooled = pooled_in(blk);
            if live_used == 0 {
                *already_empty.entry(key).or_insert(0) += 1;
            } else if live_used == pooled {
                emptyable.entry(key).or_default().push(blk);
            } else {
                let e = partial_stats.entry(key).or_insert((0, 0, b.size));
                e.0 += b.free_bytes;
                e.1 = e.1.max(b.largest());
            }
        }
        let mut out = Vec::new();
        for (key, blks) in emptyable {
            let empty = already_empty.get(&key).copied().unwrap_or(0);
            let vram = is_vram(key.0);
            let blk_sz = self.blocks.get(blks[0]).map_or(64 << 20, |b| b.size);
            let &(pf, pl, _) = partial_stats.get(&key).unwrap_or(&(0, 0, blk_sz));
            let ample = vram && pf >= blk_sz && pl >= (4 << 20);
            let max_keep = spare_limit(&self.last_new_block, key.0, key.1, high_pressure || ample, vram);
            if empty + blks.len() > max_keep {
                out.extend(blks);
            }
        }
        out.sort_unstable();
        out
    }

    /// Frees the blocks (every image in them must be gone).
    pub fn destroy(&mut self, dev: &ash::Device) {
        if let Some(mut mk) = self.maker.take() {
            drop(mk.ask);
            if let Some(t) = mk.thread.take() {
                let _ = t.join();
            }
            while let Ok((_, _, _, m, _)) = mk.made.try_recv() {
                if let Some(m) = m {
                    unsafe { dev.free_memory(m, None) };
                }
            }
        }
        self.pending.clear();
        for b in self.blocks.drain(..) {
            if b.memory != vk::DeviceMemory::null() {
                unsafe { dev.free_memory(b.memory, None) };
            }
        }
    }

    pub fn blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.memory != vk::DeviceMemory::null()).count()
    }
}

/// A ring of offsets in one persistent buffer (the fills' linear staging): pieces are handed out
/// in order and come back in order, when the timeline passes the serial they were tagged with.
pub struct Ring {
    pub size: u64,
    head: u64,
    /// Pieces in use, oldest first: `(start, end, main_serial, async_serial)`.
    live: std::collections::VecDeque<(u64, u64, u64, u64)>,
}

impl Ring {
    pub fn new(size: u64) -> Ring {
        Ring { size, head: 0, live: Default::default() }
    }

    /// `len` bytes (aligned to 256) for work done by main serial `tag`; `None` when the ring is full.
    pub fn alloc(&mut self, len: u64, tag: u64) -> Option<u64> {
        let len = len.max(1).next_multiple_of(256);
        if len > self.size {
            return None;
        }
        let tail = self.live.front().map(|p| p.0);
        let start = match tail {
            None => {
                self.head = 0;
                0
            }
            // Not wrapped (head past the tail: pieces are never empty): room after head, else
            // from 0 up to the tail. head == tail with pieces in use is a full, wrapped ring.
            Some(t) if self.head > t => {
                if self.head + len <= self.size {
                    self.head
                } else if len <= t {
                    0
                } else {
                    return None;
                }
            }
            // Wrapped: room between head and the tail.
            Some(t) => {
                if self.head + len <= t {
                    self.head
                } else {
                    return None;
                }
            }
        };
        self.head = start + len;
        self.live.push_back((start, start + len, tag, 0));
        Some(start)
    }

    /// The main serial the oldest piece in use waits for.
    pub fn oldest(&self) -> Option<u64> {
        self.live.front().map(|p| p.2)
    }

    /// `(main_serial, async_serial)` the oldest piece in use waits for.
    pub fn oldest_dual(&self) -> Option<(u64, u64)> {
        self.live.front().map(|p| (p.2, p.3))
    }

    /// Re-tags buffered pieces prepared for `main_tag` to `async_tag` after async-queue submission.
    pub fn retag_async(&mut self, main_tag: u64, async_tag: u64) {
        for p in &mut self.live {
            if p.2 == main_tag {
                p.2 = 0;
                p.3 = async_tag;
            }
        }
    }

    /// The primary timeline passed `done` (retires non-async pieces only).
    pub fn retire(&mut self, done: u64) {
        self.retire_dual(done, 0);
    }

    /// Retires leading pieces whose main and async timelines have passed `main_done` and `async_done`.
    pub fn retire_dual(&mut self, main_done: u64, async_done: u64) {
        while self.live.front().is_some_and(|p| p.2 <= main_done && p.3 <= async_done) {
            self.live.pop_front();
        }
    }
}

impl crate::VulkanBackend {
    /// Waits until the timeline passed serial `s`, submitting it first if it is not yet (an empty
    /// setup job); counted under `why` (rule 5). False when the GPU did not get there (lost, 5 s).
    fn wait_fresh(&mut self, s: u64, why: &'static str) -> bool {
        let t0 = crate::tick::Tick::now();
        self.note(why, || format!("serial {s}"));
        if s > self.sync.serial {
            let _ = self.open_setup();
            self.flush_setup();
        }
        let (sems, vals) = ([self.timeline], [s]);
        let ok = unsafe { self.d.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 5_000_000_000) }.is_ok();
        self.pf("wait: fresh memory (a submission after its allocation done)", t0);
        if ok && !self.lost {
            self.retire();
        }
        ok && !self.lost
    }

    /// Device-local memory of its own for an image a slot may show (images too large for a block, depth
    /// twins), handed out as `Arena::alloc` hands out a fresh block: once the GPU passed a submission made
    /// after the allocation, so no batch submitted before it can reach the memory through a slot written
    /// in place meanwhile while the page tables are not written yet (devlost-3, H1: h1 faulted from a
    /// batch submitted before the image existed).
    pub(crate) fn own_memory(&mut self, req: vk::MemoryRequirements, image: vk::Image) -> Result<vk::DeviceMemory, String> {
        let t0 = crate::tick::Tick::now();
        let mem = {
            let _tag = umem::memreport::tag_default("vkback image own memory");
            self.d.alloc(req, vk::MemoryPropertyFlags::DEVICE_LOCAL, false)?
        };
        self.pf("img:    of which memory of its own (vkAllocateMemory)", t0);
        if self.live {
            let b_ready = self.sync.serial + 1;
            self.res.arena.made_unready(image, self.sync.last_draw_serial, b_ready);
            let _ = self.open_setup();
        }
        Ok(mem)
    }

    /// Port of boxon-gpu-vk's `show_new_later` (descriptor/host.rs:333-348, the slot write at 3237; pool.rs
    /// `begun_before`, commit 4cd2d133): a slot that would come to show an image made while batches
    /// submitted before it may still run does not show it yet, and is written again from title memory
    /// (`retry_slots`) once the GPU passed them. Those batches read the descriptor buffer in place by
    /// index (direct descriptors): devlost3/h1 and h3 faulted from a batch submitted before the image
    /// and its memory existed (device-loss.md). Covers every way an image is made (arena, memory of its
    /// own, linear in place over umem memory, twins), which the fresh-block rule alone does not.
    ///
    /// Meanwhile the slot (`index`) is null: vkback's neutral descriptor, as boxon-gpu-vk's
    /// `neutral_for` where it does not keep the old view. Deviation: boxon-gpu-vk keeps the old view
    /// when it is of the same kind (`kin`), with its `keep` on the old resource still in place. Here
    /// `write_slot` has already let go of what the slot showed (`slot_reset`: `show_image(None)`, the
    /// twin, the unaligned copy) before the image is known, so the old bytes would name an image that
    /// may be freed and its arena memory reused by another texture: colour noise and wrong textures
    /// (regress, 2026-11-27: the first port kept the old bytes, textures-garbled.md). And the words are
    /// uncached (`uncache`), as every other path that does not write what the words name: the slot
    /// cache took them for written before `write_view`, so the retry was a cache hit and the slot never
    /// came to show the new image. True: held back, counted (rule 5).
    /// Cached read of `self.timeline` counter value (monotonically non-decreasing).
    #[inline]
    pub(crate) fn refresh_done_serial(&mut self) -> u64 {
        let done = unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        self.sync.done_serial = self.sync.done_serial.max(done);
        self.sync.done_serial
    }

    /// Like [`Self::hold_new_keep_prev`], falling back to writing a null descriptor.
    #[allow(dead_code)]
    pub(crate) fn hold_new(&mut self, addr: u64, index: u32, image: Option<vk::Image>) -> bool {
        matches!(self.hold_new_keep_prev(addr, index, image, None, true, 0), HoldAction::Held)
    }

    /// Holds back showing a freshly made image while earlier batches are still in flight. When
    /// `prev_img` is a valid previously-shown SRV image for the same slot, preserves the prior
    /// descriptor view and keeps `prev_img` alive instead of flashing null for 1+ frames.
    ///
    /// // INVARIANT (#201, #101, #192, #197): Never overwrite `dbuf0` in place while `done_serial < gate`
    /// // (an in-flight batch would read `VK_IMAGE_LAYOUT_UNDEFINED` or unmapped GPUVM pages), and
    /// // never null stateful GPU-written targets/UAVs (`!srv` or `(desc.flags & 7) != 0`). When
    /// // live/direct and the backing BO is already ready (`mem_ready <= done`), bind immediately via
    /// // a GPU-ordered `dbuf0` staging copy (`HoldAction::GpuOrdered`) instead of blocking on `wait_fresh`.
    pub(crate) fn hold_new_keep_prev(
        &mut self,
        addr: u64,
        index: u32,
        image: Option<vk::Image>,
        prev_img: Option<vk::Image>,
        srv: bool,
        resource: u64,
    ) -> HoldAction {
        let Some(&made) = image.and_then(|i| self.res.arena.fresh.get(&i)) else { return HoldAction::Immediate };
        let mem_ready = image.and_then(|i| self.res.arena.fresh_mem.get(&i).copied()).unwrap_or(0);
        let gate = made.max(mem_ready);
        if gate == 0 || self.sync.done_serial >= gate {
            return HoldAction::Immediate;
        }
        let done = self.refresh_done_serial();
        if done >= gate {
            return HoldAction::Immediate;
        }
        // INVARIANT (#210): Check `hold_new_can_gpu_order` BEFORE `hold_new_needs_sync_bind` so all
        // freshly created/refilled SRV textures on already-ready arena blocks (`mem_ready <= done`)
        // publish on frame 1 via `queue_desc_gpu_ordered` instead of flashing null (`show_new_later`).
        // `wait_fresh` stays strictly inside `hold_new_needs_sync_bind` when `mem_ready > done` so
        // unready-BO SRVs never block the renderer (O5 / O12).
        if hold_new_can_gpu_order(self.live, self.sync.direct, mem_ready, done) {
            if let Some(i) = image {
                self.res.arena.fresh.remove(&i);
                self.res.arena.fresh_mem.remove(&i);
            }
            if self.res.arena.later_set.remove(&addr) {
                self.res.arena.later.retain(|&(a, _)| a != addr);
            }
            self.pf_count("be:   hold_new GPU-ordered bind (count only)");
            return HoldAction::GpuOrdered;
        }
        let is_gpu_target_or_uav = resource != 0
            && self.res.images.get(&resource).is_some_and(|img| (img.desc.flags & 7) != 0);
        if hold_new_needs_sync_bind(srv, is_gpu_target_or_uav)
            && self.wait_fresh(gate, "stateful target/uav waited for in-flight batch before descriptor bind (#201)") {
                self.refresh_done_serial();
                if let Some(i) = image {
                    self.res.arena.fresh.remove(&i);
                    self.res.arena.fresh_mem.remove(&i);
                }
                if self.res.arena.later_set.remove(&addr) {
                    self.res.arena.later.retain(|&(a, _)| a != addr);
                }
                return HoldAction::Immediate;
            }
        if let Some(prev) = prev_img.filter(|&p| Some(p) != image && !self.res.arena.fresh.contains_key(&p)) {
            self.show_image(index, Some(prev));
            if self.res.arena.later_set.insert(addr) {
                self.note("slot of an image made while batches sent before it ran: kept previous image until they ran", || format!("{addr:#x}"));
                self.res.arena.later.push((addr, gate));
            } else if let Some((_, s)) = self.res.arena.later.iter_mut().find(|(a, _)| *a == addr) {
                *s = (*s).max(gate);
            }
        } else {
            if self.desc.non_null_slots.contains(index)
                || self.desc.image_slots.contains(index)
                || self.desc.buffer_slots.contains(index)
                || self.desc.read_hooks.contains(index)
            {
                self.write_null_slot(index);
            }
            if self.res.arena.later_set.insert(addr) {
                self.note("slot of an image made while batches sent before it ran: null until they ran (boxon-gpu-vk show_new_later)", || format!("{addr:#x}"));
                self.res.arena.later.push((addr, gate));
            } else if let Some((_, s)) = self.res.arena.later.iter_mut().find(|(a, _)| *a == addr) {
                *s = (*s).max(gate);
            }
        }
        self.desc.uncache.push(addr);
        HoldAction::Held
    }
}

/// How [`VulkanBackend::hold_new_keep_prev`] instructs its caller to publish a fresh image slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HoldAction {
    /// Safe to write the descriptor directly now (not fresh, already completed, or synchronized).
    Immediate,
    /// Must publish via GPU-ordered `dbuf0` staging copy (`queue_desc_gpu_ordered`) after `B_prev`.
    GpuOrdered,
    /// Held back in `arena.later` until `gate` completes (caller must not write the descriptor).
    Held,
}

/// Returns `true` when an image descriptor write targets a stateful GPU-written binding
/// (`!srv` or `(desc.flags & 7) != 0`) that must sync on `gate` and bind immediately rather than
/// being held null across batches (#201).
#[inline(always)]
pub(crate) fn hold_new_needs_sync_bind(srv: bool, is_gpu_target_or_uav: bool) -> bool {
    !srv || is_gpu_target_or_uav
}

/// Returns `true` when a stateful fresh image can bind via a GPU-ordered `dbuf0` staging copy
/// instead of blocking the renderer on `vkWaitSemaphores` (`live && direct` and the backing block's
/// `b.ready` allocation serial `mem_ready` has already completed).
#[inline(always)]
pub(crate) fn hold_new_can_gpu_order(live: bool, direct: bool, mem_ready: u64, done: u64) -> bool {
    live && direct && mem_ready <= done
}

impl crate::VulkanBackend {

    /// The slots to write again at this Execute: paced `index_slots` placed-image slots (at most
    /// once per present), `retry_slots`, those `hold_new` held whose batches have run (`hold_new`
    /// uncached them, so the slot cache reads their words again), and those left null for a cause
    /// that can pass whose next try is due (`slotwrite::Exit::Retry`: uncached here; the caller
    /// empties `uncache` before it reads them).
    pub(crate) fn take_retry_slots(&mut self) -> Vec<u64> {
        self.take_paced_slots();
        if !self.desc.slot_retry.is_empty() {
            let due = self.desc.slot_retry.due(self.res.frame_no);
            self.desc.uncache.extend_from_slice(&due);
            self.desc.retry_slots.extend(due);
        }
        let done = self.refresh_done_serial();
        let (ripe, wait): (Vec<_>, Vec<_>) = std::mem::take(&mut self.res.arena.later).into_iter().partition(|&(_, s)| s <= done);
        self.res.arena.later = wait;
        for &(addr, _) in &ripe {
            self.res.arena.later_set.remove(&addr);
        }
        self.desc.retry_slots.extend(ripe.into_iter().map(|(addr, _)| addr));
        self.res.arena.fresh.retain(|_, s| *s > done);
        self.res.arena.fresh_mem.retain(|_, s| *s > done);
        let retry = std::mem::take(&mut self.desc.retry_slots);
        self.count_remade(crate::remade::Why::Retry, retry.len());
        retry
    }

    /// Image memory from the arena (`arena::Arena::alloc`), waiting for a fresh block when only
    /// such a block has room: its serial is submitted first if it is not yet (an empty setup job).
    /// `None`: memory of its own.
    ///
    /// // INVARIANT (#273): the piece is `req.size` long at a multiple of `req.alignment` (what
    /// // `vkGetImageMemoryRequirements` said, never a coarser 64 KiB), and every arena image is
    /// // `OPTIMAL`-tiled (`imgmake.rs` make/remake, `twin.rs`); linear images are bound over title memory
    /// // (`make_linear_in_place`) or get memory of their own. Blocks therefore never mix linear and optimal
    /// // neighbours and `bufferImageGranularity` needs no padding here. A caller that ever puts a `LINEAR`
    /// // image or a buffer in a block must align `req.alignment` up to that limit first.
    pub(crate) fn arena_memory(&mut self, image: vk::Image, ty: u32, req: vk::MemoryRequirements, is_target: bool) -> Option<(vk::DeviceMemory, u64, Piece)> {
        let is_vram = self.device_local(ty);
        let mut checked_done = false;
        loop {
            // INVARIANT (#195): Skip vkGetSemaphoreCounterValue when cached done_serial already
            // exposes a ready fit or cannot trail self.serial; wait_fresh below refreshes on retry.
            let done = if !checked_done && (self.sync.done_serial >= self.sync.serial || self.res.arena.has_ready_fit(ty, is_target, req, self.sync.done_serial)) {
                self.sync.done_serial
            } else {
                checked_done = true;
                self.refresh_done_serial()
            };
            // Split for the frame flight recorder (frec): a block made here is a vkAllocateMemory
            // (GTT blocks are cleared by the CPU in the kernel) or the wait for the maker's, the rest is the
            // first fit (and asking the maker ahead).
            self.res.arena.take_made(self.sync.serial + 1);
            let high_pressure = is_vram && self.device_local_pressure();
            let (t0, n0) = (crate::tick::Tick::now(), self.res.arena.blocks());
            let got = self.res.arena.alloc(&self.d.dev, ty, is_target, is_vram, high_pressure, req, done, self.sync.serial + 1);
            if self.res.arena.blocks() > n0 {
                self.pf(if is_vram { "img:    of which a new arena block in VRAM (vkAllocateMemory)" } else { "img:    of which a new arena block in GTT (vkAllocateMemory)" }, t0);
            } else {
                self.pf("img:    of which the arena's first fit", t0);
            }
            match got {
                Got::Piece(m, off, piece) => {
                    self.res.arena.made(image, self.sync.last_draw_serial);
                    return Some((m, off, piece));
                }
                Got::FreshPiece(m, off, piece, b_ready) => {
                    // INVARIANT (#101, #192): Suballocate from `b.ready > done` without calling `wait_fresh`:
                    // in live mode, pair with `arena.made(image, last_draw_serial.max(b_ready))` + `hold_new_keep_prev`
                    // (and ensure the setup timeline advances to `>= b_ready` via an empty setup op if needed),
                    // preserving `b.ready` direct-descriptor safety with zero renderer `vkWaitSemaphores` stalls.
                    if !self.live {
                        if !self.wait_fresh(b_ready, "image memory waited for a fresh arena block (GPU past a submission made after its allocation)") {
                            return None;
                        }
                        self.res.arena.made(image, self.sync.last_draw_serial);
                    } else {
                        self.res.arena.made_unready(image, self.sync.last_draw_serial, b_ready);
                        if b_ready > self.sync.serial {
                            let _ = self.open_setup();
                        }
                    }
                    return Some((m, off, piece));
                }
                Got::Own => return None,
                Got::Wait(s) => {
                    // INVARIANT (#101, #192): Never bypass `Got::Wait` by returning `None` to fall back
                    // to per-image `own_memory` (exhausts `maxMemoryAllocationCount` and drops `b.ready`
                    // gating, #101 revert 54aab60); eliminate `wait_fresh` only by pairing fresh-block
                    // suballocation with `arena.made(image, gate_serial)` + `hold_new_keep_prev`.
                    if !self.wait_fresh(s, "image memory waited for a fresh arena block (GPU past a submission made after its allocation)") {
                        // Safe fallback: memory of its own, which waits the same way (`own_memory`).
                        return None;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_fit_with_alignment_and_joining() {
        let mut f = BTreeMap::new();
        let mut z = BTreeMap::from([(1000, 1)]);
        f.insert(0, 1000);
        assert_eq!(take_counted(&mut f, &mut Some(&mut z), 100, 1), Some(0));
        assert_eq!(take_counted(&mut f, &mut Some(&mut z), 100, 256), Some(256));
        assert_eq!(f, BTreeMap::from([(100, 156), (356, 644)]));
        assert_eq!(z, BTreeMap::from([(156, 1), (644, 1)]));
        give_counted(&mut f, &mut Some(&mut z), 256, 100);
        give_counted(&mut f, &mut Some(&mut z), 0, 100);
        assert_eq!(f, BTreeMap::from([(0, 1000)]));
        assert_eq!(z, BTreeMap::from([(1000, 1)]));
        assert_eq!(take_counted(&mut f, &mut Some(&mut z), 2000, 1), None);
    }

    /// The counted lengths stay the free ranges' lengths through a pseudo-random run of takes and gives.
    #[test]
    fn the_counted_lengths_follow_the_free_ranges() {
        let mut f = BTreeMap::from([(0u64, 1u64 << 20)]);
        let mut z = BTreeMap::from([(1u64 << 20, 1u32)]);
        let (mut held, mut x) = (vec![], 12345u64);
        for _ in 0..4000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if x >> 63 == 0 || held.is_empty() {
                let size = 256 + (x >> 40) % 8192;
                if let Some(at) = take_counted(&mut f, &mut Some(&mut z), size, 1 << ((x >> 20) % 9)) {
                    held.push((at, size));
                }
            } else {
                let (at, size) = held.swap_remove(((x >> 32) as usize) % held.len());
                give_counted(&mut f, &mut Some(&mut z), at, size);
            }
            let mut want = BTreeMap::new();
            for &l in f.values() {
                *want.entry(l).or_insert(0u32) += 1;
            }
            assert_eq!(z, want);
        }
    }

    #[test]
    fn the_ring_wraps_and_waits_for_the_timeline() {
        let mut r = Ring::new(1024);
        assert_eq!(r.alloc(512, 1), Some(0));
        assert_eq!(r.alloc(256, 1), Some(512));
        assert_eq!(r.alloc(512, 2), None);
        r.retire(1);
        assert_eq!(r.alloc(512, 2), Some(0));
        assert_eq!(r.alloc(256, 2), Some(512));
        assert_eq!(r.alloc(256, 3), Some(768));
        assert_eq!(r.alloc(256, 3), None);
        r.retire(3);
        assert_eq!(r.alloc(1024, 4), Some(0));
    }

    #[test]
    fn a_wrapped_ring_with_head_at_the_tail_is_full() {
        let mut r = Ring::new(1024);
        assert_eq!(r.alloc(512, 1), Some(0));
        assert_eq!(r.alloc(512, 2), Some(512));
        r.retire(1);
        assert_eq!(r.alloc(512, 3), Some(0));
        // head == tail == 512, both halves in use.
        assert_eq!(r.alloc(256, 4), None);
        r.retire(2);
        assert_eq!(r.alloc(256, 4), Some(512));
    }

    #[test]
    fn reclaim_empty_tombstones_preserve_piece_indices_and_keep_one_spare() {
        use ash::vk::Handle;
        let mut a = Arena::default();
        let blk = block();
        let m1 = vk::DeviceMemory::from_raw(101);
        let m2 = vk::DeviceMemory::from_raw(102);
        let m3 = vk::DeviceMemory::from_raw(103);
        let m4 = vk::DeviceMemory::from_raw(104);
        a.push_block(m1, 0, true, blk, 1);
        a.push_block(m2, 0, true, blk, 1);
        a.push_block(m3, 0, true, blk, 1);
        // Backdate last_new_block so burst (2 spares) is inactive -> keep 1 spare empty block.
        a.last_new_block.insert((0, true), std::time::Instant::now() - std::time::Duration::from_secs(5));
        // Allocate a piece out of block 1 (index 1), leaving blocks 0 and 2 empty.
        let off = a.blocks[1].take_piece(4096, 1).unwrap();
        let piece = (1usize, off, 4096u64);
        let mut freed = Vec::new();
        assert_eq!(a.reclaim_empty_with(10, false, |_| true, |m| freed.push(m)), 1);
        // Keeps block 0 (1 spare), tombstones block 2.
        assert_eq!(freed, vec![m3]);
        assert_eq!(a.blocks(), 2);
        assert_eq!(a.usage().0, 2);
        assert_eq!(a.empty_and_largest().0, 1);
        assert_eq!(a.blocks[2].memory, vk::DeviceMemory::null());
        // New block reuses tombstone slot 2; piece index 1 remains valid.
        a.push_block(m4, 0, true, blk, 2);
        assert_eq!(a.blocks.len(), 3);
        assert_eq!(a.blocks[2].memory, m4);
        a.free(piece);
        assert_eq!(a.blocks[1].free.get(&0), Some(&blk));
        // Target pool keeps 1 spare even during burst (#194), freeing 2 of the 3 empty blocks.
        let mut freed_burst = Vec::new();
        assert_eq!(a.reclaim_empty_with(10, false, |_| true, |m| freed_burst.push(m)), 2);
        assert_eq!(a.blocks(), 1);
        assert_eq!(freed_burst, vec![m2, m4]);
        // Under high VRAM pressure (#163), even the remaining spare is freed (max_keep = 0).
        let mut freed_pressure = Vec::new();
        assert_eq!(a.reclaim_empty_with(10, true, |_| true, |m| freed_pressure.push(m)), 1);
        assert_eq!(a.empty_and_largest().0, 0);
        assert_eq!(a.blocks(), 0);
    }

    #[test]
    fn auto_block_scales_with_vram() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(super::auto_block_bytes(0), 256 * MIB);
        assert_eq!(super::auto_block_bytes(6 * GIB), 32 * MIB);
        assert_eq!(super::auto_block_bytes(8 * GIB), 32 * MIB);
        assert_eq!(super::auto_block_bytes(10 * GIB), 64 * MIB);
        assert_eq!(super::auto_block_bytes(12 * GIB), 128 * MIB);
        assert_eq!(super::auto_block_bytes(16 * GIB), 128 * MIB);
        assert_eq!(super::auto_block_bytes(24 * GIB), 256 * MIB);
    }

    #[test]
    fn streamed_block_bytes_scales_and_respects_max_alloc_ceiling() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(super::streamed_block_bytes(16 * GIB, 0, 4096), 64 * MIB);
        assert_eq!(super::streamed_block_bytes(8 * GIB, 0, 4096), 32 * MIB);
        // Reaching 25% of maxMemoryAllocationCount falls back to target block size (128 MiB on 16 GiB).
        assert_eq!(super::streamed_block_bytes(16 * GIB, 1024, 4096), 128 * MIB);
    }

    #[test]
    fn reclaim_empty_frees_streamed_blocks_independently_of_target_blocks() {
        use ash::vk::Handle;
        const MIB: u64 = 1 << 20;
        let mut a = Arena::default();
        let m_tgt = vk::DeviceMemory::from_raw(201);
        let m_str1 = vk::DeviceMemory::from_raw(202);
        let m_str2 = vk::DeviceMemory::from_raw(203);
        let m_str3 = vk::DeviceMemory::from_raw(204);
        a.push_block(m_tgt, 0, true, 256 * MIB, 1);
        a.push_block(m_str1, 0, false, 64 * MIB, 1);
        a.push_block(m_str2, 0, false, 64 * MIB, 1);
        a.push_block(m_str3, 0, false, 64 * MIB, 1);
        a.last_new_block.insert((0, false), std::time::Instant::now() - std::time::Duration::from_secs(5));
        // Hold one live target allocation in m_tgt and one temporary streamed allocation in m_str1.
        let _tgt_off = a.blocks[0].take_piece(4096, 1).unwrap();
        let str_off = a.blocks[1].take_piece(4096, 1).unwrap();
        a.free((1usize, str_off, 4096u64));
        // All 3 streamed blocks are now empty; outside burst, 1 spare (64 MiB) is kept and 2 are reclaimed,
        // while m_tgt (pinned by target allocation) stays untouched.
        let mut freed = Vec::new();
        assert_eq!(a.reclaim_empty_with(10, false, |_| true, |m| freed.push(m)), 2);
        assert_eq!(freed, vec![m_str2, m_str3]);
        assert_ne!(a.blocks[0].memory, vk::DeviceMemory::null());
    }

    #[test]
    fn adopted_maker_block_keeps_post_alloc_ready_serial() {
        use ash::vk::Handle;
        let (ask_tx, _ask_rx) = std::sync::mpsc::channel();
        let (done_tx, made_rx) = std::sync::mpsc::channel();
        let mut a = Arena { maker: Some(Maker { ask: ask_tx, made: made_rx, thread: None }), ..Default::default() };
        let blk = block();
        let req = vk::MemoryRequirements { size: 4096, alignment: 256, memory_type_bits: u32::MAX };

        // Block completed at post-alloc serial 5, adopted when done == 10 and next == 20: immediately ready.
        let m_ready = vk::DeviceMemory::from_raw(301);
        done_tx.send((0, true, blk, Some(m_ready), 5)).unwrap();
        a.pending.push((0, true));
        assert!(matches!(a.alloc_with(None, 0, true, true, false, req, 10, 20), Got::Piece(m, 0, _) if m == m_ready));

        // Fill block 0 completely so the next alloc falls back to the unready block stamped ready = 15 < next = 20,
        // returning non-blocking FreshPiece(..., 15) instead of stalling on Wait(15).
        let rest = a.blocks[0].largest();
        a.blocks[0].take_piece(rest, 1).unwrap();
        let m_wait = vk::DeviceMemory::from_raw(302);
        done_tx.send((0, true, blk, Some(m_wait), 15)).unwrap();
        a.pending.push((0, true));
        assert!(matches!(a.alloc_with(None, 0, true, true, false, req, 10, 20), Got::FreshPiece(m, 0, _, 15) if m == m_wait));

        // Ready block (b.ready <= done) must always take priority over unready blocks when both fit.
        let m_ready2 = vk::DeviceMemory::from_raw(303);
        a.push_block(m_ready2, 0, true, blk, 8);
        assert!(matches!(a.alloc_with(None, 0, true, true, false, req, 10, 20), Got::Piece(m, 0, _) if m == m_ready2));
    }

    #[test]
    fn dual_timeline_ring_waits_for_async_completion() {
        let mut r = Ring::new(1024);
        assert_eq!(r.alloc(512, 10), Some(0));
        assert_eq!(r.alloc(256, 11), Some(512));
        r.retag_async(10, 3);
        assert_eq!(r.oldest_dual(), Some((0, 3)));

        // Even if main timeline far exceeds 10, async piece 0 cannot retire until async_done >= 3.
        r.retire_dual(100, 2);
        assert_eq!(r.oldest_dual(), Some((0, 3)));

        r.retire_dual(100, 3);
        assert_eq!(r.oldest_dual(), None);
    }

    #[test]
    fn streamed_block_bytes_uses_16mb_tier_for_6gb_or_less() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(streamed_block_bytes(4 * GIB, 0, 4096), 16 * MIB);
        assert_eq!(streamed_block_bytes(6 * GIB, 0, 4096), 16 * MIB);
        assert_eq!(streamed_block_bytes(8 * GIB, 0, 4096), 32 * MIB);
        assert_eq!(streamed_block_bytes(16 * GIB, 0, 4096), 64 * MIB);
    }

    #[test]
    fn gtt_spares_stay_at_one_under_vram_pressure_and_ready_fit_detects_holes() {
        use ash::vk::Handle;
        const MIB: u64 = 1 << 20;
        let mut a = Arena::default();
        // ty 0 = VRAM, ty 1 = GTT
        a.push_block(vk::DeviceMemory::from_raw(401), 0, false, 64 * MIB, 1);
        a.push_block(vk::DeviceMemory::from_raw(402), 1, false, 64 * MIB, 1);
        a.push_block(vk::DeviceMemory::from_raw(403), 1, false, 64 * MIB, 1);
        let req = vk::MemoryRequirements { size: 4096, alignment: 256, memory_type_bits: u32::MAX };
        assert!(a.has_ready_fit(0, false, req, 1));
        assert!(!a.has_ready_fit(0, false, req, 0));

        let mut freed = Vec::new();
        assert_eq!(a.reclaim_empty_with(10, true, |ty| ty == 0, |m| freed.push(m)), 2);
        // VRAM block (ty == 0) was freed under high_pressure; 1 GTT block (ty == 1) was kept.
        assert_eq!(a.usage_where(|ty| ty == 0).0, 0);
        assert_eq!(a.usage_where(|ty| ty == 1).0, 1);
    }

    #[test]
    fn hold_new_needs_sync_bind_gates_only_non_target_srvs() {
        use ash::vk::Handle;
        assert!(hold_new_needs_sync_bind(false, false));
        assert!(hold_new_needs_sync_bind(true, true));
        assert!(!hold_new_needs_sync_bind(true, false));

        let mut a = Arena::default();
        let img_ready = vk::Image::from_raw(501);
        let img_unready = vk::Image::from_raw(502);
        a.made(img_ready, 10);
        a.made_unready(img_unready, 10, 12);
        assert_eq!(a.fresh.get(&img_ready), Some(&10));
        assert_eq!(a.fresh_mem.get(&img_ready), None);
        assert_eq!(a.fresh.get(&img_unready), Some(&12));
        assert_eq!(a.fresh_mem.get(&img_unready), Some(&12));
        a.fresh.retain(|_, s| *s > 12);
        a.fresh_mem.retain(|_, s| *s > 12);
        assert!(a.fresh.is_empty() && a.fresh_mem.is_empty());
    }

    #[test]
    fn made_clears_stale_fresh_mem_and_preserves_ready_gating() {
        use ash::vk::Handle;
        let mut a = Arena::default();
        let img = vk::Image::from_raw(601);
        a.made_unready(img, 10, 15);
        assert_eq!(a.fresh.get(&img), Some(&15));
        assert_eq!(a.fresh_mem.get(&img), Some(&15));

        // Reusing the pre-bound pooled VkImage via `made` clears the stale `fresh_mem` entry
        // while still gating descriptor publication behind `draw_serial` = 12.
        a.made(img, 12);
        assert_eq!(a.fresh_mem.get(&img), None);
        assert_eq!(a.fresh.get(&img), Some(&12));
        assert!(a.is_fresh(img));

        a.fresh.retain(|_, s| *s > 12);
        assert!(!a.is_fresh(img));
    }

    #[test]
    fn block_used_minus_pooled_allows_reclaim_once_block_drained() {
        use ash::vk::Handle;
        const MIB: u64 = 1 << 20;
        let mut a = Arena::default();
        let m0 = vk::DeviceMemory::from_raw(701);
        let m1 = vk::DeviceMemory::from_raw(702);
        let m2 = vk::DeviceMemory::from_raw(703);
        a.push_block(m0, 0, false, 64 * MIB, 3);
        a.push_block(m1, 0, false, 64 * MIB, 4);
        a.push_block(m2, 1, true, 128 * MIB, 5);
        a.last_new_block.insert((0, false), std::time::Instant::now() - std::time::Duration::from_secs(5));
        a.last_new_block.insert((1, true), std::time::Instant::now() - std::time::Duration::from_secs(5));

        assert_eq!(a.block_ready(0), Some(3));
        assert_eq!(a.block_ty(0), Some(0));
        assert_eq!(a.block_is_target(0), Some(false));
        assert_eq!(a.block_ready(2), Some(5));
        assert_eq!(a.block_ty(2), Some(1));
        assert_eq!(a.block_is_target(2), Some(true));
        assert_eq!(a.block_ready(99), None);

        // Block 0: 4096 pooled + 4096 live non-pooled (cannot reclaim).
        // Block 1: 8192 pooled only (0 non-pooled).
        // Block 2: 4096 pooled only (0 non-pooled), target pool (max_keep = 1).
        let (off0_p, off1_p, off2_p) = {
            let p0 = a.blocks[0].take_piece(4096, 1).unwrap();
            let _live = a.blocks[0].take_piece(4096, 1).unwrap();
            let p1 = a.blocks[1].take_piece(8192, 1).unwrap();
            let p2 = a.blocks[2].take_piece(4096, 1).unwrap();
            (p0, p1, p2)
        };

        let pooled = |blk: usize| match blk {
            0 => 4096,
            1 => 8192,
            2 => 4096,
            _ => 0,
        };
        // Normal pressure: block 0 has live non-pooled bytes; block 1 <= 2 spares for non-burst
        // VRAM streamed; block 2 <= 1 spare for non-burst target. None returned.
        assert!(a.emptyable_pooled_blocks(pooled, false, |_| true).is_empty());

        // Under high VRAM pressure, both pooled-only blocks (1 and 2) are returned while block 0 stays excluded.
        assert_eq!(a.emptyable_pooled_blocks(pooled, true, |_| true), vec![1, 2]);

        // Even under normal pressure, adding an empty block in pool (1, true) pushes empty + emptyable = 2 > 1
        // once the 2 s burst window has elapsed.
        a.push_block(vk::DeviceMemory::from_raw(704), 1, true, 128 * MIB, 6);
        a.last_new_block.insert((1, true), std::time::Instant::now() - std::time::Duration::from_secs(5));
        assert_eq!(a.emptyable_pooled_blocks(pooled, false, |_| true), vec![2]);

        // Draining block 1 and block 2 returns their used bytes to 0 and lets `reclaim_empty_with` free them.
        a.free((1, off1_p, 8192));
        a.free((2, off2_p, 4096));
        let snap = a.block_used_bytes_snapshot();
        assert_eq!(snap[0], 8192);
        assert_eq!(snap[1], 0);
        assert_eq!(snap[2], 0);
        assert_eq!(off0_p, 0);

        let mut freed = Vec::new();
        assert_eq!(a.reclaim_empty_with(10, true, |_| true, |m| freed.push(m)), 3);
        assert_eq!(freed, vec![m1, m2, vk::DeviceMemory::from_raw(704)]);
        assert_eq!(a.block_ready(1), None);
        assert_eq!(a.block_ty(1), None);
        assert_eq!(a.block_is_target(1), None);
    }

    #[test]
    fn hold_new_gpu_ordered_gating_matches_mem_ready_and_mode() {
        // Ready-BO SRVs (srv=true, is_gpu_target_or_uav=false, mem_ready <= done) satisfy
        // `hold_new_can_gpu_order` and publish frame-1 via `HoldAction::GpuOrdered` (#210).
        assert!(hold_new_can_gpu_order(true, true, 0, 100));
        assert!(hold_new_can_gpu_order(true, true, 100, 100));
        assert!(!hold_new_needs_sync_bind(true, false));
        // Unready-BO SRVs (mem_ready > done) fail BOTH `hold_new_can_gpu_order` and
        // `hold_new_needs_sync_bind`, so they hold without calling `wait_fresh` (O5 / O12).
        assert!(!hold_new_can_gpu_order(true, true, 101, 100));
        // Unready stateful target/UAVs still gate into `wait_fresh`.
        assert!(hold_new_needs_sync_bind(true, true));
        assert!(hold_new_needs_sync_bind(false, false));
        // Non-live or non-direct paths never GPU-order.
        assert!(!hold_new_can_gpu_order(false, true, 0, 100));
        assert!(!hold_new_can_gpu_order(true, false, 0, 100));
    }

    #[test]
    fn most_occupied_packing_and_sparsest_streamed_vram_block_selection() {
        use ash::vk::Handle;
        const MIB: u64 = 1 << 20;
        let mut a = Arena::default();
        let m_sparse = vk::DeviceMemory::from_raw(801);
        let m_dense = vk::DeviceMemory::from_raw(802);
        let m_empty = vk::DeviceMemory::from_raw(803);
        a.push_block(m_sparse, 0, false, 64 * MIB, 1);
        a.push_block(m_dense, 0, false, 64 * MIB, 1);
        a.push_block(m_empty, 0, false, 64 * MIB, 1);
        // Block 0: 4 MiB occupied (sparse); Block 1: 48 MiB occupied (dense); Block 2: 0 MiB occupied (empty).
        a.blocks[0].take_piece(4 * MIB, 1).unwrap();
        a.blocks[1].take_piece(48 * MIB, 1).unwrap();

        let req = vk::MemoryRequirements { size: 2 * MIB, alignment: 65536, memory_type_bits: 1 };
        // `take_ready` must pack into `m_dense` (block 1) rather than refilling `m_sparse` (block 0) or `m_empty` (block 2)!
        let (_, _, piece) = Arena::take_ready(&mut a.blocks, 0, false, req, 10).unwrap();
        assert_eq!(piece.0, 1);

        // `sparsest_streamed_vram_block` picks block 0 (4 MiB <= 16 MiB) because block 1 holds 14 MiB >= 8 MiB free!
        assert_eq!(a.sparsest_streamed_vram_block(10, |_| true, |_| 0), Some(0));
        // `alloc_existing_excluding(..., 0)` packs into block 1 without touching `m_empty` (block 2)!
        let (_, _, dst_piece) = a.alloc_existing_excluding(0, false, req, 10, 0).unwrap();
        assert_eq!(dst_piece.0, 1);

        // Two partially-occupied VRAM blocks (block 0: ~60 MiB free, block 1: ~12 MiB free -> 72 MiB >= 64 MiB
        // and largest hole 60 MiB >= 16 MiB) make the 100%-empty VRAM spare block (`m_empty`) redundant even
        // when `high_pressure` is false!
        let mut freed = Vec::new();
        assert_eq!(a.reclaim_empty_with(10, false, |ty| ty == 0, |m| freed.push(m)), 1);
        assert_eq!(freed, vec![m_empty]);
    }

    use ash::vk::Handle as _;
    const MIB: u64 = 1 << 20;

    /// The pre-`#273` placement: the first free range by address that holds the piece. Returns `(offset, gap)`.
    fn first_fit_273(free: &mut BTreeMap<u64, u64>, size: u64, align: u64) -> Option<(u64, u64)> {
        let (s, l, at) = free.iter().find_map(|(&s, &l)| {
            let at = s.next_multiple_of(align);
            (at + size <= s + l).then_some((s, l, at))
        })?;
        free.remove(&s);
        if at > s {
            free.insert(s, at - s);
        }
        if at + size < s + l {
            free.insert(at + size, s + l - at - size);
        }
        Some((at, at - s))
    }

    fn lcg_273(x: &mut u64) -> u64 {
        *x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *x >> 33
    }

    /// The padding counters on a hand-checked stream: requested bytes, gaps, padded takes, classes.
    #[test]
    fn padding_counters_follow_a_synthetic_stream_273() {
        let mut a = Arena::default();
        a.push_block(vk::DeviceMemory::from_raw(1), 0, true, MIB, 1);
        let b = &mut a.blocks[0];
        assert_eq!(b.take_piece(4096, 4096), Some(0)); // no gap
        assert_eq!(b.take_piece(65536, 65536), Some(65536)); // 61440 gap (4096..65536)
        assert_eq!(b.take_piece(8192, 4096), Some(4096)); // fills the hole, no gap
        assert_eq!(b.take_piece(256, 256), Some(12288)); // no gap
        let r = a.pad_report();
        let s = r.stats;
        assert_eq!(
            (s.takes, s.requested, s.gap, s.padded_takes, s.max_gap),
            (4, 4096 + 65536 + 8192 + 256, 61440, 1, 61440)
        );
        assert_eq!(s.class_takes, [1, 2, 1, 0]);
        assert_eq!(s.class_gap, [0, 0, 61440, 0]);
        assert_eq!((r.dust_ranges, r.dust_bytes), (0, 0));
        // The gap stayed free: only the pieces left `free_bytes`.
        assert_eq!(a.blocks[0].free_bytes, MIB - s.requested);
        assert_eq!(
            a.blocks[0].free.values().sum::<u64>(),
            a.blocks[0].free_bytes
        );
        assert!(r.line().contains("4 takes") && r.line().contains("alignment gaps 60 KB"));
    }

    /// A gap too short for any piece is dust, counted from the free ranges now, and it survives `free`.
    #[test]
    fn padding_dust_is_the_free_ranges_below_4_kib_273() {
        let mut a = Arena::default();
        a.push_block(vk::DeviceMemory::from_raw(1), 0, true, MIB, 1);
        let b = &mut a.blocks[0];
        assert_eq!(b.take_piece(256, 256), Some(0));
        assert_eq!(b.take_piece(4096, 4096), Some(4096)); // gap 256..4096 = 3840 B
        let r = a.pad_report();
        assert_eq!((r.stats.gap, r.dust_ranges, r.dust_bytes), (3840, 1, 3840));
        // Freeing the 4 KiB piece joins the hole with it and the rest of the block: dust is a live measure.
        a.free((0, 4096, 4096));
        assert_eq!(a.pad_report().dust_ranges, 0);
        a.free((0, 0, 256));
        let r = a.pad_report();
        assert_eq!(
            (r.dust_ranges, r.stats.takes, r.stats.gap),
            (0, 2, 3840),
            "counters are cumulative"
        );
        assert_eq!(a.blocks[0].free.get(&0), Some(&MIB));
    }

    /// The least padded fit wins over the first one by address, and the first fit's own answer is never worse.
    #[test]
    fn padding_prefers_the_gap_free_fit_over_the_first_fit_273() {
        let free0 = BTreeMap::from([(4096u64, 200_000u64), (262_144, 100_000)]);
        let (mut old, mut new) = (free0.clone(), free0);
        assert_eq!(first_fit_273(&mut old, 65536, 65536), Some((65536, 61440)));
        assert_eq!(
            take_fit(&mut new, &mut None, 65536, 65536),
            Some((262_144, 0))
        );
        // Nothing but gapped fits: the smaller gap, the lower address on a tie.
        let mut f = BTreeMap::from([
            (1000u64, 100_000u64),
            (70_000, 100_000),
            (196_608 + 1, 100_000),
        ]);
        let (off, gap) = take_fit(&mut f, &mut None, 4096, 4096).unwrap();
        assert_eq!((off, gap), (4096, 3096));
        // The padding goes back as a hole; the remainder after the piece too.
        assert_eq!(f.get(&1000), Some(&3096));
        assert_eq!(f.get(&(4096 + 4096)), Some(&(100_000 - 3096 - 4096)));
    }

    /// The scan weighs exactly `FIT_CANDIDATES` fits: the least padded of them wins even when a gap-free fit
    /// lies one range further, and a gap-free fit among them is taken (`#273`).
    #[test]
    fn padding_weighs_at_most_fit_candidates_fits_273() {
        // Fits whose gap shrinks with the address, then a gap-free one as fit number `FIT_CANDIDATES + 1`.
        let gapped = |n: u64| {
            (0..n)
                .map(|i| (i * MIB + 16 * (i + 1), 65536))
                .collect::<BTreeMap<u64, u64>>()
        };
        let k = FIT_CANDIDATES as u64;
        let mut f = gapped(k);
        f.insert(k * MIB, 65536);
        let last = (k - 1) * MIB;
        assert_eq!(
            take_fit(&mut f, &mut None, 4096, 4096),
            Some((last + 4096, 4096 - 16 * k)),
            "the 17th fit is not weighed"
        );
        // The gap-free fit as the last weighed candidate wins.
        let mut f = gapped(k - 1);
        f.insert(last, 65536);
        assert_eq!(take_fit(&mut f, &mut None, 4096, 4096), Some((last, 0)));
    }

    /// Property: over random free lists, sizes and power-of-two alignments, `take_fit` answers exactly when
    /// the first fit does, never pads more than it, hands out an aligned piece inside one free range,
    /// removes only that piece, and keeps the counted lengths and joins consistent.
    #[test]
    fn padding_never_breaks_alignment_or_overlap_273() {
        for seed in 1..=64u64 {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut f = BTreeMap::from([(0u64, 4 * MIB)]);
            let mut z = BTreeMap::from([(4 * MIB, 1u32)]);
            let mut held: Vec<(u64, u64)> = Vec::new();
            for _ in 0..2000 {
                if lcg_273(&mut x) % 100 < 55 || held.is_empty() {
                    let size = 1 + lcg_273(&mut x) % 200_000;
                    let align = 1u64 << (lcg_273(&mut x) % 17);
                    let before = f.clone();
                    let sum_before: u64 = before.values().sum();
                    let mut probe = before.clone();
                    let want = first_fit_273(&mut probe, size, align);
                    let got = take_fit(&mut f, &mut Some(&mut z), size, align);
                    assert_eq!(
                        got.is_some(),
                        want.is_some(),
                        "same answer as the first fit (seed {seed})"
                    );
                    if let (Some((at, gap)), Some((_, first_gap))) = (got, want) {
                        assert_eq!(at % align, 0, "aligned (seed {seed})");
                        assert!(gap <= first_gap, "never more padding than the first fit");
                        let (&s, &l) = before.range(..=at).next_back().unwrap();
                        assert!(s <= at && at + size <= s + l, "inside one free range");
                        assert_eq!(at - s, gap, "gap is the distance from the range start");
                        assert_eq!(
                            f.values().sum::<u64>(),
                            sum_before - size,
                            "only the piece left `free`"
                        );
                        assert!(
                            held.iter().all(|&(h, hs)| at + size <= h || h + hs <= at),
                            "no overlap with a held piece"
                        );
                        held.push((at, size));
                    }
                } else {
                    let (at, size) = held.swap_remove((lcg_273(&mut x) as usize) % held.len());
                    give_counted(&mut f, &mut Some(&mut z), at, size);
                }
                let mut want = BTreeMap::new();
                for &l in f.values() {
                    *want.entry(l).or_insert(0u32) += 1;
                }
                assert_eq!(z, want, "counted lengths (seed {seed})");
                let mut prev_end = None;
                for (&s, &l) in &f {
                    assert!(
                        prev_end.is_none_or(|e| s > e),
                        "free ranges disjoint and joined"
                    );
                    prev_end = Some(s + l);
                }
            }
        }
    }

    /// The piece is exactly what the driver asked (no rounding of the arena's own), counters survive `free` and
    /// the block being freed, and a freed piece is handed out again at the same aligned place.
    #[test]
    fn padding_pieces_are_the_driver_size_and_counters_outlive_the_block_273() {
        let mut a = Arena::default();
        a.push_block(vk::DeviceMemory::from_raw(7), 0, true, MIB, 1);
        let req = vk::MemoryRequirements {
            size: 4096 + 256,
            alignment: 4096,
            memory_type_bits: 1,
        };
        let (_, off0, p0) = Arena::take_ready(&mut a.blocks, 0, true, req, 1).unwrap();
        let (_, off1, p1) = Arena::take_ready(&mut a.blocks, 0, true, req, 1).unwrap();
        assert_eq!(
            (p0.2, p1.2),
            (req.size, req.size),
            "piece length is req.size"
        );
        assert_eq!(
            (off0, off1),
            (0, 8192),
            "the second piece pays 3840 B of alignment"
        );
        assert_eq!(
            (a.pad_report().stats.gap, a.pad_report().dust_ranges),
            (3840, 1)
        );
        a.free(p0);
        a.free(p1);
        assert_eq!(a.blocks[0].free.get(&0), Some(&MIB));
        let (_, again, _) = Arena::take_ready(&mut a.blocks, 0, true, req, 1).unwrap();
        assert_eq!(
            again, 0,
            "freed and joined ranges are reused from their start"
        );
        a.free((0, again, req.size));
        // VRAM block under pressure keeps no spare: the empty block is freed and its counters fold away.
        let mut freed = 0;
        assert_eq!(a.reclaim_empty_with(10, true, |_| true, |_| freed += 1), 1);
        assert_eq!(freed, 1);
        let r = a.pad_report();
        assert_eq!(
            (r.stats.takes, r.stats.gap, r.stats.requested),
            (3, 3840, 3 * req.size),
            "totals fold into pad_retired"
        );
        assert_eq!((r.dust_ranges, r.dust_bytes), (0, 0));
    }

    /// Representative synthetic small-texture mix (no title data: sizes and alignments drawn from our own
    /// generator): 15% 256 B-aligned 256 B-4 KiB pieces, 50% 4 KiB-aligned 4-60 KiB pieces, 35% 64 KiB-aligned
    /// 64 KiB-1 MiB pieces, churned in one 64 MiB block at <= 75% occupancy. Counts the padding emitted.
    fn padding_mix_273(
        mut place: impl FnMut(&mut BTreeMap<u64, u64>, u64, u64) -> Option<(u64, u64)>,
    ) -> (PadStats, u64, u64) {
        let blk = 64 * MIB;
        let mut free = BTreeMap::from([(0u64, blk)]);
        let (mut held, mut x, mut live) = (Vec::<(u64, u64)>::new(), 0x1234_5678u64, 0u64);
        let mut st = PadStats::default();
        for _ in 0..200_000 {
            let allocate = lcg_273(&mut x) % 100 < 50 && live < blk * 3 / 4;
            if allocate || held.is_empty() {
                let k = lcg_273(&mut x) % 100;
                let (size, align) = if k < 15 {
                    (256 * (1 + lcg_273(&mut x) % 16), 256)
                } else if k < 65 {
                    (4096 * (1 + lcg_273(&mut x) % 15), 4096)
                } else {
                    (65536 * (1 + lcg_273(&mut x) % 16), 65536)
                };
                if let Some((at, gap)) = place(&mut free, size, align) {
                    st.record(size, align, gap);
                    held.push((at, size));
                    live += size;
                }
            } else {
                let (at, size) = held.swap_remove((lcg_273(&mut x) as usize) % held.len());
                give(&mut free, at, size);
                live -= size;
            }
        }
        let dust: Vec<u64> = free.values().copied().filter(|&l| l < DUST_BELOW).collect();
        (st, dust.len() as u64, dust.iter().sum())
    }

    /// The reduction, in numbers: the least padded fit emits a fraction of the first fit's padding on the
    /// same stream, and leaves no more dust.
    #[test]
    fn padding_drops_on_a_small_texture_mix_273() {
        let (old, old_dust, old_dust_b) = padding_mix_273(first_fit_273);
        let (new, new_dust, new_dust_b) = padding_mix_273(|f, s, a| take_fit(f, &mut None, s, a));
        // Same stream, same takes and bytes asked; only where the pieces land differs.
        assert_eq!((old.takes, old.requested), (100_113, 21_187_144_192));
        assert_eq!((new.takes, new.requested), (old.takes, old.requested));
        // 104.5 MiB of alignment padding emitted by the first fit (0.517% of the bytes asked, 7794 padded
        // takes), 11.75 MiB by the least padded fit (0.058%, 423 padded takes): -88.8%.
        assert_eq!((old.gap, old.padded_takes), (109_615_616, 7794));
        assert_eq!((new.gap, new.padded_takes), (12_325_376, 423));
        assert_eq!(new.class_gap, [0, 111_104, 12_214_272, 0]);
        assert!(new.gap * 8 < old.gap, "at least 8x less padding");
        // The dust a block ends with (free ranges < 4 KiB) does not grow.
        assert_eq!((old_dust, old_dust_b), (14, 13_568));
        assert_eq!((new_dust, new_dust_b), (10, 13_568));
    }

    /// The scan is bounded (`#273`): with one early padded fit and thousands of ranges that do not hold the
    /// piece it visits `first fit's index + 1 + FIT_WINDOW` ranges, not the free list; a gap-free fit inside the
    /// window is found, one beyond it is not weighed, and `None` costs the first fit's own full walk.
    #[test]
    fn padding_scan_is_bounded_273() {
        // Range 1000 holds a 4 KiB piece at 4 KiB with a gap of 3096 B; 4000 ranges of 100 B follow, and
        // optionally a 4 KiB-aligned 8 KiB range (a gap-free fit) among them at index `gap_free_at`.
        let pathological = |gap_free_at: Option<u64>| {
            let mut f = BTreeMap::from([(1000u64, 100_000u64)]);
            for i in 0..4000u64 {
                f.insert(1_000_000 + i * 1000, 100);
            }
            if let Some(i) = gap_free_at {
                f.remove(&(1_000_000 + i * 1000));
                f.insert((1_000_000 + i * 1000).next_multiple_of(4096), 8192);
            }
            f
        };
        let mut f = pathological(None);
        assert_eq!(f.len(), 4001);
        let (start, _, gap, visited) = pick_fit(&f, 4096, 4096).unwrap();
        assert_eq!((start, gap), (1000, 3096));
        assert_eq!(
            visited,
            1 + FIT_WINDOW,
            "one padded fit, then the window, not 4001 ranges"
        );
        assert_eq!(
            take_fit(&mut f, &mut None, 4096, 4096),
            Some((4096, 3096)),
            "the piece the first fit takes"
        );

        // A gap-free fit inside the window is weighed and wins ...
        let near = pathological(Some(10));
        let (s, _, gap, visited) = pick_fit(&near, 4096, 4096).unwrap();
        assert_eq!((gap, s % 4096), (0, 0));
        let at = near.keys().position(|&k| k == s).unwrap();
        assert_eq!(visited, at + 1, "a gap-free fit ends the scan at once");
        assert!(visited < 1 + FIT_WINDOW);
        // ... one past it is not, and the cost does not grow with its distance.
        let far = pathological(Some(3000));
        let (s, _, gap, visited) = pick_fit(&far, 4096, 4096).unwrap();
        assert_eq!((s, gap, visited), (1000, 3096, 1 + FIT_WINDOW));

        // No fit: the first fit's own walk of the whole list, nothing more to bound.
        assert_eq!(pick_fit(&pathological(None), 1 << 30, 4096), None);
        let mut none = pathological(None);
        assert_eq!(take_fit(&mut none, &mut None, 1 << 30, 4096), None);
        assert_eq!(none, pathological(None), "no fit changes nothing");

        // Random fragmented free lists: same answer as the first fit, never more padding, bounded visits.
        let mut x = 0xDEAD_BEEFu64;
        for _ in 0..300 {
            let mut f = BTreeMap::new();
            let mut at = 0u64;
            for _ in 0..2000 {
                at += 1 + lcg_273(&mut x) % 20_000;
                let len = 1 + lcg_273(&mut x) % 30_000;
                f.insert(at, len);
                at += len;
            }
            let size = 1 + lcg_273(&mut x) % 60_000;
            let align = 1u64 << (lcg_273(&mut x) % 17);
            let first = f
                .iter()
                .position(|(&s, &l)| s.next_multiple_of(align) + size <= s + l);
            let got = pick_fit(&f, size, align);
            assert_eq!(
                got.is_some(),
                first.is_some(),
                "Some exactly when the first fit is"
            );
            if let (Some((s, _, gap, visited)), Some(i)) = (got, first) {
                assert_eq!((s + gap) % align, 0);
                let (&fs, _) = f.iter().nth(i).unwrap();
                assert!(
                    gap <= fs.next_multiple_of(align) - fs,
                    "never more padding than the first fit"
                );
                assert!(
                    visited <= i + 1 + FIT_WINDOW,
                    "{visited} visits, first fit at {i}"
                );
            }
        }
    }
}
