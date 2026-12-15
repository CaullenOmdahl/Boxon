//! Texture fills: the GPU detile of title memory into an image (runs, staging, buffer-to-image
//! copies) and the upload of contents the CPU detiled.

use crate::{aspect_of, arena, dev, hash_bytes, FillWork, Img, VulkanBackend, GPU_FILLED, GPU_UNFILLED};
use ash::vk;

/// A texture's shape for its detile runs: dimensions, width, height, depth, layers, mips, format, swizzle, first
/// mip, samples: everything `TextureInfo::console_texture` builds the layout from, plus the first level held.
pub(crate) type RunShape = (u32, u32, u32, u32, u32, u32, u32, Option<u32>, u32, u32);

/// How [`VulkanBackend::gpu_fill_prepare`] ended. The two refusals are told apart so that the caller
/// tries again only where that can help (audit A1: one `false` for both, and no caller tried again).
pub(crate) enum Prepared {
    /// The fill's work is in `rec`.
    Yes,
    /// Not on the GPU, whatever its memory holds: no title memory behind it, no contents, a shape
    /// whose runs the pass cannot take (counted where found). Trying again changes nothing.
    Never,
    /// Not now: part of its memory is not umem's at this moment (counted where found). The
    /// backing ranges of the parts that are, for the write matching (`TexWatch::set_dev`). Tried
    /// again later (`TexWatch::refused`).
    NotNow(Vec<(u64, u64)>),
    /// Not now: the fill ring is full and the caller (a refill, `defer`) keeps the texture's last
    /// contents rather than wait for the GPU. Nothing was recorded or allocated for it.
    Busy,
}

/// GPU-written (render target / depth / UAV) XOR-swizzled images are rendered on the host
/// without recorded title-memory contents (`TextureInfo::build` returns `Source::None`).
pub(crate) fn is_host_rendered_xor(flags: u32, source: frame::texture::Source) -> bool {
    flags & 7 != 0
        && matches!(
            source,
            frame::texture::Source::None(w) if w.starts_with("render target or depth")
        )
}

/// A texture's title address and console size (0, 0 when it is not filled from title memory).
pub(crate) fn address_of(info: &frame::texture::TextureInfo) -> u64 {
    match info.source {
        frame::texture::Source::TitleMemory { address, .. } => address,
        _ => 0,
    }
}

pub(crate) fn tiled_of(info: &frame::texture::TextureInfo) -> u64 {
    match info.source {
        frame::texture::Source::TitleMemory { tiled_bytes, .. } => tiled_bytes,
        _ => 0,
    }
}

/// How a partly mapped texture's held levels lie against its unmapped bytes (`pieces`, `ZERO_PIECE` where not
/// mapped): 0 = only levels larger than every level that is there are missing; 1 = a level smaller than one that is
/// there is missing (a hole), 2 = the smallest level (the tail) missing too, 3 = only padding missing, 4 = no layout.
fn partial_shape(info: &frame::texture::TextureInfo, pieces: &[(u64, u64, u64)]) -> usize {
    let Some(levels) = info.level_ranges() else { return 4 };
    let gap = |a: u64, b: u64| pieces.iter().any(|&(s, n, d)| d == ZERO_PIECE && s < b && a < s + n);
    let held: Vec<u32> = info.subresources.iter().map(|s| s.mip).collect();
    let missing: Vec<u32> = held.iter().copied().filter(|&m| levels.get(m as usize).is_some_and(|&(a, b)| gap(a, b))).collect();
    let Some(&smallest_missing) = missing.iter().max() else { return 3 };
    if held.iter().max() == Some(&smallest_missing) {
        return 2;
    }
    // Only the largest: every held level up to the smallest missing one is missing.
    if held.iter().filter(|&&m| m <= smallest_missing).all(|m| missing.contains(m)) { 0 } else { 1 }
}

#[inline]
fn queue_partial_lod_retries(
    view_heaps: &[(u64, u64, u32)],
    img_slots: &crate::HashMap<u64, Vec<u32>>,
    slot_img: &[u64],
    tex_id: Option<u64>,
    uncache: &mut Vec<u64>,
    retry_slots: &mut Vec<u64>,
) {
    if let Some(id) = tex_id
        && let Some(slots) = img_slots.get(&id)
    {
        for &s in slots {
            if slot_img.get(s as usize) == Some(&id)
                && let Some(sa) = crate::slotwrite::slot_addr_of_heaps(view_heaps, s)
            {
                uncache.push(sa);
                retry_slots.push(sa);
            }
        }
    }
}

/// Returns the smallest held mip level whose byte range in `info` is completely free of
/// `ZERO_PIECE` gaps in `pieces`. Returns `None` if `info` has no layout or all levels have gaps.
pub(crate) fn first_mapped_mip(info: &frame::texture::TextureInfo, pieces: &[(u64, u64, u64)]) -> Option<u32> {
    let levels = info.level_ranges()?;
    let gap = |a: u64, b: u64| pieces.iter().any(|&(s, n, d)| d == ZERO_PIECE && s < b && a < s + n);
    info.subresources
        .iter()
        .map(|s| s.mip)
        .filter(|&m| levels.get(m as usize).is_some_and(|&(a, b)| a < b && !gap(a, b)))
        .min()
}

/// The device address marking a piece of a texture that is not mapped (read from the zero buffer).
const ZERO_PIECE: u64 = u64::MAX;

/// Bytes of the zero buffer (card memory, mapped through the BAR, written once): a part of a texture not mapped is
/// read from it in pieces of at most this length.
const ZERO_BYTES: u64 = 16 << 20;

/// Cached `umem` piece, backing, and relative byte-run copy ranges for a texture fill
/// (`gaps == 0` or partial `0 < gaps < tiled_bytes`), invalidated automatically whenever
/// `umem::Memory::map_gen()`, image, address, or `tiled_bytes` changes.
pub(crate) struct CachedFillPlan {
    image: vk::Image,
    address: u64,
    tiled_bytes: u64,
    map_gen: u64,
    gaps: u64,
    partial_shape: usize,
    partial_min_lod: Option<u32>,
    pieces: std::sync::Arc<[(u64, u64, u64)]>,
    backing: std::sync::Arc<[(u64, u64)]>,
    byte_copies_rel: Option<ByteCopiesRel>,
}

/// Relative byte-run copies `(src_buf, src_off, rel_dst_off, size)` cached with a fill plan.
type ByteCopiesRel = std::sync::Arc<[(vk::Buffer, u64, u64, u64)]>;

/// Materializes cached relative byte-run copies `(src_buf, src_off, rel_dst_off, size)` against
/// `lin_off`, avoiding per-refill `umem::locate_span` lookups on cache hits.
#[inline]
fn materialize_byte_copies(rel: &[(vk::Buffer, u64, u64, u64)], lin_off: u64) -> Vec<(vk::Buffer, vk::BufferCopy)> {
    rel.iter()
        .map(|&(buf, src_offset, dst_rel, size)| {
            (buf, vk::BufferCopy { src_offset, dst_offset: lin_off + dst_rel, size })
        })
        .collect()
}

impl CachedFillPlan {
    /// Returns `true` when this cached plan matches the current image, title range, and `umem` mapping generation.
    #[inline]
    fn matches(&self, image: vk::Image, address: u64, tiled_bytes: u64, map_gen: u64) -> bool {
        map_gen != 0 && self.image == image && self.address == address && self.tiled_bytes == tiled_bytes && self.map_gen == map_gen
    }
}

/// Post-`zero_pieces` partial/full plan metadata captured on a cache miss until `finish_fill` computes `backing`.
struct MissPlan {
    pieces: Vec<(u64, u64, u64)>,
    gaps: u64,
    partial_shape: usize,
    partial_min_lod: Option<u32>,
}

/// Returns `true` when a fill with `(map_gen, gaps, tiled_bytes)` is eligible for `CachedFillPlan` caching:
/// both fully-mapped (`gaps == 0`) and partial (`0 < gaps < tiled_bytes`) fills are cached when `map_gen != 0`,
/// while fully-unmapped fills (`gaps >= tiled_bytes` with `tiled_bytes > 0`) are excluded so refills keep returning `NotNow`.
#[inline]
fn should_cache_fill_plan(map_gen: u64, gaps: u64, tiled_bytes: u64) -> bool {
    map_gen != 0 && (gaps == 0 || gaps < tiled_bytes)
}

/// Reconciles `partial_min_lod` for `image` to `new_lod`, returning `true` when the clamped mip changed.
#[inline]
fn reconcile_partial_min_lod_map(map: &mut std::collections::HashMap<vk::Image, u32>, image: vk::Image, new_lod: Option<u32>) -> bool {
    let old_lod = map.get(&image).copied();
    match new_lod {
        Some(m) => {
            map.insert(image, m);
        }
        None => {
            map.remove(&image);
        }
    }
    old_lod != new_lod
}

/// Detile runs by texture shape: the flat list ([`RunSet`]: word runs in a GPU buffer, byte runs),
/// the row-factored table (GPU buffer, runs; VKB_DETILE_ROWS) and the pass that reads it
/// (`detile_rows.comp`), plus per-texture cached fill plans keyed by `umem` mapping generation.
/// Returns `true` when `pieces` form a contiguous 4-byte-aligned `[0, total)` partition within `u32` range.
pub(crate) fn pieces_fit_u32_words(pieces: &[(u64, u64, u64)]) -> bool {
    let mut expect = 0u64;
    !pieces.is_empty()
        && pieces.iter().all(|&(s, n, _)| {
            let ok = s == expect && s % 4 == 0 && s.checked_add(n).is_some_and(|e| e <= u32::MAX as u64);
            expect = s.saturating_add(n);
            ok
        })
}

/// Encodes `(start, len, dev_addr)` pieces as `[count, 0, (start, end, lo, hi)...]` for `detile_rows_multi.comp`.
pub(crate) fn encode_piece_table(pieces: &[(u64, u64, u64)], out: &mut Vec<u32>) {
    out.clear();
    out.reserve(2 + pieces.len() * 4);
    out.push(pieces.len() as u32);
    out.push(0);
    for &(s, n, d) in pieces {
        out.extend_from_slice(&[s as u32, (s + n) as u32, d as u32, (d >> 32) as u32]);
    }
}

/// For sorted disjoint word runs, clips edge runs straddling `[start, end)` into `clipped` (relative
/// to `start`) and returns `(i0, i1)` interior unclipped runs that can be dispatched directly from `set.buf`.
pub(crate) fn split_disjoint_piece_runs(runs: &[[u64; 3]], start: u64, end: u64, clipped: &mut Vec<u32>) -> (usize, usize) {
    clipped.clear();
    let mut i0 = runs.partition_point(|r| r[0] + r[2] <= start);
    let mut i1 = runs.partition_point(|r| r[0] < end);
    if i0 >= i1 {
        return (0, 0);
    }
    let mut push_clipped = |r: [u64; 3]| {
        let (t0, t1) = (r[0].max(start), (r[0] + r[2]).min(end));
        if t0 < t1 {
            clipped.extend([(t0 - start) as u32, (r[1] + (t0 - r[0])) as u32, (t1 - t0) as u32]);
        }
    };
    let first = runs[i0];
    if first[0] < start || first[0] + first[2] > end {
        push_clipped(first);
        i0 += 1;
    }
    if i0 < i1 {
        let last = runs[i1 - 1];
        if last[0] + last[2] > end {
            push_clipped(last);
            i1 -= 1;
        }
    }
    (i0, i1)
}

#[derive(Default)]
pub(crate) struct RunCaches {
    pub(crate) flat: crate::fx::HashMap<RunShape, Option<RunSet>>,
    /// Row tables: (device address, runs).
    pub(crate) rows: crate::fx::HashMap<RunShape, Option<(u64, u32)>>,
    pub(crate) rows_pipe: vk::Pipeline,
    /// Multi-piece row-factored detile pipeline (`detile_rows_multi.comp`, #199).
    pub(crate) rows_multi_pipe: vk::Pipeline,
    pub(crate) plan_cache: crate::fx::HashMap<u64, std::sync::Arc<CachedFillPlan>>,
    /// Reusable host staging scratch for per-piece run words or multi-piece tables (#199).
    words_scratch: Vec<u32>,
    /// The host-visible memory the tables live in, kept for the session as the tables are
    /// (`table_bytes`): blocks the tables are cut from, and tables with a buffer of their own.
    tables: Vec<dev::Buf>,
    /// Bytes used of the last block (`TABLE_BLOCK`).
    used: u64,
}

impl RunCaches {
    /// Looks up a cached fill plan for `tex_id` matching `(image, address, tiled_bytes, map_gen)`.
    #[inline]
    pub(crate) fn lookup_plan(&self, tex_id: Option<u64>, image: vk::Image, address: u64, tiled_bytes: u64, map_gen: u64) -> Option<std::sync::Arc<CachedFillPlan>> {
        tex_id
            .filter(|_| map_gen != 0)
            .and_then(|id| self.plan_cache.get(&id))
            .filter(|c| c.matches(image, address, tiled_bytes, map_gen))
            .map(std::sync::Arc::clone)
    }
}

/// Bytes of one block of detile tables. Every texture shape's detile table (row table or flat runs, a few KB,
/// kept for the session) was a buffer with a memory allocation of its own, made on the renderer at the shape's
/// first fill: a kernel allocation that waits for the VM's lock, which the bind sender holds through its sparse
/// binds in the stream-in ("tex: detile runs" up to 40 ms in one Execute, image-create r2). Tables are cut from
/// blocks of this size made once (as `arena.rs` cuts images from blocks); a table larger than a block keeps a
/// buffer of its own. It was the A/B switch `VKB_RUNTABLE_ARENA`, removed in the merge (rule 28; image-create
/// ABBA: detile runs 8-9 against 71-74 ms per 45 s of stream-in).
const TABLE_BLOCK: u64 = 4 << 20;

impl VulkanBackend {
    /// Ensures the shared zero buffer (`fill_zeros`) used by partial texture fills exists, returning its device address.
    fn ensure_fill_zeros(&mut self) -> Result<u64, String> {
        if self.res.fill_zeros.is_none() {
            let b = self.d.buffer_bar(ZERO_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC)?;
            // SAFETY: the buffer's own mapping, ZERO_BYTES long; no GPU work reads it yet.
            unsafe { std::ptr::write_bytes(b.ptr, 0, ZERO_BYTES as usize) };
            self.res.fill_zeros = Some(b);
        }
        Ok(self.res.fill_zeros.as_ref().map_or(0, |b| b.addr))
    }

    /// Reconciles `self.life.partial_min_lod` for `image` and bumps `tex_epoch` + queues slot retries when changed.
    fn reconcile_partial_min_lod(&mut self, image: vk::Image, tex_id: Option<u64>, new_lod: Option<u32>) {
        // INVARIANT (#77, #78, #79): Whenever `partial_min_lod` changes (cached or uncached),
        // uncache + retry live slots showing `tex_id` via multi-heap `slot_addr_of_heaps`.
        if reconcile_partial_min_lod_map(&mut self.res.life.partial_min_lod, image, new_lod) {
            self.bump_tex_epoch();
            queue_partial_lod_retries(&self.desc.view_heaps, &self.res.img_slots, &self.res.slot_img, tex_id, &mut self.desc.uncache, &mut self.desc.retry_slots);
        }
    }

    /// `pieces` with the parts not mapped (`ZERO_PIECE`) as pieces of the zero buffer, at most `ZERO_BYTES` each
    /// (every one reads the buffer from its start), made at the first partial fill.
    fn zero_pieces(&mut self, pieces: Vec<(u64, u64, u64)>) -> Result<Vec<(u64, u64, u64)>, String> {
        let z = self.ensure_fill_zeros()?;
        let mut out = Vec::with_capacity(pieces.len());
        for (s, n, d) in pieces {
            if d != ZERO_PIECE {
                out.push((s, n, d));
                continue;
            }
            let mut at = 0;
            while at < n {
                let len = (n - at).min(ZERO_BYTES);
                out.push((s + at, len, z));
                at += len;
            }
        }
        Ok(out)
    }

    /// Records a deferred speculative first fill as `GPU_UNFILLED` so `make_image` clears it to 0
    /// and `refresh_dirty` (or `used_now`) fills it later.
    fn defer_first_fill(&mut self, id: u64, img: &Img, k: frame::texture::TexKey, info: &frame::texture::TextureInfo) {
        self.res.fill_info.insert(id, std::sync::Arc::new(info.clone()));
        self.watch_texture(id, img, info, vec![]);
        self.res.tex_keys.insert(id, (k, GPU_UNFILLED));
        self.res.texw.dirty.insert(id);
    }

    /// Fills the image from the replayer's texture contents (host.bin or detiled title memory),
    /// falling back to the host.bin record for objects the replayer did not note.
    pub(crate) fn upload(&mut self, id: u64, img: &Img, key: Option<frame::texture::TexKey>) -> Result<(), String> {
        if self.cfg.skip_upload.contains(&id) {
            return Ok(());
        }
        if let (Some(k), Some(p)) = (key, self.res.tex.as_mut()) {
            let t0 = crate::tick::Tick::now();
            let got = p(&k);
            self.pf("replay: texture provider (detile/host.bin)", t0);
            match got {
                Some((info, Some(data))) => {
                    if self.live {
                        self.count_tiling(&info);
                    }
                    if self.live && matches!(info.source, frame::texture::Source::TitleMemory { .. }) {
                        self.res.tex_keys.insert(id, (k, hash_bytes(&data)));
                        self.watch_texture(id, img, &info, vec![]);
                    }
                    return self.upload_info(img, &info, &data, true);
                }
                Some((mut info, None)) if self.live && matches!(info.source, frame::texture::Source::TitleMemory { .. }) => {
                    // A retry of a first fill refused before (`refresh_dirty`, the texture is watched
                    // already) is the same texture: not counted again by tiling or as one without
                    // contents.
                    let again = self.res.texw.watched(id);
                    if !again {
                        self.count_tiling(&info);
                    }
                    // Only the levels the title holds (`held_from`) and the image actually allocates (`img.base`);
                    // the ones below stay clear, no view reads them until one that starts lower fills them (`hold_lower`).
                    let min_from = self.res.held_from.get(&id).copied().unwrap_or(0).max(if img.desc.flags & 7 == 0 {
                        img.base.max(crate::config_overlay::mip_drop())
                    } else {
                        0
                    });
                    let from = info.hold_from(min_from);
                    let forced = self.res.texw.forced.remove(&id);
                    let speculative = self.live && self.desc.index_slots && !forced && !self.res.images.contains_key(&id) && img.desc.flags & 7 == 0;
                    if speculative && (again || self.res.texw.refresh_over_budget(self.res.frame_no, 0)) {
                        self.defer_first_fill(id, img, k, &info);
                        return Ok(());
                    }
                    let t_fill = crate::tick::Tick::now();
                    if from > img.base {
                        self.flush_pending_img_barriers()?;
                        let (image, fmt, opt_layout) = (img.image, img.fmt, img.opt_layout);
                        let range = vk::ImageSubresourceRange::default().aspect_mask(aspect_of(fmt, true)).level_count((from - img.base).min(img.mips)).layer_count(vk::REMAINING_ARRAY_LAYERS);
                        self.record_setup(crate::gpuprof::SETUP_OTHER, |d, cb| unsafe {
                            if opt_layout {
                                let to_dst = crate::optlayout::to_transfer_dst(image, false);
                                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_dst)));
                            }
                            d.dev.cmd_clear_color_image(cb, image, crate::optlayout::transfer_dst_layout(opt_layout), &vk::ClearColorValue::default(), &[range]);
                            if opt_layout {
                                let to_rest = crate::optlayout::from_transfer_dst(image);
                                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest)));
                            }
                        })?;
                    }
                    let mut temps = vec![];
                    let mut rec = vec![];
                    let ts = crate::tick::Tick::now();
                    let prepared = self.gpu_fill_prepare(img, &info, Some(id), &mut temps, &mut rec, speculative, false)?;
                    self.pf("fill:  of which gpu_fill_prepare (first fills)", ts);
                    if !matches!(prepared, Prepared::Yes) {
                        for t in temps {
                            self.d.free_buf(t);
                        }
                        if matches!(prepared, Prepared::Busy) && speculative {
                            self.defer_first_fill(id, img, k, &info);
                            return Ok(());
                        }
                        let d = img.desc;
                        let what = if again { "texture still without contents at a retry of its first fill" } else { "texture without contents (title memory unreadable or unchanged)" };
                        self.note(what, || format!("{id:#x}: {}x{} fmt {} {:?}", d.width, d.height, d.format, info.source));
                        // Not now (part of its memory is not there yet): watched all the same and tried
                        // again (`refresh_dirty`), over the parts umem holds; without contents until then.
                        if let Prepared::NotNow(held) = prepared {
                            if self.res.texw.watched(id) {
                                self.res.texw.set_dev(id, held);
                            } else {
                                self.watch_texture(id, img, &info, held);
                            }
                            if self.res.texw.refused(id) != 0 {
                                self.res.tex_keys.insert(id, (k, GPU_UNFILLED));
                                self.res.texw.stale_mark(id, crate::texwatch::Stale::Empty);
                            }
                        }
                        return Ok(());
                    }
                    let pieces = rec[0].pieces.to_vec();
                    let partial = rec[0].partial;
                    let ts = crate::tick::Tick::now();
                    let r = self.gpu_fill_submit(rec);
                    for t in temps {
                        self.release_temp(t);
                    }
                    self.pf("fill:  of which submit into the setup work (incl. its flushes)", ts);
                    r?;
                    let ts = crate::tick::Tick::now();
                    self.res.tex_keys.insert(id, (k, GPU_FILLED));
                    self.res.fill_info.insert(id, std::sync::Arc::new(info.clone()));
                    self.watch_texture(id, img, &info, pieces);
                    if !self.res.texw.in_refresh {
                        self.res.texw.refresh_record(self.res.frame_no, t_fill.elapsed().as_micros() as u64, info.contents_bytes);
                    }
                    if partial {
                        // Zeros where its memory is not mapped yet: read again as pages come (`TexWatch::partial`).
                        let held = self.tm.as_ref().map_or(0, |t| t.backing_held(address_of(&info), tiled_of(&info)).iter().map(|r| r.1).sum());
                        let named = self.res.naming.contains_key(&id);
                        self.res.texw.partial(id, held, named);
                    }
                    self.pf("fill:  of which keys, fill info, watch_texture", ts);
                    return Ok(());
                }
                Some((info, None)) => {
                    if self.live {
                        self.count_tiling(&info);
                    }
                    if is_host_rendered_xor(img.desc.flags, info.source) {
                        return Ok(());
                    }
                    let why = match info.source {
                        frame::texture::Source::None(w) => w.split(':').next().unwrap_or(w).to_string(),
                        frame::texture::Source::TitleMemory { .. } => "title memory unreadable or unchanged".into(),
                        frame::texture::Source::HostBin { .. } => "host.bin".into(),
                    };
                    let d = img.desc;
                    self.note(&format!("texture without contents ({why})"), || format!("{id:#x}: {}x{} fmt {} {:?}", d.width, d.height, d.format, info.source));
                    return Ok(());
                }
                None => {}
            }
        }
        self.flush_pending_img_barriers()?;
        self.upload_host(id, img)
    }

    /// Whether `id` has contents filled from title memory (a key, and not one whose first fill is
    /// still owed, `GPU_UNFILLED`).
    pub(crate) fn tex_filled(&self, id: u64) -> bool {
        self.res.tex_keys.get(&id).is_some_and(|&(_, h)| h != GPU_UNFILLED)
    }

    /// Live: counts a texture by its console tiling (`tex_tiling`).
    pub(crate) fn count_tiling(&mut self, info: &frame::texture::TextureInfo) {
        use frame::texture::Tiling;
        let i = match info.tiling {
            Tiling::Linear => 0, Tiling::Swizzled(_) => 1,
            Tiling::Xor(_) if matches!(info.source, frame::texture::Source::TitleMemory { .. }) => 4,
            Tiling::Xor(_) => 2,
            Tiling::Unknown(_) => 3,
        };
        self.res.tex_tiling[i] += 1;
    }

    /// Compiles a prebuilt compute SPIR-V blob with `layout`.
    fn make_compute_spv(&self, spv: &[u8], layout: vk::PipelineLayout) -> Result<vk::Pipeline, String> {
        let code: Vec<u32> = spv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        unsafe {
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(layout);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string());
            self.d.dev.destroy_shader_module(m, None);
            Ok(p?[0])
        }
    }

    /// The row-factored detile pipeline, with the flat pass's layout (32 bytes of push constants).
    pub(crate) fn make_detile_rows(&self, layout: vk::PipelineLayout) -> Result<vk::Pipeline, String> {
        self.make_compute_spv(include_bytes!(concat!(env!("OUT_DIR"), "/detile_rows.spv")), layout)
    }

    /// Multi-piece row-factored detile pipeline sharing `layout` and `RowRuns` tables (`detile_rows_multi.comp`, #199).
    pub(crate) fn make_detile_rows_multi(&self, layout: vk::PipelineLayout) -> Result<vk::Pipeline, String> {
        self.make_compute_spv(include_bytes!(concat!(env!("OUT_DIR"), "/detile_rows_multi.spv")), layout)
    }

    /// Uploads `self.res.runs.words_scratch` into `run_ring` (or `temps` when full), returning its device address.
    fn upload_run_words(&mut self, temps: &mut Vec<dev::Buf>) -> Result<u64, String> {
        let words = &self.res.runs.words_scratch;
        let bytes = words.len() as u64 * 4;
        if self.live && self.res.run_ring.is_none()
            && let Ok(b) = self.d.buffer_bar(64 << 20, vk::BufferUsageFlags::STORAGE_BUFFER).or_else(|_| self.d.buffer(64 << 20, vk::BufferUsageFlags::STORAGE_BUFFER, true)) {
                self.res.run_ring = Some((b, arena::Ring::new(64 << 20)));
            }
        let tag = self.sync.serial + 1;
        match self.res.run_ring.as_mut().and_then(|(b, r)| r.alloc(bytes, tag).map(|off| (b.ptr, b.addr, off))) {
            Some((ptr, addr, off)) => {
                unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), ptr.add(off as usize), bytes as usize) };
                Ok(addr + off)
            }
            None => {
                let rb = self.d.buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
                unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), rb.ptr, bytes as usize) };
                let a = rb.addr;
                temps.push(rb);
                Ok(a)
            }
        }
    }

    /// Live: prepares filling `img` from title memory on the GPU (the texture's bytes are umem
    /// memory already, VRAM or write-combined, which the CPU must not read): a compute pass copies
    /// the detile runs into a linear buffer, then a buffer-to-image copy. Refused ([`Prepared`]) when
    /// part of the texture is not umem memory (for now) or its runs are not 4-byte multiples (for
    /// good). Uploads the runs and returns the work for `gpu_fill_submit` (several textures share
    /// one recording). `Err`: a buffer could not be made (callers count it and try again).
    /// `defer`: a refill, which may be put off (`Prepared::Busy`) rather than wait for room in the fill ring.
    /// A refill that found the 256 MiB fill ring full waited on the renderer for the GPU to finish the oldest
    /// fills (up to 50 ms a batch, 80-190 ms per 5 s in stream-in runs; learnings
    /// stream-spikes.md). A refill has contents already (its last fill), so it is put off to the next
    /// `refresh_dirty`, as boxon-gpu-vk leaves textures past its per-pass budget for the next pass (upstream
    /// descriptor/host.rs:689 `due`, `max` per pass, the rest stays due). First fills still wait (no contents
    /// to keep). It was the A/B switch `VKB_FILL_DEFER`, removed in the merge (rule 28; kept under rule 26:
    /// ring waits 0-171 against 276-291 ms per 45 s of stream-in, no frame change in that scene).
    /// `refill`: the texture has contents from an earlier fill (kept when none of its memory is mapped).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gpu_fill_prepare(&mut self, img: &Img, info: &frame::texture::TextureInfo, tex_id: Option<u64>, temps: &mut Vec<dev::Buf>, rec: &mut Vec<FillWork>, defer: bool, refill: bool) -> Result<Prepared, String> {
        let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else { return Ok(Prepared::Never) };
        if self.pipes.detile.0 == vk::Pipeline::null() || info.contents_bytes == 0 {
            return Ok(Prepared::Never);
        }
        // The umem pieces covering the texture (pool views are separate GPU ranges): (title offset, length, device address).
        // Parts umem does not hold are pieces of the zero buffer (`zero_pieces`).
        let map_gen = self.tm.as_ref().map_or(0, |t| t.map_gen());
        let cached_plan = self.res.runs.lookup_plan(tex_id, img.image, address, tiled_bytes, map_gen);
        let mut miss_pieces = vec![];
        let mut gaps = 0u64;
        let tl = crate::tick::Tick::now();
        let mut cache_miss_plan = None;
        let cached_backing = if let Some(c) = cached_plan.as_deref() {
            crate::maporder::check(address, tiled_bytes);
            gaps = c.gaps;
            // INVARIANT (#199): On a cached hit (`gaps == 0` or `0 < gaps < tiled_bytes`), `c.pieces` is
            // already post-`zero_pieces`; `gaps > 0` must reconcile `partial_min_lod` (bumping `tex_epoch`
            // + queuing slot retries if changed), tally `partial_shape`, and ensure `fill_zeros` exists
            // for `byte_copies` without re-running `zero_pieces` or re-scanning `umem`.
            if gaps > 0 {
                self.res.life.partial_shape[c.partial_shape] += 1;
                self.reconcile_partial_min_lod(img.image, tex_id, c.partial_min_lod);
                if self.res.fill_zeros.is_none() {
                    self.ensure_fill_zeros()?;
                }
            } else {
                self.reconcile_partial_min_lod(img.image, tex_id, None);
            }
            Some(std::sync::Arc::clone(&c.backing))
        } else {
            let Some(tm) = self.tm.as_ref() else { return Ok(Prepared::Never) };
            // The fill reads these bytes for the work being recorded (map-order counter).
            crate::maporder::check(address, tiled_bytes);
            let mut at = 0u64;
            let mut gap = None;
            while at < tiled_bytes {
                let Some(l) = tm.locate_span(address + at, tiled_bytes - at).filter(|l| l.remaining != 0 && l.device_address % 4 == 0) else {
                    // Not mapped: up to the next page (the console's and the guards' 64 KiB), read as zeros.
                    let next = (((address + at) / crate::texwatch::PAGE + 1) * crate::texwatch::PAGE - address).min(tiled_bytes);
                    gap.get_or_insert(at);
                    gaps += next - at;
                    match miss_pieces.last_mut() {
                        Some((s, n, ZERO_PIECE)) if *s + *n == at => *n += next - at,
                        _ => miss_pieces.push((at, next - at, ZERO_PIECE)),
                    }
                    at = next;
                    continue;
                };
                let len = l.remaining.min(tiled_bytes - at);
                // Pool views are 64 KiB mappings each, but usually continue on the device: one
                // piece then (the runs cached by shape, no runs split and uploaded per piece).
                match miss_pieces.last_mut() {
                    Some((s, n, d)) if *d != ZERO_PIECE && *s + *n == at && *d + *n == l.device_address => *n += len,
                    _ => miss_pieces.push((at, len, l.device_address)),
                }
                at += len;
            }
            // Counted (rule 5): the caller leaves the texture without contents ("title memory unreadable or
            // unchanged"); this names which part of the texture umem does not hold.
            if let Some(at) = gap {
                // A hole: `locate` found no mapping (a page inside the title range with nothing mapped), not an
                // address outside umem's range (flatva 2026-11-29: the old name said "outside umem").
                let what = "texture title memory partly unmapped (hole: zeros there, or the last fill kept)";
                self.note(what, || {
                    let tl = umem::timeline::hole(if refill { "texture hole (refill)" } else { "texture hole (first fill)" }, address + at);
                    format!("{address:#x}+{at:#x} of {tiled_bytes:#x} fmt {} {}x{} {tl}", info.format, info.width, info.height)
                });
                if self.live {
                    self.res.life.gaps.record((address + at) / crate::texwatch::PAGE, tex_id);
                }
                // The title may commit the rest later (it streams a chain in from its small levels). A refill of a
                // texture none of whose memory is mapped keeps its last contents: the title streams a texture out by
                // unmapping it and may map it back at the same place soon (5b6d24c76; streamed-out copies go
                // by their source's lifetime, srclife.rs). One with any page mapped is read (b1: 399k refills whose
                // first page was not mapped kept the older fill, many while the rest was being written).
                let nothing = gaps >= tiled_bytes;
                if refill && nothing {
                    return Ok(Prepared::NotNow(self.tm.as_ref().map_or(vec![], |t| t.backing_held(address, tiled_bytes))));
                }
            }
            let (partial_shape_idx, partial_min_lod) = if gaps > 0 {
                // Row 5 question (user): which levels a partly mapped texture lacks (only its largest levels, as a title
                // streaming a chain in from its small levels; or a smaller level too) (`Life::partial_shape`).
                let shape = partial_shape(info, &miss_pieces);
                self.res.life.partial_shape[shape] += 1;
                let new_lod = first_mapped_mip(info, &miss_pieces).filter(|&m| m > 0);
                self.reconcile_partial_min_lod(img.image, tex_id, new_lod);
                miss_pieces = self.zero_pieces(miss_pieces)?;
                (shape, new_lod)
            } else {
                self.reconcile_partial_min_lod(img.image, tex_id, None);
                (0, None)
            };
            cache_miss_plan = should_cache_fill_plan(map_gen, gaps, tiled_bytes).then(|| MissPlan {
                pieces: miss_pieces.clone(),
                gaps,
                partial_shape: partial_shape_idx,
                partial_min_lod,
            });
            None
        };
        let pieces: &[(u64, u64, u64)] = cached_plan.as_deref().map_or(miss_pieces.as_slice(), |c| &c.pieces);
        self.pf("fill:   of which umem pieces (locate per piece)", tl);
        // The runs depend only on the texture's shape: one GPU buffer of them per shape, kept, for
        // textures in one umem piece (most); textures over several pieces split them each time.
        // (With the first level filled: `hold_from` drops the levels below it and packs the rest anew.)
        let shape = (info.dimensions, info.width, info.height, info.depth, info.layers, info.mips, info.format, info.swizzle, info.subresources.first().map_or(0, |s| s.mip), info.samples);
        let t0 = crate::tick::Tick::now();
        // Runs factored by row (VKB_DETILE_ROWS, default on) for textures in one umem piece: a
        // table of O(width + height) per shape instead of one entry per run (`detile_rows.comp`).
        // A shape it does not take (runs off 4 bytes: the small levels of 1- and 2-byte formats;
        // XOR modes; offsets past 32 bits) falls through to the flat runs and their byte runs.
        // INVARIANT (#199): Multi-piece/partial textures whose shape fits RowRuns dispatch
        // detile_rows_multi.comp with a compact piece table in run_ring, avoiding O(pixels) flat
        // detile_runs() table builds on the renderer.
        let single_piece = matches!(pieces, [(0, _, _)]);
        let multi_rows_ok = !single_piece && self.res.runs.rows_multi_pipe != vk::Pipeline::null() && pieces_fit_u32_words(pieces);
        let rows = if (self.res.runs.rows_pipe != vk::Pipeline::null() && single_piece) || multi_rows_ok {
            self.row_table(shape, info, address)?
        } else {
            None
        };
        if rows.is_none() && !self.res.runs.flat.contains_key(&shape) {
            let runs = match info.detile_runs() {
                Ok(r) if !r.is_empty() && !r.iter().any(|r| r[1] >= 1 << 32 || r[0] >= 1 << 32) => r,
                Ok(_) => {
                    self.note("texture runs past 4 GiB (no GPU fill)", || format!("{address:#x} fmt {} {}x{}", info.format, info.width, info.height));
                    self.res.runs.flat.insert(shape, None);
                    return Ok(Prepared::Never);
                }
                Err(e) => {
                    self.note("texture detile runs refused by the layout (no GPU fill)", || format!("{address:#x} fmt {} {}x{} {e:?}", info.format, info.width, info.height));
                    self.res.runs.flat.insert(shape, None);
                    return Ok(Prepared::Never);
                }
            };
            // Runs the shader copies word by word, and byte runs (not on 4 bytes: the small levels of 1- and
            // 2-byte formats, so every such texture with a full chain) that buffer copies take (`byte_runs`).
            let (mut words_runs, bytes_runs) = split_runs(runs);
            words_runs.sort_unstable_by_key(|r| r[0]);
            let disjoint = words_runs.windows(2).all(|w| w[0][0] + w[0][2] <= w[1][0]);
            let rb = if words_runs.is_empty() {
                None
            } else {
                let words: Vec<u32> = words_runs.iter().flat_map(|r| [r[0] as u32, r[1] as u32, r[2] as u32]).collect();
                Some(self.table_bytes(&words)?)
            };
            self.res.runs.flat.insert(shape, Some(RunSet { buf: rb, runs: std::sync::Arc::from(words_runs), bytes: std::sync::Arc::from(bytes_runs), disjoint }));
        }
        self.pf("tex: detile runs (cached by shape)", t0);
        // A shape refused before (noted then): no staging for it. (The check sat after the staging, so
        // every fill of such a texture took a piece of the fill ring, or waited for the GPU when it was
        // full, and then gave up.)
        if rows.is_none() && !matches!(self.res.runs.flat.get(&shape), Some(Some(_))) {
            return Ok(Prepared::Never);
        }
        // The linear staging: a piece of the persistent fill ring (live), freed with the batch that
        // reads it; a buffer of its own when the ring is full or the texture larger than it.
        let lin_len = info.contents_bytes.next_multiple_of(4);
        if self.live && self.res.fill_ring.is_none() {
            let bytes = fill_ring_bytes(crate::arena::detected_vram_bytes(), crate::config_overlay::mip_drop());
            if let Ok(b) = self.d.buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, false) {
                self.res.fill_ring = Some((b, arena::Ring::new(bytes)));
            }
        }
        let mut tag = self.sync.serial + 1;
        let mut got = self.res.fill_ring.as_mut().and_then(|(b, r)| r.alloc(lin_len, tag).map(|off| (b.buf, b.addr + off, off)));
        // The ring is full: send the setup work recorded so far and wait for the GPU to finish the
        // oldest fills (GPU time, no allocation), until there is room. (Every fill prepared so far
        // is recorded already: callers record each fill right after preparing it.)
        // A refill (`defer`) does not wait: it keeps its last contents and comes again (`Busy`).
        if got.is_none() && defer && self.res.fill_ring.as_ref().is_some_and(|(_, r)| lin_len <= r.size && r.oldest().is_some()) {
            return Ok(Prepared::Busy);
        }
        while got.is_none() && self.res.fill_ring.as_ref().is_some_and(|(_, r)| lin_len <= r.size && r.oldest_dual().is_some()) {
            let t1 = crate::tick::Tick::now();
            let (oldest_main, oldest_async) = self.res.fill_ring.as_ref().and_then(|(_, r)| r.oldest_dual()).unwrap_or((0, 0));
            let info = if oldest_async > 0 {
                ([self.d.async_timeline], [oldest_async])
            } else {
                self.flush_setup();
                ([self.timeline], [oldest_main.min(self.sync.serial)])
            };
            let wait = vk::SemaphoreWaitInfo::default().semaphores(&info.0).values(&info.1);
            if unsafe { self.d.dev.wait_semaphores(&wait, 5_000_000_000) }.is_err() {
                break;
            }
            self.retire();
            self.pf("wait: fill ring full (GPU catching up)", t1);
            tag = self.sync.serial + 1;
            got = self.res.fill_ring.as_mut().and_then(|(b, r)| r.alloc(lin_len, tag).map(|off| (b.buf, b.addr + off, off)));
        }
        let (lin_buf, lin_addr, lin_off) = match got {
            Some(x) => x,
            None => {
                let lin = self.d.buffer(lin_len, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, false)?;
                let x = (lin.buf, lin.addr, 0);
                temps.push(lin);
                x
            }
        };
        let mut dispatches = vec![];
        if let Some((tb_addr, count)) = rows {
            let (pipe, first_arg) = match *pieces {
                [(0, _, dev_addr)] => (self.res.runs.rows_pipe, dev_addr),
                _ => {
                    encode_piece_table(pieces, &mut self.res.runs.words_scratch);
                    (self.res.runs.rows_multi_pipe, self.upload_run_words(temps)?)
                }
            };
            let mut pc = [0u8; 32];
            pc[..8].copy_from_slice(&first_arg.to_le_bytes());
            pc[8..16].copy_from_slice(&lin_addr.to_le_bytes());
            pc[16..24].copy_from_slice(&tb_addr.to_le_bytes());
            pc[24..28].copy_from_slice(&count.to_le_bytes());
            dispatches.push((pipe, pc, count));
            // No byte runs: the row table only takes shapes with every run on 4 bytes.
            return Ok(self.finish_fill(img, info, tex_id, address, tiled_bytes, map_gen, cache_miss_plan, cached_backing, None, dispatches, vec![], lin_buf, lin_off, lin_len, rec, gaps > 0));
        }
        // (A shape refused above, at this call or an earlier one: counted there.)
        let Some(Some(set)) = self.res.runs.flat.get(&shape) else { return Ok(Prepared::Never) };
        let (rb_addr, n_all, disjoint, runs, bytes_runs) = (set.buf.unwrap_or(0), set.runs.len() as u32, set.disjoint, &set.runs, std::sync::Arc::clone(&set.bytes));
        if n_all == 0 {
            // Byte runs only (a texture of the small levels alone).
        } else if let [(0, _, dev_addr)] = *pieces {
            let mut pc = [0u8; 32];
            pc[..8].copy_from_slice(&dev_addr.to_le_bytes());
            pc[8..16].copy_from_slice(&lin_addr.to_le_bytes());
            pc[16..24].copy_from_slice(&rb_addr.to_le_bytes());
            pc[24..28].copy_from_slice(&n_all.to_le_bytes());
            dispatches.push((self.pipes.detile.0, pc, n_all));
        }
        let runs = if dispatches.is_empty() { Some(std::sync::Arc::clone(runs)) } else { None };
        // The byte runs as buffer copies from the umem buffer behind each (few: the small levels).
        let mut byte_copies = Vec::new();
        let mut byte_copies_rel: Option<ByteCopiesRel> = None;
        if let Some(rel) = cached_plan.as_deref().and_then(|c| c.byte_copies_rel.as_deref()) {
            // INVARIANT (#199): `byte_copies_rel` is invalidated alongside `pieces`/`backing` via
            // `map_gen` in `CachedFillPlan`, and `fill_zeros` lives until `Drop`; only `lin_off` varies.
            byte_copies = materialize_byte_copies(rel, lin_off);
        } else if !bytes_runs.is_empty() {
            let Some(tm) = self.tm.as_ref() else { return Ok(Prepared::Never) };
            byte_copies.reserve(bytes_runs.len());
            let mut rel = Vec::with_capacity(bytes_runs.len());
            for [t, l, n] in bytes_runs.iter().copied() {
                // A byte run in a part not mapped (a partial fill): zeros from the zero buffer.
                if gaps > 0 && tm.locate(address + t).is_none() && tm.locate(address + t + n - 1).is_none() {
                    let Some(z) = self.res.fill_zeros.as_ref() else { return Ok(Prepared::Never) };
                    byte_copies.push((z.buf, vk::BufferCopy { src_offset: 0, dst_offset: lin_off + l, size: n }));
                    rel.push((z.buf, 0, l, n));
                    continue;
                }
                let Some(g) = tm.locate_span(address + t, n).filter(|g| g.remaining >= n) else {
                    self.note("texture byte run not in one umem buffer (no GPU fill)", || format!("{address:#x}+{t:#x} len {n} fmt {} {}x{}", info.format, info.width, info.height));
                    // Where its mappings lie can change with the title's next commit.
                    return Ok(Prepared::NotNow(self.tm.as_ref().map_or(vec![], |t| t.backing_held(address, tiled_bytes))));
                };
                byte_copies.push((g.buffer, vk::BufferCopy { src_offset: g.offset, dst_offset: lin_off + l, size: n }));
                rel.push((g.buffer, g.offset, l, n));
            }
            if !rel.is_empty() {
                byte_copies_rel = Some(std::sync::Arc::from(rel));
            }
        }
        if let Some(runs) = runs.as_deref() {
            let detile_pipe = self.pipes.detile.0;
            let mut push_detile = |src_addr: u64, table_addr: u64, cnt: u32| {
                let mut pc = [0u8; 32];
                pc[..8].copy_from_slice(&src_addr.to_le_bytes());
                pc[8..16].copy_from_slice(&lin_addr.to_le_bytes());
                pc[16..24].copy_from_slice(&table_addr.to_le_bytes());
                pc[24..28].copy_from_slice(&cnt.to_le_bytes());
                dispatches.push((detile_pipe, pc, cnt));
            };
            for &(start, len, dev_addr) in pieces {
                let end = start + len;
                if disjoint && rb_addr != 0 && dev_addr >= start && start % 4 == 0 {
                    let (i0, i1) = split_disjoint_piece_runs(runs, start, end, &mut self.res.runs.words_scratch);
                    if i0 < i1 {
                        push_detile(dev_addr - start, rb_addr + (i0 as u64) * 12, (i1 - i0) as u32);
                    }
                    if !self.res.runs.words_scratch.is_empty() {
                        let cnt = (self.res.runs.words_scratch.len() / 3) as u32;
                        let rb_clip = self.upload_run_words(temps)?;
                        push_detile(dev_addr, rb_clip, cnt);
                    }
                    continue;
                }
                self.res.runs.words_scratch.clear();
                let first = runs.partition_point(|r| r[0] + r[2] <= start);
                for r in &runs[first..] {
                    if r[0] >= end { break; }
                    let (t0, t1) = (r[0].max(start), (r[0] + r[2]).min(end));
                    if t0 < t1 { self.res.runs.words_scratch.extend([(t0 - start) as u32, (r[1] + (t0 - r[0])) as u32, (t1 - t0) as u32]); }
                }
                if self.res.runs.words_scratch.is_empty() { continue; }
                let cnt = (self.res.runs.words_scratch.len() / 3) as u32;
                let rb_piece = self.upload_run_words(temps)?;
                push_detile(dev_addr, rb_piece, cnt);
            }
        }
        Ok(self.finish_fill(img, info, tex_id, address, tiled_bytes, map_gen, cache_miss_plan, cached_backing, byte_copies_rel, dispatches, byte_copies, lin_buf, lin_off, lin_len, rec, gaps > 0))
    }

    /// The fill's image copies and write-matching ranges, after its dispatches and byte copies.
    #[allow(clippy::too_many_arguments)]
    fn finish_fill(&mut self, img: &Img, info: &frame::texture::TextureInfo, tex_id: Option<u64>, address: u64, tiled_bytes: u64, map_gen: u64, cache_miss_plan: Option<MissPlan>, cached_backing: Option<std::sync::Arc<[(u64, u64)]>>, byte_copies_rel: Option<ByteCopiesRel>, dispatches: Vec<(vk::Pipeline, [u8; 32], u32)>, byte_copies: Vec<(vk::Buffer, vk::BufferCopy)>, lin_buf: vk::Buffer, lin_off: u64, lin_len: u64, rec: &mut Vec<FillWork>, partial: bool) -> Prepared {
        let aspect = aspect_of(img.fmt, false);
        let regions: Vec<_> = info
            .subresources
            .iter()
            .filter(|s| img.level(s.mip).is_some() && s.layer < img.layers)
            .map(|s| {
                vk::BufferImageCopy::default()
                    .buffer_offset(lin_off + s.offset)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(s.mip - img.base).base_array_layer(s.layer).layer_count(1))
                    .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: s.depth.max(1) })
            })
            .collect();
        // The write matching's ranges: backing addresses (`TitleMemory::backing_ranges`), which every view of the
        // same pages shares; the dispatches' device addresses are one per view in sparse-window mode.
        let tb = crate::tick::Tick::now();
        // (A partial fill: the parts that are mapped.)
        let pieces: std::sync::Arc<[(u64, u64)]> = cached_backing.unwrap_or_else(|| {
            let v = if partial {
                self.tm.as_ref().map(|t| t.backing_held(address, tiled_bytes))
            } else {
                self.tm.as_ref().and_then(|t| t.backing_ranges(address, tiled_bytes))
            }
            .unwrap_or_default();
            std::sync::Arc::from(v)
        });
        if let (Some(id), Some(plan)) = (tex_id.filter(|_| map_gen != 0), cache_miss_plan) {
            // INVARIANT (#199): `CachedFillPlan` caches both fully-mapped (`gaps == 0`) and partial
            // (`0 < gaps < tiled_bytes`) fill plans keyed by `(tex_id, image, address, tiled_bytes, map_gen)`.
            // Any `umem` mapping change bumps `map_gen`, invalidating stale entries; `fill_zeros` lives
            // until `Drop` so cached post-`zero_pieces` device addresses remain valid across hits.
            self.res.runs.plan_cache.insert(
                id,
                std::sync::Arc::new(CachedFillPlan {
                    image: img.image,
                    address,
                    tiled_bytes,
                    map_gen,
                    gaps: plan.gaps,
                    partial_shape: plan.partial_shape,
                    partial_min_lod: plan.partial_min_lod,
                    pieces: std::sync::Arc::from(plan.pieces),
                    backing: std::sync::Arc::clone(&pieces),
                    byte_copies_rel,
                }),
            );
        }
        self.pf("fill:   of which backing ranges (umem)", tb);
        if !byte_copies.is_empty() {
            self.res.byte_run_fills.0 += 1;
            self.res.byte_run_fills.1 += byte_copies.len() as u64;
        }
        rec.push(FillWork { dispatches, byte_copies, lin: lin_buf, image: img.image, regions, pieces, lin_off, bytes: lin_len, partial, sampled: img.desc.flags & 7 == 0, opt_layout: img.opt_layout });
        self.res.gpu_filled += 1;
        Prepared::Yes
    }

    /// The row-factored run table of `shape` (device address, runs), made once per shape and kept;
    /// None when this shape has none (not 4-byte aligned, offsets past 32 bits, no layout, an XOR
    /// mode), so the caller falls back to the flat runs.
    fn row_table(&mut self, shape: RunShape, info: &frame::texture::TextureInfo, address: u64) -> Result<Option<(u64, u32)>, String> {
        if let Some(&t) = self.res.runs.rows.get(&shape) {
            return Ok(t);
        }
        let Some((words, count)) = row_words(info) else {
            self.note("texture row runs not usable (flat runs)", || format!("{address:#x} fmt {} {}x{}", info.format, info.width, info.height));
            self.res.runs.rows.insert(shape, None);
            return Ok(None);
        };
        let out = (self.table_bytes(&words)?, count);
        self.res.runs.rows.insert(shape, Some(out));
        Ok(Some(out))
    }

    /// `words` in host-visible memory the detile passes read by device address, kept for the session: cut
    /// from a table block (`TABLE_BLOCK`), else a buffer of its own. The device address.
    fn table_bytes(&mut self, words: &[u32]) -> Result<u64, String> {
        let len = (words.len() as u64 * 4).max(4);
        let at = if len <= TABLE_BLOCK {
            // 16-byte aligned pieces of the last block; a new block when it is full (the rest stays unused).
            let off = self.res.runs.used.next_multiple_of(16);
            if self.res.runs.tables.last().is_none_or(|b| b.size != TABLE_BLOCK) || off + len > TABLE_BLOCK {
                let b = self.d.buffer_bar(TABLE_BLOCK, vk::BufferUsageFlags::STORAGE_BUFFER).or_else(|_| self.d.buffer(TABLE_BLOCK, vk::BufferUsageFlags::STORAGE_BUFFER, true))?;
                self.pf_count("tex:  of which detile table blocks made (count only)");
                self.res.runs.tables.push(b);
                self.res.runs.used = 0;
            }
            let off = self.res.runs.used.next_multiple_of(16);
            self.res.runs.used = off + len;
            let b = self.res.runs.tables.last().expect("a table block");
            (b.ptr, b.addr, off)
        } else {
            let b = self.d.buffer_bar(len, vk::BufferUsageFlags::STORAGE_BUFFER).or_else(|_| self.d.buffer(len, vk::BufferUsageFlags::STORAGE_BUFFER, true))?;
            self.pf_count("tex:  of which detile tables with a buffer of their own (count only)");
            let out = (b.ptr, b.addr, 0);
            self.res.runs.tables.push(b);
            out
        };
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), at.0.add(at.2 as usize), words.len() * 4) };
        Ok(at.1 + at.2)
    }

    pub(crate) fn gpu_fill_submit(&mut self, work: Vec<FillWork>) -> Result<(), String> {
        if work.is_empty() {
            return Ok(());
        }
        if self.live {
            if self.submit_async_fills(&work)? {
                return Ok(());
            }
            // Into the setup job, recorded with its other fills at the end (`take_setup`); the job
            // is sent once it holds `VKB_SETUP_MB` (64) of fills or 256 of them, so no GPU job
            // runs for seconds (the ring timeouts of live4 w4/w5 followed 256 MB setup jobs).
            if !(self.sync.submitter.is_some() && self.sync.batch && self.vk.taping(true)) {
                self.open_setup()?;
            }
            self.sync.setup_bytes += work.iter().map(|w| w.bytes).sum::<u64>();
            self.sync.setup_fills.extend(work);
            let most: u64 = 64 << 20;
            if self.sync.setup_bytes >= most || self.sync.setup_fills.len() >= 256 {
                self.flush_setup();
            }
            return Ok(());
        }
        self.record_fill_phases_now(&work)
    }

    /// Offloads sampled-texture fills onto the dedicated async compute queue when no pending
    /// graphics setup barriers/clears remain for the batch, chaining via timeline semaphores.
    pub(crate) fn submit_async_fills(&mut self, work: &[FillWork]) -> Result<bool, String> {
        let Some((apool, aqueue, _)) = self.d.async_pool else {
            return Ok(false);
        };
        if work.is_empty()
            || !self.live
            || self.sync.submitter.is_none()
            || !self.sync.batch
            || self.sync.setup.is_some()
            || !self.sync.setup_fills.is_empty()
            || !self.sync.setup_temps.is_empty()
            || self.res.texw.has_pending_img_setup()
            || !work.iter().all(|w| w.sampled)
        {
            return Ok(false);
        }
        let cb = unsafe {
            self.d
                .dev
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(apool).command_buffer_count(1))
                .map_err(|e| e.to_string())?[0]
        };
        unsafe {
            self.d
                .dev
                .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(|e| e.to_string())?;
            record_detile(&self.d, self.pipes.detile.1, cb, work);
            record_async_copies(&self.d.dev, cb, work);
            self.d.dev.end_command_buffer(cb).map_err(|e| e.to_string())?;
        }
        self.flush_held();
        self.sync.async_serial += 1;
        let next = self.sync.async_serial;
        // INVARIANT (#102): Reserve the async timeline value on umem BEFORE queuing `queue_call` so
        // `bury()`/`reap()` cannot reap title chunks while the async submission sits in the worker queue.
        if let Some(m) = &self.d.keep {
            m.async_reader_reserve(next);
        }
        let wait = (self.sync.serial > 0).then_some((
            self.timeline,
            self.sync.serial,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
        ));
        let (dev, async_timeline, keep) = (self.d.dev.clone(), self.d.async_timeline, self.d.keep.clone());
        self.queue_call(Box::new(move || {
            if let Err(e) = crate::dev::submit_async_timeline_on(
                &dev,
                aqueue,
                async_timeline,
                keep.as_deref(),
                &[cb],
                wait,
                next,
            ) {
                umem::loud::fail("async compute fill queue_submit failed", || format!("{e:?}"));
            }
        }));
        self.sync.async_wait_pending.set(next);
        self.sync.async_inflight.push((next, cb));
        if let Some((_, r)) = self.res.fill_ring.as_mut() {
            r.retag_async(self.sync.serial + 1, next);
        }
        self.pf_count("rec:  setup flush: async queue fills");
        Ok(true)
    }

    /// The fills' two phases into `cb`: the detile into each fill's linear bytes ([`record_detile`]),
    /// then every buffer-to-image copy.
    /// (Through the tape: `cb` may be a taped one, `take_setup`.)
    pub(crate) fn record_fill_phases(&self, cb: vk::CommandBuffer, work: &[FillWork]) {
        record_detile(&self.vk, self.pipes.detile.1, cb, work);
        for w in work {
            unsafe {
                if w.opt_layout {
                    let to_dst = crate::optlayout::to_transfer_dst(w.image, false);
                    self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_dst)));
                }
                self.vk.cmd_copy_buffer_to_image(cb, w.lin, w.image, crate::optlayout::transfer_dst_layout(w.opt_layout), &w.regions);
                if w.opt_layout {
                    let to_rest = crate::optlayout::from_transfer_dst(w.image);
                    self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest)));
                }
            };
        }
    }

    /// Replay: the fills as one submission, waited for.
    pub(crate) fn record_fill_phases_now(&mut self, work: &[FillWork]) -> Result<(), String> {
        self.flush_pending_img_barriers()?;
        self.open_setup()?;
        let Some(cb) = self.sync.setup else { return Err("no setup command buffer".into()) };
        self.setup_span(cb, crate::gpuprof::SETUP_FILLS);
        self.record_fill_phases(cb, work);
        Ok(())
    }

    /// Uploads CPU-detiled texture contents into `img`.
    ///
    /// When `fresh_image` is true (image not yet referenced by any in-flight GPU submission) and
    /// `img.host_transfer` is enabled, copies directly via `VK_EXT_host_image_copy` and skips the
    /// `upload_ring` / setup command buffer (#224). Mid-frame refreshes (`fresh_image = false`) and
    /// unsupported formats fall back cleanly to `upload_ring` + `cmd_copy_buffer_to_image`.
    pub(crate) fn upload_info(&mut self, img: &Img, info: &frame::texture::TextureInfo, data: &[u8], fresh_image: bool) -> Result<(), String> {
        if fresh_image && self.try_host_image_copy(img, info, data) {
            return Ok(());
        }
        self.res.cpu_uploads.0 += 1;
        self.res.cpu_uploads.1 += data.len() as u64;
        // Live: staged in the host-visible upload ring (a buffer per upload was GTT that grew by
        // gigabytes while textures streamed in), else a buffer of its own.
        let len = data.len() as u64;
        let mut staged = None;
        if self.live {
            self.make_upload_ring();
            loop {
                let tag = self.sync.serial + 1;
                if let Some(x) = self.res.upload_ring.as_mut().and_then(|(b, r)| r.alloc(len, tag).map(|off| (b.buf, b.ptr, off))) {
                    staged = Some(x);
                    break;
                }
                // Full: send what is recorded and wait for the GPU's oldest uploads.
                let Some(oldest) = self.res.upload_ring.as_ref().filter(|(_, r)| len <= r.size).and_then(|(_, r)| r.oldest()) else { break };
                let t1 = crate::tick::Tick::now();
                self.flush_setup();
                let sems = [self.timeline];
                let vals = [oldest.min(self.sync.serial)];
                if unsafe { self.d.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 5_000_000_000) }.is_err() {
                    break;
                }
                self.retire();
                self.pf("wait: upload ring full (GPU catching up)", t1);
            }
        }
        let (sbuf, base, own) = match staged {
            Some((buf, ptr, off)) => {
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(off as usize), data.len()) };
                (buf, off, None)
            }
            None => {
                let st = self.d.buffer(len, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), st.ptr, data.len()) };
                (st.buf, 0, Some(st))
            }
        };
        let aspect = aspect_of(img.fmt, false);
        let regions: Vec<_> = info
            .subresources
            .iter()
            .filter(|s| img.level(s.mip).is_some() && s.layer < img.layers)
            .map(|s| {
                vk::BufferImageCopy::default()
                    .buffer_offset(base + s.offset)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(s.mip - img.base).base_array_layer(s.layer).layer_count(1))
                    .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: s.depth.max(1) })
            })
            .collect();
        let (sb, image, opt_layout) = (sbuf, img.image, img.opt_layout);
        self.flush_pending_img_barriers()?;
        let r = self.record_setup(crate::gpuprof::SETUP_UPLOADS, |d, cb| unsafe {
            if opt_layout {
                let to_dst = crate::optlayout::to_transfer_dst(image, false);
                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_dst)));
            }
            d.dev.cmd_copy_buffer_to_image(cb, sb, image, crate::optlayout::transfer_dst_layout(opt_layout), &regions);
            if opt_layout {
                let to_rest = crate::optlayout::from_transfer_dst(image);
                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest)));
            }
        });
        if let Some(st) = own {
            self.release_temp(st);
        }
        r
    }

    /// Attempts a direct zero-staging `VK_EXT_host_image_copy` upload and host-side
    /// `UNDEFINED -> GENERAL` layout transition for a freshly created `img` (#224).
    ///
    /// INVARIANT (#224): Only call when `img` has no in-flight GPU reads/writes (`fresh_image`), and
    /// cancel `pending_img_barriers` immediately once `vkTransitionImageLayoutEXT` transitions the
    /// image out of `UNDEFINED`.
    fn try_host_image_copy(&mut self, img: &Img, info: &frame::texture::TextureInfo, data: &[u8]) -> bool {
        if !img.host_transfer {
            return false;
        }
        let Some(hic) = self.d.host_image_copy.as_ref() else {
            return false;
        };
        let aspect = aspect_of(img.fmt, false);
        let expected = (img.mips * img.layers) as usize;
        let mut regions = Vec::with_capacity(expected);
        for s in &info.subresources {
            let Some(mip) = img.level(s.mip) else { continue };
            if s.layer >= img.layers {
                continue;
            }
            if !s.offset.checked_add(s.size).is_some_and(|end| end <= data.len() as u64) {
                return false;
            }
            regions.push(
                vk::MemoryToImageCopyEXT::default()
                    .host_pointer(unsafe { data.as_ptr().add(s.offset as usize).cast() })
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(aspect)
                            .mip_level(mip)
                            .base_array_layer(s.layer)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: s.depth.max(1) }),
            );
        }
        if regions.is_empty() || regions.len() != expected {
            return false;
        }
        let full_range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(0)
            .level_count(img.mips)
            .base_array_layer(0)
            .layer_count(img.layers);
        let transition = vk::HostImageLayoutTransitionInfoEXT::default()
            .image(img.image)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .subresource_range(full_range);
        if unsafe { hic.ext.transition_image_layout(std::slice::from_ref(&transition)) }.is_err() {
            return false;
        }
        // Image is now in GENERAL layout even if copy fails; do not emit a duplicate UNDEFINED -> GENERAL barrier.
        self.res.texw.cancel_img_barrier(img.image);
        let copy_info = vk::CopyMemoryToImageInfoEXT::default()
            .dst_image(img.image)
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .regions(&regions);
        if unsafe { hic.ext.copy_memory_to_image(&copy_info) }.is_err() {
            return false;
        }
        self.res.host_image_copies.0 += 1;
        self.res.host_image_copies.1 += data.len() as u64;
        true
    }

    /// The host-visible upload ring, made on first use (`VKB_UPLOAD_RING_MB`, default 128).
    fn make_upload_ring(&mut self) {
        if self.res.upload_ring.is_none() {
            let bytes = upload_ring_bytes(
                crate::arena::detected_vram_bytes(),
                self.d.host_image_copy.is_some(),
            );
            if let Ok(b) = self.d.buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC, true) {
                self.res.upload_ring = Some((b, arena::Ring::new(bytes)));
            }
        }
    }

    /// Where a texture upload reads its placed footprint (`len` bytes at `addr`): one GPU range
    /// (`footprint_span`: a copy past its run would read another object's bytes, so a cut one is
    /// not copied, counted; spans review #11). Memory umem does not back at all is a rule-32 error:
    /// the CPU staging that served the title allocator's CPU-attribute blocks (the hair's width
    /// table, 64x320 R32_FLOAT, textures-5; boxon-gpu-vk's footprint uploads) had no user once
    /// XMemAllocDefault's GPU memory types were umem's (memtimeline) and was
    /// removed (landing.rs module doc). `None`: not copied, counted.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_source(&mut self, addr: u64, format: u32, width: u32, height: u32, depth: u32, row_pitch: u32, dst: u64) -> Option<(vk::Buffer, u64)> {
        let len = crate::copysub::footprint_len(format, width, height, depth, row_pitch);
        if self.tm.as_ref().is_some_and(|t| t.locate_span(addr, len).is_none()) {
            let tl = umem::timeline::hole("texture upload from no title memory", addr);
            self.fail("texture upload from memory umem does not back (not copied)", || format!("{addr:#x}+{len:#x} into {dst:#x} {tl}"));
            return None;
        }
        let loc = self.footprint_span(addr, format, width, height, depth, row_pitch, "texture upload footprint past its buffer object run", "texture upload from memory that is not committed")?;
        Some((loc.buffer, loc.offset))
    }
}

/// Records buffer-to-image copies and the transfer-to-shader visibility barrier onto a dedicated
/// async fill command buffer (`Dev::async_pool`), intentionally outside the main taped list.
fn record_async_copies(dev: &ash::Device, cb: vk::CommandBuffer, work: &[FillWork]) {
    unsafe {
        for w in work {
            dev.cmd_copy_buffer_to_image(cb, w.lin, w.image, vk::ImageLayout::GENERAL, &w.regions);
        }
        let b = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)];
        dev.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &b,
            &[],
            &[],
        );
    }
}

/// The detile of `work` into each fill's linear bytes: every detile dispatch (word runs, each with
/// its pass: flat or row-factored, one layout), then the byte runs' buffer copies; ends with a
/// barrier that makes the linear bytes readable by transfers.
///
/// `d`: the tape (live: `cb` is the setup job's buffer or a taped fill buffer, `take_setup`), or the device for a
/// one-shot's real buffer (texture checks, tests; never a list's).
pub(crate) fn record_detile(d: &impl DetileCmds, layout: vk::PipelineLayout, cb: vk::CommandBuffer, work: &[FillWork]) {
    unsafe {
        let has_dispatches = work.iter().any(|w| !w.dispatches.is_empty());
        let b = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::HOST_WRITE | vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        d.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[b],
            &[],
            &[],
        );
        let mut bound = vk::Pipeline::null();
        for w in work {
            for (pipe, pc, n) in &w.dispatches {
                if *pipe != bound {
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, *pipe);
                    bound = *pipe;
                }
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, pc);
                d.cmd_dispatch(cb, n.div_ceil(64), 1, 1);
            }
        }
        if has_dispatches {
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
        }
        // Byte runs write bytes no word run covers (word runs cover whole words of their own bytes).
        let mut any = false;
        for w in work {
            for (src, c) in &w.byte_copies {
                d.cmd_copy_buffer(cb, *src, w.lin, std::slice::from_ref(c));
                any = true;
            }
        }
        if any {
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
        }
    }
}

/// The commands `record_detile` records: through the tape (`tape::Tape`, which a taped buffer needs) or straight
/// to the device (`dev::Dev`, one-shots).
pub(crate) trait DetileCmds {
    // reason: mirrors the Vulkan `vkCmdPipelineBarrier` argument list.
    #[allow(clippy::too_many_arguments)]
    unsafe fn cmd_pipeline_barrier(&self, cb: vk::CommandBuffer, s: vk::PipelineStageFlags, t: vk::PipelineStageFlags, dep: vk::DependencyFlags, m: &[vk::MemoryBarrier<'_>], b: &[vk::BufferMemoryBarrier<'_>], i: &[vk::ImageMemoryBarrier<'_>]);
    unsafe fn cmd_bind_pipeline(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline);
    unsafe fn cmd_push_constants(&self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, c: &[u8]);
    unsafe fn cmd_dispatch(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32);
    unsafe fn cmd_copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, t: vk::Buffer, r: &[vk::BufferCopy]);
}

impl DetileCmds for crate::tape::Tape {
    unsafe fn cmd_pipeline_barrier(&self, cb: vk::CommandBuffer, s: vk::PipelineStageFlags, t: vk::PipelineStageFlags, dep: vk::DependencyFlags, m: &[vk::MemoryBarrier<'_>], b: &[vk::BufferMemoryBarrier<'_>], i: &[vk::ImageMemoryBarrier<'_>]) {
        unsafe { crate::tape::Tape::cmd_pipeline_barrier(self, cb, s, t, dep, m, b, i) }
    }
    unsafe fn cmd_bind_pipeline(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline) {
        unsafe { crate::tape::Tape::cmd_bind_pipeline(self, cb, bp, p) }
    }
    unsafe fn cmd_push_constants(&self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, c: &[u8]) {
        unsafe { crate::tape::Tape::cmd_push_constants(self, cb, layout, stages, offset, c) }
    }
    unsafe fn cmd_dispatch(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        unsafe { crate::tape::Tape::cmd_dispatch(self, cb, x, y, z) }
    }
    unsafe fn cmd_copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, t: vk::Buffer, r: &[vk::BufferCopy]) {
        unsafe { crate::tape::Tape::cmd_copy_buffer(self, cb, s, t, r) }
    }
}

/// Straight to the device: a one-shot's real command buffer, never a list's (rule 25: the tape is for those).
impl DetileCmds for dev::Dev {
    unsafe fn cmd_pipeline_barrier(&self, cb: vk::CommandBuffer, s: vk::PipelineStageFlags, t: vk::PipelineStageFlags, dep: vk::DependencyFlags, m: &[vk::MemoryBarrier<'_>], b: &[vk::BufferMemoryBarrier<'_>], i: &[vk::ImageMemoryBarrier<'_>]) {
        debug_assert!(!crate::tape::is_virtual(cb), "a taped command buffer straight to the device");
        unsafe { self.dev.cmd_pipeline_barrier(cb, s, t, dep, m, b, i) }
    }
    unsafe fn cmd_bind_pipeline(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline) {
        unsafe { self.dev.cmd_bind_pipeline(cb, bp, p) }
    }
    unsafe fn cmd_push_constants(&self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, c: &[u8]) {
        unsafe { self.dev.cmd_push_constants(cb, layout, stages, offset, c) }
    }
    unsafe fn cmd_dispatch(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        unsafe { self.dev.cmd_dispatch(cb, x, y, z) }
    }
    unsafe fn cmd_copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, t: vk::Buffer, r: &[vk::BufferCopy]) {
        unsafe { self.dev.cmd_copy_buffer(cb, s, t, r) }
    }
}

/// The detile runs of a texture shape: the GPU buffer of the word runs (`None` without any), the word
/// runs (tiled offset, linear offset, length; all on 4 bytes) and the byte runs.
pub(crate) struct RunSet {
    /// The word runs' device address (`table_bytes`).
    buf: Option<u64>,
    runs: std::sync::Arc<[[u64; 3]]>,
    bytes: std::sync::Arc<[[u64; 3]]>,
    /// True when `runs` have pairwise-disjoint tiled ranges `[r[0], r[0] + r[2])` (allows zero-copy slice dispatches).
    disjoint: bool,
}
fn split_runs(runs: Vec<[u64; 3]>) -> (Vec<[u64; 3]>, Vec<[u64; 3]>) {
    runs.into_iter().partition(|r| r[0] % 4 == 0 && r[1] % 4 == 0 && r[2] % 4 == 0)
}
/// The table `detile_rows.comp` reads for a texture and its run count, when the pass can take the
/// texture: every run's offsets and length on 4 bytes (the pass copies words; a shape with any run
/// off 4 bytes goes to the flat runs, whose byte runs buffer copies take), sums within 32 bits.
fn row_words(info: &frame::texture::TextureInfo) -> Option<(Vec<u32>, u32)> {
    let r = info.detile_row_runs().ok().filter(|r| r.count > 0 && r.count < 1 << 32)?;
    let aligned = r.pattern.iter().all(|p| p.iter().all(|v| v % 4 == 0)) && r.rows.iter().all(|w| w.iter().all(|v| v % 4 == 0));
    let max_t = r.rows.iter().map(|w| w[0]).max().unwrap_or(0) + r.pattern.iter().map(|p| p[0] + p[2]).max().unwrap_or(0);
    let max_l = r.rows.iter().map(|w| w[1]).max().unwrap_or(0) + r.pattern.iter().map(|p| p[1] + p[2]).max().unwrap_or(0);
    if !aligned || max_t >= 1 << 32 || max_l >= 1 << 32 {
        return None;
    }
    Some((r.words()?, r.count as u32))
}


/// Scales the persistent detile staging ring (`fill_ring`) by usable device-local VRAM and
/// `mip_drop` so low-VRAM GPUs or mip-dropped presets do not reserve a full 256 MiB ring (#503).
pub(crate) fn fill_ring_bytes(vram_bytes: u64, mip_drop: u32) -> u64 {
    if (vram_bytes > 0 && vram_bytes <= crate::arena::LOW_USABLE_VRAM_BYTES) || mip_drop >= 2 {
        64 << 20
    } else if (vram_bytes > 0 && vram_bytes <= (8 << 30)) || mip_drop >= 1 {
        128 << 20
    } else {
        256 << 20
    }
}

/// Scales the persistent texture `upload_ring` by usable device-local VRAM and whether
/// `VK_EXT_host_image_copy` is active (#503): `128 MiB` on `> 8 GiB` usable (unchanged on 16 GiB),
/// `64 MiB` on `<= 8 GiB` with HIC or `<= 6.2 GiB` without HIC, and `32 MiB` on `<= 6.2 GiB` with HIC.
pub(crate) fn upload_ring_bytes(vram_bytes: u64, has_host_image_copy: bool) -> u64 {
    if vram_bytes > 0 && vram_bytes <= crate::arena::LOW_USABLE_VRAM_BYTES {
        if has_host_image_copy { 32 << 20 } else { 64 << 20 }
    } else if vram_bytes > 0 && vram_bytes <= (8 << 30) && has_host_image_copy {
        64 << 20
    } else {
        128 << 20
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::d3d::ResourceDesc;
    use frame::texture::{TexKey, TextureInfo};

    /// tex-diff (vk-texdiff --shapes): a 256x256 R8 texture with its full chain (rec5 placed 0xb45fbc000)
    /// has runs off 4 bytes in its small levels. Word runs and byte runs together copy exactly what the
    /// CPU detile gives, and the word runs alone are what detile.comp may take.
    #[test]
    fn byte_runs_complete_the_word_runs() {
        for (format, layout) in [(61, 0x105), (49, 0x102), (56, 1), (61, 0x10a)] {
            let desc = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 0, format, samples: 1, quality: 0, layout, flags: 0 };
            let info = TextureInfo::build(TexKey::Object(1), desc, Some(0x10000), None, 0).unwrap();
            let frame::texture::Source::TitleMemory { tiled_bytes, .. } = info.source else { panic!() };
            let tiled: Vec<u8> = (0..tiled_bytes).map(|i| ((i * 31) >> 3) as u8).collect();
            let want = info.detile(&tiled).unwrap();
            let (words, bytes) = split_runs(info.detile_runs().unwrap());
            assert!(!bytes.is_empty(), "fmt {format} layout {layout:#x}: no byte runs");
            assert!(words.iter().all(|r| r[0] % 4 == 0 && r[1] % 4 == 0 && r[2] % 4 == 0));
            // Few byte runs (buffer copy regions), all in the small levels.
            assert!(bytes.len() < 256, "fmt {format} layout {layout:#x}: {} byte runs", bytes.len());
            let mut out = vec![0u8; want.len()];
            let mut seen = vec![false; want.len()];
            for [t, l, n] in words.iter().chain(&bytes) {
                for k in 0..*n as usize {
                    assert!(!seen[*l as usize + k], "runs overlap");
                    seen[*l as usize + k] = true;
                }
                out[*l as usize..][..*n as usize].copy_from_slice(&tiled[*t as usize..][..*n as usize]);
            }
            assert_eq!(out, want, "fmt {format} layout {layout:#x}");
            // No word a word run writes holds a byte of a byte run.
            let word_cover: std::collections::HashSet<u64> = words.iter().flat_map(|r| (r[1] / 4)..(r[1] + r[2]) / 4).collect();
            assert!(bytes.iter().all(|r| (r[1]..r[1] + r[2]).all(|b| !word_cover.contains(&(b / 4)))));
        }
    }

    #[test]
    fn xor_gpu_written_rt_source_none_is_host_rendered() {
        assert!(super::is_host_rendered_xor(
            1,
            frame::texture::Source::None("render target or depth in an XOR swizzle mode: host-rendered, no contents recorded"),
        ));
        assert!(!super::is_host_rendered_xor(
            0,
            frame::texture::Source::None("render target or depth in an XOR swizzle mode: host-rendered, no contents recorded"),
        ));
        assert!(!super::is_host_rendered_xor(
            1,
            frame::texture::Source::None("title memory outside the window"),
        ));
    }

    /// GPU probe (seconds, not run by `cargo test`: `cargo test --release -p vkback gpu_detile -- --ignored`
    /// through the GPU lock): detile.comp's word runs plus the byte runs' buffer copies, recorded by
    /// `record_detile` as the live fill does, give the CPU detile's bytes on the device, for full chains of
    /// 1-, 2-, 4- and 16-byte formats in the swizzle modes the title uses. Where the row table takes the
    /// shape (`row_words`: no byte runs), detile_rows.comp gives the same bytes.
    #[test]
    #[ignore = "GPU"]
    fn gpu_detile_matches_the_cpu_detile() {
        let d = dev::Dev::new().expect("device");
        let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/detile.spv")).as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let detile = unsafe {
            let m = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
            let pl = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).unwrap();
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/detile_rows.spv")).as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            let mr = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let cr = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(mr).name(c"main")).layout(pl);
            (d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).unwrap()[0], pl, d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[cr], None).unwrap()[0])
        };
        let (mut checked, mut rows_checked) = (0, 0);
        for (format, layout, w, h) in [(61, 0x105, 256, 256), (61, 0x102, 300, 77), (49, 0x105, 512, 512), (56, 1, 64, 64), (54, 0x10a, 1024, 512), (28, 0x105, 256, 128), (98, 0x109, 512, 512), (2, 0x102, 64, 32)] {
            let desc = ResourceDesc { dimension: 3, alignment: 0, width: w, height: h, depth_or_array: 1, mips: 0, format, samples: 1, quality: 0, layout, flags: 0 };
            let info = TextureInfo::build(TexKey::Object(1), desc, Some(0x10000), None, 0).unwrap();
            let frame::texture::Source::TitleMemory { tiled_bytes, .. } = info.source else { panic!() };
            let tiled: Vec<u8> = (0..tiled_bytes).map(|i| ((i * 2654435761) >> 13) as u8).collect();
            let want = info.detile(&tiled).unwrap();
            let (words, bytes) = split_runs(info.detile_runs().unwrap());
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let src = d.buffer(tiled_bytes, usage, true).unwrap();
            let lin = d.buffer(want.len() as u64 + 4, usage, true).unwrap();
            let rb = d.buffer(words.len() as u64 * 12 + 4, usage, true).unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(tiled.as_ptr(), src.ptr, tiled.len());
                std::ptr::write_bytes(lin.ptr, 0xee, want.len());
                let wv: Vec<u32> = words.iter().flat_map(|r| [r[0] as u32, r[1] as u32, r[2] as u32]).collect();
                std::ptr::copy_nonoverlapping(wv.as_ptr().cast::<u8>(), rb.ptr, wv.len() * 4);
            }
            let mut pc = [0u8; 32];
            pc[..8].copy_from_slice(&src.addr.to_le_bytes());
            pc[8..16].copy_from_slice(&lin.addr.to_le_bytes());
            pc[16..24].copy_from_slice(&rb.addr.to_le_bytes());
            pc[24..28].copy_from_slice(&(words.len() as u32).to_le_bytes());
            let work = [FillWork {
                dispatches: if words.is_empty() { vec![] } else { vec![(detile.0, pc, words.len() as u32)] },
                byte_copies: bytes.iter().map(|&[t, l, n]| (src.buf, vk::BufferCopy { src_offset: t, dst_offset: l, size: n })).collect(),
                lin: lin.buf,
                image: vk::Image::null(),
                regions: vec![],
                pieces: std::sync::Arc::from([]),
                lin_off: 0,
                bytes: want.len() as u64,
                partial: false,
                sampled: false,
                opt_layout: false,
            }];
            d.one_shot(|cb| unsafe {
                record_detile(&d, detile.1, cb, &work);
                let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[b], &[], &[]);
            })
            .unwrap();
            let got = unsafe { std::slice::from_raw_parts(lin.ptr, want.len()) };
            assert_eq!(got, &want[..], "fmt {format} layout {layout:#x} {w}x{h}: {} word runs {} byte runs", words.len(), bytes.len());
            checked += 1;
            // The row-factored pass over the same bytes, where it takes the shape (exactly the shapes without byte runs).
            let table = row_words(&info);
            assert_eq!(table.is_some(), bytes.is_empty(), "fmt {format} layout {layout:#x} {w}x{h}: row table against byte runs");
            if let Some((tw, count)) = table {
                assert_eq!(count as usize, words.len());
                let tb = d.buffer(tw.len() as u64 * 4, usage, true).unwrap();
                unsafe {
                    std::ptr::write_bytes(lin.ptr, 0xee, want.len());
                    std::ptr::copy_nonoverlapping(tw.as_ptr().cast::<u8>(), tb.ptr, tw.len() * 4);
                }
                pc[16..24].copy_from_slice(&tb.addr.to_le_bytes());
                pc[24..28].copy_from_slice(&count.to_le_bytes());
                let work = [FillWork { dispatches: vec![(detile.2, pc, count)], byte_copies: vec![], lin: lin.buf, image: vk::Image::null(), regions: vec![], pieces: std::sync::Arc::from([]), lin_off: 0, bytes: want.len() as u64, partial: false, sampled: false, opt_layout: false }];
                d.one_shot(|cb| unsafe {
                    record_detile(&d, detile.1, cb, &work);
                    let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                    d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[b], &[], &[]);
                })
                .unwrap();
                let got = unsafe { std::slice::from_raw_parts(lin.ptr, want.len()) };
                assert_eq!(got, &want[..], "rows: fmt {format} layout {layout:#x} {w}x{h}: {count} runs");
                rows_checked += 1;
                d.free_buf(tb);
            }
            for b in [src, lin, rb] {
                d.free_buf(b);
            }
        }
        assert_eq!(checked, 8);
        assert!(rows_checked >= 2, "only {rows_checked} shapes took the row table");
    }

    #[test]
    fn first_mapped_mip_detects_highest_mapped_level() {
        let desc = ResourceDesc { dimension: 3, alignment: 0, width: 512, height: 512, depth_or_array: 1, mips: 0, format: 61, samples: 1, quality: 0, layout: 0x105, flags: 0 };
        let info = TextureInfo::build(TexKey::Object(1), desc, Some(0x10000), None, 0).unwrap();
        let levels = info.level_ranges().expect("tiled layout has level ranges");
        let (m0_s, m0_e) = levels[0];
        let (m1_s, m1_e) = levels[1];
        assert!(levels.len() >= 2 && (m0_e <= m1_s || m1_e <= m0_s));
        let total = info.tiled_bytes.unwrap();
        assert_eq!(first_mapped_mip(&info, &[(0, total, 0x9000_0000)]), Some(0));
        assert_eq!(
            first_mapped_mip(
                &info,
                &[
                    (0, m0_s, 0x9000_0000),
                    (m0_s, m0_e - m0_s, ZERO_PIECE),
                    (m0_e, total - m0_e, 0x9000_0000 + m0_e),
                ],
            ),
            Some(1)
        );
        assert_eq!(first_mapped_mip(&info, &[(0, total, ZERO_PIECE)]), None);
    }

    #[test]
    fn fill_ring_bytes_scales_with_vram_and_mip_drop() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(fill_ring_bytes(16 * GIB, 0), 256 * MIB);
        assert_eq!(fill_ring_bytes(0, 0), 256 * MIB);
        assert_eq!(fill_ring_bytes(8 * GIB, 0), 128 * MIB);
        assert_eq!(fill_ring_bytes(16 * GIB, 1), 128 * MIB);
        assert_eq!(fill_ring_bytes(6 * GIB, 0), 64 * MIB);
        assert_eq!(fill_ring_bytes(6_200 * MIB, 0), 64 * MIB);
        assert_eq!(fill_ring_bytes(16 * GIB, 2), 64 * MIB);
        assert_eq!(upload_ring_bytes(16 * GIB, true), 128 * MIB);
        assert_eq!(upload_ring_bytes(0, true), 128 * MIB);
        assert_eq!(upload_ring_bytes(8 * GIB, false), 128 * MIB);
        assert_eq!(upload_ring_bytes(8 * GIB, true), 64 * MIB);
        assert_eq!(upload_ring_bytes(6_200 * MIB, false), 64 * MIB);
        assert_eq!(upload_ring_bytes(6_200 * MIB, true), 32 * MIB);
    }

    #[test]
    fn cached_fill_plan_full_and_partial_cache_and_map_gen_invalidation() {
        use vk::Handle;

        let mut runs = RunCaches::default();
        let img = vk::Image::from_raw(0x11);
        let other_img = vk::Image::from_raw(0x22);
        let addr = 0x8000_0000;
        let tiled_bytes = 0x40000;

        assert!(!should_cache_fill_plan(0, 0, tiled_bytes));
        assert!(!should_cache_fill_plan(0, 0x10000, tiled_bytes));
        assert!(should_cache_fill_plan(1, 0, tiled_bytes));
        assert!(should_cache_fill_plan(1, 0x10000, tiled_bytes));
        assert!(!should_cache_fill_plan(1, tiled_bytes, tiled_bytes));
        assert!(!should_cache_fill_plan(1, tiled_bytes + 1, tiled_bytes));

        // Full fill (`gaps == 0`) caches and hits at matching `map_gen`.
        runs.plan_cache.insert(
            1,
            std::sync::Arc::new(CachedFillPlan {
                image: img,
                address: addr,
                tiled_bytes,
                map_gen: 5,
                gaps: 0,
                partial_shape: 0,
                partial_min_lod: None,
                pieces: std::sync::Arc::from([(0, tiled_bytes, 0x9000_0000)]),
                backing: std::sync::Arc::from([(0x10_0000, tiled_bytes)]),
                byte_copies_rel: None,
            }),
        );
        let hit_full = runs.lookup_plan(Some(1), img, addr, tiled_bytes, 5).expect("full plan hits");
        assert_eq!(hit_full.gaps, 0);
        assert_eq!(hit_full.partial_min_lod, None);
        assert_eq!(hit_full.pieces.as_ref(), &[(0, tiled_bytes, 0x9000_0000)]);
        assert_eq!(hit_full.backing.as_ref(), &[(0x10_0000, tiled_bytes)]);

        // Invalidated by `map_gen` change, `map_gen == 0`, `image`, `address`, `tiled_bytes`, or `tex_id`.
        assert!(runs.lookup_plan(Some(1), img, addr, tiled_bytes, 6).is_none());
        assert!(runs.lookup_plan(Some(1), img, addr, tiled_bytes, 0).is_none());
        assert!(runs.lookup_plan(Some(1), other_img, addr, tiled_bytes, 5).is_none());
        assert!(runs.lookup_plan(Some(1), img, addr + 0x1000, tiled_bytes, 5).is_none());
        assert!(runs.lookup_plan(Some(1), img, addr, tiled_bytes + 0x1000, 5).is_none());
        assert!(runs.lookup_plan(None, img, addr, tiled_bytes, 5).is_none());

        // Partial fill (`0 < gaps < tiled_bytes`) caches post-`zero_pieces` `pieces` + `partial_shape` + `partial_min_lod` + `backing_held`.
        let zero_buf_addr = 0xDEAD_0000;
        runs.plan_cache.insert(
            2,
            std::sync::Arc::new(CachedFillPlan {
                image: img,
                address: addr,
                tiled_bytes,
                map_gen: 9,
                gaps: 0x10000,
                partial_shape: 0,
                partial_min_lod: Some(2),
                pieces: std::sync::Arc::from([(0, 0x10000, zero_buf_addr), (0x10000, 0x30000, 0x9001_0000)]),
                backing: std::sync::Arc::from([(0x20_0000, 0x30000)]),
                byte_copies_rel: Some(std::sync::Arc::from([(vk::Buffer::from_raw(0x55), 0x400, 0x80, 64)])),
            }),
        );
        let hit_partial = runs.lookup_plan(Some(2), img, addr, tiled_bytes, 9).expect("partial plan hits");
        assert_eq!(hit_partial.gaps, 0x10000);
        assert_eq!(hit_partial.partial_shape, 0);
        assert_eq!(hit_partial.partial_min_lod, Some(2));
        assert_eq!(hit_partial.pieces.as_ref(), &[(0, 0x10000, zero_buf_addr), (0x10000, 0x30000, 0x9001_0000)]);
        assert_eq!(hit_partial.backing.as_ref(), &[(0x20_0000, 0x30000)]);
        assert!(hit_partial.byte_copies_rel.is_some());
        assert!(runs.lookup_plan(Some(2), img, addr, tiled_bytes, 10).is_none());
    }

    #[test]
    fn materialize_byte_copies_adds_lin_off_without_umem_lookup() {
        use vk::Handle;
        let b1 = vk::Buffer::from_raw(0x111);
        let b2 = vk::Buffer::from_raw(0x222);
        let rel = [(b1, 0x100, 0x20, 64), (b2, 0x0, 0x80, 16)];
        let got = materialize_byte_copies(&rel, 0x4000);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].0, b1);
        assert_eq!((got[0].1.src_offset, got[0].1.dst_offset, got[0].1.size), (0x100, 0x4020, 64));
        assert_eq!(got[1].0, b2);
        assert_eq!((got[1].1.src_offset, got[1].1.dst_offset, got[1].1.size), (0x0, 0x4080, 16));
    }

    #[test]
    fn partial_min_lod_reconciles_across_partial_and_full_cache_hits() {
        use vk::Handle;

        let mut partial_min_lod = std::collections::HashMap::new();
        let img = vk::Image::from_raw(0x33);

        // First partial miss/hit inserts clamped mip 2 -> changed.
        assert!(reconcile_partial_min_lod_map(&mut partial_min_lod, img, Some(2)));
        assert_eq!(partial_min_lod.get(&img).copied(), Some(2));

        // Repeated partial cache hit with identical mip 2 -> unchanged (no spurious epoch bump/retry).
        assert!(!reconcile_partial_min_lod_map(&mut partial_min_lod, img, Some(2)));
        assert_eq!(partial_min_lod.get(&img).copied(), Some(2));

        // New map_gen partial fill narrows clamp to mip 1 -> changed.
        assert!(reconcile_partial_min_lod_map(&mut partial_min_lod, img, Some(1)));
        assert_eq!(partial_min_lod.get(&img).copied(), Some(1));

        // Transition to `gaps == 0` (or `partial_min_lod == None`) clears clamp -> changed.
        assert!(reconcile_partial_min_lod_map(&mut partial_min_lod, img, None));
        assert!(!partial_min_lod.contains_key(&img));

        // Repeated `gaps == 0` cache hit -> unchanged.
        assert!(!reconcile_partial_min_lod_map(&mut partial_min_lod, img, None));
    }

    #[test]
    fn host_image_copy_round_trip_bc1_bc7_and_rgba8() {
        let tmp = std::env::temp_dir().join(format!("vkback-hic-roundtrip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let tools = crate::Tools::offline(
            crate::shader::Containers::Store(None),
            tmp.join("tr.sqlite"),
            tmp.join("translate-dir"),
            tmp.join("dxil-probe"),
        );
        let cfg = crate::Config {
            tools,
            capture: tmp.clone(),
            shaders: Vec::new(),
            skip_upload: Default::default(),
            heap_slots: 64,
            heap_addrs: Default::default(),
        };
        let mut be = crate::VulkanBackend::new(cfg).expect("VulkanBackend::new for HIC test");
        if be.d.host_image_copy.as_ref().is_none_or(|h| !h.vram_safe) {
            let _ = std::fs::remove_dir_all(&tmp);
            return;
        }

        for (idx, (dxgi_fmt, vk_fmt, w, h, mips)) in [
            (28u32, vk::Format::R8G8B8A8_UNORM, 32u64, 16u32, 3u16),
            (71u32, vk::Format::BC1_RGBA_UNORM_BLOCK, 32u64, 32u32, 3u16),
            (99u32, vk::Format::BC7_SRGB_BLOCK, 32u64, 32u32, 3u16),
        ]
        .into_iter()
        .enumerate()
        {
            assert!(
                be.d.format_host_image_transfer(vk_fmt),
                "expected HOST_IMAGE_TRANSFER_EXT support for {vk_fmt:?}"
            );
            let id = 0x5100 + idx as u64;
            let desc = ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: w,
                height: h,
                depth_or_array: 1,
                mips,
                format: dxgi_fmt,
                samples: 1,
                quality: 0,
                layout: 0,
                flags: 0,
            };
            let key = TexKey::Object(id);
            let info = TextureInfo::build(key, desc, None, None, 0).expect("TextureInfo::build");
            let data: Vec<u8> = (0..info.contents_bytes as usize)
                .map(|i| ((i.wrapping_mul(131)) ^ (i >> 5) ^ (0x3D + idx * 17)) as u8)
                .collect();
            let info_p = info.clone();
            let data_p = data.clone();
            be.set_texture_provider(Box::new(move |_| Some((info_p.clone(), Some(data_p.clone())))));

            let before_hic = be.res.host_image_copies.0;
            let before_cpu = be.res.cpu_uploads.0;
            let img = be.make_image(&desc, id, Some(key)).expect("make_image");
            assert!(img.host_transfer);
            assert_eq!(be.res.host_image_copies.0, before_hic + 1);
            assert_eq!(be.res.cpu_uploads.0, before_cpu);
            assert!(!be.res.texw.has_pending_img_setup());

            let rb = be
                .d
                .buffer_readback(data.len() as u64, vk::BufferUsageFlags::TRANSFER_DST)
                .expect("readback buf");
            let copies: Vec<vk::BufferImageCopy> = info
                .subresources
                .iter()
                .map(|s| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(s.offset)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .mip_level(s.mip)
                                .base_array_layer(s.layer)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D {
                            width: s.width,
                            height: s.height,
                            depth: s.depth.max(1),
                        })
                })
                .collect();
            be.d.one_shot(|cb| unsafe {
                let to_xfer = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::HOST)
                    .src_access_mask(vk::AccessFlags2::HOST_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(img.image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(img.mips)
                            .layer_count(img.layers),
                    );
                be.d.dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_xfer)),
                );
                be.d.dev.cmd_copy_image_to_buffer(
                    cb,
                    img.image,
                    vk::ImageLayout::GENERAL,
                    rb.buf,
                    &copies,
                );
                let to_host = vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)
                    .buffer(rb.buf)
                    .size(vk::WHOLE_SIZE);
                be.d.dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().buffer_memory_barriers(std::slice::from_ref(&to_host)),
                );
            })
            .expect("one_shot readback");
            let got = unsafe { std::slice::from_raw_parts(rb.ptr, data.len()) };
            assert_eq!(got, &data[..], "mip-chain mismatch for {vk_fmt:?}");
            be.d.free_buf(rb);
            unsafe {
                be.d.dev.destroy_image(img.image, None);
                if img.mem != vk::DeviceMemory::null() {
                    be.d.dev.free_memory(img.mem, None);
                }
            }
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn host_image_copy_falls_back_when_disabled_or_not_fresh() {
        let tmp = std::env::temp_dir().join(format!("vkback-hic-fallback-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let tools = crate::Tools::offline(
            crate::shader::Containers::Store(None),
            tmp.join("tr.sqlite"),
            tmp.join("translate-dir"),
            tmp.join("dxil-probe"),
        );
        let cfg = crate::Config {
            tools,
            capture: tmp.clone(),
            shaders: Vec::new(),
            skip_upload: Default::default(),
            heap_slots: 64,
            heap_addrs: Default::default(),
        };
        let mut be = crate::VulkanBackend::new(cfg).expect("VulkanBackend::new for fallback test");
        let id = 0x5200u64;
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array: 1,
            mips: 1,
            format: 28,
            samples: 1,
            quality: 0,
            layout: 0,
            flags: 0,
        };
        let key = TexKey::Object(id);
        let info = TextureInfo::build(key, desc, None, None, 0).expect("TextureInfo::build");
        let data = vec![0xA5u8; info.contents_bytes as usize];
        let mut img = be.make_image(&desc, id, None).expect("make_image");

        // `fresh_image = false` (mid-frame refresh) must bypass VK_EXT_host_image_copy even if `img.host_transfer` is true.
        img.host_transfer = true;
        let before_hic = be.res.host_image_copies.0;
        let before_cpu = be.res.cpu_uploads.0;
        be.upload_info(&img, &info, &data, false).expect("fallback upload (not fresh)");
        assert_eq!(be.res.host_image_copies.0, before_hic);
        assert_eq!(be.res.cpu_uploads.0, before_cpu + 1);

        // `host_transfer = false` even with `fresh_image = true` must take staging upload.
        img.host_transfer = false;
        be.upload_info(&img, &info, &data, true).expect("fallback upload (host_transfer=false)");
        assert_eq!(be.res.host_image_copies.0, before_hic);
        assert_eq!(be.res.cpu_uploads.0, before_cpu + 2);

        let _ = be.d.one_shot(|_| {});
        unsafe {
            be.d.dev.destroy_image(img.image, None);
            if img.mem != vk::DeviceMemory::null() {
                be.d.dev.free_memory(img.mem, None);
            }
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn multi_piece_row_and_flat_split_helpers() {
        assert!(!pieces_fit_u32_words(&[]));
        assert!(!pieces_fit_u32_words(&[(4, 16, 0x1000)]));
        assert!(!pieces_fit_u32_words(&[(0, 16, 0x1000), (20, 16, 0x2000)]));
        assert!(!pieces_fit_u32_words(&[(0, 14, 0x1000), (14, 18, 0x2000)]));
        assert!(!pieces_fit_u32_words(&[(0, u64::from(u32::MAX) + 1, 0x1000)]));

        let pieces = [(0u64, 64u64, 0x1_0000_0040u64), (64, 32, 0x2_0000_0080)];
        assert!(pieces_fit_u32_words(&pieces));
        let mut table = Vec::new();
        encode_piece_table(&pieces, &mut table);
        assert_eq!(
            table,
            vec![
                2, 0,
                0, 64, 0x0000_0040, 1,
                64, 96, 0x0000_0080, 2,
            ]
        );

        let runs = [[10u64, 100, 12], [24, 200, 8], [32, 300, 16], [52, 400, 12]];
        let mut clipped = Vec::new();
        // Straddles start of run 0 and end of run 2; run 1 is wholly interior.
        assert_eq!(split_disjoint_piece_runs(&runs, 14, 40, &mut clipped), (1, 2));
        assert_eq!(clipped, vec![0, 104, 8, 18, 300, 8]);
        // Single run straddling both start and end boundaries -> no double-counted interior range.
        assert_eq!(split_disjoint_piece_runs(&runs, 14, 18, &mut clipped), (1, 1));
        assert_eq!(clipped, vec![0, 104, 4]);
        // Empty overlap.
        assert_eq!(split_disjoint_piece_runs(&runs, 48, 52, &mut clipped), (0, 0));
        assert!(clipped.is_empty());
    }

    #[test]
    fn gpu_detile_multi_piece_matches_cpu_detile() {
        let tmp = std::env::temp_dir().join(format!("vkback-detile-multi-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let tools = crate::Tools::offline(
            crate::shader::Containers::Store(None),
            tmp.join("tr.sqlite"),
            tmp.join("translate-dir"),
            tmp.join("dxil-probe"),
        );
        let cfg = crate::Config {
            tools,
            capture: tmp.clone(),
            shaders: Vec::new(),
            skip_upload: Default::default(),
            heap_slots: 64,
            heap_addrs: Default::default(),
        };
        let be = crate::VulkanBackend::new(cfg).expect("VulkanBackend::new for multi-piece detile test");
        assert_ne!(be.res.runs.rows_multi_pipe, vk::Pipeline::null());
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;

        // 1. Multi-piece RowRuns (`detile_rows_multi.comp`) on both swizzled (0x105) and linear (1) RGBA8.
        for layout in [0x105u32, 1u32] {
            let desc = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 0, format: 28, samples: 1, quality: 0, layout, flags: 0 };
            let info = TextureInfo::build(TexKey::Object(1), desc, Some(0x10000), None, 0).unwrap();
            let frame::texture::Source::TitleMemory { tiled_bytes, .. } = info.source else { panic!() };
            let tiled: Vec<u8> = (0..tiled_bytes).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
            let want = info.detile(&tiled).unwrap();
            let (tw, count) = row_words(&info).expect("RGBA8 fits row_words");
            let tb = be.d.buffer(tw.len() as u64 * 4, usage, true).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(tw.as_ptr().cast::<u8>(), tb.ptr, tw.len() * 4) };

            // Split with odd 4-byte-aligned cuts to exercise both fast-path single-piece and mid-run straddles.
            let cuts = [0u64, 4100, 16384, tiled_bytes / 2 + 12, (tiled_bytes * 3 / 4) & !3, tiled_bytes];
            let mut piece_bufs = Vec::new();
            let mut pieces = Vec::new();
            for win in cuts.windows(2) {
                let (s, e) = (win[0], win[1]);
                if e <= s {
                    continue;
                }
                let pad = 64u64;
                let buf = be.d.buffer(pad + (e - s), usage, true).unwrap();
                unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr().add(s as usize), buf.ptr.add(pad as usize), (e - s) as usize) };
                pieces.push((s, e - s, buf.addr + pad));
                piece_bufs.push(buf);
            }
            assert!(pieces_fit_u32_words(&pieces));
            let mut pt_words = Vec::new();
            encode_piece_table(&pieces, &mut pt_words);
            let pb = be.d.buffer(pt_words.len() as u64 * 4, usage, true).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(pt_words.as_ptr().cast::<u8>(), pb.ptr, pt_words.len() * 4) };
            let lin = be.d.buffer(want.len() as u64 + 4, usage, true).unwrap();
            unsafe { std::ptr::write_bytes(lin.ptr, 0xCC, want.len()) };

            let mut pc = [0u8; 32];
            pc[..8].copy_from_slice(&pb.addr.to_le_bytes());
            pc[8..16].copy_from_slice(&lin.addr.to_le_bytes());
            pc[16..24].copy_from_slice(&tb.addr.to_le_bytes());
            pc[24..28].copy_from_slice(&count.to_le_bytes());
            let work = [FillWork {
                dispatches: vec![(be.res.runs.rows_multi_pipe, pc, count)],
                byte_copies: vec![],
                lin: lin.buf,
                image: vk::Image::null(),
                regions: vec![],
                pieces: std::sync::Arc::from([]),
                lin_off: 0,
                bytes: want.len() as u64,
                partial: false,
                sampled: true,
                opt_layout: false,
            }];
            be.d.one_shot(|cb| unsafe {
                record_detile(&be.d, be.pipes.detile.1, cb, &work);
                let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                be.d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[b], &[], &[]);
            }).unwrap();
            let got = unsafe { std::slice::from_raw_parts(lin.ptr, want.len()) };
            assert_eq!(got, &want[..], "detile_rows_multi mismatch layout={layout:#x}");
            for b in piece_bufs {
                be.d.free_buf(b);
            }
            for b in [tb, pb, lin] {
                be.d.free_buf(b);
            }
        }

        // 2. Zero-copy flat-run slice dispatch (`rb_addr + i0 * 12`) + clipped boundary dispatch.
        let desc = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 0, format: 61, samples: 1, quality: 0, layout: 0x105, flags: 0 };
        let info = TextureInfo::build(TexKey::Object(2), desc, Some(0x10000), None, 0).unwrap();
        let frame::texture::Source::TitleMemory { tiled_bytes, .. } = info.source else { panic!() };
        let tiled: Vec<u8> = (0..tiled_bytes).map(|i| (i.wrapping_mul(1103515245) >> 9) as u8).collect();
        let want = info.detile(&tiled).unwrap();
        let (mut word_runs, byte_runs) = split_runs(info.detile_runs().unwrap());
        word_runs.sort_unstable_by_key(|r| r[0]);
        assert!(word_runs.windows(2).all(|w| w[0][0] + w[0][2] <= w[1][0]));
        let wv: Vec<u32> = word_runs.iter().flat_map(|r| [r[0] as u32, r[1] as u32, r[2] as u32]).collect();
        let rb = be.d.buffer(wv.len() as u64 * 4, usage, true).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(wv.as_ptr().cast::<u8>(), rb.ptr, wv.len() * 4) };
        let lin = be.d.buffer(want.len() as u64 + 4, usage, true).unwrap();
        unsafe { std::ptr::write_bytes(lin.ptr, 0xAA, want.len()) };

        let cuts = [0u64, 4100, 16384, (tiled_bytes * 3 / 4) & !3, tiled_bytes];
        let mut piece_bufs = Vec::new();
        let mut dispatches = Vec::new();
        let mut clipped_bufs = Vec::new();
        let mut clipped = Vec::new();
        let mut pieces = Vec::new();
        for win in cuts.windows(2) {
            let (s, e) = (win[0], win[1]);
            let pad = 64u64;
            let buf = be.d.buffer(pad + (e - s), usage, true).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr().add(s as usize), buf.ptr.add(pad as usize), (e - s) as usize) };
            let dev_addr = buf.addr + pad;
            pieces.push((s, e - s, buf.buf));
            piece_bufs.push(buf);
            let (i0, i1) = split_disjoint_piece_runs(&word_runs, s, e, &mut clipped);
            if i0 < i1 {
                let mut pc = [0u8; 32];
                pc[..8].copy_from_slice(&(dev_addr - s).to_le_bytes());
                pc[8..16].copy_from_slice(&lin.addr.to_le_bytes());
                pc[16..24].copy_from_slice(&(rb.addr + (i0 as u64) * 12).to_le_bytes());
                pc[24..28].copy_from_slice(&((i1 - i0) as u32).to_le_bytes());
                dispatches.push((be.pipes.detile.0, pc, (i1 - i0) as u32));
            }
            if !clipped.is_empty() {
                let cb = be.d.buffer(clipped.len() as u64 * 4, usage, true).unwrap();
                unsafe { std::ptr::copy_nonoverlapping(clipped.as_ptr().cast::<u8>(), cb.ptr, clipped.len() * 4) };
                let mut pc = [0u8; 32];
                pc[..8].copy_from_slice(&dev_addr.to_le_bytes());
                pc[8..16].copy_from_slice(&lin.addr.to_le_bytes());
                pc[16..24].copy_from_slice(&cb.addr.to_le_bytes());
                pc[24..28].copy_from_slice(&((clipped.len() / 3) as u32).to_le_bytes());
                dispatches.push((be.pipes.detile.0, pc, (clipped.len() / 3) as u32));
                clipped_bufs.push(cb);
            }
        }
        let mut byte_copies = Vec::new();
        for [t, l, n] in byte_runs {
            let &(s, _, buf) = pieces.iter().find(|&&(s, plen, _)| t >= s && t + n <= s + plen).expect("byte run in one piece");
            byte_copies.push((buf, vk::BufferCopy { src_offset: 64 + (t - s), dst_offset: l, size: n }));
        }
        let work = [FillWork {
            dispatches,
            byte_copies,
            lin: lin.buf,
            image: vk::Image::null(),
            regions: vec![],
            pieces: std::sync::Arc::from([]),
            lin_off: 0,
            bytes: want.len() as u64,
            partial: false,
            sampled: true,
            opt_layout: false,
        }];
        be.d.one_shot(|cb| unsafe {
            record_detile(&be.d, be.pipes.detile.1, cb, &work);
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            be.d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[b], &[], &[]);
        }).unwrap();
        let got = unsafe { std::slice::from_raw_parts(lin.ptr, want.len()) };
        assert_eq!(got, &want[..], "flat-run zero-copy multi-piece mismatch");
        for b in piece_bufs.into_iter().chain(clipped_bufs) {
            be.d.free_buf(b);
        }
        for b in [rb, lin] {
            be.d.free_buf(b);
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
