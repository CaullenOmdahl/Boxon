//! `<shot>.dump`: raw contents of images picked by description, at a present (live runs).
//!
//! Why a home-made dump (AGENTS.md rule 19): a RenderDoc world capture does not replay on this PC
//! (running-the-game.md, "Replay RAM is the blocker"), and image ids are title handles that differ
//! between runs, so images are picked by size and format instead. Each line of the file is
//! `<width>x<height> <vk format>` (as `{:?}` prints it, e.g. `2560x1440 R32G32_UINT`); every image
//! of that description is read (mip 0, layer 0, each aspect) into
//! `<shot>.dump-<id>-<aspect>.raw`, tightly packed, and logged with its size and texel size.
//! A line `buffer <bytes>` reads every buffer resource of that size from title memory (in place:
//! what the GPU wrote, read by the CPU through `live::peek_small`) into `<shot>.dump-<id>-buffer.raw`,
//! logged with its count of non-zero words; unreadable pieces stay zero. A line `addr <hex> <bytes>`
//! reads that title memory range the same way (placed buffer views have no buffer resource) into
//! `<shot>.dump-<hex>-buffer.raw`.

use crate::*;

impl VulkanBackend {
    /// Reads the images `spec` names (see the module doc) into files next to `base`; one log line each.
    pub fn dump_images(&mut self, base: &std::path::Path, spec: &str) -> Vec<String> {
        let want: Vec<(u32, u32, String)> = spec
            .lines()
            .filter_map(|l| {
                let (size, f) = l.trim().split_once(' ')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, f.trim().to_string()))
            })
            .collect();
        let picked: Vec<u64> = self
            .res
            .images
            .iter()
            .filter(|(_, i)| want.iter().any(|(w, h, f)| i.desc.width as u32 == *w && i.desc.height == *h && format!("{:?}", i.fmt) == *f))
            .map(|(&id, _)| id)
            .collect();
        let mut out = vec![format!("vkback live: dump of {} images for {} descriptions", picked.len(), want.len())];
        let sizes: Vec<u64> = spec.lines().filter_map(|l| l.trim().strip_prefix("buffer ")?.trim().parse().ok()).collect();
        let bufs: Vec<(u64, u64, u64)> = self.res.buffers.iter().filter(|(_, v)| sizes.contains(&v.1)).map(|(&id, &(base, size))| (id, base, size)).collect();
        let ranges: Vec<(u64, u64, u64)> = spec
            .lines()
            .filter_map(|l| {
                let mut it = l.trim().strip_prefix("addr ")?.split_whitespace();
                let a = u64::from_str_radix(it.next()?.trim_start_matches("0x"), 16).ok()?;
                Some((a, a, it.next()?.parse().ok()?))
            })
            .collect();
        for (id, addr, size) in bufs.into_iter().chain(ranges) {
            let mut bytes = vec![0u8; size as usize];
            let mut unreadable = 0u64;
            for (i, chunk) in bytes.chunks_mut(32768).enumerate() {
                if !crate::live::peek_small(addr + i as u64 * 32768, chunk) {
                    chunk.fill(0);
                    unreadable += chunk.len() as u64;
                }
            }
            let nonzero = bytes.as_chunks::<4>().0.iter().filter(|w| **w != [0, 0, 0, 0]).count();
            let path = format!("{}.dump-{id:x}-buffer.raw", base.display());
            let _ = std::fs::write(&path, &bytes);
            out.push(format!("  dump buffer {id:#x} at {addr:#x}: {size} B, {nonzero} non-zero words, {unreadable} B unreadable -> {path}"));
        }
        for id in picked {
            let img = self.res.images[&id];
            let aspects: &[(vk::ImageAspectFlags, &str, u64)] = match img.fmt {
                vk::Format::D16_UNORM_S8_UINT => &[(vk::ImageAspectFlags::DEPTH, "depth", 2), (vk::ImageAspectFlags::STENCIL, "stencil", 1)],
                vk::Format::D32_SFLOAT_S8_UINT => &[(vk::ImageAspectFlags::DEPTH, "depth", 4), (vk::ImageAspectFlags::STENCIL, "stencil", 1)],
                vk::Format::D16_UNORM => &[(vk::ImageAspectFlags::DEPTH, "depth", 2)],
                vk::Format::D32_SFLOAT => &[(vk::ImageAspectFlags::DEPTH, "depth", 4)],
                _ if img.depth => &[],
                _ => &[(vk::ImageAspectFlags::COLOR, "color", u64::from(img.bpp))],
            };
            for &(aspect, name, bpp) in aspects {
                let (w, h) = (img.desc.width as u32, img.desc.height.max(1));
                let size = u64::from(w) * u64::from(h) * bpp;
                let line = match self.read_aspect(img.image, aspect, w, h, size) {
                    Ok(bytes) => {
                        let path = format!("{}.dump-{id:x}-{name}.raw", base.display());
                        let _ = std::fs::write(&path, &bytes);
                        format!("  dump {id:#x} {w}x{h} {:?} {name} {bpp} B/texel -> {path}", img.fmt)
                    }
                    Err(e) => format!("  dump {id:#x} {name}: {e}"),
                };
                out.push(line);
            }
        }
        out
    }

    /// Mip 0, layer 0 of one aspect of `image` (in its resting layout), after all work submitted so far.
    fn read_aspect(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, w: u32, h: u32, size: u64) -> Result<Vec<u8>, String> {
        let st = self.d.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, true)?;
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
            .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
        let opt_layout = self.res.opt_layout_images.contains(&image);
        let r = self.one_shot_timed(|cb| unsafe {
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ);
            self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[b], &[], &[]);
            if opt_layout {
                let to_src = crate::optlayout::to_transfer_src(image);
                self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_src)));
            }
            self.vk.cmd_copy_image_to_buffer(cb, image, crate::optlayout::transfer_src_layout(opt_layout), st.buf, &[region]);
            if opt_layout {
                let to_rest = crate::optlayout::from_transfer_src(image);
                self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest)));
            }
        });
        let out = r.map(|_| {
            let mut out = vec![0u8; size as usize];
            unsafe { std::ptr::copy_nonoverlapping(st.ptr, out.as_mut_ptr(), size as usize) };
            out
        });
        self.d.free_buf(st);
        out
    }
}

impl VulkanBackend {
    /// `VKB_WATCH_SAVE=<dir>` (with `VKB_WATCH_SHADER`, per-op mode): the title memory at each root view
    /// of a watched op, as it is before the op runs (per-op mode waits for every earlier op), into
    /// `<dir>/roots-<n>-<shader hash, 8 digits>-s<slot>-<address>.raw` (and `-c<slot>w<word>-` for an
    /// address among its root constants): the first 1 MiB, or
    /// `VKB_WATCH_ROOT_KB`; the first 160 watched ops of a run. A root view is an address without a
    /// length, so the length is a guess; unreadable pieces stay zero and are counted in the log line.
    /// Why home-made (rule 19): the structure builder's stages take their inputs by address from
    /// root views (instance descriptions, structure headers, geometry tables), which no capture
    /// tool decodes. Written on the renderer thread, in the traced frame only (rule 31: that frame
    /// already waits for the GPU after every op). Owner: greenfield/instance-node (gi-chain);
    /// reason: where the builder's stages get the addresses they follow; removal: with `VKB_WATCH_SAVE`.
    pub(crate) fn watch_roots(&self, dir: &str, after: bool) {
        static OPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let addresses = |me: &Self| {
            let rv = me.rec.iter_root_views();
            let mut roots: Vec<_> = rv.iter().map(|(k, a)| (format!("s{}", k.1), *a)).collect();
            // Addresses the op gets as root constants (a builder stage's structure, scratch and
            // instance-description addresses): two words that read as a title address above 4 GiB.
            for (k, w) in me.rec.iter_root_consts() {
                for (i, p) in w.windows(2).enumerate() {
                    if (1..0x20).contains(&p[1]) && p[0] != 0 {
                        roots.push((format!("c{}w{i}", k.1), u64::from(p[0]) | u64::from(p[1]) << 32));
                    }
                }
            }
            roots.sort();
            roots
        };
        let mut roots = addresses(self);
        // VKB_WATCH_ROOT_AT=<addr hex>[:<len hex>][,...]: only the ops with a root view in one of these
        // ranges (4 KiB without a length), all of them (not the first 160), and their views after the op as well
        // (`-after-` files; rtcheck.rs asks). Owner, reason and removal as VKB_WATCH_SAVE below; why:
        // a build's stages run batched over many structures, so one structure's stages are far apart.
        let hex = |t: &str| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok();
        let only: Vec<(u64, u64)> = crate::envc!("VKB_WATCH_ROOT_AT").ok().map_or(vec![], |v| {
            v.split(',').filter_map(|r| { let (a, l) = r.split_once(':').unwrap_or((r, "1000")); Some((hex(a)?, hex(l)?)) }).collect()
        });
        let rv = self.rec.iter_root_views();
        if !only.is_empty() {
            if !rv.iter().any(|(_, a)| only.iter().any(|&(o, l)| *a >= o && *a < o + l)) {
                return;
            }
        } else if after {
            return;
        }
        let n = if after { OPS.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(1) } else { OPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) };
        if only.is_empty() && n >= 160 {
            return;
        }
        let tag = if after { "after-" } else { "" };
        let len = crate::envc!("VKB_WATCH_ROOT_KB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024) << 10;
        let _ = std::fs::create_dir_all(dir);
        let desc = self.pipeline_desc(self.rec.cur_pipeline);
        let hash: String = desc.split(':').nth(1).unwrap_or("?").chars().take(8).collect();
        eprintln!("[roots] op {n} {tag}{hash} views {:x?} constants {:x?}", rv, self.rec.iter_root_consts());
        roots.dedup_by_key(|r| r.1);
        for (slot, a) in roots {
            if a == 0 {
                continue;
            }
            let mut bytes = vec![0u8; len];
            let mut bad = 0;
            for (i, c) in bytes.chunks_mut(32768).enumerate() {
                if !crate::live::peek_small(a + i as u64 * 32768, c) {
                    c.fill(0);
                    bad += c.len();
                }
            }
            let path = format!("{dir}/roots-{n:03}-{tag}{hash}-{slot}-{a:x}.raw");
            let _ = std::fs::write(&path, &bytes);
            eprintln!("[roots] op {n} {hash} slot {slot} {a:#x}+{len:#x}: {bad} B unreadable -> {path}");
        }
    }

    /// `VKB_WATCH_SAVE=<dir>` (with `VKB_WATCH_SHADER`, per-op mode): for the first two watched ops of a
    /// run, every slot within 64 of a push word read as a byte offset (bindless tables: the hair strand
    /// shader 1df91ec8 reads slots word8/32 + 15/18/21/29) is logged, buffer views are written whole
    /// (up to 128 MiB, through `live::peek_small`) to `<dir>/op<n>-slot<k>.raw`, and texture slots
    /// get their image's description and mip 0 (`<dir>/op<n>-slot<k>-img.raw`). Why home-made (rule
    /// 19): RenderDoc does not replay the world here, and the views are bindless slots picked by
    /// push words. Owner: greenfield/textures-5; reason: the hair strands' inputs; removal: when the
    /// hair draws.
    pub(crate) fn watch_save(&mut self, words: &[u32]) {
        let Ok(dir) = crate::envc!("VKB_WATCH_SAVE") else { return };
        self.watch_roots(dir, false);
        if self.watch_saved >= 2 {
            return;
        }
        let n = self.watch_saved;
        self.watch_saved += 1;
        let _ = std::fs::create_dir_all(dir);
        let mut seen = std::collections::BTreeSet::new();
        for (wi, w) in words.iter().copied().enumerate().filter(|&(_, w)| w != 0 && w < (1 << 26)) {
            for k in w / 32..w / 32 + 64 {
                let Some(d) = self.desc.slot_dbg.get(&k).cloned() else { continue };
                if !seen.insert(k) {
                    continue;
                }
                eprintln!("[save] op {n} word {wi} {w:#x} +{} slot {k}: {d}", k - w / 32);
                let decoded = d.split("=> buffer 0x").nth(1).and_then(|r| {
                    let (a, l) = r.split_once("+0x")?;
                    Some((u64::from_str_radix(a, 16).ok()?, u64::from_str_radix(l.split_whitespace().next()?, 16).ok()?))
                });
                if let Some((a, len)) = decoded {
                    let len = len.min(128 << 20) as usize;
                    let mut bytes = vec![0u8; len];
                    let mut bad = 0;
                    for (i, c) in bytes.chunks_mut(32768).enumerate() {
                        if !crate::live::peek_small(a + i as u64 * 32768, c) {
                            c.fill(0);
                            bad += c.len();
                        }
                    }
                    let nz = bytes.as_chunks::<4>().0.iter().filter(|x| **x != [0, 0, 0, 0]).count();
                    let path = format!("{dir}/op{n}-slot{k}.raw");
                    let _ = std::fs::write(&path, &bytes);
                    eprintln!("[save]   buffer {a:#x}+{len:#x}: {nz} non-zero words, {bad} B unreadable -> {path}");
                }
                // Evictable textures by `slot_img`, committed ones by the view's own resource id.
                let named = d.strip_prefix("Shader { resource: ").and_then(|r| r.split(',').next()?.parse::<u64>().ok());
                let id = self.res.slot_img.get(k as usize).copied().filter(|&i| i != 0).or(named).unwrap_or(0);
                if let Some(img) = (id != 0).then(|| self.res.images.get(&id).copied()).flatten() {
                    let placed = self.res.placed_keys.get(&id).map(|p| p.0);
                    eprintln!("[save]   image {id:#x} {}x{} {:?} mips {} base {} layers {} placed at {placed:x?}", img.desc.width, img.desc.height, img.fmt, img.mips, img.base, img.layers);
                    if !img.depth {
                        let (iw, ih) = (img.desc.width as u32, img.desc.height.max(1));
                        let size = u64::from(iw) * u64::from(ih) * u64::from(img.bpp);
                        match self.read_aspect(img.image, vk::ImageAspectFlags::COLOR, iw, ih, size) {
                            Ok(b) => {
                                let nz = b.iter().filter(|x| **x != 0).count();
                                let path = format!("{dir}/op{n}-slot{k}-img.raw");
                                let _ = std::fs::write(&path, &b);
                                eprintln!("[save]   image mip 0: {size} B, {nz} non-zero bytes -> {path}");
                            }
                            Err(e) => eprintln!("[save]   image read: {e}"),
                        }
                    }
                }
            }
        }
    }
}
