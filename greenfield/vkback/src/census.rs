//! Counts for the parity.md "next in line" gaps that are not ported yet (docs/learnings/parity.md,
//! coordinator 2026-11-27: count each in the cell before porting it). Each is a note ("census: ..."
//! in the issue list, counted, one example). A count goes with the port of its gap (rule 17).
use crate::*;

impl VulkanBackend {
    /// A draw: target and depth views
    /// whose format is not the one the pipeline was made for. The pipeline takes the title's own
    /// formats (frame::gfx `rt_formats`, `depth_format`); the PE side's host formats (boxon-gpu-vk
    /// resource.rs `pc_format` 118-120 -> 45-47, `target_format` 67 -> 10, 86/115 -> 28) are counted
    /// where they would have mismatched the view, as they did before vkback took the title's.
    pub(crate) fn census_draw(&mut self) {
        let pipe = self.rec.cur_pipeline;
        let Some(g) = self.pipes.pipelines.get(&pipe).and_then(|p| p.graphics.as_deref()) else {
            return;
        };
        let (count, rt_formats, host_rt_formats, depth_format, host_depth_format) =
            (g.rt_count, g.rt_formats, g.host_rt_formats, g.depth_format, g.host_depth_format);
        let n = (count as usize).min(8).min(self.rec.targets.len());
        let vkf = |f: u32, depth: bool| fmt::dxgi(f, depth).map_or(vk::Format::UNDEFINED, |f| f.0);
        for i in 0..n {
            let t = self.rec.targets[i];
            let have = self.target_sub(&t).map(|s| s.1).unwrap_or(vk::Format::UNDEFINED);
            if have == vk::Format::UNDEFINED {
                continue;
            }
            let (made, host) = (vkf(rt_formats[i], false), vkf(host_rt_formats[i], false));
            if have != made {
                self.note("census: target view format differs from the pipeline's", || format!("pipeline {pipe:#x} rt {i}: pipeline {} {made:?}, view {have:?}", rt_formats[i]));
            }
            if have != host {
                self.note("census: target view the PE side's stand-in format would have mismatched", || format!("pipeline {pipe:#x} rt {i}: title {} host {} {host:?}, view {have:?}", rt_formats[i], host_rt_formats[i]));
            }
        }
        if let Some(t) = self.rec.depth_target {
            let have = self.target_sub(&t).map(|s| s.1).unwrap_or(vk::Format::UNDEFINED);
            let (made, host) = (vkf(depth_format, true), vkf(host_depth_format, true));
            if have != vk::Format::UNDEFINED && have != made {
                self.note("census: depth view format differs from the pipeline's", || format!("pipeline {pipe:#x}: pipeline {} {made:?}, view {have:?}", depth_format));
            }
            if have != vk::Format::UNDEFINED && host != have {
                self.note("census: depth view the PE side's stand-in format would have mismatched", || format!("pipeline {pipe:#x}: title {} host {} {host:?}, view {have:?}", depth_format, host_depth_format));
            }
        }
    }

    /// A copy writes `dst`: the first GPU write into a texture filled from title memory (boxon-gpu-vk
    /// list.rs:1122-1150 writes zeros first, `texture::zeros`; vkback keeps the title's bytes).
    pub(crate) fn census_copy_dst(&mut self, dst: u64) {
        if self.res.texw.watched(dst) {
            self.note("census: first GPU copy into a texture filled from title memory", || format!("{dst:#x}"));
        }
    }

    /// An image made for a render target in a format the device cannot render to (the image keeps
    /// the title's format, as the pipelines do; boxon-gpu-vk resource.rs `target_format` would use a
    /// stand-in there).
    pub(crate) fn census_target(&mut self, desc: &ResourceDesc, f: vk::Format, attach: bool) {
        if desc.flags & 1 != 0 && !attach {
            self.note("census: render target image without COLOR_ATTACHMENT (format cannot be rendered to)", || format!("fmt {} -> {f:?}", desc.format));
        }
    }
}
