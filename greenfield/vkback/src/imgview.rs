//! Image views: the view cache, made per `ViewKey` (aspect, components and minimum LOD included),
//! and the 1x1 stand-ins of null views (moved out of lib.rs, 2026-11-27).

use crate::*;
use ash::vk::Handle;

impl VulkanBackend {
    /// Descriptor blobs (the GPU's own format) for sampled/storage images, cached per `(binding, view)`
    /// until `take_views` retires the view.
    pub(crate) fn img_blob(&mut self, binding: u32, view: vk::ImageView) -> Blob {
        let cache_key = (binding, view.as_raw());
        if let Some(&blob) = self.desc.img_blobs.get(&cache_key) {
            return blob;
        }
        let (ty, sz) = if binding == 0 { (vk::DescriptorType::SAMPLED_IMAGE, self.desc.dsz[0]) } else { (vk::DescriptorType::STORAGE_IMAGE, self.desc.dsz[1]) };
        // INVARIANT (#313): Under VKB_OPT_LAYOUT=1|2|3, eligible color render targets rest in
        // SHADER_READ_ONLY_OPTIMAL, so sampled image descriptors (binding 0) for their views bind
        // SHADER_READ_ONLY_OPTIMAL. Storage descriptors (binding 1) and all non-opt_layout / null
        // views stay in VK_IMAGE_LAYOUT_GENERAL. A Phase 2 demotion (`optdemote.rs`) removes the
        // view from `opt_layout_views` and rebuilds this blob in GENERAL.
        let opt_sampled = binding == 0 && self.res.opt_layout_views.contains(&view.as_raw());
        let info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(crate::optlayout::sampled_layout(opt_sampled));
        let mut out = Blob::new(sz);
        let g = if binding == 0 { vk::DescriptorGetInfoEXT::default().ty(ty).data(vk::DescriptorDataEXT { p_sampled_image: &info }) } else { vk::DescriptorGetInfoEXT::default().ty(ty).data(vk::DescriptorDataEXT { p_storage_image: &info }) };
        unsafe { self.desc.dbx.get_descriptor(&g, &mut out) };
        self.desc.img_blobs.insert(cache_key, out);
        out
    }
    pub(crate) fn view_for(&mut self, key: ViewKey, depth: bool, _sample: bool) -> Result<vk::ImageView, String> {
        if let Some(v) = self.res.views.get(&key) {
            return Ok(*v);
        }
        // The depth plane, or the stencil plane for a stencil view (`viewdesc::components`).
        let aspect = match (depth, key.comps & viewdesc::STENCIL_ASPECT != 0) {
            (true, true) => vk::ImageAspectFlags::STENCIL,
            (true, false) => vk::ImageAspectFlags::DEPTH,
            _ => vk::ImageAspectFlags::COLOR,
        };
        let mut ci = vk::ImageViewCreateInfo::default().image(key.image).view_type(key.ty).format(key.fmt).components(viewdesc::mapping(key.comps)).subresource_range(
            vk::ImageSubresourceRange::default().aspect_mask(aspect).base_mip_level(key.mip).level_count(key.mips).base_array_layer(key.layer).layer_count(key.layers),
        );
        // A view in a format the image's usage does not all apply to (an R9G9B9E5 view of an
        // R32_UINT storage texture, `alias_at`): sampled only.
        let feats = unsafe { self.d.instance.get_physical_device_format_properties(self.d.phys, key.fmt) }.optimal_tiling_features;
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        if !depth && !feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
            ci = ci.push_next(&mut usage);
        }
        let mut min_lod = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(f32::from_bits(key.min_lod));
        if key.min_lod != 0 {
            ci = ci.push_next(&mut min_lod);
        }
        let v = unsafe { self.d.dev.create_image_view(&ci, None) }.map_err(|e| format!("create_image_view {key:?}: {e}"))?;
        self.res.views.insert(key, v);
        self.res.views_of.entry(key.image).or_default().push(key);
        if self.res.opt_layout_images.contains(&key.image) {
            self.res.opt_layout_views.insert(v.as_raw());
        }
        Ok(v)
    }

    /// Takes the views made of `image` out of the view cache (to retire them with it), and bumps
    /// `tex_epoch` (`#197`) so [`viewcache::ViewBlobCache`] drops stale entries referencing those views.
    ///
    /// Note: [`Self::img_blob`], [`Self::view_for`], and [`Self::null_view`] are additive read-through
    /// caches that do not invalidate existing view/image mappings and therefore do not bump `tex_epoch`.
    pub(crate) fn take_views(&mut self, image: vk::Image) -> Vec<vk::ImageView> {
        let taken: Vec<vk::ImageView> = self.res.views_of.remove(&image).unwrap_or_default().iter().filter_map(|k| self.res.views.remove(k)).collect();
        for &v in &taken {
            let raw = v.as_raw();
            self.desc.img_blobs.remove(&(0, raw));
            self.desc.img_blobs.remove(&(1, raw));
            self.res.opt_layout_views.remove(&raw);
        }
        self.bump_tex_epoch();
        taken
    }

    /// A 1x1(x1) image standing in for a null view of dimension `dim` (D3D view dimension numbers).
    pub(crate) fn null_view(&mut self, dim: u32, storage: bool) -> Result<vk::ImageView, String> {
        if let Some((_, v)) = self.res.nulls.get(&(dim, storage)) {
            return Ok(*v);
        }
        let (dimension, layers, ty) = match dim {
            2 => (2, 1, vk::ImageViewType::TYPE_1D),
            3 => (2, 1, vk::ImageViewType::TYPE_1D_ARRAY),
            5 | 7 => (3, 1, vk::ImageViewType::TYPE_2D_ARRAY),
            8 => (4, 1, vk::ImageViewType::TYPE_3D),
            9 => (3, 6, vk::ImageViewType::CUBE),
            10 => (3, 6, vk::ImageViewType::CUBE_ARRAY),
            _ => (3, 1, vk::ImageViewType::TYPE_2D),
        };
        let desc = ResourceDesc { dimension, alignment: 0, width: 1, height: 1, depth_or_array: layers, mips: 1, format: 28, samples: 1, quality: 0, layout: 0, flags: 4 };
        let img = self.make_image(&desc, 0, None)?;
        let lc = if ty == vk::ImageViewType::TYPE_2D_ARRAY || ty == vk::ImageViewType::TYPE_1D_ARRAY { 1 } else { layers as u32 };
        let key = ViewKey { image: img.image, ty, fmt: img.fmt, mip: 0, mips: 1, layer: 0, layers: lc, min_lod: 0, comps: 0 };
        let v = self.view_for(key, false, false)?;
        self.res.nulls.insert((dim, storage), (img, v));
        Ok(v)
    }
}
