//! The pipeline layout every translated shader is made with: set 0 = the resource descriptor
//! buffer (bindings 0-6, `desc_counts`), set 1 = 2,048 samplers, set 2 = the pipeline's own static
//! samplers (nine embedded immutable samplers, `with_samplers`), 256 bytes of push constants, all
//! stages. The renderer (`VulkanBackend::with_dev`, `pipeline_layout`) and the offline cost tool
//! (`vk-xlcost`) both make it here, so the tool compiles a shader exactly as a run does (RADV folds
//! the static samplers into the code).
use crate::dev::Dev;
use crate::shader::SamplerDesc;
use crate::viewdesc;
use ash::vk;

pub(crate) const AS_BINDING: u32 = 7;

pub struct Layout {
    pub sets: [vk::DescriptorSetLayout; 2],
    pub pipe: vk::PipelineLayout,
}

/// Makes the layout for a heap of `heap_slots` view slots.
pub fn make(d: &Dev, heap_slots: u32) -> Result<Layout, String> {
    let e = |x: vk::Result| format!("vulkan: {x}");
    let all = vk::ShaderStageFlags::ALL;
    let ty = [
        vk::DescriptorType::SAMPLED_IMAGE,
        vk::DescriptorType::STORAGE_IMAGE,
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        vk::DescriptorType::STORAGE_BUFFER,
        vk::DescriptorType::STORAGE_BUFFER,
        vk::DescriptorType::UNIFORM_BUFFER,
    ];
    let counts = crate::desc_counts(heap_slots);
    let mut b0: Vec<_> = ty
        .iter()
        .enumerate()
        .map(|(i, t)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(*t).descriptor_count(counts[i]).stage_flags(all))
        .collect();
    if crate::rtas::RtasPool::is_supported(d) {
        b0.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(AS_BINDING)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(heap_slots.max(crate::RAW_TWIN))
                .stage_flags(all),
        );
    }
    // SAFETY: plain object creation on a live device; the create infos outlive the calls.
    unsafe {
        let l0 = d.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&b0), None).map_err(e)?;
        let b1 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(2048).stage_flags(all)];
        let l1 = d.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&b1), None).map_err(e)?;
        let sets = [l0, l1];
        let push = [vk::PushConstantRange::default().stage_flags(all).offset(0).size(256)];
        let pipe = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None).map_err(e)?;
        Ok(Layout { sets, pipe })
    }
}

/// The layout of one pipeline: sets 0 and 1 of [`make`] plus set 2 with its static samplers
/// (`descs[i]` = s`i` as its shaders declare it, `None` = the default sampler). Returns the layout,
/// set 2's layout and the nine samplers (the caller destroys all three with the pipeline).
pub fn with_samplers(d: &Dev, sets: [vk::DescriptorSetLayout; 2], descs: &[Option<SamplerDesc>; 9]) -> Result<(vk::PipelineLayout, vk::DescriptorSetLayout, Vec<vk::Sampler>), String> {
    let e = |x: vk::Result| format!("vulkan: {x}");
    let mut samplers = vec![];
    for q in descs {
        samplers.push(sampler(d, q.as_ref())?);
    }
    let b2: Vec<_> = (0..9)
        .map(|i| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(vk::DescriptorType::SAMPLER).stage_flags(vk::ShaderStageFlags::ALL).immutable_samplers(std::slice::from_ref(&samplers[i as usize])))
        .collect();
    // SAFETY: plain object creation on a live device; the create infos and samplers outlive the calls.
    unsafe {
        let l2 = d.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT | vk::DescriptorSetLayoutCreateFlags::EMBEDDED_IMMUTABLE_SAMPLERS_EXT).bindings(&b2), None).map_err(e)?;
        let layouts = [sets[0], sets[1], l2];
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).offset(0).size(256)];
        let pl = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&push), None).map_err(e)?;
        Ok((pl, l2, samplers))
    }
}

/// Pipeline layout whose set 2 holds the static samplers declared across `trs` (`s0..s8`).
pub fn pipeline_layout_for(
    d: &Dev,
    sets: [vk::DescriptorSetLayout; 2],
    trs: &[crate::shader::Translated],
) -> Result<(vk::PipelineLayout, vk::DescriptorSetLayout, Vec<vk::Sampler>), String> {
    let mut descs: [Option<SamplerDesc>; 9] = [None; 9];
    for tr in trs {
        for (i, q) in tr.samplers.iter().enumerate().take(9) {
            descs[i].get_or_insert(*q);
        }
    }
    with_samplers(d, sets, &descs)
}

/// 128-bit digest of the merged `s0..s8` immutable samplers for `trs` (used as part of GPL library keys).
pub fn samplers_key(trs: &[crate::shader::Translated]) -> [u8; 16] {
    let mut descs: [Option<SamplerDesc>; 9] = [None; 9];
    for tr in trs {
        for (i, q) in tr.samplers.iter().enumerate().take(9) {
            descs[i].get_or_insert(*q);
        }
    }
    let mut h = blake3::Hasher::new();
    for q in descs {
        match q {
            None => {
                h.update(&[0]);
            }
            Some(s) => {
                h.update(&[1]);
                h.update(&s.filter.to_le_bytes());
                for a in s.address {
                    h.update(&a.to_le_bytes());
                }
                h.update(&s.bias.to_bits().to_le_bytes());
                h.update(&s.aniso.to_le_bytes());
                h.update(&s.cmp.to_le_bytes());
                h.update(&s.border.to_le_bytes());
                match s.border_rgba {
                    None => {
                        h.update(&[0]);
                    }
                    Some(rgba) => {
                        h.update(&[1]);
                        for f in rgba {
                            h.update(&f.to_bits().to_le_bytes());
                        }
                    }
                }
                h.update(&s.min_lod.to_bits().to_le_bytes());
                h.update(&s.max_lod.to_bits().to_le_bytes());
            }
        }
    }
    h.finalize().as_bytes()[..16].try_into().unwrap()
}

/// A D3D12 sampler (static description or heap sampler) as a Vulkan sampler.
pub fn sampler(d: &Dev, q: Option<&SamplerDesc>) -> Result<vk::Sampler, String> {
    let dflt = SamplerDesc { filter: 0x15, address: [3, 3, 3], bias: 0.0, aniso: 1, cmp: 1, border: 0, border_rgba: None, min_lod: 0.0, max_lod: 1000.0 };
    let mut raw = q.copied().unwrap_or(dflt);
    let bias_offset = crate::config_overlay::mip_lod_bias();
    if bias_offset != 0.0 && !raw.bias.is_nan() {
        raw.bias += bias_offset;
    }
    let q = viewdesc::sanitise_sampler(&raw, d.limits.max_sampler_lod_bias);
    let lin = |b: bool| if b { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let addr = |a: u32| match a {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    };
    let f = q.filter;
    // D3D12_FILTER_ANISOTROPIC (0x55) and MIN_MAG_ANISOTROPIC_MIP_POINT (0x54), with their
    // comparison and min/max forms: the anisotropic bit.
    let aniso = f & 0x40 != 0;
    let cmp = f & 0x180 == 0x80 || f & 0x180 == 0x80;
    let reduction = match f & 0x180 {
        0x100 => Some(vk::SamplerReductionMode::MIN),
        0x180 => Some(vk::SamplerReductionMode::MAX),
        _ => None,
    };
    let forced_aniso = crate::config_overlay::aniso_override();
    let force = forced_aniso > 0 && should_force_aniso(f, cmp, reduction.is_some(), q.min_lod, q.max_lod);
    let (aniso_en, max_aniso) = if force {
        (true, q.aniso.max(u32::from(forced_aniso)).clamp(1, 16) as f32)
    } else {
        (aniso && q.aniso > 1, q.aniso.clamp(1, 16) as f32)
    };
    let mut ci = vk::SamplerCreateInfo::default()
        .mag_filter(lin(f & 4 != 0))
        .min_filter(lin(f & 0x10 != 0))
        .mipmap_mode(if f & 1 != 0 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
        .address_mode_u(addr(q.address[0]))
        .address_mode_v(addr(q.address[1]))
        .address_mode_w(addr(q.address[2]))
        .mip_lod_bias(q.bias)
        .anisotropy_enable(aniso_en)
        .max_anisotropy(max_aniso)
        .compare_enable(cmp)
        .compare_op(vk::CompareOp::from_raw(q.cmp.saturating_sub(1).min(7) as i32))
        .min_lod(q.min_lod)
        .max_lod(q.max_lod);
    let (border, custom) = match viewdesc::border_color(&q, d.custom_border) {
        (_, Some(_)) if !viewdesc::custom_border_room() => (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None),
        b => b,
    };
    ci = ci.border_color(border);
    let mut cbc = vk::SamplerCustomBorderColorCreateInfoEXT::default().custom_border_color(vk::ClearColorValue { float32: custom.unwrap_or_default() });
    if custom.is_some() {
        ci = ci.push_next(&mut cbc);
    }
    let mut red = vk::SamplerReductionModeCreateInfo::default();
    if let Some(r) = reduction {
        red = red.reduction_mode(r);
        ci = ci.push_next(&mut red);
    }
    // SAFETY: plain object creation; the chained structs outlive the call.
    unsafe { d.dev.create_sampler(&ci, None) }.map_err(|e| format!("sampler: {e}"))
}

fn should_force_aniso(filter: u32, cmp: bool, has_reduction: bool, min_lod: f32, max_lod: f32) -> bool {
    if cmp || has_reduction {
        return false;
    }
    let aniso = filter & 0x40 != 0;
    let trilinear_mipmapped = filter & 0x15 == 0x15 && max_lod > min_lod;
    aniso || trilinear_mipmapped
}

#[cfg(test)]
mod tests {
    use super::should_force_aniso;

    #[test]
    fn force_aniso_allows_trilinear_mipmapped_and_explicit_aniso() {
        assert!(should_force_aniso(0x15, false, false, 0.0, 1000.0));
        assert!(should_force_aniso(0x55, false, false, 0.0, 0.0));
    }

    #[test]
    fn force_aniso_skips_point_mip_single_mip_cmp_and_reduction() {
        assert!(!should_force_aniso(0x14, false, false, 0.0, 1000.0));
        assert!(!should_force_aniso(0x15, false, false, 0.0, 0.0));
        assert!(!should_force_aniso(0x95, true, false, 0.0, 1000.0));
        assert!(!should_force_aniso(0x115, false, true, 0.0, 1000.0));
    }
}
