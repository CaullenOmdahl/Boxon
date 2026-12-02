//! Tier-1 and Tier-2 Variable Rate Shading (`D3D12_SHADING_RATE` /
//! `VK_KHR_fragment_shading_rate`) mapping and dynamic pipeline state tracking.

use ash::vk;

/// Supported D3D12.X Tier-1/Tier-2 shading rates (`D3D12_SHADING_RATE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ShadingRate {
    #[default]
    R1x1 = 0x0,
    R1x2 = 0x1,
    R2x1 = 0x4,
    R2x2 = 0x5,
    R2x4 = 0x6,
    R4x2 = 0x9,
    R4x4 = 0xA,
}

impl ShadingRate {
    /// Decodes a raw `D3D12_SHADING_RATE` enum value (`0x0..=0xA`).
    pub fn from_d3d12(raw: u32) -> Option<Self> {
        match raw {
            0x0 => Some(Self::R1x1),
            0x1 => Some(Self::R1x2),
            0x4 => Some(Self::R2x1),
            0x5 => Some(Self::R2x2),
            0x6 => Some(Self::R2x4),
            0x9 => Some(Self::R4x2),
            0xA => Some(Self::R4x4),
            _ => None,
        }
    }

    /// Fragment size `(width, height)` for `vkCmdSetFragmentShadingRateKHR`.
    pub fn to_vk_extent(self) -> vk::Extent2D {
        let (width, height) = match self {
            Self::R1x1 => (1, 1),
            Self::R1x2 => (1, 2),
            Self::R2x1 => (2, 1),
            Self::R2x2 => (2, 2),
            Self::R2x4 => (2, 4),
            Self::R4x2 => (4, 2),
            Self::R4x4 => (4, 4),
        };
        vk::Extent2D { width, height }
    }

    /// Tier-2 screen-space shading-rate image texel encoding per `VK_KHR_fragment_shading_rate`
    /// (`((width_log2 << 2) | height_log2)` in bits `0..=3`, identical to DXGI/D3D12 Tier-2 VRS).
    pub fn to_rate_byte(self) -> u8 {
        self as u8
    }

    /// Decodes a Tier-2 `R8_UINT` shading-rate attachment texel.
    pub fn from_rate_byte(byte: u8) -> Option<Self> {
        Self::from_d3d12(u32::from(byte & 0x0F))
    }
}

/// D3D12 shading rate combiner (`D3D12_SHADING_RATE_COMBINER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ShadingRateCombiner {
    #[default]
    Passthrough = 0,
    Override = 1,
    Min = 2,
    Max = 3,
    Sum = 4,
}

impl ShadingRateCombiner {
    pub fn from_d3d12(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Passthrough),
            1 => Some(Self::Override),
            2 => Some(Self::Min),
            3 => Some(Self::Max),
            4 => Some(Self::Sum),
            _ => None,
        }
    }

    /// Maps to `VkFragmentShadingRateCombinerOpKHR`. Returns `(op, approximated)` because
    /// Vulkan specifies `KEEP`/`REPLACE`/`MIN`/`MAX`/`MUL` without an additive `SUM` op
    /// (`Max` serves as conservative non-failing coarsest-rate fallback).
    pub fn to_vk(self) -> (vk::FragmentShadingRateCombinerOpKHR, bool) {
        match self {
            Self::Passthrough => (vk::FragmentShadingRateCombinerOpKHR::KEEP, false),
            Self::Override => (vk::FragmentShadingRateCombinerOpKHR::REPLACE, false),
            Self::Min => (vk::FragmentShadingRateCombinerOpKHR::MIN, false),
            Self::Max => (vk::FragmentShadingRateCombinerOpKHR::MAX, false),
            Self::Sum => (vk::FragmentShadingRateCombinerOpKHR::MAX, true),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum VrsTier {
    #[default]
    None,
    Tier1,
    Tier2,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VrsCaps {
    pub tier: VrsTier,
    pub pipeline_rate: bool,
    pub attachment_rate: bool,
    pub primitive_rate: bool,
    pub texel_extent: (u32, u32),
}

impl VrsCaps {
    /// Probes `VK_KHR_fragment_shading_rate` features and texel granularity.
    ///
    /// # Safety
    /// `instance` and `phys` must be valid Vulkan handles.
    pub unsafe fn probe(instance: &ash::Instance, phys: vk::PhysicalDevice, has_ext: impl Fn(&std::ffi::CStr) -> bool) -> Self {
        if !has_ext(ash::khr::fragment_shading_rate::NAME) {
            return Self::default();
        }
        let mut fsr_f = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fsr_f);
        // SAFETY: valid Vulkan handles and feature chain.
        unsafe { instance.get_physical_device_features2(phys, &mut f2) };

        let mut fsr_p = vk::PhysicalDeviceFragmentShadingRatePropertiesKHR::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut fsr_p);
        // SAFETY: valid Vulkan handles and property chain.
        unsafe { instance.get_physical_device_properties2(phys, &mut p2) };

        let pipeline_rate = fsr_f.pipeline_fragment_shading_rate == vk::TRUE;
        let attachment_rate = fsr_f.attachment_fragment_shading_rate == vk::TRUE;
        let primitive_rate = fsr_f.primitive_fragment_shading_rate == vk::TRUE;
        let tier = if attachment_rate {
            VrsTier::Tier2
        } else if pipeline_rate {
            VrsTier::Tier1
        } else {
            VrsTier::None
        };
        Self {
            tier,
            pipeline_rate,
            attachment_rate,
            primitive_rate,
            texel_extent: (
                fsr_p.min_fragment_shading_rate_attachment_texel_size.width,
                fsr_p.min_fragment_shading_rate_attachment_texel_size.height,
            ),
        }
    }
}

/// Per-command-list dynamic Variable Rate Shading state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShadingRateState {
    pub rate: ShadingRate,
    pub combiners: [ShadingRateCombiner; 2],
    pub image_handle: u64,
}

impl ShadingRateState {
    /// Updates base shading rate and combiners, returning `true` if effective state changed.
    pub fn set_rate(&mut self, rate: ShadingRate, combiners: [ShadingRateCombiner; 2]) -> bool {
        if self.rate == rate && self.combiners == combiners {
            return false;
        }
        self.rate = rate;
        self.combiners = combiners;
        true
    }

    /// Updates Tier-2 screen-space shading-rate image handle (`0` = detached).
    pub fn set_image(&mut self, handle: u64) -> bool {
        if self.image_handle == handle {
            return false;
        }
        self.image_handle = handle;
        true
    }

    /// Resolves `(fragment_size, combiner_ops, attachment_handle)` constrained to `caps`,
    /// cleanly degrading to `(1x1, [KEEP, KEEP], 0)` when `VK_KHR_fragment_shading_rate` is absent.
    pub fn resolve_for_caps(&self, caps: &VrsCaps) -> (vk::Extent2D, [vk::FragmentShadingRateCombinerOpKHR; 2], u64) {
        if caps.tier == VrsTier::None {
            return (
                vk::Extent2D { width: 1, height: 1 },
                [
                    vk::FragmentShadingRateCombinerOpKHR::KEEP,
                    vk::FragmentShadingRateCombinerOpKHR::KEEP,
                ],
                0,
            );
        }
        let img = if caps.tier >= VrsTier::Tier2 { self.image_handle } else { 0 };
        let c0 = self.combiners[0].to_vk().0;
        let c1 = if caps.tier >= VrsTier::Tier2 {
            self.combiners[1].to_vk().0
        } else {
            vk::FragmentShadingRateCombinerOpKHR::KEEP
        };
        (self.rate.to_vk_extent(), [c0, c1], img)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shading_rate_tier1_and_tier2_mapping_and_combiners() {
        let expected = [
            (0x0, ShadingRate::R1x1, (1, 1)),
            (0x1, ShadingRate::R1x2, (1, 2)),
            (0x4, ShadingRate::R2x1, (2, 1)),
            (0x5, ShadingRate::R2x2, (2, 2)),
            (0x6, ShadingRate::R2x4, (2, 4)),
            (0x9, ShadingRate::R4x2, (4, 2)),
            (0xA, ShadingRate::R4x4, (4, 4)),
        ];
        for (raw, rate, (w, h)) in expected {
            let parsed = ShadingRate::from_d3d12(raw).unwrap();
            assert_eq!(parsed, rate);
            let ext = parsed.to_vk_extent();
            assert_eq!((ext.width, ext.height), (w, h));
            assert_eq!(ShadingRate::from_rate_byte(parsed.to_rate_byte()), Some(rate));
        }
        assert_eq!(ShadingRate::from_d3d12(0xFF), None);

        assert_eq!(
            ShadingRateCombiner::Override.to_vk(),
            (vk::FragmentShadingRateCombinerOpKHR::REPLACE, false)
        );
        assert_eq!(
            ShadingRateCombiner::Sum.to_vk(),
            (vk::FragmentShadingRateCombinerOpKHR::MAX, true)
        );
        assert_eq!(ShadingRateCombiner::from_d3d12(9), None);

        let mut st = ShadingRateState::default();
        assert!(st.set_rate(
            ShadingRate::R2x2,
            [ShadingRateCombiner::Override, ShadingRateCombiner::Max]
        ));
        assert!(!st.set_rate(
            ShadingRate::R2x2,
            [ShadingRateCombiner::Override, ShadingRateCombiner::Max]
        ));
        assert!(st.set_image(0xDEAD_BEEF));

        // Tier-0 / unsupported fallback.
        let (ext, ops, img) = st.resolve_for_caps(&VrsCaps::default());
        assert_eq!((ext.width, ext.height), (1, 1));
        assert_eq!(ops, [vk::FragmentShadingRateCombinerOpKHR::KEEP; 2]);
        assert_eq!(img, 0);

        // Tier-1 keeps pipeline rate but ignores Tier-2 attachment.
        let tier1 = VrsCaps {
            tier: VrsTier::Tier1,
            pipeline_rate: true,
            ..Default::default()
        };
        let (ext, ops, img) = st.resolve_for_caps(&tier1);
        assert_eq!((ext.width, ext.height), (2, 2));
        assert_eq!(
            ops,
            [
                vk::FragmentShadingRateCombinerOpKHR::REPLACE,
                vk::FragmentShadingRateCombinerOpKHR::KEEP
            ]
        );
        assert_eq!(img, 0);

        // Tier-2 preserves attachment rate + second combiner.
        let tier2 = VrsCaps {
            tier: VrsTier::Tier2,
            pipeline_rate: true,
            attachment_rate: true,
            primitive_rate: false,
            texel_extent: (16, 16),
        };
        let (ext, ops, img) = st.resolve_for_caps(&tier2);
        assert_eq!((ext.width, ext.height), (2, 2));
        assert_eq!(
            ops,
            [
                vk::FragmentShadingRateCombinerOpKHR::REPLACE,
                vk::FragmentShadingRateCombinerOpKHR::MAX
            ]
        );
        assert_eq!(img, 0xDEAD_BEEF);
    }
}
