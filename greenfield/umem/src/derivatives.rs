//! `VK_KHR_compute_shader_derivatives` and host shader profile queries (`#266`, `#497`).
//!
//! Ownership: this module decides what "the host supports compute derivatives" and what wave/vendor
//! profile ([`HostShaderProfile`]) a selected GPU exposes to shader translation. Dataflow:
//! [`ComputeDerivatives::query`] and [`HostShaderProfile::query`] feed device creation
//! (`Memory::new`, vkback `Dev::new`), which enables the extension with [`ComputeDerivatives::features`],
//! and feed translation (vkback `shader::derivative_args`, `shader::translate_host_args`,
//! `shader::subgroup_probe_args`, `shader::cache_folder_for_profile`), which tells `translate-dir`
//! and `dxil-probe` what the host supports. Tools that translate before they open a device ask
//! [`profile_of_selected_gpu`] (or [`of_selected_gpu`]). Threading: plain `Copy` data and read-only
//! Vulkan queries.
//!
//! The translated modules use the extension in mesh shaders (quad operations under shader model
//! 6.6), which also needs the `meshAndTaskShaderDerivatives` property.

use crate::gpusel;
use ash::vk;
use std::ffi::CStr;

/// The device extension (ash 0.38 has the `NV` one only).
pub const NAME: &CStr = c"VK_KHR_compute_shader_derivatives";

/// `VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR`, which ash 0.38 does not have.
#[repr(C)]
struct PropertiesKhr {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    mesh_and_task_shader_derivatives: vk::Bool32,
}

const PROPERTIES_KHR: vk::StructureType = vk::StructureType::from_raw(1_000_511_000);

/// What a GPU offers of `VK_KHR_compute_shader_derivatives`; all off without the extension.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeDerivatives {
    /// `computeDerivativeGroupQuads`.
    pub quads: bool,
    /// `computeDerivativeGroupLinear`: the group `dxil-probe` emits.
    pub linear: bool,
    /// `meshAndTaskShaderDerivatives`: the groups are allowed in mesh and task shaders too.
    pub mesh_task: bool,
}

impl ComputeDerivatives {
    /// Everything offered (RADV, current AMD and NVIDIA drivers).
    pub const ALL: ComputeDerivatives = ComputeDerivatives { quads: true, linear: true, mesh_task: true };

    /// From what the device reports: feature and property bits count only with the extension.
    pub fn from_report(has_extension: bool, quads: bool, linear: bool, mesh_task: bool) -> ComputeDerivatives {
        if !has_extension || !(quads || linear) {
            return ComputeDerivatives::default();
        }
        ComputeDerivatives { quads, linear, mesh_task }
    }

    /// Whether device creation enables [`NAME`] (it needs one of its two features).
    pub fn enabled(self) -> bool {
        self.quads || self.linear
    }

    /// The feature struct to chain into `VkDeviceCreateInfo` when [`Self::enabled`]. The `KHR`
    /// struct kept the `NV` struct's `sType` and layout.
    pub fn features(self) -> vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV<'static> {
        vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default()
            .compute_derivative_group_quads(self.quads)
            .compute_derivative_group_linear(self.linear)
    }

    /// What `pdev` offers.
    ///
    /// # Safety
    /// `pdev` is a physical device of `instance`, made with Vulkan 1.1 or later.
    pub unsafe fn query(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> ComputeDerivatives {
        let has = unsafe { instance.enumerate_device_extension_properties(pdev) }
            .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(NAME)));
        if !has {
            return ComputeDerivatives::default();
        }
        let mut f = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
        unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
        let mut p = PropertiesKhr { s_type: PROPERTIES_KHR, p_next: std::ptr::null_mut(), mesh_and_task_shader_derivatives: vk::FALSE };
        let mut p2 = vk::PhysicalDeviceProperties2 { p_next: (&raw mut p).cast(), ..Default::default() };
        unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
        ComputeDerivatives::from_report(
            true,
            f.compute_derivative_group_quads == vk::TRUE,
            f.compute_derivative_group_linear == vk::TRUE,
            p.mesh_and_task_shader_derivatives == vk::TRUE,
        )
    }
}

/// Host GPU shader translation profile: compute-derivative support, subgroup limits, and whether
/// the physical device is AMD RDNA (`vendor_id == 0x1002`) (`#266`, `#497`).
///
/// // INVARIANT (#497): `vk-store`, `vk-replay`, and `vkback-bridge` derive their translator flags
/// // and shader-store cache key from this single profile so offline warming and live runs agree
/// // on `host_max_wave`, `host_rdna`, `dxil-probe --subgroup-size`, and compute derivatives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostShaderProfile {
    pub derivatives: ComputeDerivatives,
    pub subgroup: gpusel::SubgroupLimits,
    /// True on AMD GPUs (`vendor_id == gpusel::VENDOR_AMD`), enabling RDNA-specific float shortcuts
    /// in `boxon-vkshader`.
    pub is_rdna: bool,
}

impl HostShaderProfile {
    /// Reference AMD RDNA2+ profile (Wave64, `is_rdna: true`, full compute derivatives).
    pub const RDNA: HostShaderProfile = HostShaderProfile {
        derivatives: ComputeDerivatives::ALL,
        subgroup: gpusel::SubgroupLimits::RDNA,
        is_rdna: true,
    };

    /// Maximum host wave size (`64` when the GPU supports 64-lane subgroups on all engine stages,
    /// `32` on 32-lane GPUs, defaulting to `64` when subgroup limits are unreported).
    pub fn host_max_wave(self) -> u32 {
        self.subgroup.engine_wave_size().unwrap_or(gpusel::ENGINE_SUBGROUP)
    }

    /// `(min, max)` subgroup size range to advertise to `dxil-probe` (`--subgroup-size`).
    ///
    /// On 64-lane hosts returns `(32, 64)` (matching `dxil-probe`'s default so AMD RDNA2+ is
    /// untouched); on 32-lane hosts returns `(min, 32)` clamped to a valid power-of-two range.
    pub fn probe_subgroup_range(self) -> (u32, u32) {
        if self.host_max_wave() >= gpusel::ENGINE_SUBGROUP {
            (32, 64)
        } else {
            let min = if self.subgroup.min.is_power_of_two() && self.subgroup.min > 0 {
                self.subgroup.min.clamp(8, gpusel::ENGINE_SUBGROUP_WAVE32)
            } else {
                gpusel::ENGINE_SUBGROUP_WAVE32
            };
            (min, gpusel::ENGINE_SUBGROUP_WAVE32)
        }
    }

    /// Queries [`ComputeDerivatives`], [`gpusel::SubgroupLimits`], and `is_rdna` from `pdev`.
    ///
    /// # Safety
    /// `pdev` is a physical device of `instance`, made with Vulkan 1.1 or later.
    pub unsafe fn query(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> HostShaderProfile {
        let derivatives = unsafe { ComputeDerivatives::query(instance, pdev) };
        let subgroup = unsafe { gpusel::SubgroupLimits::query(instance, pdev) };
        let is_rdna = unsafe { instance.get_physical_device_properties(pdev) }.vendor_id == gpusel::VENDOR_AMD;
        HostShaderProfile { derivatives, subgroup, is_rdna }
    }
}

/// What the GPU a renderer would open offers (`BOXON_GPU`, else `gpusel`'s default), from an
/// instance of its own: no device is made. For `vk-store` and the replayer, whose translations
/// must be the ones a run on this machine reads.
pub fn of_selected_gpu() -> Result<ComputeDerivatives, String> {
    profile_of_selected_gpu().map(|p| p.derivatives)
}

/// Full [`HostShaderProfile`] (`ComputeDerivatives`, `SubgroupLimits`, `is_rdna`) of the GPU a
/// renderer would open (`BOXON_GPU`, else `gpusel`'s default), without creating a logical device.
pub fn profile_of_selected_gpu() -> Result<HostShaderProfile, String> {
    let entry = crate::load_entry().map_err(|e| e.to_string())?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    // SAFETY: the instance is used only here and destroyed before `entry` goes.
    unsafe {
        let instance = entry
            .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
            .map_err(|e| format!("vkCreateInstance: {e}"))?;
        let found = (|| {
            let pdevs = instance.enumerate_physical_devices().map_err(|e| format!("vkEnumeratePhysicalDevices: {e}"))?;
            let needs = gpusel::Needs::umem(true);
            let gpus: Vec<gpusel::GpuInfo> = pdevs.iter().map(|&p| gpusel::describe(&instance, p)).collect();
            let sel = gpusel::Selector::parse_setting(gpusel::env_selector().as_deref())?;
            let choice = gpusel::choose(&gpus, sel.as_ref(), needs)?;
            Ok(HostShaderProfile::query(&instance, pdevs[choice.index]))
        })();
        instance.destroy_instance(None);
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::TaggedStructure;

    #[test]
    fn bits_count_only_with_the_extension_and_a_feature() {
        let none = ComputeDerivatives::default();
        assert_eq!(ComputeDerivatives::from_report(false, true, true, true), none);
        assert_eq!(ComputeDerivatives::from_report(true, false, false, true), none, "no feature: not enabled");
        assert!(!none.enabled());
        assert_eq!(ComputeDerivatives::from_report(true, true, true, true), ComputeDerivatives::ALL);
        assert!(ComputeDerivatives::from_report(true, false, true, false).enabled());
    }

    /// INVARIANT (#266): what device creation chains is the `KHR` feature struct, with exactly the
    /// bits the device reported.
    #[test]
    fn features_are_the_khr_struct_with_the_reported_bits() {
        assert_eq!(vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::STRUCTURE_TYPE.as_raw(), 1_000_201_000);
        assert_eq!(NAME.to_bytes(), b"VK_KHR_compute_shader_derivatives");
        let f = ComputeDerivatives { quads: false, linear: true, mesh_task: true }.features();
        assert_eq!((f.compute_derivative_group_quads, f.compute_derivative_group_linear), (vk::FALSE, vk::TRUE));
    }

    #[test]
    fn host_shader_profile_wave_and_probe_range_for_rdna_nvidia_and_intel_497() {
        assert_eq!(HostShaderProfile::RDNA.host_max_wave(), 64);
        assert_eq!(HostShaderProfile::RDNA.probe_subgroup_range(), (32, 64));
        const { assert!(HostShaderProfile::RDNA.is_rdna) };

        let nv = HostShaderProfile {
            derivatives: ComputeDerivatives::ALL,
            subgroup: gpusel::SubgroupLimits { min: 32, max: 32, stages: gpusel::SubgroupLimits::ENGINE_STAGES },
            is_rdna: false,
        };
        assert_eq!(nv.host_max_wave(), 32);
        assert_eq!(nv.probe_subgroup_range(), (32, 32));

        let intel = HostShaderProfile {
            derivatives: ComputeDerivatives::ALL,
            subgroup: gpusel::SubgroupLimits { min: 8, max: 32, stages: gpusel::SubgroupLimits::ENGINE_STAGES },
            is_rdna: false,
        };
        assert_eq!(intel.host_max_wave(), 32);
        assert_eq!(intel.probe_subgroup_range(), (8, 32));
    }
}
