//! `VK_KHR_compute_shader_derivatives`: the one query of what a GPU offers (#266).
//!
//! Ownership: this module decides what "the host supports compute derivatives" means. Dataflow:
//! [`ComputeDerivatives::query`] feeds device creation (`Memory::new`, vkback `Dev::new`), which
//! enables the extension with [`ComputeDerivatives::features`], and feeds translation (vkback
//! `shader::derivative_args`, `shader::cache_folder`), which tells `dxil-probe` what it may emit.
//! Tools that translate before they open a device ask [`of_selected_gpu`]. Threading: plain
//! `Copy` data and read-only Vulkan queries.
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

/// What the GPU a renderer would open offers (`BOXON_GPU`, else `gpusel`'s default), from an
/// instance of its own: no device is made. For `vk-store` and the replayer, whose translations
/// must be the ones a run on this machine reads.
pub fn of_selected_gpu() -> Result<ComputeDerivatives, String> {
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
            Ok(ComputeDerivatives::query(&instance, pdevs[choice.index]))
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
}
