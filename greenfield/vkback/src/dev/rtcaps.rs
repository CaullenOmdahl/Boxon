//! Hardware ray-tracing capability checks (`VK_KHR_acceleration_structure` +
//! `VK_KHR_ray_query`) and structured diagnostics when a host device lacks them.

use ash::vk;

/// Vulkan ray-query and acceleration-structure availability on a physical/logical device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RayQueryCapabilities {
    pub has_acceleration_structure: bool,
    pub has_ray_query: bool,
    pub accel_struct_feature: bool,
    pub ray_query_feature: bool,
}

/// Actionable diagnostic when DXR 1.1 hardware ray-query cannot execute natively.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RayQueryDiagnostic {
    pub missing: Vec<&'static str>,
    pub fallback: &'static str,
}

impl std::fmt::Display for RayQueryDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "DXR 1.1 hardware ray query unavailable (missing: {}); {}",
            self.missing.join(", "),
            self.fallback
        )
    }
}

impl std::error::Error for RayQueryDiagnostic {}

impl RayQueryCapabilities {
    /// Probes extension and Vulkan feature bits on `instance`/`phys`.
    ///
    /// # Safety
    /// `instance` and `phys` must be valid Vulkan handles.
    pub unsafe fn probe(instance: &ash::Instance, phys: vk::PhysicalDevice, has_ext: impl Fn(&std::ffi::CStr) -> bool) -> Self {
        let has_acceleration_structure = has_ext(ash::khr::acceleration_structure::NAME);
        let has_ray_query = has_ext(ash::khr::ray_query::NAME);
        if !has_acceleration_structure && !has_ray_query {
            return Self::default();
        }
        let mut accel_f = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut rq_f = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default();
        if has_acceleration_structure {
            f2 = f2.push_next(&mut accel_f);
        }
        if has_ray_query {
            f2 = f2.push_next(&mut rq_f);
        }
        // SAFETY: valid Vulkan handles and feature structs live across the call.
        unsafe { instance.get_physical_device_features2(phys, &mut f2) };
        Self {
            has_acceleration_structure,
            has_ray_query,
            accel_struct_feature: has_acceleration_structure && accel_f.acceleration_structure == vk::TRUE,
            ray_query_feature: has_ray_query && rq_f.ray_query == vk::TRUE,
        }
    }

    /// Validates that hardware DXR 1.1 ray queries can run, or returns a clear
    /// non-fatal diagnostic naming every missing extension or feature bit.
    pub fn check(&self) -> Result<(), RayQueryDiagnostic> {
        let mut missing = Vec::new();
        if !self.has_acceleration_structure {
            missing.push("VK_KHR_acceleration_structure");
        } else if !self.accel_struct_feature {
            missing.push("accelerationStructure feature");
        }
        if !self.has_ray_query {
            missing.push("VK_KHR_ray_query");
        } else if !self.ray_query_feature {
            missing.push("rayQuery feature");
        }
        if missing.is_empty() {
            Ok(())
        } else {
            Err(RayQueryDiagnostic {
                missing,
                fallback: "software BVH traversal remains active without hardware ray queries",
            })
        }
    }

    /// Whether both acceleration-structure and inline ray-query support are present.
    pub fn is_supported(&self) -> bool {
        self.check().is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_query_unsupported_reports_missing_extensions_cleanly() {
        let none = RayQueryCapabilities::default();
        let err = none.check().unwrap_err();
        assert_eq!(
            err.missing,
            ["VK_KHR_acceleration_structure", "VK_KHR_ray_query"]
        );
        let msg = err.to_string();
        assert!(msg.contains("VK_KHR_acceleration_structure"));
        assert!(msg.contains("VK_KHR_ray_query"));
        assert!(msg.contains("software BVH"));

        let partial = RayQueryCapabilities {
            has_acceleration_structure: true,
            accel_struct_feature: true,
            has_ray_query: true,
            ray_query_feature: false,
        };
        let err = partial.check().unwrap_err();
        assert_eq!(err.missing, ["rayQuery feature"]);
        assert!(!partial.is_supported());

        let full = RayQueryCapabilities {
            has_acceleration_structure: true,
            accel_struct_feature: true,
            has_ray_query: true,
            ray_query_feature: true,
        };
        assert!(full.is_supported());
        assert!(full.check().is_ok());
    }
}
