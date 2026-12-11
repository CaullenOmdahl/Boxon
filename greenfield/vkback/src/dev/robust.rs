//! Per-pipeline buffer robustness for the title's shaders (`VK_EXT_pipeline_robustness`, #263).
//!
//! The device keeps `robustBufferAccess2` (umem `device.rs`, `Dev::new`), which puts uniform and storage
//! buffers into RADV's `robust_modes`: NIR's load/store vectorizer then refuses to merge adjacent scalar
//! loads whose 32-bit offset could wrap, and the translator's multi-dword raw loads stay scalar. With
//! `VKB_BUFFER_ROBUSTNESS=1` the title's pipelines ask for `robustBufferAccess` (level 1) on those two
//! classes only. Vertex input fetch and images stay at the device default, `nullDescriptor` is a device
//! feature this does not touch, and Boxon's own internal pipelines (fills, RTAS builds, present) chain
//! nothing.
//!
//! What level 1 gives up: an out-of-bounds access may return any value of the buffer's bound memory (or
//! zero) instead of exactly zero, an out-of-bounds write may land inside it, and a merged load that
//! straddles a view's end may read zero for its in-bounds dwords too. Off by default until the live A/B
//! and bounds check of #263 pass.
//!
//! Ownership and threading: [`init`] runs once when a [`super::Dev`] is made, before any pipeline;
//! pipeline workers only read [`LOWERED`] and [`PIPES`] (`pipejob::make_with_gpl`).

use ash::vk;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// The title's pipelines lower uniform and storage buffer robustness (set by [`init`]).
// INVARIANT (#263): true only on a device made with the `pipelineRobustness` feature (a struct chained
// without it is invalid, VUID-VkPipelineRobustnessCreateInfo-pipelineRobustness-06926), and set before the
// first title pipeline and never changed: `gpl::GplCache` keys do not include it.
pub static LOWERED: AtomicBool = AtomicBool::new(false);

/// Title pipelines made with the lowered robustness (since the start): the A/B's proof in `vk.log`.
pub static PIPES: AtomicU64 = AtomicU64::new(0);

/// Whether `VKB_BUFFER_ROBUSTNESS`'s value asks for level 1: `1`. Unset or `2` is the device default
/// (level 2); `Err` is any other value.
fn requested(value: Option<&str>) -> Result<bool, &str> {
    match value.map(str::trim) {
        None | Some("" | "2") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(other),
    }
}

/// Reads `VKB_BUFFER_ROBUSTNESS` and publishes [`LOWERED`]. `enabled`: the device was created with
/// `VK_EXT_pipeline_robustness` and its `pipelineRobustness` feature.
pub(super) fn init(enabled: bool) {
    // `ab` toggle (#263, tools/policy/toggles.txt): removed when the live A/B and bounds check decide it.
    let value = crate::envc!("VKB_BUFFER_ROBUSTNESS").ok();
    let want = requested(value).unwrap_or_else(|v| {
        eprintln!("vkback: VKB_BUFFER_ROBUSTNESS={v:?} is not 1 or 2: keeping the device default (robustBufferAccess2)");
        false
    });
    LOWERED.store(want && enabled, Relaxed);
    if want && enabled {
        eprintln!("vkback: title pipelines use robustBufferAccess (not 2) for uniform and storage buffers (VKB_BUFFER_ROBUSTNESS=1)");
    } else if want {
        eprintln!("vkback: VKB_BUFFER_ROBUSTNESS=1 ignored: the device has no VK_EXT_pipeline_robustness pipelineRobustness");
    }
}

/// The struct a title pipeline stage chains when `lowered`, else `None` (the device default).
// INVARIANT (#263): only `storage_buffers` and `uniform_buffers` are lowered. `vertex_inputs` and `images`
// stay `DEVICE_DEFAULT`: the replay relies on zero reads past a vertex or index view (`draw.rs`, spans
// reviews #6 and #7).
pub(crate) fn stage_info(lowered: bool) -> Option<vk::PipelineRobustnessCreateInfoEXT<'static>> {
    lowered.then(|| {
        vk::PipelineRobustnessCreateInfoEXT::default()
            .storage_buffers(vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS)
            .uniform_buffers(vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_value_one_asks_for_level_one() {
        assert_eq!(requested(None), Ok(false));
        assert_eq!(requested(Some("")), Ok(false));
        assert_eq!(requested(Some("2")), Ok(false));
        assert_eq!(requested(Some(" 1 ")), Ok(true));
        assert_eq!(requested(Some("0")), Err("0"));
        assert_eq!(requested(Some("on")), Err("on"));
    }

    /// #263: buffers only. Vertex fetch and images keep the device's robustness2 behaviour.
    #[test]
    fn stage_info_lowers_uniform_and_storage_buffers_only() {
        assert!(stage_info(false).is_none());
        let i = stage_info(true).unwrap();
        assert_eq!(i.storage_buffers, vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS);
        assert_eq!(i.uniform_buffers, vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS);
        assert_eq!(i.vertex_inputs, vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT);
        assert_eq!(i.images, vk::PipelineRobustnessImageBehaviorEXT::DEVICE_DEFAULT);
    }
}
