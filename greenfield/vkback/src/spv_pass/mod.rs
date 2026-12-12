//! Post-translation SPIR-V passes applied by `vkback` before `vkCreateShaderModule` (#196).
//!
//! Every `.rs` module in this directory is hashed at build time by `build.rs` into
//! `VKB_POST_SPV_HASH` and folded into `VkPipelineCache` filenames (`pipejob::cache_path`)
//! so adding or editing any pass automatically invalidates stale driver pipeline caches.

pub(crate) mod coherent;
pub(crate) mod dualsrc;
pub(crate) mod flatbda;
pub(crate) mod quadmask;
pub(crate) mod valdump;
