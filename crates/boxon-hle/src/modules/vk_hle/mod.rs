//! Vulkan (`vkback` + `umem`) console API modules.

// Guest-only memory accounting for `xmem` (#223); pure, so it builds and tests off Windows too.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod budget;
pub mod d3d12x;
#[cfg(windows)]
pub mod dstorage;
#[cfg(windows)]
pub(crate) mod physlock;
#[cfg(windows)]
pub mod xmem;

#[cfg(windows)]
pub(crate) mod cpuprobe;
#[cfg(windows)]
pub(crate) mod memoutside;
#[cfg(windows)]
pub(crate) mod umem;
pub(crate) mod viewspace;
