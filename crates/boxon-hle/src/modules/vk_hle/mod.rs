//! Vulkan (`vkback` + `umem`) console API modules, active when `BOXON_BACKEND=vulkan`.

pub mod d3d12x;
#[cfg(windows)]
pub mod dstorage;
#[cfg(windows)]
pub mod xmem;

#[cfg(windows)]
pub(crate) mod cpuprobe;
#[cfg(windows)]
pub(crate) mod memoutside;
#[cfg(windows)]
pub(crate) mod umem;
pub(crate) mod viewspace;
