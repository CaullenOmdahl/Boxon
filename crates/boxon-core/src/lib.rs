//! Shared plumbing for every Boxon crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`env`]: environment resolution (`BOXON_*`).
//! * [`key_bindings`]: stand-in gamepad keys by physical scancode (`#274`).
//! * [`controller`]: physical controllers: mapping lines, families, remaps (`#284`).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   target-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.

pub mod affinity;
pub mod config;
pub mod controller;
pub mod env;
pub mod frame_clock;
pub mod key_bindings;
pub mod live_config;
pub mod logging;
pub mod mouse_stick;
pub mod policy;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};
