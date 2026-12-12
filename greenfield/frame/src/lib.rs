//! `frame`: the replay skeleton for "one frame of the title on Vulkan".
//!
//! A native Linux replayer walks a console-level capture (`vicrec`) and
//! drives a [`backend::Backend`].
//!
//! Layers: [`decode`] (typed CALL/CREATE entries, layouts ported from the
//! user's `replay.rs` on `capture/step1-probes`), [`views`] / [`gfx`] /
//! [`hostbin`] (`views.bin`, pipeline graphics-state blob, `host.bin` index),
//! [`objects`] + [`scan`] (object table with lifetimes, call log, memory
//! ranges, heap placements), [`snapshot`] (sparse `memory.bin` reads),
//! [`replay`] (the walk), [`stats`] / [`logb`] (backends).
//!
//! Decisions made while building it (unattended):
//! - Present N replays the lists a queue `Execute` names inside N's call
//!   range, each from its latest `ListReset..ListClose` recording (the title
//!   records a frame ahead, so present 3 shows what was recorded in the
//!   second span); earlier calls run as a state pass only.
//! - Descriptor slots are resolved from the 12-byte MEMORY reads that precede
//!   a call, through `views.bin` plus the window's own descriptor calls.
//! - Render target/depth records come from `memory.bin` (sparse: only the
//!   pages the window names); MEMORY events are not applied to them.
//! - Descriptor heaps made without a placement are located like the capture's
//!   `PlacedHeaps` (reservation holding the first table handle).
//! - Shader containers are hashed, not kept; pipelines are lazy.

pub mod addr;
pub mod backend;
pub mod d3d;
pub mod decode;
pub mod gfx;
pub mod hostbin;
pub mod indirect;
pub mod issues;
pub mod memrestore;
pub mod logb;
pub mod objects;
pub mod passes;
pub mod present;
pub mod rawdesc;
pub mod rd;
pub mod texture;
pub mod tiling;
pub mod vkformat;
pub mod replay;
pub mod scan;
pub mod snapshot;
pub mod stats;
pub mod views;
