//! Reader for Boxon's console-level capture format (`events.bin` magic `BOXREC03`; the pre-rename `02` is still read) and a
//! restore of the capture's title memory at the recorded addresses.
//!
//! Format definitions are copied from the user's own capture branch
//! (`<capture checkout>`, `capture/step1-probes`):
//! - `event`: `crates/boxon-gpu-vk/src/record.rs` (kinds, entries, framing,
//!   `each_event`),
//! - `memfile`: `snapshot.rs` (`memory.bin`, magic `BOXMEM03`, `02` and `01` still read),
//! - `regions`: `probe.rs` (`regions.txt`),
//! - `pipeline`: `replay.rs` (`CreatePipeline` argument layout).
//!
//! No Windows dependencies; the capture is streamed, never loaded whole.

pub mod args;
pub mod event;
pub mod memfile;
pub mod pipeline;
pub mod regions;
pub mod restore;

pub use event::{Entry, Event, Parsed, Reader};
