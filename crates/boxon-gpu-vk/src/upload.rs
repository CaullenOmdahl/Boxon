//! Memory `allocate_upload` (`list.rs`) hands out: the title's CPU writes
//! it and its shaders read it at the same address (the structure builder's
//! instance descriptions lie there).
//!
//! The console's GPU addresses have 40 bits, and a translated shader that
//! reads by address has no more (`boxon_vkshader`'s `Lower::memory`): memory
//! from the process heap lies above 2^40 and was read at another address, as
//! zeros. So this memory is taken in blocks of 64 KiB out of arenas in
//! [4 GiB, 2^37), as upstream places it (there
//! an allocation of its own each). An arena is a title buffer to the host
//! copies ([`crate::shadow`]) and lives as long as the process: the directory
//! of memory by address ([`crate::memory`]) keeps the copy it found at an
//! address for good, so the same addresses must stay the same copy.
//! `BOXON_UPLOAD_LOW=0`: from the process heap, as before.

use std::sync::{Mutex, OnceLock};

/// What blocks are cut on: a page of the directory of memory by address.
const BLOCK: usize = 64 << 10;
/// An arena's size, if one request does not need more.
const ARENA: usize = 4 << 20;

struct Arena {
    at: usize,
    /// Per block whether it is handed out.
    taken: Vec<bool>,
}

static ARENAS: Mutex<Vec<Arena>> = Mutex::new(Vec::new());

/// Makes committed memory `(at, bytes)` the card's memory, where title memory is (greenfield's
/// umem): false if it stays ordinary memory.
static GPU_MEMORY: OnceLock<fn(usize, usize) -> bool> = OnceLock::new();

/// Sets how an arena becomes memory the card reads in place (boxon-hle `modules::umem`, when
/// umem is on). Without it, or without vkback, arenas are ordinary memory the D3D12 path copies.
pub fn gpu_memory_by(commit: fn(usize, usize) -> bool) {
    let _ = GPU_MEMORY.set(commit);
}

/// Arenas vkback cannot read (the commit failed): counted, logged once each.
static NOT_ON_THE_CARD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// vkback: a fresh arena becomes the card's memory. Without that its shaders read zeros there
/// (the structure builder's header-init records and per-dispatch tables: every runtime
/// bottom-level structure stayed without a header, wave-scan 2026-11-28).
fn onto_the_card(at: usize, len: usize) {
    // vkback exists in vklive builds (`crate::vklive`).
    if !cfg!(feature = "vklive") {
        return;
    }
    let done = GPU_MEMORY.get().is_some_and(|commit| commit(at, len));
    if !done {
        let n = NOT_ON_THE_CARD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        tracing::error!(at = format_args!("{at:#x}"), bytes = len, arenas = n, hook = GPU_MEMORY.get().is_some(), "an arena of lists' uploads is not the card's memory: vkback's shaders read zeros there");
    }
}

/// vkback: the blocks of lists that were reset, until the card has run their submissions.
#[cfg(feature = "vklive")]
static WAITING: Mutex<crate::upload_wait::Waiting<Upload>> = Mutex::new(crate::upload_wait::Waiting::new());

/// vkback: the blocks of a reset list that `queue` ran. They are given back once the card has
/// reached the first signal recorded on that queue after this call ([`signalled`], [`reached`]):
/// vkback runs a queue's work in the order it was given (greenfield/vkback live.rs `held`), so that
/// signal lies behind every submission of the list.
#[cfg(feature = "vklive")]
pub(crate) fn retire(queue: usize, blocks: Vec<Upload>) {
    if blocks.is_empty() {
        return;
    }
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).retire(queue, blocks);
}

/// vkback: a queue signal was recorded.
#[cfg(feature = "vklive")]
pub(crate) fn signalled(queue: usize, fence: usize, value: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).signalled(queue, fence, value);
}

/// vkback: the card has reached a queue signal. The blocks behind it are free again.
#[cfg(feature = "vklive")]
pub(crate) fn reached(fence: usize, value: u64) {
    let free = WAITING.lock().unwrap_or_else(|e| e.into_inner()).reached(fence, value);
    drop(free);
}

/// Upload memory of one request, zeroed, given back when dropped.
pub(crate) struct Upload(Kind);

enum Kind {
    /// Address, bytes.
    Low(usize, usize),
    Heap(Vec<u8>),
}

fn low() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::enabled_unless_zero("BOXON_UPLOAD_LOW"))
}

/// The first place of `n` free blocks side by side.
fn gap(taken: &[bool], n: usize) -> Option<usize> {
    let mut free = 0;
    for (i, &t) in taken.iter().enumerate() {
        free = if t { 0 } else { free + 1 };
        if free == n {
            return Some(i + 1 - n);
        }
    }
    None
}

/// Fresh zeroed memory in [4 GiB, 2^37) (title memory the GPU reaches by
/// address, `TITLE_ADDRESS_BITS`), write-watched as the title's own pools
/// are (copies then take only written pages).
pub(crate) fn reserve(len: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_RESERVE, MemExtendedParameterAddressRequirements,
        PAGE_READWRITE, VirtualAlloc2,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: (1usize << 32) as *mut _,
        HighestEndingAddress: ((1usize << boxon_vkshader::emit::TITLE_ADDRESS_BITS) - 1) as *mut _,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: a fresh allocation; the parameter points at `requirements`,
    // which outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            std::ptr::null_mut(),
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
            &mut parameter,
            1,
        )
    } as usize;
    (at != 0).then_some(at)
}

impl Upload {
    pub(crate) fn new(len: usize) -> Option<Upload> {
        if !low() {
            return Some(Upload(Kind::Heap(vec![0; len])));
        }
        let n = len.max(1).div_ceil(BLOCK);
        let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        let found = arenas.iter().enumerate().find_map(|(a, arena)| Some((a, gap(&arena.taken, n)?)));
        let (a, first) = match found {
            Some(place) => place,
            None => {
                let blocks = n.max(ARENA / BLOCK);
                let at = reserve(blocks * BLOCK)?;
                onto_the_card(at, blocks * BLOCK);
                tracing::info!(at = format_args!("{at:#x}"), bytes = blocks * BLOCK, "memory for lists' uploads, where shaders reach it by address");
                arenas.push(Arena { at, taken: vec![false; blocks] });
                (arenas.len() - 1, 0)
            }
        };
        let arena = &mut arenas[a];
        arena.taken[first..first + n].fill(true);
        let at = arena.at + first * BLOCK;
        // SAFETY: the blocks are the arena's and nobody else's now.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0, len) };
        Some(Upload(Kind::Low(at, len)))
    }

    pub(crate) fn start(&mut self) -> *mut u8 {
        match &mut self.0 {
            Kind::Low(at, _) => *at as *mut u8,
            Kind::Heap(block) => block.as_mut_ptr(),
        }
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        let Kind::Low(at, len) = self.0 else { return };
        let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(arena) = arenas.iter_mut().find(|a| (a.at..a.at + a.taken.len() * BLOCK).contains(&at)) {
            let first = (at - arena.at) / BLOCK;
            arena.taken[first..first + len.max(1).div_ceil(BLOCK)].fill(false);
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_lie_below_40_bits_and_are_used_again_zeroed() {
        let mut a = Upload::new(100).unwrap();
        let mut b = Upload::new(BLOCK + 1).unwrap();
        let (pa, pb) = (a.start(), b.start());
        assert!((pa as usize) >= 1 << 32 && (pb as usize) + 2 * BLOCK <= 1 << 40);
        assert!((pa as usize).is_multiple_of(BLOCK) && pa != pb);
        // SAFETY: 100 bytes were handed out.
        unsafe { pa.write_bytes(0xab, 100) };
        drop(a);
        // The lowest free place (another test may have taken it meanwhile;
        // zeroed either way).
        let mut c = Upload::new(100).unwrap();
        // SAFETY: as above.
        assert!(unsafe { std::slice::from_raw_parts(c.start(), 100) }.iter().all(|&x| x == 0));
        // More than an arena.
        let mut d = Upload::new(ARENA + 1).unwrap();
        // SAFETY: the bytes were handed out.
        unsafe { d.start().add(ARENA).write(1) };
        drop(b);
    }

    #[test]
    fn a_gap_is_blocks_side_by_side() {
        assert_eq!(gap(&[true, false, true, false, false, true], 1), Some(1));
        assert_eq!(gap(&[true, false, true, false, false, true], 2), Some(3));
        assert_eq!(gap(&[true, false, true, false, false, true], 3), None);
    }
}
