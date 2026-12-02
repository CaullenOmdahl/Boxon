//! A list's upload memory (method 0x4a0): handed out by [`allocate_upload`], the list's until its
//! reset ([`reset`]), and with vkback until the card has run the list (`crate::upload::retire`).

use super::List;
use crate::object::This;

#[cfg(windows)]
pub(super) use crate::upload::Upload;

/// The memory of [`allocate_upload`] where no host GPU reads it by address.
#[cfg(not(windows))]
pub(super) struct Upload(Vec<u8>);

#[cfg(not(windows))]
impl Upload {
    pub(super) fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    pub(super) fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
pub(crate) extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    // The call goes to vkback with the address.
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::upload_given(this as *const (), size, alignment, at as u64);
    at
}

/// vkback standalone: `queue` runs these lists. Their upload blocks wait for its next signal
/// once the lists are reset ([`reset`]).
#[cfg(all(windows, feature = "vklive"))]
pub(crate) fn uploads_run_by(queue: This, lists: &[This]) {
    for &l in lists.iter().filter(|l| !l.is_null()) {
        // SAFETY: the title passes our lists.
        unsafe { &(*l.cast::<List>()).upload_queue }.store(queue as usize, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The title resets the list: its upload blocks go.
pub(super) fn reset(this: This) {
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    #[cfg_attr(not(all(windows, feature = "vklive")), allow(unused_mut))]
    let mut gone = std::mem::take(&mut *uploads.lock().unwrap_or_else(|e| e.into_inner()));
    // vkback standalone runs the list behind the title's calls: the card may not have read the
    // blocks yet. They wait for the next signal of the queue that ran the list.
    #[cfg(all(windows, feature = "vklive"))]
    {
        // SAFETY: as above.
        let queue = unsafe { &(*this.cast::<List>()).upload_queue }.swap(0, std::sync::atomic::Ordering::Relaxed);
        if queue != 0 {
            crate::upload::retire(queue, std::mem::take(&mut gone));
        }
    }
    drop(gone);
}
