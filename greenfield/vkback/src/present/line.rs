//! The compile line's draw (`pipewait`): the panel (overlay.rs) blended into the swapchain image's
//! bottom-left corner (blend.rs), over the held frame while the renderer waits, or over the
//! title's frame for a moment after the wait (`Source::Title { line }`).
use super::{overlay, Presenter};
use crate::dev::Dev;
use ash::vk;

impl Presenter {
    /// Records the line "`text`" with its bar at `done`/`total` over `dst` (TRANSFER_DST_OPTIMAL,
    /// left so). Nothing when the window is too small for the panel or the blend draw is missing.
    // reason: records one overlay line; the arguments are the independent pieces of it.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn draw_line(&mut self, d: &Dev, cb: vk::CommandBuffer, idx: usize, dst: vk::Image, text: &str, done: usize, total: usize) -> Result<(), String> {
        let (ew, eh) = (self.extent.width, self.extent.height);
        let (pw, ph, px) = overlay::panel(text, done, total, eh);
        let (Some((x, y)), Some(bl)) = (overlay::place(pw, ph, ew, eh), self.blend.as_ref()) else {
            return Ok(());
        };
        let bytes = px.len() as u64 * 4;
        if self.panel.as_ref().is_none_or(|b| b.size < bytes) {
            if let Some(b) = self.panel.take() {
                d.free_buf(b);
            }
            self.panel = Some(d.buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true)?);
        }
        let b = self.panel.as_ref().unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(px.as_ptr().cast::<u8>(), b.ptr, bytes as usize);
            // What was recorded before wrote dst; the draw reads and blends it.
            bl.record(cb, idx, dst, (ew, eh), b.addr, (x, y, pw, ph));
        }
        Ok(())
    }
}
