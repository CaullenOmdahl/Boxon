//! Native Win32 (`HWND` + `VK_KHR_win32_surface`) presentation host.
use ash::vk;
use windows_sys::Win32::Foundation::{HWND, RECT};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging::{GetClientRect, IsIconic, IsWindow};

#[derive(Default, Debug, PartialEq)]
pub struct Seen {
    pub size: Option<(u32, u32)>,
    pub destroyed: bool,
    pub mapped: Option<bool>,
}

pub struct Host {
    hwnd: HWND,
}

fn client_size(hwnd: HWND) -> Option<(u32, u32)> {
    let mut r = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    if unsafe { GetClientRect(hwnd, &mut r) } == 0 {
        return None;
    }
    let w = u32::try_from(r.right - r.left).ok()?;
    let h = u32::try_from(r.bottom - r.top).ok()?;
    (w > 0 && h > 0).then_some((w, h))
}

pub fn is_ready(parent: u64) -> bool {
    if parent == 0 {
        return false;
    }
    let hwnd = parent as usize as HWND;
    (unsafe { IsWindow(hwnd) != 0 && IsIconic(hwnd) == 0 }) && client_size(hwnd).is_some()
}

impl Host {
    pub fn open(parent: u64, log: &mut dyn FnMut(&str)) -> Result<(Host, u32, u32), String> {
        let hwnd = usize::try_from(parent).map_err(|_| format!("{parent:#x} is no HWND"))? as HWND;
        if hwnd.is_null() || unsafe { IsWindow(hwnd) } == 0 {
            return Err(format!("the game window {parent:#x} is not a valid HWND"));
        }
        let (w, h) = client_size(hwnd).ok_or_else(|| format!("the game window {parent:#x} has empty client rect"))?;
        log(&format!("vkback live: presenting into the game window {parent:#x} ({w}x{h})"));
        Ok((Host { hwnd }, w, h))
    }

    pub fn create_surface(&self, entry: &ash::Entry, instance: &ash::Instance) -> Result<vk::SurfaceKHR, String> {
        let hinst = unsafe { GetModuleHandleW(std::ptr::null()) };
        let ws = ash::khr::win32_surface::Instance::new(entry, instance);
        let ci = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(hinst as isize)
            .hwnd(self.hwnd as isize);
        unsafe { ws.create_win32_surface(&ci, None) }.map_err(|e| format!("win32 surface: {e}"))
    }

    pub fn poll(&mut self, _log: &mut dyn FnMut(&str)) -> Seen {
        if unsafe { IsWindow(self.hwnd) } == 0 {
            return Seen { destroyed: true, ..Default::default() };
        }
        if unsafe { IsIconic(self.hwnd) } != 0 {
            return Seen { mapped: Some(false), ..Default::default() };
        }
        match client_size(self.hwnd) {
            Some(sz) => Seen { mapped: Some(true), size: Some(sz), ..Default::default() },
            None => Seen { mapped: Some(false), ..Default::default() },
        }
    }

    pub fn resize(&self, _w: u32, _h: u32) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_or_invalid_hwnd_is_not_ready() {
        assert!(!is_ready(0));
        assert!(!is_ready(0xdead_beef));
        let mut msg = String::new();
        assert!(Host::open(0, &mut |s| msg = s.to_owned()).is_err());
        assert!(msg.is_empty());
    }
}
