//! The HDR10 display probe (#217): whether the presenter's own WSI path (an X11 / xcb surface on
//! the process's `DISPLAY`, the server the title's window lives on; under gamescope, its Xwayland and
//! WSI layer) offers an HDR10 (`HDR10_ST2084_EXT`, 10-bit UNORM) surface format, asked before the
//! title's swapchain exists so `XDisplayTryEnableHdrMode` can answer truthfully (`hdr::title_query`).
//!
//! Ownership: called once per process (`hdr::display_probe` caches it), on the title's thread. It
//! makes and destroys its own Vulkan instance (surface + xcb surface + `VK_EXT_swapchain_colorspace`),
//! picks the GPU the renderer would (umem gpusel, `BOXON_GPU`), and an unmapped 1x1 X window that is
//! never shown; nothing outlives the call.
use crate::hdr::hdr10_format;
use ash::vk;
use std::ffi::CStr;

pub fn probe() -> Result<bool, String> {
    let entry = umem::load_entry().map_err(|e| e.to_string())?;
    let avail = unsafe { entry.enumerate_instance_extension_properties(None) }
        .map_err(|e| format!("instance extensions: {e}"))?;
    let has = |n: &CStr| avail.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
    for n in [ash::khr::surface::NAME, ash::khr::xcb_surface::NAME] {
        if !has(n) {
            return Err(format!("no {}", n.to_string_lossy()));
        }
    }
    if !has(ash::ext::swapchain_colorspace::NAME) {
        eprintln!(
            "vkback hdr: probe: no VK_EXT_swapchain_colorspace on this Vulkan loader/driver: SDR only"
        );
        return Ok(false);
    }
    let x = super::xcb::Xcb::load()?;
    let exts = [
        ash::khr::surface::NAME.as_ptr(),
        ash::khr::xcb_surface::NAME.as_ptr(),
        ash::ext::swapchain_colorspace::NAME.as_ptr(),
    ];
    let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default()
                .application_info(&app)
                .enabled_extension_names(&exts),
            None,
        )
    }
    .map_err(|e| format!("probe instance: {e}"))?;
    let r = with_instance(&entry, &instance, x);
    unsafe { instance.destroy_instance(None) };
    r
}

fn with_instance(
    entry: &ash::Entry,
    instance: &ash::Instance,
    x: &super::xcb::Xcb,
) -> Result<bool, String> {
    use umem::gpusel;
    let pdevs =
        unsafe { instance.enumerate_physical_devices() }.map_err(|e| format!("devices: {e}"))?;
    // SAFETY: devices of this instance, as Dev::new does.
    let gpus: Vec<gpusel::GpuInfo> = pdevs
        .iter()
        .map(|&p| unsafe { gpusel::describe(instance, p) })
        .collect();
    let sel = gpusel::Selector::parse_setting(gpusel::env_selector().as_deref())?;
    let phys = pdevs[gpusel::choose(&gpus, sel.as_ref(), gpusel::Needs::RENDERER)?.index];
    unsafe {
        let conn = (x.connect)(std::ptr::null(), std::ptr::null_mut());
        if (x.has_error)(conn) != 0 {
            (x.disconnect)(conn);
            return Err("xcb_connect failed (DISPLAY?)".into());
        }
        let root = x.root(conn);
        let r = if root == 0 {
            Err("the X server lists no screen".into())
        } else {
            // Never mapped: nothing shows.
            let win = x.child(conn, root, 1, 1);
            (x.flush)(conn);
            let r = surface_offers_hdr10(entry, instance, phys, conn, win);
            (x.destroy_window)(conn, win);
            (x.flush)(conn);
            r
        };
        (x.disconnect)(conn);
        r
    }
}

unsafe fn surface_offers_hdr10(
    entry: &ash::Entry,
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    conn: *mut super::xcb::Conn,
    win: u32,
) -> Result<bool, String> {
    let surface_fn = ash::khr::surface::Instance::new(entry, instance);
    let xs = ash::khr::xcb_surface::Instance::new(entry, instance);
    unsafe {
        let surf = xs
            .create_xcb_surface(
                &vk::XcbSurfaceCreateInfoKHR::default()
                    .connection(conn.cast())
                    .window(win),
                None,
            )
            .map_err(|e| format!("probe surface: {e}"))?;
        let families = instance
            .get_physical_device_queue_family_properties(phys)
            .len() as u32;
        let presentable = (0..families).any(|i| {
            surface_fn
                .get_physical_device_surface_support(phys, i, surf)
                .unwrap_or(false)
        });
        let r = if presentable {
            surface_fn
                .get_physical_device_surface_formats(phys, surf)
                .map(|f| hdr10_format(&f).is_some())
                .map_err(|e| format!("surface formats: {e}"))
        } else {
            Err("the GPU cannot present to this display".into())
        };
        surface_fn.destroy_surface(surf, None);
        r
    }
}
