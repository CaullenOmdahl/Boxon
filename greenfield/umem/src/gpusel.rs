//! Which GPU the direct Vulkan engine runs on (umem's device, and vkback's own in the replay tools).
//!
//! A selector the user gives (`BOXON_GPU`, `[gpu] device` in boxon.toml) names one device by PCI
//! address (VK_EXT_pci_bus_info), device UUID, or, as a fallback, a piece of its name; never by its
//! position in Vulkan's list, which changes with drivers, layers (`DRI_PRIME`, Mesa's device-select)
//! and hot-plugged eGPUs. Without a selector: the first discrete GPU able to run the engine, else the
//! first integrated one (APU laptops, built-in-only desktops), each with a log line saying why.
//! A selector that matches no device (an eGPU unplugged, a card moved to another slot) falls back to
//! that rule with a warning; one that picks a device unable to run the engine is an error naming
//! what it lacks.
//!
//! The choice ([`choose`]) is a pure function over [`GpuInfo`] (unit-tested without a GPU);
//! [`describe`] fills a `GpuInfo` from Vulkan. docs/gpu-selection.md. Tools that need a fact of
//! the chosen GPU before any device exists (vkback `vk-store`: its compute derivatives, its vendor
//! for the translator, #266 / #261) ask [`with_selected_gpu`].

use ash::vk;
use std::fmt;

/// The environment variable `Memory::new` (when its caller gives no selector) and `Dev::new` read.
/// The PE side resolves it with boxon.toml's `[gpu] device` and passes the result to the unix side.
pub const ENV: &str = "BOXON_GPU";

/// A selector from [`ENV`], if set to anything but blanks.
pub fn env_selector() -> Option<String> {
    std::env::var(ENV).ok().filter(|v| !v.trim().is_empty())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PciAddr {
    pub domain: u32,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}
impl fmt::Display for PciAddr {
    /// lspci's form: `0000:03:00.0`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04x}:{:02x}:{:02x}.{:x}", self.domain, self.bus, self.device, self.function)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuType { Discrete, Integrated, Virtual, Cpu, Other }
impl GpuType {
    pub fn name(self) -> &'static str {
        match self {
            GpuType::Discrete => "discrete",
            GpuType::Integrated => "integrated",
            GpuType::Virtual => "virtual",
            GpuType::Cpu => "cpu",
            GpuType::Other => "other",
        }
    }
    fn of(t: vk::PhysicalDeviceType) -> GpuType {
        match t {
            vk::PhysicalDeviceType::DISCRETE_GPU => GpuType::Discrete,
            vk::PhysicalDeviceType::INTEGRATED_GPU => GpuType::Integrated,
            vk::PhysicalDeviceType::VIRTUAL_GPU => GpuType::Virtual,
            vk::PhysicalDeviceType::CPU => GpuType::Cpu,
            _ => GpuType::Other,
        }
    }
}

/// Who opens the device, and so what it must offer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Needs {
    /// umem's title memory: exportable dma-buf memory, sparse windows at fixed device addresses.
    pub title_memory: bool,
    /// vkback renders on it (descriptor buffers, robustness2, mesh shaders: `Dev::new`'s extensions).
    pub renderer: bool,
}
impl Needs {
    /// umem's device (`Memory::new`); `renderer` when vkback renders on it too (`full_features`).
    pub fn umem(renderer: bool) -> Needs { Needs { title_memory: true, renderer } }
    /// vkback's own device (`Dev::new`: the replay tools).
    pub const RENDERER: Needs = Needs { title_memory: false, renderer: true };
}

/// What the engine requires of a device, as the device reports it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Caps {
    pub vulkan_1_3: bool,
    /// A queue family with graphics, compute and transfer.
    pub graphics_queue: bool,
    pub external_memory_fd: bool,
    pub dma_buf: bool,
    /// sparseBinding and sparseResidencyBuffer (umem's title windows).
    pub sparse: bool,
    /// A queue family with sparse binding and no graphics (umem's bind queue).
    pub sparse_queue: bool,
    /// bufferDeviceAddressCaptureReplay (title windows at chosen device addresses).
    pub capture_replay: bool,
    pub descriptor_buffer: bool,
    pub robustness2: bool,
    pub mesh_shader: bool,
    /// VK_KHR_fragment_shading_rate with a pipeline, primitive or attachment rate (optional: variable rate
    /// shading, #214; a device without it renders every draw at full rate). Not in [`Caps::missing`].
    pub fragment_shading_rate: bool,
}
impl Caps {
    /// Every capability on (tests, and the reference for what "able to run the engine" means).
    pub const ALL: Caps = Caps {
        vulkan_1_3: true, graphics_queue: true, external_memory_fd: true, dma_buf: true, sparse: true,
        sparse_queue: true, capture_replay: true, descriptor_buffer: true, robustness2: true, mesh_shader: true, fragment_shading_rate: true,
    };

    /// What `needs` requires that this device lacks, by name; empty when it can run the engine.
    pub fn missing(&self, needs: Needs) -> Vec<&'static str> {
        let mut req = vec![(self.vulkan_1_3, "Vulkan 1.3"), (self.graphics_queue, "a graphics+compute queue")];
        if needs.title_memory {
            req.extend([
                (self.external_memory_fd, "VK_KHR_external_memory_fd"),
                (self.dma_buf, "VK_EXT_external_memory_dma_buf"),
                (self.sparse, "sparse buffers (sparseBinding + sparseResidencyBuffer)"),
                (self.sparse_queue, "a queue family for sparse binds without graphics"),
                (self.capture_replay, "bufferDeviceAddressCaptureReplay"),
            ]);
        }
        if needs.renderer {
            req.extend([
                (self.descriptor_buffer, "VK_EXT_descriptor_buffer"),
                (self.robustness2, "VK_EXT_robustness2"),
                (self.mesh_shader, "VK_EXT_mesh_shader"),
            ]);
        }
        req.into_iter().filter(|(ok, _)| !ok).map(|(_, what)| what).collect()
    }
}

/// One Vulkan physical device, as the selection and the report see it.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuInfo {
    pub name: String,
    pub kind: GpuType,
    pub vendor_id: u32,
    pub device_id: u32,
    /// VkPhysicalDeviceDriverProperties::driverName ("radv", "NVIDIA", "Intel open-source Mesa driver").
    pub driver: String,
    /// None without VK_EXT_pci_bus_info (software and some virtual devices).
    pub pci: Option<PciAddr>,
    pub uuid: [u8; 16],
    /// Bytes of the largest DEVICE_LOCAL heap (VRAM; the carve-out on most integrated GPUs).
    pub local_heap: u64,
    pub caps: Caps,
}

impl GpuInfo {
    /// The selector that names this device and no other: its PCI address, else its UUID.
    pub fn selector(&self) -> Selector {
        match self.pci {
            Some(p) => Selector::Pci(p),
            None => Selector::Uuid(self.uuid),
        }
    }

    /// `name (type, 0000:03:00.0)`, for messages.
    pub fn label(&self) -> String {
        match self.pci {
            Some(p) => format!("{} ({}, {p})", self.name, self.kind.name()),
            None => format!("{} ({})", self.name, self.kind.name()),
        }
    }

    /// One line of the device list (log and report).
    pub fn line(&self, needs: Needs) -> String {
        let pci = self.pci.map_or_else(|| "no PCI address".to_owned(), |p| p.to_string());
        let missing = self.caps.missing(needs);
        let able = if missing.is_empty() { "can run the engine".to_owned() } else { format!("lacks {}", missing.join(", ")) };
        format!(
            "{} | {} | {:04x}:{:04x} | {} | {pci} | uuid {} | {} local | {able}",
            self.name, self.kind.name(), self.vendor_id, self.device_id, self.driver, uuid_text(&self.uuid), gib(self.local_heap),
        )
    }
}

fn gib(b: u64) -> String { format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64) }

/// 8-4-4-4-12 hex, as vulkaninfo prints deviceUUID.
pub fn uuid_text(u: &[u8; 16]) -> String {
    let h: String = u.iter().map(|b| format!("{b:02x}")).collect();
    format!("{}-{}-{}-{}-{}", &h[0..8], &h[8..12], &h[12..16], &h[16..20], &h[20..32])
}

/// How the user names a device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selector {
    /// `pci:0000:03:00.0`, `03:00.0`, or DRI_PRIME's `pci-0000_03_00_0`.
    Pci(PciAddr),
    /// `uuid:` and 32 hex digits, dashes allowed (vulkaninfo's deviceUUID).
    Uuid([u8; 16]),
    /// `name:` and text, or any other text: a case-insensitive piece of the device name.
    Name(String),
}

impl fmt::Display for Selector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Selector::Pci(p) => write!(f, "pci:{p}"),
            Selector::Uuid(u) => write!(f, "uuid:{}", uuid_text(u)),
            Selector::Name(n) => write!(f, "name:{n}"),
        }
    }
}

impl Selector {
    /// A setting as the user wrote it: blank or `auto` is no selector (the default rule).
    pub fn parse_setting(s: Option<&str>) -> Result<Option<Selector>, String> {
        match s.map(str::trim) {
            None | Some("") => Ok(None),
            Some(t) if t.eq_ignore_ascii_case("auto") => Ok(None),
            Some(t) => Selector::parse(t).map(Some),
        }
    }

    pub fn parse(s: &str) -> Result<Selector, String> {
        let s = s.trim();
        if s.is_empty() { return Err("empty GPU selector".into()); }
        let (prefix, rest) = match s.split_once(':') {
            Some((p, r)) if ["pci", "uuid", "name"].iter().any(|k| p.eq_ignore_ascii_case(k)) => (p.to_ascii_lowercase(), r.trim()),
            _ => (String::new(), s),
        };
        match prefix.as_str() {
            "pci" => parse_pci(rest).map(Selector::Pci).ok_or_else(|| format!("GPU selector {s:?}: not a PCI address (write it as lspci does, e.g. pci:0000:03:00.0)")),
            "uuid" => parse_uuid(rest).map(Selector::Uuid).ok_or_else(|| format!("GPU selector {s:?}: not a device UUID (32 hex digits, as vulkaninfo prints deviceUUID)")),
            "name" if rest.is_empty() => Err(format!("GPU selector {s:?}: no name after name:")),
            "name" => Ok(Selector::Name(rest.to_owned())),
            _ if rest.bytes().all(|b| b.is_ascii_digit()) => Err(format!(
                "GPU selector {s:?} looks like a position in the device list, which changes with drivers and hot-plugged GPUs; \
                 give the PCI address or UUID `boxon config` lists (or name:{s} to match a name)")),
            _ => Ok(parse_pci(rest).map(Selector::Pci)
                .or_else(|| parse_uuid(rest).map(Selector::Uuid))
                .unwrap_or_else(|| Selector::Name(rest.to_owned()))),
        }
    }

    pub fn matches(&self, g: &GpuInfo) -> bool {
        match self {
            Selector::Pci(p) => g.pci == Some(*p),
            Selector::Uuid(u) => g.uuid == *u,
            Selector::Name(n) => g.name.to_lowercase().contains(&n.to_lowercase()),
        }
    }
}

/// `[domain:]bus:device.function` in hex, or DRI_PRIME's `pci-domain_bus_device_function`.
fn parse_pci(s: &str) -> Option<PciAddr> {
    let hex = |t: &str, max: u32| u32::from_str_radix(t, 16).ok().filter(|&v| v <= max && !t.is_empty() && t.len() <= 8);
    let (domain, bus, device, function) = if let Some(r) = s.strip_prefix("pci-") {
        let p: Vec<&str> = r.split('_').collect();
        if p.len() != 4 { return None; }
        (p[0], p[1], p[2], p[3])
    } else {
        let (head, function) = s.rsplit_once('.')?;
        let p: Vec<&str> = head.split(':').collect();
        match p.len() {
            2 => ("0", p[0], p[1], function),
            3 => (p[0], p[1], p[2], function),
            _ => return None,
        }
    };
    Some(PciAddr {
        domain: hex(domain, u32::MAX)?,
        bus: hex(bus, 0xff)? as u8,
        device: hex(device, 0x1f)? as u8,
        function: hex(function, 7)? as u8,
    })
}

fn parse_uuid(s: &str) -> Option<[u8; 16]> {
    let h: String = s.chars().filter(|&c| c != '-').collect();
    if h.len() != 32 || !h.bytes().all(|b| b.is_ascii_hexdigit()) { return None; }
    let mut u = [0u8; 16];
    for (i, b) in u.iter_mut().enumerate() {
        *b = u8::from_str_radix(&h[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(u)
}

/// Why a device was chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// The selector named it; `matches` devices matched (a name can match several).
    Selected { matches: usize },
    /// No selector, or one that matched nothing: the first discrete GPU able to run the engine.
    FirstDiscrete,
    /// No discrete GPU able to run the engine: the first integrated one.
    Integrated,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    /// Position in the list given to [`choose`] (this enumeration's; never stored).
    pub index: usize,
    pub reason: Reason,
    /// The selector matched no device, so the default rule chose (warn about it).
    pub unmatched: bool,
}

/// Chooses the device for `needs`: the one `sel` names, else the first able discrete GPU, else the
/// first able integrated GPU. Err: the selected device cannot run the engine, or no device can;
/// the message names each device and what it lacks.
pub fn choose(devs: &[GpuInfo], sel: Option<&Selector>, needs: Needs) -> Result<Choice, String> {
    let able = |g: &GpuInfo| g.caps.missing(needs).is_empty();
    let mut unmatched = false;
    if let Some(s) = sel {
        let hits: Vec<usize> = (0..devs.len()).filter(|&i| s.matches(&devs[i])).collect();
        if let Some(&index) = hits.iter().find(|&&i| able(&devs[i])) {
            return Ok(Choice { index, reason: Reason::Selected { matches: hits.len() }, unmatched: false });
        }
        if !hits.is_empty() {
            let why: Vec<String> = hits.iter().map(|&i| format!("{} lacks {}", devs[i].label(), devs[i].caps.missing(needs).join(", "))).collect();
            return Err(format!("GPU selector {s} picks a device that cannot run the Vulkan engine: {}", why.join("; ")));
        }
        unmatched = true;
    }
    let first = |kind: GpuType| devs.iter().position(|g| g.kind == kind && able(g));
    if let Some(index) = first(GpuType::Discrete) {
        return Ok(Choice { index, reason: Reason::FirstDiscrete, unmatched });
    }
    if let Some(index) = first(GpuType::Integrated) {
        return Ok(Choice { index, reason: Reason::Integrated, unmatched });
    }
    let mut msg = String::new();
    if let Some(s) = sel.filter(|_| unmatched) {
        msg += &format!("GPU selector {s} matches no device; ");
    }
    if devs.is_empty() {
        msg += "Vulkan lists no device (is a Vulkan driver for this GPU installed?)";
        return Err(msg);
    }
    let why: Vec<String> = devs.iter().map(|g| {
        let m = g.caps.missing(needs);
        if m.is_empty() {
            format!("{} is not a GPU the default rule takes (name it with {ENV})", g.label())
        } else {
            format!("{} lacks {}", g.label(), m.join(", "))
        }
    }).collect();
    msg += &format!("no GPU can run the Vulkan engine: {}", why.join("; "));
    Err(msg)
}

impl Choice {
    /// `<device>: <why>`, for the log and the report.
    pub fn explain(&self, devs: &[GpuInfo], sel: Option<&Selector>, needs: Needs) -> String {
        let g = &devs[self.index];
        let why = match self.reason {
            Reason::Selected { matches: 1 } => format!("named by GPU selector {}", sel.map_or_else(String::new, |s| s.to_string())),
            Reason::Selected { matches } => {
                let others: Vec<String> = devs.iter().enumerate()
                    .filter(|&(i, d)| i != self.index && sel.is_some_and(|s| s.matches(d)))
                    .map(|(_, d)| d.selector().to_string()).collect();
                format!(
                    "first able device of {matches} that GPU selector {} matches (to use another, name it: {})",
                    sel.map_or_else(String::new, |s| s.to_string()), others.join(", "))
            }
            Reason::FirstDiscrete => "the first discrete GPU able to run the engine".to_owned(),
            Reason::Integrated => {
                let discrete: Vec<String> = devs.iter().filter(|d| d.kind == GpuType::Discrete)
                    .map(|d| format!("{} lacks {}", d.label(), d.caps.missing(needs).join(", "))).collect();
                if discrete.is_empty() {
                    "no discrete GPU, so the integrated one".to_owned()
                } else {
                    format!("no discrete GPU can run the engine ({}), so the integrated one", discrete.join("; "))
                }
            }
        };
        let warn = match sel.filter(|_| self.unmatched) {
            Some(s) => format!(" [WARNING: GPU selector {s} matches no device; the default rule chose]"),
            None => String::new(),
        };
        format!("{}: {why}{warn}", g.label())
    }
}

/// The device list and the choice, as `boxon config` shows it (`label : value` lines, under its own
/// line for the setting; `json`: for the GUI). `selector` is the setting as written; `notes` are lines
/// about how the list was made.
pub fn report(devs: &[GpuInfo], selector: Option<&str>, needs: Needs, notes: &[String], json: bool) -> String {
    let parsed = Selector::parse_setting(selector);
    let sel = parsed.as_ref().ok().and_then(Option::as_ref);
    let choice = match &parsed {
        Ok(_) => choose(devs, sel, needs),
        Err(e) => Err(e.clone()),
    };
    if json {
        return report_json(devs, selector, sel, needs, notes, &choice);
    }
    let mut out = String::new();
    let mut line = |label: &str, value: &str| out += &format!("{label:<11} : {value}\n");
    for g in devs {
        line("gpu", &g.line(needs));
    }
    if devs.is_empty() {
        line("gpu", "(Vulkan lists no device)");
    }
    match &choice {
        Ok(c) => line("gpu chosen", &c.explain(devs, sel, needs)),
        Err(e) => line("gpu chosen", &format!("NONE: {e}")),
    }
    for n in notes {
        line("gpu note", n);
    }
    out
}

fn report_json(devs: &[GpuInfo], raw: Option<&str>, sel: Option<&Selector>, needs: Needs, notes: &[String], choice: &Result<Choice, String>) -> String {
    let opt = |v: Option<String>| v.map_or_else(|| "null".to_owned(), |s| js(&s));
    let list = |v: &[String]| format!("[{}]", v.iter().map(|s| js(s)).collect::<Vec<_>>().join(","));
    let devices: Vec<String> = devs.iter().map(|g| {
        let missing: Vec<String> = g.caps.missing(needs).into_iter().map(str::to_owned).collect();
        format!(
            "{{\"name\":{},\"type\":{},\"vendor_id\":\"{:04x}\",\"device_id\":\"{:04x}\",\"driver\":{},\"pci\":{},\"uuid\":\"{}\",\"local_heap_bytes\":{},\"select_with\":{},\"missing\":{},\"vrs\":{}}}",
            js(&g.name), js(g.kind.name()), g.vendor_id, g.device_id, js(&g.driver), opt(g.pci.map(|p| p.to_string())),
            uuid_text(&g.uuid), g.local_heap, js(&g.selector().to_string()), list(&missing), g.caps.fragment_shading_rate,
        )
    }).collect();
    let (chosen, why, error, unmatched) = match choice {
        Ok(c) => (c.index.to_string(), js(&c.explain(devs, sel, needs)), "null".to_owned(), c.unmatched),
        Err(e) => ("null".to_owned(), "null".to_owned(), js(e), false),
    };
    format!(
        "{{\"selector\":{},\"selector_parsed\":{},\"selector_unmatched\":{unmatched},\"devices\":[{}],\"chosen\":{chosen},\"reason\":{why},\"error\":{error},\"notes\":{}}}\n",
        opt(raw.map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned)), opt(sel.map(|s| s.to_string())), devices.join(","), list(notes),
    )
}

/// A JSON string literal.
fn js(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// What `pdev` is and offers. Only queries; opens nothing beyond what enumerating did.
///
/// # Safety
/// `pdev` is a physical device of `instance`, made with Vulkan 1.1 or later.
pub unsafe fn describe(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> GpuInfo {
    let props = instance.get_physical_device_properties(pdev);
    let exts = instance.enumerate_device_extension_properties(pdev).unwrap_or_default();
    let has = |n: &std::ffi::CStr| exts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
    let v12 = props.api_version >= vk::API_VERSION_1_2;
    let has_pci = has(ash::ext::pci_bus_info::NAME);
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut drv = vk::PhysicalDeviceDriverProperties::default();
    let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    {
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        if v12 { p2 = p2.push_next(&mut drv); }
        if has_pci { p2 = p2.push_next(&mut pci); }
        instance.get_physical_device_properties2(pdev, &mut p2);
    }
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    if v12 {
        instance.get_physical_device_features2(pdev, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f12));
    }
    // Variable rate shading (#214): the extension and at least one of its three features.
    let fsr = has(ash::khr::fragment_shading_rate::NAME) && {
        let mut ff = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
        instance.get_physical_device_features2(pdev, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut ff));
        ff.pipeline_fragment_shading_rate == vk::TRUE || ff.primitive_fragment_shading_rate == vk::TRUE || ff.attachment_fragment_shading_rate == vk::TRUE
    };
    let f = instance.get_physical_device_features(pdev);
    let qfs = instance.get_physical_device_queue_family_properties(pdev);
    let mp = instance.get_physical_device_memory_properties(pdev);
    let local_heap = largest_device_local_heap(&mp).map_or(0, |h| mp.memory_heaps[h as usize].size);
    let text = |c: Result<&std::ffi::CStr, _>| c.map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
    GpuInfo {
        name: text(props.device_name_as_c_str()),
        kind: GpuType::of(props.device_type),
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        driver: if v12 { text(drv.driver_name_as_c_str()) } else { String::new() },
        pci: has_pci.then_some(PciAddr { domain: pci.pci_domain, bus: pci.pci_bus as u8, device: pci.pci_device as u8, function: pci.pci_function as u8 }),
        uuid: id.device_uuid,
        local_heap,
        caps: Caps {
            vulkan_1_3: props.api_version >= vk::API_VERSION_1_3,
            graphics_queue: qfs.iter().any(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)),
            external_memory_fd: has(ash::khr::external_memory_fd::NAME),
            dma_buf: has(ash::ext::external_memory_dma_buf::NAME),
            sparse: f.sparse_binding == vk::TRUE && f.sparse_residency_buffer == vk::TRUE,
            sparse_queue: qfs.iter().any(|q| q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)),
            capture_replay: f12.buffer_device_address_capture_replay == vk::TRUE,
            descriptor_buffer: has(ash::ext::descriptor_buffer::NAME),
            robustness2: has(ash::ext::robustness2::NAME),
            mesh_shader: has(ash::ext::mesh_shader::NAME),
            fragment_shading_rate: fsr,
        },
    }
}

/// Every device Vulkan lists, described, from an instance of its own (the report: nothing else
/// stays open). Enumerating opens each GPU's render node, which wakes a runtime-suspended GPU for
/// a few seconds; the engine's own start does the same.
pub fn list() -> Result<Vec<GpuInfo>, String> {
    unsafe {
        let entry = ash::Entry::load().map_err(|e| format!("vulkan loader: {e}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(|e| format!("vkCreateInstance: {e}"))?;
        let r = instance.enumerate_physical_devices().map(|ps| ps.into_iter().map(|p| describe(&instance, p)).collect()).map_err(|e| format!("vkEnumeratePhysicalDevices: {e}"));
        instance.destroy_instance(None);
        r
    }
}

/// `f` of the GPU a renderer would open (`BOXON_GPU`, else [`choose`]'s default, with umem's
/// needs), from an instance of its own (Vulkan 1.3) that is destroyed afterwards: no device is
/// made. For tools that translate before they have a device (vkback `vk-store`, `vk-replay`),
/// whose translations must be the ones a run on this machine reads.
pub fn with_selected_gpu<T>(f: impl FnOnce(&ash::Instance, vk::PhysicalDevice, &GpuInfo) -> T) -> Result<T, String> {
    let entry = crate::load_entry().map_err(|e| e.to_string())?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    // SAFETY: the instance is used only here and destroyed before `entry` goes.
    unsafe {
        let instance = entry
            .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
            .map_err(|e| format!("vkCreateInstance: {e}"))?;
        let found = (|| {
            let pdevs = instance.enumerate_physical_devices().map_err(|e| format!("vkEnumeratePhysicalDevices: {e}"))?;
            let gpus: Vec<GpuInfo> = pdevs.iter().map(|&p| describe(&instance, p)).collect();
            let sel = Selector::parse_setting(env_selector().as_deref())?;
            let choice = choose(&gpus, sel.as_ref(), Needs::umem(true))?;
            Ok(f(&instance, pdevs[choice.index], &gpus[choice.index]))
        })();
        instance.destroy_instance(None);
        found
    }
}

/// The PCI vendor id (`VkPhysicalDeviceProperties::vendorID`, AMD `0x1002`) of the GPU a renderer
/// would open ([`with_selected_gpu`]).
pub fn selected_vendor_id() -> Result<u32, String> {
    with_selected_gpu(|_, _, gpu| gpu.vendor_id)
}

/// The device's real VRAM heap: the index of the largest `DEVICE_LOCAL` heap (the first of equal
/// sizes), or `None` when no heap is device-local. The one rule for "how much VRAM does this card
/// have": [`describe`] (`GpuInfo::local_heap`), [`clamp_vram_limit_for_device`] and the `auto`
/// streaming budget ([`local_heap_budget`], vkback `streambudget`, #272) all use it.
///
/// INVARIANT (#272): never the heap of the first `DEVICE_LOCAL | HOST_VISIBLE` type (`Kind::Vram`):
/// without resizable BAR, RADV and the NVIDIA driver put that type on a separate ~256 MiB
/// CPU-visible heap, while the rest of VRAM (where `OPTIMAL` images are placed) is another heap.
/// On a UMA / integrated device the largest device-local heap is the carve-out or the shared
/// system-RAM heap; callers clamp what they derive from it (`streambudget` never exceeds the
/// legacy soft-cap ceiling).
pub fn largest_device_local_heap(mp: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    let n = (mp.memory_heap_count as usize).min(mp.memory_heaps.len());
    let mut best: Option<(u32, u64)> = None;
    for (i, h) in mp.memory_heaps[..n].iter().enumerate() {
        if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            && best.is_none_or(|(_, s)| h.size > s)
        {
            best = Some((i as u32, h.size));
        }
    }
    best.map(|(i, _)| i)
}

/// `Budget` of heap `h` from the device's memory properties and, when `VK_EXT_memory_budget` is
/// enabled, its budget properties (`heap_budget`/`heap_usage` of that heap, `budget_ext = true`);
/// without the extension the budget is the heap size and the usage a placeholder `0`. `held` and
/// `used` are left `0` (they are per-`Kind`, `Memory::budget`). Pure: unit-tested with injected
/// heap layouts.
pub fn heap_budget_of(
    mp: &vk::PhysicalDeviceMemoryProperties,
    bud: Option<&vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>,
    h: u32,
) -> crate::Budget {
    let h = h as usize;
    let size = mp.memory_heaps.get(h).map_or(0, |x| x.size);
    match bud {
        Some(b) => crate::Budget {
            heap_size: size,
            heap_budget: b.heap_budget.get(h).copied().unwrap_or(0),
            heap_usage: b.heap_usage.get(h).copied().unwrap_or(0),
            budget_ext: true,
            ..Default::default()
        },
        None => crate::Budget {
            heap_size: size,
            heap_budget: size,
            heap_usage: 0,
            budget_ext: false,
            ..Default::default()
        },
    }
}

/// The largest `DEVICE_LOCAL` heap ([`largest_device_local_heap`]) and its [`heap_budget_of`], or
/// `None` when the device has no device-local heap. What the `auto` streaming budget tiers from
/// (#272); `Memory::local_heap_budget` is this over the live device.
pub fn local_heap_budget(
    mp: &vk::PhysicalDeviceMemoryProperties,
    bud: Option<&vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>,
) -> Option<(u32, crate::Budget)> {
    largest_device_local_heap(mp).map(|h| (h, heap_budget_of(mp, bud, h)))
}

/// The first memory type (lowest index) whose flags contain `want` and none of `not`.
pub fn find_memory_type(
    mp: &vk::PhysicalDeviceMemoryProperties,
    want: vk::MemoryPropertyFlags,
    not: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..mp.memory_type_count).find(|&i| {
        let f = mp.memory_types[i as usize].property_flags;
        f.contains(want) && !f.intersects(not)
    })
}

/// The memory type `Kind::Vram` allocates from: the first `DEVICE_LOCAL | HOST_VISIBLE |
/// HOST_COHERENT` type without `HOST_CACHED` (`Memory::new` uses this one rule for `types[0]`).
pub fn vram_kind_type(mp: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    use vk::MemoryPropertyFlags as F;
    find_memory_type(
        mp,
        F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
        F::HOST_CACHED,
    )
}

/// The budget the physical VRAM line reads (vkback `residency`: `compute_over_line`,
/// `vram_high_pressure`, `vram_has_safety_floor`): the largest `DEVICE_LOCAL` heap's
/// ([`local_heap_budget`]), or, on a device with no device-local heap (or one that reports a zero
/// budget), the heap of `Kind::Vram`'s type (`kind_vram_heap`), which is what the line read before
/// `#272`. `held`/`used` are `0` (they are per-`Kind`, `Memory::budget`). Pure: unit-tested with
/// injected heap layouts.
///
/// INVARIANT (#272): the pressure signals must read the heap the streaming budget is sized from
/// ([`local_heap_budget`]) and the heap streamed textures, render targets and arena blocks are
/// placed in, never `Kind::Vram`'s heap alone. Without resizable BAR that heap is the ~256 MiB
/// CPU-visible one, so the line would measure title-memory (BAR) pressure and be blind to the
/// large heap. ReBAR, and UMA devices with one device-local heap, return the same numbers either
/// way.
pub fn physical_line_budget(
    mp: &vk::PhysicalDeviceMemoryProperties,
    bud: Option<&vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>,
    kind_vram_heap: u32,
) -> crate::Budget {
    match local_heap_budget(mp, bud) {
        Some((_, b)) if b.heap_budget > 0 => b,
        _ => heap_budget_of(mp, bud, kind_vram_heap),
    }
}

/// Clamps `vram_limit` based on detected device-local physical VRAM so low-VRAM GPUs (<= 8 GiB)
/// reserve room for host render targets and image arenas instead of letting guest write-combined
/// heaps claim 3.5 GiB of device-local VRAM before spilling to GTT-WC.
pub fn effective_vram_limit(vram_bytes: u64, requested: Option<u64>) -> Option<u64> {
    if vram_bytes == 0 || vram_bytes >= 12 * crate::GIB {
        return requested;
    }
    let cap = if vram_bytes <= 6 * crate::GIB {
        512 * crate::MIB
    } else if vram_bytes <= 8 * crate::GIB {
        1536 * crate::MIB
    } else {
        2560 * crate::MIB
    };
    Some(requested.map_or(cap, |r| r.min(cap)))
}

pub(crate) fn clamp_vram_limit_for_device(mp: &vk::PhysicalDeviceMemoryProperties, cfg: &mut crate::Config) {
    let vram_bytes = largest_device_local_heap(mp).map_or(0, |h| mp.memory_heaps[h as usize].size);
    let prev = cfg.vram_limit;
    cfg.vram_limit = effective_vram_limit(vram_bytes, prev);
    if cfg.vram_limit != prev {
        (cfg.log)(&format!(
            "umem: clamped vram_limit to {} MiB for {} MiB device-local VRAM",
            cfg.vram_limit.unwrap_or(0) / crate::MIB,
            vram_bytes / crate::MIB,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pci(bus: u8) -> PciAddr { PciAddr { domain: 0, bus, device: 0, function: 0 } }
    fn gpu(name: &str, kind: GpuType, bus: u8, caps: Caps) -> GpuInfo {
        GpuInfo {
            name: name.into(), kind, vendor_id: 0x1002, device_id: 0x7550, driver: "radv".into(),
            pci: Some(pci(bus)), uuid: [bus; 16], local_heap: 16 << 30, caps,
        }
    }
    const NO_SPARSE: Caps = Caps { sparse: false, ..Caps::ALL };
    const NO_MESH: Caps = Caps { mesh_shader: false, ..Caps::ALL };
    const LIVE: Needs = Needs { title_memory: true, renderer: true };

    #[test]
    fn default_takes_the_first_able_discrete_gpu_whatever_its_position() {
        let devs = [gpu("Radeon 780M", GpuType::Integrated, 0xc5, Caps::ALL), gpu("RX 9070 XT", GpuType::Discrete, 3, Caps::ALL)];
        let c = choose(&devs, None, LIVE).unwrap();
        assert_eq!(c, Choice { index: 1, reason: Reason::FirstDiscrete, unmatched: false });
    }

    #[test]
    fn effective_vram_limit_clamps_for_low_vram_gpus() {
        use crate::{GIB, MIB};
        assert_eq!(effective_vram_limit(16 * GIB, Some(3584 * MIB)), Some(3584 * MIB));
        assert_eq!(effective_vram_limit(16 * GIB, None), None);
        assert_eq!(effective_vram_limit(0, Some(3584 * MIB)), Some(3584 * MIB));
        assert_eq!(effective_vram_limit(10 * GIB, Some(3584 * MIB)), Some(2560 * MIB));
        assert_eq!(effective_vram_limit(8 * GIB, Some(3584 * MIB)), Some(1536 * MIB));
        assert_eq!(effective_vram_limit(8 * GIB, Some(512 * MIB)), Some(512 * MIB));
        assert_eq!(effective_vram_limit(6 * GIB, Some(3584 * MIB)), Some(512 * MIB));
        assert_eq!(effective_vram_limit(4 * GIB, None), Some(512 * MIB));
    }

    #[test]
    fn integrated_only_machine_runs_on_the_integrated_gpu() {
        let devs = [gpu("Radeon 780M", GpuType::Integrated, 0xc5, Caps::ALL), gpu("llvmpipe", GpuType::Cpu, 0, Caps::ALL)];
        let c = choose(&devs, None, LIVE).unwrap();
        assert_eq!(c.index, 0);
        assert_eq!(c.reason, Reason::Integrated);
        assert!(c.explain(&devs, None, LIVE).contains("no discrete GPU, so the integrated one"));
    }

    #[test]
    fn a_discrete_gpu_that_cannot_run_the_engine_yields_to_an_able_integrated_one() {
        let devs = [gpu("RX 5700", GpuType::Discrete, 3, NO_MESH), gpu("Radeon 780M", GpuType::Integrated, 0xc5, Caps::ALL)];
        let c = choose(&devs, None, LIVE).unwrap();
        assert_eq!((c.index, c.reason), (1, Reason::Integrated));
        let why = c.explain(&devs, None, LIVE);
        assert!(why.contains("RX 5700 (discrete, 0000:03:00.0) lacks VK_EXT_mesh_shader"), "{why}");
        // The memory layer alone (no renderer on it) does not need mesh shaders.
        assert_eq!(choose(&devs, None, Needs::umem(false)).unwrap().index, 0);
    }

    #[test]
    fn no_able_device_fails_naming_what_each_lacks() {
        let devs = [gpu("Iris Xe", GpuType::Integrated, 0, NO_SPARSE), gpu("llvmpipe", GpuType::Cpu, 1, Caps { sparse_queue: false, ..NO_SPARSE })];
        let e = choose(&devs, None, LIVE).unwrap_err();
        assert!(e.starts_with("no GPU can run the Vulkan engine"), "{e}");
        assert!(e.contains("Iris Xe (integrated, 0000:00:00.0) lacks sparse buffers"), "{e}");
        assert!(e.contains("llvmpipe (cpu, 0000:01:00.0) lacks sparse buffers (sparseBinding + sparseResidencyBuffer), a queue family"), "{e}");
        assert!(choose(&[], None, LIVE).unwrap_err().contains("Vulkan lists no device"));
    }

    #[test]
    fn an_able_cpu_device_is_never_taken_by_default() {
        let devs = [gpu("llvmpipe", GpuType::Cpu, 0, Caps::ALL)];
        let e = choose(&devs, None, LIVE).unwrap_err();
        assert!(e.contains("not a GPU the default rule takes"), "{e}");
        // ...but a selector may name it.
        let c = choose(&devs, Some(&Selector::Name("llvm".into())), LIVE).unwrap();
        assert_eq!(c.reason, Reason::Selected { matches: 1 });
    }

    #[test]
    fn selector_by_pci_address_uuid_or_name_picks_that_device() {
        let devs = [
            gpu("RX 9070 XT", GpuType::Discrete, 3, Caps::ALL),
            gpu("RX 6600", GpuType::Discrete, 8, Caps::ALL),
            gpu("Radeon 780M", GpuType::Integrated, 0xc5, Caps::ALL),
        ];
        for (s, want) in [("pci:0000:08:00.0", 1), ("08:00.0", 1), ("pci-0000_c5_00_0", 2), ("uuid:08080808-0808-0808-0808-080808080808", 1),
                          ("c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5", 2), ("780m", 2), ("name:RX 66", 1)] {
            let sel = Selector::parse(s).unwrap();
            let c = choose(&devs, Some(&sel), LIVE).unwrap();
            assert_eq!((c.index, c.reason, c.unmatched), (want, Reason::Selected { matches: 1 }, false), "{s}");
        }
    }

    #[test]
    fn a_name_matching_several_takes_the_first_able_and_says_how_to_pick_another() {
        let devs = [gpu("RX 6800", GpuType::Discrete, 3, NO_SPARSE), gpu("RX 6800", GpuType::Discrete, 8, Caps::ALL)];
        let sel = Selector::parse("rx 6800").unwrap();
        let c = choose(&devs, Some(&sel), LIVE).unwrap();
        assert_eq!((c.index, c.reason), (1, Reason::Selected { matches: 2 }));
        let why = c.explain(&devs, Some(&sel), LIVE);
        assert!(why.contains("(to use another, name it: pci:0000:03:00.0)"), "{why}");
    }

    #[test]
    fn a_selected_device_that_cannot_run_the_engine_is_an_error_not_a_silent_switch() {
        let devs = [gpu("RX 9070 XT", GpuType::Discrete, 3, Caps::ALL), gpu("Iris Xe", GpuType::Integrated, 0, NO_SPARSE)];
        let sel = Selector::parse("pci:0000:00:00.0").unwrap();
        let e = choose(&devs, Some(&sel), LIVE).unwrap_err();
        assert!(e.contains("GPU selector pci:0000:00:00.0 picks a device that cannot run the Vulkan engine: Iris Xe (integrated, 0000:00:00.0) lacks sparse buffers"), "{e}");
    }

    #[test]
    fn a_selector_matching_nothing_falls_back_to_the_default_rule_with_a_warning() {
        // The eGPU the setting names is unplugged.
        let devs = [gpu("Radeon 780M", GpuType::Integrated, 0xc5, Caps::ALL)];
        let sel = Selector::parse("pci:0000:3f:00.0").unwrap();
        let c = choose(&devs, Some(&sel), LIVE).unwrap();
        assert_eq!((c.index, c.reason, c.unmatched), (0, Reason::Integrated, true));
        assert!(c.explain(&devs, Some(&sel), LIVE).contains("WARNING: GPU selector pci:0000:3f:00.0 matches no device"));
        let e = choose(&[gpu("Iris Xe", GpuType::Integrated, 0, NO_SPARSE)], Some(&sel), LIVE).unwrap_err();
        assert!(e.starts_with("GPU selector pci:0000:3f:00.0 matches no device; no GPU can run"), "{e}");
    }

    #[test]
    fn selector_parsing() {
        assert_eq!(Selector::parse_setting(None), Ok(None));
        assert_eq!(Selector::parse_setting(Some("  ")), Ok(None));
        assert_eq!(Selector::parse_setting(Some("Auto")), Ok(None));
        assert_eq!(Selector::parse("PCI:0000:0a:1f.7"), Ok(Selector::Pci(PciAddr { domain: 0, bus: 10, device: 0x1f, function: 7 })));
        assert_eq!(Selector::parse("10000:0a:00.1"), Ok(Selector::Pci(PciAddr { domain: 0x10000, bus: 10, device: 0, function: 1 })));
        assert_eq!(Selector::parse("pci:0000:03:00.0").unwrap().to_string(), "pci:0000:03:00.0");
        assert_eq!(Selector::parse("uuid:000102030405060708090a0b0c0d0e0f").unwrap().to_string(), "uuid:00010203-0405-0607-0809-0a0b0c0d0e0f");
        assert_eq!(Selector::parse("name:  Radeon  "), Ok(Selector::Name("Radeon".into())));
        // Malformed explicit forms are errors, not names that never match.
        assert!(Selector::parse("pci:03:20.0").is_err(), "device > 0x1f");
        assert!(Selector::parse("pci:03:00.8").is_err(), "function > 7");
        assert!(Selector::parse("pci:nonsense").is_err());
        assert!(Selector::parse("uuid:1234").is_err());
        assert!(Selector::parse("name:").is_err());
        // A list position is refused.
        for s in ["0", "1", " 2 "] {
            let e = Selector::parse(s).unwrap_err();
            assert!(e.contains("position in the device list"), "{e}");
        }
        assert_eq!(Selector::parse("name:1"), Ok(Selector::Name("1".into())));
        // Anything else is a name.
        assert_eq!(Selector::parse("NVIDIA GeForce RTX 4060"), Ok(Selector::Name("NVIDIA GeForce RTX 4060".into())));
    }

    #[test]
    fn report_lists_devices_and_the_choice() {
        let devs = [gpu("Radeon 780M", GpuType::Integrated, 0xc5, Caps::ALL), gpu("RX 9070 XT", GpuType::Discrete, 3, Caps::ALL)];
        let t = report(&devs, Some("03:00.0"), LIVE, &["DRI_PRIME was set; ignored for this list".into()], false);
        let lines: Vec<&str> = t.lines().collect();
        assert_eq!(lines, [
            "gpu         : Radeon 780M | integrated | 1002:7550 | radv | 0000:c5:00.0 | uuid c5c5c5c5-c5c5-c5c5-c5c5-c5c5c5c5c5c5 | 16.0 GiB local | can run the engine",
            "gpu         : RX 9070 XT | discrete | 1002:7550 | radv | 0000:03:00.0 | uuid 03030303-0303-0303-0303-030303030303 | 16.0 GiB local | can run the engine",
            "gpu chosen  : RX 9070 XT (discrete, 0000:03:00.0): named by GPU selector pci:0000:03:00.0",
            "gpu note    : DRI_PRIME was set; ignored for this list",
        ]);
        let bad = report(&devs, Some("1"), LIVE, &[], false);
        assert!(bad.contains("gpu chosen  : NONE: GPU selector \"1\" looks like a position"), "{bad}");
    }

    #[test]
    fn json_report_is_well_formed_and_escaped() {
        let mut odd = gpu("Quote \" and \\ back\nslash", GpuType::Discrete, 3, NO_MESH);
        odd.pci = None;
        let devs = [odd, gpu("Radeon 780M", GpuType::Integrated, 0xc5, Caps::ALL)];
        let j = report(&devs, None, LIVE, &[], true);
        assert!(j.contains(r#""name":"Quote \" and \\ back\u000aslash""#), "{j}");
        assert!(j.contains(r#""pci":null"#), "{j}");
        assert!(j.contains(r#""select_with":"uuid:03030303-0303-0303-0303-030303030303""#), "{j}");
        assert!(j.contains(r#""missing":["VK_EXT_mesh_shader"]"#), "{j}");
        assert!(j.contains(r#""selector":null,"selector_parsed":null,"selector_unmatched":false"#), "{j}");
        assert!(j.contains(r#""chosen":1,"#), "{j}");
        assert!(j.contains(r#""error":null"#), "{j}");
        // VK_KHR_fragment_shading_rate is optional and reported per device (#214), for the launcher's VRS control.
        assert!(j.contains(r#""vrs":true"#), "{j}");
        // Balanced outside strings: a cheap structural check without a JSON parser.
        let (mut depth, mut in_str, mut esc) = (0i32, false, false);
        for c in j.chars() {
            match (in_str, esc, c) {
                (true, true, _) => esc = false,
                (true, false, '\\') => esc = true,
                (true, false, '"') => in_str = false,
                (false, _, '"') => in_str = true,
                (false, _, '{' | '[') => depth += 1,
                (false, _, '}' | ']') => depth -= 1,
                _ => {}
            }
            assert!(depth >= 0);
        }
        assert_eq!((depth, in_str), (0, false));
        let e = report(&[], Some("pci:zz"), LIVE, &[], true);
        assert!(e.contains(r#""chosen":null"#) && e.contains(r#""error":"GPU selector \"pci:zz\": not a PCI address"#), "{e}");
    }

    /// `heaps`: (size, device-local); one type per heap (the selection reads heaps only).
    fn heaps(hs: &[(u64, bool)]) -> vk::PhysicalDeviceMemoryProperties {
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: hs.len() as u32,
            ..Default::default()
        };
        for (i, &(size, local)) in hs.iter().enumerate() {
            let flags = if local {
                vk::MemoryHeapFlags::DEVICE_LOCAL
            } else {
                vk::MemoryHeapFlags::empty()
            };
            mp.memory_heaps[i] = vk::MemoryHeap { size, flags };
        }
        mp
    }

    /// INVARIANT (#272): the largest `DEVICE_LOCAL` heap, not the ~256 MiB BAR heap a card without
    /// resizable BAR also marks device-local; the first of equal sizes; `None` without one.
    #[test]
    fn largest_device_local_heap_skips_the_bar_heap_and_host_heaps() {
        let g = crate::GIB;
        let m = crate::MIB;
        assert_eq!(
            largest_device_local_heap(&heaps(&[(8 * g, true), (32 * g, false), (256 * m, true)])),
            Some(0)
        );
        assert_eq!(
            largest_device_local_heap(&heaps(&[(256 * m, true), (32 * g, false), (8 * g, true)])),
            Some(2)
        );
        assert_eq!(
            largest_device_local_heap(&heaps(&[(6 * g, true), (6 * g, true)])),
            Some(0)
        );
        assert_eq!(
            largest_device_local_heap(&heaps(&[(24 * g, true)])),
            Some(0)
        );
        assert_eq!(largest_device_local_heap(&heaps(&[(32 * g, false)])), None);
        assert_eq!(largest_device_local_heap(&heaps(&[])), None);
        // `memory_heap_count` bounds the scan: a stale larger heap past it is ignored.
        let mut mp = heaps(&[(4 * g, true)]);
        mp.memory_heaps[1] = vk::MemoryHeap {
            size: 16 * g,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        assert_eq!(largest_device_local_heap(&mp), Some(0));
    }

    #[test]
    fn heap_budget_of_reads_the_extension_only_when_given() {
        let g = crate::GIB;
        let mp = heaps(&[(8 * g, true), (32 * g, false), (256 * crate::MIB, true)]);
        let plain = heap_budget_of(&mp, None, 0);
        assert_eq!(
            (
                plain.heap_size,
                plain.heap_budget,
                plain.heap_usage,
                plain.budget_ext
            ),
            (8 * g, 8 * g, 0, false)
        );
        let mut bud = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        bud.heap_budget[0] = 7 * g;
        bud.heap_usage[0] = g;
        bud.heap_budget[2] = 200 * crate::MIB;
        let (h, b) = local_heap_budget(&mp, Some(&bud)).unwrap();
        assert_eq!(
            (h, b.heap_size, b.heap_budget, b.heap_usage, b.budget_ext),
            (0, 8 * g, 7 * g, g, true)
        );
        assert_eq!((b.held, b.used), (0, 0));
        assert!(local_heap_budget(&heaps(&[(32 * g, false)]), Some(&bud)).is_none());
        // Out-of-range heap index: zeros, no panic.
        assert_eq!(heap_budget_of(&mp, None, 99).heap_size, 0);
    }

    /// `vram_limit` clamping and the `auto` streaming budget read the same heap.
    #[test]
    fn vram_limit_clamp_uses_the_largest_device_local_heap() {
        let g = crate::GIB;
        let mut cfg = crate::Config {
            vram_limit: None,
            ..Default::default()
        };
        clamp_vram_limit_for_device(
            &heaps(&[(8 * g, true), (32 * g, false), (256 * crate::MIB, true)]),
            &mut cfg,
        );
        assert_eq!(cfg.vram_limit, effective_vram_limit(8 * g, None));
    }
}
