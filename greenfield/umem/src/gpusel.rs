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
//! Preflight is honest about what the engine really needs: 32- or 64-lane required subgroups on the
//! compute and mesh/task stages ([`SubgroupLimits`], preferring native 64-lane waves on AMD RDNA2+
//! and accepting 32-lane GPUs such as NVIDIA and Intel while rejecting `< 32`-lane or non-controllable
//! devices), OS-appropriate title-memory sharing (`VK_KHR_external_memory_fd` +
//! `VK_EXT_external_memory_dma_buf` + CPU `mmap` probe `Caps::dmabuf_mmap` on Unix;
//! `VK_EXT_external_memory_host` on Windows), and, as a non-fatal warning, resizable BAR (`Caps::rebar`,
//! [`GpuInfo::warnings`]).
//!
//! The choice ([`choose`]) is a pure function over [`GpuInfo`] (unit-tested without a GPU);
//! [`describe`] fills a `GpuInfo` from Vulkan. docs/gpu-selection.md.

use ash::vk;
use std::borrow::Cow;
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
    /// True when the device is a unified-memory APU / integrated GPU (`INTEGRATED_GPU`), where
    /// `DEVICE_LOCAL` and host-visible GTT heaps share physical DRAM (`#362`).
    pub fn is_uma(self) -> bool {
        self == GpuType::Integrated
    }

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

/// The preferred subgroup size the engine uses on hardware that supports it (`pipejob::stage_size`:
/// mesh/task always, compute by default; the console ran 64-lane waves).
pub const ENGINE_SUBGROUP: u32 = 64;
/// The minimum subgroup size the engine accepts on 32-lane GPUs (NVIDIA / Intel; `#497`).
pub const ENGINE_SUBGROUP_WAVE32: u32 = 32;
/// PCI vendor ID for AMD (`0x1002`), used to gate RDNA-specific translator shortcuts (`#497`).
pub const VENDOR_AMD: u32 = 0x1002;

/// `VkPhysicalDeviceSubgroupSizeControlProperties`: the sizes a stage may require and the stages that
/// may require one. All zero when the device does not report them (Vulkan older than 1.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubgroupLimits {
    pub min: u32,
    pub max: u32,
    /// `requiredSubgroupSizeStages`.
    pub stages: vk::ShaderStageFlags,
}
impl SubgroupLimits {
    /// The stages the engine requires a size on.
    pub const ENGINE_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
        vk::ShaderStageFlags::COMPUTE.as_raw() | vk::ShaderStageFlags::TASK_EXT.as_raw() | vk::ShaderStageFlags::MESH_EXT.as_raw(),
    );
    /// RDNA under RADV: 32 or 64 lanes on compute, task and mesh.
    pub const RDNA: SubgroupLimits = SubgroupLimits { min: 32, max: 64, stages: Self::ENGINE_STAGES };

    /// Reads them from `pdev`; zeros without Vulkan 1.3.
    ///
    /// # Safety
    /// `pdev` is a physical device of `instance`.
    pub unsafe fn query(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> SubgroupLimits {
        if instance.get_physical_device_properties(pdev).api_version < vk::API_VERSION_1_3 {
            return SubgroupLimits::default();
        }
        let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        instance.get_physical_device_properties2(pdev, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut sg));
        SubgroupLimits { min: sg.min_subgroup_size, max: sg.max_subgroup_size, stages: sg.required_subgroup_size_stages }
    }

    /// Whether `stage` may require `lanes`: the device reports the stage in `requiredSubgroupSizeStages` and
    /// `lanes` is a power of two within `[min, max]` (VUID-VkPipelineShaderStageRequiredSubgroupSizeCreateInfo-requiredSubgroupSize-02760).
    pub fn allows(&self, stage: vk::ShaderStageFlags, lanes: u32) -> bool {
        self.stages.contains(stage) && lanes.is_power_of_two() && (self.min..=self.max).contains(&lanes)
    }

    /// The size a stage that wants `lanes` may require on this device: `lanes` itself when [`allows`](Self::allows),
    /// else the nearest size inside `[min, max]` (never an invalid request), `None` when the stage cannot require a
    /// size at all (the driver then chooses) or the device reports no range.
    pub fn clamp(&self, stage: vk::ShaderStageFlags, lanes: u32) -> Option<u32> {
        if !self.stages.contains(stage) || self.max == 0 || !self.min.is_power_of_two() || !self.max.is_power_of_two() || self.min > self.max {
            return None;
        }
        Some(lanes.clamp(self.min, self.max).next_power_of_two().min(self.max))
    }

    /// Returns the engine wave size supported across all [`ENGINE_STAGES`](Self::ENGINE_STAGES):
    /// prefers [`ENGINE_SUBGROUP`] (`64`) over [`ENGINE_SUBGROUP_WAVE32`] (`32`) so AMD RDNA2+
    /// keeps native Wave64 100% untouched, while accepting 32-lane NVIDIA and Intel GPUs (`#497`).
    /// Returns `None` when the device cannot require either `64` or `32` lanes on every engine stage.
    ///
    /// // INVARIANT (#497): Always check `64` before `32` so any GPU supporting 64-lane subgroups
    /// // across `COMPUTE | TASK_EXT | MESH_EXT` stays on the untouched Wave64 path.
    pub fn engine_wave_size(&self) -> Option<u32> {
        let stages = [
            vk::ShaderStageFlags::COMPUTE,
            vk::ShaderStageFlags::TASK_EXT,
            vk::ShaderStageFlags::MESH_EXT,
        ];
        if stages.iter().all(|&st| self.allows(st, ENGINE_SUBGROUP)) {
            Some(ENGINE_SUBGROUP)
        } else if stages.iter().all(|&st| self.allows(st, ENGINE_SUBGROUP_WAVE32)) {
            Some(ENGINE_SUBGROUP_WAVE32)
        } else {
            None
        }
    }

    /// Why this device cannot give every engine stage `32`- or `64`-lane required subgroups, as a
    /// message for [`Caps::missing`]; `None` when [`Self::engine_wave_size`] is `Some(_)`.
    pub fn why_not_engine(&self) -> Option<String> {
        if self.engine_wave_size().is_some() {
            return None;
        }
        if self.max == 0 {
            return Some("32- or 64-lane subgroups (the device reports no subgroup size control)".into());
        }
        if self.max < ENGINE_SUBGROUP_WAVE32 {
            return Some(format!("32- or 64-lane subgroups (device max is {})", self.max));
        }
        if self.min > ENGINE_SUBGROUP {
            return Some(format!("32- or 64-lane subgroups (device min is {})", self.min));
        }
        let lacking: Vec<&str> = [
            (vk::ShaderStageFlags::COMPUTE, "compute"),
            (vk::ShaderStageFlags::TASK_EXT, "task"),
            (vk::ShaderStageFlags::MESH_EXT, "mesh"),
        ]
        .into_iter()
        .filter(|&(st, _)| {
            !self.stages.contains(st)
                || (!self.allows(st, ENGINE_SUBGROUP) && !self.allows(st, ENGINE_SUBGROUP_WAVE32))
        })
        .map(|(_, name)| name)
        .collect();
        (!lacking.is_empty()).then(|| {
            format!(
                "32- or 64-lane subgroups on the {} stage(s) (the device cannot require a size there)",
                lacking.join("/")
            )
        })
    }
}

/// A device without CPU-visible VRAM beyond this has no resizable BAR (the legacy 256 MiB window).
pub const BAR_WINDOW: u64 = 256 * crate::MIB;

/// What the engine requires of a device, as the device reports it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Caps {
    pub vulkan_1_3: bool,
    /// A queue family with graphics, compute and transfer.
    pub graphics_queue: bool,
    pub external_memory_fd: bool,
    pub dma_buf: bool,
    /// `VK_EXT_external_memory_host` (required for `umem` title memory on Windows; see `os_win.rs`).
    pub external_memory_host: bool,
    /// sparseBinding and sparseResidencyBuffer (umem's title windows).
    pub sparse: bool,
    /// A queue family with sparse binding and no graphics (umem's bind queue).
    pub sparse_queue: bool,
    /// bufferDeviceAddressCaptureReplay (title windows at chosen device addresses).
    pub capture_replay: bool,
    pub descriptor_buffer: bool,
    pub robustness2: bool,
    pub mesh_shader: bool,
    /// Required-subgroup-size range and stages (the renderer needs 32 or 64 lanes on compute, task and mesh).
    pub subgroup: SubgroupLimits,
    /// Whether exporting a small Vulkan buffer's dma-buf and mapping it on the CPU worked (`probe_dmabuf_mmap`):
    /// `None` when not probed (software device, missing extensions, no probe on this OS, or the probe
    /// could not run), which is not held against the device.
    pub dmabuf_mmap: Option<bool>,
    /// Not a requirement (not in [`Caps::missing`]): CPU-visible VRAM is more than the legacy 256 MiB
    /// window, or the device shares system memory ([`rebar_enabled`]). `false` is a performance warning.
    pub rebar: bool,
    /// VK_KHR_fragment_shading_rate with a pipeline, primitive or attachment rate (optional: variable rate
    /// shading, #214; a device without it renders every draw at full rate). Not in [`Caps::missing`].
    pub fragment_shading_rate: bool,
}
impl Caps {
    /// Every capability on (tests, and the reference for what "able to run the engine" means).
    pub const ALL: Caps = Caps {
        vulkan_1_3: true, graphics_queue: true, external_memory_fd: true, dma_buf: true,
        external_memory_host: true, sparse: true,
        sparse_queue: true, capture_replay: true, descriptor_buffer: true, robustness2: true, mesh_shader: true,
        subgroup: SubgroupLimits::RDNA, dmabuf_mmap: Some(true), rebar: true, fragment_shading_rate: true,
    };

    /// What `needs` requires that this device lacks, by name; empty when it can run the engine.
    ///
    /// INVARIANT (#gpu-preflight, #497): the subgroup-size (`32` or `64` lanes across compute,
    /// task, and mesh) and dma-buf `mmap` entries keep devices without subgroup size control
    /// (or `< 32`-lane GPUs) and drivers whose exported dma-bufs cannot be mapped out of the
    /// engine's device list, while admitting 32-lane NVIDIA/Intel GPUs and preserving native
    /// 64-lane preference on AMD RDNA2+.
    ///
    /// INVARIANT (#480): title-memory external-memory requirements are OS-specific and must stay in
    /// lockstep with `device.rs` and `os_unix.rs`/`os_win.rs`: Unix requires
    /// `VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf` (+ `dmabuf_mmap`), whereas
    /// Windows requires `VK_EXT_external_memory_host` and must never require the Linux-only fd/dma-buf
    /// extensions.
    pub fn missing(&self, needs: Needs) -> Vec<Cow<'static, str>> {
        self.missing_for_os(needs, cfg!(windows))
    }

    /// OS-parameterized implementation of [`Caps::missing`] so unit tests on any host OS can verify
    /// both Unix (`windows == false`) and Windows (`windows == true`) capability gating.
    fn missing_for_os(&self, needs: Needs, windows: bool) -> Vec<Cow<'static, str>> {
        let mut out: Vec<Cow<'static, str>> = vec![];
        let mut need = |ok: bool, what: &'static str| if !ok { out.push(Cow::Borrowed(what)) };
        need(self.vulkan_1_3, "Vulkan 1.3");
        need(self.graphics_queue, "a graphics+compute queue");
        if needs.title_memory {
            if windows {
                need(self.external_memory_host, "VK_EXT_external_memory_host");
            } else {
                need(self.external_memory_fd, "VK_KHR_external_memory_fd");
                need(self.dma_buf, "VK_EXT_external_memory_dma_buf");
            }
            need(self.sparse, "sparse buffers (sparseBinding + sparseResidencyBuffer)");
            need(self.sparse_queue, "a queue family for sparse binds without graphics");
            // INVARIANT (#490): Windows uses driver-assigned sparse window VAs (WDDM rejects
            // arbitrary unreserved high-canonical `opaqueCaptureAddress` values), so
            // `bufferDeviceAddressCaptureReplay` is required only on Unix.
            if !windows {
                need(self.capture_replay, "bufferDeviceAddressCaptureReplay");
                need(self.dmabuf_mmap != Some(false), "CPU mmap of exported Vulkan dma-buf");
            }
        }
        if needs.renderer {
            need(self.descriptor_buffer, "VK_EXT_descriptor_buffer");
            need(self.robustness2, "VK_EXT_robustness2");
            need(self.mesh_shader, "VK_EXT_mesh_shader");
            // Without Vulkan 1.3 the limits are unknown, and "Vulkan 1.3" above already says why.
            if self.vulkan_1_3 {
                if let Some(why) = self.subgroup.why_not_engine() {
                    out.push(Cow::Owned(why));
                }
            }
        }
        out
    }
}

/// Whether a discrete device has resizable BAR: its largest `DEVICE_LOCAL | HOST_VISIBLE` heap (what
/// `Kind::Vram` allocates from) exceeds the legacy [`BAR_WINDOW`]. Integrated, software and virtual
/// devices share system memory (no BAR window to resize), and a device with no CPU-visible VRAM type
/// has nothing to warn about, so both read `true`.
pub fn rebar_enabled(mp: &vk::PhysicalDeviceMemoryProperties, kind: GpuType) -> bool {
    if kind != GpuType::Discrete && kind != GpuType::Other {
        return true;
    }
    use vk::MemoryPropertyFlags as F;
    let want = F::DEVICE_LOCAL | F::HOST_VISIBLE;
    let n = (mp.memory_type_count as usize).min(mp.memory_types.len());
    let visible = mp.memory_types[..n].iter()
        .filter(|t| t.property_flags.contains(want))
        .filter_map(|t| mp.memory_heaps.get(t.heap_index as usize).map(|h| h.size))
        .max();
    visible.is_none_or(|b| b > BAR_WINDOW)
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
    /// Effective GPU memory pool in bytes (`#362`): equals `local_heap` on discrete GPUs, and
    /// combines carve-out + largest non-`DEVICE_LOCAL` GTT heap on multi-heap UMA APUs.
    pub effective_budget: u64,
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

    /// Non-fatal problems of a device that can run the engine (the report shows them beside "can run"; the
    /// launcher shows them without disabling the device).
    pub fn warnings(&self) -> Vec<&'static str> {
        let mut w = vec![];
        if !self.caps.rebar {
            w.push("Resizable BAR is off (CPU-visible VRAM is only the 256 MiB window): title memory falls back to slower PCIe-visible system memory; enable Above 4G Decoding and Resizable BAR in the firmware");
        }
        w
    }

    /// One line of the device list (log and report).
    pub fn line(&self, needs: Needs) -> String {
        let pci = self.pci.map_or_else(|| "no PCI address".to_owned(), |p| p.to_string());
        let missing = self.caps.missing(needs);
        let able = if missing.is_empty() { "can run the engine".to_owned() } else { format!("lacks {}", missing.join(", ")) };
        let warn: String = self.warnings().iter().map(|w| format!(" | WARNING: {w}")).collect();
        format!(
            "{} | {} | {:04x}:{:04x} | {} | {pci} | uuid {} | {} local | {able}{warn}",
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
        let missing: Vec<String> = g.caps.missing(needs).into_iter().map(Cow::into_owned).collect();
        let warnings: Vec<String> = g.warnings().into_iter().map(str::to_owned).collect();
        // "able": the launcher's "usable" (apps/boxon-gui gpu.rs); "rebar" and "warnings" are non-fatal.
        // INVARIANT (#362): `effective_budget_bytes` mirrors `effective_gpu_budget` so `boxon-gui`
        // auto-tune sees the full UMA unified pool on integrated APUs instead of only the BIOS
        // carve-out, while discrete GPUs keep `effective_budget_bytes == local_heap_bytes`.
        format!(
            "{{\"name\":{},\"type\":{},\"vendor_id\":\"{:04x}\",\"device_id\":\"{:04x}\",\"driver\":{},\"pci\":{},\"uuid\":\"{}\",\"local_heap_bytes\":{},\"effective_budget_bytes\":{},\"select_with\":{},\"able\":{},\"missing\":{},\"rebar\":{},\"warnings\":{},\"vrs\":{}}}",
            js(&g.name), js(g.kind.name()), g.vendor_id, g.device_id, js(&g.driver), opt(g.pci.map(|p| p.to_string())),
            uuid_text(&g.uuid), g.local_heap, g.effective_budget, js(&g.selector().to_string()), missing.is_empty(), list(&missing), g.caps.rebar, list(&warnings), g.caps.fragment_shading_rate,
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

/// What `pdev` is and offers. Queries, plus one short-lived probe device per GPU able to export dma-bufs
/// ([`probe_dmabuf_mmap`], freed before it returns).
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
    let kind = GpuType::of(props.device_type);
    let effective_budget = effective_gpu_budget(&mp, None, kind).map_or(local_heap, |(_, b)| b.heap_size);
    let subgroup = SubgroupLimits::query(instance, pdev);
    let has_export = has(ash::khr::external_memory_fd::NAME) && has(ash::ext::external_memory_dma_buf::NAME);
    // Software rasterizers are never the engine's device by default and their exports prove nothing.
    let dmabuf_mmap = if has_export && kind != GpuType::Cpu { probe_dmabuf_mmap(instance, pdev, &qfs) } else { None };
    let text = |c: Result<&std::ffi::CStr, _>| c.map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
    GpuInfo {
        name: text(props.device_name_as_c_str()),
        kind,
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        driver: if v12 { text(drv.driver_name_as_c_str()) } else { String::new() },
        pci: has_pci.then_some(PciAddr { domain: pci.pci_domain, bus: pci.pci_bus as u8, device: pci.pci_device as u8, function: pci.pci_function as u8 }),
        uuid: id.device_uuid,
        local_heap,
        effective_budget,
        caps: Caps {
            vulkan_1_3: props.api_version >= vk::API_VERSION_1_3,
            graphics_queue: qfs.iter().any(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)),
            external_memory_fd: has(ash::khr::external_memory_fd::NAME),
            dma_buf: has(ash::ext::external_memory_dma_buf::NAME),
            external_memory_host: has(ash::ext::external_memory_host::NAME),
            sparse: f.sparse_binding == vk::TRUE && f.sparse_residency_buffer == vk::TRUE,
            sparse_queue: qfs.iter().any(|q| q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)),
            capture_replay: f12.buffer_device_address_capture_replay == vk::TRUE,
            descriptor_buffer: has(ash::ext::descriptor_buffer::NAME),
            robustness2: has(ash::ext::robustness2::NAME),
            mesh_shader: has(ash::ext::mesh_shader::NAME),
            subgroup,
            dmabuf_mmap,
            rebar: rebar_enabled(&mp, kind),
            fragment_shading_rate: fsr,
        },
    }
}

/// Exports a small Vulkan buffer's dma-buf and maps it on the CPU, as umem's title memory does for
/// every chunk (`os_unix::make_chunk`, then `mmap` of the fd): `Some(false)` when the driver
/// exports it but the kernel refuses `mmap(PROT_READ | PROT_WRITE, MAP_SHARED)` (NVIDIA's proprietary
/// driver), `Some(true)` when it works, `None` when the probe could not run (no exportable buffer, no
/// device, out of memory, not Unix): inconclusive is never held against the device.
///
/// Opens a temporary logical device with only the two export extensions and frees everything
/// (mapping, fd, buffer, memory, device) before returning.
///
/// # Safety
/// `pdev` is a physical device of `instance`, and `qfs` its queue family properties.
#[cfg(unix)]
unsafe fn probe_dmabuf_mmap(instance: &ash::Instance, pdev: vk::PhysicalDevice, qfs: &[vk::QueueFamilyProperties]) -> Option<bool> {
    const LEN: u64 = 64 * 1024;
    let dma = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let info = vk::PhysicalDeviceExternalBufferInfo::default().usage(usage).handle_type(dma);
    let mut props = vk::ExternalBufferProperties::default();
    instance.get_physical_device_external_buffer_properties(pdev, &info, &mut props);
    if !props.external_memory_properties.external_memory_features.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE) {
        return None;
    }
    let qf = qfs.iter().position(|q| !q.queue_flags.is_empty())? as u32;
    let prio = [1.0f32];
    let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
    let exts = [ash::khr::external_memory_fd::NAME.as_ptr(), ash::ext::external_memory_dma_buf::NAME.as_ptr()];
    let device = instance.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&exts), None).ok()?;
    let r = (|| {
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(dma);
        let buffer = device.create_buffer(&vk::BufferCreateInfo::default().size(LEN).usage(usage).push_next(&mut ext), None).ok()?;
        let r = (|| {
            let req = device.get_buffer_memory_requirements(buffer);
            let mp = instance.get_physical_device_memory_properties(pdev);
            use vk::MemoryPropertyFlags as F;
            // As umem's `Kind::Vram` first, then any CPU-visible type, then whatever the buffer allows.
            let ty = [F::DEVICE_LOCAL | F::HOST_VISIBLE, F::HOST_VISIBLE, F::empty()].into_iter()
                .find_map(|want| (0..mp.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(want)))?;
            let mut exp = vk::ExportMemoryAllocateInfo::default().handle_types(dma);
            let memory = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut exp), None).ok()?;
            let r = (|| {
                device.bind_buffer_memory(buffer, memory, 0).ok()?;
                let fd = ash::khr::external_memory_fd::Device::new(instance, &device)
                    .get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(dma)).ok()?;
                let ok = mmap_works(fd, req.size as usize);
                libc::close(fd);
                Some(ok)
            })();
            device.free_memory(memory, None);
            r
        })();
        device.destroy_buffer(buffer, None);
        r
    })();
    device.destroy_device(None);
    r
}

#[cfg(not(unix))]
unsafe fn probe_dmabuf_mmap(_: &ash::Instance, _: vk::PhysicalDevice, _: &[vk::QueueFamilyProperties]) -> Option<bool> { None }

/// Whether `fd` can be mapped `PROT_READ | PROT_WRITE`, `MAP_SHARED` for `len` bytes (and unmapped again).
#[cfg(unix)]
fn mmap_works(fd: i32, len: usize) -> bool {
    unsafe {
        let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
        if p == libc::MAP_FAILED {
            return false;
        }
        libc::munmap(p, len);
        true
    }
}

/// Every device Vulkan lists, described, from an instance of its own (the report: nothing else
/// stays open). Enumerating opens each GPU's render node, which wakes a runtime-suspended GPU for
/// a few seconds; the engine's own start does the same.
pub fn list() -> Result<Vec<GpuInfo>, String> {
    // INVARIANT (#508): Route through `crate::load_entry()` so Windows disables
    // `VK_LAYER_AMD_switchable_graphics` (and loads `vulkan-1.dll` consistently) before
    // `vkCreateInstance` / `vkEnumeratePhysicalDevices`.
    let entry = crate::load_entry().map_err(|e| e.to_string())?;
    unsafe {
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(|e| format!("vkCreateInstance: {e}"))?;
        let r = instance.enumerate_physical_devices().map(|ps| ps.into_iter().map(|p| describe(&instance, p)).collect()).map_err(|e| format!("vkEnumeratePhysicalDevices: {e}"));
        instance.destroy_instance(None);
        r
    }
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
/// on discrete GPUs (#272); `Memory::local_heap_budget` is this over the live device.
pub fn local_heap_budget(
    mp: &vk::PhysicalDeviceMemoryProperties,
    bud: Option<&vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>,
) -> Option<(u32, crate::Budget)> {
    largest_device_local_heap(mp).map(|h| (h, heap_budget_of(mp, bud, h)))
}

/// The largest non-`DEVICE_LOCAL` (host-visible GTT / shared system memory) heap, or `None` when
/// every heap is `DEVICE_LOCAL` (e.g. single-unified-heap UMA drivers).
pub fn largest_host_heap(mp: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    let n = (mp.memory_heap_count as usize).min(mp.memory_heaps.len());
    let mut best: Option<(u32, u64)> = None;
    for (i, h) in mp.memory_heaps[..n].iter().enumerate() {
        if !h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            && best.is_none_or(|(_, s)| h.size > s)
        {
            best = Some((i as u32, h.size));
        }
    }
    best.map(|(i, _)| i)
}

/// Effective GPU memory pool budget for `gpu_type` (`#362`):
/// - On discrete GPUs (`!gpu_type.is_uma()`), delegates directly to [`local_heap_budget`] (zero
///   change from `#272`).
/// - On UMA / integrated APUs (`gpu_type.is_uma()`), combines the largest `DEVICE_LOCAL` heap
///   (BIOS carve-out on Linux/RADV or dedicated segment on WDDM) with the largest non-`DEVICE_LOCAL`
///   unified GTT heap when both exist as separate heaps; on single-unified-heap UMA drivers (no
///   separate non-`DEVICE_LOCAL` heap), returns the single `DEVICE_LOCAL` heap without
///   double-counting.
///
/// INVARIANT (#362): discrete GPUs MUST keep reading only `local_heap_budget`; UMA GPUs MUST NOT
/// double-count a single unified `DEVICE_LOCAL` heap or clamp high-RAM APUs to a small BIOS
/// carve-out.
pub fn effective_gpu_budget(
    mp: &vk::PhysicalDeviceMemoryProperties,
    bud: Option<&vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>,
    gpu_type: GpuType,
) -> Option<(u32, crate::Budget)> {
    let local = local_heap_budget(mp, bud);
    if !gpu_type.is_uma() {
        return local;
    }
    let host = largest_host_heap(mp).map(|h| (h, heap_budget_of(mp, bud, h)));
    match (local, host) {
        (Some((lh, lb)), Some((hh, hb))) => {
            let primary = if hb.heap_size > lb.heap_size { hh } else { lh };
            Some((
                primary,
                crate::Budget {
                    heap_size: lb.heap_size.saturating_add(hb.heap_size),
                    heap_budget: lb.heap_budget.saturating_add(hb.heap_budget),
                    heap_usage: lb.heap_usage.saturating_add(hb.heap_usage),
                    budget_ext: lb.budget_ext && hb.budget_ext,
                    ..Default::default()
                },
            ))
        }
        (Some(l), None) => Some(l),
        (None, Some(h)) => Some(h),
        (None, None) => None,
    }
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
    physical_line_budget_for(mp, bud, kind_vram_heap, GpuType::Discrete)
}

/// [`physical_line_budget`] parameterized by `gpu_type` (`#362`): on `GpuType::Integrated` reads
/// [`effective_gpu_budget`] so a small BIOS carve-out does not trip high-pressure eviction while
/// unified GTT memory is free; on discrete GPUs reads [`local_heap_budget`].
pub fn physical_line_budget_for(
    mp: &vk::PhysicalDeviceMemoryProperties,
    bud: Option<&vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>,
    kind_vram_heap: u32,
    gpu_type: GpuType,
) -> crate::Budget {
    match effective_gpu_budget(mp, bud, gpu_type) {
        Some((_, b)) if b.heap_budget > 0 => b,
        _ => heap_budget_of(mp, bud, kind_vram_heap),
    }
}

/// Minimum dynamic title VRAM cap on >= 12 GiB GPUs (3.5 GiB).
const DYNAMIC_VRAM_FLOOR: u64 = 3584 * crate::MIB;
/// Device-local VRAM reserved for `vkback` image arenas and render targets on >= 12 GiB GPUs.
const VKBACK_VRAM_RESERVE: u64 = 4 * crate::GIB;

/// Computes the effective `vram_limit` from detected device-local physical VRAM and an optional
/// caller cap `requested`.
///
/// INVARIANT (#312): On >= 12 GiB GPUs, `vram_limit` scales dynamically as
/// `max(3584 MiB, vram_bytes - 4096 MiB)` (keeping at least 4 GiB reserved for `vkback`
/// arenas/render targets), while <= 10 GiB GPUs stay clamped (`<= 2560 MiB`, `<= 1536 MiB` at
/// 8 GiB, `<= 512 MiB` at <= 6 GiB). An explicit `Some(r)` cap can only tighten the limit
/// (preserving small test limits such as `8 MiB` / `32 MiB`).
pub fn effective_vram_limit(vram_bytes: u64, requested: Option<u64>) -> Option<u64> {
    if vram_bytes == 0 {
        return requested;
    }
    let cap = if vram_bytes <= 6 * crate::GIB {
        512 * crate::MIB
    } else if vram_bytes <= 8 * crate::GIB {
        1536 * crate::MIB
    } else if vram_bytes < 12 * crate::GIB {
        2560 * crate::MIB
    } else {
        vram_bytes
            .saturating_sub(VKBACK_VRAM_RESERVE)
            .max(DYNAMIC_VRAM_FLOOR)
    };
    Some(requested.map_or(cap, |r| r.min(cap)))
}

pub(crate) fn clamp_vram_limit_for_device(
    mp: &vk::PhysicalDeviceMemoryProperties,
    gpu_type: GpuType,
    cfg: &mut crate::Config,
) {
    let vram_bytes = effective_gpu_budget(mp, None, gpu_type).map_or(0, |(_, b)| b.heap_size);
    let prev = cfg.vram_limit;
    cfg.vram_limit = effective_vram_limit(vram_bytes, prev);
    if cfg.vram_limit != prev {
        let label = if gpu_type.is_uma() { "unified GPU" } else { "device-local VRAM" };
        (cfg.log)(&format!(
            "umem: vram_limit set to {} MiB for {} MiB {label}",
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
            pci: Some(pci(bus)), uuid: [bus; 16], local_heap: 16 << 30, effective_budget: 16 << 30, caps,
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
    fn effective_vram_limit_scales_dynamically_and_clamps_for_low_vram_gpus() {
        use crate::{GIB, MIB};
        // >= 12 GiB with dynamic (`None`) scales as `max(3584 MiB, vram - 4 GiB)` (#312).
        assert_eq!(effective_vram_limit(24 * GIB, None), Some(20 * GIB));
        assert_eq!(effective_vram_limit(16 * GIB, None), Some(12 * GIB));
        assert_eq!(effective_vram_limit(12 * GIB, None), Some(8 * GIB));
        // Explicit smaller caps remain honored as upper bounds (e.g., GPU spill tests).
        assert_eq!(effective_vram_limit(16 * GIB, Some(3584 * MIB)), Some(3584 * MIB));
        assert_eq!(effective_vram_limit(16 * GIB, Some(32 * MIB)), Some(32 * MIB));
        // Unknown VRAM size preserves requested cap unchanged.
        assert_eq!(effective_vram_limit(0, Some(3584 * MIB)), Some(3584 * MIB));
        assert_eq!(effective_vram_limit(0, None), None);
        // <= 10 GiB GPUs remain clamped <= 2560 MiB / 1536 MiB / 512 MiB.
        assert_eq!(effective_vram_limit(10 * GIB, None), Some(2560 * MIB));
        assert_eq!(effective_vram_limit(10 * GIB, Some(3584 * MIB)), Some(2560 * MIB));
        assert_eq!(effective_vram_limit(8 * GIB, None), Some(1536 * MIB));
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

    /// A 32-lane GPU (NVIDIA, or Intel's 8..32) with every stage reporting required sizes.
    const fn lanes(min: u32, max: u32) -> Caps {
        Caps { subgroup: SubgroupLimits { min, max, stages: SubgroupLimits::ENGINE_STAGES }, ..Caps::ALL }
    }
    const NVIDIA: Caps = lanes(32, 32);

    /// INVARIANT (#gpu-preflight, #497): the renderer accepts 32-lane GPUs (NVIDIA `32..=32`,
    /// Intel `8..=32`) with `engine_wave_size() == Some(32)` and prefers native 64-lane waves on
    /// AMD RDNA2+ (`Some(64)`), while still rejecting `< 32`-lane GPUs.
    #[test]
    fn wave32_and_wave64_gpus_are_accepted_while_sub32_is_rejected_497() {
        // 64-lane AMD RDNA2+ prefers native 64-lane waves.
        assert_eq!(SubgroupLimits::RDNA.engine_wave_size(), Some(64));
        assert!(Caps::ALL.missing(LIVE).is_empty());

        // 32-lane NVIDIA (32..=32) and Intel (8..=32 / 16..=32) are accepted with engine_wave_size == Some(32).
        assert_eq!(NVIDIA.subgroup.engine_wave_size(), Some(32));
        assert!(NVIDIA.missing(LIVE).is_empty());
        assert!(NVIDIA.missing(Needs::RENDERER).is_empty());
        assert!(NVIDIA.missing(Needs::umem(false)).is_empty());
        let intel = lanes(8, 32);
        assert_eq!(intel.subgroup.engine_wave_size(), Some(32));
        assert!(intel.missing(LIVE).is_empty());
        assert!(intel.missing(Needs::RENDERER).is_empty());
        assert_eq!(lanes(16, 32).subgroup.engine_wave_size(), Some(32));

        let devs = [gpu("RTX 4060", GpuType::Discrete, 3, NVIDIA)];
        assert_eq!(choose(&devs, None, LIVE).unwrap().index, 0);

        // Sub-32-lane GPU (e.g. max 16) is still rejected for rendering, not for title memory alone.
        let sub32 = lanes(8, 16);
        assert_eq!(sub32.subgroup.engine_wave_size(), None);
        let want = "32- or 64-lane subgroups (device max is 16)";
        assert_eq!(sub32.missing(LIVE), [want]);
        assert_eq!(sub32.missing(Needs::RENDERER), [want]);
        assert!(sub32.missing(Needs::umem(false)).is_empty());
        let devs = [gpu("Sub32 GPU", GpuType::Discrete, 3, sub32)];
        let e = choose(&devs, None, LIVE).unwrap_err();
        assert!(e.contains(&format!("lacks {want}")), "{e}");
        // An able integrated RDNA GPU is taken over an unusable sub-32 discrete GPU.
        let devs = [gpu("Sub32 GPU", GpuType::Discrete, 3, sub32), gpu("Radeon 780M", GpuType::Integrated, 0xc5, Caps::ALL)];
        assert_eq!(choose(&devs, None, LIVE).unwrap().index, 1);
    }

    #[test]
    fn subgroup_support_needs_the_range_and_every_engine_stage() {
        let st = |f: vk::ShaderStageFlags| Caps { subgroup: SubgroupLimits { min: 32, max: 64, stages: f }, ..Caps::ALL };
        let c = vk::ShaderStageFlags::COMPUTE;
        assert!(st(SubgroupLimits::ENGINE_STAGES).missing(LIVE).is_empty());
        let m = st(c).missing(LIVE);
        assert_eq!(m.len(), 1);
        assert!(m[0].starts_with("32- or 64-lane subgroups on the task/mesh stage(s)"), "{m:?}");
        assert!(st(vk::ShaderStageFlags::empty()).missing(LIVE)[0].contains("compute/task/mesh"));
        // A range that starts above 64 (no such device today) is named too.
        assert!(lanes(128, 128).missing(LIVE)[0].contains("device min is 128"));
        // No subgroup size control reported: say so, and on a pre-1.3 device only "Vulkan 1.3".
        let none = Caps { subgroup: SubgroupLimits::default(), ..Caps::ALL };
        assert!(none.missing(LIVE)[0].contains("reports no subgroup size control"));
        assert_eq!(Caps { vulkan_1_3: false, ..none }.missing(LIVE), ["Vulkan 1.3"]);
    }

    #[test]
    fn required_subgroup_sizes_are_clamped_into_the_device_range() {
        let (c, g, mesh) = (vk::ShaderStageFlags::COMPUTE, vk::ShaderStageFlags::FRAGMENT, vk::ShaderStageFlags::MESH_EXT);
        let rdna = SubgroupLimits::RDNA;
        assert_eq!((rdna.clamp(c, 64), rdna.clamp(c, 32), rdna.clamp(mesh, 64)), (Some(64), Some(32), Some(64)));
        assert!(rdna.allows(c, 64) && rdna.allows(c, 32) && !rdna.allows(c, 16) && !rdna.allows(c, 48) && !rdna.allows(c, 128));
        // 64 on a 32-lane device is not asked for: the nearest valid size is.
        let nv = SubgroupLimits { min: 32, max: 32, stages: SubgroupLimits::ENGINE_STAGES };
        assert_eq!((nv.clamp(c, 64), nv.clamp(mesh, 64), nv.clamp(c, 32)), (Some(32), Some(32), Some(32)));
        assert!(!nv.allows(c, 64));
        let intel = SubgroupLimits { min: 8, max: 32, stages: SubgroupLimits::ENGINE_STAGES };
        assert_eq!((intel.clamp(c, 64), intel.clamp(c, 4), intel.clamp(c, 16)), (Some(32), Some(8), Some(16)));
        // Non-power-of-two wants round up inside the range.
        assert_eq!(rdna.clamp(c, 48), Some(64));
        // A stage the device lists no required size for (graphics) and an unreported range ask for none.
        assert_eq!(rdna.clamp(g, 64), None);
        assert_eq!(SubgroupLimits::default().clamp(c, 64), None);
        assert_eq!(SubgroupLimits { min: 64, max: 32, ..rdna }.clamp(c, 64), None);
        let compute_only = SubgroupLimits { stages: c, ..rdna };
        assert_eq!((compute_only.clamp(c, 64), compute_only.clamp(mesh, 64)), (Some(64), None));
    }

    #[test]
    fn a_dma_buf_that_cannot_be_mapped_is_missing_for_title_memory_only() {
        let w = "CPU mmap of exported Vulkan dma-buf";
        let bad = Caps { dmabuf_mmap: Some(false), ..Caps::ALL };
        assert_eq!(bad.missing_for_os(LIVE, false), [w]);
        assert_eq!(bad.missing_for_os(Needs::umem(false), false), [w]);
        assert!(bad.missing_for_os(Needs::RENDERER, false).is_empty());
        // Not probed (software device, no extensions, probe could not run) is not held against it.
        assert!(Caps { dmabuf_mmap: None, ..Caps::ALL }.missing_for_os(LIVE, false).is_empty());
        #[cfg(unix)]
        {
            let devs = [gpu("RTX 4060", GpuType::Discrete, 3, bad)];
            assert!(choose(&devs, None, LIVE).unwrap_err().contains(&format!("lacks {w}")));
        }
    }

    #[test]
    fn windows_title_memory_requires_external_memory_host_not_linux_fd_480() {
        let win_gpu = Caps {
            external_memory_fd: false,
            dma_buf: false,
            dmabuf_mmap: None,
            external_memory_host: true,
            ..Caps::ALL
        };
        assert!(win_gpu.missing_for_os(LIVE, true).is_empty());
        assert!(win_gpu.missing_for_os(Needs::umem(false), true).is_empty());
        assert!(win_gpu.missing_for_os(Needs::RENDERER, true).is_empty());
        // On Unix, the same caps must still require the Linux fd + dma-buf extensions.
        assert_eq!(
            win_gpu.missing_for_os(Needs::umem(false), false),
            ["VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf"]
        );

        let no_host = Caps { external_memory_host: false, ..win_gpu };
        assert_eq!(no_host.missing_for_os(LIVE, true), ["VK_EXT_external_memory_host"]);
        assert_eq!(no_host.missing_for_os(Needs::umem(false), true), ["VK_EXT_external_memory_host"]);
        assert!(no_host.missing_for_os(Needs::RENDERER, true).is_empty());

        // INVARIANT (#490): Windows uses driver-assigned sparse window VAs, so lacking
        // `bufferDeviceAddressCaptureReplay` is allowed on Windows while still required on Unix.
        let no_replay = Caps { capture_replay: false, ..win_gpu };
        assert!(no_replay.missing_for_os(Needs::umem(false), true).is_empty());
        assert!(Caps { capture_replay: false, ..Caps::ALL }
            .missing_for_os(Needs::umem(false), false)
            .contains(&Cow::Borrowed("bufferDeviceAddressCaptureReplay")));

        #[cfg(windows)]
        {
            assert!(win_gpu.missing(Needs::umem(false)).is_empty());
            let devs = [gpu("Windows GPU", GpuType::Discrete, 3, win_gpu)];
            assert_eq!(choose(&devs, None, Needs::umem(false)).unwrap().index, 0);
            let bad = [gpu("No Host Ext", GpuType::Discrete, 3, no_host)];
            assert!(choose(&bad, None, Needs::umem(false)).unwrap_err().contains("VK_EXT_external_memory_host"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn mmap_probe_tells_mappable_fds_from_unmappable_ones() {
        use std::os::fd::AsRawFd;
        let path = std::env::temp_dir().join(format!("umem-gpusel-mmap-{}", std::process::id()));
        let f = std::fs::File::options().read(true).write(true).create(true).truncate(true).open(&path).unwrap();
        f.set_len(64 * 1024).unwrap();
        assert!(mmap_works(f.as_raw_fd(), 64 * 1024));
        drop(f);
        let _ = std::fs::remove_file(&path);
        // A pipe (like a dma-buf the driver does not let the CPU map) refuses mmap.
        let mut p = [0i32; 2];
        assert_eq!(unsafe { libc::pipe(p.as_mut_ptr()) }, 0);
        assert!(!mmap_works(p[0], 64 * 1024));
        unsafe { libc::close(p[0]); libc::close(p[1]); }
    }

    /// `types`: (property flags, heap); `heaps`: (size, device-local).
    fn mem(types: &[(vk::MemoryPropertyFlags, u32)], hs: &[(u64, bool)]) -> vk::PhysicalDeviceMemoryProperties {
        let mut mp = heaps(hs);
        mp.memory_type_count = types.len() as u32;
        for (i, &(property_flags, heap_index)) in types.iter().enumerate() {
            mp.memory_types[i] = vk::MemoryType { property_flags, heap_index };
        }
        mp
    }

    #[test]
    fn resizable_bar_is_off_when_cpu_visible_vram_is_the_256_mib_window() {
        use vk::MemoryPropertyFlags as F;
        let (g, m) = (crate::GIB, crate::MIB);
        let vis = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
        // Without ReBAR: 8 GiB device-local heap plus a separate 256 MiB visible one (RADV, NVIDIA).
        let off = mem(&[(F::DEVICE_LOCAL, 0), (F::HOST_VISIBLE | F::HOST_COHERENT, 1), (vis, 2)], &[(8 * g, true), (32 * g, false), (256 * m, true)]);
        assert!(!rebar_enabled(&off, GpuType::Discrete));
        assert!(!rebar_enabled(&mem(&[(vis, 0)], &[(246 * m, true)]), GpuType::Discrete));
        // With ReBAR the visible type lives in the whole VRAM heap.
        let on = mem(&[(F::DEVICE_LOCAL, 0), (vis, 0), (F::HOST_VISIBLE, 1)], &[(16 * g, true), (32 * g, false)]);
        assert!(rebar_enabled(&on, GpuType::Discrete));
        assert!(rebar_enabled(&mem(&[(vis, 0)], &[(256 * m + 1, true)]), GpuType::Discrete));
        // Shared-memory and software devices have no window to resize; no visible VRAM type, nothing to warn of.
        for k in [GpuType::Integrated, GpuType::Cpu, GpuType::Virtual] {
            assert!(rebar_enabled(&off, k), "{k:?}");
        }
        assert!(rebar_enabled(&mem(&[(F::DEVICE_LOCAL, 0)], &[(8 * g, true)]), GpuType::Discrete));
        assert!(rebar_enabled(&mem(&[], &[]), GpuType::Discrete));
    }

    #[test]
    fn missing_resizable_bar_is_a_warning_in_the_line_and_the_json_not_a_requirement() {
        let no_bar = Caps { rebar: false, ..Caps::ALL };
        assert!(no_bar.missing(LIVE).is_empty());
        let devs = [gpu("RX 9070 XT", GpuType::Discrete, 3, no_bar), gpu("RX 6600", GpuType::Discrete, 8, Caps::ALL)];
        assert_eq!(choose(&devs, None, LIVE).unwrap().index, 0, "a warning never rejects the device");
        assert!(devs[0].line(LIVE).contains("| can run the engine | WARNING: Resizable BAR is off"), "{}", devs[0].line(LIVE));
        assert!(!devs[1].line(LIVE).contains("WARNING"));
        let j = report(&devs, None, LIVE, &[], true);
        assert!(j.contains(r#""able":true,"missing":[],"rebar":false,"warnings":["Resizable BAR is off"#), "{j}");
        assert!(j.contains(r#""able":true,"missing":[],"rebar":true,"warnings":[],"vrs":true"#), "{j}");
    }

    /// The launcher reads `"able"` (apps/boxon-gui gpu.rs): true for a 32-lane GPU (`#497`),
    /// false with the reason in `missing` for a sub-32-lane GPU.
    #[test]
    fn json_report_marks_wave32_able_and_sub32_not_able_497() {
        let devs = [gpu("RTX 4060", GpuType::Discrete, 3, NVIDIA)];
        let j = report(&devs, None, LIVE, &[], true);
        assert!(j.contains(r#""able":true,"missing":[]"#), "{j}");
        assert!(j.contains(r#""chosen":0"#), "{j}");

        let sub32 = [gpu("Sub32 GPU", GpuType::Discrete, 3, lanes(8, 16))];
        let j2 = report(&sub32, None, LIVE, &[], true);
        assert!(j2.contains(r#""able":false,"missing":["32- or 64-lane subgroups (device max is 16)"]"#), "{j2}");
        assert!(j2.contains(r#""chosen":null"#), "{j2}");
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
            GpuType::Discrete,
            &mut cfg,
        );
        assert_eq!(cfg.vram_limit, effective_vram_limit(8 * g, None));
    }

    /// `#362`: UMA / integrated APU layouts combine carve-out + GTT without double-counting single
    /// unified heaps, while discrete GPUs stay strictly on the largest `DEVICE_LOCAL` heap.
    #[test]
    fn uma_effective_gpu_budget_handles_carveout_and_single_heap_layouts_362() {
        let g = crate::GIB;
        let m = crate::MIB;
        // 1. Linux/RADV APU layout: 512 MiB BIOS carve-out (DEVICE_LOCAL) + 32 GiB GTT (host).
        let radv_apu = heaps(&[(512 * m, true), (32 * g, false)]);
        let mut bud = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        bud.heap_budget[0] = 480 * m;
        bud.heap_usage[0] = 128 * m;
        bud.heap_budget[1] = 28 * g;
        bud.heap_usage[1] = 4 * g;

        let (h_uma, b_uma) =
            effective_gpu_budget(&radv_apu, Some(&bud), GpuType::Integrated).unwrap();
        assert_eq!(h_uma, 1);
        assert_eq!(b_uma.heap_size, 512 * m + 32 * g);
        assert_eq!(b_uma.heap_budget, 480 * m + 28 * g);
        assert_eq!(b_uma.heap_usage, 128 * m + 4 * g);
        assert!(b_uma.budget_ext);

        // Discrete GPU on the exact same heap layout still reads only heap 0 (DEVICE_LOCAL).
        let (h_disc, b_disc) =
            effective_gpu_budget(&radv_apu, Some(&bud), GpuType::Discrete).unwrap();
        assert_eq!(h_disc, 0);
        assert_eq!(b_disc.heap_size, 512 * m);
        assert_eq!(b_disc.heap_budget, 480 * m);
        assert_eq!(b_disc.heap_usage, 128 * m);

        // `clamp_vram_limit_for_device` on UMA sizes from the combined 32.5 GiB pool, not 512 MiB.
        let mut cfg = crate::Config { vram_limit: None, ..Default::default() };
        clamp_vram_limit_for_device(&radv_apu, GpuType::Integrated, &mut cfg);
        assert_eq!(cfg.vram_limit, effective_vram_limit(512 * m + 32 * g, None));

        // 2. Single-unified-heap UMA layout (ANV / Apple Silicon): one 24 GiB DEVICE_LOCAL heap.
        let single_uma = heaps(&[(24 * g, true)]);
        let mut bud2 = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        bud2.heap_budget[0] = 22 * g;
        bud2.heap_usage[0] = 3 * g;
        let (h_single, b_single) =
            effective_gpu_budget(&single_uma, Some(&bud2), GpuType::Integrated).unwrap();
        assert_eq!(h_single, 0);
        assert_eq!(b_single.heap_size, 24 * g);
        assert_eq!(b_single.heap_budget, 22 * g);
        assert_eq!(b_single.heap_usage, 3 * g);

        // `physical_line_budget_for` tracks unified pool on UMA and carve-out/VRAM on discrete.
        let line_uma = physical_line_budget_for(&radv_apu, Some(&bud), 0, GpuType::Integrated);
        assert_eq!(line_uma.heap_budget, 480 * m + 28 * g);
        let line_disc = physical_line_budget_for(&radv_apu, Some(&bud), 0, GpuType::Discrete);
        assert_eq!(line_disc.heap_budget, 480 * m);
    }

    /// `#362`: `report_json` emits `effective_budget_bytes` alongside `local_heap_bytes`.
    #[test]
    fn json_report_emits_effective_budget_bytes_for_uma_and_discrete_362() {
        let mut apu = gpu("Radeon 8060S", GpuType::Integrated, 0xc5, Caps::ALL);
        apu.local_heap = 512 * crate::MIB;
        apu.effective_budget = 512 * crate::MIB + 48 * crate::GIB;
        let disc = gpu("RX 6800", GpuType::Discrete, 0x0b, Caps::ALL);
        let devs = [apu, disc];
        let json = report(&devs, None, LIVE, &[], true);
        assert!(json.contains(&format!("\"local_heap_bytes\":{}", 512 * crate::MIB)), "{json}");
        assert!(
            json.contains(&format!("\"effective_budget_bytes\":{}", 512 * crate::MIB + 48 * crate::GIB)),
            "{json}"
        );
        assert!(
            json.contains(&format!("\"effective_budget_bytes\":{}", 16u64 << 30)),
            "{json}"
        );
    }
}
