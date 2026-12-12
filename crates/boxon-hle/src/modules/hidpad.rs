//! Controllers read over HID (`#284`; grew out of `#222`'s DualSense reader).
//!
//! The console reports gamepads through GameInput; on a PC only XInput pads
//! reach a title that way. This module reads the others itself: DualSense /
//! Edge, DualShock 4, DualShock 3, Switch pads, and any HID gamepad a
//! mapping line covers (Boxon's built-in lines or the user's `BOXON_PAD_DB`
//! file). Each report becomes SDL raw state ([`super::hid_reports`]), the
//! pad's mapping line turns it into a [`LogicalPad`], and the input poll
//! (`gameinput`'s host source) applies the user's remap and puts it in a
//! slot XInput leaves empty ([`super::pad_map::hid_pad_for_slot`]).
//!
//! Output (rumble, triggers, lightbar, player LEDs) goes through one
//! [`Output`] per pad, encoded per model ([`Protocol`]).
//!
//! Devices: a scanner (`hidpad-scan`) enumerates HID interfaces every two
//! seconds. It skips XInput interfaces (`IG_` in the path) and any HID pad
//! whose vendor and product an XInput interface or an XInput slot also has
//! (`host::xinput_ids`; Wine and some drivers expose one pad both ways:
//! XInput keeps it). It skips families
//! XInput or Steam Input own ([`Family::read_over_hid`]), pads Steam Input
//! presents as its virtual pad (`SDL_GAMECONTROLLER_IGNORE_DEVICES`,
//! [`SteamIgnore`]), devices whose top collection is not a joystick, gamepad
//! or multi-axis controller, and devices with no mapping line (logged once).
//!
//! Identity for others: [`hid_records`] and [`xinput_records`] report the
//! same records the scan decides on (the launcher's Windows detector lists
//! them), and [`slot_family`] names the model in an XInput slot from
//! `XInputGetCapabilitiesEx` (`boxon_core::controller::host`).
//!
//! Threads: per pad, `hidpad-N` reads (and attaches and detaches its
//! output) and `hidpad-out-N` writes, on separate handles because Windows
//! serialises I/O on one synchronous handle and a pending read would hold
//! writes back.
//!
//! Reports are read by declared usages through Windows' HID parser
//! (`HidP_*`) where the model declares them (DualSense over USB, Switch
//! simple mode, mapped pads), and at fixed offsets where it does not
//! (DualSense / DualShock 4 Bluetooth, DualShock 3).
//!
//! Calibration (`#297`): every pad's reading carries the user's calibration
//! for its ids and serial (`pad_map::calibration`), applied by the remap. A
//! Switch Pro's own stick calibration is read from its SPI flash at connect
//! and the pad is switched to full reports, which [`super::switch_hid`]
//! turns into the simple-mode state the mapping line reads, calibrated
//! ([`SwitchSetup`]); [`restore_report_modes`] puts it back in simple mode
//! at the end of the process.
//!
//! shortcut: touchpad position and gyro are not reported (the title's pad
//! surface has no axes for them); Switch pads are read over Bluetooth only
//! (USB needs a handshake not sent here); Joy-Con in simple mode only.

#![allow(non_snake_case)]

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Once, PoisonError};
use std::time::{Duration, Instant};

use boxon_core::controller::family::{HidDriver, InputPath};
use boxon_core::controller::host::{self, HidRecord, SteamIgnore, XInputRecord};
use boxon_core::controller::sdl::{Bus, Guid, Ids, Mapping, RawState};
use boxon_core::controller::{Family, LogicalPad, PadCal};
use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
    DIGCF_DEVICEINTERFACE, DIGCF_PRESENT, HDEVINFO, SP_DEVICE_INTERFACE_DATA,
    SP_DEVICE_INTERFACE_DETAIL_DATA_W, SetupDiDestroyDeviceInfoList, SetupDiEnumDeviceInterfaces,
    SetupDiGetClassDevsW, SetupDiGetDeviceInterfaceDetailW,
};
use windows_sys::Win32::Devices::HumanInterfaceDevice::{
    GUID_DEVINTERFACE_HID, HID_USAGE_GENERIC_HATSWITCH, HID_USAGE_GENERIC_RX, HID_USAGE_GENERIC_RY,
    HID_USAGE_GENERIC_RZ, HID_USAGE_GENERIC_X, HID_USAGE_GENERIC_Y, HID_USAGE_GENERIC_Z,
    HID_USAGE_PAGE_BUTTON, HID_USAGE_PAGE_GENERIC, HIDD_ATTRIBUTES, HIDP_CAPS, HIDP_STATUS_SUCCESS,
    HIDP_VALUE_CAPS, HidD_FreePreparsedData, HidD_GetAttributes, HidD_GetFeature,
    HidD_GetPreparsedData, HidD_GetProductString, HidD_GetSerialNumberString, HidD_SetOutputReport,
    HidP_GetCaps, HidP_GetUsageValue, HidP_GetUsages, HidP_GetValueCaps, HidP_Input,
};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, ReadFile, WriteFile,
};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::UI::Input::XboxController::{
    XINPUT_CAPABILITIES, XINPUT_CAPS_WIRELESS, XINPUT_FLAG_GAMEPAD, XInputGetCapabilities,
};

use super::dualsense_output::{Haptics, Output, Protocol, ReportSink, Transport, bluetooth_input};
use super::hid_reports::{self, HidLayout, ValueCap};
use super::pad_map;
use super::switch_hid;

/// Pads read at once (the title has four slots).
pub const MAX_PADS: usize = 4;

/// Each pad's output; the end of the process and the rumble path use them.
static OUTPUTS: [Output<HidSink>; MAX_PADS] = [const { Output::new() }; MAX_PADS];

/// The output of HID pad `index`.
pub(super) fn output(index: usize) -> &'static Output<HidSink> {
    &OUTPUTS[index]
}

/// Every pad's output, for the end of the process.
pub(super) fn outputs() -> &'static [Output<HidSink>] {
    &OUTPUTS
}

/// A pad's newest state, before the user's remap, and the user's
/// calibration for the device (`#297`, resolved once at connect).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    pub family: Family,
    pub pad: LogicalPad,
    pub cal: &'static PadCal,
}

/// Who holds which pad index, in connection order, and what XInput has.
#[derive(Default)]
struct Registry {
    paths: [Option<Vec<u16>>; MAX_PADS],
    readings: [Option<Reading>; MAX_PADS],
    order: Vec<usize>,
    /// Vendor and product of every XInput (`IG_`) interface.
    xinput_ids: Vec<(u16, u16)>,
    /// Paths already judged unusable, so the scan logs them once.
    ignored: HashSet<Vec<u16>>,
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn registry() -> MutexGuard<'static, Option<Registry>> {
    REGISTRY.lock().unwrap_or_else(PoisonError::into_inner)
}

fn with_registry<T>(f: impl FnOnce(&mut Registry) -> T) -> T {
    f(registry().get_or_insert_with(Registry::default))
}

/// Starts the scanner once.
fn start() {
    static SCAN: Once = Once::new();
    SCAN.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("hidpad-scan".into())
            .spawn(|| {
                loop {
                    scan();
                    // A pad that is off or out of range is looked for again.
                    std::thread::sleep(Duration::from_secs(2));
                }
            });
    });
}

/// Indices of connected pads, in the order they connected; starts the
/// scanner on first use.
pub fn connected() -> Vec<usize> {
    start();
    with_registry(|r| r.order.clone())
}

/// Pad `index`'s newest state.
pub fn latest(index: usize) -> Option<Reading> {
    with_registry(|r| r.readings.get(index).copied().flatten())
}

/// The model of the pad in an XInput slot whose capabilities are `record`
/// ([`xinput_record`]): its own ids, else the one family every XInput
/// (`IG_`) interface has, else [`Family::XInput`]
/// ([`host::xinput_slot_family`]).
pub fn slot_family(record: Option<XInputRecord>) -> Family {
    let ig_ids = with_registry(|r| r.xinput_ids.clone());
    host::xinput_slot_family(record.and_then(|r| r.ids), &ig_ids)
}

/// `XINPUT_CAPABILITIES_EX`: the documented capabilities, then the pad's
/// USB ids (the layout SDL and Wine use).
#[repr(C)]
#[derive(Default)]
struct CapabilitiesEx {
    capabilities: XINPUT_CAPABILITIES,
    vendor: u16,
    product: u16,
    version: u16,
    unknown1: u16,
    unknown2: u32,
}

/// `XInputGetCapabilitiesEx` (`xinput1_4.dll` ordinal 108; the first
/// argument must be 1).
type GetCapabilitiesEx = unsafe extern "system" fn(u32, u32, u32, *mut CapabilitiesEx) -> u32;

fn get_capabilities_ex() -> Option<GetCapabilitiesEx> {
    static FOUND: std::sync::OnceLock<Option<GetCapabilitiesEx>> = std::sync::OnceLock::new();
    *FOUND.get_or_init(|| {
        let name: Vec<u16> = "xinput1_4.dll".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated name; the module stays loaded for the
        // process (XInput is linked anyway).
        let module = unsafe { LoadLibraryW(name.as_ptr()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: lookup by ordinal (a pointer value below 0x10000).
        let found = unsafe { GetProcAddress(module, 108 as *const u8) }?;
        // SAFETY: ordinal 108 of xinput1_4 has this signature (SDL, Wine).
        Some(unsafe {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, GetCapabilitiesEx>(found)
        })
    })
}

/// The pad in XInput slot `slot`, if one is connected: its ids where
/// `XInputGetCapabilitiesEx` exists, and whether it is wireless. Slow for an
/// empty slot; callers poll it rarely.
pub fn xinput_record(slot: u8) -> Option<XInputRecord> {
    if let Some(ex) = get_capabilities_ex() {
        let mut caps = CapabilitiesEx::default();
        // SAFETY: room for the extended capabilities; 1 is the required
        // first argument.
        if unsafe { ex(1, u32::from(slot), XINPUT_FLAG_GAMEPAD, &mut caps) } == 0 {
            return Some(XInputRecord {
                slot,
                ids: Some((caps.vendor, caps.product)),
                wireless: caps.capabilities.Flags & XINPUT_CAPS_WIRELESS != 0,
            });
        }
        // An implementation that refuses the extended query (or an empty
        // slot): the documented one still says whether a pad is there.
    }
    let mut caps = XINPUT_CAPABILITIES::default();
    // SAFETY: room for the capabilities.
    if unsafe { XInputGetCapabilities(u32::from(slot), XINPUT_FLAG_GAMEPAD, &mut caps) } != 0 {
        return None;
    }
    Some(XInputRecord {
        slot,
        ids: None,
        wireless: caps.Flags & XINPUT_CAPS_WIRELESS != 0,
    })
}

/// Every connected XInput slot.
pub fn xinput_records() -> Vec<XInputRecord> {
    (0..MAX_PADS as u8).filter_map(xinput_record).collect()
}

/// Every present HID interface's identity (query-only access; nothing is
/// read or written).
pub fn hid_records() -> Vec<HidRecord> {
    device_paths().iter().filter_map(|p| probe(p)).collect()
}

/// A handle opened for writing output reports; `set_report` sends them as
/// HID SET_REPORT requests (the DualShock 3 takes no interrupt writes).
pub(super) struct HidSink {
    handle: HANDLE,
    set_report: bool,
}

// SAFETY: a file handle may be used from any thread, and `Output` gives one
// thread at a time access to it.
unsafe impl Send for HidSink {}

impl ReportSink for HidSink {
    fn write(&mut self, report: &[u8]) -> bool {
        if self.set_report {
            // SAFETY: a live handle and a buffer of the length given.
            return unsafe {
                HidD_SetOutputReport(self.handle, report.as_ptr().cast(), report.len() as u32)
            };
        }
        let mut written = 0u32;
        // SAFETY: a live handle and a buffer of the length given.
        let ok = unsafe {
            WriteFile(
                self.handle,
                report.as_ptr(),
                report.len() as u32,
                &mut written,
                std::ptr::null_mut(),
            )
        };
        ok != 0
    }
}

impl Drop for HidSink {
    fn drop(&mut self) {
        // SAFETY: the handle came from CreateFileW and is ours.
        unsafe { CloseHandle(self.handle) };
    }
}

/// The shortest time between two output reports.
const WRITE_INTERVAL: Duration = Duration::from_millis(4);

/// Starts pad `index`'s writer thread, and (once) releases every pad if one
/// of our threads panics (`modules::quiet_controllers_on_panic`).
fn start_writer(index: usize) {
    static WRITERS: [Once; MAX_PADS] = [const { Once::new() }; MAX_PADS];
    super::quiet_controllers_on_panic();
    WRITERS[index].call_once(|| {
        let _ = std::thread::Builder::new()
            .name(format!("hidpad-out-{index}"))
            .spawn(move || {
                let out = &OUTPUTS[index];
                let mut seen = 0;
                loop {
                    seen = out.wait(seen);
                    out.flush();
                    // At most one report per interval; changes in between
                    // collapse into the newest.
                    std::thread::sleep(WRITE_INTERVAL);
                }
            });
    });
}

const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;

fn open(path: &[u16], access: u32) -> Option<HANDLE> {
    // SAFETY: a NUL-terminated path from SetupAPI.
    let handle = unsafe {
        CreateFileW(
            path.as_ptr(),
            access,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            std::ptr::null(),
            OPEN_EXISTING,
            0,
            std::ptr::null_mut(),
        )
    };
    (handle != INVALID_HANDLE_VALUE).then_some(handle)
}

/// Which output reports pad `pad` of `family` takes, if Boxon writes to it.
fn protocol(family: Family, pad: &Pad) -> Option<Protocol> {
    match family.input_path() {
        InputPath::Hid(HidDriver::DualSense) => {
            Transport::from_input_len(pad.input_len).map(Protocol::DualSense)
        }
        InputPath::Hid(HidDriver::DualShock4) => match pad.output_len {
            hid_reports::DS4_USB_LEN => Some(Protocol::DualShock4(Transport::Usb)),
            len if len >= hid_reports::DS4_BLUETOOTH_LEN => {
                Some(Protocol::DualShock4(Transport::Bluetooth))
            }
            _ => None,
        },
        InputPath::Hid(HidDriver::DualShock3) => Some(Protocol::DualShock3),
        InputPath::Hid(HidDriver::Switch) => Some(Protocol::Switch),
        _ => None,
    }
}

/// Opens a second handle to `pad` for output and connects it to output
/// `index`. Without write access the pad stays input only.
fn connect_output(index: usize, family: Family, pad: &Pad) {
    let Some(protocol) = protocol(family, pad) else {
        tracing::info!(
            family = family.id(),
            input = pad.input_len,
            output = pad.output_len,
            "controller takes no output Boxon writes; input only"
        );
        return;
    };
    let Some(handle) = open(&pad.path, GENERIC_READ | GENERIC_WRITE) else {
        tracing::warn!(
            family = family.id(),
            error = %std::io::Error::last_os_error(),
            "controller refused write access; input works, rumble and lights do not"
        );
        return;
    };
    start_writer(index);
    OUTPUTS[index].attach(
        HidSink {
            handle,
            set_report: protocol == Protocol::DualShock3,
        },
        protocol,
        pad.output_len,
        Haptics::from_env().lightbar,
    );
}

/// An open pad: its input handle, the HID parser's description of it (freed
/// on drop), report lengths, declared values and device path.
struct Pad {
    handle: HANDLE,
    preparsed: isize,
    input_len: usize,
    output_len: usize,
    layout: HidLayout,
    /// Usages with a signed logical range, and their field width in bits.
    signed: Vec<(u16, u16)>,
    path: Vec<u16>,
}

impl Drop for Pad {
    fn drop(&mut self) {
        // SAFETY: both came from the HID API for this handle.
        unsafe {
            HidD_FreePreparsedData(self.preparsed);
            CloseHandle(self.handle);
        }
    }
}

/// Reads an interface's ids, top collection, product name and bus.
fn probe(path: &[u16]) -> Option<HidRecord> {
    // Query-only access: enough for attributes, and allowed on interfaces
    // another driver holds.
    let handle = open(path, 0)?;
    // SAFETY: a plain Windows struct for which all zeroes is valid.
    let mut attributes: HIDD_ATTRIBUTES = unsafe { std::mem::zeroed() };
    attributes.Size = std::mem::size_of::<HIDD_ATTRIBUTES>() as u32;
    // SAFETY: a live HID handle and room for the attributes.
    let known = unsafe { HidD_GetAttributes(handle, &mut attributes) };
    let mut usage = (0, 0);
    let mut preparsed: isize = 0;
    // SAFETY: a live HID handle and room for the pointer.
    if known && unsafe { HidD_GetPreparsedData(handle, &mut preparsed) } {
        // SAFETY: a plain Windows struct for which all zeroes is valid.
        let mut caps: HIDP_CAPS = unsafe { std::mem::zeroed() };
        // SAFETY: the preparations are ours until freed just below.
        if unsafe { HidP_GetCaps(preparsed, &mut caps) } == HIDP_STATUS_SUCCESS {
            usage = (caps.UsagePage, caps.Usage);
        }
        // SAFETY: from HidD_GetPreparsedData above.
        unsafe { HidD_FreePreparsedData(preparsed) };
    }
    let string = |get: unsafe extern "system" fn(HANDLE, *mut core::ffi::c_void, u32) -> bool| {
        let mut text = [0u16; 128];
        // SAFETY: a live handle and the buffer's size in bytes.
        if unsafe { get(handle, text.as_mut_ptr().cast(), (text.len() * 2) as u32) } {
            let len = text.iter().position(|&c| c == 0).unwrap_or(text.len());
            String::from_utf16_lossy(&text[..len])
        } else {
            String::new()
        }
    };
    let name = string(HidD_GetProductString);
    let serial = string(HidD_GetSerialNumberString);
    // SAFETY: the handle came from CreateFileW above.
    unsafe { CloseHandle(handle) };
    let text = String::from_utf16_lossy(path);
    known.then(|| HidRecord {
        vendor: attributes.VendorID,
        product: attributes.ProductID,
        version: attributes.VersionNumber,
        usage_page: usage.0,
        usage: usage.1,
        name,
        bus: host::bus_from_path(&text),
        xinput: is_xinput_path(path),
        serial,
    })
}

/// Whether a device path is an XInput interface (`IG_`).
fn is_xinput_path(path: &[u16]) -> bool {
    String::from_utf16_lossy(path)
        .to_ascii_lowercase()
        .contains("ig_")
}

/// One pass over the HID interfaces: notes XInput's pads and starts a
/// reader for every new usable pad while an index is free.
fn scan() {
    static STEAM: std::sync::LazyLock<SteamIgnore> =
        std::sync::LazyLock::new(|| SteamIgnore::from_var(|k| std::env::var(k).ok()));
    let paths = device_paths();
    let mut xinput_ids = Vec::new();
    let mut candidates = Vec::new();
    for path in paths {
        if is_xinput_path(&path) {
            if let Some(p) = probe(&path) {
                xinput_ids.push((p.vendor, p.product));
            }
            continue;
        }
        let known = with_registry(|r| {
            r.ignored.contains(&path) || r.paths.iter().flatten().any(|p| *p == path)
        });
        if !known {
            candidates.push(path);
        }
    }
    with_registry(|r| r.xinput_ids = xinput_ids.clone());
    if !candidates.is_empty() {
        // INVARIANT (#284): the slots' own ids too, as the launcher's
        // detector decides (`host::xinput_ids`): a pad XInput plays without
        // an `IG_` interface is not also read over HID. Asked only when a new
        // interface is probed (an empty slot is slow to ask).
        xinput_ids = host::xinput_ids(&xinput_ids, &xinput_records());
    }
    for path in candidates {
        let Some(found) = probe(&path) else { continue };
        let family = Family::resolve(found.vendor, found.product, &found.name);
        let gamepad = found.is_pad_collection();
        let reason =
            pad_map::hid_skip(&found, family, &xinput_ids, &STEAM).map(pad_map::HidSkip::reason);
        let guid = Guid::from_ids(Ids {
            bus: Bus::Usb,
            vendor: found.vendor,
            product: found.product,
            version: found.version,
        });
        let mapping = pad_map::database().lookup(guid).cloned();
        let reason = reason.or_else(|| {
            mapping
                .is_none()
                .then_some("no mapping line; add one to the controller mapping file")
        });
        if let Some(reason) = reason {
            if gamepad {
                tracing::info!(
                    vendor = format_args!("{:#06x}", found.vendor),
                    product = format_args!("{:#06x}", found.product),
                    name = found.name,
                    family = family.id(),
                    reason,
                    "HID controller not read"
                );
            }
            with_registry(|r| r.ignored.insert(path));
            continue;
        }
        let Some(mapping) = mapping else { continue };
        // INVARIANT (#297): one lookup per connection, by the same ids and
        // serial the launcher keys the calibration with.
        let cal = pad_map::calibration(
            Some((found.vendor, found.product)),
            (!found.serial.is_empty()).then_some(found.serial.as_str()),
        );
        let Some(index) = with_registry(|r| {
            let index = r.paths.iter().position(Option::is_none)?;
            r.paths[index] = Some(path.clone());
            Some(index)
        }) else {
            return; // every index is taken
        };
        let spawned = std::thread::Builder::new()
            .name(format!("hidpad-{index}"))
            .spawn(move || {
                run(index, &path, family, &mapping, cal);
                OUTPUTS[index].detach();
                forget_full_mode(&path);
                with_registry(|r| {
                    r.paths[index] = None;
                    r.readings[index] = None;
                    r.order.retain(|&i| i != index);
                });
            });
        if spawned.is_err() {
            with_registry(|r| r.paths[index] = None);
        }
    }
}

/// Opens, connects and reads pad `index` until it goes away.
fn run(index: usize, path: &[u16], family: Family, mapping: &Mapping, cal: &'static PadCal) {
    let Some(pad) = open_pad(path) else { return };
    tracing::info!(
        index,
        family = family.id(),
        mapping = mapping.name,
        report = pad.input_len,
        "controller connected over HID"
    );
    if family == Family::DualShock3 {
        // The pad sends input only after this feature report is read.
        let mut feature = [0u8; 18];
        feature[0] = 0xf2;
        // SAFETY: a live handle and a buffer of the length given.
        unsafe {
            HidD_GetFeature(
                pad.handle,
                feature.as_mut_ptr().cast(),
                feature.len() as u32,
            )
        };
    }
    connect_output(index, family, &pad);
    with_registry(|r| r.order.push(index));
    // Factory stick calibration (#297): the Switch Pro's, from its flash.
    let switch = (family == Family::SwitchPro)
        .then(|| SwitchSetup::start(index, path, pad.output_len))
        .flatten();
    read_reports(index, &pad, family, mapping, cal, switch);
}

/// Pads switched to full reports (their paths and output report lengths),
/// put back in simple mode at the end of the process; a pad found already in
/// full mode is not listed ([`FoundMode::restore`]).
static FULL_MODE: Mutex<Vec<(Vec<u16>, usize)>> = Mutex::new(Vec::new());

fn forget_full_mode(path: &[u16]) {
    FULL_MODE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .retain(|(p, _)| p != path);
}

/// Puts every Switch pad this process switched to full reports back in
/// simple HID mode, as it found them (other programs may read only that).
/// For the end of the process; best effort, nothing waits on a reply.
///
/// INVARIANT (#297): each write is as long as that pad's own output report
/// ([`switch_hid::restore_simple_mode`], the same padding as the setup's
/// requests), not a fixed Bluetooth length: a USB descriptor declares more,
/// and a HID write of another length fails.
pub fn restore_report_modes() {
    let pads = std::mem::take(&mut *FULL_MODE.lock().unwrap_or_else(PoisonError::into_inner));
    for (path, len) in pads {
        let Some(handle) = open(&path, GENERIC_WRITE) else {
            continue;
        };
        switch_hid::restore_simple_mode(&mut HandleDevice(handle), len);
        // SAFETY: the handle came from CreateFileW above.
        unsafe { CloseHandle(handle) };
    }
}

fn write_report(handle: HANDLE, report: &[u8]) -> bool {
    let mut written = 0u32;
    // SAFETY: a live handle and a buffer of the length given.
    unsafe {
        WriteFile(
            handle,
            report.as_ptr(),
            report.len() as u32,
            &mut written,
            std::ptr::null_mut(),
        ) != 0
    }
}

/// A pad's write handle as the setup's output ([`switch_hid::Device`]); it
/// does not close the handle.
struct HandleDevice(HANDLE);

impl switch_hid::Device for HandleDevice {
    fn write(&mut self, report: &[u8]) -> bool {
        write_report(self.0, report)
    }
}

/// The request handle of a [`SwitchSetup`]: closed when the setup is
/// dropped (the last holder of it, reader or timer).
struct SetupHandle(HANDLE);

// SAFETY: a file handle may be used from any thread; it is used under the
// setup's lock.
unsafe impl Send for SetupHandle {}

impl switch_hid::Device for SetupHandle {
    fn write(&mut self, report: &[u8]) -> bool {
        write_report(self.0, report)
    }
}

impl Drop for SetupHandle {
    fn drop(&mut self) {
        // SAFETY: the handle came from CreateFileW and is ours.
        unsafe { CloseHandle(self.0) };
    }
}

/// Retry pacing runs on the monotonic clock.
struct Monotonic(Instant);

impl switch_hid::Clock for Monotonic {
    fn now(&self) -> Duration {
        self.0.elapsed()
    }
}

/// How often a setup's timer looks for a retry that is due (the retries'
/// own intervals are `switch_hid::SPI_RETRY` / `MODE_RETRY`).
const SETUP_TICK: Duration = Duration::from_millis(100);

type SetupState = switch_hid::Setup<SetupHandle, Monotonic>;

/// What the reader thread and the setup's timer thread share.
struct SetupShared {
    state: Mutex<SetupState>,
    path: Vec<u16>,
    len: usize,
    /// The reader is gone; the timer ends.
    stop: AtomicBool,
}

impl SetupShared {
    fn lock(&self) -> MutexGuard<'_, SetupState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Logs what the setup did, and lists the pad for the restore at exit.
    fn handle(&self, events: Vec<switch_hid::Event>) {
        use switch_hid::Event;
        for event in events {
            match event {
                Event::SwitchSent {
                    user_block,
                    restore,
                } => {
                    // INVARIANT (#297): only a pad this reader switched goes
                    // back to simple mode at exit; one found in full mode
                    // stays there. Listed when the first request is sent,
                    // not when a full report arrives: a late reply to it
                    // must still be undone.
                    if restore {
                        FULL_MODE
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .push((self.path.clone(), self.len));
                    }
                    tracing::info!(
                        user_block,
                        restore_simple_mode_at_exit = restore,
                        "Switch Pro stick calibration read from the pad; asking for full reports"
                    );
                }
                Event::FullReports => {
                    tracing::info!("Switch Pro is sending full reports; reading full reports");
                }
                Event::CalibrationUnanswered => tracing::warn!(
                    "Switch Pro did not answer the calibration read; it reads in simple mode, uncalibrated"
                ),
                Event::FullReportsUnanswered => tracing::warn!(
                    "Switch Pro did not switch to full reports; it reads in simple mode, uncalibrated"
                ),
            }
        }
    }
}

/// Reading a Switch Pro's stick calibration and switching it to full
/// reports (`#297`, [`switch_hid::Setup`] does the work): the reader thread
/// feeds it each input report, and a timer thread (`hidpad-setup-N`, until
/// the setup settles or the reader ends) sends the retries that are due, so
/// a pad that sends nothing (simple mode reports only changes) still gets
/// them. Until a full report, and for good if the pad never answers, it
/// reads in simple mode as before.
struct SwitchSetup {
    shared: Arc<SetupShared>,
}

impl Drop for SwitchSetup {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
    }
}

impl SwitchSetup {
    /// Opens the request handle, sends the first reads and starts the
    /// timer; `None` when the pad takes no writes (it then reads in simple
    /// mode, uncalibrated).
    fn start(index: usize, path: &[u16], output_len: usize) -> Option<SwitchSetup> {
        if output_len == 0 {
            return None;
        }
        let Some(writer) = open(path, GENERIC_READ | GENERIC_WRITE) else {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "Switch Pro refused write access; its factory stick calibration is not read"
            );
            return None;
        };
        let mut events = Vec::new();
        let state = switch_hid::Setup::start(
            SetupHandle(writer),
            Monotonic(Instant::now()),
            output_len,
            &mut events,
        );
        let shared = Arc::new(SetupShared {
            state: Mutex::new(state),
            path: path.to_vec(),
            len: output_len,
            stop: AtomicBool::new(false),
        });
        shared.handle(events);
        let timer = Arc::clone(&shared);
        let spawned = std::thread::Builder::new()
            .name(format!("hidpad-setup-{index}"))
            .spawn(move || {
                while !timer.stop.load(Ordering::Relaxed) {
                    std::thread::sleep(SETUP_TICK);
                    let mut events = Vec::new();
                    let settled = {
                        let mut state = timer.lock();
                        state.tick(&mut events);
                        state.settled()
                    };
                    timer.handle(events);
                    if settled {
                        break;
                    }
                }
            });
        if spawned.is_err() {
            tracing::warn!("Switch Pro setup timer did not start; retries follow input only");
        }
        Some(SwitchSetup { shared })
    }

    /// Takes one input report: an SPI reply is kept, a full report becomes
    /// the calibrated raw state (`None` for everything else, which the
    /// simple-mode path reads as before).
    fn raw(&mut self, report: &[u8]) -> Option<RawState> {
        let mut events = Vec::new();
        let raw = self.shared.lock().on_report(report, &mut events);
        self.shared.handle(events);
        raw
    }
}

/// Reads until the pad goes away. A report that does not parse is ignored.
fn read_reports(
    index: usize,
    pad: &Pad,
    family: Family,
    mapping: &Mapping,
    cal: &'static PadCal,
    mut switch: Option<SwitchSetup>,
) {
    let mut buf = vec![0u8; pad.input_len.max(78)];
    let log = boxon_core::env::var_os("BOXON_PAD_LOG").is_some();
    let mut last: Option<LogicalPad> = None;
    loop {
        let mut read = 0u32;
        // SAFETY: a live handle and a buffer of its report length.
        let ok = unsafe {
            ReadFile(
                pad.handle,
                buf.as_mut_ptr().cast(),
                buf.len() as u32,
                &mut read,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 || read == 0 {
            return;
        }
        let report = &buf[..read as usize];
        let full = switch.as_mut().and_then(|s| s.raw(report));
        let Some(raw) = full.or_else(|| raw_state(family, pad, report)) else {
            continue;
        };
        let logical = mapping.apply(&raw);
        if last == Some(logical) {
            continue;
        }
        if log && last.is_none_or(|before| before.buttons != logical.buttons) {
            tracing::info!(
                index,
                family = family.id(),
                buttons = format_args!("{:#x}", logical.buttons),
                axes = ?logical.axes,
                "controller report"
            );
        }
        last = Some(logical);
        with_registry(|r| {
            r.readings[index] = Some(Reading {
                family,
                pad: logical,
                cal,
            });
        });
    }
}

/// A report as SDL raw state, per model.
fn raw_state(family: Family, pad: &Pad, report: &[u8]) -> Option<RawState> {
    match family.input_path() {
        InputPath::Hid(HidDriver::DualSense) => dualsense_report(pad.preparsed, report),
        InputPath::Hid(HidDriver::DualShock4) => hid_reports::ds4_input(report),
        InputPath::Hid(HidDriver::DualShock3) => hid_reports::ds3_input(report),
        // INVARIANT (#284): `None` for a report without the declared inputs
        // (`HidLayout::raw`), e.g. a Switch pad's `0x21` subcommand reply.
        _ => pad.layout.raw(
            |usage| declared_value(pad, report, usage),
            usage_buttons(pad.preparsed, report).as_deref(),
        ),
    }
}

/// Opens a pad for reading and keeps its HID description.
fn open_pad(path: &[u16]) -> Option<Pad> {
    let handle = open(path, GENERIC_READ)?;
    let mut preparsed: isize = 0;
    // SAFETY: a live HID handle and room for the pointer.
    if !unsafe { HidD_GetPreparsedData(handle, &mut preparsed) } {
        // SAFETY: the handle came from CreateFileW above.
        unsafe { CloseHandle(handle) };
        return None;
    }
    // SAFETY: a plain Windows struct for which all zeroes is valid.
    let mut caps: HIDP_CAPS = unsafe { std::mem::zeroed() };
    // SAFETY: the preparations are ours until freed.
    let status = unsafe { HidP_GetCaps(preparsed, &mut caps) };
    let (input_len, output_len, values) = if status == HIDP_STATUS_SUCCESS {
        (
            usize::from(caps.InputReportByteLength).max(1),
            usize::from(caps.OutputReportByteLength),
            usize::from(caps.NumberInputValueCaps),
        )
    } else {
        // Unknown transport: input only.
        (0, 0, 0)
    };
    let (caps, signed) = value_caps(preparsed, values);
    Some(Pad {
        handle,
        preparsed,
        input_len,
        output_len,
        layout: HidLayout::new(&caps),
        signed,
        path: path.to_vec(),
    })
}

/// The generic desktop input values a pad declares, ranges expanded, and
/// the signed ones with their bit widths.
fn value_caps(preparsed: isize, count: usize) -> (Vec<ValueCap>, Vec<(u16, u16)>) {
    let mut out = Vec::new();
    let mut signed = Vec::new();
    if count == 0 {
        return (out, signed);
    }
    let mut caps = vec![HIDP_VALUE_CAPS::default(); count];
    let mut len = count as u16;
    // SAFETY: room for `len` caps and the parser's description.
    let status = unsafe { HidP_GetValueCaps(HidP_Input, caps.as_mut_ptr(), &mut len, preparsed) };
    if status != HIDP_STATUS_SUCCESS {
        return (out, signed);
    }
    for cap in &caps[..usize::from(len)] {
        if cap.UsagePage != HID_USAGE_PAGE_GENERIC {
            continue;
        }
        // SAFETY: `IsRange` says which member of the union is written.
        let (first, last) = unsafe {
            if cap.IsRange {
                (cap.Anonymous.Range.UsageMin, cap.Anonymous.Range.UsageMax)
            } else {
                (cap.Anonymous.NotRange.Usage, cap.Anonymous.NotRange.Usage)
            }
        };
        let (min, max) = (i64::from(cap.LogicalMin), i64::from(cap.LogicalMax));
        // A descriptor that leaves the range unsigned-wide reads as unsigned.
        let max = if max < min {
            (1i64 << cap.BitSize.min(32)) - 1
        } else {
            max
        };
        for usage in first..=last {
            out.push(ValueCap { usage, min, max });
            if min < 0 {
                signed.push((usage, cap.BitSize));
            }
        }
    }
    (out, signed)
}

/// A declared usage's value in `report`. The parser hands a field's bits
/// unsigned; a signed field is sign-extended from its width.
fn declared_value(pad: &Pad, report: &[u8], usage: u16) -> Option<i64> {
    let raw = i64::from(usage_value(pad.preparsed, report, usage)?);
    match pad.signed.iter().find(|&&(u, _)| u == usage) {
        Some(&(_, bits @ 1..=32)) => {
            let shift = 64 - u32::from(bits);
            Some((raw << shift) >> shift)
        }
        _ => Some(raw),
    }
}

/// A declared usage's value in `report`, if the descriptor has it.
fn usage_value(preparsed: isize, report: &[u8], usage: u16) -> Option<u32> {
    let mut value = 0u32;
    // SAFETY: the report and the parser's description are live.
    let status = unsafe {
        HidP_GetUsageValue(
            HidP_Input,
            HID_USAGE_PAGE_GENERIC,
            0,
            usage,
            &mut value,
            preparsed,
            report.as_ptr(),
            report.len() as u32,
        )
    };
    (status == HIDP_STATUS_SUCCESS).then_some(value)
}

/// The buttons held in `report`, as HID usage numbers; `None` when the
/// report carries no buttons (another report id, `HIDP_STATUS_INCOMPATIBLE_REPORT_ID`).
fn usage_buttons(preparsed: isize, report: &[u8]) -> Option<Vec<u16>> {
    let mut usages = [0u16; 64];
    let mut len = usages.len() as u32;
    // SAFETY: the report and the parser's description are live; the API only
    // reads the report.
    let status = unsafe {
        HidP_GetUsages(
            HidP_Input,
            HID_USAGE_PAGE_BUTTON,
            0,
            usages.as_mut_ptr(),
            &mut len,
            preparsed,
            report.as_ptr() as *mut u8,
            report.len() as u32,
        )
    };
    (status == HIDP_STATUS_SUCCESS).then(|| usages[..len as usize].to_vec())
}

/// Whether `report` is a DualSense input report: USB's 0x01 or Bluetooth's
/// 0x31 (the HID parser wants the report ID in the buffer).
fn dualsense_input_report(report: &[u8]) -> bool {
    matches!(report.first(), Some(0x01 | 0x31))
}

/// A DualSense report's raw state: Bluetooth `0x31` at fixed offsets,
/// otherwise the declared fields.
fn dualsense_report(preparsed: isize, report: &[u8]) -> Option<RawState> {
    if report.len() < 2 || !dualsense_input_report(report) {
        return None;
    }
    // INVARIANT (#222): writing over Bluetooth makes the pad send these.
    if let Some(raw) = bluetooth_input(report) {
        return Some(hid_reports::dualsense_raw(
            raw.sticks,
            raw.triggers,
            raw.hat,
            &raw.usages,
        ));
    }
    let axis = |usage| usage_value(preparsed, report, usage).unwrap_or(128);
    let trigger = |usage| usage_value(preparsed, report, usage).unwrap_or(0);
    Some(hid_reports::dualsense_raw(
        [
            axis(HID_USAGE_GENERIC_X),
            axis(HID_USAGE_GENERIC_Y),
            axis(HID_USAGE_GENERIC_Z),
            axis(HID_USAGE_GENERIC_RZ),
        ],
        [trigger(HID_USAGE_GENERIC_RX), trigger(HID_USAGE_GENERIC_RY)],
        usage_value(preparsed, report, HID_USAGE_GENERIC_HATSWITCH).unwrap_or(8),
        &usage_buttons(preparsed, report).unwrap_or_default(),
    ))
}

/// Every present HID interface's device path.
fn device_paths() -> Vec<Vec<u16>> {
    let mut paths = Vec::new();
    // SAFETY: the HID interface class, no enumerator or parent window.
    let set: HDEVINFO = unsafe {
        SetupDiGetClassDevsW(
            &GUID_DEVINTERFACE_HID,
            std::ptr::null(),
            std::ptr::null_mut(),
            DIGCF_PRESENT | DIGCF_DEVICEINTERFACE,
        )
    };
    if set == -1 {
        return paths;
    }
    let mut index = 0u32;
    loop {
        // SAFETY: a plain Windows struct for which all zeroes is valid.
        let mut interface: SP_DEVICE_INTERFACE_DATA = unsafe { std::mem::zeroed() };
        interface.cbSize = std::mem::size_of::<SP_DEVICE_INTERFACE_DATA>() as u32;
        // SAFETY: the set from above, and room for one interface.
        if unsafe {
            SetupDiEnumDeviceInterfaces(
                set,
                std::ptr::null(),
                &GUID_DEVINTERFACE_HID,
                index,
                &mut interface,
            )
        } == 0
        {
            break;
        }
        index += 1;
        let mut required = 0u32;
        // SAFETY: asks for the room the detail needs.
        unsafe {
            SetupDiGetDeviceInterfaceDetailW(
                set,
                &interface,
                std::ptr::null_mut(),
                0,
                &mut required,
                std::ptr::null_mut(),
            )
        };
        if required == 0 {
            continue;
        }
        let mut buffer = vec![0u8; required as usize];
        let detail = buffer
            .as_mut_ptr()
            .cast::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>();
        // SAFETY: the buffer is the size the API asked for; cbSize is its header.
        unsafe {
            (*detail).cbSize = std::mem::size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32;
            if SetupDiGetDeviceInterfaceDetailW(
                set,
                &interface,
                detail,
                required,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ) == 0
            {
                continue;
            }
        }
        // The path starts after the u32 cbSize, as UTF-16.
        // SAFETY: the API wrote the path at this offset in our buffer.
        let path = unsafe { buffer.as_ptr().add(4).cast::<u16>() };
        let mut len = 0usize;
        // SAFETY: the API wrote a NUL-terminated path into the buffer.
        while unsafe { *path.add(len) } != 0 {
            len += 1;
        }
        // With its NUL: `CreateFileW` is given the pointer, and without one
        // it reads into whatever follows the copy on the heap (`wcslen`).
        // SAFETY: `path` is valid for `len + 1` u16s in the live buffer.
        paths.push(unsafe { std::slice::from_raw_parts(path, len + 1) }.to_vec());
    }
    // SAFETY: the set is ours.
    unsafe { SetupDiDestroyDeviceInfoList(set) };
    paths
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usb_and_bluetooth_dualsense_reports_are_accepted() {
        assert!(dualsense_input_report(&[0x01, 0]));
        assert!(dualsense_input_report(&[0x31, 0]));
        assert!(!dualsense_input_report(&[0x02, 0]));
        assert!(!dualsense_input_report(&[]));
    }

    /// The extended capabilities keep the layout `XInputGetCapabilitiesEx`
    /// writes: the ids right after the 20-byte documented part.
    #[test]
    fn capabilities_ex_layout() {
        assert_eq!(std::mem::size_of::<XINPUT_CAPABILITIES>(), 20);
        assert_eq!(std::mem::offset_of!(CapabilitiesEx, vendor), 20);
        assert_eq!(std::mem::offset_of!(CapabilitiesEx, product), 22);
        assert_eq!(std::mem::size_of::<CapabilitiesEx>(), 32);
    }

    #[test]
    fn xinput_interfaces_are_told_apart_by_their_path() {
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<_>>();
        assert!(is_xinput_path(&wide(
            r"\\?\HID#VID_045E&PID_0B12&IG_00#7&1"
        )));
        assert!(!is_xinput_path(&wide(r"\\?\HID#VID_054C&PID_0CE6#7&2")));
    }

    /// Every device path ends in its NUL and holds no other: `CreateFileW`
    /// is given the pointer alone. (Whatever HID interfaces the machine
    /// has; none is a pass. Enumeration only: nothing is opened.)
    #[test]
    fn device_paths_keep_their_terminator() {
        for path in device_paths() {
            assert_eq!(path.last(), Some(&0), "{}", String::from_utf16_lossy(&path));
            assert_eq!(path.iter().filter(|&&c| c == 0).count(), 1);
        }
    }
}
