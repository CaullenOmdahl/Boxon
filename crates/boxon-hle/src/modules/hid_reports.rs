//! HID report layouts of the pads Boxon reads and writes itself (`#284`).
//!
//! This is the half of [`super::hidpad`] with no Windows calls, so every
//! layout is tested on every host. Input reports become
//! [`RawState`] in `SDL_GameControllerDB` terms (button `bN`, axis `aN`, hat
//! `hN`), which the model's mapping line ([`boxon_core::controller::family`]
//! `BUILT_IN_MAPPINGS`, or the user's file) turns into the title's layout.
//! Output reports carry rumble, the lightbar and player LEDs; the engine that
//! sends them (one change at a time, never blocking the title) is
//! [`super::dualsense_output::Output`].
//!
//! Layouts, all with the report id as byte 0 (as Windows hands reports over):
//!
//! | model | input | output |
//! | --- | --- | --- |
//! | DualSense | HID usages (USB), `0x31` fixed offsets (Bluetooth) | `0x02` (48 B, USB), `0x31` (78 B + CRC, Bluetooth), in `dualsense_output` |
//! | DualShock 4 | `0x01` (USB, and Bluetooth before the first write), `0x11` (Bluetooth): the same 9-byte block at 1 / 3 | `0x05` (32 B, USB), `0x11` (78 B + CRC, Bluetooth) |
//! | DualShock 3 | `0x01`: buttons in bytes 2-4, sticks 6-9, L2/R2 pressure 18-19 | `0x01` (36 B): rumble, LED bitmap |
//! | Switch Pro / Joy-Con | declared HID values (Bluetooth simple mode) | `0x01` subcommand `0x30` (player lights) with neutral rumble |
//! | anything mapped | declared HID values, DirectInput axis order | none |
//!
//! Threading: values only.

use boxon_core::controller::sdl::{RawState, hat_bits, normalize};

use super::dualsense_output::{LightbarMode, OutputState, output_crc};

/// The raw state of a DualSense from its declared fields: sticks (X, Y, Z,
/// Rz), triggers (Rx, Ry), hat, and button usages 1-14. Axes go in
/// DirectInput order X, Y, Z, Rx, Ry, Rz.
pub fn dualsense_raw(sticks: [u32; 4], triggers: [u32; 2], hat: u32, usages: &[u16]) -> RawState {
    let byte = |v: u32| normalize(i64::from(v as u8), 0, 255);
    let mut raw = RawState {
        buttons: 0,
        axes: vec![
            byte(sticks[0]),
            byte(sticks[1]),
            byte(sticks[2]),
            byte(triggers[0]),
            byte(triggers[1]),
            byte(sticks[3]),
        ],
        hats: vec![hat_bits(hat)],
    };
    for &usage in usages {
        if (1..=64).contains(&usage) {
            raw.press((usage - 1) as u8);
        }
    }
    raw
}

/// A DualShock 4 input report: `0x01` (USB, or Bluetooth before the pad is
/// written to) or `0x11` (Bluetooth). Both carry sticks, hat and face
/// buttons, shoulders and system buttons, PS and touchpad click, then L2 and
/// R2, at 1 and 3. Buttons come out in the order of the pad's HID usages
/// (square, cross, circle, triangle, L1, R1, L2, R2, share, options, L3, R3,
/// PS, touchpad), like the DualSense.
pub fn ds4_input(report: &[u8]) -> Option<RawState> {
    let base = match report.first()? {
        0x01 => 1,
        0x11 => 3,
        _ => return None,
    };
    let b = report.get(base..base + 9)?;
    let byte = |v: u8| normalize(i64::from(v), 0, 255);
    Some(RawState {
        buttons: u64::from(b[4] >> 4) | u64::from(b[5]) << 4 | u64::from(b[6] & 0x03) << 12,
        axes: vec![
            byte(b[0]),
            byte(b[1]),
            byte(b[2]),
            byte(b[7]),
            byte(b[8]),
            byte(b[3]),
        ],
        hats: vec![hat_bits(u32::from(b[4] & 0x0f))],
    })
}

/// A DualShock 3 input report `0x01`. Buttons are the bits of bytes 2-4 in
/// order (select, L3, R3, start, up, right, down, left, L2, R2, L1, R1,
/// triangle, circle, cross, square, PS); axes are LX, LY, RX, RY, then the
/// L2 and R2 pressures.
pub fn ds3_input(report: &[u8]) -> Option<RawState> {
    if report.first() != Some(&0x01) || report.len() < 20 {
        return None;
    }
    let byte = |i: usize| normalize(i64::from(report[i]), 0, 255);
    Some(RawState {
        buttons: u64::from(report[2]) | u64::from(report[3]) << 8 | u64::from(report[4] & 1) << 16,
        axes: vec![byte(6), byte(7), byte(8), byte(9), byte(18), byte(19)],
        hats: Vec::new(),
    })
}

/// Generic desktop axis usages in DirectInput order; a mapping's `aN` is the
/// `N`th of these the device declares.
pub const DIRECTINPUT_AXES: [u16; 9] = [0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38];

/// The hat switch usage.
pub const HAT_SWITCH: u16 = 0x39;

/// One declared input value: usage and logical range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueCap {
    pub usage: u16,
    pub min: i64,
    pub max: i64,
}

/// What a generic HID pad declares, in the order a mapping line counts it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HidLayout {
    /// Present axes in [`DIRECTINPUT_AXES`] order (each usage once).
    pub axes: Vec<ValueCap>,
    pub hat: Option<ValueCap>,
}

impl HidLayout {
    /// From the device's declared input values (generic desktop page).
    pub fn new(caps: &[ValueCap]) -> HidLayout {
        let axes = DIRECTINPUT_AXES
            .iter()
            .filter_map(|&usage| caps.iter().find(|c| c.usage == usage).copied())
            .collect();
        let hat = caps.iter().find(|c| c.usage == HAT_SWITCH).copied();
        HidLayout { axes, hat }
    }

    /// The raw state for one report: `value` reads a declared usage (`None`
    /// when this report does not carry it), `buttons` are the held button
    /// usages (`None` when this report carries no buttons).
    ///
    /// INVARIANT (#284): a report that carries none of the pad's declared
    /// inputs is `None`, never a reading. A device sends other reports too (a
    /// Switch pad answers every subcommand, such as the player-LED write
    /// `dualsense_output` sends, with a `0x21` reply; vendor and battery
    /// reports), and reading one as "every value absent" would release every
    /// button and centre the sticks until the next input report.
    pub fn raw(
        &self,
        value: impl Fn(u16) -> Option<i64>,
        buttons: Option<&[u16]>,
    ) -> Option<RawState> {
        let axes: Vec<Option<f32>> = self
            .axes
            .iter()
            .map(|c| value(c.usage).map(|v| normalize(v, c.min, c.max)))
            .collect();
        let hat = self.hat.map(|c| (c, value(c.usage)));
        let carried = buttons.is_some()
            || axes.iter().any(Option::is_some)
            || hat.is_some_and(|(_, v)| v.is_some());
        if !carried {
            return None;
        }
        let mut raw = RawState {
            buttons: 0,
            axes: axes.into_iter().map(|v| v.unwrap_or(0.0)).collect(),
            hats: hat
                .map(|(c, v)| {
                    let direction = v.and_then(|v| u32::try_from(v - c.min).ok()).unwrap_or(8);
                    vec![hat_bits(direction)]
                })
                .unwrap_or_default(),
        };
        for &usage in buttons.unwrap_or_default() {
            if (1..=64).contains(&usage) {
                raw.press((usage - 1) as u8);
            }
        }
        Some(raw)
    }
}

/// DualShock 4 output lengths.
pub const DS4_USB_LEN: usize = 32;
pub const DS4_BLUETOOTH_LEN: usize = 78;

/// The block both DualShock 4 output reports share: valid flags (motors,
/// lightbar, blink; blink 0/0 is a steady light), right (high-frequency)
/// motor, left (low-frequency) motor, lightbar color, blink times.
fn ds4_common(c: &mut [u8], state: OutputState, mode: LightbarMode) {
    c[0] = 0x07;
    c[3] = state.high_motor;
    c[4] = state.low_motor;
    c[5..8].copy_from_slice(&mode.resolve(state.lightbar));
    c[8] = 0;
    c[9] = 0;
}

/// A DualShock 4 USB output report (`0x05`, 32 bytes).
pub fn ds4_usb_report(state: OutputState, mode: LightbarMode) -> [u8; DS4_USB_LEN] {
    let mut r = [0u8; DS4_USB_LEN];
    r[0] = 0x05;
    ds4_common(&mut r[1..], state, mode);
    r
}

/// A DualShock 4 Bluetooth output report (`0x11`, 78 bytes): HID + CRC flag
/// and a 4 ms report interval, then the shared block at 3, then CRC-32 over
/// `0xA2` and bytes 0..74 (the same trailer as the DualSense).
pub fn ds4_bluetooth_report(state: OutputState, mode: LightbarMode) -> [u8; DS4_BLUETOOTH_LEN] {
    let mut r = [0u8; DS4_BLUETOOTH_LEN];
    r[0] = 0x11;
    r[1] = 0xc4;
    ds4_common(&mut r[3..], state, mode);
    let crc = output_crc(&r[..74]);
    r[74..].copy_from_slice(&crc.to_le_bytes());
    r
}

/// A DualShock 3 output report (`0x01`, 36 bytes): rumble (the right motor
/// is on or off, the left has a force), the LED bitmap (player `n` lights
/// LED `n`, bit `n`), and the four LEDs' steady timing.
pub fn ds3_report(state: OutputState) -> [u8; 36] {
    const LED: [u8; 5] = [0xff, 0x27, 0x10, 0x00, 0x32];
    let mut r = [0u8; 36];
    r[0] = 0x01;
    r[2] = 0xff; // right motor duration
    r[3] = u8::from(state.high_motor > 0);
    r[4] = 0xff; // left motor duration
    r[5] = state.low_motor;
    r[10] = match state.player {
        1..=4 => 1 << state.player,
        _ => 0,
    };
    for led in 0..4 {
        r[11 + led * 5..16 + led * 5].copy_from_slice(&LED);
    }
    r
}

/// The rumble bytes a Switch pad takes as "no change" (both sides).
pub const SWITCH_NEUTRAL_RUMBLE: [u8; 8] = [0x00, 0x01, 0x40, 0x40, 0x00, 0x01, 0x40, 0x40];

/// A Switch pad's player lights: output report `0x01` with the packet
/// counter (low four bits), neutral rumble and subcommand `0x30`, whose
/// argument's low nibble lights LEDs (player `n`: LED `n`; 0 all off).
pub fn switch_leds_report(counter: u8, player: u8) -> [u8; 12] {
    let mut r = [0u8; 12];
    r[0] = 0x01;
    r[1] = counter & 0x0f;
    r[2..10].copy_from_slice(&SWITCH_NEUTRAL_RUMBLE);
    r[10] = 0x30;
    r[11] = match player {
        1..=4 => 1 << (player - 1),
        _ => 0,
    };
    r
}

#[cfg(test)]
mod tests {
    use boxon_core::controller::family::built_in;
    use boxon_core::controller::sdl::{Bus, Guid, Ids};
    use boxon_core::controller::{Axis, Control, LogicalPad};

    use super::*;

    fn mapped(product: u16, raw: &RawState) -> LogicalPad {
        let guid = Guid::from_ids(Ids {
            bus: Bus::Usb,
            vendor: 0x054c,
            product,
            version: 0,
        });
        built_in().lookup(guid).unwrap().apply(raw)
    }

    const CENTER: [u32; 4] = [128, 128, 128, 128];
    const RELEASED: u32 = 8;

    fn ds(usages: &[u16], hat: u32) -> LogicalPad {
        mapped(0x0ce6, &dualsense_raw(CENTER, [0, 0], hat, usages))
    }

    /// The `#222` DualSense layout, now through its mapping line.
    #[test]
    fn dualsense_cross_circle_square_and_triangle_map() {
        assert!(ds(&[2], RELEASED).is_pressed(Control::A));
        assert!(ds(&[3], RELEASED).is_pressed(Control::B));
        assert!(ds(&[1], RELEASED).is_pressed(Control::X));
        assert!(ds(&[4], RELEASED).is_pressed(Control::Y));
        let all = ds(&[5, 6, 9, 10, 11, 12, 13, 14], RELEASED);
        for c in [
            Control::LeftShoulder,
            Control::RightShoulder,
            Control::Back,
            Control::Start,
            Control::LeftStick,
            Control::RightStick,
            Control::Guide,
            Control::Touchpad,
        ] {
            assert!(all.is_pressed(c), "{c:?}");
        }
    }

    #[test]
    fn dualsense_hat_runs_clockwise_from_up() {
        let dirs = [
            vec![Control::DpUp],
            vec![Control::DpUp, Control::DpRight],
            vec![Control::DpRight],
            vec![Control::DpDown, Control::DpRight],
            vec![Control::DpDown],
            vec![Control::DpDown, Control::DpLeft],
            vec![Control::DpLeft],
            vec![Control::DpUp, Control::DpLeft],
        ];
        for (hat, want) in dirs.iter().enumerate() {
            let pad = ds(&[], hat as u32);
            let mut expect = LogicalPad::default();
            for &c in want {
                expect.press(c);
            }
            assert_eq!(pad.buttons, expect.buttons, "hat {hat}");
        }
        assert_eq!(ds(&[], RELEASED).buttons, 0);
    }

    #[test]
    fn dualsense_sticks_are_centered_signed_and_triggers_run_zero_to_one() {
        let pad = mapped(0x0ce6, &dualsense_raw(CENTER, [0, 0], RELEASED, &[]));
        assert!(pad.axes.iter().all(|v| v.abs() < 0.01), "{:?}", pad.axes);
        let pad = mapped(
            0x0ce6,
            &dualsense_raw([255, 0, 0, 255], [255, 0], RELEASED, &[]),
        );
        assert_eq!((pad.axis(Axis::LeftX), pad.axis(Axis::LeftY)), (1.0, 1.0));
        assert_eq!(
            (pad.axis(Axis::RightX), pad.axis(Axis::RightY)),
            (-1.0, -1.0)
        );
        assert_eq!(
            (pad.axis(Axis::LeftTrigger), pad.axis(Axis::RightTrigger)),
            (1.0, 0.0)
        );
    }

    fn ds4_usb(lx: u8, b4: u8, b5: u8, b6: u8, l2: u8) -> [u8; 64] {
        let mut r = [0u8; 64];
        r[0] = 0x01;
        r[1..10].copy_from_slice(&[lx, 128, 128, 128, b4, b5, b6, l2, 0]);
        r
    }

    #[test]
    fn ds4_usb_and_bluetooth_inputs_read_the_same_block() {
        // Cross + hat right, L1 + options, PS + touchpad, L2 full.
        let usb = ds4_usb(255, 0x20 | 0x02, 0x01 | 0x20, 0x03 | 0x04, 255);
        let raw = ds4_input(&usb).unwrap();
        let mut bt = [0u8; 78];
        bt[0] = 0x11;
        bt[3..12].copy_from_slice(&usb[1..10]);
        assert_eq!(ds4_input(&bt), Some(raw.clone()));
        let pad = mapped(0x05c4, &raw);
        for c in [
            Control::A,
            Control::DpRight,
            Control::LeftShoulder,
            Control::Start,
            Control::Guide,
            Control::Touchpad,
        ] {
            assert!(pad.is_pressed(c), "{c:?}");
        }
        assert_eq!(
            pad.buttons.count_ones(),
            6,
            "the report counter is not a button"
        );
        assert_eq!(
            (pad.axis(Axis::LeftX), pad.axis(Axis::LeftTrigger)),
            (1.0, 1.0)
        );
        // Square, circle, triangle, R1, share, L3, R3 land in usage order.
        let raw = ds4_input(&ds4_usb(
            128,
            0x10 | 0x40 | 0x80 | 0x08,
            0x02 | 0x10 | 0x40 | 0x80,
            0,
            0,
        ))
        .unwrap();
        assert_eq!(raw.buttons, 0b1101_0010_1101);
        assert_eq!(ds4_input(&[0x01, 1, 2]), None);
        assert_eq!(ds4_input(&[0x31; 78]), None);
    }

    #[test]
    fn ds3_input_reads_fixed_offsets() {
        let mut r = [0u8; 49];
        r[0] = 0x01;
        r[2] = 0x01 | 0x20; // select, right
        r[3] = 0x40 | 0x04; // cross, L1
        r[4] = 0x01; // PS
        r[6..10].copy_from_slice(&[0, 255, 128, 128]);
        r[18] = 255; // L2 pressure
        let raw = ds3_input(&r).unwrap();
        assert_eq!(raw.buttons, 1 | 1 << 5 | 1 << 14 | 1 << 10 | 1 << 16);
        let guid = Guid::from_ids(Ids {
            bus: Bus::Usb,
            vendor: 0x054c,
            product: 0x0268,
            version: 0,
        });
        let pad = built_in().lookup(guid).unwrap().apply(&raw);
        for c in [
            Control::Back,
            Control::DpRight,
            Control::A,
            Control::LeftShoulder,
            Control::Guide,
        ] {
            assert!(pad.is_pressed(c), "{c:?}");
        }
        assert_eq!(pad.axis(Axis::LeftX), -1.0);
        assert_eq!(pad.axis(Axis::LeftY), -1.0, "the pad's Y grows downwards");
        assert_eq!(
            (pad.axis(Axis::LeftTrigger), pad.axis(Axis::RightTrigger)),
            (1.0, 0.0)
        );
        assert_eq!(ds3_input(&r[..19]), None);
        assert_eq!(ds3_input(&[0x02; 49]), None);
    }

    #[test]
    fn generic_layout_counts_present_axes_in_directinput_order() {
        // Declared out of order and without Z: X, Y, Rx, Ry become a0-a3.
        let caps = [
            ValueCap {
                usage: 0x34,
                min: 0,
                max: 65535,
            },
            ValueCap {
                usage: 0x31,
                min: 0,
                max: 65535,
            },
            ValueCap {
                usage: 0x30,
                min: -32768,
                max: 32767,
            },
            ValueCap {
                usage: 0x33,
                min: 0,
                max: 65535,
            },
            ValueCap {
                usage: HAT_SWITCH,
                min: 1,
                max: 8,
            },
        ];
        let layout = HidLayout::new(&caps);
        assert_eq!(
            layout.axes.iter().map(|c| c.usage).collect::<Vec<_>>(),
            [0x30, 0x31, 0x33, 0x34]
        );
        let values = |usage: u16| match usage {
            0x30 => Some(32767),
            0x31 => Some(0),
            0x33 => None,
            0x34 => Some(65535),
            HAT_SWITCH => Some(3), // 1-based: right
            _ => None,
        };
        let raw = layout.raw(values, Some(&[1, 14, 0, 99])).unwrap();
        assert_eq!(raw.axes, [1.0, -1.0, 0.0, 1.0]);
        assert_eq!(raw.hats, [hat_bits(2)]);
        assert_eq!(
            raw.buttons,
            1 | 1 << 13,
            "usage 0 is not a button; 99 is past b63"
        );
        // A released hat (outside the range) reads centred.
        assert_eq!(
            layout
                .raw(|u| (u == HAT_SWITCH).then_some(0), Some(&[]))
                .unwrap()
                .hats,
            [0]
        );
        assert_eq!(
            HidLayout::new(&[]).raw(|_| Some(1), Some(&[])),
            Some(RawState::default())
        );
    }

    /// `#284` review: a report that carries none of the pad's declared inputs
    /// (a Switch pad's `0x21` reply to the player-LED subcommand, a vendor
    /// report) is skipped, so a held button stays held and a deflected stick
    /// stays deflected until the next input report.
    #[test]
    fn a_report_without_the_declared_inputs_is_not_a_reading() {
        let layout = HidLayout::new(&[
            ValueCap {
                usage: 0x30,
                min: 0,
                max: 65535,
            },
            ValueCap {
                usage: HAT_SWITCH,
                min: 0,
                max: 7,
            },
        ]);
        // The HID parser finds neither values nor buttons in another report id.
        assert_eq!(layout.raw(|_| None, None), None);
        // Buttons alone, a value alone or the hat alone is a reading.
        assert!(layout.raw(|_| None, Some(&[2])).is_some());
        assert!(layout.raw(|u| (u == 0x30).then_some(0), None).is_some());
        let hat_only = layout
            .raw(|u| (u == HAT_SWITCH).then_some(4), None)
            .unwrap();
        assert_eq!(
            (hat_only.hats, hat_only.axes),
            (vec![hat_bits(4)], vec![0.0])
        );
        // A device with no declared values still reads when its buttons do.
        assert_eq!(HidLayout::new(&[]).raw(|_| None, None), None);
        assert!(HidLayout::new(&[]).raw(|_| None, Some(&[])).is_some());
    }

    const STATE: OutputState = OutputState {
        low_motor: 10,
        high_motor: 20,
        left_trigger_force: 30,
        right_trigger_force: 40,
        lightbar: [1, 2, 3],
        player: 2,
    };

    #[test]
    fn ds4_output_reports_byte_for_byte() {
        let r = ds4_usb_report(STATE, LightbarMode::Dynamic);
        let mut want = [0u8; 32];
        want[..9].copy_from_slice(&[0x05, 0x07, 0, 0, 20, 10, 1, 2, 3]);
        assert_eq!(r, want);
        assert_eq!(ds4_usb_report(STATE, LightbarMode::Off)[6..9], [0, 0, 0]);
        assert_eq!(
            ds4_usb_report(STATE, LightbarMode::Fixed([7, 8, 9]))[6..9],
            [7, 8, 9]
        );

        let r = ds4_bluetooth_report(STATE, LightbarMode::Dynamic);
        assert_eq!(r[..11], [0x11, 0xc4, 0, 0x07, 0, 0, 20, 10, 1, 2, 3]);
        assert!(r[11..74].iter().all(|&b| b == 0));
        // zlib.crc32(b"\xa2" + r[:74])
        assert_eq!(r[74..], 0x3bab_39f3_u32.to_le_bytes());
    }

    #[test]
    fn ds3_output_report_byte_for_byte() {
        let r = ds3_report(STATE);
        let mut want = [0u8; 36];
        want[..11].copy_from_slice(&[0x01, 0, 0xff, 1, 0xff, 10, 0, 0, 0, 0, 0x04]);
        for led in 0..4 {
            want[11 + led * 5..16 + led * 5].copy_from_slice(&[0xff, 0x27, 0x10, 0x00, 0x32]);
        }
        assert_eq!(r, want);
        let quiet = ds3_report(OutputState::default());
        assert_eq!((quiet[3], quiet[5], quiet[10]), (0, 0, 0));
        assert_eq!(ds3_report(OutputState { player: 4, ..STATE })[10], 0x10);
        assert_eq!(ds3_report(OutputState { player: 9, ..STATE })[10], 0);
    }

    #[test]
    fn switch_player_lights_subcommand_byte_for_byte() {
        assert_eq!(
            switch_leds_report(0x13, 1),
            [
                0x01, 0x03, 0x00, 0x01, 0x40, 0x40, 0x00, 0x01, 0x40, 0x40, 0x30, 0x01
            ]
        );
        assert_eq!(switch_leds_report(0, 4)[11], 0x08);
        assert_eq!(switch_leds_report(0, 0)[11], 0x00);
    }
}
