//! Switch Pro Controller over HID: stick factory calibration from SPI flash
//! and full-mode input reports (`#297`).
//!
//! This is the half of the HID reader's Switch support with no Windows
//! calls, so every layout is tested on every host; [`super::hidpad`] sends
//! the requests and feeds the replies back.
//!
//! **Why full mode.** Over Bluetooth a Switch Pro pad starts in simple HID
//! mode (input report `0x3F`, 16-bit sticks centred on `0x8000`), which is
//! what the mapping line reads. Its factory calibration is in the 12-bit
//! units of the full report (`0x30`), and no documented relation ties the
//! two (SDL3 applies factory calibration only to full reports). So once the
//! calibration is read, the reader asks for full reports (subcommand `0x03`,
//! argument `0x30`) and turns each one into the *same* [`RawState`] a simple
//! report gives ([`full_report`]), calibrated, so the mapping line (built-in
//! or the user's) is unchanged. If the pad never answers, it stays in simple
//! mode and reads as before, uncalibrated. The retries ([`Setup`]) are paced
//! by a monotonic clock, not by input (a pad in simple mode reports only
//! changes), and the switch is sent again until a full report arrives
//! (bounded, [`MODE_ATTEMPTS`]); "reading full reports" is claimed then, not
//! when the request is sent. Every request, and the restore, is as long as
//! the pad's own output report ([`padded`]). At the end of the process the
//! reader puts it back in simple mode ([`report_mode_request`] `0x3F`),
//! unless the pad was already sending full reports when it was found
//! ([`FoundMode`]: another driver, such as Linux `hid-nintendo` or Steam,
//! runs it in full mode and would stop reading it in simple mode).
//!
//! Layouts (facts of the device, as documented by the community reverse
//! engineering notes and used by SDL3's HIDAPI driver; no code copied):
//!
//! | what | layout |
//! | --- | --- |
//! | subcommand request | output `0x01`: packet counter (low 4 bits), 8 bytes neutral rumble, subcommand id, arguments |
//! | SPI read `0x10` | arguments: address (u32 LE), length (u8, at most 29) |
//! | reply | input `0x21`: bytes 1-12 the pad's state, 13 ACK (bit 7 set), 14 the subcommand, then for an SPI read the address (15-18), length (19) and data (20..) |
//! | factory sticks | `0x603D`, 18 bytes: left then right, 9 bytes each |
//! | user sticks | `0x8010`, 22 bytes: magic `B2 A1`, left 9 bytes, magic `B2 A1`, right 9 bytes |
//! | 9-byte stick blob | three 12-bit pairs: `x = b[0] \| (b[1] & 0xF) << 8`, `y = b[1] >> 4 \| b[2] << 4`; left: max above centre, centre, min below centre; right: centre, min below, max above |
//! | full report `0x30` | 3-5 buttons (right, shared, left byte), 6-8 left stick, 9-11 right stick (12-bit pairs as above, Y up) |
//!
//! Scaling follows SDL3 (zlib), so the HID path and the `#296` SDL3 path
//! read a stick alike: full deflection at [`REACH`] of the factory range; a
//! centre of `0xFFF` (unset) is 2048 and an unset range is 0.7 of the
//! centre. A user block with its magic wins over the factory block, per
//! stick.
//!
//! INVARIANT (#297): this layer runs only in the HID reader (Wine HID and
//! native Windows). Under the SDL3 backend SDL applies the pad's factory
//! calibration itself and the HID reader does not run
//! (`sdl_pads::readers`), so a stick is never calibrated twice.
//!
//! Joy-Con: in simple mode the stick is an 8-way hat, so there is nothing
//! to calibrate; reading Joy-Con in full mode is not implemented here
//! (`Family::support`, `Feature::FactoryCalibration`).
//!
//! Threading: values only.

use std::time::Duration;

use boxon_core::controller::calibrate::AxisCal;
use boxon_core::controller::sdl::RawState;

use super::hid_reports::SWITCH_NEUTRAL_RUMBLE;

/// Output report: rumble and a subcommand.
pub const SUBCOMMAND_REPORT: u8 = 0x01;
/// Input report: a subcommand's reply.
pub const REPLY_REPORT: u8 = 0x21;
/// Input report: full mode (buttons, 12-bit sticks).
pub const FULL_REPORT: u8 = 0x30;
/// Input report: simple HID mode.
pub const SIMPLE_REPORT: u8 = 0x3F;

const SPI_READ: u8 = 0x10;
const SET_REPORT_MODE: u8 = 0x03;

/// One SPI flash read: address and length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpiRange {
    pub address: u32,
    pub len: u8,
}

/// Factory stick calibration, both sticks.
pub const FACTORY_STICKS: SpiRange = SpiRange {
    address: 0x603D,
    len: 18,
};

/// User stick calibration, both sticks with their magic.
pub const USER_STICKS: SpiRange = SpiRange {
    address: 0x8010,
    len: 22,
};

/// A user calibration block is present when its stick's bytes follow this.
pub const USER_MAGIC: [u8; 2] = [0xB2, 0xA1];

/// The share of the factory range that reads as full deflection (SDL3's).
pub const REACH: f32 = 0.7;

/// A subcommand request: report `0x01`, the packet counter, neutral rumble,
/// the subcommand and its arguments.
pub fn subcommand(counter: u8, id: u8, args: &[u8]) -> Vec<u8> {
    let mut r = vec![SUBCOMMAND_REPORT, counter & 0x0f];
    r.extend_from_slice(&SWITCH_NEUTRAL_RUMBLE);
    r.push(id);
    r.extend_from_slice(args);
    r
}

/// Subcommand `0x10`: read `range` of SPI flash.
pub fn spi_read_request(counter: u8, range: SpiRange) -> Vec<u8> {
    let mut args = range.address.to_le_bytes().to_vec();
    args.push(range.len);
    subcommand(counter, SPI_READ, &args)
}

/// Subcommand `0x03`: input report mode ([`FULL_REPORT`] or
/// [`SIMPLE_REPORT`]).
pub fn report_mode_request(counter: u8, mode: u8) -> Vec<u8> {
    subcommand(counter, SET_REPORT_MODE, &[mode])
}

/// An SPI read's reply: the address and the bytes read; `None` for any other
/// report or a refused read.
pub fn spi_reply(report: &[u8]) -> Option<(u32, &[u8])> {
    if report.first() != Some(&REPLY_REPORT)
        || report.get(13)? & 0x80 == 0
        || *report.get(14)? != SPI_READ
    {
        return None;
    }
    let address = u32::from_le_bytes(report.get(15..19)?.try_into().ok()?);
    let len = usize::from(*report.get(19)?);
    Some((address, report.get(20..20 + len)?))
}

/// One stick's calibration in 12-bit counts, ready for [`AxisCal::apply`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StickCal {
    pub x: AxisCal,
    pub y: AxisCal,
}

/// The six 12-bit values of a 9-byte stick blob, in blob order.
fn unpack(b: &[u8; 9]) -> [u16; 6] {
    let pair = |i: usize| {
        let (b0, b1, b2) = (u16::from(b[i]), u16::from(b[i + 1]), u16::from(b[i + 2]));
        [b0 | (b1 & 0x0f) << 8, b1 >> 4 | b2 << 4]
    };
    let [a, b, c] = [pair(0), pair(3), pair(6)];
    [a[0], a[1], b[0], b[1], c[0], c[1]]
}

/// One axis from its centre and the ranges below and above it, with
/// SDL3's handling of unset (`0xFFF`) values and [`REACH`].
fn axis(center: u16, below: u16, above: u16) -> AxisCal {
    let center = if center == 0xfff { 2048 } else { center };
    let range = |r: u16| {
        let r = if r == 0xfff || r == 0 {
            (f32::from(center) * 0.7).trunc()
        } else {
            f32::from(r)
        };
        r * REACH
    };
    let c = f32::from(center);
    AxisCal {
        center: c,
        min: c - range(below),
        max: c + range(above),
    }
}

/// A 9-byte stick blob, laid out as the left or the right stick's.
pub fn parse_stick(blob: &[u8; 9], left: bool) -> StickCal {
    let v = unpack(blob);
    let (center, below, above) = if left {
        ([v[2], v[3]], [v[4], v[5]], [v[0], v[1]])
    } else {
        ([v[0], v[1]], [v[2], v[3]], [v[4], v[5]])
    };
    StickCal {
        x: axis(center[0], below[0], above[0]),
        y: axis(center[1], below[1], above[1]),
    }
}

/// Both sticks' calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwitchCal {
    pub left: StickCal,
    pub right: StickCal,
}

impl SwitchCal {
    /// From the user block (22 bytes, if read) and the factory block (18
    /// bytes, if read): per stick, the user's when its magic is there, else
    /// the factory's, else the unset values.
    pub fn from_spi(user: Option<&[u8]>, factory: Option<&[u8]>) -> SwitchCal {
        let unset = [0xff; 9];
        let blob = |data: Option<&[u8]>, at: usize| -> Option<[u8; 9]> {
            data?.get(at..at + 9)?.try_into().ok()
        };
        let user_blob = |magic_at: usize| {
            let data = user?;
            (data.get(magic_at..magic_at + 2)? == USER_MAGIC)
                .then(|| blob(Some(data), magic_at + 2))
                .flatten()
        };
        let left = user_blob(0).or_else(|| blob(factory, 0)).unwrap_or(unset);
        let right = user_blob(11).or_else(|| blob(factory, 9)).unwrap_or(unset);
        SwitchCal {
            left: parse_stick(&left, true),
            right: parse_stick(&right, false),
        }
    }
}

/// The two 12-bit values packed in 3 bytes (X, then Y).
fn stick_counts(b: &[u8]) -> (f32, f32) {
    let (b0, b1, b2) = (u16::from(b[0]), u16::from(b[1]), u16::from(b[2]));
    (
        f32::from(b0 | (b1 & 0x0f) << 8),
        f32::from(b1 >> 4 | b2 << 4),
    )
}

/// A full report (`0x30`) as the [`RawState`] a simple-mode report gives:
/// buttons `b0`-`b13` (B, A, Y, X, L, R, ZL, ZR, minus, plus, L-stick,
/// R-stick, home, capture), axes `a0`-`a3` (left X, Y, right X, Y; Y down
/// as SDL and the mapping line count it), hat 0; sticks calibrated by `cal`.
pub fn full_report(report: &[u8], cal: &SwitchCal) -> Option<RawState> {
    if report.first() != Some(&FULL_REPORT) || report.len() < 12 {
        return None;
    }
    let (right, shared, left) = (report[3], report[4], report[5]);
    let bits: [(u8, u8); 14] = [
        (right, 0x04),  // B
        (right, 0x08),  // A
        (right, 0x01),  // Y
        (right, 0x02),  // X
        (left, 0x40),   // L
        (right, 0x40),  // R
        (left, 0x80),   // ZL
        (right, 0x80),  // ZR
        (shared, 0x01), // minus
        (shared, 0x02), // plus
        (shared, 0x08), // left stick
        (shared, 0x04), // right stick
        (shared, 0x10), // home
        (shared, 0x20), // capture
    ];
    let mut buttons = 0u64;
    for (i, (byte, mask)) in bits.into_iter().enumerate() {
        if byte & mask != 0 {
            buttons |= 1 << i;
        }
    }
    let mut hat = 0u8;
    for (mask, bit) in [(0x02, 1), (0x04, 2), (0x01, 4), (0x08, 8)] {
        if left & mask != 0 {
            hat |= bit; // up, right, down, left
        }
    }
    let (lx, ly) = stick_counts(&report[6..9]);
    let (rx, ry) = stick_counts(&report[9..12]);
    Some(RawState {
        buttons,
        axes: vec![
            cal.left.x.apply(lx),
            -cal.left.y.apply(ly),
            cal.right.x.apply(rx),
            -cal.right.y.apply(ry),
        ],
        hats: vec![hat],
    })
}

/// The input report mode a pad was found in: the first full or simple
/// report seen before the reader asks for full reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FoundMode(Option<u8>);

impl FoundMode {
    /// Notes `report`'s mode if it is the first full or simple report seen
    /// (a `0x21` subcommand reply says nothing about the mode).
    pub fn on_report(&mut self, report: &[u8]) {
        if self.0.is_none()
            && let Some(&id @ (FULL_REPORT | SIMPLE_REPORT)) = report.first()
        {
            self.0 = Some(id);
        }
    }

    /// The mode to put the pad back in at the end of the process: simple
    /// mode (a Bluetooth pad's own), or `None` when it was found sending
    /// full reports and is left as it was.
    ///
    /// INVARIANT (#297): a pad found in full mode (another driver, such as
    /// Linux `hid-nintendo` under Wine's hidraw or Steam, put it there) is
    /// never switched to simple mode at exit; that driver would stop
    /// reading it until it reconnects.
    pub fn restore(&self) -> Option<u8> {
        (self.0 != Some(FULL_REPORT)).then_some(SIMPLE_REPORT)
    }
}

/// Reading the calibration: which blocks have arrived.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CalRead {
    pub user: Option<Vec<u8>>,
    pub factory: Option<Vec<u8>>,
}

impl CalRead {
    /// Takes an SPI reply for one of the two blocks; `true` if it was one.
    pub fn on_report(&mut self, report: &[u8]) -> bool {
        let Some((address, data)) = spi_reply(report) else {
            return false;
        };
        for (range, slot) in [
            (USER_STICKS, &mut self.user),
            (FACTORY_STICKS, &mut self.factory),
        ] {
            if address == range.address && data.len() >= usize::from(range.len) {
                *slot = Some(data[..usize::from(range.len)].to_vec());
                return true;
            }
        }
        false
    }

    /// The blocks still to read.
    pub fn missing(&self) -> Vec<SpiRange> {
        [
            (USER_STICKS, self.user.is_none()),
            (FACTORY_STICKS, self.factory.is_none()),
        ]
        .into_iter()
        .filter_map(|(range, missing)| missing.then_some(range))
        .collect()
    }

    /// Both blocks are in.
    pub fn done(&self) -> bool {
        self.user.is_some() && self.factory.is_some()
    }

    /// The calibration from what arrived (`None` before the factory block:
    /// the reader stays in simple mode).
    pub fn cal(&self) -> Option<SwitchCal> {
        let factory = self.factory.as_deref()?;
        Some(SwitchCal::from_spi(self.user.as_deref(), Some(factory)))
    }
}

/// A pad's output report with `report` padded with zeroes to the pad's own
/// output report length `len` (`HidP_GetCaps`' `OutputReportByteLength`:
/// 49 over Bluetooth, usually 64 over USB). A longer request is kept whole.
///
/// INVARIANT (#297): the setup requests and the exit restore
/// ([`restore_simple_mode`]) both pad through this one function, so no
/// write uses a length other than the one the pad declared (a HID write of
/// any other length fails).
pub fn padded(mut report: Vec<u8>, len: usize) -> Vec<u8> {
    report.resize(len.max(report.len()), 0);
    report
}

/// Somewhere output reports go (a pad's write handle; a fake in tests).
pub trait Device {
    /// Writes one whole output report; `false` when the write failed.
    fn write(&mut self, report: &[u8]) -> bool;
}

/// Monotonic time for retry pacing, as the time since some fixed origin
/// (`Instant`-based on a pad, a settable fake in tests).
pub trait Clock {
    fn now(&self) -> Duration;
}

/// Puts a pad back in simple HID mode (the end of the process), padding the
/// request to the pad's own output length `len` as the setup does
/// ([`padded`]). Best effort: nothing waits on a reply.
pub fn restore_simple_mode(device: &mut impl Device, len: usize) -> bool {
    device.write(&padded(report_mode_request(0, SIMPLE_REPORT), len))
}

/// How long an SPI read may go unanswered before it is sent again, and how
/// many times it is sent.
pub const SPI_RETRY: Duration = Duration::from_millis(500);
pub const SPI_ATTEMPTS: u32 = 3;
/// How long the switch to full reports may go without a full report before
/// it is sent again, and how many times it is sent.
pub const MODE_RETRY: Duration = Duration::from_millis(500);
pub const MODE_ATTEMPTS: u32 = 5;

/// What the setup did that the reader logs or records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// The calibration block is in and the first switch to full reports is
    /// sent. The pad may now be in full mode, so `restore` says whether it
    /// goes back to simple mode at exit ([`FoundMode::restore`]).
    SwitchSent { user_block: bool, restore: bool },
    /// The first full report arrived: the pad is calibrated and read in
    /// full mode from here on.
    FullReports,
    /// The pad never answered the calibration read (simple mode,
    /// uncalibrated).
    CalibrationUnanswered,
    /// The pad answered the calibration read but sent no full report after
    /// every switch request (simple mode, uncalibrated).
    FullReportsUnanswered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// SPI reads in flight.
    Reading,
    /// Switch requests in flight, no full report seen yet.
    Switching,
    /// A full report has arrived.
    Full,
    /// Out of tries; the pad stays in simple mode.
    GaveUp,
}

/// Reading a Switch Pro's stick calibration and switching it to full
/// reports (`#297`): SPI reads at connect (sent again while unanswered),
/// then the switch request, sent again until a full report (`0x30`) arrives,
/// each retry paced by the clock, not by input (a Switch Pro in simple mode
/// sends reports only when something changes, so a quiet pad would
/// otherwise stall its own setup). Until a full report, and for good if the
/// pad never answers, it reads in simple mode as before, uncalibrated.
///
/// Threading: values only. The caller calls [`Setup::tick`] on a timer and
/// [`Setup::on_report`] for each input report, serialised (one lock).
pub struct Setup<D, C> {
    device: D,
    clock: C,
    len: usize,
    counter: u8,
    read: CalRead,
    found: FoundMode,
    phase: Phase,
    attempts: u32,
    sent: Option<Duration>,
    cal: Option<SwitchCal>,
    switch_attempts: u32,
    switch_sent: Duration,
}

impl<D: Device, C: Clock> Setup<D, C> {
    /// A setup for a pad whose output reports are `len` bytes; the first SPI
    /// reads are sent now. Events are appended to `events`.
    pub fn start(device: D, clock: C, len: usize, events: &mut Vec<Event>) -> Self {
        let mut setup = Setup {
            device,
            clock,
            len,
            counter: 0,
            read: CalRead::default(),
            found: FoundMode::default(),
            phase: Phase::Reading,
            attempts: 0,
            sent: None,
            cal: None,
            switch_attempts: 0,
            switch_sent: Duration::ZERO,
        };
        setup.tick(events);
        setup
    }

    fn send(&mut self, mut report: Vec<u8>) {
        self.counter = self.counter.wrapping_add(1);
        report[1] = self.counter & 0x0f;
        self.device.write(&padded(report, self.len));
    }

    fn send_switch(&mut self, now: Duration, events: &mut Vec<Event>) {
        if self.switch_attempts == 0 {
            events.push(Event::SwitchSent {
                user_block: self.read.user.is_some(),
                restore: self.found.restore().is_some(),
            });
        }
        self.send(report_mode_request(0, FULL_REPORT));
        self.switch_attempts += 1;
        self.switch_sent = now;
    }

    /// Sends what is due: unanswered reads, or the switch to full reports.
    /// Call it on a timer; it does nothing before a retry is due.
    pub fn tick(&mut self, events: &mut Vec<Event>) {
        let now = self.clock.now();
        match self.phase {
            Phase::Reading => {
                let due = self.sent.is_none_or(|t| now.saturating_sub(t) >= SPI_RETRY);
                let out_of_tries = self.attempts >= SPI_ATTEMPTS;
                if self.read.done() || (self.read.factory.is_some() && out_of_tries && due) {
                    self.cal = self.read.cal();
                    self.phase = Phase::Switching;
                    self.send_switch(now, events);
                } else if due && !out_of_tries {
                    for range in self.read.missing() {
                        self.send(spi_read_request(0, range));
                    }
                    self.attempts += 1;
                    self.sent = Some(now);
                } else if due && self.read.factory.is_none() {
                    self.phase = Phase::GaveUp;
                    events.push(Event::CalibrationUnanswered);
                }
            }
            Phase::Switching if now.saturating_sub(self.switch_sent) >= MODE_RETRY => {
                if self.switch_attempts < MODE_ATTEMPTS {
                    self.send_switch(now, events);
                } else {
                    self.phase = Phase::GaveUp;
                    events.push(Event::FullReportsUnanswered);
                }
            }
            _ => {}
        }
    }

    /// Takes one input report: an SPI reply is kept, a full report becomes
    /// the calibrated raw state (`None` for everything else, which the
    /// simple-mode path reads as before).
    pub fn on_report(&mut self, report: &[u8], events: &mut Vec<Event>) -> Option<RawState> {
        if self.phase == Phase::Reading {
            self.found.on_report(report);
        }
        self.read.on_report(report);
        // INVARIANT (#297): "full reports" is claimed only once one has
        // arrived after the switch request, never on the request alone (a
        // lost request leaves the pad in simple mode); a full report after
        // the give-up still counts (a late reply to a request).
        if report.first() == Some(&FULL_REPORT)
            && self.cal.is_some()
            && matches!(self.phase, Phase::Switching | Phase::GaveUp)
        {
            self.phase = Phase::Full;
            events.push(Event::FullReports);
        }
        self.tick(events);
        full_report(report, self.cal.as_ref()?)
    }

    /// Nothing more to send: full reports are flowing, or it gave up.
    pub fn settled(&self) -> bool {
        matches!(self.phase, Phase::Full | Phase::GaveUp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packs two 12-bit values as the pad does.
    fn pack(x: u16, y: u16) -> [u8; 3] {
        [
            (x & 0xff) as u8,
            ((x >> 8) & 0x0f) as u8 | ((y & 0x0f) << 4) as u8,
            (y >> 4) as u8,
        ]
    }

    fn blob(pairs: [(u16, u16); 3]) -> [u8; 9] {
        let mut b = [0u8; 9];
        for (i, (x, y)) in pairs.into_iter().enumerate() {
            b[i * 3..i * 3 + 3].copy_from_slice(&pack(x, y));
        }
        b
    }

    /// A reply to an SPI read of `range` carrying `data`.
    fn reply(range: SpiRange, data: &[u8]) -> Vec<u8> {
        let mut r = vec![0u8; 49];
        r[0] = REPLY_REPORT;
        r[13] = 0x90;
        r[14] = 0x10;
        r[15..19].copy_from_slice(&range.address.to_le_bytes());
        r[19] = range.len;
        r[20..20 + data.len()].copy_from_slice(data);
        r
    }

    #[test]
    fn requests_byte_for_byte() {
        assert_eq!(
            spi_read_request(0x12, FACTORY_STICKS),
            [
                0x01, 0x02, 0x00, 0x01, 0x40, 0x40, 0x00, 0x01, 0x40, 0x40, 0x10, 0x3d, 0x60, 0x00,
                0x00, 18
            ]
        );
        assert_eq!(
            spi_read_request(0, USER_STICKS)[10..],
            [0x10, 0x10, 0x80, 0x00, 0x00, 22]
        );
        assert_eq!(report_mode_request(3, FULL_REPORT)[10..], [0x03, 0x30]);
        assert_eq!(report_mode_request(3, SIMPLE_REPORT)[1], 3);
    }

    #[test]
    fn blobs_unpack_twelve_bit_pairs_in_each_sticks_order() {
        // Left: max above, centre, min below.
        let left = parse_stick(&blob([(1500, 1400), (2000, 2100), (1300, 1200)]), true);
        assert_eq!(left.x.center, 2000.0);
        assert_eq!(left.y.center, 2100.0);
        assert_eq!(left.x.max, 2000.0 + 1500.0 * REACH);
        assert_eq!(left.x.min, 2000.0 - 1300.0 * REACH);
        assert_eq!(left.y.max, 2100.0 + 1400.0 * REACH);
        assert_eq!(left.y.min, 2100.0 - 1200.0 * REACH);
        // Right: centre, min below, max above.
        let right = parse_stick(&blob([(1900, 2050), (1350, 1250), (1450, 1550)]), false);
        assert_eq!((right.x.center, right.y.center), (1900.0, 2050.0));
        assert_eq!(right.x.min, 1900.0 - 1350.0 * REACH);
        assert_eq!(right.y.max, 2050.0 + 1550.0 * REACH);
        // Byte order: a known blob.
        let raw = [0x34, 0xf2, 0x5a, 0, 0, 0, 0, 0, 0];
        assert_eq!(unpack(&raw)[..2], [0x234, 0x5af]);
    }

    #[test]
    fn unset_values_fall_back_as_sdl_does() {
        let s = parse_stick(&[0xff; 9], true);
        let range = (2048.0f32 * 0.7).trunc() * REACH;
        assert_eq!(s.x.center, 2048.0);
        assert_eq!((s.x.min, s.x.max), (2048.0 - range, 2048.0 + range));
        // A zero range would divide by zero: it is unset too.
        let z = parse_stick(&blob([(2000, 2000), (0, 1000), (1000, 0)]), false);
        assert_eq!(z.x.min, 2000.0 - (2000.0f32 * 0.7).trunc() * REACH);
        assert_eq!(z.y.max, 2000.0 - 0.0 + (2000.0f32 * 0.7).trunc() * REACH);
    }

    #[test]
    fn user_blocks_win_per_stick_when_their_magic_is_there() {
        let factory_left = blob([(1500, 1500), (2000, 2000), (1500, 1500)]);
        let factory_right = blob([(2001, 2001), (1500, 1500), (1500, 1500)]);
        let factory: Vec<u8> = factory_left.iter().chain(&factory_right).copied().collect();
        let user_left = blob([(1500, 1500), (1800, 1800), (1500, 1500)]);
        let mut user = vec![0xb2, 0xa1];
        user.extend_from_slice(&user_left);
        user.extend_from_slice(&[0xff, 0xff]); // no right user block
        user.extend_from_slice(&[0xff; 9]);
        let cal = SwitchCal::from_spi(Some(&user), Some(&factory));
        assert_eq!(cal.left.x.center, 1800.0, "the user's left stick");
        assert_eq!(cal.right.x.center, 2001.0, "the factory's right stick");
        let none = SwitchCal::from_spi(None, Some(&factory));
        assert_eq!(none.left.x.center, 2000.0);
        let unread = SwitchCal::from_spi(None, None);
        assert_eq!(unread.left.x.center, 2048.0);
    }

    #[test]
    fn spi_replies_are_matched_to_their_block() {
        let mut read = CalRead::default();
        assert_eq!(read.missing(), [USER_STICKS, FACTORY_STICKS]);
        assert_eq!(read.cal(), None);
        let factory = [0xffu8; 18];
        assert!(read.on_report(&reply(FACTORY_STICKS, &factory)));
        assert!(!read.done());
        assert!(read.cal().is_some(), "factory alone is enough to go on");
        assert_eq!(read.missing(), [USER_STICKS]);
        // A refused read, another subcommand, a short reply, a simple report.
        let mut refused = reply(USER_STICKS, &[0; 22]);
        refused[13] = 0x00;
        assert!(!read.on_report(&refused));
        let mut other = reply(USER_STICKS, &[0; 22]);
        other[14] = 0x30;
        assert!(!read.on_report(&other));
        assert!(!read.on_report(&reply(USER_STICKS, &[0; 22])[..30]));
        assert!(!read.on_report(&[SIMPLE_REPORT; 12]));
        assert!(read.on_report(&reply(USER_STICKS, &[0; 22])));
        assert!(read.done() && read.missing().is_empty());
    }

    /// `#297` review: a pad already sending full reports when found (Linux
    /// `hid-nintendo`, Steam) is left in full mode at exit; one found in
    /// simple mode, or silent, goes back to simple mode.
    #[test]
    fn a_pad_found_in_full_mode_is_not_restored_to_simple_mode() {
        let mut found = FoundMode::default();
        assert_eq!(found.restore(), Some(SIMPLE_REPORT), "nothing seen yet");
        found.on_report(&reply(USER_STICKS, &[0; 22]));
        assert_eq!(found, FoundMode::default(), "a reply says nothing");
        found.on_report(&[FULL_REPORT; 12]);
        assert_eq!(found.restore(), None);
        found.on_report(&[SIMPLE_REPORT; 12]);
        assert_eq!(found.restore(), None, "the first mode seen counts");

        let mut simple = FoundMode::default();
        simple.on_report(&[SIMPLE_REPORT; 12]);
        simple.on_report(&[FULL_REPORT; 12]);
        assert_eq!(simple.restore(), Some(SIMPLE_REPORT));
        let mut empty = FoundMode::default();
        empty.on_report(&[]);
        assert_eq!(empty.restore(), Some(SIMPLE_REPORT));
    }

    /// A fake pad: records every write, and rejects any whose length is not
    /// the pad's own output length (as a HID write of another length fails).
    #[derive(Clone)]
    struct FakePad {
        len: usize,
        writes: std::rc::Rc<std::cell::RefCell<Vec<Vec<u8>>>>,
    }

    impl FakePad {
        fn new(len: usize) -> Self {
            FakePad {
                len,
                writes: Default::default(),
            }
        }

        /// The subcommand ids written so far (`0x10` read, `0x03` mode).
        fn subcommands(&self) -> Vec<(u8, u8)> {
            self.writes
                .borrow()
                .iter()
                .map(|r| (r[10], r[11]))
                .collect()
        }

        fn count(&self, id: u8, arg: u8) -> usize {
            self.subcommands()
                .into_iter()
                .filter(|&(i, a)| i == id && (id != 0x03 || a == arg))
                .count()
        }
    }

    impl Device for FakePad {
        fn write(&mut self, report: &[u8]) -> bool {
            if report.len() != self.len {
                return false;
            }
            self.writes.borrow_mut().push(report.to_vec());
            true
        }
    }

    #[derive(Clone, Default)]
    struct FakeClock(std::rc::Rc<std::cell::Cell<Duration>>);

    impl FakeClock {
        fn advance(&self, ms: u64) {
            self.0.set(self.0.get() + Duration::from_millis(ms));
        }
    }

    impl Clock for FakeClock {
        fn now(&self) -> Duration {
            self.0.get()
        }
    }

    fn setup(len: usize) -> (Setup<FakePad, FakeClock>, FakePad, FakeClock, Vec<Event>) {
        let pad = FakePad::new(len);
        let clock = FakeClock::default();
        let mut events = Vec::new();
        let s = Setup::start(pad.clone(), clock.clone(), len, &mut events);
        (s, pad, clock, events)
    }

    /// `#297` review: the exit write is padded to the pad's own output
    /// length (USB descriptors declare 64, Bluetooth 49), the same as the
    /// setup requests; a fixed 49 would be rejected by a 64-byte pad.
    #[test]
    fn restore_writes_the_pads_own_output_length() {
        for len in [49, 64] {
            let mut pad = FakePad::new(len);
            assert!(restore_simple_mode(&mut pad, len), "len {len}");
            let writes = pad.writes.borrow();
            assert_eq!(writes.len(), 1);
            assert_eq!(writes[0].len(), len);
            assert_eq!(writes[0][10..12], [0x03, SIMPLE_REPORT]);
        }
        // A 64-byte pad rejects the old fixed length.
        let mut usb = FakePad::new(64);
        assert!(!usb.write(&padded(report_mode_request(0, SIMPLE_REPORT), 49)));
        // The setup's requests use the same padding.
        let (_s, pad, _clock, _events) = setup(64);
        assert!(pad.writes.borrow().iter().all(|r| r.len() == 64));
        assert!(!pad.writes.borrow().is_empty(), "the first reads were sent");
        // A request longer than the pad's length is kept whole.
        assert_eq!(padded(vec![1, 2, 3], 2), [1, 2, 3]);
    }

    /// `#297` review: with no input at all, retries and the give-up still
    /// happen, paced by the clock alone.
    #[test]
    fn a_quiet_pad_still_retries_then_gives_up() {
        let (mut s, pad, clock, mut events) = setup(64);
        assert_eq!(pad.count(0x10, 0), 2, "user and factory reads");
        // Nothing is due before the retry interval.
        clock.advance(499);
        s.tick(&mut events);
        assert_eq!(pad.count(0x10, 0), 2);
        for sent in [4, 6] {
            clock.advance(501);
            s.tick(&mut events);
            assert_eq!(pad.count(0x10, 0), sent);
        }
        assert!(!s.settled());
        // Out of tries and no factory block: give up, once.
        clock.advance(500);
        s.tick(&mut events);
        assert!(s.settled());
        assert_eq!(events, [Event::CalibrationUnanswered]);
        clock.advance(5_000);
        s.tick(&mut events);
        assert_eq!(events.len(), 1, "logged once");
        assert_eq!(
            pad.count(0x03, FULL_REPORT),
            0,
            "never asked for full reports"
        );
        assert_eq!(pad.count(0x10, 0), 6);
    }

    /// `#297` review: a lost switch request is sent again until a full
    /// report arrives; "full reports" is claimed only then.
    #[test]
    fn a_lost_mode_switch_is_resent_until_a_full_report_arrives() {
        let (mut s, pad, clock, mut events) = setup(64);
        let factory = reply(FACTORY_STICKS, &[0xff; 18]);
        let user = reply(USER_STICKS, &[0xff; 22]);
        assert_eq!(s.on_report(&factory, &mut events), None);
        assert!(events.is_empty(), "the user block is still missing");
        assert_eq!(s.on_report(&user, &mut events), None);
        assert_eq!(
            events,
            [Event::SwitchSent {
                user_block: true,
                restore: true
            }]
        );
        assert_eq!(pad.count(0x03, FULL_REPORT), 1);
        // The request was lost: only the clock moves, the pad is quiet.
        for sent in [2, 3, 4, 5] {
            clock.advance(500);
            s.tick(&mut events);
            assert_eq!(pad.count(0x03, FULL_REPORT), sent);
        }
        assert_eq!(events.len(), 1, "no 'full reports' claim yet");
        // A simple report is not proof of full mode.
        assert_eq!(s.on_report(&[SIMPLE_REPORT; 12], &mut events), None);
        assert_eq!(events.len(), 1);
        // The next resend is not lost: a full report arrives.
        let raw = s.on_report(&full([0x04, 0, 0], (2048, 2048), (2048, 2048)), &mut events);
        assert_eq!(events.last(), Some(&Event::FullReports));
        assert!(raw.is_some_and(|r| r.buttons == 1), "calibrated state");
        assert!(s.settled());
        let sent = pad.count(0x03, FULL_REPORT);
        clock.advance(5_000);
        s.tick(&mut events);
        assert_eq!(pad.count(0x03, FULL_REPORT), sent, "no more requests");
        s.on_report(&full([0; 3], (2048, 2048), (2048, 2048)), &mut events);
        assert_eq!(
            events.iter().filter(|e| **e == Event::FullReports).count(),
            1,
            "claimed once"
        );
    }

    /// `#297` review: a pad that never sends a full report gets a bounded
    /// number of requests, then stays in simple mode, logged once.
    #[test]
    fn mode_switch_attempts_are_bounded() {
        let (mut s, pad, clock, mut events) = setup(49);
        s.on_report(&reply(FACTORY_STICKS, &[0xff; 18]), &mut events);
        s.on_report(&reply(USER_STICKS, &[0xff; 22]), &mut events);
        for _ in 0..20 {
            clock.advance(500);
            s.tick(&mut events);
        }
        assert_eq!(pad.count(0x03, FULL_REPORT), MODE_ATTEMPTS as usize);
        assert_eq!(
            events
                .iter()
                .filter(|e| **e == Event::FullReportsUnanswered)
                .count(),
            1
        );
        assert!(!events.contains(&Event::FullReports));
        assert!(s.settled());
        // Simple reports keep going to the simple-mode path.
        assert_eq!(s.on_report(&[SIMPLE_REPORT; 12], &mut events), None);
    }

    /// The success path in order, with an unanswered first read: the factory
    /// block alone is enough once the retries run out; a pad found sending
    /// full reports is not restored at exit.
    #[test]
    fn calibration_goes_on_with_the_factory_block_alone_and_keeps_a_full_mode_pad() {
        let (mut s, pad, clock, mut events) = setup(64);
        // The pad is already sending full reports (another driver's work).
        s.on_report(&[FULL_REPORT; 12], &mut events);
        s.on_report(&reply(FACTORY_STICKS, &[0xff; 18]), &mut events);
        assert!(events.is_empty());
        for _ in 0..3 {
            clock.advance(500);
            s.tick(&mut events);
        }
        assert_eq!(
            events,
            [Event::SwitchSent {
                user_block: false,
                restore: false
            }]
        );
        assert_eq!(pad.count(0x03, FULL_REPORT), 1);
    }

    fn full(buttons: [u8; 3], left: (u16, u16), right: (u16, u16)) -> Vec<u8> {
        let mut r = vec![0u8; 49];
        r[0] = FULL_REPORT;
        r[3..6].copy_from_slice(&buttons);
        r[6..9].copy_from_slice(&pack(left.0, left.1));
        r[9..12].copy_from_slice(&pack(right.0, right.1));
        r
    }

    fn cal() -> SwitchCal {
        let left = blob([(1000, 1000), (2000, 2100), (1000, 1000)]);
        let right = blob([(1900, 1900), (1000, 1000), (1000, 1000)]);
        let factory: Vec<u8> = left.iter().chain(&right).copied().collect();
        SwitchCal::from_spi(None, Some(&factory))
    }

    #[test]
    fn full_reports_are_calibrated_and_read_like_simple_ones() {
        let c = cal();
        // At the factory centre the sticks read exactly 0, off-centre as the
        // pad's raw centre is.
        let rest = full_report(&full([0; 3], (2000, 2100), (1900, 1900)), &c).unwrap();
        assert_eq!(rest.axes, [0.0, 0.0, 0.0, 0.0]);
        assert_eq!((rest.buttons, rest.hats.as_slice()), (0, &[0u8][..]));
        // Full deflection at REACH of the factory range; Y up on the pad is
        // negative (down-positive, as the mapping line counts it).
        let reach = (1000.0 * REACH) as u16;
        let pushed = full_report(
            &full([0; 3], (2000 + reach, 2100 + reach), (1900 - reach, 1900)),
            &c,
        )
        .unwrap();
        assert_eq!(pushed.axes, [1.0, -1.0, -1.0, 0.0]);
        let half = full_report(&full([0; 3], (2000 - reach / 2, 2100), (1900, 1900)), &c).unwrap();
        assert!((half.axes[0] + 0.5).abs() < 0.01, "{:?}", half.axes);
        // Buttons in simple-mode order, the d-pad as hat bits.
        let all = full_report(&full([0xff, 0x3f, 0xcf], (2000, 2100), (1900, 1900)), &c).unwrap();
        assert_eq!(all.buttons, (1 << 14) - 1);
        assert_eq!(all.hats, [1 | 2 | 4 | 8]);
        let b = full_report(&full([0x04, 0, 0x02], (2000, 2100), (1900, 1900)), &c).unwrap();
        assert_eq!((b.buttons, b.hats[0]), (1, 1), "B and d-pad up");
        let cap = full_report(
            &full([0, 0x20 | 0x08, 0x40], (2000, 2100), (1900, 1900)),
            &c,
        )
        .unwrap();
        assert_eq!(
            cap.buttons,
            1 << 13 | 1 << 10 | 1 << 4,
            "capture, L-stick, L"
        );
        assert_eq!(full_report(&[SIMPLE_REPORT; 12], &c), None);
        assert_eq!(full_report(&full([0; 3], (0, 0), (0, 0))[..11], &c), None);
    }

    /// Through the built-in mapping line, a full report reads as the same
    /// pad a simple report does.
    #[test]
    fn full_reports_go_through_the_built_in_switch_pro_line() {
        use boxon_core::controller::family::built_in;
        use boxon_core::controller::sdl::{Bus, Guid, Ids};
        use boxon_core::controller::{Axis, Control};
        let guid = Guid::from_ids(Ids {
            bus: Bus::Usb,
            vendor: 0x057e,
            product: 0x2009,
            version: 0,
        });
        let line = built_in().lookup(guid).cloned().unwrap();
        let c = cal();
        let reach = (1000.0 * REACH) as u16;
        // B (bottom) and capture; left stick up.
        let raw = full_report(
            &full([0x04, 0x20, 0], (2000, 2100 + reach), (1900, 1900)),
            &c,
        )
        .unwrap();
        let pad = line.apply(&raw);
        assert!(pad.is_pressed(Control::A) && pad.is_pressed(Control::Misc1));
        assert_eq!(pad.axis(Axis::LeftY), 1.0, "up on the pad is up");
        assert_eq!(pad.axis(Axis::LeftX), 0.0);
    }
}
