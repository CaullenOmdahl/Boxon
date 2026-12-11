//! The console's audio decoder (`xapu.dll`): Opus packets or float PCM in,
//! float PCM out, at 48 kHz.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. We process each command when it is queued, so its result is ready
//! at once; the order of results is the order of commands.
//!
//! The three kinds:
//!
//! * decode: one packet in, its frames out. Pitch fields are ignored, as the
//!   hardware ignores them here.
//! * decode and convert, PCM convert: the audio goes through the stream's
//!   [`convert::Converter`] (pitch and pitch ramp) and comes out in blocks of
//!   the connection's output frame count. A command makes at most one block;
//!   a part block waits for more input or for the flush option, and the rest
//!   of the input waits for the next command (an empty one drains it).
//!
//! Threading: all stream state sits behind one mutex per connection; the
//! title's pointers are only read or written during the enqueue call.
//!
//! The ABI follows the public XAPU reference. It does not say what the result
//! state flags mean, nor what happens when held audio overflows; ours are the
//! plain reading of the flag names and a processing error.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Mutex;

use opus_pure::OpusDecoder;

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
#[cfg(windows)]
use crate::{HleModule, hle_export};
use convert::{Converter, Ramp};
use event::HANDLE;

mod convert;

/// The connection's result event. Off Windows this module is built for its
/// unit tests only, and there is none.
#[cfg(windows)]
mod event {
    use windows_sys::Win32::Foundation::CloseHandle;
    pub(super) use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

    /// A new auto-reset event.
    pub(super) fn create() -> HANDLE {
        // SAFETY: plain auto-reset event, no name.
        unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) }
    }

    pub(super) fn set(event: HANDLE) {
        if !event.is_null() {
            // SAFETY: our event, from `create`.
            unsafe { SetEvent(event) };
        }
    }

    pub(super) fn close(event: HANDLE) {
        if !event.is_null() {
            // SAFETY: our event, from `create`; closed once.
            unsafe { CloseHandle(event) };
        }
    }
}
#[cfg(not(windows))]
mod event {
    #[allow(clippy::upper_case_acronyms)] // The Windows name.
    pub(super) type HANDLE = *mut std::ffi::c_void;

    pub(super) fn create() -> HANDLE {
        std::ptr::null_mut()
    }

    pub(super) fn set(_: HANDLE) {}

    pub(super) fn close(_: HANDLE) {}
}

const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BUFFER_TOO_SMALL: HRESULT = 0x8AC8_1006_u32 as i32;
const PROCESSING_ERROR: HRESULT = 0x8AC8_1007_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds.
const DECODE_OPUS: u32 = 1;
const DECODE_CONVERT_OPUS: u32 = 2;
const CONVERT_PCM: u32 = 3;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command option: signal the connection's event when the result is ready.
const SIGNAL: u32 = 1;
/// Process option: give out a part block rather than wait for more input.
const FLUSH: u32 = 2;
/// Reset option: reset the Opus decoder only, keeping the converter's audio.
const DECODER_ONLY: u32 = 4;
/// Connect options. The reference gives no value for the deinterleaved input
/// bit; 2 is the gap in the sequence.
const DEINTERLEAVED_INPUT: u32 = 2;
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// Result state of a converting stream.
const OUTPUT_READY: u32 = 1;
const NEED_MORE_INPUT: u32 = 2;
const MORE_OUTPUT: u32 = 4;

/// The output block sizes a converting connection may ask for.
const BLOCKS: [u32; 5] = [256, 480, 512, 960, 1024];

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;
/// The most unread input a converting stream holds.
const MAX_UNREAD: usize = 2 * MAX_FRAMES;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    event: HANDLE,
    process: u32,
    /// Output block of a converting connection; 0 when it only decodes.
    block: u32,
    options: u32,
    per_stream: u32,
    state: Mutex<State>,
}

/// An active stream. Decoding has no converter, PCM convert no decoder.
struct Stream {
    decoder: Option<OpusDecoder>,
    converter: Option<Converter>,
}

impl Stream {
    fn new(process: u32, channels: u32, start_pitch: f32) -> Option<Self> {
        if !(1..=2).contains(&channels) {
            return None;
        }
        let channels = channels as usize;
        let decoder = match process {
            CONVERT_PCM => None,
            _ => Some(OpusDecoder::new(48_000, channels).ok()?),
        };
        Some(Self {
            decoder,
            converter: (process != DECODE_OPUS).then(|| Converter::new(channels, start_pitch)),
        })
    }
}

struct State {
    streams: Vec<Option<Stream>>,
    /// Results not yet dequeued, per stream.
    queued: Vec<u32>,
    pcm_scratch: Vec<f32>,
    results: VecDeque<ApuResult>,
    commands: u32,
    dequeued: u32,
}

fn lock(c: &Connection) -> std::sync::MutexGuard<'_, State> {
    c.state.lock().unwrap_or_else(|e| e.into_inner())
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    let block_fits = match input.process {
        DECODE_OPUS => input.frames_per_output == 0,
        DECODE_CONVERT_OPUS | CONVERT_PCM => BLOCKS.contains(&input.frames_per_output),
        _ => false,
    };
    if !block_fits {
        tracing::warn!(
            process = input.process,
            frames_per_output = input.frames_per_output,
            "audio decoder: invalid processing kind or output block"
        );
        return E_INVALIDARG;
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        event::create()
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        process = input.process,
        frames_per_output = input.frames_per_output,
        "audio decoder connected"
    );
    let connection = Box::new(Connection {
        memory,
        layout,
        event,
        process: input.process,
        block: input.frames_per_output,
        options: input.options,
        per_stream: input.commands_per_stream,
        state: Mutex::new(State {
            streams: (0..streams).map(|_| None).collect(),
            queued: vec![0; streams],
            pcm_scratch: Vec::new(),
            results: VecDeque::new(),
            commands: 0,
            dequeued: 0,
        }),
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let connection = unsafe { Box::from_raw(handle) };
    event::close(connection.event);
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let mut state = lock(connection);
    let stream = id.stream as usize;
    if stream >= state.streams.len() {
        return INVALID_STREAM;
    }
    if state.queued[stream] >= connection.per_stream {
        return QUEUE_FULL;
    }
    let mut result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    let State {
        streams,
        queued,
        pcm_scratch,
        results,
        commands,
        ..
    } = &mut *state;
    let slot = &mut streams[stream];
    match id.kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let activate = unsafe { command.cast::<Activate>().read_unaligned() };
            let (channels, start_pitch) = (activate.channels, activate.start_pitch);
            tracing::debug!(stream, channels, start_pitch, "audio stream activated");
            result.error = if slot.is_some() {
                ALREADY_ACTIVE
            } else {
                *slot = Stream::new(connection.process, channels, start_pitch);
                if slot.is_some() { S_OK } else { E_INVALIDARG }
            };
        }
        DEACTIVATE => *slot = None,
        RESET => {
            if let Some(s) = slot {
                let keep_audio =
                    connection.process == DECODE_CONVERT_OPUS && id.options & DECODER_ONLY != 0;
                if let Some(d) = &mut s.decoder {
                    let _ = d.reset_state();
                }
                if let Some(c) = &mut s.converter
                    && !keep_audio
                {
                    c.reset();
                }
            }
        }
        NOTIFY => {}
        PROCESS => {
            // SAFETY: a process command is this struct.
            let command = unsafe { command.cast::<Process>().read_unaligned() };
            match slot {
                Some(s) => process(s, connection, &command, pcm_scratch, &mut result),
                None => result.error = INVALID_STREAM,
            }
        }
        _ => return INVALID_COMMAND,
    }
    if let Some(c) = slot.as_ref().and_then(|s| s.converter.as_ref()) {
        result.pitch = c.pitch();
    }
    queued[stream] += 1;
    *commands = commands.wrapping_add(1);
    results.push_back(result);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(*commands) };
    }
    drop(state);
    if id.options & SIGNAL != 0 {
        event::set(connection.event);
    }
    S_OK
}

/// Runs one process command on an active stream and fills in its result.
fn process(
    stream: &mut Stream,
    connection: &Connection,
    command: &Process,
    pcm_scratch: &mut Vec<f32>,
    result: &mut ApuResult,
) {
    result.input = command.input;
    result.input_length = command.input_length;
    result.output = command.output;
    if command.output.is_null() || (command.input_length != 0 && command.input.is_null()) {
        result.error = E_INVALIDARG;
        return;
    }
    let outcome = match (&mut stream.converter, &mut stream.decoder) {
        // INVARIANT (#221): plain decoding never reads `pitch_ramp` or
        // `target_pitch` and never resamples; the hardware ignores them.
        (None, Some(decoder)) => {
            decode_only(decoder, connection.options, command, pcm_scratch, result)
        }
        (Some(converter), decoder) => convert_command(
            decoder.as_mut(),
            converter,
            connection,
            command,
            pcm_scratch,
            result,
        ),
        (None, None) => Err(PROCESSING_ERROR),
    };
    if let Err(error) = outcome {
        result.error = error;
    }
}

/// Decodes the command's packet into `scratch` and returns the frames from
/// `first_frame` on, at most `frame_count` of them. Empty input gives none.
///
/// The caller has checked that a non-empty input is not null.
fn decode<'a>(
    decoder: &mut OpusDecoder,
    command: &Process,
    scratch: &'a mut Vec<f32>,
) -> Result<&'a [f32], HRESULT> {
    let (input, input_length) = (command.input, command.input_length as usize);
    if input_length == 0 {
        return Ok(&[]);
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length) };
    let channels = decoder.channels();
    let needed = MAX_FRAMES * channels;
    if scratch.len() < needed {
        scratch.resize(needed, 0.0);
    }
    let pcm = &mut scratch[..needed];
    let decoded = decoder
        .decode(packet, MAX_FRAMES, pcm)
        .map_err(|_| BAD_PACKET)?;
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first).min(command.frame_count as usize);
    Ok(&pcm[first * channels..(first + frames) * channels])
}

/// Writes interleaved frames to the title's buffer, either as they are or as
/// two planes with the second one `plane` samples in.
///
/// # Safety
///
/// `output` must be writable for `interleaved.len()` floats, or for
/// `plane + interleaved.len() / 2` of them when planar.
unsafe fn write_output(output: *mut u8, interleaved: &[f32], plane: Option<usize>) {
    let output = output.cast::<f32>();
    match plane {
        Some(plane) => {
            for (i, frame) in interleaved.as_chunks::<2>().0.iter().enumerate() {
                // SAFETY: inside the range the caller vouches for.
                unsafe {
                    output.add(i).write(frame[0]);
                    output.add(plane + i).write(frame[1]);
                }
            }
        }
        // SAFETY: as above; our samples do not overlap the title's buffer.
        None => unsafe {
            std::ptr::copy_nonoverlapping(interleaved.as_ptr(), output, interleaved.len());
        },
    }
}

/// One packet in, its frames out, cut to what the output holds.
fn decode_only(
    decoder: &mut OpusDecoder,
    options: u32,
    command: &Process,
    pcm_scratch: &mut Vec<f32>,
    result: &mut ApuResult,
) -> Result<(), HRESULT> {
    let channels = decoder.channels();
    let output_length = command.output_length as usize;
    let pcm = decode(decoder, command, pcm_scratch)?;
    let frames = (pcm.len() / channels).min(output_length / (4 * channels));
    // The planes of a decode-only result sit back to back.
    let plane = (options & DEINTERLEAVED_OUTPUT != 0 && channels == 2).then_some(frames);
    // SAFETY: `frames` fit the title's `output_length` bytes either way.
    unsafe { write_output(command.output, &pcm[..frames * channels], plane) };
    result.frames = frames as u32;
    result.output_length = (frames * channels * 4) as u32;
    Ok(())
}

/// The title's float PCM for a PCM convert command, interleaved in `scratch`.
///
/// The caller has checked that a non-empty input is not null.
fn title_pcm<'a>(
    channels: usize,
    planar: bool,
    command: &Process,
    scratch: &'a mut Vec<f32>,
) -> Result<&'a [f32], HRESULT> {
    let input_length = command.input_length as usize;
    if input_length == 0 {
        return Ok(&[]);
    }
    let frames = command.frame_count as usize;
    if frames > MAX_FRAMES || input_length != frames * channels * 4 {
        return Err(E_INVALIDARG);
    }
    let input = command.input.cast::<f32>();
    scratch.clear();
    scratch.extend((0..frames * channels).map(|i| {
        let at = if planar && channels == 2 {
            i % 2 * frames + i / 2
        } else {
            i
        };
        // SAFETY: `at` is under the `frames * channels` samples the title's
        // `input_length` bytes hold.
        unsafe { input.add(at).read_unaligned() }
    }));
    Ok(scratch)
}

/// Feeds the command's audio to the converter and gives out at most one block.
fn convert_command(
    decoder: Option<&mut OpusDecoder>,
    converter: &mut Converter,
    connection: &Connection,
    command: &Process,
    pcm_scratch: &mut Vec<f32>,
    result: &mut ApuResult,
) -> Result<(), HRESULT> {
    let channels = converter.channels();
    let full = connection.block as usize;
    let planar = connection.options & DEINTERLEAVED_OUTPUT != 0 && channels == 2;
    // INVARIANT (#221): a converting connection's second plane starts a full
    // output block in, however few frames this result has.
    let samples = command.output_length as usize / 4;
    let room = if planar {
        samples.saturating_sub(full)
    } else {
        samples / channels
    };
    // A smaller buffer takes a smaller block; the rest stays held. Checked
    // before the input is read, so a refused command changes nothing.
    let block = full.min(room);
    if block == 0 {
        return Err(BUFFER_TOO_SMALL);
    }
    let decoding = decoder.is_some();
    let pcm = match decoder {
        Some(decoder) => decode(decoder, command, pcm_scratch)?,
        None => {
            let planar_input = connection.options & DEINTERLEAVED_INPUT != 0;
            title_pcm(channels, planar_input, command, pcm_scratch)?
        }
    };
    // INVARIANT (#221): held audio is bounded; a title that never drains gets
    // an error, not unbounded memory.
    if converter.unread() + pcm.len() / channels > MAX_UNREAD {
        tracing::warn!("audio converter: input not drained, packet dropped");
        return Err(PROCESSING_ERROR);
    }
    converter.push(pcm);

    let flush = command.id.options & FLUSH != 0;
    let ramp = Ramp::new(command.target_pitch, command.pitch_ramp);
    let read = converter.convert(ramp, block, flush);
    let frames = if converter.ready() >= block || flush {
        converter.ready().min(block)
    } else {
        0
    };
    converter.take(frames, |out| {
        // SAFETY: `frames <= block <= room`, which `output_length` covers.
        unsafe { write_output(command.output, out, planar.then_some(full)) };
    });
    result.frames = frames as u32;
    result.output_length = (frames * channels * 4) as u32;
    let more = converter.holds(ramp, block, flush);
    result.state = if frames > 0 { OUTPUT_READY } else { 0 }
        | if more { MORE_OUTPUT } else { NEED_MORE_INPUT };
    if decoding {
        // Four 16-bit counts: converted and held, input read now, an internal
        // value, unread and held.
        let count = |n: usize| u64::from(u16::try_from(n).unwrap_or(u16::MAX));
        result.state_data =
            count(converter.ready()) | count(read) << 16 | count(converter.unread()) << 48;
    }
    Ok(())
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut state = lock(unsafe { &*handle });
    let Some(result) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock(unsafe { &*handle });
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    state.results.len() as u32
}

#[cfg(windows)]
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let first = unsafe { result.assume_init() };
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let decoded = unsafe { result.assume_init() };
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let error = unsafe { result.assume_init() }.error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    const OUTPUT: usize = 0x8000;

    /// A connection with its memory, driven through the exports. Input goes at
    /// the start of the memory, output at `OUTPUT`.
    struct Client {
        handle: *mut Connection,
        base: *mut u8,
    }

    fn connect(process: u32, frames_per_output: u32, options: u32) -> Result<Client, HRESULT> {
        let input = ConnectInput {
            process,
            streams: 1,
            commands_per_stream: 1,
            memory: 0x10000,
            frames_per_output,
            options,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        match XApuConnect(&input, &mut output, &mut handle) {
            S_OK => Ok(Client {
                handle,
                base: output.memory.cast(),
            }),
            error => Err(error),
        }
    }

    impl Drop for Client {
        fn drop(&mut self) {
            assert_eq!(XApuDisconnect(self.handle), S_OK);
        }
    }

    impl Client {
        fn run<T>(&self, command: &T) -> ApuResult {
            let command = std::ptr::from_ref(command).cast::<CommandId>();
            assert_eq!(
                XApuEnqueueCommand(self.handle, command, std::ptr::null_mut()),
                S_OK
            );
            let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
            assert_eq!(XApuDequeueResult(self.handle, result.as_mut_ptr()), S_OK);
            // SAFETY: written above.
            unsafe { result.assume_init() }
        }

        fn activate(&self, channels: u32, start_pitch: f32) -> ApuResult {
            self.run(&Activate {
                id: id(ACTIVATE, 0),
                channels,
                init_length: 0,
                init: std::ptr::null(),
                start_pitch,
                processing_length: 0,
                processing: std::ptr::null_mut(),
            })
        }

        /// A process command taking all of `input`.
        fn command(&self, input: &[u8], target: f32, ramp: f32) -> Process {
            assert!(input.len() <= OUTPUT);
            // SAFETY: the input area of the connection memory holds it.
            unsafe { std::ptr::copy_nonoverlapping(input.as_ptr(), self.base, input.len()) };
            Process {
                id: id(PROCESS, 0),
                pitch_ramp: ramp,
                target_pitch: target,
                first_frame: 0,
                frame_count: u32::MAX,
                input_length: input.len() as u32,
                input: self.base,
                output_length: 0x4000,
                output: self.base.wrapping_add(OUTPUT),
            }
        }

        /// A PCM convert command for these samples.
        fn pcm(&self, samples: &[f32], channels: usize, target: f32) -> Process {
            let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
            let mut command = self.command(&bytes, target, 0.0);
            command.frame_count = (samples.len() / channels) as u32;
            command
        }

        fn output(&self, samples: usize) -> Vec<f32> {
            let from = self.base.wrapping_add(OUTPUT).cast::<f32>();
            // SAFETY: inside the connection memory, aligned.
            unsafe { std::slice::from_raw_parts(from, samples) }.to_vec()
        }

        fn fill_output(&self, value: f32) {
            for i in 0..0x1000 {
                let at = self.base.wrapping_add(OUTPUT).cast::<f32>();
                // SAFETY: inside the connection memory.
                unsafe { at.add(i).write(value) };
            }
        }
    }

    /// `n` 20 ms packets of a tone.
    fn packets(channels: usize, n: usize) -> Vec<Vec<u8>> {
        let mut encoder = OpusEncoder::new(48_000, channels, Application::Audio).unwrap();
        (0..n)
            .map(|p| {
                let tone: Vec<f32> = (0..960 * channels)
                    .map(|i| {
                        let t = (p * 960 + i / channels) as f32;
                        (t * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5
                    })
                    .collect();
                let mut packet = [0u8; 1500];
                let length = encoder.encode(&tone, 960, &mut packet).unwrap();
                packet[..length].to_vec()
            })
            .collect()
    }

    /// Copies: the fields of a packed struct cannot be borrowed.
    fn outcome(r: ApuResult) -> (HRESULT, u32, u32, f32) {
        (r.error, r.frames, r.output_length, r.pitch)
    }

    #[test]
    fn connects_each_kind_with_its_output_block() {
        assert!(connect(DECODE_OPUS, 0, 0).is_ok());
        for process in [DECODE_CONVERT_OPUS, CONVERT_PCM] {
            for block in BLOCKS {
                assert!(connect(process, block, 0).is_ok(), "{process} {block}");
            }
            for block in [0, 128, 961] {
                assert_eq!(connect(process, block, 0).err(), Some(E_INVALIDARG));
            }
        }
        assert_eq!(connect(DECODE_OPUS, 960, 0).err(), Some(E_INVALIDARG));
        assert_eq!(connect(0, 0, 0).err(), Some(E_INVALIDARG));
        assert_eq!(connect(4, 960, 0).err(), Some(E_INVALIDARG));
    }

    #[test]
    fn plain_decoding_ignores_every_pitch_field() {
        let packets = packets(1, 2);
        let decode = |start, target, ramp| {
            let c = connect(DECODE_OPUS, 0, 0).unwrap();
            c.activate(1, start);
            let mut out = Vec::new();
            for packet in &packets {
                let r = c.run(&c.command(packet, target, ramp));
                assert_eq!(outcome(r), (S_OK, 960, 960 * 4, 1.0));
                out.extend(c.output(960));
            }
            out
        };
        assert_eq!(decode(1.0, 1.0, 0.0), decode(2.0, 0.5, 1.0));
    }

    #[test]
    fn decode_convert_at_unity_matches_plain_decoding_bit_for_bit() {
        let plain = connect(DECODE_OPUS, 0, 0).unwrap();
        let converting = connect(DECODE_CONVERT_OPUS, 960, 0).unwrap();
        plain.activate(2, 1.0);
        converting.activate(2, 1.0);
        for packet in &packets(2, 3) {
            plain.run(&plain.command(packet, 1.0, 0.0));
            let r = converting.run(&converting.command(packet, 1.0, 1.0));
            let (state, data) = (r.state, r.state_data);
            assert_eq!(outcome(r), (S_OK, 960, 960 * 8, 1.0));
            assert_eq!(state, OUTPUT_READY | NEED_MORE_INPUT);
            assert_eq!(data, 960 << 16);
            assert_eq!(plain.output(1920), converting.output(1920));
        }
    }

    #[test]
    fn decode_convert_feeds_only_the_frames_the_command_names() {
        let packet = &packets(1, 1)[0];
        let plain = connect(DECODE_OPUS, 0, 0).unwrap();
        plain.activate(1, 1.0);
        plain.run(&plain.command(packet, 1.0, 0.0));
        let c = connect(DECODE_CONVERT_OPUS, 480, 0).unwrap();
        c.activate(1, 1.0);
        let mut command = c.command(packet, 1.0, 0.0);
        (command.first_frame, command.frame_count) = (120, 480);
        assert_eq!(outcome(c.run(&command)), (S_OK, 480, 480 * 4, 1.0));
        assert_eq!(c.output(480), plain.output(960)[120..600]);
        assert_eq!(outcome(c.run(&c.command(&[], 1.0, 0.0))).1, 0);
    }

    #[test]
    fn a_low_pitch_expands_a_packet_over_several_commands() {
        let c = connect(DECODE_CONVERT_OPUS, 480, 0).unwrap();
        assert_eq!(outcome(c.activate(2, 0.5)), (S_OK, 0, 0, 0.5));
        // 960 frames at half pitch are 1920: one block now, the rest held.
        let r = c.run(&c.command(&packets(2, 1)[0], 0.5, 0.0));
        let state = r.state;
        assert_eq!(outcome(r), (S_OK, 480, 480 * 8, 0.5));
        assert_eq!(state, OUTPUT_READY | MORE_OUTPUT);
        let mut frames = 480;
        for _ in 0..3 {
            frames += outcome(c.run(&c.command(&[], 0.5, 0.0))).1;
        }
        // The kernel's look-ahead keeps the last block short until a flush.
        assert_eq!(frames, 1440);
        let mut flush = c.command(&[], 0.5, 0.0);
        flush.id.options = FLUSH;
        assert_eq!(outcome(c.run(&flush)), (S_OK, 480, 480 * 8, 0.5));
        assert_eq!(outcome(c.run(&flush)), (S_OK, 0, 0, 0.5));
    }

    #[test]
    fn pcm_convert_ramps_to_the_target_and_reports_progress() {
        let c = connect(CONVERT_PCM, 256, 0).unwrap();
        c.activate(1, 1.0);
        let mut command = c.pcm(&[0.25; 960], 1, 2.0);
        command.pitch_ramp = 1.0 / 512.0;
        assert_eq!(outcome(c.run(&command)), (S_OK, 256, 1024, 1.5));
        command.input_length = 0;
        assert_eq!(outcome(c.run(&command)), (S_OK, 256, 1024, 2.0));
        // A reset restores the start pitch and drops the held audio.
        assert_eq!(outcome(c.run(&id(RESET, 0))), (S_OK, 0, 0, 1.0));
        assert_eq!(outcome(c.run(&command)), (S_OK, 0, 0, 1.0));
    }

    #[test]
    fn planar_stereo_keeps_the_channels_apart_while_shifting() {
        let c = connect(CONVERT_PCM, 512, DEINTERLEAVED_INPUT | DEINTERLEAVED_OUTPUT).unwrap();
        c.activate(2, 1.5);
        // Planar input: all of the left channel, then all of the right.
        let mut samples = vec![0.25f32; 960];
        samples.resize(1920, -0.5);
        c.fill_output(9.0);
        let mut command = c.pcm(&samples, 2, 1.5);
        command.id.options = FLUSH;
        assert_eq!(outcome(c.run(&command)), (S_OK, 512, 512 * 8, 1.5));
        // Past the start-up each plane holds its own constant.
        let out = c.output(1025);
        assert!(out[16..512].iter().all(|s| (s - 0.25).abs() < 1e-3));
        assert!(out[528..1024].iter().all(|s| (s + 0.5).abs() < 1e-3));
        assert_eq!(out[1024], 9.0);
        // The rest is a part block: the second plane stays a full block in.
        c.fill_output(9.0);
        command.input_length = 0;
        assert_eq!(outcome(c.run(&command)), (S_OK, 128, 128 * 8, 1.5));
        let out = c.output(1024);
        assert!(out[128..512].iter().all(|&s| s == 9.0));
        assert!(out[512..624].iter().all(|s| (s + 0.5).abs() < 1e-3));
        assert!(out[640..].iter().all(|&s| s == 9.0));
    }

    #[test]
    fn a_small_output_takes_a_small_block_and_keeps_the_rest() {
        let c = connect(CONVERT_PCM, 960, 0).unwrap();
        c.activate(1, 1.0);
        let samples: Vec<f32> = (0..960).map(|i| i as f32).collect();
        let mut command = c.pcm(&samples, 1, 1.0);
        command.output_length = 0;
        let error = c.run(&command).error;
        assert_eq!(error, BUFFER_TOO_SMALL);
        command.output_length = 100 * 4;
        assert_eq!(outcome(c.run(&command)), (S_OK, 100, 400, 1.0));
        assert_eq!(c.output(100), samples[..100]);
        command.input_length = 0;
        assert_eq!(outcome(c.run(&command)), (S_OK, 100, 400, 1.0));
        assert_eq!(c.output(100), samples[100..200]);
    }

    #[test]
    fn refuses_bad_pcm_lengths_and_input_nobody_drains() {
        let c = connect(CONVERT_PCM, 256, 0).unwrap();
        c.activate(1, 0.125);
        let mut command = c.pcm(&[0.0; 960], 1, 0.125);
        command.frame_count = 959;
        let error = c.run(&command).error;
        assert_eq!(error, E_INVALIDARG);
        // At pitch 1/8 a command gives 256 frames and reads only 32.
        command.frame_count = 960;
        let refused = (0..20).map(|_| c.run(&command).error).find(|&e| e != S_OK);
        assert_eq!(refused, Some(PROCESSING_ERROR));
    }

    #[test]
    fn decoder_only_reset_keeps_the_held_audio() {
        let c = connect(DECODE_CONVERT_OPUS, 480, 0).unwrap();
        c.activate(1, 1.0);
        c.run(&c.command(&packets(1, 1)[0], 1.0, 0.0));
        let mut reset = id(RESET, 0);
        reset.options = DECODER_ONLY;
        c.run(&reset);
        assert_eq!(outcome(c.run(&c.command(&[], 1.0, 0.0))).1, 480);
    }

    #[test]
    fn opus_zero_length_drain_succeeds_with_null_input() {
        let c = connect(DECODE_OPUS, 0, 0).unwrap();
        c.activate(2, 1.0);
        let mut command = c.command(&[], 1.0, 0.0);
        command.input = std::ptr::null();
        assert_eq!(outcome(c.run(&command)), (S_OK, 0, 0, 1.0));
    }
}
