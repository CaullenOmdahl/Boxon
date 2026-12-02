//! Accessibility: speech synthesis for the title's narration. No voice is
//! installed here, and every stream is valid WAVE audio of no length, so
//! narration is silent.
// shortcut: silent speech. The host's engine (SAPI through COM, or WinRT
// speech synthesis) needs COM bindings this crate has only in diagnostics
// builds, plus voice enumeration and SSML the title sends (slot 0xa8); the
// title then plays the empty stream and goes on.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, put, text,
};

/// Closed captions, high contrast, speech to text and synthesis.
pub const PROVIDER: Guid = Guid::new(
    0x3e24_1977,
    0x6237,
    0x41e9,
    [0x85, 0x59, 0x10, 0x2c, 0x2d, 0x99, 0x83, 0xf1],
);
/// Unchanged since 2020.
pub const IID: Guid = Guid::new(
    0xd722_b373,
    0x8c4d,
    0x4692,
    [0x9e, 0x51, 0xd6, 0xad, 0x9b, 0x37, 0xaa, 0x7d],
);

pub static OBJECT: Object = Object::new("accessibility", &VTABLE);
pub const INTERFACES: &[Interface] = &[
    (PROVIDER, PROVIDER, &OBJECT),
    (PROVIDER, IID, &OBJECT),
];

/// A WAVE file of 16 kHz mono 16-bit PCM with no samples: RIFF size 36,
/// a 16-byte format chunk (PCM, 1 channel, 16,000 Hz, 32,000 bytes/s,
/// block 2, 16 bits), an empty data chunk.
const SILENCE: [u8; 44] =
    *b"RIFF\x24\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data\0\0\0\0";

/// Synthesizers and streams hold nothing, so their handles are fixed
/// addresses and closing them is free.
static SYNTHESIZER: u8 = 0;
static STREAM: u8 = 0;

type This = *const Object;

/// No voice is installed, so the callback never runs.
extern "system" fn enumerate_voices(
    _: This,
    _context: *mut c_void,
    _callback: *const c_void,
) -> HRESULT {
    S_OK
}
extern "system" fn create(_: This, out: *mut *const u8) -> HRESULT {
    put(out, &raw const SYNTHESIZER)
}
extern "system" fn close(_: This, _: *const u8) -> HRESULT {
    S_OK
}
extern "system" fn set_default_voice(_: This, _: *const u8) -> HRESULT {
    S_OK
}
extern "system" fn set_custom_voice(_: This, _: *const u8, _voice: *const c_char) -> HRESULT {
    S_OK
}
extern "system" fn create_stream(
    _: This,
    _: *const u8,
    words: *const c_char,
    out: *mut *const u8,
) -> HRESULT {
    tracing::debug!(text = text(words).unwrap_or_default(), "speech (silent)");
    put(out, &raw const STREAM)
}
extern "system" fn stream_size(_: This, _: *const u8, out: *mut usize) -> HRESULT {
    put(out, SILENCE.len())
}
extern "system" fn stream_data(
    _: This,
    _: *const u8,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HRESULT {
    if buffer.is_null() || size < SILENCE.len() {
        return super::xasync::E_NOT_SUFFICIENT_BUFFER;
    }
    // SAFETY: the buffer holds `size` bytes, checked above.
    unsafe { buffer.copy_from_nonoverlapping(SILENCE.as_ptr(), SILENCE.len()) };
    if !used.is_null() {
        // SAFETY: checked non-null.
        unsafe { used.write(SILENCE.len()) };
    }
    S_OK
}

static CLOSED_CAPTIONS_ENABLED: AtomicBool = AtomicBool::new(false);
static NEXT_HYPOTHESIS_ID: AtomicU32 = AtomicU32::new(1);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct XClosedCaptionProperties {
    pub enabled: bool,
    pub font_style: u32,
    pub font_size: f32,
    pub background_color: u32,
    pub font_color: u32,
    pub window_color: u32,
    pub enabled_by_default: bool,
}

pub(crate) fn closed_caption_get_properties(out: *mut XClosedCaptionProperties) -> HRESULT {
    put(
        out,
        XClosedCaptionProperties {
            enabled: CLOSED_CAPTIONS_ENABLED.load(Ordering::Relaxed),
            font_size: 1.0,
            ..Default::default()
        },
    )
}

pub(crate) fn closed_caption_set_enabled(enabled: bool) -> HRESULT {
    CLOSED_CAPTIONS_ENABLED.store(enabled, Ordering::Relaxed);
    S_OK
}

pub(crate) fn high_contrast_get_mode(out: *mut u32) -> HRESULT {
    put(out, 0)
}

pub(crate) fn speech_to_text_begin(out: *mut u32) -> HRESULT {
    let id = NEXT_HYPOTHESIS_ID.fetch_add(1, Ordering::Relaxed);
    put(out, id.max(1))
}

extern "system" fn cc_get_properties(_: This, out: *mut XClosedCaptionProperties) -> HRESULT {
    closed_caption_get_properties(out)
}
extern "system" fn cc_set_enabled(_: This, enabled: bool) -> HRESULT {
    closed_caption_set_enabled(enabled)
}
extern "system" fn hc_get_mode(_: This, out: *mut u32) -> HRESULT {
    high_contrast_get_mode(out)
}
extern "system" fn stt_set_position(_: This, _location: u32) -> HRESULT {
    S_OK
}
extern "system" fn stt_send_string(
    _: This,
    _speaker: *const c_char,
    _content: *const c_char,
    _kind: u32,
) -> HRESULT {
    S_OK
}
extern "system" fn stt_begin_hypothesis(
    _: This,
    _speaker: *const c_char,
    _content: *const c_char,
    _kind: u32,
    out: *mut u32,
) -> HRESULT {
    speech_to_text_begin(out)
}
extern "system" fn stt_update_hypothesis(
    _: This,
    _hypothesis_id: u32,
    _content: *const c_char,
) -> HRESULT {
    S_OK
}
extern "system" fn stt_finalize_hypothesis(
    _: This,
    _hypothesis_id: u32,
    _content: *const c_char,
) -> HRESULT {
    S_OK
}
extern "system" fn stt_cancel_hypothesis(_: This, _hypothesis_id: u32) -> HRESULT {
    S_OK
}

static VTABLE: Methods<22> = Methods([
    super::xgameruntime::missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    cc_get_properties as *const (),       // 0x18 closed captions
    cc_set_enabled as *const (),          // 0x20
    hc_get_mode as *const (),             // 0x28 high contrast
    stt_set_position as *const (),        // 0x30 speech to text
    stt_send_string as *const (),         // 0x38
    enumerate_voices as *const (),        // 0x40
    create as *const (),                  // 0x48
    close as *const (),                   // 0x50
    set_default_voice as *const (),       // 0x58
    set_custom_voice as *const (),        // 0x60
    create_stream as *const (),           // 0x68 from text
    close as *const (),                   // 0x70 a stream
    stream_size as *const (),             // 0x78
    stream_data as *const (),             // 0x80
    stt_begin_hypothesis as *const (),    // 0x88 speech to text
    stt_update_hypothesis as *const (),   // 0x90
    stt_finalize_hypothesis as *const (), // 0x98
    stt_cancel_hypothesis as *const (),   // 0xa0
    create_stream as *const (),           // 0xa8 from SSML
]);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::method;

    #[test]
    fn streams_are_empty_wave_files() {
        let this: This = &OBJECT;
        type Create = extern "system" fn(This, *mut *const u8) -> HRESULT;
        type Stream = extern "system" fn(This, *const u8, *const c_char, *mut *const u8) -> HRESULT;
        type Size = extern "system" fn(This, *const u8, *mut usize) -> HRESULT;
        type Data = extern "system" fn(This, *const u8, usize, *mut u8, *mut usize) -> HRESULT;
        let (mut synth, mut stream, mut size) = (std::ptr::null(), std::ptr::null(), 0);
        assert_eq!(method::<Create>(&OBJECT, 0x48)(this, &mut synth), S_OK);
        let say = method::<Stream>(&OBJECT, 0x68);
        assert_eq!(say(this, synth, c"Hello".as_ptr(), &mut stream), S_OK);
        assert_eq!(method::<Size>(&OBJECT, 0x78)(this, stream, &mut size), S_OK);
        let mut wav = vec![0u8; size];
        let mut used = 0;
        let data = method::<Data>(&OBJECT, 0x80);
        assert_eq!(data(this, stream, size, wav.as_mut_ptr(), &mut used), S_OK);
        assert_eq!(
            (&wav[..4], &wav[8..16], &wav[36..40]),
            (&b"RIFF"[..], &b"WAVEfmt "[..], &b"data"[..])
        );
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16_000);
        assert_eq!(used, 44);
    }
}
