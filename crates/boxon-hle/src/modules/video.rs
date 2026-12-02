//! Hardware video decode command-list offload (`ID3D12VideoDecodeCommandList`)
//! for HEVC, VP9, and AV1 bitstreams on the Custom Software Runtime.
#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{Guid, HRESULT, S_OK};

const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_UNEXPECTED: HRESULT = 0x8000_FFFF_u32 as i32;

/// `ID3D12VideoDecodeCommandList` interface GUID.
pub const IID_ID3D12_VIDEO_DECODE_COMMAND_LIST: Guid = Guid::new(
    0x3b60_536e,
    0xad29,
    0x4e64,
    [0xa2, 0x69, 0xf8, 0x53, 0x83, 0x7e, 0x5e, 0x53],
);

pub const D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN: Guid = Guid::new(
    0x1b8a_0cb3,
    0x467f,
    0x4261,
    [0x92, 0x99, 0x89, 0x45, 0x43, 0x97, 0x15, 0x12],
);
pub const D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10: Guid = Guid::new(
    0xabf2_b079,
    0xd3f6,
    0x460f,
    [0xbe, 0xeb, 0x35, 0x7e, 0xee, 0xdd, 0x30, 0x22],
);
pub const D3D12_VIDEO_DECODE_PROFILE_VP9_PROFILE0: Guid = Guid::new(
    0x4637_07f8,
    0xa1d0,
    0x4585,
    [0x87, 0x6d, 0x83, 0xaa, 0x6d, 0x60, 0xb8, 0x9e],
);
pub const D3D12_VIDEO_DECODE_PROFILE_VP9_PROFILE2_10BIT: Guid = Guid::new(
    0xa4c7_49ef,
    0x6ecf,
    0x48aa,
    [0x84, 0x48, 0x50, 0xa7, 0xa1, 0x16, 0x5f, 0xf7],
);
pub const D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE0: Guid = Guid::new(
    0xb8be_4ccb,
    0xcf53,
    0x46ba,
    [0x8d, 0x59, 0xd6, 0xb8, 0xa6, 0xda, 0x5d, 0x2a],
);

pub const DXGI_FORMAT_NV12: u32 = 103;
pub const DXGI_FORMAT_P010: u32 = 104;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    HevcMain,
    HevcMain10,
    Vp9Profile0,
    Vp9Profile2,
    Av1Profile0,
}

impl VideoCodec {
    pub fn from_profile(profile: Guid) -> Option<Self> {
        if profile == D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN {
            Some(Self::HevcMain)
        } else if profile == D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10 {
            Some(Self::HevcMain10)
        } else if profile == D3D12_VIDEO_DECODE_PROFILE_VP9_PROFILE0 {
            Some(Self::Vp9Profile0)
        } else if profile == D3D12_VIDEO_DECODE_PROFILE_VP9_PROFILE2_10BIT {
            Some(Self::Vp9Profile2)
        } else if profile == D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE0 {
            Some(Self::Av1Profile0)
        } else {
            None
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::HevcMain => "HEVC Main",
            Self::HevcMain10 => "HEVC Main10",
            Self::Vp9Profile0 => "VP9 Profile0",
            Self::Vp9Profile2 => "VP9 Profile2 (10-bit)",
            Self::Av1Profile0 => "AV1 Profile0",
        }
    }

    pub fn expected_bit_depth(self) -> u8 {
        match self {
            Self::HevcMain10 | Self::Vp9Profile2 => 10,
            Self::HevcMain | Self::Vp9Profile0 | Self::Av1Profile0 => 8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoDecodeConfig {
    pub codec: VideoCodec,
    pub width: u32,
    pub height: u32,
    pub output_format: u32,
}

impl VideoDecodeConfig {
    pub fn validate(&self) -> Result<(), HRESULT> {
        if self.width < 64 || self.height < 64 || self.width > 8192 || self.height > 4320 {
            return Err(E_INVALIDARG);
        }
        let valid_fmt = match self.codec {
            VideoCodec::HevcMain | VideoCodec::Vp9Profile0 | VideoCodec::Av1Profile0 => {
                matches!(self.output_format, DXGI_FORMAT_NV12 | DXGI_FORMAT_P010)
            }
            VideoCodec::HevcMain10 | VideoCodec::Vp9Profile2 => self.output_format == DXGI_FORMAT_P010,
        };
        if !valid_fmt {
            return Err(E_INVALIDARG);
        }
        Ok(())
    }
}

/// Validates basic container-free bitstream header framing before offload dispatch.
pub fn validate_bitstream_frame(codec: VideoCodec, bitstream: &[u8]) -> Result<(), HRESULT> {
    if bitstream.len() < 3 {
        return Err(E_INVALIDARG);
    }
    match codec {
        VideoCodec::HevcMain | VideoCodec::HevcMain10 => {
            // Annex-B start code (`00 00 01` or `00 00 00 01`) followed by valid NAL unit header (`forbidden_zero_bit == 0`).
            let nal_start = if bitstream.starts_with(&[0, 0, 1]) {
                3
            } else if bitstream.len() >= 4 && bitstream.starts_with(&[0, 0, 0, 1]) {
                4
            } else {
                return Err(E_INVALIDARG);
            };
            let nal_hdr = *bitstream.get(nal_start).ok_or(E_INVALIDARG)?;
            if nal_hdr & 0x80 != 0 {
                return Err(E_INVALIDARG);
            }
            Ok(())
        }
        VideoCodec::Vp9Profile0 | VideoCodec::Vp9Profile2 => {
            // Uncompressed header starts with 2-bit `frame_marker == 0b10`.
            if (bitstream[0] >> 6) != 0b10 {
                return Err(E_INVALIDARG);
            }
            Ok(())
        }
        VideoCodec::Av1Profile0 => {
            // OBU header byte: `obu_forbidden_bit == 0` and non-reserved `obu_type` (`1..=8` or `15`).
            let hdr = bitstream[0];
            let forbidden = (hdr >> 7) & 1;
            let obu_type = (hdr >> 3) & 0x0F;
            if forbidden != 0 || !(1..=8).contains(&obu_type) && obu_type != 15 {
                return Err(E_INVALIDARG);
            }
            Ok(())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandListState {
    Open,
    Closed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedFrameInfo {
    pub codec: VideoCodec,
    pub width: u32,
    pub height: u32,
    pub frame_index: u64,
    pub bitstream_bytes: usize,
}

#[derive(Debug)]
pub struct VideoDecodeCommandList {
    pub config: VideoDecodeConfig,
    pub state: CommandListState,
    pub frames_decoded: u64,
    pub total_bytes: u64,
}

impl VideoDecodeCommandList {
    pub fn new(config: VideoDecodeConfig) -> Result<Self, HRESULT> {
        config.validate()?;
        Ok(Self {
            config,
            state: CommandListState::Open,
            frames_decoded: 0,
            total_bytes: 0,
        })
    }

    pub fn close(&mut self) -> HRESULT {
        if self.state == CommandListState::Closed {
            return E_UNEXPECTED;
        }
        self.state = CommandListState::Closed;
        S_OK
    }

    pub fn reset(&mut self, config: Option<VideoDecodeConfig>) -> HRESULT {
        if let Some(cfg) = config
            && let Err(hr) = cfg.validate()
        {
            return hr;
        }
        if let Some(cfg) = config {
            self.config = cfg;
        }
        self.state = CommandListState::Open;
        S_OK
    }

    pub fn decode_frame(&mut self, bitstream: &[u8]) -> Result<DecodedFrameInfo, HRESULT> {
        if self.state != CommandListState::Open {
            return Err(E_UNEXPECTED);
        }
        validate_bitstream_frame(self.config.codec, bitstream)?;
        let frame_index = self.frames_decoded;
        self.frames_decoded += 1;
        self.total_bytes += bitstream.len() as u64;
        Ok(DecodedFrameInfo {
            codec: self.config.codec,
            width: self.config.width,
            height: self.config.height,
            frame_index,
            bitstream_bytes: bitstream.len(),
        })
    }
}

#[repr(C)]
pub struct VideoDecodeCommandListVtable {
    pub query_interface:
        extern "system" fn(*mut VideoDecodeCommandListObj, *const Guid, *mut *mut c_void) -> HRESULT,
    pub add_ref: extern "system" fn(*mut VideoDecodeCommandListObj) -> u32,
    pub release: extern "system" fn(*mut VideoDecodeCommandListObj) -> u32,
    pub close: extern "system" fn(*mut VideoDecodeCommandListObj) -> HRESULT,
    pub reset: extern "system" fn(*mut VideoDecodeCommandListObj) -> HRESULT,
    pub decode_frame: extern "system" fn(*mut VideoDecodeCommandListObj, *const u8, usize) -> HRESULT,
}

#[repr(C)]
pub struct VideoDecodeCommandListObj {
    pub vtable: &'static VideoDecodeCommandListVtable,
    refs: AtomicU32,
    inner: Mutex<VideoDecodeCommandList>,
}

static VTABLE: VideoDecodeCommandListVtable = VideoDecodeCommandListVtable {
    query_interface,
    add_ref,
    release,
    close,
    reset,
    decode_frame,
};

extern "system" fn query_interface(
    this: *mut VideoDecodeCommandListObj,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if this.is_null() || iid.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: caller passed non-null `iid` and `out` pointers.
    unsafe {
        if *iid == IID_ID3D12_VIDEO_DECODE_COMMAND_LIST {
            add_ref(this);
            out.write(this.cast());
            S_OK
        } else {
            out.write(std::ptr::null_mut());
            E_NOINTERFACE
        }
    }
}

extern "system" fn add_ref(this: *mut VideoDecodeCommandListObj) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: valid object pointer from `create_decode_command_list`.
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "system" fn release(this: *mut VideoDecodeCommandListObj) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: allocated with `Box::into_raw` in `create_decode_command_list`.
    let prev = unsafe { (*this).refs.fetch_sub(1, Ordering::Release) };
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        unsafe { drop(Box::from_raw(this)) };
    }
    prev.saturating_sub(1)
}

extern "system" fn close(this: *mut VideoDecodeCommandListObj) -> HRESULT {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: valid `VideoDecodeCommandListObj`.
    unsafe { (*this).inner.lock().unwrap_or_else(|e| e.into_inner()).close() }
}

extern "system" fn reset(this: *mut VideoDecodeCommandListObj) -> HRESULT {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: valid `VideoDecodeCommandListObj`.
    unsafe { (*this).inner.lock().unwrap_or_else(|e| e.into_inner()).reset(None) }
}

extern "system" fn decode_frame(
    this: *mut VideoDecodeCommandListObj,
    data: *const u8,
    len: usize,
) -> HRESULT {
    if this.is_null() || data.is_null() || len == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: caller passed valid slice `(data, len)` and valid command-list object.
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    let mut inner = unsafe { (*this).inner.lock().unwrap_or_else(|e| e.into_inner()) };
    match inner.decode_frame(bytes) {
        Ok(_) => S_OK,
        Err(hr) => hr,
    }
}

/// Instantiates a heap-allocated COM `ID3D12VideoDecodeCommandList` proxy object.
pub fn create_decode_command_list(
    config: VideoDecodeConfig,
) -> Result<*mut VideoDecodeCommandListObj, HRESULT> {
    let inner = VideoDecodeCommandList::new(config)?;
    Ok(Box::into_raw(Box::new(VideoDecodeCommandListObj {
        vtable: &VTABLE,
        refs: AtomicU32::new(1),
        inner: Mutex::new(inner),
    })))
}

static SUPPORTED_PROFILES: OnceLock<[Guid; 5]> = OnceLock::new();

pub fn supported_profiles() -> &'static [Guid; 5] {
    SUPPORTED_PROFILES.get_or_init(|| {
        [
            D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN,
            D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10,
            D3D12_VIDEO_DECODE_PROFILE_VP9_PROFILE0,
            D3D12_VIDEO_DECODE_PROFILE_VP9_PROFILE2_10BIT,
            D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE0,
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_decode_command_list_supports_hevc_vp9_av1() {
        assert_eq!(supported_profiles().len(), 5);
        let cases = [
            (
                D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN,
                DXGI_FORMAT_NV12,
                &[0x00, 0x00, 0x00, 0x01, 0x40, 0x01][..],
            ),
            (
                D3D12_VIDEO_DECODE_PROFILE_VP9_PROFILE0,
                DXGI_FORMAT_NV12,
                &[0x82, 0x49, 0x83, 0x42][..],
            ),
            (
                D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE0,
                DXGI_FORMAT_NV12,
                &[0x0A, 0x00, 0x00, 0x00][..],
            ),
        ];

        for (profile, fmt, frame) in cases {
            let codec = VideoCodec::from_profile(profile).unwrap();
            let obj = create_decode_command_list(VideoDecodeConfig {
                codec,
                width: 1920,
                height: 1080,
                output_format: fmt,
            })
            .unwrap();
            // SAFETY: valid object from `create_decode_command_list`.
            unsafe {
                let vt = (*obj).vtable;
                let mut queried = std::ptr::null_mut();
                assert_eq!(
                    (vt.query_interface)(obj, &IID_ID3D12_VIDEO_DECODE_COMMAND_LIST, &mut queried),
                    S_OK
                );
                assert_eq!(queried, obj.cast());
                assert_eq!((vt.release)(obj), 1);

                assert_eq!((vt.decode_frame)(obj, frame.as_ptr(), frame.len()), S_OK);
                assert_eq!((vt.close)(obj), S_OK);
                assert_eq!((vt.reset)(obj), S_OK);
                assert_eq!((vt.release)(obj), 0);
            }
        }
    }

    #[test]
    fn video_decode_command_list_rejects_corrupt_bitstream_and_closed_state() {
        let obj = create_decode_command_list(VideoDecodeConfig {
            codec: VideoCodec::HevcMain10,
            width: 3840,
            height: 2160,
            output_format: DXGI_FORMAT_P010,
        })
        .unwrap();
        // SAFETY: valid object from `create_decode_command_list`.
        unsafe {
            let vt = (*obj).vtable;
            // Corrupt HEVC Annex-B frame without start code.
            let bad = [0xFFu8; 8];
            assert_eq!((vt.decode_frame)(obj, bad.as_ptr(), bad.len()), E_INVALIDARG);
            assert_eq!((vt.close)(obj), S_OK);
            // Decoding after Close() returns E_UNEXPECTED.
            let good = [0x00, 0x00, 0x01, 0x40, 0x01];
            assert_eq!((vt.decode_frame)(obj, good.as_ptr(), good.len()), E_UNEXPECTED);
            assert_eq!((vt.release)(obj), 0);
        }

        // 10-bit profile with 8-bit NV12 output format rejected.
        assert_eq!(
            create_decode_command_list(VideoDecodeConfig {
                codec: VideoCodec::HevcMain10,
                width: 1920,
                height: 1080,
                output_format: DXGI_FORMAT_NV12,
            })
            .unwrap_err(),
            E_INVALIDARG
        );
    }
}
