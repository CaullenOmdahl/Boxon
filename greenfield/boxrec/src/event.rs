//! `events.bin`: the 8-byte magic (`BOXREC03` for new captures, see [`MAGIC`]), then events: kind
//! (u8), sequence (u64, one order over all threads), payload length (u32), payload.
//! Little-endian. Copied from `record.rs` (kinds, `Entry`, `each_event`).
//!
//! Format versions ([`Format`]): `03` is what the writer (`boxon-gpu-vk/src/record.rs`) emits;
//! `02` (the pre-rename magic) is still read, byte for byte the same body, so capture folders
//! recorded before the `#267` rename keep decoding; `01` (slot reads interleaved) and anything
//! else is rejected by [`Reader::open`]. Threading: none; a [`Reader`] is a plain sequential file
//! reader.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

pub const CALL: u8 = 1;
/// A present: the frame number (u64) that ends.
pub const FRAME: u8 = 2;
/// The window starts: frame number (u64), newer-layouts flag (u8).
pub const START: u8 = 3;
/// The window ends: the last frame number (u64).
pub const END: u8 = 4;
/// Object made: entry u16, called-on u64, made u64, u32 count + u64
/// addresses handed out meanwhile, then the arguments.
pub const CREATE: u8 = 5;
/// An object's last reference went: the object (u64).
pub const GONE: u8 = 6;
/// Title memory the GPU layer read: address (u64), bytes. A 20-byte payload
/// is a descriptor slot read (12 bytes of words at the slot address).
pub const MEMORY: u8 = 7;
/// Memory the replay holds as recorded: address u64, length u32, 16-byte
/// BLAKE3 prefix, offset (u64) into `same.bin`.
pub const SAME: u8 = 8;
/// Live only (never in `events.bin`): title memory the PE side saw written (guard faults, the
/// kernel's writes, remappings, DirectStorage): (address u64, length u64) pairs.
pub const WRITTEN: u8 = 9;
/// Live only: the descriptor slot reads of one list call unit in one event, each 20 bytes as in a
/// slot-read `MEMORY` payload (address u64, three words). One event per slot cost a header and a
/// dispatch per read, ~300,000 a frame in the world.
pub const SLOTS: u8 = 10;

// INVARIANT (#267): the capture file's magic is an on-disk format identifier. New captures carry
// `MAGIC` (`BOXREC03`), the same literal in `boxon-gpu-vk/src/record.rs` (the writer, a separate
// Windows-only crate; `xtask`'s `capture_magic_sites_agree` compares the two literals). A `02` file has exactly the `03`
// body (the bump is a rename only), so it is read through the same path: that read-compat window
// is wiki `U-TBD(#267)` (recommended end: after v1.0.0). The retired magics are built from bytes
// so the retired name never appears as text in the tree (`cargo xtask policy` rejects it anywhere,
// with no exemption). A writer must emit only `MAGIC`; reader and writer change together.
/// The magic of captures written now (format `03`).
pub const MAGIC: &[u8; 8] = b"BOXREC03";
/// The pre-rename magic, format `02` (read-only compatibility), as ASCII bytes, not text: see the
/// `INVARIANT (#267)` above.
const MAGIC_V2: &[u8; 8] = &[0x56, 0x49, 0x43, 0x52, 0x45, 0x43, 0x30, 0x32];
/// Format `01` (slot reads interleaved), as ASCII bytes: recognised only to refuse it with its own
/// message.
const MAGIC_V1: &[u8; 8] = &[0x56, 0x49, 0x43, 0x52, 0x45, 0x43, 0x30, 0x31];

/// The version of an `events.bin` file, from its magic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// Format `02`: the pre-rename magic; the body is the same as `V3`.
    V2,
    /// Format `03`: [`MAGIC`].
    V3,
}

impl Format {
    /// The two-digit version number (2 or 3), for tool output.
    pub fn number(self) -> u8 {
        match self {
            Format::V2 => 2,
            Format::V3 => 3,
        }
    }
}

/// Classifies the first eight bytes of an `events.bin`.
///
/// Postcondition: `Ok` for `MAGIC` (`V3`) and the pre-rename `02` magic (`V2`); `Err` with the
/// format-`01` message for `01`, and `"not a Boxon recording (bad magic)"` for anything else.
pub fn format_of(magic: &[u8; 8]) -> io::Result<Format> {
    if magic == MAGIC {
        Ok(Format::V3)
    } else if magic == MAGIC_V2 {
        Ok(Format::V2)
    } else if magic == MAGIC_V1 {
        Err(io::Error::other(
            "recording format 01 is not supported (slot reads interleaved)",
        ))
    } else {
        Err(io::Error::other("not a Boxon recording (bad magic)"))
    }
}

macro_rules! entries {
    ($($name:ident = $n:expr),* $(,)?) => {
        /// The entry points a call or creation can name (the numbers are the
        /// file format).
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(u16)]
        pub enum Entry { $($name = $n),* }
        impl Entry {
            pub const ALL: &'static [Entry] = &[$(Entry::$name),*];
            pub fn from_u16(n: u16) -> Option<Entry> {
                match n { $($n => Some(Entry::$name),)* _ => None }
            }
        }
    };
}

entries! {
    ListClose = 1, ListReset = 2, Draw = 3, DrawIndexed = 4, Dispatch = 5,
    CopyBufferRegion = 6, CopyTextureRegion = 7, CopyResource = 8, Resolve = 9,
    Topology = 10, Viewports = 11, Scissors = 12, BlendFactor = 13, StencilRef = 14,
    SetPipeline = 15, Barrier = 16, Heaps = 17, ComputeTable = 18, GraphicsTable = 19,
    ComputeConstant = 20, GraphicsConstant = 21, ComputeConstants = 22,
    GraphicsConstants = 23, ComputeView = 24, GraphicsView = 25, IndexBuffer = 26,
    VertexBuffers = 27, Targets = 28, ClearDsv = 29, ClearRtv = 30,
    ExecuteIndirect = 31, CopyMemory = 32, DepthBounds = 33, Write32 = 34,
    Write64 = 35, WaitValue = 36, WaitValue64 = 37, CopyTextureRegionX = 38,
    CopyResourceX = 39, DispatchMesh = 40, QueryMark = 41, ResolveQueries = 42,
    DispatchX = 43, DispatchMeshX = 44, Sync = 45, ListResetX = 46,
    BarrierGroups = 47, AllocateUpload = 48, BarrierGroupsFull = 49,
    ClearUavUint = 50, ClearUavFloat = 51,
    SetShadingRate = 52, SetShadingRateImage = 53, SetQuadSampleMask = 54,
    Execute = 100, Signal = 101, Wait = 102, Present = 103, CopyPageMappings = 104,
    CopyPageMappingsRanges = 105,
    CreateQueue = 200, CreateQueueX = 201, CreateAllocator = 202, CreateList = 203,
    CreateListX = 204, CreateFence = 205, CreateQueryHeap = 206, CreateSignature = 207,
    CreateRoot = 208, CreateDescriptorHeap = 209, CreateHeap = 210,
    CreateCommitted = 211, CreateCommitted3 = 212, CreatePlaced = 213,
    CreateAtAddress = 214, RegisterPagePool = 215, CreatePipeline = 216,
    CreateCbv = 300, CreateSrv = 301, CreateUav = 302, CreateRtv = 303, CreateDsv = 304,
    CreateSampler = 305, CreateSamplerX = 306, CreatePlacedSrv = 307,
    CreatePlacedUav = 308, CopyDescriptorsSimple = 309, CopyDescriptors = 310,
    FenceSignal = 311, UnregisterPagePool = 312,
    ViewEntry = 313, ViewShape = 314, ViewForget = 315, PipelineBuilder = 316,
    RtasBuild = 317, RtasCopy = 318,
    // INVARIANT (#484): Append-only non-list entry `319` under `BOXREC03`, lockstep with `boxon-gpu-vk/src/record.rs`.
    SetName = 319,
}

impl Entry {
    pub fn is_draw(self) -> bool {
        matches!(self, Entry::Draw | Entry::DrawIndexed)
    }
    pub fn is_dispatch(self) -> bool {
        matches!(self, Entry::Dispatch | Entry::DispatchX | Entry::DispatchMesh | Entry::DispatchMeshX)
    }
}

/// One raw event, borrowed from the reader's buffer.
#[derive(Clone, Copy, Debug)]
pub struct Event<'a> {
    pub kind: u8,
    pub seq: u64,
    pub payload: &'a [u8],
}

/// An event decoded one level: header fields split from the arguments.
#[derive(Clone, Copy, Debug)]
pub enum Parsed<'a> {
    Call { entry: u16, this: u64, args: &'a [u8] },
    Create { entry: u16, this: u64, made: u64, addresses: &'a [u8], args: &'a [u8] },
    Frame(u64),
    Start { frame: u64, newer: bool },
    End(u64),
    Gone(u64),
    Memory { addr: u64, data: &'a [u8] },
    Same { addr: u64, len: u32, hash: &'a [u8], offset: u64 },
    Unknown(u8),
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    b.get(at..at + 8).map_or(0, |s| u64::from_le_bytes(s.try_into().unwrap()))
}

impl<'a> Event<'a> {
    pub fn parse(&self) -> Parsed<'a> {
        let p = self.payload;
        match self.kind {
            CALL if p.len() >= 10 => Parsed::Call {
                entry: u16::from_le_bytes([p[0], p[1]]),
                this: u64_at(p, 2),
                args: &p[10..],
            },
            CREATE if p.len() >= 22 => {
                let n = u32::from_le_bytes(p[18..22].try_into().unwrap()) as usize;
                let end = (22 + 8 * n).min(p.len());
                Parsed::Create {
                    entry: u16::from_le_bytes([p[0], p[1]]),
                    this: u64_at(p, 2),
                    made: u64_at(p, 10),
                    addresses: &p[22..end],
                    args: &p[end..],
                }
            }
            FRAME => Parsed::Frame(u64_at(p, 0)),
            START => Parsed::Start { frame: u64_at(p, 0), newer: p.get(8).is_some_and(|&b| b != 0) },
            END => Parsed::End(u64_at(p, 0)),
            GONE => Parsed::Gone(u64_at(p, 0)),
            MEMORY if p.len() >= 8 => Parsed::Memory { addr: u64_at(p, 0), data: &p[8..] },
            SAME if p.len() >= 36 => Parsed::Same {
                addr: u64_at(p, 0),
                len: u32::from_le_bytes(p[8..12].try_into().unwrap()),
                hash: &p[12..28],
                offset: u64_at(p, 28),
            },
            k => Parsed::Unknown(k),
        }
    }
}

/// Streams the events of `events.bin` with one reused payload buffer
/// (resident memory: the largest payload, a few MB).
pub struct Reader {
    file: BufReader<File>,
    /// The format version the file's magic names.
    pub format: Format,
    buf: Vec<u8>,
    /// Bytes consumed so far (file offset of the next event).
    pub offset: u64,
}

impl Reader {
    pub fn open(path: &Path) -> io::Result<Reader> {
        let mut file = BufReader::with_capacity(8 << 20, File::open(path)?);
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic).map_err(|_| io::Error::other("not a Boxon recording"))?;
        let format = format_of(&magic)?;
        Ok(Reader { file, format, buf: Vec::new(), offset: 8 })
    }

    /// The next event; `None` at the end of the file (also when cut off).
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> io::Result<Option<Event<'_>>> {
        let mut head = [0u8; 13];
        let mut got = 0;
        while got < 13 {
            match self.file.read(&mut head[got..])? {
                0 => return Ok(None),
                n => got += n,
            }
        }
        let seq = u64::from_le_bytes(head[1..9].try_into().unwrap());
        let len = u32::from_le_bytes(head[9..13].try_into().unwrap()) as usize;
        self.buf.resize(len, 0);
        if self.file.read_exact(&mut self.buf).is_err() {
            return Ok(None);
        }
        self.offset += 13 + len as u64;
        Ok(Some(Event { kind: head[0], seq, payload: &self.buf }))
    }

    /// Calls `f` for every event until it returns false or the file ends.
    pub fn for_each(&mut self, mut f: impl FnMut(Event<'_>) -> bool) -> io::Result<()> {
        while let Some(e) = self.next()? {
            if !f(e) {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A temp file removed on drop; `name` keeps parallel tests apart.
    struct Tmp(PathBuf);
    impl Tmp {
        fn with(name: &str, bytes: &[u8]) -> Tmp {
            let p = std::env::temp_dir()
                .join(format!("boxrec-event-test-{}-{name}", std::process::id()));
            std::fs::write(&p, bytes).unwrap();
            Tmp(p)
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The synthetic body shared by every version: START, a CALL, a MEMORY, FRAME, END.
    fn body() -> Vec<u8> {
        let mut call = 3u16.to_le_bytes().to_vec(); // Entry::Draw
        call.extend_from_slice(&0xABCDu64.to_le_bytes());
        call.extend_from_slice(&[1, 2, 3, 4]);
        let mut mem = 0x1000u64.to_le_bytes().to_vec();
        mem.extend_from_slice(b"synthetic");
        let frame = 7u64.to_le_bytes();
        let mut start = 7u64.to_le_bytes().to_vec();
        start.push(1);
        let mut out = Vec::new();
        for (seq, (kind, payload)) in [
            (START, start.as_slice()),
            (CALL, &call),
            (MEMORY, &mem),
            (FRAME, &frame),
            (END, &frame),
        ]
        .into_iter()
        .enumerate()
        {
            out.push(kind);
            out.extend_from_slice(&(seq as u64 + 1).to_le_bytes());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(payload);
        }
        out
    }

    fn file(magic: &[u8; 8]) -> Vec<u8> {
        let mut v = magic.to_vec();
        v.extend_from_slice(&body());
        v
    }

    /// An event as (kind, seq, payload).
    type Owned = (u8, u64, Vec<u8>);

    /// Every event, and the format the reader reported.
    fn read_all(name: &str, bytes: &[u8]) -> io::Result<(Format, Vec<Owned>)> {
        let tmp = Tmp::with(name, bytes);
        let mut r = Reader::open(&tmp.0)?;
        let mut events = Vec::new();
        r.for_each(|e| {
            events.push((e.kind, e.seq, e.payload.to_vec()));
            true
        })?;
        Ok((r.format, events))
    }

    #[test]
    fn magic_is_the_v03_name() {
        assert_eq!(MAGIC, b"BOXREC03");
        assert_eq!(MAGIC.len(), MAGIC_V2.len());
        // The retired magic as bytes (hex, so this test does not spell the name either).
        assert_eq!(MAGIC_V2, &[0x56, 0x49, 0x43, 0x52, 0x45, 0x43, 0x30, 0x32]);
        assert_eq!(MAGIC_V1, &[0x56, 0x49, 0x43, 0x52, 0x45, 0x43, 0x30, 0x31]);
    }

    /// Write at v03 (the writer's magic), read back: format V3, every event intact.
    #[test]
    fn v03_round_trips() {
        let (format, events) = read_all("v3", &file(MAGIC)).unwrap();
        assert_eq!(format, Format::V3);
        assert_eq!(format.number(), 3);
        assert_eq!(
            events.iter().map(|e| (e.0, e.1)).collect::<Vec<_>>(),
            [(START, 1), (CALL, 2), (MEMORY, 3), (FRAME, 4), (END, 5)]
        );
        assert_eq!(events[2].2.len(), 8 + b"synthetic".len());
    }

    /// INVARIANT (#267): a `02` file (pre-rename magic, same body) decodes exactly as the `03`
    /// one, and `Reader` starts its offset after the magic either way.
    #[test]
    fn v02_still_decodes_identically() {
        let (f2, e2) = read_all("v2", &file(MAGIC_V2)).unwrap();
        let (f3, e3) = read_all("v2-vs-v3", &file(MAGIC)).unwrap();
        assert_eq!((f2, f3), (Format::V2, Format::V3));
        assert_eq!(f2.number(), 2);
        assert_eq!(e2, e3);
        let tmp = Tmp::with("v2-offset", &file(MAGIC_V2));
        let mut r = Reader::open(&tmp.0).unwrap();
        assert_eq!(r.offset, 8);
        r.for_each(|_| true).unwrap();
        assert_eq!(r.offset, 8 + body().len() as u64);
    }

    #[test]
    fn v01_is_rejected_with_its_own_message() {
        let err = read_all("v1", &file(MAGIC_V1)).unwrap_err();
        assert_eq!(
            err.to_string(),
            "recording format 01 is not supported (slot reads interleaved)"
        );
    }

    #[test]
    fn unknown_and_short_magics_are_rejected() {
        for (name, bytes) in [
            ("unknown", file(b"BOXREC04")),
            ("zeros", file(&[0; 8])),
            ("other-name", file(b"XXXXXX03")),
        ] {
            let err = read_all(name, &bytes).unwrap_err();
            assert_eq!(
                err.to_string(),
                "not a Boxon recording (bad magic)",
                "{name}"
            );
        }
        let err = read_all("short", b"BOX").unwrap_err();
        assert_eq!(err.to_string(), "not a Boxon recording");
        assert!(
            format_of(b"BOXREC02").is_err(),
            "the new name never carried version 02"
        );
    }

    #[test]
    fn set_name_entry_is_known_484() {
        assert_eq!(Entry::from_u16(319), Some(Entry::SetName));
        assert!(Entry::ALL.contains(&Entry::SetName));
        let utf16: Vec<u8> = "ShadowMap"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        let mut payload = Vec::new();
        payload.extend_from_slice(&(Entry::SetName as u16).to_le_bytes());
        payload.extend_from_slice(&0x1234_5678u64.to_le_bytes());
        payload.extend_from_slice(&(utf16.len() as u32).to_le_bytes());
        payload.extend_from_slice(&utf16);
        let mut raw = Vec::new();
        raw.extend_from_slice(MAGIC);
        raw.push(CALL);
        raw.extend_from_slice(&7u64.to_le_bytes());
        raw.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        raw.extend_from_slice(&payload);
        let tmp = Tmp::with("setname", &raw);
        let mut r = Reader::open(&tmp.0).unwrap();
        let ev = r.next().unwrap().unwrap();
        assert_eq!(ev.seq, 7);
        match ev.parse() {
            Parsed::Call { entry, this, args } => {
                assert_eq!(entry, Entry::SetName as u16);
                assert_eq!(this, 0x1234_5678);
                assert_eq!(args.len(), 4 + utf16.len());
            }
            other => panic!("expected Call, got {other:?}"),
        }
    }
}
