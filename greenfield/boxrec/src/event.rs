//! `events.bin`: the magic `VICREC02`, then events: kind (u8), sequence
//! (u64, one order over all threads), payload length (u32), payload.
//! Little-endian. Copied from `record.rs` (kinds, `Entry`, `each_event`).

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

// INVARIANT (#267): the capture file's magic is an on-disk format identifier, kept as it is so
// existing capture folders still decode, and equal in `boxon-gpu-vk/src/record.rs` (writer) and
// `boxrec/src/event.rs` (reader). Change it only together with a format bump (wiki `U-TBD(#267)`).
pub const MAGIC: &[u8; 8] = b"VICREC02";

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
    buf: Vec<u8>,
    /// Bytes consumed so far (file offset of the next event).
    pub offset: u64,
}

impl Reader {
    pub fn open(path: &Path) -> io::Result<Reader> {
        let mut file = BufReader::with_capacity(8 << 20, File::open(path)?);
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic).map_err(|_| io::Error::other("not a Boxon recording"))?;
        if &magic == b"VICREC01" {
            return Err(io::Error::other("recording format 01 is not supported (slot reads interleaved)"));
        }
        if &magic != MAGIC {
            return Err(io::Error::other("not a Boxon recording (bad magic)"));
        }
        Ok(Reader { file, buf: Vec::new(), offset: 8 })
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
