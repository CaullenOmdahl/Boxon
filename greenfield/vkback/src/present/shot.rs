//! Screenshots of the frame as shown: the one screenshot path for F9 marks (hotkey.rs) and for the run
//! scripts' requests under `VKB_LIVE_SHOT=<base>`.
//!
//! Requests (read by the `vkback-shotreq` thread, never by the renderer):
//! - `<base>.req`: the next N frames shown, in a row, go to `<base>-K.ppm` (K counts on over the whole run).
//!   The file holds N (empty: 1); it is removed once the last of the N is written, so a script that waits
//!   for it to go finds every file there (picture-gate/gate-shots.sh, run2.sh SHOTS/LOAD_SHOT/MANUAL_SHOTS).
//! - `<base>.src`: the next title frame's source image (the title's present source, before the window
//!   scale) raw to `<base>-K.src.bin` plus `<base>-K.src.txt` (size, format, non-zero texels); removed when
//!   written. Reader: `<scratch>/pscale/offline.py` (offline downscale filters). Until fastshot (2026-11-29)
//!   every single shot and the last of every burst took it, 33 MB at 3840x2160, though nothing else read it.
//! - F9 marks come from hotkey.rs through `Window::mark_next` and go to `<base>-markN.png`.
//!
//! How (AGENTS.md rule 31: a screenshot costs the renderer under 1 ms): the presenter keeps a ring of
//! readback buffers in host-cached memory, made with the swapchain. A frame that is shot gets its
//! swapchain image copied into a free one inside its own present submission (present.rs), with a
//! TRANSFER -> HOST barrier. No fence is waited for: the next present that finds the blit's fence done
//! hands the copy to the `vkback-shot` thread, which converts it to RGB in memory and frees the buffer at
//! once; the `vkback-shotio` thread writes the files (PPM for requests: no compression, what gate.py and the
//! see/probe scripts read; PNG for marks). Up to three blits may be in flight in the presenter's frame ring
//! (present.rs), so shot K's buffer is free again before the next burst wrap; a frame that finds no free
//! buffer is not shot (the burst goes on at the next frame shown; said once per request with the count).
//! If the file thread falls behind, finished images are dropped and counted, never waited for.
//!
//! HDR10 (#217): an HDR10 swapchain holds ST.2084 PQ BT.2020 10-bit texels; the `vkback-shot` thread
//! decodes them ([`pq_to_rgb`]: PQ -> BT.709 relative to paper white -> the compositor's highlight clip ->
//! sRGB), so a shot is an ordinary sRGB image of what an SDR display would show, never raw PQ bytes
//! read as sRGB.
//!
//! Before (until 2026-11-29): each shot allocated a write-combined buffer, waited for the blit's fence on
//! the renderer, read 10-14 MB back through uncached memory and wrote the PPM (and the source dump) in
//! place: ~470 ms of renderer time per shot, an 8-shot burst ~9 s of stalled runtime (loudfail/runs/n2).
use crate::dev::Buf;
use ash::vk;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, OnceLock};

/// Readback buffers in the ring. Three match the 3-slot present frame ring so 3 in-flight frames
/// never starve screenshot readback buffers.
pub(super) const RING: usize = 3;

/// Finished images the file thread may hold before new ones are dropped (one 8-shot burst plus a mark;
/// ~11 MB each at 2520x1412).
const FILE_QUEUE: usize = 10;

/// How often `vkback-shotreq` looks for the request files.
const POLL: std::time::Duration = std::time::Duration::from_millis(50);

/// Frames still to shoot for the open `.req` (set by `vkback-shotreq`, taken by the presenter).
static WANT: AtomicU32 = AtomicU32::new(0);
/// A `.req` was taken and its last image is not written yet (the file is not looked at meanwhile).
static REQ_OPEN: AtomicBool = AtomicBool::new(false);
/// A `.src` was taken: the next title frame's source is dumped (cleared by the presenter when it records it).
static SRC_WANT: AtomicBool = AtomicBool::new(false);
/// A `.src` was taken and its dump is not written yet.
static SRC_OPEN: AtomicBool = AtomicBool::new(false);
/// The `.src` could not be served (no buffer): `vkback-shotreq` removes its file and closes it.
static SRC_DROP: AtomicBool = AtomicBool::new(false);
/// Shot numbers over the whole run (a new presenter, after a window change, does not start at 1 again).
static SHOTS: AtomicU32 = AtomicU32::new(0);
/// Frames of an open request not shot because no ring buffer was free (the burst was not in a row there).
static LATE: AtomicU64 = AtomicU64::new(0);

/// A host-cached readback buffer. Freed when the last holder lets go: the presenter's ring, a recorded
/// copy, or the converter thread (so a swapchain change never frees one the converter still reads).
pub(super) struct ReadBuf {
    pub buf: Buf,
    dev: ash::Device,
    /// Lent to a copy or the converter; the presenter records no copy into it meanwhile.
    busy: AtomicBool,
}
// SAFETY: the mapped pointer is read only by the converter while `busy` (no copy is recorded into it then).
unsafe impl Send for ReadBuf {}
unsafe impl Sync for ReadBuf {}

impl Drop for ReadBuf {
    fn drop(&mut self) {
        // No submission uses it any more: a recorded copy holds an Arc until its fence was seen done.
        unsafe {
            self.dev.destroy_buffer(self.buf.buf, None);
            self.dev.free_memory(self.buf.mem, None);
        }
    }
}

impl ReadBuf {
    pub(super) fn new(d: &crate::dev::Dev, size: u64) -> Result<Arc<ReadBuf>, String> {
        let buf = d.buffer_readback(size, vk::BufferUsageFlags::TRANSFER_DST)?;
        Ok(Arc::new(ReadBuf { buf, dev: d.dev.clone(), busy: false.into() }))
    }

    pub(super) fn free_for(&self, bytes: u64) -> bool {
        self.buf.size >= bytes && !self.busy.load(Acquire)
    }

    /// Lent to a copy recorded now (until the converter has read it).
    pub(super) fn lend(&self) {
        self.busy.store(true, Release);
    }

    /// The copy was not recorded after all.
    pub(super) fn unlend(&self) {
        self.busy.store(false, Release);
    }
}

/// A file to make from a shot.
pub(super) enum Out {
    /// `.req` shot `k`; `last`: the request's last frame (its file is removed once this one is written).
    Ppm { k: u32, path: PathBuf, last: bool },
    /// F9 mark `n`.
    Png { n: u32, path: PathBuf },
}

/// The source image of a frame (`.src`): raw texels.
pub(super) struct Src {
    pub buf: Arc<ReadBuf>,
    pub w: u32,
    pub h: u32,
    pub texel: u64,
    pub fmt: vk::Format,
    pub path: PathBuf,
    pub req: PathBuf,
}

/// A copy recorded in a present submission: `w` x `h` texels of 4 bytes (BGRA when `bgra`; PQ 10-bit
/// when `pq` is set: (red in the high bits, i.e. `A2R10G10B10`; paper white nits), #217) in `buf`.
pub(super) struct Taken {
    pub buf: Option<Arc<ReadBuf>>,
    pub w: u32,
    pub h: u32,
    pub bgra: bool,
    pub pq: Option<(bool, f32)>,
    pub outs: Vec<Out>,
    pub src: Option<Src>,
    /// The `.req` path (removed after the request's last image).
    pub req: Option<PathBuf>,
    /// The shown frame's number, for the log lines.
    pub shown: u64,
    /// Renderer time this shot took (choose buffers, record the copies), in µs: in the shot's line.
    pub cost_us: f64,
}

/// Bytes per texel of a present source format (for the source dump).
pub(super) fn texel(fmt: vk::Format) -> u64 {
    match fmt {
        vk::Format::R32G32B32A32_SFLOAT | vk::Format::R32G32B32A32_UINT => 16,
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R16G16B16A16_UNORM | vk::Format::R16G16B16A16_UINT => 8,
        vk::Format::A8_UNORM_KHR | vk::Format::R8_UNORM | vk::Format::R8_UINT => 1,
        vk::Format::R16_SFLOAT | vk::Format::R16_UNORM | vk::Format::R8G8_UNORM => 2,
        _ => 4,
    }
}

/// The base path (`VKB_LIVE_SHOT`), and the request thread started on first use.
pub(super) fn base() -> Option<&'static Path> {
    static BASE: OnceLock<Option<PathBuf>> = OnceLock::new();
    BASE.get_or_init(|| {
        let b = std::env::var_os("VKB_LIVE_SHOT").map(PathBuf::from)?;
        let r = b.clone();
        let started = std::thread::Builder::new().name("vkback-shotreq".into()).spawn(move || poll(&r));
        if let Err(e) = started {
            log(&format!("vkback shot: ERROR the request thread could not start ({e}); no .req/.src shots this run"));
        }
        Some(b)
    })
    .as_deref()
}

/// `vkback-shotreq`: takes `<base>.req` and `<base>.src` into the atomics above. A stat per file per
/// 50 ms; reads a file only when it appears.
fn poll(base: &Path) {
    let req = base.with_extension("req");
    let src = base.with_extension("src");
    loop {
        if !REQ_OPEN.load(Acquire) && req.exists() {
            let n = match std::fs::read_to_string(&req) {
                Ok(s) if s.trim().is_empty() => 1,
                Ok(s) => match s.trim().parse::<u32>() {
                    Ok(n) if n > 0 => n,
                    _ => {
                        log(&format!("vkback shot: ERROR {} holds {:?}, not a frame count; one frame shot", req.display(), s.trim()));
                        1
                    }
                },
                // Gone between the stat and the read (the script took it back): nothing asked.
                Err(_) => 0,
            };
            if n > 0 {
                REQ_OPEN.store(true, Release);
                WANT.store(n, Release);
            }
        }
        if SRC_DROP.swap(false, AcqRel) {
            close_src(&src);
        }
        if !SRC_OPEN.load(Acquire) && src.exists() {
            SRC_OPEN.store(true, Release);
            SRC_WANT.store(true, Release);
        }
        std::thread::sleep(POLL);
    }
}

/// At a frame shown (presenter, renderer thread): whether this frame is shot for an open `.req`. An atomic.
pub(super) fn want_req() -> bool {
    WANT.load(Acquire) > 0
}

/// The presenter shoots this frame for the open `.req`: its shot number, and whether it is the last.
pub(super) fn take_req() -> (u32, bool) {
    let left = WANT.fetch_sub(1, AcqRel) - 1;
    (SHOTS.fetch_add(1, Relaxed) + 1, left == 0)
}

/// A frame of an open request found no free buffer: counted, said for the first of each request.
pub(super) fn late(log: &mut dyn FnMut(&str)) {
    let n = LATE.fetch_add(1, Relaxed) + 1;
    if n == 1 || n.is_multiple_of(8) {
        log(&format!("vkback shot: ERROR a requested frame found no free readback buffer and was not shot (the burst goes on at the next frame shown, so it is not in a row there; {n} so far)"));
    }
}

/// The presenter records a source dump for this frame: clears the request (its file goes when written).
pub(super) fn take_src() -> bool {
    SRC_WANT.swap(false, AcqRel)
}

/// The next shot number for a source dump made without a `.req` shot on the same frame.
pub(super) fn next_number() -> u32 {
    SHOTS.fetch_add(1, Relaxed) + 1
}

/// No buffer for the source dump: the request is dropped (its file removed by `vkback-shotreq`).
pub(super) fn src_failed() {
    SRC_DROP.store(true, Release);
}

/// Hands a copy whose fence was seen done to `vkback-shot` (a channel send: the presenter never waits).
pub(super) fn done(t: Taken) {
    static TX: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Taken>>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Taken>();
        let (ftx, frx) = std::sync::mpsc::sync_channel::<File>(FILE_QUEUE);
        let io = std::thread::Builder::new().name("vkback-shotio".into()).spawn(move || write_files(frx));
        let cv = std::thread::Builder::new().name("vkback-shot".into()).spawn(move || convert(rx, ftx));
        (io.is_ok() && cv.is_ok()).then(|| Mutex::new(tx))
    });
    match tx {
        Some(tx) => {
            if let Err(e) = tx.lock().unwrap_or_else(|p| p.into_inner()).send(t) {
                give_up(e.0, "the converter thread is gone");
            }
        }
        None => give_up(t, "the writer threads could not start"),
    }
}

/// A shot that is not written: buffers released, requests closed (so scripts do not wait for it), said.
fn give_up(t: Taken, why: &str) {
    if let Some(b) = &t.buf {
        b.busy.store(false, Release);
    }
    for o in &t.outs {
        match o {
            Out::Ppm { k, last, .. } => {
                log(&format!("vkback shot {k}: ERROR not written ({why})"));
                if *last {
                    close_req(t.req.as_deref());
                }
            }
            Out::Png { n, .. } => log(&format!("vkback mark {n}: ERROR screenshot not written ({why})")),
        }
    }
    if let Some(s) = t.src {
        s.buf.busy.store(false, Release);
        log(&format!("vkback shot: ERROR source dump {} not written ({why})", s.path.display()));
        close_src(&s.req);
    }
}

fn close_req(req: Option<&Path>) {
    if let Some(r) = req {
        let _ = std::fs::remove_file(r);
    }
    REQ_OPEN.store(false, Release);
}

fn close_src(req: &Path) {
    let _ = std::fs::remove_file(req);
    SRC_OPEN.store(false, Release);
}

/// One file job for `vkback-shotio`.
enum File {
    Shot { rgb: Arc<Vec<u8>>, w: u32, h: u32, out: Out, req: Option<PathBuf>, shown: u64, cost_us: f64, conv_ms: f64 },
    Src { raw: Vec<u8>, txt: String, path: PathBuf, req: PathBuf },
}

/// `vkback-shot`: RGB (or raw texels) out of the readback buffer into memory, the buffer released, the
/// files handed on (dropped and counted when the file thread is full).
fn convert(rx: Receiver<Taken>, tx: SyncSender<File>) {
    let mut dropped = 0u64;
    while let Ok(t) = rx.recv() {
        let t0 = std::time::Instant::now();
        let rgb = t.buf.as_ref().map(|b| {
            let n = (t.w as usize) * (t.h as usize);
            // SAFETY: the copy wrote `w * h * 4` bytes (checked when it was recorded), its fence is done and the
            // presenter records nothing into the buffer while `busy`.
            let px = unsafe { std::slice::from_raw_parts(b.buf.ptr, n * 4) };
            let rgb = match t.pq {
                Some((red_high, paper_white)) => pq_to_rgb(px, red_high, paper_white),
                None => to_rgb(px, t.bgra),
            };
            b.busy.store(false, Release);
            Arc::new(rgb)
        });
        drop(t.buf);
        let conv_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut jobs = vec![];
        if let Some(rgb) = rgb {
            for out in t.outs {
                jobs.push(File::Shot { rgb: rgb.clone(), w: t.w, h: t.h, out, req: t.req.clone(), shown: t.shown, cost_us: t.cost_us, conv_ms });
            }
        }
        if let Some(s) = t.src {
            let bytes = (u64::from(s.w) * u64::from(s.h) * s.texel) as usize;
            // SAFETY: as above, for the source copy.
            let raw = unsafe { std::slice::from_raw_parts(s.buf.buf.ptr, bytes) }.to_vec();
            s.buf.busy.store(false, Release);
            let nonzero = raw.chunks_exact(s.texel as usize).filter(|t| t.iter().any(|&x| x != 0)).count();
            let mut distinct = std::collections::HashSet::new();
            for t in raw.chunks_exact(s.texel as usize).step_by(97) {
                if distinct.len() < 64 {
                    distinct.insert(t.to_vec());
                }
            }
            let txt = format!("source {}x{} {:?} texel {} B: {nonzero} of {} texels non-zero, {} distinct values in a sample\n", s.w, s.h, s.fmt, s.texel, u64::from(s.w) * u64::from(s.h), distinct.len());
            jobs.push(File::Src { raw, txt, path: s.path, req: s.req });
        }
        for j in jobs {
            if let Err(TrySendError::Full(j) | TrySendError::Disconnected(j)) = tx.try_send(j) {
                dropped += 1;
                match j {
                    File::Shot { out: Out::Ppm { k, last, .. }, req, .. } => {
                        log(&format!("vkback shot {k}: ERROR dropped, the file thread is {FILE_QUEUE} images behind ({dropped} dropped so far)"));
                        if last {
                            close_req(req.as_deref());
                        }
                    }
                    File::Shot { out: Out::Png { n, .. }, .. } => log(&format!("vkback mark {n}: ERROR screenshot dropped, the file thread is behind ({dropped} dropped so far)")),
                    File::Src { path, req, .. } => {
                        log(&format!("vkback shot: ERROR source dump {} dropped, the file thread is behind", path.display()));
                        close_src(&req);
                    }
                }
            }
        }
    }
}

/// HDR10 swapchain texels (`A2B10G10R10`, or `A2R10G10B10` when `red_high`) holding PQ BT.2020 code
/// values to packed sRGB RGB8: decoded to nits, to BT.709 relative to `paper_white` nits, clipped
/// as the compositor does for an SDR swapchain (`compose::sdr_from_absolute`), sRGB-encoded (#217).
pub(super) fn pq_to_rgb(px: &[u8], red_high: bool, paper_white: f32) -> Vec<u8> {
    let lut: Vec<f32> = (0..1024)
        .map(|c| crate::hdr::pq::eotf(c as f32 / 1023.0))
        .collect();
    let enc = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        let e = if v > 0.003_130_8 {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        } else {
            v * 12.92
        };
        (e * 255.0 + 0.5) as u8
    };
    let mut rgb = Vec::with_capacity(px.len() / 4 * 3);
    for q in px.as_chunks::<4>().0.iter() {
        let w = u32::from_le_bytes(*q);
        let (lo, mid, hi) = (
            lut[(w & 1023) as usize],
            lut[((w >> 10) & 1023) as usize],
            lut[((w >> 20) & 1023) as usize],
        );
        let c = if red_high {
            [hi, mid, lo]
        } else {
            [lo, mid, hi]
        };
        let s = super::compose::sdr_from_absolute(c, paper_white);
        rgb.extend_from_slice(&s.map(enc));
    }
    rgb
}

/// 4-byte texels to packed RGB (swapping B and R when `bgra`).
fn to_rgb(px: &[u8], bgra: bool) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(px.len() / 4 * 3);
    for q in px.as_chunks::<4>().0.iter() {
        if bgra {
            rgb.extend_from_slice(&[q[2], q[1], q[0]]);
        } else {
            rgb.extend_from_slice(&q[..3]);
        }
    }
    rgb
}

/// `vkback-shotio`: writes the files, removes a request's file after its last image.
fn write_files(rx: Receiver<File>) {
    while let Ok(f) = rx.recv() {
        let t0 = std::time::Instant::now();
        match f {
            File::Shot { rgb, w, h, out: Out::Ppm { k, path, last }, req, shown, cost_us, conv_ms } => {
                let r = write_ppm(&path, &rgb, w, h);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                match r {
                    Ok(()) => log(&format!("vkback shot {k}: shown frame {shown} -> {} (renderer {cost_us:.0} us; convert {conv_ms:.1} ms vkback-shot, write {ms:.1} ms vkback-shotio)", path.display())),
                    Err(e) => log(&format!("vkback shot {k}: ERROR {} not written: {e}", path.display())),
                }
                if last {
                    close_req(req.as_deref());
                }
            }
            File::Shot { rgb, w, h, out: Out::Png { n, path }, cost_us, .. } => match write_png(&path, &rgb, w, h) {
                Ok(()) => log(&format!("vkback mark {n}: screenshot {} written (renderer {cost_us:.0} us; {} ms, vkback-shotio thread)", path.display(), t0.elapsed().as_millis())),
                Err(e) => log(&format!("vkback mark {n}: ERROR screenshot {} not written: {e}", path.display())),
            },
            File::Src { raw, txt, path, req } => {
                let txt_path = path.with_extension("txt");
                let r = std::fs::write(&path, &raw).and_then(|_| std::fs::write(&txt_path, &txt));
                match r {
                    Ok(()) => log(&format!("vkback shot: source dump -> {} ({} ms, vkback-shotio): {}", path.display(), t0.elapsed().as_millis(), txt.trim())),
                    Err(e) => log(&format!("vkback shot: ERROR source dump {} not written: {e}", path.display())),
                }
                close_src(&req);
            }
        }
    }
}

fn write_ppm(path: &Path, rgb: &[u8], w: u32, h: u32) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(path)?);
    write!(f, "P6\n{w} {h}\n255\n")?;
    f.write_all(rgb)?;
    f.flush()
}

fn write_png(path: &Path, rgb: &[u8], w: u32, h: u32) -> Result<(), String> {
    let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), w, h);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.set_compression(png::Compression::Fast);
    let mut w = e.write_header().map_err(|e| e.to_string())?;
    w.write_image_data(rgb).map_err(|e| e.to_string())
}

fn log(s: &str) {
    crate::hotkey::log(s);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bgra_and_rgba_become_rgb() {
        assert_eq!(to_rgb(&[1, 2, 3, 4, 5, 6, 7, 8], true), [3, 2, 1, 7, 6, 5]);
        assert_eq!(to_rgb(&[1, 2, 3, 4, 5, 6, 7, 8], false), [1, 2, 3, 5, 6, 7]);
    }

    /// #217: PQ paper white decodes to sRGB white, black to black, and the channel order follows the
    /// format; brighter-than-paper-white highlights stay at most white.
    #[test]
    fn hdr10_shots_are_decoded_to_srgb() {
        let code = |nits: f32| {
            (crate::hdr::pq::oetf(nits / crate::hdr::PQ_MAX_NITS) * 1023.0).round() as u32
        };
        let pack =
            |lo: u32, mid: u32, hi: u32| (3u32 << 30 | hi << 20 | mid << 10 | lo).to_le_bytes();
        let white = code(203.0);
        let px: Vec<u8> = [
            pack(white, white, white),
            pack(0, 0, 0),
            pack(code(203.0), 0, 0),
            pack(code(4000.0), code(4000.0), code(4000.0)),
        ]
        .concat();
        let rgb = pq_to_rgb(&px, false, 203.0);
        assert!(
            rgb[..3].iter().all(|&v| v >= 253),
            "paper white is white: {:?}",
            &rgb[..3]
        );
        assert_eq!(&rgb[3..6], &[0, 0, 0]);
        // A2B10G10R10: red in the low bits -> a red-dominant pixel; A2R10G10B10 swaps it to blue.
        assert!(rgb[6] > rgb[7] && rgb[6] > rgb[8], "{:?}", &rgb[6..9]);
        let swapped = pq_to_rgb(&px, true, 203.0);
        assert!(swapped[8] > swapped[6], "{:?}", &swapped[6..9]);
        assert!(rgb[9..12].iter().all(|&v| v == 255), "{:?}", &rgb[9..12]);
    }

    #[test]
    fn ppm_is_the_old_byte_layout() {
        let dir = std::env::temp_dir().join(format!("vkback-shot-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("s.ppm");
        write_ppm(&p, &[3, 2, 1, 7, 6, 5], 2, 1).unwrap();
        // present.rs before fastshot: "P6\n{w} {h}\n255\n" then R, G, B per texel from BGRA.
        assert_eq!(std::fs::read(&p).unwrap(), b"P6\n2 1\n255\n\x03\x02\x01\x07\x06\x05");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_burst_counts_down_to_its_last_frame() {
        WANT.store(3, Release);
        let a = take_req();
        let b = take_req();
        let c = take_req();
        assert!(!a.1 && !b.1 && c.1);
        assert_eq!((b.0, c.0), (a.0 + 1, a.0 + 2));
        assert!(!want_req());
    }
}
