//! `VKB_WATCH`: which op changes given bytes of title memory (per-op mode), with ranges that can be
//! armed while the title runs.
//!
//! `VKB_WATCH=<addr hex>:<len hex>[,...]` (may be empty), with `VKB_WATCH_BIND=1` ([`bind`]) and
//! `VKB_WATCH_ZERO=1` (`live.rs`): owner vkback (greenfield/main); reason: finding the op that
//! writes (or should write) a range, as for the mesh records in w18-w25 and the structure headers
//! of struct-writer; remove once per-draw diffs against the D3D12 path (rule 8) do this, or when
//! the world renders and nobody used them for a month.
//!
//! Arming during a run (struct-writer, 2026-11-28): title addresses differ from run to run, so a
//! range found in a run's own log has to be armed in that run. With `VKB_WATCH` set, the thread
//! `vkb-watch-arm` looks for `<VKB_LIVE_SHOT>.watch` five times a second, reads it, deletes it and
//! logs what it armed (rule 31: the file is read on that thread only; the renderer takes a lock
//! around a `Vec` in per-op frames and loads one atomic per present). Its lines:
//! - `<addr hex>:<len hex>` (several on a line with commas): the ranges watched from now on; a file
//!   with at least one range replaces the list, `clear` empties it;
//! - `frames <n>`: the next `n` frames run in per-op mode (every op submitted and waited for alone,
//!   as in a `<shot>.trace` frame, without the call trace), so the ranges are compared after every
//!   op of those frames;
//! - `#` comments and blank lines.
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

#[derive(Default)]
struct Ranges {
    /// (address, length) and the hash of its bytes when last looked at.
    list: Vec<(u64, u64, u64)>,
}

static RANGES: Mutex<Ranges> = Mutex::new(Ranges { list: Vec::new() });
/// Frames still to run in per-op mode ([`request_frames`]), and whether the last frame did.
static FRAMES: AtomicU32 = AtomicU32::new(0);
static PER_OP: AtomicBool = AtomicBool::new(false);

/// The ranges of one line of text: `<addr hex>:<len hex>[,...]`.
fn parse_ranges(text: &str) -> Vec<(u64, u64)> {
    text.split(',')
        .filter_map(|r| {
            let (a, l) = r.trim().split_once(':')?;
            Some((u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()?, u64::from_str_radix(l.trim_start_matches("0x"), 16).ok()?))
        })
        .collect()
}

/// What an arm file asks for: the ranges to watch from now on (`None`: unchanged) and frames in per-op mode.
fn parse_arm(text: &str) -> (Option<Vec<(u64, u64)>>, u32) {
    let (mut ranges, mut frames) = (None, 0);
    for line in text.lines().map(|l| l.split('#').next().unwrap_or("").trim()).filter(|l| !l.is_empty()) {
        if line == "clear" {
            ranges = Some(vec![]);
        } else if let Some(n) = line.strip_prefix("frames") {
            frames = n.trim().parse().unwrap_or(0);
        } else {
            let r = parse_ranges(line);
            if !r.is_empty() {
                ranges.get_or_insert_with(Vec::new).extend(r);
            }
        }
    }
    (ranges, frames)
}

fn set_ranges(r: &[(u64, u64)]) {
    let mut g = umem::lockwait::lock(&RANGES).unwrap_or_else(|e| e.into_inner());
    g.list = r.iter().map(|&(a, l)| (a, l, u64::MAX)).collect();
}

/// Reads `VKB_WATCH` once and starts the arming thread (the renderer's start; nothing without the variable).
pub(crate) fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let Ok(v) = crate::envc!("VKB_WATCH") else { return };
        set_ranges(&parse_ranges(v));
        let Ok(base) = crate::envc!("VKB_LIVE_SHOT") else { return };
        let path = std::path::PathBuf::from(base).with_extension("watch");
        let spawned = std::thread::Builder::new().name("vkb-watch-arm".into()).spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_millis(200));
            let Ok(text) = std::fs::read_to_string(&path) else { continue };
            let _ = std::fs::remove_file(&path);
            let (ranges, frames) = parse_arm(&text);
            if let Some(r) = &ranges {
                set_ranges(r);
            }
            if frames > 0 {
                request_frames(frames);
            }
            eprintln!("[watch] armed from {}: ranges {:x?}, per-op frames {frames}", path.display(), ranges);
        });
        if let Err(e) = spawned {
            eprintln!("[watch] the arming thread did not start: {e}");
        }
    });
}

/// The next `n` frames run in per-op mode (more if more are already asked for).
pub(crate) fn request_frames(n: u32) {
    FRAMES.fetch_max(n, Relaxed);
}

/// At a present: whether the renderer's per-op mode is to be set, and to what. `tracing`: a
/// `<shot>.trace` frame is running or starting, which sets the mode itself.
pub(crate) fn frame_mode(tracing: bool) -> Option<bool> {
    let want = FRAMES.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok();
    let was = PER_OP.swap(want, Relaxed);
    if tracing {
        return None;
    }
    (want || was).then_some(want)
}

/// Per-op mode: reports each watched range whose bytes an op changed (title memory, read through
/// `live::peek_small` in pieces of 32 KiB).
pub(crate) fn after_op(label: &str, pipeline: u64) {
    let mut g = umem::lockwait::lock(&RANGES).unwrap_or_else(|e| e.into_inner());
    for (a, l, last) in g.list.iter_mut() {
        let (a, l) = (*a, *l);
        let mut h = blake3::Hasher::new();
        let mut nz = 0usize;
        let mut off = 0;
        let mut buf = vec![0u8; 32768];
        let mut ok = true;
        while off < l {
            let n = (l - off).min(32768) as usize;
            if !crate::live::peek_small(a + off, &mut buf[..n]) {
                ok = false;
                break;
            }
            nz += buf[..n].iter().filter(|&&b| b != 0).count();
            h.update(&buf[..n]);
            off += n as u64;
        }
        let v = u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap());
        if !ok {
            eprintln!("[watch] {a:#x}: unreadable after {label}");
        } else if v != *last {
            let head: Vec<String> = buf[..l.min(64) as usize].chunks(4).map(|c| c.iter().rev().map(|b| format!("{b:02x}")).collect()).collect();
            eprintln!("[watch] {a:#x}+{l:#x} changed after {label} (pipeline {pipeline:#x}): {nz} non-zero bytes; first words {}", head.join(" "));
        }
        *last = v;
    }
}

/// A buffer view written over a watched range is reported (slot, SRV or UAV, range), with `VKB_WATCH_BIND=1`.
#[inline]
// reason: a diagnostic probe taking the raw buffer-view fields.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bind(index: u32, slot_addr: u64, srv: bool, base: u64, rsize: u64, first: u64, num: u64, stride: u32, pipeline: u64) {
    if crate::envc!("VKB_WATCH_BIND").is_err() {
        return;
    }
    let es = u64::from(stride.max(4));
    let (a0, a1) = (base + first * es, base + (first + num.max(1)) * es);
    let a1 = a1.min(base + rsize.max(1));
    let g = umem::lockwait::lock(&RANGES).unwrap_or_else(|e| e.into_inner());
    for &(a, l, _) in &g.list {
        if a0 < a + l && a < a1.max(a0 + 1) {
            eprintln!("[watch-bind] {} slot {index} ({slot_addr:#x}) view {a0:#x}..{a1:#x} (buffer {base:#x}+{rsize:#x}, stride {stride}) over {a:#x}, pipeline {pipeline:#x}", if srv { "SRV" } else { "UAV" });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_arm_file_names_ranges_and_frames() {
        let (r, f) = parse_arm("# header of 0xd6aacb500\nd6aacb500:40, 0xd7d9ac300:0x40\nframes 12\n\n");
        assert_eq!(r, Some(vec![(0xd6aacb500, 0x40), (0xd7d9ac300, 0x40)]));
        assert_eq!(f, 12);
        // Frames alone leave the ranges as they are; `clear` empties them.
        assert_eq!(parse_arm("frames 3"), (None, 3));
        assert_eq!(parse_arm("clear"), (Some(vec![]), 0));
        assert_eq!(parse_arm("nonsense\n12:zz"), (None, 0));
    }

    /// One test for the frame counter: the statics are shared.
    #[test]
    fn asked_frames_run_per_op_then_the_mode_goes_back() {
        assert_eq!(frame_mode(false), None);
        request_frames(2);
        request_frames(1);
        assert_eq!(frame_mode(false), Some(true));
        // A trace frame sets the mode itself; the count still runs down.
        assert_eq!(frame_mode(true), None);
        assert_eq!(frame_mode(false), Some(false));
        assert_eq!(frame_mode(false), None);
    }
}
