//! Runs against the real capture when present (read-only).
use std::path::PathBuf;
use vicrec::event::{self, Parsed, Reader};

fn folder() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("HOME")?).join(".local/share/boxon/captures/rec5-v2");
    p.join("events.bin").exists().then_some(p)
}

#[test]
fn counts_match_the_route_note() {
    let Some(f) = folder() else { return };
    let mut r = Reader::open(&f.join("events.bin")).unwrap();
    let (mut calls, mut creates, mut mem, mut same, mut frames, mut starts) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    r.for_each(|e| {
        match e.parse() {
            Parsed::Call { entry, .. } => {
                calls += 1;
                assert!(event::Entry::from_u16(entry).is_some(), "unknown entry {entry}");
            }
            Parsed::Create { .. } => creates += 1,
            Parsed::Memory { .. } => mem += 1,
            Parsed::Same { .. } => same += 1,
            Parsed::Frame(_) => frames += 1,
            Parsed::Start { .. } => starts += 1,
            _ => {}
        }
        true
    })
    .unwrap();
    eprintln!("calls {calls} creates {creates} memory {mem} same {same} frames {frames}");
    assert_eq!(starts, 1);
    assert_eq!(frames, 3);
    assert!((200_000..215_000).contains(&calls));
    assert!((90_000..105_000).contains(&creates));
    assert!((1_500_000..1_700_000).contains(&mem));
}

#[test]
fn restore_small_pieces() {
    let Some(f) = folder() else { return };
    let mut m = vicrec::memfile::MemReader::open(&f.join("memory.bin")).unwrap();
    let mut b = Vec::new();
    let mut n = 0;
    while let Some(at) = m.next_block(&mut b).unwrap() {
        assert!(at != 0 && !b.is_empty() && b.len() <= 65536);
        n += 1;
        if n == 2000 {
            break;
        }
    }
}
