//! Decodes every CALL and CREATE of a capture and counts what did not
//! decode cleanly (unknown entries, truncated or leftover arguments).
use std::collections::BTreeMap;
use std::path::PathBuf;
use vicrec::event::{Parsed, Reader};

fn main() {
    let folder = PathBuf::from(std::env::args().nth(1).expect("usage: frame-decode <capture>"));
    let mut r = Reader::open(&folder.join("events.bin")).unwrap();
    let mut calls = 0u64;
    let mut creates = 0u64;
    let mut bad: BTreeMap<String, u64> = BTreeMap::new();
    let mut leftover: BTreeMap<String, u64> = BTreeMap::new();
    let mut lens: BTreeMap<String, BTreeMap<usize, u64>> = BTreeMap::new();
    r.for_each(|e| {
        match e.parse() {
            Parsed::Call { entry, this, args } => {
                calls += 1;
                match frame::decode::decode_call(entry, this, args) {
                    Ok(c) => {
                        if c.leftover > 0 {
                            *leftover.entry(format!("{:?}", c.entry)).or_default() += 1;
                        }
                    }
                    Err(err) => *bad.entry(format!("{err:?}")).or_default() += 1,
                }
            }
            Parsed::Create { entry, this, made, addresses, args } => {
                creates += 1;
                match frame::decode::decode_create(entry, this, made, addresses, args) {
                    Ok(c) => {
                        if c.leftover > 0 {
                            *leftover.entry(format!("{:?}", c.entry)).or_default() += 1;
                        }
                        let mut note = |k: &str, n: usize| *lens.entry(k.into()).or_default().entry(n).or_default() += 1;
                        use frame::decode::Create::*;
                        match &c.create {
                            DescriptorHeap { desc } => note("heapdesc", desc.map_or(0, |d| d.len())),
                            Heap { desc } => note("heap", desc.map_or(0, |d| d.len())),
                            Queue { desc, .. } => note("queue", desc.map_or(0, |d| d.len())),
                            Committed { heap, .. } => note("committed.heap", heap.map_or(0, |d| d.len())),
                            AtAddress { desc, .. } => note("ataddr.desc", desc.is_some() as usize),
                            _ => {}
                        }
                    }
                    Err(err) => *bad.entry(format!("{err:?}")).or_default() += 1,
                }
            }
            _ => {}
        }
        true
    })
    .unwrap();
    println!("calls {calls} creates {creates}");
    println!("errors: {bad:?}");
    println!("leftover: {leftover:?}");
    println!("lens: {lens:?}");
}
