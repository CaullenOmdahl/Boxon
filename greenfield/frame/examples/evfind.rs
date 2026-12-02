use vicrec::event::{Parsed, Reader};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let scan = frame::scan::Scan::open(std::path::Path::new(&a[1])).unwrap();
    let lo = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let hi = lo + a[3].parse::<u64>().unwrap();
    println!("window start seq {}, presents {:?}", scan.window_start_seq, scan.presents.iter().map(|p| p.seq).collect::<Vec<_>>());
    let mut r = Reader::open(&scan.folder.join("events.bin")).unwrap();
    let (mut n, mut bytes) = (0u64, 0u64);
    r.for_each(|e| {
        match e.parse() {
            Parsed::Memory { addr, data } => if addr < hi && addr + data.len() as u64 > lo { n += 1; bytes += data.len() as u64; if n <= 12 { println!("MEMORY seq {} addr {addr:#x} len {}", e.seq, data.len()); } },
            Parsed::Same { addr, len, .. } => if addr < hi && addr + u64::from(len) > lo { n += 1; bytes += u64::from(len); if n <= 12 { println!("SAME seq {} addr {addr:#x} len {len}", e.seq); } },
            _ => {}
        }
        true
    }).unwrap();
    println!("{n} events, {bytes} bytes overlap");
}
