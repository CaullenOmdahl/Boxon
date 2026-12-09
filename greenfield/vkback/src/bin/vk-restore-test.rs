//! Standalone CLI helper (`vk-restore-test <scan_dir> <hex_addr> <len>`) that
//! benchmarks restoring one title memory range via `frame::memrestore::restore_ranges`.

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let scan = frame::scan::Scan::open(std::path::Path::new(&a[1])).unwrap();
    let addr = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let len: u64 = a[3].parse().unwrap();
    let t = std::time::Instant::now();
    let m = frame::memrestore::restore_ranges(&scan, &[(addr, len)], u64::MAX).unwrap();
    println!("restored {} KiB in {:.1}s", m.resident_bytes() >> 10, t.elapsed().as_secs_f64());
}
