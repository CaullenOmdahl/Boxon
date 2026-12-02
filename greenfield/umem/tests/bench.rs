//! Timings (run with --nocapture, release build for meaningful CPU numbers).
mod common;
use common::*;
use std::time::Instant;
use umem::*;

fn us(t: Instant, n: u32) -> f64 { t.elapsed().as_secs_f64() * 1e6 / n as f64 }

#[test]
fn timings() {
    let h = harness(Config { chunk_size: 64 * MIB, ..small_cfg() });
    let w = window(1024 * MIB);
    for kind in Kind::ALL {
        println!("== {kind:?}");
        // commit cost: small (suballocated; first one also creates a chunk), medium, dedicated
        for (label, len, n) in [("64 KiB", 64 * KIB, 200u32), ("4 MiB", 4 * MIB, 40), ("64 MiB (dedicated)", 64 * MIB, 6)] {
            let t = Instant::now();
            let blocks: Vec<_> = (0..n).map(|i| h.mem.commit(kind, w + (i as u64 * len) as usize, len).unwrap()).collect();
            let c = us(t, n);
            let t = Instant::now();
            for b in &blocks { h.mem.decommit(b).unwrap(); }
            println!("  commit {label}: {c:.1} us, decommit {:.1} us", us(t, n));
        }
        // view cost
        let blk = h.mem.commit(kind, w, 64 * MIB).unwrap();
        if h.mem.supports_host_alias() {
            let n = 2000;
            let t = Instant::now();
            for i in 0..n { h.mem.view(&blk, (i % 1000) as u64 * 64 * KIB, 64 * KIB, w + 128 * MIB as usize).unwrap(); }
            println!("  view (re-point 64 KiB): {:.2} us", us(t, n));
        }
        // lookup cost
        let n = 5_000_000u32;
        let mut s = 0u64;
        let t = Instant::now();
        let mut a = w;
        for _ in 0..n {
            a = w + ((a.wrapping_mul(2654435761) >> 4) & (64 * MIB as usize - 1));
            s = s.wrapping_add(h.mem.gpu_address_of(a).unwrap().2);
        }
        std::hint::black_box(s);
        println!("  gpu_address_of: {:.1} ns single thread", t.elapsed().as_secs_f64() * 1e9 / n as f64);
        let t = Instant::now();
        std::thread::scope(|sc| for _ in 0..4 { sc.spawn(|| {
            let mut a = w; let mut s = 0u64;
            for _ in 0..n { a = w + ((a.wrapping_mul(2654435761) >> 4) & (64 * MIB as usize - 1)); s = s.wrapping_add(h.mem.gpu_address_of(a).unwrap().2); }
            std::hint::black_box(s);
        }); });
        println!("  gpu_address_of: {:.1} ns per lookup, 4 threads", t.elapsed().as_secs_f64() * 1e9 / (4.0 * n as f64));
        // CPU bandwidth
        let len = 16 * MIB as usize;
        unsafe {
            for pass in ["first touch", "again"] {
                let t = Instant::now();
                std::ptr::write_bytes(w as *mut u8, 0x5a, len);
                let wr_gbs = len as f64 / t.elapsed().as_secs_f64() / 1e9;
                let rlen = if kind == Kind::GttCached { len } else { 2 * MIB as usize }; // uncached reads are slow
                let words = std::slice::from_raw_parts(w as *const u64, rlen / 8);
                let t = Instant::now();
                let mut s = 0u64;
                for x in words { s = s.wrapping_add(*x); }
                std::hint::black_box(s);
                println!("  CPU ({pass}): write {wr_gbs:.2} GB/s, read {:.2} GB/s", rlen as f64 / t.elapsed().as_secs_f64() / 1e9);
            }
        }
        h.mem.decommit(&blk).unwrap();
    }
}
