//! Windows test program: loads umem.dll (our PE stub), which loads the unix library (umem + Vulkan)
//! into the Wine process, and drives it the way the title's memory calls would.
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

include!("../../../codes.rs");

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(n: *const u8) -> *mut c_void;
    fn GetProcAddress(m: *mut c_void, n: *const u8) -> *mut c_void;
    fn VirtualAlloc(a: *mut c_void, n: usize, t: u32, p: u32) -> *mut c_void;
    fn VirtualFree(a: *mut c_void, n: usize, t: u32) -> i32;
    fn VirtualQuery(a: *const c_void, m: *mut Mbi, n: usize) -> usize;
    fn CreateThread(sa: *mut c_void, st: usize, f: extern "system" fn(*mut c_void) -> u32, p: *mut c_void, fl: u32, id: *mut u32) -> *mut c_void;
    fn WaitForSingleObject(h: *mut c_void, ms: u32) -> u32;
    fn GetCurrentThreadId() -> u32;
}
#[repr(C)]
#[derive(Default)]
struct Mbi { base: usize, alloc_base: usize, alloc_protect: u32, partition: u16, _p: u16, size: usize, state: u32, protect: u32, typ: u32, _p2: u32 }

static CALL: AtomicU64 = AtomicU64::new(0);
static FAILS: AtomicU32 = AtomicU32::new(0);
static BIAS: AtomicU64 = AtomicU64::new(0);
static SPARSE: AtomicU32 = AtomicU32::new(0);
/// Expected device address of `title` whose plain-mode address is `plain`.
fn expect_da(title: u64, plain: u64) -> u64 { if SPARSE.load(Ordering::Relaxed) != 0 { title + BIAS.load(Ordering::Relaxed) } else { plain } }

fn ok(label: &str, v: bool) {
    println!("{:<78} {}", label, if v { "OK" } else { "FAIL" });
    if !v { FAILS.fetch_add(1, Ordering::SeqCst); }
}

fn call(op: u32, a: &[u64]) -> Call {
    let mut c = Call::default();
    c.a[..a.len()].copy_from_slice(a);
    unsafe {
        let f: unsafe extern "C" fn(u32, *mut Call) -> i32 = std::mem::transmute(CALL.load(Ordering::Relaxed) as usize);
        let st = f(op, &mut c);
        if st != 0 { c.ret = -0x1000_0000 - st as i64; }
    }
    c
}

fn alloc(len: usize) -> usize {
    let p = unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x3000, 4) };
    assert!(!p.is_null() && (p as usize).is_multiple_of(65536));
    p as usize
}
fn free(a: usize) { unsafe { VirtualFree(a as *mut c_void, 0, 0x8000) }; }
unsafe fn rd(a: usize) -> u32 { std::ptr::read_volatile(a as *const u32) }
unsafe fn wr(a: usize, v: u32) { std::ptr::write_volatile(a as *mut u32, v) }
fn last_error() -> String {
    let mut buf = [0u8; 256];
    call(OP_LAST_ERROR, &[buf.as_mut_ptr() as u64, 256]);
    String::from_utf8_lossy(&buf[..buf.iter().position(|&b| b == 0).unwrap_or(0)]).into()
}

const KIB: u64 = 1024;
const MIB: u64 = 1 << 20;

extern "system" fn worker(p: *mut c_void) -> u32 {
    let id = p as usize;
    let mut bad = 0;
    let me = call(OP_HELLO, &[]);
    if me.o[1] == 0 { bad += 1; }
    for i in 0..25u32 {
        let (a, b, c) = (alloc(MIB as usize), alloc(MIB as usize), alloc(MIB as usize));
        let ba = call(OP_COMMIT, &[1, a as u64, MIB, 2]);
        let bb = call(OP_COMMIT_ATTR, &[0x2404, b as u64, MIB, 2]);
        if ba.ret != 0 || bb.ret != 0 { println!("  thread {id}: commit failed {} {}: {}", ba.ret, bb.ret, last_error()); bad += 1; free(a); free(b); free(c); continue; }
        unsafe {
            for k in 0..16384usize { wr(a + k * 4, (id as u32) << 24 | i << 16 | k as u32); }
            let g = call(OP_GPU_COPY, &[a as u64, b as u64, 64 * KIB]);
            if g.ret != 0 { println!("  thread {id}: gpu copy failed {}: {}", g.ret, last_error()); bad += 1; }
            for k in [0usize, 1, 777, 16383] { if rd(b + k * 4) != ((id as u32) << 24 | i << 16 | k as u32) { bad += 1; } }
            let v = call(OP_VIEW, &[ba.o[0], 64 * KIB, 64 * KIB, c as u64]);
            if v.ret != 0 || rd(c) != rd(a + 64 * 1024) { bad += 1; }
            let l = call(OP_LOCATE, &[c as u64 + 4096]);
            if l.ret != 0 || l.o[2] != expect_da(c as u64 + 4096, ba.o[2] + 64 * KIB + 4096) { bad += 1; }
        }
        if call(OP_DECOMMIT, &[ba.o[0]]).ret != 0 { bad += 1; }
        if call(OP_DECOMMIT, &[bb.o[0]]).ret != 0 { bad += 1; }
        free(a); free(b); free(c);
    }
    // report: thread id of the Linux thread this Windows thread runs on
    println!("  thread {id}: windows tid {}, linux tid {}, bad {bad}", unsafe { GetCurrentThreadId() }, me.o[1]);
    if bad != 0 { FAILS.fetch_add(bad, Ordering::SeqCst); }
    0
}

fn main() {
    unsafe {
        let dll = LoadLibraryA(c"umem.dll".as_ptr().cast());
        ok("LoadLibrary(umem.dll)", !dll.is_null());
        if dll.is_null() { return; }
        let init_so: unsafe extern "C" fn(*const u8) -> i32 = std::mem::transmute(GetProcAddress(dll, c"umem_init".as_ptr().cast()));
        CALL.store(GetProcAddress(dll, c"umem_call".as_ptr().cast()) as u64, Ordering::Relaxed);
        let so = std::env::var("UMEM_UNIX_SO").unwrap_or("/tmp/libumem_unix.so".into());
        let st = init_so(format!("{so}\0").as_ptr());
        ok(&format!("unix library loaded ({st:#x})"), st == 0);
        if st != 0 { return; }
        let h = call(OP_HELLO, &[]);
        println!("main thread: windows tid {}, linux pid {} tid {}", GetCurrentThreadId(), h.o[0], h.o[1]);

        let sparse = std::env::var("UMEM_SPARSE").is_ok();
        let i = call(OP_INIT, &[sparse as u64, 0, 0, 0xffff_a000_0000_0000]);
        ok(&format!("OP_INIT: Vulkan device created on the unix side (ret {}, capture/replay {}, bias {:#x}) {}", i.ret, i.o[1], i.o[0], if i.ret != 0 { last_error() } else { String::new() }), i.ret == 0);
        if i.ret != 0 { return; }
        SPARSE.store(sparse as u32, Ordering::Relaxed);

        // 1. commit by Xbox attributes at addresses Wine committed first
        println!("== commits by attributes");
        let mut keep = Vec::new();
        for (attr, kind, label) in [(0x2404u64, 0u64, "write-combined GPU -> VRAM"), (0x2004, 1, "cached GPU -> GTT cached"),
                                    (0x22004, 1, "cached GPU 0x22004 -> GTT cached"), (0x801, 0, "GPU, no CPU access -> VRAM")] {
            let a = alloc(2 * MIB as usize);
            let prot = if attr == 0x801 { 0 } else { 2 };
            let b = call(OP_COMMIT_ATTR, &[attr, a as u64, 2 * MIB, prot]);
            if sparse { BIAS.store(call(OP_STATS, &[]).o[3], Ordering::Relaxed); }
            ok(&format!("{label}: attr {attr:#x} -> kind {} da {:#x}", b.o[1], b.o[2]), b.ret == 0 && b.o[1] == kind && b.o[2] != 0);
            if sparse { ok(&format!("device address == title address + bias ({:#x})", BIAS.load(Ordering::Relaxed)), b.o[2] == a as u64 + BIAS.load(Ordering::Relaxed)); }
            if attr == 0x801 { ok("committed no-access: CPU may not touch it (protect to RW)", call(OP_PROTECT, &[a as u64, 2 * MIB, 2]).ret == 0); }
            let l = call(OP_LOCATE, &[a as u64 + 100 * KIB]);
            ok("locate inside the block", l.ret == 0 && l.o[2] == expect_da(a as u64 + 100 * KIB, b.o[2] + 100 * KIB) && l.o[3] == 2 * MIB - 100 * KIB);
            keep.push((a, b));
        }
        let cpu_only = call(OP_COMMIT_ATTR, &[0x4, 0, MIB, 2]);
        ok("CPU-only attributes (0x4): not ours (ret 1)", cpu_only.ret == 1);

        // 2. CPU write from PE, GPU copy on the unix side, PE reads
        println!("== CPU write -> GPU copy -> CPU read");
        for (src, dst) in [(0usize, 1usize), (1, 0), (2, 3), (3, 2), (0, 3)] {
            let (a, _) = keep[src];
            let (b, _) = keep[dst];
            for k in 0..16384usize { wr(a + k * 4, 0xA000_0000 + (src * 100 + dst) as u32 * 0x10000 + k as u32); }
            let g = call(OP_GPU_COPY, &[a as u64, b as u64 + 4096, 64 * KIB]);
            let want = |k: usize| 0xA000_0000 + (src * 100 + dst) as u32 * 0x10000 + k as u32;
            let good = g.ret == 0 && (0..16384usize).all(|k| rd(b + 4096 + k * 4) == want(k));
            ok(&format!("copy block {src} -> block {dst} (64 KiB, all words)"), good);
        }
        let g = call(OP_GPU_FILL, &[keep[0].0 as u64 + 8192, 4096, 0x5151_5151]);
        ok("GPU fill, CPU reads it", g.ret == 0 && rd(keep[0].0 + 8192 + 40) == 0x5151_5151);

        // 3. views
        println!("== views");
        let v = alloc(MIB as usize);
        let r = call(OP_VIEW, &[keep[1].1.o[0], 64 * KIB, 128 * KIB, v as u64]);
        ok("view of block 1 [64K,+128K) at a second Wine range", r.ret == 0);
        wr(keep[1].0 + 64 * 1024 + 8, 0xABCD);
        ok("CPU write at the block, read through the view", rd(v + 8) == 0xABCD);
        let l = call(OP_LOCATE, &[v as u64 + 4]);
        ok("GPU address of the view = block + 64K", l.ret == 0 && l.o[2] == expect_da(v as u64 + 4, keep[1].1.o[2] + 64 * KIB + 4));
        call(OP_GPU_FILL, &[v as u64 + 4096, 4096, 0x7777]);
        ok("GPU fill through the view address, CPU sees it at the block", rd(keep[1].0 + 64 * 1024 + 4096) == 0x7777);
        let un = call(OP_UNVIEW, &[v as u64, 128 * KIB]);
        ok("unview", un.ret == 0 && call(OP_LOCATE, &[v as u64]).ret == 1);
        free(v);

        // 4. pool
        println!("== lazily backed page pool");
        let p = call(OP_POOL_CREATE, &[1, 64 * MIB, 4 * MIB]);
        ok("pool create (nothing allocated)", p.ret == 0 && call(OP_POOL_KIND, &[p.o[0], 0]).ret == -1);
        let (x, y) = (alloc(MIB as usize), alloc(MIB as usize));
        let pv1 = call(OP_POOL_VIEW, &[p.o[0], 8 * MIB, 64 * KIB, x as u64]);
        let pv2 = call(OP_POOL_VIEW, &[p.o[0], 8 * MIB, 64 * KIB, y as u64]);
        ok("pool view of one page at two Wine ranges", pv1.ret == 0 && pv2.ret == 0);
        wr(x + 16, 0xFEED);
        ok("write via one, read via the other", rd(y + 16) == 0xFEED);
        ok("chunk backed on first view, kind GTT cached", call(OP_POOL_KIND, &[p.o[0], 8 * MIB]).ret == 1 && call(OP_POOL_KIND, &[p.o[0], 0]).ret == -1);
        let g = call(OP_GPU_COPY, &[y as u64, keep[1].0 as u64 + 512 * KIB, 4096]);
        ok("GPU copy out of a pool view", g.ret == 0 && rd(keep[1].0 + 512 * 1024 + 16) == 0xFEED);
        ok("pool destroy", call(OP_POOL_DESTROY, &[p.o[0]]).ret == 0);
        free(x); free(y);

        // 5. Wine's view of our ranges
        let mut m = Mbi::default();
        VirtualQuery(keep[0].0 as *const c_void, &mut m, std::mem::size_of::<Mbi>());
        ok(&format!("VirtualQuery of a committed block: state {:#x} protect {:#x}", m.state, m.protect), m.state == 0x1000 && m.protect == 4);

        // 6. several PE threads at once
        println!("== 8 PE threads x 25 rounds (commit, CPU write, GPU copy, view, decommit) at once");
        let hs: Vec<_> = (1..=8usize).map(|i| CreateThread(std::ptr::null_mut(), 0, worker, i as *mut c_void, 0, std::ptr::null_mut())).collect();
        let bg = std::thread::spawn(|| { // a ninth, unrelated Rust thread hammers lookups at the same time
            let mut n = 0u64;
            for _ in 0..20000 { call(OP_STATS, &[]); call(OP_LOCATE, &[0]); n += 1; }
            n
        });
        for h in &hs { WaitForSingleObject(*h, 120_000); }
        ok(&format!("background thread made {} unix calls meanwhile", bg.join().unwrap() * 2), true);
        let s = call(OP_STATS, &[]);
        println!("stats: spills {} chunks created {} freed {}", s.o[0], s.o[1], s.o[2]);

        // 7. errors
        let e = call(OP_VIEW, &[9999, 0, 4096, 0x1000_0000]);
        ok(&format!("view of an unknown block: ret {} ({})", e.ret, last_error()), e.ret == -2);

        for (a, b) in keep { call(OP_DECOMMIT, &[b.o[0]]); free(a); }
        let b = call(OP_BUDGET, &[0]);
        println!("VRAM budget: heap budget {} MiB, usage {} MiB, held by umem {} MiB, used {} MiB", b.o[0] >> 20, b.o[1] >> 20, b.o[2] >> 20, b.o[3] >> 20);
        println!("{}", if FAILS.load(Ordering::SeqCst) == 0 { "ALL OK" } else { "FAILURES" });
    }
}
