mod common;
use common::*;
use umem::*;

const KINDS: [Kind; 3] = Kind::ALL;

#[test]
fn commit_each_kind_cpu_gpu_roundtrip() {
    let h = harness(small_cfg());
    for kind in KINDS {
        println!("  kind {kind:?}");
        let w = window(64 * MIB);
        let a = h.mem.commit(kind, w, 4 * MIB).expect("commit a");
        let b = h.mem.commit(kind, w + 8 * MIB as usize, 4 * MIB).expect("commit b");
        assert_eq!(a.kind, kind);
        let alias = h.mem.supports_host_alias();
        // another view of block a, at 32 MiB, offset 1 MiB
        if alias {
            h.mem.view(&a, MIB, MIB, w + 32 * MIB as usize).unwrap();
        }
        unsafe {
            // CPU write -> GPU copy -> CPU read through same and other view
            for i in 0..16384 { wr(w + i * 4, 0xC0DE_0000 + i as u32); }
            h.copy(w, b.addr, 64 * KIB);
            for i in [0usize, 1, 100, 16383] { assert_eq!(rd(b.addr + i * 4), 0xC0DE_0000 + i as u32); }
            let off = 2 * MIB as usize;
            for i in 0..16384 { wr(w + off + i * 4, 0xBEEF_0000 + i as u32); }
            h.copy(w + off, b.addr + MIB as usize, 64 * KIB);
            if alias {
                h.mem.view(&b, MIB, 64 * KIB, w + 40 * MIB as usize).unwrap();
                assert_eq!(rd(w + 40 * MIB as usize + 4), 0xBEEF_0001);
                // the view of a: window offset 0 == a[1 MiB]
                wr(w + MIB as usize, 0x1234_5678);
                assert_eq!(rd(w + 32 * MIB as usize), 0x1234_5678);
            } else {
                assert_eq!(rd(b.addr + MIB as usize + 4), 0xBEEF_0001);
            }
            // GPU fill -> CPU read, also GPU fill through the view address
            h.fill(w + 16, 64 * KIB, 0xAA55_AA55);
            assert_eq!(rd(w + 16), 0xAA55_AA55);
            assert_eq!(rd(w + 16 + 64 * KIB as usize - 4), 0xAA55_AA55);
            if alias {
                h.fill(w + 32 * MIB as usize + 4096, 4096, 0x0F0F_0F0F);
                assert_eq!(rd(w + MIB as usize + 4096), 0x0F0F_0F0F);
            }
        }
        h.mem.decommit(&a).unwrap();
        h.mem.decommit(&b).unwrap();
    }
}

#[test]
fn views_repoint_unview_decommit_recommit() {
    let h = harness(small_cfg());
    for kind in KINDS {
        println!("  kind {kind:?}");
        let w = window(32 * MIB);
        let blk = h.mem.commit(kind, w, MIB).unwrap();
        let pool = |i: usize| w + (8 + i) * 64 * KIB as usize;
        unsafe {
            for p in 0..16usize { wr(w + p * 64 * KIB as usize, 0x1000 + p as u32); }
            if h.mem.supports_host_alias() {
                // page pool: window 0 shows pages 3, window 1 shows pages 3 and 5 (two pieces), 4 KiB view too
                h.mem.view(&blk, 3 * 64 * KIB, 64 * KIB, pool(0)).unwrap();
                h.mem.view(&blk, 3 * 64 * KIB, 64 * KIB, pool(1)).unwrap();
                assert_eq!(rd(pool(0)), 0x1003);
                assert_eq!(rd(pool(1)), 0x1003);
                // re-point
                h.mem.view(&blk, 5 * 64 * KIB, 64 * KIB, pool(1)).unwrap();
                assert_eq!(rd(pool(1)), 0x1005);
                assert_eq!(rd(pool(0)), 0x1003);
                // sub-window view/unview in the middle of a mapped range (4 KiB on Unix, 64 KiB on Windows)
                #[cfg(unix)]
                {
                    h.mem.view(&blk, 7 * 64 * KIB + 4096, 4096, pool(0) + 8192).unwrap();
                    wr(w + 7 * 64 * KIB as usize + 4096, 0x7777);
                    assert_eq!(rd(pool(0) + 8192), 0x7777);
                    assert_eq!(rd(pool(0)), 0x1003); // still mapped around the hole
                    // lookup agrees on both sides of the carved window
                    let base = h.mem.locate(pool(0)).unwrap();
                    let mid = h.mem.locate(pool(0) + 8192).unwrap();
                    let after = h.mem.locate(pool(0) + 12288).unwrap();
                    // (The device address is bias + title address; where the bytes live is the chunk offset.)
                    assert_eq!(base.device_address, h.mem.device_bias() + pool(0) as u64);
                    assert_eq!(mid.device_address, h.mem.device_bias() + pool(0) as u64 + 8192);
                    let at = |a: usize| h.mem.memory_of(a).unwrap().1 - blk.extents[0].memory_offset;
                    assert_eq!(at(pool(0)), 3 * 64 * KIB);
                    assert_eq!(at(pool(0) + 8192), 7 * 64 * KIB + 4096);
                    assert_eq!(at(pool(0) + 12288), 3 * 64 * KIB + 12288);
                    let _ = after;
                    assert_eq!(base.remaining, 8192);
                    // unview the middle
                    h.mem.unview(pool(0) + 8192, 4096).unwrap();
                    assert!(!readable(pool(0) + 8192));
                    assert!(readable(pool(0) + 4096));
                    assert!(h.mem.gpu_address_of(pool(0) + 8192).is_none());
                    // decommit unmaps the primary range and every view; ranges stay reserved
                    h.mem.decommit(&blk).unwrap();
                    for a in [w, pool(0), pool(1), pool(0) + 12288] {
                        assert!(!readable(a), "{a:#x} still readable");
                        assert!(h.mem.gpu_address_of(a).is_none());
                    }
                }
                #[cfg(windows)]
                {
                    h.mem.view(&blk, 3 * 64 * KIB, 3 * 64 * KIB, pool(2)).unwrap();
                    h.mem.view(&blk, 7 * 64 * KIB, 64 * KIB, pool(3)).unwrap();
                    wr(w + 7 * 64 * KIB as usize + 4096, 0x7777);
                    assert_eq!(rd(pool(3) + 4096), 0x7777);
                    assert_eq!(rd(pool(2)), 0x1003);
                    assert_eq!(rd(pool(4)), 0x1005);
                    let base = h.mem.locate(pool(2)).unwrap();
                    let mid = h.mem.locate(pool(3)).unwrap();
                    assert_eq!(base.device_address, blk.device_address() + (pool(2) - w) as u64);
                    assert_eq!(mid.device_address, blk.device_address() + (pool(3) - w) as u64);
                    if h.mem.has_pinned_windows() {
                        assert_eq!(base.device_address, h.mem.device_bias().wrapping_add(pool(2) as u64));
                        assert_eq!(mid.device_address, h.mem.device_bias().wrapping_add(pool(3) as u64));
                    }
                    let at = |a: usize| h.mem.memory_of(a).unwrap().1 - blk.extents[0].memory_offset;
                    assert_eq!(at(pool(2)), 3 * 64 * KIB);
                    assert_eq!(at(pool(3)), 7 * 64 * KIB);
                    assert_eq!(at(pool(4)), 5 * 64 * KIB);
                    assert_eq!(base.remaining, 64 * KIB);
                    h.mem.unview(pool(3), 64 * KIB).unwrap();
                    assert!(!readable(pool(3)));
                    assert!(readable(pool(2)) && readable(pool(4)));
                    assert!(h.mem.gpu_address_of(pool(3)).is_none());
                    h.mem.decommit(&blk).unwrap();
                    for a in [w, pool(0), pool(1), pool(2), pool(4)] {
                        assert!(!readable(a), "{a:#x} still readable");
                        assert!(h.mem.gpu_address_of(a).is_none());
                    }
                }
            } else {
                println!("  skipped multi-VA view sub-assertions: driver rejects MEM_MAPPED host aliasing");
                assert!(matches!(h.mem.view(&blk, 3 * 64 * KIB, 64 * KIB, pool(0)), Err(Error::Invalid(_))));
                h.mem.decommit(&blk).unwrap();
                assert!(!readable(w));
                assert!(h.mem.gpu_address_of(w).is_none());
            }
            // the range is still reserved: a NOREPLACE reservation must fail
            assert!(reserve(Some(w), MIB).is_err());
            // recommit at the same address
            let blk2 = h.mem.commit(kind, w, MIB).unwrap();
            wr(w + 8, 0x4242);
            assert_eq!(rd(w + 8), 0x4242);
            h.fill(w + 4096, 4096, 0x99);
            assert_eq!(rd(w + 4096), 0x99);
            // overlapping commit is refused
            let overlap_unit = if cfg!(windows) { 64 * KIB } else { 4096 };
            assert!(matches!(h.mem.commit(kind, w + overlap_unit as usize, overlap_unit), Err(Error::Overlap)));
            // a stale block cannot be decommitted twice
            assert!(matches!(h.mem.decommit(&blk), Err(Error::UnknownBlock)));
            h.mem.decommit(&blk2).unwrap();
        }
    }
}

#[test]
fn gpu_address_of_boundaries() {
    let h = harness(small_cfg());
    let w = window(64 * MIB);
    let unit = if cfg!(windows) { 64 * KIB } else { 4096 };
    let a = h.mem.commit(Kind::GttCached, w, 64 * KIB).unwrap();
    let b = h.mem.commit(Kind::GttCached, w + 64 * KIB as usize, unit).unwrap(); // adjacent
    let c = h.mem.commit(Kind::GttCached, w + 2 * MIB as usize, 3 * MIB).unwrap(); // large aligned
    assert!(h.mem.gpu_address_of(w - 1).is_none());
    let (ba, oa, da) = h.mem.gpu_address_of(w).unwrap();
    assert_eq!(da, a.device_address());
    assert_eq!(ba, a.buffer());
    assert_eq!(oa, a.extents[0].buffer_offset);
    let last = h.mem.locate(w + 64 * KIB as usize - 1).unwrap();
    assert_eq!(last.offset, oa + 64 * KIB - 1);
    assert_eq!(last.remaining, 1);
    assert_eq!(last.device_address, da + 64 * KIB - 1);
    // adjacent block starts exactly where a ends
    let (_, ob, db) = h.mem.gpu_address_of(w + 64 * KIB as usize).unwrap();
    assert_eq!(db, b.device_address());
    assert_eq!(ob, b.extents[0].buffer_offset);
    assert!(h.mem.gpu_address_of(w + 64 * KIB as usize + unit as usize).is_none());
    // aligned big one: first, last, one past
    assert_eq!(h.mem.gpu_address_of(w + 2 * MIB as usize).unwrap().2, c.device_address());
    assert_eq!(h.mem.gpu_address_of(w + 5 * MIB as usize - 1).unwrap().2, c.device_address() + 3 * MIB - 1);
    assert!(h.mem.gpu_address_of(w + 5 * MIB as usize).is_none());
    // a, b, c share one chunk -> same buffer, offsets differ
    assert_eq!(a.buffer(), c.buffer());
    // view boundaries: view of c's last page at an odd place
    let v = w + 20 * MIB as usize;
    let u = unit as usize;
    if h.mem.supports_host_alias() {
        h.mem.view(&c, 3 * MIB - unit, unit, v + u).unwrap();
        assert!(h.mem.gpu_address_of(v).is_none());
        // A view's device address is its own place in the window; its bytes are c's last page.
        let expect = a.device_address() + (v + u - w) as u64;
        assert_eq!(h.mem.gpu_address_of(v + u).unwrap().2, expect);
        assert_eq!(h.mem.gpu_address_of(v + 2 * u - 1).unwrap().2, expect + unit - 1);
        if h.mem.has_pinned_windows() {
            assert_eq!(expect, h.mem.device_bias() + (v + u) as u64);
        }
        assert_eq!(h.mem.backing_of(v + u).unwrap().0, h.mem.backing_of(w + 5 * MIB as usize - u).unwrap().0);
        assert!(h.mem.gpu_address_of(v + 2 * u).is_none());
    }
    // invalid arguments
    assert!(h.mem.view(&c, 0, 4 * MIB, v).is_err());
    assert!(h.mem.view(&c, 100, unit, v).is_err());
    assert!(h.mem.commit(Kind::GttCached, w + 30 * MIB as usize + 1, unit).is_err());
    for blk in [a, b, c] { h.mem.decommit(&blk).unwrap(); }
}

#[test]
fn large_commit_extents_and_chunk_reuse() {
    let cfg = Config { max_bo: 8 * MIB, ..small_cfg() };
    let h = harness(cfg);
    let w = window(256 * MIB);
    // 20 MiB with max_bo 8 MiB -> 3 extents, all dedicated (> chunk_size/2)
    let big = h.mem.commit(Kind::GttCached, w, 20 * MIB).unwrap();
    assert_eq!(big.extents.len(), 3);
    unsafe {
        wr(w + 8 * MIB as usize - 4, 11);
        wr(w + 8 * MIB as usize, 22);
        h.copy(w + 8 * MIB as usize - 4, w + 16 * MIB as usize + 4096, 4); // across the extent border: separate copies below
        assert_eq!(rd(w + 16 * MIB as usize + 4096), 11);
    }
    // a view spanning the extent border is split into two mappings
    let half = if cfg!(windows) { 64 * KIB } else { 8192 };
    let half_u = half as usize;
    if h.mem.supports_host_alias() {
        h.mem.view(&big, 8 * MIB - half, 2 * half, w + 100 * MIB as usize).unwrap();
        unsafe {
            assert_eq!(rd(w + 100 * MIB as usize + half_u - 4), 11);
            assert_eq!(rd(w + 100 * MIB as usize + half_u), 22);
        }
        let l1 = h.mem.locate(w + 100 * MIB as usize + half_u - 4).unwrap();
        let l2 = h.mem.locate(w + 100 * MIB as usize + half_u).unwrap();
        assert_eq!(l1.remaining, 4);
        let mem = |a: usize| h.mem.memory_of(a).unwrap().0;
        assert_ne!(mem(w + 100 * MIB as usize + half_u - 4), mem(w + 100 * MIB as usize + half_u), "two extents, two buffer objects");
        let _ = l2;
    }
    h.mem.decommit(&big).unwrap();
    assert_eq!(h.mem.budget(Kind::GttCached).used, 0);
    assert!(h.mem.budget(Kind::GttCached).held <= 16 * MIB, "dedicated chunks freed, at most one empty shared chunk kept");

    if h.mem.supports_host_alias() {
        // many small commits share a chunk; freeing makes room again; empty chunks go away
        let before = h.mem.stats();
        let blocks: Vec<_> = (0..64).map(|i| h.mem.commit(Kind::GttCached, w + 128 * MIB as usize + i * 256 * KIB as usize, 256 * KIB).unwrap()).collect();
        let after = h.mem.stats();
        // chunk size is min(chunk_size 16 MiB, max_bo 8 MiB) = 8 MiB: 16 MiB of commits = 2 chunks, one kept from before
        assert_eq!(after.chunks_created - before.chunks_created, 1, "64 x 256 KiB fit two 8 MiB chunks (one reused)");
        let distinct: std::collections::HashSet<_> = blocks.iter().map(|b| ash::vk::Handle::as_raw(b.memory())).collect();
        assert_eq!(distinct.len(), 2);
        assert_eq!(h.mem.budget(Kind::GttCached).used, 16 * MIB);
        for b in blocks.iter().step_by(2) { h.mem.decommit(b).unwrap(); }
        let again = h.mem.commit(Kind::GttCached, w + 128 * MIB as usize, 256 * KIB).unwrap();
        assert_eq!(h.mem.stats().chunks_created, after.chunks_created, "reuses the freed holes");
        h.mem.decommit(&again).unwrap();
        for b in blocks.iter().skip(1).step_by(2) { h.mem.decommit(b).unwrap(); }
        assert_eq!(h.mem.budget(Kind::GttCached).used, 0);
    }
}

#[test]
fn vram_full_spills_to_gtt_write_combined() {
    let cfg = Config { vram_limit: Some(32 * MIB), ..small_cfg() };
    let h = harness(cfg);
    let w = window(256 * MIB);
    let mut blocks = Vec::new();
    for i in 0..4 {
        blocks.push(h.mem.commit(Kind::Vram, w + i * 16 * MIB as usize, 16 * MIB).unwrap());
    }
    let kinds: Vec<_> = blocks.iter().map(|b| b.kind).collect();
    println!("  kinds: {kinds:?}");
    assert_eq!(&kinds[..2], &[Kind::Vram, Kind::Vram]);
    assert_eq!(&kinds[2..], &[Kind::GttWriteCombined, Kind::GttWriteCombined]);
    assert!(blocks[3].requested == Kind::Vram);
    assert_eq!(h.mem.stats().spills, 2);
    assert_eq!(h.mem.budget(Kind::Vram).held, 32 * MIB);
    // spilled memory works
    unsafe {
        wr(blocks[3].addr, 77);
        h.copy(blocks[3].addr, blocks[2].addr, 4096);
        assert_eq!(rd(blocks[2].addr), 77);
    }
    // freeing VRAM makes it available again
    h.mem.decommit(&blocks[0]).unwrap();
    h.mem.decommit(&blocks[1]).unwrap();
    let again = h.mem.commit(Kind::Vram, w + 100 * MIB as usize, 4 * MIB).unwrap();
    assert_eq!(again.kind, Kind::Vram);
    println!("  budget: {:?}", h.mem.budget(Kind::Vram));
}

#[test]
fn threads_commit_view_lookup() {
    let h = harness(small_cfg());
    let w = window(512 * MIB);
    let root = h.mem.commit(Kind::GttCached, w, 4 * MIB).unwrap();
    let mem = &h.mem;
    let root_ref = &root;
    let stop = std::sync::atomic::AtomicBool::new(false);
    let stop = &stop;
    std::thread::scope(|s| {
        let readers: Vec<_> = (0..3).map(|_| s.spawn(move || {
            let mut n = 0u64;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                // stable block must always resolve
                let l = mem.locate(w + 4096 * 100).expect("stable address lost");
                assert_eq!(l.offset, root_ref.extents[0].buffer_offset + 4096 * 100);
                n += 1;
            }
            n
        })).collect();
        let alias = mem.supports_host_alias();
        let writers: Vec<_> = (0..4usize).map(|t| s.spawn(move || {
            let base = w + 16 * MIB as usize + t * 64 * MIB as usize;
            for i in 0..200usize {
                let b = mem.commit(Kind::GttCached, base, 64 * KIB * (1 + (i % 4) as u64)).unwrap();
                if alias {
                    mem.view(&b, 0, 64 * KIB, base + 8 * MIB as usize).unwrap();
                    mem.view(root_ref, (i as u64 % 16) * 64 * KIB, 64 * KIB, base + 16 * MIB as usize).unwrap();
                    assert!(mem.gpu_address_of(base + 8 * MIB as usize + 5).is_some());
                } else {
                    assert!(mem.gpu_address_of(base + 5).is_some());
                }
                mem.decommit(&b).unwrap();
                assert!(mem.gpu_address_of(base).is_none());
            }
            if alias {
                mem.unview(base + 16 * MIB as usize, 64 * KIB).unwrap();
            }
        })).collect();
        for t in writers { t.join().unwrap(); }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let total: u64 = readers.into_iter().map(|r| r.join().unwrap()).sum();
        println!("  readers did {total} lookups during the churn");
    });
    h.mem.decommit(&root).unwrap();
}

#[test]
fn xbox_attributes() {
    assert_eq!(Kind::from_xbox_attributes(0x2404), Some(Kind::Vram));
    assert_eq!(Kind::from_xbox_attributes(0x2004), Some(Kind::GttCached));
    assert_eq!(Kind::from_xbox_attributes(0x22004), Some(Kind::GttCached));
    assert_eq!(Kind::from_xbox_attributes(0x4), None);
    assert_eq!(Kind::from_xbox_attributes(0x801), Some(Kind::Vram));
}

#[test]
fn protect_and_noaccess_commit() {
    let h = harness(small_cfg());
    let w = window(16 * MIB);
    // committed no-access (kind decided by attributes, not protection), opened later
    let b = h.mem.commit_prot(Kind::Vram, w, MIB, Prot::None).unwrap();
    assert_eq!(b.kind, Kind::Vram);
    assert!(!readable(w));
    if h.mem.supports_host_alias() {
        h.fill(w, 4096, 0x1234); // the GPU does not care about CPU protection
        h.mem.protect(w, MIB, Prot::ReadWrite).unwrap();
    } else {
        // Under ANONONLY userptr, amdgpu faults/rejects CS against PAGE_NOACCESS CPU PTEs; open before GPU fill.
        h.mem.protect(w, MIB, Prot::ReadWrite).unwrap();
        h.fill(w, 4096, 0x1234);
    }
    unsafe { wr(w + 8, 5); assert_eq!(rd(w + 8), 5); assert_eq!(rd(w), 0x1234); }
    h.mem.protect(w, 4096, Prot::None).unwrap();
    assert!(!readable(w) && readable(w + 4096));
    assert_eq!(h.mem.gpu_address_of(w).unwrap().2, b.device_address());
    h.mem.decommit(&b).unwrap();
}

#[test]
fn pool_backed_on_demand_with_spill() {
    let cfg = Config { vram_limit: Some(8 * MIB), ..small_cfg() };
    let h = harness(cfg);
    if !h.mem.supports_host_alias() {
        println!("  skipped: driver rejects MEM_MAPPED host-pointer aliasing (ANONONLY)");
        return;
    }
    let w = window(2048 * MIB);
    // 1 GiB of pool address space in 4 MiB chunks; only touched chunks get memory
    let pool = h.mem.create_pool(Kind::Vram, GIB, 4 * MIB).unwrap();
    assert_eq!(h.mem.budget(Kind::Vram).held, 0);
    assert_eq!(h.mem.pool_chunk_kind(pool, 0), None);
    let v1 = w;
    let v2 = w + 512 * MIB as usize;
    h.mem.pool_view(pool, 0, 64 * KIB, v1).unwrap(); // chunk 0
    assert_eq!(h.mem.budget(Kind::Vram).held, 4 * MIB);
    // the same physical page at a second address, and a view crossing chunk 1/2
    h.mem.pool_view(pool, 0, 64 * KIB, v2).unwrap();
    assert_eq!(h.mem.budget(Kind::Vram).held, 4 * MIB, "no new backing for a second view");
    unsafe { wr(v1 + 16, 99); assert_eq!(rd(v2 + 16), 99); }
    h.mem.pool_view(pool, 4 * MIB + 3 * MIB, 2 * MIB, v1 + MIB as usize).unwrap(); // chunks 1 and 2
    assert_eq!(h.mem.pool_chunk_kind(pool, 4 * MIB), Some(Kind::Vram));
    assert_eq!(h.mem.pool_chunk_kind(pool, 8 * MIB), Some(Kind::GttWriteCombined), "limit 8 MiB: third chunk spills");
    assert_eq!(h.mem.stats().spills, 1);
    // GPU sees views of both kinds
    let mem = |a: usize| h.mem.memory_of(a).unwrap().0;
    assert_ne!(mem(v1 + MIB as usize), mem(v1 + 2 * MIB as usize), "two chunks of two kinds");
    h.fill(v1 + MIB as usize, 4096, 0xABCD);
    unsafe { assert_eq!(rd(v1 + MIB as usize), 0xABCD); }
    // release chunk 0 (views at v1 and v2 go away), then it can be backed again
    h.mem.pool_release(pool, 0, 4 * MIB).unwrap();
    assert!(!readable(v1) && !readable(v2));
    assert_eq!(h.mem.pool_chunk_kind(pool, 0), None);
    h.mem.pool_view(pool, 0, 64 * KIB, v2).unwrap();
    assert_eq!(h.mem.pool_chunk_kind(pool, 0), Some(Kind::Vram));
    h.mem.destroy_pool(pool).unwrap();
    assert!(!readable(v2));
    assert_eq!(h.mem.budget(Kind::Vram).held, 0);
    assert_eq!(h.mem.budget(Kind::GttWriteCombined).used, 0);
}

#[test]
fn threads_back_one_pool_chunk_once() {
    // pool_view makes missing chunks without the state lock; threads racing for the same chunk
    // must end up with one backing (the others' chunks freed unused) and see the same bytes.
    let h = harness(small_cfg());
    if !h.mem.supports_host_alias() {
        println!("  skipped: driver rejects MEM_MAPPED host-pointer aliasing (ANONONLY)");
        return;
    }
    let w = window(1024 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
    let mem = &h.mem;
    for round in 0..8u64 {
        let off = round * 4 * MIB;
        std::thread::scope(|s| {
            for t in 0..8usize {
                s.spawn(move || mem.pool_view(pool, off, 64 * KIB, w + (t * 64 + round as usize) * MIB as usize).unwrap());
            }
        });
        assert_eq!(h.mem.budget(Kind::GttCached).used, (round + 1) * 4 * MIB, "one backing per chunk");
        unsafe {
            wr(w + round as usize * MIB as usize + 8, 7 + round as u32);
            for t in 1..8usize {
                assert_eq!(rd(w + (t * 64 + round as usize) * MIB as usize + 8), 7 + round as u32);
            }
        }
    }
    h.mem.destroy_pool(pool).unwrap();
    assert_eq!(h.mem.budget(Kind::GttCached).used, 0);
}

#[test]
fn span_of_follows_view_changes() {
    let h = harness(small_cfg());
    if !h.mem.supports_host_alias() {
        println!("  skipped: driver rejects MEM_MAPPED host-pointer aliasing (ANONONLY)");
        return;
    }
    let w = window(32 * MIB);
    let blk = h.mem.commit(Kind::GttCached, w, MIB).unwrap();
    let pool = |i: usize| w + (8 + i) * 64 * KIB as usize;
    let check = |what: &str| {
        for i in 0..6usize {
            for a in [pool(i), pool(i) + 4096, pool(i) + 64 * KIB as usize - 4096] {
                let tree = h.mem.memory_of(a).map(|r| r.2);
                assert_eq!(h.mem.span_of(a), tree, "{what}: span at {a:#x}");
                // locate_span reaches past the chunk's run over every committed byte that follows in title address.
                let l = h.mem.locate_span(a, u64::MAX).map(|l| l.remaining);
                assert!(l >= tree.map(|t| t.max(h.mem.locate(a).unwrap().remaining)), "{what}: locate_span at {a:#x}");
            }
        }
        assert_eq!(h.mem.span_of(w), h.mem.memory_of(w).map(|r| r.2));
    };
    // In rising order, then one in front: one run of five.
    for i in 1..5usize { h.mem.view(&blk, i as u64 * 64 * KIB, 64 * KIB, pool(i)).unwrap(); }
    h.mem.view(&blk, 0, 64 * KIB, pool(0)).unwrap();
    check("five in a row");
    assert_eq!(h.mem.span_of(pool(0)), Some(5 * 64 * KIB));
    assert_eq!(h.mem.span_of(pool(1) + 4096), Some(4 * 64 * KIB - 4096));
    // A hole in the middle cuts the run.
    let (hole_off, hole_len) = if cfg!(windows) { (0usize, 64 * KIB) } else { (8192usize, 4096u64) };
    h.mem.unview(pool(2) + hole_off, hole_len).unwrap();
    check("hole");
    assert_eq!(h.mem.span_of(pool(0)), Some(2 * 64 * KIB + hole_off as u64));
    // Re-pointed elsewhere: the bytes after it are another place.
    h.mem.view(&blk, 9 * 64 * KIB, 64 * KIB, pool(2)).unwrap();
    check("re-pointed");
    assert_eq!(h.mem.span_of(pool(0)), Some(2 * 64 * KIB));
    assert_eq!(h.mem.span_of(pool(2)), Some(64 * KIB));
    // Back in place: one run again.
    h.mem.view(&blk, 2 * 64 * KIB, 64 * KIB, pool(2)).unwrap();
    check("back");
    assert_eq!(h.mem.span_of(pool(0)), Some(5 * 64 * KIB));
    h.mem.decommit(&blk).unwrap();
    assert!(h.mem.span_of(pool(0)).is_none());
}


/// GPU-only pool view: bound for the GPU (the GPU writes and reads it) with nothing mapped
/// for the CPU at its address; `read_backing` reads its bytes (vkback's wait values there); an unview leaves the
/// caller's reservation as it was; a CPU view of the same page elsewhere sees the GPU's writes.
#[test]
fn gpu_only_pool_view_has_no_cpu_mapping_and_reads_through_backing() {
    let h = harness(small_cfg());
    let w = window(256 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
    let (cpu, gpu) = (w, w + 128 * MIB as usize);
    let alias = h.mem.supports_host_alias();
    if alias {
        h.mem.pool_view(pool, 0, 64 * KIB, cpu).unwrap();
    } else {
        assert!(matches!(h.mem.pool_view(pool, 0, 64 * KIB, cpu), Err(Error::Invalid(_))));
    }
    h.mem.pool_view_gpu_only(pool, 0, 64 * KIB, gpu, None).unwrap();
    assert!(!readable(gpu), "a GPU-only view maps nothing for the CPU");
    // The GPU writes through the GPU-only address; the CPU view of the same page sees it.
    h.fill(gpu + 4096, 4096, 0x5157_0001);
    if alias {
        unsafe { assert_eq!(rd(cpu + 4096), 0x5157_0001) };
    }
    // A wait value the GPU wrote there is read from the backing, not "unreadable".
    let mut v = [0u8; 8];
    h.mem.read_backing(gpu + 4096, &mut v).unwrap();
    assert_eq!(u32::from_le_bytes(v[..4].try_into().unwrap()), 0x5157_0001);
    assert!(h.mem.read_backing(gpu + 64 * KIB as usize, &mut v).is_err(), "past the view: not umem's");
    // protect leaves it alone; unview drops the GPU binding without touching the reservation.
    h.mem.protect(gpu, 64 * KIB, Prot::Read).unwrap();
    h.mem.unview(gpu, 64 * KIB).unwrap();
    assert!(!readable(gpu));
    assert!(h.mem.read_backing(gpu + 4096, &mut v).is_err());
    if alias {
        // A GPU-only view replaced by a CPU view at the same address works (and back again).
        h.mem.pool_view_gpu_only(pool, 0, 64 * KIB, gpu, None).unwrap();
        h.mem.pool_view(pool, 0, 64 * KIB, gpu).unwrap();
        unsafe { assert_eq!(rd(gpu + 4096), 0x5157_0001) };
        h.mem.unview(gpu, 64 * KIB).unwrap();
    }
    h.mem.destroy_pool(pool).unwrap();
}

/// #236: a CPU-only pool view (the title's CPU-only view spaces) maps the page for the CPU and
/// queues no window bind; `gpu_address_of` names the chunk's own buffer, so a GPU copy from it
/// reads what the CPU wrote; its unview queues no unbind.
#[test]
fn cpu_only_pool_view_binds_nothing_and_locates_the_chunk_buffer_236() {
    let h = harness(small_cfg());
    if !h.mem.supports_host_alias() {
        return;
    }
    let w = window(256 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
    let (cpu_only, normal) = (w, w + 128 * MIB as usize);
    h.mem.pool_view(pool, MIB, 64 * KIB, normal).unwrap();
    let before = h.mem.stats();
    h.mem.pool_view_cpu_only(pool, 0, 64 * KIB, cpu_only, None).unwrap();
    let after = h.mem.stats();
    assert_eq!(after.binds_queued, before.binds_queued, "a CPU-only view queues no window bind");
    assert_eq!(after.cpu_only_maps, before.cpu_only_maps + 1);
    assert!(readable(cpu_only));
    unsafe { *(cpu_only as *mut u32).add(1024) = 0x2360_0001 };
    let (buf, _, _) = h.mem.gpu_address_of(cpu_only + 4096).expect("located");
    let (nbuf, _, _) = h.mem.gpu_address_of(normal).expect("located");
    assert_ne!(buf, nbuf, "the CPU-only view names the chunk buffer, not the window");
    h.copy(cpu_only + 4096, normal, 4096);
    unsafe { assert_eq!(rd(normal), 0x2360_0001, "the GPU reads the CPU's bytes through the chunk buffer") };
    let before = h.mem.stats();
    h.mem.unview(cpu_only, 64 * KIB).unwrap();
    assert_eq!(h.mem.stats().binds_queued, before.binds_queued, "its unview queues no unbind");
    assert!(!readable(cpu_only));
    h.mem.unview(normal, 64 * KIB).unwrap();
    h.mem.destroy_pool(pool).unwrap();
}

/// #236: migrating a CPU-only view's chunk rebinds nothing and moves its lookup record to the
/// new chunk's buffer, so the GPU still reads the bytes the CPU wrote.
#[test]
fn migrating_a_cpu_only_view_rebinds_nothing_and_follows_the_new_buffer_236() {
    let h = harness(small_cfg());
    if !h.mem.has_kind(Kind::Vram) || !h.mem.has_kind(Kind::GttWriteCombined) || !h.mem.supports_host_alias() {
        return;
    }
    let w = window(256 * MIB);
    let pool = h.mem.create_pool(Kind::Vram, 16 * MIB, 4 * MIB).unwrap();
    let (cpu_only, normal) = (w, w + 128 * MIB as usize);
    let dst = h.mem.commit_prot(Kind::GttCached, normal, 64 * KIB, Prot::ReadWrite).unwrap();
    h.mem.pool_view_cpu_only(pool, 0, 4 * MIB, cpu_only, None).unwrap();
    h.fill(normal, 4096, 0); // flushes the commit's queued bind before the counts below
    unsafe { wr(cpu_only + 8192, 0x2360_0002) };
    let (old_buf, _, _) = h.mem.gpu_address_of(cpu_only).unwrap();
    let before = h.mem.stats();
    let batch = h.mem.migrate_ranges(&[(cpu_only, 4 * MIB, Kind::GttWriteCombined)]).expect("migrate_ranges");
    assert_eq!(batch.migrated, vec![(cpu_only, 4 * MIB)]);
    assert_eq!(h.mem.stats().binds_queued, before.binds_queued, "no window rebind for a CPU-only view");
    let (new_buf, _, _) = h.mem.gpu_address_of(cpu_only).unwrap();
    assert_ne!(new_buf, old_buf, "the record names the new chunk's buffer");
    unsafe { assert_eq!(rd(cpu_only + 8192), 0x2360_0002) };
    h.copy(cpu_only + 8192, normal, 4096);
    unsafe { assert_eq!(rd(normal), 0x2360_0002) };
    h.mem.unview(cpu_only, 4 * MIB).unwrap();
    h.mem.decommit(&dst).unwrap();
    h.mem.destroy_pool(pool).unwrap();
}

/// #260: a view in the caller's host range (the HLE's pool window) queues no sparse bind, by the batch path and
/// the single one; `locate` names the chunk's own buffer, so a GPU copy reads what was written through it; a span
/// ends at the chunk's buffer; its unview queues no unbind. A title view of the same pages is bound as before.
#[test]
fn host_range_pool_views_bind_nothing_and_stay_gpu_readable_260() {
    let h = harness(small_cfg());
    // `binds_queued` counts at the flush, so every count is read behind one (a pending bind is invisible).
    let stats = || {
        assert!(h.mem.wait_binds(5_000_000_000));
        h.mem.stats()
    };
    if !h.mem.supports_host_alias() {
        return;
    }
    let w = window(256 * MIB);
    let host = ((1usize << 41)..(1usize << 42))
        .step_by(0x1000_0000)
        .find_map(|a| reserve(Some(a), 16 * MIB).ok())
        .expect("host window above 2^41");
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    let (title, scratch) = (w, w + 128 * MIB as usize);
    let dst = h.mem.commit_prot(Kind::GttCached, scratch, 64 * KIB, Prot::ReadWrite).unwrap();

    let before = stats();
    // 8 MiB: two pool chunks, two buffers.
    h.mem.pool_view_cpu_batch(pool, &[(0, 8 * MIB, host, None)], true, false).unwrap();
    let single = host + 8 * MIB as usize;
    h.mem.host_range(single, 64 * KIB);
    h.mem.pool_view(pool, 8 * MIB, 64 * KIB, single).unwrap();
    let after = stats();
    assert_eq!(after.binds_queued, before.binds_queued, "host-range views queue no sparse bind");
    assert!(after.host_maps >= before.host_maps + 3);
    assert_eq!(after.cpu_only_maps, before.cpu_only_maps, "counted apart from the CPU-only title spaces");

    unsafe { wr(host + 8192, 0x2600_0001) };
    h.copy(host + 8192, scratch, 4096);
    unsafe { assert_eq!(rd(scratch), 0x2600_0001, "the GPU reads through the chunk buffer") };
    let span = h.mem.locate_span(host, 8 * MIB).unwrap();
    assert_eq!(span.remaining, 4 * MIB, "a span ends where the chunk's buffer does");

    h.mem.pool_view(pool, 0, 64 * KIB, title).unwrap();
    assert!(stats().binds_queued > before.binds_queued, "a title view is bound");
    assert_ne!(h.mem.gpu_address_of(title).unwrap().0, h.mem.gpu_address_of(host).unwrap().0);
    h.copy(title + 8192, scratch, 4096);
    unsafe { assert_eq!(rd(scratch), 0x2600_0001, "the title view shows the same bytes on the GPU") };

    let before = stats();
    h.mem.unview(host, 8 * MIB).unwrap();
    h.mem.unview(single, 64 * KIB).unwrap();
    assert_eq!(stats().binds_queued, before.binds_queued, "their unviews queue no unbind");
    h.mem.unview(title, 64 * KIB).unwrap();
    h.mem.decommit(&dst).unwrap();
    h.mem.destroy_pool(pool).unwrap();
}

#[test]
fn migrate_range_demotes_vram_preserves_bytes_prot_and_aliases_and_reclaims_chunk() {
    let h = harness(small_cfg());
    if !h.mem.has_kind(Kind::Vram) || !h.mem.has_kind(Kind::GttWriteCombined) || !h.mem.supports_host_alias() {
        return;
    }
    let w = window(128 * MIB);
    // 9 MiB > 16 MiB / 2 triggers a dedicated VRAM chunk so emptying it via DeadPiece destroys
    // the Vulkan BO completely (`held[Vram] == 0`) under O7.
    let blk_a = h.mem.commit_prot(Kind::Vram, w, 9 * MIB, Prot::ReadWrite).expect("commit a");
    let alias_va = w + 32 * MIB as usize;
    h.mem.view(&blk_a, 0, 9 * MIB, alias_va).expect("alias view");

    // Seed GPU & CPU bytes and apply Prot::Read on the alias before migrating.
    h.fill(w, 64 * KIB, 0xCAFE_1234);
    unsafe {
        for i in 0..1024usize {
            wr(w + 64 * KIB as usize + i * 4, 0xDEAD_0000 + i as u32);
        }
    }
    h.mem.protect(alias_va, 64 * KIB, Prot::Read).expect("protect alias");

    let held_vram_before = h.mem.budget(Kind::Vram).held;
    assert_eq!(held_vram_before, 9 * MIB);
    let cands = h.mem.vram_chunk_candidates();
    assert!(!cands.is_empty(), "expected at least one VRAM chunk candidate");

    let batch = h.mem.migrate_ranges(&[(w, 9 * MIB, Kind::GttWriteCombined)]).expect("migrate_ranges");
    let stats = batch.stats;
    assert_eq!(batch.migrated, vec![(w, 9 * MIB)]);
    assert_eq!(stats.bytes_migrated, 9 * MIB);
    assert_eq!(stats.mappings_updated, 2, "primary + alias mappings should both update");
    assert_eq!(stats.cpu_remapped, 2);

    // Lookup records & read_backing reflect GTT-WC while sparse device address stays unchanged.
    assert_eq!(h.mem.kinds_in(w, 9 * MIB), vec![Kind::GttWriteCombined]);
    assert_eq!(h.mem.kinds_in(alias_va, 9 * MIB), vec![Kind::GttWriteCombined]);
    let mut back = [0u8; 8];
    h.mem.read_backing(alias_va, &mut back).unwrap();
    assert_eq!(u32::from_le_bytes(back[..4].try_into().unwrap()), 0xCAFE_1234);
    unsafe {
        assert_eq!(rd(w), 0xCAFE_1234);
        assert_eq!(rd(alias_va + 64 * KIB as usize + 12), 0xDEAD_0003);
        wr(w + 4, 0x5566_7788);
        assert_eq!(rd(alias_va + 4), 0x5566_7788);
        assert!(readable(alias_va));
    }

    // Flush binds + wait + reap reclaims DeadPiece and destroys the emptied VRAM BO (O7).
    assert!(h.mem.wait_binds(u64::MAX));
    let held_vram_after = h.mem.budget(Kind::Vram).held;
    assert_eq!(
        held_vram_after, 0,
        "emptied dedicated VRAM chunk should be destroyed via DeadPiece reap: before={held_vram_before} after={held_vram_after}"
    );
    h.mem.decommit(&blk_a).unwrap();
}

#[test]
fn subrange_split_demote_and_vram_chunk_compaction_reclaim_bo() {
    let h = harness(small_cfg()); // chunk_size = 16 MiB
    if !h.mem.has_kind(Kind::Vram) || !h.mem.has_kind(Kind::GttWriteCombined) || !h.mem.supports_host_alias() {
        return;
    }
    let w = window(128 * MIB);
    // Commit two 8 MiB blocks in chunk 1 (16 MiB full), and one 4 MiB block in chunk 2 -> 2 x 16 MiB = 32 MiB VRAM held.
    let blk1 = h.mem.commit_prot(Kind::Vram, w, 8 * MIB, Prot::ReadWrite).expect("commit 1");
    let blk2 = h.mem.commit_prot(Kind::Vram, w + 16 * MIB as usize, 8 * MIB, Prot::ReadWrite).expect("commit 2");
    let blk3 = h.mem.commit_prot(Kind::Vram, w + 32 * MIB as usize, 4 * MIB, Prot::ReadWrite).expect("commit 3");
    h.fill(w, 64 * KIB, 0x1111_2222);
    h.fill(w + 2 * MIB as usize, 64 * KIB, 0x3333_4444);
    h.fill(w + 6 * MIB as usize, 64 * KIB, 0x5555_6666);
    h.fill(w + 32 * MIB as usize, 64 * KIB, 0x7777_8888);
    assert_eq!(h.mem.budget(Kind::Vram).held, 32 * MIB);

    // 1. Demote interior 64 KiB-aligned sub-range [w + 2 MiB, w + 6 MiB) of coarse 8 MiB `blk1` to GTT-WC,
    //    and demote `blk2` (8 MiB) to GTT-WC -> frees 12 MiB inside chunk 1!
    let demote = h
        .mem
        .migrate_ranges(&[
            (w + 2 * MIB as usize, 4 * MIB, Kind::GttWriteCombined),
            (w + 16 * MIB as usize, 8 * MIB, Kind::GttWriteCombined),
        ])
        .expect("split demote + demote blk2 in one batch");
    assert_eq!(demote.stats.bytes_migrated, 12 * MIB);
    assert_eq!(demote.migrated.len(), 2);
    assert_eq!(h.mem.migrate_submits(), 1, "two ranges, one DMA submit (#235)");
    assert!(h.mem.wait_binds(u64::MAX));

    assert_eq!(h.mem.kinds_in(w, 2 * MIB), vec![Kind::Vram]);
    assert_eq!(h.mem.kinds_in(w + 2 * MIB as usize, 4 * MIB), vec![Kind::GttWriteCombined]);
    assert_eq!(h.mem.kinds_in(w + 6 * MIB as usize, 2 * MIB), vec![Kind::Vram]);

    // 2. Compact `blk3` (4 MiB in chunk 2) into chunk 1's 12 MiB free space -> empties chunk 2 to 0% and destroys its 16 MiB BO!
    let st3 = h.mem.migrate_ranges(&[(w + 32 * MIB as usize, 4 * MIB, Kind::Vram)]).expect("compact vram").stats;
    assert_eq!(st3.bytes_migrated, 4 * MIB);
    assert!(h.mem.wait_binds(u64::MAX));
    assert_eq!(h.mem.budget(Kind::Vram).held, 16 * MIB, "compacted chunk 2 BO must be freed back to Vulkan");
    assert_eq!(h.mem.kinds_in(w + 32 * MIB as usize, 4 * MIB), vec![Kind::Vram]);
    unsafe {
        assert_eq!(rd(w), 0x1111_2222);
        assert_eq!(rd(w + 2 * MIB as usize), 0x3333_4444);
        assert_eq!(rd(w + 6 * MIB as usize), 0x5555_6666);
        assert_eq!(rd(w + 32 * MIB as usize), 0x7777_8888);
    }

    h.mem.decommit(&blk1).unwrap();
    h.mem.decommit(&blk2).unwrap();
    h.mem.decommit(&blk3).unwrap();
}

/// `#235`: many ranges, one DMA submit and one wait. Ranges that are aliases of the same slice copy it
/// once; a range with nothing in VRAM is not reported as migrated; a range refused on its own does not
/// fail the batch; and the bytes and CPU protections survive.
#[test]
fn migrate_ranges_batches_many_ranges_into_one_submit_and_shares_aliased_slices_235() {
    let h = harness(small_cfg());
    if !h.mem.has_kind(Kind::Vram) || !h.mem.has_kind(Kind::GttWriteCombined) || !h.mem.supports_host_alias() {
        return;
    }
    let w = window(256 * MIB);
    let blk = h.mem.commit_prot(Kind::Vram, w, 9 * MIB, Prot::ReadWrite).expect("commit");
    let gtt = h.mem.commit_prot(Kind::GttWriteCombined, w + 16 * MIB as usize, 2 * MIB, Prot::ReadWrite).expect("gtt");
    let alias_va = w + 64 * MIB as usize;
    h.mem.view(&blk, 0, 9 * MIB, alias_va).expect("alias view");
    unsafe {
        for i in 0..9usize {
            wr(w + i * MIB as usize, 0xA000_0000 + i as u32);
        }
    }
    let before = h.mem.migrate_submits();
    // Nine 1 MiB ranges of the coarse block, one range of the alias (same slices), one already in GTT,
    // and one past anything mapped: only the VRAM ones are migrated, all in one submit.
    let mut reqs: Vec<MigrateRequest> =
        (0..9usize).map(|i| (w + i * MIB as usize, MIB, Kind::GttWriteCombined)).collect();
    reqs.push((alias_va, MIB, Kind::GttWriteCombined));
    reqs.push((w + 16 * MIB as usize, 2 * MIB, Kind::GttWriteCombined));
    reqs.push((w + 128 * MIB as usize, MIB, Kind::GttWriteCombined));
    let batch = h.mem.migrate_ranges(&reqs).expect("batch");
    assert_eq!(h.mem.migrate_submits() - before, 1, "eleven ranges, one DMA submit");
    assert_eq!(batch.stats.bytes_migrated, 9 * MIB, "the alias shares the slices: copied once");
    assert_eq!(batch.stats.mappings_updated, 18, "nine pieces and their nine alias pieces repointed");
    assert_eq!(batch.migrated.len(), 10, "nine primary ranges and the alias range; the GTT and unmapped ones are not");
    assert!(!batch.migrated.contains(&(w + 16 * MIB as usize, 2 * MIB)));
    assert_eq!(h.mem.kinds_in(w, 9 * MIB), vec![Kind::GttWriteCombined]);
    assert_eq!(h.mem.kinds_in(alias_va, 9 * MIB), vec![Kind::GttWriteCombined]);
    unsafe {
        for i in 0..9usize {
            assert_eq!(rd(w + i * MIB as usize), 0xA000_0000 + i as u32, "range {i} bytes survive the batch");
            assert_eq!(rd(alias_va + i * MIB as usize), 0xA000_0000 + i as u32);
        }
    }
    assert!(h.mem.wait_binds(u64::MAX));
    assert_eq!(h.mem.budget(Kind::Vram).held, 0, "the emptied VRAM chunk is retired");
    // A batch of one destination only, and no overlapping ranges.
    assert!(h.mem.migrate_ranges(&[(w, MIB, Kind::GttWriteCombined), (w + 4 * MIB as usize, MIB, Kind::Vram)]).is_err());
    assert!(h.mem.migrate_ranges(&[(w, 2 * MIB, Kind::GttWriteCombined), (w + MIB as usize, MIB, Kind::GttWriteCombined)]).is_err());
    h.mem.decommit(&blk).unwrap();
    h.mem.decommit(&gtt).unwrap();
}

/// `#235`, O5/O7 ordering: between `migrate_submit` and `migrate_complete` nothing is rebound or
/// retired (old slices still mapped, still VRAM, not freed even after every bind ran), the range stays
/// claimed (a decommit of it waits), and `migrate_complete` rebinds first and only then retires.
#[test]
fn migrate_submit_defers_rebind_and_retire_to_complete_and_holds_the_claim_235() {
    let h = harness(small_cfg());
    if !h.mem.has_kind(Kind::Vram) || !h.mem.has_kind(Kind::GttWriteCombined) || !h.mem.supports_host_alias() {
        return;
    }
    let w = window(64 * MIB);
    let blk = h.mem.commit_prot(Kind::Vram, w, 9 * MIB, Prot::ReadWrite).expect("commit");
    unsafe { wr(w, 0x2350_0001) };
    let held = h.mem.budget(Kind::Vram).held;
    assert_eq!(held, 9 * MIB);

    let ticket = h.mem.migrate_submit(&[(w, 9 * MIB, Kind::GttWriteCombined)]).expect("submit");
    assert!(!ticket.is_empty());
    assert_eq!(ticket.bytes(), 9 * MIB);
    // Not rebound: the title still sees VRAM at the old backing, and its bytes are readable (frozen Read).
    assert_eq!(h.mem.kinds_in(w, 9 * MIB), vec![Kind::Vram]);
    unsafe { assert_eq!(rd(w), 0x2350_0001) };
    // Not retired: every queued bind may run and the VRAM chunk is still held.
    assert!(h.mem.wait_binds(u64::MAX));
    assert_eq!(h.mem.budget(Kind::Vram).held, held, "no old slice is buried before migrate_complete");

    // The range is claimed: another operation on it waits until the batch completes.
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (mem, flag) = (&h.mem, done.clone());
    let batch = std::thread::scope(|sc| {
        let waiter = sc.spawn(|| {
            mem.decommit(&blk).unwrap();
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert!(!done.load(std::sync::atomic::Ordering::SeqCst), "a decommit of a claimed range waits for migrate_complete");
        let batch = h.mem.migrate_complete(ticket).expect("complete");
        waiter.join().unwrap();
        batch
    });
    assert!(done.load(std::sync::atomic::Ordering::SeqCst));
    assert_eq!(batch.stats.bytes_migrated, 9 * MIB);
    assert_eq!(batch.migrated, vec![(w, 9 * MIB)]);
    assert!(h.mem.wait_binds(u64::MAX));
    assert_eq!(h.mem.budget(Kind::Vram).held, 0);
}

/// `#235`: a compaction is rebound at submit with its binds gated on the GPU. GPU work submitted after
/// `migrate_submit` (as the renderer's, once the pause ends) waits for `migrate_complete` instead of
/// writing the old slice the copy already read, and its write lands in the new slice, which the CPU
/// view shows once the batch completes; the old chunk is retired.
#[test]
fn compaction_rebinds_at_submit_and_gates_later_gpu_writes_until_complete_235() {
    let h = harness(small_cfg()); // chunk_size = 16 MiB
    if !h.mem.has_kind(Kind::Vram)
        || !h.mem.has_kind(Kind::GttWriteCombined)
        || !h.mem.supports_host_alias()
    {
        return;
    }
    let w = window(128 * MIB);
    let blk1 = h
        .mem
        .commit_prot(Kind::Vram, w, 8 * MIB, Prot::ReadWrite)
        .expect("commit 1");
    let blk2 = h
        .mem
        .commit_prot(Kind::Vram, w + 16 * MIB as usize, 8 * MIB, Prot::ReadWrite)
        .expect("commit 2");
    let blk3 = h
        .mem
        .commit_prot(Kind::Vram, w + 32 * MIB as usize, 4 * MIB, Prot::ReadWrite)
        .expect("commit 3");
    let c = w + 32 * MIB as usize;
    h.fill(c, 64 * KIB, 0x2351_0001);
    h.fill(c + MIB as usize, 64 * KIB, 0x2351_0002);
    // Room in chunk 1 for the compaction.
    h.mem
        .migrate_ranges(&[(w + 16 * MIB as usize, 8 * MIB, Kind::GttWriteCombined)])
        .expect("demote blk2");
    assert!(h.mem.wait_binds(u64::MAX));
    assert_eq!(h.mem.budget(Kind::Vram).held, 32 * MIB);

    let ticket = h
        .mem
        .migrate_submit(&[(c, 4 * MIB, Kind::Vram)])
        .expect("submit compaction");
    assert_eq!(ticket.bytes(), 4 * MIB);
    // The CPU view still shows the old slice (frozen read-only), bytes intact.
    unsafe { assert_eq!(rd(c), 0x2351_0001) };
    // The rebinds are queued and flushed, but gated: the bind timeline does not reach them.
    assert!(
        !h.mem.wait_binds(50_000_000),
        "the compaction's rebinds wait for migrate_complete"
    );

    let written = std::sync::atomic::AtomicBool::new(false);
    let batch = std::thread::scope(|sc| {
        let writer = sc.spawn(|| {
            // As the renderer after the pause: waits for every bind queued so far (`bind_wait`).
            h.fill(c + 2 * MIB as usize, 64 * KIB, 0x2351_0003);
            written.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert!(
            !written.load(std::sync::atomic::Ordering::SeqCst),
            "GPU work after the submit runs only behind the gate"
        );
        let batch = h.mem.migrate_complete(ticket).expect("complete");
        writer.join().unwrap();
        batch
    });
    assert_eq!(batch.stats.bytes_migrated, 4 * MIB);
    assert_eq!(batch.migrated, vec![(c, 4 * MIB)]);
    assert!(h.mem.wait_binds(u64::MAX));
    unsafe {
        assert_eq!(rd(c), 0x2351_0001, "copied bytes survive");
        assert_eq!(rd(c + MIB as usize), 0x2351_0002);
        assert_eq!(
            rd(c + 2 * MIB as usize),
            0x2351_0003,
            "the gated GPU write landed in the new slice"
        );
    }
    assert_eq!(
        h.mem.budget(Kind::Vram).held,
        16 * MIB,
        "the emptied chunk is retired"
    );
    h.mem.decommit(&blk1).unwrap();
    h.mem.decommit(&blk2).unwrap();
    h.mem.decommit(&blk3).unwrap();
}

/// `#235`: a batch with nothing to move completes at once and an empty batch is a no-op.
#[test]
fn migrate_ranges_with_nothing_in_vram_copies_nothing_235() {
    let h = harness(small_cfg());
    if !h.mem.has_kind(Kind::Vram) || !h.mem.has_kind(Kind::GttWriteCombined) {
        return;
    }
    let w = window(64 * MIB);
    let before = h.mem.migrate_submits();
    assert_eq!(h.mem.migrate_ranges(&[]).unwrap(), BatchStats::default());
    let blk = h.mem.commit_prot(Kind::GttWriteCombined, w, 2 * MIB, Prot::ReadWrite).expect("gtt");
    let t = h.mem.migrate_submit(&[(w, 2 * MIB, Kind::GttWriteCombined), (w + 8 * MIB as usize, MIB, Kind::GttWriteCombined)]).unwrap();
    assert!(t.is_empty());
    let batch = h.mem.migrate_complete(t).unwrap();
    assert!(batch.migrated.is_empty() && batch.stats.bytes_migrated == 0);
    assert_eq!(h.mem.migrate_submits(), before, "nothing copied, nothing submitted");
    h.mem.decommit(&blk).unwrap();
}

/// `#234`: `read_backing` copies with the state lock released, under a claim on the range and its
/// chunks. A read spanning two mappings returns both pieces in order; readers racing remaps of other
/// views of the same pool stay correct; and the claim is gone once a read returns (an unview of the
/// range right after does not wait on it).
#[test]
fn read_backing_claims_and_releases_the_range_across_pieces_and_concurrent_remaps_234() {
    let h = harness(small_cfg());
    let w = window(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    let a = w;
    let b = w + 64 * KIB as usize;
    h.mem.pool_view_gpu_only(pool, 0, 64 * KIB, a, None).unwrap();
    h.mem.pool_view_gpu_only(pool, MIB, 64 * KIB, b, None).unwrap();
    h.fill(a + 60 * KIB as usize, 4 * KIB, 0x2340_0001);
    h.fill(b, 4 * KIB, 0x2340_0002);
    let read_both = |mem: &umem::Memory| {
        let mut v = vec![0u8; 8 * KIB as usize];
        mem.read_backing(a + 60 * KIB as usize, &mut v).unwrap();
        let words: Vec<u32> = v.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        assert!(words[..1024].iter().all(|&x| x == 0x2340_0001), "first piece");
        assert!(words[1024..].iter().all(|&x| x == 0x2340_0002), "second piece");
    };
    read_both(&h.mem);
    let other = w + 32 * MIB as usize;
    std::thread::scope(|s| {
        s.spawn(|| {
            for _ in 0..2000 {
                read_both(&h.mem);
            }
        });
        for _ in 0..200 {
            h.mem.pool_view_gpu_only(pool, 2 * MIB, 64 * KIB, other, None).unwrap();
            h.mem.unview(other, 64 * KIB).unwrap();
        }
    });
    // No claim left behind: the range unviews at once and reads as not umem's afterwards.
    h.mem.unview(a, 128 * KIB).unwrap();
    let mut v = [0u8; 8];
    assert!(h.mem.read_backing(a, &mut v).is_err());
    h.mem.destroy_pool(pool).unwrap();
}
