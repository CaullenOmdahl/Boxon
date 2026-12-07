//! Sparse-window mode: device address == title address + constant.
mod common;
use common::*;
use std::time::Instant;
use ash::vk;
use umem::*;

fn cfg() -> Config { small_cfg() }

/// The title window (flatimpl): one sparse buffer from title address 0 to `1 << TITLE_ADDRESS_BITS`
/// whose byte `a` is title address `a`, where every mapping below that end lands; shaders read title
/// memory through views of it (vkback `flatviews.rs`).
#[test]
fn the_title_window_holds_every_title_address_at_its_own_offset() {
    let h = harness(cfg());
    let (buffer, da) = h.mem.title_window().expect("a title window in sparse mode");
    assert_eq!(h.mem.title_window(), Some((buffer, da)), "made once");
    // (window_low may lie past 2^37: the pid spreads it over 4 TiB.)
    let w = (0x18_0000_0000usize..1 << TITLE_ADDRESS_BITS).step_by(0x1000_0000).find_map(|a| reserve(Some(a), 64 * MIB).ok()).unwrap();
    let a = h.mem.commit(Kind::GttCached, w, 4 * MIB).unwrap();
    let l = h.mem.locate(w + 4096).unwrap();
    assert_eq!(l.buffer, buffer, "a mapping below the window's end lands in the title window");
    assert_eq!(l.offset, w as u64 + 4096);
    assert_eq!(l.device_address, da + w as u64 + 4096);
    assert_eq!(h.mem.device_bias(), da);
    h.mem.decommit(&a).unwrap();
}

#[test]
fn device_address_is_title_address_plus_constant() {
    let h = harness(cfg());
    let w = window_low(256 * MIB);
    let mut bias = None;
    for kind in Kind::ALL {
        let a = h.mem.commit(kind, w, 4 * MIB).unwrap();
        let b = h.mem.commit(kind, w + 8 * MIB as usize, 64 * KIB).unwrap();
        let bs = h.mem.device_bias();
        bias.get_or_insert(bs);
        assert_eq!(bias, Some(bs), "one constant for every window and kind");
        println!("  {kind:?}: device bias {bs:#x}, block da {:#x}", a.device_address());
        assert_eq!(a.device_address(), w as u64 + bs);
        assert_eq!(b.device_address(), w as u64 + 8 * MIB + bs);
        for off in [0usize, 4096, 4 * MIB as usize - 1, 8 * MIB as usize, 8 * MIB as usize + 65535] {
            assert_eq!(h.mem.gpu_address_of(w + off).unwrap().2, (w + off) as u64 + bs);
        }
        assert!(h.mem.gpu_address_of(w + 8 * MIB as usize + 65536).is_none());
        unsafe {
            for i in 0..1024 { wr(w + i * 4, 0xD00D_0000 + i as u32); }
            h.copy(w, w + 8 * MIB as usize, 4096);
            assert_eq!(rd(w + 8 * MIB as usize + 40), 0xD00D_000A);
            h.fill(w + MIB as usize, 4096, 0x77);
            assert_eq!(rd(w + MIB as usize + 100), 0x77);
        }
        // page-pool view: same pages at a second title address, GPU-visible there with the same constant
        if h.mem.supports_host_alias() {
            let v = w + 100 * MIB as usize;
            h.mem.view(&a, 64 * KIB, 128 * KIB, v).unwrap();
            assert_eq!(h.mem.gpu_address_of(v).unwrap().2, v as u64 + bs);
            unsafe {
                wr(w + 64 * KIB as usize + 8, 0x1111);
                assert_eq!(rd(v + 8), 0x1111);
                h.fill(v + 4096, 4096, 0x2222); // GPU writes through the second address
                assert_eq!(rd(w + 64 * KIB as usize + 4096), 0x2222);
                h.copy(v + 8192, w + 3 * MIB as usize, 4096); // and reads through it
                h.fill(w + 64 * KIB as usize + 8192, 4096, 0x3333);
                h.copy(v + 8192, w + 3 * MIB as usize, 4096);
                assert_eq!(rd(w + 3 * MIB as usize), 0x3333);
                // re-point the second window
                h.mem.view(&a, 2 * MIB, 128 * KIB, v).unwrap();
                wr(w + 2 * MIB as usize + 16, 0x4444);
                h.copy(v, w + 3 * MIB as usize + 4096, 4096);
                assert_eq!(rd(v + 16), 0x4444);
                assert_eq!(rd(w + 3 * MIB as usize + 4096 + 16), 0x4444);
            }
            h.mem.unview(v, 128 * KIB).unwrap();
            assert!(h.mem.gpu_address_of(v).is_none());
        }
        h.mem.decommit(&a).unwrap();
        h.mem.decommit(&b).unwrap();
        assert!(h.mem.gpu_address_of(w).is_none());
        // recommit at the same address
        let c = h.mem.commit(kind, w, MIB).unwrap();
        assert_eq!(c.device_address(), w as u64 + bs);
        h.fill(w, 4096, 9);
        unsafe { assert_eq!(rd(w), 9); }
        h.mem.decommit(&c).unwrap();
    }
}

#[test]
fn sparse_pool_views_two_addresses() {
    let h = harness(cfg());
    if !h.mem.supports_host_alias() {
        println!("  skipped: driver rejects MEM_MAPPED host-pointer aliasing (ANONONLY)");
        return;
    }
    let w = window_low(256 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 256 * MIB, 4 * MIB).unwrap();
    h.mem.pool_view(pool, 4 * MIB, 64 * KIB, w).unwrap();
    h.mem.pool_view(pool, 4 * MIB, 64 * KIB, w + 128 * MIB as usize).unwrap();
    let bs = h.mem.device_bias();
    assert_eq!(h.mem.gpu_address_of(w).unwrap().2, w as u64 + bs);
    assert_eq!(h.mem.gpu_address_of(w + 128 * MIB as usize).unwrap().2, (w + 128 * MIB as usize) as u64 + bs);
    h.fill(w + 12, 64, 0xCAFE);
    unsafe { assert_eq!(rd(w + 128 * MIB as usize + 12), 0xCAFE); }
    h.mem.destroy_pool(pool).unwrap();
}

#[test]
fn sparse_timings() {
    let h = harness(cfg());
    let w = window_low(512 * MIB);
    let blk = h.mem.commit(Kind::GttCached, w, 8 * MIB).unwrap();
    let n = 300;
    if h.mem.supports_host_alias() {
        let t = Instant::now();
        for i in 0..n { h.mem.view(&blk, (i % 64) as u64 * 64 * KIB, 64 * KIB, w + 64 * MIB as usize).unwrap(); }
        println!("  sparse mode view (mmap + bind + fence wait), 64 KiB: {:.1} us each", t.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    let t = Instant::now();
    for i in 0..n {
        let b = h.mem.commit(Kind::GttCached, w + 128 * MIB as usize, 64 * KIB).unwrap();
        h.mem.decommit(&b).unwrap();
        std::hint::black_box(i);
    }
    println!("  sparse mode commit+decommit 64 KiB: {:.1} us per pair", t.elapsed().as_secs_f64() * 1e6 / n as f64);
    h.mem.decommit(&blk).unwrap();
}

/// A view longer than its run (`locate_span` past `span_of`): the committed bytes that follow in title address,
/// whatever chunk and chunk offset back them, up to the first hole (`committed_from`).
#[test]
fn sparse_span_crosses_runs_up_to_a_hole() {
    let h = harness(cfg());
    if !h.mem.supports_host_alias() {
        println!("  skipped: driver rejects MEM_MAPPED host-pointer aliasing (ANONONLY)");
        return;
    }
    let w = window_low(64 * MIB);
    let a = h.mem.commit(Kind::GttCached, w, MIB).unwrap();
    let b = h.mem.commit(Kind::GttCached, w + 2 * MIB as usize, MIB).unwrap();
    let v = w + 32 * MIB as usize;
    let at = |i: usize| v + i * 64 * KIB as usize;
    // Eight 64 KiB views in a row, each its own run: every other one from the second block, the rest from
    // the first block at falling offsets.
    for i in 0..8usize {
        let blk = if i % 2 == 0 { &a } else { &b };
        h.mem.view(blk, (7 - i) as u64 * 64 * KIB, 64 * KIB, at(i)).unwrap();
    }
    assert_eq!(h.mem.span_of(at(0)), Some(64 * KIB), "one run per view");
    let span = |p: usize, len: u64| h.mem.locate_span(p, len).map(|l| l.remaining);
    assert_eq!(span(at(0), 8 * 64 * KIB), Some(8 * 64 * KIB));
    assert_eq!(span(at(1) + 4096, 64 * MIB), Some(7 * 64 * KIB - 4096), "ends where the views end");
    assert_eq!(span(at(0), 64 * KIB), Some(64 * KIB), "no longer than the run: the run");
    let (hole_off, hole_len) = if cfg!(windows) { (0usize, 64 * KIB) } else { (8192usize, 4096u64) };
    h.mem.unview(at(3) + hole_off, hole_len).unwrap();
    assert_eq!(span(at(0), 8 * 64 * KIB), Some(3 * 64 * KIB + hole_off as u64), "a hole ends it");
    let after_off = hole_off + hole_len as usize;
    assert_eq!(span(at(3) + after_off, 64 * MIB), Some(64 * KIB - after_off as u64 + 4 * 64 * KIB), "after the hole");
    for i in 0..8usize { let _ = h.mem.unview(at(i), 64 * KIB); }
    h.mem.decommit(&a).unwrap();
    h.mem.decommit(&b).unwrap();
}

#[test]
fn backing_is_shared_by_views_of_the_same_pages() {
    // `backing_of` (lock-free since the streaming agent, 2026-11-27): two views of one block's pages give the same
    // backing address, the bytes left end at the view's end, and an unviewed page reads as not mapped.
    let h = harness(cfg());
    if !h.mem.supports_host_alias() {
        println!("  skipped: driver rejects MEM_MAPPED host-pointer aliasing (ANONONLY)");
        return;
    }
    let w = window_low(64 * MIB);
    let a = h.mem.commit(Kind::GttCached, w, MIB).unwrap();
    let v = w + 32 * MIB as usize;
    h.mem.view(&a, 128 * KIB, 256 * KIB, v).unwrap();
    let own = h.mem.backing_of(w + 128 * KIB as usize + 4096).unwrap();
    let other = h.mem.backing_of(v + 4096).unwrap();
    assert_eq!(own.0, other.0, "same pages, same backing");
    assert_eq!(other.1, 256 * KIB - 4096, "to the view's end");
    let next = h.mem.backing_of(w + 128 * KIB as usize + 4096 + 64 * KIB as usize).unwrap();
    assert_eq!(next.0, own.0 + 64 * KIB, "the backing follows the block's bytes");
    h.mem.unview(v, 64 * KIB).unwrap();
    assert_eq!(h.mem.backing_of(v + 4096), None, "unviewed");
    let _ = h.mem.unview(v + 64 * KIB as usize, 192 * KIB);
    h.mem.decommit(&a).unwrap();
}

#[test]
fn kinds_and_memory_without_the_state_lock() {
    // `kinds_in` walks the lookup's records over holes, `memory_of` reads a record (both lock-free since the
    // streaming agent, 2026-11-27): the same answers as the state's maps gave.
    let h = harness(cfg());
    let w = window_low(64 * MIB);
    let a = h.mem.commit(Kind::GttCached, w, MIB).unwrap();
    let b = h.mem.commit(Kind::GttWriteCombined, w + 8 * MIB as usize, MIB).unwrap();
    assert_eq!(h.mem.kinds_in(w, 16 * MIB), vec![Kind::GttCached, Kind::GttWriteCombined], "across the hole between them");
    assert_eq!(h.mem.kinds_in(w + 2 * MIB as usize, 4 * MIB), vec![], "only the hole");
    assert_eq!(h.mem.kinds_in(w + 8 * MIB as usize + 4096, 1), vec![Kind::GttWriteCombined]);
    if h.mem.supports_host_alias() {
        let v = w + 32 * MIB as usize;
        h.mem.view(&a, 128 * KIB, 256 * KIB, v).unwrap();
        let own = h.mem.memory_of(w + 128 * KIB as usize).unwrap();
        let view = h.mem.memory_of(v).unwrap();
        assert_eq!((own.0, own.1, own.3), (view.0, view.1, view.3), "a view's memory is its pages' memory");
        assert_eq!(view.2, 256 * KIB, "to the view's end");
        assert_eq!(own.2, MIB - 128 * KIB, "to the commit's end");
        let _ = h.mem.unview(v, 256 * KIB);
    }
    h.mem.decommit(&a).unwrap();
    h.mem.decommit(&b).unwrap();
}

/// Binds wait for the reader's work submitted before them (port of vkd3d-proton's sparse flush on the
/// queue timeline, `binds.rs`): a copy still in flight reads the pages a decommit and recommit at the
/// same address took away meanwhile, and later work sees the new ones.
#[test]
fn an_unbind_waits_for_reads_in_flight() {
    let h = harness(cfg());
    let d = h.mem.device().clone();
    let w = window_low(64 * MIB);
    let tl = |v| unsafe {
        let mut t = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(v);
        d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut t), None).unwrap()
    };
    let (reader, gate) = (tl(0), tl(0));
    h.mem.set_reader_timeline(reader);
    let a = h.mem.commit(Kind::GttCached, w, 64 * KIB).unwrap();
    let dst = h.mem.commit(Kind::GttCached, w + MIB as usize, 64 * KIB).unwrap();
    unsafe {
        for i in 0..16 { wr(w + i * 4, 0xAAAA_0000 + i as u32); wr(w + MIB as usize + i * 4, 0); }
        // The reader: a copy from `a` held back by `gate`, signalling the reader timeline at 1.
        let (sb, so, _) = h.mem.gpu_address_of(w).unwrap();
        let (db, d_o, _) = h.mem.gpu_address_of(w + MIB as usize).unwrap();
        let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(h.pool).command_buffer_count(1)).unwrap()[0];
        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        d.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: so, dst_offset: d_o, size: 64 }]);
        d.end_command_buffer(cb).unwrap();
        let (bt, bv) = h.mem.bind_wait().unwrap();
        let (ws, wv, st) = ([gate, bt], [1u64, bv], [vk::PipelineStageFlags::ALL_COMMANDS; 2]);
        let (ss, sv) = ([reader], [1u64]);
        let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv).signal_semaphore_values(&sv);
        let cbs = [cb];
        d.queue_submit(h.queue, &[vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws).wait_dst_stage_mask(&st)
            .signal_semaphores(&ss).push_next(&mut tsi)], vk::Fence::null()).unwrap();
        h.mem.reader_submitted(1);
        // The title takes the pages away and commits new ones (another kind: other memory) at the same address.
        h.mem.decommit(&a).unwrap();
        let b = if h.mem.supports_host_alias() {
            let b = h.mem.commit(Kind::Vram, w, 64 * KIB).unwrap();
            for i in 0..16 { wr(w + i * 4, 0xBBBB_0000 + i as u32); }
            let (bt, bv) = h.mem.bind_wait().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(d.get_semaphore_counter_value(bt).unwrap() < bv, "the unbind waits for the copy in flight");
            d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gate).value(1)).unwrap();
            assert!(h.mem.wait_binds(5_000_000_000));
            d.queue_wait_idle(h.queue).unwrap();
            assert_eq!(rd(w + MIB as usize + 8), 0xAAAA_0002, "the copy read the pages it was submitted against");
            b
        } else {
            let (bt, bv) = h.mem.bind_wait().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(d.get_semaphore_counter_value(bt).unwrap() < bv, "the unbind waits for the copy in flight");
            d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gate).value(1)).unwrap();
            assert!(h.mem.wait_binds(5_000_000_000));
            d.queue_wait_idle(h.queue).unwrap();
            assert_eq!(rd(w + MIB as usize + 8), 0xAAAA_0002, "the copy read the pages it was submitted against");
            let b = h.mem.commit(Kind::Vram, w, 64 * KIB).unwrap();
            for i in 0..16 { wr(w + i * 4, 0xBBBB_0000 + i as u32); }
            b
        };
        h.copy(w, w + MIB as usize, 64);
        assert_eq!(rd(w + MIB as usize + 8), 0xBBBB_0002, "later work reads the new pages");
        assert!(h.mem.stats().bind_flushes > 0);
        h.mem.decommit(&b).unwrap();
        h.mem.decommit(&dst).unwrap();
        d.free_command_buffers(h.pool, &cbs);
        h.mem.set_reader_timeline(vk::Semaphore::null());
        d.destroy_semaphore(reader, None);
        d.destroy_semaphore(gate, None);
    }
}

/// A chunk's memory outlives the reader's recorded work, not only its submitted work: vkback records
/// on its renderer and submits on another thread, and reaches a chunk's own memory (linear textures
/// in place) besides the windows (umem-binds.md residual, devlost-3).
#[test]
fn a_dead_chunk_waits_for_recorded_reader_work() {
    let h = harness(cfg());
    let d = h.mem.device().clone();
    let w = window_low(64 * MIB);
    let reader = unsafe {
        let mut t = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut t), None).unwrap()
    };
    h.mem.set_reader_timeline(reader);
    // Recorded work, not submitted yet, will signal 2.
    h.mem.reader_reserve(2);
    let big = h.mem.commit(Kind::GttCached, w, 32 * MIB).unwrap(); // above chunk_size: a chunk of its own
    let freed = h.mem.stats().chunks_freed;
    h.mem.decommit(&big).unwrap();
    assert!(h.mem.stats().chunks_freed > freed, "the chunk died");
    // Its memory is kept until the reader is past it (a small commit, kept to the end: its chunk also
    // serves the flushes below).
    let next = h.mem.commit(Kind::GttCached, w + 50 * MIB as usize, 64 * KIB).unwrap();
    assert_eq!(h.mem.buried(), 1);
    let flush = |at: usize| { let x = h.mem.commit(Kind::GttCached, at, 64 * KIB).unwrap(); h.mem.decommit(&x).unwrap(); assert!(h.mem.wait_binds(5_000_000_000)); };
    flush(w + 40 * MIB as usize);
    flush(w + 41 * MIB as usize);
    let expected_buried = if h.mem.supports_host_alias() { 1 } else { 3 };
    assert_eq!(h.mem.buried(), expected_buried, "the unbinding flush ran, but the recorded work did not");
    unsafe { d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(reader).value(2)).unwrap() };
    flush(w + 42 * MIB as usize);
    assert_eq!(h.mem.buried(), 0, "freed once the reader passed its reserved value");
    h.mem.decommit(&next).unwrap();
    h.mem.set_reader_timeline(vk::Semaphore::null());
    unsafe { d.destroy_semaphore(reader, None) };
}

/// The mapping system calls run outside the state lock (src/mapping.rs): threads viewing, unviewing and releasing
/// the same addresses and pool chunks at once must leave the kernel's mappings and the lookup in agreement. After
/// the churn, a GPU fill through the lookup's address must be what the CPU reads at every address still mapped.
#[test]
fn concurrent_views_keep_cpu_and_lookup_in_agreement() {
    let h = harness(cfg());
    if !h.mem.supports_host_alias() {
        println!("  skipped: driver rejects MEM_MAPPED host-pointer aliasing (ANONONLY)");
        return;
    }
    const SLOTS: usize = 8;
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
    let mem = &h.mem;
    std::thread::scope(|s| {
        for t in 0..4u64 {
            s.spawn(move || {
                let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ t;
                for _ in 0..400 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let at = w + (x as usize % SLOTS) * 64 * KIB as usize;
                    let off = (x >> 8) % 8 * 4 * MIB + (x >> 16) % 4 * 64 * KIB;
                    match (x >> 24) % 8 {
                        0..=4 => mem.pool_view(pool, off, 64 * KIB, at).unwrap(),
                        5 | 6 => mem.unview(at, 64 * KIB).unwrap(),
                        // Release a chunk other threads may be viewing (a title race; it must not break umem).
                        _ => mem.pool_release(pool, (x >> 32) % 8 * 4 * MIB, 4 * MIB).unwrap(),
                    }
                }
            });
        }
    });
    let mut checked = 0;
    for i in 0..SLOTS {
        let at = w + i * 64 * KIB as usize;
        if h.mem.locate(at).is_none() {
            continue;
        }
        h.fill(at, 4096, 0x5100 + i as u32);
        unsafe { assert_eq!(rd(at), 0x5100 + i as u32, "slot {i}: the CPU sees other pages than the lookup") };
        checked += 1;
    }
    println!("  {checked} of {SLOTS} slots mapped after the churn, all agree");
    h.mem.destroy_pool(pool).unwrap();
}

/// Flushes are prepared under the state lock and sent without it (binds.rs `prepare`, `send`): a
/// reader's `bind_wait` after a mapping operation must cover every flush prepared before it, while
/// other threads map and send; the timeline chain must complete (no number skipped or left unsent).
#[test]
fn bind_wait_covers_flushes_sent_by_other_threads() {
    let h = harness(cfg());
    if !h.mem.supports_host_alias() {
        println!("  skipped: driver rejects MEM_MAPPED host-pointer aliasing (ANONONLY)");
        return;
    }
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
    let mem = &h.mem;
    std::thread::scope(|s| {
        for t in 0..4u64 {
            s.spawn(move || {
                let mut x = 0x2545_F491_4F6C_DD1Du64 ^ (t << 7);
                for i in 0..300 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let at = w + (t as usize * 16 + x as usize % 16) * 64 * KIB as usize;
                    if x % 3 == 0 { mem.unview(at, 64 * KIB).unwrap() } else { mem.pool_view(pool, (x >> 8) % 1024 * 64 * KIB, 64 * KIB, at).unwrap() }
                    if i % 4 == 0 {
                        let prepared = mem.stats().bind_flushes;
                        let n = mem.bind_wait().map_or(0, |(_, n)| n);
                        assert!(n >= prepared, "bind_wait returned flush {n}, {prepared} were prepared before it");
                    }
                }
            });
        }
    });
    assert!(h.mem.wait_binds(2_000_000_000), "the bind timeline did not reach the last flush");
    let flushes = h.mem.stats().bind_flushes;
    assert_eq!(h.mem.bind_wait().map_or(0, |(_, n)| n), flushes, "every prepared flush sent");
    for i in 0..64usize {
        let at = w + i * 64 * KIB as usize;
        if h.mem.locate(at).is_none() { continue; }
        h.fill(at, 4096, 0x7700 + i as u32);
        unsafe { assert_eq!(rd(at), 0x7700 + i as u32, "slot {i}: the GPU wrote other pages than the CPU sees") };
    }
    h.mem.destroy_pool(pool).unwrap();
}

/// The same with umem's bind sender thread (`start_bind_sender`): the mapping threads
/// only queue and prepare, the sender sends; a reader's `bind_wait` still covers every flush prepared
/// before it, the chain completes, and the GPU sees the pages the CPU sees.
#[test]
fn bind_wait_covers_flushes_with_the_sender_thread() {
    let h = harness(cfg());
    if !h.mem.supports_host_alias() {
        println!("  skipped: driver rejects MEM_MAPPED host-pointer aliasing (ANONONLY)");
        return;
    }
    h.mem.start_bind_sender();
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
    let mem = &h.mem;
    std::thread::scope(|s| {
        for t in 0..4u64 {
            s.spawn(move || {
                let mut x = 0x2545_F491_4F6C_DD1Du64 ^ (t << 9);
                for i in 0..300 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let at = w + (t as usize * 16 + x as usize % 16) * 64 * KIB as usize;
                    if x % 3 == 0 { mem.unview(at, 64 * KIB).unwrap() } else { mem.pool_view(pool, (x >> 8) % 1024 * 64 * KIB, 64 * KIB, at).unwrap() }
                    if i % 4 == 0 {
                        let prepared = mem.stats().bind_flushes;
                        let n = mem.bind_wait().map_or(0, |(_, n)| n);
                        assert!(n >= prepared, "bind_wait returned flush {n}, {prepared} were prepared before it");
                    }
                }
            });
        }
    });
    assert!(h.mem.wait_binds(2_000_000_000), "the bind timeline did not reach the last flush");
    let flushes = h.mem.stats().bind_flushes;
    assert_eq!(h.mem.bind_wait().map_or(0, |(_, n)| n), flushes, "every prepared flush sent");
    for i in 0..64usize {
        let at = w + i * 64 * KIB as usize;
        if h.mem.locate(at).is_none() { continue; }
        h.fill(at, 4096, 0x7800 + i as u32);
        unsafe { assert_eq!(rd(at), 0x7800 + i as u32, "slot {i}: the GPU wrote other pages than the CPU sees") };
    }
    h.mem.destroy_pool(pool).unwrap();
}

/// Probe (ignored; `--ignored --nocapture`): where the state lock's hold time goes for the streaming dip's pattern,
/// 64 KiB pool views in rising order over 4 MiB chunks, then unviews (umem::lockwait spans).
#[test]
#[ignore]
fn probe_pool_view_bookkeeping() {
    let h = harness(cfg());
    let w = window_low(256 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 256 * MIB, 4 * MIB).unwrap();
    let _ = umem::lockwait::take_spans();
    for round in 0..4 {
        let t0 = std::time::Instant::now();
        for i in 0..2048usize {
            h.mem.pool_view(pool, i as u64 * 64 * KIB, 64 * KIB, w + i * 64 * KIB as usize).unwrap();
        }
        let tv = t0.elapsed();
        for i in 0..2048usize {
            h.mem.unview(w + i * 64 * KIB as usize, 64 * KIB).unwrap();
        }
        println!("  round {round}: 2048 views {:.1} µs each, then unviews {:.1} µs each", tv.as_secs_f64() * 1e6 / 2048.0, (t0.elapsed() - tv).as_secs_f64() * 1e6 / 2048.0);
        println!("  spans: {}", umem::lockwait::take_spans());
    }
    println!("  {:?}", h.mem.stats());
    h.mem.destroy_pool(pool).unwrap();
}

/// A pending bind or unbind of exactly the same range is replaced, not flushed first (binds.rs `coalesce`): the
/// title's unview + view of one address costs no vkQueueBindSparse of its own, and the GPU sees the last state.
#[test]
fn rebinding_the_same_range_coalesces() {
    let h = harness(cfg());
    if !h.mem.supports_host_alias() {
        println!("  skipped: driver rejects MEM_MAPPED host-pointer aliasing (ANONONLY)");
        return;
    }
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
    // Two views of distinct pool pages, for their contents.
    let (a, b) = (w + 32 * MIB as usize, w + 48 * MIB as usize);
    h.mem.pool_view(pool, 0, 64 * KIB, a).unwrap();
    h.mem.pool_view(pool, 4 * MIB, 64 * KIB, b).unwrap();
    h.fill(a, 4096, 0xA0A0);
    h.fill(b, 4096, 0xB0B0);
    let before = h.mem.stats().bind_flushes;
    for i in 0..100u64 {
        h.mem.pool_view(pool, (i % 2) * 4 * MIB, 64 * KIB, w).unwrap();
        h.mem.unview(w, 64 * KIB).unwrap();
    }
    h.mem.pool_view(pool, 4 * MIB, 64 * KIB, w).unwrap();
    let flushes = h.mem.stats().bind_flushes - before;
    // The GPU reads the last view's pages (b's) at w.
    h.copy(w, a + 8192, 4096);
    unsafe { assert_eq!(rd(a + 8192), 0xB0B0) };
    println!("  201 binds/unbinds of one range: {flushes} flushes");
    assert!(flushes <= 2, "{flushes} flushes: the same range was not coalesced");
    h.mem.destroy_pool(pool).unwrap();
}

/// Adjacent pool views (contiguous title range over contiguous pool pages) reach the GPU as one
/// SparseMemoryBind, and their unviews as one unbind (binds.rs `merge`); views over pages out of
/// order are not merged, and the GPU reads the right pages through both.
#[test]
fn adjacent_binds_merge_into_one() {
    let h = harness(cfg());
    if !h.mem.supports_host_alias() {
        println!("  skipped: driver rejects MEM_MAPPED host-pointer aliasing (ANONONLY)");
        return;
    }
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    let (a, b, scratch) = (w, w + 8 * MIB as usize, w + 32 * MIB as usize);
    h.mem.commit(Kind::GttCached, scratch, 4 * MIB).unwrap();
    h.fill(scratch, 4096, 0); // flushes whatever came before
    let s0 = h.mem.stats();
    // a: 64 views of 64 KiB, page i at a + i * 64 KiB (mergeable); b: the next chunk's pages in reverse.
    for i in 0..64u64 { h.mem.pool_view(pool, i * 64 * KIB, 64 * KIB, a + (i * 64 * KIB) as usize).unwrap(); }
    for i in 0..64u64 { h.mem.pool_view(pool, 4 * MIB + (63 - i) * 64 * KIB, 64 * KIB, b + (i * 64 * KIB) as usize).unwrap(); }
    unsafe {
        for i in 0..64usize {
            wr(a + i * 64 * KIB as usize + 4, 0xA000 + i as u32);
            wr(b + i * 64 * KIB as usize + 4, 0xB000 + i as u32);
        }
    }
    for i in [0usize, 1, 31, 63] {
        h.copy(a + i * 64 * KIB as usize, scratch, 4096);
        unsafe { assert_eq!(rd(scratch + 4), 0xA000 + i as u32, "view {i} of a") };
        h.copy(b + i * 64 * KIB as usize, scratch, 4096);
        unsafe { assert_eq!(rd(scratch + 4), 0xB000 + i as u32, "view {i} of b") };
    }
    let s1 = h.mem.stats();
    let (queued, sent) = (s1.binds_queued - s0.binds_queued, s1.binds_sent - s0.binds_sent);
    println!("  128 pool views: {queued} binds queued, {sent} sent");
    assert_eq!(queued, 128);
    if std::env::var_os("UMEM_BIND_MERGE").is_none_or(|v| v != "0") { assert_eq!(sent, 1 + 64, "a merged into one, b not at all"); }
    for i in 0..64usize { h.mem.unview(a + i * 64 * KIB as usize, 64 * KIB).unwrap(); }
    h.fill(scratch, 4096, 0);
    let s2 = h.mem.stats();
    println!("  64 unviews: {} queued, {} sent", s2.binds_queued - s1.binds_queued, s2.binds_sent - s1.binds_sent);
    if std::env::var_os("UMEM_BIND_MERGE").is_none_or(|v| v != "0") { assert_eq!(s2.binds_sent - s1.binds_sent, 1); }
    assert!(h.mem.gpu_address_of(a).is_none());
    h.copy(b + 5 * 64 * KIB as usize, scratch, 4096);
    unsafe { assert_eq!(rd(scratch + 4), 0xB005) };
    h.mem.destroy_pool(pool).unwrap();
}

#[test]
fn pool_view_cpu_batch_coalesces_views_unviews_and_host_ranges() {
    let h = harness(cfg());
    if !h.mem.supports_host_alias() {
        println!("  skipped: driver rejects MEM_MAPPED host-pointer aliasing (ANONONLY)");
        return;
    }
    let w = (0x10_0000_0000usize..1 << TITLE_ADDRESS_BITS)
        .step_by(0x1000_0000)
        .find_map(|a| reserve(Some(a), 64 * MIB).ok())
        .unwrap();
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    let (a, b, scratch) = (w, w + 8 * MIB as usize, w + 32 * MIB as usize);
    h.mem.commit(Kind::GttCached, scratch, 4 * MIB).unwrap();
    h.fill(scratch, 4096, 0);

    // 1. 64 adjacent 64 KiB views supplied in reverse order coalesce into 1 mapping & 1 bind.
    let s0 = h.mem.stats();
    let ops: Vec<_> = (0..64u64)
        .rev()
        .map(|i| (i * 64 * KIB, 64 * KIB, a + (i * 64 * KIB) as usize, None))
        .collect();
    h.mem.pool_view_cpu_batch(pool, &ops, false).unwrap();
    let s_mid = h.mem.stats();
    assert_eq!(s_mid.maps_entered - s0.maps_entered, 1, "64 contiguous views coalesced into 1 mapping");
    assert_eq!(h.mem.locate_span(a, 4 * MIB).map(|l| l.remaining), Some(4 * MIB));
    unsafe {
        for i in 0..64usize {
            wr(a + i * 64 * KIB as usize + 8, 0xC000 + i as u32);
        }
    }
    for i in [0usize, 17, 63] {
        h.copy(a + i * 64 * KIB as usize, scratch, 4096);
        unsafe { assert_eq!(rd(scratch + 8), 0xC000 + i as u32) };
    }
    let s1 = h.mem.stats();
    assert_eq!(s1.binds_queued - s0.binds_queued, 1, "64 contiguous views coalesced into 1 bind");

    // 2. 64 adjacent 64 KiB unviews coalesce into 1 unbind and leave the CPU range PROT_NONE.
    let unviews: Vec<_> = (0..64u64)
        .map(|i| (u64::MAX, 64 * KIB, a + (i * 64 * KIB) as usize, None))
        .collect();
    h.mem.pool_view_cpu_batch(pool, &unviews, false).unwrap();
    h.fill(scratch, 4096, 0);
    let s2 = h.mem.stats();
    assert_eq!(s2.binds_queued - s1.binds_queued, 1, "64 contiguous unviews coalesced into 1 unbind");
    assert!(h.mem.locate(a).is_none());
    assert!(!readable(a) && !readable(a + 63 * 64 * KIB as usize));

    // 3. Mixed batch: [unview(a..+128K), view(4M..+128K at a), view(0..+64K at b), unview(b..+64K)].
    h.mem.pool_view(pool, 0, 128 * KIB, a).unwrap();
    let mixed = vec![
        (u64::MAX, 64 * KIB, a, None),
        (u64::MAX, 64 * KIB, a + 64 * KIB as usize, None),
        (4 * MIB, 64 * KIB, a, None),
        (4 * MIB + 64 * KIB, 64 * KIB, a + 64 * KIB as usize, None),
        (0, 64 * KIB, b, None),
        (u64::MAX, 64 * KIB, b, None),
    ];
    h.mem.pool_view_cpu_batch(pool, &mixed, false).unwrap();
    assert_eq!(h.mem.locate_span(a, 128 * KIB).map(|l| l.remaining), Some(128 * KIB));
    unsafe { wr(a + 64 * KIB as usize + 12, 0xD123) };
    h.copy(a + 64 * KIB as usize, scratch, 4096);
    unsafe { assert_eq!(rd(scratch + 12), 0xD123) };
    assert!(h.mem.locate(b).is_none());
    assert!(!readable(b));

    // 4. Host range above TITLE_ADDRESS_BITS with is_host_range = true + fast-path repeat.
    let hw = ((1usize << 41)..(1usize << 42))
        .step_by(0x1000_0000)
        .find_map(|a| reserve(Some(a), 16 * MIB).ok())
        .unwrap();
    let host_ops = vec![
        (4 * MIB, 64 * KIB, hw, None),
        (4 * MIB + 64 * KIB, 64 * KIB, hw + 64 * KIB as usize, None),
    ];
    h.mem.pool_view_cpu_batch(pool, &host_ops, true).unwrap();
    h.mem.host_range(hw, 128 * KIB);
    unsafe { assert_eq!(rd(hw + 64 * KIB as usize + 12), 0xD123, "same backing pages visible via host window") };
    assert!(h.mem.locate_span(hw, 128 * KIB).is_some());

    // 5. Validation errors leave existing mappings intact.
    assert!(matches!(h.mem.pool_view_cpu_batch(pool, &[(1, 64 * KIB, b, None)], false), Err(Error::Invalid(_))));
    assert!(matches!(h.mem.pool_view_cpu_batch(pool, &[(0, 0, b, None)], false), Err(Error::Invalid(_))));
    assert!(matches!(h.mem.pool_view_cpu_batch(pool, &[(16 * MIB, 64 * KIB, b, None)], false), Err(Error::Invalid(_))));
    assert!(h.mem.locate(b).is_none());

    h.mem.destroy_pool(pool).unwrap();
}

#[test]
fn pool_view_gpu_only_batch_coalesces_and_maintains_exact_runs() {
    let h = harness(cfg());
    let w = (0x10_0000_0000usize..1 << TITLE_ADDRESS_BITS)
        .step_by(0x1000_0000)
        .find_map(|a| reserve(Some(a), 64 * MIB).ok())
        .unwrap();
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    let (a, b, scratch) = (w, w + 8 * MIB as usize, w + 32 * MIB as usize);
    h.mem.commit(Kind::GttCached, scratch, 4 * MIB).unwrap();
    h.fill(scratch, 4096, 0);

    // 1. 64 contiguous 64 KiB GPU-only views (reverse order) coalesce into 1 mapping & 1 bind.
    let s0 = h.mem.stats();
    let ops: Vec<_> = (0..64u64)
        .rev()
        .map(|i| (i * 64 * KIB, 64 * KIB, a + (i * 64 * KIB) as usize, None))
        .collect();
    h.mem.pool_view_gpu_only_batch(pool, &ops).unwrap();
    let s_mid = h.mem.stats();
    assert_eq!(s_mid.maps_entered - s0.maps_entered, 1, "64 contiguous GPU-only views coalesced into 1 mapping");
    assert_eq!(h.mem.span_of(a), Some(4 * MIB));
    assert_eq!(h.mem.locate_span(a, 4 * MIB).map(|l| l.remaining), Some(4 * MIB));
    assert!(h.mem.wait_binds(2_000_000_000));
    let s_bound = h.mem.stats();
    assert_eq!(s_bound.binds_queued - s0.binds_queued, 1, "64 contiguous GPU-only views coalesced into 1 bind");

    // Coalesced GPU-only unviews drop the range in 1 unbind.
    let unviews: Vec<_> = (0..64u64)
        .map(|i| (u64::MAX, 64 * KIB, a + (i * 64 * KIB) as usize, None))
        .collect();
    h.mem.pool_view_gpu_only_batch(pool, &unviews).unwrap();
    h.fill(scratch, 4096, 0);
    assert!(h.mem.locate(a).is_none());

    // 2. Interleaved gaps in the same chunk: pre-map even 64 KiB slots, then fill odd slots
    //    in rising order via GPU-only batch. `run` must match exact span lengths in O(K) updates.
    for i in (0..64u64).step_by(2) {
        h.mem.pool_view_gpu_only(pool, i * 64 * KIB, 64 * KIB, a + (i * 64 * KIB) as usize, None).unwrap();
    }
    let s_before = h.mem.stats();
    let gap_ops: Vec<_> = (1..64u64)
        .step_by(2)
        .map(|i| (i * 64 * KIB, 64 * KIB, a + (i * 64 * KIB) as usize, None))
        .collect();
    h.mem.pool_view_gpu_only_batch(pool, &gap_ops).unwrap();
    let s_after = h.mem.stats();
    assert!(
        s_after.run_updates - s_before.run_updates <= 64,
        "rising multi-piece batch updated runs in O(K) ({} updates)",
        s_after.run_updates - s_before.run_updates
    );
    for i in 0..64usize {
        let at = a + i * 64 * KIB as usize;
        let expected = (64 - i) as u64 * 64 * KIB;
        assert_eq!(h.mem.span_of(at), Some(expected), "exact run at slot {i}");
        assert_eq!(h.mem.locate_span(at, expected).map(|l| l.remaining), Some(expected));
    }

    if h.mem.supports_host_alias() {
        // GPU writes through the coalesced GPU-only view are visible at a CPU view of the same pool pages.
        h.mem.pool_view(pool, 33 * 64 * KIB, 64 * KIB, b).unwrap();
        h.fill(a + 33 * 64 * KIB as usize, 4096, 0xE55E);
        unsafe { assert_eq!(rd(b), 0xE55E) };
        h.mem.unview(b, 64 * KIB).unwrap();

        // 3. Same O(K) run invariant when pool_view_cpu_batch fills interleaved gaps in rising order.
        let c = w + 16 * MIB as usize;
        for i in (0..32u64).step_by(2) {
            h.mem.pool_view(pool, 4 * MIB + i * 64 * KIB, 64 * KIB, c + (i * 64 * KIB) as usize).unwrap();
        }
        let s_cpu0 = h.mem.stats();
        let cpu_gap_ops: Vec<_> = (1..32u64)
            .step_by(2)
            .map(|i| (4 * MIB + i * 64 * KIB, 64 * KIB, c + (i * 64 * KIB) as usize, None))
            .collect();
        h.mem.pool_view_cpu_batch(pool, &cpu_gap_ops, false).unwrap();
        let s_cpu1 = h.mem.stats();
        assert!(
            s_cpu1.run_updates - s_cpu0.run_updates <= 32,
            "cpu batch updated runs in O(K) ({} updates)",
            s_cpu1.run_updates - s_cpu0.run_updates
        );
        for i in 0..32usize {
            let at = c + i * 64 * KIB as usize;
            let expected = (32 - i) as u64 * 64 * KIB;
            assert_eq!(h.mem.span_of(at), Some(expected), "exact CPU batch run at slot {i}");
        }
    } else {
        assert!(matches!(h.mem.pool_view(pool, 33 * 64 * KIB, 64 * KIB, b), Err(Error::Invalid(_))));
    }

    h.mem.destroy_pool(pool).unwrap();
}

#[test]
fn rising_single_views_cap_backward_run_updates_while_locate_span_stays_full() {
    let h = harness(cfg());
    let w = (0x10_0000_0000usize..1 << TITLE_ADDRESS_BITS)
        .step_by(0x1000_0000)
        .find_map(|a| reserve(Some(a), 16 * MIB).ok())
        .unwrap();
    let pool = h.mem.create_pool(Kind::GttCached, 8 * MIB, 4 * MIB).unwrap();
    let a = w;

    let s_before = h.mem.stats();
    for i in 0..64u64 {
        h.mem
            .pool_view_gpu_only(pool, i * 64 * KIB, 64 * KIB, a + (i * 64 * KIB) as usize, None)
            .unwrap();
    }
    let s_after = h.mem.stats();
    let updates = s_after.run_updates - s_before.run_updates;
    assert!(
        updates <= 64 * 16,
        "expected linear capped run updates (<= 1024), got {updates}"
    );
    assert_eq!(
        h.mem.locate_span(a, 64 * 64 * KIB).map(|l| l.remaining),
        Some(64 * 64 * KIB),
        "locate_span must still traverse full contiguous span via committed_from"
    );

    h.mem.destroy_pool(pool).unwrap();
}

#[test]
fn map_gen_increments_on_mapping_and_unview() {
    let h = harness(cfg());
    let w = window_low(16 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 2 * MIB, MIB).unwrap();
    let g0 = h.mem.map_gen();
    h.mem.pool_view_gpu_only(pool, 0, 64 * KIB, w, None).unwrap();
    let g1 = h.mem.map_gen();
    assert!(g1 > g0, "map_gen must advance on pool view ({g0} -> {g1})");
    h.mem.unview(w, 64 * KIB).unwrap();
    let g2 = h.mem.map_gen();
    assert!(g2 > g1, "map_gen must advance on unview ({g1} -> {g2})");
    h.mem.destroy_pool(pool).unwrap();
}

#[test]
fn unview_batch_coalesces_adjacent_unviews_under_single_lock() {
    let h = harness(cfg());
    let w = window_low(16 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 4 * MIB, 2 * MIB).unwrap();
    let ops: Vec<(u64, u64, usize, Option<Kind>)> = (0..8u64)
        .map(|i| (i * 64 * KIB, 64 * KIB, w + (i * 64 * KIB) as usize, None))
        .collect();
    h.mem.pool_view_cpu_batch(pool, &ops, false).unwrap();
    let unviews: Vec<(usize, u64)> = (0..8u64)
        .map(|i| (w + (i * 64 * KIB) as usize, 64 * KIB))
        .collect();
    h.mem.unview_batch(&unviews).unwrap();
    for (addr, _) in unviews {
        assert!(h.mem.gpu_address_of(addr).is_none());
    }
    h.mem.destroy_pool(pool).unwrap();
}
