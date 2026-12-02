//! Offline replay of a captured frame with its shader containers.
use frame::replay::Replayer;
use frame::scan::Scan;
use std::collections::HashSet;
use std::path::PathBuf;
use vkback::shader::Tools;
use vkback::{Config, VulkanBackend};

const USAGE: &str = concat!(
    "Usage: vk-replay <capture> --containers DIR [--present N] [--first N]\n",
    "                 [--lists 0xA,0xB] [--reference 0xRES,...] [--closure N]\n",
    "                 [--dump 0xRES,...] [--out DIR]",
);

fn usage_error(message: &str) -> ! {
    eprintln!("vk-replay: {message}\n{USAGE}");
    std::process::exit(2);
}

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}
fn f16(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => if m == 0.0 { f32::INFINITY } else { f32::NAN },
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if s == 1 { -v } else { v }
}

fn main() {
    let mut a = std::env::args().skip(1).peekable();
    let (mut folder, mut present, mut lists, mut refs): (Option<PathBuf>, u32, HashSet<u64>, Vec<u64>) = (None, 3u32, HashSet::new(), vec![]);
    let mut dumps: Vec<u64> = vec![];
    let mut closure: Option<usize> = None;
    let mut first = 0u32; // 1-based first present to replay with GPU work (0: only `present`)
    let mut out = std::env::temp_dir().join("vk-frame");
    let mut containers = None;
    while let Some(x) = a.next() {
        match x.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            "--first" => first = a.next().unwrap().parse().unwrap(),
            "--present" => present = a.next().unwrap().parse().unwrap(),
            "--lists" => lists = a.next().unwrap().split(',').map(hex).collect(),
            "--reference" => refs = a.next().unwrap().split(',').map(hex).collect(),
            "--closure" => closure = Some(a.next().unwrap().parse().unwrap()),
            "--dump" => dumps = a.next().unwrap().split(',').map(hex).collect(),
            "--out" => out = PathBuf::from(a.next().unwrap()),
            "--containers" => {
                let path = a.next_if(|value| !value.is_empty() && !value.starts_with('-'))
                    .unwrap_or_else(|| usage_error("--containers requires a directory path"));
                containers = Some(PathBuf::from(path));
            }
            p => folder = Some(PathBuf::from(p)),
        }
    }
    let containers = containers.unwrap_or_else(|| usage_error("missing required --containers DIR"));
    let folder = folder.unwrap_or_else(|| usage_error("missing capture directory"));
    if let Err(e) = std::fs::read_dir(&containers) {
        usage_error(&format!("cannot open shader container directory {}: {e}", containers.display()));
    }
    let scan = Scan::open(&folder).unwrap_or_else(|e| {
        eprintln!("vk-replay: cannot open capture {}: {e}", folder.display());
        std::process::exit(1);
    });
    let scan: &'static Scan = Box::leak(Box::new(scan));
    let mut rep = Replayer::new(scan).unwrap();
    if let Some(target) = closure {
        let addr = frame::addr::AddrIndex::new(scan, rep.snapshot_ranges.clone(), present - 1);
        let mut b = frame::passes::PassBuilder::new(scan, &addr);
        rep.run(present - 1, &mut b);
        let g = frame::passes::Graph::build(b, &rep.textures);
        let order = g.closure(target);
        for &i in &order {
            lists.insert(g.passes[i].list);
        }
        println!("closure of pass #{target}: {} passes in {} lists", order.len(), lists.len());
        rep = Replayer::new(scan).unwrap();
    }
    if !lists.is_empty() {
        rep.only_lists = Some(lists.clone());
    }
    let shaders = scan.objects.shaders.iter().map(|s| (s.stage.clone(), s.hash.iter().map(|b| format!("{b:02x}")).collect())).collect();
    std::fs::create_dir_all(&out).unwrap();
    // The capture's containers as files; the translations in one database in the output folder.
    let tools = Tools::offline(
        vkback::shader::Containers::Dir(containers.clone()),
        out.join("shader-cache").join("replay.sqlite"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/translate/target/release/translate-dir").into(),
        concat!(env!("CARGO_MANIFEST_DIR"), "/tools/dxil-probe").into(),
    );
    let heap_slots = std::env::var("VKB_HEAP_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(1_245_184);
    let cfg = Config { tools, capture: folder.clone(), shaders, skip_upload: refs.iter().copied().collect(), heap_slots, heap_addrs: scan.objects.iter().filter(|o| matches!(o.kind, frame::objects::Kind::Heap { .. })).filter_map(|o| o.addresses.first().map(|a| (o.id, *a))).collect() };
    if let Ok(h) = std::env::var("VKB_TEST_SHADER") {
        let idx = scan.objects.shaders.iter().position(|s| s.hash.iter().map(|b| format!("{b:02x}")).collect::<String>() == h).expect("shader hash") as u32;
        let tools = &cfg.tools;
        let st = &cfg.shaders[idx as usize];
        tools.prepare(&[st.clone()]);
        let mut be = VulkanBackend::new(cfg).unwrap();
        for g in [(1, 1, 1), (1, 1, 1)] {
            println!("test dispatch {g:?}: {:?} ms", be.test_dispatch(idx, g));
        }
        for (k, v) in &be.issues { println!("  issue {} {k}", v.n); }
        return;
    }
    // Event decoding alone (a backend that does nothing): the replay-only floor of record+submit.
    if std::env::var("VKB_NOP_TIMING").is_ok() {
        struct Nop;
        impl frame::backend::Backend for Nop {}
        let mut r2 = Replayer::new(scan).unwrap();
        let t = std::time::Instant::now();
        for p in (if first > 0 { first } else { present })..=present {
            r2.run(p - 1, &mut Nop);
        }
        println!("timing: decode only (no-op backend) {:.2} s", t.elapsed().as_secs_f64());
    }
    // Dry run: which title memory do the lists use?
    let t_col = std::time::Instant::now();
    let addr = frame::addr::AddrIndex::new(scan, rep.snapshot_ranges.clone(), present - 1);
    let mut col = vkback::collect::Collector::new(scan, &addr);
    for p in (if first > 0 { first } else { present })..=present {
        rep.run(p - 1, &mut col);
    }
    println!("timing: dry-run collector {:.2} s", t_col.elapsed().as_secs_f64());
    let col_ranges = col.ranges.clone();
    let ranges = vkback::tmem::merge(&col.ranges);
    let total: u64 = ranges.iter().map(|r| r.1 - r.0).sum();
    println!("memory: {} ranges, {} MiB ({} addresses without a resource), first submit seq {:?}", ranges.len(), total >> 20, col.unsized_addresses, col.first_submit_seq);
    if let Ok(v) = std::env::var("VKB_PROBE") {
        let a = u64::from_str_radix(v.trim_start_matches("0x"), 16).unwrap();
        println!("probe {a:#x}: in merged ranges {:?}; in raw {:?}", ranges.iter().find(|r| r.0 <= a && a < r.1), col_ranges.iter().find(|r| r.0 <= a && a < r.0 + r.1.max(1)));
    }
    {
        let wanted: Vec<(String, String)> = col.pipelines.iter().flat_map(|p| p.shaders.iter().map(|(_, i)| cfg.shaders[*i as usize].clone())).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        let t = std::time::Instant::now();
        let n = cfg.tools.prepare(&wanted);
        println!("shaders: {} wanted, {} translated now in {:.1} s", wanted.len(), n, t.elapsed().as_secs_f64());
    }
    if std::env::var("VKB_DRY").is_ok() {
        return;
    }
    let seq = col.first_submit_seq.unwrap_or(u64::MAX);
    let mut prov = rep;
    let mut rep = Replayer::new(scan).unwrap();
    if !lists.is_empty() {
        rep.only_lists = Some(lists);
    }
    eprintln!("[stage] second replayer ready");
    let m = std::sync::Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).unwrap());
    let dev = vkback::dev::Dev::from_umem(m.clone()).unwrap();
    eprintln!("[stage] umem + dev ready");
    let mut tm = vkback::tmem::TitleMemory::new(m.clone());
    let t = std::time::Instant::now();
    let n = tm.restore(scan, &col_ranges, seq, 384 << 20).unwrap();
    println!("restored {} MiB in {:.1} s", n >> 20, t.elapsed().as_secs_f64());
    let to_seq = scan.presents[present as usize - 1].seq;
    let t = std::time::Instant::now();
    let (wb, wn) = tm.collect_writes(scan, seq, to_seq).unwrap();
    println!("CPU writes after the restore: {wn} events, {} MiB, collected in {:.1} s", wb >> 20, t.elapsed().as_secs_f64());
    if std::env::var("VKB_PREAPPLY").is_ok() {
        println!("pre-applied {} MiB of CPU writes (end-of-present state)", tm.apply_until(u64::MAX) >> 20);
    }
    eprintln!("[stage] restored");
    let mut be = VulkanBackend::with_dev(cfg, dev, Some(tm)).unwrap();
    if std::env::var("VKB_NO_RTBUILD").is_ok() {
        // As the D3D12 path with the structure builder off: its dispatches are dropped.
        let o = std::process::Command::new(concat!(env!("CARGO_MANIFEST_DIR"), "/translate/target/release/translate-dir")).arg("--spilled").arg(&containers).output().unwrap();
        be.skip_hashes = String::from_utf8_lossy(&o.stdout).lines().map(|l| l.trim().to_string()).collect();
        println!("structure builder off: {} compute shaders", be.skip_hashes.len());
    }
    // Title-memory textures: one restore pass over the capture for all of them (the lazy path walks
    // memory.bin and events.bin once per texture, about 140 ms each). Same pages, same sequence number,
    // so the same bytes. VKB_TEX_LAZY=1 keeps the per-texture path.
    let tex_ranges: Vec<(u64, u64)> = prov
        .textures
        .values()
        .filter_map(|i| match i.source { frame::texture::Source::TitleMemory { address, tiled_bytes } => Some((address, tiled_bytes)), _ => None })
        .collect();
    let tex_bytes: u64 = tex_ranges.iter().map(|r| r.1).sum();
    let pre = if std::env::var("VKB_TEX_LAZY").is_err() && tex_bytes < (1 << 30) {
        let t = std::time::Instant::now();
        let m = frame::memrestore::restore_ranges(scan, &tex_ranges, prov.contents_seq).ok();
        println!("timing: texture memory prefetch {} textures, {} MiB tiled, {:.2} s", tex_ranges.len(), tex_bytes >> 20, t.elapsed().as_secs_f64());
        m
    } else {
        None
    };
    be.set_texture_provider(Box::new(move |k| {
        let info = prov.textures.get(k)?.clone();
        if let (Some(m), frame::texture::Source::TitleMemory { address, tiled_bytes }) = (&pre, &info.source) {
            let mut tiled = vec![0u8; *tiled_bytes as usize];
            let c = if m.read(*address, &mut tiled) { info.detile(&tiled).ok() } else { None };
            return Some((info, c));
        }
        let c = prov.texture_contents_key(k);
        Some((info, c))
    }));
    eprintln!("[stage] backend ready");
    println!("device: {}", be.d.name);
    let t_run = std::time::Instant::now();
    for p in (if first > 0 { first } else { present })..=present {
        let (t, before) = (std::time::Instant::now(), be.prof_map());
        rep.run(p - 1, &mut be);
        println!("timing: present {p} record+submit {:.3} s", t.elapsed().as_secs_f64());
        if first > 0 {
            let mut d: Vec<_> = be.prof_map().iter().map(|(k, v)| (*k, v.0 - before.get(k).map_or(0.0, |b| b.0), v.1 - before.get(k).map_or(0, |b| b.1))).filter(|x| x.2 > 0).collect();
            d.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (k, t, n) in d {
                println!("  present {p} prof {t:>8.3} s {n:>8}x  {k}");
            }
        }
    }
    let t_rec = t_run.elapsed().as_secs_f64();
    be.finish();
    println!("timing: record+submit {:.2} s, +gpu drain {:.2} s total, {} submits, mode {}", t_rec, t_run.elapsed().as_secs_f64(), be.submits, if std::env::var("VKB_SYNC_OPS").is_ok() { "per-op" } else { "batched" });
    be.finish();
    let gpu = be.gpu_seconds();
    println!("timing: GPU busy (timestamp pairs) {:?} s", gpu);
    for (k, t, n) in be.gpu_classes() {
        println!("  gpu {t:>8.4} s {n:>6}x  {k}");
    }
    println!("sync: precise {} {:?}", std::env::var("VKB_SYNC").map_or(true, |v| v != "global"), be.sync_stats);
    for l in be.gpu_dispatch_report() {
        println!("  {l}");
    }
    let st = m.stats();
    println!("umem: spills {}, VRAM budget {:?}", st.spills, m.budget(umem::Kind::Vram));
    let mut acc: Vec<_> = be.prof_map().iter().map(|(k, v)| (*k, *v)).collect();
    acc.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
    for (k, (t, n)) in acc {
        println!("  prof {t:>8.2} s {n:>8}x  {k}");
    }
    println!("dispatches {} draws {} indirect {}", be.dispatches, be.draws, be.indirects);
    println!("slot writes {} of which rewrites of an already written slot {}", be.slot_writes.0, be.slot_writes.1);
    be.diff_report();
    println!("CPU writes applied: {} MiB", be.applied_bytes() >> 20);
    println!("per-list status:");
    for st in &be.status {
        println!("  list {:#x}: {} dispatches, {} draws, {} indirect; issues {:?}", st.list, st.dispatches, st.draws, st.indirects, st.issues);
    }
    for (k, i) in &be.issues {
        println!("  issue {:>6}  {k}  e.g. {}", i.n, i.examples_line());
    }
    let dumps = if dumps == [0] { be.touched.clone() } else { dumps };
    for r in dumps {
        match be.read_image(r) {
            Ok((got, d)) => {
                let (w, h) = (d.width as usize, d.height as usize);
                let mut rgb = Vec::with_capacity(w * h * 3);
                let mut stats = (f32::MAX, f32::MIN);
                for i in 0..w * h {
                    let px: [u8; 3] = match d.format {
                        28 | 29 | 27 => [got[i * 4], got[i * 4 + 1], got[i * 4 + 2]],
                        34 => { let g = |c: usize| (f16(u16::from_le_bytes([got[i * 4 + 2 * c], got[i * 4 + 2 * c + 1]])).clamp(0.0, 1.0) * 255.0) as u8; [g(0), g(1), 0] }
                        10 => { let g = |c: usize| (f16(u16::from_le_bytes([got[i * 8 + 2 * c], got[i * 8 + 2 * c + 1]])).clamp(0.0, 1.0) * 255.0) as u8; [g(0), g(1), g(2)] }
                        19 | 20 | 39 | 40 | 41 => { let v = f32::from_le_bytes(got[i * 4..i * 4 + 4].try_into().unwrap()); stats = (stats.0.min(v), stats.1.max(v)); let b = (v.clamp(0.0, 1.0) * 255.0) as u8; [b, b, b] }
                        53 | 55 | 56 => { let b = (u16::from_le_bytes([got[i * 2], got[i * 2 + 1]]) >> 8) as u8; [b, b, b] }
                        86 => { let v = u16::from_le_bytes([got[i * 2], got[i * 2 + 1]]); [(((v >> 10) & 31) * 8) as u8, (((v >> 5) & 31) * 8) as u8, ((v & 31) * 8) as u8] }
                        _ => [got[i * 4.min(got.len() / (w * h))], 0, 0],
                    };
                    rgb.extend_from_slice(&px);
                }
                let f = std::fs::File::create(out.join(format!("{r:x}.png"))).unwrap();
                let mut e = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
                e.set_color(png::ColorType::Rgb);
                e.set_depth(png::BitDepth::Eight);
                e.write_header().unwrap().write_image_data(&rgb).unwrap();
                if let Ok(st) = be.read_stencil(r) {
                    let mut hist = std::collections::BTreeMap::new();
                    for b in &st { *hist.entry(*b).or_insert(0u64) += 1; }
                    println!("  stencil histogram {:?}", hist);
                }
                println!("dumped {r:#x} {w}x{h} format {} depth-range {:?}", d.format, stats);
                if d.format == 28 || d.format == 10 { println!("  first texel bytes {:02x?}", &got[..8.min(got.len())]); }
            }
            Err(e) => println!("dump {r:#x}: {e}"),
        }
    }
    let host = frame::hostbin::index(&folder.join("host.bin")).unwrap();
    for r in refs {
        let (got, desc) = match be.read_image(r) {
            Ok(x) => x,
            Err(e) => {
                println!("compare {r:#x}: {e}");
                continue;
            }
        };
        let depth = matches!(desc.format, 19 | 20 | 39 | 40);
        let Some(t) = host.textures.iter().find(|t| t.resource == r && t.which == if depth { 2 } else { 0 }).or_else(|| host.textures.iter().find(|t| t.resource == r)) else {
            println!("compare {r:#x}: no host.bin record");
            continue;
        };
        let want = frame::hostbin::read_data(&folder.join("host.bin"), host.packed, t).unwrap();
        let fp = t.footprints[0];
        let (w, h) = (desc.width as usize, desc.height as usize);
        let d = if desc.dimension == 4 { desc.depth_or_array as usize } else { 1 };
        let (bpp, nch) = match desc.format {
            10 => (8, 4),
            34 => (4, 2),
            28 | 29 | 27 => (4, 4),
            19 | 20 | 39 | 40 | 41 => (4, 1),
            f => {
                println!("compare {r:#x}: format {f} not handled");
                continue;
            }
        };
        let dec = |b: &[u8], i: usize, c: usize| -> f32 {
            match desc.format {
                10 | 34 => f16(u16::from_le_bytes([b[i + 2 * c], b[i + 2 * c + 1]])),
                28 | 29 | 27 => f32::from(b[i + c]) / 255.0,
                _ => f32::from_le_bytes(b[i..i + 4].try_into().unwrap()),
            }
        };
        let mut maxd = [0f32; 4];
        let mut sum = [0f64; 4];
        let (mut n, mut nz_got, mut nz_want) = (0u64, 0u64, 0u64);
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let gi = ((z * h + y) * w + x) * bpp;
                    let wi = fp.offset as usize + (z * fp.height as usize + y) * fp.row_pitch as usize + x * bpp;
                    if wi + bpp > want.len() {
                        continue;
                    }
                    for c in 0..nch {
                        let (g, v) = (dec(&got, gi, c), dec(&want, wi, c));
                        if g != 0.0 { nz_got += 1; }
                        if v != 0.0 { nz_want += 1; }
                        let df = (g - v).abs();
                        if df.is_nan() { continue; }
                        sum[c] += f64::from(df);
                        maxd[c] = maxd[c].max(df);
                    }
                    n += 1;
                }
            }
        }
        println!("compare {r:#x}: {w}x{h}x{d} format {} (host record which {}), {n} texels, nonzero channels got {nz_got} want {nz_want}", desc.format, t.which);
        println!("  max abs diff  {:?}", &maxd[..nch]);
        println!("  mean abs diff {:?}", sum[..nch].iter().map(|s| (s / n.max(1) as f64) as f32).collect::<Vec<_>>());
        std::fs::write(out.join(format!("{r:x}.got.bin")), &got).unwrap();
        // the reference as a PNG next to ours
        let mut rgb = Vec::with_capacity(w * h * 3);
        for i in 0..w * h {
            let (x, y) = (i % w, i / w);
            let wi = fp.offset as usize + y * fp.row_pitch as usize + x * bpp;
            let px = |c: usize| (dec(&want, wi, c.min(nch - 1)).clamp(0.0, 1.0) * 255.0) as u8;
            if wi + bpp <= want.len() { rgb.extend_from_slice(&[px(0), px(1), px(2)]) } else { rgb.extend_from_slice(&[0, 0, 0]) }
        }
        let f = std::fs::File::create(out.join(format!("{r:x}.ref.png"))).unwrap();
        let mut e = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        e.write_header().unwrap().write_image_data(&rgb).unwrap();
    }
}
