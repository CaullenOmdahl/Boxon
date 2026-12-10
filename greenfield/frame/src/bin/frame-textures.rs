//! `frame-textures <capture> --present N [--dump DIR] [--per-group K] [--xor-mem]`
//!
//! Collects the textures present N references, prints a census (by source,
//! format, tiling, usage) and what cannot be decoded; with `--dump`, writes
//! mip 0 / layer 0 of a sample (K per format and source) as `.raw` files plus
//! an `index.tsv` that `tools/raw2png.py` turns into PNGs.

use frame::backend::Backend;
use frame::replay::Replayer;
use frame::scan::Scan;
use frame::texture::{Source, TexKey, Tiling};
use std::collections::BTreeMap;
use std::io::Write;

struct Null;
impl Backend for Null {}

fn main() {
    let mut a = std::env::args().skip(1);
    let (mut folder, mut present, mut dump, mut per, mut xor_mem) = (None, 3u32, None, 3usize, false);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--present" => present = a.next().unwrap().parse().unwrap(),
            "--dump" => dump = Some(std::path::PathBuf::from(a.next().unwrap())),
            "--per-group" => per = a.next().unwrap().parse().unwrap(),
            "--xor-mem" => xor_mem = true,
            p => folder = Some(std::path::PathBuf::from(p)),
        }
    }
    let folder = folder.expect("usage: frame-textures <capture> [--present N] [--dump DIR]");
    let scan = Scan::open(&folder).unwrap();
    let mut rep = Replayer::new(&scan).unwrap();
    rep.run(present - 1, &mut Null);
    let t = rep.textures.clone();
    let objects = t.keys().filter(|k| matches!(k, TexKey::Object(_))).count();
    println!("{} textures referenced by present {present}: {objects} resource objects, {} placed in title memory", t.len(), t.len() - objects);
    let mut by_src: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_fmt: BTreeMap<(u32, String), usize> = BTreeMap::new();
    let mut by_tile: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_use: BTreeMap<u32, usize> = BTreeMap::new();
    let mut undec: BTreeMap<String, usize> = BTreeMap::new();
    let mut bytes = (0u64, 0u64);
    for i in t.values() {
        let src = match i.source {
            Source::HostBin { .. } => "host.bin (host copy)".to_string(),
            Source::TitleMemory { .. } => "title memory (console tiled)".to_string(),
            Source::None(why) => format!("none: {why}"),
        };
        *by_src.entry(src).or_default() += 1;
        *by_fmt.entry((i.format, i.vk.map_or("NO VK FORMAT".into(), |v| v.name.to_string()))).or_default() += 1;
        *by_tile.entry(match i.tiling { Tiling::Linear => "linear".into(), Tiling::Swizzled(s) => format!("swizzle {s}"), Tiling::Xor(s) => format!("xor swizzle {s}"), Tiling::Unknown(l) => format!("unknown layout {l:#x}") }).or_default() += 1;
        *by_use.entry(i.usage).or_default() += 1;
        if i.vk.is_none() || i.vk.is_some_and(|v| v.vk == 0) { *undec.entry(format!("format {} has no Vulkan format", i.format)).or_default() += 1; }
        if i.element_bytes == 0 { *undec.entry(format!("format {} unknown to the layout library", i.format)).or_default() += 1; }
        if i.tiled_bytes.is_none() { *undec.entry("console layout not computable".into()).or_default() += 1; }
        if i.samples > 1 { *undec.entry("multisampled".into()).or_default() += 1; }
        bytes.0 += i.tiled_bytes.unwrap_or(0);
        bytes.1 += i.contents_bytes;
    }
    println!("by source:"); for (k, v) in &by_src { println!("  {v:6}  {k}"); }
    println!("by format (DXGI, Vulkan):"); for ((f, n), v) in &by_fmt { println!("  {v:6}  {f:3} {n}"); }
    println!("by tiling:"); for (k, v) in &by_tile { println!("  {v:6}  {k}"); }
    println!("by usage mask (srv1 uav2 rtv4 dsv8 csrc16 cdst32 resolve64 barrier128 present256):"); for (k, v) in &by_use { println!("  {v:6}  {k}"); }
    println!("undecodable / unmapped: {undec:?}");
    // XOR census (tex-xor, 2026-11-27): which `_X`/`_T` textures the host never writes (no RT/DS/UAV
    // flag, no RTV/DSV/UAV/copy-dest/resolve use) yet the title samples. Those would need their
    // contents from title memory. RenderDoc can't answer "never written by the host over a capture".
    {
        use frame::texture::usage::{COPY_DST, DSV, RESOLVE, RTV, UAV};
        const HOST_WRITES: u32 = UAV | RTV | DSV | COPY_DST | RESOLVE;
        type XorKey = (u32, u32, u32, bool, u32, bool);
        let mut xor: BTreeMap<XorKey, (usize, String)> = BTreeMap::new();
        for i in t.values() {
            let Tiling::Xor(s) = i.tiling else { continue };
            let written = i.desc.flags & 7 != 0 || i.usage & HOST_WRITES != 0;
            let e = xor.entry((s, i.format, i.usage, written, i.desc.flags, i.address.is_some_and(|a| a != 0))).or_default();
            e.0 += 1;
            if e.1.len() < 80 {
                e.1 += &format!("{}x{}x{} m{} s{}; ", i.width, i.height, i.layers.max(i.depth), i.mips, i.samples);
            }
        }
        println!("xor textures (swizzle, DXGI format, usage, host-written, flags, has address): count, examples");
        for ((s, f, u, w, fl, a), (n, ex)) in &xor {
            println!("  {n:5}  sw {s:2} fmt {f:3} use {u:4} {} flags {fl:#x} addr {a}  {ex}", if *w { "host-written" } else { "NOT-HOST-WRITTEN" });
        }
        // The host renders XOR targets into its own images; title memory under them only changes
        // when the title's CPU or copy engine writes it. Non-zero bytes there (window end) are
        // title-authored contents that a host-rendered image would miss.
        if xor_mem {
            let list: Vec<_> = t.values().filter(|i| matches!(i.tiling, Tiling::Xor(_))).filter_map(|i| Some((i, i.address.filter(|&a| a != 0)?, i.tiled_bytes?))).collect();
            let ranges: Vec<(u64, u64)> = list.iter().map(|&(_, a, n)| (a, n)).collect();
            let mem = frame::memrestore::restore_ranges(&scan, &ranges, u64::MAX).unwrap();
            println!("xor textures' title memory at the window end (non-zero bytes / size):");
            for (i, a, n) in list {
                let mut buf = vec![0u8; n as usize];
                let ok = mem.read(a, &mut buf);
                let nz = buf.iter().filter(|&&b| b != 0).count();
                println!("  {a:#x} {}x{} fmt {} sw {:?} flags {:#x} use {} read {ok}: {nz} / {n}", i.width, i.height, i.format, i.swizzle, i.desc.flags, i.usage);
                // With --dump: the bytes through the R_X equation as a grey PGM of each element's
                // first byte, to see whether they are a picture (console layout) or not.
                let eq = (i.swizzle == Some(27) && i.mips == 1 && i.layers == 1 && nz > 0).then(|| boxon_formats::xor::RenderXor::new(false, i.element_bytes, i.width, i.height)).flatten();
                if let (Some(dir), Some(eq)) = (&dump, eq) {
                    std::fs::create_dir_all(dir).unwrap();
                    let e = i.element_bytes as usize;
                    let mut lin = vec![0u8; i.width as usize * i.height as usize * e];
                    if eq.detile(&buf, i.width, i.height, &mut lin, i.width as usize * e) {
                        let grey: Vec<u8> = lin.chunks(e).map(|c| c[e - 1]).collect();
                        let mut f = format!("P5\n{} {}\n255\n", i.width, i.height).into_bytes();
                        f.extend_from_slice(&grey);
                        std::fs::write(dir.join(format!("xor-{a:x}-{}x{}-f{}.pgm", i.width, i.height, i.format)), f).unwrap();
                    }
                }
            }
        }
    }
    println!("console bytes {} MiB, packed contents {} MiB", bytes.0 >> 20, bytes.1 >> 20);
    if let Some(dir) = dump {
        std::fs::create_dir_all(&dir).unwrap();
        let mut idx = std::fs::File::create(dir.join("index.tsv")).unwrap();
        let mut groups: BTreeMap<(u32, u8), usize> = BTreeMap::new();
        let mut keys: Vec<TexKey> = t.iter().filter(|(_, i)| i.width >= 64 && i.height >= 64 && i.dimensions == 2 && i.layers == 1 && matches!(i.source, Source::HostBin { .. } | Source::TitleMemory { .. }) && i.contents_bytes < (48 << 20)).map(|(k, _)| *k).collect();
        keys.sort_by_key(|k| std::cmp::Reverse(t[k].width * t[k].height));
        let (mut ok, mut failed) = (0, 0);
        for k in keys {
            let i = t[&k].clone();
            let g = (i.format, matches!(i.source, Source::HostBin { .. }) as u8);
            let n = groups.entry(g).or_default();
            if *n >= per { continue }
            *n += 1;
            let t0 = std::time::Instant::now();
            let Some(data) = rep.texture_contents_key(&k) else { failed += 1; println!("contents failed: {k:?} {:?}", i.source); continue };
            let s0 = i.subresources[0];
            let name = match k { TexKey::Object(id) => format!("obj{id:x}"), TexKey::Placed { address, .. } => format!("placed{address:x}") };
            let file = format!("{name}_{}x{}_f{}_{}.raw", s0.width, s0.height, i.contents_format, if g.1 == 1 { "host" } else { "mem" });
            std::fs::write(dir.join(&file), &data[..s0.size as usize]).unwrap();
            writeln!(idx, "{file}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}\t{:?}", s0.width, s0.height, i.contents_format, s0.row_bytes, if g.1 == 1 { "host" } else { "mem" }, i.mips, i.swizzle, i.address).unwrap();
            ok += 1;
            println!("dumped {file} ({} ms)", t0.elapsed().as_millis());
        }
        println!("dumped {ok}, failed {failed}");
    }
}
