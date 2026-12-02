//! Runs against the real capture when present (read-only, streamed).
use frame::addr::AddrIndex;
use frame::replay::Replayer;
use frame::scan::Scan;
use frame::stats::StatsBackend;
use std::path::PathBuf;
use std::sync::OnceLock;
use vicrec::event::{Parsed, Reader};

fn folder() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("HOME")?).join(".local/share/boxon/captures/rec5-v2");
    p.join("events.bin").exists().then_some(p)
}

fn scan() -> Option<&'static Scan> {
    static S: OnceLock<Option<Scan>> = OnceLock::new();
    S.get_or_init(|| folder().map(|f| Scan::open(&f).unwrap())).as_ref()
}

#[test]
fn every_call_and_create_decodes() {
    let Some(f) = folder() else { return };
    let mut r = Reader::open(&f.join("events.bin")).unwrap();
    let (mut calls, mut creates) = (0u64, 0u64);
    let mut by_entry = std::collections::BTreeMap::new();
    r.for_each(|e| {
        match e.parse() {
            Parsed::Call { entry, this, args } => {
                calls += 1;
                let c = frame::decode::decode_call(entry, this, args).unwrap_or_else(|e| panic!("call {entry}: {e:?}"));
                assert_eq!(c.leftover, 0, "call {:?} leaves bytes", c.entry);
                *by_entry.entry(entry).or_insert(0u64) += 1;
            }
            Parsed::Create { entry, this, made, addresses, args } => {
                creates += 1;
                let c = frame::decode::decode_create(entry, this, made, addresses, args).unwrap_or_else(|e| panic!("create {entry}: {e:?}"));
                assert_eq!(c.leftover, 0, "create {:?} leaves bytes", c.entry);
            }
            _ => {}
        }
        true
    })
    .unwrap();
    assert_eq!((calls, creates), (205_916, 97_496));
    assert_eq!(by_entry.len(), 52, "52 kinds of call");
}

#[test]
fn views_graphics_state_and_host_index() {
    let Some(f) = folder() else { return };
    let t = frame::views::ViewTable::parse(&std::fs::read(f.join("views.bin")).unwrap()).expect("views.bin parses exactly");
    assert_eq!((t.entries.len(), t.free.len(), t.shapes.len()), (8_359, 93, 32_004));
    let mut r = Reader::open(&f.join("events.bin")).unwrap();
    let (mut with, mut ok) = (0, 0);
    r.for_each(|e| {
        if let Parsed::Create { entry: 216, args, .. } = e.parse() {
            if let Some(g) = vicrec::pipeline::parse(args).unwrap().graphics {
                with += 1;
                ok += usize::from(frame::gfx::GraphicsState::parse(g).is_some());
            }
        }
        true
    })
    .unwrap();
    assert_eq!((with, ok), (81_505, 81_505));
    let h = frame::hostbin::index(&f.join("host.bin")).unwrap();
    assert!(h.packed);
    assert_eq!(h.textures.len(), 693);
    assert_eq!(h.textures.iter().map(|t| t.total).sum::<u64>() >> 20, 2359);
    // One small texture's contents decompress to its recorded size.
    let t = h.textures.iter().find(|t| t.resource == 2_034_777_744).expect("the 64x64x32 LUT");
    let data = frame::hostbin::read_data(&f.join("host.bin"), h.packed, t).unwrap();
    assert_eq!(data.len() as u64, t.total);
    assert!(data.iter().any(|&b| b != 0));
}

#[test]
fn object_table_at_the_window_start() {
    let Some(s) = scan() else { return };
    let mut k = std::collections::BTreeMap::new();
    for o in s.objects.alive_at_start() {
        *k.entry(o.kind.name()).or_insert(0u32) += 1;
    }
    assert_eq!(k["pipeline"], 84_247);
    assert_eq!(k["resource"], 9_205);
    assert_eq!(k["list"], 625);
    assert_eq!(k["allocator"], 437);
    assert_eq!(k["root"], 106);
    assert_eq!(k["descheap"], 16);
    assert_eq!(k["queue"], 10);
    assert_eq!(k["fence"], 5);
    assert_eq!(k["signature"], 5);
    assert_eq!(k["queryheap"], 5);
    assert_eq!(k["pagepool"], 1);
    assert_eq!(s.objects.gone_unknown, 0, "every GONE names a created object");
    assert_eq!(s.counts.gone, 2_109);
    assert_eq!(s.objects.shaders.len(), 19_105);
    // The 510 creations inside the window: 500 objects (resources made at
    // addresses) and 10 that made no object (made = 0).
    assert_eq!(s.objects.iter().filter(|o| o.in_window).count(), 500);
    assert_eq!(s.objects.made_nothing, 10);
    // The main view heap was placed at the title's reservation.
    assert_eq!(s.heap_starts.get(&0x22db5e0), Some(&0xa9b0000));
}

#[test]
fn present_3_replays_with_everything_resolved() {
    let Some(s) = scan() else { return };
    let mut rep = Replayer::new(s).unwrap();
    let addr = AddrIndex::new(s, rep.snapshot_ranges.clone(), 2);
    let mut be = StatsBackend::new(s, &addr);
    rep.run(2, &mut be);
    let st = &rep.stats;
    assert_eq!((st.lists_replayed, st.executes), (178, 26));
    assert_eq!((be.counts["draw"], be.counts["draw_indexed"], be.counts["dispatch"]), (59, 73, 1518));
    assert_eq!(be.counts["execute_indirect"], 957);
    assert_eq!((st.targets_resolved, st.targets_unresolved), (140, 0));
    let issues = &rep.issues;
    // No object a call names is missing, gone or of the wrong kind.
    for k in issues.by_cat.keys() {
        assert!(!k.starts_with("object "), "unexpected: {k}");
    }
    assert!(!be.issues.by_cat.keys().any(|k| k.contains("pipeline")), "{:?}", be.issues);
    assert_eq!(be.tables_bad, 0);
    // Slot reads without a view record are indirect arguments in the big
    // buffer over the heap range, not descriptors; all have their 32 bytes.
    assert_eq!(st.raw_by_class.get("IndirectArguments"), Some(&7931));
    assert_eq!(st.raw_by_class.get("Memory"), Some(&307));
    assert_eq!(st.raw_with_full, 8238);
    assert!(!be.issues.by_cat.keys().any(|k| k.contains("no known kind")));
}

#[test]
fn present_3_textures_are_materialised() {
    use frame::backend::Backend;
    use frame::texture::{Source, TexKey};
    struct Null;
    impl Backend for Null {}
    let Some(s) = scan() else { return };
    let mut rep = Replayer::new(s).unwrap();
    rep.run(2, &mut Null);
    let t = &rep.textures;
    assert_eq!(t.len(), 650);
    let host = t.values().filter(|i| matches!(i.source, Source::HostBin { .. })).count();
    let mem = t.values().filter(|i| matches!(i.source, Source::TitleMemory { .. })).count();
    assert_eq!((host, mem), (411, 228));
    assert!(t.values().all(|i| i.element_bytes > 0 || i.format == 118 || i.format == 119 || i.format == 120 || i.format == 3));
    // The 64x64x32 R16G16B16A16F LUT (3D, host copy): exactly 1 MiB, one mip.
    let lut = rep.texture_contents(2_034_777_744).expect("LUT contents");
    assert_eq!(lut.len(), 64 * 64 * 32 * 8);
    // A font atlas in title memory (A8, 2048x2048, linear): detiled to rows.
    let atlas = rep.texture_contents(0x25a40c0).expect("atlas contents");
    let info = &rep.textures[&TexKey::Object(0x25a40c0)];
    assert_eq!(atlas.len() as u64, info.contents_bytes);
    assert!(atlas.iter().any(|&b| b != 0));
}

#[test]
fn present_3_pass_graph() {
    use frame::passes::{Graph, PassBuilder, PassKind};
    let Some(s) = scan() else { return };
    let mut rep = Replayer::new(s).unwrap();
    let addr = AddrIndex::new(s, rep.snapshot_ranges.clone(), 2);
    let mut b = PassBuilder::new(s, &addr);
    rep.run(2, &mut b);
    let g = Graph::build(b, &rep.textures);
    let n = |k| g.passes.iter().filter(|p| p.kind == k).count();
    assert_eq!(g.passes.len(), 663);
    assert_eq!((n(PassKind::Clear), n(PassKind::Compute), n(PassKind::Copy), n(PassKind::Raster)), (23, 541, 32, 67));
    assert_eq!(g.first_geometry, Some(264));
    assert_eq!(g.closure(264).len(), 49);
    assert_eq!(g.order.len(), 663);
    assert_eq!(g.presented.len(), 1);
    assert!(g.reference.first().is_some_and(|r| r.presented && r.writers == vec![657, 661]));
    // Every dependency points backwards.
    for (i, d) in g.deps.iter().enumerate() {
        assert!(d.from.keys().all(|&w| w < i));
    }
}

#[test]
fn present_3_indirect_calls() {
    use frame::indirect::{IndirectKind, IndirectLog, signatures};
    let Some(s) = scan() else { return };
    let sigs = signatures(s);
    assert_eq!(sigs.len(), 5);
    assert!(sigs.iter().all(|g| g.types.len() == 1 && g.root == 0));
    let kinds: Vec<_> = sigs.iter().map(|g| (g.stride, g.kinds[0])).collect();
    for k in [(16, IndirectKind::Draw), (20, IndirectKind::DrawIndexed), (12, IndirectKind::Dispatch), (12, IndirectKind::DispatchSingle), (12, IndirectKind::DispatchMesh)] {
        assert!(kinds.contains(&k), "{k:?}");
    }
    let mut rep = Replayer::new(s).unwrap();
    let mut log = IndirectLog::new(s);
    rep.run(2, &mut log);
    assert_eq!(log.calls.len(), 957);
    assert_eq!(log.calls.iter().filter(|c| c.raster).count(), 432);
    assert!(log.calls.iter().all(|c| c.max == 1 && c.count == 0));
}
