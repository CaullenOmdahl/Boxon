//! Lists the render passes (Targets..next Targets) of the lists executed in
//! a present, smallest first, to pick a first pass to render.
use frame::decode::Call;
use frame::objects::Kind;
use std::collections::{BTreeSet, HashMap};
use vicrec::event::Entry;

fn main() {
    let folder = std::path::PathBuf::from(std::env::args().nth(1).unwrap());
    let present: usize = std::env::args().nth(2).map_or(3, |v| v.parse().unwrap()) - 1;
    let scan = frame::scan::Scan::open(&folder).unwrap();
    let rep = frame::replay::Replayer::new(&scan).unwrap();
    let span = scan.presents[present].calls.clone();
    let mut open: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut closed: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut executed: Vec<(usize, Vec<usize>)> = vec![];
    for idx in 0..span.end {
        let c = scan.log.calls[idx];
        let e = Entry::from_u16(c.entry).unwrap();
        if (c.entry) < 100 {
            match e {
                Entry::ListReset => { open.insert(c.this, vec![idx]); }
                Entry::ListClose => { let mut v = open.remove(&c.this).unwrap_or_default(); v.push(idx); closed.insert(c.this, v); }
                Entry::ListResetX | Entry::DispatchX | Entry::CopyResourceX | Entry::CopyTextureRegionX => {}
                _ => { if let Some(v) = open.get_mut(&c.this) { v.push(idx) } }
            }
        } else if e == Entry::Execute
            && span.contains(&idx)
            && let Ok(r) = scan.log.decode(&c)
            && let Call::Execute { lists } = r.call
        {
            for l in lists { if let Some(v) = closed.get(&l) { executed.push((idx, v.clone())); } }
        }
    }
    #[derive(Default, Debug)]
    struct Pass { list: u64, first: usize, last: usize, rts: Vec<u64>, depth: u64, draws: u32, idraws: u32, disp: u32, mesh: u32, indirect: u32, clears: u32, dclears: u32, barriers: u32, pipes: BTreeSet<u64>, calls: u32, exec_at: usize, slots: usize }
    let mut passes: Vec<Pass> = vec![];
    for (exec_idx, v) in &executed {
        let mut cur: Option<Pass> = None;
        let list = scan.log.calls[v[0]].this;
        for &i in v {
            let c = scan.log.calls[i];
            let Ok(r) = scan.log.decode(&c) else { continue };
            match r.call {
                Call::Targets { handles, depth, count, single, .. } => {
                    if let Some(p) = cur.take() { passes.push(p); }
                    let hs: Vec<u64> = if single { (0..count as u64).map(|k| handles[0] + k * 128).collect() } else { handles };
                    let res = |h: u64| { let mut b = [0u8; 40]; if rep.mem.read(h, &mut b) { frame::views::TargetRecord::parse(&b).map_or(0, |t| t.resource) } else { 0 } };
                    cur = Some(Pass { list, first: i, last: i, rts: hs.iter().map(|&h| res(h)).collect(), depth: depth.map_or(0, res), exec_at: *exec_idx, ..Default::default() });
                }
                other => if let Some(p) = cur.as_mut() {
                    p.last = i; p.calls += 1; p.slots += scan.log.slot_reads(&c).len();
                    match other {
                        Call::Draw { .. } => p.draws += 1,
                        Call::DrawIndexed { .. } => p.idraws += 1,
                        Call::Dispatch { .. } => p.disp += 1,
                        Call::DispatchMesh { .. } | Call::DispatchMeshX { .. } => p.mesh += 1,
                        Call::ExecuteIndirect { .. } => p.indirect += 1,
                        Call::ClearRtv { .. } => p.clears += 1,
                        Call::ClearDsv { .. } => p.dclears += 1,
                        Call::BarrierGroupsFull { .. } | Call::Barrier(_) => p.barriers += 1,
                        Call::SetPipeline(x) => { p.pipes.insert(x); }
                        _ => {}
                    }
                },
            }
        }
        if let Some(p) = cur.take() { passes.push(p); }
    }
    println!("{} passes in {} executed lists", passes.len(), executed.len());
    let mut interesting: Vec<&Pass> = passes.iter().filter(|p| p.draws + p.idraws > 0).collect();
    interesting.sort_by_key(|p| (p.calls, p.draws + p.idraws));
    let desc = |id: u64| match scan.objects.latest(id).map(|o| &o.kind) { Some(Kind::Resource(r)) => r.desc.map(|d| format!("{}x{} fmt{} mips{} arr{} samples{} flags{:#x}", d.width, d.height, d.format, d.mips, d.depth_or_array, d.samples, d.flags)).unwrap_or_default(), _ => "?".into() };
    for p in interesting.iter().take(25) {
        println!("list {:#x} calls[{}..={}] (idx in call log; seq {}..{}) execute at call {} | rt {:x?} [{}] depth {:#x} | draws {} idx {} disp {} mesh {} indirect {} clearRTV {} clearDSV {} barriers {} pipelines {} slots {} calls {}",
            p.list, p.first, p.last, scan.log.calls[p.first].seq, scan.log.calls[p.last].seq, p.exec_at, p.rts, p.rts.first().map_or(String::new(), |&r| desc(r)), p.depth, p.draws, p.idraws, p.disp, p.mesh, p.indirect, p.clears, p.dclears, p.barriers, p.pipes.len(), p.slots, p.calls);
    }
    let comp: Vec<&Pass> = { let mut v: Vec<&Pass> = passes.iter().filter(|p| p.draws + p.idraws == 0 && p.disp > 0 && p.indirect == 0 && p.mesh == 0).collect(); v.sort_by_key(|p| p.calls); v };
    println!("compute-only passes: {}", comp.len());
    println!("--- per executed list (smallest first) ---");
    let mut lists: Vec<(usize, u64, usize, usize, [u32; 8], usize)> = vec![];
    for (exec_idx, v) in &executed {
        let mut k = [0u32; 8]; // draw, idraw, disp, mesh, indirect, clearrtv, cleardsv, copies
        for &i in v {
            if let Ok(r) = scan.log.decode(&scan.log.calls[i]) { match r.call {
                Call::Draw{..} => k[0]+=1, Call::DrawIndexed{..} => k[1]+=1, Call::Dispatch{..} => k[2]+=1,
                Call::DispatchMesh{..}|Call::DispatchMeshX{..} => k[3]+=1, Call::ExecuteIndirect{..} => k[4]+=1,
                Call::ClearRtv{..} => k[5]+=1, Call::ClearDsv{..} => k[6]+=1,
                Call::CopyBufferRegion{..}|Call::CopyTextureRegion{..}|Call::CopyResource{..} => k[7]+=1, _ => {} } }
        }
        lists.push((v.len(), scan.log.calls[v[0]].this, v[0], *v.last().unwrap(), k, *exec_idx));
    }
    lists.sort();
    for (n, l, a, b, k, e) in lists.iter().filter(|x| x.4[0]+x.4[1]+x.4[2]+x.4[3]+x.4[4]+x.4[5]+x.4[7] > 0).take(30) { println!("list {l:#x} calls[{a}..={b}] n={n} draw {} idraw {} disp {} mesh {} indirect {} clrRTV {} clrDSV {} copies {} exec@{e}", k[0],k[1],k[2],k[3],k[4],k[5],k[6],k[7]); }
    for p in comp.iter().take(8) { println!("  list {:#x} calls[{}..={}] disp {} barriers {} pipes {} slots {} calls {}", p.list, p.first, p.last, p.disp, p.barriers, p.pipes.len(), p.slots, p.calls); }
}
