use std::collections::BTreeMap;
fn main() {
    let folder = std::path::PathBuf::from(std::env::args().nth(1).unwrap());
    let s = frame::scan::Scan::open(&folder).unwrap();
    let t = frame::views::ViewTable::parse(&std::fs::read(folder.join("views.bin")).unwrap()).unwrap();
    let bad: Vec<bool> = s.log.slots.iter().map(|r| matches!(t.resolve(r.words), frame::views::Resolved::NotAView(x) if x != 0)).collect();
    let t0 = std::time::Instant::now();
    let full = frame::rawdesc::collect(&s, (0xa9b0000, 1245184 * 32), |k| bad[k]).unwrap();
    println!("collected {} of {} in {:?}", full.len(), bad.iter().filter(|b| **b).count(), t0.elapsed());
    let mut n = 0;
    let w = |s: &[u8; 32], i: usize| u32::from_le_bytes(s[i*4..i*4+4].try_into().unwrap());
    let mut tagcls: BTreeMap<String, u64> = BTreeMap::new();
    for (k, s32) in &full {
        let r = s.log.slots[*k];
        let idx = ((r.addr - 0xa9b0000) / 32) as u32;
        let c = format!("w0==idx {} w0==idx+1 {} kind(w2>>30) {}", w(s32,0)==idx, w(s32,0)==idx+1, w(s32,2)>>30);
        *tagcls.entry(c).or_default() += 1;
        if n < 6 && *k % 997 == 0 { n += 1; println!("{:#x} {:08x?}", r.addr, (0..8).map(|i| w(s32,i)).collect::<Vec<_>>()); }
    }
    println!("{tagcls:#?}");
    let mut img = 0u64; let mut buf = 0u64; let mut both = 0u64; let mut by_entry: BTreeMap<u16,(u64,u64,u64)> = BTreeMap::new();
    let entry_of = |_k: usize| { 0u16 };
    let _ = entry_of;
    // map slot index -> call entry
    let mut owner = vec![0u16; s.log.slots.len()];
    for c in &s.log.calls { for i in 0..c.slots.1 { owner[(c.slots.0 + i) as usize] = c.entry; } }
    for (k, s32) in &full {
        let base_img = (u64::from(w(s32,0)) << 8) | (u64::from(w(s32,1) & 0xff) << 40);
        let ty = w(s32,3) >> 28;
        let img_ok = (8..=15).contains(&ty) && s.regions.kind_of(base_img).is_some() && base_img & 0xff == 0;
        let base_buf = u64::from(w(s32,0)) | (u64::from(w(s32,1) & 0xffff) << 32);
        let stride = (w(s32,1) >> 16) & 0x3fff;
        let buf_ok = s.regions.kind_of(base_buf).is_some() && w(s32,2) > 0 && stride <= 2048 && (w(s32,3) >> 30) == 0 && base_buf != 0;
        img += img_ok as u64; buf += buf_ok as u64; both += (img_ok && buf_ok) as u64;
        let e = by_entry.entry(owner[*k]).or_default(); e.0 += 1; e.1 += img_ok as u64; e.2 += buf_ok as u64;
    }
    println!("plausible image desc {img} plausible buffer desc {buf} both {both} of {}; by entry (total,img,buf) {by_entry:?}", full.len());
}
