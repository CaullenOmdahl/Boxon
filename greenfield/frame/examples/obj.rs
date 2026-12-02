fn main() {
    let a: Vec<String> = std::env::args().collect();
    let scan = frame::scan::Scan::open(std::path::Path::new(&a[1])).unwrap();
    for x in &a[2..] {
        let id: u64 = x.parse().unwrap();
        match scan.objects.latest(id) {
            Some(o) => { match &o.kind { frame::objects::Kind::Pipeline(p) => println!("{id:#x}: pipeline shaders {:?} gfx {:#?}", p.shaders.iter().map(|(s,i)| (s.clone(), scan.objects.shaders[*i as usize].len, scan.objects.shaders[*i as usize].hash.iter().map(|b| format!("{b:02x}")).collect::<String>())).collect::<Vec<_>>(), p.graphics.as_ref().map(|g| (g.topology, g.rt_count, g.rt_formats, g.depth_format, g.depth_enable, g.depth_write_mask, g.depth_func, g.cull_mode, g.inputs.len(), g.blend[0].blend_enable))), k => println!("{id:#x}: {k:?} created {} gone {:?} entry {:?} addrs {:x?}", o.created, o.gone, o.entry, o.addresses) } }
            None => println!("{id:#x}: none"),
        }
    }
}
