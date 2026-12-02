fn main() {
    let a: Vec<String> = std::env::args().collect();
    let scan = frame::scan::Scan::open(std::path::Path::new(&a[1])).unwrap();
    let id: u64 = a[2].parse().unwrap();
    if let Some(frame::objects::Kind::Pipeline(p)) = scan.objects.latest(id).map(|o| &o.kind) {
        let g = p.graphics.as_ref().unwrap();
        println!("stencil {} rm {} wm {} faces {:?} depth_clip {} wmask {} func {}", g.stencil_enable, g.stencil_read_mask, g.stencil_write_mask, g.stencil_faces, g.depth_clip, g.depth_write_mask, g.depth_func);
    }
}
