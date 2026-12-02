fn main() {
    let a: Vec<String> = std::env::args().collect();
    let idx = frame::hostbin::index(&std::path::Path::new(&a[1]).join("host.bin")).unwrap();
    for x in &a[2..] { let id: u64 = x.parse().unwrap();
        for t in idx.textures.iter().filter(|t| t.resource == id) { println!("{id:#x}: which {} total {} footprints {} desc {:?}", t.which, t.total, t.footprints.len(), t.desc); }
    }
}
