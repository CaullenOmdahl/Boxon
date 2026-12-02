fn main() {
    let a: Vec<String> = std::env::args().collect();
    let p = std::path::Path::new(&a[1]).join("host.bin");
    let idx = frame::hostbin::index(&p).unwrap();
    let id = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let t = idx.textures.iter().find(|t| t.resource == id && t.which == 0).unwrap();
    std::fs::write(&a[3], frame::hostbin::read_data(&p, idx.packed, t).unwrap()).unwrap();
}
