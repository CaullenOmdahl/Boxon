//! Checks mip chains of detiled title-memory textures: each mip should look
//! like a downsample of mip 0 (correlation of 8-bit colour and R8 textures).
use frame::backend::Backend;
use frame::texture::Source;
struct Null;
impl Backend for Null {}
fn main() {
    let folder = std::path::PathBuf::from(std::env::args().nth(1).unwrap());
    let s = frame::scan::Scan::open(&folder).unwrap();
    let mut rep = frame::replay::Replayer::new(&s).unwrap();
    for p in 0..3 { rep.run(p, &mut Null); }
    let cands: Vec<_> = rep.textures.values().filter(|t| matches!(t.source, Source::TitleMemory { .. }) && t.mips > 3 && t.layers == 1 && t.dimensions == 2 && matches!(t.format, 61 | 28 | 29) && t.width >= 64).take(12).cloned().collect();
    for t in cands {
        let Some(data) = rep.texture_contents_key(&t.key) else { println!("no contents {:?}", t.key); continue };
        let bpp = t.element_bytes as usize;
        let get = |mip: usize, x: usize, y: usize, c: usize| { let s = &t.subresources[mip]; f32::from(data[s.offset as usize + y * s.row_bytes as usize + x * bpp + c]) };
        let mut line = format!("{:?} {}x{} fmt{} swz{:?} mips{}:", t.address, t.width, t.height, t.format, t.swizzle, t.mips);
        for m in 1..t.mips as usize {
            let (w, h) = (t.subresources[m].width as usize, t.subresources[m].height as usize);
            let (mut sab, mut sa, mut sb, mut saa, mut sbb, mut n) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
            let f = 1usize << m;
            for y in 0..h { for x in 0..w {
                let a = get(m, x, y, 0) as f64;
                let mut b = 0f64; let mut k = 0; for dy in 0..f { for dx in 0..f { if (x*f+dx) < t.width as usize && (y*f+dy) < t.height as usize { b += get(0, x*f+dx, y*f+dy, 0) as f64; k += 1; } } }
                let b = b / k as f64;
                sab += a*b; sa += a; sb += b; saa += a*a; sbb += b*b; n += 1.0;
            } }
            let cov = sab/n - sa/n*sb/n; let va = saa/n - (sa/n).powi(2); let vb = sbb/n - (sb/n).powi(2);
            line += &format!(" m{m} {}x{} r={:.3} mean {:.1}/{:.1}", w, h, cov / (va*vb).sqrt().max(1e-9), sa/n, sb/n);
        }
        println!("{line}");
    }
}
