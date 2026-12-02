//! Build script for `boxon`: generates PE icon/version resources and sets Windows stack size.

use std::path::{Path, PathBuf};

fn main() {
    // Threads created without a stack size take the executable's default.
    // Host graphics drivers compiling the title's large shaders on such
    // threads (vkd3d-proton's and the drivers' own, under Wine too) overflow
    // the linker's default of 1 MiB: reserve 16 MiB instead.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/STACK:16777216");
    }

    println!("cargo:rerun-if-changed=../../brand/logos/boxon-icon-16.svg");
    println!("cargo:rerun-if-changed=../../brand/logos/boxon-icon-32.svg");
    println!("cargo:rerun-if-changed=../../brand/logos/boxon-icon-256.svg");
    println!("cargo:rerun-if-changed=Cargo.toml");

    let manifest_dir = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"),
    );
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR must be set"));

    let _cargo_toml = std::fs::read_to_string(manifest_dir.join("Cargo.toml"))
        .unwrap_or_else(|e| panic!("failed to read apps/boxon/Cargo.toml: {e}"));

    let svg_16 = load_svg(&manifest_dir.join("../../brand/logos/boxon-icon-16.svg"));
    let svg_32 = load_svg(&manifest_dir.join("../../brand/logos/boxon-icon-32.svg"));
    let svg_256 = load_svg(&manifest_dir.join("../../brand/logos/boxon-icon-256.svg"));

    let rgba_16 = rasterize_svg(&svg_16, 16);
    let rgba_32 = rasterize_svg(&svg_32, 32);
    let rgba_48 = rasterize_svg(&svg_256, 48);
    let rgba_256 = rasterize_svg(&svg_256, 256);

    let entries: Vec<IconEntry> = vec![
        IconEntry {
            id: 1,
            width: 16,
            height: 16,
            payload: encode_ico_dib(16, 16, &rgba_16),
        },
        IconEntry {
            id: 2,
            width: 32,
            height: 32,
            payload: encode_ico_dib(32, 32, &rgba_32),
        },
        IconEntry {
            id: 3,
            width: 48,
            height: 48,
            payload: encode_ico_dib(48, 48, &rgba_48),
        },
        IconEntry {
            id: 4,
            width: 256,
            height: 256,
            payload: encode_png_rgba(256, 256, &rgba_256),
        },
    ];

    let ico_bytes = build_ico(&entries);
    std::fs::write(out_dir.join("boxon.ico"), &ico_bytes)
        .unwrap_or_else(|e| panic!("failed to write boxon.ico: {e}"));

    let pkg_version =
        std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.1.0".to_owned());
    let version_info = build_version_info(&pkg_version);
    let res_bytes = build_win32_res(&entries, &version_info);
    let res_path = out_dir.join("boxon.res");
    std::fs::write(&res_path, &res_bytes)
        .unwrap_or_else(|e| panic!("failed to write boxon.res: {e}"));

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rustc-link-arg-bins={}", res_path.display());
    }
}

struct IconEntry {
    id: u16,
    width: u32,
    height: u32,
    payload: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
struct Transform {
    tx: f64,
    ty: f64,
    sx: f64,
    sy: f64,
}

impl Transform {
    const IDENTITY: Self = Self {
        tx: 0.0,
        ty: 0.0,
        sx: 1.0,
        sy: 1.0,
    };

    fn apply(self, x: f64, y: f64) -> (f64, f64) {
        (self.tx + x * self.sx, self.ty + y * self.sy)
    }

    fn then(self, child: Self) -> Self {
        Self {
            tx: self.tx + child.tx * self.sx,
            ty: self.ty + child.ty * self.sy,
            sx: self.sx * child.sx,
            sy: self.sy * child.sy,
        }
    }
}

#[derive(Clone, Debug)]
enum Primitive {
    Rect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        rx: f64,
        ry: f64,
        fill: Option<[u8; 4]>,
        stroke: Option<[u8; 4]>,
        stroke_width: f64,
    },
    Polygon {
        pts: Vec<(f64, f64)>,
        fill: [u8; 4],
    },
}

struct SvgDoc {
    vb_x: f64,
    vb_y: f64,
    vb_w: f64,
    vb_h: f64,
    primitives: Vec<Primitive>,
}

fn load_svg(path: &Path) -> SvgDoc {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read SVG {}: {e}", path.display()));
    parse_svg(&text, path)
}

fn parse_svg(text: &str, path: &Path) -> SvgDoc {
    let mut view_box: Option<(f64, f64, f64, f64)> = None;
    let mut stack = vec![Transform::IDENTITY];
    let mut primitives = Vec::new();

    let mut rest = text;
    while let Some(open) = rest.find('<') {
        rest = &rest[open + 1..];
        if rest.starts_with("!--") {
            let Some(end) = rest.find("-->") else {
                break;
            };
            rest = &rest[end + 3..];
            continue;
        }
        let Some(close) = rest.find('>') else {
            break;
        };
        let raw_tag = rest[..close].trim();
        rest = &rest[close + 1..];

        if raw_tag.is_empty() || raw_tag.starts_with('?') || raw_tag.starts_with('!') {
            continue;
        }
        if let Some(closing) = raw_tag.strip_prefix('/') {
            let name = closing.split_whitespace().next().unwrap_or("");
            if name == "g" && stack.len() > 1 {
                stack.pop();
            }
            continue;
        }

        let self_closing = raw_tag.ends_with('/');
        let tag_body = raw_tag.strip_suffix('/').unwrap_or(raw_tag).trim();
        let mut split_idx = tag_body.len();
        for (idx, ch) in tag_body.char_indices() {
            if ch.is_whitespace() {
                split_idx = idx;
                break;
            }
        }
        let tag_name = &tag_body[..split_idx];
        let attrs = parse_attrs(&tag_body[split_idx..]);
        let current_t = *stack.last().expect("transform stack non-empty");

        match tag_name {
            "svg" => {
                if let Some(vb) = attr(&attrs, "viewBox") {
                    let nums = parse_numbers(vb);
                    if nums.len() == 4 && nums[2] > 0.0 && nums[3] > 0.0 {
                        view_box = Some((nums[0], nums[1], nums[2], nums[3]));
                    }
                }
            }
            "g" => {
                let child = attr(&attrs, "transform")
                    .map(parse_transform)
                    .unwrap_or(Transform::IDENTITY);
                if !self_closing {
                    stack.push(current_t.then(child));
                }
            }
            "rect" => {
                let x = attr_f64(&attrs, "x").unwrap_or(0.0);
                let y = attr_f64(&attrs, "y").unwrap_or(0.0);
                let w = attr_f64(&attrs, "width").unwrap_or(0.0);
                let h = attr_f64(&attrs, "height").unwrap_or(0.0);
                let rx_raw = attr_f64(&attrs, "rx");
                let ry_raw = attr_f64(&attrs, "ry");
                let rx = rx_raw.or(ry_raw).unwrap_or(0.0);
                let ry = ry_raw.or(rx_raw).unwrap_or(0.0);
                let fill = attr(&attrs, "fill").and_then(parse_hex_color);
                let stroke = attr(&attrs, "stroke").and_then(parse_hex_color);
                let sw = attr_f64(&attrs, "stroke-width").unwrap_or(1.0);
                if w > 0.0 && h > 0.0 && (fill.is_some() || stroke.is_some()) {
                    let (tx, ty) = current_t.apply(x, y);
                    primitives.push(Primitive::Rect {
                        x: tx,
                        y: ty,
                        w: w * current_t.sx,
                        h: h * current_t.sy,
                        rx: rx * current_t.sx,
                        ry: ry * current_t.sy,
                        fill,
                        stroke,
                        stroke_width: sw * ((current_t.sx + current_t.sy) * 0.5),
                    });
                }
            }
            "polygon" => {
                if let (Some(pts_raw), Some(fill)) = (
                    attr(&attrs, "points"),
                    attr(&attrs, "fill").and_then(parse_hex_color),
                ) {
                    let nums = parse_numbers(pts_raw);
                    let mut pts = Vec::with_capacity(nums.len() / 2);
                    for &[px, py] in nums.as_chunks::<2>().0 {
                        pts.push(current_t.apply(px, py));
                    }
                    if pts.len() >= 3 {
                        primitives.push(Primitive::Polygon { pts, fill });
                    }
                }
            }
            _ => {}
        }
    }

    let (vb_x, vb_y, vb_w, vb_h) = view_box
        .unwrap_or_else(|| panic!("SVG {} is missing a valid viewBox", path.display()));
    assert!(
        !primitives.is_empty(),
        "SVG {} yielded zero renderable primitives",
        path.display()
    );

    SvgDoc {
        vb_x,
        vb_y,
        vb_w,
        vb_h,
        primitives,
    }
}

fn parse_attrs(mut s: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    loop {
        s = s.trim_start();
        if s.is_empty() {
            break;
        }
        let Some(eq) = s.find('=') else {
            break;
        };
        let key = s[..eq].trim();
        s = s[eq + 1..].trim_start();
        let Some(quote) = s.chars().next().filter(|&c| c == '"' || c == '\'') else {
            break;
        };
        s = &s[quote.len_utf8()..];
        let Some(end) = s.find(quote) else {
            break;
        };
        let val = &s[..end];
        s = &s[end + quote.len_utf8()..];
        out.push((key, val));
    }
    out
}

fn attr<'a>(attrs: &[(&'a str, &'a str)], name: &str) -> Option<&'a str> {
    attrs.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)
}

fn attr_f64(attrs: &[(&str, &str)], name: &str) -> Option<f64> {
    attr(attrs, name).and_then(|v| v.trim().parse::<f64>().ok())
}

fn parse_numbers(s: &str) -> Vec<f64> {
    s.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| tok.parse::<f64>().ok())
        .collect()
}

fn parse_transform(mut s: &str) -> Transform {
    let mut acc = Transform::IDENTITY;
    while let Some(open) = s.find('(') {
        let name = s[..open].trim();
        let rest = &s[open + 1..];
        let Some(close) = rest.find(')') else {
            break;
        };
        let args = parse_numbers(&rest[..close]);
        s = &rest[close + 1..];
        match name {
            "translate" if !args.is_empty() => {
                let tx = args[0];
                let ty = args.get(1).copied().unwrap_or(0.0);
                acc = acc.then(Transform {
                    tx,
                    ty,
                    sx: 1.0,
                    sy: 1.0,
                });
            }
            "scale" if !args.is_empty() => {
                let sx = args[0];
                let sy = args.get(1).copied().unwrap_or(sx);
                acc = acc.then(Transform {
                    tx: 0.0,
                    ty: 0.0,
                    sx,
                    sy,
                });
            }
            _ => {}
        }
    }
    acc
}

fn parse_hex_color(raw: &str) -> Option<[u8; 4]> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("none") {
        return None;
    }
    let hex = s.strip_prefix('#')?;
    match hex.len() {
        6 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            Some([r, g, b, 255])
        }
        8 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
            Some([r, g, b, a])
        }
        3 => {
            let r = u8::from_str_radix(&hex[0..1], 16).ok()?;
            let g = u8::from_str_radix(&hex[1..2], 16).ok()?;
            let b = u8::from_str_radix(&hex[2..3], 16).ok()?;
            Some([r * 17, g * 17, b * 17, 255])
        }
        _ => None,
    }
}

fn rounded_rect_sdf(px: f64, py: f64, pos: (f64, f64), size: (f64, f64), radii: (f64, f64)) -> f64 {
    let r = radii
        .0
        .min(radii.1)
        .min(size.0 * 0.5)
        .min(size.1 * 0.5)
        .max(0.0);
    let hx = size.0 * 0.5;
    let hy = size.1 * 0.5;
    let cx = pos.0 + hx;
    let cy = pos.1 + hy;
    let dx = (px - cx).abs() - (hx - r);
    let dy = (py - cy).abs() - (hy - r);
    dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0) - r
}

fn point_in_polygon(px: f64, py: f64, pts: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let mut j = pts.len() - 1;
    for (i, &(xi, yi)) in pts.iter().enumerate() {
        let (xj, yj) = pts[j];
        let crosses = (yi > py) != (yj > py);
        if crosses && px < (xj - xi) * (py - yi) / (yj - yi) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn composite_over(dst: &mut [f64; 4], src: [u8; 4]) {
    let sa = f64::from(src[3]) / 255.0;
    let inv_sa = 1.0 - sa;
    dst[0] = (f64::from(src[0]) / 255.0) * sa + dst[0] * inv_sa;
    dst[1] = (f64::from(src[1]) / 255.0) * sa + dst[1] * inv_sa;
    dst[2] = (f64::from(src[2]) / 255.0) * sa + dst[2] * inv_sa;
    dst[3] = sa + dst[3] * inv_sa;
}

fn rasterize_svg(svg: &SvgDoc, size: u32) -> Vec<u8> {
    let mut out = vec![0u8; (size * size * 4) as usize];
    let fsize = f64::from(size);
    for py in 0..size {
        for px in 0..size {
            let mut acc = [0.0_f64; 4];
            for sy in 0..4 {
                let vy = svg.vb_y + ((f64::from(py) + (f64::from(sy) + 0.5) * 0.25) / fsize) * svg.vb_h;
                for sx in 0..4 {
                    let vx =
                        svg.vb_x + ((f64::from(px) + (f64::from(sx) + 0.5) * 0.25) / fsize) * svg.vb_w;
                    let mut sample = [0.0_f64; 4];
                    for prim in &svg.primitives {
                        match prim {
                            Primitive::Rect {
                                x,
                                y,
                                w,
                                h,
                                rx,
                                ry,
                                fill,
                                stroke,
                                stroke_width,
                            } => {
                                let d = rounded_rect_sdf(vx, vy, (*x, *y), (*w, *h), (*rx, *ry));
                                if let Some(c) = fill
                                    && d <= 0.0
                                {
                                    composite_over(&mut sample, *c);
                                }
                                if let Some(c) = stroke
                                    && d.abs() <= stroke_width * 0.5
                                {
                                    composite_over(&mut sample, *c);
                                }
                            }
                            Primitive::Polygon { pts, fill } => {
                                if point_in_polygon(vx, vy, pts) {
                                    composite_over(&mut sample, *fill);
                                }
                            }
                        }
                    }
                    for (a, s) in acc.iter_mut().zip(sample) {
                        *a += s;
                    }
                }
            }
            let off = ((py * size + px) * 4) as usize;
            let a = acc[3] / 16.0;
            if a > 1e-6 {
                out[off] = ((acc[0] / acc[3]) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[off + 1] = ((acc[1] / acc[3]) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[off + 2] = ((acc[2] / acc[3]) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[off + 3] = (a * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn encode_ico_dib(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let xor_size = w * h * 4;
    let mask_stride = w.div_ceil(32) * 4;
    let mask_size = mask_stride * h;
    let mut out = Vec::with_capacity(40 + (xor_size + mask_size) as usize);

    // BITMAPINFOHEADER (40 bytes)
    out.extend_from_slice(&40u32.to_le_bytes()); // biSize
    out.extend_from_slice(&(w as i32).to_le_bytes()); // biWidth
    out.extend_from_slice(&((h * 2) as i32).to_le_bytes()); // biHeight (XOR + AND)
    out.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    out.extend_from_slice(&32u16.to_le_bytes()); // biBitCount
    out.extend_from_slice(&0u32.to_le_bytes()); // biCompression (BI_RGB)
    out.extend_from_slice(&xor_size.to_le_bytes()); // biSizeImage
    out.extend_from_slice(&0i32.to_le_bytes()); // biXPelsPerMeter
    out.extend_from_slice(&0i32.to_le_bytes()); // biYPelsPerMeter
    out.extend_from_slice(&0u32.to_le_bytes()); // biClrUsed
    out.extend_from_slice(&0u32.to_le_bytes()); // biClrImportant

    // Bottom-up BGRA pixels
    for y in (0..h).rev() {
        let row_start = (y * w * 4) as usize;
        for x in 0..w {
            let p = row_start + (x * 4) as usize;
            out.push(rgba[p + 2]);
            out.push(rgba[p + 1]);
            out.push(rgba[p]);
            out.push(rgba[p + 3]);
        }
    }

    // Bottom-up 1-bpp AND mask, 4-byte padded rows (1 = transparent)
    for y in (0..h).rev() {
        let mut row = vec![0u8; mask_stride as usize];
        let row_start = (y * w * 4) as usize;
        for x in 0..w {
            let a = rgba[row_start + (x * 4) as usize + 3];
            if a == 0 {
                row[(x / 8) as usize] |= 1 << (7 - (x % 8));
            }
        }
        out.extend_from_slice(&row);
    }

    out
}

fn encode_png_rgba(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let row_bytes = (w * 4) as usize;
    let mut raw = Vec::with_capacity(h as usize * (1 + row_bytes));
    for y in 0..h as usize {
        raw.push(0); // filter type None
        let start = y * row_bytes;
        raw.extend_from_slice(&rgba[start..start + row_bytes]);
    }

    // Zlib stream with stored DEFLATE blocks (max 65535 bytes per block)
    let mut zlib = Vec::with_capacity(raw.len() + 64);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut offset = 0usize;
    while offset < raw.len() {
        let chunk_len = (raw.len() - offset).min(65535);
        let is_final = u8::from(offset + chunk_len == raw.len());
        zlib.push(is_final);
        let len16 = chunk_len as u16;
        zlib.extend_from_slice(&len16.to_le_bytes());
        zlib.extend_from_slice(&(!len16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + chunk_len]);
        offset += chunk_len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    push_png_chunk(&mut png, *b"IHDR", &ihdr);
    push_png_chunk(&mut png, *b"IDAT", &zlib);
    push_png_chunk(&mut png, *b"IEND", &[]);
    png
}

fn push_png_chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&[&kind, data]).to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for part in parts {
        for &b in *part {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }
    !crc
}

fn build_ico(entries: &[IconEntry]) -> Vec<u8> {
    let mut out = Vec::new();
    // ICONDIR (6 bytes)
    out.extend_from_slice(&0u16.to_le_bytes()); // idReserved
    out.extend_from_slice(&1u16.to_le_bytes()); // idType (1 = ICO)
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes()); // idCount

    let mut offset = (6 + entries.len() * 16) as u32;
    for e in entries {
        out.push(if e.width >= 256 { 0 } else { e.width as u8 });
        out.push(if e.height >= 256 { 0 } else { e.height as u8 });
        out.push(0); // bColorCount
        out.push(0); // bReserved
        out.extend_from_slice(&1u16.to_le_bytes()); // wPlanes
        out.extend_from_slice(&32u16.to_le_bytes()); // wBitCount
        out.extend_from_slice(&(e.payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += e.payload.len() as u32;
    }
    for e in entries {
        out.extend_from_slice(&e.payload);
    }
    out
}

fn build_group_icon_dir(entries: &[IconEntry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + entries.len() * 14);
    out.extend_from_slice(&0u16.to_le_bytes()); // idReserved
    out.extend_from_slice(&1u16.to_le_bytes()); // idType
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes()); // idCount
    for e in entries {
        out.push(if e.width >= 256 { 0 } else { e.width as u8 });
        out.push(if e.height >= 256 { 0 } else { e.height as u8 });
        out.push(0); // bColorCount
        out.push(0); // bReserved
        out.extend_from_slice(&1u16.to_le_bytes()); // wPlanes
        out.extend_from_slice(&32u16.to_le_bytes()); // wBitCount
        out.extend_from_slice(&(e.payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&e.id.to_le_bytes()); // nId
    }
    out
}

fn parse_version_quad(raw: &str) -> (u16, u16, u16, u16) {
    let core = raw.split(['-', '+']).next().unwrap_or(raw);
    let mut parts = core
        .split('.')
        .map(|p| p.trim().parse::<u16>().unwrap_or(0));
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}

fn pad4(buf: &mut Vec<u8>) {
    while !buf.len().is_multiple_of(4) {
        buf.push(0);
    }
}

fn push_utf16_nul(buf: &mut Vec<u8>, s: &str) {
    for unit in s.encode_utf16() {
        buf.extend_from_slice(&unit.to_le_bytes());
    }
    buf.extend_from_slice(&0u16.to_le_bytes());
}

fn write_version_block(
    buf: &mut Vec<u8>,
    key: &str,
    value_len: u16,
    w_type: u16,
    write_body: impl FnOnce(&mut Vec<u8>),
) {
    let start = buf.len();
    buf.extend_from_slice(&0u16.to_le_bytes()); // wLength placeholder
    buf.extend_from_slice(&value_len.to_le_bytes());
    buf.extend_from_slice(&w_type.to_le_bytes());
    push_utf16_nul(buf, key);
    pad4(buf);
    write_body(buf);
    let len = u16::try_from(buf.len() - start).expect("VS_VERSIONINFO block fits in u16");
    buf[start..start + 2].copy_from_slice(&len.to_le_bytes());
}

fn build_version_info(pkg_version: &str) -> Vec<u8> {
    let (maj, min, pat, bld) = parse_version_quad(pkg_version);
    let ver_str = format!("{maj}.{min}.{pat}.{bld}");
    let ver_ms = (u32::from(maj) << 16) | u32::from(min);
    let ver_ls = (u32::from(pat) << 16) | u32::from(bld);

    let strings = [
        ("CompanyName", "Boxon Contributors"),
        (
            "Comments",
            "Custom Software Runtime and proving ground for homebrew development on the D3D12.X / unified-memory / RDNA2 shader framework",
        ),
        ("FileDescription", "Boxon — D3D12.X Custom Software Runtime"),
        ("FileVersion", ver_str.as_str()),
        ("InternalName", "boxon.exe"),
        ("LegalCopyright", "Licensed under GPL-3.0-or-later"),
        ("OriginalFilename", "boxon.exe"),
        ("ProductName", "Boxon"),
        ("ProductVersion", ver_str.as_str()),
    ];

    let mut out = Vec::new();
    write_version_block(&mut out, "VS_VERSION_INFO", 52, 0, |buf| {
        // VS_FIXEDFILEINFO (52 bytes)
        buf.extend_from_slice(&0xFEEF_04BD_u32.to_le_bytes()); // dwSignature
        buf.extend_from_slice(&0x0001_0000_u32.to_le_bytes()); // dwStrucVersion
        buf.extend_from_slice(&ver_ms.to_le_bytes()); // dwFileVersionMS
        buf.extend_from_slice(&ver_ls.to_le_bytes()); // dwFileVersionLS
        buf.extend_from_slice(&ver_ms.to_le_bytes()); // dwProductVersionMS
        buf.extend_from_slice(&ver_ls.to_le_bytes()); // dwProductVersionLS
        buf.extend_from_slice(&0x3Fu32.to_le_bytes()); // dwFileFlagsMask
        buf.extend_from_slice(&0u32.to_le_bytes()); // dwFileFlags
        buf.extend_from_slice(&0x0004_0004_u32.to_le_bytes()); // dwFileOS (VOS_NT_WINDOWS32)
        buf.extend_from_slice(&0x1u32.to_le_bytes()); // dwFileType (VFT_APP)
        buf.extend_from_slice(&0u32.to_le_bytes()); // dwFileSubtype
        buf.extend_from_slice(&0u32.to_le_bytes()); // dwFileDateMS
        buf.extend_from_slice(&0u32.to_le_bytes()); // dwFileDateLS

        pad4(buf);
        write_version_block(buf, "StringFileInfo", 0, 1, |buf| {
            pad4(buf);
            write_version_block(buf, "040904B0", 0, 1, |buf| {
                for (k, v) in strings {
                    pad4(buf);
                    let value_words = (v.encode_utf16().count() + 1) as u16;
                    write_version_block(buf, k, value_words, 1, |buf| {
                        push_utf16_nul(buf, v);
                    });
                }
            });
        });

        pad4(buf);
        write_version_block(buf, "VarFileInfo", 0, 1, |buf| {
            pad4(buf);
            write_version_block(buf, "Translation", 4, 0, |buf| {
                buf.extend_from_slice(&0x0409_u16.to_le_bytes());
                buf.extend_from_slice(&0x04B0_u16.to_le_bytes());
            });
        });
    });
    out
}

fn push_res_entry(
    out: &mut Vec<u8>,
    type_id: u16,
    name_id: u16,
    memory_flags: u16,
    language_id: u16,
    data: &[u8],
) {
    pad4(out);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes()); // DataSize
    out.extend_from_slice(&32u32.to_le_bytes()); // HeaderSize
    out.extend_from_slice(&0xFFFF_u16.to_le_bytes()); // Type prefix (ordinal)
    out.extend_from_slice(&type_id.to_le_bytes());
    out.extend_from_slice(&0xFFFF_u16.to_le_bytes()); // Name prefix (ordinal)
    out.extend_from_slice(&name_id.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // DataVersion
    out.extend_from_slice(&memory_flags.to_le_bytes()); // MemoryFlags
    out.extend_from_slice(&language_id.to_le_bytes()); // LanguageId
    out.extend_from_slice(&0u32.to_le_bytes()); // Version
    out.extend_from_slice(&0u32.to_le_bytes()); // Characteristics
    out.extend_from_slice(data);
    pad4(out);
}

fn build_win32_res(entries: &[IconEntry], version_info: &[u8]) -> Vec<u8> {
    const RT_ICON: u16 = 3;
    const RT_GROUP_ICON: u16 = 14;
    const RT_VERSION: u16 = 16;
    const LANG_EN_US: u16 = 0x0409;

    let mut out = Vec::new();
    // Mandatory 32-byte null resource header.
    push_res_entry(&mut out, 0, 0, 0, 0, &[]);

    for e in entries {
        push_res_entry(&mut out, RT_ICON, e.id, 0x1010, LANG_EN_US, &e.payload);
    }

    let group_icon = build_group_icon_dir(entries);
    push_res_entry(&mut out, RT_GROUP_ICON, 1, 0x1030, LANG_EN_US, &group_icon);
    push_res_entry(&mut out, RT_VERSION, 1, 0x0030, LANG_EN_US, version_info);
    out
}
