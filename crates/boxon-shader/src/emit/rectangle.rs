//! Geometry shaders for the console's rectangle lists. The hardware draws,
//! for each three vertices, the rectangle they span; the host has no such
//! primitive, so a geometry shader adds the fourth vertex from the vertex
//! shader's outputs. That works whatever the vertices come from (an index
//! into a tile list, say) and for indirect draws.

use super::bitcode::{Attr, Bin, Term, V, pred};
use super::container::SigElement;
use super::shader::Shader;
use crate::dxbc::{Container, FourCC};

const VERTICES: u32 = 6;
const MAX_SCALARS: u32 = 1024;

/// The geometry shader (a DXIL container) between a vertex shader whose
/// translation is `vs` and, if the pipeline has one, its pixel shader `ps`,
/// for rectangle lists. `None` if the vertex shader's outputs cannot be
/// passed on or exceed the geometry shader output budget.
pub fn rectangle_geometry(vs: &[u8], ps: Option<&[u8]>) -> Option<Vec<u8>> {
    let container = Container::parse(vs).ok()?;
    let mut outputs = super::signature(container.part(FourCC::OSG1)?.data).ok()?;
    if outputs.iter().any(|e| e.row.is_none()) {
        return None;
    }
    let position = outputs
        .iter()
        .position(|e| e.kind == 3 && e.comp == 9 && e.cols == 4)?;
    let ps_inputs = match ps {
        Some(ps) => {
            let c = Container::parse(ps).ok()?;
            match c.part(FourCC::ISG1) {
                Some(part) => super::signature(part.data).ok()?,
                None => Vec::new(),
            }
        }
        None => Vec::new(),
    };
    let mut s = Shader::new(false);
    s.rectangles = true;
    for e in &mut outputs {
        e.usage = (1 << e.cols) - 1;
        // Interpolation as `emit_program` declares a vertex shader's
        // outputs; a geometry shader's inputs carry the same modes.
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
    }
    let vs_len = outputs.len();
    s.inputs = outputs.clone();
    // The primitive id the pixel shader declares, as one more output.
    let wanted = ps_inputs
        .iter()
        .find(|e| e.kind == 10 && e.row.is_some())
        .filter(|_| !outputs.iter().any(|o| o.kind == 10));
    let primitive = match wanted {
        Some(e) => {
            let clash = outputs.iter().any(|o| {
                let overlap = o.col < e.col + e.cols && e.col < o.col + o.cols;
                o.row == e.row && (o.interp != 1 || overlap)
            });
            if clash {
                return None;
            }
            outputs.push(SigElement {
                interp: 1,
                usage: (1 << e.cols) - 1,
                ..e.clone()
            });
            Some(outputs.len() - 1)
        }
        None => None,
    };
    let scalars: u32 = outputs.iter().map(|e| u32::from(e.cols)).sum();
    if scalars * VERTICES > MAX_SCALARS {
        return None;
    }
    s.outputs = outputs.clone();

    // The corner is opposite the longest edge. Positions of one rectangle
    // share their w.
    let b = s.entry;
    let vertex: [V; 3] = [0, 1, 2].map(|i| s.m.i32(i));
    let xy = vertex.map(|v| {
        [
            input(&mut s, position, &outputs[position], 0, v),
            input(&mut s, position, &outputs[position], 1, v),
        ]
    });
    let edges = [(1, 2), (2, 0), (0, 1)].map(|(i, j)| {
        let squares = [0, 1].map(|c| {
            let d = s.m.bin(b, Bin::Sub, xy[i][c], xy[j][c]);
            s.m.bin(b, Bin::Mul, d, d)
        });
        s.m.bin(b, Bin::Add, squares[0], squares[1])
    });
    let first = s.m.cmp(b, pred::OGE, edges[1], edges[2]);
    let rest = s.m.select(b, first, vertex[1], vertex[2]);
    let over1 = s.m.cmp(b, pred::OGE, edges[0], edges[1]);
    let over2 = s.m.cmp(b, pred::OGE, edges[0], edges[2]);
    let over = s.m.bin(b, Bin::And, over1, over2);
    let corner = s.m.select(b, over, vertex[0], rest);
    let is_c0 = s.m.cmp(b, pred::EQ, corner, vertex[0]);
    let is_c1 = s.m.cmp(b, pred::EQ, corner, vertex[1]);

    // Every input of the three vertices: [element][column][vertex].
    let mut corners: Vec<Vec<[V; 3]>> = Vec::with_capacity(vs_len);
    for (id, e) in outputs[..vs_len].iter().enumerate() {
        let mut columns = Vec::with_capacity(usize::from(e.cols));
        for col in 0..e.cols {
            columns.push(vertex.map(|v| input(&mut s, id, e, col, v)));
        }
        corners.push(columns);
    }
    let mut emitted: Vec<Vec<[V; 6]>> = Vec::with_capacity(vs_len);
    for (id, columns) in corners.iter().enumerate() {
        let float = outputs[id].comp == 9;
        let mut out = Vec::with_capacity(columns.len());
        for &[p0, p1, p2] in columns {
            let fourth = if float {
                let a_12 = s.m.select(b, is_c1, p2, p0);
                let a = s.m.select(b, is_c0, p1, a_12);
                let other_12 = s.m.select(b, is_c1, p0, p1);
                let other = s.m.select(b, is_c0, p2, other_12);
                let at_12 = s.m.select(b, is_c1, p1, p2);
                let at = s.m.select(b, is_c0, p0, at_12);
                let sum = s.m.bin(b, Bin::Add, a, other);
                s.m.bin(b, Bin::Sub, sum, at)
            } else {
                // Provoking vertex is `v0`: flat/integer outputs follow `v0`.
                p0
            };
            // Keep `v0` as provoking vertex for both triangles:
            // corner 0: (v0, v1, v3), (v0, v3, v2)
            // corner 1: (v0, v1, v2), (v0, v2, v3)
            // corner 2: (v0, v1, v2), (v0, v3, v1)
            let third = s.m.select(b, is_c0, fourth, p2);
            let fifth = s.m.select(b, is_c1, p2, fourth);
            let sixth = s.m.select(b, is_c0, p2, p1);
            let sixth = s.m.select(b, is_c1, fourth, sixth);
            out.push([p0, p1, third, p0, fifth, sixth]);
        }
        emitted.push(out);
    }
    let number = primitive.map(|id| {
        let n = s.op(b, "primitiveID.i32", Attr::ReadNone, s.t.i32, 108, &[]);
        (id, n)
    });
    for v_out in 0..VERTICES as usize {
        for (id, columns) in emitted.iter().enumerate() {
            for (col, values) in columns.iter().enumerate() {
                output(&mut s, id, &outputs[id], col as u8, values[v_out]);
            }
        }
        if let Some((id, n)) = number {
            output(&mut s, id, &outputs[id], 0, n);
        }
        stream(&mut s, "emitStream", 97);
        if v_out == 2 {
            stream(&mut s, "cutStream", 98);
        }
    }
    s.m.terminate(b, Term::Ret);
    Some(s.finish())
}

fn suffix(e: &SigElement) -> &'static str {
    if e.comp == 9 { ".f32" } else { ".i32" }
}

fn input(s: &mut Shader, id: usize, e: &SigElement, col: u8, vertex: V) -> V {
    let ty = if e.comp == 9 { s.t.f32 } else { s.t.i32 };
    let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), vertex];
    let name = format!("loadInput{}", suffix(e));
    s.op(s.entry, &name, Attr::ReadNone, ty, 4, &args)
}

fn output(s: &mut Shader, id: usize, e: &SigElement, col: u8, x: V) {
    let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), x];
    let name = format!("storeOutput{}", suffix(e));
    s.op(s.entry, &name, Attr::NoUnwind, s.t.void, 5, &args);
}

fn stream(s: &mut Shader, name: &str, opcode: u32) {
    let zero = s.m.i8(0);
    s.op(s.entry, name, Attr::NoUnwind, s.t.void, opcode, &[zero]);
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::emit::HostShader;
    use crate::emit::host::{Draw, Host};
    use crate::native::HwStage;

    fn element(name: &str, kind: u8, row: u32, cols: u8, interp: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp,
            row: Some(row),
            col: 0,
            cols,
            usage: (1 << cols) - 1,
            half: false,
        }
    }

    fn host_shader(stage: HwStage, dxil: Vec<u8>) -> HostShader {
        HostShader {
            stage,
            dxil,
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            written_root_uavs: Vec::new(),
            stride_table: false,
            write_marks: false,
            half_views: Vec::new(),
        }
    }

    /// Three corners from the vertex index alone, the right angle at vertex
    /// `corner`, spanning the middle half of the target; the attribute is
    /// the position.
    fn vertex_shader(corner: u32) -> Vec<u8> {
        let mut s = Shader::new(false);
        let b = s.entry;
        let mut id = element("SV_VertexID", 1, 0, 1, 0);
        id.comp = 5;
        s.inputs = vec![id];
        s.outputs = vec![
            element("SV_Position", 3, 0, 4, 4),
            element("TEXCOORD", 0, 1, 2, 2),
        ];
        let u = s.m.undef(s.t.i32);
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(0), u];
        let v = s.op(b, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &args);
        // Relative to the corner: 0 (-,+), 1 (-,-)... : 0 top left corner,
        // then bottom left, then top right.
        let (lo, hi) = (s.m.f32((-0.5f32).to_bits()), s.m.f32(0.5f32.to_bits()));
        let (left, up) = (s.m.i32((corner + 1) % 3), s.m.i32((corner + 2) % 3));
        let is_up = s.m.cmp(b, pred::EQ, v, up);
        let is_left = s.m.cmp(b, pred::EQ, v, left);
        let x = s.m.select(b, is_up, hi, lo);
        let y = s.m.select(b, is_left, lo, hi);
        let (zero, one) = (s.m.f32(0), s.m.f32(1f32.to_bits()));
        for (id, values) in [(0, vec![x, y, zero, one]), (1, vec![x, y])] {
            for (col, value) in values.into_iter().enumerate() {
                let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col as u8), value];
                s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
        s.m.terminate(b, Term::Ret);
        s.finish()
    }

    /// The attribute, with 1 in z and w.
    fn pixel_shader() -> Vec<u8> {
        let mut s = Shader::new(true);
        let b = s.entry;
        s.inputs = vec![
            element("SV_Position", 3, 0, 4, 4),
            element("TEXCOORD", 0, 1, 2, 2),
        ];
        s.inputs[0].usage = 0;
        s.outputs = vec![element("SV_Target", 16, 0, 4, 0)];
        let one = s.m.f32(1f32.to_bits());
        for col in 0..4u8 {
            let value = if col < 2 {
                let u = s.m.undef(s.t.i32);
                let args = [s.m.i32(1), s.m.i32(0), s.m.i8(col), u];
                s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args)
            } else {
                one
            };
            let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), value];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, Term::Ret);
        s.finish()
    }

    #[test]
    fn rectangle_geometry_validates() {
        let path = crate::emit::validator::Validator::default_path();
        let Ok(mut v) = crate::emit::validator::Validator::load(path.as_deref()) else {
            eprintln!("no dxil.dll; skipped");
            return;
        };
        let mut vs = vertex_shader(0);
        v.validate(&mut vs).unwrap();
        v.validate(&mut pixel_shader()).unwrap();
        let mut gs = rectangle_geometry(&vs, None).unwrap();
        let ours = gs[4..20].to_vec();
        v.validate(&mut gs).unwrap();
        assert_eq!(gs[4..20], ours[..], "our hash differs from the validator's");
    }

    /// The whole rectangle is drawn, whichever vertex is at the right angle,
    /// and the attribute is the same plane in both halves.
    #[test]
    fn rectangles_are_filled() {
        let ps = host_shader(HwStage::Ps, pixel_shader());
        let mut ran = 0;
        for warp in [false, true] {
            let Ok(host) = Host::new(warp) else { continue };
            for corner in 0..3 {
                let vs = host_shader(HwStage::Vs, vertex_shader(corner));
                let gs = rectangle_geometry(&vs.dxil, Some(&ps.dxil)).unwrap();
                let (root, pso) = match host.geometry_pipeline(&vs, &gs, &ps) {
                    Ok(made) => made,
                    Err(e) => panic!("warp {warp}: {e}"),
                };
                let n = 16usize;
                let texels = host
                    .draw(
                        &root,
                        &pso,
                        &Draw {
                            roots: Vec::new(),
                            textures: &[],
                            samplers: &[],
                            vertices: &[],
                            stride: 0,
                            size: (n as u32, n as u32),
                            mesh_groups: 0,
                        },
                    )
                    .unwrap();
                for (i, t) in texels.iter().enumerate() {
                    let (px, py) = (i % n, i / n);
                    let inside = (4..12).contains(&px) && (4..12).contains(&py);
                    assert_eq!(t[3] == 1.0 && t[2] == 1.0, inside, "corner {corner} {px},{py}: {t:?}");
                    if inside {
                        let x = (px as f32 + 0.5) / n as f32 * 2.0 - 1.0;
                        let y = 1.0 - (py as f32 + 0.5) / n as f32 * 2.0;
                        assert!(
                            (t[0] - x).abs() < 1e-4 && (t[1] - y).abs() < 1e-4,
                            "corner {corner} {px},{py}: {t:?}"
                        );
                    }
                }
                ran += 1;
            }
        }
        if ran == 0 {
            eprintln!("no host device; skipped");
        }
    }
}
