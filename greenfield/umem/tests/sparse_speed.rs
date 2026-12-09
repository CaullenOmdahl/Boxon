#![cfg(unix)]
//! Shader read speed through the sparse (PRT) windows, contiguous and scattered. (The plain-buffer arm went
//! with umem's per-chunk mode, flatimpl 2026-11-29.)
//! Needs `glslc` on PATH. Streaming reads and dependent (pointer-chasing) reads.
mod common;
use ash::vk;
use common::*;
use std::time::Instant;
use umem::*;

const STREAM: &str = r#"#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
layout(buffer_reference, std430) buffer B { uint d[]; };
layout(push_constant) uniform P { uvec2 base; uvec2 out_; uint words; uint steps; } p;
layout(local_size_x = 256) in;
void main() {
    B b = B(p.base); B o = B(p.out_);
    uint n = gl_NumWorkGroups.x * 256u;
    uint i = gl_GlobalInvocationID.x;
    uint s = 0;
    for (uint k = i; k < p.words; k += n) s += b.d[k];
    o.d[i] = s;
}"#;
const CHASE: &str = r#"#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
layout(buffer_reference, std430) buffer B { uint d[]; };
layout(push_constant) uniform P { uvec2 base; uvec2 out_; uint words; uint steps; } p;
layout(local_size_x = 256) in;
void main() {
    B b = B(p.base); B o = B(p.out_);
    uint i = gl_GlobalInvocationID.x;
    uint lines = p.words / 16u;
    uint idx = (i * 2654435761u) % lines;
    for (uint k = 0; k < p.steps; k++) idx = b.d[idx * 16u];
    o.d[i] = idx;
}"#;

#[derive(Clone, Copy, PartialEq)]
enum Layout { SparseContiguous, Sparse64K, Sparse4K }

struct Pipe { pipeline: vk::Pipeline, layout: vk::PipelineLayout }

unsafe fn pipe(d: &ash::Device, src: &str, name: &str) -> Pipe {
    let dir = std::env::temp_dir().join(format!("umem-spd-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (c, o) = (dir.join(format!("{name}.comp")), dir.join(format!("{name}.spv")));
    std::fs::write(&c, src).unwrap();
    let st = std::process::Command::new("glslc").args(["--target-env=vulkan1.3", "-fshader-stage=compute", "-o"]).arg(&o).arg(&c).status().expect("glslc");
    assert!(st.success());
    let bytes = std::fs::read(&o).unwrap();
    let words: Vec<u32> = bytes.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap();
    let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(24)];
    let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None).unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let pipeline = d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).unwrap()[0];
    Pipe { pipeline, layout }
}

fn run(h: &Harness, p: &Pipe, base: u64, out: u64, words: u32, steps: u32, groups: u32) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        h.gpu(|d, cb| unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
            let mut pc = [0u32; 6];
            pc[0] = base as u32; pc[1] = (base >> 32) as u32; pc[2] = out as u32; pc[3] = (out >> 32) as u32; pc[4] = words; pc[5] = steps;
            let bytes: Vec<u8> = pc.iter().flat_map(|x| x.to_le_bytes()).collect();
            d.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            d.cmd_dispatch(cb, groups, 1, 1);
        });
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn scenario(kind: Kind, layout: Layout) {
    const LEN: u64 = 128 * MIB;
    let h = harness(small_cfg());
    let (sp, ch) = unsafe { (pipe(h.mem.device(), STREAM, "stream"), pipe(h.mem.device(), CHASE, "chase")) };
    let v = window_low(LEN);
    let outb = h.mem.commit(Kind::GttCached, window_low(MIB), MIB).unwrap();
    let t = Instant::now();
    let _src = match layout {
        Layout::SparseContiguous => h.mem.commit(kind, v, LEN).unwrap(),
        Layout::Sparse64K | Layout::Sparse4K => {
            let piece = if layout == Layout::Sparse64K { 64 * KIB } else { 4 * KIB };
            let n = LEN / piece;
            let s = window_low(LEN);
            let src = h.mem.commit(kind, s, LEN).unwrap();
            // scrambled: window page i shows block page (i * odd) mod n
            let mul = 40503u64 | 1;
            for i in 0..n { h.mem.view(&src, ((i * mul) % n) * piece, piece, v + (i * piece) as usize).unwrap(); }
            src
        }
    };
    let setup = t.elapsed().as_secs_f64();
    // chain: one random cycle through all 64-byte lines, written through the CPU view at v
    let lines = (LEN / 64) as usize;
    let mut order: Vec<u32> = (0..lines as u32).collect();
    let mut x = 0x1234_5678_9abc_def0u64;
    for i in (1..lines).rev() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; order.swap(i, (x % i as u64) as usize); } // Sattolo
    unsafe {
        for i in 0..lines { wr(v + order[i] as usize * 64, order[(i + 1) % lines]); }
    }
    let base = h.mem.locate(v).unwrap().device_address;
    let out = outb.device_address();
    let words = (LEN / 4) as u32;
    let ts = run(&h, &sp, base, out, words, 0, 1024);
    let steps = 128;
    let tc = run(&h, &ch, base, out, words, steps, 256);
    println!("  {kind:?} {:<17} stream {:7.1} GB/s   chase {:6.1} ns/dependent access (65536 threads x {steps})   [setup {setup:.2}s]",
        match layout { Layout::SparseContiguous => "sparse contiguous", Layout::Sparse64K => "sparse 64K scatter", Layout::Sparse4K => "sparse 4K scatter" },
        LEN as f64 / ts / 1e9, tc * 1e9 / steps as f64);
    unsafe { h.mem.device().device_wait_idle().ok(); }
}

#[test]
fn sparse_vs_plain_read_speed() {
    for kind in [Kind::Vram, Kind::GttCached] {
        for l in [Layout::SparseContiguous, Layout::Sparse64K, Layout::Sparse4K] { scenario(kind, l); }
    }
}
