//! vk-scopetest: what the card's memory scopes do to the structure builder's climb.
//!
//! Runs shaders/scopetest.comp (a bottom-up climb over a complete binary tree: store a node, add to
//! the parent's counter, the second arrival loads its sibling) with loads and stores in CU scope or
//! in device scope, and counts on the card how often a second arrival loaded something other than
//! what its sibling stored, and on the CPU how many nodes ended wrong.
//!
//! Usage: `vk-scopetest [log2 leaves, default 20] [rounds, default 8]`. A few seconds; the buffers
//! (16 MiB at 2^20 leaves) are host memory the card reads in place, as the title's memory is. Result: learnings known-wrong.md ("Memory scope").
//!
//! Why home-made (rule 19): no capture tool shows a cache's stale line; the result is what
//! `coherent.rs` rests on (rule 6).
use ash::vk;
use vkback::dev::Dev;

const MODES: [(u32, &str); 8] = [
    (0, "loads CU, stores CU (how dxil-spirv's module reaches GFX12)"),
    (1, "loads device, stores CU"),
    (2, "loads CU, stores device"),
    (3, "loads device, stores device (the console's GLC+DLC / GLC)"),
    (4, "loads CU, stores CU, ancestors' siblings read first"),
    (5, "loads device, stores CU, ancestors' siblings read first"),
    (6, "loads CU, stores device, ancestors' siblings read first"),
    (7, "loads device, stores device, ancestors' siblings read first"),
];

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let log2: u32 = a.get(1).map_or(20, |s| s.parse().expect("log2 leaves"));
    let rounds: u32 = a.get(2).map_or(8, |s| s.parse().expect("rounds"));
    let leaves = 1u32 << log2;
    let d = Dev::new()?;
    println!("{}: {} leaves ({} groups of 32), {} rounds a mode", d.name, leaves, leaves / 32, rounds);
    let e = |x: vk::Result| x.to_string();
    unsafe {
        let bytes = u64::from(leaves) * 2 * 4;
        let nodes = d.buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
        let counters = d.buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
        let result = d.buffer(64, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
        let bind = |i: u32| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE);
        let binds = [bind(0), bind(1), bind(2), bind(3)];
        let dsl = d.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None).map_err(e)?;
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(4)];
        let pool = d.dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(e)?;
        let dsls = [dsl];
        let set = d.dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&dsls)).map_err(e)?[0];
        let info = |b: vk::Buffer| [vk::DescriptorBufferInfo::default().buffer(b).range(vk::WHOLE_SIZE)];
        let infos = [info(nodes.buf), info(nodes.buf), info(counters.buf), info(result.buf)];
        let writes: Vec<_> = infos.iter().enumerate().map(|(i, inf)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(inf)).collect();
        d.dev.update_descriptor_sets(&writes, &[]);
        let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(8)];
        let layout = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None).map_err(e)?;
        // Read when run, not built in: the .spv files are untracked, and a worktree without this one
        // must still build vkback's binaries and tests.
        let spv = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/scopetest.spv");
        let bytes = std::fs::read(spv).map_err(|e| format!("{spv}: {e} (glslc --target-env=vulkan1.2 shaders/scopetest.comp -o shaders/scopetest.spv)"))?;
        let code: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let module = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(e)?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let pipe = d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, x)| e(x))?[0];
        let words = |b: &vkback::dev::Buf| std::slice::from_raw_parts_mut(b.ptr.cast::<u32>(), (b.size / 4) as usize);
        for (mode, what) in MODES {
            let (mut on_card, mut bad_nodes, mut bad_counters, mut bad_roots, mut first) = (0u64, 0u64, 0u64, 0u32, String::new());
            for _ in 0..rounds {
                words(&nodes).fill(0);
                words(&counters).fill(0);
                words(&result).fill(0);
                d.one_shot(|cb| {
                    d.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                    d.dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                    let pc: Vec<u8> = [leaves, mode].iter().flat_map(|w| w.to_le_bytes()).collect();
                    d.dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                    d.dev.cmd_dispatch(cb, leaves / 32, 1, 1);
                })?;
                let (n, c, r) = (words(&nodes), words(&counters), words(&result));
                on_card += u64::from(r[0]);
                bad_roots += u32::from(r[1] != 1 || n[1] != leaves);
                // Node k of level l (2^l <= k < 2^(l+1)) has leaves >> l leaves under it; every inner node is reached twice.
                for k in 1..(2 * leaves) as usize {
                    bad_nodes += u64::from(n[k] != leaves >> k.ilog2());
                    bad_counters += u64::from(k < leaves as usize && c[k] != 2);
                }
                if first.is_empty() && r[0] != 0 {
                    first = (0..7.min(r[0] as usize)).map(|i| format!("node {:#x} (level {}) read as {:#x}", r[2 + 2 * i], r[2 + 2 * i].ilog2(), r[3 + 2 * i])).collect::<Vec<_>>().join("; ");
                }
            }
            println!("mode {mode}: {what}\n   stale sibling loads seen on the card {on_card}, wrong nodes {bad_nodes}, counters not 2 {bad_counters}, rounds with a wrong root {bad_roots} of {rounds}");
            if !first.is_empty() {
                println!("   first: {first}");
            }
        }
    }
    Ok(())
}
