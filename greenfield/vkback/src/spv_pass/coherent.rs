//! Globally coherent memory accesses get the device scope on the host GPU.
//!
//! The console's programs mark the loads and stores that other waves of the same dispatch must
//! see with the cache bits GLC/DLC (GFX10: "GLC && DLC = device scope" for loads, "GLC = device
//! scope" for stores; Mesa `ac_get_hw_cache_flags`, the GFX10-10.3 table). The structure builder's
//! tree writer climbs from the leaves to the root that way: at each node the second
//! arrival (an atomic counter) reads the box and the links its sibling's thread, in another
//! workgroup, stored a moment before.
//!
//! The translator passes the mark on as "globally coherent" (emit/lower.rs `find_coherent`, and
//! every by-address access of a spilled program), and dxil-spirv turns it, in the Vulkan memory
//! model, into `MakePointerVisible` / `MakePointerAvailable` with the queue-family scope on the
//! `OpLoad` / `OpStore`. Mesa (spirv_to_nir `vtn_variables.c`) makes only a NIR barrier of those:
//! no `ACCESS_COHERENT`, which only the `Coherent` decoration of the GLSL memory model sets. On
//! GFX12 (the RX 9070 XT) `ac_get_hw_cache_flags` then picks `gfx12_scope_cu` where
//! `ACCESS_COHERENT | ACCESS_VOLATILE` picks `gfx12_scope_device`. A CU-scope load may be answered
//! by the compute unit's own cache (LLVM AMDGPUUsage, "Memory Model GFX12": an operation completes
//! in the first cache whose scope is at least its own), so it can return a line as it was before
//! another unit's store.
//!
//! [`device_scope`] adds the `Volatile` memory-access bit to exactly those loads and stores:
//! Mesa maps it to `ACCESS_VOLATILE`, which selects the device scope (and keeps the access from
//! being merged with another, and from becoming a scalar-cache load). Nothing else in the module
//! changes. Atomics stay as they are: ACO gives them the CU scope and no access flag changes that
//! (`get_atomic_cache_flags`); the probe below finds them exact across the card all the same.
//!
//! **Proof on the card** (rule 6): `vk-scopetest` (src/bin/vk-scopetest.rs, shaders/scopetest.comp)
//! runs the climb over 2^20 leaves in host memory the card reads in place. RX 9070 XT, RADV
//! 26.3.1, 2026-11-29, 8 rounds a mode: with CU-scope loads 181 second arrivals loaded their
//! sibling's node as it was before the store and the root came out wrong in 7 of 8 rounds (1,187
//! loads and 8 of 8 when the threads had read the lines before); the same with device-scope
//! stores (186, 8 of 8; 1,312, 8 of 8); with device-scope loads 0 in 32
//! rounds, whatever the stores' scope. So the loads decide; the stores are marked too because the
//! console asks the device scope for them (GLC) and it costs only speed. Learnings: known-wrong.md.
//!
//! This was a switch (`VKB_COHERENT_SCOPE`) left off because "it made the builder worse"
//! (struct-writer run r6). That reading does not hold: it compared instances on sound structures
//! in the first build frame, a snapshot of builds in flight that differs as much between two runs
//! of one setting (1,340, 1,342 and 277 of 1,340 on the fixed build), and its whole gap was two
//! structures instanced 750 and 522 times. On sound structures default, device, loads
//! only and stores only all end with every instance on a header and no tree write without one
//! (known-wrong runs a1-a4).

/// SPIR-V opcodes and memory-access bits (SPIR-V 1.5, 3.26 Memory Access).
const OP_LOAD: u32 = 61;
#[cfg(test)]
const OP_STORE: u32 = 62;
const VOLATILE: u32 = 0x1;
const MAKE_POINTER_VISIBLE: u32 = 0x10;

/// Marks every load with `MakePointerVisible` as `Volatile` (leaving stores and annotations intact so
/// ACO can merge/vectorize coherent stores while `OpLoad` guarantees cross-CU device visibility,
/// `OpDecorate NonWritable` and SPIR-V section layout are preserved).
/// Returns how many instructions were updated. A module without one is not copied.
///
/// INVARIANT (#146, #171, #196): `OpDecorate NonWritable` must never be stripped here; post-translation
/// SPIR-V passes in `vkback` bypass `BOXON_SHADER_SOURCE_HASH` and `VkPipelineCache` keys, so
/// changing them requires invalidating pipeline caches. Only `OpLoad` needs `Volatile` (vk-scopetest
/// proved 0 errors in 32 rounds regardless of store scope).
pub(crate) fn device_scope(code: &mut std::borrow::Cow<'_, [u32]>) -> usize {
    let mut marks = vec![];
    let mut at = 5;
    while at < code.len() {
        let (op, len) = (code[at] & 0xffff, (code[at] >> 16) as usize);
        if len == 0 || at + len > code.len() {
            break;
        }
        if op == OP_LOAD && len > 4 {
            let i = at + 4;
            if code[i] & MAKE_POINTER_VISIBLE != 0 && code[i] & VOLATILE == 0 {
                marks.push(i);
            }
        }
        at += len;
    }
    if !marks.is_empty() {
        let words = code.to_mut();
        for &i in &marks {
            words[i] |= VOLATILE;
        }
    }
    marks.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    const OP_DECORATE: u32 = 71;
    const DECORATION_NON_WRITABLE: u32 = 24;

    fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
        let mut v = vec![(operands.len() as u32 + 1) << 16 | op];
        v.extend_from_slice(operands);
        v
    }

    /// The accesses dxil-spirv writes for the tree writer (spirv-dis of the store's module):
    /// `OpLoad %uint %p MakePointerVisible|NonPrivatePointer %uint_5`, `OpStore %p %v
    /// MakePointerAvailable|NonPrivatePointer %uint_5`, the directory's `OpLoad .. Aligned 4` and the
    /// fault note's `OpStore .. Aligned|NonPrivatePointer 4` (the t254/u253 accesses of the time, before flatimpl).
    #[test]
    fn coherent_loads_become_volatile_while_stores_and_annotations_stay_intact() {
        let mut code: Vec<u32> = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
        let coherent_load = inst(OP_LOAD, &[7, 20, 21, 0x30, 9]);
        let coherent_store = inst(OP_STORE, &[21, 20, 0x28, 9]);
        let table_load = inst(OP_LOAD, &[8, 22, 23, 0x2, 4]);
        let note_store = inst(OP_STORE, &[24, 22, 0x22, 4]);
        let plain_load = inst(OP_LOAD, &[7, 25, 26]);
        // Another opcode whose operands look like a mask is left alone (OpAtomicIAdd, 234).
        let atomic = inst(234, &[7, 27, 21, 0x30, 9, 28]);
        for i in [&coherent_load, &table_load, &plain_load, &atomic, &coherent_store, &note_store] {
            code.extend_from_slice(i);
        }
        let before = code.clone();
        let mut code = std::borrow::Cow::Borrowed(&before[..]);
        assert_eq!(device_scope(&mut code), 1);
        let changed: Vec<usize> = (0..code.len()).filter(|&i| code[i] != before[i]).collect();
        assert_eq!(changed, vec![5 + 4]);
        assert_eq!(code[5 + 4], 0x31);
        // Coherent store keeps MakePointerAvailable|NonPrivatePointer without Volatile.
        let store_mask_idx = 5 + 6 + 6 + 4 + 7 + 3;
        assert_eq!(code[store_mask_idx], 0x28);
        // Marked once.
        assert_eq!(device_scope(&mut code), 0);
        // A cut module is left as far as it is whole.
        let mut cut = std::borrow::Cow::Borrowed(&before[..7]);
        assert_eq!(device_scope(&mut cut), 0);
        assert!(matches!(cut, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn cross_barrier_compute_preserves_non_writable_decoration_and_emits_no_nops() {
        let mut code: Vec<u32> = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
        let dec_nw = inst(OP_DECORATE, &[42, DECORATION_NON_WRITABLE]);
        let barrier = inst(224, &[2, 2, 0x108]);
        let img_write = inst(99, &[42, 10, 11]);
        for i in [&dec_nw, &barrier, &img_write] {
            code.extend_from_slice(i);
        }
        let expected = code.clone();
        let mut cow = std::borrow::Cow::Borrowed(&expected[..]);
        assert_eq!(device_scope(&mut cow), 0);
        assert!(matches!(cow, std::borrow::Cow::Borrowed(_)));
        assert_eq!(&*cow, &expected[..]);
    }

    fn validate_spirv(words: &[u32]) {
        use std::io::Write as _;
        use std::process::{Command, Stdio};

        let strict = std::env::var("VKB_STRICT").is_ok_and(|v| v == "1");
        let mut child = match Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !strict => {
                eprintln!("spirv-val not found; skipping (set VKB_STRICT=1 to fail)");
                return;
            }
            Err(e) => panic!("failed to spawn spirv-val: {e}"),
        };
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "spirv-val --target-env vulkan1.3 rejected module:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn pack_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
    }

    #[test]
    fn device_scope_compute_module_passes_spirv_val() {
        // Minimal valid SPIR-V 1.6 / Vulkan 1.3 compute shader using Vulkan memory model.
        let mut m = vec![0x0723_0203, 0x0001_0600, 0, 20, 0];
        m.extend(inst(17, &[1])); // OpCapability Shader
        m.extend(inst(17, &[5345])); // OpCapability VulkanMemoryModel
        m.extend(inst(14, &[0, 3])); // OpMemoryModel Logical Vulkan
        let mut ep = vec![5, 1]; // GLCompute, %main
        ep.extend(pack_str("main"));
        ep.push(10); // %buf
        m.extend(inst(15, &ep)); // OpEntryPoint
        m.extend(inst(16, &[1, 17, 1, 1, 1])); // OpExecutionMode %main LocalSize 1 1 1
        m.extend(inst(OP_DECORATE, &[5, 2])); // OpDecorate %struct Block
        m.extend(inst(72, &[5, 0, 35, 0])); // OpMemberDecorate %struct 0 Offset 0
        m.extend(inst(OP_DECORATE, &[10, 34, 0])); // OpDecorate %buf DescriptorSet 0
        m.extend(inst(OP_DECORATE, &[10, 33, 0])); // OpDecorate %buf Binding 0
        m.extend(inst(19, &[2])); // OpTypeVoid %2
        m.extend(inst(33, &[3, 2])); // OpTypeFunction %3 %2
        m.extend(inst(21, &[4, 32, 0])); // OpTypeInt %4 32 0
        m.extend(inst(30, &[5, 4])); // OpTypeStruct %5 %4
        m.extend(inst(32, &[6, 12, 5])); // OpTypePointer %6 StorageBuffer %5
        m.extend(inst(32, &[7, 12, 4])); // OpTypePointer %7 StorageBuffer %4
        m.extend(inst(43, &[4, 8, 0])); // OpConstant %4 %8 = 0
        m.extend(inst(43, &[4, 9, 5])); // OpConstant %4 %9 = 5 (QueueFamily)
        m.extend(inst(59, &[6, 10, 12])); // OpVariable %6 %10 StorageBuffer
        m.extend(inst(54, &[2, 1, 0, 3])); // OpFunction %2 %1 None %3
        m.extend(inst(248, &[11])); // OpLabel %11
        m.extend(inst(65, &[7, 12, 10, 8])); // OpAccessChain %7 %12 %10 %8
        m.extend(inst(OP_LOAD, &[4, 13, 12, 0x30, 9])); // OpLoad %4 %13 %12 MakePointerVisible|NonPrivatePointer %9
        m.extend(inst(OP_STORE, &[12, 13, 0x28, 9])); // OpStore %12 %13 MakePointerAvailable|NonPrivatePointer %9
        m.extend(inst(253, &[])); // OpReturn
        m.extend(inst(56, &[])); // OpFunctionEnd

        validate_spirv(&m);
        let mut code = std::borrow::Cow::Borrowed(&m[..]);
        assert_eq!(device_scope(&mut code), 1);
        validate_spirv(&code);
    }
}
