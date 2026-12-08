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
const OP_NOP: u32 = 0;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_IMAGE_WRITE: u32 = 99;
const OP_CONTROL_BARRIER: u32 = 224;
const DECORATION_NON_WRITABLE: u32 = 24;
const VOLATILE: u32 = 0x1;
const MAKE_POINTER_AVAILABLE: u32 = 0x8;
const MAKE_POINTER_VISIBLE: u32 = 0x10;

/// Marks every load with `MakePointerVisible` and every store with `MakePointerAvailable`
/// `Volatile`; in cross-`OpControlBarrier` shaders with coherent/image writes, also strips
/// `OpDecorate <id> NonWritable` (replacing with `OpNop`s) so RADV does not treat sibling-CU
/// UAV loads as invariant across the workgroup barrier (#154).
/// Returns how many instructions were updated. A module without one is not copied.
pub(crate) fn device_scope(code: &mut std::borrow::Cow<'_, [u32]>) -> usize {
    let mut marks = vec![];
    let mut non_writable_spans: Vec<(usize, usize)> = vec![];
    let mut has_barrier = false;
    let mut has_write = false;
    let mut at = 5;
    while at < code.len() {
        let (op, len) = (code[at] & 0xffff, (code[at] >> 16) as usize);
        if len == 0 || at + len > code.len() {
            break;
        }
        match op {
            OP_CONTROL_BARRIER => has_barrier = true,
            OP_IMAGE_WRITE => has_write = true,
            OP_DECORATE if len == 3 && code[at + 2] == DECORATION_NON_WRITABLE => {
                non_writable_spans.push((at, len));
            }
            OP_LOAD if len > 4 => {
                let i = at + 4;
                if code[i] & MAKE_POINTER_VISIBLE != 0 && code[i] & VOLATILE == 0 {
                    marks.push(i);
                }
            }
            OP_STORE if len > 3 => {
                let i = at + 3;
                if code[i] & MAKE_POINTER_AVAILABLE != 0 {
                    has_write = true;
                    if code[i] & VOLATILE == 0 {
                        marks.push(i);
                    }
                }
            }
            _ => {}
        }
        at += len;
    }
    let strip_nw = has_barrier && has_write && !non_writable_spans.is_empty();
    let total = marks.len() + if strip_nw { non_writable_spans.len() } else { 0 };
    if total > 0 {
        let words = code.to_mut();
        for &i in &marks {
            words[i] |= VOLATILE;
        }
        if strip_nw {
            for (pos, len) in non_writable_spans {
                for w in &mut words[pos..pos + len] {
                    *w = (1u32 << 16) | OP_NOP;
                }
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn coherent_loads_and_stores_become_volatile_and_nothing_else_changes() {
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
        assert_eq!(device_scope(&mut code), 2);
        let changed: Vec<usize> = (0..code.len()).filter(|&i| code[i] != before[i]).collect();
        assert_eq!(changed, vec![5 + 4, 5 + 6 + 6 + 4 + 7 + 3]);
        assert_eq!(code[5 + 4], 0x31);
        assert_eq!(code[changed[1]], 0x29);
        // Marked once.
        assert_eq!(device_scope(&mut code), 0);
        // A cut module is left as far as it is whole.
        let mut cut = std::borrow::Cow::Borrowed(&before[..7]);
        assert_eq!(device_scope(&mut cut), 0);
        assert!(matches!(cut, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn cross_barrier_compute_strips_non_writable_decoration() {
        let mut code: Vec<u32> = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
        let dec_nw = inst(OP_DECORATE, &[42, DECORATION_NON_WRITABLE]);
        let barrier = inst(OP_CONTROL_BARRIER, &[2, 2, 0x108]);
        let img_write = inst(OP_IMAGE_WRITE, &[42, 10, 11]);
        for i in [&dec_nw, &barrier, &img_write] {
            code.extend_from_slice(i);
        }
        let mut cow = std::borrow::Cow::Owned(code);
        assert_eq!(device_scope(&mut cow), 1);
        assert_eq!(&cow[5..8], &[1 << 16, 1 << 16, 1 << 16]);
        assert_eq!(device_scope(&mut cow), 0);
    }
}
