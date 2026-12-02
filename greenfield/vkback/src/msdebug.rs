//! Mesh shader SV_Position / primitive diagnostic instrumentation (`VKB_MSDEBUG`).

use ash::vk;

impl crate::VulkanBackend {
    /// Debug (VKB_MSDEBUG): a mesh shader that also stores every SV_Position component into a host-visible buffer
    /// at ((workgroup * 128 + vertex) * 4 + component), by device address constant.
    pub(crate) fn patch_mesh_debug(&mut self, spirv: &[u32], hash: &str) -> Result<Vec<u32>, String> {
        if self.msdebug.is_none() {
            let b = self.d.buffer(8192 * 128 * 28 + 8192 * 64, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
            unsafe { std::ptr::write_bytes(b.ptr, 0xFF, b.size as usize) };
            self.msdebug = Some(b);
        }
        let va = self.msdebug.as_ref().unwrap().addr;
        let dir = self.cfg.tools.scratch.join("msdebug");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let (inp, asm, out) = (dir.join(format!("{hash}.spv")), dir.join(format!("{hash}.spvasm")), dir.join(format!("{hash}.dbg.spv")));
        let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&inp, bytes).map_err(|e| e.to_string())?;
        let o = std::process::Command::new("spirv-dis").arg(&inp).arg("-o").arg(&asm).output().map_err(|e| e.to_string())?;
        if !o.status.success() {
            return Err("spirv-dis failed".into());
        }
        let text = std::fs::read_to_string(&asm).map_err(|e| e.to_string())?;
        let lines: Vec<&str> = text.lines().collect();
        let mut chains: std::collections::HashMap<String, (String, String)> = Default::default();
        let mut ichains: std::collections::HashMap<String, String> = Default::default();
        let mut ssbo_chains: std::collections::HashSet<String> = Default::default();
        let mut nloads = 0usize;
        let mut outl: Vec<String> = vec![];
        let mut k = 0;
        for l in &lines {
            outl.push((*l).to_owned());
            let t: Vec<&str> = l.split_whitespace().collect();
            if t.len() >= 5 && t[1] == "=" && t[2] == "OpAccessChain" && t[3] == "%_ptr_StorageBuffer_uint" {
                ssbo_chains.insert(t[0].to_owned());
            }
            if t.len() == 5 && t[1] == "=" && t[2] == "OpLoad" && t[3] == "%uint" && ssbo_chains.contains(t[4]) && nloads < 16 {
                let j = nloads;
                nloads += 1;
                k += 1;
                outl.push(format!("%aA{k} = OpAccessChain %_ptr_Input_uint %gl_WorkGroupID %uint_0"));
                outl.push(format!("%aB{k} = OpLoad %uint %aA{k}"));
                outl.push(format!("%aC{k} = OpIMul %uint %aB{k} %dbg_c16"));
                outl.push(format!("%aD{k} = OpIAdd %uint %aC{k} %dbg_j{j}"));
                outl.push(format!("%aG{k} = OpUConvert %ulong %aD{k}"));
                outl.push(format!("%aH{k} = OpIMul %ulong %aG{k} %dbg_l4"));
                outl.push(format!("%aI{k} = OpIAdd %ulong %dbg_abase %aH{k}"));
                outl.push(format!("%aJ{k} = OpConvertUToPtr %_ptr_PhysicalStorageBuffer_uint %aI{k}"));
                outl.push(format!("OpStore %aJ{k} {} Aligned 4", t[0]));
            }
            if t.len() >= 6 && t[1] == "=" && t[2] == "OpAccessChain" && t[4] == "%indices" {
                ichains.insert(t[0].to_owned(), t[5].to_owned());
            }
            if t.len() >= 7 && t[1] == "=" && t[2] == "OpAccessChain" && t[4] == "%SV_Position" {
                chains.insert(t[0].to_owned(), (t[5].to_owned(), t[6].to_owned()));
            }
            if t.len() == 3 && t[0] == "OpStore" {
                if let Some(v) = ichains.get(t[1]) {
                    k += 1;
                    for c in 0..3 {
                        outl.push(format!("%iA{k}_{c} = OpAccessChain %_ptr_Input_uint %gl_WorkGroupID %uint_0"));
                        outl.push(format!("%iB{k}_{c} = OpLoad %uint %iA{k}_{c}"));
                        outl.push(format!("%iC{k}_{c} = OpIMul %uint %iB{k}_{c} %uint_128"));
                        outl.push(format!("%iD{k}_{c} = OpIAdd %uint %iC{k}_{c} {v}"));
                        outl.push(format!("%iE{k}_{c} = OpIMul %uint %iD{k}_{c} %dbg_c3"));
                        outl.push(format!("%iF{k}_{c} = OpIAdd %uint %iE{k}_{c} %dbg_c{c}"));
                        outl.push(format!("%iG{k}_{c} = OpUConvert %ulong %iF{k}_{c}"));
                        outl.push(format!("%iH{k}_{c} = OpIMul %ulong %iG{k}_{c} %dbg_l4"));
                        outl.push(format!("%iI{k}_{c} = OpIAdd %ulong %dbg_ibase %iH{k}_{c}"));
                        outl.push(format!("%iJ{k}_{c} = OpConvertUToPtr %_ptr_PhysicalStorageBuffer_uint %iI{k}_{c}"));
                        outl.push(format!("%iK{k}_{c} = OpCompositeExtract %uint {} {c}", t[2]));
                        outl.push(format!("OpStore %iJ{k}_{c} %iK{k}_{c} Aligned 4"));
                    }
                }
                if let Some((v, c)) = chains.get(t[1]) {
                    k += 1;
                    let comp = c.trim_start_matches("%uint_");
                    outl.push(format!("%dbgA{k} = OpAccessChain %_ptr_Input_uint %gl_WorkGroupID %uint_0"));
                    outl.push(format!("%dbgB{k} = OpLoad %uint %dbgA{k}"));
                    outl.push(format!("%dbgC{k} = OpIMul %uint %dbgB{k} %uint_128"));
                    outl.push(format!("%dbgD{k} = OpIAdd %uint %dbgC{k} {v}"));
                    outl.push(format!("%dbgE{k} = OpIMul %uint %dbgD{k} %dbg_c4"));
                    outl.push(format!("%dbgF{k} = OpIAdd %uint %dbgE{k} %dbg_c{comp}"));
                    outl.push(format!("%dbgG{k} = OpUConvert %ulong %dbgF{k}"));
                    outl.push(format!("%dbgH{k} = OpIMul %ulong %dbgG{k} %dbg_l4"));
                    outl.push(format!("%dbgI{k} = OpIAdd %ulong %dbg_base %dbgH{k}"));
                    outl.push(format!("%dbgJ{k} = OpConvertUToPtr %_ptr_PhysicalStorageBuffer_float %dbgI{k}"));
                    outl.push(format!("OpStore %dbgJ{k} {} Aligned 4", t[2]));
                }
            }
        }
        if k == 0 {
            return Err("no SV_Position stores found".into());
        }
        let consts = [
            "%dbg_c4 = OpConstant %uint 4".to_owned(),
            "%dbg_c0 = OpConstant %uint 0".to_owned(),
            "%dbg_c1 = OpConstant %uint 1".to_owned(),
            "%dbg_c2 = OpConstant %uint 2".to_owned(),
            "%dbg_c3 = OpConstant %uint 3".to_owned(),
            "%dbg_l4 = OpConstant %ulong 4".to_owned(),
            format!("%dbg_base = OpConstant %ulong {va}"),
            format!("%dbg_ibase = OpConstant %ulong {}", va + 8192 * 128 * 16),
            format!("%dbg_abase = OpConstant %ulong {}", va + 8192 * 128 * 28),
            "%dbg_c16 = OpConstant %uint 16".to_owned(),
            "%_ptr_PhysicalStorageBuffer_uint = OpTypePointer PhysicalStorageBuffer %uint".to_owned(),
        ];
        let mut consts = consts.to_vec();
        // Types the patch needs that a shader may not declare (9 shaders in vk25 had no %ulong:
        // "Type for Constant must be a scalar"); declared ahead of the constants.
        let has = |l: &str| outl.iter().any(|x| x.trim() == l);
        if !has("%ulong = OpTypeInt 64 0") {
            consts.insert(0, "%ulong = OpTypeInt 64 0".to_owned());
            if !has("OpCapability Int64") {
                outl.insert(0, "OpCapability Int64".to_owned());
            }
        }
        if !outl.iter().any(|x| x.contains("%_ptr_PhysicalStorageBuffer_float = OpTypePointer")) {
            consts.push("%_ptr_PhysicalStorageBuffer_float = OpTypePointer PhysicalStorageBuffer %float".to_owned());
        }
        let at = outl.iter().position(|l| l.contains("= OpFunction")).ok_or("no function")?;
        for j in 0..16 {
            consts.push(format!("%dbg_j{j} = OpConstant %uint {j}"));
        }
        for (i, c) in consts.iter().enumerate() {
            outl.insert(at + i, c.clone());
        }
        std::fs::write(&asm, outl.join("\n")).map_err(|e| e.to_string())?;
        let o = std::process::Command::new("spirv-as").arg("--target-env").arg("vulkan1.3").arg(&asm).arg("-o").arg(&out).output().map_err(|e| e.to_string())?;
        if !o.status.success() {
            return Err(format!("spirv-as: {}", String::from_utf8_lossy(&o.stderr)));
        }
        let b = std::fs::read(&out).map_err(|e| e.to_string())?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// Prints what the mesh shader wrote to SV_Position during the last mesh draw, and resets the buffer.
    pub(crate) fn msdebug_report(&mut self, label: &str) {
        let Some(b) = &self.msdebug else { return };
        let n = 8192 * 128;
        let w = unsafe { std::slice::from_raw_parts(b.ptr as *const u32, n * 4) };
        let (mut written, mut nan, mut wle0, mut outside, mut zout, mut ok) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut xmin, mut xmax, mut ymin, mut ymax, mut zmin, mut zmax, mut wmin, mut wmax) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN, f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        let mut first = None;
        for i in 0..n {
            let v = &w[i * 4..i * 4 + 4];
            if v[3] == 0xFFFF_FFFF {
                continue;
            }
            written += 1;
            let f: Vec<f32> = v.iter().map(|x| f32::from_bits(*x)).collect();
            if first.is_none() {
                first = Some(f.clone());
            }
            if f.iter().any(|x| !x.is_finite()) {
                nan += 1;
                continue;
            }
            if f[3] <= 0.0 {
                wle0 += 1;
                continue;
            }
            let (x, y, z) = (f[0] / f[3], f[1] / f[3], f[2] / f[3]);
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
            zmin = zmin.min(z);
            zmax = zmax.max(z);
            wmin = wmin.min(f[3]);
            wmax = wmax.max(f[3]);
            if x.abs() > 1.0 || y.abs() > 1.0 {
                outside += 1;
            } else if !(0.0..=1.0).contains(&z) {
                zout += 1;
            } else {
                ok += 1;
            }
        }
        // primitives: non-degenerate index triples whose three vertices are all finite with w > 0, and their screen area
        let idx = unsafe { std::slice::from_raw_parts((b.ptr as *const u32).add(n * 4), n * 3) };
        let (mut prims, mut degen, mut zero_area, mut cw, mut ccw, mut big) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let mut shown = 0;
        for g in 0..8192usize {
            if w[(g * 128) * 4 + 3] == 0xFFFF_FFFF && idx[g * 128 * 3] == 0xFFFF_FFFF {
                continue;
            }
            for p in 0..128usize {
                let t = &idx[(g * 128 + p) * 3..(g * 128 + p) * 3 + 3];
                if t[0] == 0xFFFF_FFFF {
                    continue;
                }
                prims += 1;
                if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                    degen += 1;
                    continue;
                }
                let v = |i: u32| {
                    let q = &w[(g * 128 + (i as usize).min(127)) * 4..(g * 128 + (i as usize).min(127)) * 4 + 4];
                    [f32::from_bits(q[0]), f32::from_bits(q[1]), f32::from_bits(q[2]), f32::from_bits(q[3])]
                };
                let (a, bq, c) = (v(t[0]), v(t[1]), v(t[2]));
                if a[3] <= 0.0 || bq[3] <= 0.0 || c[3] <= 0.0 || !a[3].is_finite() || !bq[3].is_finite() || !c[3].is_finite() {
                    if shown < 3 {
                        shown += 1;
                        eprintln!("[ms skipped prim] group {g} prim {p} idx {t:?} verts {a:?} {bq:?} {c:?}");
                    }
                    continue;
                }
                let (ax, ay, bx, by, cx, cy) = (a[0] / a[3], a[1] / a[3], bq[0] / bq[3], bq[1] / bq[3], c[0] / c[3], c[1] / c[3]);
                let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
                if shown < 12 {
                    shown += 1;
                    eprintln!("[ms prim] group {g} prim {p} idx {t:?} ndc ({ax:.4},{ay:.4}) ({bx:.4},{by:.4}) ({cx:.4},{cy:.4}) area {area:e}");
                }
                if area == 0.0 || area.is_nan() {
                    zero_area += 1;
                } else if area > 0.0 {
                    ccw += 1;
                } else {
                    cw += 1;
                }
                if area.abs() * 1.0e6 > 1.0 {
                    big += 1;
                }
            }
        }
        let aux = unsafe { std::slice::from_raw_parts((b.ptr as *const u32).add(n * 7), 8192 * 16) };
        let g0: Vec<String> = (0..16).map(|j| format!("{:x}", aux[j])).collect();
        let g1: Vec<String> = (0..16).map(|j| format!("{:x}", aux[16 + j])).collect();
        eprintln!("[ms loads] {label}: group0 {g0:?} group1 {g1:?}");
        eprintln!("[ms prims] {label}: written {prims}, degenerate indices {degen}, zero-area {zero_area}, ccw {ccw}, cw {cw}, area>1e-6 {big}");
        eprintln!("[ms pos] {label}: written {written}, nonfinite {nan}, w<=0 {wle0}, xy outside {outside}, z outside {zout}, inside {ok}; ndc x {xmin:.3}..{xmax:.3} y {ymin:.3}..{ymax:.3} z {zmin:.3}..{zmax:.3} w {wmin:.3}..{wmax:.3}; first {first:?}");
        unsafe { std::ptr::write_bytes(b.ptr, 0xFF, b.size as usize) };
        // (only the written prefix is cleared; groups are written from index 0 upwards)
    }
}
