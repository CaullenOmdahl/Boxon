//! Compiles the compute shaders in shaders/ (*.comp) to SPIR-V in OUT_DIR, where the code includes
//! them (`include_bytes!(concat!(env!("OUT_DIR"), "/<name>.spv"))`). The .spv files are not in git
//! (.gitignore `*.spv`): before 2026-11-29 every worktree carried hand-made copies, so a changed .comp
//! did nothing in a worktree whose copy was older, without a sign (shore-jar: the clamp.comp fix; rule
//! 3, one source). glslc (shaderc) with the flags the hand-made copies were made with: their bytes are
//! identical (checked for all six, 2026-11-29).
use std::path::Path;
use std::process::Command;

fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-changed=shaders");
    for e in std::fs::read_dir("shaders").unwrap().flatten() {
        let p = e.path();
        if p.extension().is_none_or(|x| x != "comp") {
            continue;
        }
        println!("cargo:rerun-if-changed={}", p.display());
        let name = p.file_stem().unwrap().to_str().unwrap();
        let spv = Path::new(&out).join(format!("{name}.spv"));
        let o = Command::new(&glslc)
            .args(["--target-env=vulkan1.2", "-fshader-stage=compute"])
            .arg(&p)
            .arg("-o")
            .arg(&spv)
            .output()
            .unwrap_or_else(|e| panic!("{glslc} (shaderc) is needed to build vkback's shaders: {e}"));
        assert!(o.status.success(), "{glslc} {}: {}", p.display(), String::from_utf8_lossy(&o.stderr));
    }
    // #217: the present compositor once more with an `rgba16f` output image for HDR10 (PQ code values
    // need more than 8 bits); present/scale.rs picks the pipeline per frame.
    {
        let p = Path::new("shaders").join("present_scale.comp");
        let spv = Path::new(&out).join("present_scale_hdr.spv");
        let o = Command::new(&glslc)
            .args([
                "--target-env=vulkan1.2",
                "-fshader-stage=compute",
                "-DPRESENT_HDR",
            ])
            .arg(&p)
            .arg("-o")
            .arg(&spv)
            .output()
            .unwrap_or_else(|e| {
                panic!("{glslc} (shaderc) is needed to build vkback's shaders: {e}")
            });
        assert!(
            o.status.success(),
            "{glslc} {} (PRESENT_HDR): {}",
            p.display(),
            String::from_utf8_lossy(&o.stderr)
        );
    }
    // The overlay's blend draw (src/present/blend.vert, blend.frag): SPIR-V words in a generated
    // Rust file, `include!`d by present/blend.rs.
    let mut rs = String::new();
    for (src, name) in [("blend.vert", "VERT"), ("blend.frag", "FRAG")] {
        let p = Path::new("src/present").join(src);
        println!("cargo:rerun-if-changed={}", p.display());
        let spv = Path::new(&out).join(format!("{src}.spv"));
        let o = Command::new(&glslc)
            .args(["-O", "--target-env=vulkan1.3"])
            .arg(&p)
            .arg("-o")
            .arg(&spv)
            .output()
            .unwrap_or_else(|e| panic!("{glslc} (shaderc) is needed to build vkback's shaders: {e}"));
        assert!(o.status.success(), "{glslc} {}: {}", p.display(), String::from_utf8_lossy(&o.stderr));
        let words: Vec<String> = std::fs::read(&spv)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| format!("{:#010x}", u32::from_le_bytes(*c)))
            .collect();
        rs += &format!("pub const {name}: &[u32] = &[{}];
", words.join(", "));
    }
    std::fs::write(Path::new(&out).join("blend_spv.rs"), rs).unwrap();

    // Post-translation SPIR-V passes (src/spv_pass/*.rs): hash sorted filename + NUL + bytes with
    // 32-bit FNV-1a into `VKB_POST_SPV_HASH` (#196) so adding/editing any pass invalidates
    // `VkPipelineCache` (`pipejob::cache_path`).
    println!("cargo:rerun-if-changed=src/spv_pass");
    let mut spv_passes: Vec<(String, std::path::PathBuf)> = std::fs::read_dir("src/spv_pass")
        .expect("src/spv_pass")
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            (p.is_file() && p.extension().is_some_and(|x| x == "rs"))
                .then(|| (e.file_name().to_string_lossy().into_owned(), p))
        })
        .collect();
    spv_passes.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(!spv_passes.is_empty(), "src/spv_pass must contain at least one .rs file");
    let mut hash: u32 = 0x811c_9dc5;
    let mut fnv_feed = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= b as u32;
            hash = hash.wrapping_mul(0x0100_0193);
        }
    };
    for (name, path) in &spv_passes {
        println!("cargo:rerun-if-changed={}", path.display());
        fnv_feed(name.as_bytes());
        fnv_feed(&[0]);
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        fnv_feed(&bytes);
    }
    println!("cargo:rustc-env=VKB_POST_SPV_HASH={hash:08x}");
}
