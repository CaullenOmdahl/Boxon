# Victory / Boxon Agent Instructions

1. **Asset Policy (Rule #1):** Strictly follow [docs/asset-policy.md](docs/asset-policy.md). Never place third-party title names, proprietary binary names/paths, screenshots, captures, or raw assets in any tracked file, doc, or test.
2. **Accelerated Loops & Visual Verification:** Whenever running iterative optimization loops, patchwork, visual/texture debugging, regression bisection, or benchmarks, read and follow [.agents/skills/boxon-fast-loop/SKILL.md](.agents/skills/boxon-fast-loop/SKILL.md).
3. **Workspace Split:** Pass `--manifest-path greenfield/Cargo.toml` for `vkback`, `umem`, `frame`, `vicrec`, and `vkshader`; pass `--manifest-path greenfield/wine/Cargo.toml` for `vkback-unix`.
4. **Component Builds:** Rebuild only the changed component (`libvkback_unix.so` or `boxon-release.exe`). Only rebuild `translate-dir` when `greenfield/vkshader` changes, then re-run `vk-store warm` + `vk-store bake-pipelines`.
5. **Visual Gate:** Never merge a chain of `vkback` rendering/slot/residency PRs on `vk.log` counters alone—capture live frames with `VKB_LIVE_SHOT` (`shot.req`) and inspect the rendered image.
6. **Policy Caps:** Check `cargo test --manifest-path greenfield/Cargo.toml -p vkback --locked --test policy` and `cargo xtask policy --staged` before committing. Keep non-test line counts within policy (`lib.rs` <= 3310, `live/execpar.rs` <= 1500).
