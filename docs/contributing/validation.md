# Validation standard

Rules `V1`–`V12`. Validation is the difference between "the code looks right"
and "we have evidence that it is right". The required depth depends on the
change, but the standard never drops to zero.

The authoritative local CI is [`tools/ci-local.sh`](../../tools/ci-local.sh).
GitHub Actions is disabled on purpose; do not add a cloud workflow to avoid
running the checks locally.

---

## V1 — Local CI is the gate

```bash
tools/ci-local.sh --fast   # inner loop: Linux + Windows clippy, policy test, xtask policy
tools/ci-local.sh          # full: adds --all-features clippy and the workspace test suite
tools/ci-local.sh --wine-tests  # adds the Windows boxon-hle tests under Wine (uses the GPU)
```

The full run MUST pass before a PR is marked ready. `--fast` is for the inner
loop, not for final sign-off. If a step cannot run on your machine, say which
step and why in the PR; do not mark it PASS.

The script prints `PASS`/`FAIL` per step and exits non-zero on failure. Paste
the summary into `## Validation`.

## V2 — Asset policy

Run both:

```bash
cargo xtask policy --staged
cargo test -p vkback --locked --test policy
```

The first is the allowlist that blocks binaries, proprietary assets, oversized
files, encoded blobs, and retired names. The second enforces the repository
policy in tests, including the source-file line caps.

Any new file type, exception, or size-cap change requires an explicit entry and
a reason in [`xtask/src/policy.rs`](../../xtask/src/policy.rs) and an update to
[asset-policy.md](../asset-policy.md). Never add an exception to make a PR pass
without the owner's decision recorded in the issue.

## V3 — Code quality and tests

- Match the style of the files you touch. The repository is not yet
  `cargo fmt --all` clean, so a repo-wide formatting check is not a merge gate;
  do not reformat untouched files. New modules should be `rustfmt`-clean.
- `cargo clippy --workspace --all-targets --locked -- -D warnings` (the local CI
  runs the Linux and Windows variants, including `--all-features`).
- `cargo test --workspace --locked --no-fail-fast --exclude umem-pe` (or
  `cargo nextest run` when available).
- The `vkback` policy test: `cargo test -p vkback --locked --test policy`.

Every behaviour change needs a test. Every bug fix needs a regression test that
fails before the fix. Every refactor needs differential or regression parity
before the legacy path is removed.

## V4 — Evidence tiers (T0–T3)

Use the tier that matches what you actually proved. The full workflow is in
[docs/wiki/diagnosis-and-visual-gates.md](../wiki/diagnosis-and-visual-gates.md).

| Tier | Meaning | Allowed action |
| :--- | :--- | :--- |
| **T0** | Hypothesis from code reading; no runtime proof | Read-only probes, log the hypothesis and the cheapest discriminating test. **No production edit.** |
| **T1** | Static-proven bug (failing unit test or `spirv-val`) | Standalone correctness fix + regression test. Do not claim a live visual fix. |
| **T2** | Runtime-attributed to the exact draw/shader/bottleneck | Targeted single-variable fix, then live verification. |
| **T3** | Verified with before/after metrics or the exact live frame, plus tests/policy green | May close the issue. |

The PR's `## Validation` MUST state the tier. A T1 fix that claims to resolve a
live visual symptom is not T3 and must not close the issue.

## V5 — Visual gate

Any change that can alter rendered output MUST be verified with a live frame,
not just `vk.log` counters:

- capture with `VKB_LIVE_SHOT` (`shot.req`) using the documented smoke-gate
  path;
- inspect the exact affected region (`shot-1.png` or the monitor validation);
- compare before/after frames where the claim is visual parity;
- record `0` faults, `0` dropped lists, and the relevant validation counters
  from the same run.

A chain of `vkback` rendering/shader/descriptor/present changes that can alter
output counts as visual even if each commit looks mechanical. Pure tooling,
docs, lock/sync/submission scheduling, and host CPU/memory changes do not need a
per-commit screenshot, but still need a visual sanity check at wave/release.

## V6 — Performance gate

Follow [release-benchmark-policy.md](../release-benchmark-policy.md) for release
numbers. For a normal performance PR:

- identify whether the workload is CPU-bound, GPU-bound, memory/IO-bound, or
  stall-bound, and prove the change is on the active critical path;
- measure before/after on the same machine, preset, resolution, and build
  profile;
- state `n` and the run-to-run noise bound;
- report mean, p50, p95, p99, and 1% low, not a single FPS number;
- keep `0` faults, `0` dropped lists, and `0.0 s` warm PSO stalls;
- if headline FPS is masked by a parallel ceiling, record the target-subsystem
  delta and the ceiling (`AGENTS.md` Rule 17) instead of claiming a headline win;
- never "fix" a bottleneck by lowering fidelity, render scale, mip level, or a
  budget without an explicit issue and owner approval (`AGENTS.md` Rule 8).

Release-gate runs MUST use `tools/bench-scenarios.sh --release` and the four
standard presets. A testing run is not release evidence.

## V7 — Shader and SPIR-V gate

For `vkshader`, `spv_pass/`, or any post-translation SPIR-V change:

- `spirv-val` the generated module;
- run the differential/regression shader suite;
- compare the affected draw in a live frame;
- record the translator build and cache key used;
- if the change affects pipeline creation, re-run `vk-store bake-pipelines` and
  verify a warm cache (`0.0 s` shader stalls).

Never merge a shader change on translation counts alone. The rendered output is
the contract.

## V8 — Packaging and release gate

For packaging, build-system, or release changes:

- build from the exact release commit;
- run `packaging/check-glibc-floor.sh` when producing Linux packages;
- verify the package installs and the binaries run on the documented floor;
- confirm every artefact is rebuilt and installed in its active location;
- update [`README.md`](../../README.md) benchmark tables in the same release PR;
- produce the package list and hashes for the release notes.

The release gate is defined in
[release-benchmark-policy.md](../release-benchmark-policy.md). It is not
negotiable per release.

## V9 — Documentation and process changes

A docs-only PR still needs:

```bash
cargo xtask policy
cargo xtask check-pr --body-file /tmp/pr-body.md --base origin/main
```

A change to a rule, template, hook, or validator additionally needs:

- the registry entry in [README.md](README.md) updated;
- the `xtask` unit tests updated (a validator change without a failing-then-passing
  test is incomplete);
- a note in the PR explaining the migration for existing contributors;
- the relevant `AGENTS.md` rule updated if agent behaviour changes.

Run `cargo test -p xtask` and `cargo test -p vkback --locked --test policy` for
policy/validator changes.

## V10 — Artefact freshness

Before hand-off for testing or sign-off:

- rebuild every affected binary, shader store, pipeline cache, or package;
- install it in the active runtime location (for a branch test, a private
  `BOXON_BIN_DIR`, never the shared `origin/main` folder);
- verify freshness with `sha256sum`, timestamp, or the build stamp;
- state the artefact path and hash in the PR.

A stale binary invalidates the evidence even if the source diff is correct.

## V11 — Evidence integrity

- Paste real output. Do not paraphrase it into something stronger.
- Do not fabricate a command result, hash, stack trace, issue reference, or
  benchmark run. This is a permanent-ban offence.
- Redact proprietary identifiers, title names, save paths, and secrets before
  pasting. A redacted property (counts, timings, error classes) is acceptable.
- Keep the raw log outside the repository. Link it in the PR only if it is
  access-controlled and contains no proprietary data.
- If a check was skipped, write `SKIPPED: <reason>`, not `PASS`.
- If a check failed and was fixed, show the failing output and the passing rerun.

## V12 — Process hygiene

- No `winedevice.exe`, `wineserver`, `gamescope`, benchmark, or test process left
  running after the work.
- No generated cache, log, screenshot, or extracted file inside the repository.
- No orphaned background job or worktree that another session might trip over.
- The GPU lock (`/tmp/boxon-smoke-gate.lock`) is held for every GPU/display run
  and released by the process that took it, per `AGENTS.md` Rule 18.
- The branch is rebased, the PR body is current, and the evidence matches the
  final head.

## Validation matrix

| Change | Required minimum |
| :--- | :--- |
| Docs / comments | `cargo xtask policy`; `check-pr`; link check by review |
| Test-only | `tools/ci-local.sh --fast`; the affected test target; `check-pr` |
| Ordinary Rust | full `tools/ci-local.sh`; new/updated tests; `check-pr` |
| `vkback` render path | full CI + visual gate + `0` faults/dropped lists |
| Performance | full CI + before/after profile + noise bound + samples |
| `vkshader` / SPIR-V | full CI + `spirv-val` + differential suite + visual gate |
| Format / loader / HLE | full CI + round-trip/fixture tests + the relevant Windows/Wine scope |
| Packaging / release | release gate + package build + glibc floor + README update |
| Policy / validator / hook | `cargo test -p xtask`; policy test; a test that fails without the change |

If your change spans rows, satisfy every row. The strictest applicable row wins.
