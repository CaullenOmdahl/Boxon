# GitHub Issue Reporting Standard

This document defines the standard structure, naming conventions, labels, and policy rules for GitHub issues in Boxon (`CaullenOmdahl/Boxon`). Contributors and autonomous agents should follow this format so every issue isolates a validated problem, points to exact code locations, and includes concrete verification criteria.

---

## 1. Asset Policy (Rule #1 — Mandatory)

All issue titles, bodies, code snippets, logs, and closing comments MUST strictly follow [docs/asset-policy.md](asset-policy.md).

**Never include:**
- Third-party game or title names
- Proprietary executable names, archive filenames, or host/save filesystem paths
- Screenshots, frame captures, or extracted textures/models of proprietary content
- Raw proprietary shader hashes or extracted tables/binaries

**Keep descriptions clean and generic:**
- Compliant: *"on the `series-x` preset at `3840x2160` with `BOXON_RT=1`, steady in-world frames log ~20 ms/frame in `Call::RtasBuild`"*
- Non-compliant: referencing a specific game name, `.xex`/`.exe`/`.rpf` archive name, save slot name, or raw shader hash in a tracked issue

> Note: Automated policy checks (`cargo xtask policy --staged`) scan committed files and commits, while GitHub issues represent public project records — keep both free of proprietary identifiers.

---

## 2. Title Format

Use Conventional-Commit-style prefixes with a specific crate/subsystem scope and a concise summary that states either the measurable impact or the exact symptom:

```text
<type>(<scope>): <concise summary with measurable impact or exact symptom>
```

**Allowed `<type>` values:**
- `fix` or `bug` — correctness bug, visual corruption, crash, hang, or regression
- `perf` — frame-time, CPU/GPU bottleneck, stutter, PSO/cache, or memory optimization
- `feat` — new capability, hardware/API breadth, or platform parity
- `test` — missing test coverage, live harness validation, or regression guard
- `docs` — documentation updates or policy specs
- `refactor` — structural cleanup or file-size-cap compliance without behavior change

**Canonical `<scope>` values:**
`vkback`, `vkback/rtas`, `vkshader`, `umem`, `gpu-vk`, `gpu`, `hle/<module>` (e.g. `hle/xmem`, `hle/xasync`, `hle/storage`, `hle/audio`, `hle/dualsense`), `formats`, `loader`, `core`, `gui`, `windows`

Multiple scopes can be comma-separated when cohesive (e.g. `fix(vkshader,vkback): ...`).

---

## 3. Labels & Priority

Every issue should carry **one kind label**, **one priority label**, and any relevant **domain/platform label**:

| Category | Label | When to Use |
| :--- | :--- | :--- |
| **Kind** | `bug` | Broken behavior, crash, hang, visual defect, or measurable regression |
| | `enhancement` | Performance win, new feature, API breadth, or hardening improvement |
| | `documentation` | Docs-only improvements or reporting/architecture specifications |
| | `question` | Design or investigation question needing clarification |
| **Priority** | `P0: critical` | Crash, GPU hang/device loss, frame corruption, or gameplay-breaking regression |
| | `P1: high` | Major frame-time bottleneck, severe stutter/cache cliff, or high-impact correctness bug |
| | `P2: medium` | Compute/indirect hazard, streaming polish, or HLE/descriptor edge case |
| | `P3: low` | Codebase hygiene, file-size caps, non-critical test portability |
| **Domain** | `windows` | Native Windows host backend, ICD parity, or Win32 portability |
| | `platform` | Multi-title Xbox Series X\|S platform generalization |
| | `accessibility` | Input/UI accessibility improvements |
| | `good first issue` / `help wanted` | Scoped tasks suitable for outside contributors |

---

## 4. Required Body Sections

Every non-trivial issue should include these four sections (adapt heading detail to fit bug vs performance vs feature work):

### A. Validation & Context
Establish how the issue was observed and why it matters on the active critical path:
- **Environment:** Commit SHA, GPU/driver, OS, preset (`bare`, `series-s`, `series-x`, `max`), output resolution & render scale, and `BOXON_RT` (`0` or `1`).
- **Quantitative Evidence:** Exact numbers from `summary.json`, `vk.log` counters, `gpuprof`, or unit/integration tests (e.g., mean/p50/1% low FPS, ms/frame breakdowns, error counts, VRAM usage).
- **For `perf` issues (Top-Down Discipline):** Identify whether the bottleneck is CPU-bound, GPU-bound, memory/IO-bound, or stall-bound, and confirm it sits on the active critical path (or causes a measured `p99` / `1% low` tail spike) rather than micro-optimizing off-path work.

### B. Isolated Area of Concern (Root Cause)
Pinpoint the exact code responsible rather than guessing at symptoms:
- Cite exact **file paths, line ranges, and symbol names** (e.g. `greenfield/vkback/src/live/slots.rs:909-950`, `VulkanBackend::create_object`).
- Trace the causal chain from trigger to failure/overhead.
- Include brief A/B toggle results (`VKB_SYNC=global`, `BOXON_RT=0`, serial vs parallel) or bisect bounds when applicable to show what was ruled out.

### C. Proposed / Hypothesized Solution
Outline concrete, testable changes before writing code:
- Numbered implementation steps naming exact files, functions, and invariants to add or update.
- Call out policy constraints upfront when editing `vkback` (e.g., keeping non-test line counts within `greenfield/vkback/tests/policy.rs` caps such as `lib.rs <= 3310`, `live/execpar.rs <= 1500`, `live/slotprep.rs <= 1500`).

### D. Acceptance Criteria & Verification
List objective checks required before closing:
- Relevant unit tests (`cargo test --manifest-path greenfield/Cargo.toml -p vkback --locked --lib`, `-p boxon-vkshader --lib`, etc.)
- Policy gates (`cargo test --manifest-path greenfield/Cargo.toml -p vkback --locked --test policy` and `cargo xtask policy --staged`)
- For rendering/slot/residency/shader changes: live run metrics (`vk.log` zero regressions/clamps) AND visual confirmation via `VKB_LIVE_SHOT` (`shot.req` / `shot-1.png` inspection), never `vk.log` counters alone.
- For performance changes: before/after re-profile on the target preset(s) showing the critical-path win.

---

## 5. Copy-Paste Templates

### Template A: Bug / Visual or Correctness Regression

```markdown
## Validation & Context
- **Commit / Env:** `<sha>`, `<OS / GPU / driver>`, preset `<bare|series-s|series-x|max>`, `<WxH>` @ `<scale>`, `BOXON_RT=<0|1>`
- **Symptom & Evidence:** `<e.g., N GPU clamp reports, mean RGB / visual artifact, validation error>`
- **A/B Isolation:**
  - `<toggle / config A>`: `<PASS/FAIL + key numbers>`
  - `<toggle / config B>`: `<PASS/FAIL + key numbers>`

## Isolated Area of Concern
**Files:** `<path/to/file.rs:L100-L150>` (`<symbol_name>`)

<Concise explanation of the exact state/ordering/lowering bug and why ruled-out paths do not explain it.>

## Hypothesized Solution
1. `<Change 1 in exact file/function>`
2. `<Change 2 + regression unit test>`

## Acceptance Criteria
- [ ] Unit test reproducing the bug and verifying the fix
- [ ] `cargo test --manifest-path greenfield/Cargo.toml -p vkback --locked --test policy` and `cargo xtask policy --staged` pass
- [ ] Live run (`VKB_LIVE_SHOT`) visually inspected with `0` regressions / error counters
```

### Template B: Performance Optimization

```markdown
## Benchmark Validation & Critical-Path Context
- **Baseline:** Commit `<sha>`, preset `<series-x|max|...>`, warmed run -> `<mean/p50/1% low FPS or ms/f>`
- **Profiler Breakdown:** `<gpuprof / vk.log pf timer lines proving this subsystem is #1 on CPU/GPU critical path or causes p99 spike>`

## Isolated Areas of Concern
### 1. `<Bottleneck name>` (`<path/to/file.rs:L10-L40>`)
<Measured cost and exact mechanism causing excess allocations, barriers, fallbacks, or shader instructions.>

## Proposed Solution
1. `<Targeted fix 1>`
2. `<Targeted fix 2>`

## Acceptance Criteria
- [ ] Re-profile after changes confirms `<target metric reduction>` with no critical-path regressions elsewhere
- [ ] Unit tests and `cargo xtask policy --staged` pass
- [ ] Visual check via `VKB_LIVE_SHOT` confirms identical rendering quality
```

### Template C: Feature / Platform Parity

```markdown
## Summary
<Clear description of the missing capability, D3D12.X / Xbox runtime contract, or Windows/host parity gap.>

## Gap in Boxon
- `<path/to/file.rs:L10-L50>`: `<current limitation or stub behavior>`

## Proposed Implementation
1. `<Implementation step 1>`
2. `<Implementation step 2>`

## Acceptance Criteria
- [ ] Unit/integration tests covering `<edge cases>` pass
- [ ] Live verification on `<target platform / backend>` passes with `cargo xtask policy --staged` clean
```

---

## 6. CLI Quick Reference & Lifecycle Hygiene

### Opening an Issue
```bash
gh issue create --repo CaullenOmdahl/Boxon \
  --title "fix(vkback): <concise summary>" \
  --label "bug,P1: high" \
  --body-file /path/to/issue-body.md
```

### Linking Commits & Closing Issues
1. Reference the issue number at the end of the commit subject:
   ```text
   fix(vkback): clear gone_ids on resource recreate (#172)
   ```
2. Always run `cargo xtask policy --staged` before `git commit`.
3. Close the issue only after fixes are verified, committed, and pushed. Include the pushed commit SHA, passing unit/policy test counts, and live/visual verification metrics in the closing comment (still obeying `docs/asset-policy.md`).
