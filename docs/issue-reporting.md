# GitHub Issue Reporting Standard

This document defines the standard structure, naming conventions, labels, and policy rules for GitHub issues in Boxon (`CaullenOmdahl/Boxon`). Contributors and autonomous agents should follow this format so every issue isolates a validated problem, points to exact code locations, and includes concrete verification criteria.

An issue is **a research contract before it is a work item**. The project has
measurably better outcomes when an issue is reproduced, researched, and
reinforced before anyone edits production code. The **Definition of Ready** in
[§5](#5-definition-of-ready--research-and-reinforcement-gate) is the gate that
separates "someone has a hunch" from "this is ready to attack".

Rule index: `I1` asset policy · `I2` title · `I3` labels/priority · `I4` body
sections · `I5` definition of ready · `I6` templates · `I7` lifecycle/triage ·
`I8` closure · `I9` CLI/automation · `I10` AI-written issues.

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
- `build` — build system, dependency, toolchain, or packaging change
- `ci` — local CI, hooks, checks, or contributor tooling
- `chore` — repository housekeeping with no product behavior change

**Canonical `<scope>` values:**
`vkback`, `vkback/rtas`, `vkshader`, `umem`, `gpu-vk`, `gpu`, `hle/<module>` (e.g. `hle/xmem`, `hle/xasync`, `hle/storage`, `hle/audio`, `hle/dualsense`), `formats`, `loader`, `core`, `gui`, `windows`, `packaging`, `tools`, `docs`, `repo`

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
- Relevant unit tests (`cargo test -p vkback --locked --lib`, `-p boxon-vkshader --lib`, etc.)
- Policy gates (`cargo test -p vkback --locked --test policy` and `cargo xtask policy --staged`)
- For rendering/slot/residency/shader changes: live run metrics (`vk.log` zero regressions/clamps) AND visual confirmation via `VKB_LIVE_SHOT` (`shot.req` / `shot-1.png` inspection), never `vk.log` counters alone.
- For performance changes: before/after re-profile on the target preset(s) showing the critical-path win.

---

## 5. Definition of Ready — research and reinforcement gate

**No implementation starts until the issue passes this gate.** The gate exists
because the cheapest bug is the one that is understood before it is attacked.
A maintainer or the issue author marks the issue `status: ready` only after the
following are recorded in the issue body or in a linked research comment.

### 5.1 Research: prove the problem, not the guess

- **Reproduce it.** Provide a deterministic reproducer, or the exact conditions
  and frequency if it is intermittent. State what was tried and what did not
  reproduce it.
- **Search before you study.** Check open and closed issues, `docs/wiki/unknowns.md`,
  `docs/wiki/obligations.md`, the relevant crate README, `git log -S<symbol>`,
  and the upstream PR/commit history. Link the prior art. Never re-run a
  hypothesis that is already recorded as falsified unless new evidence changes
  the premise.
- **Isolate the area.** Cite exact `file:line` ranges and symbols. Trace the
  causal chain from trigger to symptom or overhead. "Somewhere in vkback" is not
  an isolation.
- **State competing hypotheses.** List at least two explanations and the cheapest
  discriminating test for each. If only one hypothesis exists, say why the
  alternatives are implausible.
- **Classify the evidence tier.** T0 (hypothesis), T1 (static-proven), T2
  (runtime-attributed), or T3 (verified). Do not describe a T0 hunch as a bug.
  See [docs/wiki/diagnosis-and-visual-gates.md](wiki/diagnosis-and-visual-gates.md).

### 5.2 Reinforcement: make the contract hard to break

- **Name the invariant.** What must remain true after the fix? Add the
  `// INVARIANT (<issue>):` site(s) and the regression test that will guard it.
- **Map the blast radius.** Which crates, callers, threads, formats, platforms,
  and user-visible behaviours can this touch? What is explicitly out of scope?
- **Define the test strategy before the fix.** Unit, differential, integration,
  live visual, benchmark, or packaging. State the test that must fail first.
- **Set the kill switch.** The exact metric, counter, frame, or check that must
  move. If it does not move, the change is reverted rather than rationalized.
- **Record the unknowns.** Anything unresolved goes into
  `docs/wiki/unknowns.md` with the cheapest next experiment. Do not smuggle an
  unknown into the implementation as a guess.
- **Get a second read.** For cross-subsystem, security, performance, or
  architecture changes, a maintainer or a second contributor reviews the
  research before the issue is labelled ready.

### 5.3 Ready checklist

Paste this into the issue and check every box before starting:

```markdown
- [ ] Reproducer or exact observed conditions recorded
- [ ] Prior issues, PRs, wiki unknowns, and obligations searched and linked
- [ ] Exact `file:line` area and causal chain identified
- [ ] At least two hypotheses or a written reason only one is plausible
- [ ] Evidence tier (T0–T3) stated
- [ ] Invariant and regression test named
- [ ] Blast radius and out-of-scope list written
- [ ] Kill switch / acceptance metric defined
- [ ] Unknowns recorded in `docs/wiki/unknowns.md` (or "none")
- [ ] Maintainer or second contributor has reviewed the research
```

### 5.4 Attack: implementation starts now

- Branch from `upstream/main` and link the issue in the branch/PR.
- Make the smallest change that satisfies the contract. One variable at a time
  for live investigations.
- If the research is invalidated by the first experiment, **stop and update the
  issue**. Do not bend the implementation to preserve the original hypothesis.
- If the scope grows, split the issue before the diff grows. A partial fix keeps
  the issue open and reports the measured progress ([AGENTS.md](https://github.com/CaullenOmdahl/Boxon/blob/main/AGENTS.md) Rule 14).

---

## 6. Copy-Paste Templates

Every issue created from these templates MUST also include the Definition of
Ready checklist from §5.3 (or the equivalent issue-form fields). A template
without the research/reinforcement block is a draft, not a work item.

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
- [ ] `cargo test -p vkback --locked --test policy` and `cargo xtask policy --staged` pass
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

## 7. CLI Quick Reference & Lifecycle Hygiene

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
2. Always run `cargo xtask policy --staged` and
   `cargo xtask check-commit --file .git/COMMIT_EDITMSG` before `git commit`
   (the hooks do both after `cargo xtask install-hooks`). Sign off with
   `git commit -s` and add an `AI-Assisted:` trailer.
3. Close the issue only after fixes are verified, committed, and pushed. Include
   the pushed commit SHA, passing unit/policy test counts, and live/visual
   verification metrics in the closing comment (still obeying
   `docs/asset-policy.md`).

## 8. Issue lifecycle, triage, and closure

### 8.1 States

| State | Label | Meaning |
| :--- | :--- | :--- |
| New | `needs-triage` | Not yet reviewed by a maintainer. |
| Researching | `status: researching` | Reproducer, prior art, and hypotheses are being collected. |
| Ready | `status: ready` | Passed the Definition of Ready (§5); may be claimed and implemented. |
| In progress | `status: in-progress` | An owner and branch exist. |
| Blocked | `blocked` | A named external dependency or decision is missing. |
| Shelved | `shelved-masked` | A measured win exists but is masked by a co-dominant ceiling; see `AGENTS.md` Rule 17. |
| Closed | — | Every acceptance criterion verified on a merged commit, or the issue was withdrawn as duplicate/invalid. |

An issue is **not** ready because it has a title and a guess. It is ready when
the research and reinforcement checklist in §5 is complete.

Maintainers create the `status:*`, priority, kind, and `shelved-masked` labels
once in the GitHub repository settings. If a label is missing, apply the closest
existing label and note the gap in a comment; do not invent a parallel taxonomy.

### 8.2 Triage

A maintainer SHOULD triage a new issue within **5 business days**:

1. Confirm the asset policy and redact anything that slipped through.
2. Check for duplicates and link the canonical issue.
3. Classify the evidence tier. A T0 hunch stays `status: researching`; it does
   not become a work item until it is reproduced or statically proven.
4. Assign a priority (`P0`–`P3`) using §3.
5. Ask for the missing research rather than filling it in speculatively.
6. Mark `status: ready` only after §5 is complete and a second read happened.

### 8.3 Stale issues

- An issue waiting on the author for **30 days** is marked `needs-info`.
- After another **30 days** without a response, it is closed with a comment that
  explains how to reopen it.
- A `shelved-masked` issue is not stale: it records a reproducible patch and a
  reopen trigger. Keep it open until the trigger fires or the patch is removed.
- Security issues follow [SECURITY.md](../SECURITY.md), not the stale clock.

### 8.4 Closure

Close an issue only when:

- every acceptance criterion is checked against the merge commit, not a local
  branch;
- the verification evidence is in the closing comment (commands, metrics,
  visual artefact, `0` faults/dropped lists where relevant);
- the docs/rustdoc/obligation ledger are updated in the same PR;
- the PR is merged and the branch is deleted;
- any follow-up work has its own issue.

If only part of the scope is done, **keep the issue open** and post the measured
progress. `Closes #N` in a partial PR is a process violation (`AGENTS.md`
Rule 14).

## 9. AI-written issues

An AI agent may draft an issue, but a human owns it.

- Disclose the tool/model in the issue body or a first comment, using the same
  `AI-Assisted:` vocabulary as commits.
- Do not let an agent invent a reproducer, a stack trace, a benchmark, or a
  `file:line` citation. Verify every factual claim against the code or a real
  run.
- The agent must follow the asset policy for logs and context, and must not
  paste proprietary target data into the issue.
- The Definition of Ready applies with the same force. An AI-generated issue
  that has not been reproduced is `status: researching`, not ready.
- A human maintainer marks `status: ready`; an agent cannot promote its own
  issue to ready.
