# Pull request standard

Rules `P1`–`P12`. A PR is a request to change the project, not a dump of a
branch. It must be scoped, explained, proven, and easy to reject.

Before marking a PR ready, run:

```bash
cargo xtask check-pr --body-file /tmp/pr-body.md --base origin/main
```

The body MUST follow [`.github/PULL_REQUEST_TEMPLATE.md`](../../.github/PULL_REQUEST_TEMPLATE.md)
exactly. The validator checks the headings, checkboxes, issue link, validation
evidence, AI disclosure, and every commit in `origin/main..HEAD`.

---

## P1 — One issue, one concern

- Every non-trivial PR links exactly one primary issue in `## Linked Issue`, and
  that issue must have passed the Definition of Ready
  ([issue standard §5](../issue-reporting.md#5-definition-of-ready--research-and-reinforcement-gate)).
  An issue that is still `status: researching` is not a mergeable contract.
- A PR MAY reference related issues with `Refs #N`, but it closes only the issue
  whose acceptance criteria it fulfils.
- Do not combine a refactor with a behaviour change, a performance win with a
  correctness fix, or two subsystems with no shared invariant.
- If the work genuinely spans subsystems because one contract crosses them
  (for example a `vkback` ↔ `vkback-unix` ABI change), state the shared contract
  in `## Scope and Risk` and include the integration test that proves it.

Trivial docs or chore PRs MAY use `N/A — docs-only` or `N/A — chore-only` in
`## Linked Issue` and explain why. A PR that changes code, build, packaging, or
policy needs an issue.

## P2 — Size budget

Small PRs are reviewed better and reverted more cleanly.

| Net changed lines | Expectation |
| :--- | :--- |
| ≤ 400 | Normal. One reviewer, one sitting. |
| 401–800 | Acceptable for one coherent subsystem change. Explain the size in `## Scope and Risk`. |
| > 800 | Requires a written justification and a plan for review. Split by invariant, not by file. |

Exceptions, with evidence in the PR:

- mechanical renames/splits where the diff is mostly moves;
- lockfile or generated-file updates;
- a performance change whose A/B protocol needs one coherent patch;
- a release PR that updates benchmark tables and packaging metadata.

Do not "hide" size with a rename or a formatting commit. Reviewers look at the
diff, not the line count.

## P3 — Title

The PR title becomes the squash commit subject. It MUST be a valid Conventional
Commit with a scope, an imperative summary, and the issue reference:

```text
feat(vkback): opt-in stable-SRV ReBAR shadow cache (#312)
```

A PR title that does not follow the commit standard is a blocking review finding;
the maintainer corrects it before the squash merge. Draft titles (`WIP: ...`) are
allowed only while the PR is a draft; they must be corrected before marking
ready.

## P4 — Required body sections

The template is the contract. Every section is required:

| Section | Must contain |
| :--- | :--- |
| `## Summary` | What changed and why, in 2–6 sentences. No marketing. |
| `## Linked Issue` | `Closes #N`, `Fixes #N`, `Refs #N`, or an allowed `N/A` reason. |
| `## Change Type` | Exactly one checked type (`fix`, `feat`, `perf`, `refactor`, `docs`, `test`, `build`, `chore`). |
| `## Scope and Risk` | Subsystems touched, ownership/threading impact, compatibility, rollback plan. |
| `## Validation` | Commands, environment, tier, result, artefact hashes. See [validation.md](validation.md). |
| `## AI Disclosure` | `AI-Assisted: no` or `AI-Assisted: yes (<tool/model>; <what it touched>)` plus the human reviewer statement. |
| `## Asset Policy` | The checked confirmation that no proprietary or target-derived content is included. |
| `## Checklist` | Every box checked. |

The validator rejects an empty section, a placeholder (`...`, `TODO`), an
unchecked box, or an `AI-Assisted: yes` without a tool/model.

## P5 — Draft and ready states

- Open as **draft** while the design or validation is incomplete.
- A draft PR may have failing checks and `WIP` commits. It must not be reviewed
  as if it were final.
- Mark **ready for review** only when:
  - the branch is rebased on the current `origin/main`;
  - `tools/ci-local.sh` passes in full;
  - `cargo xtask policy --staged` passes;
  - `cargo xtask check-pr` passes;
  - the PR body is complete, including evidence and AI disclosure.
- Converting back to draft is allowed when a new commit invalidates the evidence.

## P6 — Branch and commit series

- The branch follows the naming rule in [workflow.md](workflow.md#w3--branch-from-current-upstream).
- The branch contains no merge commits from `main`; rebase instead.
- Every commit passes `cargo xtask check-commit` in PR mode.
- No `WIP`, `fixup!`, or `squash!` commits remain.
- Each commit is independently understandable; if the series is not clean,
  squash before review.

## P7 — Evidence and reproduction

The `## Validation` section is not a status report. It is a reproducible record.

Minimum:

- the full commit SHA tested;
- OS, GPU, driver, preset, resolution/render scale, and `BOXON_RT` for runtime
  changes;
- the exact commands run;
- `PASS` or the actual failure output;
- for visual changes, the live-frame artefact path and what was inspected;
- for performance changes, before/after numbers, sample size `n`, and the
  noise-bound comparison;
- for shader changes, `spirv-val` and the differential/regression suite;
- for packaging/release changes, the package build and glibc-floor check.

Logs, screenshots, and captures live outside the repository. Redact title names,
paths, and proprietary identifiers before pasting.

## P8 — Review readiness checklist

Before requesting review:

- [ ] The linked issue passed the Definition of Ready and every acceptance
      criterion is addressed, or the PR is explicitly partial.
- [ ] One concern only; the diff contains no unrelated churn.
- [ ] Full `tools/ci-local.sh` PASS, with the summary pasted.
- [ ] `cargo xtask policy --staged` PASS.
- [ ] `cargo xtask check-pr` PASS.
- [ ] Tests added or updated for every behaviour change; they fail without the fix.
- [ ] Rustdoc, `docs/`, `AGENTS.md`, and wiki updated where behaviour or rules changed.
- [ ] No secrets, tokens, proprietary assets, target binaries, or derived data.
- [ ] AI disclosure complete; a human reviewed every line and can explain it.
- [ ] Rollback plan stated for risky changes.

## P9 — Review interaction

- Respond to every blocking comment with a fix or a written justification.
- Do not resolve a thread yourself if the reviewer raised it; let the reviewer
  re-check and resolve, unless the reviewer explicitly delegates that.
- Push fixes as new commits during review; do not force-push a branch under
  active review without announcing it. Squash only after the review converges.
- If the scope changes materially, stop and update the issue first. A moving PR
  is not reviewable.

## P10 — Merge

- **Default:** squash merge, producing the PR title as the commit subject and the
  PR body's summary as the body. The squashed commit must still pass
  `cargo xtask check-commit`; add the DCO and AI trailers in the merge commit
  message.
- **Alternative:** rebase merge for a clean, independently valid series. Every
  commit must pass the commit check.
- **Merge commit:** only a maintainer may create one, and only when the series
  must remain distinct (for example a release merge). The merge commit subject
  follows `Merge pull request #N from <owner>/<branch>` and is exempt from the
  Conventional Commit check.
- Required before merge:
  - at least one maintainer approval;
  - all blocking threads resolved;
  - local CI PASS on the final head;
  - branch up to date with `main` (or a maintainer has re-run the checks after
    the update);
  - no `do not merge`, `blocked`, or `needs-design` label.
- No self-merge. See [code-review.md](code-review.md#rv8--approvals).
- Delete the branch after merge.

## P11 — Stacked PRs

A stack is allowed when each layer is independently reviewable.

- Base each layer on the branch below it, not on `main`.
- State the stack order in every PR body: `Stack: 1/3`, `2/3`, `3/3`.
- The bottom PR merges first. After it merges, retarget the next PR to `main`
  and rebase it; do not merge a middle layer into `main` while its base is open.
- A stack that cannot be reviewed layer by layer is one PR, not a stack.

## P12 — After merge

- Close the issue only when every acceptance criterion is verified on the merge
  commit. If the PR was partial, keep the issue open and post the measured
  progress.
- Add a release-note entry when the change is user-visible.
- If the merge breaks `main`, revert first ([commits.md](commits.md#c8--reverts)),
  then investigate. Do not stack a speculative fix on a broken integration
  branch.
- File follow-up regressions as new issues with a link to the merged PR and the
  failing evidence.
