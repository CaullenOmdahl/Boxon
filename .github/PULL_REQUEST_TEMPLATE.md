<!--
Boxon pull-request contract. Read CONTRIBUTING.md and
docs/contributing/pull-requests.md before filling this in.

Every heading, the issue link, the validation evidence, the AI disclosure, and
every checklist box are required. Validate with:

  cargo xtask check-pr --body-file <this-file> --base origin/main
-->

## Summary

<!-- 2–6 sentences: what changed, why, and what the user-visible effect is. -->

## Linked Issue

<!-- Use one: Closes #N / Fixes #N / Refs #N. Docs/chore-only PRs may use
     "N/A — docs-only" or "N/A — chore-only" with a one-line reason. -->

Closes #

## Change Type

<!-- Check exactly one. -->

- [ ] `fix` — correctness, crash, hang, visual corruption, regression
- [ ] `feat` — new capability, API, hardware path, platform parity
- [ ] `perf` — measured frame-time, memory, throughput, or stall improvement
- [ ] `refactor` — structural change with no intended behaviour change
- [ ] `test` — test-only coverage, harness, or fixture change
- [ ] `docs` — documentation, policy, or comment-only change
- [ ] `build` — build system, dependency, toolchain, packaging
- [ ] `chore` — repository housekeeping with no product behaviour change

## Scope and Risk

<!--
Subsystems and files touched; threading/ownership/ABI/format impact; what is
explicitly out of scope; compatibility and rollback plan. If the PR is larger
than 800 net lines, justify the size and say how it should be reviewed.
-->

## Validation

<!--
Paste the real evidence. Do not paraphrase a PASS you did not run.

Commit:        <full sha>
Environment:   <OS> / <GPU + driver> / <preset> / <resolution @ scale> / BOXON_RT=<0|1>
Tier:          T0 | T1 | T2 | T3
Commands:      <exact commands>
Result:        PASS | FAIL (with the failing output)
Artifacts:     <log/screenshot path outside the repo, sha256 when relevant>
-->

```text
Commit:
Environment:
Tier:
Commands:
Result:
Artifacts:
```

## AI Disclosure

<!--
Required. Delete this comment and add exactly one of:

AI-Assisted: no
AI-Assisted: yes (<tool/model>; <what it touched>)

Then add:
Human reviewer: @<handle> — reviewed every line, ran the validation, and can
explain the change.

Every commit must also carry an AI-Assisted trailer.
-->

## Asset Policy

- [ ] I confirm this PR contains no proprietary assets, target binaries,
      extracted tables, captures, title names, save paths, or derived data, and
      that any logs/evidence are redacted per `docs/asset-policy.md`.

## Checklist

- [ ] The linked issue passed the Definition of Ready, and every acceptance
      criterion is addressed or the PR is explicitly partial.
- [ ] One concern only; no unrelated refactor, formatting churn, or dependency
      bump is mixed in.
- [ ] `tools/ci-local.sh` passed in full, and the real summary is pasted above.
- [ ] `cargo xtask policy --staged` passed.
- [ ] `cargo xtask check-pr` passed.
- [ ] Tests were added or updated; the regression test fails without the fix.
- [ ] Rustdoc, `docs/`, `AGENTS.md`, and the wiki were updated where behaviour
      or rules changed.
- [ ] Every commit is signed off (`git commit -s`) and carries `AI-Assisted:`.
- [ ] A human reviewed every line, including AI-generated code, and can explain
      the design and failure modes.
- [ ] No secrets, credentials, proprietary assets, or target-derived data are
      included; no orphaned processes or generated files are left behind.
- [ ] The branch is rebased on `origin/main` and contains no merge commits.
