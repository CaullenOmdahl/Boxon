# Code review standard

Rules `RV1`–`RV10`. Review is where the project decides what it is willing to
maintain. A fast approval is not a kindness; it moves the cost to the next
person who debugs the code.

Reviewers are bound by the same asset policy as authors. Do not ask for
proprietary logs, title names, or assets in a review comment; ask for a redacted
property.

---

## RV1 — Review the contract before the diff

Start with the linked issue and the PR's `## Scope and Risk`. Ask:

- Does the issue define a real problem with evidence?
- Is the PR's stated scope the same as the issue's acceptance criteria?
- Is this the smallest change that satisfies the contract?
- Does the PR mix in unrelated work?

If the contract is wrong or incomplete, stop and fix the issue first. Reviewing
code against an undefined target wastes everyone's time.

## RV2 — Blocking categories

A review comment is **blocking** when it identifies:

1. **Correctness:** wrong result, crash, hang, race, use-after-free, lifetime,
   lock-order, or resource-leak risk.
2. **Asset policy:** proprietary or target-derived content, a new binary, a
   suspicious encoded blob, or a weakened policy check.
3. **Security:** secret exposure, unsafe deserialization, path traversal,
   unbounded allocation, or a dangerous default.
4. **Missing proof:** no test for a behaviour change, no regression test for a
   fix, fabricated or unreproducible evidence, or a visual claim with no frame.
5. **Performance regression:** a measured regression outside the noise bounds,
   or an unmeasured change on a hot path.
6. **Compatibility:** an unintended ABI/API/format break without a migration and
   a `BREAKING CHANGE` record.
7. **Maintainability:** a duplicated source of truth, a no-op flag, a stub, or a
   legacy path left active beside its replacement.
8. **Documentation:** code behaviour changed without the matching rustdoc,
   `docs/`, `AGENTS.md`, or wiki update (`R8`).
9. **Process:** missing DCO, missing AI disclosure, missing issue, or an
   unrebased branch.

Use the rule ID in the comment when one applies: `Blocking (V5): ...`.

## RV3 — Non-blocking comments

These are suggestions, not merge gates:

- naming and local style that `rustfmt`/`clippy` do not enforce;
- a simpler implementation that is not required for correctness;
- a follow-up refactor that is out of scope;
- a micro-optimization with no measured effect;
- preference about comment wording.

Prefix them with `nit:` or `non-blocking:` so the author knows. Do not turn a
nit into a blocking thread after the author has addressed it.

## RV4 — Verify the evidence, do not trust it

For every PR with a runtime claim:

- run at least one of the stated commands yourself, or inspect the artefact and
  its hash;
- check that the commit in the evidence is the PR head, not an earlier commit;
- check that the environment matches the claim (GPU, preset, `BOXON_RT`);
- check that "0 faults" and "0 dropped lists" are from the same run as the
  performance numbers;
- for visual changes, inspect the frame, not the log counter;
- for performance changes, confirm the comparison is against the correct
  baseline and that `n` and the noise floor are stated.

If you cannot reproduce the evidence, the PR is not proven. Say so directly.

## RV5 — Review AI-assisted code with extra care

AI-assisted PRs are welcome, but the review adds three checks:

1. **Provenance:** does the code look copied from a source with an incompatible
   licence, or does it contain an unexplained verbatim block?
2. **Hallucination:** do the APIs, types, flags, and file paths exist? Does the
   code compile and the test actually execute?
3. **Accountability:** can the human author explain the design and the failure
   modes without deferring to the model? If not, the PR is not ready.

Do not approve because the model is confident. Do not reject because AI was
used. Judge the artefact and the human's ownership of it.

## RV6 — Review the tests

- A bug fix needs a test that fails before the fix and passes after it.
- A behaviour change needs a test for the new contract and at least one for the
  boundary or error path.
- A performance change needs a measurable assertion or a documented benchmark
  protocol; a microbenchmark that does not run in CI is not a regression guard.
- A refactor needs differential/regression parity, not just "tests still pass".
- A test that asserts on a proprietary snapshot or a title name violates `R1`.

Review the test's failure mode: would it catch the bug if the fix were reverted?
If not, it is decoration.

## RV7 — Review the diff, not the description

The description can be right while the diff is wrong. Check:

- every changed file is in scope;
- generated files match their generator;
- no debug prints, commented-out code, `dbg!`, `todo!()`, or `unwrap()` on a
  fallible runtime path;
- no env var or flag that is parsed but never wired (`R8`/`AGENTS.md` Rule 15);
- no new `unsafe` without a documented safety argument;
- no change to a policy cap, test, or validator that weakens the gate it guards;
- no accidental file mode, line-ending, or lockfile churn.

## RV8 — Approvals

| Change | Required approval |
| :--- | :--- |
| Docs, tests, chores | 1 maintainer |
| Ordinary code | 1 maintainer |
| Security-sensitive, release, breaking change, cross-subsystem contract | 2 maintainers where available, otherwise 1 maintainer + the owner |
| Asset-policy exception | Owner explicitly, in the issue and the PR |
| Policy/validator change | 1 maintainer + a test that proves the new rule |

No self-merge. The owner may merge their own PR only when no other maintainer is
available; the PR MUST record that fact in `## Scope and Risk`, and the normal
evidence and checklist still apply. "No one else was around" is not a substitute
for running the checks.

## RV9 — Timelines and stale reviews

- A reviewer SHOULD acknowledge a ready PR within **2 business days**.
- A full review SHOULD be complete within **5 business days**.
- If a PR needs more time, say so and set a date; do not leave it silent.
- A PR with no author activity for **14 days** after a blocking review may be
  marked `stale`. It is closed after another **14 days** with a comment that
  explains how to reopen it.
- A draft PR is not subject to the stale clock.

Timelines are a service level, not a reason to approve unproven work.

## RV10 — What not to do

- Do not rubber-stamp because CI is green.
- Do not request a full rewrite in review when the issue asked for a targeted
  fix. File a follow-up issue instead.
- Do not expand the scope of a PR through review comments; update the issue and
  split the work.
- Do not ask for proprietary evidence, title names, or assets.
- Do not resolve the author's threads for them unless they explicitly ask.
- Do not approve a PR whose evidence you have not checked.
- Do not merge with an unresolved blocking comment, even if the author says it
  is "fixed" without a new commit or a written justification.

## Reviewer checklist

- [ ] Issue contract and acceptance criteria are clear.
- [ ] PR scope matches the issue; no unrelated changes.
- [ ] Asset policy is respected (no binaries, assets, secrets, encoded blobs).
- [ ] Correctness, lifetime, threading, and error paths are sound.
- [ ] Tests would fail without the change; boundaries are covered.
- [ ] Evidence is reproducible and from the PR head.
- [ ] Visual/performance claims match the required gate.
- [ ] No no-op flag, stub, dead control, or duplicate legacy path.
- [ ] Rustdoc, docs, and wiki are updated.
- [ ] DCO, issue link, and AI disclosure are present and truthful.
- [ ] The author can explain the change without deferring to a tool.
