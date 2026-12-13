# Contributing to Boxon

Boxon is a clean-room runtime. Its quality bar is not "it compiles" or "it looked
fine once". A change is acceptable when it is **scoped, proven, reviewable, and
reversible**. These rules apply to every contributor: the project owner,
first-time contributors, downstream fork maintainers, and autonomous AI agents.

This file is the entry point and the **normative contract**. The documents under
[`docs/contributing/`](docs/contributing/README.md) define each rule in detail.
Where a rule uses **MUST**, **MUST NOT**, **SHOULD**, or **MAY**, the terms have
their usual RFC 2119 force:

- **MUST / MUST NOT** — a merge gate. A PR that violates it is blocked.
- **SHOULD** — the default. Deviating requires a written justification in the PR.
- **MAY** — genuinely optional.

> **Rule #1 is absolute.** No external target binaries, proprietary assets, or
> derived artifacts may enter the repository, a commit, an issue, a PR, a log, or
> a test fixture. Read [docs/asset-policy.md](docs/asset-policy.md) before your
> first contribution. A follow-up commit is not enough if something slips
> through; history is rewritten.

---

## 1. Who is who: upstream and downstream

| Role | Repository / artefact | What they must follow |
| :--- | :--- | :--- |
| **Upstream maintainer** | [`CaullenOmdahl/Boxon`](https://github.com/CaullenOmdahl/Boxon), `main`, release tags | This contract, plus review and release authority |
| **Upstream contributor** | A fork or branch proposed to upstream `main` | All of this contract |
| **Downstream maintainer** | A fork, mirror, distro package, patched build, or derivative runtime | [docs/contributing/downstream.md](docs/contributing/downstream.md): GPL, attribution, asset policy, provenance, and no false endorsement |
| **AI contributor** | Any agent or assistant producing code, tests, docs, issues, or reviews | [docs/contributing/ai.md](docs/contributing/ai.md): human accountability, disclosure, and verification |

"Downstream" does **not** mean "exempt". A downstream fork may choose its own
review process, but it MUST preserve the asset policy, the licence and
attribution, the DCO trail, and the provenance of upstream commits it carries.
If it sends work back, that work follows the upstream rules in full.

---

## 2. The ten non-negotiable rules

| ID | Rule | Detailed standard |
| :--- | :--- | :--- |
| **R1** | **Asset policy is absolute.** No proprietary or target-derived content anywhere. | [asset-policy.md](docs/asset-policy.md) |
| **R2** | **Every non-trivial change starts with an issue, and the issue must pass the Definition of Ready before implementation.** The issue is the contract: reproduction, prior art, causal chain, blast radius, test strategy, and acceptance criteria. | [issue-reporting.md §5](docs/issue-reporting.md#5-definition-of-ready--research-and-reinforcement-gate) |
| **R3** | **One concern per PR.** Atomic, reviewable, reversible. Mixed refactor + behaviour changes are split. | [pull-requests.md](docs/contributing/pull-requests.md) |
| **R4** | **Evidence beats assertion.** State the tier (T0–T3), the exact command or probe, and the observed result. Never claim a visual fix from counters alone. | [validation.md](docs/contributing/validation.md) |
| **R5** | **Local CI is the only CI.** `tools/ci-local.sh` is authoritative. GitHub Actions is disabled on purpose; do not add cloud CI. | [workflow.md](docs/contributing/workflow.md) |
| **R6** | **Commits are contracts.** Conventional Commits, an issue reference, a DCO sign-off, and AI disclosure. | [commits.md](docs/contributing/commits.md) |
| **R7** | **AI is a tool, not an author.** A human owns the PR and its decisions; an AI agent may programmatically execute commits (`git commit -s`), checks, merges, verified issue closures, tags, and releases when explicitly directed by an authorized human and all gates pass. | [ai.md](docs/contributing/ai.md) |
| **R8** | **Docs and code ship together.** Rustdoc, `docs/`, `AGENTS.md`, and wiki pages are updated in the same PR as the behaviour they describe. | [validation.md](docs/contributing/validation.md) |
| **R9** | **Downstream keeps the contract.** Forks preserve the licence, attribution, asset policy, and commit provenance; modified builds never imply upstream endorsement. | [downstream.md](docs/contributing/downstream.md) |
| **R10** | **Review is a gate, not a courtesy.** Approval, resolved threads, and a green local CI are required. No self-merge, no rubber stamps. | [code-review.md](docs/contributing/code-review.md) |

A PR that violates R1, R2, R3, R6, R7, or R10 is closed rather than debated.
The remaining rules are blocking unless the PR records an approved exception.

---

## 3. Before you write code

### 3.1 Prepare the toolchain

Boxon pins its toolchain in [`rust-toolchain.toml`](rust-toolchain.toml). The
required components are `rustfmt` and `clippy`, and the Windows MSVC target is
installed by the pinned toolchain.

```bash
git clone https://github.com/<you>/Boxon.git
cd Boxon
git remote add upstream https://github.com/CaullenOmdahl/Boxon.git
cargo xtask install-hooks          # pre-commit asset policy + commit-msg format/DCO check
tools/ci-local.sh --fast           # inner-loop baseline before you change anything
```

`cargo xtask install-hooks` sets `core.hooksPath` to `.githooks/`. A clone
without the hooks can still run the same checks manually; do not rely on that.

### 3.2 Open or claim an issue first

Use the issue forms in [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE) or
the CLI examples in [docs/issue-reporting.md](docs/issue-reporting.md). The
issue MUST identify:

- the exact environment and commit;
- the observed symptom or measured bottleneck, with numbers;
- the isolated code area (`file:line`, symbol);
- the proposed change and its acceptance criteria;
- the asset-policy confirmation.

**Do not start implementation until the issue passes the Definition of Ready.**
The issue is a research contract, not a title with a guess. Before the maintainer
marks it `status: ready`, the issue must record:

- a deterministic reproducer, or the exact conditions and frequency;
- a search of open/closed issues, `docs/wiki/unknowns.md`,
  `docs/wiki/obligations.md`, and the relevant history — so a falsified
  hypothesis is never re-run;
- the causal chain from trigger to symptom, with exact `file:line` and symbols;
- at least two competing hypotheses (or a written reason only one is plausible);
- the evidence tier (T0–T3) and the cheapest discriminating test;
- the invariant, regression test, blast radius, out-of-scope list, and the
  kill-switch metric that must move;
- unresolved questions recorded in `docs/wiki/unknowns.md`, not smuggled into
  the implementation.

The project has consistently better outcomes when this research and
reinforcement happens before the code is attacked. The full gate is
[issue-reporting.md §5](docs/issue-reporting.md#5-definition-of-ready--research-and-reinforcement-gate).

Trivial documentation or chore changes MAY skip a dedicated issue, but the PR
MUST say `N/A — docs-only` (or `N/A — chore-only`) and explain why in
`## Linked Issue`. "Trivial" means no behaviour, build, packaging, or policy
change. If in doubt, open the issue.

### 3.3 Branch naming

Branch from the current upstream `main`:

```text
feat/<issue>-<slug>        fix/<issue>-<slug>        perf/<issue>-<slug>
refactor/<issue>-<slug>    docs/<issue>-<slug>       test/<issue>-<slug>
chore/<issue>-<slug>       build/<issue>-<slug>      release/vX.Y.Z
```

Agent branches may use `t3/<issue>-<slug>`. Never work directly on `main`, and
never force-push a branch that another person is reviewing without announcing it.

---

## 4. The contribution loop

1. **Issue** — reproduce, research, and reinforce the problem until it passes
   the Definition of Ready; agree on the contract and acceptance criteria.
2. **Branch** — cut from `upstream/main`, keep it rebased (do not merge `main`
   into it).
3. **Commits** — small, atomic, Conventional Commits, signed off, AI-disclosed.
4. **Validate** — run the matrix in [validation.md](docs/contributing/validation.md).
   The full `tools/ci-local.sh` is required before a PR is marked ready.
5. **PR** — fill every section of the template and run
   `cargo xtask check-pr --body-file <file> --base origin/main`.
6. **Review** — address every blocking comment; resolve threads only after the
   fix or a written justification.
7. **Merge** — squash by default, delete the branch, close the issue only when
   every acceptance criterion is verified.
8. **Follow-up** — file regressions as new issues; never hide them in a
   follow-up comment on a closed issue.

### 4.1 Validation commands

```bash
# Inner loop: clippy (Linux + Windows), policy test, xtask validator tests, xtask policy.
tools/ci-local.sh --fast

# Full gate before "ready for review".
tools/ci-local.sh

# The same asset-policy check the pre-commit hook runs.
cargo xtask policy --staged

# Commit-message gate (also installed as .githooks/commit-msg).
cargo xtask check-commit --file .git/COMMIT_EDITMSG

# PR-body and commit-series gate.
cargo xtask check-pr --body-file /tmp/pr-body.md --base origin/main
```

The full suite runs clippy for Linux and Windows (default and `--all-features`),
the workspace tests, the `vkback` policy test, the `xtask` validator tests, and
`cargo xtask policy`. Add
`--wine-tests` when touching Windows-only HLE code. GPU-using runs must follow
the one-GPU lock rule in [AGENTS.md](AGENTS.md) Rule 18.

### 4.2 The evidence block

Every PR's `## Validation` section MUST contain a paste-ready block. Redact
paths, title names, and proprietary identifiers before pasting.

```text
Commit:        <full sha>
Environment:   <OS> / <GPU + driver> / <preset> / <resolution @ scale> / BOXON_RT=<0|1>
Tier:          T0 | T1 | T2 | T3
Commands:      <exact commands that were run>
Result:        PASS | FAIL (with the failing output, not a summary)
Artifacts:     <log/screenshot paths outside the repo, with sha256 when relevant>
```

"Works on my machine", a screenshot without a command, or a log without a
commit is not evidence. Fabricated evidence is a permanent ban.

---

## 5. Commit and PR format at a glance

```text
feat(vkback): add stable-SRV ReBAR shadow cache (#312)

Cache read-only SRV storage in ReBAR slabs and invalidate a page on CPU,
remap, or GPU writes. The cache is opt-in until the live gate passes.

Signed-off-by: A U Thor <author@example.com>
AI-Assisted: yes (Claude Sonnet 5.5; code, tests)
```

- Subject: `<type>(<scope>): <lowercase imperative summary> (#issue)`, at most
  72 characters, no trailing period.
- Body: explain **why**, what changed, the risk, and the evidence. Wrap at 100.
- Trailers: `Signed-off-by:` (required), `AI-Assisted: no` or
  `AI-Assisted: yes (<tool/model>; <what it touched>)` (required),
  `Co-Authored-By:` (optional).
- PR title: the squash commit subject. The PR body follows the template exactly.

Full rules and examples: [commits.md](docs/contributing/commits.md) and
[pull-requests.md](docs/contributing/pull-requests.md).

---

## 6. AI contributors

AI-assisted work is welcome. Unaccountable AI work is not.

- A **human** owns the PR, understands the change, and is accountable for every
  decision and DCO attestation. "The model wrote it" is not a defence.
- When explicitly directed by an authorized human, an AI agent **SHOULD**
  programmatically execute commits (`git commit -s` under the human's git
  identity), local CI runs, PR merges, verified issue closures, tags, and
  releases—provided all gates pass—to reduce manual input errors. AI MUST NOT
  perform those privileged actions unilaterally.
- Disclose the tool and model in the PR's `## AI Disclosure` section and in every
  commit trailer. Undisclosed AI involvement is a process violation.
- Never paste proprietary target data, assets, secrets, or user data into a
  model. The asset policy applies to prompts and context too.
- Never let a model invent test output, benchmark numbers, stack traces, or
  issue references. Re-run every command yourself.
- AI agents MUST read [AGENTS.md](AGENTS.md) and this contract, MUST NOT weaken
  or bypass a policy gate, and MUST stop and report when a requirement is
  ambiguous rather than improvising.

Full rules: [docs/contributing/ai.md](docs/contributing/ai.md).

---

## 7. Downstream forks

A fork may diverge, but it cannot erase the contract. Downstream maintainers
MUST:

- keep the GPL-3.0-or-later licence, [`LICENSE`](LICENSE), and
  [`CREDITS.md`](CREDITS.md);
- keep [docs/asset-policy.md](docs/asset-policy.md) in force and keep
  `cargo xtask policy` working (or provide a stricter equivalent);
- preserve upstream commit hashes/trailers and mark backported patches with
  `(cherry picked from commit <sha>)`;
- add a `DOWNSTREAM.md` describing the fork, its patches, its security contact,
  and its build/reproducibility story;
- avoid implying that a modified build is official Boxon.

Full rules and a `DOWNSTREAM.md` template:
[docs/contributing/downstream.md](docs/contributing/downstream.md).

---

## 8. Review and merge

- One maintainer approval is required. Security, release, breaking-change, and
  cross-subsystem PRs require two approvals where a second maintainer is
  available.
- The author resolves every blocking thread; the reviewer re-checks the fix.
  "Resolved" without a change or a written justification is not allowed.
- The default merge is **squash**, producing one Conventional Commit. A
  maintainer MAY use a rebase merge for a clean multi-commit series; every
  commit must still pass `cargo xtask check-commit`.
- No self-merge. The owner may merge their own PR only when no other maintainer
  is available and the PR records that fact; the same evidence and review
  checklist still apply.
- Delete the branch after merge. Do not delete a branch that is the base of an
  open stacked PR until the stack is retargeted.

Reviewer rubric: [code-review.md](docs/contributing/code-review.md).

---

## 9. Enforcement

The rules are enforced locally, not by a cloud service:

| Gate | Command | Blocks |
| :--- | :--- | :--- |
| Asset policy | `cargo xtask policy --staged` (pre-commit) | Any disallowed file, binary, size, or retired name |
| Commit format | `cargo xtask check-commit --file <msg>` (commit-msg) | Bad type/scope, missing issue, body, DCO, or AI trailer |
| PR contract | `cargo xtask check-pr --body-file <file> --base origin/main` | Missing sections, unchecked boxes, unlinked issue, invalid commit series |
| Code quality | `tools/ci-local.sh` | Clippy, tests, policy, workspace failures |
| Release | [release-benchmark-policy.md](docs/release-benchmark-policy.md) | Missing benchmark sweep, regressions, README updates |

`git commit --no-verify` exists. Using it to bypass a gate is a process
violation; a PR containing a commit that was not checked is not mergeable.
Maintainers may re-run the same commands on the PR branch before merging.

---

## 10. Documentation map

| Document | Owns |
| :--- | :--- |
| [docs/contributing/README.md](docs/contributing/README.md) | Rule registry and document index |
| [docs/contributing/workflow.md](docs/contributing/workflow.md) | Upstream/downstream workflow, hooks, DCO, branches, releases |
| [docs/contributing/commits.md](docs/contributing/commits.md) | Commit format, atomicity, trailers, reverts, breaking changes |
| [docs/contributing/pull-requests.md](docs/contributing/pull-requests.md) | PR scope, size, template, readiness, merge, stacked PRs |
| [docs/contributing/code-review.md](docs/contributing/code-review.md) | Reviewer rubric, blocking categories, timelines, approvals |
| [docs/contributing/validation.md](docs/contributing/validation.md) | Validation matrix, T0–T3 evidence, visual/perf/shader gates |
| [docs/contributing/ai.md](docs/contributing/ai.md) | AI accountability, disclosure, provenance, prompt hygiene |
| [docs/contributing/downstream.md](docs/contributing/downstream.md) | Fork licence, attribution, provenance, branding, `DOWNSTREAM.md` |
| [docs/issue-reporting.md](docs/issue-reporting.md) | Issue format, labels, lifecycle, acceptance criteria |
| [docs/asset-policy.md](docs/asset-policy.md) | Rule #1 and how it is enforced |
| [AGENTS.md](AGENTS.md) | Machine-readable engineering rules for agents |
| [SECURITY.md](SECURITY.md) | Private vulnerability and asset-leak reporting |
| [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) | Expected behaviour and enforcement |

---

## 11. Licence and sign-off

Boxon is licensed under **GPL-3.0-or-later**. By signing off a commit you
certify the [Developer Certificate of Origin 1.1](https://developercertificate.org/):
you wrote the change, or you have the right to submit it under this licence, and
you understand it is public and permanent. An AI tool is never listed as a
signatory; an agent may pass `git commit -s` under your configured identity only
at your explicit direction, and you remain legally responsible for the
attestation.

Contributions are accepted under the project licence. There is no separate CLA.
If your employer owns your work, secure permission before contributing.
