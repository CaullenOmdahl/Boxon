# Contributing standards: rule registry

This directory is the detailed standard behind [CONTRIBUTING.md](../../CONTRIBUTING.md).
Each rule has a stable ID so an issue, commit, PR, review, or downstream audit
can cite it without ambiguity. IDs are permanent: do not renumber an existing
rule; add a new ID and mark the old one retired if the policy changes.

## Document index

| Document | Rules | Answers |
| :--- | :--- | :--- |
| [workflow.md](workflow.md) | `W1`–`W10` | How do I set up, branch, sign off, sync, and release? |
| [commits.md](commits.md) | `C1`–`C10` | What makes a valid, atomic, reviewable commit? |
| [pull-requests.md](pull-requests.md) | `P1`–`P12` | What makes a PR ready, small, and mergeable? |
| [code-review.md](code-review.md) | `RV1`–`RV10` | What blocks a review, and what does not? |
| [validation.md](validation.md) | `V1`–`V12` | What evidence is required for which kind of change? |
| [ai.md](ai.md) | `AI1`–`AI10` | How can AI assist without weakening accountability? |
| [downstream.md](downstream.md) | `D1`–`D10` | What must a fork or derivative preserve? |
| [../issue-reporting.md](../issue-reporting.md) | `I1`–`I10` | How is an issue written, labelled, triaged, and closed? |

The root contract also defines ten cross-cutting rules, `R1`–`R10`. When a
detailed rule and a root rule overlap, the stricter one applies.

## The Definition of Ready

The issue standard is not a wish list. An issue must pass the **Definition of
Ready** before implementation: deterministic reproduction, a search of prior
issues/PRs/unknowns/obligations, the exact causal chain, competing hypotheses,
blast radius, invariant + regression test, and a kill switch. A maintainer marks
`status: ready`; an author or agent cannot promote its own issue. See
[../issue-reporting.md §5](../issue-reporting.md#5-definition-of-ready--research-and-reinforcement-gate).

This is the single highest-leverage rule in the contract. A well-researched
issue makes the fix smaller, the test obvious, and the review fast. An
unresearched issue turns into an open-ended patch that nobody can verify.

## Enforcement map

| Rule family | Machine check | Runs |
| :--- | :--- | :--- |
| Asset policy (`R1`) | `cargo xtask policy --staged` | `.githooks/pre-commit`, `tools/ci-local.sh`, `cargo test -p vkback --test policy` |
| Commit format, DCO, AI trailer (`C1`–`C10`) | `cargo xtask check-commit --file <msg>` | `.githooks/commit-msg`, `cargo xtask check-pr` |
| PR body and commit series (`P1`–`P10`) | `cargo xtask check-pr --body-file <file> --base origin/main` | Before marking a PR ready |
| Code quality (`V1`–`V4`) | `tools/ci-local.sh` | Inner loop (`--fast`) and pre-review (full) |
| Policy caps (`V3`) | `cargo test -p vkback --locked --test policy` | `tools/ci-local.sh`, pre-commit guidance |
| Release evidence (`V7`–`V9`) | `tools/bench-scenarios.sh --release` + [release-benchmark-policy.md](../release-benchmark-policy.md) | Release candidate |
| Documentation sync (`R8`) | Review checklist | PR review |

If a rule has no machine check, it is still binding. The reviewer owns it.

## Rule status

- **Active** — enforced.
- **Advisory** — reviewed, but not a merge blocker.
- **Retired** — kept for history; do not cite as current policy.

Rules are added by a PR that updates this registry, the detailed document, the
relevant template or `xtask` validator, and the tests for that validator. A rule
change without an enforcement update is incomplete.

## Precedence

1. [docs/asset-policy.md](../asset-policy.md) and the licence.
2. [CONTRIBUTING.md](../../CONTRIBUTING.md) and this registry.
3. `AGENTS.md` engineering rules (for agent work).
4. Per-subsystem documents (`docs/wiki/`, crate READMEs, release policy).
5. Local style preferences.

A lower layer never overrides a higher one. If two active rules conflict, stop
and open an issue titled `docs(contributing): resolve <rule-a> vs <rule-b>`;
do not choose silently.
