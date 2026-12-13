# Commit standard

Rules `C1`–`C10`. A commit is the smallest unit of history a future contributor
will bisect, revert, cherry-pick, or audit. It must stand on its own.

The machine check is:

```bash
cargo xtask check-commit --file .git/COMMIT_EDITMSG
```

It runs automatically from `.githooks/commit-msg` after
`cargo xtask install-hooks`.

---

## C1 — Conventional Commits, with a required scope

```text
<type>(<scope>): <summary> (#issue)
```

Allowed types:

| Type | Use for |
| :--- | :--- |
| `feat` | New capability, API, hardware path, or platform parity |
| `fix` | Correctness bug, crash, hang, visual corruption, regression |
| `perf` | Measured frame-time, memory, throughput, or stall improvement |
| `refactor` | Structural change with no intended behaviour change |
| `test` | Test-only coverage, harness, or fixture change |
| `docs` | Documentation, policy, or comment-only change |
| `build` | Build system, dependency, toolchain, packaging metadata |
| `ci` | Local CI scripts, hooks, or check orchestration |
| `chore` | Repository housekeeping with no product behaviour change |
| `style` | Formatting only; no logic change |
| `revert` | Reverts a previous commit (see `C9`) |

`<scope>` is a lowercase subsystem or area, for example:

```text
vkback  vkback/rtas  vkshader  umem  frame  boxrec  hle/xmem  hle/audio
gpu-vk  gui  loader  formats  packaging  tools  docs  repo
```

Multiple cohesive scopes are comma-separated: `fix(vkshader,vkback): ...`.
A scope is always required, including for `docs` and `chore`. Pick the closest
real area; do not invent a scope to satisfy the check.

## C2 — Subject line

- At most **72 characters**, including the type, scope, and issue reference.
- Imperative mood: "add", "fix", "remove", not "added", "fixes", "removing".
- Lowercase first character (a digit or a backtick is allowed for code-led
  summaries). Proper nouns may keep their case inside the summary.
- No trailing period.
- State the impact or the exact symptom, not "update code" or "misc fixes".
- Include the issue reference in the subject when one exists: `(#312)`.
  `(Refs #312)` is acceptable for a partial change.

Good:

```text
perf(vkback): lockless slot_owner table for ring-buffer SRVs (#312)
fix(hle): drop cancelled XDsp jobs when the queue is full (#219)
docs(contributing): define the AI disclosure trailer
```

Bad:

```text
fixed stuff
Update vkback.
feat: add thing (#12)
fix(vkback): Fixed the bug where it crashed. (#44)
```

## C3 — Body

A body is required for `feat`, `fix`, `perf`, `refactor`, and `revert`, and
recommended for every other type. It explains:

1. **Why** the change is needed, including the observed failure or measurement.
2. **What** changed, at the level of invariants and ownership, not a line-by-line
   restatement of the diff.
3. **Risk and blast radius** — which paths, features, or platforms are affected.
4. **Evidence** — the commands/probes and the result, or a pointer to the PR's
   evidence block. Do not paste proprietary identifiers or target data.

Formatting:

- one blank line between the subject and the body;
- wrap at **100 columns**; long URLs and code snippets may exceed it;
- blank line before the trailer block;
- no "WIP", "TODO: test", or "will fix later" in a mergeable commit.

## C4 — Trailers

The final paragraph is the trailer block. Every commit MUST carry:

```text
Signed-off-by: A U Thor <author@example.com>
AI-Assisted: no
```

or, when AI assisted:

```text
Signed-off-by: A U Thor <author@example.com>
AI-Assisted: yes (Claude Sonnet 5.5; code, tests, docs)
Co-Authored-By: A Reviewer <reviewer@example.com>   # optional
```

Rules:

- `Signed-off-by:` is the DCO attestation. It MUST be present and well formed.
  See [workflow.md](workflow.md#w5--developer-certificate-of-origin-dco).
- `AI-Assisted:` is mandatory on **every** commit, including human-only work.
  `no` is a positive statement, not an omission.
- `AI-Assisted: yes` MUST name the tool/model and what it touched. A bare
  `yes` is rejected.
- `Co-Authored-By:` is optional; use it for a person who materially contributed
  but is not the author. Do not use it to launder accountability for AI output.
- `Refs #N`, `Closes #N`, and `Fixes #N` are allowed in the trailer block. A PR
  normally owns the closing keyword; use `Refs #N` in commits unless the commit
  is itself the complete fix and the PR will not close the issue.

## C5 — Atomicity

One commit = one logical change that can be understood, tested, and reverted
without dragging unrelated work with it.

MUST NOT mix in one commit:

- a refactor and a behaviour change;
- a performance change and a correctness fix;
- dependency bumps and source changes;
- formatting churn across untouched files;
- generated files and the source that generated them, unless the generator
  requires it (document the command in the body);
- two unrelated issues.

A commit MAY be large when it is one mechanical change (a rename, a split, a
lockfile update). The PR still needs to be reviewable; see
[pull-requests.md](pull-requests.md#p2--size-budget).

Local work-in-progress commits are allowed while you develop:

```text
fixup! feat(vkback): add stable SRV shadow cache (#312)
squash! docs(contributing): define the AI disclosure trailer
WIP: trying the descriptor split
```

They MUST be squashed or fixed up before the PR is marked ready.
`cargo xtask check-pr` rejects `WIP`, `fixup!`, and `squash!` commits in the PR
series.

## C6 — Issue reference

Every code-bearing commit MUST reference its issue:

- preferred: `(#312)` in the subject;
- acceptable: `Refs #312` or `Part of #312` in the body/trailer.

`docs`, `chore`, `ci`, and `style` commits MAY omit the reference when the PR
records `N/A — docs-only` / `N/A — chore-only`. If an issue exists, reference it
anyway.

Do not invent an issue number. Do not reference a closed issue as if it were
still open; use `Refs #N` and explain the follow-up in the PR.

## C7 — Breaking changes

A breaking change MUST use `!` after the type or scope **and** a
`BREAKING CHANGE:` footer:

```text
refactor(vkback)!: remove the legacy descriptor bind path (#401)

The legacy path is deleted; every caller must use the unified bind path.

BREAKING CHANGE: `VKB_LEGACY_BIND=1` no longer has any effect.
Signed-off-by: A U Thor <author@example.com>
AI-Assisted: no
```

The footer explains what breaks, who is affected, and the migration. A `!`
without the footer fails `cargo xtask check-commit`.

## C8 — Reverts

Use the `revert` type and preserve the original subject and issue:

```text
revert(vkback): enable VKB_SRV_SHADOW by default (#312)

This reverts commit 8b1c794d3f0e4a6c2b1d9e8f7a6b5c4d3e2f1a0b.
The live gate regressed `1% low` on the reference rig; see #412.

Signed-off-by: A U Thor <author@example.com>
AI-Assisted: no
```

- The body MUST contain `This reverts commit <40-character sha>.`
- Do not rewrite the reverted commit out of history unless the asset policy or a
  security incident requires it.
- A revert that is itself wrong is re-applied with a new commit and a new issue;
  do not silently delete the record.

## C9 — Sign-off, authorship, and AI

- The commit author is the person who owns the change. The sign-off is the person
  legally attesting to it.
- AI tools are never authors, co-authors in the legal sense, or signatories. Use
  `AI-Assisted:` to disclose them, not `Signed-off-by:`. (An AI agent may pass
  `git commit -s` using the directing human's configured git identity when
  explicitly asked to commit.)
- If a human pair-programmed materially, `Co-Authored-By:` is appropriate.
- Do not fabricate a `Co-Authored-By:` or a `Signed-off-by:`. This is a
  permanent-ban offence.

See [ai.md](ai.md) for the full AI policy.

## C10 — Examples

### Good: a focused performance commit

```text
perf(vkback): lockless slot_owner table and stack MirrorLocal for SRVs (#312)

Replace the slot_owner mutex with an atomic table and keep the mirror-local
descriptor copy on the stack. The old path took the lock once per SRV bind on
the `descjob` shard; the new path is a single CAS and a 256-byte copy.

Measured on `series-x` at 3840x2160 @ 0.67x, warmed PSO, n=3:

  before: 8.8 ms/f descriptor slots, p99 49.4 ms
  after:  7.9 ms/f descriptor slots, p99 47.9 ms

No change in visual output; `VKB_LIVE_SHOT` frames compared, zero faults,
zero dropped lists.

Signed-off-by: A U Thor <author@example.com>
AI-Assisted: yes (Claude Sonnet 5.5; implementation and tests)
```

### Good: a docs-only commit

```text
docs(contributing): define the PR evidence block

Add the paste-ready evidence format and link it from the PR template. No
behaviour change.

Signed-off-by: A U Thor <author@example.com>
AI-Assisted: no
```

### Bad: mixed scope

```text
fix(vkback): fix crash, refactor descriptors, bump deps, update README (#42)
```

Split it into a correctness fix, a separate refactor, a dependency commit, and a
docs commit. Each must pass the validation appropriate to its type.

### Bad: no accountability

```text
feat(vkback): add shadow cache

AI wrote this.
```

No scope, no issue, no body, no DCO, no AI disclosure. The hook rejects it.
