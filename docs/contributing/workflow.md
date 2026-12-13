# Workflow standard

Rules `W1`–`W10`. This document owns setup, branches, synchronisation, sign-off,
and release mechanics. Commit content is in [commits.md](commits.md); PR content
is in [pull-requests.md](pull-requests.md).

---

## W1 — The canonical repository and branch model

- **Canonical upstream:** `CaullenOmdahl/Boxon`.
- **Integration branch:** `main`. It is always releasable and always green on the
  local CI definition.
- **Release branches:** `release/vX.Y.Z`, cut from `main` only after the release
  gate in [release-benchmark-policy.md](../release-benchmark-policy.md) passes.
- **Feature branches:** short-lived, owned by one contributor, based on the
  current `upstream/main`.
- **Tags:** annotated and signed `vX.Y.Z` tags on the release commit.

No contributor pushes directly to `main`. The GitHub branch protection for
`main` MUST require a pull request, one approval, resolved conversations, and
the PR checklist; because GitHub Actions is disabled, the local CI result is
attested in the PR rather than reported by a cloud status check. A maintainer
who must push directly in an emergency MUST open a retroactive issue and PR that
record what happened, why the normal path was impossible, and the verification
that was run.

## W2 — One-time setup

```bash
git clone https://github.com/<you>/Boxon.git
cd Boxon
git remote add upstream https://github.com/CaullenOmdahl/Boxon.git
git fetch upstream
cargo xtask install-hooks
tools/ci-local.sh --fast
```

Requirements:

- the pinned toolchain in [`rust-toolchain.toml`](../../rust-toolchain.toml);
- `git` with `user.name` and `user.email` set to the identity that will sign off;
- the platform dependencies listed in [README.md](../../README.md);
- for Windows checks, `cargo-xwin` as described in [`tools/ci-local.sh`](../../tools/ci-local.sh);
- for GPU-using validation, read [AGENTS.md](../../AGENTS.md) Rule 18 before
  starting. One GPU run lock; no overlapping Wine or benchmark runs.

`cargo xtask install-hooks` sets `core.hooksPath=.githooks`. The hooks are:

| Hook | Check |
| :--- | :--- |
| `pre-commit` | `cargo xtask policy --staged` |
| `commit-msg` | `cargo xtask check-commit --file "$1"` |

Hooks are a convenience, not the authority. The same commands run in
`cargo xtask check-pr` and `tools/ci-local.sh`.

## W3 — Branch from current upstream

```bash
git fetch upstream
git switch -c feat/312-stable-srv-shadow upstream/main
```

Branch names:

```text
feat/<issue>-<slug>       fix/<issue>-<slug>       perf/<issue>-<slug>
refactor/<issue>-<slug>   docs/<issue>-<slug>      test/<issue>-<slug>
chore/<issue>-<slug>      build/<issue>-<slug>     release/vX.Y.Z
t3/<issue>-<slug>         # agent-created branches
```

Use lowercase ASCII, digits, `.`, `_`, or `-` after the prefix. Do not include
a person's name, a title name, or a proprietary identifier in a branch name.

## W4 — Keep the branch rebased; never merge `main` into it

A feature branch MUST be a linear series on top of the current base.

```bash
git fetch upstream
git rebase upstream/main
# resolve conflicts, run the validation again, then:
git push --force-with-lease
```

- `--force-with-lease` is allowed only on your own branch.
- Never force-push a branch that another person has checked out or is reviewing
  unless you have announced it and they have agreed.
- Never rewrite `main`, a release branch, or a tag. If a bad commit reached
  `main`, revert it with a normal `revert` commit; history rewriting is reserved
  for asset-policy or secret incidents (see [SECURITY.md](../../SECURITY.md)).

A PR containing a merge commit from `main` is rejected by
`cargo xtask check-pr`; rebase instead.

## W5 — Developer Certificate of Origin (DCO)

Every commit MUST end with a sign-off matching the commit author:

```text
Signed-off-by: A U Thor <author@example.com>
```

The easiest way is:

```bash
git commit -s
```

The sign-off certifies the [Developer Certificate of Origin 1.1](https://developercertificate.org/).
It is a legal attestation, not a formality.

- A human contributor owns the sign-off for their work.
- An AI tool MUST NOT be listed as the signer in `Signed-off-by:`. An AI agent
  may run `git commit -s` under the directing human's configured git identity
  when explicitly instructed to commit; the human remains legally responsible
  for the attestation.
- If several people materially authored a commit, each adds their own
  `Signed-off-by:` trailer.
- Corporate contributors must have permission to contribute under
  GPL-3.0-or-later. There is no separate CLA.

`cargo xtask check-commit` verifies the trailer is present and well formed. It
does not verify that the identity is yours; that is the contributor's
responsibility and the reviewer's sanity check.

## W6 — Cryptographic signing and release tags

- Commit signing is **recommended** but not required for ordinary commits.
- Release tags MUST be annotated and signed:

  ```bash
  git tag -s v0.12.0 -m "Boxon v0.12.0"
  git verify-tag v0.12.0
  ```

- A release commit MUST be on `main` and MUST have passed the release gate.
- The release notes MUST name the exact commit, the packages produced, and any
  known limitations. They MUST NOT contain proprietary identifiers.

## W7 — Upstream and downstream synchronisation

### As an upstream contributor

```bash
git fetch upstream
git rebase upstream/main
```

If `main` changed under you, re-run the full validation; do not assume a green
run from before the rebase still applies.

### As a downstream maintainer

- Track upstream tags, not arbitrary `main` snapshots, for releases.
- Backport with `git cherry-pick -x <sha>` so the original hash is recorded.
- Resolve conflicts in a separate commit titled
  `merge: adapt <upstream change> to <downstream patch> (Refs #N)`.
- Keep a `DOWNSTREAM.md` at the fork root. See [downstream.md](downstream.md).
- Do not strip `Signed-off-by`, `Co-Authored-By`, or `AI-Assisted` trailers when
  carrying upstream commits.
- If a downstream patch is ready for upstream, open an upstream issue first and
  submit it under the upstream rules. A downstream maintainer's own process does
  not apply to the upstream PR.

## W8 — Releases

A release is a project event, not a branch push.

1. Cut `release/vX.Y.Z` from `main`.
2. Run the full release gate:
   - `tools/ci-local.sh` (including any Windows/Wine scope the release touches);
   - `tools/bench-scenarios.sh --release --scenarios outside --presets bare,series-s,series-x,max`;
   - `tools/bench-scenarios.sh --release --scenarios water,trees,driving --presets series-x`;
   - `cargo xtask policy`;
   - the README benchmark and frame-time updates.
3. Update [`README.md`](../../README.md) and the release notes in the same PR.
4. Merge to `main`; tag the merge commit with a signed annotated tag.
5. Build packages from the tag with `packaging/build-linux-portable.sh` (or the
   documented Windows path).
6. Publish the packages, the tag, and the benchmark evidence.

A release candidate that fails any gate is not tagged. "We will fix it in the
next release" is not a release-gate exception.

## W9 — Housekeeping

- Delete your remote branch after merge.
- Prune local branches that are fully merged.
- Do not leave orphaned `winedevice.exe`, `wineserver`, `gamescope`, benchmark,
  or test processes running. Rule 18 and
  [validation.md](validation.md#v12--process-hygiene) apply.
- Do not leave generated artefacts, logs, screenshots, or caches in the
  repository. They belong outside the repo (see [asset-policy.md](../asset-policy.md)).
- Rebuild and verify any binary or cache artefact affected by your change before
  asking for testing or sign-off.

## W10 — When the workflow does not fit

Some changes genuinely do not fit the standard loop: a one-line typo, a
security embargo, a broken `main`, a release rollback.

Use the smallest deviation that preserves accountability:

- **Docs/chore:** skip the dedicated issue only as allowed by `R2`; still run
  `cargo xtask policy` and `cargo xtask check-pr`.
- **Security:** report privately per [SECURITY.md](../../SECURITY.md). Do not open
  a public issue or PR until the maintainer coordinates disclosure.
- **Broken `main`:** a maintainer may revert first and investigate second. The
  revert commit follows `C9` and links the incident issue.
- **Release rollback:** revert the tag's commits on `main`, cut a new patch
  release, and document the reason in the release notes. Do not move or delete a
  published tag.

If none of these applies, stop and ask in the issue. Improvising around the
contract is how a "small fix" becomes an unreviewable PR.
