# Downstream and fork standard

Rules `D1`–`D10`. A downstream fork is allowed to diverge. It is not allowed to
erase the licence, the attribution, the asset policy, or the provenance that
made the code possible.

"Downstream" includes:

- a GitHub fork used for a pull request;
- a long-lived fork with local patches;
- a distribution package or binary build;
- a derivative runtime, launcher, or tool that embeds Boxon code;
- an AI agent or pipeline that consumes the repository to produce another
  artefact.

The upstream contract is [CONTRIBUTING.md](../../CONTRIBUTING.md). This document
defines what a downstream MUST preserve and how to document the divergence.

---

## D1 — Licence and source availability

Boxon is **GPL-3.0-or-later**. Downstream MUST:

- keep [`LICENSE`](../../LICENSE) and the GPL notices intact;
- keep [`CREDITS.md`](../../CREDITS.md) and any upstream attribution;
- state the licence of the downstream work and any additional components;
- provide the complete corresponding source for every distributed binary,
  including the exact upstream commit and the local patches;
- not add restrictions that the GPL does not permit;
- not relicense Boxon code under a more restrictive term.

A binary distribution without the corresponding source offer is not a compliant
downstream. "Source available on request" is not enough for a GPL distribution;
provide a durable source location or a written offer that satisfies GPLv3 §6.

## D2 — Asset policy remains absolute

The downstream MUST keep [docs/asset-policy.md](../asset-policy.md) in force.

- Do not add proprietary target binaries, assets, captures, or derived data to a
  fork that carries Boxon code.
- Do not weaken `cargo xtask policy` or remove the pre-commit hook to make a
  downstream build pass.
- If the downstream adds a new file type or an exception, it needs the same
  written justification and review as upstream.
- A downstream that distributes assets separately MUST document that they are
  not part of the Boxon source and are the user's responsibility.

A fork that ships proprietary assets "for convenience" is not a compliant
downstream and may not describe itself as Boxon.

## D3 — Provenance of patches

Keep the upstream history. Do not squash, rewrite, or re-author upstream commits
when importing them.

- Backport with `git cherry-pick -x <sha>` so the original hash is recorded.
- Keep `Signed-off-by`, `Co-Authored-By`, and `AI-Assisted` trailers.
- Add a local commit on top for adaptation, not inside the upstream commit.
- Preserve the upstream issue/PR reference in the local commit body.
- If a patch is a revert, use the `revert` format in
  [commits.md](commits.md#c8--reverts) and link the upstream reason.

A downstream patch series that cannot be mapped back to upstream commits is a
fork, not a downstream. That is allowed, but it MUST be documented as a fork in
`DOWNSTREAM.md`.

## D4 — `DOWNSTREAM.md`

Every long-lived fork MUST add a `DOWNSTREAM.md` at its root. It is downstream
documentation, not an upstream file; do not add it to an upstream PR.

Template:

```markdown
# Downstream: <name>

## Identity
- Upstream: https://github.com/CaullenOmdahl/Boxon
- Upstream commit/tag: <sha or vX.Y.Z>
- Downstream repository: <url>
- Maintainer / security contact: <name or role, private channel>
- Licence: GPL-3.0-or-later (plus <other components>)

## Divergence
| Patch / branch | Purpose | Upstream status | Rebase risk |
| :--- | :--- | :--- | :--- |
| `fix/<slug>` | <what it changes> | not submitted / PR #N / merged | low/medium/high |

## Build and artefacts
- Build command: `<exact command>`
- Toolchain: `<pinned version>`
- Reproducible: yes/no — <how the artefact hash is verified>
- Distributed binaries: <list, with source location>

## Removed or disabled upstream features
- <feature>: <why>; <security/compat impact>

## Security
- Private reporting: <channel>
- Upstream advisory policy: follow upstream first; coordinate disclosure.
- Known local vulnerabilities: <none | link to advisory>

## AI assistance
- Tools/models used: <list>
- Human reviewer of record: <name/role>
- This fork preserves the upstream `AI-Assisted` disclosure rules: yes/no
```

Update it when the upstream base, patch set, or security contact changes.

## D5 — Branding and endorsement

- "Boxon" and the project artwork identify the upstream project.
- A modified build MUST NOT be presented as "Boxon Official", "Boxon upstream",
  or an endorsed release.
- "Based on Boxon", "Boxon fork", or "compatible with Boxon" is acceptable when
  it is accurate and includes a link to the upstream repository.
- Do not use the upstream logo as the primary identity of a modified product
  without permission.
- Do not imply that upstream maintains, supports, or warrants the downstream
  build.

If in doubt, use a distinct product name and say "based on Boxon" in the
attribution.

## D6 — Security

A downstream inherits upstream security obligations and adds its own attack
surface.

- Report upstream vulnerabilities privately per [SECURITY.md](../../SECURITY.md);
  do not open a public issue with an exploit.
- Coordinate disclosure with upstream before publishing a downstream advisory
  that describes an upstream flaw.
- Keep a private security contact in `DOWNSTREAM.md`.
- Backport upstream security fixes promptly; state the backport in the release
  notes.
- Do not publish a working exploit, a proprietary asset, or a target-specific
  bypass as a "security proof".

## D7 — Contributing back

Downstream patches that are generally useful SHOULD be offered upstream.

- Open an upstream issue first; describe the downstream context and the
  reproducer.
- Follow the upstream rules in full: one concern, evidence, DCO, AI disclosure,
  local CI.
- Do not ask upstream to merge a patch that depends on a downstream-only
  feature or a proprietary asset.
- Maintain the downstream patch until upstream accepts it. Upstream is not
  obliged to merge it, and a downstream merge is not an upstream approval.

## D8 — CI and gates

A downstream MAY use a different CI system, but it MUST run an equivalent or
stricter gate before release:

- asset policy (or a stricter equivalent);
- the workspace tests and clippy for the platforms it ships;
- the release benchmark gate if it publishes performance claims;
- the commit/PR rules it expects its contributors to follow.

Do not remove a gate because the downstream CI is "temporarily" red. Disable the
release, not the check.

## D9 — AI downstream

An AI pipeline that consumes Boxon is a downstream.

- It MUST preserve the asset policy in its prompts, context, and outputs.
- It MUST disclose AI involvement in any patch it produces.
- A human MUST review and sign off any contribution sent upstream.
- It MUST NOT strip upstream trailers or re-author upstream commits.
- It MUST NOT present generated output as upstream-authored or upstream-approved.

See [ai.md](ai.md) for the full policy.

## D10 — Compatibility and release notes

A downstream release MUST state:

- the upstream tag/commit it is based on;
- the local patches it carries;
- the platforms and GPU/driver combinations it supports;
- any behaviour that differs from upstream;
- the known issues and the security contact.

A downstream that silently changes rendering, compatibility, or licensing is
not a trustworthy downstream. Users must be able to tell which project they are
running and who supports it.
