# Security policy

Boxon runs untrusted, user-supplied binaries through a PE loader, a memory
allocator, a shader translator, and a Vulkan backend. A security bug can crash
the host, corrupt memory, escape the intended sandbox, or expose a user's files.
Please report it privately.

## Reporting a vulnerability

Use **GitHub private vulnerability reporting**:

- <https://github.com/CaullenOmdahl/Boxon/security/advisories/new>

If that form is unavailable, open a minimal public issue titled
`security: private contact request` that contains **no vulnerability details**,
and the maintainer will provide a private channel.

Do **not** open a public issue, PR, discussion, or social-media post with:

- a working exploit or proof-of-concept;
- a proprietary target binary, asset, capture, or extracted table;
- a secret, token, key, or personal data;
- a title name, save path, or other asset-policy violation.

A proprietary-asset leak is also a security report: report it privately and do
not redistribute the content.

## What to include

- affected commit/tag and platform;
- the component (loader, `umem`, `vkback`, `vkshader`, HLE, packaging, GUI);
- a minimal reproducer or the exact conditions;
- the impact: crash, memory corruption, information disclosure, privilege
  boundary, denial of service, or supply-chain issue;
- the asset-policy status of any attachment (redacted, synthetic, or none);
- whether the issue is already public anywhere.

## Supported versions

| Version | Supported |
| :--- | :--- |
| Latest tagged release | Yes |
| `main` at the current commit | Yes, for fixes |
| Older releases | Best effort; upgrade first |
| Downstream forks | The fork maintainer, not upstream |

## Response

- **Acknowledge:** within 3 business days.
- **Triage:** within 7 business days, with a severity and a remediation plan.
- **Fix:** timeline depends on severity and reproducibility; the maintainer will
  keep the reporter informed.
- **Disclosure:** coordinated. Credit is given unless the reporter asks to remain
  anonymous.

This is a volunteer project. There is no bug bounty and no guarantee of a fix
timeline, but every report is taken seriously.

## Safe harbour

Good-faith security research is welcome. Do not:

- access data that is not yours;
- disrupt another person's machine or run;
- publish an exploit before coordination;
- use a real proprietary target or asset as the reproducer.

Use synthetic workloads, homebrew binaries, or a minimal harness. If you are
unsure whether a test is in scope, ask privately first.

## Supply chain

- Do not add a dependency with an unknown licence, an unmaintained crate, or a
  suspicious build script without review.
- Report a compromised dependency or a malicious release artefact immediately.
- Release artefacts are built locally from a tagged commit; verify the tag and
  the published hashes before installing.

## After a leak or exposure

If a secret or proprietary asset was committed:

1. Treat the secret as compromised and rotate it immediately.
2. Report privately; do not open a public cleanup PR that repeats the content.
3. Rewrite history (`git filter-repo`) and force-push; a follow-up commit is not
   enough. See [docs/asset-policy.md](docs/asset-policy.md).
4. Add a check or test that catches the same class of mistake.
