#!/usr/bin/env python3
"""compare.py BEFORE.tsv AFTER.tsv [--top N]

Before/after of two `vk-xlcost` runs (`run.sh`, or by hand on a `translate-dir` output), per compute shader:
subgroup size, instructions, VGPRs, spilled registers (SGPR + VGPR), waterfall loops, subgroups per SIMD
(RADV's occupancy) and code size. A cell is `before->after` where the two differ, one number where they agree.
Shaders are listed by instruction count, largest first; only hashes present and `ok` in both files are shown.
Used for the #228 dispatch-cost audit (`docs/wiki/unknowns.md`, "Dispatch cost audit"); `vk-xlcost --wave 32|64`
makes the Wave32/Wave64 what-if columns. Offline only: RADV's statistics, not a GPU time."""
import sys


def load(path):
    rows = {}
    for line in open(path):
        r = line.rstrip('\n').split('\t')
        if r[0] == 'hash' or len(r) < 10 or r[1] != 'ok':
            continue
        st = dict(kv.split('=', 1) for kv in r[9].split() if '=' in kv)
        rows[r[0]] = dict(
            sg=int(r[2]), wf=int(r[3]), ins=int(st['Instructions']), vg=int(st['VGPRs']),
            sp=int(st['Spilled_SGPRs']) + int(st['Spilled_VGPRs']), occ=int(st['Subgroups_per_SIMD']),
            code=int(st['Code_size']))
    return rows


def main(argv):
    top = 0
    if '--top' in argv:
        i = argv.index('--top')
        top = int(argv[i + 1])
        del argv[i:i + 2]
    before, after = load(argv[0]), load(argv[1])
    print('hash     | subgroup  instructions  VGPRs     spills       waterfalls  subgroups/SIMD  code bytes')
    shown = 0
    for h in sorted(before, key=lambda h: -before[h]['ins']):
        a, b = before[h], after.get(h)
        if b is None:
            continue

        def cell(k):
            return str(a[k]) if a[k] == b[k] else f'{a[k]}->{b[k]}'

        print(f"{h[:8]} | {cell('sg'):9} {cell('ins'):13} {cell('vg'):9} {cell('sp'):12} {cell('wf'):11} {cell('occ'):15} {cell('code')}")
        shown += 1
        if top and shown >= top:
            break


if __name__ == '__main__':
    main(sys.argv[1:])
