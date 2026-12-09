#!/usr/bin/env python3
"""rank.py <out dir> [--runs DIR,DIR] [--names names.tsv] [--isa-disasm PATH] [--top N] [--console FILE]

The translation-cost ranking (docs/tools.md, "Translation cost ranking"): per compute shader, the console's
own instruction count against what RADV makes of our translation, warning signs, and the measured GPU time.

Inputs:
- <out>/host.tsv from vk-xlcost (run.sh): RADV statistics and assembly counts per compute shader.
- console ISA: greenfield/tools/isa-disasm over each container (<scratch>/known-wrong/xl/all/compute-<hash>.bin),
  cached in --console (default <out>/../console.tsv, shared by every out dir: it does not depend on the translator).
- GPU time: the profiled frames of each run in --runs (gpuprof op lines, ../gpuprof/frames.py); per run the mean over
  its frames of the summed op time of the shader's pipelines. Default runs: baseline p1, b1.
- names: ../gpuprof/names.py output.

Columns: ratio = host instructions / console instructions (both static counts; RDNA4 vs the console's gfx10 ISA, so
~1.0-1.5 is the normal translation overhead); waterfalls = non-uniform descriptor loops in the host code
(s_and_not1_wrexec, one per per-lane handle access), console loops = the console's backward branches; GPU ms = the
larger of the runs' means. score = GPU ms x (1 - 1/ratio) for measured shaders (the share of their time beyond the
console's instruction count; crude: assumes time follows instructions), else 0; the static list ranks unmeasured
shaders by (host - console instructions) + 20 x waterfalls.
Output: markdown on stdout."""
import os, re, subprocess, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'gpuprof'))
from frames import load_frames

args = sys.argv[1:]
def opt(name, default):
    if name in args:
        i = args.index(name); v = args[i + 1]; del args[i:i + 2]; return v
    return default
PP = os.environ.get('XLCOST_RUNS', 'runs')   # folder with runs/p1, runs/b1 and names.tsv
runs = opt('--runs', f'{PP}/runs/p1,{PP}/runs/b1').split(',')
names_path = opt('--names', f'{PP}/names.tsv')
target_dir = os.environ.get('CARGO_TARGET_DIR') or os.path.join(HERE, '..', '..', '..', 'target')
disasm = opt('--isa-disasm', os.path.join(target_dir, 'release', 'isa-disasm'))
top = int(opt('--top', '60'))
OUT = args[0]
console_path = opt('--console', os.path.join(os.path.dirname(os.path.abspath(OUT)), 'console.tsv'))
ALL = os.environ['ALL']   # folder of the store's shader containers

names = {}
for l in open(names_path):
    st, h, n = l.rstrip('\n').split('\t')
    if st == 'compute': names[h] = n

host = {}
for l in open(os.path.join(OUT, 'host.tsv')):
    p = l.rstrip('\n').split('\t')
    if p[0] == 'hash' or len(p) < 10: continue
    if p[1] != 'ok':
        host[p[0]] = {'status': p[1], 'why': p[-1]}; continue
    st = dict(kv.split('=', 1) for kv in p[9].split() if '=' in kv)
    host[p[0]] = {'status': 'ok', 'subgroup': int(p[2]), 'waterfalls': int(p[3]), 'buffer_loads': int(p[4]),
                  'buffer_stores': int(p[5]), 'global': int(p[6]), 'waits0': int(p[7]), 'rfl': int(p[8]),
                  'ins': int(st.get('Instructions', 0)), 'sgprs': int(st.get('SGPRs', 0)), 'vgprs': int(st.get('VGPRs', 0)),
                  'spill': int(st.get('Spilled_SGPRs', 0)) + int(st.get('Spilled_VGPRs', 0)),
                  'scratch': int(st.get('Scratch_Memory_Size', st.get('Scratch_size', 0)) or 0)}

# Console counts: instruction lines and backward branches, cached.
console = {}
if os.path.exists(console_path):
    for l in open(console_path):
        h, ins, loops, loads = l.split()
        console[h] = (int(ins), int(loops), int(loads))
missing = [h for h in host if h not in console]
if missing:
    line = re.compile(r'^([0-9a-f]{6}): (\S+)(.*)$')
    with open(console_path, 'a') as cf:
        for h in missing:
            f = os.path.join(ALL, f'compute-{h}.bin')
            if not os.path.exists(f): continue
            r = subprocess.run([disasm, f], capture_output=True, text=True)
            ins = loops = loads = 0
            for l in r.stdout.splitlines():
                m = line.match(l)
                if not m: continue
                at, op, rest = int(m.group(1), 16), m.group(2), m.group(3)
                if op in ('s_nop', 'v_nop', 's_inst_prefetch', 's_code_end'): continue
                ins += 1
                if op.startswith(('buffer_load', 'global_load', 's_load', 's_buffer_load', 'tbuffer_load')): loads += 1
                t = re.search(r'label_([0-9A-Fa-f]+)', rest)
                if op.startswith(('s_cbranch', 's_branch')) and t and int(t.group(1), 16) <= at: loops += 1
            console[h] = (ins, loops, loads)
            cf.write(f'{h} {ins} {loops} {loads}\n')

# GPU time per compute shader, per run: mean over its profiled frames.
gpu = collections.defaultdict(dict)
for run in runs:
    fr = load_frames(run)
    tag = os.path.basename(run.rstrip('/'))
    for F in fr:
        for _, kind, _, _, pipe, us in F['ops']:
            for st, h in F['pipe'].get(pipe, []):
                if st == 'compute': gpu[h][tag] = gpu[h].get(tag, 0.0) + us / 1e3 / len(fr)
tags = [os.path.basename(r.rstrip('/')) for r in runs]

rows = []
for h, x in host.items():
    if x['status'] != 'ok' or h not in console: continue
    cins, cloops, cloads = console[h]
    ratio = x['ins'] / max(cins, 1)
    ms = max(gpu.get(h, {}).values(), default=0.0)
    score = ms * (1 - 1 / ratio) if ratio > 1 else 0.0
    static = (x['ins'] - cins) + 20 * x['waterfalls']
    rows.append((score, static, h, cins, cloops, x, ratio, ms))

def table(sel, title):
    print(f'\n## {title}\n')
    print('| # | hash | title name | console ins | host ins | ratio | waterfalls (console loops) | loadcnt-0 waits | VGPRs | spill | ' + ' | '.join(f'{t} ms' for t in tags) + ' | score |')
    print('|---|---|---|---|---|---|---|---|---|---|' + '---|' * len(tags) + '---|')
    for k, (score, static, h, cins, cloops, x, ratio, ms) in enumerate(sel, 1):
        g = ' | '.join(f"{gpu.get(h, {}).get(t, 0):.2f}" for t in tags)
        print(f"| {k} | {h[:8]} | {names.get(h, '?')[:44]} | {cins} | {x['ins']} | {ratio:.2f} | {x['waterfalls']} ({cloops}) | {x['waits0']} | {x['vgprs']} | {x['spill']} | {g} | {score:.3f} |")

ok = sum(1 for x in host.values() if x['status'] == 'ok')
print(f'# Translation cost ranking: {OUT}\n')
print(f'{len(host)} compute shaders in host.tsv, {ok} compiled, {len(host) - ok} failed; console counts for {len(rows)}; '
      f'GPU time from {", ".join(runs)} ({sum(1 for r in rows if r[7] > 0)} shaders measured).')
print('Static counts (no execution weighting); GPU ms are serialised gpuprof sums (upper bounds, a loaded PC): rank, do not add.')
table(sorted([r for r in rows if r[7] > 0], key=lambda r: -r[0])[:top], 'Measured shaders by score (GPU ms x (1 - 1/ratio))')
table(sorted(rows, key=lambda r: -r[1])[:top], 'All shaders by static excess ((host - console) + 20 x waterfalls)')
wf = collections.Counter()
for r in rows:
    wf['with waterfalls' if r[5]['waterfalls'] else 'none'] += 1
print(f"\nWaterfalls: {wf['with waterfalls']} of {len(rows)} shaders have at least one; "
      f"{sum(r[5]['waterfalls'] for r in rows)} in all. Ratio > 2: {sum(1 for r in rows if r[6] > 2)} shaders.")
fails = [(h, x['why']) for h, x in host.items() if x['status'] != 'ok']
if fails:
    print(f'\n## Not compiled ({len(fails)})\n')
    for h, why in fails[:30]: print(f'- {h[:8]} {names.get(h, "?")}: {why[:160]}')
