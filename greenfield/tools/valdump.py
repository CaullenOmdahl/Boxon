#!/usr/bin/env python3
"""valdump.py <run dir> [--px X,Y] [--layer L] [--thr T] [--trace ID]: reads a VKB_VALDUMP frame (vkback valdump.rs).

<run>/shot.valdump.bin + <run>/valdump-<hash>.spv/.slots. Prints the arrivals per texel, the texels whose
SV_Target exceeds the threshold (default 65504), and for the worst (or --px) texel every value above --thr in program
order with its instruction and operand values: the first lines are where the value explodes."""
import sys, os, glob, re, struct, subprocess, argparse
import numpy as np

WIN, LAYERS, HDR = 32, 3, 16
ap = argparse.ArgumentParser()
ap.add_argument('run'); ap.add_argument('--px'); ap.add_argument('--layer', type=int)
ap.add_argument('--thr', type=float, default=1e4); ap.add_argument('--trace'); ap.add_argument('--out', type=float, default=65504)
ap.add_argument('--first', type=int, default=60)
a = ap.parse_args()
D = a.run
spv = glob.glob(os.path.join(D, 'valdump-*.spv'))[0]
slots = [int(l) for l in open(spv[:-4] + '.slots')]
N = len(slots)
w = np.fromfile(os.path.join(D, 'shot.valdump.bin'), dtype=np.uint32)
assert w[4] == 0x56444d50 and w[3] == N, (hex(w[4]), w[3], N)
cnt = w[HDR:HDR + WIN * WIN]
data0 = HDR + WIN * WIN + N
vals = w[data0:data0 + LAYERS * WIN * WIN * N].reshape(LAYERS, WIN * WIN, N)
print(f'slots {N}; dummy arrivals {w[2]}; texels hit {np.count_nonzero(cnt)}, arrivals max {cnt.max()} hist {np.bincount(cnt)}')

dis = subprocess.run(['spirv-dis', '--raw-id', '--no-color', spv], capture_output=True, text=True).stdout
names, inst, rtype = {}, {}, {}
for l in dis.splitlines():
    m = re.match(r'\s*OpName %(\d+) "(.*)"', l)
    if m: names[int(m[1])] = m[2]; continue
    m = re.match(r'\s*%(\d+) = (Op\w+) %(\d+)(.*)', l)
    if m: inst[int(m[1])] = (m[2], int(m[3]), m[4].strip()); continue
for i, (o, t, rest) in list(inst.items()):
    rtype[i] = t
tname = {}
for l in dis.splitlines():
    m = re.match(r'\s*%(\d+) = OpType(\w+)(.*)', l)
    if m: tname[int(m[1])] = (m[2] + m[3]).strip()
const = {}
for l in dis.splitlines():
    m = re.match(r'\s*%(\d+) = OpConstant %(\d+) (\S+)', l)
    if m: const[int(m[1])] = m[3]
slot_of = {id_: k for k, id_ in enumerate(slots)}

def isf(id_): return tname.get(rtype.get(id_), '').startswith('Float')
def val(arr, id_):
    k = slot_of.get(id_)
    if k is None: return None
    b = int(arr[k])
    return struct.unpack('<f', struct.pack('<I', b))[0] if isf(id_) else b
def fmt(v): return 'None' if v is None else (f'{v:.6g}' if isinstance(v, float) else f'u{v:#x}')
def opnd(arr, rest):
    out = []
    for t in rest.split():
        m = re.match(r'%(\d+)$', t)
        if not m: out.append(t); continue
        i = int(m[1])
        if i in const: out.append(f'#{const[i]}')
        elif i in slot_of: out.append(f'%{i}={fmt(val(arr, i))}')
        else: out.append(f'%{i}' + (f'({names[i]})' if i in names else ''))
    return ' '.join(out)

# Outputs: the ids stored to SV_Target / SV_Target_1 (directly or through an access chain).
outvar = {n: i for i, n in names.items() if n.startswith('SV_Target')}
chains = {}
for l in dis.splitlines():
    m = re.match(r'\s*%(\d+) = OpAccessChain %\d+ %(\d+) (.*)', l)
    if m and int(m[2]) in outvar.values(): chains[int(m[1])] = (int(m[2]), m[3])
stores = []
for l in dis.splitlines():
    m = re.match(r'\s*OpStore %(\d+) %(\d+)', l)
    if m:
        p, v = int(m[1]), int(m[2])
        if p in chains: stores.append((names[chains[p][0]], chains[p][1], v))
        elif p in outvar.values(): stores.append((names[p], '', v))
print('output stores:', [(n, c, v, inst.get(v, ('?',))[0]) for n, c, v in stores])
s0 = [v for n, c, v in stores if n == 'SV_Target' and v in slot_of]

def describe(arr, ids, thr, first):
    shown = 0
    for k, id_ in enumerate(slots):
        if id_ not in ids: continue
        v = val(arr, id_)
        if isinstance(v, float) and (abs(v) > thr or v != v):
            o, t, rest = inst[id_]
            print(f'  slot {k} %{id_}{"("+names[id_]+")" if id_ in names else ""} = {fmt(v)}  {o} {opnd(arr, rest)}')
            shown += 1
            if shown >= first: break

hits = []
for L in range(LAYERS):
    for p in range(WIN * WIN):
        if cnt[p] <= L: continue
        o = [val(vals[L, p], i) for i in s0]
        m = max(abs(x) for x in o if x is not None) if o else 0
        hits.append((m, L, p, o))
hits.sort(key=lambda h: -h[0])
print(f'arrivals {len(hits)}; source 0 > {a.out}: {sum(1 for h in hits if h[0] > a.out)}')
for m, L, p, o in hits[:8]:
    print(f'  layer {L} texel ({p % WIN},{p // WIN}) out0 {[fmt(x) for x in o]}')
if a.px:
    x, y = map(int, a.px.split(',')); p = y * WIN + x; L = a.layer or 0
else:
    _, L, p, _ = hits[0]
arr = vals[L, p]
print(f'\n== texel ({p % WIN},{p // WIN}) layer {L}: values above {a.thr} in program order')
describe(arr, set(slots), a.thr, a.first)
if a.trace:
    # The dependency tree of one id, two levels per line, largest operand followed.
    def tree(i, d, seen):
        if i in seen or d > 40 or i not in inst: return
        seen.add(i)
        o, t, rest = inst[i]
        print('  ' * min(d, 20) + f'%{i} = {fmt(val(arr, i))} {o} {opnd(arr, rest)}')
        ops = [int(m) for m in re.findall(r'%(\d+)', rest) if int(m) in slot_of]
        big = sorted(ops, key=lambda j: -abs(val(arr, j)) if isinstance(val(arr, j), float) and val(arr, j) == val(arr, j) else 0)
        for j in big[:2]: tree(j, d + 1, seen)
    tree(int(a.trace), 0, set())
