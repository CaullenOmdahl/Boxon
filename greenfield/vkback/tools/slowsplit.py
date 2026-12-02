# slowsplit.py <run-dir> [last-secs]: the slowbatch lines of lat.txt grouped by cause: the biggest
# label after the totals, and under it the biggest detail label (build:, be:, img:, tex:, wait:).
# last-secs: only batches in the last N seconds of the trace (the world part of a run).
import sys, re, collections
d = sys.argv[1]
TOT = ('live: all events', 'live: call Execute', 'live: run_list (total)', 'live: call Present', 'present: total of present()')
rows = []
last = 0
for l in open(f'{d}/lat.txt', errors='replace'):
    p = l.split(' ', 3)
    if len(p) < 3: continue
    last = max(last, int(p[0]))
    if p[1] != 'slowbatch': continue
    ms = float(p[2][:-2])
    labels = []
    for part in p[3].split(' | '):
        m = re.match(r'(.*)=([\d.]+)ms/(\d+)', part.strip())
        if m: labels.append((m.group(1), float(m.group(2)), int(m.group(3))))
    leaf = [x for x in labels if not x[0].startswith(TOT)]
    cause = max(leaf, key=lambda x: x[1])[0] if leaf else (labels[0][0] if labels else '?')
    det = [x for x in leaf if x[0] != cause and x[0].split(':')[0] in ('build', 'be', 'img', 'tex', 'wait', 'replay', 'warm', 'present')]
    if det: cause += '  >  ' + max(det, key=lambda x: x[1])[0]
    rows.append((int(p[0]), ms, cause, labels))
win = float(sys.argv[2]) if len(sys.argv) > 2 else 0
if win: rows = [r for r in rows if r[0] >= last - win * 1e9]
g = collections.defaultdict(list)
for t, ms, c, _ in rows: g[c].append(ms)
print(f'{len(rows)} slow batches, {sum(r[1] for r in rows):.0f} ms' + (f' (last {win:.0f} s)' if win else ''))
for c, v in sorted(g.items(), key=lambda kv: -sum(kv[1])):
    print(f'{len(v):5d} {sum(v):8.0f} ms  max {max(v):6.1f}  {c}')
