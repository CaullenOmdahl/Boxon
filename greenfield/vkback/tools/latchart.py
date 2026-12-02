#!/usr/bin/env python3
"""latchart.py <run-dir> [seconds]: the latency chain per frame from <run-dir>/lat.txt (VKB_LAT).

Prints medians per frame over the last <seconds> of the trace (default 30) and writes
<run-dir>/lat.html: a timeline of six consecutive frames (lanes: title batches received,
renderer busy, submissions, GPU busy, timeline reached, fences handed to the title, presents).
"""
import sys, bisect, statistics as st

D = sys.argv[1]
SECS = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
ev = []
period = 1.0
for line in open(f"{D}/lat.txt"):
    p = line.split()
    if len(p) != 4:
        continue
    t, k, a, b = int(p[0]), p[1], int(p[2]), int(p[3])
    if k == "period_ps":
        period = a / 1000.0
        continue
    ev.append((t, k, a, b))
ev.sort()
end = ev[-1][0]
start = end - int(SECS * 1e9)

def of(kind):
    return [e for e in ev if e[1] == kind]

recv, bst, ben = of("recv"), of("bstart"), of("bend")
# Batches are FIFO: the k-th recv is the k-th bstart.
batches = []
for i in range(min(len(recv), len(bst), len(ben))):
    batches.append((recv[i][0], bst[i][0], ben[i][0]))
pres = [e[0] for e in of("present")]
submits = [(e[0], e[2], e[3]) for e in of("submit")]
reached = [(e[0], e[2]) for e in of("reached")]
handed = [e[0] for e in of("handed")]
gpu_s = {e[2]: e[3] for e in of("gpu")}
gpu_e = {e[2]: e[3] for e in of("gpuend")}
execd = [(e[0], e[3]) for e in of("execd")]

# GPU ticks -> monotonic ns: the timeline is seen reached shortly after the GPU ends.
reached_t = sorted(reached, key=lambda r: r[0])
def first_reach(serial):
    for t, r in reached_t:
        if r >= serial:
            return t
    return None
offs = []
for s in list(gpu_e)[-400:]:
    t = first_reach(s)
    if t is not None:
        offs.append(t - gpu_e[s] * period)
off = min(offs) if offs else 0
gpu = sorted((gpu_s[s] * period + off, gpu_e[s] * period + off, s) for s in gpu_e if s in gpu_s)

def busy(intervals, a, b):
    tot = 0
    for s, e in intervals:
        if e <= a or s >= b:
            continue
        tot += min(e, b) - max(s, a)
    return tot

rend = [(s, e) for _, s, e in batches]
gpui = [(s, e) for s, e, _ in gpu]
frames = []
for i in range(1, len(pres)):
    a, b = pres[i - 1], pres[i]
    if a < start:
        continue
    frames.append((a, b))

rows = []
for a, b in frames:
    dur = b - a
    rb = busy(rend, a, b)
    gb = busy(gpui, a, b)
    # Renderer idle with an empty queue: the title had not sent the next batch.
    rows.append((dur, rb, gb))

def ms(x):
    return x / 1e6

print(f"frames {len(rows)} in the last {SECS:.0f} s")
print(f"frame      median {ms(st.median(r[0] for r in rows)):6.1f} ms  mean {ms(st.mean(r[0] for r in rows)):6.1f}")
print(f"renderer   median busy {ms(st.median(r[1] for r in rows)):6.1f} ms")
print(f"GPU        median busy {ms(st.median(r[2] for r in rows)):6.1f} ms")

# Per batch: queued (recv -> renderer start).
q = [s - r for r, s, e in batches if r >= start]
print(f"batch queued (recv->start): median {ms(st.median(q)):.2f} ms, p90 {ms(sorted(q)[int(len(q)*.9)]):.2f}")
# Execute processed -> its serial submitted (merge delay).
sub_t = [s[0] for s in submits]
sub_s = [s[1] for s in submits]
md = []
gs = []
for t, serial in execd:
    if t < start:
        continue
    i = bisect.bisect_left(sub_s, serial)
    if i < len(submits):
        md.append(sub_t[i] - t)
for st_, en, s in gpu:
    if st_ < start:
        continue
    i = bisect.bisect_left(sub_s, s)
    if i < len(submits) and sub_s[i] == s:
        gs.append(st_ - sub_t[i])
print(f"Execute -> submitted (merge delay): median {ms(st.median(md)):.2f} ms, p90 {ms(sorted(md)[int(len(md)*.9)]):.2f}")
if gs:
    print(f"submitted -> GPU start: median {ms(st.median(gs)):.2f} ms")
# GPU end -> reached seen -> handed to the title.
rh = []
for t, r in reached_t:
    if t < start:
        continue
    j = bisect.bisect_left(handed, t)
    if j < len(handed):
        rh.append(handed[j] - t)
print(f"reached -> handed: median {ms(st.median(rh)):.2f} ms")
# What came right before each batch the title sent: a fence handed within 2 ms?
after_fence = 0
gaps = []
for r, s, e in batches:
    if r < start:
        continue
    j = bisect.bisect_left(handed, r) - 1
    if j >= 0 and r - handed[j] < 2e6:
        after_fence += 1
        gaps.append(r - handed[j])
n = sum(1 for r, _, _ in batches if r >= start)
print(f"batches sent within 2 ms after a fence was handed: {after_fence} of {n}")
# Renderer idle periods and what ended them.
idle = []
for k in range(1, len(batches)):
    pe, ns_, nr = batches[k - 1][2], batches[k][1], batches[k][0]
    if pe < start or ns_ - pe < 1e6:
        continue
    j = bisect.bisect_left(handed, nr) - 1
    fence_before = j >= 0 and handed[j] > pe and nr - handed[j] < 2e6
    idle.append((ns_ - pe, fence_before))
tot_idle = sum(i for i, _ in idle)
fence_idle = sum(i for i, f in idle if f)
print(f"renderer idle gaps >1 ms: {len(idle)}, {ms(tot_idle)/max(len(rows),1):.1f} ms/frame, of which ended by a batch right after a fence: {ms(fence_idle)/max(len(rows),1):.1f} ms/frame")

# Chart of six frames from the middle of the window.
mid = len(frames) // 2
fa, fb = frames[mid][0], frames[min(mid + 5, len(frames) - 1)][1]
W, X0 = 1400, 120
def x(t):
    return X0 + (t - fa) / (fb - fa) * (W - X0 - 20)
lanes = ["title sends", "renderer", "submits", "GPU", "reached", "fences handed", "presents"]
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{40 + 40*len(lanes)}" font-family="sans-serif" font-size="12">']
for i, l in enumerate(lanes):
    y = 30 + 40 * i
    svg.append(f'<text x="5" y="{y+14}">{l}</text><line x1="{X0}" y1="{y+30}" x2="{W-20}" y2="{y+30}" stroke="#ccc"/>')
def bar(lane, s, e, col):
    y = 30 + 40 * lane
    s, e = max(s, fa), min(e, fb)
    if e > s:
        svg.append(f'<rect x="{x(s):.1f}" y="{y+4}" width="{max(x(e)-x(s),0.8):.1f}" height="22" fill="{col}"/>')
def tick(lane, t, col):
    if fa <= t <= fb:
        y = 30 + 40 * lane
        svg.append(f'<line x1="{x(t):.1f}" y1="{y+2}" x2="{x(t):.1f}" y2="{y+28}" stroke="{col}"/>')
for r, s, e in batches:
    tick(0, r, "#555")
    bar(1, s, e, "#3a7")
for t, s, n in submits:
    tick(2, t, "#a53")
for s, e, _ in gpu:
    bar(3, s, e, "#37c")
for t, r in reached:
    tick(4, t, "#37c")
for t in handed:
    tick(5, t, "#c3a")
for t in pres:
    tick(6, t, "#000")
t = fa
while t < fb:
    svg.append(f'<text x="{x(t):.1f}" y="{40+40*len(lanes)-5}" fill="#666">{(t-fa)/1e6:.0f} ms</text>')
    t += 20e6
svg.append("</svg>")
open(f"{D}/lat.html", "w").write(f"<!doctype html><meta charset=utf-8><title>vkback latency chain</title><body style='background:#fff'><h3>Six world frames ({ms(fb-fa):.0f} ms), {D}</h3>{''.join(svg)}</body>")
print(f"chart: {D}/lat.html")
