#!/usr/bin/env python3
"""spikes.py <run-dir> [secs]: per-frame split from lat.txt for the slow frames (> 1.5x median)
against the others: renderer busy, renderer idle with nothing queued (title not sending),
queued-but-idle, GPU busy, and the longest single batch."""
import sys, statistics as st
D = sys.argv[1]; SECS = float(sys.argv[2]) if len(sys.argv) > 2 else 30
ev = []
for l in open(f"{D}/lat.txt"):
    p = l.split()
    if len(p) == 4 and p[1] != "period_ps":
        ev.append((int(p[0]), p[1], int(p[2]), int(p[3])))
ev.sort(); end = ev[-1][0]; start = end - int(SECS * 1e9)
of = lambda k: [e for e in ev if e[1] == k]
recv, bst, ben = of("recv"), of("bstart"), of("bend")
B = [(recv[i][0], bst[i][0], ben[i][0], bst[i][2]) for i in range(min(len(recv), len(bst), len(ben)))]
pres = [e[0] for e in of("present")]
handed = [e[0] for e in of("handed")]
frames = [(pres[i-1], pres[i]) for i in range(1, len(pres)) if pres[i-1] >= start]
def clip(s, e, a, b): return max(0, min(e, b) - max(s, a))
rows = []
for a, b in frames:
    busy = sum(clip(s, e, a, b) for _, s, e, _ in B)
    longest = max([clip(s, e, a, b) for _, s, e, _ in B] + [0])
    # idle split: gaps between batches inside the frame; a gap whose next batch was received
    # after the gap began = the title had not sent it yet.
    idle_title = idle_q = 0
    inb = [x for x in B if x[2] > a and x[1] < b]
    for k in range(1, len(inb)):
        ge, ns, nr = inb[k-1][2], inb[k][1], inb[k][0]
        g = clip(ge, ns, a, b)
        if nr > ge: idle_title += g
        else: idle_q += g
    nb = len(inb)
    rows.append((b - a, busy, idle_title, idle_q, longest, nb))
med = st.median(r[0] for r in rows)
ft = sorted(r[0] for r in rows)
pc = lambda q: ft[min(len(ft) - 1, int(q * len(ft)))] / 1e6
print(f"frame times over {len(ft)} frames: p50 {pc(.5):.1f} ms, p90 {pc(.9):.1f} ms, p99 {pc(.99):.1f} ms, max {ft[-1]/1e6:.1f} ms")
slow = [r for r in rows if r[0] > 1.5 * med]; fast = [r for r in rows if r[0] <= 1.5 * med]
def show(name, rs):
    if not rs: return
    m = lambda i: st.mean(r[i] for r in rs) / 1e6
    print(f"{name:5} {len(rs):4} frames: frame {m(0):6.1f} ms | renderer busy {m(1):6.1f} | idle, title not sending {m(2):6.1f} | idle with work queued {m(3):5.1f} | longest batch {m(4):6.1f} | batches {st.mean(r[5] for r in rs):5.0f}")
print(f"median frame {med/1e6:.1f} ms; slow = above {1.5*med/1e6:.0f} ms")
show("fast", fast); show("slow", slow)
# the slowest few
for r in sorted(rows, key=lambda r: -r[0])[:6]:
    print(f"  frame {r[0]/1e6:6.1f}: busy {r[1]/1e6:6.1f} idle-title {r[2]/1e6:6.1f} idle-queued {r[3]/1e6:5.1f} longest batch {r[4]/1e6:6.1f}")
