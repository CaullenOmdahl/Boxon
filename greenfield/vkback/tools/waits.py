#!/usr/bin/env python3
"""waits.py <run-dir>: vkback's pipeline waits ('wait: pipeline being made') and warm-up counts
in the profile lines of the first 60 world seconds (world start from autorun.txt + presents.txt)."""
import sys, re, datetime
D = sys.argv[1]
t0 = re.search(r"(\d\d:\d\d:\d\d)", open(f"{D}/autorun.txt").read()).group(1)
day = datetime.date.today()
w = int(datetime.datetime.combine(day, datetime.time.fromisoformat(t0)).timestamp())
pres = [tuple(map(int, l.split())) for l in open(f"{D}/presents.txt") if len(l.split()) == 2]
p0 = next((p for t, p in pres if t >= w), None)
p1 = next((p for t, p in pres if t >= w + 60), pres[-1][1])
tot = {}
cur = None
for line in open(f"{D}/vk.log", errors="replace"):
    m = re.search(r"presents (\d+)", line)
    if m and line.startswith("vkback live:"):
        cur = int(m.group(1))
    if "profile since the last line" in line and cur is not None and p0 is not None and p0 <= cur <= p1:
        for k, ms, n in re.findall(r"((?:wait: pipeline being made[^;]*?|warm: [^;]*?)) (\d+) ms/(\d+)", line):
            a = tot.setdefault(k.strip(), [0, 0]); a[0] += int(ms); a[1] += int(n)
print(f"world presents {p0}..{p1}")
for k, (ms, n) in sorted(tot.items()):
    print(f"  {k}: {ms} ms in {n}")
