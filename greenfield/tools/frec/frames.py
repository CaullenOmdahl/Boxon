#!/usr/bin/env python3
"""frames.py <run-dir> [from_s to_s] [-m min_ms] [-n N] [-l labels] [--no-perf]: the frame flight recorder's reader (AGENTS.md
rule 33 catalog: tools.md "Frame flight recorder"). Grown from <scratch>/spikes/frames.py (stream-spikes).

A frame = the stretch between two renderer 'present' events of the lat trace (the title's Present calls as vkback
handles them); world clock from autorun.txt 'in the world at'. For every frame in the window it puts together:
  - from the lat trace: renderer busy (bstart..bend), renderer idle waiting for the title (bend .. next recv), idle
    waiting for the list stage, GPU busy (gpu..gpuend on the CPU clock), and the GPU time per Execute of the frame
    (exec -> execd -> serial), compared with the same Execute position in the neighbouring frames;
  - from vkback's `frec` line (frec.rs): renderer CPU, profile labels that moved, pipelines made / translation jobs
    (other threads), title bytes, and the PE side's note (title thread wall and CPU between Presents, heap-sync us,
    DirectStorage requests/KiB);
  - from sched.txt (schedsamp.py): on-CPU and run-queue wait per thread group;
  - from perf.data (perfrun.sh, CLOCK_MONOTONIC samples): the top leaf functions per thread group in the frame.
Prints the distribution over ALL frames of the window (except frames with fresh shader work, frec pexl/xl/pipe:
exempt from the goal, counted apart), the class split of the frames over min_ms (default 33.3), and
the N (20) slowest frames with their cause class and evidence. Classes (largest share of the frame wins):
  gpu, render:<group> (pipeline, texture/stream, slots/descriptors, submit/present, other), title:<sub>
  (heap-sync, io, title-cpu, title-blocked; title-cpu from sched.txt's presenting title thread (frec ttid), the PE's
GetThreadTimes moved in 10 ms ticks under Wine)."""
import sys, os, re, time, bisect, subprocess, collections

a = sys.argv[1:]
MIN = 33.3; N = 20; PERF = True; LABELS = 25
if '-m' in a: i = a.index('-m'); MIN = float(a[i + 1]); del a[i:i + 2]
if '-n' in a: i = a.index('-n'); N = int(a[i + 1]); del a[i:i + 2]
if '--no-perf' in a: a.remove('--no-perf'); PERF = False
if '-l' in a: i = a.index('-l'); LABELS = int(a[i + 1]); del a[i:i + 2]
D = a[0]; A = float(a[1]) if len(a) > 1 else 0.0; B = float(a[2]) if len(a) > 2 else 1e9

def mono_anchor():
    """Wall minus CLOCK_MONOTONIC of the run (not of now: a reboot since the run resets the monotonic clock):
    lat.txt's last event time against the file's mtime (the writer flushes within ~a second)."""
    p_ = os.path.join(D, 'lat.txt'); last = None
    with open(p_, 'rb') as f:
        f.seek(0, 2); f.seek(max(0, f.tell() - 65536))
        for l in f.read().split(b'\n'):
            q = l.split(None, 1)
            if q and q[0].isdigit(): last = int(q[0])
    return os.stat(p_).st_mtime - last / 1e9 if last else time.time() - time.clock_gettime(time.CLOCK_MONOTONIC)


off_w = mono_anchor()
world = None
for l in open(os.path.join(D, 'autorun.txt')):
    m = re.search(r'in the world at (\d+):(\d+):(\d+)', l)
    if m:
        d = time.localtime(os.stat(os.path.join(D, 'autorun.txt')).st_mtime)
        world = (time.mktime((d.tm_year, d.tm_mon, d.tm_mday, int(m[1]), int(m[2]), int(m[3]), 0, 0, -1)) - off_w) * 1e9
        break

# --- lat trace -----------------------------------------------------------------------------------------------
ev = []; slow = []; period = 10000; labels = {}; frec = {}; frec_t = {}
for l in open(os.path.join(D, 'lat.txt'), errors='replace'):
    p = l.split(None, 3)
    if len(p) < 3: continue
    k = p[1]
    if k == 'slowbatch': slow.append((int(p[0]), l.split(' ', 2)[2].strip())); continue
    if k == 'frlabel': labels[int(p[2])] = p[3].strip() if len(p) > 3 else ''; continue
    if k == 'frec':
        body = l.split(' ', 2)[2]
        head, _, prof = body.partition('|')
        h = head.split(); n = int(h[0]); kv = {}
        for x in h[1:]:
            kk, _, vv = x.partition('=')
            kv['gpuprof' if kk == 'prof' else kk] = int(vv)
        pr = []
        for x in prof.split():
            q = x.split(':')   # id:us:count[:own_us] (own: without inner labels; older runs have none)
            pr.append((int(q[0]), int(q[1]), int(q[2]), int(q[3]) if len(q) > 3 else None))
        kv['prof'] = pr; frec[n] = kv; frec_t[n] = int(p[0]); continue
    if len(p) == 4 and p[0].isdigit() and p[2].isdigit() and p[3].strip().isdigit():
        ev.append((int(p[0]), k, int(p[2]), int(p[3])))
        if k == 'period_ps': period = int(p[2])
ev.sort(key=lambda e: e[0])
# Remap steps (maporder.rs): rmhand (renderer reached it) -> rmrel (released on the submission thread) ->
# rmtake (the remapper took it) -> rmdone (mapped, reported with the remapper's next call; covers every seq <= a).
rm = collections.defaultdict(dict); rmdone = []
for t, k, x, y in ev:
    if k in ('rmhand', 'rmrel', 'rmtake'): rm[x].setdefault(k, t)
    elif k == 'rmdone': rmdone.append((x, t))
if rm:
    rmdone.sort(); dn = [d for d, _ in rmdone]
    for seq, st in rm.items():
        i = bisect.bisect_left(dn, seq)
        if i < len(dn): st['rmdone'] = rmdone[i][1]
if world is None: world = ev[0][0]
ns = period / 1000.0
pres = [(e[0], e[2]) for e in ev if e[1] == 'present']
qpres = [e[0] for e in ev if e[1] == 'qpresent']
busy = []; wait_t = []; wait_s = []; recvb = []
g0 = {}; g1 = {}; reached = []; execs = []   # execs: (t, serial) per execd
bs = None; be = None; pend = None; inb = False
for t, k, x, y in ev:
    if k == 'bstart':
        if be is not None and not inb:
            if pend is not None:
                wait_t.append((be, max(be, pend))); wait_s.append((max(be, pend), t))
            else:
                wait_s.append((be, t))
        bs = t; inb = True; pend = None
    elif k == 'bend':
        if bs is not None: busy.append((bs, t))
        be = t; inb = False; pend = None
    elif k == 'recv':
        recvb.append((t, x))
        if not inb and pend is None: pend = t
    elif k == 'gpu': g0[x] = y * ns
    elif k == 'gpuend': g1[x] = y * ns
    elif k == 'reached': reached.append((t, x))
    elif k == 'execd': execs.append((t, y))
off = min((t - g1[s]) for t, s in reached if s in g1) if reached else 0
gpu = sorted((g0[s] + off, g1[s] + off) for s in g0 if s in g1)


def union_in(iv, lo, hi):
    tot = 0; cur = lo
    for s, e in iv:
        s = max(s, cur, lo); e = min(e, hi)
        if e > s: tot += e - s; cur = e
    return tot


busy.sort(); wait_t.sort(); wait_s.sort()
bst = [s for s, _ in busy]; wtt = [s for s, _ in wait_t]; wss = [s for s, _ in wait_s]; gst = [s for s, _ in gpu]
rt = [t for t, _ in recvb]; ext = [t for t, _ in execs]


def part(iv, st, lo, hi):
    i = max(0, bisect.bisect_left(st, lo) - 2); j = bisect.bisect_right(st, hi)
    return union_in(iv[i:j], lo, hi)


def exec_gpu(lo, hi):
    """GPU ms of each Execute handed over in [lo, hi), by position (the serial's own span; merged serials count once)."""
    out = []; seen = set()
    for t, s in execs[bisect.bisect_left(ext, lo):bisect.bisect_left(ext, hi)]:
        if s in seen or s not in g0 or s not in g1: out.append(0.0); continue
        seen.add(s); out.append((g1[s] - g0[s]) / 1e6)
    return out


# --- profile label groups ------------------------------------------------------------------------------------
GROUPS = [('pipeline', r'pipeline|warm|translat|shader'),
          ('texture/stream', r'img:|fill|tex:|upload|refill|fresh memory|remap|detile|image|sweep|let go'),
          ('slots/descriptors', r'slot|write_view|descriptor|view table|holds'),
          ('submit/present', r'submit|present|window show|acquire'),
          ]


TOTALS = ('live: all events', 'live: call ', 'present: total', 'live: run_list (total)')


def group(lbl, own):
    """The label's group, None if it does not count. With own times every label counts its
    own share and the groups add up to the renderer's timed work; without them only leaf-ish labels count and
    nested "of which" labels are still counted twice (old runs)."""
    if lbl.startswith('aside:') or lbl.startswith('gpu:') or 'count only' in lbl: return None
    if not own and lbl.startswith(TOTALS): return None
    if own and lbl.startswith(TOTALS): return 'other'   # their own time: work between the labels inside them
    for g, pat in GROUPS:
        if re.search(pat, lbl): return g
    return 'other'


# --- per-thread CPU (sched.txt) --------------------------------------------------------------------------------
comm = {}; sched = []
sp = os.path.join(D, 'sched.txt')
if os.path.exists(sp):
    for l in open(sp):
        p = l.split()
        if p[0] == 'C': q = l.rstrip('\n').split(' ', 2); comm[p[1]] = q[2] if len(q) > 2 else '?'
        elif p[0] == 'S': sched.append((int(p[1]), p[2:]))
sch_t = [s for s, _ in sched]


def tgroup(c):
    return re.sub(r'[-_. ]?\d+$', '', c).strip() or c


def sched_in(lo, hi, per_tid=False):
    agg = collections.defaultdict(lambda: [0.0, 0.0, 0])
    if per_tid:   # on-CPU ms per thread: tid -> (group, ms)
        out = collections.defaultdict(float)
        for t, parts in sched[bisect.bisect_right(sch_t, lo):bisect.bisect_right(sch_t, hi) + 1]:
            for q in parts:
                tid, c, _ = q.split(':'); out[tid] += int(c) / 1000
        return {tid: (tgroup(comm.get(tid, tid)), ms) for tid, ms in out.items()}
    for t, parts in sched[bisect.bisect_right(sch_t, lo):bisect.bisect_right(sch_t, hi) + 1]:
        for q in parts:
            tid, c, wq = q.split(':'); gname = tgroup(comm.get(tid, tid))
            v = agg[gname]; v[0] += int(c) / 1000; v[1] += int(wq) / 1000
    return agg



def title_cpu(lo, hi, tid=None):
    """On-CPU ms of the title's presenting thread in [lo, hi] (frec `ttid`), else of the busiest
    title thread (they share the name title-main; old runs), None without sched.txt."""
    if not sched: return None
    per = sched_in(lo, hi, True)
    if tid: return per.get(str(tid), ('', 0.0))[1]
    return max((ms for g, ms in per.values() if g == 'title-main'), default=0.0)


# --- frames ---------------------------------------------------------------------------------------------------
frames = []
for i in range(1, len(pres)):
    lo, hi = pres[i - 1][0], pres[i][0]; n = pres[i][1]; w = (hi - world) / 1e9
    if not (A <= w < B): continue
    f = (hi - lo) / 1e6
    r = part(busy, bst, lo, hi) / 1e6; tw = part(wait_t, wtt, lo, hi) / 1e6; sw = part(wait_s, wss, lo, hi) / 1e6
    g = part(gpu, gst, lo, hi) / 1e6
    nb = sum(x for _, x in recvb[bisect.bisect_left(rt, lo):bisect.bisect_right(rt, hi)])
    # The frec line of present n is written in the present step of n (after the 'present' event): it covers
    # the stretch since present n-1's step, which is this frame shifted by one present step.
    fr = frec.get(n, {})
    grp = collections.Counter()
    for li, us, c, own in fr.get('prof', []):
        gname = group(labels.get(li, '?'), own is not None)
        if gname: grp[gname] += (us if own is None else own) / 1000
    frames.append(dict(n=n, w=w, f=f, r=r, tw=tw, sw=sw, g=g, nb=nb, lo=lo, hi=hi, fr=fr, grp=grp))


def classify(x):
    f = x['f']; fr = x['fr']
    cand = {'gpu': x['g'] if x['g'] >= 0.85 * f else x['g'] * 0.5}
    tot = sum(x['grp'].values()) or 1
    for gname, ms in x['grp'].items():
        cand['render:' + gname] = x['r'] * ms / tot
    if not x['grp']:
        cand['render:?'] = x['r']
    tw = x['tw']
    if tw > 0:
        hs = fr.get('hsyncus', 0) / 1000; tf = max(fr.get('tframeus', 0) / 1000, 1e-3); tc = title_cpu(x['lo'], x['hi'], fr.get('ttid')) or 0.0
        io = fr.get('dskb', 0)
        sub = 'heap-sync' if hs >= 0.3 * tw else 'title-cpu' if tc >= 0.7 * tw else 'io' if io > 4096 else 'title-blocked'
        cand['title:' + sub] = tw
    return max(cand.items(), key=lambda z: z[1])


for x in frames:
    x['cls'], _ = classify(x)
# Frames with fresh shader work (user rule, 2026-11-29: a one-time cost, exempt from the 30 fps goal): translations
# that missed the PE side's cache (frec `pexl`), vkback translations (`xl`: store misses) and pipelines made in the
# frame (`pipe`: not made by the store's warm-up). Reported apart, left out of the distribution, the classes and the
# ranking. With a warmed cache any of them during steady runs is a precompilation gap (a finding).
fresh = lambda x: x['fr'].get('pexl', 0) or x['fr'].get('xl', 0) or x['fr'].get('pipe', 0)
ovlf = [x for x in frames if fresh(x)]
frames = [x for x in frames if not fresh(x)]

# --- perf samples ---------------------------------------------------------------------------------------------
samples = []   # (t_ns, comm, leaf, first known caller)
# Code perf cannot name: our PE (boxon.exe, symbols from its PDB next to the run's copy or the build's) and the
# title's code (the largest anonymous executable mapping: the loader maps the title image anonymously).
pe_rng = None; title_rng = None
p_ = os.path.join(D, 'maps.txt')
if os.path.exists(p_):
    best = 0
    for l in open(p_):
        q = l.split()
        lo_, hi_ = (int(v, 16) for v in q[0].split('-'))
        if len(q) >= 6 and q[5].endswith('/boxon.exe') and pe_rng is None:
            try:
                import struct
                h = open(os.path.join(D, 'boxon.exe'), 'rb').read(4096); o_ = struct.unpack_from('<I', h, 0x3c)[0]
                pe_rng = (lo_, lo_ + struct.unpack_from('<I', h, o_ + 24 + 56)[0])
            except (OSError, struct.error):
                pass
        elif len(q) == 5 and q[1] == 'r-xp' and hi_ - lo_ > best:
            best = hi_ - lo_; title_rng = (lo_, hi_)


def name_ip(ip, sym, dso):
    if sym and sym != '[unknown]': return sym.split('+')[0] + (' (' + os.path.basename(dso) + ')' if dso else '')
    try: v = int(ip, 16)
    except ValueError: return '?'
    if pe_rng and pe_rng[0] <= v < pe_rng[1]: return f'@{v:x}'   # named below from the PDB
    if title_rng and title_rng[0] <= v < title_rng[1]: return f'[title +{(v - title_rng[0]) >> 12:x}xxx]'
    return f'[unknown {os.path.basename(dso) if dso else "anon"} {v >> 16:x}xxxx]'


def pe_names(addrs):
    """boxon.exe addresses -> function names (llvm-symbolizer reads the PDB beside the exe)."""
    exe = os.path.join(D, 'boxon.exe')
    if not os.path.exists(exe[:-4] + '.pdb'):
        alt = os.environ.get('FREC_PDB_DIR', '')
        if os.path.exists(os.path.join(alt, 'boxon.pdb')) and os.path.getsize(os.path.join(alt, 'boxon.exe')) == os.path.getsize(exe):
            exe = os.path.join(alt, 'boxon.exe')
    try:
        r = subprocess.run(['llvm-symbolizer', '--obj=' + exe, '--no-inlines', '--functions=short'], input='\n'.join(f'0x{a:x}' for a in addrs),
                           capture_output=True, text=True, timeout=600).stdout.split('\n\n')
    except (OSError, subprocess.SubprocessError):
        return {}
    return {a: (r[i].split('\n')[0] if i < len(r) and not r[i].startswith('??') else f'[boxon.exe {a:x}]') + ' (boxon.exe)' for i, a in enumerate(addrs)}


pd = os.path.join(D, 'perf.data'); cache = os.path.join(D, 'perf.leaf.txt')
HZ = 500   # perfrun.sh writes its rate into perfrun.hz (default 500)
if os.path.exists(os.path.join(D, 'perfrun.hz')): HZ = int(open(os.path.join(D, 'perfrun.hz')).read().split()[0])
if PERF and os.path.exists(pd):
    if not os.path.exists(cache) or os.path.getmtime(cache) < os.path.getmtime(pd):
        # PERF_PKG: a user-space perf package (<dir>/root/usr/bin/perf); default: perf from PATH.
        PK = os.environ.get('PERF_PKG', '')
        env = dict(os.environ, LD_LIBRARY_PATH=PK + '/root/usr/lib') if PK else dict(os.environ)
        with open(cache + '.new', 'w') as o:
            pr = subprocess.Popen([(PK + '/root/usr/bin/perf') if PK else 'perf', 'script', '-i', pd, '-F', 'comm,tid,time,ip,sym,dso', '--ns'],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, text=True, errors='replace')
            cur = None; chain = []
            def flush():
                if cur:
                    leaf = chain[0] if chain else '?'
                    known = next((c for c in chain if not c.startswith(('[unknown', '[title'))), '-')
                    o.write(f'{cur[0]}\t{cur[1]}\t{leaf}\t{known}\n')
            for l in pr.stdout:
                if not l.strip():
                    continue
                if not l[0].isspace():
                    flush(); chain = []
                    m = re.match(r'\s*(.+?)\s+(\d+)\s+(\d+)\.(\d+):', l)
                    cur = (int(m[3]) * 10**9 + int(m[4].ljust(9, '0')[:9]), m[1]) if m else None
                else:
                    m = re.match(r'\s*([0-9a-f]+)\s+(.*?)\s+\((.*)\)\s*$', l)
                    if m: chain.append(name_ip(m[1], m[2], m[3]))
            flush(); pr.wait()
        os.replace(cache + '.new', cache)
    for l in open(cache, errors='replace'):
        q = l.rstrip('\n').split('\t')
        if len(q) == 4: samples.append((int(q[0]), q[1], q[2], q[3]))
    pes = sorted({int(z[1:], 16) for _, _, lf, kn in samples for z in (lf, kn) if z.startswith('@')})
    if pes:
        nm = pe_names(pes)
        fix = lambda z: nm.get(int(z[1:], 16), z) if z.startswith('@') else z
        samples = [(t, c, fix(lf), fix(kn)) for t, c, lf, kn in samples]
    samples.sort()
smp_t = [s[0] for s in samples]

# --- report ---------------------------------------------------------------------------------------------------
fs = sorted(x['f'] for x in frames)
if not fs: sys.exit('no frames in the window')
pc = lambda q: fs[min(len(fs) - 1, int(q * len(fs)))]
over = [x for x in frames if x['f'] > MIN]
print(f'{len(fs)} frames, world {A:.0f}..{min(B, frames[-1]["w"]):.0f} s: mean {sum(fs)/len(fs):.1f} ms ({1000*len(fs)/sum(fs):.2f} fps), '
      f'p50 {pc(.5):.1f} p90 {pc(.9):.1f} p99 {pc(.99):.1f} max {fs[-1]:.1f}; over {MIN:g} ms: {len(over)} frames '
      f'({100*len(over)/len(fs):.1f} %), {sum(x["f"]-MIN for x in over):.0f} ms above the line')
mean = lambda k, fr_: sum(y[k] for y in fr_) / max(1, len(fr_))
print(f'per frame (mean): renderer busy {mean("r", frames):.1f}, title wait {mean("tw", frames):.1f}, GPU busy {mean("g", frames):.1f} ms; '
      f'the last 240 frames: frame {mean("f", frames[-240:]):.1f}, renderer {mean("r", frames[-240:]):.1f}, GPU {mean("g", frames[-240:]):.1f} ms')
for lo_ms in (100, 50):
    big = [x for x in frames if x['f'] >= lo_ms]; cb = collections.Counter()
    for x in big: cb[x['cls']] += x['f'] - MIN
    print(f'frames >= {lo_ms} ms: {len(big)}, ms above the line by class: ' + ', '.join(f'{k} {v:.0f}' for k, v in cb.most_common()))
sm = lambda k: sum(x['fr'].get(k, 0) for x in ovlf)
print(f'frames with fresh shader work (exempt, not counted above): {len(ovlf)}, {sum(x["f"] for x in ovlf):.0f} ms, '
      f'{sum(1 for x in ovlf if x["f"] > MIN)} over {MIN:g} ms; PE cache misses {sm("pexl")}, vkback translations {sm("xl")}, '
      f'pipelines made {sm("pipe")}' + (f'; world {ovlf[0]["w"]:.1f}..{ovlf[-1]["w"]:.1f} s' if ovlf else ''))
qs = sorted((b - a_) / 1e6 for a_, b in zip(qpres, qpres[1:]) if A <= (b - world) / 1e9 < B)
if qs: print(f'display side (qpresent): {len(qs)} shown, p50 {qs[len(qs)//2]:.1f} p90 {qs[int(.9*len(qs))]:.1f} p99 {qs[int(.99*len(qs))]:.1f} max {qs[-1]:.1f} ms')
cl = collections.defaultdict(lambda: [0, 0.0])
for x in over: cl[x['cls']][0] += 1; cl[x['cls']][1] += x['f'] - MIN
print(f'classes of the frames over {MIN:g} ms (frames, ms above the line): ' + ', '.join(f'{k} {v[0]} ({v[1]:.0f})' for k, v in sorted(cl.items(), key=lambda z: -z[1][1])))
# Where the slow frames' renderer time went, by label (own time; total for labels without one), over all frames
# over the line: the ranking of renderer causes across the run, not only the N worst.
agg = collections.defaultdict(lambda: [0.0, 0, 0.0])
for x in over:
    for li, us, c, own in x['fr'].get('prof', []):
        lb = labels.get(li, '?')
        if lb.startswith(('aside:', 'gpu:')) or 'count only' in lb: continue
        a_ = agg[lb]; a_[0] += (us if own is None else own) / 1000; a_[1] += 1; a_[2] += us / 1000
if agg:
    print(f'renderer labels in the frames over {MIN:g} ms (own ms, frames, total ms):')
    for lb, (o, n, t) in sorted(agg.items(), key=lambda z: -z[1][0])[:LABELS]:
        print(f'   {o:9.0f} {n:5d} {t:9.0f}  {lb}')
if rm:
    steps = (('rmhand', 'rmrel', 'reached -> released (submission thread)'), ('rmrel', 'rmtake', 'released -> taken (remapper)'),
             ('rmtake', 'rmdone', 'taken -> done (mapping work)'))
    full = [st for st in rm.values() if all(k in st for k in ('rmhand', 'rmrel', 'rmtake', 'rmdone'))]
    print(f'remap steps over {len(full)} remaps (ms: p50 / p90 / p99 / max / sum):')
    for a_, b_, what in steps:
        v = sorted((st[b_] - st[a_]) / 1e6 for st in full)
        if v: print(f'   {what:42s} {v[len(v)//2]:7.2f} {v[int(.9*len(v))]:7.2f} {v[int(.99*len(v))]:7.2f} {v[-1]:7.2f} {sum(v):9.0f}')
slt = [s for s, _ in slow]
for x in sorted(frames, key=lambda x: -x['f'])[:N]:
    fr = x['fr']
    print(f"\n== present {x['n']} world {x['w']:7.2f} s  {x['f']:6.1f} ms [{x['cls']}]{' (gpuprof frame)' if fr.get('gpuprof') else ''}: "
          f"renderer busy {x['r']:.1f} (cpu {fr.get('rcpu', 0)/1000:.1f}), title wait {x['tw']:.1f}, stage {x['sw']:.1f}, GPU {x['g']:.1f}, title {x['nb']/1e6:.2f} MB")
    tc = title_cpu(x['lo'], x['hi'], fr.get('ttid'))
    pe = [f"{k} {fr[k]/1000:.1f} ms" for k in ('tframeus', 'hsyncus') if k in fr] + ([f"{'presenting' if fr.get('ttid') else 'busiest'} title thread on CPU {tc:.1f} ms"] if tc is not None else []) + [f"{k} {fr[k]}" for k in ('dsreq', 'dskb') if k in fr] + [f"{k} {fr[k]/1000:.1f} ms" for k in ('mapus', 'maplockus', 'mapwrus', 'remapus', 'dsus') if fr.get(k)]
    oth = [f"{k} {fr[k]}" for k in ('pipe', 'pipeus', 'xl', 'xlus') if k in fr]
    if pe or oth: print('   title/PE: ' + ', '.join(pe) + ('  | jobs: ' + ', '.join(oth) if oth else ''))
    if x['grp']: print('   renderer groups: ' + ', '.join(f'{k} {v:.1f}' for k, v in x['grp'].most_common()))
    top = sorted(fr.get('prof', []), key=lambda z: -z[1])[:6]
    if top: print('   labels: ' + ' | '.join(f"{labels.get(i_, i_)} {us/1000:.1f} ms/{c}" + (f" (own {own/1000:.1f})" if own is not None else '') for i_, us, c, own in top if us >= 300))
    eg = exec_gpu(x['lo'], x['hi'])
    if eg:
        j = frames.index(x); nb_ = [exec_gpu(y['lo'], y['hi']) for y in frames[max(0, j - 6):j] + frames[j + 1:j + 7]]
        rows = []
        for pos, ms in sorted(enumerate(eg), key=lambda z: -z[1])[:4]:
            ref = sorted(v[pos] for v in nb_ if len(v) > pos)
            rows.append(f'#{pos} {ms:.1f}' + (f' (nbr {ref[len(ref)//2]:.1f})' if ref else ''))
        print(f'   GPU by Execute ({len(eg)} Executes): ' + ', '.join(rows))
    i = bisect.bisect_left(slt, x['lo'])
    while i < len(slt) and slt[i] <= x['hi'] + 2e6:
        print(f'   slowbatch {slow[i][1][:300]}'); i += 1
    if sched:
        ag = sched_in(x['lo'], x['hi'])
        tops = sorted(ag.items(), key=lambda z: -z[1][0])[:8]
        print('   CPU on/wait ms: ' + ', '.join(f'{k} {v[0]:.0f}/{v[1]:.0f}' for k, v in tops))
    if samples:
        ag = sched_in(x['lo'], x['hi']) if sched else {}
        j0 = bisect.bisect_left(smp_t, x['lo']); j1 = bisect.bisect_right(smp_t, x['hi'])
        by = collections.defaultdict(collections.Counter)
        for _, c, leaf, known in samples[j0:j1]:
            by[tgroup(c)][leaf if not leaf.startswith(('[unknown', '[title')) or known == '-' else f'{leaf} < {known}'] += 1
        for c, cnt in sorted(by.items(), key=lambda z: -sum(z[1].values()))[:4]:
            ns_ = sum(cnt.values()); on = ag.get(c, [None])[0] if sched else None
            # perf samples user space only (perf_event_paranoid 2): on-CPU time perf did not see is kernel time.
            kern = f', user {ns_ * 1000 / HZ:.0f} of {on:.0f} ms on CPU' if on else ''
            print(f'   perf {c} ({ns_} samples{kern}): ' + '; '.join(f'{k[:90]} {v}' for k, v in cnt.most_common(4)))
