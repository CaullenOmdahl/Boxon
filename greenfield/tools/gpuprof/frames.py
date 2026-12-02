"""The profiled frames of a run (gpuprof.rs `gpuprof op/pipe/passdesc/class` lines in <run>/vk.log), shared by
attr.py and ../xlcost/rank.py. Each frame: {'head', 'ops': [(index, kind, list, pass, pipe, us)], 'pipe': {pipe:
[(stage, hash)]}, 'pass': {pass: description}, 'classes': [...]}; frames without ops are left out."""
import os, re

def load_frames(run):
    frames = []; cur = None
    ansi = re.compile(r'\x1b\[[0-9;]*m')
    for l in open(os.path.join(run, 'vk.log'), errors='replace'):
        l = ansi.sub('', l)
        i = l.find('gpuprof')
        if i < 0: continue
        l = l[i:].rstrip()
        if l.startswith('gpuprof: '):
            cur = {'ops': [], 'pipe': {}, 'pass': {}, 'head': l}; frames.append(cur)
        elif cur is None: continue
        elif l.startswith('gpuprof op '):
            _, _, i, kind, lst, ps, pipe, us = l.split()
            cur['ops'].append((int(i), kind, int(lst), int(ps), pipe, float(us)))
        elif l.startswith('gpuprof pipe '):
            p = l.split()
            cur['pipe'][p[2]] = [tuple(x.split(':', 1)) for x in p[3:]]
        elif l.startswith('gpuprof passdesc '):
            p = l.split(None, 4)
            cur['pass'][int(p[2])] = p[4] if len(p) > 4 else '?'
        elif l.startswith('gpuprof class '):
            cur.setdefault('classes', []).append(l)
    return [f for f in frames if f['ops']]
