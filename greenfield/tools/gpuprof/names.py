#!/usr/bin/env python3
"""names.py [out.tsv]: shader hash -> entry name (the title's function name embedded in each console container,
e.g. MSNC_VS_TransformSkin_eb34a03f_Wrapped), for every container in the shader store. Read-only."""
import re, sqlite3, sys, os
db = sqlite3.connect(f"file:{os.path.expanduser('~/.local/share/boxon/shader-store/source.sqlite')}?mode=ro", uri=True)
pat = re.compile(rb'([A-Za-z][A-Za-z0-9_]{3,120}_[0-9a-f]{8}(?:_Wrapped)?)\x00')
out = open(sys.argv[1] if len(sys.argv) > 1 else '/dev/stdout', 'w')
n = miss = 0
for stage, h, code in db.execute("select stage, hash, code from container_code"):
    m = pat.search(code)
    if m: name = m.group(1).decode()
    else:  # the title's BVH builder (XboxBvhBuilder) has no entry name, only its .pdb path
        p = re.search(rb'[\\/]([A-Za-z0-9_]+)\.pdb', code)
        name = f"BVH_{p.group(1).decode()}" if p else '?'
    miss += name == "?"
    n += 1
    out.write(f"{stage}\t{h}\t{name}\n")
print(f"{n} containers, {miss} without a name", file=sys.stderr)
