#!/usr/bin/env python3
"""Turns frame-textures --dump output (index.tsv + .raw, mip 0 layer 0) into PNGs.
usage: raw2png.py DIR   (python3 -I recommended)"""
import struct, sys, io, os
import numpy as np
from PIL import Image

BC = {71: "BC1", 72: "BC1", 77: "BC3", 78: "BC3", 80: "BC4", 83: "BC5", 95: "BC6", 98: "BC7", 99: "BC7", 74: "BC2"}

def dds(fmt, w, h, data):
    # DX10 DDS header
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000
    hdr = b"DDS " + struct.pack("<7I", 124, flags, h, w, len(data), 0, 1) + b"\0" * 44
    hdr += struct.pack("<II4sIIIII", 32, 4, b"DX10", 0, 0, 0, 0, 0)
    hdr += struct.pack("<5I", 0x1000, 0, 0, 0, 0)
    hdr += struct.pack("<5I", fmt, 3, 0, 1, 0)
    return hdr + data

def tone(a):
    a = np.nan_to_num(a.astype(np.float32))
    return a

def to_img(fmt, w, h, raw):
    n = w * h
    fmt = {72: 71, 78: 77, 75: 74}.get(fmt, fmt)
    if fmt in BC:
        im = Image.open(io.BytesIO(dds(fmt, w, h, raw))).convert("RGBA" if fmt != 83 else "RGB")
        if fmt == 83:  # BC5 normal map: show reconstructed normal
            a = np.asarray(im).astype(np.float32) / 255 * 2 - 1
            z = np.sqrt(np.clip(1 - a[..., 0] ** 2 - a[..., 1] ** 2, 0, 1))
            return Image.fromarray((np.dstack([a[..., 0], a[..., 1], z]) * 0.5 + 0.5).clip(0, 1).__mul__(255).astype(np.uint8))
        return im
    if fmt in (28, 29):
        return Image.frombuffer("RGBA", (w, h), raw, "raw", "RGBA", 0, 1)
    if fmt == 87 or fmt == 91:
        return Image.frombuffer("RGBA", (w, h), raw, "raw", "BGRA", 0, 1)
    if fmt in (61, 65, 62):
        a = np.frombuffer(raw, np.uint8, n).reshape(h, w)
        if fmt == 62: a = (a.astype(np.float32) / max(1, a.max()) * 255).astype(np.uint8)
        return Image.fromarray(a)
    if fmt == 49:
        a = np.frombuffer(raw, np.uint8, 2 * n).reshape(h, w, 2)
        return Image.fromarray(np.dstack([a, np.zeros((h, w, 1), np.uint8)]))
    if fmt == 24:
        v = np.frombuffer(raw, np.uint32, n).reshape(h, w)
        return Image.fromarray(np.dstack([(v & 1023) >> 2, ((v >> 10) & 1023) >> 2, ((v >> 20) & 1023) >> 2]).astype(np.uint8))
    if fmt in (54, 53):
        a = tone(np.frombuffer(raw, np.float16, n).reshape(h, w))
        return norm(a)
    if fmt in (56, 57):
        a = np.frombuffer(raw, np.uint16, n).reshape(h, w).astype(np.float32)
        return norm(a)
    if fmt in (41, 39, 42):
        a = np.frombuffer(raw, np.float32 if fmt != 42 else np.uint32, n).reshape(h, w)
        return norm(tone(a))
    if fmt in (10, 9):
        a = tone(np.frombuffer(raw, np.float16, 4 * n).reshape(h, w, 4))[..., :3]
        return norm(a)
    if fmt == 2:
        a = tone(np.frombuffer(raw, np.float32, 4 * n).reshape(h, w, 4))[..., :3]
        return norm(a)
    if fmt == 34:
        a = tone(np.frombuffer(raw, np.float16, 2 * n).reshape(h, w, 2))
        return norm(np.dstack([a, np.zeros((h, w, 1), np.float32)]))
    if fmt == 26:  # R11G11B10_FLOAT
        v = np.frombuffer(raw, np.uint32, n).reshape(h, w)
        def f(bits, mant):
            e = (bits >> mant).astype(np.int32); m = (bits & ((1 << mant) - 1)).astype(np.float32)
            return np.where(e == 0, m / (1 << mant) * 2.0 ** -14, (1 + m / (1 << mant)) * 2.0 ** (e - 15))
        return norm(np.dstack([f(v & 0x7ff, 6), f((v >> 11) & 0x7ff, 6), f((v >> 22) & 0x3ff, 5)]))
    if fmt == 67:  # E5B9G9R9
        v = np.frombuffer(raw, np.uint32, n).reshape(h, w)
        e = ((v >> 27) & 31).astype(np.int32) - 15 - 9
        s = 2.0 ** e
        return norm(np.dstack([(v & 511) * s, ((v >> 9) & 511) * s, ((v >> 18) & 511) * s]).astype(np.float32))
    return None

def norm(a):
    a = np.asarray(a, np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    if hi <= lo: hi = lo + 1
    a = ((a - lo) / (hi - lo)).clip(0, 1)
    if a.ndim == 3 and a.shape[2] == 3:
        return Image.fromarray((a * 255).astype(np.uint8))
    return Image.fromarray((a * 255).astype(np.uint8))

d = sys.argv[1]
for line in open(os.path.join(d, "index.tsv")):
    f, w, h, fmt, rb, src, mips = line.rstrip("\n").split("\t")[:7]
    w, h, fmt = int(w), int(h), int(fmt)
    raw = open(os.path.join(d, f), "rb").read()
    try:
        im = to_img(fmt, w, h, raw)
    except Exception as e:
        print("FAIL", f, e); continue
    if im is None:
        print("skip (no converter)", f, fmt); continue
    if max(im.size) > 1024: im.thumbnail((1024, 1024))
    out = os.path.join(d, f.replace(".raw", ".png"))
    im.save(out)
    print("png", out)
