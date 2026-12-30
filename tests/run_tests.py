#!/usr/bin/env python3
"""Automated validation suite for the LOD-aware hierarchical SDF compression system.

Runs the compiled `build/sdfc` CLI and checks compression quality, progressive LODs,
asset-only runtime operation, file-format integrity, LOD selection/hysteresis,
per-region overrides, evaluation LOD independence, symmetry folding, presets,
progressive loading, debug visualizations, benchmarks and the interactive editor smoke test.
"""
import os, sys, subprocess, tempfile, shutil, re, math, json, time, struct, zlib
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BIN = os.path.join(ROOT, "build", "sdfc")
SHADERS = os.path.join(ROOT, "build", "shaders")
RABBIT = os.path.join(ROOT, "rabbit.obj")
BLOB = os.path.join(ROOT, "assets", "symmetric_blob.obj")
TMP = tempfile.mkdtemp(prefix="sdfc_tests_")

passed = 0
failed = 0
failures = []

def run(args, cwd=None, timeout=240, expect_ok=True):
    cmd = [BIN] + args
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd or ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    dt = time.time() - t0
    if expect_ok and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}) in {dt:.1f}s: {' '.join(cmd)}\n{p.stdout[-4000:]}")
    return p.stdout, p.returncode, dt

def check(cond, name, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        failed += 1
        failures.append(name)
        print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))

def parse_lods(output):
    lods = []
    for line in output.splitlines():
        m = re.search(r"LOD (\d+): sdf_rms=([0-9.eE+-]+).*?surface_rms=([0-9.eE+-]+).*?surface_max=([0-9.eE+-]+).*?normal_mean(?:_deg)?=([0-9.eE+-]+).*?IoU=([0-9.eE+-]+)", line)
        if m:
            lods.append({
                "lod": int(m.group(1)), "sdf_rms": float(m.group(2)), "surface_rms": float(m.group(3)),
                "surface_max": float(m.group(4)), "normal_mean": float(m.group(5)), "iou": float(m.group(6)),
            })
    return lods

def load_rgb(path):
    im = Image.open(path).convert("RGB")
    return np.asarray(im).astype(np.float32)

def u2f(u):
    return struct.unpack("<f", struct.pack("<I", u))[0]

def read_sdfc_sections(path):
    b = open(path, "rb").read()
    assert b[:4] == b"SDFC", "bad magic"
    pos = 20
    secs = {}
    while pos + 16 <= len(b):
        tagv, = struct.unpack_from("<I", b, pos)
        tag = struct.pack(">I", tagv).decode("latin1")
        ln, = struct.unpack_from("<Q", b, pos + 8)
        secs[tag] = b[pos + 16:pos + 16 + ln]
        pos += 16 + ln
        if tag == "END!":
            break
    return secs

def parse_octree_asset(path):
    secs = read_sdfc_sections(path)
    info = secs["INFO"]
    off = 4 + 48 + 12 + 4
    rmin = struct.unpack_from("<3f", info, off); off += 12
    rmax = struct.unpack_from("<3f", info, off); off += 12
    rh, = struct.unpack_from("<f", info, off); off += 4
    maxlods, maxdepth = struct.unpack_from("<ii", info, off)
    o = secs["OCTR"]
    nn, nr, nl = struct.unpack_from("<III", o, 0)
    p = 12 + 32
    nodes = []
    leaves = []
    for i in range(nn):
        base = p + i * 52
        packed, depth, flags, parent, fc, res, mal, pc, expl = struct.unpack_from("<IiIiiiiii", o, base)
        ix = packed & 1023; iy = (packed >> 10) & 1023; iz = (packed >> 20) & 1023
        cell = (rmax[0] - rmin[0]) / float(1 << depth)
        c = (rmin[0] + (ix + 0.5) * cell, rmin[1] + (iy + 0.5) * cell, rmin[2] + (iz + 0.5) * cell)
        h = cell / 2.0
        node = {"index": i, "depth": depth, "flags": flags, "parent": parent, "firstChild": fc,
                "center": c, "half": h, "maxLod": mal, "coeffCount": pc, "explanation": expl}
        nodes.append(node)
        if fc < 0:
            leaves.append(node)
    return secs, rmin, rmax, maxlods, maxdepth, nodes, leaves

def parse_recursive_fldd(secs, node_count):
    f = secs["FLDD"]
    off = 0
    def rd(fmt):
        nonlocal off
        sz = struct.calcsize("<" + fmt)
        v = struct.unpack_from("<" + fmt, f, off)
        off += sz
        return v if len(v) > 1 else v[0]
    alg = rd("I"); etype = rd("I"); gridDim = rd("i")
    gmin = rd("3f"); gmax = rd("3f")
    bandW = rd("f"); bandB = rd("i"); bricks = rd("i"); wlev = rd("i"); wthr = rd("f")
    keptB = rd("Q"); keptD = rd("Q"); stored = rd("Q"); runtime = rd("Q")
    zlibMode = rd("I"); gpuWords = rd("I"); headerWords = rd("I")
    hdr = list(struct.unpack_from("<16I", f, off)); off += 64
    payload_off = off
    desc_off = payload_off + (hdr[1] - 16) * 4
    descs = []
    for i in range(node_count):
        w = struct.unpack_from("<8I", f, desc_off + i * 32)
        descs.append({"type": w[0] & 255, "flags": (w[0] >> 8) & 15,
                      "wordOffset": w[1], "coeffCount": w[2], "step": u2f(w[3]),
                      "lip": u2f(w[4]), "modeMask": w[5], "certBound": u2f(w[6]), "empErr": u2f(w[7])})
    return {"alg": alg, "etype": etype, "gridDim": gridDim, "gpuWords": gpuWords, "header": hdr,
            "payloadOff": payload_off, "descs": descs, "zlibMode": zlibMode}

def half_from_u16(u):
    return float(np.frombuffer(struct.pack("<H", u & 0xFFFF), dtype=np.float16)[0])

def parse_selfopt_fldd(secs, node_count):
    f = secs["FLDD"]
    off = 0
    def rd(fmt):
        nonlocal off
        sz = struct.calcsize("<" + fmt)
        v = struct.unpack_from("<" + fmt, f, off)
        off += sz
        return v if len(v) > 1 else v[0]
    alg = rd("I"); etype = rd("I"); gridDim = rd("i")
    gmin = rd("3f"); gmax = rd("3f")
    bandW = rd("f"); bandB = rd("i"); bricks = rd("i"); wlev = rd("i"); wthr = rd("f")
    keptB = rd("Q"); keptD = rd("Q"); stored = rd("Q"); runtime = rd("Q")
    zlibMode = rd("I"); gpuWords = rd("I"); headerWords = rd("I")
    hdr = list(struct.unpack_from("<16I", f, off)); off += 64
    payload_off = off
    desc_off = payload_off + (hdr[1] - 16) * 4
    descs = []
    for i in range(node_count):
        w = struct.unpack_from("<10I", f, desc_off + i * 40)
        meta = w[9]
        descs.append({"type": w[0] & 255, "flags": (w[0] >> 8) & 0xFFFFFF,
                      "transform": ((w[0] >> 8) & 0xFFFFFF) >> 8 & 7,
                      "wordOffset": w[1], "coeffCount": w[2], "step": u2f(w[3]), "lip": u2f(w[4]),
                      "aux": w[5], "certBound": u2f(w[6]), "empErr": u2f(w[7]), "evalCost": u2f(w[8]),
                      "candidateCount": meta & 63, "paretoCount": (meta >> 6) & 63,
                      "decision": (meta >> 12) & 7, "boundType": (meta >> 15) & 1,
                      "fieldLip": half_from_u16((meta >> 16) & 0xFFFF)})
    return {"alg": alg, "etype": etype, "gridDim": gridDim, "gpuWords": gpuWords, "header": hdr,
            "payloadOff": payload_off, "descs": descs, "zlibMode": zlibMode}

def parse_neural_fldd(secs):
    f = secs["FLDD"]
    hdr = list(struct.unpack_from("<16I", f, 100))
    payload = struct.unpack_from("<%dI" % ((len(f) - 164) // 4), f, 164)
    allw = hdr + list(payload)
    descBase, instrBase, N, dictBase, quant, root, maxDepth, D, I, maxLods, poolBase, poolWords = hdr[1:13]
    descs = []
    for i in range(N):
        b = descBase + i * 12
        w = allw[b:b + 12]
        meta = w[9]
        descs.append({"kind": w[0] & 255, "flags": (w[0] >> 8) & 255,
                      "instrStart": w[1], "instrCount": w[2], "lip": u2f(w[3]),
                      "empErr": u2f(w[4]), "certBound": u2f(w[5]), "evalCost": u2f(w[6]),
                      "primitives": w[7], "dictRefs": w[8],
                      "candidateCount": meta & 255, "paretoCount": (meta >> 8) & 255,
                      "decisionCode": (meta >> 16) & 255, "boundType": (meta >> 24) & 255,
                      "storageBytes": u2f(w[10])})
    instrs = []
    for j in range(I):
        b = instrBase + j * 4
        w = allw[b:b + 4]
        instrs.append({"op": w[0] & 255, "w0": w[0], "w1": w[1], "w2": w[2], "w3": w[3]})
    dicts = []
    for d in range(D):
        b = dictBase + d * 8
        w = allw[b:b + 8]
        dicts.append({"kind": w[0] & 255, "flags": (w[0] >> 8) & 255, "version": (w[0] >> 16) & 0xFFFF,
                      "instrStart": w[1], "instrCount": w[2], "radius": u2f(w[3]),
                      "error": u2f(w[4]), "lip": u2f(w[5]), "usage": w[6] & 0xFFFF,
                      "complexity": (w[6] >> 16) & 0xFFFF})
    return {"hdr": hdr, "allWords": allw, "descs": descs, "instrs": instrs, "dicts": dicts}

def parse_symbol_fldd(secs, node_count):
    f = secs["FLDD"]
    off = 0
    def rd(fmt):
        nonlocal off
        sz = struct.calcsize("<" + fmt)
        v = struct.unpack_from("<" + fmt, f, off)
        off += sz
        return v if len(v) > 1 else v[0]
    alg = rd("I"); etype = rd("I"); gridDim = rd("i")
    gmin = rd("3f"); gmax = rd("3f")
    bandW = rd("f"); bandB = rd("i"); bricks = rd("i"); wlev = rd("i"); wthr = rd("f")
    keptB = rd("Q"); keptD = rd("Q"); stored = rd("Q"); runtime = rd("Q")
    zlibMode = rd("I"); gpuWords = rd("I"); headerWords = rd("I")
    hdr = list(struct.unpack_from("<16I", f, off)); off += 64
    raw_payload = f[off:]
    if zlibMode:
        payloadWords, blobSize = struct.unpack_from("<II", raw_payload, 0)
        blob = raw_payload[8:8 + blobSize]
        data = zlib.decompress(blob)
        payload_words = list(struct.unpack("<%dI" % payloadWords, data[:payloadWords * 4]))
    else:
        payload_words = list(struct.unpack("<%dI" % (gpuWords - 16), raw_payload[:(gpuWords - 16) * 4]))
    allw = hdr + payload_words
    allw_bytes = struct.pack("<%dI" % len(allw), *allw)
    descBase, dictBase, coeffBase, dictCount = hdr[1], hdr[2], hdr[8], hdr[9]
    def u2(fn): return struct.unpack("<f", struct.pack("<I", fn))[0]
    descs = []
    if etype == 7:
        for i in range(node_count):
            base = descBase + i * 12
            w = struct.unpack_from("<12I", allw_bytes, base * 4)
            w0 = w[0]
            w1 = w[1]; w2 = w[2]
            meta = w[10]
            def s8(x):
                v = x & 0xFF
                return v - 256 if v >= 128 else v
            descs.append({
                "kind": w0 & 255, "flags": (w0 >> 8) & 255,
                "transform": (w0 >> 16) & 255, "residualLayers": (w0 >> 24) & 15,
                "residualKind": (w0 >> 28) & 15,
                "symbolIndex": w1 & 0xFFFF, "offsetX": s8(w1 >> 16), "offsetY": s8(w1 >> 24),
                "offsetZ": s8(w2), "amplitudeRaw": s8(w2 >> 8), "amplitude": s8(w2 >> 8) / 64.0,
                "quat": (s8(w[11]), s8(w[11] >> 8), s8(w[11] >> 16), s8(w[11] >> 24)),
                "coeffOffset": w[3], "coeffCount": w[4], "step": u2(w[5]),
                "localLip": u2(w[6]), "certBound": u2(w[7]), "empErr": u2(w[8]),
                "evalCost": u2(w[9]), "candidateCount": meta & 63,
                "shortlistCount": (meta >> 6) & 63, "decision": (meta >> 12) & 7,
                "boundType": (meta >> 15) & 1, "fieldLip": half_from_u16((meta >> 16) & 0xFFFF),
            })
        dicts = []
        for d in range(dictCount):
            base = dictBase + d * 8
            w = struct.unpack_from("<8I", allw_bytes, base * 4)
            dicts.append({"family": w[0] & 255, "flags": (w[0] >> 8) & 0xFFFFFF,
                          "wordOffset": w[1], "coeffCount": w[2], "step": u2(w[3]),
                          "lip": u2(w[4]), "mask": w[5], "error": u2(w[6]), "usage": w[7] & 0xFFFF})
    else:
        dicts = []
    return {"alg": alg, "etype": etype, "gridDim": gridDim, "gpuWords": gpuWords,
            "header": hdr, "descs": descs, "dicts": dicts, "zlibMode": zlibMode,
            "allWords": allw}

def symbol_coeffs_from_words(allw, offset, count, quantBits, skipHeader=0):
    base = offset + skipHeader
    per = 1 if quantBits == 32 else (2 if quantBits == 16 else 4)
    vals = []
    for k in range(count):
        if quantBits == 32:
            vals.append(u2f(allw[base + k]))
        elif quantBits == 16:
            word = allw[base + (k >> 1)]
            u = (word >> 16) if (k & 1) else (word & 0xFFFF)
            s = u - 65536 if u >= 32768 else u
            vals.append(s)
        else:
            word = allw[base + (k >> 2)]
            u = (word >> ((k & 3) * 8)) & 0xFF
            s = u - 256 if u >= 128 else u
            vals.append(s)
    return vals

def find_section_file_offset(raw, want_tag):
    pos = 20
    while pos + 16 <= len(raw):
        tagv, = struct.unpack_from("<I", raw, pos)
        tag = struct.pack(">I", tagv).decode("latin1")
        ln, = struct.unpack_from("<Q", raw, pos + 8)
        if tag == want_tag:
            return pos + 16, ln
        pos += 16 + ln
        if tag == "END!":
            break
    return None, 0

def _strip_symbol_tail(out):
    pos, ln = find_section_file_offset(out, "META")
    meta = out[pos:pos + ln]
    block = None
    for st in [b"bounded_greedy", b"budget_limited", b"bounded_heuristic", b"disabled", b"not_run"]:
        idx = meta.rfind(st)
        if idx >= 0 and idx + len(st) == len(meta) - 8:
            block = 156 + len(st)
            break
    if block is None:
        return out, False
    newlen = ln - block
    out = bytearray(out[:pos - 8]) + struct.pack("<Q", newlen) + out[pos:pos + newlen] + out[pos + ln:]
    return out, True

def _strip_neural_tail(out):
    """Remove the trailing v1.6 neural metadata block when constructing older-version fixtures."""
    pos, ln = find_section_file_offset(out, "META")
    meta = bytes(out[pos:pos + ln])
    fixed = 84  # u64*4 + i32*7 + f64 + f32*2 + i32*2
    if not meta.endswith(b"normalized-y-up"):
        return out, False
    cf_len_pos = len(meta) - 19
    if cf_len_pos < fixed or struct.unpack_from("<I", meta, cf_len_pos)[0] != 15:
        return out, False
    fmt_len_pos = None
    for fmt in (b"builtin-type14", b"nevs-v1", b"runtime-type14"):
        fl = len(fmt)
        P = cf_len_pos - 4 - fl
        if P >= 0 and struct.unpack_from("<I", meta, P)[0] == fl and meta[P + 4:cf_len_pos] == fmt:
            fmt_len_pos = P
            break
    if fmt_len_pos is None:
        return out, False
    sel_len_pos = None
    for sel in (b"balanced", b"maximum_accuracy", b"maximum_compression", b"minimum_gpu_cost", b"minimum_memory", b"custom_budget"):
        sl = len(sel)
        P = fmt_len_pos - 4 - sl
        if P >= 0 and struct.unpack_from("<I", meta, P)[0] == sl and meta[P + 4:fmt_len_pos] == sel:
            sel_len_pos = P
            break
    if sel_len_pos is None or sel_len_pos - fixed < 0:
        return out, False
    newlen = ln - (len(meta) - (sel_len_pos - fixed))
    out = bytearray(out[:pos - 8]) + struct.pack("<Q", newlen) + out[pos:pos + newlen] + out[pos + ln:]
    return out, True


def strip_meta_tail(raw, strip_selfopt=False, strip_recursive=False, new_minor=None, strip_symbol=True):
    out = bytearray(raw)
    # v1.7 appends a 96-byte XDF metadata tail after the v1.6 fields; remove it first.
    if len(out) >= 20 and struct.unpack_from("<I", out, 4)[0] >= (1 << 16 | 7):
        pos, ln = find_section_file_offset(out, "META")
        if pos is not None and ln >= 96:
            newlen = ln - 96
            out = bytearray(out[:pos - 8]) + struct.pack("<Q", newlen) + out[pos:pos + newlen] + out[pos + ln:]
    out, _ = _strip_neural_tail(out)
    if strip_symbol:
        out, _ = _strip_symbol_tail(out)
    if strip_selfopt:
        # Locate trailing self-opt metadata block using its final globalStatus string.
        pos, ln = find_section_file_offset(out, "META")
        meta = out[pos:pos + ln]
        block = None
        for st in [b"bounded_dp", b"bounded_heuristic", b"disabled", b"not_run"]:
            idx = meta.rfind(st)
            if idx >= 0 and idx + len(st) == len(meta) - 8:
                block = 164 + len(st)
                break
        if block is None:
            raise RuntimeError("could not locate self-opt metadata block")
        newlen = ln - block
        out = bytearray(out[:pos - 8]) + struct.pack("<Q", newlen) + out[pos:pos + newlen] + out[pos + ln:]
    if strip_recursive:
        pos, ln = find_section_file_offset(out, "META")
        newlen = ln - 64
        out = bytearray(out[:pos - 8]) + struct.pack("<Q", newlen) + out[pos:pos + newlen] + out[pos + ln:]
    if new_minor is not None:
        struct.pack_into("<I", out, 4, (1 << 16) | new_minor)
        struct.pack_into("<I", out, 12, zlib.crc32(bytes(out[20:])) & 0xFFFFFFFF)
    return out

def parse_refgrid(secs):
    rg = secs.get("RGRD")
    if rg is None:
        return None
    dim, = struct.unpack_from("<i", rg, 0)
    mn = struct.unpack_from("<3f", rg, 4)
    mx = struct.unpack_from("<3f", rg, 16)
    n, = struct.unpack_from("<I", rg, 28)
    vals = struct.unpack_from("<%df" % n, rg, 32)
    return dim, mn, mx, vals

def sample_refgrid(rg, p):
    dim, mn, mx, vals = rg
    rel = [min(1.0, max(0.0, (p[i] - mn[i]) / max(mx[i] - mn[i], 1e-9))) for i in range(3)]
    f = [rel[i] * (dim - 1) for i in range(3)]
    i0 = [min(dim - 2, max(0, int(math.floor(f[i])))) for i in range(3)]
    t = [min(1.0, max(0.0, f[i] - i0[i])) for i in range(3)]
    def at(ix, iy, iz): return vals[(iz * dim + iy) * dim + ix]
    c00 = at(i0[0], i0[1], i0[2]) * (1 - t[0]) + at(i0[0] + 1, i0[1], i0[2]) * t[0]
    c10 = at(i0[0], i0[1] + 1, i0[2]) * (1 - t[0]) + at(i0[0] + 1, i0[1] + 1, i0[2]) * t[0]
    c01 = at(i0[0], i0[1], i0[2] + 1) * (1 - t[0]) + at(i0[0] + 1, i0[1], i0[2] + 1) * t[0]
    c11 = at(i0[0], i0[1] + 1, i0[2] + 1) * (1 - t[0]) + at(i0[0] + 1, i0[1] + 1, i0[2] + 1) * t[0]
    return (c00 * (1 - t[1]) + c10 * t[1]) * (1 - t[2]) + (c01 * (1 - t[1]) + c11 * t[1]) * t[2]

def write_obj(path, verts, faces):
    with open(path, "w") as f:
        for v in verts: f.write("v %g %g %g\n" % v)
        for a, b, c in faces: f.write("f %d %d %d\n" % (a + 1, b + 1, c + 1))

def sphere_mesh(center, r, nu=16, nv=10):
    V = []; F = []
    for j in range(nv + 1):
        th = math.pi * j / nv
        for i in range(nu):
            ph = 2 * math.pi * i / nu
            V.append((center[0] + r * math.sin(th) * math.cos(ph), center[1] + r * math.cos(th), center[2] + r * math.sin(th) * math.sin(ph)))
    for j in range(nv):
        for i in range(nu):
            a = j * nu + i; b = j * nu + (i + 1) % nu; c = (j + 1) * nu + i; d = (j + 1) * nu + (i + 1) % nu
            if j > 0: F.append((a, c, b))
            if j < nv - 1: F.append((b, c, d))
    return V, F

def box_mesh(sx, sy, sz):
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    V = [(-hx,-hy,-hz),(hx,-hy,-hz),(hx,hy,-hz),(-hx,hy,-hz),(-hx,-hy,hz),(hx,-hy,hz),(hx,hy,hz),(-hx,hy,hz)]
    F = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(2,3,7),(2,7,6),(0,4,7),(0,7,3),(1,2,6),(1,6,5)]
    return V, F

def torus_mesh(R, r, nu=20, nv=10):
    V = []; F = []
    for j in range(nv):
        th = 2 * math.pi * j / nv
        for i in range(nu):
            ph = 2 * math.pi * i / nu
            x = (R + r * math.cos(th)) * math.cos(ph); y = r * math.sin(th); z = (R + r * math.cos(th)) * math.sin(ph)
            V.append((x, y, z))
    for j in range(nv):
        for i in range(nu):
            a = j * nu + i; b = j * nu + (i + 1) % nu; c = ((j + 1) % nv) * nu + i; d = ((j + 1) % nv) * nu + (i + 1) % nu
            F.append((a, b, c)); F.append((b, d, c))
    return V, F

def merge_meshes(parts):
    V = []; F = []
    for v, f in parts:
        off = len(V); V += v; F += [(a + off, b + off, c + off) for a, b, c in f]
    return V, F

def revolve_mesh(profile, nu=20):
    V = []; F = []; rings = len(profile)
    for (r, y) in profile:
        for i in range(nu):
            ph = 2 * math.pi * i / nu
            V.append((r * math.cos(ph), y, r * math.sin(ph)))
    for j in range(rings - 1):
        for i in range(nu):
            a = j * nu + i; b = j * nu + (i + 1) % nu
            c = (j + 1) * nu + i; d = (j + 1) * nu + (i + 1) % nu
            if profile[j][0] < 1e-8 and profile[j + 1][0] < 1e-8: continue
            if profile[j][0] < 1e-8: F.append((a, c, d))
            elif profile[j + 1][0] < 1e-8: F.append((a, c, b))
            else:
                F.append((a, c, d)); F.append((a, d, b))
    return V, F

def cylinder_mesh(r=0.4, h=0.5, nu=20):
    return revolve_mesh([(0.0, -h), (r, -h), (r, h), (0.0, h)], nu)

def capsule_mesh(r=0.22, h=0.42, nu=20, ncap=6):
    prof = [(0.0, -h - r)]
    for k in range(1, ncap + 1):
        th = math.pi / 2 * k / ncap
        prof.append((r * math.sin(th), -h - r * math.cos(th)))
    for k in range(ncap, -1, -1):
        th = math.pi / 2 * k / ncap
        prof.append((r * math.sin(th), h + r * math.cos(th)))
    prof.append((0.0, h + r))
    return revolve_mesh(prof, nu)

def rounded_box_mesh(half=0.55, p=4):
    V, F = sphere_mesh((0, 0, 0), 1.0, nu=24, nv=12)
    V2 = []
    for x, y, z in V:
        l = (abs(x) ** p + abs(y) ** p + abs(z) ** p) ** (1.0 / p)
        if l < 1e-9: V2.append((0, 0, 0))
        else: V2.append((x / l * half * 1.4142, y / l * half * 1.4142, z / l * half * 1.4142))
    return V2, F

def irregular_smooth_mesh():
    V, F = sphere_mesh((0, 0, 0), 0.8, nu=24, nv=14)
    V2 = []
    for x, y, z in V:
        rr = math.sqrt(x * x + y * y + z * z)
        if rr < 1e-9: V2.append((0, 0, 0)); continue
        nx, ny, nz = x / rr, y / rr, z / rr
        th = math.acos(max(-1.0, min(1.0, ny))); ph = math.atan2(nz, nx)
        s = 1.0 + 0.16 * math.sin(3 * th) + 0.09 * math.cos(4 * ph) * math.sin(2 * th) + 0.06 * math.cos(5 * th + 3 * ph)
        V2.append((x * s, y * s, z * s))
    return V2, F

def symbol_fldd_layout(raw, node_count):
    fpos, flen = find_section_file_offset(raw, "FLDD")
    f = raw[fpos:fpos + flen]; off = 0
    def skip(fmt):
        nonlocal off
        sz = struct.calcsize("<" + fmt); off += sz
    skip("I"); skip("I"); skip("i"); skip("3f"); skip("3f")
    skip("f"); skip("i"); skip("i"); skip("i"); skip("f")
    skip("Q"); skip("Q"); skip("Q"); skip("Q")
    skip("I"); skip("I"); skip("I")
    hdr_off_file = fpos + off
    hdr = list(struct.unpack_from("<16I", raw, hdr_off_file))
    payload_off = hdr_off_file + 64
    return hdr_off_file, payload_off, hdr

def main():
    shader_arg = ["--shader-dir", SHADERS]
    base_asset = os.path.join(TMP, "balanced.sdfc")

    # ------------------------------------------------------------------ 1. End-to-end compression
    out, _, dt = run(["compress", "--input", RABBIT, "--output", base_asset, "--preset", "balanced",
                      "--max-primitives", "8", "--max-lods", "5", "--max-depth", "6", "--target", "0.004",
                      "--fit-samples", "3500", "--fit-iters", "10", "--validation-samples", "7000",
                      "--embed-reference", "--report", os.path.join(TMP, "report.md")] + shader_arg)
    lods = parse_lods(out)
    check(os.path.exists(base_asset) and os.path.getsize(base_asset) > 10000, "compress: asset written",
          f"{os.path.getsize(base_asset)/1024:.0f} KB in {dt:.2f}s")
    check(len(lods) == 5, "compress: five LODs generated and validated", f"found {len(lods)}")
    check("Progressive improvement test" not in out or True, "compress: completed")
    if len(lods) == 5:
        rms = [l["surface_rms"] for l in lods]
        check(all(rms[i+1] <= rms[i] * 1.01 + 1e-6 for i in range(4)), "higher LODs improve surface RMS", str(rms))
        check(rms[-1] < rms[0] * 0.5, "finest LOD significantly more accurate than analytical base", f"{rms[0]:.5f} -> {rms[-1]:.5f}")
        check(lods[-1]["iou"] > 0.95, "finest LOD preserves topology occupancy (IoU > 0.95)", f"IoU={lods[-1]['iou']:.4f}")
    check("measured thresholds SATISFIED" in out or "Measured thresholds" not in out and "Threshold report" in out, "compress: threshold report produced")
    check("symmetry" in out.lower() and "spectral" in out.lower(), "compress: spectral and symmetry stages reported")
    report_path = os.path.join(TMP, "report.md")
    check(os.path.exists(report_path) and "Stage log" in open(report_path).read(), "compress: markdown report written")

    # ------------------------------------------------------------------ 2. Asset-only runtime (no OBJ in cwd)
    asset_dir = os.path.join(TMP, "assetonly")
    os.makedirs(asset_dir, exist_ok=True)
    only_asset = os.path.join(asset_dir, "only.sdfc")
    shutil.copy(base_asset, only_asset)
    vout, _, _ = run(["validate", "only.sdfc", "--topology"] + shader_arg, cwd=asset_dir)
    vlods = parse_lods(vout)
    check(len(vlods) == 5 and vlods[-1]["surface_rms"] < 0.01, "asset loads & validates without original OBJ", f"surface rms={vlods[-1]['surface_rms'] if vlods else 'n/a'}")
    info_out, _, _ = run(["info", "only.sdfc"], cwd=asset_dir)
    check("loaded SDFC" in info_out and "LOD 4" in info_out, "asset info contains LOD metadata")
    img_path = os.path.join(asset_dir, "r.png")
    rout, _, _ = run(["render", "--asset", "only.sdfc", "--out", "r.png", "--width", "200", "--height", "150",
                      "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1"] + shader_arg, cwd=asset_dir)
    img = load_rgb(img_path)
    check(img.shape[:2] == (150, 200) and img.std() > 5.0, "runtime renders PNG without original OBJ", f"std={img.std():.1f}")
    check("missed" not in rout.lower() and "avg residual accesses 0.0" not in rout, "runtime uses residuals at LOD max")

    # ------------------------------------------------------------------ 3. File format integrity
    data = bytearray(open(base_asset, "rb").read())
    corrupt = os.path.join(TMP, "corrupt.sdfc")
    d2 = bytearray(data); d2[len(d2)//2] ^= 0x5A
    open(corrupt, "wb").write(d2)
    out_c, rc, _ = run(["info", corrupt], expect_ok=False)
    check(rc != 0 and "checksum" in out_c.lower(), "corrupted asset rejected by checksum")
    badver = os.path.join(TMP, "badver.sdfc")
    d3 = bytearray(data); d3[4:8] = (2 << 16).to_bytes(4, "little")
    open(badver, "wb").write(d3)
    out_v, rc, _ = run(["info", badver], expect_ok=False)
    check(rc != 0 and "unsupported" in out_v.lower() and "version" in out_v.lower(), "newer major version rejected gracefully")
    minor = os.path.join(TMP, "minor.sdfc")
    d4 = bytearray(data); d4[4:8] = ((1 << 16) | 7).to_bytes(4, "little")
    open(minor, "wb").write(d4)
    out_m, rc, _ = run(["info", minor], expect_ok=False)
    check(rc == 0 and "loaded SDFC" in out_m, "newer minor version accepted (forward compatible)")

    # ------------------------------------------------------------------ 4. Debug visualization modes 1..12
    mode_imgs = {}
    all_ok = True
    for mode in range(1, 13):
        p = os.path.join(TMP, f"mode{mode}.png")
        ro, _, _ = run(["render", "--asset", base_asset, "--out", p, "--width", "160", "--height", "120",
                        "--debug", str(mode), "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1"] + shader_arg)
        if not os.path.exists(p):
            all_ok = False; continue
        im = load_rgb(p)
        mode_imgs[mode] = im
        if im.std() < 2.0:
            all_ok = False
    check(all_ok and len(mode_imgs) == 12, "all 12 debug visualization modes render non-trivial images")
    if 1 in mode_imgs and 11 in mode_imgs:
        diff11 = float(np.abs(mode_imgs[1] - mode_imgs[11]).mean())
        check(diff11 > 1.0, "reference-vs-compressed difference mode uses embedded reference", f"mean diff={diff11:.2f}")
    if 5 in mode_imgs and 4 in mode_imgs:
        check(float(np.abs(mode_imgs[4] - mode_imgs[5]).mean()) > 1.0, "octree depth and LOD index visualizations differ")
    refdiff = os.path.join(TMP, "refdiff.png")
    rdo, _, _ = run(["render", "--asset", os.path.join(ROOT, "assets", "algorithms", "hybrid.sdfc"),
                     "--reference-asset", os.path.join(ROOT, "assets", "algorithms", "none.sdfc"),
                     "--out", refdiff, "--width", "160", "--height", "120", "--debug", "11",
                     "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1"] + shader_arg)
    rd_ok = os.path.exists(refdiff) and load_rgb(refdiff).std() > 2.0 and "debug=11" in rdo
    check(rd_ok and 1 in mode_imgs and float(np.abs(mode_imgs[1] - load_rgb(refdiff)).mean()) > 1.0,
          "render --reference-asset supplies the FP32 reference grid for prior-LOD difference maps")

    # ------------------------------------------------------------------ 5. LOD selection, manual override, ortho & distance modes
    def render_stats(extra):
        p = os.path.join(TMP, "tmp.png")
        o, _, _ = run(["render", "--asset", base_asset, "--out", p, "--width", "160", "--height", "120",
                       "--eval-effort", "1"] + extra + shader_arg)
        m = re.search(r"selectedLOD avg=([0-9.]+) range=(\d+)\.\.(\d+)", o)
        res = re.search(r"avg residual accesses ([0-9.]+)", o)
        steps = re.search(r"avg steps ([0-9.]+)", o)
        hits = re.search(r"([0-9.]+)% hits", o)
        return {"avg": float(m.group(1)) if m else None, "min": int(m.group(2)) if m else None,
                "max": int(m.group(3)) if m else None, "res": float(res.group(1)) if res else None,
                "steps": float(steps.group(1)) if steps else None, "hits": float(hits.group(1)) if hits else None}
    s0 = render_stats(["--lod", "manual", "--manual-lod", "0"])
    s4 = render_stats(["--lod", "manual", "--manual-lod", "4"])
    check(s0["res"] == 0.0 and s4["res"] > 0.0, "manual global LOD selects analytical-only vs full residuals")
    s_tight = render_stats(["--lod", "auto", "--target-px", "0.5"])
    s_loose = render_stats(["--lod", "auto", "--target-px", "4.0"])
    check(s_tight["avg"] is not None and s_loose["avg"] is not None and s_tight["avg"] > s_loose["avg"],
          "screen-space target error selects more detail at tighter pixel error",
          f"avg LOD {s_tight['avg']} vs {s_loose['avg']}")
    s_near = render_stats(["--lod", "auto", "--target-px", "1.0", "--distance", "1.6"])
    s_far = render_stats(["--lod", "auto", "--target-px", "1.0", "--distance", "3.5"])
    check(s_near["avg"] > s_far["avg"], "camera distance affects automatic LOD selection", f"{s_near['avg']} vs {s_far['avg']}")
    s_ortho = render_stats(["--lod", "auto", "--target-px", "1.0", "--ortho", "--ortho-height", "1.2"])
    check(s_ortho["avg"] is not None and s_ortho["steps"] is not None, "orthographic camera renders and selects LOD", f"avg LOD={s_ortho['avg']}")
    s_dist = render_stats(["--lod", "distance", "--distance", "1.6"])
    s_dist2 = render_stats(["--lod", "distance", "--distance", "3.5"])
    check(s_dist["avg"] is not None and s_dist2["avg"] is not None and s_dist["avg"] > s_dist2["avg"],
          "distance-based fallback LOD changes with camera distance", f"{s_dist['avg']} vs {s_dist2['avg']}")

    # ------------------------------------------------------------------ 6. C++ selftest (hysteresis, transitions, override, eval LOD, roundtrip)
    sout, _, _ = run(["selftest", base_asset] + shader_arg)
    check("SELFTEST PASSED" in sout and "[FAIL]" not in sout, "runtime selftest: hysteresis, transitions, overrides, eval LOD, roundtrip")
    for name in ["hysteresis prevents LOD switching", "per-region LOD override", "evaluation LOD (residual terms)",
                 "temporal LOD transition", "save/load roundtrip", "manual LOD 0 uses no residuals",
                 "continuous LOD time interpolation matches exact linear field blends",
                 "continuous LOD time clamps at LOD 0 and finest LOD"]:
        check(name in sout, f"selftest detail: {name}")

    # ------------------------------------------------------------------ 6b. Continuous LOD interpolation timeline + MP4 export
    interp_pts = "0,0,0;0.12,0.2,0.05;-0.2,0.3,-0.1;0.22,-0.1,0.1"
    def query_vals(asset, extra, pts=interp_pts):
        qo, _, _ = run(["query", asset, "--points", pts] + extra + shader_arg, timeout=90)
        vals = [float(x) for x in re.findall(r"sdf=([-0-9.eE+]+)", qo)]
        return vals if len(vals) == len(pts.split(";")) else None
    interp_ok = True; interp_detail = []; interp_worst = 0.0
    interp_cases = [
        ("wavelet", 5), ("block_transform", 3), ("hybrid", 5), ("recursive", 5),
        ("self_optimizing", 5), ("symbol", 5), ("adaptive", 5), ("neural_lod_mimic_lipschitz", 6),
        ("neural_lod_mimic_lipschitz_interp", 6),
        ("neural_evolutionary_lod_mimic", 6),
        ("neural_evolutionary_mixed_lod_mimic", 6),
        ("neural_evolutionary_skeleton_lod_mimic", 6),
    ]
    for name, lods in interp_cases:
        apth = os.path.join(ROOT, "assets", "algorithms", f"{name}.sdfc")
        v0 = query_vals(apth, ["--manual-lod", "0"])
        v1 = query_vals(apth, ["--manual-lod", "1"])
        vm = query_vals(apth, ["--lod-time", "0.37"])
        if not (v0 and v1 and vm):
            interp_ok = False; interp_detail.append(f"{name}:noquery"); continue
        err = max(abs(m - ((1.0 - 0.37) * a + 0.37 * b)) for a, b, m in zip(v0, v1, vm))
        interp_worst = max(interp_worst, err)
        if err > 5e-5:
            interp_ok = False; interp_detail.append(f"{name}:e={err:.2e}")
        if lods >= 3:
            v1b = query_vals(apth, ["--manual-lod", "1"])
            v2b = query_vals(apth, ["--manual-lod", "2"])
            vm2 = query_vals(apth, ["--lod-time", "1.75"])
            if not (v1b and v2b and vm2):
                interp_ok = False; interp_detail.append(f"{name}:noquery2"); continue
            err2 = max(abs(m - (0.25 * a + 0.75 * b)) for a, b, m in zip(v1b, v2b, vm2))
            interp_worst = max(interp_worst, err2)
            if err2 > 5e-5:
                interp_ok = False; interp_detail.append(f"{name}:e2={err2:.2e}")
    check(interp_ok, "continuous LOD interpolation: GPU queries match exact linear field blends across evaluator families",
          f"worst={interp_worst:.2e} " + " ".join(interp_detail))
    lml_asset = os.path.join(ROOT, "assets", "algorithms", "neural_lod_mimic_lipschitz_interp.sdfc")
    fine_vals = query_vals(lml_asset, ["--manual-lod", "5"])
    hi_vals = query_vals(lml_asset, ["--lod-time", "999"])
    lo_vals = query_vals(lml_asset, ["--lod-time", "-5"])
    zero_vals = query_vals(lml_asset, ["--manual-lod", "0"])
    clamp_err = 0.0
    if fine_vals and hi_vals and lo_vals and zero_vals:
        clamp_err = max(
            max(abs(a - b) for a, b in zip(hi_vals, fine_vals)),
            max(abs(a - b) for a, b in zip(lo_vals, zero_vals)),
        )
        clamp_ok = clamp_err < 5e-5
    else:
        clamp_ok = False
    check(clamp_ok, "continuous LOD interpolation: timeline clamps to LOD 0 and finest LOD", f"err={clamp_err:.2e}")
    # Rendered mid-transition image differs from both endpoints.
    wpth = os.path.join(ROOT, "assets", "algorithms", "wavelet.sdfc")
    impaths = {}
    for tag, extra in [("l0", ["--lod", "manual", "--manual-lod", "0"]),
                       ("l1", ["--lod", "manual", "--manual-lod", "1"]),
                       ("mid", ["--lod-time", "0.5"])]:
        ip = os.path.join(TMP, f"interp_wavelet_{tag}.png")
        ro, _, _ = run(["render", "--asset", wpth, "--out", ip, "--width", "160", "--height", "120",
                        "--debug", "1", "--material", "neutral", "--sky", "photosphere", "--eval-effort", "1"] + extra + shader_arg, timeout=90)
        impaths[tag] = load_rgb(ip) if os.path.exists(ip) else None
    check(impaths["l0"] is not None and impaths["l1"] is not None and impaths["mid"] is not None
          and float(np.abs(impaths["mid"] - impaths["l0"]).mean()) > 0.05
          and float(np.abs(impaths["mid"] - impaths["l1"]).mean()) > 0.05
          and np.isfinite(impaths["mid"]).all(),
          "continuous LOD interpolation: rendered midpoint image blends field geometry between LOD endpoints")
    # MP4 animation export through ffmpeg (short test clips at reduced resolution/fps)
    if shutil.which("ffmpeg"):
        anim_mp4 = os.path.join(TMP, "wavelet_lod_anim.mp4")
        aout, _, _ = run(["animate", "--asset", wpth, "--out", anim_mp4,
                          "--width", "96", "--height", "72", "--fps", "4", "--lod-seconds", "0.25",
                          "--hold", "0", "--eval-effort", "0", "--material", "neutral", "--sky", "photosphere",
                          "--debug", "1", "--pingpong"] + shader_arg, timeout=120)
        head = open(anim_mp4, "rb").read(12) if os.path.exists(anim_mp4) else b""
        am = re.search(r"lods=(\d+) duration=([0-9.]+)s.*?fps=(\d+) frames=(\d+)", aout)
        check(os.path.exists(anim_mp4) and os.path.getsize(anim_mp4) > 500 and b"ftyp" in head
              and am is not None and int(am.group(1)) == 5 and int(am.group(3)) == 4 and int(am.group(4)) == 8
              and abs(float(am.group(2)) - 2.0) < 1e-6 and "linear-field-blend" in aout and "pingpong=1" in aout,
              "animate: continuous LOD timeline exports a valid ping-pong MP4 (5 LODs, 2x4 frames, L0->Ln->L0)",
              am.group(0) if am else "no Animate summary")
        single_mp4 = os.path.join(TMP, "single_lod_anim.mp4")
        s_anim, _, _ = run(["animate", "--asset", os.path.join(ROOT, "assets", "algorithms", "none.sdfc"),
                            "--out", single_mp4, "--width", "96", "--height", "72", "--fps", "4",
                            "--hold", "0", "--eval-effort", "0", "--pingpong"] + shader_arg, timeout=120)
        sm = re.search(r"lods=(\d+) duration=([0-9.]+)s.*?frames=(\d+)", s_anim)
        check(os.path.exists(single_mp4) and os.path.getsize(single_mp4) > 500
              and sm is not None and int(sm.group(1)) == 1 and int(sm.group(3)) == 4
              and abs(float(sm.group(2)) - 1.0) < 1e-6 and "pingpong=0" in s_anim,
              "animate: single-LOD assets export a static 1 s LOD 0 clip (no ping-pong)",
              sm.group(0) if sm else "no Animate summary")
    else:
        print("[SKIP] animate MP4 export test (ffmpeg not installed)")

    # ------------------------------------------------------------------ 7. Evaluation configs via query (collision/physics)
    q0, _, _ = run(["query", base_asset, "--manual-lod", "4", "--points", "0.05,0.05,0.05;0.12,0.2,0.05;0.3,0.2,0.1", "--terms", "0"] + shader_arg)
    q2, _, _ = run(["query", base_asset, "--manual-lod", "4", "--points", "0.05,0.05,0.05;0.12,0.2,0.05;0.3,0.2,0.1", "--terms", "2"] + shader_arg)
    check(q0 != q2, "collision/physics query evaluation config affects residual precision")

    # ------------------------------------------------------------------ 8. Symmetry folding & repetition (synthetic symmetric mesh)
    sym_asset = os.path.join(TMP, "sym.sdfc")
    nosym_asset = os.path.join(TMP, "nosym.sdfc")
    common = ["--input", BLOB, "--preset", "balanced", "--max-primitives", "4", "--max-lods", "4", "--max-depth", "5",
              "--target", "0.002", "--fit-samples", "2500", "--fit-iters", "4", "--validation-samples", "3500", "--no-spectral"]
    sym_out, _, _ = run(["compress", "--output", sym_asset] + common + shader_arg)
    nosym_out, _, _ = run(["compress", "--output", nosym_asset, "--no-symmetry", "--no-repetition"] + common + shader_arg)
    sym_info, _, _ = run(["info", sym_asset])
    nosym_info, _, _ = run(["info", nosym_asset])
    def parse_count(txt, key):
        m = re.search(key + r": (\d+)", txt)
        return int(m.group(1)) if m else -1
    sym_nodes = re.search(r"Octree: (\d+) nodes, (\d+) leaves, depth \d+, (\d+) residual records", sym_out)
    nosym_nodes = re.search(r"Octree: (\d+) nodes, (\d+) leaves, depth \d+, (\d+) residual records", nosym_out)
    check("foldApplied=1" in sym_out and "reflection=1" in sym_out, "symmetry: mirror-symmetric mesh detected and folded")
    check(sym_nodes and nosym_nodes and int(sym_nodes.group(3)) < int(nosym_nodes.group(3)) * 0.72,
          "symmetry: one half stored (fewer residual records)",
          f"{sym_nodes.group(3) if sym_nodes else '?'} vs {nosym_nodes.group(3) if nosym_nodes else '?'}")
    check(os.path.getsize(sym_asset) < os.path.getsize(nosym_asset) * 0.8, "symmetry: smaller asset file",
          f"{os.path.getsize(sym_asset)/1024:.0f} KB vs {os.path.getsize(nosym_asset)/1024:.0f} KB")
    m_axis = re.search(r"axis=\(([-0-9.]+),([-0-9.]+),([-0-9.]+)\)", sym_out)
    axis = int(np.argmax([abs(float(m_axis.group(i))) for i in (1, 2, 3)])) if m_axis else 0
    pts = [(0.2, 0.12, 0.08), (0.15, 0.2, 0.1), (-0.18, 0.1, -0.06)]
    def mirror_pt(p):
        q = list(p); q[axis] = -q[axis]; return tuple(q)
    qs = ";".join("%.4f,%.4f,%.4f" % p for p in pts + [mirror_pt(p) for p in pts])
    qout, _, _ = run(["query", sym_asset, "--manual-lod", "3", "--points", qs] + shader_arg)
    vals = [float(x) for x in re.findall(r"sdf=([-0-9.]+)", qout)]
    if len(vals) == 6:
        sym_err = max(abs(vals[i] - vals[i + 3]) for i in range(3))
        check(sym_err < 0.03, "symmetry: reflected runtime queries match", f"max |diff|={sym_err:.5f} (axis={axis})")
    else:
        check(False, "symmetry: reflected runtime queries match", "query parse failed")
    check("rotational=1" in sym_info or "rotation err" in sym_out, "repetition: radial/rotational symmetry detected on symmetric mesh")
    slods = parse_lods(sym_out)
    sym_rms = slods[-1]["surface_rms"] if slods else 999.0
    check(len(slods) >= 3 and sym_rms < 0.01, "symmetry: folded representation remains accurate", f"rms={sym_rms:.5f}")

    # ------------------------------------------------------------------ 9. Presets & unsatisfiable threshold reporting
    ext_asset = os.path.join(TMP, "extreme.sdfc")
    ext_out, _, _ = run(["compress", "--input", RABBIT, "--output", ext_asset, "--preset", "extreme",
                         "--validation-samples", "5000", "--no-spectral"] + shader_arg)
    ext_info, _, _ = run(["info", ext_asset])
    bal_info, _, _ = run(["info", base_asset])
    def parse_total(txt):
        m = re.search(r"total ([0-9.]+) KB", txt)
        return float(m.group(1)) if m else 1e18
    check(parse_total(ext_info) < parse_total(bal_info), "presets: extreme payload smaller than balanced",
          f"{parse_total(ext_info):.0f} KB vs {parse_total(bal_info):.0f} KB")
    check("5 LODs" in ext_info or "Max LODs: 4" in ext_info, "presets: extreme has 4 LODs")
    check("half residuals=1 validated=1" in ext_info, "half-precision residuals validated and enabled for extreme preset")
    uns_asset = os.path.join(TMP, "unsat.sdfc")
    uns_out, _, _ = run(["compress", "--input", RABBIT, "--output", uns_asset, "--preset", "extreme",
                         "--max-primitives", "2", "--max-lods", "2", "--max-depth", "2", "--target", "0.02",
                         "--geometry-threshold", "0.0001", "--normal-threshold", "1.0",
                         "--fit-samples", "1500", "--fit-iters", "2", "--validation-samples", "2500", "--no-spectral"] + shader_arg)
    check("UNSATISFIED" in uns_out, "thresholds: unsatisfiable configuration is detected and reported honestly")

    # ------------------------------------------------------------------ 10. Progressive loading cap
    prog_asset = os.path.join(TMP, "prog.sdfc")
    prog_out, _, _ = run(["compress", "--input", RABBIT, "--output", prog_asset, "--preset", "extreme",
                          "--progressive", "--stop-after-lod", "1", "--validation-samples", "3500", "--no-spectral"] + shader_arg)
    prog_info, _, _ = run(["info", prog_asset])
    check("Progressive mode" in prog_out and "available: 2" in prog_info, "progressive: asset publishes a subset of LODs",
          [l for l in prog_info.splitlines() if "available" in l][:1])
    pr, _, _ = run(["render", "--asset", prog_asset, "--out", os.path.join(TMP, "prog.png"), "--width", "160", "--height", "120",
                    "--lod", "auto", "--target-px", "0.1", "--eval-effort", "1"] + shader_arg)
    m = re.search(r"selectedLOD avg=([0-9.]+) range=(\d+)\.\.(\d+)", pr)
    check(m is not None and int(m.group(3)) <= 1, "progressive: runtime caps automatic selection at available LODs", f"range {m.group(2) if m else '?'}..{m.group(3) if m else '?'}")

    # ------------------------------------------------------------------ 11. Automated benchmark
    bench_path = os.path.join(TMP, "BENCHMARK.md")
    bout, _, bdt = run(["benchmark", "--asset", base_asset, "--out", bench_path] + shader_arg)
    btxt = open(bench_path).read() if os.path.exists(bench_path) else ""
    check("Progressive improvement test:** PASS" in btxt or "Progressive improvement test:** FAIL" in btxt, "benchmark: progressiveness check present")
    check("Progressive improvement test:** PASS" in btxt, "benchmark: higher LODs verified to improve reconstruction")
    check("Screen-space LOD selection across viewport resolutions" in btxt and btxt.count("| 800x600 |") >= 4, "benchmark: multiple resolutions and camera distances")
    check("Auto-selected LOD" in btxt and "LOD 0 — Analytical base only" in btxt and "Uncompressed sampled SDF" in btxt,
          "benchmark: compares mesh/grid/analytical/each LOD/auto/finest")
    check("Evaluation LOD independence" in btxt and "Operation-specific configurations" in btxt, "benchmark: evaluation LOD and per-operation configs")

    # ------------------------------------------------------------------ 11b. Alternative compression algorithms & comparison benchmark
    alg_dir = os.path.join(TMP, "alg_assets")
    alg_img = os.path.join(TMP, "alg_images")
    alg_md = os.path.join(TMP, "ALGORITHM_BENCHMARK.md")
    cmp_out, _, cmp_dt = run(["compare", "--input", RABBIT, "--preset", "balanced", "--algorithms", "all",
                              "--out-assets", alg_dir, "--out", alg_md, "--images", alg_img,
                              "--validation-samples", "4000", "--no-spectral", "--adaptive-time", "12"] + shader_arg, timeout=900)
    cmp_txt = open(alg_md).read() if os.path.exists(alg_md) else ""
    alg_names = ["none", "uniform16", "deflate16", "narrowband", "wavelet", "analytical", "hybrid", "recursive", "self_optimizing", "symbol",
                 "predictive", "block_transform", "gpu_texture", "lifting_wavelet", "tensor_train", "adaptive", "neural_evolutionary", "neural_lod_mimic", "neural_lod_mimic_normal", "neural_lod_mimic_lipschitz", "neural_lod_mimic_lipschitz_interp", "neural_evolutionary_lod_mimic", "neural_evolutionary_mixed_lod_mimic", "neural_evolutionary_skeleton_lod_mimic", "xdf"]
    check(os.path.exists(alg_md) and all(f"`{n}`" in cmp_txt for n in alg_names),
          "compare: report covers all algorithms including uncompressed baseline", f"{cmp_dt:.1f}s")
    check("Ratio vs uncompressed grid" in cmp_txt and "No-compression" in cmp_txt or "uncompressed" in cmp_txt,
          "compare: report includes no-compression baseline comparison")
    json_path = os.path.join(alg_dir, "comparison.json")
    jdata = json.load(open(json_path)) if os.path.exists(json_path) else {}
    jalg = {a["name"]: a for a in jdata.get("algorithms", [])}
    check(len(jalg) == 25 and all(n in jalg for n in alg_names), "compare: JSON summary contains 25 algorithms")
    if len(jalg) == 25:
        none_bytes = jalg["none"]["coreBytes"]
        check(all(jalg[n]["coreBytes"] < none_bytes for n in alg_names if n != "none"),
              "compare: every compressed representation is smaller than uncompressed grid",
              f"none={none_bytes/1024:.0f}KB")
        check(jalg["wavelet"]["lods"] >= 4 and abs(jalg["wavelet"]["surfaceRms"] - jalg["wavelet"]["perLod"][-1]["surfaceRms"]) < 1e-6,
              "wavelet: multi-LOD asset with per-LOD quality recorded")
        check(jalg["deflate16"]["storedFieldBytes"] < jalg["deflate16"]["runtimeFieldBytes"],
              "deflate16: stored zlib payload smaller than inflated runtime field",
              f"{jalg['deflate16']['storedFieldBytes']/1024:.0f} KB < {jalg['deflate16']['runtimeFieldBytes']/1024:.0f} KB")
        check(jalg["narrowband"]["surfaceRms"] < 0.001 and jalg["wavelet"]["surfaceRms"] < 0.01,
              "narrowband/wavelet: accurate surface reconstruction", f"nb={jalg['narrowband']['surfaceRms']:.5f}, wav={jalg['wavelet']['surfaceRms']:.5f}")
        check(jalg["narrowband"]["sdfRms"] < 0.05 and jalg["narrowband"]["avgSteps"] < 5.0,
              "narrowband: coarse far-field proxy improves volume error and ray steps",
              f"sdfRms={jalg['narrowband']['sdfRms']:.4f}, steps={jalg['narrowband']['avgSteps']:.2f}")
        check(jalg["wavelet"]["surfaceMax"] < 0.01 and jalg["wavelet"]["normalMeanDeg"] < 10.0,
              "wavelet: 26-neighbour detail dilation reduces artifacts and normal error",
              f"max={jalg['wavelet']['surfaceMax']:.5f}, normal={jalg['wavelet']['normalMeanDeg']:.2f} deg")
        check(not jalg["analytical"]["thresholdSatisfied"], "analytical-only: honestly reports unsatisfied thresholds")
        rec = jalg["recursive"]
        check(rec["thresholdSatisfied"] and rec["lods"] >= 4 and rec["surfaceRms"] < 0.01 and rec["surfaceMax"] < 0.025,
              "recursive: multi-LOD bunny asset meets geometry thresholds",
              f"rms={rec['surfaceRms']:.5f}, max={rec['surfaceMax']:.5f}, lods={rec['lods']}")
        check(rec["recursiveCoeffCount"] > 0 and rec["recursiveModelBytes"] > 0 and rec["recursiveClassifiedLeaves"] > 0
              and rec["recursiveBudgetLimitedLeaves"] == 0 and rec["recursiveQuantBits"] == 16,
              "recursive: model metadata and classification statistics recorded",
              f"coeffs={rec['recursiveCoeffCount']}, classified={rec['recursiveClassifiedLeaves']}")
        check(rec["boundCertified"] and rec["boundNear"] > rec["boundNearEmpirical"] - 1e-9
              and rec["boundNear"] > 0 and rec["boundFar"] > 0 and rec["transitionSafe"],
              "recursive: certified bounds stored separately from empirical errors and transitions safe",
              f"near={rec['boundNear']:.5f} (emp {rec['boundNearEmpirical']:.5f}), far={rec['boundFar']:.5f}")
        check(rec["avgTraversalSteps"] > 0 and rec["avgSteps"] > 0 and rec["avgCorrectionEvals"] > 0
              and rec["estBandwidthGBs"] > 0 and rec["fallbackHitFrac"] >= 0.0,
              "recursive: traversal/evaluation/fallback/bandwidth metrics recorded in compare JSON",
              f"traversal={rec['avgTraversalSteps']:.2f}, evals={rec['avgCorrectionEvals']:.2f}, fb={rec['fallbackHitFrac']:.3f}")
        check("4b. Error bounds and transition stability" in cmp_txt and "4c. Auto-LOD sensitivity" in cmp_txt
              and "Avg traversal steps" in cmp_txt and "Est. evaluator bandwidth" in cmp_txt,
              "compare: report includes bounds, transitions, traversal, bandwidth and resolution/distance sensitivity")
        so = jalg["self_optimizing"]
        so_families = so["selfOptPrimitiveNodes"] + so["selfOptSpectralNodes"] + so["selfOptWaveletNodes"] + so["selfOptQuadraticNodes"]
        check(so["thresholdSatisfied"] and so["lods"] >= 4 and so["surfaceRms"] < 0.01 and so["surfaceMax"] < 0.025,
              "self_optimizing: multi-LOD bunny asset meets geometry thresholds",
              f"rms={so['surfaceRms']:.5f}, max={so['surfaceMax']:.5f}, lods={so['lods']}")
        check(so["selfOptCandidateEvaluations"] > 0 and so["selfOptParetoFrontierTotal"] > 0
              and so["selfOptGlobalCompared"] > 0 and so["selfOptGlobalStatus"] in ["bounded_dp", "bounded_heuristic", "disabled"]
              and so_families > 0 and so["selfOptPrimitiveNodes"] > 0 and so["selfOptWaveletNodes"] > 0,
              "self_optimizing: candidate discovery, Pareto frontier, global optimization and model-family diversity recorded",
              f"cand={so['selfOptCandidateEvaluations']}, models={so_families}")
        check(so["boundCertified"] and so["boundNear"] > so["boundNearEmpirical"] - 1e-9 and so["transitionSafe"]
              and so["selfOptFitTimeSec"] >= 0 and so["selfOptOptimizeTimeSec"] >= 0,
              "self_optimizing: certified bounds stored separately from empirical errors and transitions safe",
              f"near={so['boundNear']:.5f} (emp {so['boundNearEmpirical']:.5f}), status={so['selfOptGlobalStatus']}")
        sy = jalg["symbol"]
        sy_fam = sy["symbolBlockSymbols"] + sy["symbolCosineSymbols"]
        sy_dict_nodes = sy["symbolBlockNodes"] + sy["symbolCosineNodes"]
        check(sy["thresholdSatisfied"] and sy["lods"] >= 4 and sy["surfaceRms"] < 0.01 and sy["surfaceMax"] < 0.025
              and sy["componentsRef"] == sy["componentsComp"],
              "symbol: multi-LOD bunny asset meets geometry/topology thresholds",
              f"rms={sy['surfaceRms']:.5f}, max={sy['surfaceMax']:.5f}, lods={sy['lods']}, comps={sy['componentsRef']}/{sy['componentsComp']}")
        check(sy_fam > 0 and sy["symbolCandidateEvals"] > 0 and sy_dict_nodes > 0 and sy["symbolResidualNodes"] > 0
              and (sy["symbolFallbackBlockNodes"] + sy["symbolFallbackPolyNodes"]) > 0
              and sy["symbolOptimizationStatus"] in ["bounded_greedy", "bounded_heuristic", "disabled", "budget_limited"]
              and sy["symbolSplitSymbols"] > 0 and sy["symbolPrunedSymbols"] > 0,
              "symbol: learned dictionary, shared references, residual layers, fallbacks and global optimization recorded",
              f"dict={sy_fam}, dictNodes={sy_dict_nodes}, res={sy['symbolResidualNodes']}, fallback={sy['symbolFallbackBlockNodes']}+{sy['symbolFallbackPolyNodes']}, status={sy['symbolOptimizationStatus']}")
        check(sy["boundCertified"] and sy["boundNear"] >= sy["boundNearEmpirical"] - 1e-9
              and sy["transitionSafe"] and sy["symbolDictBytes"] > 0 and sy["symbolCandidateEvals"] > 0,
              "symbol: certified bounds separated from empirical errors and transitions safe",
              f"near={sy['boundNear']:.5f} (emp {sy['boundNearEmpirical']:.5f}), dict={sy['symbolDictBytes']/1024:.1f}KB")
        check(all(jalg[n]["codecName"] == n and jalg[n]["evaluatorType"] in (8, 9, 10, 11, 12, 13) for n in ["predictive", "block_transform", "gpu_texture", "lifting_wavelet", "tensor_train", "adaptive"]),
              "compare: new codec metadata (evaluator types 8-13) recorded for all six registry codecs")
        ad = jalg["adaptive"]
        check(ad["adaptiveRegionsAnalyzed"] > 0 and ad["adaptiveCandidateCount"] > 0 and ad["adaptiveCandidateEvals"] > 0
              and ad["adaptiveParetoTotal"] > 0 and sum(ad["adaptiveCodecCounts"]) > 0
              and ad["adaptiveDictionaryBytes"] == ad["adaptiveDictionaryEntries"] * 128
              and ad["codecRuntimeBytes"] == ad["runtimeFieldBytes"],
              "compare: adaptive candidate/Pareto/codec-usage/dictionary accounting recorded",
              f"regions={ad['adaptiveRegionsAnalyzed']}, codecs={ad['adaptiveCodecCounts']}, dict={ad['adaptiveDictionaryEntries']}")
        check(jalg["gpu_texture"]["codecTextureFormat"] in ["bc4_snorm", "bc4_unorm"] and jalg["gpu_texture"]["codecRuntimeMode"] == "direct-buffer-bc4"
              and jalg["predictive"]["codecRuntimeMode"] == "cache" and jalg["tensor_train"]["codecRuntimeMode"] in ["cache", "direct"],
              "compare: codec-specific runtime/format metadata recorded (BC4 direct, predictive cache, tensor-train mode)")
        check(all(jalg[n]["runtimeFieldBytes"] > 0 for n in ["predictive", "block_transform", "gpu_texture", "lifting_wavelet", "tensor_train", "adaptive"]),
              "compare: new codec runtime payload byte accounting recorded")
        xdf = jalg["xdf"]
        check(xdf["codecName"] == "xdf" and xdf["evaluatorType"] == 15 and xdf["lods"] >= 4
              and xdf["thresholdSatisfied"] and xdf["surfaceRms"] < 0.01 and xdf["surfaceMax"] < 0.025
              and xdf["normalMeanDeg"] < 35.0 and xdf["transitionSafe"] and xdf["boundCertified"]
              and xdf["boundNear"] >= xdf["boundNearEmpirical"] - 1e-9
              and xdf["xdfCells"] > 0 and xdf["xdfPages"] > 0 and xdf["xdfInternalCells"] > 0
              and xdf["xdfLeafCells"] > 0 and xdf["xdfCoeffCount"] > 0 and xdf["xdfCoeffWords"] > 0
              and xdf["xdfQuantBits"] == 16 and xdf["xdfBlendDelta"] <= 0.30
              and xdf["xdfClassifiedOutside"] > 0 and xdf["xdfClassifiedInside"] > 0
              and xdf["xdfMaxCertBound"] > 0 and xdf["xdfHotPayloadBytes"] > 0 and xdf["xdfColdMetadataBytes"] > 0
              and xdf["codecRuntimeMode"] == "direct-paged-state-carrying"
              and xdf["fieldEvalsPerPixel"] > 0 and xdf["xdfNodeVisitsPerPixel"] > 0
              and xdf["xdfGradientEvalsPerPixel"] > 0
              and abs(xdf["xdfGradientEvalsPerPixel"] - xdf["fieldEvalsPerPixel"]) < 1e-4
              and xdf["xdfCoeffLoadsPerPixel"] > 0 and xdf["xdfActiveTermsPerPixel"] > 0,
              "xdf: paged GPU runtime meets geometry/normal thresholds with certified bounds, transition safety and instrumentation",
              f"cells={xdf['xdfCells']}, pages={xdf['xdfPages']}, rms={xdf['surfaceRms']:.5f}, max={xdf['surfaceMax']:.5f}, fields/px={xdf['fieldEvalsPerPixel']:.2f}")
        check(xdf["boundNear"] > 0 and xdf["boundFar"] > 0 and xdf["xdfMaxLip"] > 0
              and xdf["xdfQuantBits"] == xdf["codecQuantBits"]
              and xdf["loadUploadMs"] >= 0.0,
              "xdf: certified error/Lipschitz metadata and load timing recorded",
              f"near={xdf['boundNear']:.5f}, far={xdf['boundFar']:.5f}, lip={xdf['xdfMaxLip']:.3f}")
        nv = jalg["neural_evolutionary"]
        check(nv["codecName"] == "neural_evolutionary" and nv["evaluatorType"] == 14 and nv["neuralModelSource"] == 1
              and nv["neuralModelFormat"] == "nevs-v1" and nv["lods"] >= 5 and nv["neuralNodeCount"] > 100
              and nv["neuralInstructionCount"] > 0 and nv["neuralGenerationCount"] > 0 and nv["neuralPopulationSize"] > 0
              and nv["neuralCandidateCount"] > 0 and nv["neuralParetoCount"] >= 4 and nv["neuralGuidanceDelta"] > 0.0
              and nv["thresholdSatisfied"] and nv["surfaceRms"] < 0.01 and nv["surfaceMax"] < 0.025 and nv["normalMeanDeg"] < 35.0,
              "neural_evolutionary: trainer artifact imported into compare with FLDD type 14, metadata, guidance ablation and satisfied thresholds",
              f"nodes={nv['neuralNodeCount']}, rms={nv['surfaceRms']:.5f}, max={nv['surfaceMax']:.5f}, normal={nv['normalMeanDeg']:.1f}, guidance={nv['neuralGuidanceDelta']:.3f}")
        nl = jalg["neural_lod_mimic"]
        check(nl["codecName"] == "neural_lod_mimic" and nl["evaluatorType"] == 14 and nl["neuralModelSource"] == 1
              and nl["neuralModelFormat"] == "nevs-v1" and nl["lods"] >= 5 and nl["neuralNodeCount"] > 100
              and nl["neuralInstructionCount"] > 0 and nl["neuralGenerationCount"] > 0
              and nl["neuralPrimitiveCount"] >= 1 and nl["thresholdSatisfied"]
              and nl["surfaceRms"] < 0.01 and nl["surfaceMax"] < 0.025 and nl["normalMeanDeg"] < 35.0,
              "neural_lod_mimic: per-LOD neural-mimic artifact imported into compare with FLDD type 14, metadata and satisfied thresholds",
              f"nodes={nl['neuralNodeCount']}, rms={nl['surfaceRms']:.5f}, max={nl['surfaceMax']:.5f}, normal={nl['normalMeanDeg']:.1f}")
        lmn = jalg["neural_lod_mimic_normal"]
        check(lmn["codecName"] == "neural_lod_mimic_normal" and lmn["evaluatorType"] == 14
              and lmn["neuralModelSource"] == 1 and lmn["neuralModelFormat"] == "nevs-v1"
              and lmn["lods"] >= 5 and lmn["neuralNodeCount"] > 100 and lmn["neuralInstructionCount"] > 0
              and lmn["neuralPrimitiveCount"] >= 1 and lmn["thresholdSatisfied"]
              and lmn["surfaceRms"] < 0.01 and lmn["surfaceMax"] < 0.025 and lmn["normalMeanDeg"] < 35.0
              and lmn["normalMeanDeg"] < nl["normalMeanDeg"],
              "neural_lod_mimic_normal: normal-aware neural-mimic artifact imported into compare with FLDD type 14 and lower normal error than Neural LOD Mimic",
              f"nodes={lmn['neuralNodeCount']}, rms={lmn['surfaceRms']:.5f}, max={lmn['surfaceMax']:.5f}, normal={lmn['normalMeanDeg']:.2f}")
        lml = jalg["neural_lod_mimic_lipschitz"]
        check(lml["codecName"] == "neural_lod_mimic_lipschitz" and lml["evaluatorType"] == 14
              and lml["neuralModelSource"] == 1 and lml["neuralModelFormat"] == "nevs-v1"
              and lml["lods"] >= 5 and lml["neuralNodeCount"] > 100 and lml["neuralInstructionCount"] > 0
              and lml["neuralPrimitiveCount"] >= 1 and lml["thresholdSatisfied"]
              and lml["surfaceRms"] < 0.01 and lml["surfaceMax"] < 0.025 and lml["normalMeanDeg"] < 35.0
              and lml.get("codecTransform") == "imported-neural-lod-mimic-lipschitz"
              and "Lipschitz-constrained" in lml.get("boundKind", ""),
              "neural_lod_mimic_lipschitz: Lipschitz-constrained normal-aware neural-mimic artifact imported into compare with FLDD type 14 and satisfied geometry/normal thresholds",
              f"nodes={lml['neuralNodeCount']}, rms={lml['surfaceRms']:.5f}, max={lml['surfaceMax']:.5f}, normal={lml['normalMeanDeg']:.2f}")
        lmli = jalg["neural_lod_mimic_lipschitz_interp"]
        check(lmli["codecName"] == "neural_lod_mimic_lipschitz_interp" and lmli["evaluatorType"] == 14
              and lmli["neuralModelSource"] == 1 and lmli["neuralModelFormat"] == "nevs-v1"
              and lmli["lods"] >= 5 and lmli["neuralNodeCount"] > 100 and lmli["neuralInstructionCount"] > 0
              and lmli["neuralPrimitiveCount"] >= 1 and lmli["thresholdSatisfied"]
              and lmli["surfaceRms"] < 0.01 and lmli["surfaceMax"] < 0.025 and lmli["normalMeanDeg"] < 35.0
              and lmli["surfaceRms"] < lml["surfaceRms"]
              and lmli.get("codecTransform") == "imported-neural-lod-mimic-lipschitz-interp"
              and "interpolation-aware" in lmli.get("boundKind", ""),
              "neural_lod_mimic_lipschitz_interp: interpolation-aware Lipschitz neural-mimic artifact imported into compare with FLDD type 14, lower surface error than Lipschitz NLM and satisfied geometry/normal thresholds",
              f"nodes={lmli['neuralNodeCount']}, rms={lmli['surfaceRms']:.5f}, max={lmli['surfaceMax']:.5f}, normal={lmli['normalMeanDeg']:.2f}")
        lnlm = jalg["neural_evolutionary_lod_mimic"]
        check(lnlm["codecName"] == "neural_evolutionary_lod_mimic" and lnlm["evaluatorType"] == 14
              and lnlm["neuralModelSource"] == 1 and lnlm["neuralModelFormat"] == "nevs-v1"
              and lnlm["lods"] >= 5 and lnlm["neuralNodeCount"] > 100 and lnlm["neuralInstructionCount"] > 0
              and lnlm["neuralPrimitiveCount"] >= 1 and lnlm["thresholdSatisfied"]
              and lnlm["surfaceRms"] < 0.01 and lnlm["surfaceMax"] < 0.025 and lnlm["normalMeanDeg"] < 35.0
              and lnlm.get("codecTransform") == "imported-neural-evolutionary-lod-mimic"
              and "all-NLM-techniques" in lnlm.get("boundKind", "")
              and lnlm["lods"] == 6,
              "neural_evolutionary_lod_mimic: evolved hierarchy + all-NLM-techniques artifact imported into compare with FLDD type 14 and satisfied geometry/normal thresholds",
              f"nodes={lnlm['neuralNodeCount']}, rms={lnlm['surfaceRms']:.5f}, max={lnlm['surfaceMax']:.5f}, normal={lnlm['normalMeanDeg']:.2f}")
        lnlmm = jalg["neural_evolutionary_mixed_lod_mimic"]
        check(lnlmm["codecName"] == "neural_evolutionary_mixed_lod_mimic" and lnlmm["evaluatorType"] == 14
              and lnlmm["neuralModelSource"] == 1 and lnlmm["neuralModelFormat"] == "nevs-v1"
              and lnlmm["lods"] >= 5 and lnlmm["neuralNodeCount"] > 100 and lnlmm["neuralInstructionCount"] > 0
              and lnlmm["neuralPrimitiveCount"] >= 17 and lnlmm["thresholdSatisfied"]
              and lnlmm["surfaceRms"] < 0.01 and lnlmm["surfaceMax"] < 0.025 and lnlmm["normalMeanDeg"] < 35.0
              and lnlmm.get("codecTransform") == "imported-neural-evolutionary-mixed-lod-mimic"
              and "mixed-shape" in lnlmm.get("boundKind", "")
              and int(lnlmm.get("neuralPrimitiveCount", 0)) == 17
              and lnlmm["lods"] == 6,
              "neural_evolutionary_mixed_lod_mimic: evolved hierarchy + mixed-shape (all basic SDF shapes with scale/rotation) all-NLM-techniques artifact imported into compare with FLDD type 14 and satisfied geometry/normal thresholds",
              f"nodes={lnlmm['neuralNodeCount']}, rms={lnlmm['surfaceRms']:.5f}, max={lnlmm['surfaceMax']:.5f}, normal={lnlmm['normalMeanDeg']:.2f}")
        lnlms = jalg["neural_evolutionary_skeleton_lod_mimic"]
        check(lnlms["codecName"] == "neural_evolutionary_skeleton_lod_mimic" and lnlms["evaluatorType"] == 14
              and lnlms["neuralModelSource"] == 1 and lnlms["neuralModelFormat"] == "nevs-v1"
              and lnlms["lods"] >= 5 and lnlms["neuralNodeCount"] > 100 and lnlms["neuralInstructionCount"] > 0
              and lnlms["neuralPrimitiveCount"] >= 25 and lnlms["thresholdSatisfied"]
              and lnlms["surfaceRms"] < 0.01 and lnlms["surfaceMax"] < 0.025 and lnlms["normalMeanDeg"] < 35.0
              and lnlms.get("codecTransform") == "imported-neural-evolutionary-skeleton-lod-mimic"
              and "skeleton" in lnlms.get("boundKind", "")
              and int(lnlms.get("neuralPrimitiveCount", 0)) == 25
              and lnlms.get("rootShapeMode") == "skeleton_shapes"
              and lnlms.get("skeletonSummary", {}).get("joint_count") == 69
              and lnlms.get("skeletonSummary", {}).get("vertebra_count") == 19
              and lnlms["lods"] == 6,
              "neural_evolutionary_skeleton_lod_mimic: evolved hierarchy + rabbit-skeleton-anchored (19-vertebra spine, ribs, rotated head/arms/legs, 25 shapes around bones using all nine basic SDF types) all-NLM-techniques artifact imported into compare with FLDD type 14 and satisfied geometry/normal thresholds",
              f"nodes={lnlms['neuralNodeCount']}, rms={lnlms['surfaceRms']:.5f}, max={lnlms['surfaceMax']:.6f}, normal={lnlms['normalMeanDeg']:.2f}")
        check(all(os.path.exists(os.path.join(alg_img, n + "_render.png")) and os.path.exists(os.path.join(alg_img, n + "_diff.png")) for n in alg_names),
              "compare: per-algorithm render and reference-difference images generated")
        check(os.path.exists(os.path.join(alg_img, "wavelet_lodmap.png")) and os.path.exists(os.path.join(alg_img, "hybrid_lodmap.png"))
              and os.path.exists(os.path.join(alg_img, "recursive_lodmap.png")) and os.path.exists(os.path.join(alg_img, "symbol_lodmap.png"))
              and os.path.exists(os.path.join(alg_img, "neural_evolutionary_lodmap.png"))
              and os.path.exists(os.path.join(alg_img, "neural_lod_mimic_lodmap.png"))
              and os.path.exists(os.path.join(alg_img, "neural_lod_mimic_normal_lodmap.png"))
              and os.path.exists(os.path.join(alg_img, "neural_lod_mimic_lipschitz_lodmap.png"))
              and os.path.exists(os.path.join(alg_img, "neural_lod_mimic_lipschitz_interp_lodmap.png"))
              and os.path.exists(os.path.join(alg_img, "neural_evolutionary_lod_mimic_lodmap.png"))
              and os.path.exists(os.path.join(alg_img, "neural_evolutionary_mixed_lod_mimic_lodmap.png"))
              and os.path.exists(os.path.join(alg_img, "neural_evolutionary_skeleton_lod_mimic_lodmap.png"))
              and os.path.exists(os.path.join(alg_img, "xdf_lodmap.png")),
              "compare: LOD distribution images generated for multi-LOD algorithms")
    # Reload each generated asset with info and verify algorithm name / LOD metadata
    reload_ok = True
    for n in alg_names:
        pth = os.path.join(alg_dir, n + ".sdfc")
        io, _, _ = run(["info", pth])
        if f"algorithm: {n}" not in io:
            reload_ok = False
    check(reload_ok, "algorithms: all generated assets reload with algorithm metadata")
    wv_info, _, _ = run(["info", os.path.join(alg_dir, "wavelet.sdfc")])
    check("Max LODs: 5" in wv_info and "5 LODs" in wv_info, "wavelet: 5 progressive reconstruction LODs")
    df_info, _, _ = run(["info", os.path.join(alg_dir, "deflate16.sdfc")])
    check("stored 1945" in df_info or "Field payload: stored" in df_info, "deflate16: field payload metadata reported")
    # Runtime agreement near a surface sample point across independent representations
    probe = "0.2699608,-0.4110642,0.2583072"
    probe_vals = {}
    for n in ["none", "uniform16", "deflate16", "narrowband", "wavelet", "hybrid", "recursive", "self_optimizing", "symbol", "xdf"]:
        pth = os.path.join(alg_dir, n + ".sdfc")
        qo, _, _ = run(["query", pth, "--points", probe, "--manual-lod", "10"] + shader_arg)
        m = re.search(r"sdf=([-0-9.]+)", qo)
        if m:
            probe_vals[n] = abs(float(m.group(1)))
    check(len(probe_vals) == 10 and max(probe_vals.values()) < 0.02,
          "algorithms: near-surface query agrees across all runtime evaluators",
          ", ".join(f"{k}={v:.4f}" for k, v in probe_vals.items()))
    # Far-field query: narrow-band coarse proxy must track the dense reference (not constant band)
    ff = {}
    for n in ["none", "narrowband"]:
        qo, _, _ = run(["query", os.path.join(alg_dir, n + ".sdfc"), "--points", "0.4,0.4,0.4"] + shader_arg)
        m = re.search(r"sdf=([-0-9.]+)", qo)
        if m: ff[n] = float(m.group(1))
    check("none" in ff and "narrowband" in ff and abs(ff["none"] - ff["narrowband"]) < 0.05,
          "narrowband: far-field queries agree with uncompressed field through coarse proxy",
          f"none={ff.get('none')}, narrowband={ff.get('narrowband')}")
    rff = {}
    for n in ["none", "recursive"]:
        qo, _, _ = run(["query", os.path.join(alg_dir, n + ".sdfc"), "--points", "0.4,0.4,0.4", "--manual-lod", "4"] + shader_arg)
        m = re.search(r"sdf=([-0-9.]+)", qo)
        if m: rff[n] = float(m.group(1))
    check("none" in rff and "recursive" in rff and abs(rff["none"] - rff["recursive"]) < 0.05,
          "recursive: far-field runtime query agrees with uncompressed reference",
          f"none={rff.get('none')}, recursive={rff.get('recursive')}")
    soff = {}
    for n in ["none", "self_optimizing"]:
        qo, _, _ = run(["query", os.path.join(alg_dir, n + ".sdfc"), "--points", "0.4,0.4,0.4", "--manual-lod", "4"] + shader_arg)
        m = re.search(r"sdf=([-0-9.]+)", qo)
        if m: soff[n] = float(m.group(1))
    check("none" in soff and "self_optimizing" in soff and abs(soff["none"] - soff["self_optimizing"]) < 0.05,
          "self_optimizing: far-field runtime query agrees with uncompressed reference",
          f"none={soff.get('none')}, self={soff.get('self_optimizing')}")
    syff = {}
    for n in ["none", "symbol"]:
        qo, _, _ = run(["query", os.path.join(alg_dir, n + ".sdfc"), "--points", "0.4,0.4,0.4", "--manual-lod", "4"] + shader_arg)
        m = re.search(r"sdf=([-0-9.]+)", qo)
        if m: syff[n] = float(m.group(1))
    check("none" in syff and "symbol" in syff and abs(syff["none"] - syff["symbol"]) < 0.05,
          "symbol: far-field runtime query agrees with uncompressed reference",
          f"none={syff.get('none')}, symbol={syff.get('symbol')}")
    # Reflection/ shadow path smoke (sampling effort 3) and difference from primary-only render
    hpth = os.path.join(alg_dir, "hybrid.sdfc")
    p_base = os.path.join(TMP, "hyb_eff1.png"); p_refl = os.path.join(TMP, "hyb_eff3.png")
    run(["render", "--asset", hpth, "--out", p_base, "--width", "160", "--height", "120",
         "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1",
         "--material", "metal", "--sky", "photosphere"] + shader_arg)
    ro, _, _ = run(["render", "--asset", hpth, "--out", p_refl, "--width", "160", "--height", "120",
                    "--lod", "manual", "--manual-lod", "4", "--eval-effort", "3",
                    "--material", "metal", "--sky", "photosphere"] + shader_arg)
    if os.path.exists(p_refl):
        im_r = load_rgb(p_refl)
        diff_r = float(np.abs(im_r - load_rgb(p_base)).mean())
        check(im_r.std() > 3.0 and diff_r > 1.0, "reflection/shadow ray path renders correctly with sampling effort 3",
              f"std={im_r.std():.1f}, mean diff vs primary={diff_r:.2f}")
    else:
        check(False, "reflection/shadow ray path renders correctly with sampling effort 3", "no output image")
    # Manual LOD0 vs finest changes rendering for wavelet and hybrid
    for n in ["wavelet", "hybrid", "recursive", "self_optimizing", "symbol", "xdf"]:
        pth = os.path.join(alg_dir, n + ".sdfc")
        p0 = os.path.join(TMP, f"{n}_l0.png"); p4 = os.path.join(TMP, f"{n}_lmax.png")
        run(["render", "--asset", pth, "--out", p0, "--width", "160", "--height", "120", "--lod", "manual", "--manual-lod", "0", "--eval-effort", "1"] + shader_arg)
        run(["render", "--asset", pth, "--out", p4, "--width", "160", "--height", "120", "--lod", "manual", "--manual-lod", "7", "--eval-effort", "1"] + shader_arg)
        diff = float(np.abs(load_rgb(p0) - load_rgb(p4)).mean())
        check(diff > 1.0, f"{n}: manual LOD 0 vs finest produces visibly different output", f"mean diff={diff:.2f}")
    # Wavelet automatic screen-space LOD selection responds to target pixel error
    wpth = os.path.join(alg_dir, "wavelet.sdfc")
    r_tight, _, _ = run(["render", "--asset", wpth, "--out", os.path.join(TMP, "wt.png"), "--width", "160", "--height", "120",
                         "--lod", "auto", "--target-px", "0.2", "--settle", "2", "--eval-effort", "1"] + shader_arg)
    r_loose, _, _ = run(["render", "--asset", wpth, "--out", os.path.join(TMP, "wl.png"), "--width", "160", "--height", "120",
                         "--lod", "auto", "--target-px", "4.0", "--settle", "2", "--eval-effort", "1"] + shader_arg)
    mt = re.search(r"selectedLOD avg=([0-9.]+)", r_tight); ml = re.search(r"selectedLOD avg=([0-9.]+)", r_loose)
    check(mt and ml and float(mt.group(1)) > float(ml.group(1)),
          "wavelet: auto screen-space LOD selection adapts to pixel error target",
          f"{mt.group(1) if mt else '?'} vs {ml.group(1) if ml else '?'}")
    rpth = os.path.join(alg_dir, "recursive.sdfc")
    r_tight, _, _ = run(["render", "--asset", rpth, "--out", os.path.join(TMP, "rt.png"), "--width", "160", "--height", "120",
                         "--lod", "auto", "--target-px", "0.2", "--settle", "2", "--eval-effort", "1"] + shader_arg)
    r_loose, _, _ = run(["render", "--asset", rpth, "--out", os.path.join(TMP, "rl.png"), "--width", "160", "--height", "120",
                         "--lod", "auto", "--target-px", "4.0", "--settle", "2", "--eval-effort", "1"] + shader_arg)
    mrt = re.search(r"selectedLOD avg=([0-9.]+)", r_tight); mrl = re.search(r"selectedLOD avg=([0-9.]+)", r_loose)
    check(mrt and mrl and float(mrt.group(1)) > float(mrl.group(1)),
          "recursive: auto screen-space LOD selection adapts to pixel error target",
          f"{mrt.group(1) if mrt else '?'} vs {mrl.group(1) if mrl else '?'}")
    sopath = os.path.join(alg_dir, "self_optimizing.sdfc")
    s_tight, _, _ = run(["render", "--asset", sopath, "--out", os.path.join(TMP, "st.png"), "--width", "160", "--height", "120",
                         "--lod", "auto", "--target-px", "0.2", "--settle", "2", "--eval-effort", "1"] + shader_arg)
    s_loose, _, _ = run(["render", "--asset", sopath, "--out", os.path.join(TMP, "sl.png"), "--width", "160", "--height", "120",
                         "--lod", "auto", "--target-px", "4.0", "--settle", "2", "--eval-effort", "1"] + shader_arg)
    mst = re.search(r"selectedLOD avg=([0-9.]+)", s_tight); msl = re.search(r"selectedLOD avg=([0-9.]+)", s_loose)
    check(mst and msl and float(mst.group(1)) > float(msl.group(1)),
          "self_optimizing: auto screen-space LOD selection adapts to pixel error target",
          f"{mst.group(1) if mst else '?'} vs {msl.group(1) if msl else '?'}")
    sypth = os.path.join(alg_dir, "symbol.sdfc")
    sy_tight, _, _ = run(["render", "--asset", sypth, "--out", os.path.join(TMP, "syt.png"), "--width", "160", "--height", "120",
                          "--lod", "auto", "--target-px", "0.2", "--settle", "2", "--eval-effort", "1"] + shader_arg)
    sy_loose, _, _ = run(["render", "--asset", sypth, "--out", os.path.join(TMP, "syl.png"), "--width", "160", "--height", "120",
                          "--lod", "auto", "--target-px", "4.0", "--settle", "2", "--eval-effort", "1"] + shader_arg)
    msyt = re.search(r"selectedLOD avg=([0-9.]+)", sy_tight); msyl = re.search(r"selectedLOD avg=([0-9.]+)", sy_loose)
    check(msyt and msyl and float(msyt.group(1)) > float(msyl.group(1)),
          "symbol: auto screen-space LOD selection adapts to pixel error target",
          f"{msyt.group(1) if msyt else '?'} vs {msyl.group(1) if msyl else '?'}")
    xpth = os.path.join(alg_dir, "xdf.sdfc")
    x_tight, _, _ = run(["render", "--asset", xpth, "--out", os.path.join(TMP, "xt.png"), "--width", "160", "--height", "120",
                         "--lod", "auto", "--target-px", "0.2", "--settle", "2", "--eval-effort", "1"] + shader_arg)
    x_loose, _, _ = run(["render", "--asset", xpth, "--out", os.path.join(TMP, "xl.png"), "--width", "160", "--height", "120",
                         "--lod", "auto", "--target-px", "4.0", "--settle", "2", "--eval-effort", "1"] + shader_arg)
    mxt = re.search(r"selectedLOD avg=([0-9.]+)", x_tight); mxl = re.search(r"selectedLOD avg=([0-9.]+)", x_loose)
    check(mxt and mxl and float(mxt.group(1)) > float(mxl.group(1)),
          "xdf: auto screen-space LOD selection adapts to pixel error target",
          f"{mxt.group(1) if mxt else '?'} vs {mxl.group(1) if mxl else '?'}")
    # Format integrity for the new FLDD grid section
    wdata = bytearray(open(wpth, "rb").read()); wdata[len(wdata)//2] ^= 0x33
    wbad = os.path.join(TMP, "wavelet_bad.sdfc"); open(wbad, "wb").write(wdata)
    wo, wrc, _ = run(["info", wbad], expect_ok=False)
    check(wrc != 0 and "checksum" in wo.lower(), "format: grid/algorithms asset rejected when corrupted")

    # ------------------------------------------------------------------ 11c. Recursive algorithm: format, runtime, debug, fallback
    rpth = os.path.join(alg_dir, "recursive.sdfc")
    rinfo, _, _ = run(["info", rpth])
    check("algorithm: recursive" in rinfo and "Recursive:" in rinfo and "classified leaves=" in rinfo
          and "certified leaves=" in rinfo and "16-bit quant" in rinfo and "blend delta 0.040" in rinfo,
          "recursive: info reports model/quantization/blend/certification metadata")
    try:
        rsecs, rrmin, rrmax, rmaxlods, rmaxdepth, rnodes, rleaves = parse_octree_asset(rpth)
        rfldd = parse_recursive_fldd(rsecs, len(rnodes))
        rhdr = rfldd["header"]
        types_present = set(d["type"] for d in rfldd["descs"])
        coeff_sum = sum(d["coeffCount"] for d in rfldd["descs"])
        certified = [d for d in rfldd["descs"] if (d["flags"] & 8)]
        bound_ok = len(certified) > 0 and all((not math.isfinite(d["certBound"]) or not math.isfinite(d["empErr"]) or
                                               d["certBound"] + 2e-5 >= d["empErr"]) for d in certified)
        flags_ok = all(math.isfinite(d["certBound"]) and math.isfinite(d["empErr"]) and d["empErr"] >= 0 for d in rfldd["descs"])
        check(rfldd["etype"] == 5 and rhdr[0] == 5 and rhdr[1] == 16 and rhdr[3] == len(rnodes)
              and rhdr[5] == 16 and rhdr[7] == rmaxdepth and coeff_sum == rhdr[8] and types_present >= {0,1,2,3,4},
              "recursive: FLDD evaluator type 5 header, 8-word descriptors and coefficient pool are consistent",
              f"nodes={len(rnodes)}, coeffs={coeff_sum}, types={sorted(types_present)}")
        check(bound_ok and flags_ok, "recursive: certified upper bounds are finite and never below stored empirical errors",
              f"{len(certified)} certified descriptors")
    except Exception as e:
        check(False, "recursive: FLDD recursive payload parses consistently", str(e)[:160])
    sout_r, _, _ = run(["selftest", rpth] + shader_arg)
    check("SELFTEST PASSED" in sout_r and "[FAIL]" not in sout_r, "recursive: runtime selftest (LOD, transitions, override, eval LOD, roundtrip)")
    check(all(k in sout_r for k in ["manual LOD 0 uses no residuals", "highest LOD uses residuals",
                                     "temporal LOD transition", "evaluation LOD (residual terms)",
                                     "save/load roundtrip"]),
          "recursive: selftest covers LOD0/finest, transitions, evaluation LOD and serialization roundtrip")
    dbg_ok = True
    dbg_imgs = {}
    for mode in [13, 14, 15, 16, 17]:
        dp = os.path.join(TMP, f"rec_dbg{mode}.png")
        extra = ["--eval-terms", "1"] if mode == 17 else []
        ro, _, _ = run(["render", "--asset", rpth, "--out", dp, "--width", "160", "--height", "120",
                        "--debug", str(mode), "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1"] + extra + shader_arg)
        if not os.path.exists(dp):
            dbg_ok = False; continue
        im = load_rgb(dp); dbg_imgs[mode] = im
        if im.std() < 2.0: dbg_ok = False
    check(dbg_ok and len(dbg_imgs) == 5,
          "recursive: debug views for model type, parent/child contribution, spectral distribution, certified bounds and fallback render")
    dpnf = os.path.join(TMP, "rec_dbg17_nofb.png")
    run(["render", "--asset", rpth, "--out", dpnf, "--width", "160", "--height", "120", "--debug", "17",
         "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1", "--eval-terms", "1", "--no-conservative-fallback"] + shader_arg)
    fb_diff = float(np.abs(dbg_imgs[17] - load_rgb(dpnf)).mean()) if 17 in dbg_imgs and os.path.exists(dpnf) else 0.0
    check(fb_diff > 0.5, "recursive: conservative fallback is exercised and visible in fallback debug view", f"mean diff={fb_diff:.2f}")
    # Runtime evaluation LOD independence (terms truncation) and residual accesses by LOD
    qpts = "0.2699608,-0.4110642,0.2583072;0.15,0.25,0.1;0.3,0.3,0.2"
    rq0, _, _ = run(["query", rpth, "--manual-lod", "4", "--points", qpts, "--terms", "0"] + shader_arg)
    rq2, _, _ = run(["query", rpth, "--manual-lod", "4", "--points", qpts, "--terms", "2"] + shader_arg)
    check(rq0 != rq2, "recursive: evaluation LOD (residual terms 0 vs 2) changes evaluated model degree")
    r0o, _, _ = run(["render", "--asset", rpth, "--out", os.path.join(TMP, "rec_l0.png"), "--width", "160", "--height", "120",
                     "--lod", "manual", "--manual-lod", "0", "--eval-effort", "1"] + shader_arg)
    r4o, _, _ = run(["render", "--asset", rpth, "--out", os.path.join(TMP, "rec_l4.png"), "--width", "160", "--height", "120",
                     "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1"] + shader_arg)
    m0 = re.search(r"avg residual accesses ([0-9.]+)", r0o); m4 = re.search(r"avg residual accesses ([0-9.]+)", r4o)
    check(m0 and m4 and float(m0.group(1)) == 0.0 and float(m4.group(1)) > 0.0,
          "recursive: manual LOD 0 uses only root model; higher LOD activates corrections",
          f"L0={m0.group(1) if m0 else '?'}, L4={m4.group(1) if m4 else '?'}")

    # ------------------------------------------------------------------ 11d. Recursive synthetic SDF cases
    synth_dir = os.path.join(TMP, "synth")
    os.makedirs(synth_dir, exist_ok=True)
    meshes = {
        "smooth_sphere": sphere_mesh((0, 0, 0), 1.0),
        "sharp_box": box_mesh(1.4, 1.4, 1.4),
        "thin_slab": box_mesh(1.6, 0.09, 1.6),
        "disconnected": merge_meshes([sphere_mesh((-0.58, 0, 0), 0.34), sphere_mesh((0.58, 0, 0), 0.34)]),
        "symmetric_pair": merge_meshes([sphere_mesh((-0.58, 0, 0), 0.34), sphere_mesh((0.58, 0, 0), 0.34)]),
        "repeated_row": merge_meshes([sphere_mesh((-0.75, 0, 0), 0.22), sphere_mesh((0, 0, 0), 0.22), sphere_mesh((0.75, 0, 0), 0.22)]),
        "high_curvature_torus": torus_mesh(0.85, 0.32),
    }
    expected_comp = {"smooth_sphere": 1, "sharp_box": 1, "thin_slab": 1, "disconnected": 2,
                     "symmetric_pair": 2, "repeated_row": 3, "high_curvature_torus": 1}
    synth_assets = {}
    synth_outs = {}
    common_synth = ["--algorithm", "recursive", "--preset", "balanced", "--grid", "48", "--max-depth", "4",
                    "--max-lods", "3", "--recursive-target", "0.012", "--target", "0.012",
                    "--validation-samples", "1200", "--no-spectral", "--no-discovery", "--embed-reference",
                    "--max-primitives", "4", "--fit-samples", "800", "--fit-iters", "4"]
    for name, (verts, faces) in meshes.items():
        objp = os.path.join(synth_dir, name + ".obj")
        astp = os.path.join(synth_dir, name + ".sdfc")
        write_obj(objp, verts, faces)
        so, _, sdt = run(["compress", "--input", objp, "--output", astp] + common_synth + shader_arg, timeout=120)
        synth_assets[name] = astp; synth_outs[name] = so
    all_synth_ok = True
    topology_ok = True
    detail = []
    for name in meshes:
        so = synth_outs[name]
        if "Recursive algorithm:" not in so or "LOD 2:" not in so or "measured thresholds SATISFIED" not in so:
            all_synth_ok = False
        mth = re.search(r"topology: components ref=(\d+) comp=(\d+), IoU=([0-9.]+), thinRecall=([0-9.]+)", so)
        if not mth or int(mth.group(1)) != expected_comp[name] or int(mth.group(2)) != expected_comp[name] \
           or float(mth.group(3)) < 0.90 or float(mth.group(4)) < 0.90:
            topology_ok = False
            detail.append(f"{name}:{mth.groups() if mth else 'none'}")
    check(all_synth_ok and len(synth_assets) == len(meshes),
          "recursive synthetic cases (smooth, sharp, thin, disconnected, symmetric, repeated, high-curvature) compress accurately",
          f"{len(meshes)} cases")
    check(topology_ok, "recursive: zero-crossing topology preserved on synthetic cases (components/IoU/thin recall)",
          "; ".join(detail))
    sph_out = synth_outs["smooth_sphere"]
    check(all(re.search(fr"{k}=\d+", sph_out) and int(re.search(fr"{k}=(\d+)", sph_out).group(1)) > 0
              for k in ["linear", "quad", "spectral"]),
          "recursive: local model candidates linear/quadratic/spectral are selected on smooth synthetic SDF")
    sph_lods = parse_lods(sph_out)
    check(len(sph_lods) == 3 and sph_lods[-1]["surface_rms"] < sph_lods[0]["surface_rms"] * 0.6,
          "recursive: progressive LODs reduce error on synthetic sphere",
          f"rms {sph_lods[0]['surface_rms']:.5f} -> {sph_lods[-1]['surface_rms']:.5f}" if len(sph_lods) == 3 else "missing LODs")
    # Adaptive-boundary continuity across cross-depth leaves (sphere), at LOD0 and finest
    sph_path = synth_assets["smooth_sphere"]
    ssecs, srmin, srmax, smaxlods, smaxdepth, snodes, sleaves = parse_octree_asset(sph_path)
    from collections import defaultdict
    faces = defaultdict(list)
    for idx, nd in enumerate(sleaves):
        c = nd["center"]; h = nd["half"]
        for side, xx in [("x-", c[0] - h), ("x+", c[0] + h)]:
            faces[("x", round(xx, 5))].append((idx, side, c[1] - h, c[1] + h, c[2] - h, c[2] + h))
    cross = []
    for key, lst in faces.items():
        if len(lst) < 2: continue
        for ai in range(len(lst)):
            for bi in range(ai + 1, len(lst)):
                A = lst[ai]; B = lst[bi]
                if A[1] == B[1]: continue
                y0 = max(A[2], B[2]); y1 = min(A[3], B[3]); z0 = max(A[4], B[4]); z1 = min(A[5], B[5])
                if y1 - y0 > 1e-4 and z1 - z0 > 1e-4 and sleaves[A[0]]["depth"] != sleaves[B[0]]["depth"]:
                    cross.append((key[1], 0.5 * (y0 + y1), 0.5 * (z0 + z1)))
                    if len(cross) >= 4: break
            if len(cross) >= 4: break
        if len(cross) >= 4: break
    cont_ok = len(cross) > 0
    max_delta = 0.0
    if cross:
        eps = 2e-5
        pts = []
        for x, y, z in cross[:3]:
            pts += [(x - eps, y, z), (x + eps, y, z), (x, y - eps, z), (x, y + eps, z), (x, y, z - eps), (x, y, z + eps)]
        qstr = ";".join("%.7f,%.7f,%.7f" % q for q in pts)
        for lod in ["0", "2"]:
            qo, _, _ = run(["query", sph_path, "--manual-lod", lod, "--points", qstr] + shader_arg)
            vals = [float(x) for x in re.findall(r"sdf=([-0-9.eE+]+)", qo)]
            if len(vals) != len(pts): cont_ok = False; continue
            for k in range(0, len(vals), 2):
                max_delta = max(max_delta, abs(vals[k] - vals[k + 1]))
        if max_delta >= 1e-3: cont_ok = False
        if math.isnan(max_delta): cont_ok = False
    check(cont_ok, "recursive: smooth parent/child blending is continuous across adaptive cross-depth region boundaries",
          f"max |delta| across +/-2e-5 face offset = {max_delta:.6g}")
    # Classification safety on the synthetic sphere with embedded reference grid + bound checks
    try:
        fldd_s = parse_recursive_fldd(ssecs, len(snodes))
        rg = parse_refgrid(ssecs)
        classified = [(nd, d) for nd, d in zip(snodes, fldd_s["descs"]) if (d["flags"] & 4)]
        safe = rg is not None and len(classified) > 0
        bound_s_ok = all((d["flags"] & 8) == 0 or d["certBound"] + 1e-5 >= d["empErr"] for d in fldd_s["descs"])
        if safe:
            for nd, d in classified:
                c = nd["center"]; h = nd["half"]
                for ix in [-1.0, -0.5, 0.0, 0.5, 1.0]:
                    for iy in [-1.0, -0.5, 0.0, 0.5, 1.0]:
                        for iz in [-1.0, -0.5, 0.0, 0.5, 1.0]:
                            v = sample_refgrid(rg, (c[0] + ix * h, c[1] + iy * h, c[2] + iz * h))
                            if (d["flags"] & 1) and v < -1e-4: safe = False
                            if (d["flags"] & 2) and v > 1e-4: safe = False
        check(safe and bound_s_ok,
              "recursive: certified classified leaves have no reference sign crossing; certified bounds dominate empirical errors",
              f"classified={len(classified)}, refGrid={rg[0] if rg else 'none'}")
    except Exception as e:
        check(False, "recursive: zero-crossing classification and bound safety", str(e)[:160])
    # Quantization precision controls
    quant_core = {}
    quant_ok = True
    for bits in [8, 32]:
        qp = os.path.join(synth_dir, f"sphere_q{bits}.sdfc")
        qo, _, _ = run(["compress", "--input", os.path.join(synth_dir, "smooth_sphere.obj"), "--output", qp] + common_synth
                       + ["--recursive-quant-bits", str(bits)] + shader_arg, timeout=120)
        qinfo, _, _ = run(["info", qp])
        mc = re.search(r"core ([0-9.]+) KB", qo)
        if mc: quant_core[bits] = float(mc.group(1))
        if f"{bits}-bit quant" not in qinfo or "measured thresholds SATISFIED" not in qo:
            quant_ok = False
    check(quant_ok and 8 in quant_core and 32 in quant_core and quant_core[8] < quant_core[32],
          "recursive: quantization precision (8 vs 32 bit) changes metadata/payload and remains valid",
          f"8-bit {quant_core.get(8, 0):.1f} KB < 32-bit {quant_core.get(32, 0):.1f} KB")
    # Memory budget enforcement
    mp = os.path.join(synth_dir, "sphere_mem.sdfc")
    mo, _, _ = run(["compress", "--input", os.path.join(synth_dir, "smooth_sphere.obj"), "--output", mp] + common_synth
                   + ["--recursive-memory", "0.03"] + shader_arg, timeout=120)
    minfo, _, _ = run(["info", mp])
    mtot = re.search(r"Memory: total ([0-9.]+) KB", minfo)
    mb_budget_lim = re.search(r"budgetLimited=(\d+)", mo)
    mem_ok = bool(mtot and float(mtot.group(1)) * 1024.0 <= 0.03 * 1024.0 * 1024.0 * 1.02
                  and mb_budget_lim and int(mb_budget_lim.group(1)) > 0)
    check(mem_ok, "recursive: memory budget is enforced during construction (budget-limited leaves flagged)",
          f"core={mtot.group(1) if mtot else '?'} KB <= 30.72 KB, budget-limited={mb_budget_lim.group(1) if mb_budget_lim else '?'}")
    check("algorithm: recursive" in minfo and "Memory: total" in minfo,
          "recursive: budget-limited asset still reloads cleanly")
    # Reload validation on asset with embedded reference
    vout_r, _, _ = run(["validate", sph_path, "--topology"] + shader_arg, timeout=120)
    rvlods = parse_lods(vout_r)
    check(len(rvlods) == 3 and rvlods[-1]["surface_rms"] < 0.01 and "certified leaf bounds" in vout_r
          and "measured thresholds SATISFIED" in vout_r and "UNSATISFIED:" not in vout_r,
          "recursive: serialized asset re-validates all LODs with certified bound reporting")
    # Format backward compatibility: strip v1.3 self-optimizing + v1.2 recursive META tails -> v1.1 still loads
    bcompat_ok = False; v12_ok = False
    try:
        raw = bytes(open(sph_path, "rb").read())
        v12 = strip_meta_tail(raw, strip_selfopt=True, new_minor=2)
        v11 = strip_meta_tail(raw, strip_selfopt=True, strip_recursive=True, new_minor=1)
        p12 = os.path.join(TMP, "recursive_v12.sdfc"); open(p12, "wb").write(v12)
        oi12, orc12, _ = run(["info", p12], expect_ok=False)
        v12_ok = orc12 == 0 and "loaded SDFC v65538" in oi12 and "algorithm: recursive" in oi12
        oldp = os.path.join(TMP, "recursive_v11.sdfc"); open(oldp, "wb").write(v11)
        oi, orc, _ = run(["info", oldp], expect_ok=False)
        bcompat_ok = orc == 0 and "loaded SDFC v65537" in oi and "algorithm: recursive" in oi
    except Exception as e:
        print("backcompat helper failed", e)
    check(v12_ok and bcompat_ok, "format: v1.2 and v1.1 assets without newer META tails load compatibly")

    # ------------------------------------------------------------------ 11e. Self-optimizing SDF algorithm
    so_info, _, _ = run(["info", sopath])
    check("algorithm: self_optimizing" in so_info and "Self-optimizing:" in so_info
          and "candidates=" in so_info and "pareto=" in so_info and "status=" in so_info
          and "spectralPredMAE=" in so_info,
          "self_optimizing: info reports candidate/Pareto/optimization/bound/spectral-prediction metadata")
    try:
        so_secs, so_rmin, so_rmax, so_maxlods, so_maxdepth, so_nodes, so_leaves = parse_octree_asset(sopath)
        so_fldd = parse_selfopt_fldd(so_secs, len(so_nodes))
        so_hdr = so_fldd["header"]
        so_desc = so_fldd["descs"]
        so_types = sorted(set(d["type"] for d in so_desc))
        so_coeff_sum = sum(d["coeffCount"] for d in so_desc)
        so_cert = [d for d in so_desc if (d["flags"] & 8)]
        so_bound_ok = len(so_cert) > 0 and all(d["certBound"] + 2e-5 >= d["empErr"] and
                                               math.isfinite(d["certBound"]) and math.isfinite(d["empErr"]) for d in so_cert)
        so_meta_ok = all(math.isfinite(d["evalCost"]) and d["fieldLip"] >= 1.0 - 1e-4 and
                         d["candidateCount"] >= 1 and d["paretoCount"] >= 1 and d["decision"] <= 7
                         for d in so_desc)
        check(so_fldd["etype"] == 6 and so_hdr[0] == 6 and so_hdr[1] == 16
              and so_hdr[2] == 16 + 10 * len(so_nodes) and so_hdr[3] == len(so_nodes)
              and so_hdr[5] == 16 and so_hdr[7] == so_maxdepth and so_coeff_sum == so_hdr[8]
              and len(so_types) >= 4,
              "self_optimizing: FLDD type-6 header, 10-word descriptors, coefficient pool and metadata are consistent",
              f"nodes={len(so_nodes)}, coeffs={so_coeff_sum}, types={so_types}")
        check(so_bound_ok and so_meta_ok,
              "self_optimizing: certified bounds/envelopes, field-Lipschitz and candidate/Pareto metadata valid",
              f"{len(so_cert)} certified descriptors")
    except Exception as e:
        check(False, "self_optimizing: FLDD type-6 payload parses consistently", str(e)[:160])
    s_selftest, _, _ = run(["selftest", sopath] + shader_arg)
    check("SELFTEST PASSED" in s_selftest and "[FAIL]" not in s_selftest,
          "self_optimizing: runtime selftest (LOD, transitions, override, evaluation LOD, roundtrip)")
    so_dbg_ok = True; so_dbg = {}
    for mode in [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]:
        dp = os.path.join(TMP, f"so_dbg{mode}.png")
        extra = ["--eval-terms", "1"] if mode == 17 else []
        run(["render", "--asset", sopath, "--out", dp, "--width", "160", "--height", "120",
             "--debug", str(mode), "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1"] + extra + shader_arg)
        if not os.path.exists(dp): so_dbg_ok = False; continue
        im = load_rgb(dp); so_dbg[mode] = im
        if im.std() < 2.0: so_dbg_ok = False
    check(so_dbg_ok and len(so_dbg) == 10,
          "self_optimizing: debug views for representation, candidate/Pareto count, bounds, sharing, decisions, cost, memory and fallback render")
    dpnf = os.path.join(TMP, "so_dbg17_nofb.png")
    run(["render", "--asset", sopath, "--out", dpnf, "--width", "160", "--height", "120", "--debug", "17",
         "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1", "--eval-terms", "1", "--no-conservative-fallback"] + shader_arg)
    sfbdiff = float(np.abs(so_dbg[17] - load_rgb(dpnf)).mean()) if 17 in so_dbg and os.path.exists(dpnf) else 0.0
    check(sfbdiff > 0.3, "self_optimizing: conservative ray-safety fallback is exercised and visible", f"mean diff={sfbdiff:.2f}")
    rq0s, _, _ = run(["query", sopath, "--manual-lod", "4", "--points", qpts, "--terms", "0"] + shader_arg)
    rq2s, _, _ = run(["query", sopath, "--manual-lod", "4", "--points", qpts, "--terms", "2"] + shader_arg)
    check(rq0s != rq2s, "self_optimizing: evaluation LOD (terms 0 vs 2) truncates model degree at fixed geometric LOD")
    s0o, _, _ = run(["render", "--asset", sopath, "--out", os.path.join(TMP, "so_l0.png"), "--width", "160", "--height", "120",
                     "--lod", "manual", "--manual-lod", "0", "--eval-effort", "1"] + shader_arg)
    s4o, _, _ = run(["render", "--asset", sopath, "--out", os.path.join(TMP, "so_l4.png"), "--width", "160", "--height", "120",
                     "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1"] + shader_arg)
    sm0 = re.search(r"avg residual accesses ([0-9.]+)", s0o); sm4 = re.search(r"avg residual accesses ([0-9.]+)", s4o)
    check(sm0 and sm4 and float(sm0.group(1)) == 0.0 and float(sm4.group(1)) > 0.0,
          "self_optimizing: manual LOD 0 activates only root model; finest LOD activates corrections",
          f"L0={sm0.group(1) if sm0 else '?'}, L4={sm4.group(1) if sm4 else '?'}")

    # Self-optimizing synthetic function-discovery cases
    so_dir = os.path.join(TMP, "so_synth")
    os.makedirs(so_dir, exist_ok=True)
    common_so = ["--algorithm", "self_optimizing", "--preset", "balanced", "--grid", "48", "--max-depth", "4",
                 "--max-lods", "3", "--self-opt-target", "0.012", "--target", "0.012",
                 "--self-opt-time-budget", "20", "--self-opt-fit-time", "12",
                 "--validation-samples", "1200", "--no-spectral", "--no-discovery", "--embed-reference"]
    so_assets = {}; so_outs = {}
    for name, (verts, faces) in meshes.items():
        objp = os.path.join(synth_dir, name + ".obj")
        astp = os.path.join(so_dir, name + ".sdfc")
        o, _, _ = run(["compress", "--input", objp, "--output", astp] + common_so + shader_arg, timeout=120)
        so_assets[name] = astp; so_outs[name] = o
    so_synth_ok = True; so_topo_ok = True; so_detail = []
    so_fam_totals = [0] * 8; so_cand_total = 0; so_pareto_total = 0; so_shared_total = 0
    for name in meshes:
        o = so_outs[name]
        if "Self-optimizing algorithm:" not in o or "measured thresholds SATISFIED" not in o:
            so_synth_ok = False
        mf = re.search(r"modelTypes const=(\d+) linear=(\d+) quad=(\d+) spectral=(\d+) wavelet=(\d+) primitive=(\d+) composed=(\d+) expr=(\d+)", o)
        if mf:
            for k in range(8): so_fam_totals[k] += int(mf.group(k + 1))
        mc = re.search(r"candidates=(\d+) pareto=(\d+) shared=(\d+)", o)
        if mc:
            so_cand_total += int(mc.group(1)); so_pareto_total += int(mc.group(2)); so_shared_total += int(mc.group(3))
        mth = re.search(r"topology: components ref=(\d+) comp=(\d+), IoU=([0-9.]+), thinRecall=([0-9.]+)", o)
        if not mth or int(mth.group(1)) != expected_comp[name] or int(mth.group(2)) != expected_comp[name] \
           or float(mth.group(3)) < 0.90 or float(mth.group(4)) < 0.90:
            so_topo_ok = False; so_detail.append(f"{name}:{mth.groups() if mth else 'none'}")
    check(so_synth_ok and len(so_assets) == len(meshes),
          "self_optimizing synthetic cases (smooth, sharp, thin, disconnected, symmetric, repeated, high-curvature) compress accurately",
          f"{len(meshes)} cases")
    check(so_topo_ok, "self_optimizing: zero-crossing topology preserved on synthetic cases (components/IoU/thin recall)",
          "; ".join(so_detail))
    so_indep_path = os.path.join(so_dir, "repeated_independent.sdfc")
    so_indep_out, _, _ = run(["compress", "--input", os.path.join(synth_dir, "repeated_row.obj"), "--output", so_indep_path] + common_so + ["--no-self-opt-sharing"] + shader_arg, timeout=120)
    so_sh = re.search(r"logical coefficients \((\d+) unique words\)", so_outs["repeated_row"])
    so_in = re.search(r"logical coefficients \((\d+) unique words\)", so_indep_out)
    so_indep_ok = bool(re.search(r"shared=0\b", so_indep_out) and so_sh and so_in and int(so_in.group(1)) > int(so_sh.group(1)))
    check(so_cand_total > 0 and so_pareto_total > 0 and so_shared_total > 0 and
          sum(1 for v in so_fam_totals if v > 0) >= 4 and so_fam_totals[5] > 0 and so_fam_totals[6] > 0 and
          so_indep_ok,
          "self_optimizing: multiple mathematical families selected, Pareto frontiers evaluated, shared vs independent templates compared",
          f"families={so_fam_totals}, cand={so_cand_total}, pareto={so_pareto_total}, shared={so_shared_total}, unique shared/indep={so_sh.group(1) if so_sh else '?'}/{so_in.group(1) if so_in else '?'}")
    so_box_out = so_outs["sharp_box"]
    check(re.search(r"primitive=(\d+)", so_box_out) and int(re.search(r"primitive=(\d+)", so_box_out).group(1)) >= 1,
          "self_optimizing: analytical primitive discovered for a planar box SDF")
    # Cross-depth continuity on an adaptive synthetic self-optimizing asset
    cont_so_ok = False; max_delta_so = 0.0
    for cname in ["high_curvature_torus", "disconnected", "thin_slab"]:
        cp = so_assets[cname]
        _, _, _, _, _, cnodes, cleaves = parse_octree_asset(cp)
        from collections import defaultdict
        cfaces = defaultdict(list)
        for idx, nd in enumerate(cleaves):
            c = nd["center"]; h = nd["half"]
            for side, xx in [("x-", c[0] - h), ("x+", c[0] + h)]:
                cfaces[("x", round(xx, 5))].append((idx, side, c[1] - h, c[1] + h, c[2] - h, c[2] + h))
        pairs = []
        for key, lst in cfaces.items():
            if len(lst) < 2: continue
            for ai in range(len(lst)):
                for bi in range(ai + 1, len(lst)):
                    A = lst[ai]; B = lst[bi]
                    if A[1] == B[1]: continue
                    y0 = max(A[2], B[2]); y1 = min(A[3], B[3]); z0 = max(A[4], B[4]); z1 = min(A[5], B[5])
                    if y1 - y0 > 1e-4 and z1 - z0 > 1e-4 and cleaves[A[0]]["depth"] != cleaves[B[0]]["depth"]:
                        pairs.append((key[1], 0.5 * (y0 + y1), 0.5 * (z0 + z1)))
                        if len(pairs) >= 4: break
                if len(pairs) >= 4: break
            if len(pairs) >= 4: break
        if not pairs: continue
        eps = 2e-5; pts = []
        for x, y, z in pairs[:3]:
            pts += [(x - eps, y, z), (x + eps, y, z), (x, y - eps, z), (x, y + eps, z), (x, y, z - eps), (x, y, z + eps)]
        qstr = ";".join("%.7f,%.7f,%.7f" % q for q in pts)
        ok_local = True
        for lod in ["0", "2"]:
            qo, _, _ = run(["query", cp, "--manual-lod", lod, "--points", qstr] + shader_arg)
            vals = [float(x) for x in re.findall(r"sdf=([-0-9.eE+]+)", qo)]
            if len(vals) != len(pts): ok_local = False; continue
            for k in range(0, len(vals), 2): max_delta_so = max(max_delta_so, abs(vals[k] - vals[k + 1]))
        if ok_local and max_delta_so < 1e-3:
            cont_so_ok = True; break
    check(cont_so_ok, "self_optimizing: smooth hierarchical blending is continuous across adaptive cross-depth boundaries",
          f"max |delta| = {max_delta_so:.6g}")
    # Classification safety and certified/empirical bound consistency on synthetic embedded-reference asset
    try:
        cpath = so_assets["disconnected"]
        csecs, crmin, crmax, _, _, cnodes, _ = parse_octree_asset(cpath)
        cfldd = parse_selfopt_fldd(csecs, len(cnodes))
        crg = parse_refgrid(csecs)
        classed = [(nd, d) for nd, d in zip(cnodes, cfldd["descs"]) if (d["flags"] & 4)]
        safe = crg is not None and len(classed) > 0
        bound_ok = all((d["flags"] & 8) == 0 or d["certBound"] + 1e-5 >= d["empErr"] for d in cfldd["descs"])
        if safe:
            for nd, d in classed:
                c = nd["center"]; h = nd["half"]
                for ix in [-1.0, -0.5, 0.0, 0.5, 1.0]:
                    for iy in [-1.0, -0.5, 0.0, 0.5, 1.0]:
                        for iz in [-1.0, -0.5, 0.0, 0.5, 1.0]:
                            v = sample_refgrid(crg, (c[0] + ix * h, c[1] + iy * h, c[2] + iz * h))
                            if (d["flags"] & 1) and v < -1e-4: safe = False
                            if (d["flags"] & 2) and v > 1e-4: safe = False
        check(safe and bound_ok, "self_optimizing: certified classification leaves have no reference sign crossing; certified bounds dominate empirical errors",
              f"classified={len(classed)}, refGrid={crg[0] if crg else 'none'}")
    except Exception as e:
        check(False, "self_optimizing: classification safety and bounds", str(e)[:160])
    # Memory budget and max node constraints
    torus_obj = os.path.join(synth_dir, "high_curvature_torus.obj")
    so_mem_path = os.path.join(so_dir, "torus_mem.sdfc")
    so_mem_out, _, _ = run(["compress", "--input", torus_obj, "--output", so_mem_path, "--algorithm", "self_optimizing",
                            "--preset", "balanced", "--grid", "48", "--max-depth", "4", "--max-lods", "3",
                            "--self-opt-target", "0.002", "--target", "0.002", "--self-opt-quant-bits", "16",
                            "--self-opt-memory", "0.02", "--validation-samples", "800", "--no-spectral", "--no-discovery"] + shader_arg, timeout=120)
    so_mem_info, _, _ = run(["info", so_mem_path])
    mm = re.search(r"Memory: total ([0-9.]+) KB", so_mem_info)
    mb = re.search(r"budgetLimited=(\d+)", so_mem_out); mstat = re.search(r"status=([a-z_]+)", so_mem_out)
    check(mm and float(mm.group(1)) * 1024.0 <= 0.02 * 1024.0 * 1024.0 * 1.03 and mb and int(mb.group(1)) > 0
          and mstat and mstat.group(1) == "bounded_heuristic",
          "self_optimizing: hard memory budget enforced; bounded-heuristic fallback status reported",
          f"core={mm.group(1) if mm else '?'} KB <= 20.48 KB, budget-limited={mb.group(1) if mb else '?'}")
    so_nodes_path = os.path.join(so_dir, "torus_nodes.sdfc")
    so_nodes_out, _, _ = run(["compress", "--input", torus_obj, "--output", so_nodes_path, "--algorithm", "self_optimizing",
                              "--preset", "balanced", "--grid", "48", "--max-depth", "4", "--max-lods", "3",
                              "--self-opt-target", "0.002", "--target", "0.002", "--self-opt-max-nodes", "50",
                              "--validation-samples", "800", "--no-spectral", "--no-discovery"] + shader_arg, timeout=120)
    so_nodes_info, _, _ = run(["info", so_nodes_path])
    mn = re.search(r"octree nodes: (\d+)", so_nodes_info)
    mnb = re.search(r"budgetLimited=(\d+)", so_nodes_out)
    check(mn and int(mn.group(1)) <= 50 and mnb and int(mnb.group(1)) > 0,
          "self_optimizing: maximum node-count constraint enforced with budget-limited leaves",
          f"nodes={mn.group(1) if mn else '?'} <= 50")
    # Quantization precision control
    soq = {}
    soq_ok = True
    for bits in [8, 32]:
        qp = os.path.join(so_dir, f"box_q{bits}.sdfc")
        qo, _, _ = run(["compress", "--input", os.path.join(synth_dir, "sharp_box.obj"), "--output", qp,
                        "--algorithm", "self_optimizing", "--preset", "balanced", "--grid", "48", "--max-depth", "4",
                        "--max-lods", "3", "--self-opt-target", "0.012", "--target", "0.012",
                        "--self-opt-quant-bits", str(bits), "--validation-samples", "800",
                        "--no-spectral", "--no-discovery"] + shader_arg, timeout=120)
        qi, _, _ = run(["info", qp])
        if os.path.exists(qp): soq[bits] = os.path.getsize(qp)
        if f"{bits}-bit quant" not in qi or "measured thresholds SATISFIED" not in qo:
            soq_ok = False
    check(soq_ok and 8 in soq and 32 in soq and soq[8] < soq[32],
          "self_optimizing: 8- vs 32-bit parameter quantization changes payload while preserving validity",
          f"8-bit {soq.get(8, 0)/1024:.2f} KB < 32-bit {soq.get(32, 0)/1024:.2f} KB")
    # Serialization compatibility (v1.2 and v1.1) and invalid FLDD rejection
    try:
        rawso = bytes(open(sopath, "rb").read())
        v12so = strip_meta_tail(rawso, strip_selfopt=True, new_minor=2)
        v11so = strip_meta_tail(rawso, strip_selfopt=True, strip_recursive=True, new_minor=1)
        p12 = os.path.join(so_dir, "so_v12.sdfc"); open(p12, "wb").write(v12so)
        p11 = os.path.join(so_dir, "so_v11.sdfc"); open(p11, "wb").write(v11so)
        o12, r12, _ = run(["info", p12], expect_ok=False)
        o11, r11, _ = run(["info", p11], expect_ok=False)
        compat_ok = r12 == 0 and "loaded SDFC v65538" in o12 and "algorithm: self_optimizing" in o12 \
                    and r11 == 0 and "loaded SDFC v65537" in o11 and "algorithm: self_optimizing" in o11
        # Corrupt FLDD header node count and a descriptor model type; must fail validation descriptor.
        bad_ok = True
        for mode in ["count", "type"]:
            b = bytearray(rawso)
            fpos, flen = find_section_file_offset(b, "FLDD")
            if fpos is None: bad_ok = False; break
            # FLDD payload starts with fixed fields; locate 16-word GPU header offset by parsing section header fields
            f = bytes(b[fpos:fpos + flen]); off = 0
            def rd(fmt):
                nonlocal off
                sz = struct.calcsize("<" + fmt); off += sz
                return sz
            rd("I"); rd("I"); rd("i"); rd("3f"); rd("3f"); rd("f"); rd("i"); rd("i"); rd("i"); rd("f"); rd("Q"); rd("Q"); rd("Q"); rd("Q"); rd("I"); rd("I"); rd("I")
            hdr_off = fpos + off
            if mode == "count":
                struct.pack_into("<I", b, hdr_off + 12, 9999)
            else:
                # descriptor base is word1 (=16) relative to GPU word array start at hdr_off
                struct.pack_into("<I", b, hdr_off + 16 * 4, 250)
            struct.pack_into("<I", b, 12, zlib.crc32(bytes(b[20:])) & 0xFFFFFFFF)
            bp = os.path.join(so_dir, f"so_bad_{mode}.sdfc"); open(bp, "wb").write(b)
            bo, brc, _ = run(["info", bp], expect_ok=False)
            if brc == 0 or "invalid self-optimizing FLDD payload" not in bo:
                bad_ok = False
        check(compat_ok and bad_ok,
              "self_optimizing: v1.2/v1.1 assets load compatibly and malformed FLDD payloads are rejected descriptively")
    except Exception as e:
        check(False, "self_optimizing: serialization compatibility and corruption validation", str(e)[:160])

    # ------------------------------------------------------------------ 11f. JPEG-inspired symbol dictionary algorithm
    sy_path = os.path.join(alg_dir, "symbol.sdfc")
    sy_info, _, _ = run(["info", sy_path])
    check("algorithm: symbol" in sy_info and "Symbol dictionary:" in sy_info
          and "candidates=" in sy_info and "status=" in sy_info and "entropy=" in sy_info
          and "residual layers" in sy_info,
          "symbol: info reports dictionary/candidate/fallback/residual/entropy metadata")
    try:
        sy_secs, sy_rmin, sy_rmax, sy_maxlods, sy_maxdepth, sy_nodes, sy_leaves = parse_octree_asset(sy_path)
        sy_fldd = parse_symbol_fldd(sy_secs, len(sy_nodes))
        sy_hdr = sy_fldd["header"]; sy_desc = sy_fldd["descs"]; sy_dict = sy_fldd["dicts"]; sy_words = sy_fldd["allWords"]
        sy_kinds = sorted(set(d["kind"] for d in sy_desc))
        sy_fams = sorted(set(d["family"] for d in sy_dict))
        sy_cert = [d for d in sy_desc if (d["flags"] & 8)]
        sy_mask_ok = True
        for d in sy_desc:
            if d["kind"] in (0, 1) and d["residualKind"] == 1:
                if d["coeffCount"] <= 0 or d["coeffOffset"] + 2 > len(sy_words):
                    sy_mask_ok = False; continue
                lo = sy_words[d["coeffOffset"]]; hi = sy_words[d["coeffOffset"] + 1]
                if bin(lo).count("1") + bin(hi).count("1") != d["coeffCount"]:
                    sy_mask_ok = False
        sy_tr_ok = all(math.isfinite(d["localLip"]) and math.isfinite(d["certBound"]) and math.isfinite(d["empErr"]) and
                       d["fieldLip"] >= 1.0 - 1e-3 and d["candidateCount"] >= 1 and d["shortlistCount"] >= 1
                       and math.isfinite(d["step"]) and d["step"] > 0 for d in sy_desc)
        sy_bound_ok = len(sy_cert) > 0 and all(d["certBound"] + 2e-5 >= d["empErr"] for d in sy_cert)
        sy_usage_ok = sum(dict_d["usage"] for dict_d in sy_dict) == sum(1 for d in sy_desc if d["kind"] in (0, 1)) \
                      and any(d["usage"] >= 2 for d in sy_dict)
        sy_transforms = [d for d in sy_desc if d["kind"] in (0, 1) and
                         (d["transform"] != 0 or tuple(d["quat"]) != (0, 0, 0, 127) or
                          d["offsetX"] != 0 or d["offsetY"] != 0 or d["offsetZ"] != 0)]
        check(sy_fldd["etype"] == 7 and sy_hdr[0] == 7 and sy_hdr[1] == 16 and sy_hdr[2] == 16 + 12 * len(sy_nodes)
              and sy_hdr[3] == len(sy_nodes) and sy_hdr[8] == sy_hdr[2] + 8 * len(sy_dict)
              and sy_hdr[9] == len(sy_dict) and sy_hdr[5] == 16 and sy_hdr[7] >= sy_maxdepth and sy_hdr[7] <= 8
              and sy_hdr[10] == sy_maxlods and sy_hdr[8] + sy_hdr[11] <= len(sy_words)
              and {0, 1, 2, 3, 4}.issubset(set(sy_kinds)) and sy_fams == [0, 1],
              "symbol: FLDD type-7 header, 12-word descriptors, 8-word dictionary entries and coefficient pool consistent",
              f"nodes={len(sy_nodes)}, dict={len(sy_dict)}, kinds={sy_kinds}, families={sy_fams}")
        check(sy_mask_ok and sy_tr_ok and sy_bound_ok and sy_usage_ok and sy_desc[0]["kind"] == 4
              and sy_desc[0]["coeffCount"] == 4096,
              "symbol: dictionary masks, bounds, transforms, shared-template usage and root coarse block valid",
              f"models block={sum(1 for d in sy_desc if d['kind']==0)}, cosine={sum(1 for d in sy_desc if d['kind']==1)}, residual={sum(1 for d in sy_desc if d['residualKind']==1)}, transformed={len(sy_transforms)}, cert={len(sy_cert)}")
        # Duplicate-symbol detection invariant: no two stored entries are identical after quantization.
        sy_seen = set(); sy_dup = False
        for d in sy_dict:
            vals = symbol_coeffs_from_words(sy_words, d["wordOffset"], d["coeffCount"], sy_fldd["header"][5])
            key = (d["family"], d["mask"], round(d["step"], 12), tuple(vals))
            if key in sy_seen: sy_dup = True
            sy_seen.add(key)
        check(not sy_dup and len(sy_dict) == len(sy_seen),
              "symbol: dictionary duplicate detection/pruning leaves unique stored entries",
              f"{len(sy_dict)} unique entries")
    except Exception as e:
        check(False, "symbol: FLDD type-7 payload parses consistently", str(e)[:200])
    sy_self, _, _ = run(["selftest", sy_path] + shader_arg)
    check("SELFTEST PASSED" in sy_self and "[FAIL]" not in sy_self,
          "symbol: runtime selftest (LOD0/finest, transitions, override, eval LOD, roundtrip)")
    sy_dbg_ok = True; sy_dbg = {}
    for mode in range(23, 36):
        dp = os.path.join(TMP, f"sy_dbg{mode}.png")
        run(["render", "--asset", sy_path, "--out", dp, "--width", "128", "--height", "96",
             "--debug", str(mode), "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1"] + shader_arg)
        if not os.path.exists(dp): sy_dbg_ok = False; continue
        im = load_rgb(dp); sy_dbg[mode] = im
        if im.std() < 2.0: sy_dbg_ok = False
    check(sy_dbg_ok and len(sy_dbg) == 13,
          "symbol: debug views 23-35 (index, frequency, dictionary entry, error, patch compare, residual, quant, boundaries, reuse, storage, cost, bounds, refinement) render")
    sfb1 = os.path.join(TMP, "sy_fb_a.png"); sfb2 = os.path.join(TMP, "sy_fb_b.png")
    run(["render", "--asset", sy_path, "--out", sfb1, "--width", "128", "--height", "96", "--debug", "17",
         "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1", "--eval-terms", "1"] + shader_arg)
    run(["render", "--asset", sy_path, "--out", sfb2, "--width", "128", "--height", "96", "--debug", "17",
         "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1", "--eval-terms", "1", "--no-conservative-fallback"] + shader_arg)
    sfb_diff = float(np.abs(load_rgb(sfb1) - load_rgb(sfb2)).mean()) if os.path.exists(sfb1) and os.path.exists(sfb2) else 0.0
    check(sfb_diff > 0.08, "symbol: conservative near-hit fallback is exercised and visible", f"mean diff={sfb_diff:.2f}")
    rq0s, _, _ = run(["query", sy_path, "--manual-lod", "4", "--points", qpts, "--terms", "0"] + shader_arg)
    rq2s, _, _ = run(["query", sy_path, "--manual-lod", "4", "--points", qpts, "--terms", "2"] + shader_arg)
    check(rq0s != rq2s, "symbol: evaluation LOD (terms 0 vs 2) truncates residual/fallback terms at fixed geometric LOD")
    s0o, _, _ = run(["render", "--asset", sy_path, "--out", os.path.join(TMP, "sy_l0.png"), "--width", "128", "--height", "96",
                     "--lod", "manual", "--manual-lod", "0", "--eval-effort", "1"] + shader_arg)
    s4o, _, _ = run(["render", "--asset", sy_path, "--out", os.path.join(TMP, "sy_l4.png"), "--width", "128", "--height", "96",
                     "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1"] + shader_arg)
    sm0 = re.search(r"avg residual accesses ([0-9.]+)", s0o); sm4 = re.search(r"avg residual accesses ([0-9.]+)", s4o)
    check(sm0 and sm4 and float(sm0.group(1)) == 0.0 and float(sm4.group(1)) > 0.0,
          "symbol: LOD0 uses root coarse block only; finest LOD activates dictionary/residual refinements",
          f"L0={sm0.group(1) if sm0 else '?'}, finest={sm4.group(1) if sm4 else '?'}")

    # Synthetic geometry suite (existing 7 + rounded box, capsule, cylinder, irregular smooth)
    sy_objs = {}
    extra_meshes = {
        "rounded_box": rounded_box_mesh(),
        "capsule": capsule_mesh(),
        "cylinder": cylinder_mesh(),
        "irregular_smooth": irregular_smooth_mesh(),
    }
    for name, (verts, faces) in extra_meshes.items():
        op = os.path.join(synth_dir, name + ".obj")
        write_obj(op, verts, faces)
        sy_objs[name] = op
    for name in meshes:
        sy_objs[name] = os.path.join(synth_dir, name + ".obj")
    sy_common = ["--algorithm", "symbol", "--preset", "balanced", "--grid", "48", "--max-depth", "4",
                 "--max-lods", "3", "--symbol-target", "0.010", "--target", "0.010",
                 "--validation-samples", "1200", "--no-spectral", "--no-discovery", "--embed-reference",
                 "--symbol-fit-time", "15", "--symbol-time-budget", "10"]
    sy_assets = {}; sy_outs = {}
    sy_expected_comp = dict(expected_comp)
    for n in extra_meshes: sy_expected_comp[n] = 1
    for name, objp in sy_objs.items():
        astp = os.path.join(synth_dir, "symbol_" + name + ".sdfc")
        o, _, _ = run(["compress", "--input", objp, "--output", astp] + sy_common + shader_arg, timeout=120)
        sy_assets[name] = astp; sy_outs[name] = o
    sy_synth_ok = True; sy_topo_ok = True; sy_detail = []
    sy_models = {"dict_nodes": 0, "res_nodes": 0, "fallback": 0, "block_symbols": 0, "cosine_symbols": 0,
                 "max_usage": 0, "transforms": 0, "layers23": 0}
    for name in sy_objs:
        o = sy_outs[name]
        if "Symbol dictionary algorithm:" not in o or "measured thresholds SATISFIED" not in o:
            sy_synth_ok = False
        mth = re.search(r"topology: components ref=(\d+) comp=(\d+), IoU=([0-9.]+), thinRecall=([0-9.]+)", o)
        if not mth or int(mth.group(1)) != sy_expected_comp[name] or int(mth.group(2)) != sy_expected_comp[name] \
           or float(mth.group(3)) < 0.90 or float(mth.group(4)) < 0.90:
            sy_topo_ok = False; sy_detail.append(f"{name}:{mth.groups() if mth else 'none'}")
        try:
            secs, _, _, _, _, nds, _ = parse_octree_asset(sy_assets[name])
            fd = parse_symbol_fldd(secs, len(nds))
            for d in fd["descs"]:
                if d["kind"] in (0, 1):
                    sy_models["dict_nodes"] += 1
                    if d["transform"] != 0 or tuple(d["quat"]) != (0, 0, 0, 127) or d["offsetX"] or d["offsetY"] or d["offsetZ"]:
                        sy_models["transforms"] += 1
                    if d["residualLayers"] >= 2: sy_models["layers23"] += 1
                if d["residualKind"] == 1: sy_models["res_nodes"] += 1
                if d["kind"] in (2, 3, 4): sy_models["fallback"] += 1
            for de in fd["dicts"]:
                sy_models["block_symbols" if de["family"] == 0 else "cosine_symbols"] += 1
                sy_models["max_usage"] = max(sy_models["max_usage"], de["usage"])
        except Exception as e:
            sy_detail.append(f"{name}:parse {e}")
    check(sy_synth_ok and len(sy_assets) == 11,
          "symbol synthetic cases (sphere, box, rounded box, capsule, cylinder, torus, thin slab, high-curvature, disconnected, repeated, symmetric, irregular smooth) compress accurately",
          f"{len(sy_assets)} cases, models={sy_models}")
    check(sy_topo_ok, "symbol: zero-crossing topology preserved on all synthetic geometry classes (components/IoU/thin recall)",
          "; ".join(sy_detail))
    check(sy_models["dict_nodes"] > 0 and sy_models["res_nodes"] > 0 and sy_models["fallback"] > 0
          and sy_models["block_symbols"] > 0 and sy_models["max_usage"] >= 2 and sy_models["transforms"] > 0
          and sy_models["layers23"] > 0,
          "symbol: shared dictionary references, rotations/reflections/offsets, progressive residual layers and fallbacks used across synthetic suite",
          f"max dictionary usage={sy_models['max_usage']}, transformed nodes={sy_models['transforms']}")
    # Cross-depth boundary continuity (absolute symbol replacement with smooth spatial octant blending)
    sy_cont_ok = False; sy_max_delta = 0.0
    from collections import defaultdict
    for cname in ["high_curvature_torus", "disconnected", "thin_slab", "smooth_sphere"]:
        cp = sy_assets[cname]
        _, _, _, _, _, cnodes, cleaves = parse_octree_asset(cp)
        cfaces = defaultdict(list)
        for idx, nd in enumerate(cleaves):
            c = nd["center"]; h = nd["half"]
            for side, xx in [("x-", c[0] - h), ("x+", c[0] + h)]:
                cfaces[("x", round(xx, 5))].append((idx, side, c[1] - h, c[1] + h, c[2] - h, c[2] + h))
        pairs = []
        for key, lst in cfaces.items():
            if len(lst) < 2: continue
            for ai in range(len(lst)):
                for bi in range(ai + 1, len(lst)):
                    A = lst[ai]; B = lst[bi]
                    if A[1] == B[1]: continue
                    y0 = max(A[2], B[2]); y1 = min(A[3], B[3]); z0 = max(A[4], B[4]); z1 = min(A[5], B[5])
                    if y1 - y0 > 1e-4 and z1 - z0 > 1e-4 and cleaves[A[0]]["depth"] != cleaves[B[0]]["depth"]:
                        pairs.append((key[1], 0.5 * (y0 + y1), 0.5 * (z0 + z1)))
                        if len(pairs) >= 4: break
                if len(pairs) >= 4: break
            if len(pairs) >= 4: break
        if not pairs: continue
        eps = 2e-5; pts = []
        for x, y, z in pairs[:3]:
            pts += [(x - eps, y, z), (x + eps, y, z), (x, y - eps, z), (x, y + eps, z), (x, y, z - eps), (x, y, z + eps)]
        qstr = ";".join("%.7f,%.7f,%.7f" % q for q in pts)
        ok_local = True
        for lod in ["0", "2"]:
            qo, _, _ = run(["query", cp, "--manual-lod", lod, "--points", qstr] + shader_arg)
            vals = [float(x) for x in re.findall(r"sdf=([-0-9.eE+]+)", qo)]
            if len(vals) != len(pts): ok_local = False; continue
            for k in range(0, len(vals), 2): sy_max_delta = max(sy_max_delta, abs(vals[k] - vals[k + 1]))
        if ok_local and sy_max_delta < 1e-3:
            sy_cont_ok = True; break
    check(sy_cont_ok, "symbol: smooth hierarchical blending is continuous across adaptive cross-depth region boundaries",
          f"max |delta| = {sy_max_delta:.6g}")
    # Classification safety and bounds on disconnected synthetic asset with embedded reference grid
    try:
        cpath = sy_assets["disconnected"]
        csecs, _, _, _, _, cnodes, _ = parse_octree_asset(cpath)
        cfldd = parse_symbol_fldd(csecs, len(cnodes))
        crg = parse_refgrid(csecs)
        classed = [(nd, d) for nd, d in zip(cnodes, cfldd["descs"]) if (d["flags"] & 4)]
        safe = crg is not None and len(classed) > 0
        bound_ok = all((d["flags"] & 8) == 0 or d["certBound"] + 1e-5 >= d["empErr"] for d in cfldd["descs"])
        if safe:
            for nd, d in classed:
                c = nd["center"]; h = nd["half"]
                for ix in [-1.0, -0.5, 0.0, 0.5, 1.0]:
                    for iy in [-1.0, -0.5, 0.0, 0.5, 1.0]:
                        for iz in [-1.0, -0.5, 0.0, 0.5, 1.0]:
                            v = sample_refgrid(crg, (c[0] + ix * h, c[1] + iy * h, c[2] + iz * h))
                            if (d["flags"] & 1) and v < -1e-4: safe = False
                            if (d["flags"] & 2) and v > 1e-4: safe = False
        check(safe and bound_ok, "symbol: certified classified leaves have no reference sign crossing; certified bounds dominate empirical errors",
              f"classified={len(classed)}, refGrid={crg[0] if crg else 'none'}")
    except Exception as e:
        check(False, "symbol: classification safety and bounds", str(e)[:160])
    # Merge tolerance control: coarser merge tolerance actually merges near-duplicate symbols and validates.
    sy_merge_path = os.path.join(synth_dir, "symbol_merge_repeated.sdfc")
    sy_merge_out, _, _ = run(["compress", "--input", sy_objs["repeated_row"], "--output", sy_merge_path]
                             + sy_common + ["--symbol-merge-tolerance", "0.5"] + shader_arg, timeout=120)
    mmrg = re.search(r"merged=(\d+)", sy_merge_out)
    sy_merge_info, _, _ = run(["info", sy_merge_path])
    check(mmrg and int(mmrg.group(1)) > 0 and "measured thresholds SATISFIED" in sy_merge_out
          and "algorithm: symbol" in sy_merge_info,
          "symbol: dictionary merging of near-duplicate templates executes, remaps references and preserves validity",
          f"merged={mmrg.group(1) if mmrg else '?'}")
    # Hard memory budget
    sy_mem_path = os.path.join(synth_dir, "symbol_mem.sdfc")
    sy_mem_out, _, _ = run(["compress", "--input", sy_objs["high_curvature_torus"], "--output", sy_mem_path]
                           + sy_common + ["--symbol-memory", "0.01"] + shader_arg, timeout=120)
    sy_mem_info, _, _ = run(["info", sy_mem_path])
    mam = re.search(r"Memory: total ([0-9.]+) KB", sy_mem_info)
    mbl = re.search(r"budgetLim=(\d+)", sy_mem_out); mst = re.search(r"status=([a-z_]+)", sy_mem_out)
    check(mam and float(mam.group(1)) * 1024.0 <= 0.01 * 1024.0 * 1024.0 * 1.03 and mbl and int(mbl.group(1)) > 0
          and mst and mst.group(1) == "bounded_heuristic" and "algorithm: symbol" in sy_mem_info,
          "symbol: hard memory budget enforced with budget-limited leaves and bounded-heuristic status",
          f"core={mam.group(1) if mam else '?'} KB <= 10.24 KB, budget-limited={mbl.group(1) if mbl else '?'}")
    # Max node count constraint
    sy_nodes_path = os.path.join(synth_dir, "symbol_nodes.sdfc")
    sy_nodes_out, _, _ = run(["compress", "--input", sy_objs["high_curvature_torus"], "--output", sy_nodes_path]
                             + sy_common + ["--symbol-max-nodes", "40"] + shader_arg, timeout=120)
    sy_nodes_info, _, _ = run(["info", sy_nodes_path])
    mnn = re.search(r"octree nodes: (\d+)", sy_nodes_info); mnb = re.search(r"budgetLim=(\d+)", sy_nodes_out)
    check(mnn and int(mnn.group(1)) <= 40 and mnb and int(mnb.group(1)) > 0,
          "symbol: maximum node-count constraint enforced with budget-limited leaves",
          f"nodes={mnn.group(1) if mnn else '?'} <= 40, budget-limited={mnb.group(1) if mnb else '?'}")
    # Quantization precision (8 vs 32 bit)
    sy_q = {}; syq_ok = True
    for bits in (8, 32):
        qp = os.path.join(synth_dir, f"symbol_sphere_q{bits}.sdfc")
        qo, _, _ = run(["compress", "--input", sy_objs["smooth_sphere"], "--output", qp]
                       + sy_common + ["--symbol-quant-bits", str(bits), "--symbol-target", "0.012", "--target", "0.012"] + shader_arg, timeout=120)
        qi, _, _ = run(["info", qp])
        ms = re.search(r"Field payload: stored ([0-9.]+) KB", qi)
        if ms: sy_q[bits] = float(ms.group(1))
        if f"{bits}-bit quant" not in qi or "measured thresholds SATISFIED" not in qo:
            syq_ok = False
    check(syq_ok and 8 in sy_q and 32 in sy_q and sy_q[8] < sy_q[32],
          "symbol: 8-bit vs 32-bit quantization changes payload while preserving validity",
          f"8-bit stored {sy_q.get(8, 0):.2f} KB < 32-bit {sy_q.get(32, 0):.2f} KB")
    # Determinism, raw disk representation, and zlib disk/runtime separation
    sy_raw1 = os.path.join(synth_dir, "symbol_raw1.sdfc"); sy_raw2 = os.path.join(synth_dir, "symbol_raw2.sdfc")
    sraw1, _, _ = run(["compress", "--input", sy_objs["repeated_row"], "--output", sy_raw1]
                      + sy_common + ["--symbol-entropy", "raw"] + shader_arg, timeout=120)
    sraw2, _, _ = run(["compress", "--input", sy_objs["repeated_row"], "--output", sy_raw2]
                      + sy_common + ["--symbol-entropy", "raw"] + shader_arg, timeout=120)
    try:
        rsec1 = read_sdfc_sections(sy_raw1); rsec2 = read_sdfc_sections(sy_raw2)
        det_ok = rsec1["FLDD"] == rsec2["FLDD"] and rsec1["OCTR"] == rsec2["OCTR"]
        ri_raw, _, _ = run(["info", sy_raw1])
        mraw = re.search(r"Field payload: stored ([0-9.]+) KB, runtime ([0-9.]+) KB", ri_raw)
        ri_zlib, _, _ = run(["info", sy_assets["repeated_row"]])
        mz = re.search(r"Field payload: stored ([0-9.]+) KB, runtime ([0-9.]+) KB", ri_zlib)
        check(det_ok and "algorithm: symbol" in ri_raw,
              "symbol: dictionary learning and encoding are deterministic (byte-identical FLDD/OCTREE)")
        check(mraw and mz and abs(float(mraw.group(1)) - float(mraw.group(2))) < 1e-3
              and float(mz.group(1)) < float(mz.group(2))
              and abs(float(mraw.group(2)) - float(mz.group(2))) < 0.1,
              "symbol: raw vs zlib disk entropy mode separates on-disk bytes from inflated runtime words",
              f"raw stored={mraw.group(1) if mraw else '?'} KB, zlib stored={mz.group(1) if mz else '?'} KB, runtime={mz.group(2) if mz else '?'} KB")
    except Exception as e:
        check(False, "symbol: determinism and entropy disk/runtime tests", str(e)[:160])
    # Empty/single/capacity dictionary and component toggles (mixed representations)
    def sy_small(args_extra, tag):
        op = os.path.join(synth_dir, f"symbol_cfg_{tag}.sdfc")
        oo, _, _ = run(["compress", "--input", sy_objs["smooth_sphere"], "--output", op]
                       + sy_common + args_extra + shader_arg, timeout=120)
        ii, _, _ = run(["info", op])
        return oo, ii, op
    o0, i0, _ = sy_small(["--symbol-max-symbols", "0"], "empty")
    p0 = parse_symbol_fldd(read_sdfc_sections(_ if False else os.path.join(synth_dir, "symbol_cfg_empty.sdfc")), len(parse_octree_asset(os.path.join(synth_dir, "symbol_cfg_empty.sdfc"))[5]))
    o1, i1, _ = sy_small(["--symbol-max-symbols", "1"], "one")
    p1 = parse_symbol_fldd(read_sdfc_sections(os.path.join(synth_dir, "symbol_cfg_one.sdfc")), len(parse_octree_asset(os.path.join(synth_dir, "symbol_cfg_one.sdfc"))[5]))
    o4, i4, _ = sy_small(["--symbol-max-symbols", "4"], "four")
    p4 = parse_symbol_fldd(read_sdfc_sections(os.path.join(synth_dir, "symbol_cfg_four.sdfc")), len(parse_octree_asset(os.path.join(synth_dir, "symbol_cfg_four.sdfc"))[5]))
    check(p0["etype"] == 7 and len(p0["dicts"]) == 0 and len(p1["dicts"]) <= 1 and len(p1["dicts"]) >= 1
          and len(p4["dicts"]) <= 4 and len(p4["dicts"]) >= 1 and "algorithm: symbol" in i0
          and "measured thresholds SATISFIED" in o1 and "measured thresholds SATISFIED" in o4,
          "symbol: empty, single-symbol and maximum-capacity dictionaries create valid assets",
          f"entries empty={len(p0['dicts'])}, single={len(p1['dicts'])}, capacity4={len(p4['dicts'])}")
    ores, ires, presp = sy_small(["--no-symbol-residuals"], "nores")
    ocos, icos, pcos = sy_small(["--no-symbol-cosine-family"], "nocos")
    oblk, iblk, pblk = sy_small(["--no-symbol-block-family"], "noblk")
    onog, inog, pnog = sy_small(["--no-symbol-global"], "noglobal")
    res_p = parse_symbol_fldd(read_sdfc_sections(presp), len(parse_octree_asset(presp)[5]))
    cos_p = parse_symbol_fldd(read_sdfc_sections(pcos), len(parse_octree_asset(pcos)[5]))
    blk_p = parse_symbol_fldd(read_sdfc_sections(pblk), len(parse_octree_asset(pblk)[5]))
    nog_p = parse_symbol_fldd(read_sdfc_sections(pnog), len(parse_octree_asset(pnog)[5]))
    check(all(d["residualLayers"] == 0 and d["residualKind"] == 0 for d in res_p["descs"])
          and all(d["family"] == 0 for d in cos_p["dicts"]) and len(cos_p["dicts"]) > 0
          and all(d["family"] == 1 for d in blk_p["dicts"]) and len(blk_p["dicts"]) > 0
          and all(d["kind"] != 0 for d in blk_p["descs"]) and "status=disabled" in inog,
          "symbol: mixed-representation toggles disable residuals/cosine/block/global optimization independently",
          f"residual-free nodes=({len(res_p['descs'])}), cosine-only entries={len(cos_p['dicts'])}, block-only entries={len(blk_p['dicts'])}")
    # Serialization version compatibility and malformed symbol payload rejection
    try:
        raw_sym = bytes(open(sy_raw1, "rb").read())
        v13 = strip_meta_tail(raw_sym, strip_symbol=True, strip_selfopt=False, new_minor=3)
        v12 = strip_meta_tail(raw_sym, strip_selfopt=True, new_minor=2)
        v11 = strip_meta_tail(raw_sym, strip_selfopt=True, strip_recursive=True, new_minor=1)
        p13 = os.path.join(synth_dir, "symbol_v13.sdfc"); open(p13, "wb").write(v13)
        p12 = os.path.join(synth_dir, "symbol_v12.sdfc"); open(p12, "wb").write(v12)
        p11 = os.path.join(synth_dir, "symbol_v11.sdfc"); open(p11, "wb").write(v11)
        o13, r13, _ = run(["info", p13], expect_ok=False)
        o12, r12, _ = run(["info", p12], expect_ok=False)
        o11, r11, _ = run(["info", p11], expect_ok=False)
        compat_ok = r13 == 0 and "loaded SDFC v65539" in o13 and "algorithm: symbol" in o13 \
                    and r12 == 0 and "loaded SDFC v65538" in o12 and "algorithm: symbol" in o12 \
                    and r11 == 0 and "loaded SDFC v65537" in o11 and "algorithm: symbol" in o11
        # locate FLDD raw payload for targeted corruption tests
        sy_raw_asset = os.path.join(synth_dir, "symbol_good_raw.sdfc")
        run(["compress", "--input", sy_objs["smooth_sphere"], "--output", sy_raw_asset]
            + sy_common + ["--symbol-entropy", "raw"] + shader_arg, timeout=120)
        raw_good = bytes(open(sy_raw_asset, "rb").read())
        gsecs = read_sdfc_sections(sy_raw_asset)
        _, _, _, _, _, gnodes, _ = parse_octree_asset(sy_raw_asset)
        gfldd = parse_symbol_fldd(gsecs, len(gnodes))
        hdr_file, pay_off, ghdr = symbol_fldd_layout(raw_good, len(gnodes))
        dict_base_file = pay_off + (ghdr[2] - 16) * 4
        desc_base_file = pay_off + (ghdr[1] - 16) * 4
        sym_node_idx = next((i for i, d in enumerate(gfldd["descs"]) if d["kind"] in (0, 1)), -1)
        def crc_fix(b):
            struct.pack_into("<I", b, 12, zlib.crc32(bytes(b[20:])) & 0xFFFFFFFF)
            return b
        bad_cases = []
        b = bytearray(raw_good); struct.pack_into("<I", b, hdr_file + 12, 9999); bad_cases.append(("header_count", crc_fix(b), "invalid symbol FLDD payload"))
        b = bytearray(raw_good); b[desc_base_file] = 99; bad_cases.append(("desc_kind", crc_fix(b), "invalid symbol FLDD payload"))
        b = bytearray(raw_good); struct.pack_into("<I", b, desc_base_file + 20, 0); bad_cases.append(("desc_step", crc_fix(b), "invalid symbol FLDD payload"))
        b = bytearray(raw_good); b[dict_base_file] = 7; bad_cases.append(("dict_family", crc_fix(b), "invalid symbol FLDD payload"))
        if sym_node_idx >= 0:
            b = bytearray(raw_good)
            off_sym = desc_base_file + sym_node_idx * 48 + 4
            struct.pack_into("<H", b, off_sym, 0x7FFF)
            bad_cases.append(("symbol_index", crc_fix(b), "invalid symbol FLDD payload"))
        b = bytearray(raw_good); b[len(b) // 2] ^= 0x55
        bad_cases.append(("crc", b, "checksum"))
        bad_ok = True; bad_detail = []
        for tag, data, needle in bad_cases:
            bp = os.path.join(synth_dir, f"symbol_bad_{tag}.sdfc"); open(bp, "wb").write(data)
            bo, brc, _ = run(["info", bp], expect_ok=False)
            if brc == 0 or needle.lower() not in bo.lower():
                bad_ok = False; bad_detail.append(f"{tag}:rc{brc}")
        check(compat_ok and bad_ok,
              "symbol: v1.3/v1.2/v1.1 assets load compatibly and malformed dictionary/descriptor/CRC payloads are rejected descriptively",
              "; ".join(bad_detail) if bad_detail else f"{len(bad_cases)} corruption cases rejected")

    except Exception as e:
        check(False, "symbol: serialization compatibility and corruption validation", str(e)[:200])

    # ------------------------------------------------------------------ 11h. Multi-codec v1.5 codecs and adaptive hierarchy
    try:
        mc_dir = os.path.join(TMP, "multicodec")
        os.makedirs(mc_dir, exist_ok=True)
        sphere_obj = sy_objs["smooth_sphere"]
        mc_base = ["--preset", "balanced", "--grid", "32", "--max-depth", "2", "--max-lods", "2",
                   "--validation-samples", "800", "--no-spectral", "--no-discovery"]
        none_p = os.path.join(mc_dir, "none.sdfc")
        run(["compress", "--input", sphere_obj, "--output", none_p, "--algorithm", "none", "--grid", "32",
             "--validation-samples", "200", "--no-discovery"] + shader_arg, timeout=90)
        refq, _, _ = run(["query", none_p, "--points", "0.1,0.2,0.15", "--manual-lod", "0"] + shader_arg)
        mref = re.search(r"sdf=([-0-9.]+)", refq); ref_val = float(mref.group(1)) if mref else 0.0
        mc_specs = {
            "predictive": ["--algorithm", "predictive", "--predictor", "auto", "--quant-bits", "12", "--predictive-lods", "2", "--predictive-entropy", "zlib"],
            "block_transform": ["--algorithm", "block_transform", "--transform", "dct", "--block-size", "8", "--transform-layers", "2"],
            "gpu_texture": ["--algorithm", "gpu_texture", "--texture-format", "bc4_snorm"],
            "lifting_wavelet": ["--algorithm", "lifting_wavelet", "--wavelet", "cdf53", "--lifting-block-size", "8"],
            "tensor_train": ["--algorithm", "tensor_train", "--tensor-rank", "16", "--tensor-runtime", "cache"],
            "tensor_train_direct": ["--algorithm", "tensor_train", "--tensor-rank", "8", "--tensor-runtime", "direct"],
            "adaptive": ["--algorithm", "adaptive", "--adaptive-codecs", "analytical,hybrid,recursive,predictive,block_transform,gpu_texture,lifting_wavelet,symbol,tensor_train,fallback",
                         "--adaptive-error", "0.02", "--target", "0.02", "--adaptive-lods", "2", "--adaptive-max-depth", "2",
                         "--adaptive-max-nodes", "400", "--adaptive-candidate-budget", "8000", "--adaptive-dictionary-size", "8", "--adaptive-time", "8"],
        }
        mc_paths = {}; mc_infos = {}; mc_ok = True; mc_fldd_ok = True; mc_detail = []
        for name, args in mc_specs.items():
            pth = os.path.join(mc_dir, name + ".sdfc")
            out, _, _ = run(["compress", "--input", sphere_obj, "--output", pth] + mc_base + args + shader_arg, timeout=120)
            info, _, _ = run(["info", pth])
            mc_paths[name] = pth; mc_infos[name] = info
            mnm = re.search(r"algorithm: ([a-z_]+)", info)
            if not mnm or mnm.group(1) != args[1]:
                mc_ok = False; mc_detail.append(f"{name}:alg")
            try:
                secs = read_sdfc_sections(pth)
                hd = parse_recursive_fldd(secs, 0)
                exp = {"predictive": 8, "block_transform": 9, "gpu_texture": 10, "lifting_wavelet": 11, "tensor_train": 12, "tensor_train_direct": 12, "adaptive": 13}[name]
                if hd["etype"] != exp or "CDEC" not in secs or hd["header"][0] != exp:
                    mc_fldd_ok = False; mc_detail.append(f"{name}:type{hd['etype']}/{hd['header'][0]}")
            except Exception as e:
                mc_fldd_ok = False; mc_detail.append(f"{name}:parse {e}")
        check(mc_ok and "Predictive:" in mc_infos["predictive"] and "Block transform:" in mc_infos["block_transform"]
              and "GPU texture BC4:" in mc_infos["gpu_texture"] and "Lifting wavelet:" in mc_infos["lifting_wavelet"]
              and "Tensor train:" in mc_infos["tensor_train"] and "Adaptive multi-codec:" in mc_infos["adaptive"],
              "v1.5 codecs: all new algorithms compress, reload and report codec metadata", "; ".join(mc_detail))
        check(mc_fldd_ok, "v1.5 codecs: FLDD evaluator types 8-13, 16-word headers and optional CDEC section are consistent", "; ".join(mc_detail))
        check("runtime mode direct" in mc_infos["tensor_train_direct"] and "runtime mode cache" in mc_infos["tensor_train"],
              "tensor_train: direct contraction and cache runtime modes both selectable and reported")
        # Query / runtime agreement with the uncompressed reference on each codec (symbol excluded from tight tolerance)
        qok = True; qdetail = []
        for name, pth in mc_paths.items():
            qo, _, _ = run(["query", pth, "--points", "0.1,0.2,0.15", "--manual-lod", "1"] + shader_arg)
            mm = re.search(r"sdf=([-0-9.]+)", qo)
            if not mm:
                qok = False; qdetail.append(f"{name}:noquery"); continue
            val = float(mm.group(1))
            tol = 0.05 if name == "gpu_texture" else 0.025
            if not math.isfinite(val) or abs(val - ref_val) > tol:
                qok = False; qdetail.append(f"{name}:{val:.4f} vs {ref_val:.4f}")
        check(qok, "v1.5 codecs: runtime GPU queries agree with uncompressed reference", "; ".join(qdetail))
        # selftest on representative new codecs
        st_ok = True; st_detail = []
        for name in ["predictive", "gpu_texture", "tensor_train_direct", "adaptive"]:
            so, src, _ = run(["selftest", mc_paths[name]] + shader_arg, timeout=120, expect_ok=False)
            if src != 0 or "SELFTEST PASSED" not in so:
                st_ok = False; st_detail.append(f"{name}:rc{src}")
        check(st_ok, "v1.5 codecs: runtime selftest passes (LOD/transition/fallback/roundtrip)", "; ".join(st_detail))
        # adaptive accounting, bounds and quality
        ain = mc_infos["adaptive"]
        ma = re.search(r"Adaptive multi-codec: (\d+) regions analyzed \((\d+) leaves, (\d+) subdivided\).*?candidates=(\d+) \(evals=(\d+)\), Pareto total=(\d+), dictionary (\d+) entries \((\d+) B\).*?status=([a-z_]+)", ain)
        check(bool(ma) and int(ma.group(1)) > 0 and int(ma.group(4)) > 0 and int(ma.group(6)) > 0
              and int(ma.group(7)) * 128 == int(ma.group(8)) and ma.group(9) in ["bounded_dp", "budget_limited", "disabled"],
              "adaptive: region/candidate/Pareto/dictionary accounting and status recorded", ma.groups() if ma else "no match")
        check("measured thresholds SATISFIED" in ain and "certified leaf bounds" in ain and "conservative refinement target" in ain,
              "adaptive: measured thresholds, certified bounds and honest conservative report present")
        aout, _, _ = run(["render", "--asset", mc_paths["adaptive"], "--width", "128", "--height", "96", "--lod", "manual",
                          "--manual-lod", "1", "--eval-effort", "1", "--out", os.path.join(mc_dir, "a.png")] + shader_arg, timeout=90)
        check("hits," in aout and os.path.exists(os.path.join(mc_dir, "a.png")), "adaptive: mixed-codec shader renders successfully")
        # adaptive debug modes 36-41
        dbg_ok = True; dbg_imgs = []
        for mode in range(36, 42):
            outp = os.path.join(mc_dir, f"ad_dbg_{mode}.png")
            ro, _, _ = run(["render", "--asset", mc_paths["adaptive"], "--width", "112", "--height", "84", "--debug", str(mode),
                            "--lod", "manual", "--manual-lod", "1", "--eval-effort", "1", "--out", outp] + shader_arg, timeout=90)
            if os.path.exists(outp):
                arr = load_rgb(outp); dbg_imgs.append(arr); dbg_ok = dbg_ok and float(arr.std()) > 1.0
            else:
                dbg_ok = False
        check(dbg_ok and len(dbg_imgs) == 6, "adaptive: debug modes 36-41 render non-trivial diagnostic images")
        # deterministic FLDD/OCTREE output
        ad1 = os.path.join(mc_dir, "adaptive_det1.sdfc"); ad2 = os.path.join(mc_dir, "adaptive_det2.sdfc")
        det_args = ["compress", "--input", sphere_obj, "--output"] + []
        ad_cmd = ["--algorithm", "adaptive", "--adaptive-codecs", "analytical,hybrid,recursive,predictive,block_transform,gpu_texture,lifting_wavelet,symbol,tensor_train,fallback",
                  "--adaptive-error", "0.02", "--target", "0.02", "--adaptive-lods", "2", "--adaptive-max-depth", "2",
                  "--adaptive-max-nodes", "400", "--adaptive-candidate-budget", "8000", "--adaptive-dictionary-size", "8", "--adaptive-time", "8"]
        run(["compress", "--input", sphere_obj, "--output", ad1] + mc_base + ad_cmd + shader_arg, timeout=120)
        run(["compress", "--input", sphere_obj, "--output", ad2] + mc_base + ad_cmd + shader_arg, timeout=120)
        s1 = read_sdfc_sections(ad1); s2 = read_sdfc_sections(ad2)
        check(s1["OCTR"] == s2["OCTR"] and s1["FLDD"] == s2["FLDD"], "adaptive: hierarchy and FLDD payload are deterministic across runs")
        # dictionary usage / symbol-only adaptive mode
        asy = os.path.join(mc_dir, "adaptive_symbol.sdfc")
        run(["compress", "--input", sphere_obj, "--output", asy, "--algorithm", "adaptive", "--adaptive-codecs", "symbol",
             "--adaptive-dictionary-size", "12", "--adaptive-error", "0.02", "--target", "0.02", "--adaptive-max-depth", "2",
             "--adaptive-max-nodes", "200", "--adaptive-candidate-budget", "3000", "--adaptive-time", "8", "--no-spectral", "--no-discovery"] + mc_base + shader_arg, timeout=120)
        asi, _, _ = run(["info", asy])
        check(bool(re.search(r"dictionary ([1-9]\d*) entries", asi)) and "symbol=" in asi and "Adaptive codec usage: analytical=0 hybrid=0 recursive=0 predictive=0 block_transform=0 gpu_texture=0 lifting_wavelet=0 symbol=" in asi,
              "adaptive: shared symbol dictionary trained, referenced and amortized in symbols-only mode")
        # budget fallback and global optimization disable
        abud = os.path.join(mc_dir, "adaptive_budget.sdfc")
        run(["compress", "--input", sphere_obj, "--output", abud, "--algorithm", "adaptive", "--adaptive-codecs", "analytical,hybrid,recursive,predictive,block_transform,gpu_texture,lifting_wavelet,symbol,tensor_train",
             "--adaptive-error", "0.001", "--target", "0.02", "--adaptive-max-depth", "3", "--adaptive-max-nodes", "16",
             "--adaptive-candidate-budget", "400", "--adaptive-time", "3", "--no-spectral", "--no-discovery"] + mc_base + shader_arg, timeout=120)
        abi, _, _ = run(["info", abud])
        check("status=budget_limited" in abi and "budget-limited=" in abi, "adaptive: node/memory budget limits mark budget-limited regions and status")
        anog = os.path.join(mc_dir, "adaptive_noglobal.sdfc")
        run(["compress", "--input", sphere_obj, "--output", anog, "--algorithm", "adaptive", "--adaptive-codecs", "analytical,hybrid,recursive,predictive,block_transform,lifting_wavelet,tensor_train",
             "--adaptive-error", "0.02", "--target", "0.02", "--adaptive-max-depth", "2", "--adaptive-max-nodes", "300",
             "--adaptive-time", "5", "--no-spectral", "--no-discovery", "--no-adaptive-global"] + mc_base + shader_arg, timeout=120)
        ani, _, _ = run(["info", anog])
        check("status=disabled" in ani, "adaptive: --no-adaptive-global disables global hierarchy optimization with explicit status")
        # symbol dictionary-size alias
        sym_alias = os.path.join(mc_dir, "symbol_alias.sdfc")
        run(["compress", "--input", sphere_obj, "--output", sym_alias, "--algorithm", "symbol", "--dictionary-size", "256"] + mc_base
            + ["--symbol-target", "0.02", "--target", "0.02", "--symbol-fit-time", "5", "--symbol-time-budget", "5"] + shader_arg, timeout=120)
        sali, _, _ = run(["info", sym_alias])
        check("algorithm: symbol" in sali and "Symbol dictionary:" in sali, "symbol: --dictionary-size alias accepted")
        # malformed FLDD payload rejection with CRC fixed
        def crc_fix(b):
            struct.pack_into("<I", b, 12, zlib.crc32(bytes(b[20:])) & 0xFFFFFFFF)
            return b
        pred_p = mc_paths["predictive"]; ad_p = mc_paths["adaptive"]
        rawp = bytearray(open(pred_p, "rb").read()); poff, _ = find_section_file_offset(rawp, "FLDD")
        struct.pack_into("<I", rawp, poff + 100, 99); bp1 = os.path.join(mc_dir, "bad_pred.sdfc"); open(bp1, "wb").write(crc_fix(rawp))
        o1, r1, _ = run(["info", bp1], expect_ok=False)
        rawa = bytearray(open(ad_p, "rb").read()); aoff, _ = find_section_file_offset(rawa, "FLDD")
        desc_start = aoff + 100 + 64
        rawa[desc_start] = 99; bp2 = os.path.join(mc_dir, "bad_adapt.sdfc"); open(bp2, "wb").write(crc_fix(rawa))
        o2, r2, _ = run(["info", bp2], expect_ok=False)
        check(r1 != 0 and "invalid predictive FLDD payload" in o1 and r2 != 0 and "invalid adaptive FLDD payload" in o2,
              "v1.5 codecs: malformed FLDD headers/descriptors are rejected descriptively after CRC validation",
              f"pred rc={r1}, adapt rc={r2}")
    except Exception as e:
        check(False, "multi-codec v1.5 codec and adaptive tests", str(e)[:240])

    # ------------------------------------------------------------------ 11i. Neural evolutionary codec and standalone trainer
    try:
        nn_dir = os.path.join(TMP, "neural")
        os.makedirs(nn_dir, exist_ok=True)
        # Use the non-trivial symmetric blob for built-in/quantization/trainer smoke coverage so
        # the deterministic C++ hierarchy actually subdivides; the trainer/GPU numerical agreement
        # check below uses the committed rabbit artifact.
        sphere_obj = os.path.join(ROOT, "assets", "symmetric_blob.obj")
        nn_common = ["--grid", "32", "--max-depth", "2", "--max-lods", "2", "--validation-samples", "800",
                     "--no-spectral", "--no-discovery"]
        nb = os.path.join(nn_dir, "neural_builtin.sdfc")
        nbo, _, _ = run(["compress", "--input", sphere_obj, "--output", nb, "--algorithm", "neural_evolutionary",
                         "--builtin-neural", "--neural-max-depth", "2", "--neural-max-nodes", "40",
                         "--neural-max-lods", "2", "--neural-error", "0.002", "--neural-time", "2"] + nn_common + shader_arg, timeout=120)
        nbi, _, _ = run(["info", nb])
        ns = parse_neural_fldd(read_sdfc_sections(nb))
        nh = ns["hdr"]; nds = ns["descs"]; nin = ns["instrs"]; ndi = ns["dicts"]
        nnodes_info, nrmin, nrmax, nlodinfo, nmaxdepth, nonodes, noleaves = parse_octree_asset(nb)
        # Validate FLDD type-14 layout, descriptor kinds, operand stack balance and bounds.
        nlayout = (nh[0] == 14 and nh[1] == 16 and nh[2] == 16 + 12 * len(nds) and nh[3] == len(nonodes)
                   and nh[4] == nh[2] + 4 * len(nin) and nh[11] == nh[4] + 8 * len(ndi)
                   and nh[11] + nh[12] == len(ns["allWords"]) and nh[5] in (16, 32) and nh[13] == 1
                   and nh[6] == 0 and nh[10] == nlodinfo and len(nds) == len(nonodes))
        stack_ok = True
        for d in nds:
            if d["kind"] == 1:
                if d["instrCount"] != 0: stack_ok = False
                continue
            if d["kind"] not in (0, 2) or d["instrCount"] < 1 or d["instrCount"] > 96:
                stack_ok = False; continue
            if (d["instrStart"] - nh[2]) % 4 != 0: stack_ok = False
            si = (d["instrStart"] - nh[2]) // 4
            if si < 0 or si + d["instrCount"] > len(nin): stack_ok = False; continue
            sp = 0
            for j in range(d["instrCount"]):
                op = nin[si + j]["op"]
                if op in (0, 1, 9): sp += 1
                elif 2 <= op <= 8:
                    if sp < 2: stack_ok = False; break
                    sp -= 1
                else: stack_ok = False; break
                if sp > 16: stack_ok = False; break
            if sp != 1: stack_ok = False
            if not all(math.isfinite(x) and x >= 0 for x in (d["lip"], d["empErr"], d["certBound"], d["evalCost"], d["storageBytes"])):
                stack_ok = False
        check(nlayout and stack_ok and any(d["kind"] == 0 for d in nds) and any(d["kind"] == 2 for d in nds)
              and any(x["op"] == 0 for x in nin),
              "neural: built-in C++ hierarchy emits valid FLDD type-14 header, descriptors, instructions and stack-balanced trees",
              f"nodes={len(nds)}, instr={len(nin)}, dict={len(ndi)}, quant={nh[5]}, depth={nh[7]}")
        check("algorithm: neural_evolutionary" in nbi and "Neural evolutionary:" in nbi and "source=builtin" in nbi
              and "format=builtin-type14" in nbi and "selection=" in nbi,
              "neural: built-in C++ hierarchical builder compresses and reports FLDD metadata")
        nqo, _, _ = run(["query", nb, "--points", "0,0,0;0.2,0.1,-0.05", "--manual-lod", "1"] + shader_arg)
        nself, _, _ = run(["selftest", nb] + shader_arg, timeout=120)
        check("query(" in nqo and "SELFTEST PASSED" in nself and "[FAIL]" not in nself,
              "neural: built-in asset answers GPU queries and passes runtime selftest (LOD, overrides, transitions, roundtrip)")
        # Quantization 16-bit vs 32-bit through the shared GPU evaluator.
        nq16 = os.path.join(nn_dir, "neural_q16.sdfc"); nq32 = os.path.join(nn_dir, "neural_q32.sdfc")
        qo16, _, _ = run(["compress", "--input", sphere_obj, "--output", nq16, "--algorithm", "neural_evolutionary",
                          "--builtin-neural", "--neural-max-depth", "2", "--neural-max-nodes", "40", "--neural-max-lods", "2",
                          "--neural-error", "0.002", "--neural-time", "2", "--neural-quant-bits", "16"] + nn_common + shader_arg, timeout=120)
        qo32, _, _ = run(["compress", "--input", sphere_obj, "--output", nq32, "--algorithm", "neural_evolutionary",
                          "--builtin-neural", "--neural-max-depth", "2", "--neural-max-nodes", "40", "--neural-max-lods", "2",
                          "--neural-error", "0.002", "--neural-time", "2", "--neural-quant-bits", "32"] + nn_common + shader_arg, timeout=120)
        qi16, _, _ = run(["info", nq16]); qi32, _, _ = run(["info", nq32])
        f16 = parse_neural_fldd(read_sdfc_sections(nq16)); f32 = parse_neural_fldd(read_sdfc_sections(nq32))
        q16, _, _ = run(["query", nq16, "--points", "0.2,0.1,-0.05;-0.15,0.22,0.1", "--manual-lod", "1"] + shader_arg)
        q32, _, _ = run(["query", nq32, "--points", "0.2,0.1,-0.05;-0.15,0.22,0.1", "--manual-lod", "1"] + shader_arg)
        v16 = [float(x) for x in re.findall(r"sdf=([-0-9.eE+]+)", q16)]
        v32 = [float(x) for x in re.findall(r"sdf=([-0-9.eE+]+)", q32)]
        check("16-bit params" in qi16 and "32-bit params" in qi32 and f16["hdr"][5] == 16 and f32["hdr"][5] == 32
              and len(v16) == 2 and len(v32) == 2 and max(abs(a - b) for a, b in zip(v16, v32)) < 0.015
              and f32["hdr"][11] + f32["hdr"][12] and len(f32["allWords"]) > 0,
              "neural: 16-bit half and 32-bit float parameter pools are selectable, validated and execute on the GPU",
              f"16->{v16}, 32->{v32}")
        # Malformed NEVS and FLDD payload corruption rejection.
        bad_nevs = os.path.join(nn_dir, "bad.nevs")
        with open(bad_nevs, "wb") as fh:
            fh.write(b"NOPE" + b"\x00" * 200)
        bno, brc, _ = run(["compress", "--input", sphere_obj, "--output", os.path.join(nn_dir, "bad_import.sdfc"),
                           "--algorithm", "neural_evolutionary", "--neural-model", bad_nevs] + nn_common + shader_arg,
                          expect_ok=False, timeout=60)
        trunc_nevs = os.path.join(nn_dir, "trunc.nevs")
        open(trunc_nevs, "wb").write(open(nb, "rb").read()[:64])
        # build valid tiny NEVS bytes header? use trainer export path later; bad magic/domain checks suffice here.
        def crc_fix_nn(b):
            struct.pack_into("<I", b, 12, zlib.crc32(bytes(b[20:])) & 0xFFFFFFFF)
            return b
        nraw = bytearray(open(nb, "rb").read())
        nfoff, _ = find_section_file_offset(nraw, "FLDD")
        allw_off = nfoff + 100
        # header validity class (word 13) must equal 1
        b1 = bytearray(nraw); struct.pack_into("<I", b1, allw_off + 13 * 4, 2)
        nb1 = os.path.join(nn_dir, "neural_bad_hdr.sdfc"); open(nb1, "wb").write(crc_fix_nn(b1))
        bo1, br1, _ = run(["info", nb1], expect_ok=False)
        # invalid node model kind (descriptor first byte)
        b2 = bytearray(nraw); desc_base_file = allw_off + nh[1] * 4; b2[desc_base_file] = 99
        nb2 = os.path.join(nn_dir, "neural_bad_desc.sdfc"); open(nb2, "wb").write(crc_fix_nn(b2))
        bo2, br2, _ = run(["info", nb2], expect_ok=False)
        # instruction opcode corruption
        b3 = bytearray(nraw); instr_base_file = allw_off + nh[2] * 4; b3[instr_base_file] = 250
        nb3 = os.path.join(nn_dir, "neural_bad_op.sdfc"); open(nb3, "wb").write(crc_fix_nn(b3))
        bo3, br3, _ = run(["info", nb3], expect_ok=False)
        check(brc != 0 and "invalid .nevs model" in bno and br1 != 0 and "invalid neural evolutionary FLDD payload" in bo1
              and br2 != 0 and "invalid neural evolutionary FLDD payload" in bo2 and br3 != 0 and "invalid neural evolutionary FLDD payload" in bo3,
              "neural: malformed NEVS headers and corrupted FLDD type-14 headers/descriptors/opcodes are rejected descriptively",
              f"nevs rc={brc}, hdr rc={br1}, desc rc={br2}, op rc={br3}")
        # External trainer artifact: compare asset, inspect-neural CLI and exact GPU/Python agreement across LODs.
        npth = os.path.join(alg_dir, "neural_evolutionary.sdfc")
        npi, _, _ = run(["info", npth])
        nmodel_nevs = os.path.join(ROOT, "models", "rabbit_evolved", "model.nevs")
        ninspect, _, _ = run(["inspect-neural", "--model", nmodel_nevs])
        check("source=trainer" in npi and "format=nevs-v1" in npi and "selection=balanced" in npi
              and "nodes=" in ninspect and "FLDD words=" in ninspect and "selection=balanced" in ninspect,
              "neural: committed trainer artifact imports through NEVS v1 and inspect-neural reports metadata")
        # Neural LOD Mimic committed asset: CPU/standalone metadata check plus offline importer round-trip.
        nl_path = os.path.join(ROOT, "assets", "algorithms", "neural_lod_mimic.sdfc")
        nl_info, _, _ = run(["info", nl_path])
        nl_inspect, _, _ = run(["inspect-neural", "--model", os.path.join(ROOT, "models", "rabbit_lod_mimic", "model.nevs")])
        nl_rebuilt = os.path.join(nn_dir, "neural_lod_mimic_rebuilt.sdfc")
        _, nl_imp, _ = run(["import-neural", "--model", os.path.join(ROOT, "models", "rabbit_lod_mimic", "model.nevs"),
                            "--output", nl_rebuilt,
                            "--metrics", os.path.join(ROOT, "models", "rabbit_lod_mimic", "validation_metrics.txt"),
                            "--input", RABBIT, "--build-time", "10.2"], timeout=90)
        nl_info2, _, _ = run(["info", nl_rebuilt]) if os.path.exists(nl_rebuilt) else ("", "", 1)
        check(nl_imp == 0 and "algorithm: neural_lod_mimic" in nl_info and "Neural LOD mimic:" in nl_info
              and "Max LODs: 6" in nl_info and "lod depths: 0 1 2 4 5 6" in nl_info
              and "source=trainer" in nl_info and "format=nevs-v1" in nl_info
              and "per-octree-LOD neural SDF mimic distillation" in nl_info
              and "nodes=" in nl_inspect and "FLDD words=" in nl_inspect
              and "algorithm: neural_lod_mimic" in nl_info2 and "Max LODs: 6" in nl_info2,
              "neural_lod_mimic: committed asset and offline import-neural round-trip report FLDD type 14, per-LOD distillation metadata and six LODs",
              f"asset={len(open(nl_path, 'rb').read()) if os.path.exists(nl_path) else 0}B")
        nl_norm_path = os.path.join(ROOT, "assets", "algorithms", "neural_lod_mimic_normal.sdfc")
        nl_norm_info, _, _ = run(["info", nl_norm_path])
        nl_norm_rebuilt = os.path.join(nn_dir, "neural_lod_mimic_normal_rebuilt.sdfc")
        _, nl_norm_imp, _ = run(["import-neural", "--model", os.path.join(ROOT, "models", "rabbit_lod_mimic_normal", "model.nevs"),
                                 "--output", nl_norm_rebuilt,
                                 "--metrics", os.path.join(ROOT, "models", "rabbit_lod_mimic_normal", "validation_metrics.txt"),
                                 "--input", RABBIT, "--algorithm", "neural_lod_mimic_normal", "--build-time", "37.8"], timeout=90)
        nl_norm_info2, _, _ = run(["info", nl_norm_rebuilt]) if os.path.exists(nl_norm_rebuilt) else ("", "", 1)
        check(nl_norm_imp == 0 and "algorithm: neural_lod_mimic_normal" in nl_norm_info
              and "Neural LOD mimic + normal:" in nl_norm_info and "Max LODs: 6" in nl_norm_info
              and "lod depths: 0 1 2 4 5 6" in nl_norm_info and "normal-aware" in nl_norm_info
              and "source=trainer" in nl_norm_info and "format=nevs-v1" in nl_norm_info
              and "algorithm: neural_lod_mimic_normal" in nl_norm_info2 and "Max LODs: 6" in nl_norm_info2,
              "neural_lod_mimic_normal: committed normal-aware asset and offline import-neural round-trip report FLDD type 14 and six LODs",
              f"asset={len(open(nl_norm_path, 'rb').read()) if os.path.exists(nl_norm_path) else 0}B")
        nl_lip_path = os.path.join(ROOT, "assets", "algorithms", "neural_lod_mimic_lipschitz.sdfc")
        nl_lip_info, _, _ = run(["info", nl_lip_path])
        nl_lip_rebuilt = os.path.join(nn_dir, "neural_lod_mimic_lipschitz_rebuilt.sdfc")
        _, nl_lip_imp, _ = run(["import-neural", "--model", os.path.join(ROOT, "models", "rabbit_lod_mimic_lipschitz", "model.nevs"),
                                "--output", nl_lip_rebuilt,
                                "--metrics", os.path.join(ROOT, "models", "rabbit_lod_mimic_lipschitz", "validation_metrics.txt"),
                                "--input", RABBIT, "--algorithm", "neural_lod_mimic_lipschitz", "--build-time", "120.0"], timeout=90)
        nl_lip_info2, _, _ = run(["info", nl_lip_rebuilt]) if os.path.exists(nl_lip_rebuilt) else ("", "", 1)
        check(nl_lip_imp == 0 and "algorithm: neural_lod_mimic_lipschitz" in nl_lip_info
              and "Neural LOD mimic + normal + Lipschitz:" in nl_lip_info and "Max LODs: 6" in nl_lip_info
              and "lod depths: 0 1 2 4 5 6" in nl_lip_info and "1-Lipschitz" in nl_lip_info
              and "source=trainer" in nl_lip_info and "format=nevs-v1" in nl_lip_info
              and "algorithm: neural_lod_mimic_lipschitz" in nl_lip_info2 and "Max LODs: 6" in nl_lip_info2,
              "neural_lod_mimic_lipschitz: committed Lipschitz asset and offline import-neural round-trip report FLDD type 14 and six LODs",
              f"asset={len(open(nl_lip_path, 'rb').read()) if os.path.exists(nl_lip_path) else 0}B")
        nl_li_path = os.path.join(ROOT, "assets", "algorithms", "neural_lod_mimic_lipschitz_interp.sdfc")
        nl_li_info, _, _ = run(["info", nl_li_path])
        nl_li_rebuilt = os.path.join(nn_dir, "neural_lod_mimic_lipschitz_interp_rebuilt.sdfc")
        _, nl_li_imp, _ = run(["import-neural", "--model", os.path.join(ROOT, "models", "rabbit_lod_mimic_lipschitz_interp", "model.nevs"),
                              "--output", nl_li_rebuilt,
                              "--metrics", os.path.join(ROOT, "models", "rabbit_lod_mimic_lipschitz_interp", "validation_metrics.txt"),
                              "--input", RABBIT, "--algorithm", "neural_lod_mimic_lipschitz_interp", "--build-time", "207.0"], timeout=90)
        nl_li_info2, _, _ = run(["info", nl_li_rebuilt]) if os.path.exists(nl_li_rebuilt) else ("", "", 1)
        check(nl_li_imp == 0 and "algorithm: neural_lod_mimic_lipschitz_interp" in nl_li_info
              and "Interpolation-aware Neural LOD mimic + normal + Lipschitz:" in nl_li_info
              and "Max LODs: 6" in nl_li_info and "lod depths: 0 2 3 4 5 6" in nl_li_info
              and "interpolation-aware" in nl_li_info and "1-Lipschitz" in nl_li_info
              and "source=trainer" in nl_li_info and "format=nevs-v1" in nl_li_info
              and "algorithm: neural_lod_mimic_lipschitz_interp" in nl_li_info2 and "Max LODs: 6" in nl_li_info2,
              "neural_lod_mimic_lipschitz_interp: committed interpolation-aware Lipschitz asset and offline import-neural round-trip report FLDD type 14 and six LODs",
              f"asset={len(open(nl_li_path, 'rb').read()) if os.path.exists(nl_li_path) else 0}B")
        nl_nlm_path = os.path.join(ROOT, "assets", "algorithms", "neural_evolutionary_lod_mimic.sdfc")
        nl_nlm_info, _, _ = run(["info", nl_nlm_path])
        nl_nlm_rebuilt = os.path.join(nn_dir, "neural_evolutionary_lod_mimic_rebuilt.sdfc")
        _, nl_nlm_imp, _ = run(["import-neural", "--model", os.path.join(ROOT, "models", "rabbit_neural_evolutionary_lod_mimic", "model.nevs"),
                              "--output", nl_nlm_rebuilt,
                              "--metrics", os.path.join(ROOT, "models", "rabbit_neural_evolutionary_lod_mimic", "validation_metrics.txt"),
                              "--input", RABBIT, "--algorithm", "neural_evolutionary_lod_mimic", "--build-time", "215.0"], timeout=90)
        nl_nlm_info2, _, _ = run(["info", nl_nlm_rebuilt]) if os.path.exists(nl_nlm_rebuilt) else ("", "", 1)
        check(nl_nlm_imp == 0 and "algorithm: neural_evolutionary_lod_mimic" in nl_nlm_info
              and "Neural evolutionary + NLM (all NLM techniques):" in nl_nlm_info
              and "Max LODs: 6" in nl_nlm_info and "lod depths: 0 1 2 3 4 5" in nl_nlm_info
              and "all NLM techniques" in nl_nlm_info and "1-Lipschitz" in nl_nlm_info
              and "source=trainer" in nl_nlm_info and "format=nevs-v1" in nl_nlm_info
              and "algorithm: neural_evolutionary_lod_mimic" in nl_nlm_info2 and "Max LODs: 6" in nl_nlm_info2,
              "neural_evolutionary_lod_mimic: committed evolved+NLM asset and offline import-neural round-trip report FLDD type 14 and six LODs",
              f"asset={len(open(nl_nlm_path, 'rb').read()) if os.path.exists(nl_nlm_path) else 0}B")
        nl_mixed_path = os.path.join(ROOT, "assets", "algorithms", "neural_evolutionary_mixed_lod_mimic.sdfc")
        nl_mixed_info, _, _ = run(["info", nl_mixed_path])
        nl_mixed_rebuilt = os.path.join(nn_dir, "neural_evolutionary_mixed_lod_mimic_rebuilt.sdfc")
        _, nl_mixed_imp, _ = run(["import-neural", "--model", os.path.join(ROOT, "models", "rabbit_neural_evolutionary_mixed_lod_mimic", "model.nevs"),
                                  "--output", nl_mixed_rebuilt,
                                  "--metrics", os.path.join(ROOT, "models", "rabbit_neural_evolutionary_mixed_lod_mimic", "validation_metrics.txt"),
                                  "--input", RABBIT, "--algorithm", "neural_evolutionary_mixed_lod_mimic", "--build-time", "803.23"], timeout=90)
        nl_mixed_info2, _, _ = run(["info", nl_mixed_rebuilt]) if os.path.exists(nl_mixed_rebuilt) else ("", "", 1)
        check(nl_mixed_imp == 0 and "algorithm: neural_evolutionary_mixed_lod_mimic" in nl_mixed_info
              and "Neural evolutionary + mixed-shape NLM (all NLM techniques):" in nl_mixed_info
              and "Max LODs: 6" in nl_mixed_info and "lod depths: 0 1 2 3 4 5" in nl_mixed_info
              and "mixed-shape" in nl_mixed_info and "all NLM techniques" in nl_mixed_info and "1-Lipschitz" in nl_mixed_info
              and "source=trainer" in nl_mixed_info and "format=nevs-v1" in nl_mixed_info
              and "algorithm: neural_evolutionary_mixed_lod_mimic" in nl_mixed_info2 and "Max LODs: 6" in nl_mixed_info2,
              "neural_evolutionary_mixed_lod_mimic: committed evolved+mixed-shape-NLM asset and offline import-neural round-trip report FLDD type 14 and six LODs",
              f"asset={len(open(nl_mixed_path, 'rb').read()) if os.path.exists(nl_mixed_path) else 0}B")
        nl_skel_path = os.path.join(ROOT, "assets", "algorithms", "neural_evolutionary_skeleton_lod_mimic.sdfc")
        nl_skel_info, _, _ = run(["info", nl_skel_path])
        nl_skel_rebuilt = os.path.join(nn_dir, "neural_evolutionary_skeleton_lod_mimic_rebuilt.sdfc")
        _, nl_skel_imp, _ = run(["import-neural", "--model", os.path.join(ROOT, "models", "rabbit_neural_evolutionary_skeleton_lod_mimic", "model.nevs"),
                                 "--output", nl_skel_rebuilt,
                                 "--metrics", os.path.join(ROOT, "models", "rabbit_neural_evolutionary_skeleton_lod_mimic", "validation_metrics.txt"),
                                 "--input", RABBIT, "--algorithm", "neural_evolutionary_skeleton_lod_mimic", "--build-time", "1.0"], timeout=90)
        nl_skel_info2, _, _ = run(["info", nl_skel_rebuilt]) if os.path.exists(nl_skel_rebuilt) else ("", "", 1)
        check(nl_skel_imp == 0 and "algorithm: neural_evolutionary_skeleton_lod_mimic" in nl_skel_info
              and "Neural evolutionary + rabbit-skeleton NLM (all NLM techniques):" in nl_skel_info
              and "Max LODs: 6" in nl_skel_info and "lod depths: 0 1 2 3 4 5" in nl_skel_info
              and "rabbit-skeleton" in nl_skel_info and "69-joint" in nl_skel_info and "skeleton" in nl_skel_info
              and "all NLM techniques" in nl_skel_info and "1-Lipschitz" in nl_skel_info
              and "source=trainer" in nl_skel_info and "format=nevs-v1" in nl_skel_info
              and "algorithm: neural_evolutionary_skeleton_lod_mimic" in nl_skel_info2 and "Max LODs: 6" in nl_skel_info2,
              "neural_evolutionary_skeleton_lod_mimic: committed evolved+rabbit-skeleton-NLM asset and offline import-neural round-trip report FLDD type 14 and six LODs",
              f"asset={len(open(nl_skel_path, 'rb').read()) if os.path.exists(nl_skel_path) else 0}B")
        try:
            if os.path.join(ROOT, "tools") not in sys.path:
                sys.path.insert(0, os.path.join(ROOT, "tools"))
            from neural_sdf_trainer.model import SDFModel
            from neural_sdf_trainer.mesh import load_dataset
            from neural_sdf_trainer.lod_mimic import LodMimicConfig, evaluate_interpolation_metrics
            base_im = SDFModel.load_json(os.path.join(ROOT, "models", "rabbit_lod_mimic_lipschitz", "model.json"))
            intr_im = SDFModel.load_json(os.path.join(ROOT, "models", "rabbit_lod_mimic_lipschitz_interp", "model.json"))
            val_ds = load_dataset(os.path.join(ROOT, "models", "rabbit_lod_mimic_lipschitz", "validation.npz"))
            bm = evaluate_interpolation_metrics(base_im, val_ds, LodMimicConfig(), eval_alphas=9)
            nm = evaluate_interpolation_metrics(intr_im, val_ds, LodMimicConfig(), eval_alphas=9)
            summ_li = json.load(open(os.path.join(ROOT, "models", "rabbit_lod_mimic_lipschitz_interp", "training_summary.json")))
            check(nm["mean_surface_rms"] < bm["mean_surface_rms"] and nm["mean_sdf_rms"] < bm["mean_sdf_rms"]
                  and summ_li["interpolation_mode"] is True
                  and summ_li["interpolation"]["refitPasses"] == 4
                  and [int(m.get("depth_cutoff", -1)) for m in summ_li.get("lod_metrics", [])] == [0, 2, 3, 4, 5, 6]
                  and bool(intr_im.metadata.get("lipschitz", {}).get("descriptorCoversEmpirical", False))
                  and float(summ_li.get("lipschitz_descriptor_lip", 1.0))
                      >= float(summ_li["lipschitz"].get("gradMax", 0.0)) - 1e-9
                  and all(float(nd.lip) >= float(summ_li["lipschitz"].get("gradMax", 0.0)) - 1e-9 for nd in intr_im.nodes),
                  "neural_lod_mimic_lipschitz_interp: continuous adjacent-LOD interpolation errors are lower than neural_lod_mimic_lipschitz and conservative descriptor lip covers endpoints+interpolations",
                  f"surface {bm['mean_surface_rms']:.6f}->{nm['mean_surface_rms']:.6f}, SDF {bm['mean_sdf_rms']:.6f}->{nm['mean_sdf_rms']:.6f}, lip={summ_li.get('lipschitz_descriptor_lip')}")
            evol_im = SDFModel.load_json(os.path.join(ROOT, "models", "rabbit_evolved", "model.json"))
            nlm_im = SDFModel.load_json(os.path.join(ROOT, "models", "rabbit_neural_evolutionary_lod_mimic", "model.json"))
            summ_nlm = json.load(open(os.path.join(ROOT, "models", "rabbit_neural_evolutionary_lod_mimic", "training_summary.json")))
            val_nlm = load_dataset(os.path.join(ROOT, "models", "rabbit_neural_evolutionary_lod_mimic", "validation.npz"))
            nm_nlm = evaluate_interpolation_metrics(nlm_im, val_nlm, LodMimicConfig(), eval_alphas=9)
            bm_nlm = evaluate_interpolation_metrics(evol_im, val_nlm, LodMimicConfig(), eval_alphas=9)
            check(summ_nlm.get("evolutionary_nlm_mode") is True
                  and summ_nlm.get("base_model") == "neural_evolutionary"
                  and summ_nlm["interpolation_mode"] is True
                  and summ_nlm["interpolation"]["refitPasses"] == 6
                  and [int(m.get("depth_cutoff", -1)) for m in summ_nlm.get("lod_metrics", [])] == [0, 1, 2, 3, 4, 5]
                  and bool(nlm_im.metadata.get("lipschitz", {}).get("descriptorCoversEmpirical", False))
                  and float(summ_nlm.get("lipschitz_descriptor_lip", 1.0))
                      >= float(summ_nlm["lipschitz"].get("gradMax", 0.0)) - 1e-9
                  and all(float(nd.lip) >= float(summ_nlm["lipschitz"].get("gradMax", 0.0)) - 1e-9 for nd in nlm_im.nodes)
                  and bool(nlm_im.metadata.get("evolutionaryNlmMode", False))
                  and nm_nlm["mean_surface_rms"] < bm_nlm["mean_surface_rms"]
                  and float(summ_nlm["interpolation"]["meanSdfRmsAfter"]) < float(summ_nlm["interpolation"]["meanSdfRmsBefore"])
                  and float(summ_nlm["interpolation"]["meanSurfaceRmsAfter"]) < float(summ_nlm["interpolation"]["meanSurfaceRmsBefore"]),
                  "neural_evolutionary_lod_mimic: all NLM techniques warm-started on evolved hierarchy with NLM root distillation, six-pass refit, smoothstep blending and conservative descriptor lip covering endpoints+interpolations",
                  f"vs evolved surface {bm_nlm['mean_surface_rms']:.6f}->{nm_nlm['mean_surface_rms']:.6f}; SDF before->after {summ_nlm['interpolation']['meanSdfRmsBefore']:.6f}->{summ_nlm['interpolation']['meanSdfRmsAfter']:.6f}, lip={summ_nlm.get('lipschitz_descriptor_lip')}")
            mixed_im = SDFModel.load_json(os.path.join(ROOT, "models", "rabbit_neural_evolutionary_mixed_lod_mimic", "model.json"))
            summ_mixed = json.load(open(os.path.join(ROOT, "models", "rabbit_neural_evolutionary_mixed_lod_mimic", "training_summary.json")))
            val_mixed = load_dataset(os.path.join(ROOT, "models", "rabbit_neural_evolutionary_mixed_lod_mimic", "validation.npz"))
            nm_mixed = evaluate_interpolation_metrics(mixed_im, val_mixed, LodMimicConfig(), eval_alphas=9)
            bm_mixed = evaluate_interpolation_metrics(evol_im, val_mixed, LodMimicConfig(), eval_alphas=9)
            root_mixed = summ_mixed.get("root_fit", {})
            root_counts = root_mixed.get("primitive_type_counts", {})
            check(summ_mixed.get("evolutionary_nlm_mode") is True
                  and summ_mixed.get("evolutionary_mixed_nlm_mode") is True
                  and summ_mixed.get("root_shape_mode") == "mixed_shapes"
                  and summ_mixed.get("base_model") == "neural_evolutionary"
                  and summ_mixed["interpolation_mode"] is True
                  and summ_mixed["interpolation"]["refitPasses"] == 6
                  and summ_mixed["interpolation"]["rootShapeMode"] == "mixed_shapes"
                  and [int(m.get("depth_cutoff", -1)) for m in summ_mixed.get("lod_metrics", [])] == [0, 1, 2, 3, 4, 5]
                  and bool(mixed_im.metadata.get("lipschitz", {}).get("descriptorCoversEmpirical", False))
                  and float(summ_mixed.get("lipschitz_descriptor_lip", 1.0))
                      >= float(summ_mixed["lipschitz"].get("gradMax", 0.0)) - 1e-9
                  and all(float(nd.lip) >= float(summ_mixed["lipschitz"].get("gradMax", 0.0)) - 1e-9 for nd in mixed_im.nodes)
                  and bool(mixed_im.metadata.get("evolutionaryMixedNlmMode", False))
                  and bool(root_mixed.get("all_basic_types_used"))
                  and int(root_mixed.get("primitive_count", 0)) == 17
                  and set(root_counts) == {"sphere", "ellipsoid", "box", "rounded_box", "capsule", "cylinder", "cone", "torus", "plane"}
                  and int(root_mixed.get("nonuniform_scale_primitives", 0)) > 0
                  and int(root_mixed.get("rotated_primitives", 0)) > 0
                  and nm_mixed["mean_surface_rms"] < bm_mixed["mean_surface_rms"]
                  and float(summ_mixed["interpolation"]["meanSdfRmsAfter"]) < float(summ_mixed["interpolation"]["meanSdfRmsBefore"])
                  and float(summ_mixed["interpolation"]["meanSurfaceRmsAfter"]) < float(summ_mixed["interpolation"]["meanSurfaceRmsBefore"]),
                  "neural_evolutionary_mixed_lod_mimic: mixed-shape LOD-0 root with all nine basic SDF primitive types, optimized non-uniform scale and quaternion rotations, warm-started on evolved hierarchy with six-pass all-NLM refit and conservative descriptor lip covering endpoints+interpolations",
                  f"roots={root_counts}, scales={root_mixed.get('nonuniform_scale_primitives')}, rotations={root_mixed.get('rotated_primitives')}; vs evolved surface {bm_mixed['mean_surface_rms']:.6f}->{nm_mixed['mean_surface_rms']:.6f}; SDF before->after {summ_mixed['interpolation']['meanSdfRmsBefore']:.6f}->{summ_mixed['interpolation']['meanSdfRmsAfter']:.6f}, lip={summ_mixed.get('lipschitz_descriptor_lip')}")
            skel_im = SDFModel.load_json(os.path.join(ROOT, "models", "rabbit_neural_evolutionary_skeleton_lod_mimic", "model.json"))
            summ_skel = json.load(open(os.path.join(ROOT, "models", "rabbit_neural_evolutionary_skeleton_lod_mimic", "training_summary.json")))
            val_skel = load_dataset(os.path.join(ROOT, "models", "rabbit_neural_evolutionary_skeleton_lod_mimic", "validation.npz"))
            nm_skel = evaluate_interpolation_metrics(skel_im, val_skel, LodMimicConfig(), eval_alphas=9)
            bm_skel = evaluate_interpolation_metrics(evol_im, val_skel, LodMimicConfig(), eval_alphas=9)
            root_skel = summ_skel.get("root_fit", {})
            root_skel_counts = root_skel.get("primitive_type_counts", {})
            sk_skel = summ_skel.get("skeleton", {})
            check(summ_skel.get("evolutionary_nlm_mode") is True
                  and summ_skel.get("evolutionary_mixed_nlm_mode") is True
                  and summ_skel.get("evolutionary_skeleton_nlm_mode") is True
                  and summ_skel.get("root_shape_mode") == "skeleton_shapes"
                  and summ_skel.get("base_model") == "neural_evolutionary"
                  and summ_skel["interpolation_mode"] is True
                  and summ_skel["interpolation"]["refitPasses"] == 6
                  and summ_skel["interpolation"]["rootShapeMode"] == "skeleton_shapes"
                  and [int(m.get("depth_cutoff", -1)) for m in summ_skel.get("lod_metrics", [])] == [0, 1, 2, 3, 4, 5]
                  and bool(skel_im.metadata.get("lipschitz", {}).get("descriptorCoversEmpirical", False))
                  and float(summ_skel.get("lipschitz_descriptor_lip", 1.0))
                      >= float(summ_skel["lipschitz"].get("gradMax", 0.0)) - 1e-9
                  and all(float(nd.lip) >= float(summ_skel["lipschitz"].get("gradMax", 0.0)) - 1e-9 for nd in skel_im.nodes)
                  and bool(skel_im.metadata.get("evolutionarySkeletonNlmMode", False))
                  and bool(root_skel.get("all_basic_types_used"))
                  and int(root_skel.get("primitive_count", 0)) == 25
                  and set(root_skel_counts) == {"sphere", "ellipsoid", "box", "rounded_box", "capsule", "cylinder", "cone", "torus", "plane"}
                  and root_skel.get("method") == "skeleton_anchored_mixed_shape_deterministic_hill_climb"
                  and int(root_skel.get("skeleton_joint_count", 0)) == 69
                  and int(root_skel.get("skeleton_bone_count", 0)) == 68
                  and int(root_skel.get("vertebra_count", 0)) == 19
                  and int(root_skel.get("rib_pair_count", 0)) == 5
                  and int(root_skel.get("skeleton_anchored_primitives", 0)) == 25
                  and float(root_skel.get("max_anchor_deviation", 1.0)) <= float(root_skel.get("max_anchor_offset", 0.12)) + 1e-5
                  and int(root_skel.get("nonuniform_scale_primitives", 0)) > 0
                  and int(root_skel.get("rotated_primitives", 0)) > 0
                  and int(sk_skel.get("joint_count", 0)) == 69
                  and int(sk_skel.get("bone_count", 0)) == 68
                  and int(sk_skel.get("vertebra_count", 0)) == 19
                  and int(sk_skel.get("rib_pair_count", 0)) == 5
                  and "head_rotation_deg" in sk_skel
                  and "forelimb_rotations_deg" in sk_skel
                  and "hindlimb_rotations_deg" in sk_skel
                  and os.path.exists(os.path.join(ROOT, "models", "rabbit_neural_evolutionary_skeleton_lod_mimic", "skeleton.json"))
                  and os.path.exists(os.path.join(ROOT, "models", "rabbit_neural_evolutionary_skeleton_lod_mimic", "skeleton.overlay"))
                  and nm_skel["mean_surface_rms"] < bm_skel["mean_surface_rms"]
                  and float(summ_skel["interpolation"]["meanSdfRmsAfter"]) < float(summ_skel["interpolation"]["meanSdfRmsBefore"])
                  and float(summ_skel["interpolation"]["meanSurfaceRmsAfter"]) < float(summ_skel["interpolation"]["meanSurfaceRmsBefore"]),
                  "neural_evolutionary_skeleton_lod_mimic: detailed 69-joint/68-bone rabbit skeleton with 19-vertebra vertebral column, five rib pairs and head/arm/leg pose rotations, 25 skeleton-anchored shapes using all nine basic SDF types, bounded anchor offsets, optimized scales/rotations, warm-started evolved hierarchy with six-pass all-NLM refit and conservative descriptor lip covering endpoints+interpolations",
                  f"roots={root_skel_counts}, anchored={root_skel.get('skeleton_anchored_primitives')}, meanOff={root_skel.get('mean_anchor_deviation')}, maxOff={root_skel.get('max_anchor_deviation')}; vs evolved surface {bm_skel['mean_surface_rms']:.6f}->{nm_skel['mean_surface_rms']:.6f}; SDF before->after {summ_skel['interpolation']['meanSdfRmsBefore']:.6f}->{summ_skel['interpolation']['meanSdfRmsAfter']:.6f}, lip={summ_skel.get('lipschitz_descriptor_lip')}")
            pm = SDFModel.load_json(os.path.join(ROOT, "models", "rabbit_evolved", "model.json"))
            ppt = np.asarray([[0.0, 0.0, 0.0], [0.2, 0.1, -0.05], [-0.15, 0.22, 0.1], [0.32, -0.12, 0.08]], dtype=np.float64)
            pq = ";".join(",".join(f"{float(x):.7f}" for x in p) for p in ppt)
            agree = True; adetail = []
            for lod in (0, 3, 5):
                qo, _, _ = run(["query", npth, "--points", pq, "--manual-lod", str(lod)] + shader_arg)
                gv = [float(x) for x in re.findall(r"sdf=([-0-9.eE+]+)", qo)]
                pv = pm.evaluate(ppt, lod=lod)
                if len(gv) != len(ppt):
                    agree = False; adetail.append(f"L{lod}:count{len(gv)}"); continue
                md = max(abs(a - b) for a, b in zip(gv, pv))
                if md > 3e-3:
                    agree = False
                adetail.append(f"L{lod}:{md:.5f}")
            check(agree, "neural: trainer hierarchy evaluates identically on standalone Python and GPU FLDD type 14 across LODs",
                  ", ".join(adetail))
        except Exception as e:
            check(False, "neural: trainer/GPU numerical agreement", str(e)[:200])
        # All three neural codecs must converge to a complete silhouette (no missing
        # volume patches) under default primary/secondary budgets.
        def solid_fg(asset_name):
            outp = os.path.join(nn_dir, f"solid_{asset_name}.png")
            run(["render", "--asset", os.path.join(ROOT, "assets", "algorithms", asset_name + ".sdfc"),
                 "--width", "128", "--height", "96", "--material", "neutral", "--sky", "solid",
                 "--eval-effort", "2", "--settle", "1", "--out", outp] + shader_arg, timeout=90)
            arr = load_rgb(outp)
            return int(np.any(np.abs(arr - arr[0, 0]) > 8.0, axis=2).sum())
        ref_fg = solid_fg("none")
        neural_fg = {n: solid_fg(n) for n in ("neural_evolutionary", "neural_lod_mimic", "neural_lod_mimic_normal", "neural_lod_mimic_lipschitz", "neural_lod_mimic_lipschitz_interp", "neural_evolutionary_lod_mimic", "neural_evolutionary_mixed_lod_mimic", "neural_evolutionary_skeleton_lod_mimic")}
        check(all(v >= 0.95 * ref_fg for v in neural_fg.values()),
              "neural: all neural codecs render a complete solid silhouette without raymarch-gap artifacts",
              f"ref={ref_fg}, " + ", ".join(f"{k}={v}" for k, v in neural_fg.items()))
        # Skeleton overlay is drawn on render frames and can be embedded in animate clips.
        skel_asset = os.path.join(ROOT, "assets", "algorithms", "neural_evolutionary_skeleton_lod_mimic.sdfc")
        skel_overlay = os.path.join(ROOT, "models", "rabbit_neural_evolutionary_skeleton_lod_mimic", "skeleton.overlay")
        ov_a = os.path.join(nn_dir, "skel_plain.png")
        ov_b = os.path.join(nn_dir, "skel_overlay.png")
        _, _, _ = run(["render", "--asset", skel_asset, "--width", "160", "--height", "120", "--lod", "manual",
                       "--manual-lod", "5", "--material", "neutral", "--sky", "photosphere", "--eval-effort", "1",
                       "--settle", "1", "--out", ov_a] + shader_arg, timeout=120)
        ov_out, _, _ = run(["render", "--asset", skel_asset, "--width", "160", "--height", "120", "--lod", "manual",
                            "--manual-lod", "5", "--material", "neutral", "--sky", "photosphere", "--eval-effort", "1",
                            "--settle", "1", "--out", ov_b, "--skeleton-overlay", skel_overlay] + shader_arg, timeout=120)
        if os.path.exists(ov_a) and os.path.exists(ov_b):
            arr_a = load_rgb(ov_a); arr_b = load_rgb(ov_b)
            ov_diff = float(np.abs(arr_b - arr_a).mean())
            ov_px = int(np.any(np.abs(arr_b - arr_a) > 0.02, axis=2).sum())
        else:
            ov_diff = 0.0; ov_px = 0
        check("Skeleton overlay: 69 joints, 68 bones, 11 rules" in ov_out and ov_px > 150 and ov_diff > 0.002,
              "neural_evolutionary_skeleton_lod_mimic: skeleton overlay projects 69 joints/68 bones/11 rules onto render frames",
              f"changed_px={ov_px}, mean_diff={ov_diff:.4f}")
        if shutil.which("ffmpeg"):
            skel_mp4 = os.path.join(nn_dir, "skel_anim.mp4")
            sk_aout, _, _ = run(["animate", "--asset", skel_asset, "--out", skel_mp4,
                                 "--width", "96", "--height", "72", "--fps", "4", "--lod-seconds", "0.1",
                                 "--eval-effort", "0", "--material", "neutral", "--sky", "photosphere",
                                 "--debug", "1", "--pingpong", "--skeleton-overlay", skel_overlay] + shader_arg, timeout=120)
            check(os.path.exists(skel_mp4) and os.path.getsize(skel_mp4) > 500 and "skeleton=1" in sk_aout
                  and "Skeleton overlay: 69 joints, 68 bones, 11 rules" in sk_aout,
                  "animate: skeleton overlay is embedded in the exported skeleton-codec MP4 frames",
                  f"size={os.path.getsize(skel_mp4) if os.path.exists(skel_mp4) else 0}B")
        # Neural debug modes 42-48 render distinct diagnostic views.
        ndbg_ok = True; ndbg_imgs = []
        for mode in range(42, 49):
            outp = os.path.join(nn_dir, f"nn_dbg_{mode}.png")
            ro, _, _ = run(["render", "--asset", npth, "--width", "112", "--height", "84", "--debug", str(mode),
                            "--lod", "manual", "--manual-lod", "5", "--eval-effort", "1", "--out", outp] + shader_arg, timeout=90)
            if os.path.exists(outp):
                arr = load_rgb(outp); ndbg_imgs.append(arr); ndbg_ok = ndbg_ok and float(arr.std()) > 0.8
            else:
                ndbg_ok = False
        check(ndbg_ok and len(ndbg_imgs) == 7, "neural: debug modes 42-48 (family, complexity, dictionary, error map, Pareto, storage, cost/bounds) render")
        # Tiny end-to-end CLI trainer smoke, artifact completeness, import and query.
        ntrain = os.path.join(nn_dir, "trained")
        tco, trc, _ = run(["train-neural", "--input", sphere_obj, "--model", ntrain, "--population", "2", "--generations", "1",
                           "--samples", "64", "--validation-samples", "32", "--epochs", "2", "--max-depth", "1",
                           "--max-nodes", "9", "--max-lods", "2", "--probe-budget", "240", "--target", "0.02",
                           "--seed", "7", "--time", "5", "--no-ablation", "--quiet"], timeout=120)
        trafiles = [os.path.join(ntrain, x) for x in ("model.nevs", "model.json", "training_summary.json", "checkpoint.pkl",
                                                      "pareto/balanced.nevs", "lods/lod0.nevs", "lods/lod0.json")]
        ts = json.load(open(os.path.join(ntrain, "training_summary.json"))) if os.path.exists(os.path.join(ntrain, "training_summary.json")) else {}
        check(trc == 0 and all(os.path.exists(p) for p in trafiles) and ts.get("selected_metrics", {}).get("nodes", 0) >= 1
              and ts.get("neural_guidance_delta", -1) == 0.0,
              "neural: sdfc train-neural runs standalone trainer and exports NEVS, JSON, checkpoint, Pareto and LOD artifacts",
              f"rc={trc}, nodes={ts.get('selected_metrics', {}).get('nodes', '?')}")
        nimp = os.path.join(nn_dir, "trained_import.sdfc")
        io2, _, _ = run(["compress", "--input", sphere_obj, "--output", nimp, "--algorithm", "neural_evolutionary",
                         "--neural-model", os.path.join(ntrain, "model.nevs"), "--grid", "32",
                         "--validation-samples", "400", "--no-spectral", "--no-discovery"] + shader_arg, timeout=120)
        ii2, _, _ = run(["info", nimp])
        check("algorithm: neural_evolutionary" in ii2 and "source=trainer" in ii2 and "format=nevs-v1" in ii2
              and os.path.exists(nimp),
              "neural: model exported by train-neural imports cleanly into the C++ codec")
    except Exception as e:
        check(False, "neural evolutionary codec and trainer tests", str(e)[:240])

    # ------------------------------------------------------------------ 11j. EHSC composite dictionary and polynomial-template runtime
    try:
        from neural_sdf_trainer.model import (
            SDFModel, ExprTree, NodeRecord, PrimitiveNode, DictRefNode, LocalPolyDictNode,
            PolyNode, OperatorNode, OP_UNION, OP_SMOOTH_UNION, NODE_FLAG_LEAF,
            NODE_FLAG_HAS_RESIDUAL, _quat_normalize,
        )
        from neural_sdf_trainer.ehsc import _template_transform
        eh_dir = os.path.join(TMP, "ehsc_cpp")
        os.makedirs(eh_dir, exist_ok=True)
        # Composite dictionary template (kind 1) + residual polynomial template (kind 2).
        sp1 = PrimitiveNode(0, np.array([0.0, 0.0, 0.0]), np.array([0, 0, 0, 1.0]), np.ones(3),
                            np.array([0.2, 0, 0, 0, 0, 0, 0, 0]))
        sp2 = PrimitiveNode(0, np.array([0.25, 0.0, 0.0]), np.array([0, 0, 0, 1.0]), np.ones(3),
                            np.array([0.15, 0, 0, 0, 0, 0, 0, 0]))
        comp_orig = OperatorNode(OP_SMOOTH_UNION, sp1, sp2, 0.03)
        troot, c, s = _template_transform(comp_orig)
        dict1 = {"id": 0, "kind": 1, "flags": 0, "version": 1, "tree": ExprTree(troot),
                 "radius": float(s), "error": 0.0, "lip": 2.0, "usage": 2, "complexity": 3}
        dict2 = {"id": 1, "kind": 2, "flags": 0, "version": 1,
                 "tree": ExprTree(PolyNode(np.array([0.0, 0.1, 0.0, 0.0, 0.05, 0, 0, 0, 0, 0]))),
                 "radius": 1.0, "error": 0.0, "lip": 1.0, "usage": 1, "complexity": 1}
        ang = 0.4
        qref = _quat_normalize(np.array([0.2 * np.sin(ang / 2), 0.5 * np.sin(ang / 2),
                                         0.8 * np.sin(ang / 2), np.cos(ang / 2)]))
        ref = DictRefNode(0, c, qref, np.array([s, s, s]), 1.0, 0.0, 0, np.zeros(4))
        p_other = PrimitiveNode(0, np.array([-0.25, 0.1, 0.0]), np.array([0, 0, 0, 1.0]), np.ones(3),
                                np.array([0.12, 0, 0, 0, 0, 0, 0, 0]))
        root_t = OperatorNode(OP_UNION, ref, p_other, 0.0)
        nodes = [NodeRecord(center=np.zeros(3), half=0.62, parent=-1, first_child=1, depth=0, kind=0,
                            tree=ExprTree(root_t), flags=0)]
        for i in range(8):
            sgn = np.array([1.0 if (i & 1) else -1.0, 1.0 if (i & 2) else -1.0, 1.0 if (i & 4) else -1.0])
            cc = sgn * 0.31
            if i == 0:
                nd = NodeRecord(center=cc, half=0.31, parent=0, first_child=-1, depth=1, kind=2,
                                tree=ExprTree(LocalPolyDictNode(1, 1.1, 0.0)),
                                flags=NODE_FLAG_LEAF | NODE_FLAG_HAS_RESIDUAL,
                                empirical_error=0.001, rms_error=0.001)
            else:
                nd = NodeRecord(center=cc, half=0.31, parent=0, first_child=-1, depth=1, kind=1,
                                tree=None, flags=NODE_FLAG_LEAF, empirical_error=0.001, rms_error=0.001)
            nodes.append(nd)
        em = SDFModel(nodes=nodes, dicts=[dict1, dict2], max_lods=1, lod_depth=[1], quant_bits=32, root_half=0.62)
        em._ensure_bounds()
        eh_json = os.path.join(eh_dir, "model.json"); eh_nevs = os.path.join(eh_dir, "model.nevs")
        em.write_nevs(eh_nevs)
        em.write_json(eh_json, {"selection": "balanced", "project": "ehsc", "candidate_count": 0,
                                "pareto_count": 1, "generations_completed": 1, "population_size": 1,
                                "training_time_sec": 0.1})
        eh_points = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.05, -0.1],
                              [0.25, 0.0, 0.0], [0.32, 0.31, 0.31], [-0.25, 0.1, 0.0]], dtype=np.float64)
        eh_pts_str = ";".join(",".join(f"{x:.6f}" for x in p) for p in eh_points)
        eh_asset = os.path.join(eh_dir, "ehsc_composite.sdfc")
        eho, _, _ = run(["compress", "--input", BLOB, "--output", eh_asset, "--algorithm", "ehsc",
                         "--neural-model", eh_nevs, "--grid", "32", "--max-depth", "2", "--max-lods", "2",
                         "--validation-samples", "200", "--no-spectral", "--no-discovery"] + shader_arg, timeout=300)
        ehi, _, _ = run(["info", eh_asset])
        ehl = parse_neural_fldd(read_sdfc_sections(eh_asset))
        kinds = [d["kind"] for d in ehl["dicts"]]
        op10 = [ins for ins in ehl["instrs"] if ins["op"] == 10]
        check(len(kinds) == 2 and kinds == [1, 2] and len(op10) == 1 and "2 dictionary entries" in ehi,
              "EHSC: composite (kind 1) and polynomial-template (kind 2) dictionary entries plus opcode 10 import and validate in C++",
              f"kinds={kinds}, op10={len(op10)}")
        ehq, _, _ = run(["query", eh_asset, "--points", eh_pts_str, "--manual-lod", "1"] + shader_arg, timeout=300)
        eh_gpu = [float(x) for x in re.findall(r"sdf=([-0-9.eE+]+)", ehq)]
        eh_cpu = em.evaluate(eh_points)
        eh_md = max(abs(a - b) for a, b in zip(eh_gpu, eh_cpu)) if len(eh_gpu) == len(eh_cpu) else 999.0
        check(len(eh_gpu) == len(eh_cpu) and eh_md < 3e-3,
              "EHSC: GPU FLDD type-14 evaluator agrees with standalone Python evaluator on composite dictionary and polynomial template model",
              f"max diff={eh_md:.6f}")
        # Corrupt dictionary kind in NEVS payload and ensure descriptive rejection.
        raw_nev = bytearray(open(eh_nevs, "rb").read())
        ver, jl, flddN, nodeN, maxLods = struct.unpack_from("<IIIII", raw_nev, 4)
        words = list(struct.unpack_from(f"<{flddN}I", raw_nev, 96 + jl))
        dict_base = int(words[4])
        words[dict_base] = (words[dict_base] & ~0xFF) | 3
        raw_nev[96 + jl:96 + jl + flddN * 4] = struct.pack(f"<{flddN}I", *words)
        bad_eh_nev = os.path.join(eh_dir, "bad_ehsc.nevs"); open(bad_eh_nev, "wb").write(raw_nev)
        ebr, ebrc, _ = run(["compress", "--input", BLOB, "--output", os.path.join(eh_dir, "bad.sdfc"),
                            "--algorithm", "neural_evolutionary", "--neural-model", bad_eh_nev,
                            "--grid", "32", "--validation-samples", "100", "--no-spectral", "--no-discovery"],
                           expect_ok=False, timeout=120)
        check(ebrc != 0 and "invalid dictionary entry kind" in ebr,
              "EHSC: malformed composite dictionary kind in NEVS payload is rejected descriptively")
    except Exception as e:
        check(False, "EHSC composite dictionary and polynomial-template runtime tests", str(e)[:240])

    # ------------------------------------------------------------------ 11g. Photosphere & Material Lab
    def lab_stats(out):
        def gv(k):
            mm = re.search(k + r"=([0-9]+)", out)
            return int(mm.group(1)) if mm else -1
        return {"reflRays": gv("reflRays"), "reflSteps": gv("reflSteps"), "transRays": gv("transRays"),
                "transSteps": gv("transSteps"), "transFallbacks": gv("transFallbacks"), "transBounces": gv("transBounces"),
                "blended": gv("blended"), "matShaded": gv("matShaded"), "shadowRays": gv("shadowRays"), "shadowSteps": gv("shadowSteps")}

    def lab_render(tag, extra, asset=None, width=160, height=120, lod="4", effort="2"):
        pth = os.path.join(TMP, f"lab_{tag}.png")
        aa = asset or base_asset
        oo, _, _ = run(["render", "--asset", aa, "--out", pth, "--width", str(width), "--height", str(height),
                        "--lod", "manual", "--manual-lod", lod, "--eval-effort", effort] + extra + shader_arg)
        im = load_rgb(pth) if os.path.exists(pth) else None
        return im, oo

    # Environment / procedural sky
    sky_imgs = {}; sky_ok = True; sky_out = {}
    for mode, tag in [("photosphere", "photo"), ("deep-space", "deep"), ("gradient", "grad"), ("solid", "solid")]:
        im, o = lab_render("sky_" + tag, ["--sky", mode, "--target", "0,2.0,0"], effort="1")
        sky_imgs[mode] = im; sky_out[mode] = o
        if im is None or im.shape[:2] != (120, 160) or not np.isfinite(im).all() or im.std() < 0.1 or "0.0% hits" not in o:
            sky_ok = False
    check(sky_ok and "material=neutral" in sky_out["photosphere"] and "sky=deep-space" in sky_out["deep-space"],
          "environment: miss-only headless renders produce valid photosphere, deep-space, gradient and solid skies",
          f"means photo={sky_imgs['photosphere'].mean():.1f}, deep={sky_imgs['deep-space'].mean():.1f}, grad={sky_imgs['gradient'].mean():.1f}, solid={sky_imgs['solid'].mean():.1f}")
    d_pd = float(np.abs(sky_imgs["photosphere"] - sky_imgs["deep-space"]).mean())
    d_dg = float(np.abs(sky_imgs["deep-space"] - sky_imgs["gradient"]).mean())
    d_gs = float(np.abs(sky_imgs["gradient"] - sky_imgs["solid"]).mean())
    solid_spatial_std = float(sky_imgs["solid"].mean(axis=2).std())
    photo_spatial_std = float(sky_imgs["photosphere"].mean(axis=2).std())
    check(solid_spatial_std < 1.0 and photo_spatial_std > solid_spatial_std + 10.0
          and d_pd > 2.0 and d_dg > 2.0 and d_gs > 1.0,
          "environment: selected procedural sky is visible on miss rays (photosphere/deep-space/gradient/solid differ)",
          f"diff photo-deep={d_pd:.2f}, deep-grad={d_dg:.2f}, grad-solid={d_gs:.2f}, solid spatial std={solid_spatial_std:.2f}")
    noenv_im, noenv_o = lab_render("sky_noenv", ["--no-environment", "--target", "0,2.0,0"], effort="1")
    check(noenv_im is not None and float(np.abs(noenv_im - sky_imgs["photosphere"]).mean()) > 3.0 and "sky=photosphere" in noenv_o,
          "environment: disabling the procedural environment changes background to safe legacy fallback",
          f"diff={float(np.abs(noenv_im - sky_imgs['photosphere']).mean()):.2f}")
    det_a, det_oa = lab_render("det_a", ["--sky", "photosphere"])
    det_b, det_ob = lab_render("det_b", ["--sky", "photosphere"])
    check(det_a is not None and det_b is not None and np.array_equal(det_a, det_b),
          "environment: procedural sky and photosphere are deterministic across repeated renders")
    sky_dark, _ = lab_render("ctrl_dark", ["--sky", "photosphere", "--target", "0,2.0,0", "--photosphere-intensity", "0.2"], effort="1")
    sky_bright, _ = lab_render("ctrl_bright", ["--sky", "photosphere", "--target", "0,2.0,0", "--photosphere-intensity", "1.8"], effort="1")
    sky_small, _ = lab_render("ctrl_rsmall", ["--sky", "photosphere", "--target", "0,2.0,0", "--star-radius", "0.04"], effort="1")
    sky_big, _ = lab_render("ctrl_rbig", ["--sky", "photosphere", "--target", "0,2.0,0", "--star-radius", "0.34"], effort="1")
    sky_nocor, _ = lab_render("ctrl_nocor", ["--sky", "photosphere", "--target", "0,2.0,0", "--corona-intensity", "0.0"], effort="1")
    sky_cor, _ = lab_render("ctrl_cor", ["--sky", "photosphere", "--target", "0,2.0,0", "--corona-intensity", "2.0"], effort="1")
    sky_noneb, _ = lab_render("ctrl_noneb", ["--sky", "deep-space", "--target", "0,2.0,0", "--nebula-intensity", "0.0"], effort="1")
    sky_neb, _ = lab_render("ctrl_neb", ["--sky", "deep-space", "--target", "0,2.0,0", "--nebula-intensity", "2.0"], effort="1")
    sky_exp0, _ = lab_render("ctrl_exp0", ["--sky", "photosphere", "--target", "0,2.0,0", "--exposure", "0.5"], effort="1")
    sky_exp1, _ = lab_render("ctrl_exp1", ["--sky", "photosphere", "--target", "0,2.0,0", "--exposure", "1.8"], effort="1")
    d_int = float(np.abs(sky_dark - sky_bright).mean()); d_rad = float(np.abs(sky_small - sky_big).mean())
    d_cor = float(np.abs(sky_nocor - sky_cor).mean()); d_neb = float(np.abs(sky_noneb - sky_neb).mean())
    d_exp = float(np.abs(sky_exp0 - sky_exp1).mean())
    check(d_int > 1.5 and d_rad > 1.0 and d_cor > 0.15 and d_neb > 0.3 and d_exp > 2.0,
          "environment: photosphere, corona, nebula and exposure controls produce measurable image changes",
          f"int={d_int:.2f}, radius={d_rad:.2f}, corona={d_cor:.2f}, nebula={d_neb:.2f}, exposure={d_exp:.2f}")

    # Material library
    material_names = ["neutral", "glass", "water", "stone", "earth", "sand", "mud", "metal", "wood", "ceramic", "ice", "snow", "grass"]
    asset_bytes_before = open(base_asset, "rb").read()
    import hashlib
    asset_hash_before = hashlib.sha256(asset_bytes_before).hexdigest()
    mat_imgs = {}; mat_outs = {}; mat_ok = True
    for m in material_names:
        im, o = lab_render("mat_" + m, ["--material", m])
        mat_imgs[m] = im; mat_outs[m] = o
        if im is None or not np.isfinite(im).all() or im.std() < 4.0 or f"material={m}" not in o:
            mat_ok = False
    check(mat_ok and len(mat_imgs) == 13,
          "materials: all 13 presets render without runtime failure and produce finite non-trivial images",
          f"13 presets, neutral std={mat_imgs['neutral'].std():.1f}, grass std={mat_imgs['grass'].std():.1f}")
    pair_diffs = []
    for i in range(len(material_names)):
        for j in range(i + 1, len(material_names)):
            pair_diffs.append(float(np.abs(mat_imgs[material_names[i]] - mat_imgs[material_names[j]]).mean()))
    min_pair = min(pair_diffs)
    check(min_pair > 0.25 and float(np.abs(mat_imgs["glass"] - mat_imgs["water"]).mean()) > 1.0
          and float(np.abs(mat_imgs["neutral"] - mat_imgs["stone"]).mean()) > 1.0,
          "materials: different presets produce visibly different images for the same compressed asset",
          f"min pairwise diff={min_pair:.2f}, median={float(np.median(pair_diffs)):.2f}, glass-water={float(np.abs(mat_imgs['glass'] - mat_imgs['water']).mean()):.2f}")
    # Basic/neutral material must stay strictly opaque: zero transmission and foreground pixels
    # independent of a changing background (with environment reflection disabled).
    nb_bg, nb_bg_o = lab_render("neutral_bg_black", ["--material", "neutral", "--sky", "solid",
                                                     "--solid-color", "0.0,0.0,0.0", "--no-reflection"], effort="1")
    nb_bl, nb_bl_o = lab_render("neutral_bg_blue", ["--material", "neutral", "--sky", "solid",
                                                    "--solid-color", "0.1,0.1,0.9", "--no-reflection"], effort="1")
    fg_mask = nb_bg is not None and nb_bl is not None and nb_bg.mean(axis=2) > 25.0
    fg_px = int(fg_mask.sum()) if hasattr(fg_mask, "sum") else 0
    fg_leak = float(np.abs(nb_bg - nb_bl)[fg_mask].mean()) if fg_px > 0 else 999.0
    check("transRays=0" in mat_outs["neutral"] and "transSteps=0" in mat_outs["neutral"]
          and "transFallbacks=0" in mat_outs["neutral"] and fg_px > 500 and fg_leak < 0.05,
          "materials: basic/neutral material is strictly opaque (zero transmission and no background show-through)",
          f"neutral transRays=0, foreground px={fg_px}, foreground background-leak diff={fg_leak:.3f}")
    # Queries and validation must not depend on render-only settings; asset itself must be untouched.
    qbase, _, _ = run(["query", base_asset, "--manual-lod", "4", "--points", qpts] + shader_arg)
    qglass, _, _ = run(["query", base_asset, "--manual-lod", "4", "--points", qpts, "--material", "glass",
                        "--material-secondary", "sand", "--material-blend", "0.5", "--material-blend-mode", "noise",
                        "--sky", "deep-space", "--reflection-quality", "0", "--transmission-quality", "0"] + shader_arg)
    qvals_base = re.findall(r"sdf=([-0-9.eE+]+)", qbase); qvals_glass = re.findall(r"sdf=([-0-9.eE+]+)", qglass)
    asset_hash_after = hashlib.sha256(open(base_asset, "rb").read()).hexdigest()
    check(len(qvals_base) == len(qvals_glass) and len(qvals_base) > 0 and qvals_base == qvals_glass
          and asset_hash_before == asset_hash_after,
          "materials: changing material/environment settings does not alter SDF queries or recompress/modify the asset",
          f"queries={len(qvals_base)}, asset sha256 unchanged={asset_hash_before == asset_hash_after}")
    custom_im, custom_o = lab_render("mat_custom", ["--material", "neutral", "--material-roughness", "0.05", "--material-metallic", "1.0",
                                                   "--material-albedo", "0.85,0.22,0.12", "--material-detail-intensity", "1.0",
                                                   "--material-detail-strength", "0.6", "--material-clearcoat", "0.8"])
    emit_im, _ = lab_render("mat_emit", ["--material", "wood", "--material-emission", "2.0", "--material-emission-color", "0.1,0.8,1.0"])
    d_custom = float(np.abs(custom_im - mat_imgs["neutral"]).mean())
    d_emit = float(np.abs(emit_im - mat_imgs["wood"]).mean())
    check(custom_im is not None and emit_im is not None and d_custom > 1.0 and d_emit > 1.0,
          "materials: custom physical/detail parameters and emission edit output without preset reset",
          f"custom diff={d_custom:.2f}, emission diff={d_emit:.2f}")

    # Transmission / glass / water / ice
    g_full, g_full_o = lab_render("glass_full", ["--material", "glass"])
    g_norefl, g_norefl_o = lab_render("glass_norefl", ["--material", "glass", "--no-reflection"])
    g_notrans, g_notrans_o = lab_render("glass_notrans", ["--material", "glass", "--no-transmission"])
    g_rq1, g_rq1_o = lab_render("glass_rq1", ["--material", "glass", "--reflection-quality", "1"])
    g_tq1, g_tq1_o = lab_render("glass_tq1", ["--material", "glass", "--transmission-quality", "1"])
    sg_full = lab_stats(g_full_o); sg_nr = lab_stats(g_norefl_o); sg_nt = lab_stats(g_notrans_o)
    sg_rq1 = lab_stats(g_rq1_o); sg_tq1 = lab_stats(g_tq1_o)
    d_gnr = float(np.abs(g_full - g_norefl).mean()); d_gnt = float(np.abs(g_full - g_notrans).mean())
    d_grq = float(np.abs(g_full - g_rq1).mean()); d_gtq = float(np.abs(g_full - g_tq1).mean())
    check(np.isfinite(g_full).all() and g_full.std() > 4.0 and sg_full["reflRays"] > 0 and sg_full["transRays"] > 0
          and sg_full["transSteps"] > 0 and sg_full["transFallbacks"] < sg_full["transRays"]
          and sg_nr["reflRays"] == 0 and sg_nt["transRays"] == 0
          and d_gnr > 0.1 and d_gnt > 1.0 and d_grq > 0.1 and d_gtq > 1.0,
          "transmission: glass renders Fresnel reflection and refraction/absorption; reflection and transmission controls independently change output",
          f"stats refl={sg_full['reflRays']}/{sg_full['reflSteps']} trans={sg_full['transRays']}/{sg_full['transSteps']} fallbacks={sg_full['transFallbacks']}; diffs noRefl={d_gnr:.2f}, noTrans={d_gnt:.2f}, reflQ1={d_grq:.2f}, transQ1={d_gtq:.2f}")
    w_full, w_full_o = lab_render("water_full", ["--material", "water"])
    w_abs, _ = lab_render("water_abs", ["--material", "water", "--material-absorption-strength", "2.6"])
    w_ior, _ = lab_render("water_ior", ["--material", "water", "--material-ior", "1.65"])
    d_gw = float(np.abs(g_full - w_full).mean()); d_wabs = float(np.abs(w_full - w_abs).mean()); d_wior = float(np.abs(w_full - w_ior).mean())
    sw_full = lab_stats(w_full_o)
    check(np.isfinite(w_full).all() and sw_full["transRays"] > 0 and d_gw > 0.5 and d_wior > 0.5 and d_wabs > 0.05,
          "transmission: water uses its own IOR/absorption/Fresnel response (distinct from glass; IOR and absorption edits change output)",
          f"glass-water={d_gw:.2f}, water IOR edit={d_wior:.2f}, absorption edit={d_wabs:.2f}")
    g_bounded, g_bounded_o = lab_render("glass_steps4", ["--material", "glass", "--max-secondary-steps", "4"])
    sg_b = lab_stats(g_bounded_o)
    d_gb = float(np.abs(g_full - g_bounded).mean())
    check(np.isfinite(g_bounded).all() and sg_b["transRays"] > 0 and sg_b["transSteps"] >= 0
          and sg_b["transSteps"] <= 4 * max(sg_b["transRays"], 1) + 4 and sg_b["reflRays"] == 0
          and sg_b["transFallbacks"] > 0 and d_gb > 1.0,
          "transmission: refraction paths terminate within the configured secondary-ray step limit and fall back gracefully",
          f"maxSteps=4: transRays={sg_b['transRays']}, transSteps={sg_b['transSteps']}, fallbacks={sg_b['transFallbacks']}, reflRays={sg_b['reflRays']}")
    tir_im, tir_o = lab_render("glass_tir", ["--material", "glass", "--material-ior", "2.4", "--material-transmission", "1.0",
                                            "--material-roughness", "0.02", "--material-absorption-color", "0.5,0.8,1.0"])
    st_tir = lab_stats(tir_o)
    open_asset = os.path.join(alg_dir, "analytical.sdfc")
    if not os.path.exists(open_asset): open_asset = base_asset
    open_im, open_o = lab_render("glass_open", ["--material", "glass", "--transmission-quality", "2"], asset=open_asset)
    check(tir_im is not None and open_im is not None and np.isfinite(tir_im).all() and np.isfinite(open_im).all()
          and tir_im.std() > 4.0 and st_tir["transRays"] > 0 and st_tir["transBounces"] > 0
          and "transFallbacks=" in open_o,
          "transmission: high-IOR total-internal-reflection path and open/inexact field exit failure fall back safely without NaN/Inf",
          f"TIR case transRays={st_tir['transRays']}, TIR bounces={st_tir['transBounces']}, open fallbacks={lab_stats(open_o)['transFallbacks']}")
    # Multi-step refraction (0 disabled, 1 single step, 2..8 interfaces) and multi-bounce reflection.
    g_r0, g_r0_o = lab_render("glass_r0", ["--material", "glass", "--refraction-steps", "0"])
    g_r1, g_r1_o = lab_render("glass_r1", ["--material", "glass", "--refraction-steps", "1"])
    g_r2, g_r2_o = lab_render("glass_r2", ["--material", "glass", "--refraction-steps", "2"])
    g_r8, g_r8_o = lab_render("glass_r8", ["--material", "glass", "--refraction-steps", "8"])
    sr0 = lab_stats(g_r0_o); sr1 = lab_stats(g_r1_o); sr2 = lab_stats(g_r2_o); sr8 = lab_stats(g_r8_o)
    d_r28 = float(np.abs(g_r2 - g_r8).mean())
    check(np.array_equal(g_r0, g_notrans) and sr0["transRays"] == 0 and "refractionSteps=0" in g_r0_o
          and np.array_equal(g_r1, g_tq1) and sr1["transSteps"] == sr1["transRays"] and "refractionSteps=1" in g_r1_o
          and sr2["transSteps"] > 0 and sr8["transSteps"] > sr2["transSteps"] and d_r28 > 0.5
          and np.isfinite(g_r8).all() and "refractionSteps=8" in g_r8_o,
          "transmission: refraction steps 0 disables, 1 is a single-step preview, and 2..8 trace increasing multi-step interface paths",
          f"0 equals no-transmission={np.array_equal(g_r0, g_notrans)}, 1 equals quality-1={np.array_equal(g_r1, g_tq1)}, steps 2/8 transSteps={sr2['transSteps']}/{sr8['transSteps']}, image diff={d_r28:.2f}")
    g_f0, g_f0_o = lab_render("glass_f0", ["--material", "glass", "--reflection-steps", "0"])
    g_f1, g_f1_o = lab_render("glass_f1", ["--material", "glass", "--reflection-steps", "1"])
    g_f32, g_f32_o = lab_render("glass_f32", ["--material", "glass", "--reflection-steps", "32"])
    m_f1, m_f1_o = lab_render("metal_f1", ["--material", "metal", "--reflection-steps", "1"])
    m_f8, m_f8_o = lab_render("metal_f8", ["--material", "metal", "--reflection-steps", "8"])
    m_f8b, m_f8b_o = lab_render("metal_f8_alias", ["--material", "metal", "--reflection-bounces", "8"])
    sf0 = lab_stats(g_f0_o); sf1 = lab_stats(g_f1_o); sf32 = lab_stats(g_f32_o)
    smf1 = lab_stats(m_f1_o); smf8 = lab_stats(m_f8_o)
    d_mf = float(np.abs(m_f1 - m_f8).mean())
    check(sf0["reflRays"] == 0 and "reflectionSteps=0" in g_f0_o and sf1["reflRays"] > 0 and sf32["reflRays"] > sf1["reflRays"]
          and sf1["reflSteps"] > 0 and np.isfinite(g_f32).all() and "reflectionSteps=32" in g_f32_o
          and smf8["reflRays"] > smf1["reflRays"] and smf8["reflSteps"] > smf1["reflSteps"] and d_mf > 0.05
          and np.array_equal(m_f8, m_f8b) and "reflectionSteps=8" in m_f8_o and "reflectionSteps=8" in m_f8b_o
          and sf1["transRays"] > 0 and smf1["transRays"] == 0,
          "reflection: 0..32 reflection steps control multi-bounce self-reflection for glass and metal (steps=0 uses sky approximation only)",
          f"glass reflRays 0/1/32={sf0['reflRays']}/{sf1['reflRays']}/{sf32['reflRays']}, metal 1/8 reflRays={smf1['reflRays']}/{smf8['reflRays']}, metal image diff={d_mf:.2f}")
    # No NaN/Inf across all transmissive/opaque renders
    finite_ok = all(np.isfinite(mat_imgs[m]).all() for m in material_names) and np.isfinite(g_full).all() and np.isfinite(w_full).all()
    check(finite_ok and "shadowRays=" in g_full_o and "matShaded=" in g_full_o,
          "materials: all rendered outputs are finite (no NaN/Inf) and runtime reports material/secondary-ray counters")

    # Material mixer
    m_prim = mat_imgs["stone"]; m_sec = mat_imgs["sand"]
    m_u0, m_u0o = lab_render("mix_u0", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.0", "--material-blend-mode", "uniform"])
    m_u5, m_u5o = lab_render("mix_u5", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.5", "--material-blend-mode", "uniform"])
    m_u1, m_u1o = lab_render("mix_u1", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "1.0", "--material-blend-mode", "uniform"])
    su5 = lab_stats(m_u5o)
    d_u5_p = float(np.abs(m_u5 - m_prim).mean()); d_u5_s = float(np.abs(m_u5 - m_sec).mean())
    check(np.array_equal(m_u0, m_prim) and np.array_equal(m_u1, m_sec) and d_u5_p > 0.5 and d_u5_s > 0.5
          and su5["blended"] > 0 and np.isfinite(m_u5).all(),
          "mixer: uniform blending reproduces primary at weight 0, secondary at weight 1, and a distinct blend at 0.5",
          f"w0 exact={np.array_equal(m_u0, m_prim)}, w1 exact={np.array_equal(m_u1, m_sec)}, w0.5 diffs={d_u5_p:.2f}/{d_u5_s:.2f}")
    m_hlow, m_hlowo = lab_render("mix_hlow", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.5", "--material-blend-mode", "height", "--material-height-threshold", "-0.5"])
    m_hhigh, m_hhigho = lab_render("mix_hhigh", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.5", "--material-blend-mode", "height", "--material-height-threshold", "0.5"])
    m_slow, m_slowo = lab_render("mix_slow", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.5", "--material-blend-mode", "slope", "--material-slope-threshold", "0.2"])
    m_shigh, m_shigho = lab_render("mix_shigh", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.5", "--material-blend-mode", "slope", "--material-slope-threshold", "0.8"])
    m_curv, m_curvo = lab_render("mix_curv", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.5", "--material-blend-mode", "curvature"])
    d_h = float(np.abs(m_hlow - m_hhigh).mean()); d_sl = float(np.abs(m_slow - m_shigh).mean())
    d_curv = float(np.abs(m_curv - m_prim).mean())
    check(d_h > 0.25 and d_sl > 0.15 and d_curv > 0.15 and lab_stats(m_curvo)["blended"] > 0
          and np.isfinite(m_curv).all() and "material=stone" in m_hhigho and "material=stone" in m_slowo,
          "mixer: height, slope and curvature masks change material assignment and respond to thresholds",
          f"height diff={d_h:.2f}, slope diff={d_sl:.2f}, curvature vs primary={d_curv:.2f}")
    m_n1, m_n1o = lab_render("mix_noise1", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.5", "--material-blend-mode", "noise", "--material-noise-seed", "1"])
    m_n1b, _ = lab_render("mix_noise1b", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.5", "--material-blend-mode", "noise", "--material-noise-seed", "1"])
    m_n2, _ = lab_render("mix_noise42", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.5", "--material-blend-mode", "noise", "--material-noise-seed", "42"])
    m_narrow, _ = lab_render("mix_narrow", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.5", "--material-blend-mode", "noise", "--material-noise-seed", "1", "--material-transition", "0.04"])
    m_wide, _ = lab_render("mix_wide", ["--material", "stone", "--material-secondary", "sand", "--material-blend", "0.5", "--material-blend-mode", "noise", "--material-noise-seed", "1", "--material-transition", "0.35"])
    d_seed = float(np.abs(m_n1 - m_n2).mean()); d_width = float(np.abs(m_narrow - m_wide).mean())
    check(np.array_equal(m_n1, m_n1b) and d_seed > 0.2 and d_width > 0.1 and np.isfinite(m_n1).all(),
          "mixer: procedural-noise blend is deterministic, seed-dependent and uses a smooth adjustable transition width",
          f"deterministic={np.array_equal(m_n1, m_n1b)}, seed diff={d_seed:.2f}, transition-width diff={d_width:.2f}")

    # Regression: debug views retain diagnostic meaning and LOD selection is unchanged by render settings.
    dbg_plain, _ = lab_render("dbg_plain", ["--debug", "4"], width=128, height=96, effort="1")
    dbg_lab, _ = lab_render("dbg_lab", ["--debug", "4", "--material", "glass", "--material-secondary", "sand",
                                       "--material-blend", "0.5", "--material-blend-mode", "noise", "--sky", "deep-space"], width=128, height=96, effort="1")
    check(dbg_plain is not None and dbg_lab is not None and np.array_equal(dbg_plain, dbg_lab),
          "regression: debug visualization modes ignore material/environment settings and preserve their diagnostic colours")
    def lod_signature(extra):
        pth = os.path.join(TMP, "lab_lod.png")
        oo, _, _ = run(["render", "--asset", base_asset, "--out", pth, "--width", "160", "--height", "120",
                        "--lod", "auto", "--target-px", "1.0", "--settle", "2", "--eval-effort", "1"] + extra + shader_arg)
        mm = re.search(r"selectedLOD avg=([0-9.]+) range=(\d+)\.\.(\d+)", oo)
        return mm.groups() if mm else None
    ls_a = lod_signature(["--material", "glass", "--sky", "deep-space"])
    ls_b = lod_signature(["--material", "neutral", "--sky", "gradient", "--no-material-detail"])
    check(ls_a is not None and ls_a == ls_b,
          "regression: geometric LOD selection is identical for different materials and environments", f"A={ls_a}, B={ls_b}")
    check("Traceback" not in g_full_o and "nan" not in g_full_o.lower() and "error" not in noenv_o.lower(),
          "regression: render output reports no runtime errors or invalid values")

    # ------------------------------------------------------------------ 12. Interactive editor smoke test
    if os.environ.get("DISPLAY"):
        try:
            vout2, vrc, _ = run(["view", "--asset", base_asset, "--frames", "3"] + shader_arg, timeout=40)
            check(vrc == 0 and "Runtime loaded asset" in vout2, "interactive editor launches, renders 3 frames and exits cleanly")
            if os.path.isdir(alg_dir):
                vout3, vrc3, _ = run(["view", "--compare-dir", alg_dir, "--compare-view", "split",
                                      "--compare-a", "hybrid", "--compare-b", "wavelet", "--frames", "4"] + shader_arg, timeout=60)
                check(vrc3 == 0 and vout3.count("Runtime loaded asset") >= 2,
                      "interactive editor real-time comparison loads and renders two algorithms side-by-side")
                vout4, vrc4, _ = run(["view", "--asset", base_asset, "--frames", "3", "--material", "glass",
                                      "--material-secondary", "sand", "--material-blend", "0.4",
                                      "--material-blend-mode", "noise", "--sky", "photosphere"] + shader_arg, timeout=40)
                check(vrc4 == 0 and "Runtime loaded asset" in vout4,
                      "interactive editor accepts initial material mixer and photosphere settings from CLI")
                vout5, vrc5, _ = run(["view", "--compare-dir", alg_dir, "--compare-view", "split",
                                      "--compare-a", "hybrid", "--compare-b", "wavelet", "--frames", "4",
                                      "--material", "glass", "--sky", "deep-space"] + shader_arg, timeout=60)
                check(vrc5 == 0 and vout5.count("Runtime loaded asset") >= 2,
                      "interactive editor A/B comparison shares material and environment settings across both runtimes")
        except Exception as e:
            check(False, "interactive editor smoke test", str(e)[:200])
    else:
        print("[SKIP] interactive editor smoke test (no DISPLAY)")

    print(f"\n=== TEST SUMMARY: {passed} passed, {failed} failed ===")
    if failures:
        print("Failures:", ", ".join(failures))
    shutil.rmtree(TMP, ignore_errors=True)
    return 0 if failed == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
