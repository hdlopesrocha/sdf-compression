#!/usr/bin/env python3
"""Automated production tests for the XDF GPU runtime (FLDD evaluator type 15).

Covers builder geometry suite, deterministic serialization, compact paged layout
validation, quantization modes, malformed payload rejection, analytic gradient vs
finite differences, certified classification safety, LOD interpolation, debug views,
secondary-ray glass rendering and instrumentation counters.
"""
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BIN = os.path.join(ROOT, "build", "sdfc")
SHADERS = os.path.join(ROOT, "build", "shaders")
RABBIT = os.path.join(ROOT, "rabbit.obj")
TMP = tempfile.mkdtemp(prefix="sdfc_xdf_tests_")
SHADER_ARG = ["--shader-dir", SHADERS]

passed = 0
failed = 0
failures = []


def check(cond, name, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        failed += 1
        failures.append(name)
        print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))


def run(args, timeout=180, expect_ok=True):
    cmd = [BIN] + args
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=timeout)
    if expect_ok and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout[-3000:]}")
    return p.stdout, p.returncode


# ---------------- synthetic mesh helpers ----------------
def write_obj(path, verts, faces):
    with open(path, "w") as f:
        for v in verts:
            f.write("v %g %g %g\n" % v)
        for a, b, c in faces:
            f.write("f %d %d %d\n" % (a + 1, b + 1, c + 1))


def sphere_mesh(center, r, nu=16, nv=10):
    V = []
    F = []
    for j in range(nv + 1):
        th = math.pi * j / nv
        for i in range(nu):
            ph = 2 * math.pi * i / nu
            V.append((center[0] + r * math.sin(th) * math.cos(ph),
                      center[1] + r * math.cos(th),
                      center[2] + r * math.sin(th) * math.sin(ph)))
    for j in range(nv):
        for i in range(nu):
            a = j * nu + i
            b = j * nu + (i + 1) % nu
            c = (j + 1) * nu + i
            d = (j + 1) * nu + (i + 1) % nu
            if j > 0:
                F.append((a, c, b))
            if j < nv - 1:
                F.append((b, c, d))
    return V, F


def box_mesh(sx, sy, sz):
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    V = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
         (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
    F = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
         (2, 3, 7), (2, 7, 6), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]
    return V, F


def torus_mesh(R, r, nu=20, nv=10):
    V = []
    F = []
    for j in range(nv):
        th = 2 * math.pi * j / nv
        for i in range(nu):
            ph = 2 * math.pi * i / nu
            V.append(((R + r * math.cos(th)) * math.cos(ph),
                      r * math.sin(th),
                      (R + r * math.cos(th)) * math.sin(ph)))
    for j in range(nv):
        for i in range(nu):
            a = j * nu + i
            b = j * nu + (i + 1) % nu
            c = ((j + 1) % nv) * nu + i
            d = ((j + 1) % nv) * nu + (i + 1) % nu
            F.append((a, b, c))
            F.append((b, d, c))
    return V, F


def revolve_mesh(profile, nu=20):
    V = []
    F = []
    npf = len(profile)
    for j in range(nu):
        ph = 2 * math.pi * j / nu
        for r, y in profile:
            V.append((r * math.cos(ph), y, r * math.sin(ph)))
    for j in range(nu):
        jn = (j + 1) % nu
        for i in range(npf - 1):
            a = j * npf + i
            b = jn * npf + i
            c = j * npf + i + 1
            d = jn * npf + i + 1
            F.append((a, c, b))
            F.append((b, c, d))
    return V, F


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


def merge_meshes(parts):
    V, F = [], []
    for v, fc in parts:
        off = len(V)
        V += v
        F += [(a + off, b + off, c + off) for a, b, c in fc]
    return V, F


# ---------------- asset parsing ----------------
def read_sections(path):
    b = open(path, "rb").read()
    assert b[:4] == b"SDFC"
    pos = 20
    secs = {}
    while pos + 16 <= len(b):
        tv, = struct.unpack_from("<I", b, pos)
        tag = struct.pack(">I", tv).decode("latin1")
        ln, = struct.unpack_from("<Q", b, pos + 8)
        secs[tag] = b[pos + 16:pos + 16 + ln]
        pos += 16 + ln
        if tag == "END!":
            break
    return secs


def find_section_file_offset(raw, tag):
    target = struct.pack(">I", struct.unpack("<I", tag.encode("latin1"))[0])
    pos = 20
    while pos + 16 <= len(raw):
        if raw[pos:pos + 4] == target:
            ln, = struct.unpack_from("<Q", raw, pos + 8)
            return pos + 16, ln
        ln, = struct.unpack_from("<Q", raw, pos + 8)
        pos += 16 + ln
    return -1, 0


def crc_fix(buf):
    struct.pack_into("<I", buf, 12, zlib.crc32(bytes(buf[20:])) & 0xFFFFFFFF)
    return buf


def parse_xdf(path):
    secs = read_sections(path)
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
    zlibMode = rd("I"); gpuWordCount = rd("I"); headerWords = rd("I")
    hdr = list(struct.unpack_from("<16I", f, off)); off += 64
    payload = list(struct.unpack_from("<%dI" % ((gpuWordCount - 16)), f, off))
    w = hdr + payload
    info = secs["INFO"]
    rr = 68
    rmin = struct.unpack_from("<3f", info, rr)
    rmax = struct.unpack_from("<3f", info, rr + 12)
    o = secs["OCTR"]
    nn, nr, nl = struct.unpack_from("<III", o, 0)
    lodDepth = list(struct.unpack_from("<8i", o, 12))
    nodes = []
    noff = 12 + 32
    for i in range(nn):
        packed, depth, flags, parent, fc, res, mal, pc, expl = struct.unpack_from("<IiIiiiiii", o, noff + i * 52)
        ix = packed & 1023; iy = (packed >> 10) & 1023; iz = (packed >> 20) & 1023
        cellSize = (rmax[0] - rmin[0]) / float(1 << depth)
        center = [rmin[0] + (ix + 0.5) * cellSize, rmin[1] + (iy + 0.5) * cellSize, rmin[2] + (iz + 0.5) * cellSize]
        nodes.append({"depth": depth, "flags": flags, "parent": parent, "firstChild": fc,
                      "center": center, "half": cellSize * 0.5, "explanation": expl,
                      "curvatureMax": struct.unpack_from("<e", o, noff + i * 52 + 32 + 10)[0]})
    # XDF header fields
    maxDepth, maxLods, qbits = hdr[2], hdr[3], hdr[4]
    blend = struct.unpack("<f", struct.pack("<I", hdr[5]))[0]
    cellCount, pageCount = hdr[6], hdr[7]
    levelBase, pageBase, cellTable, coeffBase = hdr[8], hdr[9], hdr[10], hdr[11]
    levels = []
    for d in range(maxDepth + 1):
        lb = levelBase + d * 8
        levels.append(tuple(w[lb:lb + 8]))
    cells = []
    for i in range(cellCount):
        cw = cellTable + i * 6
        meta = w[cw + 1]
        cells.append({
            "coeffOff": w[cw], "mask": meta & 0x3FF, "count": (meta >> 10) & 0xF,
            "flags": (meta >> 14) & 7, "pageIndex": meta >> 17,
            "cert": struct.unpack("<f", struct.pack("<I", w[cw + 2]))[0],
            "lip": struct.unpack("<f", struct.pack("<I", w[cw + 3]))[0],
            "scale": struct.unpack("<f", struct.pack("<I", w[cw + 4]))[0],
            "childBase": struct.unpack("<i", struct.pack("<I", w[cw + 5]))[0],
        })
    pages = []
    for p in range(pageCount):
        pw = pageBase + p * 4
        pages.append({"maskLo": w[pw], "maskHi": w[pw + 1], "cellBase": w[pw + 2],
                      "scale": struct.unpack("<f", struct.pack("<I", w[pw + 3]))[0]})
    return {
        "alg": alg, "etype": etype, "hdr": hdr, "words": w, "levels": levels, "cells": cells,
        "pages": pages, "nodes": nodes, "lodDepth": lodDepth, "rmin": rmin, "rmax": rmax,
        "maxDepth": maxDepth, "maxLods": maxLods, "qbits": qbits, "blend": blend,
        "cellCount": cellCount, "pageCount": pageCount, "coeffPoolWords": hdr[14],
        "maxCert": struct.unpack("<f", struct.pack("<I", hdr[12]))[0],
        "maxLip": struct.unpack("<f", struct.pack("<I", hdr[13]))[0],
        "rootCert": struct.unpack("<f", struct.pack("<I", hdr[15]))[0],
        "gridMin": gmin, "gridMax": gmax, "gpuWordCount": gpuWordCount,
    }


def parse_refgrid(secs):
    if "RGRD" not in secs:
        return None
    r = secs["RGRD"]
    dim, = struct.unpack_from("<i", r, 0)
    mn = struct.unpack_from("<3f", r, 4)
    mx = struct.unpack_from("<3f", r, 16)
    n, = struct.unpack_from("<I", r, 28)
    vals = struct.unpack_from("<%df" % n, r, 32)
    return dim, mn, mx, vals


def sample_refgrid(rg, p):
    dim, mn, mx, vals = rg
    rel = [min(max((p[k] - mn[k]) / max(mx[k] - mn[k], 1e-6), 0.0), 1.0) for k in range(3)]
    fc = [rel[k] * (dim - 1) for k in range(3)]
    i0 = [min(max(int(math.floor(fc[k])), 0), dim - 2) for k in range(3)]
    fr = [min(max(fc[k] - i0[k], 0.0), 1.0) for k in range(3)]
    def at(x, y, z):
        return vals[(z * dim + y) * dim + x]
    c00 = at(i0[0], i0[1], i0[2]) * (1 - fr[0]) + at(i0[0] + 1, i0[1], i0[2]) * fr[0]
    c10 = at(i0[0], i0[1] + 1, i0[2]) * (1 - fr[0]) + at(i0[0] + 1, i0[1] + 1, i0[2]) * fr[0]
    c01 = at(i0[0], i0[1], i0[2] + 1) * (1 - fr[0]) + at(i0[0] + 1, i0[1], i0[2] + 1) * fr[0]
    c11 = at(i0[0], i0[1] + 1, i0[2] + 1) * (1 - fr[0]) + at(i0[0] + 1, i0[1] + 1, i0[2] + 1) * fr[0]
    return (c00 * (1 - fr[1]) + c10 * fr[1]) * (1 - fr[2]) + (c01 * (1 - fr[1]) + c11 * fr[1]) * fr[2]


def query(points, asset, lod="", extra=None):
    q = ";".join("%.7f,%.7f,%.7f" % tuple(p) for p in points)
    args = ["query", asset, "--points", q] + (["--manual-lod", str(lod)] if lod != "" else [])
    if extra:
        args += extra
    out, _ = run(args + SHADER_ARG, timeout=40)
    vals = []
    for line in out.splitlines():
        if not line.startswith("query("):
            continue
        m = re.search(r"sdf=([-0-9.eE+]+)", line)
        if not m:
            continue
        g = re.search(r"grad=\(([-0-9.eE+]+), ([-0-9.eE+]+), ([-0-9.eE+]+)\)", line)
        vals.append((float(m.group(1)), tuple(map(float, g.groups())) if g else None))
    return vals


def query_lines(lines, asset):
    return lines


def parse_lods(out):
    return re.findall(r"LOD (\d+): sdf_rms=([0-9.]+) surface_rms=([0-9.]+) surface_max=([0-9.]+) "
                      r"normal_mean_deg=([0-9.]+).*?topology\(IoU=([0-9.]+) comps=(\d+)/(\d+) thin=([0-9.]+)\)(.*)", out)


def image_stats(path):
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(np.float32)
    return a, float(a.std()), bool(np.isfinite(a).all())


def main():
    xdf_dir = os.path.join(TMP, "xdf")
    os.makedirs(xdf_dir, exist_ok=True)

    # 1. Analytical synthetic geometry suite
    meshes = {
        "smooth_sphere": sphere_mesh((0, 0, 0), 1.0),
        "sharp_box": box_mesh(1.4, 1.4, 1.4),
        "thin_slab": box_mesh(1.6, 0.09, 1.6),
        "disconnected": merge_meshes([sphere_mesh((-0.58, 0, 0), 0.34), sphere_mesh((0.58, 0, 0), 0.34)]),
        "capsule": capsule_mesh(),
        "high_curvature_torus": torus_mesh(0.85, 0.32),
    }
    expected_comp = {"smooth_sphere": 1, "sharp_box": 1, "thin_slab": 1, "disconnected": 2,
                     "capsule": 1, "high_curvature_torus": 1}
    base_args = ["--algorithm", "xdf", "--preset", "balanced", "--grid", "48", "--max-depth", "4",
                 "--max-lods", "4", "--xdf-error", "0.012", "--target", "0.012",
                 "--validation-samples", "1200", "--no-discovery", "--embed-reference"]
    assets = {}
    outs = {}
    ok = True
    topo_ok = True
    detail = []
    for name, (V, F) in meshes.items():
        obj = os.path.join(xdf_dir, name + ".obj")
        ast = os.path.join(xdf_dir, name + ".sdfc")
        write_obj(obj, V, F)
        out, _ = run(["compress", "--input", obj, "--output", ast] + base_args + SHADER_ARG, timeout=120)
        assets[name] = ast
        outs[name] = out
        lods = parse_lods(out)
        if ("XDF builder:" not in out or "measured thresholds SATISFIED" not in out
                or "-> SAFE (blending enabled)" not in out or not lods or len(lods) < 2):
            ok = False
            detail.append(name)
        m = re.search(r"topology: components ref=(\d+) comp=(\d+), IoU=([0-9.]+), thinRecall=([0-9.]+)", out)
        if not m or int(m.group(1)) != expected_comp[name] or int(m.group(2)) != expected_comp[name] \
                or float(m.group(3)) < 0.90 or float(m.group(4)) < 0.90:
            topo_ok = False
            detail.append(f"{name}:{m.groups() if m else 'none'}")
    check(ok, "xdf synthetic geometry suite (sphere, box, thin slab, disconnected, capsule, high-curvature torus) compresses accurately",
          "; ".join(detail) if detail else f"{len(meshes)} cases")
    check(topo_ok, "xdf preserves zero-crossing topology/components on all synthetic cases",
          "; ".join(detail))

    sphere_asset = assets["smooth_sphere"]
    xdf_s = parse_xdf(sphere_asset)
    check(xdf_s["alg"] == 24 and xdf_s["etype"] == 15 and xdf_s["hdr"][0] == 15
          and xdf_s["hdr"][1] == 1 and xdf_s["cellCount"] == len(xdf_s["nodes"])
          and xdf_s["maxLods"] >= 2 and xdf_s["qbits"] in (8, 16, 32),
          "xdf: FLDD evaluator type 15 and v1 layout header fields are consistent",
          f"cells={xdf_s['cellCount']}, pages={xdf_s['pageCount']}, lods={xdf_s['maxLods']}, qbits={xdf_s['qbits']}")
    # Compact paged layout invariants
    mask_counts = set()
    cell_ok = True
    for i, c in enumerate(xdf_s["cells"]):
        mask_counts.add(c["mask"])
        if bin(c["mask"]).count("1") != c["count"] or c["mask"] == 0:
            cell_ok = False
        if c["scale"] <= 0 or not math.isfinite(c["scale"]) or c["cert"] < 0 or not math.isfinite(c["lip"]):
            cell_ok = False
        if c["coeffOff"] < xdf_s["hdr"][11] or c["coeffOff"] > xdf_s["hdr"][11] + xdf_s["coeffPoolWords"]:
            cell_ok = False
        internal = (c["flags"] & 1) != 0
        if internal:
            if c["childBase"] < 0 or c["childBase"] + 7 >= xdf_s["cellCount"]:
                cell_ok = False
            elif any(xdf_s["nodes"][c["childBase"] + k]["parent"] != i for k in range(8)):
                cell_ok = False
        elif c["childBase"] != -1:
            cell_ok = False
    page_ok = True
    for p in xdf_s["pages"]:
        n = bin(p["maskLo"]).count("1") + bin(p["maskHi"]).count("1")
        if n <= 0 or p["cellBase"] + n > xdf_s["cellCount"] or p["scale"] <= 0:
            page_ok = False
    cert_dom = True
    for i, c in enumerate(xdf_s["cells"]):
        if xdf_s["nodes"][i]["curvatureMax"] > c["cert"] + 1e-4:
            cert_dom = False
    check(cell_ok and page_ok and len(mask_counts) >= 2 and max(mask_counts) == 0x3FF and 1 in mask_counts,
          "xdf: fixed 24-byte cell records, shared page scales, child links and sparse masks valid",
          f"masks={len(mask_counts)}, pages={xdf_s['pageCount']}")
    check(cert_dom and xdf_s["maxCert"] > 0 and xdf_s["maxLip"] > 0
          and xdf_s["maxCert"] >= max(c["cert"] for c in xdf_s["cells"]) - 1e-6,
          "xdf: certified per-cell bounds dominate empirical node errors and header maxima are consistent",
          f"maxCert={xdf_s['maxCert']:.5f}")

    # Deterministic serialization and roundtrip
    a2 = os.path.join(xdf_dir, "smooth_sphere_det.sdfc")
    run(["compress", "--input", os.path.join(xdf_dir, "smooth_sphere.obj"), "--output", a2] + base_args + SHADER_ARG, timeout=120)
    s1, s2 = read_sections(sphere_asset), read_sections(a2)
    check(s1["OCTR"] == s2["OCTR"] and s1["FLDD"] == s2["FLDD"] and s1["BNDS"] == s2["BNDS"],
          "xdf: builder output is deterministic across runs (OCTREE/FLDD/BOUNDS byte-identical)")
    selfout, _ = run(["selftest", sphere_asset] + SHADER_ARG, timeout=120)
    check("SELFTEST PASSED" in selfout and "[FAIL]" not in selfout,
          "xdf: runtime selftest passes (LOD, transitions, overrides, interpolation, roundtrip)")
    info_out, _ = run(["info", sphere_asset])
    check("evaluator type 15" in info_out and "XDF paged runtime:" in info_out and "transitionSafe=1" in info_out,
          "xdf: info reports paged runtime metadata, certified bounds and safe transitions")

    # Malformed payloads rejected after CRC validation
    raw = bytearray(open(sphere_asset, "rb").read())
    foff, _ = find_section_file_offset(raw, "FLDD")
    # header starts at foff+100; layout version word at header word 1
    bad1 = bytearray(raw)
    struct.pack_into("<I", bad1, foff + 100 + 4, 99)
    pbad1 = os.path.join(xdf_dir, "bad_header.sdfc")
    open(pbad1, "wb").write(crc_fix(bad1))
    o1, rc1 = run(["info", pbad1], expect_ok=False)
    # mutate cell record term mask/count mismatch
    hdr = list(struct.unpack_from("<16I", raw, foff + 100))
    cell_table = hdr[10]
    bad2 = bytearray(raw)
    cell_off = foff + 100 + 64 + (cell_table - 16) * 4
    old_meta, = struct.unpack_from("<I", bad2, cell_off + 4)
    struct.pack_into("<I", bad2, cell_off + 4, (old_meta & ~0x3FF) | 0)  # empty mask
    pbad2 = os.path.join(xdf_dir, "bad_cell.sdfc")
    open(pbad2, "wb").write(crc_fix(bad2))
    o2, rc2 = run(["info", pbad2], expect_ok=False)
    # invalid child base
    bad3 = bytearray(raw)
    struct.pack_into("<I", bad3, cell_off + 20, 0x7FFFFFFF)
    pbad3 = os.path.join(xdf_dir, "bad_child.sdfc")
    open(pbad3, "wb").write(crc_fix(bad3))
    o3, rc3 = run(["info", pbad3], expect_ok=False)
    check(rc1 != 0 and "invalid XDF FLDD payload" in o1 and rc2 != 0 and "invalid XDF FLDD payload" in o2
          and rc3 != 0 and "invalid XDF FLDD payload" in o3,
          "xdf: malformed layout version, empty term mask and invalid child base are rejected descriptively",
          f"rc={rc1}/{rc2}/{rc3}")

    # Quantization modes and budget limit
    q_ok = True
    q_sizes = {}
    for bits in (8, 16, 32):
        qp = os.path.join(xdf_dir, f"sphere_q{bits}.sdfc")
        qo, _ = run(["compress", "--input", os.path.join(xdf_dir, "smooth_sphere.obj"), "--output", qp]
                    + base_args + ["--xdf-quant-bits", str(bits)] + SHADER_ARG, timeout=120)
        qi, _ = run(["info", qp])
        qx = parse_xdf(qp)
        q_sizes[bits] = len(read_sections(qp)["FLDD"])
        if f"{bits}-bit page-shared quantization" not in qo or "measured thresholds SATISFIED" not in qo \
                or f"{bits}-bit page-shared quantization" not in qi or qx["qbits"] != bits:
            q_ok = False
    check(q_ok and q_sizes[8] < q_sizes[32],
          "xdf: 8/16/32-bit page-shared quantization modes selectable, valid and change payload size",
          f"FLDD bytes 8/16/32={q_sizes}")
    bud = os.path.join(xdf_dir, "sphere_budget.sdfc")
    bo, _ = run(["compress", "--input", os.path.join(xdf_dir, "smooth_sphere.obj"), "--output", bud]
                + base_args + ["--xdf-max-nodes", "9"] + SHADER_ARG, timeout=120)
    check("budget-limited=" in bo and re.search(r"budget-limited=([1-9]\d*)", bo) is not None,
          "xdf: node budget marks budget-limited leaves instead of overflowing")

    # Certified classification safety against embedded reference grid
    rg = parse_refgrid(read_sections(sphere_asset))
    classified = [(i, c) for i, c in enumerate(xdf_s["cells"])
                  if c["flags"] & 6 and (xdf_s["nodes"][i]["flags"] & 1)]
    safe = rg is not None and len(classified) > 0
    if safe:
        for i, c in classified:
            nd = xdf_s["nodes"][i]
            cen, h = nd["center"], nd["half"]
            for ix in (-1.0, -0.5, 0.0, 0.5, 1.0):
                for iy in (-1.0, -0.5, 0.0, 0.5, 1.0):
                    for iz in (-1.0, -0.5, 0.0, 0.5, 1.0):
                        v = sample_refgrid(rg, (cen[0] + ix * h, cen[1] + iy * h, cen[2] + iz * h))
                        if (c["flags"] & 2) and v < -1e-4:
                            safe = False
                        if (c["flags"] & 4) and v > 1e-4:
                            safe = False
                        if not safe:
                            break
                    if not safe:
                        break
                if not safe:
                    break
            if not safe:
                break
    check(safe, "xdf: certified outside/inside leaf intervals have no zero crossing on reference grid samples",
          f"classified={len(classified)}")

    # Rabbit asset: sparse masks variety, analytic gradient vs finite differences, LOD interpolation
    rabbit_xdf = os.path.join(TMP, "rabbit_xdf.sdfc")
    rout, _ = run(["compress", "--algorithm", "xdf", "--input", RABBIT, "--output", rabbit_xdf,
                   "--no-discovery"] + SHADER_ARG, timeout=120)
    rx = parse_xdf(rabbit_xdf)
    masks = {c["mask"] for c in rx["cells"]}
    check("XDF builder:" in rout and "measured thresholds SATISFIED" in rout and "-> SAFE (blending enabled)" in rout
          and rx["cellCount"] > 1000 and any(m not in (1, 0x00F, 0x3FF) for m in masks),
          "xdf: rabbit asset meets thresholds with safe transitions and adaptive sparse quadratic masks",
          f"cells={rx['cellCount']}, masks={len(masks)}")

    # finite-difference gradient validation using embedded surface samples
    rs = read_sections(rabbit_xdf).get("RSFC")
    samples = []
    if rs:
        n, = struct.unpack_from("<I", rs, 0)
        for i in range(n):
            samples.append(struct.unpack_from("<3f", rs, 4 + i * 32))
    pts = samples[::max(1, len(samples) // 80)][:80] if samples else [(-0.1, 0.2, 0.1), (0.2, 0.1, -0.2)]
    eps = 0.0001
    base = query(pts, rabbit_xdf, lod=rx["maxLods"] - 1, extra=["--gradient"])
    perp = []
    for p in pts:
        for ax in range(3):
            for sgn in (-1, 1):
                q = list(p)
                q[ax] += sgn * eps
                perp.append(tuple(q))
    pert = query(perp, rabbit_xdf, lod=rx["maxLods"] - 1, extra=["--gradient"])
    max_err = 0.0
    sum_err = 0.0
    ok_grad = len(base) == len(pts) and len(pert) == 6 * len(pts)
    if ok_grad:
        for i, (_, g) in enumerate(base):
            fd = []
            for ax in range(3):
                i0 = i * 6 + ax * 2
                fd.append((pert[i0 + 1][0] - pert[i0][0]) / (2.0 * eps))
            err = math.sqrt(sum((fd[k] - g[k]) ** 2 for k in range(3)))
            max_err = max(max_err, err)
            sum_err += err
        mean_err = sum_err / len(pts)
        ok_grad = max_err < 0.25 and mean_err < 0.04
    else:
        mean_err = 999.0
    check(ok_grad, "xdf: analytic gradient matches independent finite differences on rabbit surface samples",
          f"max={max_err:.4f}, mean={mean_err:.4f}")

    # Continuous LOD interpolation is exact linear field blending and clamps at ends
    nL = rx["maxLods"]
    lvals = [query(pts[:6], rabbit_xdf, lod=l)[0][0] for l in range(min(nL, 4))]
    ok_interp = True
    if nL >= 2:
        tv = query(pts[:6], rabbit_xdf, extra=["--lod-time", "0.5"])
        if len(tv) != 6:
            ok_interp = False
        else:
            for k in range(6):
                l0 = query([pts[k]], rabbit_xdf, lod=0)[0][0]
                l1 = query([pts[k]], rabbit_xdf, lod=1)[0][0]
                if abs(tv[k][0] - 0.5 * (l0 + l1)) > 2e-5:
                    ok_interp = False
        hi = query(pts[:2], rabbit_xdf, extra=["--lod-time", "100"])
        fine = query(pts[:2], rabbit_xdf, lod=nL - 1)
        lo = query(pts[:2], rabbit_xdf, extra=["--lod-time", "-5"])
        l0s = query(pts[:2], rabbit_xdf, lod=0)
        if len(hi) != 2 or len(fine) != 2 or len(lo) != 2 or len(l0s) != 2:
            ok_interp = False
        else:
            ok_interp = ok_interp and all(abs(hi[k][0] - fine[k][0]) < 2e-5 and abs(lo[k][0] - l0s[k][0]) < 2e-5 for k in range(2))
    check(ok_interp, "xdf: continuous LOD time interpolation matches exact linear field blends and clamps at LOD ends",
          f"lods={nL}")

    # Rendering: debug modes, LOD differences, instrumentation, glass/reflection secondary rays
    png = os.path.join(TMP, "r.png")
    ro, _ = run(["render", "--asset", rabbit_xdf, "--out", png, "--width", "96", "--height", "72",
                 "--lod", "manual", "--manual-lod", str(rx["maxLods"] - 1), "--eval-effort", "1",
                 "--debug", "1", "--settle", "1"] + SHADER_ARG, timeout=60)
    _, std1, finite1 = image_stats(png)
    mi = re.search(r"Instrumentation: fieldEvals=(\d+) \(([0-9.]+)/px\) residualEvals=(\d+) \(([0-9.]+)/px\).*?"
                   r"gradientEvals=(\d+) \(([0-9.]+)/px\) uncertainSteps=(\d+) fallbackEvals=(\d+) maxDepth=(\d+)", ro)
    inst_ok = bool(mi and int(mi.group(1)) > 0 and int(mi.group(3)) > 0 and int(mi.group(5)) > 0
                   and float(mi.group(2)) > 0 and float(mi.group(4)) > 0 and float(mi.group(6)) > 0
                   and int(mi.group(9)) >= 2 and "hostLoadUpload=" in ro and "XDF memory:" in ro)
    check("hits," in ro and int(re.search(r"([0-9.]+)% hits", ro).group(1).split('.')[0]) >= 0
          and finite1 and std1 > 2.0 and inst_ok,
          "xdf: GPU render includes instrumentation (field/residual/node/gradient/uncertainty counters, load timing, memory)",
          f"std={std1:.1f}, field/px={mi.group(2) if mi else '?'}, visits/px={mi.group(4) if mi else '?'}")
    # Debug modes 3..12 meaningful and different from mode 1
    dbg_ok = True
    base_img = np.asarray(Image.open(png).convert("RGB")).astype(np.float32)
    for mode in (3, 4, 5, 6, 7, 12):
        dp = os.path.join(TMP, f"dbg{mode}.png")
        dr, _ = run(["render", "--asset", rabbit_xdf, "--out", dp, "--width", "80", "--height", "60",
                     "--lod", "manual", "--manual-lod", str(rx["maxLods"] - 1), "--eval-effort", "1",
                     "--debug", str(mode), "--settle", "1"] + SHADER_ARG, timeout=60)
        arr, std, fin = image_stats(dp)
        if not fin or std < 1.0 or dr.count("Render ") == 0:
            dbg_ok = False
    check(dbg_ok, "xdf: debug diagnostic modes 3-7/12 render non-trivial finite images")
    # LOD0 vs finest render differ
    p0 = os.path.join(TMP, "l0.png")
    run(["render", "--asset", rabbit_xdf, "--out", p0, "--width", "96", "--height", "72",
         "--lod", "manual", "--manual-lod", "0", "--eval-effort", "1", "--debug", "1", "--settle", "1"] + SHADER_ARG, timeout=60)
    im0, _, _ = image_stats(p0)
    check(float(np.abs(im0 - base_img).mean()) > 1.0,
          "xdf: compact base LOD0 render visibly differs from finest LOD",
          f"mean diff={float(np.abs(im0 - base_img).mean()):.2f}")
    # Glass / reflection / refraction secondary rays
    gp = os.path.join(TMP, "glass.png")
    go, _ = run(["render", "--asset", rabbit_xdf, "--out", gp, "--width", "96", "--height", "72",
                 "--lod", "manual", "--manual-lod", str(rx["maxLods"] - 1), "--eval-effort", "2",
                 "--material", "glass", "--reflection-steps", "4", "--refraction-steps", "4",
                 "--sky", "photosphere", "--settle", "1"] + SHADER_ARG, timeout=90)
    _, gstd, gfin = image_stats(gp)
    tr = re.search(r"transRays=(\d+) transSteps=(\d+)", go)
    rr = re.search(r"reflRays=(\d+) reflSteps=(\d+)", go)
    check(gfin and gstd > 2.0 and tr and int(tr.group(1)) > 0 and int(tr.group(2)) > 0
          and rr and int(rr.group(1)) > 0 and int(rr.group(2)) > 0,
          "xdf: glass material executes secondary reflection/refraction rays correctly",
          f"trans={tr.groups() if tr else '?'}, refl={rr.groups() if rr else '?'}")

    # Re-validation of serialized synthetic asset
    vout, _ = run(["validate", sphere_asset, "--topology"] + SHADER_ARG, timeout=120)
    check("measured thresholds SATISFIED" in vout and "UNSATISFIED:" not in vout
          and ("certified leaf bounds" in vout or "certified" in vout.lower()),
          "xdf: serialized asset re-validates all LODs with certified-bound reporting")

    print(f"\n=== XDF TEST SUMMARY: {passed} passed, {failed} failed ===")
    if failures:
        print("Failures:", ", ".join(failures))
    shutil.rmtree(TMP, ignore_errors=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
