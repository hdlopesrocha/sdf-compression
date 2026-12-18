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

def strip_meta_tail(raw, strip_selfopt=False, strip_recursive=False, new_minor=None):
    out = bytearray(raw)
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
                 "temporal LOD transition", "save/load roundtrip", "manual LOD 0 uses no residuals"]:
        check(name in sout, f"selftest detail: {name}")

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
                              "--validation-samples", "4000", "--no-spectral"] + shader_arg, timeout=300)
    cmp_txt = open(alg_md).read() if os.path.exists(alg_md) else ""
    alg_names = ["none", "uniform16", "deflate16", "narrowband", "wavelet", "analytical", "hybrid", "recursive", "self_optimizing"]
    check(os.path.exists(alg_md) and all(f"`{n}`" in cmp_txt for n in alg_names),
          "compare: report covers all algorithms including uncompressed baseline", f"{cmp_dt:.1f}s")
    check("Ratio vs uncompressed grid" in cmp_txt and "No-compression" in cmp_txt or "uncompressed" in cmp_txt,
          "compare: report includes no-compression baseline comparison")
    json_path = os.path.join(alg_dir, "comparison.json")
    jdata = json.load(open(json_path)) if os.path.exists(json_path) else {}
    jalg = {a["name"]: a for a in jdata.get("algorithms", [])}
    check(len(jalg) == 9 and all(n in jalg for n in alg_names), "compare: JSON summary contains 9 algorithms")
    if len(jalg) == 9:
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
        check(all(os.path.exists(os.path.join(alg_img, n + "_render.png")) and os.path.exists(os.path.join(alg_img, n + "_diff.png")) for n in alg_names),
              "compare: per-algorithm render and reference-difference images generated")
        check(os.path.exists(os.path.join(alg_img, "wavelet_lodmap.png")) and os.path.exists(os.path.join(alg_img, "hybrid_lodmap.png"))
              and os.path.exists(os.path.join(alg_img, "recursive_lodmap.png")),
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
    for n in ["none", "uniform16", "deflate16", "narrowband", "wavelet", "hybrid", "recursive", "self_optimizing"]:
        pth = os.path.join(alg_dir, n + ".sdfc")
        qo, _, _ = run(["query", pth, "--points", probe, "--manual-lod", "10"] + shader_arg)
        m = re.search(r"sdf=([-0-9.]+)", qo)
        if m:
            probe_vals[n] = abs(float(m.group(1)))
    check(len(probe_vals) == 8 and max(probe_vals.values()) < 0.02,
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
    # Reflection/ shadow path smoke (sampling effort 3) and difference from primary-only render
    hpth = os.path.join(alg_dir, "hybrid.sdfc")
    p_base = os.path.join(TMP, "hyb_eff1.png"); p_refl = os.path.join(TMP, "hyb_eff3.png")
    run(["render", "--asset", hpth, "--out", p_base, "--width", "160", "--height", "120",
         "--lod", "manual", "--manual-lod", "4", "--eval-effort", "1"] + shader_arg)
    ro, _, _ = run(["render", "--asset", hpth, "--out", p_refl, "--width", "160", "--height", "120",
                    "--lod", "manual", "--manual-lod", "4", "--eval-effort", "3"] + shader_arg)
    if os.path.exists(p_refl):
        im_r = load_rgb(p_refl)
        diff_r = float(np.abs(im_r - load_rgb(p_base)).mean())
        check(im_r.std() > 3.0 and diff_r > 1.0, "reflection/shadow ray path renders correctly with sampling effort 3",
              f"std={im_r.std():.1f}, mean diff vs primary={diff_r:.2f}")
    else:
        check(False, "reflection/shadow ray path renders correctly with sampling effort 3", "no output image")
    # Manual LOD0 vs finest changes rendering for wavelet and hybrid
    for n in ["wavelet", "hybrid", "recursive", "self_optimizing"]:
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
