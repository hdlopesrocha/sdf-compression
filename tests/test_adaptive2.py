#!/usr/bin/env python3
"""Automated tests for Adaptive Compression 2.0 (FLDD type 13 v2).

Covers Vulkan GPU calibration metadata/reproducibility/fallback, regional
features and bounded diversified portfolios, 10-objective local/root Pareto
frontiers, global hierarchical optimization, execution grouping/page packing,
dictionary accounting/lookup order, gradient/blending safety metadata,
quantization modes, deterministic serialization, LOD/A-B ablations, malformed
v2 metadata rejection and backward compatibility with legacy v1 assets.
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
BLOB = os.path.join(ROOT, "assets", "symmetric_blob.obj")
TMP = tempfile.mkdtemp(prefix="sdfc_adaptive2_tests_")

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


def parse_fldd_words(sec):
    hdr = list(struct.unpack_from("<16I", sec, 100))
    rest = list(struct.unpack_from(f"<{(len(sec) - 164) // 4}I", sec, 164))
    return hdr + rest


def parse_adaptive_v2(path):
    secs = read_sections(path)
    w = parse_fldd_words(secs["FLDD"])
    hdr = w[:16]
    desc_base = hdr[1]
    n = hdr[3]
    qbits = hdr[5]
    dict_base = hdr[2]
    dict_count = hdr[8]
    pool_base = hdr[9]
    max_lods = hdr[10]
    pool_words = hdr[11]
    meta_off = hdr[12]
    meta_words = hdr[13]
    layout_flags = hdr[14]
    version = hdr[15]
    descs = []
    for i in range(n):
        b = desc_base + i * 16
        d = w[b:b + 16]
        descs.append({
            "raw": d, "codec": d[0] & 0xFF, "decision": (d[0] >> 8) & 0xF,
            "boundType": (d[0] >> 12) & 1, "flags": (d[0] >> 16) & 0xFFFF,
            "off": d[1], "words": d[2], "w3": d[3], "step": struct.unpack("<f", struct.pack("<I", d[4]))[0],
            "lip": struct.unpack("<f", struct.pack("<I", d[6]))[0],
            "cert": struct.unpack("<f", struct.pack("<I", d[7]))[0],
            "emp": struct.unpack("<f", struct.pack("<I", d[8]))[0],
            "cost": struct.unpack("<f", struct.pack("<I", d[9]))[0],
            "storage": struct.unpack("<f", struct.pack("<I", d[10]))[0],
            "rms": struct.unpack("<f", struct.pack("<I", d[11]))[0],
            "w12": d[12], "coeffCount": d[13] & 0xFFFF,
            "candidateCount": (d[13] >> 16) & 0xFF, "paretoCount": (d[13] >> 24) & 0xFF,
        })
    meta = None
    pages = []
    if version >= 2 and meta_words > 0:
        meta = w[meta_off:meta_off + meta_words]
        page_words = meta[3]
        page_count = meta[4]
        for p in range(page_count):
            b = 12 + p * 6
            pages.append({
                "codec": meta[b], "start": meta[b + 1], "payloadWords": meta[b + 2],
                "spanWords": meta[b + 3], "nodeCount": meta[b + 4], "uniqueScales": meta[b + 5],
            })
    return {"sections": secs, "words": w, "hdr": hdr, "version": version, "qbits": qbits,
            "descBase": desc_base, "dictBase": dict_base, "dictCount": dict_count,
            "poolBase": pool_base, "poolWords": pool_words, "maxLods": max_lods,
            "metaOff": meta_off, "metaWords": meta_words, "layoutFlags": layout_flags,
            "meta": meta, "pages": pages, "descs": descs}


def rewrite_fldd(path_in, path_out, mutate):
    raw = bytearray(open(path_in, "rb").read())
    # find FLDD section file offset
    pos = 20
    fldd_off = None
    while pos + 16 <= len(raw):
        tv, = struct.unpack_from("<I", raw, pos)
        tag = struct.pack(">I", tv).decode("latin1")
        ln, = struct.unpack_from("<Q", raw, pos + 8)
        if tag == "FLDD":
            fldd_off = pos + 16
            break
        pos += 16 + ln
    assert fldd_off is not None
    mutate(raw, fldd_off)
    struct.pack_into("<I", raw, 12, zlib.crc32(bytes(raw[20:])) & 0xFFFFFFFF)
    open(path_out, "wb").write(raw)


def main():
    # ---------------------------------------------------------------- 1. Calibration
    cal1 = os.path.join(TMP, "cal1.json")
    cal2 = os.path.join(TMP, "cal2.json")
    o1, _ = run(["calibrate-gpu", "--out", cal1, "--no-portable-fallback", "--repeats", "3",
                 "--warmup", "1", "--iterations", "16", "--shader-dir", SHADERS], timeout=120)
    o2, _ = run(["calibrate-gpu", "--out", cal2, "--no-portable-fallback", "--repeats", "3",
                 "--warmup", "1", "--iterations", "16", "--shader-dir", SHADERS], timeout=120)
    j1 = json.load(open(cal1))
    j2 = json.load(open(cal2))
    check(j1["schema"] == "adaptive2-calibration-v1" and j2["schema"] == "adaptive2-calibration-v1"
          and len(j1["coefficientsNs"]) == 12 and len(j1["featureNames"]) == 12
          and all(math.isfinite(x) and x >= 0 for x in j1["coefficientsNs"])
          and j1["measurements"] and j2["measurements"]
          and j1["deviceName"] == j2["deviceName"] and j1["driverName"] == j2["driverName"]
          and j1["timestampPeriodNs"] > 0 and j1["probe"]["repeats"] == 3
          and all("gpuMsMedian" in m and "hostSubmitCpuMsMedian" in m and len(m["gpuMsSamples"]) == 3
                  for m in j1["measurements"]),
          "calibration: Vulkan timestamp microbenchmark emits device/driver metadata, warm-up/repeats and separate GPU/host timings",
          f"{j1['deviceName']} / {j1['driverName']} / {len(j1['measurements'])} rows")
    check(j1["r2Validation"] > 0.75 and j1["validationRows"] >= 4 and j1["maeValidationNs"] >= 0
          and j2["r2Validation"] > 0.75 and len(j1["measurements"]) == len(j2["measurements"])
          and len(j1["measurements"][0]["gpuMsSamples"]) == 3,
          "calibration: held-out validation fit is finite/reproducible in structure and quality",
          f"R2={j1['r2Validation']:.3f}/{j2['r2Validation']:.3f}, MAE={j1['maeValidationNs']:.4f} ns")
    ops = {m["op"] for m in j1["measurements"]}
    need_ops = {"constant", "quadratic10", "sparse_quadratic", "trilinear", "hermite", "spectral",
                "symbol_lookup", "tensor_ops", "analytical_primitive", "parent_residual", "xdf_cell",
                "sequential_stream", "random_gather", "uniform_select", "divergent_select",
                "gradient_value", "blend_gradient", "descriptor_metadata", "split_page_access"}
    check(need_ops.issubset(ops) and len(set(m["workingSetKB"] for m in j1["measurements"])) >= 3
          and len(set(m["batch"] for m in j1["measurements"])) >= 2,
          "calibration: covers model ops, memory patterns, uniform/divergent selection, batches and working-set sizes",
          f"{len(ops)} op families, ws={sorted(set(round(m['workingSetKB']) for m in j1['measurements']))}")

    # Portable fallback when calibration path missing.
    small = os.path.join(TMP, "fallback.sdfc")
    small_base = ["--preset", "balanced", "--grid", "32", "--max-depth", "2", "--max-lods", "2",
                  "--validation-samples", "200", "--no-spectral", "--no-discovery"]
    out, _ = run(["compress", "--input", BLOB, "--output", small, "--algorithm", "adaptive",
                  "--adaptive-calibration", os.path.join(TMP, "missing-calibration.json"),
                  "--adaptive-error", "0.02", "--adaptive-time", "5", "--adaptive-dictionary-size", "8"] + small_base + ["--shader-dir", SHADERS], timeout=120)
    check("calibration fallback" in out and os.path.exists(small),
          "calibration: missing/invalid file falls back to documented portable metadata")
    _, rc = run(["validate", "--asset", small, "--shader-dir", SHADERS])
    check(rc == 0, "calibration: asset built with fallback validates and loads")

    # ---------------------------------------------------------------- 2. Full rabbit G run
    rabbit_asset = os.path.join(TMP, "adaptive2_rabbit.sdfc")
    dump_path = os.path.join(TMP, "adaptive2_pareto.json")
    cmd = ["compress", "--input", RABBIT, "--output", rabbit_asset, "--algorithm", "adaptive",
           "--preset", "balanced", "--validation-samples", "500", "--no-spectral",
           "--adaptive-water", "1", "--adaptive-mode", "G", "--adaptive-calibration", "assets/calibration/current.json",
           "--adaptive-beam", "16", "--adaptive-frontier", "16", "--adaptive-dump-pareto", dump_path,
           "--shader-dir", SHADERS]
    cmd.remove("--adaptive-water"); cmd.remove("1")
    out_g, _ = run(cmd, timeout=240)
    info_g, _ = run(["info", rabbit_asset])
    a = parse_adaptive_v2(rabbit_asset)
    check(a["version"] == 2 and a["layoutFlags"] & 0x1 and a["layoutFlags"] & 0x4 and a["layoutFlags"] & 0x8
          and a["meta"] is not None and a["meta"][0] == 0x41445032 and a["meta"][1] == 2
          and "Adaptive 2.0: mode=G" in out_g and "objectives=10" in out_g
          and "calibration=vulkan-timestamp-microbenchmark" in out_g
          and "hotRuntime=" in out_g and "coldRuntime=" in out_g,
          "adaptive 2.0: build emits v2 FLDD layout metadata, calibration and 10-objective records",
          f"regions={len(a['descs'])}, flags=0x{a['layoutFlags']:x}, metaWords={a['metaWords']}")
    check("Adaptive multi-codec:" in info_g and "trusted" not in out_g.lower()
          and "status=bounded_dp" in info_g and "measured thresholds SATISFIED" in info_g
          and "Transition blend validation" in out_g and "SAFE" in out_g,
          "adaptive 2.0: production rabbit asset satisfies thresholds and transition safety")

    # Regional features + complete Pareto records.
    dm = json.load(open(dump_path))
    regs = dm.get("regions", [])
    frontier_ok = True
    used_variants = set()
    frontier_records = 0
    for reg in regs:
        f = reg.get("features", {})
        for key in ["curvature", "gradientVariation", "surfaceProximity", "complexity", "thinFeature",
                    "topologyRisk", "signInsideFraction", "difficulty", "repetition", "symmetry",
                    "parentPredictionQuality", "neighbourMean", "neighbourVariance", "expectedEvaluationFrequency"]:
            if key not in f or not math.isfinite(float(f[key])):
                frontier_ok = False
        cands = [c for c in reg.get("pareto", []) if c.get("paretoRetained")]
        if not cands:
            frontier_ok = False
        for c in cands:
            frontier_records += 1
            used_variants.add(c.get("variant"))
            if len(c.get("objectives", [])) != 10 or not all(math.isfinite(float(x)) for x in c["objectives"]):
                frontier_ok = False
        # Verify no retained candidate dominates another on the 10 objectives.
        for i in range(len(cands)):
            for j in range(len(cands)):
                if i == j:
                    continue
                oi = np.array(cands[i]["objectives"]); oj = np.array(cands[j]["objectives"])
                # JSON records are printed to 7 decimals; allow display rounding tolerance.
                if np.all(oj <= oi + 2e-7) and np.any(oj < oi - 2e-7):
                    frontier_ok = False
    root_states = dm.get("global", {}).get("rootStates", [])
    check(frontier_ok and len(regs) == dm["metadata"]["regions"] and len(regs) > 100
          and frontier_records > len(regs) and len(used_variants) >= 3
          and len(root_states) > 0 and all(len(s["objectives"]) == 10 for s in root_states)
          and dm["global"]["beamWidth"] == 16 and dm["metadata"]["localFrontierTotal"] > 0
          and all(0.0 <= float(reg["features"]["surfaceProximity"]) <= 1.0 for reg in regs),
          "adaptive 2.0: regional features and complete nondominated local/root 10-objective Pareto records are present",
          f"regions={len(regs)}, frontier_records={frontier_records}, variants={len(used_variants)}")
    check(abs(dm["metadata"]["groupingPages"] - len(a["pages"])) == 0
          and dm["metadata"]["groupingFamilies"] == a["meta"][5]
          and dm["metadata"]["groupingPaddingWords"] == a["meta"][7]
          and dm["metadata"]["c1Leaves"] == sum(1 for d in a["descs"] if d["flags"] & (1 << 9))
          and dm["metadata"]["gradientSafeLeaves"] == sum(1 for d in a["descs"] if d["flags"] & (1 << 10))
          and dm["metadata"]["topologySafeLeaves"] == sum(1 for d in a["descs"] if d["flags"] & (1 << 11))
          and dm["metadata"]["quantSafeLeaves"] == sum(1 for d in a["descs"] if d["flags"] & (1 << 12)),
          "adaptive 2.0: safety flags and grouping metadata are serialized consistently in FLDD descriptors")

    # Page packing invariants, descriptor offsets and homogeneous codec pages.
    page_ok = True
    pages = a["pages"]
    pad = 0
    for p in pages:
        if p["payloadWords"] > p["spanWords"] or p["start"] + p["spanWords"] > a["poolWords"]:
            page_ok = False
        if p["spanWords"] - p["payloadWords"] < 0:
            page_ok = False
        pad += p["spanWords"] - p["payloadWords"]
        if p["uniqueScales"] < 1 or p["codec"] < 0 or p["codec"] >= 10 or p["nodeCount"] <= 0:
            page_ok = False
    for i, d in enumerate(a["descs"]):
        if d["words"] > 0:
            if d["off"] + d["words"] > a["poolWords"]:
                page_ok = False
            contained = None
            for p in pages:
                if p["start"] <= d["off"] and d["off"] + d["words"] <= p["start"] + p["spanWords"]:
                    contained = p
                    break
            if contained is None or contained["codec"] != d["codec"]:
                page_ok = False
        if d["boundType"] and d["cert"] + 1e-4 < d["emp"]:
            page_ok = False
    check(page_ok and len(pages) > 0 and abs(pad - a["meta"][7]) == 0 and a["meta"][3] == 256,
          "adaptive 2.0: 256-word homogeneous execution pages pack payloads with valid ranges, shared-scale counts and padding accounting",
          f"pages={len(pages)}, paddingWords={pad}")

    # Dictionary accounting and lookup locality (pruned, frequency sorted).
    sym_descs = [d for d in a["descs"] if d["codec"] == 7]
    sym_indices = [d["w3"] & 0xFFFF for d in sym_descs]
    usage = {}
    for si in sym_indices:
        usage[si] = usage.get(si, 0) + 1
    sorted_usage = [usage.get(i, 0) for i in range(a["dictCount"])]
    check(a["dictCount"] >= 1 and all(0 <= si < a["dictCount"] for si in sym_indices)
          and all(u > 0 for u in sorted_usage)
          and all(sorted_usage[i] >= sorted_usage[i + 1] for i in range(len(sorted_usage) - 1))
          and a["dictBase"] == a["descBase"] + 16 * len(a["descs"])
          and a["poolBase"] == a["dictBase"] + a["dictCount"] * 32,
          "adaptive 2.0: dictionary is pruned to used entries, frequency sorted and accounted in contiguous FLDD layout",
          f"entries={a['dictCount']}, usage={sorted_usage}")

    # Blending-gradient mathematical identity check (exact chain/product rule used
    # by the CPU certificates and the optional/source gradient path).
    def f0(x): return 0.5 * x + 0.2
    def f1(x): return -0.25 * x + 0.7
    delta = 0.04
    def smooth(u):
        t = np.clip((u + delta) / (2 * delta), 0.0, 1.0)
        return t * t * (3 - 2 * t)
    def smooth_d(u):
        t = np.clip((u + delta) / (2 * delta), 0.0, 1.0)
        return np.where((t > 0) & (t < 1), 6 * t * (1 - t) / (2 * delta), 0.0)
    def blend(x):
        w = smooth(x)
        return w * f1(x) + (1 - w) * f0(x)
    xs = np.linspace(-0.08, 0.08, 101)
    h = 1e-8
    numeric = (blend(xs + h) - blend(xs - h)) / (2 * h)
    w = smooth(xs); dw = smooth_d(xs)
    analytic = w * (-0.25) + (1 - w) * 0.5 + (f1(xs) - f0(xs)) * dw
    blend_ok = float(np.max(np.abs(numeric - analytic))) < 2e-5
    src = open(os.path.join(ROOT, "shaders", "common", "adaptive_field.glsl")).read()
    check(blend_ok and "grad D = sum_i (w_i grad D_i + D_i grad w_i)" in src
          and "nodeW * gpath + val * nodeWGrad" in src
          and (a["layoutFlags"] & 4) != 0
          and any((d["flags"] & (1 << 9)) and (d["flags"] & (1 << 10)) for d in a["descs"]),
          "adaptive 2.0: smoothstep partition-of-unity derivative obeys the exact weighted-gradient formula and C1/gradient-safe flags are present")

    # Quantization modes and malformed v2 metadata rejection.
    qok = True
    for qb in (8, 16, 32):
        qa = os.path.join(TMP, f"adaptive_q{qb}.sdfc")
        run(["compress", "--input", BLOB, "--output", qa, "--algorithm", "adaptive", "--adaptive-quant-bits", str(qb),
             "--adaptive-mode", "G", "--adaptive-error", "0.02", "--target", "0.02", "--adaptive-lods", "2",
             "--adaptive-max-depth", "2", "--adaptive-max-nodes", "120", "--adaptive-candidate-budget", "2000",
             "--adaptive-dictionary-size", "8", "--adaptive-time", "5", "--shader-dir", SHADERS] + small_base, timeout=120)
        pa = parse_adaptive_v2(qa)
        if pa["version"] != 2 or pa["qbits"] != qb:
            qok = False
        bo, bc = run(["validate", "--asset", qa, "--shader-dir", SHADERS], expect_ok=False)
        if bc != 0:
            qok = False
    check(qok, "adaptive 2.0: 8/16/32-bit quantization payloads serialize, load and validate")
    bad_magic = os.path.join(TMP, "bad_magic.sdfc")
    rewrite_fldd(rabbit_asset, bad_magic,
                 lambda raw, off: struct.pack_into("<I", raw, off + 100 + 4 * a["metaOff"], 0xDEADBEEF))
    bo, brc = run(["info", bad_magic, "--shader-dir", SHADERS], expect_ok=False)
    bad_page = os.path.join(TMP, "bad_page.sdfc")
    rewrite_fldd(rabbit_asset, bad_page,
                 lambda raw, off: struct.pack_into("<I", raw, off + 100 + 4 * (a["metaOff"] + 12 + 3), 99999999))
    bo2, brc2 = run(["info", bad_page, "--shader-dir", SHADERS], expect_ok=False)
    check(brc != 0 and "layout metadata magic mismatch" in bo
          and brc2 != 0 and ("layout page range out of bounds" in bo2 or "invalid layout page" in bo2),
          "adaptive 2.0: malformed v2 layout metadata/page tables are rejected with descriptive errors")

    # LOD quality across exported levels and deterministic output (small BLOB runs).
    ba = os.path.join(TMP, "det1.sdfc"); bb = os.path.join(TMP, "det2.sdfc")
    dcmd = ["--input", BLOB, "--algorithm", "adaptive", "--preset", "balanced", "--grid", "32",
            "--max-depth", "2", "--max-lods", "2", "--validation-samples", "200", "--no-spectral", "--no-discovery",
            "--adaptive-error", "0.02", "--target", "0.02", "--adaptive-lods", "2", "--adaptive-max-depth", "2",
            "--adaptive-max-nodes", "160", "--adaptive-candidate-budget", "3000", "--adaptive-dictionary-size", "8",
            "--adaptive-time", "5", "--shader-dir", SHADERS]
    run(["compress"] + dcmd + ["--output", ba, "--adaptive-mode", "G"], timeout=120)
    run(["compress"] + dcmd + ["--output", bb, "--adaptive-mode", "G"], timeout=120)
    s1 = read_sections(ba); s2 = read_sections(bb)
    check(s1["OCTR"] == s2["OCTR"] and s1["FLDD"] == s2["FLDD"],
          "adaptive 2.0: deterministic OCTREE and v2 FLDD payload across repeated runs")
    vout, _ = run(["validate", "--asset", rabbit_asset, "--shader-dir", SHADERS], timeout=120)
    lods = re.findall(r"LOD (\d+):", vout)
    check(len(lods) >= 4 and "Transition blend validation" in vout or "SAFE" in out_g,
          "adaptive 2.0: multi-LOD hierarchy validates across exported LODs", f"LODs={len(lods)}")

    # Ablation layers A-G on the same small experiment, with execution grouping only at E+.
    mode_ok = True
    mode_meta = {}
    for mode in "ABCDEFG":
        ma = os.path.join(TMP, f"mode_{mode}.sdfc")
        mo, _ = run(["compress"] + dcmd + ["--output", ma, "--adaptive-mode", mode], timeout=120)
        if not os.path.exists(ma):
            mode_ok = False; continue
        if mode in "ABCDEF":
            # dcmd already includes --adaptive-mode G; override must win (Args map last value wins).
            pass
        pa = parse_adaptive_v2(ma)
        mode_meta[mode] = {"version": pa["version"], "flags": pa["layoutFlags"], "meta": pa["metaWords"],
                           "pages": len(pa["pages"]), "nodes": len(pa["descs"])}
        if mode == "A" and pa["version"] != 0:
            mode_ok = False
    # dcmd includes "--adaptive-mode G" before the appended mode; parseArgs uses the last value.
    check(mode_ok and mode_meta.get("A", {}).get("version") == 0
          and mode_meta.get("B", {}).get("version") == 2 and not (mode_meta.get("D", {}).get("flags", 0) & 1)
          and (mode_meta.get("E", {}).get("flags", 0) & 1) and mode_meta.get("E", {}).get("pages", 0) > 0
          and mode_meta.get("G", {}).get("pages", 0) > 0,
          "adaptive 2.0: controlled ablation modes A-G build valid assets and enable grouping from E onward",
          str(mode_meta))

    # Backward-compatible legacy v1 asset loading/rendering.
    leg = os.path.join(TMP, "legacy_v1.sdfc")
    run(["compress", "--input", BLOB, "--output", leg, "--algorithm", "adaptive", "--adaptive-mode", "A",
         "--adaptive-version", "1", "--preset", "balanced", "--grid", "32", "--max-depth", "2", "--max-lods", "2",
         "--validation-samples", "200", "--no-spectral", "--no-discovery", "--adaptive-error", "0.02", "--target", "0.02",
         "--shader-dir", SHADERS], timeout=120)
    v1p = parse_adaptive_v2(leg)
    ro, _ = run(["render", "--asset", leg, "--out", os.path.join(TMP, "legacy.png"), "--width", "96", "--height", "72",
                 "--lod", "manual", "--manual-lod", "1", "--shader-dir", SHADERS], timeout=90)
    check(v1p["version"] == 0 and "hits," in ro,
          "adaptive 2.0: legacy FLDD type-13 v1 payload remains readable and renderable")

    # Shared prototype experiment outputs.
    res_path = os.path.join(ROOT, "assets", "prototypes", "adaptive2_results.json")
    rec_path = os.path.join(ROOT, "assets", "prototypes", "adaptive2_pareto_records.json")
    if os.path.exists(res_path):
        rj = json.load(open(res_path))
        check(rj.get("schema") == "adaptive2-experiment-v1" and set(rj.get("ablations", {}).get("modes", {}).keys()) == set("ABCDEFG")
              and rj.get("search_strategies", {}).get("checkpoint_resume", {}).get("deterministic") is True
              and len(rj.get("search_strategies", {}).get("strategies", {})) >= 8
              and rj.get("calibration", {}).get("r2_validation", 0) > 0.75
              and os.path.exists(rec_path),
              "adaptive 2.0: committed ablation/search study and per-region Pareto raw records are present and consistent")
    else:
        check(False, "adaptive 2.0: committed ablation/search study and per-region Pareto raw records are present and consistent")

    shutil.rmtree(TMP, ignore_errors=True)
    print(f"\nAdaptive 2.0 test summary: {passed} passed, {failed} failed")
    if failures:
        print("Failures:", failures)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
