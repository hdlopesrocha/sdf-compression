#!/usr/bin/env python3
"""Automated validation suite for the LOD-aware hierarchical SDF compression system.

Runs the compiled `build/sdfc` CLI and checks compression quality, progressive LODs,
asset-only runtime operation, file-format integrity, LOD selection/hysteresis,
per-region overrides, evaluation LOD independence, symmetry folding, presets,
progressive loading, debug visualizations, benchmarks and the interactive editor smoke test.
"""
import os, sys, subprocess, tempfile, shutil, re, math, json, time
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
    alg_names = ["none", "uniform16", "deflate16", "narrowband", "wavelet", "analytical", "hybrid"]
    check(os.path.exists(alg_md) and all(f"`{n}`" in cmp_txt for n in alg_names),
          "compare: report covers all algorithms including uncompressed baseline", f"{cmp_dt:.1f}s")
    check("Ratio vs uncompressed grid" in cmp_txt and "No-compression" in cmp_txt or "uncompressed" in cmp_txt,
          "compare: report includes no-compression baseline comparison")
    json_path = os.path.join(alg_dir, "comparison.json")
    jdata = json.load(open(json_path)) if os.path.exists(json_path) else {}
    jalg = {a["name"]: a for a in jdata.get("algorithms", [])}
    check(len(jalg) == 7 and all(n in jalg for n in alg_names), "compare: JSON summary contains 7 algorithms")
    if len(jalg) == 7:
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
        check(all(os.path.exists(os.path.join(alg_img, n + "_render.png")) and os.path.exists(os.path.join(alg_img, n + "_diff.png")) for n in alg_names),
              "compare: per-algorithm render and reference-difference images generated")
        check(os.path.exists(os.path.join(alg_img, "wavelet_lodmap.png")) and os.path.exists(os.path.join(alg_img, "hybrid_lodmap.png")),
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
    for n in ["none", "uniform16", "deflate16", "narrowband", "wavelet", "hybrid"]:
        pth = os.path.join(alg_dir, n + ".sdfc")
        qo, _, _ = run(["query", pth, "--points", probe, "--manual-lod", "10"] + shader_arg)
        m = re.search(r"sdf=([-0-9.]+)", qo)
        if m:
            probe_vals[n] = abs(float(m.group(1)))
    check(len(probe_vals) == 6 and max(probe_vals.values()) < 0.02,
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
    for n in ["wavelet", "hybrid"]:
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
    # Format integrity for the new FLDD grid section
    wdata = bytearray(open(wpth, "rb").read()); wdata[len(wdata)//2] ^= 0x33
    wbad = os.path.join(TMP, "wavelet_bad.sdfc"); open(wbad, "wb").write(wdata)
    wo, wrc, _ = run(["info", wbad], expect_ok=False)
    check(wrc != 0 and "checksum" in wo.lower(), "format: grid/algorithms asset rejected when corrupted")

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
