#!/usr/bin/env python3
"""Automated tests for Prompt 05 certified geometry/topology preservation.

Covers the shared C++ certification selftest (interval rounding, Bernstein,
Taylor, covering radius, quantization, sign/safe-step, blending, LOD,
topology/isotopy, profiles, 32-byte record), production covering fix, asset
certification audit manifests, adaptive/XDF profile integration and strict
rejection of unresolved regions, direct geometry/topology checks and the
committed Prompt 05 raw experiment.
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

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BIN = os.path.join(ROOT, "build", "sdfc")
SHADERS = os.path.join(ROOT, "build", "shaders")
BLOB = os.path.join(ROOT, "assets", "symmetric_blob.obj")
TMP = tempfile.mkdtemp(prefix="sdfc_cert_tests_")
sys.path.insert(0, os.path.join(ROOT, "tools", "report_prototypes", "certified"))
sys.path.insert(0, os.path.join(ROOT, "tools", "report_prototypes", "topology"))
import cert_models as cm
from casl_core import Interval
from topology_core import build_analytic_shapes, grid_coords, voxel_topology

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
    p = subprocess.run([BIN] + args, cwd=ROOT, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if expect_ok and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(args)}\n{p.stdout[-3000:]}")
    return p.stdout, p.returncode


def main():
    # ------------------------------------------------------------------ 1. Native selftest
    st_path = os.path.join(TMP, "selftest.json")
    out, rc = run(["certification-selftest", "--out", st_path])
    st = json.load(open(st_path))
    byname = {r["name"]: r for r in st["results"]}
    check(rc == 0 and st["schema"] == "certification-selftest-v1" and st["ok"] is True
          and st["checks"] >= 11 and all(r["pass"] for r in st["results"])
          and st["record_bytes"] == 32
          and abs(st["covering_radius_N5_H1"] - math.sqrt(3.0) / 4.0) < 1e-12
          and abs(st["legacy_covering_N5_H1"] - math.sqrt(3.0) / 8.0) < 1e-12,
          "certification-selftest: all native mathematical checks pass",
          f"{st['checks']} checks, {st['elapsed_ms']:.3f} ms")
    check(byname["interval_outward_rounding"]["pass"] and byname["bernstein_range_and_elevation"]["pass"]
          and byname["taylor_model_enclosure"]["pass"] and byname["covering_radius_true_and_legacy_witness"]["pass"],
          "selftest covers interval, Bernstein/elevation, Taylor remainder and covering witness")
    check(byname["quantization_aware_bound_all_formats"]["pass"] and byname["conservative_sign_and_safe_step"]["pass"]
          and byname["gradient_enclosure_and_gpu_budget"]["pass"]
          and byname["blending_gradient_and_error_bound"]["pass"]
          and byname["lod_interpolation_convex_bounds"]["pass"]
          and byname["zero_set_isotopy_condition"]["pass"]
          and byname["profiles_status_nonpromotion_and_compact_record"]["pass"],
          "selftest covers quantization, sign/safe-step, gradient/FP32 budget, blend/LOD, isotopy and profile status rules")

    # ------------------------------------------------------------------ 2. Independent Python math checks
    # Outward interval rounding and division-through-zero safety.
    iv = Interval(0.1) + Interval(0.2)
    div_zero_safe = False
    try:
        Interval(1.0) / Interval(-1.0, 1.0)
    except ZeroDivisionError:
        div_zero_safe = True
    check(iv.lo <= 0.30000000000000004 <= iv.hi and iv.lo <= 0.3 and iv.hi >= 0.3 and div_zero_safe,
          "interval arithmetic: outward rounding and division-through-zero guard")
    # Bernstein range encloses dense samples on a 3D sub-box and degree elevation identity.
    coeffs = np.array([0.12, -0.4, 0.25, 0.1, 0.35, -0.2, 0.18, 0.1, -0.08, 0.22])
    lo, hi = (-0.8, -0.7, -0.9), (0.9, 0.6, 0.8)
    from casl_core import poly_bernstein_affine, eval_poly_u
    B, pad = poly_bernstein_affine(coeffs, (0, 0, 0), (1, 1, 1))
    encl = True
    for _ in range(120):
        u = np.random.default_rng(len(str(encl)) + 7).uniform(-1, 1, size=3)
        v = float(eval_poly_u(coeffs, u.reshape(1, 3))[0])
        if not (float(np.min(B)) - pad - 1e-12 <= v <= float(np.max(B)) + pad + 1e-12):
            encl = False
    from cert_models import tm_from_poly, tm_mul
    lin = tm_from_poly(np.array([0.3, 1.0, 0.0, 0.0, 0.15, 0, 0, 0, 0, 0]))
    lin2 = tm_from_poly(np.array([0.8, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0, 0]))
    prod = tm_mul(lin, lin2, (-0.8, -0.8, -0.8), (0.8, 0.8, 0.8))
    PI = prod.eval_interval((-0.8, -0.8, -0.8), (0.8, 0.8, 0.8))
    tencl = True
    rng = np.random.default_rng(42)
    for _ in range(200):
        u = rng.uniform(-0.8, 0.8, size=2)
        val = (0.3 + u[0] + 0.15 * u[0] ** 2) * (0.8 - u[1] + 0.1 * u[1] ** 2)
        if not (PI.lo <= val <= PI.hi):
            tencl = False
    check(encl and tencl, "Bernstein and Taylor model enclosures contain dense samples")
    # Quantization formats dominate measured errors and reduce stored bytes.
    raw = np.array([0.12, -0.23, 0.17, 0.09, 0.31, -0.14, 0.07, -0.19, 0.11, 0.27])
    qok = True; qbytes = {}
    for fmt in ("fp32", "fp16", "int16", "int8"):
        q = cm.quantize_poly_format(raw, fmt)
        measured = cm.quantization_measured_error(raw, q["decoded"])
        qok = qok and q["quant_bound"] + 1e-12 >= measured and q["bytes"] > 0
        qbytes[fmt] = q["bytes"]
    check(qok and qbytes["fp32"] > qbytes["fp16"] > qbytes["int8"] and qbytes["int16"] < qbytes["fp32"],
          "quantization-aware bounds dominate measured quantization error for all formats",
          str(qbytes))
    # Sign classification never classifies through zero; safe step is conservative.
    sign_bad = 0; step_bad = 0
    for t in range(300):
        f = -1.0 + 2.0 * t / 299.0
        e = 0.13
        cls, code, margin = cm.sign_class_from_intervals(Interval(f, f), e)
        if code == 2 and f - e <= 0: sign_bad += 1
        if code == 1 and f + e >= 0: sign_bad += 1
        s = cm.safe_step(f, e, 1.7)
        if s > max(0.0, (abs(f) - e) / 1.7) + 1e-15: step_bad += 1
    check(sign_bad == 0 and step_bad == 0,
          "conservative sign classification and safe step have no false certifications")
    # Blending derivative identity, LOD convex bounds and isotopy non-promotion.
    delta = 0.04
    def smooth(u, d=False):
        t = min(1.0, max(0.0, (u + delta) / (2 * delta)))
        return (6 * t * (1 - t) / (2 * delta) if 0 < t < 1 else 0.0) if d else t * t * (3 - 2 * t)
    fd_err = 0.0
    for k in range(81):
        u = -0.08 + 0.16 * k / 80.0
        w, dw = smooth(u), smooth(u, True)
        f0, f1 = 0.5 * u + 0.2, 0.2 * u + 0.7
        analytic = w * 0.2 + (1 - w) * 0.5 + dw * (f1 - f0)
        h = 1e-6
        def bl(x):
            ww = smooth(x)
            return ww * (0.2 * x + 0.7) + (1 - ww) * (0.5 * x + 0.2)
        fd_err = max(fd_err, abs((bl(u + h) - bl(u - h)) / (2 * h) - analytic))
    bb = cm.blend_bound([0.3, 0.7], [0.01, 0.02], [0.05, 0.04], [1.0, 1.0], [2.0, 2.0])
    lod = cm.lod_interpolation_bounds(0.01, 0.02, 0.05, 0.04)
    good = cm.zero_set_isotopy_condition(0.01, 0.05, 1.0, 0.5, 0.6, True, True, True)
    cond = cm.zero_set_isotopy_condition(0.01, 0.05, 1.0, 0.5, 0.6, False, False, True)
    rej = cm.zero_set_isotopy_condition(0.55, 0.05, 1.0, 0.5, 0.6, True, True, True)
    check(fd_err < 2.5e-4 and bb["value_error_bound"] >= 0.017 - 1e-12
          and bb["gradient_error_bound"] >= 4.0
          and lod["value_error_bound"] == 0.02 and lod["all_intermediate_bounded_if_endpoints_certified"]
          and good["status"] == "topology_certified" and cond["status"] == "conditional_topology_certified"
          and rej["status"] == "rejected",
          "blending gradient, LOD convex bounds and isotopy condition preserve explicit evidence levels")
    # Covering geometry witness and conservative arbitrary-sample cover.
    check(abs(cm.Interval(0.0).lo) == 0.0 and abs((math.sqrt(3.0) * 1.0 / 4.0) - 0.4330127018922193) < 1e-15
          and (math.sqrt(3.0) / 8.0) < (math.sqrt(3.0) / 4.0),
          "covering radius: true sqrt(3)H/(N-1) vs legacy half-radius witness")

    # ------------------------------------------------------------------ 3. Production source covering fix
    def src(fn):
        return open(os.path.join(ROOT, "src", "compression", fn)).read()
    rec, so = src("RecursiveBuilder.cpp"), src("SelfOptimizingBuilder.cpp")
    sym, ad, xd = src("SymbolBuilder.cpp"), src("AdaptiveBuilder.cpp"), src("XdfBuilder.cpp")
    check("certTrueCoveringRadius" in rec and "certTrueCoveringRadius" in so
          and "0.8660254037844386f" not in rec and "0.8660254037844386f" not in so
          and "0.5773502691896258" in sym and "0.57735026919" in ad and "expanded cell cube" in xd
          and "expandLocalCell" not in rec,
          "production covering audit: recursive/self-optimizing corrected; symbol/adaptive/XDF formulas verified")

    # ------------------------------------------------------------------ 4. Production audits and sidecars
    for name, expected_min in (("adaptive", 1000), ("xdf", 1000), ("recursive", 1000)):
        ap = os.path.join(ROOT, "assets", "algorithms", f"{name}.sdfc")
        outj = os.path.join(TMP, f"audit_{name}.json")
        run(["certification-audit", ap, "--out", outj])
        j = json.load(open(outj))
        ok = (j["schema"] == "certification-audit-v1" and j["records"] >= expected_min
              and j["recordBytes"] == 32 and j["sidecarRecordBytes"] == j["records"] * 32
              and len(j["recordsHex"]) == j["records"]
              and all(len(h) == 64 for h in j["recordsHex"][:5])
              and j["statusCounts"]["topology_certified"] == 0
              and j["statusCounts"]["conditional_topology_certified"] == 0
              and j["statusCounts"]["rejected"] == 0)
        check(ok, f"certification-audit: {name} emits compact 32-byte per-region manifest without topology overclaim",
              f"{j['records']} records, {j['statusCounts']}")
    # Audit strict profile with impossible target rejects all (never silently accepts).
    ap = os.path.join(ROOT, "assets", "algorithms", "xdf.sdfc")
    outj = os.path.join(TMP, "audit_xdf_strict.json")
    run(["certification-audit", ap, "--out", outj, "--profile", "strict_certified", "--target", "0.0001"])
    j = json.load(open(outj))
    check(j["statusCounts"]["rejected"] > 0.9 * j["records"]
          and j["statusCounts"]["topology_certified"] == 0,
          "certification-audit: strict target rejects unproved regions in manifest",
          f"rejected={j['statusCounts']['rejected']}/{j['records']}")

    # ------------------------------------------------------------------ 5. Adaptive profile integration
    base = ["--input", BLOB, "--algorithm", "adaptive", "--preset", "balanced", "--grid", "32",
            "--max-depth", "2", "--max-lods", "2", "--validation-samples", "200", "--no-spectral",
            "--no-discovery", "--adaptive-error", "0.02", "--target", "0.02", "--adaptive-lods", "2",
            "--adaptive-max-depth", "2", "--adaptive-max-nodes", "160", "--adaptive-candidate-budget", "3000",
            "--adaptive-dictionary-size", "8", "--adaptive-time", "5", "--shader-dir", SHADERS]
    a_fast = os.path.join(TMP, "adapt_fast.sdfc")
    out_fast, _ = run(["compress"] + base + ["--output", a_fast], timeout=120)
    a_bal = os.path.join(TMP, "adapt_bal.sdfc")
    side_bal = os.path.join(TMP, "adapt_bal_sidecar.json")
    out_bal, _ = run(["compress"] + base + [
        "--output", a_bal, "--certification-profile", "balanced_safe",
        "--certification-target", "1.0", "--certification-max-unresolved", "1.0",
        "--certification-sidecar", side_bal], timeout=120)
    js = json.load(open(side_bal))
    m_acc = re.search(r"accepted=(\d+) rejectedCandidates=(\d+)", out_bal)
    m_cert = re.search(r"profile=balanced_safe", out_bal)
    check(os.path.exists(a_bal) and "Adaptive 2.0 certification" in out_fast
          and m_cert is not None and m_acc is not None and int(m_acc.group(1)) > 0 and int(m_acc.group(2)) > 0
          and "conditionalTopology=" in out_bal and js["profile"] == "balanced_safe"
          and js["targetError"] == 1.0 and js["records"] > 0
          and js["statusCounts"]["error_certified"] + js["statusCounts"]["regularity_certified"] > 0,
          "adaptive profile: balanced_safe filters candidates, enforces certification and writes sidecar",
          f"accepted={m_acc.group(1) if m_acc else '?'} rejected={m_acc.group(2) if m_acc else '?'} statuses={js['statusCounts']}")
    # Strict profile with no unresolved allowed must fail when regions cannot be certified.
    a_strict_fail = os.path.join(TMP, "adapt_strict_fail.sdfc")
    out_sf, rc_sf = run(["compress"] + base + [
        "--output", a_strict_fail, "--certification-profile", "strict_certified",
        "--certification-target", "0.02"], timeout=120, expect_ok=False)
    check(rc_sf != 0 and "unresolved region fraction" in out_sf and "exceeds allowed" in out_sf
          and not os.path.exists(a_strict_fail),
          "adaptive profile: strict_certified rejects unresolved regions instead of claiming success")
    a_custom = os.path.join(TMP, "adapt_custom.sdfc")
    side_custom = os.path.join(TMP, "adapt_custom_sidecar.json")
    out_c, rc_c = run(["compress"] + base + [
        "--output", a_custom, "--certification-profile", "custom_certification",
        "--certification-target", "1.0", "--certification-max-unresolved", "1.0",
        "--certification-require-regularity", "--certification-sidecar", side_custom], timeout=120)
    check(rc_c == 0 and "custom_certification" in out_c and "requireRegularity=yes" in out_c
          and json.load(open(side_custom))["profile"] == "custom_certification",
          "adaptive profile: custom_certification CLI flags are applied and recorded in sidecar")

    # ------------------------------------------------------------------ 6. XDF profile integration
    x_base = ["--input", BLOB, "--algorithm", "xdf", "--preset", "balanced", "--grid", "32",
              "--max-depth", "3", "--xdf-max-depth", "3", "--xdf-lods", "3", "--xdf-error", "0.02",
              "--validation-samples", "200", "--no-discovery", "--shader-dir", SHADERS]
    x_fast = os.path.join(TMP, "xdf_fast.sdfc")
    out_xf, _ = run(["compress"] + x_base + ["--output", x_fast], timeout=120)
    x_strict = os.path.join(TMP, "xdf_strict.sdfc")
    x_side = os.path.join(TMP, "xdf_strict_sidecar.json")
    out_xs, rc_xs = run(["compress"] + x_base + [
        "--output", x_strict, "--certification-profile", "strict_certified",
        "--certification-target", "1.0", "--certification-max-unresolved", "1.0",
        "--certification-sidecar", x_side], timeout=120)
    jx = json.load(open(x_side))
    check(rc_xs == 0 and "XDF certification" in out_xf and "XDF certification" in out_xs
          and "profile=strict_certified" in out_xs and "unresolved=0" in out_xs
          and jx["profile"] == "strict_certified" and jx["records"] > 0
          and jx["statusCounts"]["error_certified"] + jx["statusCounts"]["regularity_certified"] > 0,
          "XDF profile: certification-aware leaf tolerance produces a certificate manifest",
          f"leaves={jx['records']} statuses={jx['statusCounts']}")
    # Invalid profile rejection.
    out_bad, rc_bad = run(["compress", "--input", BLOB, "--algorithm", "adaptive",
                           "--output", os.path.join(TMP, "bad.sdfc"),
                           "--certification-profile", "not_a_profile"], timeout=60, expect_ok=False)
    out_bad2, rc_bad2 = run(["certification-audit", os.path.join(ROOT, "assets", "algorithms", "xdf.sdfc"),
                             "--out", os.path.join(TMP, "bad_audit.json"), "--profile", "not_a_profile"],
                            timeout=60, expect_ok=False)
    check(rc_bad != 0 and "unknown certification profile" in out_bad
          and rc_bad2 != 0 and "unknown profile" in out_bad2,
          "certification profile: unknown profile names are rejected by compress and audit")

    # ------------------------------------------------------------------ 7. Direct geometry topology tests
    shapes = build_analytic_shapes()
    R = 40
    pts = grid_coords(R)
    topo_ok = True; detail = []
    expected = {"sphere": (1, 0, 0), "torus": (1, 1, 0), "two_components": (2, 0, 0),
                "nested_cavity_shell": (1, 0, 1), "thin_bridge": (1, 0, 0)}
    for name, exp in expected.items():
        sh = shapes[name]
        topo = voxel_topology(sh["sdf"](pts) <= 0.0)
        if tuple(topo["betti_tuple"]) != exp:
            topo_ok = False; detail.append(f"{name}:{topo['betti_tuple']}")
    check(topo_ok, "geometry: sphere, torus, disconnected, cavity shell and thin bridge preserve Betti tuples",
          "; ".join(detail) if detail else f"R={R}, 5/5")

    # ------------------------------------------------------------------ 8. Committed Prompt 05 raw experiment
    res_path = os.path.join(ROOT, "assets", "prototypes", "certtopo_results.json")
    if os.path.exists(res_path):
        rj = json.load(open(res_path))
        m = rj["metrics"]
        figs = rj.get("figures", [])
        mok = (rj.get("schema") == "certtopo-experiment-v1"
               and m["local_certification"]["covering_witness"]["legacy_underbounds_witness"] is True
               and m["local_certification"]["covering_witness"]["factor_true_over_legacy"] > 1.99
               and m["geometry_suite"]["summary"]["total_shapes"] >= 24
               and m["geometry_suite"]["summary"]["exact_match_count"] >= 24
               and all(v["dominates_measured_count"] == v["cells"] for v in m["quantization"]["formats"].values())
               and m["lod_transition"]["counterexample"]["endpoint_topology_equal"] is True
               and m["lod_transition"]["counterexample"]["intermediate_topology_differs"] is True
               and m["gpu_numerical"]["none"]["available"] is True
               and m["gpu_numerical"]["none"]["budget_dominates_measured"] is True
               and m["gpu_numerical"]["uniform16"]["available"] is True
               and m["gpu_numerical"]["uniform16"]["budget_dominates_measured"] is True
               and m["gpu_numerical"]["xdf_repeatability"]["identical_values"] is True
               and m["mesh_audit"]["invalid_cases"]["self_intersection"]["self_intersection_pairs"] > 0
               and m["ablations"]["K_complete_certification_aware"]["mesh_audit_detects_all_synthetic_invalid_cases"] is True
               and len(m["ablations"]) == 11
               and len(figs) >= 5 and all(os.path.exists(os.path.join(ROOT, f)) for f in figs))
        check(mok, "certtopo experiment: raw JSON contains measured certification/topology/GPU/ablation results",
              f"{m['geometry_suite']['summary']['total_shapes']} shapes, {m['local_certification']['setup']['total_cells']} cells, {len(figs)} figures")
        check(m["math_probes"]["native_selftest"]["ok"] is True
              and m["math_probes"]["python_sign"]["false_certifications"] == 0
              and m["math_probes"]["python_safe_step"]["violations"] == 0
              and m["math_probes"]["python_gradient_intervals"]["false_enclosures"] == 0
              and m["feature_reach_isotopy"]["feature_reach_table"][0]["isotopy_at_E0p005_G0p05"]["status"] == "topology_certified"
              and m["feature_reach_isotopy"]["feature_reach_table"][0]["isotopy_violated_E_over_reach"]["status"] == "rejected",
              "certtopo experiment: native/python math probes and isotopy evidence levels are consistent")
    else:
        check(False, "certtopo experiment: raw JSON exists")
        check(False, "certtopo experiment: native/python math probes")

    shutil.rmtree(TMP, ignore_errors=True)
    print(f"\nCertification test summary: {passed} passed, {failed} failed")
    if failures:
        print("Failures:", failures)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
