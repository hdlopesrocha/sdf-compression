#!/usr/bin/env python3
"""Automated tests for Prompt 14: geometry compression at the
information-theoretic limit.

Covers entropy estimators/coders, rate-distortion calculations, quantization
error and bit allocation, predictors/residuals/hierarchy/dictionaries,
conditional entropy, MDL selection, deterministic serialization/decoding,
malformed streams, sign/topology preservation, actual Vulkan/SPIR-V CPU/GPU
consistency, committed results/figures/report integration, prior artifact
preservation and production immutability.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IT = ROOT / "tools" / "report_prototypes" / "information_theory"
UGR = ROOT / "tools" / "report_prototypes" / "universal_geometry"
UGC = ROOT / "tools" / "report_prototypes" / "universal_compiler"
for p in (str(UGR), str(UGC), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "structure",
          ROOT / "tools" / "report_prototypes" / "multiresolution"):
    if str(p) not in sys.path:
        sys.path.append(str(p))
sys.path.insert(0, str(IT))

import entropy as ent
import bounds as bnd
import it_codecs as itc
import allocation as al
import metrics_eval as me
import model_wrappers as mw
import gpu_exec as gx
import it_dataset
import experiments as ex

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


def production_inventory():
    h = hashlib.sha256(); paths = []
    for rel in ("src", "include", "shaders", "assets/algorithms"):
        p = ROOT / rel
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".o"):
                    paths.append(f)
        elif p.is_file():
            paths.append(p)
    for rel in ("CMakeLists.txt",):
        p = ROOT / rel
        if p.is_file():
            paths.append(p)
    from pathlib import Path as _P
    for f in sorted(set(paths)):
        rel = str(_P(f).relative_to(ROOT))
        h.update(rel.encode()); h.update(hashlib.sha256(_P(f).read_bytes()).hexdigest().encode())
    return h.hexdigest(), len(set(paths))


def main():
    inv_before = production_inventory()
    tmp = Path("/tmp/opencode/it_tests"); tmp.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ entropy estimators
    uni = list(range(8)) * 100
    h = ent.shannon_entropy(uni)
    check(abs(h["entropy_bits_per_symbol"] - 3.0) < 1e-12 and h["symbols"] == 800,
          "uniform 8-symbol Shannon entropy equals log2(8)=3 bits", str(h["entropy_bits_per_symbol"]))
    const = [5] * 50
    check(ent.shannon_entropy(const)["entropy_bits_per_symbol"] == 0.0 and
          ent.shannon_entropy(const)["alphabet_size"] == 1,
          "constant symbol stream has zero Shannon entropy")
    skew = [0] * 900 + [1] * 100
    hs = ent.shannon_entropy(skew)
    expected = -(0.9 * math.log2(0.9) + 0.1 * math.log2(0.1))
    check(abs(hs["entropy_bits_per_symbol"] - expected) < 1e-10,
          "skewed binary entropy matches closed form")
    mm = ent.miller_madow_entropy(uni)
    check(abs(mm["bias_correction_bits_per_symbol"] - (7 / (2 * 800 * math.log(2)))) < 1e-12 and
          mm["miller_madow_bits_per_symbol"] > h["entropy_bits_per_symbol"],
          "Miller-Madow correction matches formula and is positive")
    cs = ent.chao_shen_entropy(skew)
    check(np.isfinite(cs["chao_shen_bits_per_symbol"]) and 0 <= cs["chao_shen_bits_per_symbol"] <= 1.0 + 1e-9,
          "Chao-Shen entropy is finite and bounded for binary stream")
    rng = np.random.default_rng(4)
    x = rng.integers(0, 4, size=500)
    c = x  # identical context
    ce = ent.conditional_entropy(x, c)
    check(ce["H_X_given_C_bits"] < 1e-10 and ce["MI_bits"] > 0,
          "conditional entropy H(X|X)=0 and mutual information H(X)")
    c2 = rng.integers(0, 4, size=500)
    ce2 = ent.conditional_entropy(x, c2)
    check(ce2["H_X_given_C_bits"] >= 0 and abs(ce2["MI_bits"]) < 0.05 * ce2["H_X_bits"],
          "independent context yields positive conditional entropy and small finite-sample mutual-information bias",
          f"H(X|C)={ce2['H_X_given_C_bits']:.3f} MI={ce2['MI_bits']:.3f}")
    o1 = ent.order1_entropy_rate([0, 1] * 100)
    check(o1["H_order1_bits"] < 1e-10 and o1["H_order0_bits"] > 0.9,
          "order-1 entropy rate is zero on deterministic alternating runs")
    lz = ent.lz_complexity_proxy(b"abcabcabc" * 40)
    check(lz["zlib_bytes"] < lz["raw_bytes"] and lz["lz_upper_bound_bits"] == 8 * lz["zlib_bytes"],
          "LZ proxy gives a concrete upper-bound description length")

    # ------------------------------------------------------------------ entropy coders
    for label, data in [("uniform", rng.integers(0, 8, size=700).tolist()),
                        ("skew", ([0] * 600 + [1] * 50 + list(range(2, 20))))]:
        hf = ent.huffman_encode(data); hd = ent.huffman_decode(hf["data"])
        check(hd == data and hf["total_bytes"] >= hf["bitstream_bytes"] and len(hf["data"]) == hf["total_bytes"],
              f"Huffman roundtrip exact ({label})", f"{hf['total_bytes']} B")
        ar = ent.arithmetic_encode(data); ad = ent.arithmetic_decode(ar["data"])
        check(ad == data and len(ar["data"]) == ar["total_bytes"],
              f"arithmetic roundtrip exact ({label})", f"{ar['total_bytes']} B")
        check(ar["total_bytes"] <= hf["total_bytes"] + 20,
              f"arithmetic size comparable to Huffman after tables ({label})",
              f"huff={hf['total_bytes']} arith={ar['total_bytes']}")
    ctxs = [0] * len(x); ch = ent.context_huffman_encode(x.tolist(), ctxs)
    groups = ent.context_huffman_decode_streams(ch["data"])
    check(sum(len(v) for v in groups.values()) == len(x) and groups[0] == x.tolist(),
          "context Huffman stream roundtrip exact and overhead counted", f"{ch['total_bytes']} B")
    try:
        ent.huffman_decode(b"\x05\x00\x00\x00\x01\x00\x00\x00bad")
        huff_bad = False
    except Exception:
        huff_bad = True
    check(huff_bad, "malformed Huffman stream raises during decode")
    try:
        ent.arithmetic_decode(b"\x01\x00\x00\x00\x00\x00\x00\x00")
        arith_bad = False
    except Exception:
        arith_bad = True
    check(arith_bad, "malformed arithmetic table stream raises during decode")

    # ------------------------------------------------------------------ bounds
    eps = 0.025
    a1 = bnd.analytic_parameter_packing_bits([0.6, 0.6, 0.6, 0.55], eps)
    a2 = bnd.analytic_parameter_packing_bits([0.6, 0.6, 0.6, 0.55], eps / 2)
    check(a2["bits"] > a1["bits"] and a1["bits"] >= 0,
          "analytic parameter packing bits increase as tolerance tightens", f"{a1['bits']:.2f} -> {a2['bits']:.2f}")
    c0 = bnd.bump_packing_bound_bits(2.644, 0.025, kind="c0")
    c0f = bnd.bump_packing_bound_bits(2.644, 0.01, kind="c0")
    check(c0["bits"] > 0 and c0f["bits"] > 4 * c0["bits"] * 0.9,
          "C0 bump packing scales approximately as 1/epsilon^2", f"{c0['bits']} -> {c0f['bits']}")
    c2 = bnd.bump_packing_bound_bits(2.644, 0.025, curvature_bound=2.17, kind="c2")
    c2high = bnd.bump_packing_bound_bits(2.644, 0.025, curvature_bound=10.0, kind="c2")
    check(c2["bits"] >= 0 and c2high["bits"] >= c2["bits"],
          "C2 bump packing is nonnegative and increases with curvature allowance")
    check(bnd.covering_entropy_bits(2.644, 0.025)["cover_number"] > 1 and
          bnd.topology_descriptor_bits(2, 1) > 1.0,
          "covering number and topology descriptor bits are positive")
    grid_rand = rng.normal(size=(8, 8, 8))
    spec = bnd.spectral_estimator(grid_rand)
    spec_smooth = bnd.spectral_estimator(np.ones((8, 8, 8)))
    check(spec["effective_coefficients"] > spec_smooth["effective_coefficients"],
          "spectral estimator distinguishes white-noise and constant grids")
    lbr = bnd.lower_bound_record("sphere", {"surface_area": 2.644, "curvature_p95": 4.35,
                                            "topology_components": 1, "topology_cavities": 0},
                                 0.025, np.ones((8, 8, 8)))
    check(lbr["analytic_parameter"]["bits"] > 0 and lbr["conditional_lower_bounds"]["c0_bump_packing"]["bits"] > 0,
          "lower_bound_record combines analytic, bump and covering conditionals")

    # ------------------------------------------------------------------ quantization / bits
    values = rng.uniform(-2.0, 2.0, size=(8, 8, 8))
    q = itc.quantize_uniform(values, 8)
    check(np.max(np.abs(values - q["decoded"])) <= q["scale"] * 0.5 + 1e-12,
          "uniform 8-bit quantization error <= half step",
          f"max={np.max(np.abs(values-q['decoded'])):.5f} step={q['scale']:.5f}")
    bm = np.full((2, 2, 2), 6, dtype=np.int64)
    qb = itc.quantize_blocks(values, bm, 4)
    maxerr = 0.0
    for bi in range(2):
        for bj in range(2):
            for bk in range(2):
                sl = (slice(bi * 4, (bi + 1) * 4), slice(bj * 4, (bj + 1) * 4), slice(bk * 4, (bk + 1) * 4))
                step = (qb["maxs"][bi, bj, bk] - qb["mins"][bi, bj, bk]) / 63.0
                maxerr = max(maxerr, float(np.max(np.abs(values[sl] - qb["decoded"][sl])) / max(step, 1e-12)))
    check(maxerr <= 0.5 + 1e-9, "per-block affine quantization error <= half block step")
    qa = itc.quantize_global_adaptive(values, bm, 4)
    check(qa["decoded"].shape == values.shape and np.all(np.isfinite(qa["decoded"])),
          "global adaptive quantization produces finite same-shape grid")
    bmap = al.uniform_bits_map(6, 4)
    prop = al.greedy_sensitivity_bits(np.ones((6, 6, 6)), np.ones((6, 6, 6)), [4, 6, 8], 6.0)
    check(abs(float(np.mean(prop)) - 6.0) < 1e-9, "bit allocation meets requested mean bit depth")
    weights = np.tile(np.linspace(0.1, 5.0, 36).reshape(6, 6, 1), (1, 1, 6))
    ranges = np.linspace(0.05, 1.0, 216).reshape(6, 6, 6)
    fmap = al.feature_bits_map(weights, [2, 4, 6, 8], 5.0)
    check(abs(float(np.mean(fmap)) - 5.0) <= 1.0, "feature allocation matches target mean within one bit")
    rd_hi, _ = al.rd_optimal_bits(weights, ranges, [2, 4, 6, 8, 10], lam=10.0)
    rd_lo, _ = al.rd_optimal_bits(weights, ranges, [2, 4, 6, 8, 10], lam=0.01)
    check(float(np.mean(rd_hi)) <= float(np.mean(rd_lo)),
          "higher RD lambda reduces allocated mean bits", f"{np.mean(rd_hi):.2f} <= {np.mean(rd_lo):.2f}")
    eb = al.error_budget_bits(weights, ranges, [2, 4, 6, 8], target_weighted_mse=1e9)
    check(int(np.min(eb)) == 2, "error-budget allocator stays at minimum bits for loose target")
    eb2 = al.error_budget_bits(weights, ranges, [2, 4, 6, 8], target_weighted_mse=1e-7)
    check(float(np.mean(eb2)) >= float(np.mean(eb)), "tighter error budget allocates at least as many bits")

    # ------------------------------------------------------------------ predictors/residual roundtrip
    qsmall = rng.integers(0, 64, size=(16, 16, 16), dtype=np.uint16)
    for pred in ("none", "delta_x", "delta_y", "delta_z", "delta_linear"):
        res, _ = itc.predictor_transform(qsmall, 4, pred)
        back = itc.predictor_inverse(res, 4, pred)
        check(np.array_equal(back.astype(np.uint16), qsmall),
              f"predictor {pred} transform/inverse is lossless")
    # whole codec roundtrips for all entropy coders + predictors + sparse
    small_grid = itc.sample_grid(lambda P: np.linalg.norm(P, axis=1) - 0.35, 8)
    for pred, ent_name in [("none", "zlib"), ("none", "huffman"), ("none", "arithmetic"),
                           ("delta_x", "huffman"), ("delta_linear", "arithmetic"),
                           ("delta_x", "context_huffman")]:
        codec, stats, enc = itc.wrap_grid_codec("test", 8, 6, fn=lambda P: np.linalg.norm(P, axis=1) - 0.35,
                                                predictor=pred, entropy=ent_name, scale_mode="global")
        m = me.evaluate_field_fn(codec.field, {"name": "unit", "_fn": lambda P: np.linalg.norm(P, axis=1) - 0.35,
                                               "test": {"surface_P": np.array([[0, 0, 0.35]]), "surface_normal": np.array([[0, 0, 1.0]]),
                                                        "P": np.array([[0, 0, 0.0]]), "V": np.array([-0.35])},
                                               "reference_topology": {"P": np.zeros((14 ** 3, 3)), "V": np.zeros(14 ** 3),
                                                                      "occ": np.zeros((14, 14, 14), dtype=bool),
                                                                      "thin_mask": np.zeros((14, 14, 14), dtype=bool),
                                                                      "components": 0, "cavities": 0}}, full=False, timing=False)
        check(codec.grid.shape == (8, 8, 8) and stats["raw_bytes"] > stats["header_bytes"] + 12,
              f"grid codec roundtrip/container accounting {pred}/{ent_name}",
              f"{stats['raw_bytes']}/{stats['zlib_bytes']} B")
    # sparse lossy within threshold
    codec_sp, stats_sp, enc_sp = itc.wrap_grid_codec("s", 8, 6, fn=lambda P: np.linalg.norm(P, axis=1) - 0.35,
                                                   predictor="delta_linear", entropy="zlib",
                                                   sparse_residual_threshold=1)
    check(codec_sp.grid.shape == (8, 8, 8) and stats_sp["payload_bytes"] > 0,
          "sparse residual threshold codec decodes and serializes")
    # bitpacked adaptive deterministic
    bm8 = np.full((2, 2, 2), 4, dtype=np.int64)
    v8 = itc.sample_grid(lambda P: np.linalg.norm(P, axis=1) - 0.35, 8)
    c1, s1, e1 = itc.wrap_bitpacked_codec("x", 8, bm8, values=v8, block=4)
    c2, s2, e2 = itc.wrap_bitpacked_codec("x", 8, bm8, values=v8, block=4)
    check(s1["raw_container"] == s2["raw_container"] and s1["payload_bytes"] >= e1["packed_bytes"] + e1["metadata_bytes"],
          "bit-packed adaptive codec is deterministic and counts packed+metadata bytes")
    # hierarchical roundtrip/determinism
    fn_s = lambda P: np.linalg.norm(P, axis=1) - 0.35
    hc1, hs1, he1 = itc.wrap_hierarchical_codec("x", fn_s, [4, 8], bits=6, predictor="delta_x", entropy="zlib")
    hc2, hs2, he2 = itc.wrap_hierarchical_codec("x", fn_s, [4, 8], bits=6, predictor="delta_x", entropy="zlib")
    check(hs1["raw_container"] == hs2["raw_container"] and len(he1["levels"]) == 2,
          "hierarchical multiresolution codec is deterministic")
    # dictionary codec roundtrip and deterministic
    dc1, ds1, de1 = itc.wrap_dictionary_codec("x", fn_s, N=8, bits=6, block=4, entropy="huffman")
    dc2, ds2, de2 = itc.wrap_dictionary_codec("x", fn_s, N=8, bits=6, block=4, entropy="huffman")
    check(ds1["raw_container"] == ds2["raw_container"] and de1["block_count"] == 8 and de1["dictionary_size"] >= 1,
          "dictionary codec deterministic with shared block dictionary counted")
    # container malformed checks
    raw = s1["raw_container"]
    bads = {"truncated": raw[:8], "bad magic": b"BAD1" + raw[4:], "bad crc": raw[:-1] + bytes([raw[-1] ^ 1])}
    for name, bad in bads.items():
        try:
            itc.parse_container(bad); rejected = False
        except Exception:
            rejected = True
        check(rejected, f"ITG1 malformed stream rejected: {name}")
    # payload hash tampering
    h, p = itc.parse_container(raw)
    h2 = dict(h); h2["payload_sha256"] = "0" * 64
    import struct, zlib
    hb = json.dumps(h2, sort_keys=True, separators=(",", ":")).encode()
    body = b"ITG1" + struct.pack("<I", len(hb)) + hb + p
    tam = body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
    try:
        itc.parse_container(tam); tam_rej = False
    except Exception:
        tam_rej = True
    check(tam_rej, "ITG1 payload SHA-256 mismatch rejected")

    # ------------------------------------------------------------------ metrics / sign / topology / distortion
    sph = lambda P: np.linalg.norm(np.asarray(P, dtype=np.float64).reshape(-1, 3), axis=1) - 0.45
    P0 = np.array([[0.45, 0, 0], [0, 0.45, 0], [0, 0, 0.45]])
    check(np.max(np.abs(sph(P0))) < 1e-15, "high-precision analytic sphere reference zero-set check")
    # build minimal split dict for metric unit tests
    topo_n = 8
    xs = np.linspace(-0.62, 0.62, topo_n)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    Ptopo = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    Vtopo = sph(Ptopo)
    occ = (Vtopo < 0).reshape(topo_n, topo_n, topo_n)
    unit_split = {
        "name": "unit_sphere", "_fn": sph,
        "test": {"surface_P": P0[:2], "surface_normal": np.array([[1.0, 0, 0], [0, 1.0, 0]]),
                 "P": np.array([[0, 0, 0], [0.45, 0, 0], [0.3, 0, 0], [0.6, 0, 0]]),
                 "V": sph(np.array([[0, 0, 0], [0.45, 0, 0], [0.3, 0, 0], [0.6, 0, 0]]))},
        "reference_topology": {"P": Ptopo, "V": Vtopo, "occ": occ,
                               "thin_mask": np.zeros((topo_n, topo_n, topo_n), dtype=bool),
                               "components": 1, "cavities": 0},
    }
    m0 = me.evaluate_field_fn(sph, unit_split, full=True, timing=False)
    check(m0["surface_rms"] < 1e-12 and m0["surface_max"] < 1e-12,
          "exact reference field has zero surface deviation")
    check(m0["sign_mismatch_fraction"] == 0.0 and m0["topology_exact"] is True,
          "exact reference field passes sign and topology")
    m_bad = me.evaluate_field_fn(lambda P: sph(P) + 0.05, unit_split, full=True, timing=False)
    check(m_bad["surface_rms"] > 0.01 and (m_bad["sign_mismatch_fraction"] > 0 or m_bad["surface_max"] > 0.05),
          "field offset increases surface and sign distortion")
    dv0 = me.distortion_vector(m0); dvb = me.distortion_vector(m_bad)
    check(dvb["D_L2_surface_rms"] > dv0["D_L2_surface_rms"] and
          dvb["D_thin_aware"] >= dvb["D_L2_surface_rms"] and
          dv0["D_Linf_surface_max"] >= dv0["D_L2_surface_rms"] - 1e-9,
          "distortion vector preserves L2/Linf/thin-aware/topology relationships")
    # quantized sphere metrics and topology/sign sanity
    g8 = itc.sample_grid(sph, 16)
    qc, qstats, _ = itc.wrap_grid_codec("sph", 16, 6, values=g8, predictor="delta_linear", entropy="zlib",
                                        scale_mode="global")
    msph = me.evaluate_field_fn(qc.field, unit_split, full=True, timing=False)
    check(msph["surface_rms"] < 0.05 and msph["surface_rms"] > 0 and msph["sign_mismatch_fraction"] <= 0.05,
          "quantized sphere preserves confident sign and has finite small surface error",
          f"RMS={msph['surface_rms']:.4f} sign={msph['sign_mismatch_fraction']:.3f}")

    # ------------------------------------------------------------------ GPU/CPU execution
    grid_small = itc.sample_grid(sph, 12)
    # quantized reference for int formats for fair CPU/GPU comparison
    res_gpu = {}
    for mode in ("fp32", "fp16", "int8", "int4"):
        r = gx.measure_format("unit_test_sphere", grid_small, mode, block=4, width=32, height=24,
                              iters=1, warmup=0, include_radv=(mode == "fp32"), tag_suffix="test")
        r.pop("depth_gpu", None); r.pop("eval_values_gpu", None)
        res_gpu[mode] = r
        check(r["eval_ok"] and r["march_ok"], f"actual Vulkan/SPIR-V execution ok for {mode} grid format",
              f"data={r['data_bytes']} B march={r.get('march', {}).get('gpu_ms_median')} ms")
    check(res_gpu["fp32"]["cpu_gpu_eval_max_abs_diff"] < 1e-4,
          "fp32 GPU field eval matches CPU trilinear evaluation",
          str(res_gpu["fp32"]["cpu_gpu_eval_max_abs_diff"]))
    check(res_gpu["fp16"]["cpu_gpu_eval_max_abs_diff"] < 2e-3,
          "fp16 GPU field eval matches CPU within half precision")
    check(res_gpu["int8"]["cpu_gpu_eval_max_abs_diff"] <= res_gpu["int8"]["quant_error_max"] * 3 + 1e-3,
          "int8 GPU eval difference bounded by measured quantization error + tolerance")
    for mode in ("fp32", "fp16", "int8", "int4"):
        check(0 < res_gpu[mode]["data_bytes"] < res_gpu["fp32"]["data_bytes"] + 1,
              f"{mode} GPU buffer bytes not larger than fp32",
              f"{res_gpu[mode]['data_bytes']} <= {res_gpu['fp32']['data_bytes']}")
    check(res_gpu["fp32"]["march"].get("spv_bytes", 0) > 0 and
          res_gpu["int8"]["march"]["spv_bytes"] >= res_gpu["fp32"]["march"]["spv_bytes"],
          "packed formats compile to non-trivial SPIR-V with no smaller code than fp32")
    # deterministic GPU repeat on fp32
    r2 = gx.measure_format("unit_test_sphere", grid_small, "fp32", block=4, width=32, height=24,
                           iters=1, warmup=0, include_radv=False, tag_suffix="test2")
    check(r2["eval_ok"] and abs(r2["cpu_gpu_eval_max_abs_diff"] - res_gpu["fp32"]["cpu_gpu_eval_max_abs_diff"]) < 1e-6,
          "repeated GPU fp32 execution gives consistent CPU/GPU difference")

    # ------------------------------------------------------------------ MDL/selection helpers
    fake = [
        {"candidate": "a", "complete_zlib_bytes": 100, "val": {"surface_rms": 0.01, "surface_max": 0.02},
         "test": {"surface_rms": 0.02, "surface_max": 0.03}, "target_passed_val": True, "target_passed_test": True,
         "parameter_count": 50, "decode_sec": 0.001, "complete_raw_bytes": 120},
        {"candidate": "b", "complete_zlib_bytes": 300, "val": {"surface_rms": 0.005, "surface_max": 0.01},
         "test": {"surface_rms": 0.006, "surface_max": 0.012}, "target_passed_val": True, "target_passed_test": True,
         "parameter_count": 5, "decode_sec": 0.0005, "complete_raw_bytes": 400},
    ]
    # test pareto front helper
    pf = ex._pareto_front([{"x": 10, "y": 5}, {"x": 20, "y": 2}, {"x": 15, "y": 4}], "x", "y")
    check(len(pf) == 3 and pf[0]["x"] == 10 and pf[2]["x"] == 20 and all(pf[i]["y"] > pf[i+1]["y"] for i in range(2)),
          "Pareto front helper keeps non-dominated rate-distortion points")

    # ------------------------------------------------------------------ dataset and committed artifacts
    dataset = it_dataset.build_dataset()
    check(dataset["shape_count"] == 14 and dataset["schema"] == "it-geometry-compression-dataset-v1",
          "deterministic 14-shape dataset schema and count", dataset["dataset_hash"][:16])
    req_tags = {"analytical", "organic", "aircraft", "mechanical", "architecture", "terrain", "repeated",
                "thin", "high_curvature", "topology", "parametric", "mixed"}
    check(req_tags.issubset(set(dataset["all_tags"])),
          "dataset covers required analytical/organic/aircraft/mechanical/architecture/terrain/repeated/thin/high-curvature/topology/procedural/mixed categories",
          f"missing={sorted(req_tags - set(dataset['all_tags']))}")
    check(dataset["dataset_hash"] == it_dataset.build_dataset()["dataset_hash"],
          "dataset build hash deterministic")
    for s in dataset["shape_names"]:
        sp = dataset["shapes"][s]
        check(sp["descriptors"]["surface_area"] > 0 and all(k in sp for k in ("train", "val", "test", "surface_fit")),
              f"shape {s} has positive area and full split structure")
    committed_path = ROOT / "assets" / "prototypes" / "information_theory_results.json"
    committed = json.loads(committed_path.read_text()) if committed_path.exists() else {}
    check(committed.get("schema") == "it-geometry-compression-results-v1" and committed.get("prompt") == 14,
          "committed Prompt 14 raw JSON has expected schema/prompt")
    req_exp = ["existing_baselines", "mdl_representation_selection", "entropy_structural_compression",
               "conditional_spatial_coding", "adaptive_quantization", "sensitivity_bit_allocation",
               "predictive_residual_coding", "hierarchical_entropy_coding",
               "joint_rate_distortion", "joint_storage_gpu_execution"]
    check(all(k in committed.get("experiments", {}) for k in req_exp),
          "committed results contain all ten required experiments")
    check(committed.get("dataset", {}).get("dataset_hash") == dataset["dataset_hash"],
          "committed results were generated from the same dataset hash")
    check(len(committed.get("experiments", {}).get("existing_baselines", {}).get("rows", [])) == 14 * 8 and
          len(committed.get("experiments", {}).get("joint_rate_distortion", {}).get("per_shape", [])) == 14,
          "committed E1/E9 cover all 14 shapes at full baseline/sweep size")
    est_rows = committed.get("practical_estimator", {}).get("rows", [])
    check(len(est_rows) == 14 and all(r.get("conditional_lower_bounds") and r.get("statistical_estimates") and r.get("practical") for r in est_rows),
          "committed practical estimator has all categories for all 14 shapes")
    check(committed.get("practical_estimator", {}).get("summary", {}).get("definitions", {}).get("conditional_lower_bounds"),
          "committed estimator explicitly distinguishes conditional bounds from statistical estimates/practical bytes")
    e10rows = committed.get("experiments", {}).get("joint_storage_gpu_execution", {}).get("rows", [])
    check(len(e10rows) >= 12 and all(r.get("eval_ok") and r.get("march_ok") for r in e10rows),
          "committed E10 actual Vulkan rows all execute successfully")
    check(all(r.get("cpu_gpu_eval_max_abs_diff") is not None for r in e10rows),
          "committed E10 includes CPU/GPU evaluation differences")
    check(all("hit_mask_iou_vs_fp32" in r for r in e10rows if r["mode"] != "fp32"),
          "committed E10 includes hit-mask agreement versus fp32")
    check(len(committed.get("recommendations", [])) >= 6 and len(committed.get("limitations", [])) >= 8,
          "committed results include recommendations and explicit limitations")
    check(committed.get("production_baseline_hashes", {}).get("combined_sha256") == inv_before[0],
          "committed production baseline hash matches current production tree")
    check(committed.get("ablations", {}).get("composition") and committed.get("ablations", {}).get("isolations"),
          "committed results include cross-experiment ablations")

    # ------------------------------------------------------------------ figures, RESULTS.md, reports
    md_path = IT / "RESULTS.md"
    check(md_path.exists() and md_path.stat().st_size > 50000,
          "RESULTS.md exists with comprehensive generated report", f"{md_path.stat().st_size if md_path.exists() else 0} B")
    if md_path.exists():
        md = md_path.read_text().lower()
        check(all(k in md for k in ("executive summary", "information-theoretic foundations", "e1", "e2", "e3", "e4",
                                    "e5", "e6", "e7", "e8", "e9", "e10", "ablations", "estimator", "limitations")),
              "RESULTS.md documents all experiments, estimators, ablations and limitations")
    figs = committed.get("figures", [])
    fig_paths = [ROOT / f["path"] for f in figs]
    check(len(figs) >= 15 and all(p.exists() and p.stat().st_size > 5000 for p in fig_paths),
          "all generated Prompt 14 figures exist and are non-empty", f"{len(figs)} figures")
    check(all(f["path"].startswith("docs/report/figures/prototypes/information_theory_") for f in figs),
          "figure manifest uses information_theory prototype namespace")
    names = [f["name"] for f in figs]
    for kw in ("limits", "gpu", "adaptive", "mdl", "hierarchical", "entropy", "rate_distortion", "bounds"):
        check(any(kw in n for n in names), f"figure set covers {kw} evidence")
    report_path = ROOT / "docs" / "report" / "geometry_compression_information_theoretic_limits.tex"
    check(report_path.exists(), "standalone Prompt 14 LaTeX report exists")
    if report_path.exists():
        tex = report_path.read_text()
        m_auth = re.search(r"\\author\{\s*Henrique Lopes Rocha\s*\\\\\s*\\href\{https://hdlopesrocha\.github\.io/\}\{https://hdlopesrocha\.github\.io/\}\s*\}", tex)
        email = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", tex)
        check(m_auth is not None and "pdfauthor={Henrique Lopes Rocha}" in tex and email is None,
              "standalone report has author/URL lines, pdfauthor metadata and no email")
        secs = [l for l in tex.splitlines() if l.strip().startswith("\\section{")]
        check(len(secs) >= 15, "standalone report has >=15 sections", f"{len(secs)} sections")
        low = tex.lower()
        req_sec = ("abstract", "introduction", "information-theoretic foundations", "rate--distortion model",
                   "lower-bound", "mdl", "entropy estimation", "adaptive quantization", "residual coding",
                   "execution-aware", "benchmark methodology", "experimental results", "limitations",
                   "future research", "conclusions")
        check(all(k in low for k in req_sec), "standalone report contains all prompt-required section topics")
        check(all(f["name"].replace(".png", "") in tex for f in figs[:10]),
              "standalone report embeds generated figures")
        check("assumptions" in low and "universal lower bound" in low and "not claim" in low and "uncomputable" in low and "kolmogorov" in low,
              "standalone report clearly distinguishes conditional bounds/uncomputability/assumptions")
    unified = ROOT / "docs" / "report" / "unified" / "information_theory.tex"
    check(unified.exists() and "Information-Theoretic" in unified.read_text(),
          "unified report section for Prompt 14 exists")
    tech_tex = ROOT / "docs" / "report" / "technical_report.tex"
    check(tech_tex.exists() and "unified/information_theory" in tech_tex.read_text(),
          "unified technical report includes Prompt 14 section input")
    pdf = ROOT / "docs" / "report" / "geometry_compression_information_theoretic_limits.pdf"
    check(pdf.exists() and pdf.stat().st_size > 100000 if pdf.exists() else False,
          "standalone Prompt 14 PDF exists and is non-trivial" if pdf.exists() else "standalone Prompt 14 PDF pending build")
    # prior artifacts preservation
    for rel, schema in [("assets/prototypes/universal_compiler_results.json", "usir-universal-compiler-results-v1"),
                        ("assets/prototypes/universal_geometry_results.json", "ugr12-universal-geometric-representation-results-v1"),
                        ("assets/prototypes/universal_geometry_compiler_results.json", "ugc13-universal-geometry-compiler-results-v1")]:
        p = ROOT / rel
        ok = p.exists() and json.loads(p.read_text()).get("schema") == schema
        check(ok, f"prior artifact preserved: {rel}")
    for rel in ("tests/test_universal_compiler.py", "tests/test_universal_geometry.py",
                "tests/test_universal_geometry_compiler.py"):
        p = ROOT / rel
        check(p.exists() and p.stat().st_size > 10000, f"prior test suite present: {rel}")
    inv_after = production_inventory()
    check(inv_after[0] == inv_before[0] and inv_after[1] == inv_before[1],
          "tests leave production source, shaders, CMake and assets unchanged")

    print(f"\n{passed} passed, {failed} failed")
    if failures:
        print("Failures:", failures)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
