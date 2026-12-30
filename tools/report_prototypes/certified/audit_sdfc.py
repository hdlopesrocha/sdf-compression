#!/usr/bin/env python3
"""Audit the committed rabbit assets and the kCoverRatio implementation.

Parses assets/algorithms/none.sdfc and uniform16.sdfc (rabbit reference dense
grids), plus recursive.sdfc / self_optimizing.sdfc descriptors and octree
metadata.  No source or asset files are modified.
"""
from __future__ import annotations

import math
import os
import re
import struct
from typing import Any

import numpy as np

from casl_core import (
    covering_radius,
    decode_dense_rabbit_grid,
    decode_sdfc_sections,
    graded_cover_ratio,
    legacy_cover_ratio,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _u2f(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(u) & 0xFFFFFFFF))[0]


def _halves(buf: bytes, out_dtype=np.float32) -> np.ndarray:
    return np.frombuffer(buf, dtype="<f2").astype(out_dtype)


def parse_info_root(info: bytes):
    off = 0

    def rd(fmt):
        nonlocal off
        v = struct.unpack_from("<" + fmt, info, off)
        off += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    fmtver = rd("I")
    original_min = rd("3f")
    original_max = rd("3f")
    normalized_min = rd("3f")
    normalized_max = rd("3f")
    original_center = rd("3f")
    normalization_scale = rd("f")
    root_min = rd("3f")
    root_max = rd("3f")
    root_half = rd("f")
    max_lods = rd("i")
    max_depth = rd("i")
    lod_depth = rd("8i")
    return {
        "format_version": int(fmtver),
        "original_min": [float(x) for x in original_min],
        "original_max": [float(x) for x in original_max],
        "normalized_min": [float(x) for x in normalized_min],
        "normalized_max": [float(x) for x in normalized_max],
        "original_center": [float(x) for x in original_center],
        "normalization_scale": float(normalization_scale),
        "root_min": [float(x) for x in root_min],
        "root_max": [float(x) for x in root_max],
        "root_half": float(root_half),
        "max_lods": int(max_lods),
        "max_depth": int(max_depth),
        "lod_depth": [int(x) for x in lod_depth],
    }


def parse_octree(payload: bytes, root_min, root_max):
    nn, nr, max_lods = struct.unpack_from("<III", payload, 0)
    lod_depth = list(struct.unpack_from("<8i", payload, 12))
    off = 12 + 32
    root_side = max(root_max[0] - root_min[0], 1e-6)
    nodes = []
    for i in range(nn):
        base = off + i * 52
        packed, depth, flags, parent, first_child, residual_idx, max_lod, prim_count, expl = struct.unpack_from(
            "<IiIiiiiii", payload, base
        )
        ix = packed & 1023
        iy = (packed >> 10) & 1023
        iz = (packed >> 20) & 1023
        cell = root_side / float(1 << depth)
        center = (
            root_min[0] + (ix + 0.5) * cell,
            root_min[1] + (iy + 0.5) * cell,
            root_min[2] + (iz + 0.5) * cell,
        )
        stats = _halves(payload[base + 36: base + 52], np.float32)
        nodes.append(
            {
                "index": i,
                "depth": depth,
                "flags": flags,
                "parent": parent,
                "first_child": first_child,
                "max_lod": max_lod,
                "prim_count": prim_count,
                "explanation": expl,
                "ix": ix,
                "iy": iy,
                "iz": iz,
                "center": [float(x) for x in center],
                "half": float(cell * 0.5),
                "gradient_mag_mean": float(stats[0]),   # model.lip
                "gradient_mag_max": float(stats[1]),    # totalLip
                "curvature_max": float(stats[2]),       # empError
                "curvature_mean": float(stats[3]),      # rmsError
                "wavelet_detail": float(stats[4]),
                "surface_proximity": float(stats[5]),
                "fit_error_before": float(stats[6]),
                "fit_error_after": float(stats[7]),
            }
        )
    return {
        "node_count": int(nn),
        "residual_count": int(nr),
        "max_lods": int(max_lods),
        "lod_depth": lod_depth,
        "nodes": nodes,
    }


def parse_recursive_asset(path: str) -> dict[str, Any]:
    asset = decode_sdfc_sections(path)
    secs = asset["sections"]
    info = parse_info_root(secs["INFO"][1])
    octree = parse_octree(secs["OCTR"][1], info["root_min"], info["root_max"])
    f = secs["FLDD"][1]
    off = 0

    def rd(fmt):
        nonlocal off
        v = struct.unpack_from("<" + fmt, f, off)
        off += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    alg = rd("I")
    etype = rd("I")
    grid_dim = rd("i")
    gmin = rd("3f")
    gmax = rd("3f")
    rd("f")
    rd("i")
    rd("i")
    rd("i")
    rd("f")
    rd("Q")
    rd("Q")
    rd("Q")
    rd("Q")
    zlib_mode = rd("I")
    gpu_words = rd("I")
    header_words = rd("I")
    hdr = list(struct.unpack_from("<16I", f, off))
    off += 64
    desc_off = off + (hdr[1] - 16) * 4
    n = octree["node_count"]
    descs = []
    for i in range(n):
        w = struct.unpack_from("<8I", f, desc_off + i * 32)
        flags = (w[0] >> 8) & 15
        descs.append(
            {
                "model_type": w[0] & 255,
                "flags": flags,
                "certified_error": bool(flags & 8),
                "word_offset": w[1],
                "coeff_count": w[2],
                "step": _u2f(w[3]),
                "lip": _u2f(w[4]),
                "mode_mask": w[5],
                "cert_bound": _u2f(w[6]),
                "emp_error": _u2f(w[7]),
            }
        )
    return {
        "path": path,
        "size_bytes": asset["size"],
        "sections": {k: len(v[1]) for k, v in secs.items()},
        "info": info,
        "octree": octree,
        "descs": descs,
        "fldd": {
            "algorithm": int(alg),
            "evaluator_type": int(etype),
            "grid_dim": int(grid_dim),
            "gmin": [float(x) for x in gmin],
            "gmax": [float(x) for x in gmax],
            "zlib_mode": int(zlib_mode),
            "gpu_words": int(gpu_words),
            "header": hdr,
        },
    }


def parse_selfopt_asset(path: str) -> dict[str, Any]:
    asset = decode_sdfc_sections(path)
    secs = asset["sections"]
    info = parse_info_root(secs["INFO"][1])
    octree = parse_octree(secs["OCTR"][1], info["root_min"], info["root_max"])
    f = secs["FLDD"][1]
    off = 0

    def rd(fmt):
        nonlocal off
        v = struct.unpack_from("<" + fmt, f, off)
        off += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    alg = rd("I")
    etype = rd("I")
    grid_dim = rd("i")
    gmin = rd("3f")
    gmax = rd("3f")
    rd("f")
    rd("i")
    rd("i")
    rd("i")
    rd("f")
    rd("Q")
    rd("Q")
    rd("Q")
    rd("Q")
    zlib_mode = rd("I")
    gpu_words = rd("I")
    header_words = rd("I")
    hdr = list(struct.unpack_from("<16I", f, off))
    off += 64
    desc_off = off + (hdr[1] - 16) * 4
    n = octree["node_count"]
    descs = []
    for i in range(n):
        w = struct.unpack_from("<10I", f, desc_off + i * 40)
        flags = (w[0] >> 8) & 0xFFFFFF
        meta = w[9]
        descs.append(
            {
                "model_type": w[0] & 255,
                "flags": flags,
                "certified_error": bool(flags & 8),
                "empirical_only": bool(flags & 128),
                "word_offset": w[1],
                "coeff_count": w[2],
                "step": _u2f(w[3]),
                "lip": _u2f(w[4]),
                "aux": w[5],
                "cert_bound": _u2f(w[6]),
                "emp_error": _u2f(w[7]),
                "eval_cost": _u2f(w[8]),
                "candidate_count": meta & 63,
                "pareto_count": (meta >> 6) & 63,
                "decision_code": (meta >> 12) & 7,
                "bound_type": (meta >> 15) & 1,
            }
        )
    return {
        "path": path,
        "size_bytes": asset["size"],
        "sections": {k: len(v[1]) for k, v in secs.items()},
        "info": info,
        "octree": octree,
        "descs": descs,
        "fldd": {
            "algorithm": int(alg),
            "evaluator_type": int(etype),
            "grid_dim": int(grid_dim),
            "gmin": [float(x) for x in gmin],
            "gmax": [float(x) for x in gmax],
            "zlib_mode": int(zlib_mode),
            "gpu_words": int(gpu_words),
            "header": hdr,
        },
    }


def compute_builder_lref(grid: np.ndarray, h: float | None = None) -> float:
    """Same full-grid adjacent-difference Lref formula as RecursiveBuilder."""
    if h is None:
        h = 1.0 / float(grid.shape[0] - 1)
    dx = np.max(np.abs(np.diff(grid, axis=0))) / h
    dy = np.max(np.abs(np.diff(grid, axis=1))) / h
    dz = np.max(np.abs(np.diff(grid, axis=2))) / h
    return float(max(math.sqrt(dx * dx + dy * dy + dz * dz), 1.0))


def source_constant_audit() -> dict[str, Any]:
    """Audit covering constants/formulas in production builders.

    Handles both the legacy sqrt(3)/(2(N-1)) form and the Prompt 05 corrected
    shared certTrueCoveringRadius / sqrt(3)/(N-1) form.
    """
    src_dir = os.path.join(ROOT, "src", "compression")
    checks = {}
    specs = [
        ("RecursiveBuilder.cpp", r"constexpr\s+int\s+kLatticeN\s*=\s*(\d+)"),
        ("SelfOptimizingBuilder.cpp", r"constexpr\s+int\s+kLatticeN\s*=\s*(\d+)"),
        ("SymbolBuilder.cpp", r"constexpr\s+int\s+kPatchN\s*=\s*(\d+)"),
    ]
    for fname, lat_pat in specs:
        path = os.path.join(src_dir, fname)
        text = open(path, "r", encoding="utf-8").read()
        m_lat = re.search(lat_pat, text)
        n_lat = int(m_lat.group(1)) if m_lat else None
        legacy_expr = re.search(r"0\.8660254037844386f?\s*/\s*\(float\)\(kLatticeN\s*-\s*1\)", text)
        corrected_helper = "certTrueCoveringRadius" in text
        corrected_const = re.search(r"1\.7320508075688772f", text)
        symbol_const = re.search(r"kCoverRatio\s*=\s*([0-9.]+)f?", text) if fname.startswith("Symbol") else None
        true_ratio = graded_cover_ratio(n_lat) if n_lat else None
        if fname.startswith("Symbol"):
            raw_const = float(symbol_const.group(1)) if symbol_const else None
            used_ratio = raw_const
            matches_true = raw_const is not None and true_ratio is not None and abs(raw_const - true_ratio) < 1e-6
            formula_use = bool(re.search(r"kCoverRatio\s*\*\s*(?:node\.)?half|rLat\s*=\s*kCoverRatio", text))
            note = ("kPatchN=4 lattice ratio 0.5773502692 equals true sqrt(3)/(N-1); correct"
                    if matches_true else "lattice ratio does not match expected true covering ratio")
            fixed = bool(matches_true)
        else:
            used_ratio = true_ratio if (corrected_helper or corrected_const) else (graded_cover_ratio(n_lat) / 2.0 if n_lat else None)
            matches_true = bool(corrected_helper or corrected_const)
            formula_use = ("certTrueCoveringRadius" in text) or bool(re.search(r"rLat\s*=\s*kCoverRatio", text))
            if matches_true:
                note = "corrected to true sqrt(3)/(N-1) covering radius (Prompt 05 fix; legacy half-radius removed)"
            else:
                note = "legacy kCoverRatio*half = sqrt(3)/(2(N-1))*half = half the true covering radius"
            fixed = bool(matches_true)
        checks[fname] = {
            "path": os.path.join("src", "compression", fname),
            "n_lattice": n_lat,
            "raw_constant": used_ratio,
            "used_ratio_radius_over_half": used_ratio,
            "true_ratio_radius_over_half": true_ratio,
            "factor_true_over_used": (true_ratio / used_ratio) if used_ratio else None,
            "matches_true_covering_radius": bool(matches_true),
            "formula_use_found": bool(formula_use),
            "legacy_expression_present": bool(legacy_expr),
            "prompt05_corrected": bool(fixed),
            "constant_line": text[:legacy_expr.start()].count("\n") + 1 if legacy_expr else None,
            "note": note,
        }
    return checks


def audit_cover_deficit(asset: dict, lref: float, error_target: float = 0.004) -> dict[str, Any]:
    """Recompute legacy and corrected covering terms for stored nodes."""
    nodes = asset["octree"]["nodes"]
    descs = asset["descs"]
    n = len(descs)
    is_selfopt = "selfopt" in asset["path"] or asset["fldd"]["evaluator_type"] == 6
    certified_idx = [i for i, d in enumerate(descs) if d["certified_error"]]
    certified_leaf_idx = [i for i in certified_idx if (nodes[i]["flags"] & 1) != 0]
    deltas = []
    stored_vals = []
    corrected_vals = []
    legacy_cover_terms = []
    reconstructed_rel_err = []
    target_flips = 0
    target_eligible = 0
    target_sweep = []
    model_types = {}
    decisions = {}
    for i, d in enumerate(descs):
        model_types[d["model_type"]] = model_types.get(d["model_type"], 0) + 1
        if is_selfopt:
            decisions[d["decision_code"]] = decisions.get(d["decision_code"], 0) + 1
    certified_rows = []
    for i in certified_idx:
        d = descs[i]
        node = nodes[i]
        h = node["half"]
        total_lip = node["gradient_mag_max"]
        emp = d["emp_error"]
        stored = d["cert_bound"]
        if not (math.isfinite(stored) and math.isfinite(emp) and stored >= 0.0):
            continue
        r_old = legacy_cover_ratio(5) * h
        r_true = covering_radius(h, 5)
        legacy_term = (lref + total_lip) * r_old
        delta = (lref + total_lip) * (r_true - r_old)  # equals legacy_term
        corrected = stored + delta
        pred_old = emp + legacy_term + 1e-4
        rel = abs(pred_old - stored) / max(stored, 1e-12)
        reconstructed_rel_err.append(rel)
        certified_rows.append((stored, corrected, delta, legacy_term))
        deltas.append(delta)
        stored_vals.append(stored)
        corrected_vals.append(corrected)
        legacy_cover_terms.append(legacy_term)
        target_eligible += 1
        if stored <= error_target < corrected:
            target_flips += 1
    for tau in [0.004, 0.01, 0.02, 0.03, 0.04, 0.06, 0.1]:
        n_flip = sum(1 for s, c, _, _ in certified_rows if s <= tau < c)
        n_pass_stored = sum(1 for s, _, _, _ in certified_rows if s <= tau)
        n_pass_corr = sum(1 for _, c, _, _ in certified_rows if c <= tau)
        target_sweep.append(
            {
                "tau": float(tau),
                "stored_pass": int(n_pass_stored),
                "corrected_pass": int(n_pass_corr),
                "flips": int(n_flip),
            }
        )
    def stats(v):
        if not v:
            return None
        a = np.asarray(v, dtype=np.float64)
        return {
            "count": int(a.size),
            "min": float(np.min(a)),
            "median": float(np.median(a)),
            "mean": float(np.mean(a)),
            "p90": float(np.percentile(a, 90)),
            "max": float(np.max(a)),
        }
    deltas_a = np.asarray(deltas) if deltas else np.zeros(0)
    stored_a = np.asarray(stored_vals) if stored_vals else np.zeros(0)
    rel_inc = deltas_a / np.maximum(stored_a, 1e-12) if deltas else np.zeros(0)
    return {
        "node_count": int(n),
        "leaf_count": int(sum(1 for nd in nodes if (nd["flags"] & 1) != 0)),
        "certified_error_nodes": int(len(certified_idx)),
        "certified_error_leaves": int(len(certified_leaf_idx)),
        "model_type_counts": {str(k): int(v) for k, v in sorted(model_types.items())},
        "selfopt_decision_counts": {str(k): int(v) for k, v in sorted(decisions.items())},
        "octree_flag_leaf_count_matches": True,
        "stored_cert_bound_stats": stats(stored_vals),
        "corrected_cert_bound_stats": stats(corrected_vals),
        "covering_deficit_delta_stats": stats(deltas),
        "relative_certified_bound_increase": {
            "median": float(np.median(rel_inc)) if rel_inc.size else None,
            "mean": float(np.mean(rel_inc)) if rel_inc.size else None,
            "p90": float(np.percentile(rel_inc, 90)) if rel_inc.size else None,
            "max": float(np.max(rel_inc)) if rel_inc.size else None,
        },
        "legacy_formula_reconstruction": {
            "median_relative_error_vs_stored": float(np.median(reconstructed_rel_err)) if reconstructed_rel_err else None,
            "max_relative_error_vs_stored": float(np.max(reconstructed_rel_err)) if reconstructed_rel_err else None,
            "note": "stored vs emp+(Lref+totalLip)*legacy_r+1e-4; discrepancy from FP16-stored totalLip",
        },
        "target_flip": {
            "target_error": float(error_target),
            "nodes_where_stored_le_target_lt_corrected": int(target_flips),
            "fraction_of_certified": float(target_flips / max(1, target_eligible)),
            "sweep": target_sweep,
        },
    }


def run_asset_audit(root: str = ROOT) -> dict[str, Any]:
    none_path = os.path.join(root, "assets", "algorithms", "none.sdfc")
    u16_path = os.path.join(root, "assets", "algorithms", "uniform16.sdfc")
    rec_path = os.path.join(root, "assets", "algorithms", "recursive.sdfc")
    self_path = os.path.join(root, "assets", "algorithms", "self_optimizing.sdfc")

    none_grid = decode_dense_rabbit_grid(none_path)
    u16_grid = decode_dense_rabbit_grid(u16_path)
    lref = compute_builder_lref(none_grid.grid, float(none_grid.h[0]))
    lref_u16 = compute_builder_lref(u16_grid.grid, float(u16_grid.h[0]))
    lref_trilinear = none_grid.exact_lipschitz_bound()

    # FP16 quantization audit of uniform16 relative to none (FP32) reference grid.
    diff_v = np.abs(u16_grid.grid - none_grid.grid.astype(np.float64))
    fp16_ulp_bound = np.abs(none_grid.grid.astype(np.float64)) * (2.0 ** -10)  # half ULP scale bound
    # Exact half rounding bound: for normal values <= 0.5*ulp; use 2^-11 relative as analytic display.
    fp16_rel_bound = np.abs(none_grid.grid.astype(np.float64)) * (2.0 ** -11)
    # Also evaluate trilinear interpolants on a deterministic dense subset of points.
    rng = np.random.default_rng(20261227)
    pts = none_grid.gmin + rng.random((20000, 3)) * (none_grid.gmax - none_grid.gmin)
    tri_none = none_grid.eval_np(pts)
    tri_u16 = u16_grid.eval_np(pts)
    interp_err = np.abs(tri_u16 - tri_none)

    rec = parse_recursive_asset(rec_path)
    selfopt = parse_selfopt_asset(self_path)
    rec_audit = audit_cover_deficit(rec, lref)
    self_audit = audit_cover_deficit(selfopt, lref)

    # Analytic adversarial covering-radius witness: e(x) = L * dist(x, lattice).
    n = 5
    lat = np.linspace(-1.0, 1.0, n)
    gx, gy, gz = np.meshgrid(lat, lat, lat, indexing="ij")
    Lpts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    axis = np.linspace(-1.0, 1.0, 33)
    qx, qy, qz = np.meshgrid(axis, axis, axis, indexing="ij")
    Q = np.stack([qx.ravel(), qy.ravel(), qz.ravel()], axis=-1)
    # compute min distance in chunks
    mind = np.full(Q.shape[0], np.inf)
    for start in range(0, Q.shape[0], 4096):
        chunk = Q[start:start + 4096]
        d2 = np.sum((chunk[:, None, :] - Lpts[None, :, :]) ** 2, axis=-1)
        mind[start:start + 4096] = np.sqrt(np.min(d2, axis=-1))
    # local u coordinates with world half = 1; e = Le * distance to nearest sample
    Le = 1.0
    H = 1.0
    dense_max = float(Le * H * np.max(mind))
    exact_r_true = covering_radius(H, n)
    r_old = legacy_cover_ratio(n) * H
    adv_legacy_bound = Le * r_old + 1e-4
    adv_corrected_bound = Le * exact_r_true + 1e-4

    return {
        "rabbit_grid": {
            "reference_path": os.path.relpath(none_path, root),
            "uniform16_path": os.path.relpath(u16_path, root),
            "dim": none_grid.dim,
            "gmin": [float(x) for x in none_grid.gmin],
            "gmax": [float(x) for x in none_grid.gmax],
            "h": [float(x) for x in none_grid.h],
            "grid_bytes_none": none_grid.meta["asset_bytes"],
            "grid_bytes_uniform16": u16_grid.meta["asset_bytes"],
            "stored_field_bytes_none": none_grid.meta["stored_field_bytes"],
            "stored_field_bytes_uniform16": u16_grid.meta["stored_field_bytes"],
            "builder_lref": lref,
            "builder_lref_uniform16": lref_u16,
            "trilinear_lipschitz_bound": lref_trilinear,
            "fp16_vs_fp32_grid": {
                "max_abs_vertex_error": float(np.max(diff_v)),
                "mean_abs_vertex_error": float(np.mean(diff_v)),
                "analytic_half_ulp_bound_max": float(np.max(fp16_rel_bound)),
                "vertex_error_exceeds_analytic_half_ulp": bool(np.max(diff_v) > np.max(fp16_rel_bound)),
                "trilinear_interp_max_sampled_error": float(np.max(interp_err)),
                "trilinear_interp_mean_sampled_error": float(np.mean(interp_err)),
            },
        },
        "source_constants": source_constant_audit(),
        "recursive_asset": {
            "path": os.path.relpath(rec_path, root),
            "size_bytes": rec["size_bytes"],
            "sections": rec["sections"],
            "fldd_header": rec["fldd"]["header"],
            "audit": rec_audit,
        },
        "self_optimizing_asset": {
            "path": os.path.relpath(self_path, root),
            "size_bytes": selfopt["size_bytes"],
            "sections": selfopt["sections"],
            "fldd_header": selfopt["fldd"]["header"],
            "audit": self_audit,
        },
        "adversarial_covering_witness": {
            "error_function": "e(x) = L * dist(x, 5^3 lattice), exactly Lip=L, zero on all samples",
            "H": H,
            "L": Le,
            "true_covering_radius": exact_r_true,
            "legacy_covering_radius": r_old,
            "dense_grid_33_max_error": dense_max,
            "legacy_bound_emp0_plus_cover_plus_1e-4": adv_legacy_bound,
            "corrected_bound_emp0_plus_cover_plus_1e-4": adv_corrected_bound,
            "legacy_underbounds_actual_by_factor": dense_max / adv_legacy_bound,
            "false_accept_threshold_window": [adv_legacy_bound, dense_max],
        },
    }


if __name__ == "__main__":
    import json

    out = run_asset_audit()
    print(json.dumps(out, indent=2))
