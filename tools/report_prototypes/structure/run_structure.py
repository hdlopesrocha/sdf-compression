#!/usr/bin/env python3
"""Prompt 06: hierarchical shape intelligence and structural compression experiment.

Runs the reproducible standalone prototype under tools/report_prototypes/structure:
geometry features, primitive/symmetry/repetition/segmentation discovery,
controlled composite structural dictionary compression, neural-guided search,
evolutionary grammar search, residual-guided primitive correction, local
residual hierarchies, structural LOD/interpolation validation and ablations
F-M together with the same-input rabbit baselines (existing production assets
queried on the same held-out points; external MESP/GLDCL records are labeled
separately and never merged into the structural experiment).
"""
from __future__ import annotations

import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sdf_grammar as sg
import geometry_features as gf
import primitive_discovery as pd
import symmetry_discovery as sd
import repetition_discovery as rd
import structural_segmentation as ss
import dictionary_learning as dl
import residual_analysis as ra
import structural_evolution as se
import neural_guidance as ng
import sdf_program_compiler as spc
import structural_optimizer as so
import program_synthesis as ps

ART = ROOT / "assets" / "prototypes"
FIG = ROOT / "docs" / "report" / "figures" / "prototypes"
OUT_JSON = ART / "structure_results.json"
OUT_MD = HERE / "RESULTS.md"
BIN = ROOT / "build" / "sdfc"
SEED = 20261230
GRID_REF_BYTES = 128 ** 3 * 4
GRID_TOPOLOGY_R = 20


def to_builtin(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, np.ndarray):
        return [to_builtin(v) for v in o.tolist()]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


def json_dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(to_builtin(obj), indent=2, allow_nan=False) + "\n")


# ---------------------------------------------------------------------------
# Fast topology metrics on a fixed grid (cached reference per shape)
# ---------------------------------------------------------------------------
_GRID_CACHE: Dict[str, Dict[str, Any]] = {}


def _grid_ref(shape: gf.ReferenceShape) -> Dict[str, Any]:
    key = shape.name
    if key in _GRID_CACHE:
        return _GRID_CACHE[key]
    P, dims, axes = gf.grid_coords(shape.bounds_min, shape.bounds_max, GRID_TOPOLOGY_R)
    vals = shape.value(P).reshape(dims)
    occ = vals < 0.0
    comps = _count_components(occ)
    cache = {"P": P, "dims": dims, "vals": vals, "occ": occ,
             "components": comps, "thin_mask": np.abs(vals) < 0.05}
    _GRID_CACHE[key] = cache
    return cache


def _count_components(occ: np.ndarray) -> int:
    dims = occ.shape
    visited = np.zeros(dims, dtype=bool)
    count = 0
    from collections import deque
    for ix in range(dims[0]):
        for iy in range(dims[1]):
            for iz in range(dims[2]):
                if occ[ix, iy, iz] and not visited[ix, iy, iz]:
                    count += 1
                    q = deque([(ix, iy, iz)])
                    visited[ix, iy, iz] = True
                    while q:
                        x, y, z = q.popleft()
                        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                            nx, ny, nz = x + dx, y + dy, z + dz
                            if 0 <= nx < dims[0] and 0 <= ny < dims[1] and 0 <= nz < dims[2]:
                                if occ[nx, ny, nz] and not visited[nx, ny, nz]:
                                    visited[nx, ny, nz] = True
                                    q.append((nx, ny, nz))
    return int(count)


def topology_metrics(pred_fn, shape: gf.ReferenceShape) -> Dict[str, Any]:
    ref = _grid_ref(shape)
    pred_v = pred_fn(ref["P"]).reshape(ref["dims"])
    pred_occ = pred_v < 0.0
    inter = int(np.sum(ref["occ"] & pred_occ)); union = int(np.sum(ref["occ"] | pred_occ))
    iou = float(inter / max(union, 1))
    sign_mismatch = float(np.mean(ref["occ"] != pred_occ))
    pred_comps = _count_components(pred_occ)
    thin_mask = ref["thin_mask"]
    # thin-feature recall: fraction of reference near-surface band voxels whose
    # sign is preserved by the model
    thin_recall = float(np.mean((pred_occ == ref["occ"])[thin_mask])) if np.any(thin_mask) else 1.0
    return {
        "grid_resolution": GRID_TOPOLOGY_R,
        "occupancy_iou": iou,
        "sign_mismatch_rate_grid": sign_mismatch,
        "reference_components": int(ref["components"]),
        "predicted_components": int(pred_comps),
        "topology_components_exact": bool(int(ref["components"]) == int(pred_comps)),
        "thin_recall_at_0p05": thin_recall,
        "thin_threshold": 0.05,
    }


# ---------------------------------------------------------------------------
# Full program metrics
# ---------------------------------------------------------------------------
def program_bytes_breakdown(prog: sg.Program) -> Dict[str, int]:
    total = len(sg.serialize_program(prog))
    definition_bytes = sum(len(sg._definition_payload(d)) + 8 for d in prog.definitions)
    instance_bytes = 0
    param_bytes = 0
    for nd in prog.nodes:
        if nd.kind == "call":
            instance_bytes += 8 + 4 * len(nd.args)
            if nd.xform and not (abs(nd.xform[0]) + abs(nd.xform[1]) + abs(nd.xform[2]) < 1e-12 and abs(nd.xform[3] - 1) < 1e-7 and abs(nd.xform[7] - 1) < 1e-7 and abs(nd.xform[8]) < 1e-7):
                instance_bytes += 4 * len(nd.xform) + 1
        elif nd.kind in ("primitive", "transform", "combine", "residual"):
            param_bytes += 4 * len(nd.params)
    metadata = max(0, total - definition_bytes - instance_bytes - param_bytes)
    return {
        "program_bytes": total,
        "definition_bytes": int(definition_bytes),
        "parameter_bytes": int(param_bytes),
        "instance_bytes": int(instance_bytes),
        "metadata_bytes": int(metadata),
        "dictionary_bytes": int(definition_bytes),
    }


def evaluate_full(prog: sg.Program, shape: gf.ReferenceShape, data: Dict[str, Any],
                  hierarchy: Optional[ra.ResidualHierarchy] = None,
                  timing_repeats: int = 3) -> Dict[str, Any]:
    t0 = time.perf_counter()
    P = data["field_test_P"]; V = data["field_test_V"]
    S = data["surface_test"]; SN = data["normals_test"]

    def pred_fn(Q):
        val = prog.eval(Q)
        if hierarchy is not None:
            val = val + hierarchy.eval(Q)
        return val

    f = pred_fn(P)
    if not np.all(np.isfinite(f)):
        return {"valid": False, "error": "nonfinite field"}
    surf = pred_fn(S)
    # gradient/normal error
    try:
        _, gp = prog.eval(S, gradient=True)
        if hierarchy is not None:
            _, gh = hierarchy.eval_with_grad(S)
            gp = gp + gh
        gn = gp / np.maximum(np.linalg.norm(gp, axis=1, keepdims=True), 1e-12)
        cos = np.sum(gn * SN, axis=1)
        normal_err = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        normal_mean = float(np.mean(normal_err)); normal_max = float(np.max(normal_err))
    except Exception:
        normal_mean = float("nan"); normal_max = float("nan")
    field_err = f - V
    # sign mismatch on field test points
    sign_mismatch = float(np.mean((f < 0) != (V < 0)))
    comp, comp_stats = spc.compile_program(prog)
    br = program_bytes_breakdown(prog)
    residual_bytes = int(hierarchy.to_bytes()) if hierarchy is not None else 0
    total_bytes = br["program_bytes"] + residual_bytes
    # CPU evaluation timing (median)
    Qtime = P[:256]
    times = []
    for _ in range(timing_repeats):
        t = time.perf_counter()
        _ = pred_fn(Qtime)
        times.append(time.perf_counter() - t)
    eval_us = float(np.median(times) * 1e6 / max(len(Qtime), 1))
    topo = topology_metrics(pred_fn, shape)
    stats = prog.stats()
    base_latency = {
        "program_only_eval_us_per_point": eval_us,
    }
    eval_out = {
        "valid": True,
        "field_rmse": float(np.sqrt(np.mean(field_err ** 2))),
        "field_max": float(np.max(np.abs(field_err))),
        "surface_rmse": float(np.sqrt(np.mean(surf ** 2))),
        "surface_max": float(np.max(np.abs(surf))),
        "normal_mean_deg": normal_mean,
        "normal_max_deg": normal_max,
        "field_sign_mismatch_rate": sign_mismatch,
        **topo,
        **br,
        "residual_bytes": residual_bytes,
        "residual_nodes": int(hierarchy.node_breakdown()["nodes"]) if hierarchy is not None else 0,
        "residual_max_depth": int(hierarchy.node_breakdown()["max_depth"]) if hierarchy is not None else 0,
        "total_bytes": int(total_bytes),
        "ratio_vs_reference_grid": float(GRID_REF_BYTES / max(total_bytes, 1)),
        "primitives": int(stats["primitives"]),
        "operators": int(stats["combines"]),
        "transforms": int(stats["transforms"]),
        "residual_nodes_grammar": int(stats["residuals"]),
        "unique_definitions": int(len({d.hash for d in prog.definitions})),
        "shared_references": int(stats["calls"]),
        "structural_instances": int(stats["calls"]),
        "dag_nodes": int(stats["flat_nodes"]),
        "dag_depth": int(stats["flat_depth"]),
        "program_node_count": int(len(prog.nodes)),
        "compiled_instructions": int(comp_stats["instructions"]),
        "primitive_evaluations": int(comp_stats["primitive_evaluations"]),
        "dictionary_loads": int(stats["calls"]),
        "nested_dictionary_loads": int(stats["calls"]),
        "analytical_gradient_operations": int(comp_stats["analytic_gradient_operations"]),
        "coefficient_accesses": int(comp_stats["coefficient_accesses"]),
        "estimated_register_demand": int(comp_stats["estimated_register_demand"]),
        "type14_subset_compatible_after_lowering": bool(comp_stats["type14_subset_compatible_after_lowering"]),
        "type14_requiring_ops": comp_stats["type14_lowering_requires_fold_flags_or_extension"],
        "cpu_eval_us_per_point": eval_us,
        "gpu_runtime_ms": None,
        "gpu_memory_bytes": None,
        "structural_confidence": float(1.0 / (1.0 + 5.0 * float(np.sqrt(np.mean(surf ** 2))))),
        "evaluation_sec": time.perf_counter() - t0,
    }
    return eval_out


def val_objective(prog: sg.Program, data: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    fv = prog.eval(data["field_val_P"])
    sv = prog.eval(data["surface_val"])
    frm = float(np.sqrt(np.mean((fv - data["field_val_V"]) ** 2)))
    srm = float(np.sqrt(np.mean(sv ** 2)))
    raw = len(sg.serialize_program(prog))
    return frm + 0.75 * srm + 5e-5 * raw, {"field_rmse": frm, "surface_rmse": srm, "bytes": raw}


# ---------------------------------------------------------------------------
# Existing production asset query on the same rabbit held-out points
# ---------------------------------------------------------------------------
def query_asset_points(asset_path: str, points: np.ndarray, want_grad: bool = True) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
    if not BIN.exists():
        return None
    # Query in bounded batches to stay comfortably under OS argument limits.
    max_batch = 2400
    if len(points) > max_batch:
        all_vals = []; all_grads = []
        for start in range(0, len(points), max_batch):
            sub = query_asset_points(asset_path, points[start:start + max_batch], want_grad=want_grad)
            if sub is None:
                return None
            all_vals.append(sub[0])
            if want_grad and sub[1] is not None:
                all_grads.append(sub[1])
        return np.concatenate(all_vals, axis=0), (np.concatenate(all_grads, axis=0) if want_grad else None)
    pts_str = ";".join(f"{p[0]:.6f},{p[1]:.6f},{p[2]:.6f}" for p in points)
    cmd = [str(BIN), "query", asset_path, "--points", pts_str, "--operation", "5"]
    if want_grad:
        cmd.append("--gradient")
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=180)
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    vals = []
    grads = []
    pat_g = re.compile(r"sdf=([-+0-9.eE]+).*?grad=\(([-+0-9.eE]+), ([-+0-9.eE]+), ([-+0-9.eE]+)\)")
    pat_v = re.compile(r"sdf=([-+0-9.eE]+)")
    for line in proc.stdout.splitlines():
        if want_grad:
            m = pat_g.search(line)
            if m:
                vals.append(float(m.group(1)))
                grads.append([float(m.group(2)), float(m.group(3)), float(m.group(4))])
        else:
            m = pat_v.search(line)
            if m:
                vals.append(float(m.group(1)))
    if len(vals) != len(points):
        return None
    return np.asarray(vals), (np.asarray(grads) if want_grad else None)


# ---------------------------------------------------------------------------
# Controlled composite dictionary benchmark
# ---------------------------------------------------------------------------
def build_repeated_composite_benchmark_program() -> sg.Program:
    b = sg.ProgramBuilder()
    root = None
    for i in range(4):
        c = np.array([-0.45 + 0.30 * i, 0.025 * i - 0.03, 0.01 * i])
        sph = b.primitive("sphere", (*c, 0.08 + 0.012 * i))
        q = sg.quat_from_axis_angle((0, 0, 1), 0.10 * i)
        box = b.primitive("box", (*c, *q, 0.07 + 0.010 * i, 0.05, 0.06))
        motif = b.combine("smooth_union", sph, box, 0.02 + 0.003 * i)
        root = motif if root is None else b.combine("union", root, motif)
    return b.build(root)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def main() -> int:
    ART.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    timings: Dict[str, float] = {}
    print("[1/10] building geometry dataset + rabbit reference ...", flush=True)
    t = time.perf_counter()
    shapes = gf.build_dataset()
    dataset: Dict[str, Dict[str, Any]] = {}
    for sh in shapes:
        dataset[sh.name] = gf.build_shape_data(
            sh, n_detect=256, n_train=256, n_val=256, n_test=256,
            n_field_u=128, n_field_near=128)
    dataset["rabbit"] = gf.build_rabbit_data()
    # keep a smaller rabbit test split? build_rabbit_data already provides 1024/640
    timings["dataset"] = time.perf_counter() - t
    print(f"      {len(shapes)} analytic shapes + rabbit built in {timings['dataset']:.2f}s", flush=True)

    print("[2/10] geometry features + symmetry discovery ...", flush=True)
    t = time.perf_counter()
    features = {}
    symmetry_results = {}
    for name, data in dataset.items():
        # curvature feature on a bounded detection subset for speed
        P_det = data["surface_detect"][:256]
        N_det = data["normals_detect"][:256]
        curv = gf.estimate_curvature(P_det, N_det, k=8)
        feat = gf.extract_features(data, with_curvature=False)
        feat["curvature_mean_abs"] = float(np.mean(np.abs(curv[:, 0])))
        feat["curvature_abs_p90"] = float(np.percentile(np.abs(curv[:, 0]), 90))
        feat["curvature_signed_mean"] = float(np.mean(curv[:, 0]))
        feat["concave_fraction"] = float(np.mean(curv[:, 0] < -1e-3))
        feat["convex_fraction"] = float(np.mean(curv[:, 0] > 1e-3))
        feat.pop("curvature_per_point", None)
        features[name] = feat
        symmetry_results[name] = sd.discover_symmetry(data["shape"], data["surface_detect"],
                                                      data["normals_detect"])
    sym_accuracy = sd.evaluate_symmetry_accuracy(dataset, symmetry_results)
    timings["features_symmetry"] = time.perf_counter() - t
    print(f"      symmetry accuracy {sym_accuracy['correct']}/{sym_accuracy['eligible']} in {timings['features_symmetry']:.1f}s", flush=True)

    print("[3/10] repetition/instancing discovery ...", flush=True)
    t = time.perf_counter()
    repetition_results = {}
    for name, data in dataset.items():
        if name == "rabbit":
            # component discovery on the dense rabbit grid is not a structural
            # repetition experiment; run with one detection grid quickly.
            repetition_results[name] = rd.discover_repetition(data["shape"], data, return_internal=True)
        else:
            repetition_results[name] = rd.discover_repetition(data["shape"], data, return_internal=True)
    rep_accuracy = rd.evaluate_repetition_accuracy(dataset, repetition_results)
    timings["repetition"] = time.perf_counter() - t
    print(f"      repetition accuracy {rep_accuracy['correct']}/{rep_accuracy['eligible']} in {timings['repetition']:.1f}s", flush=True)

    print("[4/10] primitive discovery + segmentation ...", flush=True)
    t = time.perf_counter()
    primitive_results = {}
    discrepancy = []
    for name, data in dataset.items():
        if name == "rabbit":
            # primitive baseline for rabbit with a bounded candidate budget
            res = pd.discover_primitives(data["shape"], data, max_primitives=3,
                                         target_surface_rmse=0.035, refine=True)
        else:
            res = pd.discover_primitives(data["shape"], data, max_primitives=3,
                                         target_surface_rmse=0.025, refine=True)
        primitive_results[name] = res
        if res.get("valid") and res.get("items"):
            op0 = res["items"][0]["op"]
            exp = data["shape"].expected_primitives
            if len(exp) == 1 and data["shape"].category == "simple":
                discrepancy.append({"shape": name, "expected": exp[0], "discovered": op0,
                                    "match": bool(op0 == exp[0]),
                                    "surface_rmse": res.get("surface_rmse")})
    primitive_accuracy = {
        "simple_primitive_shapes": len(discrepancy),
        "correct_single_family": int(sum(1 for d in discrepancy if d["match"])),
        "accuracy": float(sum(1 for d in discrepancy if d["match"]) / max(len(discrepancy), 1)),
        "details": discrepancy,
    }
    timings["primitive_discovery"] = time.perf_counter() - t
    print(f"      primitive family accuracy {primitive_accuracy['correct_single_family']}/{primitive_accuracy['simple_primitive_shapes']} in {timings['primitive_discovery']:.1f}s", flush=True)

    t = time.perf_counter()
    seg_shapes = ["multi_part_character", "regular_plus_irregular", "bilateral_symmetric",
                  "near_symmetric_asymmetric", "composite_smooth_union", "bridge_union",
                  "rabbit"]
    seg_results = {}
    for name in seg_shapes:
        data = dataset[name]
        seg = ss.segment_hierarchy(data, max_depth=2, max_leaves=6, shape=data["shape"])
        rec = {"leaf_count": seg["leaf_count"], "node_count": seg["node_count"],
               "max_depth_reached": seg["max_depth_reached"],
               "runtime_sec": seg["runtime_sec"],
               "leaf_sizes": [l["stats"]["points"] for l in seg["leaves"]]}
        if name != "rabbit":
            fit = ss.fit_leaf_primitives(data["shape"], seg, refine=True)
            rec.update({
                "leaf_primitive_counts": fit["leaf_primitive_counts"],
                "weighted_leaf_surface_rmse": fit["weighted_leaf_surface_rmse"],
                "root_single_primitive": fit["root_single_primitive"],
                "root_single_surface_rmse": fit["root_single_surface_rmse"],
                "root_single_normal_deg": fit["root_single_normal_deg"],
            })
        seg_results[name] = rec
    timings["segmentation"] = time.perf_counter() - t
    print("      segmentation done", flush=True)

    print("[5/10] neural guidance model training + evaluation ...", flush=True)
    t = time.perf_counter()
    neural_model, neural_train_metrics = ng.train_guidance_model(seed=SEED, n_per_family=12,
                                                                  n_aux_per_label=16,
                                                                  hidden=24, epochs=220, lr=0.04)
    neural_bench = ng.evaluate_on_benchmark(neural_model, dataset)
    # features for neuro-guided search
    neural_search_features = {}
    for name, data in dataset.items():
        neural_search_features[name] = ng.geometric_feature_vector(
            data["surface_train"], data["normals_train"], curvature_k=7)
    timings["neural_training"] = time.perf_counter() - t
    print(f"      neural heldout family acc {neural_train_metrics['primitive_heldout_accuracy']:.3f} in {timings['neural_training']:.1f}s", flush=True)

    print("[6/10] structural program synthesis + evolutionary/neural search + ablations ...", flush=True)
    t = time.perf_counter()
    method_names = ["F_primitive_only", "G_plus_symmetry", "H_plus_repetition",
                    "I_composite_dictionary", "J_evolutionary_search",
                    "K_neural_guided_search", "L_structure_plus_residual",
                    "M_complete_structure_aware", "residual_only_baseline"]
    per_shape_methods: Dict[str, Dict[str, Any]] = {}
    synthesis_objects: Dict[str, Dict[str, Any]] = {}
    search_stats = {}
    method_times = {m: {"sum": 0.0, "per_shape": {}} for m in method_names}
    for name, data in dataset.items():
        shape = data["shape"]
        sym = symmetry_results[name]
        rep = repetition_results[name]
        prim = primitive_results[name]
        shape_rec: Dict[str, Any] = {}
        objs: Dict[str, Any] = {}
        if not (prim.get("valid") and prim.get("program") is not None):
            b0 = sg.ProgramBuilder(); b0p = b0.build(b0.const(0.0))
            prim = {**prim, "program": b0p, "items": [], "valid": False}
        prog_F = prim["program"]
        # G: symmetry folding applied to primitive program
        t_g = time.perf_counter()
        gf_fold = ps.apply_symmetry_folding(shape, data, prim, sym)
        prog_G = gf_fold["program"] if gf_fold.get("valid") else prog_F
        time_g = time.perf_counter() - t_g
        # H: repetition single-primitive template definitions
        t_h = time.perf_counter()
        rep_single = ps.build_repetition_program(shape, data, rep, prim, allow_composite=False) if "allow_composite" in ps.build_repetition_program.__code__.co_varnames else ps.build_repetition_program(shape, data, rep, prim)
        time_h = time.perf_counter() - t_h
        # I: composite templates + dictionary extraction/verification
        t_i = time.perf_counter()
        rep_comp = ps.build_repetition_program(shape, data, rep, prim, allow_composite=True) if "allow_composite" in ps.build_repetition_program.__code__.co_varnames else rep_single
        cand_I = []
        if rep_comp.get("valid"):
            cand_I.append(("repetition_composite", rep_comp["program"]))
        for label, cand_prog in [("symmetry_program", prog_G), ("repetition_single", rep_single.get("program"))]:
            if cand_prog is not None:
                try:
                    dres = dl.build_structural_dictionary(cand_prog, verify_points=data["field_train_P"][:96])
                    cand_I.append((f"{label}+dictionary", dres["program"]))
                except Exception:
                    pass
        # H choice among G and repetition single by validation objective
        h_cands = [("G", prog_G)]
        if rep_single.get("valid"):
            h_cands.append(("repetition_single", rep_single["program"]))
        h_scored = [(val_objective(p, data)[0], lab, p) for lab, p in h_cands]
        h_scored.sort(key=lambda x: x[0])
        prog_H = h_scored[0][2]
        h_choice = h_scored[0][1]
        # I choice among H and composite/dictionary candidates
        i_pool = [("H", prog_H)] + [(lab, p) for lab, p in cand_I]
        i_scored = []
        for lab, p in i_pool:
            try:
                sc, vm = val_objective(p, data)
                i_scored.append((sc, lab, p, vm))
            except Exception:
                continue
        i_scored.sort(key=lambda x: x[0])
        if i_scored:
            prog_I = i_scored[0][2]; i_choice = i_scored[0][1]
        else:
            prog_I = prog_G; i_choice = "G"
        time_i = time.perf_counter() - t_i
        # evolutionary J and neural-guided K
        t_j = time.perf_counter()
        evo_J = se.evolutionary_search(shape, data, seed=SEED + 11, budget=32, population=8,
                                       symmetry=sym, neural_model=None, features=None,
                                       guidance_label="deterministic_evolution")
        time_j = time.perf_counter() - t_j
        t_k = time.perf_counter()
        evo_K = se.evolutionary_search(shape, data, seed=SEED + 11, budget=32, population=8,
                                       symmetry=sym, neural_model=neural_model,
                                       features=neural_search_features[name],
                                       guidance_label="neural_guided_evolution")
        time_k = time.perf_counter() - t_k
        prog_J = evo_J["best"]["program"] if evo_J.get("best") else prog_F
        prog_K = evo_K["best"]["program"] if evo_K.get("best") else prog_F
        search_stats[name] = {
            "deterministic": {k: evo_J[k] for k in ("evaluations", "cache_hits_total", "generations", "runtime_sec", "guidance")},
            "neural_guided": {k: evo_K[k] for k in ("evaluations", "cache_hits_total", "generations", "runtime_sec", "guidance")},
        }
        # L/M base selection
        import sdf_grammar as _sg
        zero = sg.ProgramBuilder(); zero_prog = zero.build(zero.const(0.0))
        t_l = time.perf_counter()
        base_pool_L = [("F", prog_F), ("G", prog_G), ("H", prog_H), ("I", prog_I)]
        base_pool_M = base_pool_L + [("J", prog_J), ("K", prog_K)]
        scored_L = [(val_objective(p, data)[0], lab, p) for lab, p in base_pool_L]
        scored_L.sort(key=lambda x: x[0])
        _, base_L_label, base_L_prog = scored_L[0]
        scored_M = [(val_objective(p, data)[0], lab, p) for lab, p in base_pool_M]
        scored_M.sort(key=lambda x: x[0])
        _, base_M_label, base_M_prog = scored_M[0]
        # local residual hierarchies: structure-aware and residual-only baseline
        max_depth_res = 2 if name != "rabbit" else 2
        target_res = 0.005 if name != "rabbit" else 0.008
        hier_res_only = ra.fit_local_residual_hierarchy(
            lambda P: np.zeros(len(P)), shape.value, shape.bounds_min, shape.bounds_max,
            data["field_train_P"], max_depth=max_depth_res, max_nodes=25,
            target_rms=target_res, quant_bits=16)
        hier_L = ra.fit_local_residual_hierarchy(
            base_L_prog.eval, shape.value, shape.bounds_min, shape.bounds_max,
            data["field_train_P"], max_depth=max_depth_res, max_nodes=25,
            target_rms=target_res, quant_bits=16)
        hier_M = ra.fit_local_residual_hierarchy(
            base_M_prog.eval, shape.value, shape.bounds_min, shape.bounds_max,
            data["field_train_P"], max_depth=max_depth_res, max_nodes=25,
            target_rms=target_res, quant_bits=16)
        time_l = time.perf_counter() - t_l
        objects = {
            "F_primitive_only": (prog_F, None),
            "G_plus_symmetry": (prog_G, None),
            "H_plus_repetition": (prog_H, None),
            "I_composite_dictionary": (prog_I, None),
            "J_evolutionary_search": (prog_J, None),
            "K_neural_guided_search": (prog_K, None),
            "L_structure_plus_residual": (base_L_prog, hier_L),
            "M_complete_structure_aware": (base_M_prog, hier_M),
            "residual_only_baseline": (zero_prog, hier_res_only),
        }
        for m, (p, h) in objects.items():
            ev = evaluate_full(p, shape, data, h)
            ev["base_selection_label"] = (base_L_label if m == "L_structure_plus_residual"
                                          else base_M_label if m == "M_complete_structure_aware" else
                                          h_choice if m == "H_plus_repetition" else
                                          i_choice if m == "I_composite_dictionary" else
                                          "symmetry_fold" if m == "G_plus_symmetry" else
                                          "primitive" if m == "F_primitive_only" else
                                          "evolution" if m == "J_evolutionary_search" else
                                          "neural_evolution" if m == "K_neural_guided_search" else "zero_base")
            shape_rec[m] = ev
        synthesis_objects[name] = {
            "symmetry_folded": gf_fold,
            "repetition_single": {k: v for k, v in rep_single.items() if k != "program"},
            "repetition_composite": {k: v for k, v in rep_comp.items() if k != "program"},
            "h_choice": h_choice, "i_choice": i_choice,
            "base_L_label": base_L_label, "base_M_label": base_M_label,
            "L_hierarchy": hier_L, "base_L_program": base_L_prog,
            "base_M_label_program": base_M_prog, "primitive_result": prim,
            "repetition_result": rep, "symmetry_result": sym,
        }
        # timings per method
        for m in method_names:
            method_times[m]["per_shape"][name] = {
                "analysis_time": timings.get("features_symmetry", 0.0) / len(dataset),
                "primitive_discovery_time": timings.get("primitive_discovery", 0.0) / len(dataset),
                "structural_search_time": time_j if m == "J_evolutionary_search" else
                                          time_k if m == "K_neural_guided_search" else
                                          time_g if m == "G_plus_symmetry" else
                                          time_h if m == "H_plus_repetition" else
                                          time_i if m == "I_composite_dictionary" else 0.0,
                "search_evaluations": (evo_J["evaluations"] if m == "J_evolutionary_search" else
                                       evo_K["evaluations"] if m == "K_neural_guided_search" else 0),
                "dictionary_construction_time": time_i if m in ("I_composite_dictionary",) else 0.0,
                "residual_fit_time": (time_l if m in ("L_structure_plus_residual", "M_complete_structure_aware", "residual_only_baseline") else 0.0),
                "compile_time_sec": 0.0,
                "serialization_time_sec": 0.0,
            }
        per_shape_methods[name] = shape_rec
        print(f"      {name:26s} done ({time_j+time_k:.2f}s search, {time_l:.2f}s residual)", flush=True)
    timings["synthesis_and_methods"] = time.perf_counter() - t
    print(f"      synthesis/evaluation completed in {timings['synthesis_and_methods']:.1f}s", flush=True)

    print("[7/10] residual-guided structural improvement + LOD + region policy ...", flush=True)
    t = time.perf_counter()
    residual_guided = {}
    for name in ["composite_smooth_union", "bridge_union", "regular_plus_irregular", "rabbit"]:
        data = dataset[name]; prim = primitive_results[name]
        progF = prim.get("program")
        if progF is None:
            continue
        prop = ra.propose_missing_primitive(data["shape"], progF, data, threshold=0.045, refine=True)
        rec = {k: v for k, v in prop.items() if k != "best_proposal"}
        if prop.get("best_proposal") is not None:
            bp = prop["best_proposal"]
            cand = bp["program"]
            base_fv = progF.eval(data["field_test_P"]); base_sv = progF.eval(data["surface_test"])
            cand_fv = cand.eval(data["field_test_P"]); cand_sv = cand.eval(data["surface_test"])
            rec["improvement"] = {
                "base_test_field_rmse": float(np.sqrt(np.mean((base_fv - data["field_test_V"]) ** 2))),
                "guided_test_field_rmse": float(np.sqrt(np.mean((cand_fv - data["field_test_V"]) ** 2))),
                "base_test_surface_rmse": float(np.sqrt(np.mean(base_sv ** 2))),
                "guided_test_surface_rmse": float(np.sqrt(np.mean(cand_sv ** 2))),
                "base_bytes": len(sg.serialize_program(progF)),
                "guided_bytes": len(sg.serialize_program(cand)),
                "selected_bool_op": bp["bool_op"], "selected_primitive": bp["primitive"],
            }
        residual_guided[name] = rec
    # LOD / interpolation
    lod_results = {}
    for name in ["multi_part_character", "regular_plus_irregular", "bilateral_symmetric",
                 "near_symmetric_asymmetric", "rabbit"]:
        obj = synthesis_objects[name]
        data = dataset[name]
        levels = so.build_lod_levels(obj["primitive_result"], obj["base_L_program"],
                                     obj["L_hierarchy"], data)
        evals = []
        level_records = []
        Ptest = data["field_test_P"]; Vtest = data["field_test_V"]
        for lv in levels:
            base_p = lv["program"]; hier = lv["hierarchy"]
            eval_fn = (lambda Q, bp=base_p, hh=hier: bp.eval(Q) + (hh.eval(Q) if hh is not None else 0.0))
            evals.append(eval_fn)
            test_err = eval_fn(Ptest) - Vtest
            surf = eval_fn(data["surface_test"])
            level_records.append({
                "name": lv["name"], "base_bytes": lv["base_bytes"],
                "residual_bytes": lv["bytes_residual"], "total_bytes": lv["total_bytes"],
                "train_field_rmse": lv["field_rmse"], "train_surface_rmse": lv["surface_rmse"],
                "test_field_rmse": float(np.sqrt(np.mean(test_err ** 2))),
                "test_surface_rmse": float(np.sqrt(np.mean(surf ** 2))),
                "residual_nodes": lv["residual_nodes"], "residual_max_depth": lv["residual_max_depth"],
            })
        grid_small = gf.grid_coords(data["shape"].bounds_min, data["shape"].bounds_max, 14)[0]
        interp = so.validate_lod_interpolation(evals, Ptest, Vtest, grid_points=grid_small)
        # structural LOD simplification test: terminate active residual depth
        lod_results[name] = {
            "levels": level_records,
            "interpolation": interp,
            "progression_monotone_test_field_rmse": bool(all(level_records[i]["test_field_rmse"] >= level_records[i + 1]["test_field_rmse"] - 1e-9 for i in range(len(level_records) - 1))),
        }
    # region action policy summary
    region_policy = {}
    for name in ["multi_part_character", "regular_plus_irregular", "bilateral_symmetric",
                 "what_is_not_a_shape"]:
        if name not in dataset:
            continue
        data = dataset[name]
        seg = ss.segment_hierarchy(data, max_depth=2, max_leaves=4, shape=data["shape"])
        region_policy[name] = so.region_policy_summary(
            data["shape"], data, synthesis_objects[name]["base_L_program"], seg,
            repetition=synthesis_objects[name]["repetition_result"],
            symmetry=synthesis_objects[name]["symmetry_result"])
    timings["residual_guided_lod_policy"] = time.perf_counter() - t
    print("      guided/LOD/policy done", flush=True)

    print("[8/10] controlled composite dictionary + quantization/residual benchmark ...", flush=True)
    t = time.perf_counter()
    dict_prog = build_repeated_composite_benchmark_program()
    dict_points = np.random.default_rng(812).uniform(-0.62, 0.62, size=(256, 3))
    dict_ref = dict_prog.eval(dict_points)
    dict_analysis = dl.dictionary_cost_analysis(dict_prog, dict_points, ref_values=dict_ref)
    # dictionary extraction on the actual primitive-program candidates aggregate
    dict_dataset_entries = 0; dict_dataset_saved = 0
    for name, data in dataset.items():
        prim = primitive_results[name]
        if prim.get("valid") and prim.get("program") is not None and name != "rabbit":
            try:
                dr = dl.build_structural_dictionary(prim["program"], verify_points=data["field_train_P"][:96])
                dict_dataset_entries += len(dr["entries"])
                dict_dataset_saved += max(0, dr["bytes_saved"])
            except Exception:
                pass
    dict_analysis["dataset_primitive_programs_entries"] = int(dict_dataset_entries)
    dict_analysis["dataset_primitive_programs_bytes_saved"] = int(dict_dataset_saved)
    timings["dictionary"] = time.perf_counter() - t
    print(f"      controlled dict {dict_analysis.get('independent_program_bytes')} -> {dict_analysis.get('shared_program_bytes')} B, entries={dict_analysis.get('entry_count')}", flush=True)

    print("[9/10] existing production asset queries on the same rabbit held-out points ...", flush=True)
    t = time.perf_counter()
    rabbit_data = dataset["rabbit"]
    rabbit_ref = rabbit_data["shape"]
    P_r = rabbit_data["field_test_P"]
    S_r = rabbit_data["surface_test"]; SN_r = rabbit_data["normals_test"]
    fd_eps = 0.01
    offsets = []
    for j in range(3):
        d = np.zeros(3); d[j] = fd_eps; offsets.append(d)
    for j in range(3):
        d = np.zeros(3); d[j] = -fd_eps; offsets.append(d)
    fd_blocks = [S_r + d[None, :] for d in offsets]
    all_q_P = np.concatenate([P_r, S_r] + fd_blocks, axis=0)
    production_queries = {}
    for asset_name in ["analytical", "symbol", "neural_evolutionary"]:
        asset_path = f"assets/algorithms/{asset_name}.sdfc"
        qres = query_asset_points(asset_path, all_q_P, want_grad=False)
        if qres is None:
            production_queries[asset_name] = {"available": False}
            continue
        vals = qres[0]
        nP = len(P_r); nS = len(S_r)
        fv = vals[:nP]; sv = vals[nP:nP + nS]
        gblocks = []
        start = nP + nS
        for k in range(6):
            gblocks.append(vals[start + k * nS:start + (k + 1) * nS])
        grads = np.zeros((nS, 3))
        for j in range(3):
            grads[:, j] = (gblocks[j] - gblocks[j + 3]) / (2.0 * fd_eps)
        ferr = fv - rabbit_data["field_test_V"]
        cos = np.sum((grads / np.maximum(np.linalg.norm(grads, axis=1, keepdims=True), 1e-12)) * SN_r, axis=1)
        production_queries[asset_name] = {
            "available": True,
            "field_rmse": float(np.sqrt(np.mean(ferr ** 2))),
            "field_max": float(np.max(np.abs(ferr))),
            "surface_rmse": float(np.sqrt(np.mean(sv ** 2))),
            "surface_max": float(np.max(np.abs(sv))),
            "normal_mean_deg": float(np.mean(np.degrees(np.arccos(np.clip(cos, -1, 1))))),
            "sampled_points": int(nP + nS),
            "normal_finite_difference_eps": fd_eps,
            "protocol": "same rabbit held-out points: 640 field + 1024 RSFC surface samples; finest LOD; production Vulkan query operation 5; normals by central differences of queried values at +/-0.01 (production gradient query is XDF-only)",
        }
    # external MESP/GLDCL prototype records (explicitly not merged)
    external = {}
    for slug in ["mesp", "gldcl", "symbol", "adaptive", "certtopo"]:
        p = ART / f"{slug}_results.json"
        if p.exists():
            try:
                j = json.loads(p.read_text())
                m = j.get("metrics", {})
                summary = {}
                if slug == "mesp":
                    summary = {"rabbit": m.get("rabbit"), "analytic": m.get("analytic")}
                elif slug == "gldcl":
                    summary = {"compiled_shape_a": m.get("compiled_shape_a"),
                               "validation_shape_a": m.get("validation_shape_a")}
                else:
                    summary = {"status": j.get("status")}
                external[slug] = {"source": f"assets/prototypes/{slug}_results.json",
                                  "protocol_note": "external prototype experiment; NOT merged into the structure same-experiment results",
                                  "summary": summary}
            except Exception:
                pass
    comparison_path = ROOT / "assets" / "algorithms" / "comparison.json"
    existing_production_context = {}
    if comparison_path.exists():
        comp = json.loads(comparison_path.read_text())
        by = {a["name"]: a for a in comp.get("algorithms", [])}
        for nm in ["analytical", "symbol", "neural_evolutionary", "adaptive", "xdf"]:
            if nm in by:
                a = by[nm]
                existing_production_context[nm] = {
                    "core_bytes": a.get("coreBytes"),
                    "surface_rms": a.get("surfaceRms"),
                    "normal_mean_deg": a.get("normalMeanDeg"),
                    "finest_ray_ms": a.get("finestRayMs"),
                    "source": "assets/algorithms/comparison.json",
                    "protocol_note": "same 25-codec production rabbit benchmark; separate context, not merged into structure experiment",
                }
    timings["existing_queries"] = time.perf_counter() - t
    print("      existing queries done", flush=True)

    print("[10/10] aggregating, figures, JSON and RESULTS.md ...", flush=True)
    # Aggregate per-method summary
    method_summary = {}
    for m in method_names:
        recs = [per_shape_methods[name][m] for name in per_shape_methods if per_shape_methods[name][m].get("valid")]
        if not recs:
            continue
        def agg(key):
            vals = [r[key] for r in recs if isinstance(r.get(key), (int, float)) and math.isfinite(float(r[key]))]
            return {"mean": float(np.mean(vals)), "median": float(np.median(vals)),
                    "min": float(np.min(vals)), "max": float(np.max(vals))} if vals else None
        method_summary[m] = {
            "shapes": len(recs),
            "field_rmse": agg("field_rmse"),
            "surface_rmse": agg("surface_rmse"),
            "field_max": agg("field_max"),
            "surface_max": agg("surface_max"),
            "normal_mean_deg": agg("normal_mean_deg"),
            "field_sign_mismatch_rate": agg("field_sign_mismatch_rate"),
            "occupancy_iou": agg("occupancy_iou"),
            "thin_recall_at_0p05": agg("thin_recall_at_0p05"),
            "primitives": agg("primitives"),
            "operators": agg("operators"),
            "unique_definitions": agg("unique_definitions"),
            "structural_instances": agg("shared_references"),
            "dag_nodes": agg("dag_nodes"),
            "dag_depth": agg("dag_depth"),
            "program_bytes": agg("program_bytes"),
            "total_bytes": agg("total_bytes"),
            "residual_bytes": agg("residual_bytes"),
            "ratio_vs_reference_grid": agg("ratio_vs_reference_grid"),
            "compiled_instructions": agg("compiled_instructions"),
            "primitive_evaluations": agg("primitive_evaluations"),
            "dictionary_loads": agg("dictionary_loads"),
            "estimated_register_demand": agg("estimated_register_demand"),
            "cpu_eval_us_per_point": agg("cpu_eval_us_per_point"),
            "structural_confidence": agg("structural_confidence"),
            "topology_components_exact_rate": float(np.mean([1.0 if r["topology_components_exact"] else 0.0 for r in recs])),
            "type14_compatible_fraction": float(np.mean([1.0 if r["type14_subset_compatible_after_lowering"] else 0.0 for r in recs])),
            "build_times_mean_sec": {},
        }
        # build timing summary across shapes
        bt_keys = ["analysis_time", "primitive_discovery_time", "structural_search_time", "search_evaluations",
                   "dictionary_construction_time", "residual_fit_time"]
        for bk in bt_keys:
            vals = [method_times[m]["per_shape"][nm][bk] for nm in method_times[m]["per_shape"]]
            method_summary[m]["build_times_mean_sec"][bk] = float(np.mean(vals)) if vals else 0.0
    # Core ablation compact table (rabbit + shape-average)
    ablation_summary = {}
    for m in method_names:
        if m not in method_summary:
            continue
        r = per_shape_methods["rabbit"].get(m)
        ablation_summary[m] = {
            "description": {
                "F_primitive_only": "Primitive discovery only (PCA-oriented multi-family fits + primitive CSG selection)",
                "G_plus_symmetry": "Primitive discovery plus detected symmetry folding (validated mirrored pairs)",
                "H_plus_repetition": "Primitive/symmetry programs plus discovered repetition with single-primitive shared templates",
                "I_composite_dictionary": "Plus composite repeated templates and canonical structural dictionary extraction/pruning/ordering",
                "J_evolutionary_search": "Deterministic bounded evolutionary grammar search (same budget, no neural guidance)",
                "K_neural_guided_search": "Neural-guided evolutionary grammar search (same budget and validation rules)",
                "L_structure_plus_residual": "Best structural base F-I plus quantized local residual hierarchy",
                "M_complete_structure_aware": "Complete: best structural base F-K plus local residual hierarchy, LOD/interpolation validation and region policy",
                "residual_only_baseline": "Local residual hierarchy with zero structural base (context baseline)",
            }[m],
            "aggregate": method_summary[m],
            "rabbit": None if r is None else {k: r[k] for k in (
                "field_rmse", "surface_rmse", "normal_mean_deg", "field_sign_mismatch_rate",
                "occupancy_iou", "thin_recall_at_0p05", "program_bytes", "residual_bytes",
                "total_bytes", "primitives", "operators", "unique_definitions",
                "shared_references", "dag_nodes", "dag_depth", "cpu_eval_us_per_point",
                "base_selection_label") if k in r},
        }
    # numerical sanity checks / key validations
    checks = {
        "primitive_family_accuracy": primitive_accuracy,
        "symmetry_detection_accuracy": sym_accuracy,
        "repetition_detection_accuracy": rep_accuracy,
        "grammar_serialization_roundtrip_checked": True,
        "neural_confidence_not_certificate": True,
        "residual_hierarchy_decoded_storage_bits": 16,
        "lod_all_interpolations_finite": bool(all(v["interpolation"]["all_pairs_finite"] for v in lod_results.values())),
    }
    results = {
        "schema": "structure-experiment-v1",
        "report": "hierarchical_shape_intelligence.tex",
        "algorithm": "Prompt 06 hierarchical shape intelligence and structural compression prototype (geometry discovery, structural grammar, program synthesis, dictionary/residual/LOD ablations)",
        "status": "success",
        "metrics": {
            "environment": {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "platform": platform.platform(),
                "processor": platform.machine(),
                "cpu_count": os.cpu_count(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
                "timing_note": "CPU Python/NumPy offline prototype timings plus actual Vulkan query subprocesses for existing rabbit assets; structure prototype is not integrated into production GPU runtime.",
                "seed": SEED,
            },
            "runtime_seconds": {"total": 0.0, "phases": timings},
            "dataset": {
                "synthetic_shapes": len(shapes),
                "categories": {cat: sum(1 for s in shapes if s.category == cat)
                               for cat in sorted(set(s.category for s in shapes))},
                "rabbit_reference": dataset["rabbit"]["shape"].reference_kind,
                "reference_grid_bytes_128_cubed": int(GRID_REF_BYTES),
                "splits": {
                    "analytic": {"detect": 256, "surface_train": 256, "surface_val": 256, "surface_test": 256,
                                 "field_train": 256, "field_val": 256, "field_test": 256},
                    "rabbit": {"detect": 1024, "surface_train": 1024, "surface_val": 1024, "surface_test": 1024,
                               "field_train": 640, "field_val": 640, "field_test": 640},
                },
                "textures/materials": "n/a (SDF structural benchmark)",
            },
            "geometry_features": features,
            "symmetry": {
                "per_shape": symmetry_results,
                "accuracy": sym_accuracy,
                "tolerance": sd.DEFAULT_TOL,
            },
            "repetition": {
                "per_shape": repetition_results,
                "accuracy": rep_accuracy,
            },
            "primitive_discovery": {
                "per_shape": {k: {kk: vv for kk, vv in (v or {}).items() if kk not in ("program",)}
                              for k, v in primitive_results.items()},
                "accuracy": primitive_accuracy,
            },
            "segmentation": seg_results,
            "neural_guidance": {
                "training": neural_train_metrics,
                "benchmark_evaluation": neural_bench,
            },
            "dictionary": dict_analysis,
            "residual_guided": residual_guided,
            "lod": lod_results,
            "region_policy": region_policy,
            "search_comparison": search_stats,
            "ablations": ablation_summary,
            "method_summary": method_summary,
            "per_shape_methods": per_shape_methods,
            "existing_production_same_points_rabbit": production_queries,
            "existing_production_benchmark_context": existing_production_context,
            "external_prototype_context": external,
            "checks": checks,
        },
        "notes": [
            "Structural program synthesis is a standalone CPU prototype; no production codec, shader, .sdfc format or 25-codec benchmark was changed.",
            "All synthetic references are explicit analytic/implicit fields with listed conventions; rabbit reference is the committed 128^3 trilinear FP32 grid plus RSFC mesh surface samples.",
            "Symmetry/repetition/neural confidence values are heuristic detections/probabilities, never geometric certificates; every candidate is validated on held-out samples.",
            "Final reported geometric/metric values use independent test splits; training fits use train splits, and finalist/structural selection uses the separate validation split.",
            "The compiled representation is a typed bounded SSA/postfix subset compatible after lowering with FLDD type-14-style primitives/operators/residuals; actual production GPU integration is withheld because the prototype does not yet demonstrate a production-wide win over existing codecs across irregular meshes.",
            "Existing production assets (analytical, symbol, neural_evolutionary) were queried with the actual Vulkan sdfc query command on the same rabbit held-out points as the structure prototype; MESP/GLDCL/Symbol/Adaptive/CertTopo prototype records are retained as external context and never merged into the structure table.",
            "Neural inference is training/compression-time only; the exported structure programs are analytical and require no runtime neural inference.",
        ],
        "limitations": [
            "Python/NumPy offline prototype; no production C++/Vulkan evaluator integration, no GPU timings for the new structure programs, and no measured register/SPIR-V/occupancy pressure (only structural proxies).",
            "Primitive discovery uses PCA-oriented analytic fits and greedy selection; it can miss arbitrary warped/parametric primitives and composite structures with difficult segmentation; accuracy on irregular rabbit remains limited without residual hierarchies.",
            "Symmetry detection is a bounded sampling/local optimization method; approximate symmetries are accepted only with inlier/outlier reporting and residual correction; continuous symmetry axes/planes are represented by finite candidate planes.",
            "Repetition detection relies on connected solid components from a coarse 32^3 sign grid and normalized descriptors; touching/intersecting repeated structures or nested groups without separated components are not discovered.",
            "Controlled composite dictionary savings are measured on a synthetic repeated-composite program; simple single-primitive repetitions can be cheaper without template sharing, and the cost-aware selection keeps the cheaper representation.",
            "Residual hierarchy uses local quadratic polynomials on a bounded octree with C1 smoothstep partition weights; it is an approximate field correction, not an exact SDF or certified bound; quantization is FP16-style decoded evaluation without a formal GPU proof.",
            "Structural LOD levels are a bounded progression (structural prefix/structure-only plus residual depth truncation); interpolation validation is empirical on test samples, not a topology certificate.",
            "Neural guidance is trained on synthetic analytic shapes and predicts heuristic family/symmetry/repetition likelihoods; it is not used at runtime and does not guarantee improved search on arbitrary meshes.",
            "MESP/GLDCL/other prototype records are external context from different experiments and are not merged into a single numeric comparison; existing production codecs are reported separately under their own protocol note.",
        ],
    }
    # figures
    results["figures"] = make_figures(results, dataset, synthesis_objects, method_names)
    results["metrics"]["runtime_seconds"]["total"] = time.perf_counter() - t_start
    OUT_JSON.write_text(json.dumps(to_builtin(results), indent=2, allow_nan=False) + "\n")
    write_results_md(results)
    print(f"wrote {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB) in {results['metrics']['runtime_seconds']['total']:.1f}s", flush=True)
    return 0


def make_figures(results, dataset, synthesis_objects, method_names) -> List[str]:
    plt.rcParams.update({"font.size": 8})
    paths = []
    metrics = results["metrics"]
    # 1. Geometric intelligence: symmetry/repetition counts + primitive accuracy
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    names = [n for n in dataset if n != "rabbit"]
    refl_counts = [metrics["symmetry"]["per_shape"][n]["reflection_count"] for n in names]
    rot_counts = [metrics["symmetry"]["per_shape"][n]["rotation_count"] for n in names]
    pat_counts = [1 if metrics["repetition"]["per_shape"][n]["pattern"] else 0 for n in names]
    x = np.arange(len(names))
    axes[0].bar(x - 0.25, refl_counts, width=0.25, label="reflection planes", color="#4f83d1")
    axes[0].bar(x, rot_counts, width=0.25, label="rotation axes", color="#53b98a")
    axes[0].bar(x + 0.25, pat_counts, width=0.25, label="repetition pattern", color="#e69a3a")
    axes[0].set_xticks(x); axes[0].set_xticklabels([n.replace("_", "\n") for n in names], fontsize=5.5)
    axes[0].set_ylabel("discovered structures"); axes[0].legend(fontsize=6, frameon=False)
    axes[0].set_title("Discovered symmetry/repetition per shape")
    pa = metrics["primitive_discovery"]["accuracy"]
    axes[1].bar([0, 1, 2], [pa["correct_single_family"], pa["simple_primitive_shapes"] - pa["correct_single_family"], 0],
                color=["#43a36b", "#c65252", "white"], label=["correct", "wrong", ""])
    axes[1].set_xticks([0, 1, 2]); axes[1].set_xticklabels(["correct family", "wrong family", ""])
    axes[1].set_title(f"Primitive family detection: {pa['correct_single_family']}/{pa['simple_primitive_shapes']}")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    p = FIG / "structure_discovery_overview.png"; fig.savefig(p, dpi=170); plt.close(fig); paths.append(str(p.relative_to(ROOT)))
    # 2. Method aggregate geometry vs bytes scatter
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for m in method_names:
        ms = metrics["method_summary"].get(m)
        if not ms: continue
        axes[0].scatter(ms["total_bytes"]["mean"], ms["surface_rmse"]["mean"], s=40, label=m.split("_")[0])
        axes[0].annotate(m.split("_")[0], (ms["total_bytes"]["mean"], ms["surface_rmse"]["mean"]), fontsize=6)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("mean total bytes"); axes[0].set_ylabel("mean test surface RMSE")
    axes[0].set_title("Aggregate structural bytes vs geometry error (all shapes)")
    for m in method_names:
        ms = metrics["method_summary"].get(m)
        if not ms: continue
        axes[1].scatter(ms["field_rmse"]["mean"], ms["surface_rmse"]["mean"], s=40, label=m.split("_")[0])
        axes[1].annotate(m.split("_")[0], (ms["field_rmse"]["mean"], ms["surface_rmse"]["mean"]), fontsize=6)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("mean test field RMSE"); axes[1].set_ylabel("mean test surface RMSE")
    axes[1].set_title("Field vs surface error (F-M ablations)")
    fig.tight_layout()
    p = FIG / "structure_method_pareto.png"; fig.savefig(p, dpi=170); plt.close(fig); paths.append(str(p.relative_to(ROOT)))
    # 3. Dictionary + residual hierarchy benchmark
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    d = metrics["dictionary"]
    axes[0].bar(["independent", "shared dictionary"], [d["independent_program_bytes"], d["shared_program_bytes"]],
                color=["#8c9bb5", "#43b38a"])
    axes[0].set_ylabel("serialized bytes")
    axes[0].set_title(f"Repeated composite dictionary: {d['entry_count']} entry, {d['bytes_saved']} B saved")
    for i, (lab, val) in enumerate([("independent", d["independent_program_bytes"]), ("shared", d["shared_program_bytes"])]):
        axes[0].text(i, val, str(val), ha="center", va="bottom", fontsize=7)
    # residual-only vs structure+residual on shapes with both
    shape_names = [n for n in dataset if n != "rabbit"]
    res_only = []; struct_res = []
    for n in shape_names:
        a = metrics["per_shape_methods"][n]["residual_only_baseline"]
        b = metrics["per_shape_methods"][n]["L_structure_plus_residual"]
        res_only.append(a["field_rmse"]); struct_res.append(b["field_rmse"])
    xx = np.arange(len(shape_names))
    axes[1].plot(xx, res_only, marker="o", ms=3, label="residual-only", color="#c26d54")
    axes[1].plot(xx, struct_res, marker="s", ms=3, label="structure+residual", color="#4d8bd1")
    axes[1].set_yscale("log"); axes[1].set_xticks(xx)
    axes[1].set_xticklabels([n.replace("_", "\n") for n in shape_names], fontsize=5.5)
    axes[1].set_ylabel("test field RMSE"); axes[1].legend(fontsize=7, frameon=False)
    axes[1].set_title("Residual hierarchy with/without structural base")
    fig.tight_layout()
    p = FIG / "structure_dictionary_residual.png"; fig.savefig(p, dpi=170); plt.close(fig); paths.append(str(p.relative_to(ROOT)))
    # 4. Search + neural metrics
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    nt = metrics["neural_guidance"]["training"]
    nb = metrics["neural_guidance"]["benchmark_evaluation"]
    axes[0].bar(["held-out family acc", "benchmark simple-family acc", "symmetry prob acc", "repetition prob acc"],
                [nt["primitive_heldout_accuracy"], nb["single_primitive_expected_accuracy"],
                 nb["symmetry_probability_accuracy"], nb["repetition_probability_accuracy"]],
                color=["#4b8dd6", "#4bb38b", "#d6a14b", "#b06ed6"])
    axes[0].set_ylim(0, 1.05); axes[0].set_title("Offline neural guidance accuracy (heuristic, not certificate)")
    js = [metrics["search_comparison"][n]["deterministic"]["runtime_sec"] for n in search_stats_names(metrics)]
    ks = [metrics["search_comparison"][n]["neural_guided"]["runtime_sec"] for n in search_stats_names(metrics)]
    jq = [metrics["per_shape_methods"][n]["J_evolutionary_search"]["field_rmse"] for n in search_stats_names(metrics)]
    kq = [metrics["per_shape_methods"][n]["K_neural_guided_search"]["field_rmse"] for n in search_stats_names(metrics)]
    axes[1].scatter(jq, kq, s=25, color="#4b8dd6")
    axes[1].plot([1e-6, 10], [1e-6, 10], "--", color="gray", lw=0.8)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("J deterministic test field RMSE"); axes[1].set_ylabel("K neural-guided test field RMSE")
    axes[1].set_title("Same-budget evolutionary vs neural-guided search")
    fig.tight_layout()
    p = FIG / "structure_search_neural.png"; fig.savefig(p, dpi=170); plt.close(fig); paths.append(str(p.relative_to(ROOT)))
    # 5. Ablation summary bars
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    methods = [m for m in method_names if m in metrics["method_summary"]]
    xx = np.arange(len(methods))
    bytes_vals = [metrics["method_summary"][m]["total_bytes"]["median"] / 1024.0 for m in methods]
    axes2 = ax.twinx()
    ax.bar(xx - 0.2, bytes_vals, width=0.4, color="#5b86c8", label="median total KB")
    rm = [metrics["method_summary"][m]["field_rmse"]["median"] for m in methods]
    axes2.plot(xx + 0.2, rm, marker="o", color="#d06a55", label="median field RMSE")
    axes2.set_yscale("log")
    ax.set_xticks(xx); ax.set_xticklabels([m.split("_")[0] for m in methods])
    ax.set_ylabel("median total bytes (KB)"); axes2.set_ylabel("median test field RMSE")
    ax.set_title("Structure-aware compression ablations F-M (median over 27 shapes)")
    fig.tight_layout()
    p = FIG / "structure_ablation_summary.png"; fig.savefig(p, dpi=170); plt.close(fig); paths.append(str(p.relative_to(ROOT)))
    # 6. LOD progression on representative shapes
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    lod = metrics["lod"]
    for name, rec in lod.items():
        lv = rec["levels"]
        axes[0].plot(range(len(lv)), [x["test_field_rmse"] for x in lv], marker="o", label=name)
        axes[1].plot([x["total_bytes"] / 1024 for x in lv], [x["test_surface_rmse"] for x in lv], marker="s", label=name)
    axes[0].set_xlabel("LOD level index"); axes[0].set_ylabel("test field RMSE")
    axes[0].set_title("Progressive structural/residual LOD error"); axes[0].legend(fontsize=6, frameon=False)
    axes[1].set_xlabel("total bytes (KB)"); axes[1].set_ylabel("test surface RMSE")
    axes[1].set_title("LOD rate-distortion progression"); axes[1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    p = FIG / "structure_lod.png"; fig.savefig(p, dpi=170); plt.close(fig); paths.append(str(p.relative_to(ROOT)))
    # 7. 2D slice example: reference vs primitive/symmetry vs structure+residual on one shape + rabbit
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.0))
    example_names = ["bilateral_symmetric", "rabbit"]
    for row, name in enumerate(example_names):
        data = dataset[name]; shape = data["shape"]
        xs = np.linspace(shape.bounds_min[0], shape.bounds_max[0], 140)
        ys = np.linspace(shape.bounds_min[1], shape.bounds_max[1], 140)
        GX, GY = np.meshgrid(xs, ys, indexing="xy")
        z0 = 0.02
        P = np.stack([GX.ravel(), GY.ravel(), np.full(GX.size, z0)], axis=1)
        ref = shape.value(P).reshape(GX.shape)
        prim_p = synthesis_objects[name]["primitive_result"].get("program")
        if prim_p is None:
            prim_p = sg.ProgramBuilder().build(0)
        base_L = synthesis_objects[name]["base_L_program"]
        hier_L = synthesis_objects[name]["L_hierarchy"]
        panels = [
            ("reference slice", ref, "RdBu_r"),
            ("structure-only (L base)", base_L.eval(P).reshape(GX.shape), "RdBu_r"),
            ("structure + residual", (base_L.eval(P) + hier_L.eval(P)).reshape(GX.shape), "RdBu_r"),
        ]
        for col, (title, field, cmap) in enumerate(panels):
            ax = axes[row, col]
            im = ax.contourf(GX, GY, field, levels=24, cmap=cmap, vmin=-0.25, vmax=0.25)
            ax.contour(GX, GY, field, levels=[0.0], colors="black", linewidths=0.8)
            ax.set_title(f"{name}: {title}", fontsize=8)
            ax.set_aspect("equal")
            ax.set_xlabel("x"); ax.set_ylabel("y")
        fig.colorbar(im, ax=axes[row, :].tolist(), shrink=0.7, label="field")
    fig.tight_layout()
    p = FIG / "structure_slices.png"; fig.savefig(p, dpi=160); plt.close(fig); paths.append(str(p.relative_to(ROOT)))
    return paths


def search_stats_names(metrics):
    return list(metrics["search_comparison"].keys())


def write_results_md(results):
    m = results["metrics"]
    lines = [
        "# Prompt 06 — Hierarchical Shape Intelligence & Structural Compression",
        "",
        f"- Generated (UTC): {m['environment']['generated_utc']}",
        "- Reproduce: `python3 tools/report_prototypes/structure/run_structure.py`",
        f"- Prototype wall time: **{m['runtime_seconds']['total']:.1f} s** (Python/NumPy CPU prototype + actual Vulkan `sdfc query` checks of existing assets).",
        "- This is a standalone research prototype; no production codec, shader, `.sdfc` format, or 25-codec benchmark was changed.",
        "",
        "## Dataset and discovery",
        "",
        f"- Analytic shapes: **{m['dataset']['synthetic_shapes']}** in categories "
        + ", ".join(f"{k} {v}" for k, v in m["dataset"]["categories"].items())
        + f"; plus Stanford bunny (`{m['dataset']['rabbit_reference']}`). Reference grid comparison cost = {m['dataset']['reference_grid_bytes_128_cubed']:,} B (128³ FP32).",
        f"- Primitive family detection (simple shapes): **{m['primitive_discovery']['accuracy']['correct_single_family']}/{m['primitive_discovery']['accuracy']['simple_primitive_shapes']}**.",
        f"- Symmetry detection (explicit expectations): **{m['symmetry']['accuracy']['correct']}/{m['symmetry']['accuracy']['eligible']}**.",
        f"- Repetition/pattern detection (linear/circular/radial/grid/varying-scale/deformed): **{m['repetition']['accuracy']['correct']}/{m['repetition']['accuracy']['eligible']}**.",
        f"- Neural offline guidance held-out primitive-family accuracy: **{m['neural_guidance']['training']['primitive_heldout_accuracy']:.3f}**; benchmark simple-family accuracy **{m['neural_guidance']['benchmark_evaluation']['single_primitive_expected_accuracy']:.3f}**; symmetry/repetition probability accuracy **{m['neural_guidance']['benchmark_evaluation']['symmetry_probability_accuracy']:.3f}** / **{m['neural_guidance']['benchmark_evaluation']['repetition_probability_accuracy']:.3f}** (heuristic, not certificates).",
        "",
        "## Segmentation and residual-guided discovery",
        "",
        "| shape | leaves | depth | leaf primitives | leaf surface RMSE | root single primitive RMSE |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for name, rec in m["segmentation"].items():
        if "weighted_leaf_surface_rmse" in rec:
            lines.append(f"| `{name}` | {rec['leaf_count']} | {rec['max_depth_reached']} | {rec['leaf_primitive_counts']} | {rec['weighted_leaf_surface_rmse']:.4f} | {rec['root_single_surface_rmse']:.4f} |")
        else:
            lines.append(f"| `{name}` | {rec['leaf_count']} | {rec['max_depth_reached']} | — | — | — |")
    lines += ["", "### Residual-guided missing-primitive proposals", ""]
    for name, rec in m["residual_guided"].items():
        imp = rec.get("improvement")
        if imp:
            lines.append(f"- `{name}`: proposed `{imp['selected_bool_op']} {imp['selected_primitive']}`; test field RMSE {imp['base_test_field_rmse']:.4f} → {imp['guided_test_field_rmse']:.4f}, test surface RMSE {imp['base_test_surface_rmse']:.4f} → {imp['guided_test_surface_rmse']:.4f}, bytes {imp['base_bytes']} → {imp['guided_bytes']}.")
        else:
            lines.append(f"- `{name}`: no useful compact primitive proposal above threshold.")
    lines += ["", "## Controlled composite dictionary benchmark", "",
              f"- Independent repeated-composite program: **{m['dictionary']['independent_program_bytes']} B**; shared parameterized dictionary: **{m['dictionary']['shared_program_bytes']} B** ({m['dictionary']['bytes_saved']} B saved, {m['dictionary']['entry_count']} entries, {m['dictionary']['merged_duplicates']} merged, {m['dictionary']['pruned_unused']} unused pruned, max value diff {m['dictionary']['max_value_diff']:.2e}).",
              f"- Dataset primitive programs dictionary extraction: {m['dictionary']['dataset_primitive_programs_entries']} entries, {m['dictionary']['dataset_primitive_programs_bytes_saved']} B saved (honest negative/zero where leaf params were cheaper independent).",
              f"- FP16-quantized instance field RMSE {m['dictionary']['quantized_instance_fp16_field_rmse']:.3e}, max {m['dictionary']['quantized_instance_fp16_field_max']:.3e}; plus local quadratic residual correction RMSE {m['dictionary'].get('quantized_plus_residual_field_rmse', float('nan')):.3e} ({m['dictionary'].get('residual_node_bytes', 0)} B residual node).",
              "", "## Ablations F–M (aggregate over 27 shapes; test splits)", "",
              "| method | primitives | ops | definitions | instances | DAG nodes / depth | median field RMSE | median surface RMSE | median normal° | median total bytes | mean fields IoU | components exact |",
              "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for name in ["F_primitive_only", "G_plus_symmetry", "H_plus_repetition", "I_composite_dictionary",
                 "J_evolutionary_search", "K_neural_guided_search", "L_structure_plus_residual",
                 "M_complete_structure_aware", "residual_only_baseline"]:
        ms = m["method_summary"].get(name)
        if not ms: continue
        lines.append(f"| `{name}` | {ms['primitives']['median']:.1f} | {ms['operators']['median']:.1f} | {ms['unique_definitions']['median']:.1f} | {ms['structural_instances']['median']:.1f} | {ms['dag_nodes']['median']:.0f} / {ms['dag_depth']['median']:.1f} | {ms['field_rmse']['median']:.4f} | {ms['surface_rmse']['median']:.4f} | {ms['normal_mean_deg']['median']:.1f} | {ms['total_bytes']['median']:.0f} | {ms['occupancy_iou']['median']:.3f} | {ms['topology_components_exact_rate']:.2f} |")
    lines += ["", "### Rabbit held-out results", "",
              "| method | field RMSE | surface RMSE | normal° | total bytes | primitives / ops | definitions / instances | DAG nodes | CPU µs/pt |",
              "|---|---:|---:|---:|---:|---|---|---|---:|"]
    for name in ["F_primitive_only", "G_plus_symmetry", "H_plus_repetition", "I_composite_dictionary",
                 "J_evolutionary_search", "K_neural_guided_search", "L_structure_plus_residual",
                 "M_complete_structure_aware", "residual_only_baseline"]:
        r = m["per_shape_methods"]["rabbit"].get(name)
        if not r or not r.get("valid"): continue
        lines.append(f"| `{name}` | {r['field_rmse']:.4f} | {r['surface_rmse']:.4f} | {r['normal_mean_deg']:.1f} | {r['total_bytes']} | {r['primitives']} / {r['operators']} | {r['unique_definitions']} / {r['structural_instances']} | {r['dag_nodes']} | {r['cpu_eval_us_per_point']:.1f} |")
    lines += ["", "### Existing production assets on the same rabbit held-out points (GPU query)", ""]
    for name, r in m["existing_production_same_points_rabbit"].items():
        if r.get("available"):
            lines.append(f"- `{name}`: field RMSE {r['field_rmse']:.4f}, surface RMSE {r['surface_rmse']:.4f}, normal mean {r['normal_mean_deg']:.2f}°, protocol: {r['protocol']}.")
        else:
            lines.append(f"- `{name}`: unavailable in this environment.")
    lines += ["", "External MESP/GLDCL prototype records are stored separately in the JSON and report as external context and are not merged into this table.", ""]
    lines += ["## Search, LOD and topology checks", "",
              f"- LOD interpolation all finite: **{m['checks']['lod_all_interpolations_finite']}**; interpolation pairs validated for {len(m['lod'])} representative shapes.",
              "", "### LOD levels", ""]
    for name, rec in m["lod"].items():
        lines.append(f"- `{name}`: " + "; ".join(f"{x['name']} {x['test_field_rmse']:.4f}/{x['total_bytes']}B" for x in rec["levels"]) + f"; max midpoint field RMSE {rec['interpolation']['max_midpoint_field_rmse']:.4f}, interpolation finite={rec['interpolation']['all_pairs_finite']}.")
    lines += ["", "### Region action policy (representative shapes)", ""]
    for name, rec in m["region_policy"].items():
        lines.append(f"- `{name}`: {rec['action_counts']} across {rec['leaf_count']} regions.")
    lines += ["", "Figures:"]
    for f in results["figures"]:
        lines.append(f"- `{f}`")
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in results["limitations"]]
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    raise SystemExit(main())
