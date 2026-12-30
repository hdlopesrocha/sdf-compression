#!/usr/bin/env python3
"""Grammar-guided structural program synthesis helpers for Prompt 06.

Builds deterministic primitive programs, symmetry-folded representations and
shared-definition repetition programs from discovered geometry, and provides
the reusable model-compilation/validation glue used by the benchmark and
ablations.  Search selection uses independent validation splits; test splits
are reserved for final reporting.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sdf_grammar as sg
import primitive_discovery as pd
import structural_segmentation as ss
from geometry_features import ReferenceShape, prim_value_fn


class SurfaceObjective:
    def __init__(self, P: np.ndarray, N: np.ndarray, normal_weight: float = 0.03):
        self.P = P; self.N = N; self.normal_weight = normal_weight

    def __call__(self, op: str, params) -> float:
        try:
            f, g = sg.primitive_value_grad(op, params, self.P)
            if not np.all(np.isfinite(f)):
                return 1e9
            loss = float(np.mean(f * f))
            gn = np.linalg.norm(g, axis=1, keepdims=True)
            cos = np.sum((g / np.maximum(gn, 1e-12)) * self.N, axis=1)
            loss += self.normal_weight * float(np.mean((1.0 - cos) ** 2))
            return loss
        except Exception:
            return 1e9


def fit_surface_primitive(P: np.ndarray, N: np.ndarray,
                          families: Sequence[str] = pd.PRIMITIVE_FAMILIES,
                          refine: bool = True, top_refine: int = 2) -> Optional[Dict[str, Any]]:
    P = np.asarray(P, dtype=np.float64); N = np.asarray(N, dtype=np.float64)
    if len(P) < 8:
        return None
    obj = SurfaceObjective(P, N)
    initials = []
    for op in families:
        p0 = pd.initial_fit(op, P, N)
        if p0 is None:
            continue
        l0 = obj(op, p0)
        if math.isfinite(l0):
            initials.append((l0, op, p0))
    if not initials:
        return None
    initials.sort(key=lambda x: x[0])
    polished = []
    if refine:
        for l0, op, p0 in initials[:max(top_refine, 1)]:
            p1, l1 = pd.refine_primitive(obj, op, p0, passes=2, max_evals=70)
            p2, l2 = pd.refine_primitive(obj, op, p1, passes=5, max_evals=320)
            polished.append((l2, op, p2))
    else:
        polished = initials[:max(top_refine, 1)]
    best = None
    best_rank = None
    min_params = min(len(params) for _, _, params in polished) if polished else 0
    for loss, op, params in polished:
        f, g = sg.primitive_value_grad(op, params, P)
        rmse = float(np.sqrt(np.mean(f * f)))
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        cos = np.sum((g / np.maximum(gn, 1e-12)) * N, axis=1)
        ndeg = float(np.degrees(np.mean(np.arccos(np.clip(cos, -1.0, 1.0)))))
        res = {"op": op, "params": tuple(params), "objective": float(loss),
               "surface_rmse": rmse, "normal_mean_deg": ndeg}
        rank_score = float(loss) * (1.0 + 0.12 * (len(params) - min_params))
        if best is None or rank_score < best_rank:
            best = res; best_rank = rank_score
    return best


def _local_definition_from_component(comp: Dict[str, Any], allow_composite: bool = True) -> Dict[str, Any]:
    """Fit a fixed local primitive/composite template in normalized component coords."""
    pts = comp["points_array"]; nr = comp["normals_array"]
    center = comp["center"]; R = comp["R"]; scale = comp["scale"]
    Q = (pts - center[None, :]) @ R / scale
    U = nr @ R
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    m1 = fit_surface_primitive(Q, U, refine=True, top_refine=2)
    if m1 is None:
        return {"valid": False, "reason": "no local primitive fit"}
    nodes = [sg.Node("primitive", m1["op"], (), tuple(float(v) for v in m1["params"]))]
    root = 0
    chosen_rmse = m1["surface_rmse"]
    basis = "single_primitive"
    # Try a two-primitive composite if the single-primitive fit is not already tight
    if allow_composite and len(Q) >= 24 and m1["surface_rmse"] > 0.02:
        rng = np.random.default_rng(9102 + int(comp["id"]))
        # deterministic two-means on [position, normal]
        X = np.concatenate([Q * 0.55, U * 0.8], axis=1)
        d2 = np.sum((X - X[0]) ** 2, axis=1)
        i1 = int(rng.choice(len(X), p=d2 / max(np.sum(d2), 1e-12))) if np.sum(d2) > 1e-12 else 0
        C = np.stack([X[0], X[i1]], axis=0)
        lab = np.zeros(len(X), dtype=np.int32)
        for _ in range(12):
            dist = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
            lab_new = np.argmin(dist, axis=1)
            if np.array_equal(lab_new, lab):
                break
            lab = lab_new
            for j in range(2):
                m = lab == j
                if np.any(m):
                    C[j] = X[m].mean(axis=0)
        c0 = int(np.sum(lab == 0)); c1 = int(np.sum(lab == 1))
        if min(c0, c1) >= 12:
            a = fit_surface_primitive(Q[lab == 0], U[lab == 0], refine=True, top_refine=1)
            b = fit_surface_primitive(Q[lab == 1], U[lab == 1], refine=True, top_refine=1)
            if a is not None and b is not None:
                # evaluate union surface error on local points
                try:
                    fa = sg.primitive_value_grad(a["op"], a["params"], Q)[0]
                    fb = sg.primitive_value_grad(b["op"], b["params"], Q)[0]
                    union_f = np.minimum(np.abs(fa), np.abs(fb))
                    comp_rmse = float(np.sqrt(np.mean(union_f * union_f)))
                    if comp_rmse < 0.72 * m1["surface_rmse"]:
                        nodes = [
                            sg.Node("primitive", a["op"], (), tuple(float(v) for v in a["params"])),
                            sg.Node("primitive", b["op"], (), tuple(float(v) for v in b["params"])),
                            sg.Node("combine", "union", (0, 1), ()),
                        ]
                        root = 2; chosen_rmse = comp_rmse; basis = "two_primitive_union"
                except Exception:
                    pass
    d = sg.Definition(name="component_template", num_params=0, root=root, nodes=nodes)
    d.validate()
    return {"valid": True, "definition": d, "local_surface_rmse": chosen_rmse,
            "basis": basis, "single_rmse": m1["surface_rmse"],
            "primitive_op": m1["op"]}


def build_repetition_program(shape: ReferenceShape, data: Dict[str, Any],
                             rep_result: Dict[str, Any],
                             primitive_result: Optional[Dict[str, Any]] = None,
                             allow_composite: bool = True) -> Dict[str, Any]:
    """Build a shared-definition + instance-call program from repetition discovery."""
    t0 = time.perf_counter()
    if not rep_result.get("repetition_detected") or "_internal_comps" not in rep_result:
        return {"valid": False, "reason": "no detected repetition",
                "program": primitive_result.get("program") if primitive_result else None}
    comps = rep_result["_internal_comps"]
    comp_by_id = {c["id"]: c for c in comps}
    groups = [g for g in rep_result.get("groups", []) if g.get("count", 0) >= 2]
    if not groups:
        return {"valid": False, "reason": "no repeated component group",
                "program": primitive_result.get("program") if primitive_result else None}
    pb = sg.ProgramBuilder()
    group_roots = []
    group_details = []
    total_def_bytes = 0
    total_call_bytes = 0
    for gi, g in enumerate(groups):
        ids = [int(cid) for cid in g["component_ids"] if int(cid) in comp_by_id]
        if not ids:
            continue
        canonical = comp_by_id[ids[0]]
        fit = _local_definition_from_component(canonical, allow_composite=allow_composite)
        if not fit.get("valid"):
            continue
        d = fit["definition"]
        def_id = pb.add_definition(f"group_{gi}", 0, d.nodes, d.root)
        # Evaluate the normalized template for bounded per-instance placement
        # refinement (removes finite-sampling centroid noise).
        tmp_pb = sg.ProgramBuilder(definitions=[d])
        tmp_root = tmp_pb.call(0, [], [0, 0, 0, 1, 0, 0, 0, 1, 0])
        tmp_prog = tmp_pb.build(tmp_root)
        call_ids = []
        instance_fit_rmses = []
        for cid in ids:
            comp = comp_by_id[cid]
            center = np.asarray(comp["center"], dtype=np.float64)
            Rm = np.asarray(comp["R"], dtype=np.float64)
            q = pd.matrix_to_quat(Rm)
            scale = float(comp["scale"])
            pts = comp["points_array"]
            if len(pts) > 160:
                pts = pts[np.linspace(0, len(pts) - 1, 160).astype(int)]
            Qbase = (pts - center[None, :]) @ Rm / scale

            def obj_delta(delta):
                f = tmp_prog.eval(Qbase - delta[None, :])
                return float(np.mean(f * f))
            delta = np.zeros(3)
            best = obj_delta(delta)
            step = 0.05
            for _ in range(5):
                for j in range(3):
                    for sgn in (1.0, -1.0):
                        cand = delta.copy(); cand[j] += sgn * step
                        val = obj_delta(cand)
                        if val < best - 1e-15:
                            delta = cand; best = val; break
                step *= 0.5
            t_eff = center + scale * (delta @ Rm.T)
            xf = (float(t_eff[0]), float(t_eff[1]), float(t_eff[2]),
                  q[0], q[1], q[2], q[3], scale, 0.0)
            call_ids.append(pb.call(def_id, [], xf))
            instance_fit_rmses.append(float(np.sqrt(best)))
        root = call_ids[0]
        for cid in call_ids[1:]:
            root = pb.combine("union", root, cid)
        group_roots.append(root)
        group_details.append({
            "group_index": gi, "component_ids": ids, "count": len(ids),
            "basis": fit["basis"], "primitive_op": fit["primitive_op"],
            "local_surface_rmse": fit["local_surface_rmse"],
            "approximate": bool(g.get("approximate", False)),
            "definition_hash": d.hash,
            "scale_variation_ratio": g.get("scale_variation_ratio", 1.0),
            "instance_placement_rmse_max": float(max(instance_fit_rmses)) if instance_fit_rmses else 0.0,
        })
    if not group_roots:
        return {"valid": False, "reason": "no local templates",
                "program": primitive_result.get("program") if primitive_result else None}
    root = group_roots[0]
    for gr in group_roots[1:]:
        root = pb.combine("union", root, gr)
    prog = pb.build(root)
    raw = sg.serialize_program(prog)
    # validate on held-out field/surface
    fv = prog.eval(data["field_val_P"])
    fv_err = float(np.sqrt(np.mean((fv - data["field_val_V"]) ** 2)))
    sv = prog.eval(data["surface_val"])
    sv_err = float(np.sqrt(np.mean(sv ** 2)))
    return {
        "valid": True, "program": prog,
        "groups": group_details,
        "definition_count": len(prog.definitions),
        "call_count": int(sum(1 for nd in prog.nodes if nd.kind == "call")),
        "bytes": len(raw),
        "definition_bytes_total": sum(len(sg._definition_payload(d)) + 8 for d in prog.definitions),
        "call_instance_bytes_total": sum(16 + 4 * len(nd.args) for nd in prog.nodes if nd.kind == "call"),
        "validation_field_rmse": fv_err,
        "validation_surface_rmse": sv_err,
        "validation_objective": fv_err + 0.75 * sv_err + 5e-5 * len(raw),
        "runtime_sec": time.perf_counter() - t0,
    }


def _gen_prim_field(op: str, params):
    return prim_value_fn(op, params)


def apply_symmetry_folding(shape: ReferenceShape, data: Dict[str, Any],
                           primitive_result: Dict[str, Any],
                           sym_result: Dict[str, Any]) -> Dict[str, Any]:
    """Fold validated mirrored primitive pairs using symmetry_fold transforms."""
    t0 = time.perf_counter()
    base_prog = primitive_result.get("program")
    if base_prog is None:
        return {"valid": False, "program": None, "folded_pairs": 0}
    refls = sym_result.get("reflections", []) if sym_result else []
    if not refls:
        return {"valid": False, "program": base_prog, "folded_pairs": 0,
                "reason": "no reflection symmetry", "runtime_sec": time.perf_counter() - t0}
    items = primitive_result.get("items", [])
    plane = None
    for rr in refls:
        if rr.get("rmse", 1e9) <= 0.0035 and rr.get("inlier_fraction", 0) >= 0.85:
            plane = rr
            break
    if plane is None:
        return {"valid": False, "program": base_prog, "folded_pairs": 0,
                "reason": "no sufficiently supported reflection", "runtime_sec": time.perf_counter() - t0}
    n = np.asarray(plane["normal"], dtype=np.float64)
    n /= max(np.linalg.norm(n), 1e-12)
    off = float(plane["offset"])
    rng = np.random.default_rng(5511)
    # test points in bbox for comparing primitive pairs under the plane
    testP = rng.uniform(shape.bounds_min, shape.bounds_max, size=(128, 3))
    def reflect(P):
        d = P @ n - off
        return P - 2.0 * d[:, None] * n[None, :]
    # precompute mirrored test points only for points within shape region; use all
    T = reflect(testP)
    used = [False] * len(items)
    folded_map: Dict[int, Tuple[str, Tuple[float, ...]]] = {}
    pairs = []
    for i in range(len(items)):
        if used[i]:
            continue
        it_i = items[i]
        if it_i.get("bool_op", "union") not in ("union", "smooth_union"):
            continue
        fi = _gen_prim_field(it_i["op"], it_i["params"])
        # self symmetry check
        vi = fi(testP); vi_r = fi(T)
        if float(np.sqrt(np.mean((vi - vi_r) ** 2))) < 2e-3:
            continue
        for j in range(i + 1, len(items)):
            if used[j]:
                continue
            it_j = items[j]
            if it_j["op"] != it_i["op"] or it_j.get("bool_op", "union") != it_i.get("bool_op", "union"):
                continue
            fj = _gen_prim_field(it_j["op"], it_j["params"])
            # compare field i at mirrored points vs field j at original points
            diff = fi(T) - fj(testP)
            # ignore far-field differences by weighting near zero sets
            if float(np.sqrt(np.mean(diff * diff))) < 8e-3:
                used[i] = True; used[j] = True
                folded_map[i] = ("symmetry_fold", (float(n[0]), float(n[1]), float(n[2]), off))
                pairs.append({"kept_item": i, "folded_item": j, "primitive": it_i["op"]})
                break
    if not pairs:
        return {"valid": False, "program": base_prog, "folded_pairs": 0,
                "reason": "no mirrored primitive pairs", "runtime_sec": time.perf_counter() - t0}
    # rebuild program in item order, skipping folded-away items
    pb = sg.ProgramBuilder()
    root = None
    folded_terms = 0
    for idx, it in enumerate(items):
        if used[idx] and idx not in folded_map:
            continue
        node = pb.primitive(it["op"], it["params"])
        if idx in folded_map:
            op_f, p_f = folded_map[idx]
            node = pb.transform(op_f, node, p_f)
            folded_terms += 1
        if root is None:
            root = node
        else:
            bop = it.get("bool_op", "union")
            if bop in sg.COMBINE_K_PARAM:
                k = float(it.get("k", 0.03)) if "k" in it else 0.03
                root = pb.combine(bop, root, node, max(k, 1e-4))
            else:
                root = pb.combine(bop, root, node)
    if root is None:
        return {"valid": False, "program": base_prog, "folded_pairs": 0}
    cand = pb.build(root)
    # validate field equivalence on validation points
    Pval = data["field_val_P"]
    try:
        diff_val = float(np.sqrt(np.mean((cand.eval(Pval) - base_prog.eval(Pval)) ** 2)))
        diff_surf = float(np.sqrt(np.mean(cand.eval(data["surface_val"]) ** 2)))
    except Exception:
        diff_val = float("inf"); diff_surf = float("inf")
    if diff_val > 0.03 or diff_surf > 0.03:
        return {"valid": False, "program": base_prog, "folded_pairs": 0,
                "reason": "folded candidate validation mismatch",
                "validation_diff": diff_val, "surface_rmse": diff_surf,
                "runtime_sec": time.perf_counter() - t0}
    return {
        "valid": True, "program": cand, "folded_pairs": len(pairs),
        "pairs": pairs, "plane_normal": n.tolist(), "plane_offset": off,
        "validation_diff_vs_primitive_program": diff_val,
        "validation_surface_rmse": diff_surf,
        "bytes_before": len(sg.serialize_program(base_prog)),
        "bytes_after": len(sg.serialize_program(cand)),
        "runtime_sec": time.perf_counter() - t0,
    }


def validate_structure_program(prog: sg.Program, P: np.ndarray,
                               ref_values: np.ndarray) -> Dict[str, Any]:
    try:
        f = prog.eval(P)
        if not np.all(np.isfinite(f)):
            return {"valid": False, "error": "nonfinite"}
        return {"valid": True, "field_rmse": float(np.sqrt(np.mean((f - ref_values) ** 2))),
                "field_max": float(np.max(np.abs(f - ref_values))),
                "bytes": len(sg.serialize_program(prog))}
    except Exception as e:
        return {"valid": False, "error": str(e)}
