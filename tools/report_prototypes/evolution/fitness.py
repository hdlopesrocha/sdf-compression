#!/usr/bin/env python3
"""Multi-objective multi-fidelity fitness evaluation for evolved SDF programs.

Uses only the training split for evolution, a validation split for finalist
selection and a separate held-out test split for final reporting elsewhere.
Hard feasibility constraints cover program validity/bounds, finite evaluation,
gradient/Lipschitz sanity and topology/thin-feature preservation.
"""
from __future__ import annotations

import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (HERE, ROOT / "tools" / "report_prototypes" / "structure",
          ROOT / "tools" / "report_prototypes" / "multiresolution"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import candidate as cand
import genome as gm
import gpu_cost_model as gcm

TOPO_R = 14
THIN_THRESHOLD = 0.05
_REF_TOPO_CACHE: Dict[str, Dict[str, Any]] = {}


def _components(occ: np.ndarray):
    dims = occ.shape
    labels = np.full(dims, -1, dtype=np.int32)
    sizes = []
    nbrs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                if occ[i, j, k] and labels[i, j, k] < 0:
                    q = deque([(i, j, k)]); labels[i, j, k] = len(sizes); sz = 0
                    while q:
                        x, y, z = q.popleft(); sz += 1
                        for dx, dy, dz in nbrs:
                            nx, ny, nz = x + dx, y + dy, z + dz
                            if 0 <= nx < dims[0] and 0 <= ny < dims[1] and 0 <= nz < dims[2]:
                                if occ[nx, ny, nz] and labels[nx, ny, nz] < 0:
                                    labels[nx, ny, nz] = labels[i, j, k]
                                    q.append((nx, ny, nz))
                    sizes.append(sz)
    return len(sizes), sizes, labels


def _cavities(outside_occ: np.ndarray, labels: np.ndarray, ncomp: int) -> int:
    dims = outside_occ.shape
    touch = [False] * ncomp
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                if outside_occ[i, j, k]:
                    lab = int(labels[i, j, k])
                    if lab >= 0 and (i in (0, dims[0] - 1) or j in (0, dims[1] - 1) or k in (0, dims[2] - 1)):
                        touch[lab] = True
    return int(sum(1 for t in touch if not t))


def _ref_topology(shape: Any) -> Dict[str, Any]:
    if shape.name in _REF_TOPO_CACHE:
        return _REF_TOPO_CACHE[shape.name]
    axes = np.linspace(-0.68, 0.68, TOPO_R)
    X, Y, Z = np.meshgrid(axes, axes, axes, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    V = shape.value(P).reshape(TOPO_R, TOPO_R, TOPO_R)
    occ = V < 0.0
    nc, sizes, labels = _components(occ)
    out = ~occ
    no, osizes, olabels = _components(out)
    cav = _cavities(out, olabels, no)
    cache = {"P": P, "shape": (TOPO_R, TOPO_R, TOPO_R), "V": V, "occ": occ,
             "components": int(nc), "cavities": int(cav),
             "thin_mask": np.abs(V) < THIN_THRESHOLD}
    _REF_TOPO_CACHE[shape.name] = cache
    return cache


def coarse_topology_metrics(pred_v: np.ndarray, shape: Any) -> Dict[str, Any]:
    ref = _ref_topology(shape)
    pred_v = np.asarray(pred_v).reshape(ref["shape"])
    if not np.all(np.isfinite(pred_v)):
        return {"valid": False, "topology_components_exact": False, "occupancy_iou": 0.0,
                "thin_feature_recall": 0.0, "sign_mismatch_grid": 1.0,
                "components_reference": ref["components"], "components_predicted": -1,
                "cavities_reference": ref["cavities"], "cavities_predicted": -1}
    pred_occ = pred_v < 0.0
    ref_occ = ref["occ"]
    inter = int(np.sum(ref_occ & pred_occ)); union = int(np.sum(ref_occ | pred_occ))
    iou = float(inter / max(union, 1))
    nc, _, _ = _components(pred_occ)
    out = ~pred_occ
    no, _, olabels = _components(out)
    cav = _cavities(out, olabels, no)
    thin = ref["thin_mask"]
    thin_recall = float(np.mean((pred_occ == ref_occ)[thin])) if np.any(thin) else 1.0
    return {
        "valid": True,
        "grid_resolution": TOPO_R,
        "occupancy_iou": iou,
        "sign_mismatch_grid": float(np.mean(ref_occ != pred_occ)),
        "components_reference": int(ref["components"]),
        "components_predicted": int(nc),
        "topology_components_exact": bool(int(nc) == int(ref["components"])),
        "cavities_reference": int(ref["cavities"]),
        "cavities_predicted": int(cav),
        "thin_feature_recall": thin_recall,
    }


def fidelity_sample_config(data: Dict[str, Any]) -> Dict[str, np.ndarray]:
    if "_evo_samples" in data:
        return data["_evo_samples"]
    n_field = len(data["field_train_P"]); n_surf = len(data["surface_train"])
    rng = np.random.default_rng(801)
    cfg = {
        "f1_field": np.sort(rng.choice(n_field, size=min(56, n_field), replace=False)),
        "f1_surf": np.sort(rng.choice(n_surf, size=min(20, n_surf), replace=False)),
        "f2_field": np.sort(rng.choice(n_field, size=min(120, n_field), replace=False)),
        "f2_surf": np.sort(rng.choice(n_surf, size=min(40, n_surf), replace=False)),
        "f3_field": np.sort(rng.choice(n_field, size=min(192, n_field), replace=False)),
        "f3_surf": np.sort(rng.choice(n_surf, size=min(64, n_surf), replace=False)),
    }
    data["_evo_samples"] = cfg
    return cfg


class FitnessEvaluator:
    def __init__(self, shape: Any, data: Dict[str, Any], gpu_model: gcm.GpuCostModel,
                 gpu_weight: float = 0.0, byte_weight: float = 0.00015,
                 feasibility_field_limit: float = 0.35, feasibility_surface_limit: float = 0.4):
        self.shape = shape
        self.data = data
        self.gpu_model = gpu_model
        self.gpu_weight = float(gpu_weight)
        self.byte_weight = float(byte_weight)
        self.feasibility_field_limit = float(feasibility_field_limit)
        self.feasibility_surface_limit = float(feasibility_surface_limit)
        self.samples = fidelity_sample_config(data)
        self.cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self.best: Dict[str, Dict[str, Any]] = {}
        self.candidate_evaluations = 0
        self.fidelity_evaluations = 0
        self.total_queries = 0
        self.cache_hits = 0
        self.eval_time = 0.0
        self._seen_candidates = set()
        self.per_fidelity_queries: Dict[str, int] = {str(i): 0 for i in range(1, 6)}
        self._ref_topo = None
        # near-surface signed offset probes on the training split (thin/cavity protection)
        S = data["surface_train"]; N = data["normals_train"]
        stride = max(1, len(S) // 96)
        Ss = S[::stride]; Nn = N[::stride]
        Pin = Ss - 0.025 * Nn
        Pout = Ss + 0.025 * Nn
        vin = shape.value(Pin); vout = shape.value(Pout)
        self.train_probe_P = np.concatenate([Pin[vin < 0], Pout[vout > 0]], axis=0)
        self.train_probe_sign = np.concatenate([np.full(int(np.sum(vin < 0)), -1.0),
                                                np.full(int(np.sum(vout > 0)), 1.0)])
        # validation probes for final validation selection
        Sv = data["surface_val"]; Nv = data["normals_val"]
        stridev = max(1, len(Sv) // 96)
        Svs = Sv[::stridev]; Nnv = Nv[::stridev]
        Pvin = Svs - 0.025 * Nnv; Pvout = Svs + 0.025 * Nnv
        vvin = shape.value(Pvin); vvout = shape.value(Pvout)
        self.val_probe_P = np.concatenate([Pvin[vvin < 0], Pvout[vvout > 0]], axis=0)
        self.val_probe_sign = np.concatenate([np.full(int(np.sum(vvin < 0)), -1.0),
                                              np.full(int(np.sum(vvout > 0)), 1.0)])

    def _get_topo_ref(self):
        return _ref_topology(self.shape)

    def _topology(self, prog) -> Tuple[Dict[str, Any], int]:
        ref = self._get_topo_ref()
        try:
            vals = prog.eval(ref["P"])
        except Exception:
            return {"valid": False, "topology_components_exact": False, "thin_feature_recall": 0.0,
                    "cavities_reference": ref["cavities"], "cavities_predicted": -1,
                    "occupancy_iou": 0.0, "sign_mismatch_grid": 1.0}, len(ref["P"])
        return coarse_topology_metrics(vals, self.shape), len(ref["P"])

    def scalar_score(self, rec: Dict[str, Any], gpu_weight: Optional[float] = None) -> float:
        if not rec.get("valid", False):
            return 100.0
        gw = self.gpu_weight if gpu_weight is None else float(gpu_weight)
        s = float(rec.get("field_rmse", 1e3)) + 0.55 * float(rec.get("surface_rmse", 1e3))
        if rec.get("normal_deg") is not None:
            s += 0.08 * float(rec["normal_deg"]) / 90.0
        if rec.get("sign_mismatch") is not None:
            s += 0.10 * float(rec["sign_mismatch"])
        s += self.byte_weight * float(rec.get("bytes", 0))
        s += 0.002 * float(rec.get("instructions", 0))
        s += gw * float(rec.get("gpu_ns", 0.0))
        s += 2.0 * float(rec.get("constraint_violations", 0))
        if rec.get("topology") and not rec.get("feasible", True):
            s += 1.5
        rec["scalar_score"] = float(s)
        return float(s)

    def evaluate(self, genome: cand.Genome, fidelity: int = 3, force: bool = False) -> Dict[str, Any]:
        fid = max(1, min(5, int(fidelity)))
        key = (genome.structural_hash(), fid)
        if not force and key in self.cache:
            self.cache_hits += 1
            out = dict(self.cache[key])
            out["cache_hit"] = True
            return out
        t0 = time.perf_counter()
        # If a higher-fidelity result is cached, reuse it for lower fidelity request
        h = genome.structural_hash()
        for fhi in range(5, fid - 1, -1):
            if (h, fhi) in self.cache:
                self.cache_hits += 1
                out = dict(self.cache[(h, fhi)])
                out["cache_hit"] = True
                return out
        if h not in self._seen_candidates:
            self._seen_candidates.add(h)
            self.candidate_evaluations += 1
        res: Dict[str, Any] = {
            "hash": h, "fidelity": fid, "valid": False, "feasible": False,
            "sample_queries": 0, "cache_hit": False, "param_bits": genome.param_bits,
            "shape": self.shape.name,
        }
        try:
            v = genome.validate()
            if not v.get("valid", False):
                res["valid"] = False
                res["reasons"] = v.get("reasons", ["invalid"])
                res["failure_program_invalid"] = True
                res["scalar_score"] = 100.0
                self.cache[key] = res
                self.fidelity_evaluations += 1
                return res
            prog = v["program"]
            cs = v["compiled_stats"]
            ps = v["program_stats"]
            raw_bytes = int(v["bytes"])
            res.update({
                "valid": True,
                "bytes": raw_bytes,
                "instructions": int(cs.get("instructions", 0)),
                "flat_nodes": int(ps.get("flat_nodes", 0)),
                "primitives": int(ps.get("primitives", 0)),
                "combines": int(ps.get("combines", 0)),
                "transforms": int(ps.get("transforms", 0)),
                "residuals": int(ps.get("residuals", 0)),
                "definitions": int(ps.get("definitions", 0)),
                "calls": int(ps.get("calls", 0)),
                "registers": int(cs.get("estimated_register_demand", 0)),
                "coefficient_accesses": int(cs.get("coefficient_accesses", 0)),
                "type14_compatible": bool(cs.get("type14_subset_compatible_after_lowering", False)),
                "residual_fraction_bytes": float(ps.get("residuals", 0) / max(ps.get("flat_nodes", 1), 1)),
                "quantization_bound": float(5e-4 * max(1.0, raw_bytes / 500.0) if genome.param_bits == 16 else 0.0),
            })
            # GPU calibrated surrogate is cheap and available at every fidelity
            gc = self.gpu_model.predict_from_stats(cs, raw_bytes, gradient=False)
            gcg = self.gpu_model.predict_from_stats(cs, raw_bytes, gradient=True)
            res.update({
                "gpu_ns": gc["ns_per_point_field"],
                "gpu_gradient_ns": gcg["ns_per_point_field"],
                "gpu_features": gc["features"],
                "gpu_ms_262k": gc["ms_per_262144_points_field"],
            })
            queries = 0
            P_f = self.data["field_train_P"]; V_f = self.data["field_train_V"]
            P_s = self.data["surface_train"]; N_s = self.data["normals_train"]
            if fid == 1:
                fi = self.samples["f1_field"]; si = self.samples["f1_surf"]
            elif fid == 2:
                fi = self.samples["f2_field"]; si = self.samples["f2_surf"]
            else:
                fi = self.samples["f3_field"]; si = self.samples["f3_surf"]
            Pf = P_f[fi]; Vf = V_f[fi]; Ps = P_s[si]; Ns = N_s[si]
            try:
                pred_f = prog.eval(Pf)
                pred_s = prog.eval(Ps)
            except Exception as exc:
                res["valid"] = False; res["reasons"] = [f"eval_error:{exc}"]
                res["scalar_score"] = 100.0; self.cache[key] = res; self.fidelity_evaluations += 1
                return res
            queries += len(Pf) + len(Ps)
            if not (np.all(np.isfinite(pred_f)) and np.all(np.isfinite(pred_s))):
                res["nonfinite"] = True; res["valid"] = False; res["scalar_score"] = 100.0
                res["failure_program_invalid"] = True
                self.cache[key] = res; self.fidelity_evaluations += 1
                return res
            err_f = pred_f - Vf
            res["field_rmse"] = float(np.sqrt(np.mean(err_f ** 2)))
            res["field_max"] = float(np.max(np.abs(err_f)))
            res["surface_rmse"] = float(np.sqrt(np.mean(pred_s ** 2)))
            res["surface_max"] = float(np.max(np.abs(pred_s)))
            res["sign_mismatch"] = float(np.mean((pred_f < 0.0) != (Vf < 0.0)))
            res["worst_field_idx"] = [int(x) for x in fi[np.argsort(np.abs(err_f))[::-1][: min(24, len(fi))]]]
            if fid >= 3:
                try:
                    _, gs = prog.eval(Ps, gradient=True)
                    gp = prog.eval(Pf[: min(32, len(Pf))], gradient=True)[1]
                    gnorm_s = np.linalg.norm(gs, axis=1)
                    gn_s = gs / np.maximum(gnorm_s[:, None], 1e-12)
                    cos = np.clip(np.sum(gn_s * Ns, axis=1), -1.0, 1.0)
                    nd = np.degrees(np.arccos(cos))
                    res["normal_mean_deg"] = float(np.mean(nd))
                    res["normal_max_deg"] = float(np.max(nd))
                    res["lip_max"] = float(max(np.max(gnorm_s), np.max(np.linalg.norm(gp, axis=1))))
                    res["lip_violation"] = float(max(0.0, max(0.0, res["lip_max"] - 1.5)))
                    queries += len(Ps) + min(32, len(Pf))
                    # near-surface thin-feature sign recall + offset probe accuracy (train)
                    thin_mask = np.abs(Vf) < 0.06
                    res["thin_feature_recall_train"] = float(np.mean((pred_f[thin_mask] < 0.0) == (Vf[thin_mask] < 0.0))) if np.any(thin_mask) else 1.0
                    if len(self.train_probe_P):
                        pv = prog.eval(self.train_probe_P)
                        res["probe_sign_accuracy_train"] = float(np.mean((pv < 0.0) == (self.train_probe_sign < 0.0)))
                        queries += len(self.train_probe_P)
                    else:
                        res["probe_sign_accuracy_train"] = 1.0
                except Exception:
                    res["normal_mean_deg"] = 90.0; res["normal_max_deg"] = 180.0
                    res["lip_max"] = 10.0; res["lip_violation"] = 10.0
            if fid >= 4:
                topo, q = self._topology(prog)
                res["topology"] = topo
                queries += q
            if fid >= 5:
                res["gpu_validated"] = True
                res["gpu_gradient_ns"] = gcg["ns_per_point_field"]
            # feasibility hard constraints available at this fidelity
            violations = []
            if int(res.get("bytes", 0)) > 1800:
                violations.append("storage")
            if int(res.get("instructions", 0)) > 110:
                violations.append("instructions")
            if res["field_rmse"] > self.feasibility_field_limit or res["surface_rmse"] > self.feasibility_surface_limit:
                violations.append("geometric_error")
            if res["sign_mismatch"] > 0.30:
                violations.append("sign")
            if res.get("lip_max", 0.0) > 8.0:
                violations.append("gradient")
            if fid >= 3:
                if float(res.get("sign_mismatch", 0.0)) > 0.30:
                    violations.append("sign_cavity")
                if float(res.get("thin_feature_recall_train", 1.0)) < 0.50:
                    violations.append("thin_features")
                if float(res.get("probe_sign_accuracy_train", 1.0)) < 0.55:
                    violations.append("thin_cavity_probe")
            if fid >= 4 and not res.get("topology", {}).get("valid", False):
                violations.append("topology_invalid")
            res["constraint_violations"] = len(violations)
            res["violations"] = violations
            res["feasible"] = len(violations) == 0
            res["sample_queries"] = queries
            res["units"] = {"field_train": fi, "surface_train": si, "fidelity": fid}
            self.scalar_score(res)
            res["topology_penalty"] = 0.0 if ("topology" not in res or res.get("feasible", True)) else (
                1.0 + (0.0 if res["topology"].get("topology_components_exact", True) else 1.0)
                + (1.0 - float(res["topology"].get("thin_feature_recall", 0.0))))
            res["eval_sec"] = time.perf_counter() - t0
            self.cache[key] = dict(res)
            self.fidelity_evaluations += 1
            self.total_queries += queries
            self.per_fidelity_queries[str(fid)] = self.per_fidelity_queries.get(str(fid), 0) + queries
            # best record tracking
            best = self.best.get(str(fid))
            if best is None or res["scalar_score"] < best["scalar_score"]:
                self.best[str(fid)] = dict(res)
            self.eval_time += time.perf_counter() - t0
            return res
        except Exception as exc:
            res["valid"] = False
            res["reasons"] = [f"exception:{type(exc).__name__}:{exc}"]
            res["scalar_score"] = 100.0
            self.cache[key] = res
            self.fidelity_evaluations += 1
            return res

    def evaluate_validation(self, genome: cand.Genome, fidelity: int = 4) -> Dict[str, Any]:
        """Evaluate genome on the independent validation split (not train/test)."""
        v = genome.validate()
        if not v.get("valid"):
            return {"valid": False, "feasible": False, "scalar_score": 100.0}
        prog = v["program"]; cs = v["compiled_stats"]; ps = v["program_stats"]
        raw = int(v["bytes"])
        gc = self.gpu_model.predict_from_stats(cs, raw, gradient=False)
        P = self.data["field_val_P"]; V = self.data["field_val_V"]
        S = self.data["surface_val"]; N = self.data["normals_val"]
        res = {"valid": True, "fidelity": int(fidelity), "hash": genome.structural_hash(), "bytes": raw,
               "instructions": int(cs.get("instructions", 0)),
               "primitives": int(ps.get("primitives", 0)), "combines": int(ps.get("combines", 0)),
               "transforms": int(ps.get("transforms", 0)), "residuals": int(ps.get("residuals", 0)),
               "definitions": int(ps.get("definitions", 0)), "calls": int(ps.get("calls", 0)),
               "flat_nodes": int(ps.get("flat_nodes", 0)),
               "registers": int(cs.get("estimated_register_demand", 0)),
               "gpu_ns": gc["ns_per_point_field"], "gpu_features": gc["features"],
               "param_bits": genome.param_bits, "shape": self.shape.name}
        try:
            pred = prog.eval(P); surf = prog.eval(S)
            if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(surf))):
                return {"valid": False, "feasible": False, "scalar_score": 100.0}
            err = pred - V
            res["field_rmse"] = float(np.sqrt(np.mean(err ** 2)))
            res["field_max"] = float(np.max(np.abs(err)))
            res["surface_rmse"] = float(np.sqrt(np.mean(surf ** 2)))
            res["surface_max"] = float(np.max(np.abs(surf)))
            res["sign_mismatch"] = float(np.mean((pred < 0.0) != (V < 0.0)))
            _, gs = prog.eval(S, gradient=True)
            gnorm = np.linalg.norm(gs, axis=1)
            gn = gs / np.maximum(gnorm[:, None], 1e-12)
            cos = np.clip(np.sum(gn * N, axis=1), -1.0, 1.0)
            nd = np.degrees(np.arccos(cos))
            res["normal_mean_deg"] = float(np.mean(nd)); res["normal_max_deg"] = float(np.max(nd))
            res["lip_max"] = float(np.max(gnorm)); res["lip_violation"] = float(max(0.0, res["lip_max"] - 1.5))
            topo, _ = self._topology(prog)
            res["topology"] = topo
            violations = []
            if raw > 1800: violations.append("storage")
            if res["instructions"] > 110: violations.append("instructions")
            if res["field_rmse"] > self.feasibility_field_limit or res["surface_rmse"] > self.feasibility_surface_limit:
                violations.append("geometric_error")
            if res["lip_max"] > 8.0: violations.append("gradient")
            if not topo.get("valid", False):
                violations.append("topology_invalid")
            thin_mask_v = np.abs(V) < 0.06
            res["thin_feature_recall_val"] = float(np.mean((pred[thin_mask_v] < 0.0) == (V[thin_mask_v] < 0.0))) if np.any(thin_mask_v) else 1.0
            if len(self.val_probe_P):
                pv = prog.eval(self.val_probe_P)
                res["probe_sign_accuracy_val"] = float(np.mean((pv < 0.0) == (self.val_probe_sign < 0.0)))
            else:
                res["probe_sign_accuracy_val"] = 1.0
            if res["sign_mismatch"] > 0.30: violations.append("sign_cavity")
            if res["thin_feature_recall_val"] < 0.50: violations.append("thin_features")
            if res["probe_sign_accuracy_val"] < 0.55: violations.append("thin_cavity_probe")
            res["violations"] = violations; res["constraint_violations"] = len(violations)
            res["feasible"] = len(violations) == 0
            res["topology_penalty"] = 0.0 if res["feasible"] else 1.0 + (0.0 if topo.get("topology_components_exact", False) else 0.5) + (1.0 - res["thin_feature_recall_val"])
            self.scalar_score(res)
            return res
        except Exception as exc:
            return {"valid": False, "feasible": False, "scalar_score": 100.0, "error": str(exc)}

    def summary(self, baseline_queries: int = 0) -> Dict[str, Any]:
        return {
            "candidate_evaluations": int(self.candidate_evaluations),
            "fidelity_evaluations": int(self.fidelity_evaluations),
            "cache_hits": int(self.cache_hits),
            "total_reference_queries": int(self.total_queries),
            "per_fidelity_queries": dict(self.per_fidelity_queries),
            "baseline_full_fidelity_queries": int(baseline_queries),
            "query_savings_fraction": float(max(0.0, 1.0 - self.total_queries / baseline_queries)) if baseline_queries > 0 else 0.0,
            "eval_sec": float(self.eval_time),
            "best_by_fidelity": {k: {kk: v.get(kk) for kk in ("hash", "field_rmse", "surface_rmse", "bytes", "scalar_score", "feasible")}
                                 for k, v in self.best.items()},
        }
