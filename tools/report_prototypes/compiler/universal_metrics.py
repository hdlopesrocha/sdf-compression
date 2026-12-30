#!/usr/bin/env python3
"""Independent geometric/topological/error-budget metrics for USIR candidates."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

import universal_ir as uir
import universal_eval as ue
import universal_frontends as uf


def _components(occ: np.ndarray) -> int:
    dims = occ.shape
    visited = np.zeros(dims, dtype=bool)
    ncomp = 0
    nbrs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    flat_occ = occ.ravel()
    for start in np.nonzero(flat_occ)[0]:
        if visited.ravel()[start]:
            continue
        ncomp += 1
        stack = [int(start)]
        visited.ravel()[start] = True
        while stack:
            idx = stack.pop()
            iz, iy, ix = np.unravel_index(idx, dims)
            for dx, dy, dz in nbrs:
                nx, ny, nz = ix + dx, iy + dy, iz + dz
                if 0 <= nx < dims[2] and 0 <= ny < dims[1] and 0 <= nz < dims[0]:
                    j = (nz, ny, nx)
                    if occ[j] and not visited[j]:
                        visited[j] = True
                        stack.append(int(np.ravel_multi_index(j, dims)))
    return ncomp


def _cavities(occ: np.ndarray) -> int:
    # outside background components not touching boundary
    out = ~occ
    dims = out.shape
    visited = np.zeros(dims, dtype=bool)
    n_open = 0
    n_closed = 0
    nbrs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for start in np.nonzero(out.ravel())[0]:
        if visited.ravel()[start]:
            continue
        stack = [int(start)]
        visited.ravel()[start] = True
        touch = False
        while stack:
            idx = stack.pop()
            iz, iy, ix = np.unravel_index(idx, dims)
            if ix in (0, dims[2] - 1) or iy in (0, dims[1] - 1) or iz in (0, dims[0] - 1):
                touch = True
            for dx, dy, dz in nbrs:
                nx, ny, nz = ix + dx, iy + dy, iz + dz
                if 0 <= nx < dims[2] and 0 <= ny < dims[1] and 0 <= nz < dims[0]:
                    j = (nz, ny, nx)
                    if out[j] and not visited[j]:
                        visited[j] = True
                        stack.append(int(np.ravel_multi_index(j, dims)))
        if touch:
            n_open += 1
        else:
            n_closed += 1
    return n_closed


_TOPO_CACHE: Dict[str, Dict[str, Any]] = {}


def _ref_topology_metrics(name: str):
    if name in _TOPO_CACHE:
        return _TOPO_CACHE[name]
    fn = uf.ref_fn(name)
    n = 14
    ax = np.linspace(-uf.DOMAIN_HALF, uf.DOMAIN_HALF, n)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    V = fn(P).reshape(n, n, n)
    occ = V < 0.0
    out = _TOPO_CACHE[name] = {
        "P": P, "V": V, "occ": occ, "components": _components(occ),
        "cavities": _cavities(occ), "thin_mask": np.abs(V) < 0.05,
    }
    return out


def make_validation_split(name: str, n_field: int = 360, n_surface: int = 110) -> Dict[str, np.ndarray]:
    """Compiler-visible validation split, disjoint by construction from test split seeds."""
    key = (name, "val", n_field, n_surface)
    if key in make_validation_split._cache:
        return make_validation_split._cache[key]
    fn = uf.ref_fn(name)
    seed = uf._seed_for(name)
    rng = np.random.default_rng(seed + 9001)
    P_field = rng.uniform(-uf.DOMAIN_HALF, uf.DOMAIN_HALF, size=(n_field, 3))
    V_field = fn(P_field)
    Sp = uf._sample_surface_grid(uf.REFERENCE_DEFS[name].get("parts"), name, n_surface,
                                 np.random.default_rng(seed + 9002))
    N = uf.fp.fd_gradient(fn, Sp, eps=1e-4)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    Pnear = np.clip(Sp + rng.uniform(-0.07, 0.07, size=(len(Sp), 1)) * N,
                    -uf.DOMAIN_HALF, uf.DOMAIN_HALF)
    out = {"field_P": np.concatenate([P_field, Pnear], axis=0),
           "field_V": fn(np.concatenate([P_field, Pnear], axis=0)),
           "surface_P": Sp, "surface_normal": N}
    make_validation_split._cache[key] = out
    return out
make_validation_split._cache = {}


def geometric_metrics(module: uir.Module, name: str, split: Dict[str, np.ndarray],
                      root: str = "field", lod: Optional[int] = None,
                      compute_normal: bool = True) -> Dict[str, Any]:
    fn = uf.ref_fn(name)
    P = split["field_P"]; Vref = split.get("field_V")
    if Vref is None:
        Vref = fn(P)
    S = split["surface_P"]; Nref = split.get("surface_normal")
    if Nref is None:
        g = uf.fp.fd_gradient(fn, S, eps=1e-4)
        Nref = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    t0 = time.perf_counter()
    try:
        vals = np.asarray(ue.evaluate(module, P, root=root, lod=lod), dtype=np.float64)
        surf = np.asarray(ue.evaluate(module, S, root=root, lod=lod), dtype=np.float64)
    except Exception as exc:
        return {"valid": False, "error": str(exc)}
    if not (np.all(np.isfinite(vals)) and np.all(np.isfinite(surf))):
        return {"valid": False, "error": "non-finite evaluation"}
    err = vals - Vref
    field_rmse = float(np.sqrt(np.mean(err * err)))
    field_max = float(np.max(np.abs(err)))
    surface_rmse = float(np.sqrt(np.mean(surf * surf)))
    surface_max = float(np.max(np.abs(surf)))
    sign_mismatch = float(np.mean((vals < 0.0) != (Vref < 0.0)))
    # thin feature recall on reference thin band (test field + uniform grid)
    topo_ref = _ref_topology_metrics(name)
    ref_thin = topo_ref["thin_mask"]
    pred_grid = np.asarray(ue.evaluate(module, topo_ref["P"], root=root, lod=lod), dtype=np.float64)
    if not np.all(np.isfinite(pred_grid)):
        return {"valid": False, "error": "non-finite topology grid"}
    pred_occ = pred_grid.reshape(topo_ref["occ"].shape) < 0.0
    inter = float(np.sum(pred_occ & topo_ref["occ"]))
    union = float(np.sum(pred_occ | topo_ref["occ"]))
    iou = inter / max(union, 1.0)
    thin_recall = float(np.mean((pred_occ == topo_ref["occ"])[ref_thin])) if np.any(ref_thin) else 1.0
    pred_comp = _components(pred_occ)
    pred_cav = _cavities(pred_occ)
    topology_exact = bool(pred_comp == topo_ref["components"] and pred_cav == topo_ref["cavities"])
    metrics = {
        "valid": True,
        "field_rmse": field_rmse, "field_max": field_max,
        "surface_rmse": surface_rmse, "surface_max": surface_max,
        "sign_mismatch": sign_mismatch,
        "occupancy_iou": float(iou), "thin_feature_recall": thin_recall,
        "components_pred": int(pred_comp), "components_ref": int(topo_ref["components"]),
        "cavities_pred": int(pred_cav), "cavities_ref": int(topo_ref["cavities"]),
        "topology_exact": topology_exact,
    }
    if compute_normal:
        try:
            v_s, g_s = ue.evaluate(module, S, root=root, want_grad=True, lod=lod)
            if not np.all(np.isfinite(g_s)):
                raise ValueError("nonfinite gradient")
            gn = np.linalg.norm(g_s, axis=1, keepdims=True)
            n_pred = g_s / np.maximum(gn, 1e-12)
            cosang = np.clip(np.sum(n_pred * Nref, axis=1), -1.0, 1.0)
            ang = np.degrees(np.arccos(cosang))
            metrics.update({
                "normal_mean_deg": float(np.mean(ang)),
                "normal_p95_deg": float(np.percentile(ang, 95)),
                "normal_max_deg": float(np.max(ang)),
                "gradient_max_norm": float(np.max(gn)),
                "gradient_rms_error": float(np.sqrt(np.mean(np.sum((g_s - uf.fp.fd_gradient(fn, S, eps=1e-4)) ** 2, axis=1)))),
            })
        except Exception as exc:
            metrics.update({"normal_mean_deg": None, "normal_p95_deg": None, "normal_max_deg": None,
                            "gradient_max_norm": None, "gradient_rms_error": None,
                            "normal_error": str(exc)})
    # declared bounds vs measured validation error
    root_meta = module.nodes[module.roots[root]].meta
    declared_eb = float(root_meta.get("error_bound", 0.0))
    metrics["declared_error_bound"] = declared_eb
    metrics["declared_error_class"] = root_meta.get("error_class")
    metrics["declared_lipschitz"] = float(root_meta.get("lipschitz", 1.0))
    metrics["declared_semantics"] = root_meta.get("semantics")
    metrics["declared_distance"] = root_meta.get("distance")
    metrics["declared_zero_set"] = root_meta.get("zero_set")
    metrics["declared_precision"] = root_meta.get("precision")
    metrics["declared_lods"] = int(root_meta.get("lods", 1))
    metrics["declared_ray_step_safe"] = bool(root_meta.get("ray_step_safe", True))
    # For empirical bounds, compare measured validation max to declared value; exact/semantic
    # zero-error classes cannot be judged by field magnitude if distance semantics differ.
    if root_meta.get("error_class") in ("exact", "zero_set_exact"):
        metrics["bound_ratio"] = 0.0 if field_max <= 1e-9 else None
        metrics["bound_satisfied"] = True
    else:
        metrics["bound_ratio"] = float(field_max / max(declared_eb, 1e-12)) if declared_eb > 0 else (0.0 if field_max == 0 else float("inf"))
        metrics["bound_satisfied"] = bool(field_max <= declared_eb + 1e-9)
    if metrics.get("gradient_max_norm") is not None:
        metrics["lipschitz_ratio"] = float(metrics["gradient_max_norm"] / max(metrics["declared_lipschitz"], 1e-12))
    metrics["eval_sec_metric"] = time.perf_counter() - t0
    return metrics


def lod_metrics(module: uir.Module, name: str, split: Dict[str, np.ndarray],
                root: str = "field", max_levels: int = 8) -> Dict[str, Any]:
    """Evaluate progressive LOD states and adjacent linear field interpolation quality."""
    lods_decl = int(module.nodes[module.roots[root]].meta.get("lods", 1))
    if lods_decl <= 1:
        return {"lod_levels": 1, "lod_applicable": False,
                "lod_interp_error_max": None, "lod_interp_error_mean": None,
                "lod_monotone": None, "lod_states": []}
    fn = uf.ref_fn(name)
    P = split["field_P"]
    Vref = split.get("field_V")
    if Vref is None: Vref = fn(P)
    nlev = min(max_levels, lods_decl)
    states = []
    vals = []
    for k in range(nlev):
        v = np.asarray(ue.evaluate(module, P, root=root, lod=k), dtype=np.float64)
        vals.append(v)
        if not np.all(np.isfinite(v)):
            return {"lod_levels": nlev, "lod_applicable": True, "lod_interp_error_max": None,
                    "lod_interp_error_mean": None, "lod_monotone": False, "lod_nonfinite": True}
        rmse = float(np.sqrt(np.mean((v - Vref) ** 2)))
        mx = float(np.max(np.abs(v - Vref)))
        states.append({"level": k, "field_rmse": rmse, "field_max": mx})
    interp_max = []
    interp_mean = []
    for k in range(nlev - 1):
        for alpha in (0.25, 0.5, 0.75):
            vi = (1.0 - alpha) * vals[k] + alpha * vals[k + 1]
            interp_max.append(float(np.max(np.abs(vi - Vref))))
            interp_mean.append(float(np.mean(np.abs(vi - Vref))))
    rmses = [s["field_rmse"] for s in states]
    monotone = all(rmses[i + 1] <= rmses[i] + 1e-9 for i in range(len(rmses) - 1))
    return {"lod_levels": nlev, "lod_applicable": True,
            "lod_interp_error_max": float(max(interp_max)) if interp_max else 0.0,
            "lod_interp_error_mean": float(max(interp_mean)) if interp_mean else 0.0,
            "lod_monotone": bool(monotone), "lod_states": states,
            "lod_nonfinite": False}


def ray_metrics(cpu_fn, ref_fn, width: int = 96, height: int = 72,
                step_factor: float = 1.0, ref_step_factor: float = 1.0) -> Dict[str, Any]:
    import universal_backends as ub
    hit_ref = ub.cpu_ray_march(ref_fn, width, height, step_factor=ref_step_factor)
    hit_pred = ub.cpu_ray_march(cpu_fn, width, height, step_factor=step_factor)
    mask_ref = hit_ref >= 0
    mask_pred = hit_pred >= 0
    union = int(np.sum(mask_ref | mask_pred)); inter = int(np.sum(mask_ref & mask_pred))
    hit_iou = inter / max(union, 1) if union else 1.0
    both = mask_ref & mask_pred
    depth_rmse = float(np.sqrt(np.mean((hit_pred[both] - hit_ref[both]) ** 2))) if np.any(both) else None
    depth_max = float(np.max(np.abs(hit_pred[both] - hit_ref[both]))) if np.any(both) else None
    return {"ray_hit_iou": float(hit_iou), "ray_depth_rmse": depth_rmse,
            "ray_depth_max": depth_max, "ray_hit_fraction_pred": float(np.mean(mask_pred)),
            "ray_hit_fraction_ref": float(np.mean(mask_ref)),
            "ray_agreement": float(np.mean(mask_ref == mask_pred))}
