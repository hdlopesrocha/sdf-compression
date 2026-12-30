#!/usr/bin/env python3
"""Hierarchical structural segmentation of surface samples.

Uses normal/curvature/PCA features and deterministic feature-space 2-means
splits to build a bounded hierarchy of geometric regions, then fits primitive
explanations to leaves on representative shapes.  No object-specific semantic
labels are used.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sdf_grammar as sg
import primitive_discovery as pd
from geometry_features import estimate_curvature, pca_features


def _segment_features(P: np.ndarray, N: np.ndarray, C: np.ndarray) -> np.ndarray:
    spatial_scale = max(float(np.std(P)), 1e-6)
    curv_scale = max(float(np.std(C[:, 0])), 1e-3)
    pos = P / spatial_scale * 0.60
    nrm = N * 0.35
    curv = np.clip(C[:, 0:1] / curv_scale, -3.0, 3.0) * 0.15
    return np.concatenate([pos, nrm, curv], axis=1)


def _kmeans2_features(P: np.ndarray, N: np.ndarray, C: np.ndarray,
                      rng: np.random.Generator) -> np.ndarray:
    X = _segment_features(P, N, C)
    # deterministic kmeans++ with two seeds
    d2 = np.sum((X - X[0]) ** 2, axis=1)
    probs = d2 / max(np.sum(d2), 1e-12)
    i1 = int(rng.choice(len(X), p=probs)) if np.sum(d2) > 1e-12 else 0
    centers = np.stack([X[0], X[i1]], axis=0)
    labels = np.zeros(len(X), dtype=np.int32)
    for it in range(15):
        dist = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new = np.argmin(dist, axis=1)
        if np.array_equal(new, labels) and it > 0:
            break
        labels = new
        for j in range(2):
            m = labels == j
            if np.any(m):
                centers[j] = X[m].mean(axis=0)
    return labels


def _region_stats(P: np.ndarray, N: np.ndarray, C: np.ndarray) -> Dict[str, Any]:
    pca = pca_features(P)
    nmat = N.T @ N / max(len(N), 1)
    neig = np.sort(np.linalg.eigvalsh(nmat))[::-1]
    return {
        "points": int(len(P)),
        "anisotropy": float(pca["anisotropy"]),
        "planarity": float(pca["planarity"]),
        "sphericity": float(pca["sphericity"]),
        "normal_cov_eigenvalues": neig.tolist(),
        "normal_spread": float(1.0 - np.mean(N @ N.T) / max(len(N), 1)),
        "curvature_abs_mean": float(np.mean(np.abs(C[:, 0]))),
        "curvature_std": float(np.std(C[:, 0])),
        "concave_fraction": float(np.mean(C[:, 0] < -1e-3)),
        "convex_fraction": float(np.mean(C[:, 0] > 1e-3)),
    }


def _cluster_scatter(P: np.ndarray, N: np.ndarray, C: np.ndarray, labels: np.ndarray) -> float:
    X = _segment_features(P, N, C)
    total = 0.0
    for j in range(2):
        m = labels == j
        if not np.any(m):
            continue
        xj = X[m]
        total += float(np.sum((xj - xj.mean(axis=0)) ** 2))
    return total / max(len(X), 1)


def segment_hierarchy(data: Dict[str, Any], max_depth: int = 3,
                      min_points: int = 36, max_leaves: int = 8,
                      curvature: Optional[np.ndarray] = None,
                      split_gain_threshold: float = 0.10,
                      shape: Any = None,
                      fit_stop_threshold: float = 0.020,
                      stop_if_fit: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    P = np.asarray(data["surface_detect"], dtype=np.float64)
    N = np.asarray(data["normals_detect"], dtype=np.float64)
    if curvature is None:
        curvature = estimate_curvature(P, N, k=8)
    C = np.asarray(curvature, dtype=np.float64)
    rng = np.random.default_rng(83021)
    next_id = [0]
    leaves: List[Dict[str, Any]] = []

    def build(idx: np.ndarray, depth: int) -> Dict[str, Any]:
        node_id = next_id[0]; next_id[0] += 1
        p = P[idx]; nn = N[idx]; cc = C[idx]
        node = {"id": node_id, "depth": depth, "indices": idx,
                "stats": _region_stats(p, nn, cc), "children": []}
        if depth >= max_depth or len(idx) < 2 * min_points or len(leaves) >= max_leaves:
            leaves.append(node)
            return node
        if stop_if_fit and shape is not None:
            try:
                match = pd.discover_primitive_match(shape, p, nn, refine=False)
                if match is not None and match["surface_rmse"] <= fit_stop_threshold and match["normal_mean_deg"] <= 8.0:
                    node["primitive_stop"] = {"op": match["op"],
                                             "surface_rmse": match["surface_rmse"],
                                             "normal_mean_deg": match["normal_mean_deg"]}
                    leaves.append(node)
                    return node
            except Exception:
                pass
        labels = _kmeans2_features(p, nn, cc, rng)
        c0, c1 = int(np.sum(labels == 0)), int(np.sum(labels == 1))
        if min(c0, c1) < min_points:
            leaves.append(node)
            return node
        X_node = _segment_features(p, nn, cc)
        base_scatter = float(np.mean(np.sum((X_node - X_node.mean(axis=0)) ** 2, axis=1)))
        child_scatter = _cluster_scatter(p, nn, cc, labels)
        gain = (base_scatter - child_scatter) / max(base_scatter, 1e-9)
        node["split_gain"] = float(gain)
        if gain < split_gain_threshold:
            leaves.append(node)
            return node
        idx0 = idx[labels == 0]; idx1 = idx[labels == 1]
        node["children"] = [build(idx0, depth + 1), build(idx1, depth + 1)]
        return node

    root = build(np.arange(len(P)), 0)
    # attach leaf point/normal/curvature arrays for downstream fitting
    for leaf in leaves:
        leaf["points"] = P[leaf["indices"]]
        leaf["normals"] = N[leaf["indices"]]
        leaf["curvature_array"] = C[leaf["indices"]]
    depths = []
    def walk(nd):
        depths.append(nd["depth"]); 1
        for ch in nd["children"]:
            walk(ch)
    walk(root)
    return {
        "root": root,
        "leaves": leaves,
        "leaf_count": len(leaves),
        "node_count": next_id[0],
        "max_depth_reached": max(depths) if depths else 0,
        "curvature": C,
        "runtime_sec": time.perf_counter() - t0,
    }


def fit_leaf_primitives(shape: Any, segmentation: Dict[str, Any],
                        families: Sequence[str] = pd.PRIMITIVE_FAMILIES,
                        refine: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    leaf_results = []
    weighted_sq = 0.0
    weighted_n = 0
    for leaf in segmentation["leaves"]:
        p = leaf["points"]; nn = leaf["normals"]
        match = pd.discover_primitive_match(shape, p, nn, families=families,
                                            refine=refine, top_refine=1)
        if match is None:
            leaf_results.append({"leaf_id": leaf["id"], "points": len(p), "primitive": None,
                                 "surface_rmse": float("inf")})
            continue
        leaf_results.append({
            "leaf_id": leaf["id"], "points": int(len(p)),
            "primitive": match["op"], "params": list(match["params"]),
            "surface_rmse": match["surface_rmse"],
            "normal_mean_deg": match["normal_mean_deg"],
            "objective": match["objective"],
        })
        weighted_sq += (match["surface_rmse"] ** 2) * len(p)
        weighted_n += len(p)
    # root single-primitive comparison
    P_all = np.concatenate([l["points"] for l in segmentation["leaves"]], axis=0)
    N_all = np.concatenate([l["normals"] for l in segmentation["leaves"]], axis=0)
    root_match = pd.discover_primitive_match(shape, P_all, N_all, families=families,
                                             refine=refine, top_refine=1)
    leaf_types: Dict[str, int] = {}
    for r in leaf_results:
        if r.get("primitive"):
            leaf_types[r["primitive"]] = leaf_types.get(r["primitive"], 0) + 1
    return {
        "leaves": leaf_results,
        "leaf_primitive_counts": dict(sorted(leaf_types.items())),
        "weighted_leaf_surface_rmse": float(math.sqrt(weighted_sq / max(weighted_n, 1))),
        "root_single_primitive": root_match["op"] if root_match else None,
        "root_single_surface_rmse": root_match["surface_rmse"] if root_match else float("inf"),
        "root_single_normal_deg": root_match["normal_mean_deg"] if root_match else float("inf"),
        "runtime_sec": time.perf_counter() - t0,
    }


def summarize_segmentation(dataset: Dict[str, Any], max_depth: int = 3,
                           fit_names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    per_shape = {}
    fitted = {}
    for name, data in dataset.items():
        curv = None
        if name in (fit_names or []):
            curv = estimate_curvature(data["surface_detect"], data["normals_detect"], k=8)
        seg = segment_hierarchy(data, max_depth=max_depth, curvature=curv, shape=data["shape"])
        per_shape[name] = {
            "leaf_count": seg["leaf_count"], "node_count": seg["node_count"],
            "max_depth_reached": seg["max_depth_reached"],
            "runtime_sec": seg["runtime_sec"],
            "leaf_stats": [{"leaf_id": l["id"], "depth": l["depth"],
                            "points": l["stats"]["points"],
                            "anisotropy": l["stats"]["anisotropy"],
                            "curvature_abs_mean": l["stats"]["curvature_abs_mean"]}
                           for l in seg["leaves"]],
        }
        if fit_names and name in fit_names:
            fit = fit_leaf_primitives(data["shape"], seg, refine=True)
            fitted[name] = fit
            per_shape[name]["leaf_primitive_counts"] = fit["leaf_primitive_counts"]
            per_shape[name]["weighted_leaf_surface_rmse"] = fit["weighted_leaf_surface_rmse"]
            per_shape[name]["root_single_primitive"] = fit["root_single_primitive"]
            per_shape[name]["root_single_surface_rmse"] = fit["root_single_surface_rmse"]
    return {"per_shape": per_shape, "fitted_details": fitted}
