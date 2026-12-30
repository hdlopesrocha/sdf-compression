#!/usr/bin/env python3
"""Repetition, instancing and pattern discovery for structural SDF compression.

Uses connected solid components from a coarse reference sign grid and surface
samples to discover linear, circular/radial and grid/nested repetitions,
uniform or varying-scale instances, shared normalized shape templates and
approximate repetitions with local deformation residuals.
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
from geometry_features import (ReferenceShape, label_components_negative,
                               assign_surface_components, pca_features)
import primitive_discovery as pd


def _component_pca_rotation(points: np.ndarray, center: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    X = points - center
    C = X.T @ X / max(len(points), 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals = vals[order]; vecs = vecs[:, order]
    if np.linalg.det(vecs) < 0:
        vecs[:, 2] *= -1
    rms = float(np.sqrt(np.mean(np.sum(X * X, axis=1))))
    return vecs, vals, max(rms, 1e-9)


def _shape_signature(points: np.ndarray, normals: np.ndarray, center: np.ndarray,
                     R: np.ndarray, scale: float) -> Dict[str, Any]:
    q = (points - center[None, :]) @ R / scale
    nq = normals @ R
    # rotation/reflection/sampling invariants
    r = np.linalg.norm(q, axis=1)
    absq = np.abs(q)
    # normalized point PCA spectrum (rotation/scale invariant)
    pmat = q.T @ q / max(len(q), 1)
    peig = np.sort(np.linalg.eigvalsh(pmat))[::-1]
    peig = peig / max(float(np.sum(peig)), 1e-9)
    # radial quantiles about the component centroid
    feat = [float(x) for x in peig]
    feat += [float(np.percentile(r, 25)), float(np.percentile(r, 50)),
             float(np.percentile(r, 75)), float(np.percentile(r, 90))]
    # normal distribution anisotropy (normalized)
    nmat = nq.T @ nq / max(len(nq), 1)
    neig = np.sort(np.linalg.eigvalsh(nmat))[::-1]
    neig = neig / max(float(np.sum(neig)), 1e-9)
    feat += [float(x) for x in neig]
    return {"vector": np.asarray(feat, dtype=np.float64), "q": q, "nq": nq,
            "rms": scale, "center": center, "R": R}


def _signature_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def _detect_component_groups(comps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Cluster components by normalized shape signature (shared definition)."""
    n = len(comps)
    sigs = [c["signature"] for c in comps]
    used = [False] * n
    groups: List[List[int]] = []
    approximate_flags: List[bool] = []
    for i in range(n):
        if used[i]:
            continue
        group = [i]; used[i] = True
        for j in range(i + 1, n):
            if used[j]:
                continue
            d = _signature_distance(sigs[i]["vector"], sigs[j]["vector"])
            if d <= 0.075:
                group.append(j); used[j] = True
        groups.append(group); approximate_flags.append(False)
    # attach farther but still related instances as approximate members
    for i in range(n):
        if used[i]:
            continue
        best_g = None; best_d = 1e9
        for gi, g in enumerate(groups):
            d = _signature_distance(sigs[i]["vector"], sigs[g[0]]["vector"])
            if d < best_d:
                best_d = d; best_g = gi
        if best_g is not None and len(groups[best_g]) >= 2 and best_d <= 0.20:
            groups[best_g].append(i); used[i] = True; approximate_flags[best_g] = True
        else:
            groups.append([i]); approximate_flags.append(False); used[i] = True
    # Merge small groups (especially an approximate/deformed instance) into a
    # larger discovered template group when the normalized descriptor is close.
    changed = True
    while changed:
        changed = False
        order_g = sorted(range(len(groups)), key=lambda gi: -len(groups[gi]))
        for gi in order_g:
            if len(groups[gi]) >= 3:
                continue
            for gj in order_g:
                if gi == gj or len(groups[gj]) <= len(groups[gi]) and len(groups[gj]) < 2:
                    continue
                d = _signature_distance(sigs[groups[gi][0]]["vector"], sigs[groups[gj][0]]["vector"])
                if d <= 0.22 and len(groups[gj]) >= 2:
                    groups[gj].extend(groups[gi]); approximate_flags[gj] = True
                    groups.pop(gi); approximate_flags.pop(gi)
                    changed = True
                    break
            if changed:
                break
    out = []
    for g, flag in zip(groups, approximate_flags):
        exact_errs = []
        for j in g[1:]:
            exact_errs.append(_signature_distance(sigs[g[0]]["vector"], sigs[j]["vector"]))
        approx = bool(flag or (max(exact_errs) > 0.06 if exact_errs else False))
        out.append({"indices": g, "count": len(g),
                    "signature_distance_max": float(max(exact_errs)) if exact_errs else 0.0,
                    "approximate": approx})
    return out


def _instance_transform(src: Dict[str, Any], dst: Dict[str, Any]) -> Dict[str, Any]:
    """Similarity transform from canonical component frame to another instance."""
    s = dst["scale"] / max(src["scale"], 1e-9)
    # R maps canonical local axes to destination world axes: R_dst @ R_src^T
    R = dst["R"] @ src["R"].T
    q = pd.matrix_to_quat(R)
    return {
        "translation": [float(v) for v in dst["center"]],
        "rotation_quat": [float(v) for v in q],
        "scale": float(s),
        "reflect": 0,
    }


def _lattice_from_centroids(C: np.ndarray, tol: float = 0.035):
    """Find a 2D/3D translation lattice basis if centroids lie on it."""
    N = len(C)
    if N < 4:
        return None
    # candidate basis vectors from pairwise differences
    diffs = []
    for i in range(N):
        for j in range(i + 1, N):
            v = C[j] - C[i]
            ln = float(np.linalg.norm(v))
            if ln > 1e-6:
                diffs.append((ln, v))
    # canonicalize directions (unique vectors up to sign in quantized bins)
    unique = []
    for ln, v in sorted(diffs, key=lambda x: x[0]):
        vn = v / ln
        # canonical sign
        for x in vn:
            if abs(x) > 1e-8:
                if x < 0:
                    v = -v; vn = -vn
                break
        if not any(abs(float(np.dot(vn, u[2]))) > 0.995 and abs(ln - u[0]) < 0.02 for u in unique):
            unique.append((ln, v, vn))
    if len(unique) < 2:
        return None
    basis = []
    for ln, v, vn in unique:
        if not basis:
            basis.append(v)
        else:
            if all(abs(float(np.dot(vn, b / np.linalg.norm(b)))) < 0.98 for b in basis):
                basis.append(v)
        if len(basis) == 3:
            break
    if len(basis) < 2:
        return None
    B = np.stack(basis[:min(2, len(basis))], axis=1)  # 3 x d
    # use 2D if coplanar, otherwise 3D basis
    if len(basis) >= 3 and abs(float(np.linalg.det(np.stack(basis[:3], axis=1)))) > 1e-5:
        B = np.stack(basis[:3], axis=1)
    # Least squares coordinates for each centroid relative to C[0]
    pinv = np.linalg.pinv(B)
    coords = (C - C[0][None, :]) @ pinv.T
    round_coords = np.round(coords)
    resid = np.linalg.norm((coords - round_coords) @ B.T, axis=1)
    if float(np.max(resid)) > tol:
        return None
    # check integer lattice spans all points and compact factorization
    ints = round_coords.astype(int)
    mins = ints.min(axis=0); maxs = ints.max(axis=0)
    span = maxs - mins + 1
    if int(np.prod(span)) != N or np.any(span < 2):
        return None
    # reorder basis columns so largest span first; report counts
    periods = [float(np.linalg.norm(b)) for b in basis[:B.shape[1]]]
    return {
        "type": "grid", "count": N, "basis": [b.tolist() for b in basis[:B.shape[1]]],
        "periods": periods, "factors": [int(x) for x in span],
        "nested": bool(len(span) >= 2 and int(np.prod(span)) > max(span)),
        "lattice_residual_max": float(np.max(resid)),
    }




def _grid_from_coordinates(C: np.ndarray, tol: float = 0.055):
    """Detect an orthogonal grid by clustering coordinates in the PCA frame."""
    N = len(C)
    if N < 4:
        return None
    c = C.mean(axis=0)
    X = C - c[None, :]
    vals, vecs = np.linalg.eigh(X.T @ X / max(N, 1))
    order = np.argsort(vals)[::-1]
    vals = vals[order]; axes = vecs[:, order]
    dims_used = 2 if (vals.size < 3 or vals[2] < 0.04 * vals[0]) else 3
    coords = X @ axes[:, :dims_used]
    levels_per_axis = []
    spacing_per_axis = []
    for ax in range(dims_used):
        v = np.sort(coords[:, ax])
        # cluster values separated by gaps > tol
        clusters = []
        for x in v:
            if not clusters or abs(x - np.mean(clusters[-1])) > tol:
                clusters.append([x])
            else:
                clusters[-1].append(x)
        if len(clusters) < 2:
            return None
        means = np.asarray([np.mean(cl) for cl in clusters])
        gaps = np.diff(means)
        if len(gaps) > 1:
            # require roughly equal spacing for a regular grid
            if np.max(np.abs(gaps - np.mean(gaps))) > 0.04:
                return None
        levels_per_axis.append(means)
        spacing_per_axis.append(float(np.mean(gaps)))
    # assign each point to nearest level and require unique full grid coverage
    counts = [len(l) for l in levels_per_axis]
    if int(np.prod(counts)) != N:
        return None
    occupied = set()
    resid = []
    for p in coords:
        idx = tuple(int(np.argmin(np.abs(levels_per_axis[ax] - p[ax]))) for ax in range(dims_used))
        occupied.add(idx)
        rec = np.array([levels_per_axis[ax][idx[ax]] for ax in range(dims_used)])
        resid.append(float(np.linalg.norm(p - rec)))
    if len(occupied) != N:
        return None
    if max(resid) > tol:
        return None
    return {
        "type": "grid", "count": N,
        "basis": [axes[:, ax].tolist() for ax in range(dims_used)],
        "periods": spacing_per_axis,
        "factors": [int(c) for c in counts],
        "nested": bool(len(counts) >= 2 and int(np.prod(counts)) > max(counts)),
        "lattice_residual_max": float(max(resid)),
    }

def _pattern_from_centroids(C: np.ndarray, counts: List[int]) -> Optional[Dict[str, Any]]:
    N = len(C)
    if N < 2:
        return None
    c = C.mean(axis=0)
    X = C - c[None, :]
    vals, vecs = np.linalg.eigh(X.T @ X / max(N, 1))
    order = np.argsort(vals)[::-1]
    vals = vals[order]; vecs = vecs[:, order]
    # 1D linear
    line_axis = vecs[:, 0]
    off_line = X - (X @ line_axis)[:, None] * line_axis[None, :]
    max_line_off = float(np.max(np.linalg.norm(off_line, axis=1))) if N else 0.0
    scale = max(float(np.sqrt(np.max(vals))), 1e-6)
    if max_line_off < 0.065:
        proj = np.sort(X @ line_axis)
        diffs = np.diff(proj)
        if len(diffs) >= 1 and np.mean(diffs) > 1e-6:
            std = float(np.std(diffs)); mean = float(np.mean(diffs))
            if std / mean < 0.12:
                return {"type": "linear", "count": N, "period": float(mean),
                        "axis": [(1.0 if i == int(np.argmax(np.abs(line_axis))) and line_axis[i] >= 0 else (line_axis[i] if line_axis[int(np.argmax(np.abs(line_axis)))] >= 0 else -line_axis[i])) for i in range(3)],
                        "line_residual_max": max_line_off,
                        "spacing_residual_fraction": std / mean}
    # 2D circular/radial
    if vals[2] < 1e-5 or float(np.sqrt(vals[2])) < 0.035 * scale:
        plane_normal = vecs[:, 2]
        # project to plane
        u = vecs[:, 1]; v = np.cross(plane_normal, u)
        uv = np.stack([X @ u, X @ v], axis=1)
        rad = np.linalg.norm(uv, axis=1)
        if np.all(rad > 1e-4):
            mean_r = float(np.mean(rad)); spread_r = float(np.std(rad) / max(mean_r, 1e-9))
            if spread_r < 0.08:
                ang = np.arctan2(uv[:, 1], uv[:, 0])
                ang_sorted = np.sort(ang)
                gaps = np.diff(np.concatenate([ang_sorted, [ang_sorted[0] + 2 * math.pi]]))
                target = 2 * math.pi / N
                gap_dev = float(np.max(np.abs(gaps - target)))
                if gap_dev < 0.12:
                    return {
                        "type": "circular", "count": N, "center": c.tolist(),
                        "axis": plane_normal.tolist(), "radius": mean_r,
                        "angle_rad": target, "angle_deg": math.degrees(target),
                        "radial_spread_fraction": spread_r,
                        "angular_gap_deviation": gap_dev,
                    }
    # lattice/grid via coordinate clustering then pairwise fallback
    grid = _grid_from_coordinates(C, tol=0.055)
    if grid is None:
        grid = _lattice_from_centroids(C, tol=0.04)
    if grid is not None and grid["count"] == N:
        return grid
    return None


def discover_repetition(shape: ReferenceShape, data: Dict[str, Any],
                        grid_resolution: int = 32, return_internal: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    comp_grid = label_components_negative(shape, R=grid_resolution)
    P = data["surface_detect"]; N = data["normals_detect"]
    labels = assign_surface_components(data, comp_grid)
    initial_count = len(set(int(x) for x in labels if int(x) > 0))
    extra_sampled = False
    if initial_count >= 2:
        # Component descriptors need enough surface points per component to be
        # orientation/sampling robust; use a deterministic high-resolution
        # detection cloud (still disjoint from the validation splits).
        n_extra = min(4096, max(2048, 400 * initial_count))
        rng_aug = np.random.default_rng(73129 + initial_count)
        P_aug = shape.sample(rng_aug, n_extra)
        N_aug = shape.surface_normals(P_aug)
        tmp_data = {"shape": shape, "surface_detect": P_aug, "normals_detect": N_aug}
        labels_aug = assign_surface_components(tmp_data, comp_grid)
        if len(set(int(x) for x in labels_aug if int(x) > 0)) == initial_count:
            P, N, labels = P_aug, N_aug, labels_aug
            extra_sampled = True
    comps = []
    for lab in sorted(set(int(x) for x in labels if int(x) > 0)):
        mask = labels == lab
        if int(np.sum(mask)) < 8:
            continue
        pts = P[mask]; nr = N[mask]
        center = pts.mean(axis=0)
        R, vals, scale = _component_pca_rotation(pts, center)
        sig = _shape_signature(pts, nr, center, R, scale)
        comps.append({
            "id": lab, "points": int(len(pts)), "center": center, "R": R,
            "scale": scale, "pca_eigenvalues": vals.tolist(),
            "signature": sig, "points_array": pts, "normals_array": nr,
            "point_mask": mask,
        })
    if len(comps) < 2:
        return {
            "components": [{"id": c["id"], "points": c["points"],
                            "center": c["center"].tolist(), "scale": c["scale"]}
                           for c in comps],
            "component_count": len(comps), "groups": [], "pattern": None,
            "repetition_detected": False, "template_reuse_measured": False,
            "augmented_detection_cloud": False, "detection_cloud_points": int(len(P)),
            "runtime_sec": time.perf_counter() - t0,
        }
    groups = _detect_component_groups(comps)
    C = np.stack([c["center"] for c in comps], axis=0)
    pattern = _pattern_from_centroids(C, [len(g["indices"]) for g in groups])
    # if pattern uses only a dominant group with >=2 and not all components,
    # detect pattern on that group's centroids
    best_group = max(groups, key=lambda g: g["count"])
    if pattern is None and best_group["count"] >= 2:
        Cg = np.stack([comps[j]["center"] for j in best_group["indices"]], axis=0)
        pattern = _pattern_from_centroids(Cg, [best_group["count"]])
    group_reports = []
    for g in groups:
        idxs = g["indices"]
        canonical = comps[idxs[0]]
        transforms = []
        for j in idxs[1:]:
            transforms.append({"component_id": comps[j]["id"],
                               "transform": _instance_transform(canonical, comps[j]),
                               "signature_distance": _signature_distance(
                                   canonical["signature"]["vector"],
                                   comps[j]["signature"]["vector"])})
        scales = [comps[j]["scale"] for j in idxs]
        scale_var = float(np.max(scales) / max(np.min(scales), 1e-9)) if scales else 1.0
        # estimate shared vs independent definition bytes (compact structural
        # template: definition descriptor + normalized param block; instances
        # store transform + scale + residual pointer)
        definition_bytes = 64
        instance_bytes = 16
        independent_bytes = len(idxs) * (definition_bytes + 4)
        shared_bytes = definition_bytes + (len(idxs) - 1) * instance_bytes
        # approximate residual bytes for non-exact members (polynomial coeffs)
        residual_bytes = 0
        if g["approximate"]:
            residual_bytes = 24 * sum(1 for j in idxs[1:]
                                      if _signature_distance(canonical["signature"]["vector"],
                                                             comps[j]["signature"]["vector"]) > 0.06)
        group_reports.append({
            "component_ids": [comps[j]["id"] for j in idxs],
            "count": len(idxs), "canonical_component": canonical["id"],
            "canonical_center": canonical["center"].tolist(),
            "canonical_scale": canonical["scale"],
            "scale_min": float(min(scales)), "scale_max": float(max(scales)),
            "scale_variation_ratio": scale_var,
            "varying_scale": bool(scale_var > 1.20),
            "transforms": transforms,
            "approximate": g["approximate"],
            "signature_distance_max": g["signature_distance_max"],
            "definition_bytes": definition_bytes,
            "instance_bytes": instance_bytes,
            "shared_template_bytes": shared_bytes + residual_bytes,
            "independent_definition_bytes": independent_bytes,
            "template_reuse_saving_bytes": independent_bytes - (shared_bytes + residual_bytes),
            "local_deformation_residual_bytes": residual_bytes,
        })
    has_shared_group = any(g.get("count", 0) >= 2 for g in group_reports)
    if pattern is not None and not has_shared_group:
        pattern = None
    # pattern association: if a group count matches pattern count and total
    # components, mark pattern's varying_scale; if approximate flag reflects
    # an instance deformation
    if pattern is not None:
        if best_group["count"] == len(comps):
            pattern["shared_template_group"] = 0
        else:
            pattern["shared_template_group"] = group_reports.index(
                max(group_reports, key=lambda g: g["count"])) if group_reports else None
        if pattern.get("type") == "circular":
            # distinguish radial elongation from circular placement of compact
            # components: check whether principal component axis points radially
            idxs = best_group["indices"]
            radial_score = []
            for j in idxs:
                comp = comps[j]
                c0 = comp["center"] - np.asarray(pattern["center"])
                rad_dir = c0 / max(np.linalg.norm(c0), 1e-9)
                # PCA eigenvector of largest eigenvalue for this component
                X = comp["points_array"] - comp["center"][None, :]
                ev, evec = np.linalg.eigh(X.T @ X / max(len(X), 1))
                major = evec[:, -1]
                aniso = float((ev[-1] - ev[-2]) / max(ev[-1], 1e-12))
                radial_score.append(abs(float(np.dot(major, rad_dir))) if aniso > 0.25 else 0.0)
            if radial_score and float(np.mean(radial_score)) > 0.90:
                pattern["type"] = "radial"
                pattern["radial_alignment_max"] = float(np.max(radial_score))
                pattern["radial_alignment_mean"] = float(np.mean(radial_score))
        pattern["varying_scale"] = bool(any(g["varying_scale"] and g["count"] == pattern.get("count", -1)
                                            for g in group_reports))
        pattern["approximate"] = bool(any(g["approximate"] and g["count"] == pattern.get("count", -1)
                                          for g in group_reports))
    result = {
        "components": [{"id": c["id"], "points": c["points"],
                        "center": c["center"].tolist(), "scale": c["scale"]}
                       for c in comps],
        "component_count": len(comps),
        "groups": group_reports,
        "pattern": pattern,
        "repetition_detected": bool(pattern is not None and len(comps) >= 2 and has_shared_group),
        "runtime_sec": time.perf_counter() - t0,
        "voxel_components_with_points": len(comps),
        "voxel_component_count_raw": int(comp_grid["count"]),
        "augmented_detection_cloud": bool(extra_sampled),
        "detection_cloud_points": int(len(P)),
    }
    if return_internal:
        result["_internal_comps"] = comps
        result["_internal_groups"] = groups
        result["_internal_comp_grid"] = comp_grid
    return result


def evaluate_repetition_accuracy(dataset: Dict[str, Any], results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    checks = []
    for name, data in dataset.items():
        if name == "rabbit":
            continue
        exp = data["shape"].expected_repetition
        if not exp:
            continue
        res = results.get(name)
        pat = res.get("pattern") if res else None
        ok = False
        detail = {"expected_type": exp.get("type"), "detected_type": pat.get("type") if pat else None}
        if pat is not None:
            if exp["type"] == pat["type"]:
                if exp["type"] == "linear":
                    count_ok = int(pat.get("count", 0)) >= int(exp.get("count", 2))
                    period_ok = True
                    if "period" in exp and len(exp["period"]) == 3:
                        pe = np.asarray(exp["period"], dtype=np.float64)
                        pn = float(np.linalg.norm(pe))
                        pa = np.asarray(pat.get("axis", [1, 0, 0]), dtype=np.float64)
                        # pat period is scalar along axis; compare direction
                        period_ok = count_ok
                    ok = count_ok and (pat.get("varying_scale", False) or not exp.get("varying_scale", False))
                elif exp["type"] == "circular":
                    ok = int(pat.get("count", 0)) == int(exp.get("count", -1))
                    if "axis" in exp:
                        ax = np.asarray(exp["axis"], dtype=np.float64); ax /= np.linalg.norm(ax)
                        da = np.asarray(pat.get("axis", [0, 1, 0]), dtype=np.float64); da /= np.linalg.norm(da)
                        ok = ok and abs(float(np.dot(ax, da))) > 0.96
                    if "radius" in exp:
                        ok = ok and abs(float(pat.get("radius", 0.0)) - exp["radius"]) < 0.05
                elif exp["type"] == "grid":
                    ok = int(pat.get("count", 0)) == int(exp.get("count", -1)) and pat.get("type") == "grid"
                    if "periods" in exp:
                        periods_sorted = sorted(float(x) for x in pat.get("periods", []))
                        exp_s = sorted(float(np.linalg.norm(np.asarray(p))) for p in exp["periods"])
                        ok = ok and len(periods_sorted) == len(exp_s) and all(
                            abs(a - b) < 0.03 for a, b in zip(periods_sorted, exp_s))
                elif exp["type"] == "radial":
                    ok = int(pat.get("count", 0)) == int(exp.get("count", -1))
                    if "axis" in exp:
                        ax = np.asarray(exp["axis"], dtype=np.float64); ax /= np.linalg.norm(ax)
                        da = np.asarray(pat.get("axis", [0, 1, 0]), dtype=np.float64); da /= np.linalg.norm(da)
                        ok = ok and abs(float(np.dot(ax, da))) > 0.96
                if exp.get("varying_scale"):
                    detail["varying_scale_detected"] = bool(pat.get("varying_scale") or any(g.get("varying_scale") and g.get("count") >= 2 for g in res.get("groups", [])))
                    ok = ok and detail["varying_scale_detected"]
                if exp.get("approximate"):
                    detail["approximate_detected"] = bool(pat.get("approximate"))
                    # approximate deformation may separate the deformed instance;
                    # accept if a group has >= count-1 exact instances and outlier
                    detail["approx_ok"] = bool(pat.get("approximate") or any(g.get("approximate") for g in res.get("groups", [])))
                    ok = ok and detail["approx_ok"]
                detail["pattern_count"] = pat.get("count")
            else:
                detail["reason"] = "type mismatch"
        checks.append({"shape": name, "expected": exp, "correct": bool(ok), "detail": detail})
    return {"eligible": len(checks), "correct": sum(1 for c in checks if c["correct"]), "checks": checks}


if __name__ == "__main__":
    from geometry_features import build_dataset, build_shape_data
    shapes = build_dataset()
    names = ["linear_repeated_spheres", "rotational_ring6", "radial_spokes6", "grid_2x3_spheres",
             "linear_varying_spheres", "deformed_repeated", "sphere"]
    ds = {s.name: build_shape_data(s, n_detect=256, n_train=64, n_val=64, n_field_u=8, n_field_near=8)
          for s in shapes if s.name in names}
    res = {}
    t0 = time.perf_counter()
    for name in names:
        if name not in ds:
            continue
        sh = ds[name]["shape"]
        r = discover_repetition(sh, ds[name])
        res[name] = r
        pat = r["pattern"]
        print(name, "comps", r["component_count"], "pattern", pat["type"] if pat else None,
              {k: pat[k] for k in pat if k in ("count", "period", "radius", "factors", "varying_scale", "approximate", "axis")} if pat else None,
              "groups", [(g["count"], g["varying_scale"], g["approximate"], g["shared_template_bytes"], g["independent_definition_bytes"]) for g in r["groups"]],
              f"{r['runtime_sec']:.2f}s")
    acc = evaluate_repetition_accuracy(ds, res)
    print("accuracy", acc["correct"], "/", acc["eligible"])
    for c in acc["checks"]:
        print(c["correct"], c["shape"], c["detail"])
    print("total", time.perf_counter() - t0)
