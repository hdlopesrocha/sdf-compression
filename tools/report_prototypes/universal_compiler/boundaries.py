#!/usr/bin/env python3
"""Boundary continuity, sign/intersection consistency and reconciliation audits."""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from contracts import CapabilityError
from representations import (
    BezierPatchAdapter, NURBSPatchAdapter, TriangleMeshAdapter, normalize, fd_gradient,
    _as_rays, _ray_box_interval,
)
from hybrid_scene import UniversalObject, SpatialRegion, _box_intersection, DOMAIN_HALF


def _region_by_id(obj: UniversalObject, rid: str) -> SpatialRegion:
    for r in obj.regions:
        if r.region_id == rid:
            return r
    raise KeyError(rid)


def _surface_boundary_samples(rep, n: int = 9) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(rep, (BezierPatchAdapter, NURBSPatchAdapter)):
        t = np.linspace(0.0, 1.0, n)
        pts = []; nrms = []
        if isinstance(rep, BezierPatchAdapter):
            Pn = int(rep.model.meta.get("patches", 0))
            for pi in range(Pn):
                for u, v in ((t, np.zeros(n)), (t, np.ones(n)), (np.zeros(n), t), (np.ones(n), t)):
                    pos, nor, _ = rep.model.patch_eval(np.full(n, pi), u, v)
                    pts.append(pos); nrms.append(nor)
        else:
            Pn = len(rep.controls)
            for pi in range(Pn):
                for u, v in ((t, np.zeros(n)), (t, np.ones(n)), (np.zeros(n), t), (np.ones(n), t)):
                    pos, nor, _ = rep.patch_eval(np.full(n, pi), u, v)
                    pts.append(pos); nrms.append(nor)
        if not pts:
            return np.zeros((0, 3)), np.zeros((0, 3))
        return np.concatenate(pts, axis=0), np.concatenate(nrms, axis=0)
    if isinstance(rep, TriangleMeshAdapter):
        tris = rep.faces
        # boundary edges: edges referenced once
        from collections import Counter
        edges = Counter()
        for f in tris:
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                edges[(min(int(a), int(b)), max(int(a), int(b)))] += 1
        bpts = []
        for (a, b), c in edges.items():
            if c == 1:
                pa, pb = rep.vertices[a], rep.vertices[b]
                for s in np.linspace(0, 1, 5):
                    bpts.append((1 - s) * pa + s * pb)
        if not bpts:
            return np.zeros((0, 3)), np.zeros((0, 3))
        P = np.asarray(bpts, dtype=np.float64)
        q = rep.surface_query(P)
        return q.positions, q.normals
    return np.zeros((0, 3)), np.zeros((0, 3))


def _sample_shared_plane(ra: SpatialRegion, rb: SpatialRegion, axis: int, samples: int = 7) -> Tuple[np.ndarray, int, float]:
    inter_lo, inter_hi = _box_intersection(ra.bbox_min, ra.bbox_max, rb.bbox_min, rb.bbox_max)
    # if boxes only touch, intersection has zero width on touching axis. Determine plane.
    plane = None
    if abs(ra.bbox_max[axis] - rb.bbox_min[axis]) < 1e-8:
        plane = float(ra.bbox_max[axis])
    elif abs(rb.bbox_max[axis] - ra.bbox_min[axis]) < 1e-8:
        plane = float(rb.bbox_max[axis])
    else:
        plane = 0.5 * (max(ra.bbox_min[axis], rb.bbox_min[axis]) + min(ra.bbox_max[axis], rb.bbox_max[axis]))
    lo = np.maximum(ra.bbox_min, rb.bbox_min); hi = np.minimum(ra.bbox_max, rb.bbox_max)
    # for touching faces the intersection on axis is a point; use full overlap extent on other axes
    other = [a for a in range(3) if a != axis]
    extents = []
    for a in other:
        l = lo[a]; h = hi[a]
        if h - l < 1e-9:
            # boxes may not overlap on other axes? extend over both if coincident plane sharing is full face
            l = min(ra.bbox_min[a], rb.bbox_min[a]); h = max(ra.bbox_max[a], rb.bbox_max[a])
        extents.append((l, h))
    xs = [np.linspace(l + 0.04 * (h - l), h - 0.04 * (h - l), samples) for l, h in extents]
    g1, g2 = np.meshgrid(xs[0], xs[1], indexing="ij")
    P = np.zeros((samples * samples, 3))
    P[:, axis] = plane
    P[:, other[0]] = g1.ravel(); P[:, other[1]] = g2.ravel()
    return P, axis, plane


def validate_boundary_link(obj: UniversalObject, link: Dict[str, Any], samples: int = 7) -> Dict[str, Any]:
    ra = _region_by_id(obj, link["a"]); rb = _region_by_id(obj, link["b"])
    contract = dict(link.get("contract") or ra.boundary_contract or {})
    kind = link.get("kind", "volume_volume_partition")
    result: Dict[str, Any] = {"a": ra.region_id, "b": rb.region_id, "kind": kind,
                              "contract": contract, "samples": int(samples)}
    if ra.role == "surface" or rb.role == "surface":
        # surface boundary lies on volume field zero-set; measure positional/normal match
        surf = ra if ra.role == "surface" else rb
        vol = rb if ra.role == "surface" else ra
        bp, bn = _surface_boundary_samples(surf.representation, n=9)
        if len(bp) == 0:
            # fallback: sample surface points
            tris = surf.representation.tessellate() if hasattr(surf.representation, "tessellate") else np.zeros((0, 3, 3))
            bp = tris.reshape(-1, 3)[:64] if len(tris) else np.zeros((0, 3))
            bn = np.zeros_like(bp)
        if len(bp):
            fv = vol.field_values(bp)
            try:
                gv = vol.gradient(bp)
                gn = np.linalg.norm(gv, axis=1)
                zdev = np.abs(fv) / np.maximum(gn, 0.05)
                vn = normalize(gv)
                valid = np.linalg.norm(bn, axis=1) > 1e-9
                cos = np.clip(np.sum(normalize(bn) * vn, axis=1), -1.0, 1.0)
                ang = np.degrees(np.arccos(np.abs(cos)))  # orientation may flip on open patch
            except Exception:
                zdev = np.abs(fv) / 0.05; ang = np.full(len(bp), np.nan)
            result.update({
                "boundary_points": int(len(bp)),
                "position_gap_rms": float(np.sqrt(np.mean(zdev ** 2))),
                "position_gap_max": float(np.max(zdev)),
                "normal_jump_deg_rms": float(np.sqrt(np.nanmean(ang ** 2))) if np.any(np.isfinite(ang)) else None,
                "normal_jump_deg_mean": float(np.nanmean(ang)) if np.any(np.isfinite(ang)) else None,
                "normal_jump_deg_max": float(np.nanmax(ang)) if np.any(np.isfinite(ang)) else None,
                "sign_mismatch_fraction": None,
                "field_jump_rms": None,
            })
        else:
            result.update({"boundary_points": 0, "position_gap_rms": None, "position_gap_max": None,
                           "normal_jump_deg_mean": None, "normal_jump_deg_rms": None,
                           "sign_mismatch_fraction": None, "field_jump_rms": None})
    else:
        axis = int(link.get("axis", 0))
        # dense even plane grid to avoid exact internal cell midlines for sign/normal sampling
        grid_n = max(int(samples), 10)
        if grid_n % 2 == 1:
            grid_n += 1
        P, axis, plane = _sample_shared_plane(ra, rb, axis, grid_n)
        va = ra.field_values(P); vb = rb.field_values(P)
        try:
            ga = ra.gradient(P); gb = rb.gradient(P)
        except Exception:
            ga = fd_gradient(ra.representation._field_values, P, eps=1e-3)
            gb = fd_gradient(rb.representation._field_values, P, eps=1e-3)
        na = np.linalg.norm(ga, axis=1); nb = np.linalg.norm(gb, axis=1)
        diff = np.abs(va - vb)
        both_conf = (np.abs(va) > 0.02) & (np.abs(vb) > 0.02)
        sign_mismatch = float(np.mean((va < 0) != (vb < 0))) if len(va) else 0.0
        conf_sign = float(np.mean(((va < 0) != (vb < 0))[both_conf])) if np.any(both_conf) else 0.0
        # Find zero crossings of each region field along plane grid lines and measure
        # position gap (distance to other field zero set) and normal jump there.
        other = [a for a in range(3) if a != axis]
        ln = int(round(math.sqrt(len(P))))
        g1 = P[:, other[0]].reshape(ln, ln)
        g2 = P[:, other[1]].reshape(ln, ln)
        def crossings(field_vals, field_grad):
            out_P = []; out_other_val = []; out_other_grad = []
            fv = field_vals.reshape(ln, ln)
            for direction in (0, 1):
                for line in range(ln):
                    if direction == 0:
                        f = fv[line, :]
                        p1 = g1[line, :]; p2 = g2[line, :]
                        fixed = (g1[line, 0], 0) if False else None
                    else:
                        f = fv[:, line]
                        p1 = g1[:, line]; p2 = g2[:, line]
                    for k in range(ln - 1):
                        if f[k] == 0.0 or f[k] * f[k + 1] < 0.0:
                            denom = (f[k + 1] - f[k])
                            t = 0.5 if abs(denom) < 1e-15 else float(np.clip(-f[k] / denom, 0.0, 1.0))
                            q = np.zeros(3); q[axis] = plane
                            q[other[0]] = (1 - t) * p1[k] + t * p1[k + 1]
                            q[other[1]] = (1 - t) * p2[k] + t * p2[k + 1]
                            out_P.append(q)
            return np.asarray(out_P, dtype=np.float64) if out_P else np.zeros((0, 3))
        ca = crossings(va, ga)
        cb = crossings(vb, gb)
        roots = np.concatenate([ca, cb], axis=0) if (len(ca) or len(cb)) else np.zeros((0, 3))
        gap_vals = []; angle_vals = []; val_jumps = []
        if len(roots):
            # remove near-duplicate crossing points deterministically
            uniq = []
            for p in roots:
                if not any(np.linalg.norm(p - q) < 1e-4 for q in uniq):
                    uniq.append(p)
            roots = np.asarray(uniq, dtype=np.float64)
            vra = ra.field_values(roots); vrb = rb.field_values(roots)
            # One-sided inward gradients avoid undefined finite-difference
            # derivatives exactly on cell/patch boundary planes.
            def inward_grad(region, pts):
                lo, hi = region.bounds()
                shift = 0.003
                q = pts.copy()
                side = 0.0
                if abs(hi[axis] - plane) < 1e-6:
                    side = -shift
                elif abs(lo[axis] - plane) < 1e-6:
                    side = shift
                if side != 0.0:
                    q[:, axis] += side
                try:
                    return region.gradient(q), q
                except Exception:
                    return fd_gradient(region.representation._field_values, q, eps=1e-3), q
            gra_raw, gra_q = inward_grad(ra, roots); grb_raw, grb_q = inward_grad(rb, roots)
            gra = gra_raw; grb = grb_raw
            # For each zero crossing of one field, distance to the other zero set via first-order residual
            d_other = []
            for p, xa, xb, xga, xgb in zip(roots, vra, vrb, gra, grb):
                r_a = abs(xa) / max(float(np.linalg.norm(xga)), 0.05)
                r_b = abs(xb) / max(float(np.linalg.norm(xgb)), 0.05)
                d_other.append(min(r_a, r_b))
                cosv = float(np.clip(np.dot(normalize(xga), normalize(xgb)), -1.0, 1.0))
                angle_vals.append(float(np.degrees(np.arccos(cosv))))
                val_jumps.append(abs(xa - xb))
            gap_vals = list(d_other)
        result.update({
            "boundary_points": int(len(P)),
            "surface_crossings": int(len(roots)),
            "axis": axis, "plane": plane,
            "field_jump_rms": float(np.sqrt(np.mean(diff ** 2))),
            "field_jump_max": float(np.max(diff)),
            "position_gap_rms": float(np.sqrt(np.mean(np.asarray(gap_vals) ** 2))) if gap_vals else None,
            "position_gap_max": float(np.max(gap_vals)) if gap_vals else None,
            "normal_jump_deg_mean": float(np.mean(angle_vals)) if angle_vals else None,
            "normal_jump_deg_rms": float(np.sqrt(np.mean(np.asarray(angle_vals) ** 2))) if angle_vals else None,
            "normal_jump_deg_max": float(np.max(angle_vals)) if angle_vals else None,
            "zero_crossing_field_jump_rms": float(np.sqrt(np.mean(np.asarray(val_jumps) ** 2))) if val_jumps else None,
            "sign_mismatch_fraction": sign_mismatch,
            "confident_sign_mismatch_fraction": conf_sign,
        })
    pos_tol = float(contract.get("positional_tolerance", 0.02))
    norm_tol = float(contract.get("normal_deg_tolerance", 15.0))
    val_tol = float(contract.get("value_tolerance", 0.02))
    checks = {}
    if ra.role == "surface" or rb.role == "surface":
        pg = result.get("position_gap_rms")
        checks["positional"] = bool(pg is not None and pg <= pos_tol)
        nm = result.get("normal_jump_deg_mean")
        checks["normal"] = bool(nm is not None and nm <= norm_tol)
    else:
        crossings_n = int(result.get("surface_crossings", 0))
        pg = result.get("position_gap_rms")
        # if no zero-set crosses this shared face, only sign agreement in volume is evidence
        checks["positional"] = bool(pg is not None and pg <= pos_tol) if crossings_n > 0 else True
        nm = result.get("normal_jump_deg_mean")
        checks["normal"] = bool(nm is not None and nm <= norm_tol) if crossings_n > 0 else True
        zj = result.get("zero_crossing_field_jump_rms")
        if crossings_n > 0 and zj is not None:
            checks["value"] = bool(zj <= max(val_tol, pos_tol))
        elif result.get("surface_crossings", 0) == 0:
            # no surface energy on this face: require confident sign agreement
            checks["value"] = True
    sm = result.get("confident_sign_mismatch_fraction", result.get("sign_mismatch_fraction"))
    if contract.get("sign_consistency", True):
        checks["sign"] = bool(sm is None or sm <= 0.05)
    else:
        checks["sign"] = True
    result["checks"] = checks
    result["passed"] = bool(all(checks.values()))
    result["status"] = "passed" if result["passed"] else "failed"
    return result


def _coverage_metrics(obj: UniversalObject, grid_n: int = 15) -> Dict[str, Any]:
    if obj.composition != "partition" or any(r.role != "volume" for r in obj.regions):
        # still sample containment for overlaps in union/overlay; gaps less meaningful
        pass
    xs = np.linspace(obj.bounds_min[0], obj.bounds_max[0], grid_n)
    ys = np.linspace(obj.bounds_min[1], obj.bounds_max[1], grid_n)
    zs = np.linspace(obj.bounds_min[2], obj.bounds_max[2], grid_n)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    vols = [r for r in obj.regions if r.role == "volume"]
    if not vols:
        return {"grid_n": int(grid_n), "sample_count": int(len(P)),
                "unassigned_fraction": 0.0, "overlap_fraction": 0.0,
                "gap_volume_fraction": 0.0, "overlap_volume_fraction": 0.0,
                "coverage_complete": True, "partition_disjoint": True,
                "applicable": False, "note": "surface-only object; volume coverage not applicable"}
    count = np.zeros(len(P), dtype=np.int32)
    strict_count = np.zeros(len(P), dtype=np.int32)
    for r in vols:
        count += r.contains(P).astype(np.int32)
        # ignore shared face boundaries (measure-zero) for overlap volume estimate
        strict = np.all((P > r.bbox_min[None, :] + 1e-7) & (P < r.bbox_max[None, :] - 1e-7), axis=1)
        strict_count += strict.astype(np.int32)
    unassigned = float(np.mean(count == 0)) if len(P) else 0.0
    overlap = float(np.mean(strict_count > 1)) if len(P) else 0.0
    return {"grid_n": int(grid_n), "sample_count": int(len(P)),
            "unassigned_fraction": unassigned, "overlap_fraction": overlap,
            "gap_volume_fraction": unassigned, "overlap_volume_fraction": overlap,
            "coverage_complete": bool(unassigned == 0.0), "partition_disjoint": bool(overlap == 0.0)}


def validate_object_boundaries(obj: UniversalObject, links: Optional[List[Dict[str, Any]]] = None,
                               samples: int = 7, reference_fn=None) -> Dict[str, Any]:
    links = links if links is not None else obj.boundary_links_auto()
    per_link = [validate_boundary_link(obj, l, samples=samples) for l in links]
    cov = _coverage_metrics(obj)
    passed = sum(1 for r in per_link if r["passed"])
    field_jumps = [r["field_jump_rms"] for r in per_link if r.get("field_jump_rms") is not None]
    pos_gaps = [r["position_gap_rms"] for r in per_link if r.get("position_gap_rms") is not None]
    norm = [r["normal_jump_deg_mean"] for r in per_link if r.get("normal_jump_deg_mean") is not None]
    summary = {
        "object": obj.name, "composition": obj.composition,
        "links_total": len(per_link), "links_passed": passed,
        "all_links_passed": bool(passed == len(per_link)),
        "coverage": cov,
        "max_field_jump_rms": float(max(field_jumps)) if field_jumps else None,
        "max_position_gap_rms": float(max(pos_gaps)) if pos_gaps else None,
        "max_normal_jump_deg_mean": float(max(norm)) if norm else None,
        "links": per_link,
    }
    flags = []
    if passed != len(per_link):
        flags.append("boundary_contract_violation")
    if obj.composition == "partition" and not cov["coverage_complete"]:
        flags.append("spatial_gap")
    if obj.composition == "partition" and not cov["partition_disjoint"]:
        flags.append("spatial_overlap")
    summary["flags"] = flags
    if reference_fn is not None:
        lo = obj.bounds_min; hi = obj.bounds_max
        rng = np.random.default_rng(20261231)
        P = rng.uniform(lo, hi, size=(256, 3))
        try:
            vref = np.asarray(reference_fn(P), dtype=np.float64)
            vobj = np.asarray(obj.evaluate_implicit(P).values, dtype=np.float64)
            err = np.abs(vobj - vref)
            summary["object_field_error_vs_reference"] = {
                "field_rms": float(np.sqrt(np.mean(err ** 2))),
                "field_max": float(np.max(err)),
                "sign_mismatch_fraction": float(np.mean((vobj < 0) != (vref < 0))),
            }
        except Exception:
            pass
    return summary


def _effective_seam_jump(obj: UniversalObject, link: Dict[str, Any], samples: int = 7) -> Tuple[float, float]:
    """Measure value difference across a boundary as seen by the composite object:
    for blended objects both sides evaluate the same blended transition at the
    boundary plane, so ownership discontinuity vanishes while the raw region
    fields still differ.  For hard/overlap objects this equals the raw jump."""
    ra = _region_by_id(obj, link["a"]); rb = _region_by_id(obj, link["b"])
    if ra.role == "surface" or rb.role == "surface":
        r = validate_boundary_link(obj, link, samples=samples)
        v = r.get("field_jump_rms") or r.get("position_gap_rms") or 0.0
        return float(v), float(v)
    axis = int(link.get("axis", 0))
    P, axis, plane = _sample_shared_plane(ra, rb, axis, samples)
    va = ra.field_values(P); vb = rb.field_values(P)
    raw = float(np.sqrt(np.mean((va - vb) ** 2)))
    if obj.blend_bands:
        ia = int(ra.metadata.get("region_index", 0)); ib = int(rb.metadata.get("region_index", 0))
        idx_a = np.full(len(P), ia, dtype=np.int32)
        idx_b = np.full(len(P), ib, dtype=np.int32)
        # if a band covers this pair, both indices blend at plane -> effective jump ~0
        ba = obj._eval_blend_field(P, va, idx_a)
        bb = obj._eval_blend_field(P, vb, idx_b)
        eff = float(np.sqrt(np.mean((ba - bb) ** 2)))
    else:
        eff = raw
    return raw, eff


def reconcile_object(obj: UniversalObject, strategy: str = "hard", overlap: float = 0.015,
                     band: float = 0.035, links: Optional[List[Dict[str, Any]]] = None,
                     reference_fn=None, samples: int = 7) -> Dict[str, Any]:
    """Compare hard partition, overlapping ownership, and smooth transition blending."""
    links = links if links is not None else obj.boundary_links_auto()
    out = copy.deepcopy(obj)
    if strategy == "hard":
        out.reconciliation_strategy = "hard_partition"
        out.blend_bands = []
    elif strategy == "overlap":
        out.reconciliation_strategy = "overlapping_boxes"
        out.blend_bands = []
        for r in out.regions:
            r.bbox_min = np.maximum(out.bounds_min, r.bbox_min - overlap)
            r.bbox_max = np.minimum(out.bounds_max, r.bbox_max + overlap)
        # priority = nearest original core centre (set explicit deterministic priorities)
        for i, r in enumerate(out.regions):
            r.priority = 100 - i
    elif strategy == "blend":
        out.reconciliation_strategy = "smoothstep_transition_blend"
        out.blend_bands = []
        for l in links:
            ra = _region_by_id(out, l["a"]); rb = _region_by_id(out, l["b"])
            if ra.role == "surface" or rb.role == "surface":
                continue
            axis = int(l.get("axis", 0))
            plane = 0.5 * (max(ra.bbox_min[axis], rb.bbox_min[axis]) + min(ra.bbox_max[axis], rb.bbox_max[axis]))
            out.blend_bands.append({"axis": axis, "plane": float(plane), "width": float(band),
                                    "region_a": int(ra.metadata.get("region_index", 0)),
                                    "region_b": int(rb.metadata.get("region_index", 0))})
    else:
        raise ValueError(strategy)
    val = validate_object_boundaries(out, links=links, samples=samples, reference_fn=reference_fn)
    seam_raw = []; seam_eff = []
    for l in links:
        try:
            r, e = _effective_seam_jump(out, l, samples=samples)
            seam_raw.append(r); seam_eff.append(e)
        except Exception:
            pass
    # intersection consistency: count rays with duplicate region hits and compare depth stability
    R = 24; H = 18
    xs = (np.arange(R) + 0.5) / R * 2 - 1; ys = (np.arange(H) + 0.5) / H * 2 - 1
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    ro = np.tile(np.array([0.0, 0.0, 2.4]), (R * H, 1))
    rd = np.stack([0.75 * X.ravel(), 0.75 * Y.ravel(), np.full(R * H, -1.0)], axis=1)
    rd = normalize(rd)
    hit_counts = np.zeros(len(ro), dtype=np.int32)
    by_region_hits = np.zeros((len(ro), len(out.regions)), dtype=np.int32)
    for j, reg in enumerate(out.regions):
        try:
            sub = reg.ray_intersect(ro, rd, t_min=0.0, t_max=5.0)
            by_region_hits[:, j] = sub.hit.astype(np.int32)
            hit_counts += sub.hit.astype(np.int32)
        except Exception:
            pass
    # consistency: multiple region hits along a ray are expected when a ray
    # traverses multiple partition cells; near-duplicate surface hits at almost
    # the same depth are the ambiguity risk (e.g., overlapping ownership).
    near_dup = 0; multi = 0; sequential = 0
    if len(out.regions) > 1:
        for i in range(len(ro)):
            idx = np.where(by_region_hits[i] > 0)[0]
            if len(idx) > 1:
                multi += 1
                ts = []
                for j in idx:
                    try:
                        rsub = out.regions[j].ray_intersect(ro[i:i+1], rd[i:i+1], 0.0, 5.0)
                        if rsub.hit[0]: ts.append(float(rsub.t[0]))
                    except Exception:
                        pass
                if len(ts) > 1:
                    if max(ts) - min(ts) < 0.01:
                        near_dup += 1
                    else:
                        sequential += 1
    return {
        "strategy": strategy,
        "boundaries": val,
        "raw_seam_jump_rms": float(np.sqrt(np.mean(np.asarray(seam_raw) ** 2))) if seam_raw else None,
        "effective_seam_jump_rms": float(np.sqrt(np.mean(np.asarray(seam_eff) ** 2))) if seam_eff else None,
        "coverage": val["coverage"],
        "rays_sampled": int(len(ro)),
        "rays_multi_region_hits": int(multi),
        "rays_sequential_multi_region_hits": int(sequential),
        "rays_near_duplicate_surface_hits": int(near_dup),
        "rays_depth_conflict_fraction": float(near_dup / max(len(ro), 1)),
        "intersection_consistent": bool(near_dup == 0),
        "object_field_error_vs_reference": val.get("object_field_error_vs_reference"),
        "notes": {
            "hard": "exact disjoint ownership; raw seam jump persists wherever region fields differ",
            "overlap": "fills gaps by overlapping ownership; creates duplicate candidate intersections/ambiguity",
            "blend": "smoothstep transition reduces effective field discontinuity but changes geometry away from the reference",
        }.get(strategy, ""),
    }
