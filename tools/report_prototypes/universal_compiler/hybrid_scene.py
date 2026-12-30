#!/usr/bin/env python3
"""Hybrid spatial-composition object model for Prompt 13.

A UniversalObject combines independently represented spatial regions into one
coherent object while preserving each region's capabilities and semantics.
"""
from __future__ import annotations

import copy
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "structure"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from contracts import (
    CapabilityError, ContractError, ImplicitFieldResult, ExactSDFResult,
    ApproxSDFResult, RayIntervalResult, SurfaceParameterResult,
    GUARANTEE_APPROXIMATE, GUARANTEE_CONSERVATIVE, GUARANTEE_SURFACE_ONLY,
)
from representations import (
    UniversalRepresentation, AnalyticPrimitive, BezierPatchAdapter, NURBSPatchAdapter,
    TriangleMeshAdapter, normalize, _as_rays, _ray_box_interval,
)

DOMAIN_HALF = 0.62


def _box_contains(lo: np.ndarray, hi: np.ndarray, P: np.ndarray) -> np.ndarray:
    return np.all((P >= lo[None, :] - 1e-12) & (P <= hi[None, :] + 1e-12), axis=1)


def _box_intersection(a_lo, a_hi, b_lo, b_hi):
    lo = np.maximum(a_lo, b_lo); hi = np.minimum(a_hi, b_hi)
    if np.any(hi < lo - 1e-12):
        return None
    return lo, hi


@dataclass
class SpatialRegion:
    region_id: str
    representation: UniversalRepresentation
    bbox_min: Sequence[float]
    bbox_max: Sequence[float]
    role: str = "volume"  # volume / surface
    priority: int = 0
    label: str = ""
    boundary_contract: Dict[str, Any] = field(default_factory=lambda: {
        "positional_tolerance": 0.02, "normal_deg_tolerance": 15.0,
        "sign_consistency": True, "watertight": False, "value_tolerance": 0.02,
    })
    transform: Dict[str, Any] = field(default_factory=lambda: {"type": "identity"})
    metadata: Dict[str, Any] = field(default_factory=dict)
    error_bound: Optional[float] = None
    error_kind: str = "unknown"
    conversion_lineage: List[Dict[str, Any]] = field(default_factory=list)
    capability_requirements: List[str] = field(default_factory=list)
    execution_strategy: str = ""
    precision: str = "fp32"
    shared_payload_id: Optional[str] = None
    coordinate_frame_id: str = "world"
    lod: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        self.bbox_min = np.asarray(self.bbox_min, dtype=np.float64)
        self.bbox_max = np.asarray(self.bbox_max, dtype=np.float64)
        if not self.label:
            self.label = getattr(self.representation, "variant", self.representation.family)

    @property
    def family(self) -> str:
        return self.representation.family

    def contains(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        return _box_contains(self.bbox_min, self.bbox_max, P)

    def bounds(self):
        return self.bbox_min.copy(), self.bbox_max.copy()

    def shape_center(self) -> np.ndarray:
        return 0.5 * (self.bbox_min + self.bbox_max)

    def field_values(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        try:
            return np.asarray(self.representation.evaluate_implicit(P).values, dtype=np.float64).reshape(-1)
        except CapabilityError:
            return np.asarray(self.representation.evaluate_sdf(P).values, dtype=np.float64).reshape(-1)

    def field_result(self, P: np.ndarray) -> ImplicitFieldResult:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        v = self.field_values(P)
        return ImplicitFieldResult(quantity="implicit_field_value", semantics="region_" + self.family,
                                   guarantee=GUARANTEE_APPROXIMATE, error_kind="estimated_from_region_contract",
                                   error_estimate=None, representation_id=self.family,
                                   values=v, field_scale=None)

    def gradient(self, P: np.ndarray) -> np.ndarray:
        return self.representation.gradient(np.asarray(P, dtype=np.float64).reshape(-1, 3))

    def ray_intersect(self, origin, direction, t_min: float = 0.0, t_max: float = 5.0) -> RayIntervalResult:
        o, d = _as_rays(origin, direction)
        te, tx, valid = _ray_box_interval(o, d, self.bbox_min, self.bbox_max, t_min, t_max)
        R = len(o)
        res = RayIntervalResult(quantity="ray_intersection", semantics="region_no_hit",
                                guarantee=GUARANTEE_APPROXIMATE, error_kind="unknown",
                                representation_id=self.family, hit=np.zeros(R, dtype=bool),
                                t=np.full(R, -1.0), interval=(te, tx),
                                method="empty_region_interval", iterations=np.zeros(R, dtype=np.int32))
        if not np.any(valid):
            return res
        idx = np.where(valid)[0]
        oe = o[idx]; de = d[idx]
        # pass global t bounds clipped by this region's bbox interval
        tlo = np.maximum(float(t_min), te[idx])
        thi = np.minimum(float(t_max), tx[idx])
        try:
            if isinstance(self.representation, (AnalyticPrimitive, BezierPatchAdapter, NURBSPatchAdapter, TriangleMeshAdapter)):
                sub = self.representation.ray_intersect(oe, de, t_min=float(t_min), t_max=float(t_max))
            elif hasattr(self.representation, "_march_field"):
                sub = self.representation._march_field(oe, de, t_min=float(t_min), t_max=float(t_max),
                                                       restrict_bounds=(self.bbox_min, self.bbox_max))
            else:
                sub = self.representation.ray_intersect(oe, de, t_min=float(t_min), t_max=float(t_max))
        except CapabilityError:
            return res
        hit_sub = np.asarray(sub.hit, dtype=bool)
        t_sub = np.asarray(sub.t, dtype=np.float64)
        # keep only hits whose t lies in the ray's own bbox clipped interval
        hit_ok = hit_sub & (t_sub >= tlo - 1e-6) & (t_sub <= thi + 1e-6)
        hit = np.zeros(R, dtype=bool); t = np.full(R, -1.0)
        hit[idx] = hit_ok; t[idx] = np.where(hit_ok, t_sub, -1.0)
        pos = np.zeros((R, 3)); nrm = np.zeros((R, 3)); resid = np.full(R, np.nan)
        iters = np.zeros(R, dtype=np.int32)
        if sub.positions is not None:
            pos[idx] = sub.positions
        if sub.normals is not None:
            nrm[idx] = sub.normals
        if sub.residual is not None:
            resid[idx] = sub.residual
        if sub.iterations is not None:
            iters[idx] = sub.iterations
        hit_region = np.full(R, -1, dtype=np.int32)
        hit_region[hit] = int(self.metadata.get("region_index", -1))
        return RayIntervalResult(quantity="ray_intersection", semantics=sub.semantics,
                                 guarantee=sub.guarantee, error_kind=sub.error_kind,
                                 error_estimate=sub.error_estimate, representation_id=self.family,
                                 hit=hit, t=t, interval=(te, tx), positions=pos, normals=nrm,
                                 residual=resid, method=sub.method, iterations=iters,
                                 hit_region_ids=hit_region)


class UniversalObject:
    """Composite object containing independently represented spatial regions."""

    def __init__(self, name: str, regions: List[SpatialRegion], links: Optional[List[Dict[str, Any]]] = None,
                 composition: str = "partition", bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
                 metadata: Optional[Dict[str, Any]] = None):
        self.name = name
        self.regions = list(regions)
        for i, r in enumerate(self.regions):
            r.metadata.setdefault("region_index", i)
        self.composition = composition  # partition / union / overlay
        self.links = list(links or [])
        if bounds is None:
            lo = np.min([r.bbox_min for r in self.regions], axis=0)
            hi = np.max([r.bbox_max for r in self.regions], axis=0)
            self.bounds_min, self.bounds_max = lo, hi
        else:
            self.bounds_min = np.asarray(bounds[0], dtype=np.float64)
            self.bounds_max = np.asarray(bounds[1], dtype=np.float64)
        self.metadata = dict(metadata or {})
        self.blend_bands: List[Dict[str, Any]] = []
        self.reconciliation_strategy = "hard"
        self._field_cache_policy = "no_cache"

    # ---------------- capability aggregation ----------------
    def capability_status(self) -> Dict[str, Any]:
        domains = sorted({r.representation.contract.geometry_domain for r in self.regions})
        volume_regions = [r for r in self.regions if r.role == "volume"]
        surface_regions = [r for r in self.regions if r.role == "surface"]
        complete_field = bool(volume_regions) and len(surface_regions) == 0 and self.composition in ("partition", "union")
        complete_sdf = complete_field and all(
            r.representation.supports("signed_distance_eval") for r in volume_regions)
        return {
            "composition": self.composition,
            "domains_present": domains,
            "region_count": len(self.regions),
            "volume_region_count": len(volume_regions),
            "surface_region_count": len(surface_regions),
            "field_eval": "complete" if complete_field else ("partial_volume_only" if volume_regions else False),
            "field_eval_complete": complete_field,
            "signed_distance_eval": "complete" if complete_sdf else ("partial_volume_only" if volume_regions and any(r.representation.supports("signed_distance_eval") for r in volume_regions) else False),
            "ray_intersection": True,
            "surface_query": any(r.representation.supports("surface_query") for r in self.regions),
            "bounds": True,
            "semantics": "mixed representation object; field semantics apply only to explicit volume regions" if surface_regions else "volume field composition",
            "region_capabilities": {r.region_id: {
                "family": r.family, "role": r.role,
                "supports": sorted(k for k, v in r.representation.contract.capabilities.items() if v.supported),
            } for r in self.regions},
        }

    def bounds(self):
        return self.bounds_min.copy(), self.bounds_max.copy()

    def _volume_regions(self):
        return [r for r in self.regions if r.role == "volume"]

    def _assign_partition(self, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return region index per point and validity mask for partition/overlay volume regions."""
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        n = len(P)
        idx = np.full(n, -1, dtype=np.int32)
        # priority ascending; later regions override only if priority higher; deterministic
        order = sorted(range(len(self.regions)), key=lambda i: (self.regions[i].priority, i))
        for i in order:
            r = self.regions[i]
            mask = r.contains(P)
            idx[mask] = i
        return idx, idx >= 0

    def _eval_blend_field(self, P: np.ndarray, base_vals: np.ndarray, idx: np.ndarray) -> np.ndarray:
        out = np.asarray(base_vals, dtype=np.float64).copy()
        for band in self.blend_bands:
            axis = int(band["axis"]); plane = float(band["plane"]); width = float(band["width"])
            ra = int(band["region_a"]); rb = int(band["region_b"])
            if ra >= len(self.regions) or rb >= len(self.regions):
                continue
            x = P[:, axis]
            mask = (np.abs(x - plane) <= width) & ((idx == ra) | (idx == rb))
            if not np.any(mask):
                continue
            s = np.clip((x[mask] - (plane - width)) / max(2.0 * width, 1e-12), 0.0, 1.0)
            s = s * s * (3.0 - 2.0 * s)  # smoothstep
            fa = self.regions[ra].field_values(P[mask])
            fb = self.regions[rb].field_values(P[mask])
            out[mask] = (1.0 - s) * fa + s * fb
        return out

    def evaluate_implicit(self, P: np.ndarray, require_complete: bool = False) -> ImplicitFieldResult:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        vols = self._volume_regions()
        if not vols:
            raise CapabilityError("universal_object", "implicit_function_eval", "object has no volume regions")
        cap = self.capability_status()
        if require_complete and not cap["field_eval_complete"]:
            raise CapabilityError("universal_object", "implicit_function_eval",
                                  "field query is partial: object contains surface-only regions")
        if self.composition == "union":
            vals = np.full(len(P), np.inf, dtype=np.float64)
            for r in vols:
                vals = np.minimum(vals, r.field_values(P))
            return ImplicitFieldResult(quantity="implicit_field_value",
                                       semantics="union_of_region_fields" if cap["field_eval_complete"] else "partial_volume_only_union",
                                       guarantee=GUARANTEE_APPROXIMATE, error_kind="composite_unknown",
                                       error_estimate=None, representation_id="universal_object",
                                       values=vals, field_scale=None)
        # partition (or overlay with volume partition subset)
        volumes = [r for r in self.regions if r.role == "volume"]
        # assignment restricted to volume regions
        idx = np.full(len(P), -1, dtype=np.int32)
        order = sorted(range(len(self.regions)), key=lambda i: (self.regions[i].priority, i))
        for i in order:
            if self.regions[i].role != "volume":
                continue
            idx[self.regions[i].contains(P)] = i
        vals = np.full(len(P), np.nan, dtype=np.float64)
        valid = idx >= 0
        for i in sorted(set(idx[valid].tolist())):
            mask = idx == i
            vals[mask] = self.regions[i].field_values(P[mask])
        if self.blend_bands:
            vals = self._eval_blend_field(P, vals, idx)
        if not np.all(valid):
            # fallback nearest region center for points outside cell boxes (bounded domain only)
            missing = np.where(~valid)[0]
            if len(missing):
                centers = np.stack([self.regions[i].shape_center() for i in range(len(self.regions)) if self.regions[i].role == "volume"])
                vids = [i for i in range(len(self.regions)) if self.regions[i].role == "volume"]
                dist = np.linalg.norm(P[missing, None, :] - centers[None, :, :], axis=2)
                near = np.asarray(vids)[np.argmin(dist, axis=1)]
                for ni in sorted(set(near.tolist())):
                    m = near == ni
                    vals[missing[m]] = self.regions[ni].field_values(P[missing[m]])
        return ImplicitFieldResult(
            quantity="implicit_field_value",
            semantics="mixed_partition_field" if cap["field_eval_complete"] else "partial_volume_only_mixed_object",
            guarantee=GUARANTEE_APPROXIMATE, error_kind="composite_unknown",
            error_estimate=None, representation_id="universal_object", values=vals, field_scale=None)

    def evaluate_sdf(self, P: np.ndarray, require_complete: bool = True):
        cap = self.capability_status()
        if require_complete and cap["signed_distance_eval"] != "complete":
            raise CapabilityError("universal_object", "signed_distance_eval",
                                  "all volume regions must expose signed_distance_eval and no surface-only region may be present")
        vals = np.asarray(self.evaluate_implicit(P, require_complete=False).values, dtype=np.float64)
        if cap["signed_distance_eval"] == "complete":
            return ApproxSDFResult(quantity="approximate_signed_distance", semantics="composed_mixed_sdf",
                                   guarantee=GUARANTEE_APPROXIMATE, error_kind="composite_unknown",
                                   error_estimate=None, representation_id="universal_object", values=vals)
        raise CapabilityError("universal_object", "signed_distance_eval")

    def gradient(self, P: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        g = np.zeros_like(P)
        for a in range(3):
            d = np.zeros(3); d[a] = eps
            fp = self.evaluate_implicit(P + d).values
            fm = self.evaluate_implicit(P - d).values
            g[:, a] = (fp - fm) / (2 * eps)
        return g

    def inside(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(self.evaluate_implicit(P).values) < 0.0

    def ray_interval(self, origin, direction, t_min: float = 0.0, t_max: float = 5.0) -> RayIntervalResult:
        o, d = _as_rays(origin, direction)
        te, tx, valid = _ray_box_interval(o, d, self.bounds_min, self.bounds_max, t_min, t_max)
        return RayIntervalResult(quantity="ray_interval", semantics="object_bounds_interval",
                                 guarantee=GUARANTEE_CONSERVATIVE, error_kind="conservative",
                                 representation_id="universal_object", hit=valid,
                                 t=np.where(valid, te, -1.0), interval=(te, tx),
                                 method="object_bounds_slab_interval")

    def ray_intersect(self, origin, direction, t_min: float = 0.0, t_max: float = 5.0) -> RayIntervalResult:
        o, d = _as_rays(origin, direction)
        R = len(o)
        global_hit = np.zeros(R, dtype=bool); global_t = np.full(R, np.inf)
        hit_region = np.full(R, -1, dtype=np.int32)
        all_pos = np.zeros((R, 3)); all_n = np.zeros((R, 3)); all_res = np.full(R, np.nan)
        methods = []
        total_iters = np.zeros(R, dtype=np.int32)
        per_region_hits = []
        for i, r in enumerate(self.regions):
            try:
                sub = r.ray_intersect(o, d, t_min=t_min, t_max=t_max)
            except CapabilityError:
                continue
            methods.append(sub.method)
            per_region_hits.append((r.region_id, int(np.sum(sub.hit))))
            mask = sub.hit & (sub.t < global_t)
            if np.any(mask):
                global_hit[mask] = True; global_t[mask] = sub.t[mask]
                hit_region[mask] = i
                if sub.positions is not None:
                    all_pos[mask] = sub.positions[mask]
                if sub.normals is not None:
                    all_n[mask] = sub.normals[mask]
                if sub.residual is not None:
                    all_res[mask] = sub.residual[mask]
                if sub.iterations is not None:
                    total_iters[mask] = sub.iterations[mask]
        hit = global_hit
        t = np.where(hit, global_t, -1.0)
        te, tx, valid = _ray_box_interval(o, d, self.bounds_min, self.bounds_max, t_min, t_max)
        return RayIntervalResult(
            quantity="ray_intersection", semantics="hybrid_composite_nearest_intersection",
            guarantee=GUARANTEE_APPROXIMATE, error_kind="unknown",
            error_estimate=np.where(hit, np.abs(all_res), np.nan),
            representation_id="universal_object", hit=hit, t=t, interval=(te, tx),
            positions=all_pos, normals=all_n, residual=all_res,
            method="hybrid_specialized_composition", iterations=total_iters,
            hit_region_ids=hit_region)

    def evaluate_surface_hits(self, origin, direction, t_min=0.0, t_max=5.0) -> RayIntervalResult:
        return self.ray_intersect(origin, direction, t_min=t_min, t_max=t_max)

    def boundary_links_auto(self) -> List[Dict[str, Any]]:
        """Infer boundary links between adjacent/touching or overlapping regions."""
        links = list(self.links)
        existing = {tuple(sorted((l["a"], l["b"]))) for l in links}
        for i, ra in enumerate(self.regions):
            for j in range(i + 1, len(self.regions)):
                rb = self.regions[j]
                inter = _box_intersection(ra.bbox_min, ra.bbox_max, rb.bbox_min, rb.bbox_max)
                if inter is None:
                    continue
                axis = None
                # touching face detection
                for a in range(3):
                    if abs(ra.bbox_max[a] - rb.bbox_min[a]) < 1e-9 or abs(rb.bbox_max[a] - ra.bbox_min[a]) < 1e-9:
                        axis = a; break
                if axis is not None:
                    # only full-face adjacency for volume-volume partitions; skip line/point contacts
                    other_extent = 1.0
                    for k in range(3):
                        if k == axis:
                            continue
                        other_extent *= max(0.0, min(ra.bbox_max[k], rb.bbox_max[k]) - max(ra.bbox_min[k], rb.bbox_min[k]))
                    has_surface = (ra.role == "surface" or rb.role == "surface")
                    if (not has_surface) and other_extent <= 1e-9:
                        continue
                    if has_surface and (ra.role == "surface" and rb.role == "surface"):
                        continue
                    kind = "volume_surface_overlay" if has_surface else "volume_volume_partition"
                    key = tuple(sorted((ra.region_id, rb.region_id)))
                    if key not in existing:
                        links.append({"a": ra.region_id, "b": rb.region_id, "kind": kind, "axis": axis,
                                      "contract": dict(rb.boundary_contract if ra.role == "volume" else ra.boundary_contract)})
                        existing.add(key)
        return links

    def descriptor(self) -> Dict[str, Any]:
        return {
            "name": self.name, "composition": self.composition,
            "bounds_min": self.bounds_min.tolist(), "bounds_max": self.bounds_max.tolist(),
            "capabilities": self.capability_status(),
            "regions": [{
                "region_id": r.region_id, "family": r.family, "role": r.role, "priority": r.priority,
                "bbox_min": r.bbox_min.tolist(), "bbox_max": r.bbox_max.tolist(),
                "label": r.label, "transform": dict(r.transform), "metadata": dict(r.metadata),
            } for r in self.regions],
            "links": [dict(l) for l in self.links],
            "metadata": dict(self.metadata),
        }
