#!/usr/bin/env python3
"""Typed universal representation adapters for Prompt 13.

Each adapter exposes explicit capability contracts and typed results; it never
silently conflates an implicit zero-set with a signed distance field, or a
surface-only patch with a volume representation.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UGR = ROOT / "tools" / "report_prototypes" / "universal_geometry"
for p in (str(HERE), str(UGR), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "structure",
          ROOT / "tools" / "report_prototypes" / "multiresolution",
          ROOT / "tools" / "report_prototypes" / "basis"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

# Prompt 12 read-only reuse
import base as ugb
import implicit_models as ugim
import local_models as uglm
import parametric as ugpm
import structural as ugsm
import hybrid as ugh
import universal_ir as uir
import universal_eval as ue
import sdf_grammar as sg
from mesh_bvh import TriangleBVH

from contracts import (
    CAPABILITIES, CapabilityError, CapabilitySpec, ContractError,
    RepresentationContract, ExactSDFResult, ApproxSDFResult, ImplicitFieldResult,
    SurfaceParameterResult, RayIntervalResult, ConservativeBoundResult,
    UnknownErrorResult, DISTANCE_EXACT_SDF, DISTANCE_APPROX_SDF, DISTANCE_IMPLICIT,
    DISTANCE_STRUCTURAL, DISTANCE_OCCUPANCY, DISTANCE_SURFACE, DISTANCE_MESH,
    DISTANCE_HYBRID, GUARANTEE_EXACT, GUARANTEE_CONSERVATIVE, GUARANTEE_EMPIRICAL,
    GUARANTEE_APPROXIMATE, GUARANTEE_SURFACE_ONLY, GUARANTEE_UNKNOWN, cap,
)

DOMAIN_HALF = 0.62


def _require_finite_points(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    if P.size and not np.all(np.isfinite(P)):
        raise ContractError("non-finite query point")
    return P


def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def fd_gradient(fn, P: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    g = np.zeros_like(P)
    for a in range(3):
        d = np.zeros(3); d[a] = eps
        g[:, a] = (fn(P + d) - fn(P - d)) / (2.0 * eps)
    return g


def _as_rays(origin, direction):
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    if o.ndim == 1:
        o = o[None, :]; d = d[None, :]
    o = o.reshape(-1, 3)
    d = normalize(d.reshape(-1, 3))
    return o, d


def _ray_box_interval(origins: np.ndarray, dirs: np.ndarray, bmin: np.ndarray, bmax: np.ndarray,
                      t_min: float = 0.0, t_max: float = 1e9):
    R = len(origins)
    t_enter = np.full(R, float(t_min), dtype=np.float64)
    t_exit = np.full(R, float(t_max), dtype=np.float64)
    valid = np.ones(R, dtype=bool)
    bmin = np.asarray(bmin, dtype=np.float64); bmax = np.asarray(bmax, dtype=np.float64)
    for a in range(3):
        o = origins[:, a]; d = dirs[:, a]
        parallel = np.abs(d) < 1e-12
        inside = parallel & (o >= bmin[a]) & (o <= bmax[a])
        invalid = parallel & ~inside
        valid &= ~invalid
        safe_d = np.where(parallel, 1.0, d)
        t1 = (bmin[a] - o) / safe_d
        t2 = (bmax[a] - o) / safe_d
        lo = np.minimum(t1, t2); hi = np.maximum(t1, t2)
        t_enter = np.where(parallel, t_enter, np.maximum(t_enter, lo))
        t_exit = np.where(parallel, t_exit, np.minimum(t_exit, hi))
    valid &= t_exit >= t_enter
    return t_enter, t_exit, valid


def _make_field_shader_contract(family: str, domain: str, distance_semantics: str,
                                exact_sdf=False, approximate_sdf=False, implicit=True,
                                surface=False, topology=False, bounds=True, error_kind="unknown") -> RepresentationContract:
    caps: Dict[str, CapabilitySpec] = {
        "field_eval": cap(implicit or approximate_sdf or exact_sdf, "scalar_field_value",
                          GUARANTEE_APPROXIMATE if not exact_sdf else GUARANTEE_EXACT),
        "implicit_function_eval": cap(implicit, "implicit_field_value", GUARANTEE_APPROXIMATE),
        "signed_distance_eval": cap(exact_sdf or approximate_sdf,
                                    "signed_distance_value",
                                    GUARANTEE_EXACT if exact_sdf else (GUARANTEE_APPROXIMATE if approximate_sdf else GUARANTEE_UNKNOWN)),
        "gradient_eval": cap(implicit or exact_sdf or approximate_sdf, "field_gradient", GUARANTEE_EMPIRICAL),
        "normal_eval": cap(implicit or exact_sdf or approximate_sdf, "unit_normal", GUARANTEE_EMPIRICAL),
        "surface_query": cap(surface, "surface_parameter_point", GUARANTEE_SURFACE_ONLY if surface else GUARANTEE_UNKNOWN),
        "surface_intersection": cap(surface, "surface_intersection", GUARANTEE_APPROXIMATE if surface else GUARANTEE_UNKNOWN),
        "ray_intersection": cap(implicit or approximate_sdf or exact_sdf or surface,
                                "ray_hit", GUARANTEE_EMPIRICAL),
        "ray_interval": cap(True, "ray_interval", GUARANTEE_CONSERVATIVE),
        "bounding_volume": cap(bounds, "bounding_box", GUARANTEE_CONSERVATIVE if bounds else GUARANTEE_UNKNOWN),
        "inside_outside": cap(implicit or approximate_sdf or exact_sdf, "inside_boolean", GUARANTEE_APPROXIMATE),
        "curvature_eval": cap(True, "curvature_proxy", GUARANTEE_APPROXIMATE),
        "error_estimate": cap(True, "error_estimate", error_kind),
        "local_refinement": cap(False, "refined_representation", GUARANTEE_UNKNOWN),
        "lod_generation": cap(False, "lod_list", GUARANTEE_UNKNOWN),
        "serialization": cap(True, "serialized_payload", GUARANTEE_EXACT),
    }
    return RepresentationContract(
        representation_id=family, family=family, version="1.0", geometry_domain=domain,
        distance_semantics=distance_semantics, capabilities=caps,
        assumptions=["bounded domain / normalized domain coordinates"],
        boundary_requirements={"positional_tolerance": 0.02, "normal_deg_tolerance": 15.0,
                               "sign_consistency": True})
   


def _pack_meta(meta: Dict[str, Any], arrays: Dict[str, np.ndarray],
               dtypes: Optional[Dict[str, str]] = None) -> bytes:
    return ugb.pack_payload(meta, arrays, dtypes or {})


class UniversalRepresentation:
    family = "base"
    variant = "base"

    def __init__(self, genotype: Optional[Dict[str, Any]] = None):
        self.genotype = dict(genotype or {})
        self.fit_time_sec = 0.0
        self.variant = self.__class__.__name__

    @property
    def contract(self) -> RepresentationContract:
        raise NotImplementedError

    def supports(self, capability: str) -> bool:
        return self.contract.supports(capability)

    def require(self, capability: str) -> CapabilitySpec:
        return self.contract.require(capability)

    def description(self) -> Dict[str, Any]:
        return {"family": self.family, "variant": self.variant, "contract": self.contract.to_dict(),
                "genotype": dict(self.genotype), "parameter_count": self.parameter_count()}

    def parameter_count(self) -> int:
        return 0

    def ops_estimate(self) -> Dict[str, Any]:
        return {"formula": "unspecified", "estimated_flops_per_eval": None}

    # Typed public interfaces. Unsupported ones raise CapabilityError.
    def evaluate_implicit(self, P: np.ndarray) -> ImplicitFieldResult:
        self.require("implicit_function_eval")
        raise CapabilityError(self.family, "implicit_function_eval")

    def evaluate_sdf(self, P: np.ndarray):
        self.require("signed_distance_eval")
        raise CapabilityError(self.family, "signed_distance_eval")

    def gradient(self, P: np.ndarray) -> np.ndarray:
        self.require("gradient_eval")
        raise CapabilityError(self.family, "gradient_eval")

    def normal(self, P: np.ndarray) -> np.ndarray:
        self.require("normal_eval")
        return normalize(self.gradient(P))

    def surface_query(self, P: np.ndarray) -> SurfaceParameterResult:
        self.require("surface_query")
        raise CapabilityError(self.family, "surface_query")

    def bounds(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        self.require("bounding_volume")
        return None

    def bounds_or_domain(self) -> Tuple[np.ndarray, np.ndarray]:
        b = self.bounds() if self.supports("bounding_volume") else None
        if b is None:
            return np.full(3, -DOMAIN_HALF), np.full(3, DOMAIN_HALF)
        return (np.asarray(b[0], dtype=np.float64), np.asarray(b[1], dtype=np.float64))

    def inside(self, P: np.ndarray) -> np.ndarray:
        self.require("inside_outside")
        raise CapabilityError(self.family, "inside_outside")

    def curvature_proxy(self, P: np.ndarray) -> np.ndarray:
        self.require("curvature_eval")
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        return field_curvature_proxy(self._field_values_for_curvature, P)

    def _field_values_for_curvature(self, P: np.ndarray) -> np.ndarray:
        return self.evaluate_implicit(P).values

    def error_estimate(self, P: np.ndarray) -> UnknownErrorResult:
        return UnknownErrorResult(quantity="error_estimate", semantics="not_available",
                                  guarantee=GUARANTEE_UNKNOWN, error_kind="unknown",
                                  message="representation provides no certified or empirical error estimate here")

    def ray_interval(self, origin, direction, t_min: float = 0.0, t_max: float = 5.0) -> RayIntervalResult:
        self.require("ray_interval")
        o, d = _as_rays(origin, direction)
        b = self.bounds_or_domain()
        te, tx, valid = _ray_box_interval(o, d, b[0], b[1], t_min, t_max)
        hit = valid & (tx >= te)
        return RayIntervalResult(quantity="ray_interval", semantics="conservative_bounds_interval",
                                 guarantee=GUARANTEE_CONSERVATIVE, error_kind="conservative",
                                 representation_id=self.family, hit=hit,
                                 t=np.where(hit, te, -1.0), interval=(te, tx),
                                 method="bounds_slab_interval")

    def ray_intersect(self, origin, direction, t_min: float = 0.0, t_max: float = 5.0) -> RayIntervalResult:
        self.require("ray_intersection")
        if self.supports("field_eval") or self.supports("implicit_function_eval"):
            return self._march_field(origin, direction, t_min=t_min, t_max=t_max)
        raise CapabilityError(self.family, "ray_intersection")

    def _field_values(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(self.evaluate_implicit(P).values, dtype=np.float64)

    def _empirical_step_scale(self, samples: Optional[np.ndarray] = None) -> float:
        rng = np.random.default_rng(20261231)
        P = rng.uniform(-0.45, 0.45, size=(32, 3)) if samples is None else np.asarray(samples, dtype=np.float64)
        d = normalize(rng.normal(size=(len(P), 3)))
        eps = 1e-3
        try:
            v0 = self._field_values(P)
            v1 = self._field_values(P + d * eps)
            lip = float(np.nanpercentile(np.abs(v1 - v0) / eps, 95))
        except Exception:
            lip = 2.0
        if not math.isfinite(lip):
            lip = 2.0
        lip = max(float(lip), 0.5)
        return float(0.65 / lip)

    def _march_field(self, origin, direction, t_min: float = 0.0, t_max: float = 5.0,
                     max_steps: int = 80, eps: float = 1.5e-3,
                     restrict_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> RayIntervalResult:
        self.require("ray_intersection")
        o, d = _as_rays(origin, direction)
        R = len(o)
        bmin, bmax = restrict_bounds if restrict_bounds is not None else self.bounds_or_domain()
        te, tx, valid = _ray_box_interval(o, d, bmin, bmax, t_min, t_max)
        t = np.where(valid, te + max(1e-5, 0.0), -1.0)
        active = valid.copy()
        hit = np.zeros(R, dtype=bool)
        hit_t = np.full(R, -1.0, dtype=np.float64)
        iters = np.zeros(R, dtype=np.int32)
        scale = self._empirical_step_scale() if self.family not in ("analytic_primitive",) else 0.95
        min_step = 0.0015
        for step in range(max_steps):
            idx = np.where(active)[0]
            if len(idx) == 0:
                break
            P = o[idx] + d[idx] * t[idx][:, None]
            vals = np.asarray(self._field_values(P), dtype=np.float64)
            iters[idx] += 1
            bad = ~np.isfinite(vals)
            active[idx[bad]] = False
            hit_here = np.abs(vals) < eps
            if np.any(hit_here):
                hi = idx[hit_here]
                hit[hi] = True; hit_t[hi] = t[hi]; active[hi] = False
            rem = idx[~hit_here]
            if len(rem):
                fv = np.maximum(np.abs(vals[~hit_here]), 0.0)
                step_len = np.maximum(fv * scale, min_step)
                t[rem] += step_len
                active[rem] &= t[rem] <= tx[rem]
        positions = np.zeros((R, 3), dtype=np.float64)
        normals = np.zeros((R, 3), dtype=np.float64)
        residual = np.full(R, np.nan, dtype=np.float64)
        if np.any(hit):
            hi = np.where(hit)[0]
            hp = o[hi] + d[hi] * hit_t[hi][:, None]
            positions[hi] = hp
            residual[hi] = self._field_values(hp)
            try:
                g = self.gradient(hp)
                normals[hi] = normalize(g)
            except Exception:
                normals[hi] = np.array([0.0, 0.0, 1.0])
        return RayIntervalResult(quantity="ray_intersection", semantics="field_ray_march",
                                 guarantee=GUARANTEE_EMPIRICAL, error_kind="unknown",
                                 representation_id=self.family, hit=hit,
                                 t=np.where(hit, hit_t, -1.0), interval=(te, tx),
                                 positions=positions, normals=normals, residual=residual,
                                 method="field_march", iterations=iters)

    def serialize_payload(self) -> bytes:
        self.require("serialization")
        raise NotImplementedError

    def serialize(self) -> Dict[str, Any]:
        raw = self.serialize_payload()
        import zlib
        return {"raw": raw, "raw_bytes": len(raw), "zlib_bytes": len(zlib.compress(raw, 6)),
                "sha256": hashlib.sha256(raw).hexdigest(), "family": self.family,
                "variant": self.variant, "parameter_count": self.parameter_count(),
                "contract": self.contract.to_dict()}

    def with_precision(self, mode: str) -> "UniversalRepresentation":
        if mode != "fp32":
            raise CapabilityError(self.family, "local_refinement", f"precision {mode} not supported by wrapper")
        return self

    def lod_variants(self) -> List["UniversalRepresentation"]:
        return [self]


def field_curvature_proxy(field_fn, P: np.ndarray, eps: float = 2.0e-3) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    f0 = np.asarray(field_fn(P), dtype=np.float64)
    g = np.zeros_like(P)
    lap = np.zeros(len(P), dtype=np.float64)
    for a in range(3):
        d = np.zeros(3); d[a] = eps
        fp = np.asarray(field_fn(P + d), dtype=np.float64)
        fm = np.asarray(field_fn(P - d), dtype=np.float64)
        g[:, a] = (fp - fm) / (2 * eps)
        lap += (fp - 2 * f0 + fm) / (eps * eps)
    return np.abs(lap) / np.maximum(np.linalg.norm(g, axis=1), 1e-4)


# ---------------------------------------------------------------------------
# Analytic primitives (exact SDF, exact analytic ray intersection for sphere/box)
# ---------------------------------------------------------------------------
class AnalyticPrimitive(UniversalRepresentation):
    family = "analytic_primitive"

    def __init__(self, op: str, params: Dict[str, Any], name: str = "analytic"):
        op = str(op)
        if op not in ("sphere", "box", "torus"):
            raise ContractError(f"unsupported analytic primitive op {op!r}")
        def _finite(v):
            if isinstance(v, (list, tuple, np.ndarray)):
                return all(_finite(x) for x in v)
            return isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(float(v))
        if not all(_finite(v) for v in params.values()):
            raise ContractError(f"non-finite analytic primitive parameters for {op}")
        if op == "sphere":
            if "center" not in params or "radius" not in params or float(params["radius"]) <= 0.0:
                raise ContractError("sphere requires center and positive radius")
            if len(params["center"]) != 3:
                raise ContractError("sphere center must have length 3")
        elif op == "box":
            if "center" not in params or "half" not in params or len(params["half"]) != 3 or any(float(x) <= 0.0 for x in params["half"]):
                raise ContractError("box requires center and positive half extents")
        elif op == "torus":
            if ("major_radius" not in params or "minor_radius" not in params or
                    float(params["major_radius"]) <= 0.0 or float(params["minor_radius"]) <= 0.0):
                raise ContractError("torus requires positive major/minor radii")
        super().__init__({"op": op, **params})
        self.op = op
        self.shape_name = name
        self.params = dict(params)
        self.variant = f"analytic_{self.op}"
        self._contract = self._make_contract()

    def _make_contract(self) -> RepresentationContract:
        exact_ray = self.op in ("sphere", "box")
        return RepresentationContract(
            representation_id=f"analytic_{self.op}", family=self.family, version="1.0",
            geometry_domain="volume", distance_semantics=DISTANCE_EXACT_SDF,
            capabilities={
                "field_eval": cap(True, "exact_sdf_field", GUARANTEE_EXACT),
                "signed_distance_eval": cap(True, "exact_signed_distance", GUARANTEE_EXACT),
                "implicit_function_eval": cap(True, "implicit_field_value", GUARANTEE_EXACT),
                "gradient_eval": cap(True, "field_gradient", GUARANTEE_EXACT),
                "normal_eval": cap(True, "unit_normal", GUARANTEE_EXACT),
                "surface_query": cap(False, "not_a_parametric_patch", GUARANTEE_UNKNOWN),
                "surface_intersection": cap(True, "analytic_surface_intersection", GUARANTEE_EXACT if exact_ray else GUARANTEE_EMPIRICAL),
                "ray_intersection": cap(True, "ray_hit", GUARANTEE_EXACT if exact_ray else GUARANTEE_EMPIRICAL),
                "ray_interval": cap(True, "ray_interval", GUARANTEE_CONSERVATIVE),
                "bounding_volume": cap(True, "bounding_box", GUARANTEE_EXACT),
                "inside_outside": cap(True, "inside_boolean", GUARANTEE_EXACT),
                "curvature_eval": cap(True, "curvature_proxy", GUARANTEE_EXACT if self.op == "sphere" else GUARANTEE_APPROXIMATE),
                "error_estimate": cap(True, "error_estimate", GUARANTEE_EXACT),
                "local_refinement": cap(False, "primitive", GUARANTEE_UNKNOWN),
                "lod_generation": cap(True, "single_exact_level", GUARANTEE_EXACT),
                "serialization": cap(True, "parameter_payload", GUARANTEE_EXACT),
            },
            assumptions=[f"closed analytic {self.op} in normalized coordinates"],
            boundary_requirements={"positional_tolerance": 0.0, "normal_deg_tolerance": 1e-6, "sign_consistency": True},
        )

    @property
    def contract(self) -> RepresentationContract:
        return self._contract

    def parameter_count(self) -> int:
        if self.op == "sphere": return 4
        if self.op == "box": return 6
        if self.op == "torus": return 5
        return 4

    def _field_values(self, P: np.ndarray) -> np.ndarray:
        P = _require_finite_points(P)
        if self.op == "sphere":
            c = np.asarray(self.params["center"], dtype=np.float64)
            r = float(self.params["radius"])
            return np.linalg.norm(P - c[None, :], axis=1) - r
        if self.op == "box":
            c = np.asarray(self.params["center"], dtype=np.float64)
            h = np.asarray(self.params["half"], dtype=np.float64)
            q = np.abs(P - c[None, :]) - h[None, :]
            return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0)
        if self.op == "torus":
            c = np.asarray(self.params["center"], dtype=np.float64)
            R = float(self.params["major_radius"]); r = float(self.params["minor_radius"])
            q = P - c[None, :]
            q2 = np.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2) - R
            return np.sqrt(q2 ** 2 + q[:, 2] ** 2) - r
        raise ValueError(f"unsupported primitive op {self.op}")

    def evaluate_sdf(self, P: np.ndarray) -> ExactSDFResult:
        self.require("signed_distance_eval")
        v = self._field_values(P)
        return ExactSDFResult(quantity="exact_signed_distance", semantics=self.op,
                              guarantee=GUARANTEE_EXACT, error_kind="exact",
                              error_estimate=np.zeros_like(v), representation_id=self.family,
                              values=v, conservative_bounds=None)

    def evaluate_implicit(self, P: np.ndarray) -> ImplicitFieldResult:
        self.require("implicit_function_eval")
        v = self._field_values(P)
        return ImplicitFieldResult(quantity="implicit_field_value", semantics="exact_sdf_used_as_implicit",
                                   guarantee=GUARANTEE_EXACT, error_kind="exact",
                                   error_estimate=np.zeros_like(v), representation_id=self.family,
                                   values=v, field_scale=1.0)

    def gradient(self, P: np.ndarray) -> np.ndarray:
        self.require("gradient_eval")
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        if self.op == "sphere":
            c = np.asarray(self.params["center"], dtype=np.float64)
            return normalize(P - c[None, :])
        return fd_gradient(self._field_values, P, eps=1e-5)

    def curvature_proxy(self, P: np.ndarray) -> np.ndarray:
        self.require("curvature_eval")
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        if self.op == "sphere":
            return np.full(len(P), 2.0 / max(float(self.params["radius"]), 1e-6))
        return field_curvature_proxy(self._field_values, P)

    def bounds(self):
        if self.op == "sphere":
            c = np.asarray(self.params["center"], dtype=np.float64); r = float(self.params["radius"])
            return c - r, c + r
        if self.op == "box":
            c = np.asarray(self.params["center"], dtype=np.float64); h = np.asarray(self.params["half"], dtype=np.float64)
            return c - h, c + h
        if self.op == "torus":
            c = np.asarray(self.params["center"], dtype=np.float64)
            R = float(self.params["major_radius"]); r = float(self.params["minor_radius"])
            ext = np.array([R + r, R + r, r])
            return c - ext, c + ext
        return None

    def inside(self, P: np.ndarray) -> np.ndarray:
        self.require("inside_outside")
        return self._field_values(P) < 0.0

    def error_estimate(self, P: np.ndarray) -> ExactSDFResult:
        v = np.asarray(P)
        return ExactSDFResult(quantity="exact_signed_distance", semantics="exact_error_zero",
                              guarantee=GUARANTEE_EXACT, error_kind="exact",
                              error_estimate=np.zeros(len(v)), representation_id=self.family,
                              values=np.zeros(len(v)))

    def ray_intersect(self, origin, direction, t_min: float = 0.0, t_max: float = 5.0) -> RayIntervalResult:
        self.require("ray_intersection")
        o, d = _as_rays(origin, direction)
        R = len(o)
        bmin, bmax = self.bounds()
        te, tx, valid = _ray_box_interval(o, d, bmin, bmax, t_min, t_max)
        hit = np.zeros(R, dtype=bool); t = np.full(R, -1.0)
        method = f"analytic_{self.op}"
        if self.op == "sphere":
            c = np.asarray(self.params["center"], dtype=np.float64); rad = float(self.params["radius"])
            oc = o - c[None, :]
            b = np.sum(oc * d, axis=1)
            cq = np.sum(oc * oc, axis=1) - rad * rad
            disc = b * b - cq
            ok = (disc >= 0) & valid
            sd = np.sqrt(np.maximum(disc, 0.0))
            t0 = -b - sd; t1 = -b + sd
            cand = np.where(t0 >= t_min, t0, t1)
            good = ok & (cand >= t_min) & (cand <= t_max) & (cand <= tx) & (cand >= te - 1e-9)
            hit = good; t = np.where(good, cand, -1.0)
        elif self.op == "box":
            # slab entry is a hit only when ray enters from outside; interval already computed
            # treat entry as hit if point is on box boundary within tolerance
            hit = valid & (te >= t_min) & (te <= t_max)
            t = np.where(hit, te, -1.0)
        elif self.op == "torus":
            # fall back to field marching (empirical) and mark method explicitly
            res = self._march_field(origin, direction, t_min=t_min, t_max=t_max, max_steps=72, eps=1.5e-3)
            res.method = "field_march_torus"
            return res
        else:
            raise CapabilityError(self.family, "ray_intersection")
        positions = o + d * np.where(hit, t, 0.0)[:, None]
        normals = np.zeros((R, 3)); residual = np.full(R, np.nan)
        if np.any(hit):
            hi = np.where(hit)[0]
            if self.op == "sphere":
                normals[hi] = normalize(positions[hi] - np.asarray(self.params["center"])[None, :])
            elif self.op == "box":
                c = np.asarray(self.params["center"]); h = np.asarray(self.params["half"])
                q = positions[hi] - c[None, :]
                rel = np.abs(q) / np.maximum(h[None, :], 1e-9)
                axis = np.argmax(rel, axis=1)
                nn = np.zeros((len(hi), 3))
                for k in range(len(hi)):
                    nn[k, axis[k]] = np.sign(q[k, axis[k]]) or 1.0
                normals[hi] = nn
            residual[hi] = 0.0
        return RayIntervalResult(quantity="ray_intersection", semantics=method,
                                 guarantee=GUARANTEE_EXACT if self.op in ("sphere", "box") else GUARANTEE_EMPIRICAL,
                                 error_kind="exact" if self.op == "sphere" else "unknown",
                                 error_estimate=np.zeros(R) if self.op == "sphere" else None,
                                 representation_id=self.family, hit=hit, t=t, interval=(te, tx),
                                 positions=positions, normals=normals, residual=residual,
                                 method=method, iterations=np.ones(R, dtype=np.int32))

    def serialize_payload(self) -> bytes:
        meta = {"family": self.family, "op": self.op, "params": self.params}
        return _pack_meta(meta, {"params": np.asarray([], dtype=np.float32)})

    @classmethod
    def from_payload(cls, raw: bytes, header: Optional[Dict[str, Any]] = None):
        meta, _ = ugb.unpack_payload(raw)
        return cls(meta["op"], meta["params"], name=(header or {}).get("shape_name", "analytic"))
    


# ---------------------------------------------------------------------------
# Local Taylor / Hermite field fitted on an arbitrary bounding box (used for regions)
# ---------------------------------------------------------------------------
def _monomial_grad(U: np.ndarray, exps: np.ndarray) -> np.ndarray:
    """Gradient wrt local coordinates U (N,3) of monomial basis (N,T,3)."""
    U = np.asarray(U, dtype=np.float64)
    N = len(U)
    T = len(exps)
    out = np.zeros((N, T, 3), dtype=np.float64)
    x = U[:, 0]; y = U[:, 1]; z = U[:, 2]
    for t, (ex, ey, ez) in enumerate(np.asarray(exps, dtype=np.int64)):
        bx = np.power(x, max(ex - 1, 0)) if ex > 0 else np.zeros(N)
        by = np.power(y, max(ey - 1, 0)) if ey > 0 else np.zeros(N)
        bz = np.power(z, max(ez - 1, 0)) if ez > 0 else np.zeros(N)
        out[:, t, 0] = (ex * bx * np.power(y, ey) * np.power(z, ez)) if ex > 0 else 0.0
        out[:, t, 1] = (ey * np.power(x, ex) * by * np.power(z, ez)) if ey > 0 else 0.0
        out[:, t, 2] = (ez * np.power(x, ex) * np.power(y, ey) * bz) if ez > 0 else 0.0
    return out


class LocalTaylorField(UniversalRepresentation):
    """Piecewise local Taylor/Hermite polynomial cells inside an explicit bbox."""
    family = "local_taylor_field"

    def __init__(self, name: str, arrays: Dict[str, np.ndarray], meta: Dict[str, Any]):
        super().__init__(meta.get("config", {}))
        self.shape_name = name
        self.variant = "local_taylor_cells"
        self.ar = {k: np.asarray(v) for k, v in arrays.items()}
        self.meta = dict(meta)
        self.config = dict(meta.get("config", {}))
        self.fit_time_sec = float(meta.get("fit_time_sec", 0.0))
        self._contract = _make_field_shader_contract(self.family, "volume", DISTANCE_IMPLICIT,
                                                     exact_sdf=False, approximate_sdf=False,
                                                     implicit=True, bounds=True, error_kind="unknown")

    @property
    def contract(self) -> RepresentationContract:
        return self._contract

    @classmethod
    def fit(cls, fn, name: str, bbox: Tuple[Sequence[float], Sequence[float]],
            cells: Tuple[int, int, int] = (1, 1, 1), degree: int = 3,
            grad_weight: float = 0.5) -> "LocalTaylorField":
        t0 = time.perf_counter()
        lo = np.asarray(bbox[0], dtype=np.float64); hi = np.asarray(bbox[1], dtype=np.float64)
        span = np.maximum(hi - lo, 1e-3)
        exps = ugim.monomial_exponents(int(degree))
        T = len(exps)
        centers = []; halves = []; coeffs = []
        # 3x3x3 sample lattice inside each cell
        ts = np.linspace(-0.86, 0.86, 4)
        gx, gy, gz = np.meshgrid(ts, ts, ts, indexing="ij")
        Uref = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        S = len(Uref)
        B = ugim.evaluate_monomials(Uref, exps)
        dB = _monomial_grad(Uref, exps)
        design = np.vstack([B] + [grad_weight * dB[:, :, a] for a in range(3)])
        # ridge scale
        col_scale = np.sqrt(np.mean(design * design, axis=0)); col_scale[col_scale < 1e-9] = 1.0
        A_aug = design / col_scale[None, :]
        AtA = A_aug.T @ A_aug + 1e-7 * np.eye(T)
        pinv = np.linalg.solve(AtA, A_aug.T)
        nx, ny, nz = [max(1, int(c)) for c in cells]
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    clo = lo + np.array([ix, iy, iz]) * span / np.array([nx, ny, nz])
                    chi = lo + np.array([ix + 1, iy + 1, iz + 1]) * span / np.array([nx, ny, nz])
                    c = 0.5 * (clo + chi); h = 0.5 * (chi - clo)
                    P = c[None, :] + Uref * h[None, :]
                    V = np.asarray(fn(P), dtype=np.float64).reshape(-1)
                    G = fd_gradient(fn, P, eps=max(1e-4, float(np.min(h)) * 2e-3)).reshape(S, 3)
                    targets = [V]
                    for a in range(3):
                        targets.append(grad_weight * G[:, a] * h[a])
                    Y = np.concatenate(targets, axis=0)
                    coef = (pinv @ Y) / col_scale
                    centers.append(c); halves.append(h); coeffs.append(coef)
        arrays = {"centers": np.asarray(centers, dtype=np.float64),
                  "halves": np.asarray(halves, dtype=np.float64),
                  "exponents": exps.astype(np.int32),
                  "coeffs": np.asarray(coeffs, dtype=np.float64)}
        meta = {"config": {"cells": [nx, ny, nz], "degree": int(degree), "grad_weight": float(grad_weight)},
                "bbox_min": lo.tolist(), "bbox_max": hi.tolist(), "shape_name": name,
                "fit_time_sec": time.perf_counter() - t0,
                "cell_count": len(centers), "terms": T}
        return cls(name, arrays, meta)

    def _cell_index(self, P: np.ndarray) -> np.ndarray:
        nx, ny, nz = [int(c) for c in self.meta["config"]["cells"]]
        lo = np.asarray(self.meta["bbox_min"]); hi = np.asarray(self.meta["bbox_max"])
        span = np.maximum(hi - lo, 1e-12)
        rel = (P - lo[None, :]) / span[None, :]
        idx = np.floor(rel * np.array([nx, ny, nz])[None, :]).astype(np.int64)
        idx = np.clip(idx, 0, np.array([nx - 1, ny - 1, nz - 1])[None, :])
        return (idx[:, 0] * ny + idx[:, 1]) * nz + idx[:, 2]

    def _field_values(self, P: np.ndarray) -> np.ndarray:
        P = _require_finite_points(P)
        ci = self._cell_index(P)
        centers = self.ar["centers"][ci]; halves = self.ar["halves"][ci]
        U = (P - centers) / np.maximum(halves, 1e-12)
        B = ugim.evaluate_monomials(U, self.ar["exponents"])
        C = self.ar["coeffs"][ci]
        return np.sum(B * C, axis=1)

    def evaluate_implicit(self, P: np.ndarray) -> ImplicitFieldResult:
        v = self._field_values(P)
        return ImplicitFieldResult(quantity="implicit_field_value", semantics="piecewise_local_taylor",
                                   guarantee=GUARANTEE_APPROXIMATE, error_kind="unknown",
                                   error_estimate=None, representation_id=self.family,
                                   values=v, field_scale=1.0)

    def gradient(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        ci = self._cell_index(P)
        centers = self.ar["centers"][ci]; halves = self.ar["halves"][ci]
        U = (P - centers) / np.maximum(halves, 1e-12)
        dB = _monomial_grad(U, self.ar["exponents"])
        C = self.ar["coeffs"][ci]
        grad_u = np.einsum("nta,nt->na", dB, C)
        return grad_u / np.maximum(halves, 1e-12)

    def bounds(self):
        return np.asarray(self.meta["bbox_min"], dtype=np.float64), np.asarray(self.meta["bbox_max"], dtype=np.float64)

    def inside(self, P: np.ndarray) -> np.ndarray:
        return self._field_values(P) < 0.0

    def parameter_count(self) -> int:
        return int(sum(v.size for v in self.ar.values()))

    def ops_estimate(self) -> Dict[str, Any]:
        return {"formula": "cell index + monomial basis + dot product", "terms": int(self.meta.get("terms", 0)),
                "cells": int(self.meta.get("cell_count", 0)),
                "estimated_flops_per_eval": 3 * int(self.meta.get("terms", 0)) + 12}

    def serialize_payload(self) -> bytes:
        meta = {"family": self.family, "meta": self.meta, "variant": self.variant}
        return _pack_meta(meta, self.ar)

    @classmethod
    def from_payload(cls, raw: bytes, header: Optional[Dict[str, Any]] = None):
        meta, arrays = ugb.unpack_payload(raw)
        if meta.get("family") != cls.family:
            raise ValueError("not a local_taylor_field payload")
        h = dict(header or {})
        model_meta = dict(meta.get("meta", {}))
        model_meta.setdefault("shape_name", h.get("shape_name", "region"))
        return cls(model_meta.get("shape_name", "region"), arrays, model_meta)


# ---------------------------------------------------------------------------
# Wrappers for Prompt 12 implicit/local/structural/hybrid models
# ---------------------------------------------------------------------------
_IMPLICIT_CLASSES = {
    "polynomial_implicit": (ugim.PolynomialImplicitModel, "polynomial"),
    "rational_implicit": (ugim.RationalImplicitModel, "rational"),
    "fourier_spectral": (ugim.SpectralFourierModel, "spectral"),
    "compact_rbf": (ugim.CompactRBFModel, "rbf"),
}


class ImplicitModelAdapter(UniversalRepresentation):
    def __init__(self, model: Any, name: str):
        super().__init__({"kind": model.family, "config": dict(model.config)})
        self.model = model
        self.family = model.family
        self.variant = model.variant
        self.shape_name = name
        self.fit_time_sec = float(getattr(model, "fit_time_sec", 0.0))
        bounded = False
        self._contract = _make_field_shader_contract(
            self.family, "volume", DISTANCE_IMPLICIT, exact_sdf=False, approximate_sdf=False,
            implicit=True, bounds=bounded, error_kind="unknown")
        self._step = None

    @property
    def contract(self) -> RepresentationContract:
        return self._contract

    @classmethod
    def fit(cls, kind: str, name: str, split: Dict[str, Any], **kwargs) -> "ImplicitModelAdapter":
        if kind == "polynomial": m = ugim.PolynomialImplicitModel.fit(name, split, **kwargs)
        elif kind == "rational": m = ugim.RationalImplicitModel.fit(name, split, **kwargs)
        elif kind == "spectral": m = ugim.SpectralFourierModel.fit(name, split, **kwargs)
        elif kind == "rbf": m = ugim.CompactRBFModel.fit(name, split, **kwargs)
        else: raise ValueError(kind)
        return cls(m, name)

    def _field_values(self, P: np.ndarray) -> np.ndarray:
        P = _require_finite_points(P)
        return np.asarray(self.model.field(P), dtype=np.float64).reshape(-1)

    def evaluate_implicit(self, P: np.ndarray) -> ImplicitFieldResult:
        v = self._field_values(P)
        return ImplicitFieldResult(quantity="implicit_field_value", semantics=self.family,
                                   guarantee=GUARANTEE_APPROXIMATE, error_kind="unknown",
                                   error_estimate=None, representation_id=self.family,
                                   values=v, field_scale=None)

    def gradient(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.gradient(P), dtype=np.float64).reshape(-1, 3)

    def inside(self, P: np.ndarray) -> np.ndarray:
        return self._field_values(P) < 0.0

    def parameter_count(self) -> int:
        return int(self.model.parameter_count())

    def ops_estimate(self) -> Dict[str, Any]:
        return dict(self.model.ops_estimate())

    def with_precision(self, mode: str):
        if mode not in ("fp32", "fp16", "int16"):
            raise ValueError(mode)
        m = self.model.with_precision(mode)
        w = ImplicitModelAdapter(m, self.shape_name)
        w.fit_time_sec = self.fit_time_sec
        return w

    def serialize_payload(self) -> bytes:
        return self.model.serialize()["raw"]

    @classmethod
    def from_payload(cls, raw: bytes, header: Optional[Dict[str, Any]] = None):
        h = header or {}
        family = h.get("family")
        cls_map = {
            "polynomial_implicit": ugim.PolynomialImplicitModel,
            "rational_implicit": ugim.RationalImplicitModel,
            "fourier_spectral": ugim.SpectralFourierModel,
            "compact_rbf": ugim.CompactRBFModel,
        }
        if family not in cls_map:
            raise ValueError(f"unsupported implicit family {family!r}")
        model = cls_map[family].from_bytes(raw)
        return cls(model, h.get("shape_name", "deserialized"))


class LocalHermiteAdapter(UniversalRepresentation):
    family = "local_hermite"

    def __init__(self, model: Any, name: str):
        super().__init__({"kind": "local_hermite", "config": dict(model.config)})
        self.model = model
        self.variant = model.variant
        self.shape_name = name
        self.fit_time_sec = float(getattr(model, "fit_time_sec", 0.0))
        self._contract = _make_field_shader_contract(
            self.family, "volume", DISTANCE_IMPLICIT, exact_sdf=False, approximate_sdf=False,
            implicit=True, bounds=True, error_kind="unknown")
        self._control = self.contract.capabilities["local_refinement"]
        self._contract.capabilities["lod_generation"] = cap(True, "config_depth_degree_ladder", GUARANTEE_APPROXIMATE)

    @property
    def contract(self) -> RepresentationContract:
        return self._contract

    @classmethod
    def fit(cls, name: str, split: Dict[str, Any], depth: int = 2, degree: int = 2) -> "LocalHermiteAdapter":
        m = uglm.LocalHermiteModel.fit(name, split, depth=depth, degree=degree)
        return cls(m, name)

    def _field_values(self, P: np.ndarray) -> np.ndarray:
        P = _require_finite_points(P)
        return np.asarray(self.model.field(P), dtype=np.float64).reshape(-1)

    def evaluate_implicit(self, P: np.ndarray) -> ImplicitFieldResult:
        v = self._field_values(P)
        return ImplicitFieldResult(quantity="implicit_field_value", semantics="local_hermite_taylor_cells",
                                   guarantee=GUARANTEE_APPROXIMATE, error_kind="unknown",
                                   error_estimate=None, representation_id=self.family,
                                   values=v, field_scale=1.0)

    def gradient(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.gradient(P), dtype=np.float64).reshape(-1, 3)

    def inside(self, P: np.ndarray) -> np.ndarray:
        return self._field_values(P) < 0.0

    def bounds(self):
        return self.model.bounds()

    def parameter_count(self) -> int:
        return int(self.model.parameter_count())

    def serialize_payload(self) -> bytes:
        return self.model.serialize()["raw"]

    @classmethod
    def from_payload(cls, raw: bytes, header: Optional[Dict[str, Any]] = None):
        m = uglm.LocalHermiteModel.from_bytes(raw)
        return cls(m, (header or {}).get("shape_name", "deserialized"))


class SparseOctreeAdapter(UniversalRepresentation):
    family = "sparse_volumetric"

    def __init__(self, model: Any, name: str):
        super().__init__({"kind": "sparse_octree", "config": dict(model.config)})
        self.model = model
        self.variant = model.variant
        self.shape_name = name
        self.fit_time_sec = float(getattr(model, "fit_time_sec", 0.0))
        self._contract = _make_field_shader_contract(
            self.family, "volume", DISTANCE_OCCUPANCY, exact_sdf=False, approximate_sdf=False,
            implicit=True, bounds=True, error_kind="unknown")
        self._contract.capabilities["lod_generation"] = cap(True, "max_depth_ladder", GUARANTEE_APPROXIMATE)

    @property
    def contract(self) -> RepresentationContract:
        return self._contract

    @classmethod
    def fit(cls, name: str, split: Dict[str, Any], max_depth: int = 3, margin: float = 0.035) -> "SparseOctreeAdapter":
        m = uglm.SparseOctreeModel.fit(name, split, max_depth=max_depth, margin=margin)
        return cls(m, name)

    def _field_values(self, P: np.ndarray) -> np.ndarray:
        P = _require_finite_points(P)
        return np.asarray(self.model.field(P), dtype=np.float64).reshape(-1)

    def evaluate_implicit(self, P: np.ndarray) -> ImplicitFieldResult:
        v = self._field_values(P)
        return ImplicitFieldResult(quantity="implicit_field_value", semantics="sparse_octree_occupancy_field",
                                   guarantee=GUARANTEE_APPROXIMATE, error_kind="unknown",
                                   error_estimate=None, representation_id=self.family,
                                   values=v, field_scale=None)

    def gradient(self, P: np.ndarray) -> np.ndarray:
        return fd_gradient(self._field_values, P, eps=1e-3)

    def inside(self, P: np.ndarray) -> np.ndarray:
        return self._field_values(P) < 0.0

    def bounds(self):
        return self.model.bounds()

    def parameter_count(self) -> int:
        return int(self.model.parameter_count())

    def serialize_payload(self) -> bytes:
        return self.model.serialize()["raw"]

    @classmethod
    def from_payload(cls, raw: bytes, header: Optional[Dict[str, Any]] = None):
        m = uglm.SparseOctreeModel.from_bytes(raw)
        return cls(m, (header or {}).get("shape_name", "deserialized"))


class USIRAdapter(UniversalRepresentation):
    family = "usir_sdf"

    def __init__(self, module: Any, name: str, config: Dict[str, Any], meta: Dict[str, Any],
                 exact_sdf: bool):
        super().__init__({"kind": "usir_sdf", "config": config})
        self.module = module
        self.shape_name = name
        self.config = dict(config); self.meta = dict(meta)
        self.exact = bool(exact_sdf)
        self.variant = "usir_" + str(config.get("kind", "sdf"))
        self.fit_time_sec = float(meta.get("fit_time_sec", 0.0))
        self._contract = _make_field_shader_contract(
            self.family, "volume", DISTANCE_EXACT_SDF if self.exact else DISTANCE_APPROX_SDF,
            exact_sdf=self.exact, approximate_sdf=not self.exact, implicit=True, bounds=True,
            error_kind="exact" if self.exact else "unknown")
        self._contract.capabilities["lod_generation"] = cap(True, "usir_grid_or_region_lod", GUARANTEE_APPROXIMATE)

    @property
    def contract(self) -> RepresentationContract:
        return self._contract

    @classmethod
    def fit(cls, name: str, split: Dict[str, Any], **kwargs) -> "USIRAdapter":
        m = ugim.USIRSDFBaselineModel.fit(name, split, **kwargs)
        exact = bool(m.capabilities.get("exact_sdf") is True)
        meta = dict(m.meta); meta["fit_time_sec"] = float(m.fit_time_sec)
        return cls(m.module, name, dict(m.config), meta, exact)

    def _field_values(self, P: np.ndarray) -> np.ndarray:
        P = _require_finite_points(P)
        return np.asarray(ue.evaluate(self.module, P), dtype=np.float64).reshape(-1)

    def evaluate_implicit(self, P: np.ndarray) -> ImplicitFieldResult:
        v = self._field_values(P)
        return ImplicitFieldResult(quantity="implicit_field_value", semantics=self.variant,
                                   guarantee=GUARANTEE_APPROXIMATE, error_kind="unknown" if not self.exact else "exact",
                                   error_estimate=np.zeros_like(v) if self.exact else None,
                                   representation_id=self.family, values=v, field_scale=1.0 if self.exact else None)

    def evaluate_sdf(self, P: np.ndarray):
        v = self._field_values(P)
        if self.exact:
            return ExactSDFResult(quantity="exact_signed_distance", semantics=self.variant,
                                  guarantee=GUARANTEE_EXACT, error_kind="exact",
                                  error_estimate=np.zeros_like(v), representation_id=self.family, values=v)
        return ApproxSDFResult(quantity="approximate_signed_distance", semantics=self.variant,
                               guarantee=GUARANTEE_APPROXIMATE, error_kind="unknown",
                               error_estimate=None, representation_id=self.family, values=v)

    def gradient(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        return fd_gradient(self._field_values, P, eps=1e-4)

    def inside(self, P: np.ndarray) -> np.ndarray:
        return self._field_values(P) < 0.0

    def bounds(self):
        return np.full(3, -DOMAIN_HALF), np.full(3, DOMAIN_HALF)

    def parameter_count(self) -> int:
        n = len(self.module.nodes)
        for db in self.module.data.values():
            for arr in db.arrays.values():
                n += int(np.asarray(arr).size)
        return int(n)

    def serialize_payload(self) -> bytes:
        return uir.serialize_module(self.module)

    @classmethod
    def from_payload(cls, raw: bytes, header: Optional[Dict[str, Any]] = None):
        return cls(uir.deserialize_module(raw), (header or {}).get("shape_name", "deserialized"),
                   dict((header or {}).get("config", {})), dict((header or {}).get("model_meta", {})),
                   bool((header or {}).get("exact_sdf", False)))


class StructuralProgramAdapter(UniversalRepresentation):
    family = "structural_program"

    def __init__(self, model: Any, name: str):
        super().__init__({"kind": "structural_program", "config": dict(model.config)})
        self.model = model
        self.shape_name = name
        self.variant = "structural_csg_program"
        self.fit_time_sec = float(getattr(model, "fit_time_sec", 0.0))
        self._contract = _make_field_shader_contract(
            self.family, "volume", DISTANCE_STRUCTURAL, exact_sdf=False, approximate_sdf=True,
            implicit=True, bounds=True, error_kind="unknown")
        self._contract.capabilities["lod_generation"] = cap(True, "primitive_budget_ladder", GUARANTEE_APPROXIMATE)

    @property
    def contract(self) -> RepresentationContract:
        return self._contract

    @classmethod
    def fit(cls, name: str, split: Dict[str, Any], max_primitives: int = 2, segment_k: int = 2,
            refine: bool = True) -> "StructuralProgramAdapter":
        m = ugsm.StructuralProgramModel.fit(name, split, max_primitives=max_primitives,
                                            segment_k=segment_k, refine=refine)
        return cls(m, name)

    @classmethod
    def from_program(cls, program: Any, name: str) -> "StructuralProgramAdapter":
        m = ugsm.StructuralProgramModel(name, {})
        m.program = program
        m._raw = sg.serialize_program(program)
        import zlib
        m._zlib = zlib.compress(m._raw, 6)
        m._nparams = int(program.validate().get("params", 0))
        m.meta = {"primitives": 1, "program_nodes": len(program.nodes),
                  "combine_ops": [], "symmetry_planes_detected": []}
        m.info = {}
        return cls(m, name)

    def _field_values(self, P: np.ndarray) -> np.ndarray:
        P = _require_finite_points(P)
        return np.asarray(self.model.field(P), dtype=np.float64).reshape(-1)

    def evaluate_implicit(self, P: np.ndarray) -> ImplicitFieldResult:
        v = self._field_values(P)
        return ImplicitFieldResult(quantity="implicit_field_value", semantics="structural_csg_program_field",
                                   guarantee=GUARANTEE_APPROXIMATE, error_kind="unknown",
                                   error_estimate=None, representation_id=self.family,
                                   values=v, field_scale=None)

    def evaluate_sdf(self, P: np.ndarray) -> ApproxSDFResult:
        v = self._field_values(P)
        return ApproxSDFResult(quantity="approximate_signed_distance", semantics="structural_csg_program_field",
                               guarantee=GUARANTEE_APPROXIMATE, error_kind="unknown",
                               error_estimate=None, representation_id=self.family, values=v)

    def gradient(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.gradient(P), dtype=np.float64).reshape(-1, 3)

    def inside(self, P: np.ndarray) -> np.ndarray:
        return self._field_values(P) < 0.0

    def bounds(self):
        return np.full(3, -DOMAIN_HALF), np.full(3, DOMAIN_HALF)

    def parameter_count(self) -> int:
        return int(self.model.parameter_count())

    def serialize_payload(self) -> bytes:
        return self.model.serialize()["raw"]

    @classmethod
    def from_payload(cls, raw: bytes, header: Optional[Dict[str, Any]] = None):
        h = header or {}
        m = ugsm.StructuralProgramModel.from_bytes(raw)
        if h.get("model_meta"):
            m.meta = dict(h["model_meta"])
        m.config = dict(h.get("config", {}))
        return cls(m, h.get("shape_name", "deserialized"))


class HybridResidualAdapter(UniversalRepresentation):
    family = "hybrid_residual"

    def __init__(self, model: Any, name: str):
        super().__init__({"kind": "hybrid_residual", "config": dict(model.config)})
        self.model = model
        self.shape_name = name
        self.variant = "base_plus_local_residual"
        self.fit_time_sec = float(getattr(model, "fit_time_sec", 0.0))
        self._contract = _make_field_shader_contract(
            self.family, "volume", DISTANCE_HYBRID, exact_sdf=False, approximate_sdf=False,
            implicit=True, bounds=True, error_kind="unknown")
        self._contract.capabilities["signed_distance_eval"] = cap(False, "not_a_distance_field", GUARANTEE_UNKNOWN)

    @property
    def contract(self) -> RepresentationContract:
        return self._contract

    @classmethod
    def fit(cls, name: str, split: Dict[str, Any], base_kind: str = "rbf",
            base_config: Optional[Dict[str, Any]] = None, residual_depth: int = 2,
            residual_degree: int = 2) -> "HybridResidualAdapter":
        m = ugh.HybridModel.fit(name, split, base_kind=base_kind, base_config=base_config,
                                residual_depth=residual_depth, residual_degree=residual_degree)
        return cls(m, name)

    def _field_values(self, P: np.ndarray) -> np.ndarray:
        P = _require_finite_points(P)
        return np.asarray(self.model.field(P), dtype=np.float64).reshape(-1)

    def evaluate_implicit(self, P: np.ndarray) -> ImplicitFieldResult:
        v = self._field_values(P)
        return ImplicitFieldResult(quantity="implicit_field_value", semantics="hybrid_base_plus_local_residual",
                                   guarantee=GUARANTEE_APPROXIMATE, error_kind="unknown",
                                   error_estimate=None, representation_id=self.family,
                                   values=v, field_scale=None)

    def gradient(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.gradient(P), dtype=np.float64).reshape(-1, 3)

    def inside(self, P: np.ndarray) -> np.ndarray:
        return self._field_values(P) < 0.0

    def bounds(self):
        return np.full(3, -DOMAIN_HALF), np.full(3, DOMAIN_HALF)

    def parameter_count(self) -> int:
        return int(self.model.parameter_count())

    def serialize_payload(self) -> bytes:
        return self.model.serialize()["raw"]

    @classmethod
    def from_payload(cls, raw: bytes, header: Optional[Dict[str, Any]] = None):
        m = ugh.HybridModel.from_bytes(raw)
        return cls(m, (header or {}).get("shape_name", "deserialized"))


# ---------------------------------------------------------------------------
# Ray-triangle helper and surface-only representations
# ---------------------------------------------------------------------------
def _ray_triangles(origin, direction, tris: np.ndarray, t_min: float = 0.0, t_max: float = 5.0):
    o, d = _as_rays(origin, direction)
    tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    R = len(o)
    hit = np.zeros(R, dtype=bool)
    best_t = np.full(R, -1.0)
    best_face = np.full(R, -1, dtype=np.int64)
    if len(tris) == 0:
        return hit, best_t, best_face, np.full((R, 3), np.nan)
    v0 = tris[:, 0]; e1 = tris[:, 1] - v0; e2 = tris[:, 2] - v0
    fnorm = normalize(np.cross(e1, e2))
    for i in range(R):
        pvec = np.cross(d[i][None, :], e2)
        det = np.sum(e1 * pvec, axis=1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tvec = o[i][None, :] - v0
        u = np.sum(tvec * pvec, axis=1) * inv
        qvec = np.cross(tvec, e1)
        v = np.sum(d[i][None, :] * qvec, axis=1) * inv
        t = np.sum(e2 * qvec, axis=1) * inv
        mask = ok & (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1.0 + 1e-5) & (t > t_min) & (t <= t_max)
        if not np.any(mask):
            continue
        idx = np.where(mask)[0]
        j = int(idx[np.argmin(t[idx])])
        hit[i] = True; best_t[i] = float(t[j]); best_face[i] = j
    normals = np.full((R, 3), np.nan)
    hi = np.where(hit)[0]
    if len(hi):
        normals[hi] = fnorm[best_face[hi]]
    return hit, best_t, best_face, normals


class BezierPatchAdapter(UniversalRepresentation):
    family = "bezier_patch"

    def __init__(self, model: Any, name: str, tess_seg: int = 2):
        super().__init__({"kind": "bezier_patch", "config": dict(model.config), "tess_seg": int(tess_seg)})
        self.model = model
        self.shape_name = name
        self.variant = model.variant
        self.tess_seg = int(tess_seg)
        self.fit_time_sec = float(getattr(model, "fit_time_sec", 0.0))
        self._contract = RepresentationContract(
            representation_id="bezier_patch", family=self.family, version="1.0",
            geometry_domain="surface", distance_semantics=DISTANCE_SURFACE,
            capabilities={
                "field_eval": cap(False, "no_global_field", GUARANTEE_UNKNOWN),
                "signed_distance_eval": cap(False, "no_global_sdf", GUARANTEE_UNKNOWN),
                "implicit_function_eval": cap(False, "no_implicit_function", GUARANTEE_UNKNOWN),
                "gradient_eval": cap(False, "no_volume_gradient", GUARANTEE_UNKNOWN),
                "normal_eval": cap(True, "surface_normal_from_patch_query", GUARANTEE_SURFACE_ONLY),
                "surface_query": cap(True, "surface_parameter_point", GUARANTEE_SURFACE_ONLY),
                "surface_intersection": cap(True, "tessellated_ray_triangle", GUARANTEE_APPROXIMATE),
                "ray_intersection": cap(True, "ray_hit", GUARANTEE_APPROXIMATE),
                "ray_interval": cap(True, "bounds_interval", GUARANTEE_CONSERVATIVE),
                "bounding_volume": cap(True, "patch_control_bbox", GUARANTEE_CONSERVATIVE),
                "inside_outside": cap(False, "open_surface_no_inside", GUARANTEE_UNKNOWN),
                "curvature_eval": cap(True, "surface_curvature_proxy", GUARANTEE_APPROXIMATE),
                "error_estimate": cap(True, "surface_projection_residual", GUARANTEE_APPROXIMATE),
                "local_refinement": cap(True, "tessellation_refinement", GUARANTEE_APPROXIMATE),
                "lod_generation": cap(True, "patch_count_and_tessellation_lod", GUARANTEE_APPROXIMATE),
                "serialization": cap(True, "control_net_payload", GUARANTEE_EXACT),
            },
            assumptions=["surface-only; no global field or inside/outside query", "seams not guaranteed watertight or G1"],
            boundary_requirements={"positional_tolerance": 0.02, "normal_deg_tolerance": 15.0, "watertight": False},
        )

    @property
    def contract(self) -> RepresentationContract:
        return self._contract

    @classmethod
    def fit(cls, name: str, split: Dict[str, Any], max_patches: int = 16, degree: int = 3,
            grid: int = 7, tess_seg: int = 2) -> "BezierPatchAdapter":
        m = ugpm.BezierPatchModel.fit(name, split, max_patches=max_patches, degree=degree, grid=grid)
        return cls(m, name, tess_seg=tess_seg)

    def bounds(self):
        b = self.model.bounds()
        if b is None:
            ctrl = self.model.ar.get("controls")
            if ctrl is not None and np.asarray(ctrl).size:
                flat = np.asarray(ctrl).reshape(-1, 3)
                return flat.min(axis=0), flat.max(axis=0)
        return b

    def surface_query(self, P: np.ndarray) -> SurfaceParameterResult:
        out = self.model.project_surface(P)
        return SurfaceParameterResult(quantity="surface_parameter_point", semantics="bezier_patch_projection",
                                      guarantee=GUARANTEE_SURFACE_ONLY, error_kind="combined_surface_residual",
                                      error_estimate=np.abs(out["distance"]), representation_id=self.family,
                                      positions=out["point"], normals=out["normal"],
                                      patch_ids=out["patch"], uv=np.stack([out["u"], out["v"]], axis=1),
                                      residual=out["distance"], curvatures=out["curvature_proxy"])

    def curvature_proxy(self, P: np.ndarray) -> np.ndarray:
        return self.surface_query(P).curvatures

    def tessellate(self, nseg: Optional[int] = None) -> np.ndarray:
        return self.model.tessellate(self.tess_seg if nseg is None else int(nseg))

    def ray_intersect(self, origin, direction, t_min: float = 0.0, t_max: float = 5.0) -> RayIntervalResult:
        o, d = _as_rays(origin, direction)
        bmin, bmax = self.bounds_or_domain()
        te, tx, valid = _ray_box_interval(o, d, bmin, bmax, t_min, t_max)
        tris = self.tessellate()
        # clip t_max by each ray interval; triangle test then bound check
        hit_all, t_all, _, fnorm = _ray_triangles(o, d, tris, t_min=t_min, t_max=t_max)
        inside_interval = valid & (t_all >= te - 1e-6) & (t_all <= tx + 1e-6)
        hit = hit_all & inside_interval
        t = np.where(hit, t_all, -1.0)
        R = len(o)
        pos = np.zeros((R, 3)); nrm = np.zeros((R, 3)); res = np.full(R, np.nan)
        if np.any(hit):
            hi = np.where(hit)[0]
            p = o[hi] + d[hi] * t[hi][:, None]
            out = self.surface_query(p)
            pos[hi] = out.positions; nrm[hi] = out.normals; res[hi] = out.residual
        return RayIntervalResult(quantity="ray_intersection", semantics="bezier_patch_tessellated_ray_triangle",
                                 guarantee=GUARANTEE_APPROXIMATE, error_kind="approximate",
                                 error_estimate=np.abs(res), representation_id=self.family,
                                 hit=hit, t=t, interval=(te, tx), positions=pos, normals=nrm,
                                 residual=res, method="ray_triangle", iterations=np.ones(R, dtype=np.int32))

    def serialize_payload(self) -> bytes:
        return self.model.serialize()["raw"]

    @classmethod
    def from_payload(cls, raw: bytes, header: Optional[Dict[str, Any]] = None):
        h = header or {}
        m = ugpm.BezierPatchModel.from_bytes(raw)
        return cls(m, h.get("shape_name", "deserialized"), tess_seg=int(h.get("config", {}).get("tess_seg", 2)))


def _bernstein_basis_deriv(t: np.ndarray, deg: int):
    t = np.asarray(t, dtype=np.float64)
    B = np.stack([math.comb(deg, i) * (t ** i) * ((1.0 - t) ** (deg - i)) for i in range(deg + 1)], axis=1)
    if deg == 0:
        dB = np.zeros_like(B)
    else:
        dB = np.stack([deg * (math.comb(deg - 1, i - 1) if i > 0 else 0.0) * (t ** (i - 1)) * ((1.0 - t) ** (deg - 1 - (i - 1))) if i > 0 else
                       -deg * (math.comb(deg - 1, i) if i <= deg - 1 else 0.0) * (t ** i) * ((1.0 - t) ** (deg - 1 - i)) if i <= deg - 1 else 0.0
                       for i in range(deg + 1)], axis=1)
    return B, dB


class NURBSPatchAdapter(UniversalRepresentation):
    """Rational tensor-product patch (single-span clamped NURBS/rational Bezier)."""
    family = "nurbs_patch"

    def __init__(self, name: str, controls: np.ndarray, weights: np.ndarray, degrees: Tuple[int, int],
                 meta: Optional[Dict[str, Any]] = None, tess_seg: int = 2,
                 flips: Optional[np.ndarray] = None):
        super().__init__({"kind": "nurbs_patch", "degrees": list(degrees), "tess_seg": int(tess_seg)})
        self.shape_name = name
        self.controls = np.asarray(controls, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.flips = np.ones(len(self.controls), dtype=np.float64) if flips is None else np.asarray(flips, dtype=np.float64)
        self.degrees = (int(degrees[0]), int(degrees[1]))
        self.meta = dict(meta or {})
        self.tess_seg = int(tess_seg)
        self.variant = "multi_patch_rational_clamped_nurbs"
        self._contract = RepresentationContract(
            representation_id="nurbs_patch", family=self.family, version="1.0",
            geometry_domain="surface", distance_semantics=DISTANCE_SURFACE,
            capabilities={
                "field_eval": cap(False, "no_global_field", GUARANTEE_UNKNOWN),
                "signed_distance_eval": cap(False, "no_global_sdf", GUARANTEE_UNKNOWN),
                "implicit_function_eval": cap(False, "no_implicit_function", GUARANTEE_UNKNOWN),
                "gradient_eval": cap(False, "no_volume_gradient", GUARANTEE_UNKNOWN),
                "normal_eval": cap(True, "rational_surface_normal", GUARANTEE_SURFACE_ONLY),
                "surface_query": cap(True, "rational_surface_uv_projection", GUARANTEE_SURFACE_ONLY),
                "surface_intersection": cap(True, "tessellated_ray_triangle", GUARANTEE_APPROXIMATE),
                "ray_intersection": cap(True, "ray_hit", GUARANTEE_APPROXIMATE),
                "ray_interval": cap(True, "bounds_interval", GUARANTEE_CONSERVATIVE),
                "bounding_volume": cap(True, "control_bbox", GUARANTEE_CONSERVATIVE),
                "inside_outside": cap(False, "open_surface_no_inside", GUARANTEE_UNKNOWN),
                "curvature_eval": cap(True, "surface_curvature_proxy", GUARANTEE_APPROXIMATE),
                "error_estimate": cap(True, "projection_residual", GUARANTEE_APPROXIMATE),
                "local_refinement": cap(True, "tessellation_refinement", GUARANTEE_APPROXIMATE),
                "lod_generation": cap(True, "degree_patch_tessellation_lod", GUARANTEE_APPROXIMATE),
                "serialization": cap(True, "rational_control_net_payload", GUARANTEE_EXACT),
            },
            assumptions=["single clamped knot span per patch (rational Bezier special case of NURBS)",
                         "surface-only; seams and watertightness not guaranteed"],
            boundary_requirements={"positional_tolerance": 0.02, "normal_deg_tolerance": 15.0, "watertight": False},
        )

    @property
    def contract(self) -> RepresentationContract:
        return self._contract

    @staticmethod
    def default_weights(deg_u: int, deg_v: int) -> np.ndarray:
        W = np.ones((deg_u + 1, deg_v + 1), dtype=np.float64)
        for i in range(deg_u + 1):
            for j in range(deg_v + 1):
                W[i, j] = 1.0 + 0.16 * (((i - deg_u / 2) ** 2) + ((j - deg_v / 2) ** 2))
        return W

    @classmethod
    def fit(cls, name: str, split: Dict[str, Any], max_patches: int = 12, degree: int = 2,
            tess_seg: int = 2) -> "NURBSPatchAdapter":
        P = np.asarray(split["surface_fit"]["P"], dtype=np.float64)
        N = np.asarray(split["surface_fit"]["N"], dtype=np.float64)
        groups = ugpm._surface_decompose(P, N, int(max_patches), min_points=24 if degree >= 3 else 12)
        p = q = int(degree)
        nu = nv = p + 1
        Wbase = cls.default_weights(p, q)
        all_c = []; all_w = []; mean_normals = []
        for g in groups:
            Pg = P[g]
            if len(Pg) < 8:
                continue
            c = Pg.mean(axis=0)
            _, _, vt = np.linalg.svd(Pg - c, full_matrices=False)
            axes = vt[:2].T
            proj = (Pg - c) @ axes
            lo = np.percentile(proj, 2, axis=0); hi = np.percentile(proj, 98, axis=0)
            span = np.maximum(hi - lo, 1e-5)
            uv = np.clip((proj - lo) / span[None, :], 0.0, 1.0)
            Bu, _ = _bernstein_basis_deriv(uv[:, 0], p)
            Bv, _ = _bernstein_basis_deriv(uv[:, 1], q)
            A = np.einsum("ni,nj->nij", Bu, Bv).reshape(len(Pg), nu * nv)
            w = Wbase.reshape(-1)
            rhs = Pg * (A @ w)[:, None]
            Q, *_ = np.linalg.lstsq(A, rhs, rcond=None)
            C = (Q / w[:, None]).reshape(nu, nv, 3)
            all_c.append(C); all_w.append(Wbase.copy()); mean_normals.append(N[g].mean(axis=0))
        if not all_c:
            raise ValueError("no NURBS patches fitted")
        meta = {"max_patches": int(max_patches), "patches": int(len(all_c)), "degree": int(degree),
                "patch_control_max": float(np.max([np.max(np.abs(c)) for c in all_c])),
                "surface_only": True, "rational_basis": "tensor_product_bernstein_derived_from_single_clamped_span"}
        obj = cls(name, np.asarray(all_c), np.asarray(all_w), (p, q), meta=meta, tess_seg=tess_seg)
        flips = []
        for pi in range(len(all_c)):
            _, nn, _ = obj.patch_eval(np.array([pi]), np.array([0.5]), np.array([0.5]))
            flips.append(1.0 if float(np.dot(nn[0], mean_normals[pi])) >= 0 else -1.0)
        obj.flips = np.asarray(flips, dtype=np.float64)
        return obj

    def parameter_count(self) -> int:
        return int(self.controls.size + self.weights.size)

    def patch_eval(self, pid: np.ndarray, u: np.ndarray, v: np.ndarray):
        pid = np.asarray(pid, dtype=np.int64)
        u = np.asarray(u, dtype=np.float64); v = np.asarray(v, dtype=np.float64)
        p, q = self.degrees
        Bu, dBu = _bernstein_basis_deriv(u, p)
        Bv, dBv = _bernstein_basis_deriv(v, q)
        B = np.einsum("ni,nj->nij", Bu, Bv)  # N,nu,nv
        dBu2 = np.einsum("ni,nj->nij", dBu, Bv)
        dBv2 = np.einsum("ni,nj->nij", Bu, dBv)
        C = self.controls[pid]; W = self.weights[pid]
        hom = np.einsum("nij,nijc->nc", B, C * W[:, :, :, None])
        wsum = np.einsum("nij,nij->n", B, W)
        wsum = np.maximum(wsum, 1e-12)
        pos = hom / wsum[:, None]
        dhu = np.einsum("nij,nijc->nc", dBu2, C * W[:, :, :, None])
        dwu = np.einsum("nij,nij->n", dBu2, W)
        dhu2 = dhu / wsum[:, None] - hom * (dwu / (wsum ** 2))[:, None]
        dhv = np.einsum("nij,nijc->nc", dBv2, C * W[:, :, :, None])
        dwv = np.einsum("nij,nij->n", dBv2, W)
        dhv2 = dhv / wsum[:, None] - hom * (dwv / (wsum ** 2))[:, None]
        nrm = normalize(np.cross(dhu2, dhv2)) * self.flips[pid][:, None]
        return pos, nrm, (dhu2, dhv2)

    def _grid_positions(self) -> np.ndarray:
        G = 5
        ts = np.linspace(0.0, 1.0, G)
        U, V = np.meshgrid(ts, ts, indexing="ij")
        u = U.ravel(); v = V.ravel()
        Pn = len(self.controls)
        out = np.zeros((Pn, len(u), 3))
        for pi in range(Pn):
            pos, _, _ = self.patch_eval(np.full(len(u), pi, dtype=np.int64), u, v)
            out[pi] = pos
        return out

    def surface_query(self, P: np.ndarray) -> SurfaceParameterResult:
        Q = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        G = 5
        grid = self._grid_positions()
        ts = np.linspace(0.0, 1.0, G)
        Ug, Vg = np.meshgrid(ts, ts, indexing="ij")
        uu = Ug.ravel(); vv = Vg.ravel()
        allpos = grid.reshape(-1, 3)
        d2 = np.sum((Q[:, None, :] - allpos[None, :, :]) ** 2, axis=2)
        best = np.argmin(d2, axis=1)
        Pn = len(self.controls)
        patch = (best // (G * G)).astype(np.int64)
        gidx = best % (G * G)
        u = uu[gidx].copy(); v = vv[gidx].copy()
        # Gauss-Newton projection using finite-difference surface tangents
        eps = 1e-4
        for pi in np.unique(patch):
            sel = np.where(patch == pi)[0]
            q = Q[sel]; ui = u[sel].copy(); vi = v[sel].copy()
            for _ in range(4):
                pos, _, _ = self.patch_eval(np.full(len(q), pi, dtype=np.int64), ui, vi)
                up = self.patch_eval(np.full(len(q), pi, dtype=np.int64), np.clip(ui + eps, 0, 1), vi)[0]
                um = self.patch_eval(np.full(len(q), pi, dtype=np.int64), np.clip(ui - eps, 0, 1), vi)[0]
                vp = self.patch_eval(np.full(len(q), pi, dtype=np.int64), ui, np.clip(vi + eps, 0, 1))[0]
                vm = self.patch_eval(np.full(len(q), pi, dtype=np.int64), ui, np.clip(vi - eps, 0, 1))[0]
                du = (up - um) / np.maximum(2 * eps, 1e-9)
                dv = (vp - vm) / np.maximum(2 * eps, 1e-9)
                r = pos - q
                a11 = np.sum(du * du, axis=1) + 1e-10; a12 = np.sum(du * dv, axis=1)
                a22 = np.sum(dv * dv, axis=1) + 1e-10
                b1 = np.sum(du * r, axis=1); b2 = np.sum(dv * r, axis=1)
                det = np.where(np.abs(a11 * a22 - a12 * a12) < 1e-12, 1e-12, a11 * a22 - a12 * a12)
                du_step = -(a22 * b1 - a12 * b2) / det
                dv_step = -(-a12 * b1 + a11 * b2) / det
                ui = np.clip(ui + np.clip(du_step, -0.25, 0.25), 0.0, 1.0)
                vi = np.clip(vi + np.clip(dv_step, -0.25, 0.25), 0.0, 1.0)
            u[sel] = ui; v[sel] = vi
        pos, nrm, _ = self.patch_eval(patch, u, v)
        dist = np.linalg.norm(pos - Q, axis=1)
        # project normals vs local chart orientation using query direction fallback
        # curvature proxy from normal finite differences
        chip = np.clip(u + 1e-3, 0, 1); chim = np.clip(u - 1e-3, 0, 1)
        _, nu, _ = self.patch_eval(patch, chip, v); _, num, _ = self.patch_eval(patch, chim, v)
        _, nv, _ = self.patch_eval(patch, u, np.clip(v + 1e-3, 0, 1))
        _, nvm, _ = self.patch_eval(patch, u, np.clip(v - 1e-3, 0, 1))
        curv = np.sqrt((np.linalg.norm(nu - num, axis=1) / 2e-3) ** 2 + (np.linalg.norm(nv - nvm, axis=1) / 2e-3) ** 2)
        return SurfaceParameterResult(quantity="surface_parameter_point", semantics="nurbs_rational_patch_projection",
                                      guarantee=GUARANTEE_SURFACE_ONLY, error_kind="projection_residual",
                                      error_estimate=dist, representation_id=self.family,
                                      positions=pos, normals=nrm, patch_ids=patch,
                                      uv=np.stack([u, v], axis=1), residual=dist, curvatures=curv)

    def bounds(self):
        flat = self.controls.reshape(-1, 3)
        return flat.min(axis=0), flat.max(axis=0)

    def tessellate(self, nseg: Optional[int] = None) -> np.ndarray:
        nseg = self.tess_seg if nseg is None else int(nseg)
        ts = np.linspace(0.0, 1.0, nseg + 1)
        U, V = np.meshgrid(ts, ts, indexing="ij")
        u = U.ravel(); v = V.ravel()
        tris = []
        for pi in range(len(self.controls)):
            pos, _, _ = self.patch_eval(np.full(len(u), pi, dtype=np.int64), u, v)
            pos = pos.reshape(nseg + 1, nseg + 1, 3)
            for i in range(nseg):
                for j in range(nseg):
                    p00 = pos[i, j]; p10 = pos[i + 1, j]; p01 = pos[i, j + 1]; p11 = pos[i + 1, j + 1]
                    tris.append([p00, p10, p11]); tris.append([p00, p11, p01])
        return np.asarray(tris, dtype=np.float64)

    def ray_intersect(self, origin, direction, t_min: float = 0.0, t_max: float = 5.0) -> RayIntervalResult:
        o, d = _as_rays(origin, direction)
        bmin, bmax = self.bounds()
        te, tx, valid = _ray_box_interval(o, d, bmin, bmax, t_min, t_max)
        hit_all, t_all, _, _ = _ray_triangles(o, d, self.tessellate(), t_min=t_min, t_max=t_max)
        hit = hit_all & valid & (t_all >= te - 1e-6) & (t_all <= tx + 1e-6)
        t = np.where(hit, t_all, -1.0)
        R = len(o)
        pos = np.zeros((R, 3)); nrm = np.zeros((R, 3)); res = np.full(R, np.nan)
        if np.any(hit):
            hi = np.where(hit)[0]
            p = o[hi] + d[hi] * t[hi][:, None]
            out = self.surface_query(p)
            pos[hi] = out.positions; nrm[hi] = out.normals; res[hi] = out.residual
        return RayIntervalResult(quantity="ray_intersection", semantics="nurbs_patch_tessellated_ray_triangle",
                                 guarantee=GUARANTEE_APPROXIMATE, error_kind="approximate",
                                 error_estimate=np.abs(res), representation_id=self.family,
                                 hit=hit, t=t, interval=(te, tx), positions=pos, normals=nrm,
                                 residual=res, method="ray_triangle", iterations=np.ones(R, dtype=np.int32))

    def serialize_payload(self) -> bytes:
        meta = {"family": self.family, "meta": self.meta, "degrees": list(self.degrees),
                "tess_seg": int(self.tess_seg), "variant": self.variant}
        return _pack_meta(meta, {"controls": self.controls, "weights": self.weights, "flips": self.flips})

    @classmethod
    def from_payload(cls, raw: bytes, header: Optional[Dict[str, Any]] = None):
        meta, arrays = ugb.unpack_payload(raw)
        if meta.get("family") != cls.family:
            raise ValueError("not a nurbs_patch payload")
        h = header or {}
        return cls(h.get("shape_name", "deserialized"), arrays["controls"], arrays["weights"],
                   tuple(meta.get("degrees", [2, 2])), meta=meta.get("meta", {}),
                   tess_seg=int(meta.get("tess_seg", 2)), flips=arrays.get("flips"))


class TriangleMeshAdapter(UniversalRepresentation):
    family = "triangle_mesh"

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, name: str):
        super().__init__({"kind": "triangle_mesh"})
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.shape_name = name
        self.variant = "triangle_surface_mesh"
        self._contract = RepresentationContract(
            representation_id="triangle_mesh", family=self.family, version="1.0",
            geometry_domain="surface", distance_semantics=DISTANCE_MESH,
            capabilities={
                "field_eval": cap(False, "no_global_field", GUARANTEE_UNKNOWN),
                "signed_distance_eval": cap(False, "no_global_sdf", GUARANTEE_UNKNOWN),
                "implicit_function_eval": cap(False, "no_implicit_function", GUARANTEE_UNKNOWN),
                "gradient_eval": cap(False, "no_volume_gradient", GUARANTEE_UNKNOWN),
                "normal_eval": cap(True, "closest_triangle_normal", GUARANTEE_SURFACE_ONLY),
                "surface_query": cap(True, "closest_surface_point", GUARANTEE_APPROXIMATE),
                "surface_intersection": cap(True, "ray_triangle_exact_linear_surface", GUARANTEE_EXACT),
                "ray_intersection": cap(True, "ray_hit", GUARANTEE_EXACT),
                "ray_interval": cap(True, "bounds_interval", GUARANTEE_CONSERVATIVE),
                "bounding_volume": cap(True, "vertex_bbox", GUARANTEE_EXACT),
                "inside_outside": cap(False, "not_certified_closed_surface", GUARANTEE_UNKNOWN),
                "curvature_eval": cap(False, "piecewise_planar", GUARANTEE_UNKNOWN),
                "error_estimate": cap(True, "closest_distance_no_sign", GUARANTEE_APPROXIMATE),
                "local_refinement": cap(True, "subdivision", GUARANTEE_APPROXIMATE),
                "lod_generation": cap(True, "mesh_decimation_lod", GUARANTEE_APPROXIMATE),
                "serialization": cap(True, "vertex_face_payload", GUARANTEE_EXACT),
            },
            assumptions=["surface-only triangle mesh; no signed field or guaranteed watertightness"],
            boundary_requirements={"positional_tolerance": 0.02, "normal_deg_tolerance": 20.0, "watertight": False},
        )

    @property
    def contract(self) -> RepresentationContract:
        return self._contract

    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]

    def bounds(self):
        if len(self.vertices) == 0:
            return np.zeros(3), np.zeros(3)
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def parameter_count(self) -> int:
        return int(self.vertices.size + self.faces.size)

    def surface_query(self, P: np.ndarray) -> SurfaceParameterResult:
        Q = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        tris = self.triangles()
        if len(Q) > 2 and len(tris) > 24:
            # fast exact unsigned closest-distance via BVH; positions/normals approximated
            # by nearest vertex + incident face-normal average for large audit batches.
            bvh = TriangleBVH(tris)
            dist = np.maximum(bvh.closest_distance(Q), 0.0)
            if len(self.vertices):
                vnormals = np.zeros_like(self.vertices)
                fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
                for k in range(3):
                    np.add.at(vnormals, self.faces[:, k], fn)
                vnormals = normalize(vnormals)
                # nearest vertex (chunked)
                pos = np.zeros_like(Q); nrm = np.zeros_like(Q)
                for i in range(len(Q)):
                    j = int(np.argmin(np.sum((self.vertices - Q[i][None, :]) ** 2, axis=1)))
                    pos[i] = self.vertices[j]; nrm[i] = vnormals[j] if np.linalg.norm(vnormals[j]) > 1e-9 else np.array([0.0, 0.0, 1.0])
            else:
                pos = Q.copy(); nrm = np.tile([0.0, 0.0, 1.0], (len(Q), 1))
            return SurfaceParameterResult(quantity="surface_parameter_point", semantics="triangle_mesh_closest_distance_bvh",
                                          guarantee=GUARANTEE_SURFACE_ONLY, error_kind="unsigned_surface_distance",
                                          error_estimate=dist, representation_id=self.family,
                                          positions=pos, normals=nrm, residual=dist)
        # brute-force closest point for small query/mesh sizes
        best_d2 = np.full(len(Q), np.inf); best_pos = np.zeros_like(Q); best_n = np.zeros_like(Q)
        for ti in range(len(tris)):
            a, b, c = tris[ti]
            n = normalize(np.cross(b - a, c - a))
            for qi in range(len(Q)):
                # use vectorized triangle closest point in future; here small audit sets
                # barycentric projection and edge clamps
                p = Q[qi]
                v0 = b - a; v1 = c - a; v2 = p - a
                d00 = np.dot(v0, v0); d01 = np.dot(v0, v1); d11 = np.dot(v1, v1)
                d20 = np.dot(v2, v0); d21 = np.dot(v2, v1)
                den = d00 * d11 - d01 * d01
                if abs(den) < 1e-14:
                    q = a
                else:
                    v = (d11 * d20 - d01 * d21) / den
                    w = (d00 * d21 - d01 * d20) / den
                    if v >= 0 and w >= 0 and v + w <= 1:
                        q = a + v * v0 + w * v1
                    else:
                        # clamp to edges
                        def seg_closest(p0, p1):
                            ab = p1 - p0; t = float(np.clip(np.dot(p - p0, ab) / max(np.dot(ab, ab), 1e-14), 0, 1))
                            return p0 + t * ab
                        qs = [seg_closest(a, b), seg_closest(b, c), seg_closest(c, a)]
                        q = min(qs, key=lambda x: float(np.sum((p - x) ** 2)))
                dd = float(np.sum((p - q) ** 2))
                if dd < best_d2[qi]:
                    best_d2[qi] = dd; best_pos[qi] = q; best_n[qi] = n
        dist = np.sqrt(np.maximum(best_d2, 0.0))
        return SurfaceParameterResult(quantity="surface_parameter_point", semantics="triangle_mesh_closest_point",
                                      guarantee=GUARANTEE_SURFACE_ONLY, error_kind="unsigned_surface_distance",
                                      error_estimate=dist, representation_id=self.family,
                                      positions=best_pos, normals=best_n, residual=dist)

    def ray_intersect(self, origin, direction, t_min: float = 0.0, t_max: float = 5.0) -> RayIntervalResult:
        o, d = _as_rays(origin, direction)
        bmin, bmax = self.bounds()
        te, tx, valid = _ray_box_interval(o, d, bmin, bmax, t_min, t_max)
        hit_all, t_all, face, _ = _ray_triangles(o, d, self.triangles(), t_min=t_min, t_max=t_max)
        hit = hit_all & valid & (t_all >= te - 1e-6) & (t_all <= tx + 1e-6)
        t = np.where(hit, t_all, -1.0)
        R = len(o)
        pos = np.zeros((R, 3)); nrm = np.zeros((R, 3)); res = np.zeros(R)
        if np.any(hit):
            hi = np.where(hit)[0]
            pos[hi] = o[hi] + d[hi] * t[hi][:, None]
            tris = self.triangles()
            for j in hi:
                fi = int(face[j])
                n = normalize(np.cross(tris[fi, 1] - tris[fi, 0], tris[fi, 2] - tris[fi, 0]))
                # orient toward ray origin consistently
                if np.dot(n, d[j]) > 0:
                    n = -n
                nrm[j] = n
        return RayIntervalResult(quantity="ray_intersection", semantics="triangle_mesh_ray_triangle",
                                 guarantee=GUARANTEE_EXACT, error_kind="exact",
                                 error_estimate=res, representation_id=self.family,
                                 hit=hit, t=t, interval=(te, tx), positions=pos, normals=nrm,
                                 residual=res, method="ray_triangle", iterations=np.ones(R, dtype=np.int32))

    def serialize_payload(self) -> bytes:
        meta = {"family": self.family, "variant": self.variant}
        return _pack_meta(meta, {"vertices": self.vertices, "faces": self.faces},
                          {"vertices": "<f4", "faces": "<i4"})

    @classmethod
    def from_payload(cls, raw: bytes, header: Optional[Dict[str, Any]] = None):
        meta, arrays = ugb.unpack_payload(raw)
        if meta.get("family") != cls.family:
            raise ValueError("not a triangle_mesh payload")
        return cls(arrays["vertices"], arrays["faces"], (header or {}).get("shape_name", "deserialized"))


# ---------------------------------------------------------------------------
# Registry / factory
# ---------------------------------------------------------------------------
FAMILY_CLASSES = {
    "analytic_primitive": AnalyticPrimitive,
    "local_taylor_field": LocalTaylorField,
    "polynomial_implicit": ImplicitModelAdapter,
    "rational_implicit": ImplicitModelAdapter,
    "fourier_spectral": ImplicitModelAdapter,
    "compact_rbf": ImplicitModelAdapter,
    "local_hermite": LocalHermiteAdapter,
    "sparse_volumetric": SparseOctreeAdapter,
    "usir_sdf": USIRAdapter,
    "structural_program": StructuralProgramAdapter,
    "hybrid_residual": HybridResidualAdapter,
    "bezier_patch": BezierPatchAdapter,
    "nurbs_patch": NURBSPatchAdapter,
    "triangle_mesh": TriangleMeshAdapter,
}


def deserialize_representation(family: str, payload: bytes, header: Optional[Dict[str, Any]] = None) -> UniversalRepresentation:
    if family not in FAMILY_CLASSES:
        raise UnsupportedFeatureError(f"unsupported mandatory representation family {family!r}")
    cls = FAMILY_CLASSES[family]
    return cls.from_payload(payload, header or {"family": family})


def contract_catalog() -> Dict[str, Dict[str, Any]]:
    """Static capability catalogue for all implemented families."""
    out = {}
    dummy_configs = {
        "analytic_primitive": lambda: AnalyticPrimitive("sphere", {"center": [0, 0, 0], "radius": 0.4}),
        "local_taylor_field": lambda: LocalTaylorField("catalog", {"centers": np.zeros((1, 3)), "halves": np.ones((1, 3)),
                                                                   "exponents": np.zeros((1, 3), dtype=int), "coeffs": np.zeros((1, 1))},
                                                      {"bbox_min": [-1, -1, -1], "bbox_max": [1, 1, 1],
                                                       "config": {"cells": [1, 1, 1], "degree": 1}, "terms": 1}),
        "polynomial_implicit": lambda: _catalog_implicit("polynomial_implicit"),
        "rational_implicit": lambda: _catalog_implicit("rational_implicit"),
        "fourier_spectral": lambda: _catalog_implicit("fourier_spectral"),
        "compact_rbf": lambda: _catalog_implicit("compact_rbf"),
        "local_hermite": lambda: _catalog_hermite(),
        "sparse_volumetric": lambda: _catalog_sparse(),
        "usir_sdf": lambda: _catalog_usir(),
        "structural_program": lambda: _catalog_structural(),
        "hybrid_residual": lambda: _catalog_hybrid(),
        "bezier_patch": lambda: _catalog_bezier(),
        "nurbs_patch": lambda: NURBSPatchAdapter("catalog", np.zeros((1, 2, 2, 3)), np.ones((1, 2, 2)), (1, 1)),
        "triangle_mesh": lambda: TriangleMeshAdapter(np.zeros((3, 3)), np.array([[0, 1, 2]]), "catalog"),
    }
    for fam, fn in dummy_configs.items():
        try:
            obj = fn()
            out[fam] = {"contract": obj.contract.to_dict(), "variant": obj.variant,
                        "capabilities": sorted(k for k, v in obj.contract.capabilities.items() if v.supported)}
        except Exception as e:
            out[fam] = {"error": f"{type(e).__name__}: {e}"}
    return out


def _catalog_implicit(fam):
    cls = {"polynomial_implicit": ugim.PolynomialImplicitModel, "rational_implicit": ugim.RationalImplicitModel,
           "fourier_spectral": ugim.SpectralFourierModel, "compact_rbf": ugim.CompactRBFModel}[fam]
    m = cls("catalog", {})
    return ImplicitModelAdapter(m, "catalog")


def _catalog_hermite():
    m = uglm.LocalHermiteModel("catalog", {})
    return LocalHermiteAdapter(m, "catalog")


def _catalog_sparse():
    m = uglm.SparseOctreeModel("catalog", {})
    return SparseOctreeAdapter(m, "catalog")


def _catalog_usir():
    uir_mod = getattr(uir, "Module", None)
    dummy = None
    try:
        import universal_ir as _u
        dummy = _u.Module("catalog")
    except Exception:
        pass
    return USIRAdapter(dummy, "catalog", {"kind": "grid"}, {}, False)


def _catalog_structural():
    m = ugsm.StructuralProgramModel("catalog", {})
    m.meta = {"primitives": 1, "combine_ops": []}
    return StructuralProgramAdapter(m, "catalog")


def _catalog_hybrid():
    m = ugh.HybridModel("catalog", {})
    return HybridResidualAdapter(m, "catalog")


def _catalog_bezier():
    m = ugpm.BezierPatchModel("catalog", {"degree": 2, "patches": 0, "grid": 5})
    m.meta = {"patches": 0, "degree": 2, "grid": 5}
    m.ar = {"controls": np.zeros((0, 9, 3)), "flips": np.zeros((0,), dtype=np.int32)}
    return BezierPatchAdapter(m, "catalog")
