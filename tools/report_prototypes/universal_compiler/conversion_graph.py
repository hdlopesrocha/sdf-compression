#!/usr/bin/env python3
"""Directed representation conversion graph, metadata and conversion planner.

Every edge declares input/output types, mathematical assumptions, exactness,
approximation model, complexity, memory, topology risk, supported geometry
classes and validation requirements.  Converters execute real sampling/fitting
and evaluate measured errors on independent probe points; the planner chooses
paths subject to error/cost budgets and refuses infeasible conversions.
"""
from __future__ import annotations

import copy
import math
import sys
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UGR = ROOT / "tools" / "report_prototypes" / "universal_geometry"
for p in (str(HERE), str(UGR), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "structure",
          ROOT / "tools" / "report_prototypes" / "multiresolution"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import representations as rp
from representations import (
    UniversalRepresentation, AnalyticPrimitive, LocalTaylorField, ImplicitModelAdapter,
    LocalHermiteAdapter, SparseOctreeAdapter, USIRAdapter, StructuralProgramAdapter,
    HybridResidualAdapter, BezierPatchAdapter, NURBSPatchAdapter, TriangleMeshAdapter,
    deserialize_representation, normalize, fd_gradient,
)
from contracts import UnsupportedFeatureError, CapabilityError
import base as ugb
import implicit_models as ugim
import local_models as uglm
import structural as ugsm
import hybrid as ugh
import parametric as ugpm
import sdf_grammar as sg
from aircraft_generator import _grid_coords, marching_tetrahedra, mesh_watertight_stats

DOMAIN_HALF = 0.62
FIELD_FAMILIES = [
    "analytic_primitive", "usir_sdf", "polynomial_implicit", "rational_implicit",
    "fourier_spectral", "compact_rbf", "local_hermite", "sparse_volumetric",
    "structural_program", "hybrid_residual", "local_taylor_field",
]
SURFACE_FAMILIES = ["bezier_patch", "nurbs_patch", "triangle_mesh"]
ALL_FAMILIES = FIELD_FAMILIES + SURFACE_FAMILIES


def _source_field_fn(source: UniversalRepresentation):
    def fn(P):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        try:
            return np.asarray(source.evaluate_implicit(P).values, dtype=np.float64).reshape(-1)
        except CapabilityError:
            return np.asarray(source.evaluate_sdf(P).values, dtype=np.float64).reshape(-1)
    return fn


def _field_bounds(source: UniversalRepresentation, bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None):
    if bounds is not None:
        return np.asarray(bounds[0], dtype=np.float64), np.asarray(bounds[1], dtype=np.float64)
    b = source.bounds_or_domain()
    return np.asarray(b[0], dtype=np.float64), np.asarray(b[1], dtype=np.float64)


def _uniform_points(lo: np.ndarray, hi: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(lo, hi, size=(n, 3))


def _extract_mesh_from_fn(fn, lo: np.ndarray, hi: np.ndarray, n: int = 16):
    half = float(max(np.max(np.abs(lo)), np.max(np.abs(hi)), 0.1))
    pts, dims = _grid_coords(n, n, n, extent=half)
    vals = np.asarray(fn(pts), dtype=np.float64).reshape(dims)
    vals = np.where(np.isfinite(vals), vals, 1.0)
    verts, faces = marching_tetrahedra(vals, pts, value_fn=fn)
    stats = mesh_watertight_stats(verts, faces) if len(verts) else {"vertices": 0, "triangles": 0}
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64), stats


def _sample_surface_from_mesh(verts: np.ndarray, faces: np.ndarray, fn, n: int = 180,
                              seed: int = 20261231) -> Tuple[np.ndarray, np.ndarray]:
    if len(verts) == 0 or len(faces) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    rng = np.random.default_rng(seed)
    tris = verts[faces]
    areas = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    probs = areas / max(float(np.sum(areas)), 1e-12)
    idx = rng.choice(len(tris), size=min(n, len(tris) * 2), p=probs)
    u = rng.random((len(idx), 2))
    mask = u.sum(axis=1) > 1.0
    u[mask] = 1.0 - u[mask]
    P = tris[idx, 0] + u[:, 0:1] * (tris[idx, 1] - tris[idx, 0]) + u[:, 1:2] * (tris[idx, 2] - tris[idx, 0])
    if fn is not None:
        N = normalize(fd_gradient(fn, P, eps=5e-4))
    else:
        N = normalize(np.cross(tris[idx, 1] - tris[idx, 0], tris[idx, 2] - tris[idx, 0]))
    return P, N


def _probe_split(fn, name: str, lo: np.ndarray, hi: np.ndarray, surface_P: np.ndarray,
                 surface_N: np.ndarray, seed: int = 20261231) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    def pts(n):
        P = rng.uniform(lo, hi, size=(n, 3))
        return {"P": P, "V": np.asarray(fn(P), dtype=np.float64)}
    train = pts(160); val = pts(64); test = pts(80)
    train["surface_P"] = surface_P[:min(len(surface_P), 80)]
    train["surface_normal"] = surface_N[:min(len(surface_N), 80)]
    val["surface_P"] = surface_P[:min(len(surface_P), 32)]
    val["surface_normal"] = surface_N[:min(len(surface_N), 32)]
    test["surface_P"] = surface_P[:min(len(surface_P), 40)]
    test["surface_normal"] = surface_N[:min(len(surface_N), 40)]
    return {"name": name, "train": train, "val": val, "test": test,
            "surface_fit": {"P": surface_P, "N": surface_N, "V": np.asarray(fn(surface_P), dtype=np.float64)},
            "_fn": fn, "bounds_min": lo, "bounds_max": hi}


def _source_surface_samples(source: UniversalRepresentation, lo: np.ndarray, hi: np.ndarray,
                            n: int = 180) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if source.contract.geometry_domain == "surface":
        # use surface query on a deterministic sample of surface points via tessellation
        if isinstance(source, TriangleMeshAdapter):
            tris = source.triangles()
            P = tris.reshape(-1, 3)
            # sample triangle centroids / vertices
            rng = np.random.default_rng(7)
            idx = rng.choice(len(tris), size=min(n, len(tris)), replace=False)
            P = tris[idx].mean(axis=1)
            out = source.surface_query(P)
            return out.positions, out.normals, {"method": "triangle_mesh_samples"}
        elif hasattr(source, "tessellate"):
            tris = source.tessellate()
            rng = np.random.default_rng(7)
            idx = rng.choice(len(tris), size=min(n, len(tris)), replace=False)
            P = tris[idx].mean(axis=1)
            out = source.surface_query(P)
            return out.positions, out.normals, {"method": "tessellated_surface_samples"}
        else:
            raise UnsupportedFeatureError("surface source has no sampler")
    fn = _source_field_fn(source)
    verts, faces, st = _extract_mesh_from_fn(fn, lo, hi, n=14)
    P, N = _sample_surface_from_mesh(verts, faces, fn, n=n)
    return P, N, {"mesh": st}


def _field_values_for_audit(rep: UniversalRepresentation, P: np.ndarray) -> Optional[np.ndarray]:
    try:
        return np.asarray(rep.evaluate_implicit(P).values, dtype=np.float64).reshape(-1)
    except CapabilityError:
        try:
            return np.asarray(rep.evaluate_sdf(P).values, dtype=np.float64).reshape(-1)
        except CapabilityError:
            return None


def _evaluate_conversion_error(source, target, audit_P, source_surface_P=None, source_family="", target_family=""):
    out = {"field_error_rms": None, "field_error_max": None,
           "surface_error_rms": None, "surface_error_max": None,
           "sign_mismatch_fraction": None}
    v_src = _field_values_for_audit(source, audit_P)
    v_tgt = _field_values_for_audit(target, audit_P)
    if v_src is not None and v_tgt is not None:
        diff = v_src - v_tgt
        out["field_error_rms"] = float(np.sqrt(np.mean(diff ** 2)))
        out["field_error_max"] = float(np.max(np.abs(diff)))
        out["sign_mismatch_fraction"] = float(np.mean((v_src < 0) != (v_tgt < 0)))
    surfP = source_surface_P if source_surface_P is not None else audit_P
    if len(surfP):
        try:
            if target.contract.geometry_domain == "surface":
                q = target.surface_query(surfP)
                d = np.abs(q.residual)
            else:
                vt = _field_values_for_audit(target, surfP)
                if vt is not None:
                    try:
                        g = target.gradient(surfP)
                    except Exception:
                        g = fd_gradient(target._field_values, surfP, eps=1e-3)
                    d = np.abs(vt) / np.maximum(np.linalg.norm(g, axis=1), 0.05)
                else:
                    d = None
            if d is not None:
                out["surface_error_rms"] = float(np.sqrt(np.mean(d ** 2)))
                out["surface_error_max"] = float(np.max(d))
        except Exception:
            pass
    return out


def _fit_field_target(source, target_family: str, name: str, lo, hi, config: Dict[str, Any],
                      split: Dict[str, Any]):
    fn = _source_field_fn(source)
    if target_family == "polynomial_implicit":
        m = ugim.PolynomialImplicitModel.fit(name, split, degree=int(config.get("degree", 4)))
        return ImplicitModelAdapter(m, name)
    if target_family == "rational_implicit":
        m = ugim.RationalImplicitModel.fit(name, split, p_degree=int(config.get("p_degree", 4)),
                                           q_degree=int(config.get("q_degree", 1)))
        return ImplicitModelAdapter(m, name)
    if target_family == "fourier_spectral":
        m = ugim.SpectralFourierModel.fit(name, split, max_freq=int(config.get("max_freq", 2)))
        return ImplicitModelAdapter(m, name)
    if target_family == "compact_rbf":
        m = ugim.CompactRBFModel.fit(name, split, n_centers=int(config.get("n_centers", 32)),
                                     support=float(config.get("support", 1.0)))
        return ImplicitModelAdapter(m, name)
    if target_family == "local_hermite":
        m = uglm.LocalHermiteModel.fit(name, split, depth=int(config.get("depth", 2)),
                                       degree=int(config.get("degree", 2)))
        return LocalHermiteAdapter(m, name)
    if target_family == "sparse_volumetric":
        m = uglm.SparseOctreeModel.fit(name, split, max_depth=int(config.get("max_depth", 3)),
                                       margin=float(config.get("margin", 0.035)))
        return SparseOctreeAdapter(m, name)
    if target_family == "usir_sdf":
        m = ugim.USIRSDFBaselineModel.fit(name, split, kind="grid", dim=int(config.get("dim", 10)), bits=16)
        return USIRAdapter(m.module, name, dict(m.config), dict(m.meta), False)
    if target_family == "hybrid_residual":
        m = ugh.HybridModel.fit(name, split, base_kind=config.get("base_kind", "rbf"),
                                base_config=config.get("base_config", {"n_centers": 24, "support": 0.9}),
                                residual_depth=int(config.get("residual_depth", 2)),
                                residual_degree=int(config.get("residual_degree", 2)))
        return HybridResidualAdapter(m, name)
    if target_family == "local_taylor_field":
        return LocalTaylorField.fit(fn, name, (lo, hi), cells=tuple(config.get("cells", (2, 2, 2))),
                                    degree=int(config.get("degree", 3)))
    if target_family == "structural_program":
        m = ugsm.StructuralProgramModel.fit(name, split, max_primitives=int(config.get("max_primitives", 2)),
                                            segment_k=int(config.get("segment_k", 2)), refine=True)
        return StructuralProgramAdapter(m, name)
    if target_family == "bezier_patch":
        return BezierPatchAdapter.fit(name, split, max_patches=int(config.get("max_patches", 16)),
                                      degree=int(config.get("degree", 2)), grid=7,
                                      tess_seg=int(config.get("tess_seg", 2)))
    if target_family == "nurbs_patch":
        return NURBSPatchAdapter.fit(name, split, max_patches=int(config.get("max_patches", 12)),
                                     degree=int(config.get("degree", 2)),
                                     tess_seg=int(config.get("tess_seg", 2)))
    if target_family == "triangle_mesh":
        verts, faces, _ = _extract_mesh_from_fn(fn, lo, hi, n=int(config.get("grid_n", 16)))
        return TriangleMeshAdapter(verts, faces, name)
    raise ValueError(f"no converter to {target_family}")


def _convert_surface(source, target, name: str, config: Dict[str, Any], lo, hi):
    if target == "triangle_mesh":
        if isinstance(source, TriangleMeshAdapter):
            return TriangleMeshAdapter(source.vertices.copy(), source.faces.copy(), name)
        tris = source.tessellate()
        # split into vertices/faces with unique toleranced vertices for compactness
        flat = tris.reshape(-1, 3)
        keyed = {}
        verts = []; faces = []
        for i in range(len(flat)):
            key = tuple(np.round(flat[i], 8).tolist())
            j = keyed.get(key)
            if j is None:
                j = len(verts); keyed[key] = j; verts.append(flat[i])
            faces.append(j)
        faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        return TriangleMeshAdapter(np.asarray(verts, dtype=np.float64), faces, name)
    if target == "nurbs_patch" and isinstance(source, BezierPatchAdapter):
        m = source.model
        deg = m._degree
        ctrl = m.ar["controls"].reshape(-1, deg + 1, deg + 1, 3)
        weights = np.ones((len(ctrl), deg + 1, deg + 1), dtype=np.float64)
        meta = {"converted_from": "bezier_patch", "exact_rational_upgrade": True,
                "patches": int(len(ctrl)), "degree": int(deg)}
        return NURBSPatchAdapter(name, ctrl, weights, (deg, deg), meta=meta, tess_seg=source.tess_seg)
    if target == "compact_rbf":
        # Sample surface points + oriented normal offsets to fit an approximate implicit zero-set.
        if isinstance(source, TriangleMeshAdapter):
            tris = source.triangles()
        else:
            tris = source.tessellate()
        rng = np.random.default_rng(301)
        if len(tris) == 0:
            raise ValueError("empty surface conversion source")
        idx = rng.choice(len(tris), size=min(len(tris), 120), replace=False)
        P = tris[idx].mean(axis=1)
        out = source.surface_query(P)
        nrm = out.normals
        h = float(config.get("offset", 0.03))
        Probes = [P, P + h * nrm, P - h * nrm]
        vals = [np.zeros(len(P)), np.full(len(P), h), np.full(len(P), -h)]
        trainP = np.concatenate(Probes, axis=0); trainV = np.concatenate(vals, axis=0)
        # pseudo-field with smooth signed extrapolation along normals
        def fn(Q):
            outq = source.surface_query(np.asarray(Q, dtype=np.float64).reshape(-1, 3))
            # signed residual approximate using local normal dot
            return np.asarray(outq.residual, dtype=np.float64)
        testP = rng.uniform(lo, hi, size=(80, 3))
        split = {
            "name": name, "_fn": fn,
            "train": {"P": trainP, "V": trainV},
            "val": {"P": testP, "V": fn(testP)},
            "test": {"P": testP, "V": fn(testP)},
            "surface_fit": {"P": source.surface_query(testP[:40]).positions,
                            "N": source.surface_query(testP[:40]).normals,
                            "V": np.zeros(40)},
        }
        m = ugim.CompactRBFModel.fit(name, split, n_centers=int(config.get("n_centers", 32)),
                                     support=float(config.get("support", 1.0)))
        return ImplicitModelAdapter(m, name)
    if target == "triangle_mesh" and source.contract.geometry_domain == "surface":
        raise ValueError("unhandled surface conversion")
    raise ValueError(f"no surface conversion {source.family}->{target}")


@dataclass
class ConversionEdge:
    source: str
    target: str
    name: str
    exact: bool
    exactness_class: str
    assumptions: List[str]
    approximation_error_model: str
    nominal_error: float
    complexity_ops: int
    memory_ratio: float
    topology_risk: str
    supported_geometry_classes: List[str]
    validation_required: List[str]
    converter: Optional[Callable] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source, "target": self.target, "name": self.name,
            "input_type": self.source, "output_type": self.target,
            "exact": bool(self.exact), "exactness": self.exactness_class,
            "assumptions": list(self.assumptions),
            "approximation_error": self.approximation_error_model,
            "nominal_error": float(self.nominal_error),
            "complexity_ops": int(self.complexity_ops),
            "memory_ratio": float(self.memory_ratio),
            "topology_risk": self.topology_risk,
            "supported_geometry_classes": list(self.supported_geometry_classes),
            "validation_requirements": list(self.validation_required),
        }


class ConversionGraph:
    def __init__(self):
        self.edges: List[ConversionEdge] = []
        self.by_pair: Dict[Tuple[str, str], ConversionEdge] = {}
        self._build()

    def add(self, edge: ConversionEdge):
        self.edges.append(edge)
        self.by_pair[(edge.source, edge.target)] = edge

    def _build(self):
        ordinary = ["smooth", "mechanical", "aircraft", "architecture", "terrain", "thin", "organic", "mixed"]
        # Field-to-field target conversions (real fits; approximate).
        target_meta = {
            "polynomial_implicit": ("degree-4 polynomial field fit on deterministic probes", 0.04, 120, 0.06,
                                    "low", ["field_value_samples", "surface_deviation", "extrapolation"]),
            "rational_implicit": ("rational P/Q field fit with denominator stability check", 0.045, 160, 0.08,
                                  "medium", ["field_value_samples", "denominator_stability"]),
            "fourier_spectral": ("global trigonometric least-squares field fit", 0.035, 140, 0.10,
                                 "medium", ["field_value_samples", "high_frequency_fit"]),
            "compact_rbf": ("Wendland C2 RBF + affine field fit", 0.03, 180, 0.06,
                            "low", ["field_value_samples", "support_conditioning"]),
            "local_hermite": ("local Taylor/Hermite cells with value+gradient least squares", 0.02, 240, 0.35,
                              "medium", ["cell_boundary_continuity", "field_value_samples"]),
            "sparse_volumetric": ("adaptive octree occupancy + trilinear surface leaves", 0.05, 260, 0.8,
                                  "high", ["sign_classification", "trilinear_zero_set", "thin_features"]),
            "usir_sdf": ("sampled grid SDF fit stored as USIR grid module", 0.035, 220, 0.4,
                         "medium", ["grid_resolution", "sdf_semantics_distinguished_from_zero_set"]),
            "hybrid_residual": ("global base + local Taylor residual fit", 0.025, 320, 0.25,
                                "medium", ["base_and_residual_error", "boundary_continuity"]),
            "local_taylor_field": ("piecewise local Taylor cells on explicit bbox", 0.02, 200, 0.25,
                                   "medium", ["bbox_coverage", "cell_boundary_jump"]),
            "bezier_patch": ("marching-tetrahedra zero-set extraction + local PCA Bezier fit", 0.05, 420, 0.2,
                             "high", ["surface_only_capability", "seams", "watertightness", "zero_set_accuracy"]),
            "nurbs_patch": ("zero-set extraction + rational clamped NURBS patch fit", 0.055, 460, 0.22,
                            "high", ["surface_only_capability", "rational_weights", "seams"]),
            "triangle_mesh": ("marching-tetrahedra zero-set triangulation", 0.025, 240, 0.25,
                              "medium", ["sampled_zero_set", "watertightness", "mesh_topology"]),
            "structural_program": ("primitive discovery on zero-set surface + typed CSG program", 0.06, 500, 0.02,
                                   "high", ["surface_samples", "primitive_grammar_fit", "target_accuracy"]),
        }
        for src in FIELD_FAMILIES:
            for tgt, (desc, nom, ops, mem, risk, val) in target_meta.items():
                if src == tgt:
                    continue
                self.add(ConversionEdge(
                    source=src, target=tgt,
                    name=f"{src}_to_{tgt}",
                    exact=False, exactness_class="approximate (not guaranteed; validated empirically)",
                    assumptions=[
                        "source exposes field or exact/approx SDF query",
                        "sample domain covers target validity domain",
                        "no topology/geometry guarantee across conversion without validation",
                    ],
                    approximation_error_model=desc,
                    nominal_error=nom,
                    complexity_ops=ops,
                    memory_ratio=mem,
                    topology_risk=risk,
                    supported_geometry_classes=ordinary,
                    validation_required=val,
                    converter=None,
                ))
        # Exact primitive -> structural program conversion
        for src in ["analytic_primitive"]:
            self.add(ConversionEdge(
                source=src, target="structural_program", name="analytic_primitive_to_structural_program",
                exact=True, exactness_class="exact for matching primitive semantics (program evaluation = primitive SDF)",
                assumptions=["analytic primitive op is representable by typed structural grammar",
                             "quaternion identity for aligned primitive"],
                approximation_error_model="none for supported primitive ops", nominal_error=0.0,
                complexity_ops=1, memory_ratio=0.01, topology_risk="none",
                supported_geometry_classes=["sphere", "box", "torus", "mechanical"],
                validation_required=["program_roundtrip_equivalence", "sdf_value_agreement"],
                converter="primitive_to_program"))
            self.add(ConversionEdge(
                source=src, target="usir_sdf", name="analytic_primitive_to_exact_usir_sdf",
                exact=True, exactness_class="exact semantic reinterpretation of analytic primitive as USIR analytic CSG",
                assumptions=["primitive expressible in USIR analytic frontend; exact distance retained"],
                approximation_error_model="none", nominal_error=0.0, complexity_ops=4, memory_ratio=0.02,
                topology_risk="low", supported_geometry_classes=["sphere", "torus"],
                validation_required=["usir_module_validation", "field_equivalence"]))
        # Surface conversions
        self.add(ConversionEdge(
            source="bezier_patch", target="nurbs_patch", name="bezier_patch_to_rational_nurbs",
            exact=True, exactness_class="exact geometry upgrade with unit rational weights (clamped single-span NURBS)",
            assumptions=["Bezier control net can be embedded in rational basis weights=1"],
            approximation_error_model="none (weights unit)", nominal_error=0.0,
            complexity_ops=2, memory_ratio=1.0, topology_risk="none",
            supported_geometry_classes=["smooth_parametric_surface", "sphere", "torus"],
            validation_required=["control_net_roundtrip", "surface_projection_agreement"]))
        for src in ["bezier_patch", "nurbs_patch"]:
            self.add(ConversionEdge(
                source=src, target="triangle_mesh", name=f"{src}_to_triangle_mesh",
                exact=False, exactness_class="piecewise-linear tessellation approximation",
                assumptions=["tessellation resolution parameter is sufficient for intended error"],
                approximation_error_model="chordal/O(h^2) sampling error; measured projection residual",
                nominal_error=0.025, complexity_ops=180, memory_ratio=0.6, topology_risk="seams may remain open",
                supported_geometry_classes=["smooth_parametric_surface", "sphere"],
                validation_required=["tessellation_error", "watertightness_check"]))
            self.add(ConversionEdge(
                source=src, target="compact_rbf", name=f"{src}_to_compact_rbf",
                exact=False, exactness_class="approximate implicit zero-set fit from oriented surface samples",
                assumptions=["surface is orientable/closed enough for signed normal probes",
                             "global zero-set extension outside patch is not determined by patch alone"],
                approximation_error_model="normal-offset probe approximation; not a certified SDF",
                nominal_error=0.06, complexity_ops=260, memory_ratio=0.18, topology_risk="high",
                supported_geometry_classes=["sphere", "closed_parametric_surface"],
                validation_required=["surface_projection_residual", "sign_topology_audit"]))
        self.add(ConversionEdge(
            source="triangle_mesh", target="local_taylor_field", name="triangle_mesh_to_local_taylor_approx",
            exact=False, exactness_class="approximate implicit field from oriented mesh closest-point pseudo-distance",
            assumptions=["mesh normals consistently oriented", "not a certified signed distance for non-watertight mesh"],
            approximation_error_model="closest-point normal pseudo-distance fit", nominal_error=0.07,
            complexity_ops=300, memory_ratio=0.3, topology_risk="high",
            supported_geometry_classes=["watertight_mesh", "smooth"],
            validation_required=["sign_consistency", "zero_set_accuracy", "watertightness"]))
        self.add(ConversionEdge(
            source="triangle_mesh", target="compact_rbf", name="triangle_mesh_to_compact_rbf",
            exact=False, exactness_class="approximate implicit zero-set fit from oriented mesh samples",
            assumptions=["mesh normals consistently oriented", "closed manifold required for meaningful inside/outside"],
            approximation_error_model="oriented closest-point pseudo-distance RBF fit", nominal_error=0.07,
            complexity_ops=300, memory_ratio=0.18, topology_risk="high",
            supported_geometry_classes=["watertight_mesh", "smooth", "mechanical"],
            validation_required=["sign_consistency", "surface_residual", "watertightness"]))

    # ------------------------- execution & planning -------------------------
    def find_edge(self, src: str, tgt: str) -> Optional[ConversionEdge]:
        return self.by_pair.get((src, tgt))

    def plan(self, source_family: str, target_family: str, max_error: float = 1.0,
             max_cost: Optional[float] = None, objective: str = "cost",
             allow_required_validation: bool = True) -> Dict[str, Any]:
        """Shortest path minimizing weighted error/cost with feasibility constraints."""
        import heapq
        # Dijkstra over families; path edge list; accumulate nominal error (sum for rough budget)
        pq = [(0.0, source_family, [source_family])]
        best: Dict[str, float] = {source_family: 0.0}
        best_path: Dict[str, List[str]] = {source_family: [source_family]}
        best_summary: Dict[str, Dict[str, float]] = {source_family: {"error": 0.0, "ops": 0.0, "memory": 0.0}}
        while pq:
            score, node, path = heapq.heappop(pq)
            if node == target_family:
                edges = [self.by_pair[(path[i], path[i + 1])] for i in range(len(path) - 1)]
                total_error = sum(e.nominal_error for e in edges)
                total_ops = sum(e.complexity_ops for e in edges)
                total_mem = sum(e.memory_ratio for e in edges)
                feasible = total_error <= max_error + 1e-12 and (max_cost is None or total_ops <= max_cost)
                return {
                    "source": source_family, "target": target_family,
                    "steps": list(path), "edges": [e.to_dict() for e in edges],
                    "edge_names": [e.name for e in edges],
                    "conversion_count": len(edges),
                    "estimated_error": float(total_error), "estimated_cost_ops": float(total_ops),
                    "estimated_memory_ratio": float(total_mem),
                    "max_error_budget": float(max_error), "feasible": bool(feasible),
                    "validation_required": sorted({v for e in edges for v in e.validation_required}),
                    "direct": len(edges) == 1,
                    "warnings": ([] if feasible else ["path violates error or cost budget"]),
                }
            for e in self.edges:
                if e.source != node:
                    continue
                if max_cost is not None and e.complexity_ops > max_cost:
                    continue
                if e.nominal_error > max_error + 1e-12:
                    continue
                new_score = score + (e.complexity_ops if objective == "cost" else e.nominal_error * 1000.0)
                if e.target not in best or new_score < best[e.target] - 1e-12:
                    best[e.target] = new_score
                    best_path[e.target] = path + [e.target]
                    best_summary[e.target] = {
                        "error": best_summary[node]["error"] + e.nominal_error,
                        "ops": best_summary[node]["ops"] + e.complexity_ops,
                        "memory": best_summary[node]["memory"] + e.memory_ratio,
                    }
                    heapq.heappush(pq, (new_score, e.target, path + [e.target]))
        return {"source": source_family, "target": target_family, "feasible": False,
                "steps": [], "edges": [], "edge_names": [], "conversion_count": None,
                "estimated_error": None, "estimated_cost_ops": None, "estimated_memory_ratio": None,
                "max_error_budget": float(max_error),
                "warnings": ["no conversion path satisfies assumptions/error/cost budget"]}

    def plan_for_capability(self, source: UniversalRepresentation, capability: str,
                            max_error: float = 0.1, max_cost: Optional[float] = None,
                            objective: str = "cost") -> Dict[str, Any]:
        """Return direct no-conversion if source already exposes the capability;
        otherwise choose the cheapest family conversion that provides it."""
        if source.supports(capability):
            return {
                "source": source.family, "target": source.family, "capability": capability,
                "steps": [source.family], "edges": [], "edge_names": [], "conversion_count": 0,
                "estimated_error": 0.0, "estimated_cost_ops": 0.0, "estimated_memory_ratio": 1.0,
                "max_error_budget": float(max_error), "feasible": True,
                "validation_required": [], "direct": True,
                "warnings": [], "note": "direct interoperability: no conversion needed",
                "interoperability": "direct_capability_match",
            }
        # choose target families whose contract supports capability
        from representations import contract_catalog
        cat = contract_catalog()
        candidates = []
        for fam, info in cat.items():
            caps = info.get("capabilities", [])
            if capability in caps:
                plan = self.plan(source.family, fam, max_error=max_error, max_cost=max_cost, objective=objective)
                if plan["feasible"]:
                    candidates.append(plan)
        if not candidates:
            return {"source": source.family, "capability": capability, "feasible": False,
                    "steps": [], "edges": [], "warnings": ["no conversion path supplies capability"],
                    "conversion_count": None, "estimated_error": None, "estimated_cost_ops": None}
        plan = min(candidates, key=lambda p: (p["estimated_cost_ops"], p["estimated_error"], p["target"]))
        plan["capability"] = capability
        plan["interoperability"] = "conversion_required"
        return plan

    def convert(self, source: UniversalRepresentation, target_family: str, name: str,
                config: Optional[Dict[str, Any]] = None,
                bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
                max_error: float = 1.0, max_cost: Optional[float] = None) -> Dict[str, Any]:
        """Execute a planned conversion path, measuring runtime/error/storage."""
        config = dict(config or {})
        plan = self.plan(source.family, target_family, max_error=max_error, max_cost=max_cost)
        if not plan["feasible"]:
            return {"ok": False, "plan": plan, "error": "infeasible conversion path",
                    "source_family": source.family, "target_family": target_family}
        t0 = time.perf_counter()
        cur = source
        records = []
        for step in plan["steps"][1:]:
            t1 = time.perf_counter()
            src_fam = cur.family
            if src_fam == "analytic_primitive" and step == "structural_program":
                op = cur.op; p = cur.params
                if op not in ("sphere", "box", "torus"):
                    return {"ok": False, "plan": plan, "error": f"primitive op {op} not convertible to structural program"}
                b = sg.ProgramBuilder()
                if op == "sphere":
                    root = b.primitive("sphere", (p["center"][0], p["center"][1], p["center"][2], p["radius"]))
                elif op == "box":
                    root = b.primitive("box", (p["center"][0], p["center"][1], p["center"][2],
                                               1, 0, 0, 0, p["half"][0], p["half"][1], p["half"][2]))
                else:
                    root = b.primitive("torus", (p["center"][0], p["center"][1], p["center"][2],
                                                 1, 0, 0, 0, p["major_radius"], p["minor_radius"]))
                cur = StructuralProgramAdapter.from_program(b.build(root), name)
                exact = True
                meas = {"exact_semantic_conversion": True}
            elif src_fam == "analytic_primitive" and step == "usir_sdf":
                import universal_frontends as uf
                shape_n = getattr(source, "shape_name", "")
                if shape_n in getattr(uf, "REFERENCE_DEFS", {}) and cur.op in ("sphere", "torus"):
                    mod = uf.build_analytic_module(shape_n, redundant=False)
                    cur = USIRAdapter(mod, shape_n, {"kind": "analytic_csg"}, {"converted_from": "analytic_primitive"}, True)
                    exact = True; meas = {"analytic_module_shape": shape_n}
                else:
                    raise UnsupportedFeatureError("analytic primitive -> exact USIR requires matching analytic frontend shape")
            elif cur.contract.geometry_domain == "surface" and step in ("triangle_mesh", "nurbs_patch", "compact_rbf"):
                cur_new = _convert_surface(cur, step, name, config, *_field_bounds(cur, bounds))
                cur = cur_new; exact = bool(step == "nurbs_patch" and src_fam == "bezier_patch")
                meas = {}
            elif step in SURFACE_FAMILIES:
                lo, hi = _field_bounds(cur, bounds)
                surfP, surfN, sm = _source_surface_samples(cur, lo, hi, n=int(config.get("surface_samples", 180)))
                fn = _source_field_fn(cur)
                split = _probe_split(fn, name, lo, hi, surfP, surfN)
                cur = _fit_field_target(cur, step, name, lo, hi, config, split)
                exact = False
                meas = {"surface_samples": int(len(surfP)), "source_mesh": sm.get("mesh")}
            elif cur.contract.geometry_domain == "surface" and step in FIELD_FAMILIES:
                # surface -> implicit conversion via oriented mesh probes
                lo, hi = _field_bounds(cur, bounds)
                if step == "local_taylor_field":
                    # approximate mesh signed field from closest surface point/normal
                    def mfn(Q):
                        q = cur.surface_query(np.asarray(Q, dtype=np.float64).reshape(-1, 3))
                        return np.einsum("ij,ij->i", np.asarray(Q) - q.positions, q.normals)
                    cur = LocalTaylorField.fit(mfn, name, (lo, hi), cells=tuple(config.get("cells", (2, 2, 2))),
                                               degree=int(config.get("degree", 3)))
                    exact = False; meas = {}
                else:
                    fn = None
                    if step == "compact_rbf":
                        cur_new = _convert_surface(cur, "compact_rbf", name, config, lo, hi)
                        cur = cur_new; exact = False; meas = {}
                    else:
                        raise UnsupportedFeatureError(f"surface->{step} conversion not implemented for {src_fam}")
            else:
                fn = _source_field_fn(cur)
                lo, hi = _field_bounds(cur, bounds)
                surfP, surfN, sm = _source_surface_samples(cur, lo, hi, n=int(config.get("surface_samples", 120)))
                split = _probe_split(fn, name, lo, hi, surfP, surfN)
                cur = _fit_field_target(cur, step, name, lo, hi, config, split)
                exact = False
                meas = {"surface_samples": int(len(surfP)), "source_mesh": sm.get("mesh")}
            # audit error against the previous representation, then continue
            audit_lo, audit_hi = _field_bounds(cur, bounds)
            audit_P = _uniform_points(audit_lo, audit_hi, 80, seed=911 + len(records))
            surfP_prev, _, _ = _source_surface_samples(source, audit_lo, audit_hi, n=64)
            err = _evaluate_conversion_error(source, cur, audit_P, surfP_prev, source.family, cur.family)
            tt = time.perf_counter() - t1
            records.append({
                "from": src_fam, "to": step, "runtime_sec": tt,
                "source_bytes": source.serialize()["raw_bytes"],
                "target_bytes": len(cur.serialize_payload()),
                "target_zlib_bytes": len(zlib.compress(cur.serialize_payload(), 6)),
                "exact": exact, "measured": meas, "error_vs_original": err,
            })
        return {"ok": True, "plan": plan, "source_family": source.family,
                "target_family": cur.family, "result": cur, "records": records,
                "runtime_sec": time.perf_counter() - t0,
                "final_error_vs_original": records[-1]["error_vs_original"] if records else {},
                "edge_metadata": plan["edges"]}

    def graph_summary(self) -> Dict[str, Any]:
        return {
            "nodes": sorted({e.source for e in self.edges} | {e.target for e in self.edges}),
            "edge_count": len(self.edges),
            "edges": [e.to_dict() for e in self.edges],
        }


def primitive_to_structural(prim: AnalyticPrimitive) -> StructuralProgramAdapter:
    b = sg.ProgramBuilder()
    p = prim.params
    if prim.op == "sphere":
        root = b.primitive("sphere", (p["center"][0], p["center"][1], p["center"][2], p["radius"]))
    elif prim.op == "box":
        root = b.primitive("box", (p["center"][0], p["center"][1], p["center"][2],
                                   1, 0, 0, 0, p["half"][0], p["half"][1], p["half"][2]))
    else:
        raise ValueError(prim.op)
    return StructuralProgramAdapter.from_program(b.build(root), prim.shape_name)
