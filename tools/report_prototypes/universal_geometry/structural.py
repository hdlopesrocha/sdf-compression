#!/usr/bin/env python3
"""Structural / constructive geometric program prototype.

Reuses the repository's typed SDF grammar and primitive discovery modules to
fit an automatically segmented union/subtract/intersect primitive program,
then serializes the compact opcode program.  This avoids duplicating the
existing primitive fitting implementation while evaluating it in the new
universal-geometry comparison protocol.
"""
from __future__ import annotations

import hashlib
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), ROOT / "tools" / "report_prototypes" / "structure",
          ROOT / "tools" / "report_prototypes" / "multiresolution"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from base import BaseModel, DOMAIN_HALF

import sdf_grammar as sg
import primitive_discovery as pd


class _ShapeProxy:
    def __init__(self, fn):
        self.value = fn
        self.bounds_min = np.array([-DOMAIN_HALF] * 3)
        self.bounds_max = np.array([DOMAIN_HALF] * 3)

    def surface_normals(self, P):
        g = np.zeros_like(P)
        for a in range(3):
            d = np.zeros(3); d[a] = 1.5e-4
            g[:, a] = (self.value(P + d) - self.value(P - d)) / (3e-4)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)


class StructuralProgramModel(BaseModel):
    family = "structural_program"
    variant = "auto_segmented_primitive_csg_program"
    capabilities = {
        "field_query": True, "surface_query": False, "gradient": True,
        "bounds": True, "exact_sdf": False, "topology": True,
        "semantics": "automatically discovered segmented primitive CSG program evaluated as union/subtract/intersect primitive fields; approximate and not a distance field for general shapes",
    }

    @classmethod
    def fit(cls, shape_name: str, split: Dict[str, Any], max_primitives: int = 3,
            segment_k: int = 3, refine: bool = True,
            target_surface_rmse: float = 0.02) -> "StructuralProgramModel":
        t0 = time.perf_counter()
        m = cls(shape_name, {"max_primitives": int(max_primitives), "segment_k": int(segment_k),
                             "refine": bool(refine)})
        fn = split["_fn"]
        shape = _ShapeProxy(fn)
        P = split["surface_fit"]["P"]; N = split["surface_fit"]["N"]
        n_detect = min(len(P), 220)
        data = {
            "surface_detect": P[:n_detect], "normals_detect": N[:n_detect],
            "field_train_P": split["train"]["P"], "field_train_V": split["train"]["V"],
            "surface_train": split["surface_fit"]["P"][:120],
        }
        try:
            res = pd.discover_primitives(shape, data, max_primitives=int(max_primitives),
                                         target_surface_rmse=float(target_surface_rmse),
                                         refine=bool(refine), segment_k=int(segment_k))
        except Exception as exc:
            res = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}
        if res.get("valid") and res.get("program") is not None:
            m.program = res["program"]
            m.info = {"items": [{"op": it["op"], "bool_op": it.get("bool_op", "union"),
                                 "segment_id": it.get("segment_id"),
                                 "surface_rmse": it.get("surface_rmse")}
                                for it in res.get("items", [])],
                      "primitives": int(res.get("primitives", len(res.get("items", [])))),
                      "program_bytes": int(res.get("bytes", 0)),
                      "surface_rmse_train": res.get("surface_rmse"),
                      "field_rmse_train": res.get("field_rmse"),
                      "segment_count": res.get("segment_count")}
            m.meta = {
                "max_primitives": int(max_primitives), "segment_k": int(segment_k),
                "primitives": m.info["primitives"],
                "combine_ops": [it["bool_op"] for it in m.info["items"]],
                "program_nodes": len(m.program.nodes),
                "program_definitions": len(m.program.definitions),
                "serialization": "typed structural SDF program opcode bytecode (definitions/calls supported by grammar)",
                "symmetry_planes_detected": _detect_reflection_planes_from_field(fn),
                "repetition_template_used": any(it.get("call") for it in m.info["items"]),
                "continuity": "hard/smooth CSG combination of primitive SDFs; C0 by construction, normals can jump at hard creases",
                "train_surface_rmse": res.get("surface_rmse"),
            }
            m._raw = sg.serialize_program(m.program)
            m._zlib = zlib.compress(m._raw, 6)
            m._nparams = int(m.program.validate().get("params", 0))
        else:
            # explicit failure record: fallback sphere program but mark invalid
            c = P.mean(axis=0); r = float(np.mean(np.linalg.norm(P - c, axis=1)))
            b = sg.ProgramBuilder(); root = b.primitive("sphere", (c[0], c[1], c[2], r))
            m.program = b.build(root)
            m.info = {"error": res.get("error", "primitive discovery failed"), "items": []}
            m.meta = {"max_primitives": int(max_primitives), "segment_k": int(segment_k),
                      "primitives": 1, "fallback": True, "error": res.get("error"),
                      "symmetry_planes_detected": _detect_reflection_planes_from_field(fn)}
            m._raw = sg.serialize_program(m.program); m._zlib = zlib.compress(m._raw, 6)
            m._nparams = int(m.program.validate().get("params", 0))
        m.fit_time_sec = time.perf_counter() - t0
        return m

    def field(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        try:
            f = self.program.eval(P)
            return np.asarray(f, dtype=np.float64).reshape(-1)
        except Exception:
            return np.full(len(P), 10.0)

    def gradient(self, P: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        from base import fd_gradient
        return fd_gradient(self.field, P, eps=eps)

    def parameter_count(self) -> int:
        return int(getattr(self, "_nparams", 0))

    def ops_estimate(self) -> Dict[str, Any]:
        n = int(self.meta.get("primitives", 0))
        nodes = int(self.meta.get("program_nodes", 0))
        return {"formula": "typed CSG program AST evaluation; estimated primitive evaluations per point",
                "estimated_flops_per_eval": 35 * n + 12 * nodes,
                "primitives": n, "program_nodes": nodes}

    def serialize(self) -> Dict[str, Any]:
        return {"raw": self._raw, "zlib": self._zlib, "raw_bytes": len(self._raw),
                "zlib_bytes": len(self._zlib), "header_bytes": 0,
                "sha256": hashlib.sha256(self._raw).hexdigest(),
                "parameter_count": self.parameter_count(), "precision": "fp32-bytecode"}

    def with_precision(self, mode: str = "fp32") -> "StructuralProgramModel":
        # Program bytecode is already compact; quantization of primitive params
        # is part of the typed grammar and not applied post-hoc here.
        return self

    @classmethod
    def from_bytes(cls, raw: bytes) -> "StructuralProgramModel":
        prog = sg.deserialize_program(raw)
        m = cls("deserialized", {})
        m.program = prog; m._raw = raw; m._zlib = zlib.compress(raw, 6)
        m._nparams = int(prog.validate().get("params", 0))
        m.meta = {"program_nodes": len(prog.nodes), "primitives": len(prog.nodes)}
        m.info = {}
        return m


def _detect_reflection_planes_from_field(fn, tol_mean: float = 0.03, tol_max: float = 0.12,
                                            n_samples: int = 384, seed: int = 20261231) -> List[str]:
    """Detect axis-aligned reflection symmetry of the reference field itself
    (not only the sampled surface point cloud): compare f(P) and f(reflect_a P)."""
    rng = np.random.default_rng(seed)
    U = rng.uniform(-0.55, 0.55, size=(n_samples, 3))
    f0 = np.asarray(fn(U), dtype=np.float64).reshape(-1)
    out = []
    for a in range(3):
        refl = U.copy(); refl[:, a] *= -1.0
        fr = np.asarray(fn(refl), dtype=np.float64).reshape(-1)
        diff = np.abs(f0 - fr)
        if float(np.mean(diff)) < tol_mean and float(np.percentile(diff, 95)) < tol_max:
            out.append("xyz"[a])
    return out
