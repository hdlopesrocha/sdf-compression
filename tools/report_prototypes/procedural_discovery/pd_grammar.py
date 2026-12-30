#!/usr/bin/env python3
"""Typed procedural geometry program representation for Prompt 15.

Implements a typed, hash-consed, serializable procedural DAG with:
  * analytic primitives (sphere, box, rounded_box, capsule, cylinder, cone,
    torus, ellipsoid, plane, 2D profile primitives, gyroid analytic surface);
  * constructive geometry (union/intersection/difference/smooth variants,
    offset, shell, extrude, revolution, sweep);
  * transforms (translate, rotate, uniform/anisotropic scale, reflect, shear,
    finite translation repetition, radial repetition, symmetry fold, warp);
  * mathematical field nodes (sparse polynomial, rational, trig/Fourier,
    compact RBF, spline, piecewise scalar maps, exp/log);
  * structural nodes (shared definitions and transformed instances,
    recursive grid/subdivision, local polynomial residual);
  * explicit semantics (distance validity, sign convention, gradient
    availability, guarantee class) and bounded deterministic validation;
  * deterministic binary program + asset serialization with CRC32/SHA and
    safe malformed-stream rejection;
  * canonicalization / DAG optimization (constant folding, identity removal,
    transform-chain merging, CSE/DAG sharing, DCE, parameter source dedup).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
for _p in (str(_HERE), str(_ROOT / "tools" / "report_prototypes" / "structure")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sdf_grammar as sg
import pd_dataset as pdd

MAGIC_PROGRAM = b"PDG1"
MAGIC_ASSET = b"PDA1"
FORMAT_VERSION = 1

PRIMITIVES_3D = tuple(sg.PRIMITIVES)  # sphere, ellipsoid, box, rounded_box, capsule, cylinder, cone, torus, plane
PRIMITIVES_2D = ("circle2d", "box2d", "rounded_box2d")
PRIMITIVES_SPECIAL = ("gyroid",)
PRIMITIVES = PRIMITIVES_3D + PRIMITIVES_2D + PRIMITIVES_SPECIAL
COMBINE_OPS = ("union", "intersect", "subtract", "smooth_union", "smooth_intersect",
               "smooth_subtract", "add", "offset", "shell", "extrude", "revolution", "sweep")
TRANSFORM_OPS = ("translate", "rotate", "scale_uniform", "scale_anisotropic", "reflect",
                 "shear", "repeat_translate", "repeat_radial", "symmetry_fold", "warp")
MATH_OPS = ("poly", "rational", "fourier", "rbf", "spline", "piecewise",
            "sin", "cos", "exp", "log", "abs", "negate", "scale", "add_const")
STRUCTURAL_OPS = ("instance", "recursive_grid", "local_residual")

KINDS = ("primitive", "combine", "transform", "math", "structural", "const")
MAX_NODES = 512
MAX_DEPTH = 64
MAX_PARAMS = 4096
MAX_DEFS = 32
MAX_RECURSION = 4
MAX_REPEATS = 64

# Semantics: exactness class, distance validity, sign convention, gradient notes.
# Classes: exact_sdf (exact signed Euclidean distance), conservative_sdf (exact
# zero set / conservative distance bound or non-distance SDF subset), approximate_sdf
# (correct sign/zero-set but approximate magnitude / non-isometric transform),
# generic_implicit (zero-set field, not a distance), residual (local correction).
OP_SEMANTICS: Dict[Tuple[str, str], Dict[str, Any]] = {}


def _reg(kind: str, op: str, cls: str, sign: str = "negative_inside", gradient: str = "available_or_fd", notes: str = ""):
    OP_SEMANTICS[(kind, op)] = {"kind": kind, "op": op, "class": cls,
                                "sign_convention": sign, "gradient": gradient,
                                "notes": notes}


for op in ("sphere", "box", "rounded_box", "capsule", "cylinder", "cone", "torus", "plane"):
    _reg("primitive", op, "exact_sdf", notes="analytic primitive SDF (cone/rounded box are conservative boundary-exact forms where noted by structure grammar)")
for op in ("ellipsoid", "circle2d", "box2d", "rounded_box2d"):
    _reg("primitive", op, "approximate_sdf", notes="analytic/implicit primitive; ellipsoid magnitude approximate, 2D primitives live on x-y plane")
_reg("primitive", "gyroid", "generic_implicit", notes="analytic periodic gyroid implicit surface, not a distance field")
for op in ("union", "intersect", "subtract"):
    _reg("combine", op, "conservative_sdf", notes="min/max preserve exact zero set for exact SDF inputs; interior distances in overlapping unions can be conservative bounds, not exact Euclidean distance")
for op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
    _reg("combine", op, "approximate_sdf", notes="smooth min/max changes distance/zero set continuously; implicit surface valid, not exact distance")
_reg("combine", "add", "generic_implicit", notes="field addition; no SDF distance guarantee")
_reg("combine", "offset", "conservative_sdf", notes="d - delta preserves distance for exact SDF inputs")
_reg("combine", "shell", "conservative_sdf", notes="abs(d)-thickness gives two-sided shell boundary; sign convention depends on inside/outside")
for op in ("extrude", "revolution", "sweep"):
    _reg("combine", op, "approximate_sdf", notes="2D profile extrusion/revolution/sweep; zero set meaningful, magnitude generally not exact distance")
for op in ("translate", "rotate", "reflect"):
    _reg("transform", op, "exact_sdf", notes="isometric coordinate transform preserves distance if child is exact")
for op in ("scale_uniform", "scale_anisotropic"):
    _reg("transform", op, "conservative_sdf" if op == "scale_uniform" else "approximate_sdf",
         notes="uniform scaling preserves distance up to factor; anisotropic scaling is non-isometric approximate bound")
_reg("transform", "shear", "approximate_sdf", notes="non-isometric shear coordinate warp; approximate field only")
for op in ("repeat_translate", "repeat_radial"):
    _reg("transform", op, "conservative_sdf", notes="finite union of repeated copies via min; distance magnitude conservative inside overlaps")
_reg("transform", "symmetry_fold", "conservative_sdf", notes="min(d(p),d(reflect(p))); valid for symmetric shapes, conservative else")
_reg("transform", "warp", "approximate_sdf", notes="non-isometric coordinate warp; approximate implicit field")
for op in ("poly", "rational", "fourier", "rbf", "spline", "piecewise", "sin", "cos", "exp", "log", "abs", "negate", "scale", "add_const"):
    _reg("math", op, "generic_implicit", notes="mathematical scalar field op; not a distance function")
_reg("structural", "instance", "conservative_sdf", notes="shared-definition transformed instance; inherits child class with transform semantics")
_reg("structural", "recursive_grid", "conservative_sdf", notes="recursive union of nested scaled copies (bounded depth); conservative distance")
_reg("structural", "local_residual", "residual", notes="local compact-support polynomial residual; additive correction without global SDF guarantee")
_reg("const", "const", "generic_implicit", notes="constant scalar field")

KIND_IDS = {k: i for i, k in enumerate(KINDS)}
OP_IDS: Dict[Tuple[str, str], int] = {}
OP_LIST: List[Tuple[str, str]] = []
for key in sorted(OP_SEMANTICS.keys()):
    OP_IDS[key] = len(OP_LIST)
    OP_LIST.append(key)
OP_LOOKUP = {i: k for k, i in OP_IDS.items()}


def semantics_for(kind: str, op: str) -> Dict[str, Any]:
    return OP_SEMANTICS.get((kind, op), {"class": "generic_implicit", "notes": "unknown op"})


def guarantee_rank(cls: str) -> int:
    return {"exact_sdf": 0, "conservative_sdf": 1, "approximate_sdf": 2,
            "residual": 3, "generic_implicit": 4}.get(cls, 5)


@dataclass(frozen=True)
class Node:
    kind: str
    op: str
    children: Tuple[int, ...] = ()
    params: Tuple[float, ...] = ()

    def key(self, child_keys: Sequence[str]) -> str:
        ps = ",".join(f"{float(p):.9g}" for p in self.params)
        return f"{self.kind}|{self.op}|{tuple(child_keys)}|{ps}"

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "op": self.op, "children": list(self.children),
                "params": [float(p) for p in self.params]}


def _cf(v: float) -> float:
    v = float(np.float32(float(v)))
    if not math.isfinite(v):
        raise ValueError("non-finite parameter")
    return 0.0 if v == 0.0 else v


class ProcProgram:
    def __init__(self, nodes: Sequence[Node], root: int,
                 definitions: Optional[Sequence["ProcProgram"]] = None,
                 metadata: Optional[Dict[str, Any]] = None):
        self.nodes = list(nodes)
        self.root = int(root)
        self.definitions = list(definitions or [])
        self.metadata = dict(metadata or {})
        self.validate()

    # -------------------------------------------------------------- validation
    def validate(self) -> Dict[str, Any]:
        if not (0 <= self.root < len(self.nodes)):
            raise ValueError("root out of range")
        if len(self.nodes) > MAX_NODES:
            raise ValueError("program exceeds max_nodes")
        if len(self.definitions) > MAX_DEFS:
            raise ValueError("too many definitions")
        nparams = 0; classes = []
        for i, nd in enumerate(self.nodes):
            if nd.kind not in KINDS:
                raise ValueError(f"node {i}: unknown kind {nd.kind}")
            if (nd.kind, nd.op) not in OP_SEMANTICS:
                raise ValueError(f"node {i}: unknown op {nd.kind}/{nd.op}")
            if any(not (0 <= c < i) for c in nd.children):
                raise ValueError(f"node {i}: child non-topological/cycle")
            if len(nd.children) > 4:
                raise ValueError(f"node {i}: too many children")
            for p in nd.params:
                if not math.isfinite(float(p)) or abs(float(p)) > 1e4:
                    raise ValueError(f"node {i}: invalid parameter")
            nparams += len(nd.params)
            classes.append(semantics_for(nd.kind, nd.op)["class"])
            self._validate_node_args(nd)
        if nparams > MAX_PARAMS:
            raise ValueError("parameter budget exceeded")
        for di, d in enumerate(self.definitions):
            d.validate()
        return {"nodes": len(self.nodes), "parameters": nparams,
                "definitions": len(self.definitions),
                "guarantee_class": max(classes, key=guarantee_rank) if classes else "generic_implicit"}

    def _validate_node_args(self, nd: Node):
        k, op, ch, p = nd.kind, nd.op, nd.children, nd.params
        if k == "primitive":
            if ch:
                raise ValueError("primitive cannot have children")
            if op in PRIMITIVES_3D:
                sg.canonical_primitive_params(op, p)
            elif op == "circle2d":
                if len(p) != 3 or p[2] <= 0:
                    raise ValueError("circle2d expects cx,cy,r>0")
            elif op == "box2d":
                if len(p) != 4 or any(x <= 0 for x in p[2:4]):
                    raise ValueError("box2d expects cx,cy,hx,hy")
            elif op == "rounded_box2d":
                if len(p) != 5 or any(x <= 0 for x in p[2:4]) or p[4] < 0:
                    raise ValueError("rounded_box2d expects cx,cy,hx,hy,round")
            elif op == "gyroid":
                if len(p) != 2:
                    raise ValueError("gyroid expects scale,threshold")
        elif k == "combine":
            if op in ("union", "intersect", "subtract"):
                if len(ch) != 2 or p:
                    raise ValueError("binary hard combine needs 2 children, no params")
            elif op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
                if len(ch) != 2 or len(p) != 1 or p[0] <= 0:
                    raise ValueError("smooth combine needs 2 children, k>0")
            elif op == "add":
                if len(ch) != 2 or p:
                    raise ValueError("add needs 2 children")
            elif op == "offset":
                if len(ch) != 1 or len(p) != 1:
                    raise ValueError("offset needs 1 child, delta")
            elif op == "shell":
                if len(ch) != 1 or len(p) != 1 or p[0] <= 0:
                    raise ValueError("shell needs 1 child, thickness>0")
            elif op == "extrude":
                if len(ch) != 1 or len(p) != 2:
                    raise ValueError("extrude needs 1 2D child, [half_height, axis]")
                if p[0] <= 0 or int(round(p[1])) not in (0, 1, 2):
                    raise ValueError("extrude params invalid")
            elif op == "revolution":
                if len(ch) != 1 or len(p) != 0:
                    raise ValueError("revolution needs 1 2D profile child, revolves around local Y")
            elif op == "sweep":
                if len(ch) != 1 or len(p) != 6:
                    raise ValueError("sweep needs 1 2D profile child, start3,end3")
        elif k == "transform":
            if len(ch) != 1:
                raise ValueError("transform needs 1 child")
            if op == "translate" and len(p) != 3:
                raise ValueError("translate needs 3 params")
            if op == "rotate" and len(p) != 4:
                raise ValueError("rotate needs quaternion 4 params")
            if op in ("scale_uniform",) and (len(p) != 1 or p[0] <= 1e-9):
                raise ValueError("scale_uniform needs positive scale")
            if op == "scale_anisotropic" and (len(p) != 3 or any(x <= 1e-9 for x in p)):
                raise ValueError("scale_anisotropic needs 3 positive scales")
            if op in ("reflect", "symmetry_fold"):
                if len(p) != 4 or np.linalg.norm(np.asarray(p[:3])) < 1e-9:
                    raise ValueError("reflect/symmetry_fold need normal3, offset")
            if op == "shear" and len(p) != 3:
                raise ValueError("shear needs 3 params xy,xz,yz")
            if op == "repeat_translate":
                if len(p) != 6 or any(x <= 1e-9 for x in p[:3]) or any(int(x) < 1 or abs(x - round(x)) > 1e-6 for x in p[3:]):
                    raise ValueError("repeat_translate needs period3, counts3 (positive ints)")
                if int(p[3]) * int(p[4]) * int(p[5]) > MAX_REPEATS:
                    raise ValueError("repeat_translate count exceeds bound")
            if op == "repeat_radial":
                if len(p) != 2 or int(round(p[0])) < 2 or abs(p[0] - round(p[0])) > 1e-6:
                    raise ValueError("repeat_radial needs integer count>=2, phase")
                if int(p[0]) > MAX_REPEATS:
                    raise ValueError("repeat_radial count exceeds bound")
            if op == "warp" and len(p) != 6:
                raise ValueError("warp needs amp3,freq,phase,kind")
        elif k == "math":
            if op == "poly":
                if ch or len(p) < 1 or (len(p) - 1) % 4 != 0:
                    raise ValueError("poly needs [n_terms, ex,ey,ez,coef * n]")
                n = int(round(p[0]))
                if n < 1 or len(p) != 1 + 4 * n:
                    raise ValueError("poly term count mismatch")
            elif op == "rational":
                if len(ch) != 2 or p:
                    raise ValueError("rational needs two scalar field children")
            elif op == "fourier":
                if ch or len(p) < 2 or (len(p) - 2) % 5 != 0:
                    raise ValueError("fourier needs [n,bias,(amp,kx,ky,kz,phase)*n]")
                if int(round(p[0])) * 5 + 2 != len(p):
                    raise ValueError("fourier term count mismatch")
            elif op == "rbf":
                if ch or len(p) < 2 or (len(p) - 2) % 5 != 0:
                    raise ValueError("rbf needs [n,bias,(cx,cy,cz,w,support)*n]")
                if int(round(p[0])) * 5 + 2 != len(p):
                    raise ValueError("rbf term count mismatch")
            elif op == "spline":
                if ch or len(p) < 3 or (len(p) - 1) % 2 != 0:
                    raise ValueError("spline needs [n,(radius,value)*n]")
                if int(round(p[0])) * 2 + 1 != len(p):
                    raise ValueError("spline term count mismatch")
            elif op == "piecewise":
                if len(ch) != 1 or len(p) < 3 or (len(p) - 1) % 2 != 0:
                    raise ValueError("piecewise needs child + [n,(threshold,value)*n]")
                if int(round(p[0])) * 2 + 1 != len(p):
                    raise ValueError("piecewise term count mismatch")
            elif op in ("sin", "cos", "exp", "log", "abs", "negate"):
                if len(ch) != 1 or p:
                    raise ValueError(f"{op} needs one child, no params")
            elif op == "scale":
                if len(ch) != 1 or len(p) != 1:
                    raise ValueError("scale math needs one child, gain")
            elif op == "add_const":
                if len(ch) != 1 or len(p) != 1:
                    raise ValueError("add_const needs one child, offset")
        elif k == "structural":
            if op == "instance":
                if ch or len(p) != 9:
                    raise ValueError("instance needs def_id + t3 + quat4 + scale")
                di = int(round(p[0]))
                if di < 0 or di >= len(self.definitions):
                    raise ValueError("instance def_id out of range")
                if p[8] <= 1e-9:
                    raise ValueError("instance scale must be positive")
            elif op == "recursive_grid":
                if len(ch) != 1 or len(p) != 3:
                    raise ValueError("recursive_grid needs child + [depth, scale, spacing]")
                if int(round(p[0])) < 0 or int(round(p[0])) > MAX_RECURSION or p[1] <= 1e-9:
                    raise ValueError("recursive_grid depth/scale invalid")
            elif op == "local_residual":
                if len(ch) != 1 or len(p) != 17:
                    raise ValueError("local_residual needs child + 17 params")
        elif k == "const":
            if ch or len(p) != 1:
                raise ValueError("const needs one param")

    # -------------------------------------------------------------- DAG metadata
    def ensure_topological(self):
        # All builders keep topological order; this method returns descriptors.
        return self.metadata

    def guarantee_class(self) -> str:
        classes = [semantics_for(nd.kind, nd.op)["class"] for nd in self.nodes]
        return max(classes, key=guarantee_rank) if classes else "generic_implicit"

    def depth(self) -> int:
        d = [0] * len(self.nodes)
        for i, nd in enumerate(self.nodes):
            d[i] = 0 if not nd.children else 1 + max(d[c] for c in nd.children)
        return d[self.root] if d else 0

    def ops_counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for nd in self.nodes:
            key = f"{nd.kind}:{nd.op}"
            out[key] = out.get(key, 0) + 1
        return out

    def stats(self) -> Dict[str, Any]:
        v = self.validate()
        progb = len(serialize_program(self))
        assetb = serialize_asset(self, self.metadata or {"name": "program"})
        return {"nodes": len(self.nodes), "parameters": v["parameters"],
                "definitions": len(self.definitions), "depth": self.depth(),
                "guarantee_class": v["guarantee_class"],
                "program_bytes": progb, "asset_raw_bytes": len(assetb),
                "asset_zlib_bytes": len(zlib.compress(assetb, 6)),
                "ops": self.ops_counts()}

    # -------------------------------------------------------------- evaluation
    def evaluate(self, P: np.ndarray, _depth_count: Optional[List[int]] = None) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        depth = _depth_count if _depth_count is not None else [0]
        return self._eval_sub(self.root, P, depth)

    def _eval_sub(self, root_idx: int, P: np.ndarray, depth_count: List[int]) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        memo: Dict[int, np.ndarray] = {}

        def child_val(idx: int) -> np.ndarray:
            if idx in memo:
                return memo[idx]
            v = self._eval_node(idx, P, child_val, depth_count)
            memo[idx] = v
            return v

        return np.asarray(child_val(int(root_idx)), dtype=np.float64).reshape(-1)

    def gradient(self, P: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        G = np.zeros_like(P)
        for a in range(3):
            d = np.zeros(3)
            d[a] = eps
            G[:, a] = (self.evaluate(P + d) - self.evaluate(P - d)) / (2.0 * eps)
        return G

    def value_fn(self):
        return lambda Q: self.evaluate(np.asarray(Q, dtype=np.float64).reshape(-1, 3))

    def _eval_node(self, idx: int, P: np.ndarray, child_val, depth_count: List[int]) -> np.ndarray:
        nd = self.nodes[idx]
        k, op, ch, p = nd.kind, nd.op, nd.children, nd.params
        if k == "const":
            return np.full(len(P), float(p[0]), dtype=np.float64)
        if k == "primitive":
            if op in PRIMITIVES_3D:
                return sg.primitive_value_grad(op, p, P)[0].reshape(-1)
            if op == "circle2d":
                return np.sqrt((P[:, 0] - p[0]) ** 2 + (P[:, 1] - p[1]) ** 2) - p[2]
            if op in ("box2d", "rounded_box2d"):
                cx, cy, hx, hy = p[:4]
                rd = float(p[4]) if op == "rounded_box2d" else 0.0
                bx, by = max(hx - rd, 1e-6), max(hy - rd, 1e-6)
                qx = np.abs(P[:, 0] - cx) - bx
                qy = np.abs(P[:, 1] - cy) - by
                return np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2) + np.minimum(np.maximum(qx, qy), 0.0) - rd
            if op == "gyroid":
                kf = max(float(p[0]), 1e-9)
                th = float(p[1])
                x, y, z = P[:, 0] * kf, P[:, 1] * kf, P[:, 2] * kf
                return (np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x) - th) / kf
            raise ValueError(f"unknown primitive {op}")
        if k == "combine":
            if op in ("union", "intersect", "subtract", "add"):
                a = child_val(ch[0])
                b = child_val(ch[1])
                if op == "union":
                    return np.minimum(a, b)
                if op == "intersect":
                    return np.maximum(a, b)
                if op == "subtract":
                    return np.maximum(a, -b)
                return a + b
            if op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
                a = child_val(ch[0])
                b = child_val(ch[1])
                kk = max(float(p[0]), 1e-9)
                if op == "smooth_union":
                    h = np.clip(0.5 + 0.5 * (b - a) / kk, 0.0, 1.0)
                    return b + h * (a - b) - kk * h * (1.0 - h)
                if op == "smooth_intersect":
                    h = np.clip(0.5 + 0.5 * (a - b) / kk, 0.0, 1.0)
                    return a + h * (b - a) + kk * h * (1.0 - h)
                aa, bb = a, -b
                h = np.clip(0.5 + 0.5 * (aa - bb) / kk, 0.0, 1.0)
                return aa + h * (bb - aa) + kk * h * (1.0 - h)
            if op == "offset":
                return child_val(ch[0]) - float(p[0])
            if op == "shell":
                return np.abs(child_val(ch[0])) - float(p[0])
            if op == "extrude":
                h = float(p[0])
                axis = int(round(p[1]))
                Q = P.copy()
                if axis == 0:
                    Q[:, 0], Q[:, 2] = P[:, 1], P[:, 0]
                elif axis == 1:
                    Q[:, 1], Q[:, 2] = P[:, 2], P[:, 1]
                d2 = self._eval_sub(ch[0], Q, depth_count)
                da = np.abs(P[:, axis]) - h
                return np.maximum(d2, da)
            if op == "revolution":
                rad = np.sqrt(P[:, 0] ** 2 + P[:, 2] ** 2)
                Q = np.stack([rad, P[:, 1], np.zeros_like(rad)], axis=1)
                return self._eval_sub(ch[0], Q, depth_count)
            if op == "sweep":
                a0 = np.asarray(p[:3], dtype=np.float64)
                b0 = np.asarray(p[3:6], dtype=np.float64)
                ba = b0 - a0
                L2 = max(float(ba @ ba), 1e-12)
                t = np.clip(((P - a0[None, :]) @ ba) / L2, 0.0, 1.0)
                closest = a0[None, :] + t[:, None] * ba[None, :]
                diff = P - closest
                dirv = ba / max(math.sqrt(L2), 1e-12)
                ref = np.array([0.0, 1.0, 0.0]) if abs(dirv[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
                u = np.cross(dirv, ref)
                u /= max(float(np.linalg.norm(u)), 1e-12)
                v = np.cross(dirv, u)
                Q = np.stack([diff @ u, diff @ v, np.zeros(len(P))], axis=1)
                return self._eval_sub(ch[0], Q, depth_count)
            raise ValueError(f"unknown combine {op}")
        if k == "transform":
            if op == "translate":
                Q = P - np.asarray(p[:3], dtype=np.float64)[None, :]
                return self._eval_sub(ch[0], Q, depth_count)
            if op == "rotate":
                R = sg.quat_to_matrix(p)
                return self._eval_sub(ch[0], P @ R, depth_count)
            if op == "scale_uniform":
                s = float(p[0])
                return s * self._eval_sub(ch[0], P / s, depth_count)
            if op == "scale_anisotropic":
                s = np.asarray(p, dtype=np.float64)
                return float(np.min(s)) * self._eval_sub(ch[0], P / s[None, :], depth_count)
            if op in ("reflect", "symmetry_fold"):
                n = np.asarray(p[:3], dtype=np.float64)
                n = n / max(float(np.linalg.norm(n)), 1e-12)
                off = float(p[3])
                d = P @ n - off
                Q = P - 2.0 * d[:, None] * n[None, :]
                if op == "reflect":
                    return self._eval_sub(ch[0], Q, depth_count)
                f0 = child_val(ch[0])
                f1 = self._eval_sub(ch[0], Q, depth_count)
                return np.minimum(f0, f1)
            if op == "shear":
                xy, xz, yz = p
                z = P[:, 2]
                y = P[:, 1] - yz * z
                x = P[:, 0] - xy * y - xz * z
                return self._eval_sub(ch[0], np.stack([x, y, z], axis=1), depth_count)
            if op == "repeat_translate":
                period = np.asarray(p[:3], dtype=np.float64)
                nx, ny, nz = [int(round(v)) for v in p[3:6]]
                if nx * ny * nz <= 1:
                    return child_val(ch[0])
                best = None
                for ix in range(nx):
                    for iy in range(ny):
                        for iz in range(nz):
                            off = np.array([(ix - (nx - 1) / 2.0) * period[0],
                                            (iy - (ny - 1) / 2.0) * period[1],
                                            (iz - (nz - 1) / 2.0) * period[2]])
                            val = self._eval_sub(ch[0], P - off[None, :], depth_count)
                            best = val if best is None else np.minimum(best, val)
                return best
            if op == "repeat_radial":
                count = int(round(p[0]))
                phase = float(p[1])
                if count <= 1:
                    return child_val(ch[0])
                best = None
                for kk in range(count):
                    ang = phase + 2.0 * math.pi * kk / count
                    c, s = math.cos(-ang), math.sin(-ang)
                    Q = np.stack([c * P[:, 0] - s * P[:, 2], P[:, 1],
                                  s * P[:, 0] + c * P[:, 2]], axis=1)
                    val = self._eval_sub(ch[0], Q, depth_count)
                    best = val if best is None else np.minimum(best, val)
                return best
            if op == "warp":
                amp = np.asarray(p[:3], dtype=np.float64)
                kind = int(round(p[3]))
                freq = float(p[4])
                phase = float(p[5])
                if kind == 0:
                    coord = P[:, 0] + P[:, 1] + P[:, 2]
                    Q = P - amp[None, :] * np.sin(freq * coord[:, None] + phase)
                elif kind == 1:
                    r = np.linalg.norm(P, axis=1, keepdims=True)
                    Q = P + amp[None, :] * np.sin(freq * r + phase) / np.maximum(r, 1e-6) * P
                else:
                    ang = amp[0] * np.sin(freq * P[:, 1] + phase)
                    c, s = np.cos(-ang), np.sin(-ang)
                    Q = np.stack([c * P[:, 0] - s * P[:, 2], P[:, 1],
                                  s * P[:, 0] + c * P[:, 2]], axis=1)
                return self._eval_sub(ch[0], Q, depth_count)
            raise ValueError(f"unknown transform {op}")
        if k == "math":
            if op == "poly":
                n = int(round(p[0]))
                vals = np.zeros(len(P))
                for i in range(n):
                    ex, ey, ez, coef = p[1 + 4 * i:1 + 4 * i + 4]
                    vals += coef * (P[:, 0] ** ex) * (P[:, 1] ** ey) * (P[:, 2] ** ez)
                return vals
            if op == "rational":
                a = child_val(ch[0])
                b = child_val(ch[1])
                safe = np.where(np.abs(b) < 1e-4, np.where(b >= 0, 1e-4, -1e-4), b)
                return a / safe
            if op == "fourier":
                n = int(round(p[0]))
                vals = np.full(len(P), float(p[1]))
                for i in range(n):
                    amp, kx, ky, kz, ph = p[2 + 5 * i:2 + 5 * i + 5]
                    vals += amp * np.cos(math.pi * (kx * P[:, 0] + ky * P[:, 1] + kz * P[:, 2]) + ph)
                return vals
            if op == "rbf":
                n = int(round(p[0]))
                vals = np.full(len(P), float(p[1]))
                for i in range(n):
                    cx, cy, cz, w, sup = p[2 + 5 * i:2 + 5 * i + 5]
                    r = np.sqrt((P[:, 0] - cx) ** 2 + (P[:, 1] - cy) ** 2 + (P[:, 2] - cz) ** 2) / max(sup, 1e-6)
                    q = np.maximum(1.0 - r, 0.0)
                    vals += w * (q ** 4) * (4.0 * np.minimum(r, 1.0) + 1.0)
                return vals
            if op == "spline":
                n = int(round(p[0]))
                rr = np.linalg.norm(P, axis=1)
                rs = [p[1 + 2 * i] for i in range(n)]
                vs = [p[2 + 2 * i] for i in range(n)]
                return np.interp(rr, rs, vs)
            if op == "piecewise":
                f = child_val(ch[0])
                n = int(round(p[0]))
                xs = [p[1 + 2 * i] for i in range(n)]
                ys = [p[2 + 2 * i] for i in range(n)]
                return np.interp(f, xs, ys)
            if op in ("sin", "cos", "exp", "log", "abs", "negate"):
                f = child_val(ch[0])
                if op == "sin":
                    return np.sin(f)
                if op == "cos":
                    return np.cos(f)
                if op == "exp":
                    return np.exp(np.clip(f, -20.0, 20.0))
                if op == "log":
                    return np.log(np.maximum(np.abs(f), 1e-6))
                if op == "abs":
                    return np.abs(f)
                return -f
            if op == "scale":
                return float(p[0]) * child_val(ch[0])
            if op == "add_const":
                return child_val(ch[0]) + float(p[0])
            raise ValueError(f"unknown math op {op}")
        if k == "structural":
            if op == "instance":
                di = int(round(p[0]))
                if di < 0 or di >= len(self.definitions):
                    raise ValueError("invalid definition reference")
                if depth_count[0] > 16:
                    raise ValueError("instance recursion too deep")
                t = np.asarray(p[1:4], dtype=np.float64)
                q = p[4:8]
                s = float(p[8])
                R = sg.quat_to_matrix(q)
                Q = ((P - t[None, :]) @ R) / s
                depth_count[0] += 1
                try:
                    return s * self.definitions[di]._eval_sub(self.definitions[di].root, Q, depth_count)
                finally:
                    depth_count[0] -= 1
            if op == "recursive_grid":
                depth = int(round(p[0]))
                scale = float(p[1])
                spacing = float(p[2])

                def rec(Q: np.ndarray, d: int) -> np.ndarray:
                    base = self._eval_sub(ch[0], Q, depth_count)
                    if d <= 0:
                        return base
                    offset = spacing * (scale ** (d - 1))
                    shift = np.array([offset, 0.0, 0.0])
                    sub = scale * rec((Q - shift[None, :]) / scale, d - 1)
                    return np.minimum(base, sub)

                return rec(P, depth)
            if op == "local_residual":
                base = child_val(ch[0])
                c = np.asarray(p[:3], dtype=np.float64)
                h = np.maximum(np.asarray(p[3:6], dtype=np.float64), 1e-6)
                blend = max(float(p[6]), 1e-6)
                coeffs = np.asarray(p[7:17], dtype=np.float64)
                U = (P - c[None, :]) / h[None, :]
                excess = np.maximum(np.abs(U) - 1.0, 0.0) / blend
                w = np.prod(np.clip(1.0 - excess, 0.0, 1.0) ** 2, axis=1)
                ux, uy, uz = U[:, 0], U[:, 1], U[:, 2]
                poly = (coeffs[0] + coeffs[1] * ux + coeffs[2] * uy + coeffs[3] * uz +
                        coeffs[4] * ux * ux + coeffs[5] * uy * uy + coeffs[6] * uz * uz +
                        coeffs[7] * ux * uy + coeffs[8] * ux * uz + coeffs[9] * uy * uz)
                return base + w * poly
            raise ValueError(f"unknown structural op {op}")
        raise ValueError(f"unsupported node evaluation {k}/{op}")


# ---------------------------------------------------------------------------
# Builder with hash-consing / DAG sharing
# ---------------------------------------------------------------------------
class ProgramBuilder:
    def __init__(self, definitions: Optional[List[ProcProgram]] = None):
        self.nodes: List[Node] = []
        self._intern: Dict[str, int] = {}
        self._keys: Dict[int, str] = {}
        self._keylist: List[str] = []
        self.definitions: List[ProcProgram] = list(definitions or [])

    def _key_of(self, idx: int) -> str:
        return self._keylist[idx]

    def _add(self, kind: str, op: str, children: Sequence[int], params: Sequence[float]) -> int:
        if (kind, op) not in OP_SEMANTICS:
            raise ValueError(f"unsupported {kind}/{op}")
        ch = tuple(int(c) for c in children)
        pr = tuple(_cf(x) for x in params)
        if kind == "primitive":
            if op in PRIMITIVES_3D:
                pr = tuple(_cf(x) for x in sg.canonical_primitive_params(op, pr))
            elif op == "circle2d" and len(pr) == 3 and pr[2] > 0:
                pass
            elif op == "box2d" and len(pr) == 4 and all(x > 0 for x in pr[2:]):
                pass
            elif op == "rounded_box2d" and len(pr) == 5 and all(x > 0 for x in pr[2:4]) and pr[4] >= 0:
                pass
            elif op == "gyroid" and len(pr) == 2:
                pass
            else:
                raise ValueError(f"invalid primitive params {op}")
        elif kind == "transform" and op == "rotate":
            pr = tuple(float(x) for x in sg.normalize_quat(pr))
        elif kind == "transform" and op in ("reflect", "symmetry_fold"):
            n = np.asarray(pr[:3], dtype=np.float64); ln = max(float(np.linalg.norm(n)), 1e-12)
            pr = tuple(float(x) for x in (n / ln)) + (float(pr[3]),)
        # commutative canonicalization
        if kind == "combine" and op in ("union", "intersect", "smooth_union", "smooth_intersect", "add"):
            if self._key_of(ch[0]) > self._key_of(ch[1]):
                ch = (ch[1], ch[0])
        # validate node args directly (avoids constructing prefix programs)
        nd = Node(kind, op, ch, pr)
        tmp = ProcProgram.__new__(ProcProgram)
        tmp.nodes = [nd]
        tmp.root = 0
        tmp.definitions = self.definitions
        tmp.metadata = {}
        tmp._validate_node_args(nd)
        hkey = nd.key([self._key_of(c) for c in ch])
        if hkey in self._intern:
            return self._intern[hkey]
        idx = len(self.nodes)
        self.nodes.append(nd)
        self._keylist.append(hkey)
        self._intern[hkey] = idx
        return idx

    def add_node(self, kind: str, op: str, children: Sequence[int] = (), params: Sequence[float] = ()) -> int:
        return self._add(kind, op, children, params)

    def primitive(self, op: str, params: Sequence[float]) -> int:
        return self._add("primitive", op, (), params)

    def combine(self, op: str, a: int, b: Optional[int] = None, params: Sequence[float] = ()) -> int:
        if op in ("union", "intersect", "subtract", "smooth_union", "smooth_intersect", "smooth_subtract", "add"):
            if op in ("smooth_union", "smooth_intersect", "smooth_subtract") and len(params) != 1:
                raise ValueError("smooth combine needs k")
            return self._add("combine", op, (a, int(b)), params)
        if op in ("offset", "shell"):
            return self._add("combine", op, (a,), params)
        if op in ("extrude", "revolution"):
            return self._add("combine", op, (a,), params)
        if op == "sweep":
            return self._add("combine", op, (a,), params)
        raise ValueError(op)

    def transform(self, op: str, child: int, params: Sequence[float]) -> int:
        return self._add("transform", op, (child,), params)

    def math(self, op: str, children: Sequence[int] = (), params: Sequence[float] = ()) -> int:
        return self._add("math", op, children, params)

    def structural(self, op: str, children: Sequence[int] = (), params: Sequence[float] = ()) -> int:
        return self._add("structural", op, children, params)

    def const(self, v: float) -> int:
        return self._add("const", "const", (), (v,))

    def add_definition(self, prog: ProcProgram) -> int:
        prog.validate()
        self.definitions.append(prog)
        return len(self.definitions) - 1

    def instance(self, def_id: int, translate=(0, 0, 0), quat=(1, 0, 0, 0), scale=1.0) -> int:
        q = tuple(float(x) for x in sg.normalize_quat(quat))
        return self._add("structural", "instance", (),
                         (float(def_id), *[float(x) for x in translate], *q, float(scale)))

    def build(self, root: int, metadata: Optional[Dict[str, Any]] = None) -> ProcProgram:
        return ProcProgram(self.nodes, root, self.definitions, metadata=metadata)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------
def _pack_node_payload(nd: Node) -> bytes:
    out = bytearray()
    out += bytes([KIND_IDS[nd.kind]])
    oid = OP_IDS[(nd.kind, nd.op)]
    out += struct.pack("<H", oid)
    out += struct.pack("<H", len(nd.children))
    for c in nd.children:
        out += struct.pack("<H", int(c))
    out += struct.pack("<H", len(nd.params))
    for v in nd.params:
        out += struct.pack("<f", float(v))
    return bytes(out)


def _unpack_node_payload(buf: bytes, off: int) -> Tuple[Node, int]:
    if off + 5 > len(buf):
        raise ValueError("truncated node header")
    kid = buf[off]; off += 1
    if kid >= len(KINDS):
        raise ValueError("unknown node kind id")
    kind = KINDS[kid]
    oid, = struct.unpack_from("<H", buf, off); off += 2
    if oid not in OP_LOOKUP:
        raise ValueError("unknown op id")
    kop = OP_LOOKUP[oid]
    if kop[0] != kind:
        raise ValueError("op/kind mismatch")
    nch, = struct.unpack_from("<H", buf, off); off += 2
    if nch > 4:
        raise ValueError("too many children")
    if off + 2 * nch + 2 > len(buf):
        raise ValueError("truncated children")
    ch = struct.unpack_from("<" + "H" * nch, buf, off) if nch else ()
    off += 2 * nch
    npar, = struct.unpack_from("<H", buf, off); off += 2
    if npar > MAX_PARAMS or off + 4 * npar > len(buf):
        raise ValueError("truncated/invalid params")
    pr = struct.unpack_from("<" + "f" * npar, buf, off) if npar else ()
    off += 4 * npar
    return Node(kind, kop[1], tuple(int(x) for x in ch), tuple(float(x) for x in pr)), off


def _serialize_program_body(prog: ProcProgram) -> bytes:
    body = bytearray()
    body += struct.pack("<II", prog.root, len(prog.nodes))
    for nd in prog.nodes:
        body += _pack_node_payload(nd)
    body += struct.pack("<I", len(prog.definitions))
    for d in prog.definitions:
        sub = _serialize_program_body(d)
        body += struct.pack("<I", len(sub)) + sub
    return bytes(body)


def _deserialize_program_body(body: bytes, depth: int = 0) -> ProcProgram:
    if depth > 8:
        raise ValueError("definition nesting too deep")
    off = 0
    if len(body) < 8:
        raise ValueError("truncated program")
    root, nn = struct.unpack_from("<II", body, off); off += 8
    if nn > MAX_NODES:
        raise ValueError("node count exceeds budget")
    nodes = []
    for _ in range(nn):
        nd, off = _unpack_node_payload(body, off)
        nodes.append(nd)
    if off + 4 > len(body):
        raise ValueError("truncated definitions count")
    ndefs, = struct.unpack_from("<I", body, off); off += 4
    if ndefs > MAX_DEFS:
        raise ValueError("too many definitions")
    defs = []
    for _ in range(ndefs):
        if off + 4 > len(body):
            raise ValueError("truncated definition header")
        ln, = struct.unpack_from("<I", body, off); off += 4
        if off + ln > len(body):
            raise ValueError("truncated definition")
        defs.append(_deserialize_program_body(body[off:off + ln], depth + 1)); off += ln
    if off != len(body):
        raise ValueError("trailing program bytes")
    return ProcProgram(nodes, root, defs)


def serialize_program(prog: ProcProgram) -> bytes:
    prog.validate()
    body = _serialize_program_body(prog)
    prefix = MAGIC_PROGRAM + struct.pack("<II", FORMAT_VERSION, len(body))
    crc = zlib.crc32(prefix + body) & 0xFFFFFFFF
    return prefix + struct.pack("<I", crc) + body


def deserialize_program(data: bytes) -> ProcProgram:
    data = bytes(data)
    if len(data) < 16 or data[:4] != MAGIC_PROGRAM:
        raise ValueError("bad PDG1 magic or truncated")
    ver, blen, crc = struct.unpack_from("<III", data, 4)
    if ver != FORMAT_VERSION:
        raise ValueError("unsupported program version")
    body = data[16:]
    if len(body) != blen:
        raise ValueError("program body length mismatch")
    if (zlib.crc32(data[:12] + body) & 0xFFFFFFFF) != crc:
        raise ValueError("program CRC mismatch")
    return _deserialize_program_body(body)


def serialize_asset(prog: ProcProgram, metadata: Optional[Dict[str, Any]] = None) -> bytes:
    prog.validate()
    meta = dict(metadata or {})
    meta.setdefault("format", "PDA1")
    meta.setdefault("compiler", "pdg-1.0.0")
    meta["program_sha256"] = hashlib.sha256(serialize_program(prog)).hexdigest()
    hb = json.dumps({"metadata": meta, "guarantee_class": prog.guarantee_class()},
                    sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    body = serialize_program(prog)
    payload = struct.pack("<I", len(hb)) + hb + struct.pack("<I", len(body)) + body
    header = MAGIC_ASSET + struct.pack("<II", FORMAT_VERSION, len(payload))
    crc = zlib.crc32(header + payload) & 0xFFFFFFFF
    return header + struct.pack("<I", crc) + payload


def parse_asset(data: bytes) -> Tuple[Dict[str, Any], ProcProgram]:
    data = bytes(data)
    if len(data) < 16 or data[:4] != MAGIC_ASSET:
        raise ValueError("bad PDA1 magic or truncated")
    ver, plen, crc = struct.unpack_from("<III", data, 4)
    if ver != FORMAT_VERSION:
        raise ValueError("unsupported asset version")
    payload = data[16:]
    if len(payload) != plen:
        raise ValueError("asset payload length mismatch")
    if (zlib.crc32(data[:12] + payload) & 0xFFFFFFFF) != crc:
        raise ValueError("asset CRC mismatch")
    hlen, = struct.unpack_from("<I", payload, 0)
    if 4 + hlen + 4 > len(payload):
        raise ValueError("asset metadata length invalid")
    hdr = json.loads(payload[4:4 + hlen].decode("utf-8"))
    off = 4 + hlen
    blen, = struct.unpack_from("<I", payload, off); off += 4
    if off + blen != len(payload):
        raise ValueError("asset program length invalid")
    prog = deserialize_program(payload[off:off + blen])
    meta = hdr.get("metadata", {})
    if hashlib.sha256(payload[off:off + blen]).hexdigest() != meta.get("program_sha256"):
        raise ValueError("asset program SHA mismatch")
    return meta, prog


# ---------------------------------------------------------------------------
# Canonicalization / optimizer
# ---------------------------------------------------------------------------
def _node_params_key(kind: str, op: str, params: Sequence[float]) -> Tuple[float, ...]:
    pr = tuple(_cf(x) for x in params)
    if kind == "transform" and op == "rotate":
        pr = tuple(float(x) for x in sg.normalize_quat(pr))
    elif kind == "transform" and op in ("reflect", "symmetry_fold"):
        n = np.asarray(pr[:3]); n = n / max(float(np.linalg.norm(n)), 1e-12)
        pr = tuple(float(x) for x in n) + (float(pr[3]),)
    return pr


def optimize_program(prog: ProcProgram, max_rounds: int = 4) -> Tuple[ProcProgram, Dict[str, Any]]:
    """Deterministic DAG optimization: identity removal, constant folding,
    transform chain fusion, CSE/hash-consing, DCE and parameter rounding."""
    before = prog.stats()
    reach = set()
    def _mark(i):
        if i in reach:
            return
        reach.add(i)
        for c in prog.nodes[i].children:
            _mark(c)
    _mark(prog.root)
    unreachable = len(prog.nodes) - len(reach)
    # Optimize definitions recursively first.
    new_defs = []; def_map = {}
    for d in prog.definitions:
        od, _ = optimize_program(d, max_rounds=max_rounds)
        new_defs.append(od)
    # Flatten nodes reachable from root and optimize iteratively.
    nodes = prog.nodes; root = prog.root
    stats = {"identity_removed": 0, "constant_folded": 0, "transform_fused": 0,
             "cse_merged": 0, "dce_removed": int(unreachable), "algebraic_removed": 0,
             "excluded_components": 0}
    # 1 reachable traversal first? Keep all nodes then DCE.
    for _ in range(max_rounds):
        # reachability map old->new
        old_to_new: Dict[int, int] = {}
        new_nodes: List[Node] = []
        intern: Dict[str, int] = {}
        keylist: List[str] = []
        def intern_add(nd: Node, ch: Tuple[int, ...], pr: Tuple[float, ...]) -> int:
            nonlocal new_nodes
            key = Node(nd.kind, nd.op, ch, pr).key([keylist[c] for c in ch])
            if key in intern:
                stats["cse_merged"] += 1
                return intern[key]
            idx = len(new_nodes)
            new_nodes.append(Node(nd.kind, nd.op, ch, pr))
            keylist.append(key); intern[key] = idx
            return idx
        # DFS ensures children mapped
        visiting = set()
        def walk(i: int) -> int:
            if i in old_to_new:
                return old_to_new[i]
            if i in visiting:
                raise ValueError("cycle during optimization")
            visiting.add(i)
            nd = nodes[i]
            ch = tuple(walk(c) for c in nd.children)
            mapping_valid = True
            # identity transforms
            kind, op, pr = nd.kind, nd.op, _node_params_key(nd.kind, nd.op, nd.params)
            if kind == "transform":
                if op == "translate" and all(abs(v) < 1e-12 for v in pr):
                    old_to_new[i] = ch[0]; stats["identity_removed"] += 1; return ch[0]
                if op == "rotate" and abs(pr[0] - 1.0) < 1e-9 and all(abs(v) < 1e-9 for v in pr[1:]):
                    old_to_new[i] = ch[0]; stats["identity_removed"] += 1; return ch[0]
                if op == "scale_uniform" and abs(pr[0] - 1.0) < 1e-9:
                    old_to_new[i] = ch[0]; stats["identity_removed"] += 1; return ch[0]
                if op == "scale_anisotropic" and all(abs(v - 1.0) < 1e-9 for v in pr):
                    old_to_new[i] = ch[0]; stats["identity_removed"] += 1; return ch[0]
                if op == "repeat_translate" and all(abs(v - 1.0) < 1e-9 for v in pr[3:]):
                    old_to_new[i] = ch[0]; stats["identity_removed"] += 1; return ch[0]
                if op == "repeat_radial" and int(round(pr[0])) <= 1:
                    old_to_new[i] = ch[0]; stats["identity_removed"] += 1; return ch[0]
                # transform chain fusion: translate(translate(x,a), b) -> translate(x,a+b)
                child_node = new_nodes[ch[0]]
                if op == "translate" and child_node.kind == "transform" and child_node.op == "translate":
                    pr2 = tuple(float(pr[k] + child_node.params[k]) for k in range(3))
                    if all(abs(v) < 1e-12 for v in pr2):
                        old_to_new[i] = child_node.children[0]; stats["identity_removed"] += 1; return child_node.children[0]
                    idx = intern_add(Node(kind, op, (), pr2), child_node.children, pr2)
                    stats["transform_fused"] += 1; old_to_new[i] = idx; return idx
                if op == "rotate" and child_node.kind == "transform" and child_node.op == "rotate":
                    q = sg.quat_mul(pr, child_node.params)
                    idx = intern_add(Node(kind, op, (), q), child_node.children, q)
                    stats["transform_fused"] += 1; old_to_new[i] = idx; return idx
                if op == "scale_uniform" and child_node.kind == "transform" and child_node.op == "scale_uniform":
                    s2 = float(pr[0] * child_node.params[0])
                    if abs(s2 - 1.0) < 1e-9:
                        old_to_new[i] = child_node.children[0]; stats["identity_removed"] += 1; return child_node.children[0]
                    idx = intern_add(Node(kind, op, (), (s2,)), child_node.children, (s2,))
                    stats["transform_fused"] += 1; old_to_new[i] = idx; return idx
            if kind == "combine":
                # offset zero / shell? add 0 constants fold
                if op == "offset" and abs(pr[0]) < 1e-12:
                    old_to_new[i] = ch[0]; stats["algebraic_removed"] += 1; return ch[0]
                if op == "smooth_union" and pr[0] < 1e-9:
                    idx = intern_add(Node(kind, "union", (), ()), ch, ()); stats["algebraic_removed"] += 1; old_to_new[i] = idx; return idx
                if op == "add":
                    ca, cb = new_nodes[ch[0]], new_nodes[ch[1]]
                    if ca.kind == "const" and abs(ca.params[0]) < 1e-12:
                        old_to_new[i] = ch[1]; stats["algebraic_removed"] += 1; return ch[1]
                    if cb.kind == "const" and abs(cb.params[0]) < 1e-12:
                        old_to_new[i] = ch[0]; stats["algebraic_removed"] += 1; return ch[0]
                    if ca.kind == "const" and cb.kind == "const":
                        idx = intern_add(Node("const", "const", (), (float(ca.params[0] + cb.params[0]),)), (), (float(ca.params[0] + cb.params[0]),))
                        stats["constant_folded"] += 1; old_to_new[i] = idx; return idx
            if kind == "math":
                if op == "add_const" and abs(pr[0]) < 1e-12:
                    old_to_new[i] = ch[0]; stats["identity_removed"] += 1; return ch[0]
                if op == "scale" and abs(pr[0] - 1.0) < 1e-12:
                    old_to_new[i] = ch[0]; stats["identity_removed"] += 1; return ch[0]
                if op in ("sin", "cos", "exp", "log", "abs", "negate", "scale", "add_const", "piecewise"):
                    cn = new_nodes[ch[0]]
                    if cn.kind == "const":
                        val = float(cn.params[0])
                        if op == "negate": nv = -val
                        elif op == "scale": nv = float(pr[0]) * val
                        elif op == "add_const": nv = val + float(pr[0])
                        elif op == "abs": nv = abs(val)
                        elif op == "sin": nv = math.sin(val)
                        elif op == "cos": nv = math.cos(val)
                        elif op == "exp": nv = math.exp(max(-20, min(20, val)))
                        elif op == "log": nv = math.log(max(abs(val), 1e-6))
                        else: nv = val
                        if math.isfinite(nv):
                            idx = intern_add(Node("const", "const", (), (float(nv),)), (), (float(nv),))
                            stats["constant_folded"] += 1; old_to_new[i] = idx; return idx
            idx = intern_add(Node(kind, op, ch, pr), ch, pr)
            old_to_new[i] = idx
            return idx
        new_root = walk(root)
        nodes = new_nodes; root = new_root
    optimized = ProcProgram(nodes, root, new_defs, metadata=dict(prog.metadata))
    after = optimized.stats()
    stats.update({
        "before_nodes": before["nodes"], "after_nodes": after["nodes"],
        "before_parameters": before["parameters"], "after_parameters": after["parameters"],
        "before_program_bytes": before["program_bytes"], "after_program_bytes": after["program_bytes"],
        "before_asset_raw_bytes": before["asset_raw_bytes"], "after_asset_raw_bytes": after["asset_raw_bytes"],
        "before_asset_zlib_bytes": before["asset_zlib_bytes"], "after_asset_zlib_bytes": after["asset_zlib_bytes"],
        "bytes_saved_program": before["program_bytes"] - after["program_bytes"],
        "bytes_saved_asset_raw": before["asset_raw_bytes"] - after["asset_raw_bytes"],
        "bytes_saved_asset_zlib": before["asset_zlib_bytes"] - after["asset_zlib_bytes"],
    })
    return optimized, stats


def program_from_sdf_grammar(prog: sg.Program) -> ProcProgram:
    """Convert a Prompt 06 sdf_grammar Program into ProcProgram (read-only)."""
    def conv(p: sg.Program, defs_out: List[ProcProgram]) -> ProcProgram:
        nodes: List[Node] = []
        # definitions first
        for d in p.definitions:
            # definitions with ParamRefs cannot be directly converted unless
            # materialized; skip them into no defs for now by expanding calls
            pass
        # handle flat expansion via p.flatten if available; use flat program nodes
        flat = p.flatten() if hasattr(p, "flatten") else None
        if flat is None:
            raise ValueError("cannot flatten sdf_grammar program")
        # flat.nodes likely has nodes with children; inspect attributes
        out_nodes: List[Node] = []
        for nd in flat.nodes:
            kind = nd.kind
            if kind == "call":
                raise ValueError("call definitions not supported in direct conversion")
            ch = tuple(int(c) for c in nd.children)
            pr = tuple(float(x) for x in nd.params)
            out_nodes.append(Node(kind, nd.op, ch, pr))
        return ProcProgram(out_nodes, flat.root, [])
    return conv(prog, [])


if __name__ == "__main__":
    b = ProgramBuilder()
    s = b.primitive("sphere", (0.0, 0.0, 0.0, 0.3))
    bx = b.primitive("box", (0.0, 0.0, 0.0, 1, 0, 0, 0, 0.12, 0.12, 0.12))
    u = b.combine("union", s, bx)
    tr = b.transform("translate", u, (0.0, 0.0, 0.0))
    p = b.build(tr, {"name": "test"})
    P = np.array([[0.3, 0.0, 0.0], [0.0, 0.15, 0.0], [0.0, 0.0, 0.0]])
    print("eval", p.evaluate(P), "stats", p.stats())
    raw = serialize_program(p); p2 = deserialize_program(raw)
    print("ser", len(raw), np.max(np.abs(p.evaluate(P) - p2.evaluate(P))))
    asset = serialize_asset(p, {"name": "test"}); print("asset", len(asset), len(zlib.compress(asset, 6)))
    op, st = optimize_program(p); print("opt", st["before_nodes"], st["after_nodes"], st["bytes_saved_asset_raw"])
