#!/usr/bin/env python3
"""Typed Universal SDF Representation IR (USIR) prototype.

A backend-independent typed graph plus region/data nodes that preserves the
mathematical semantics of analytical, CSG, hierarchical, structural,
MESP/GLDCL, symbol-dictionary, multiresolution, spectral/wavelet, polynomial,
RBF, tensor, neural-compiled and hybrid representations.

This is a research prototype (Python/NumPy).  It does not modify the
production C++/Vulkan runtime, shaders, .sdfc format or any existing codec.
The already committed minimal SDF-IR prototype (sdf_ir.py / run_prototype.py /
compiler_results.json) is preserved unchanged; this module is the Prompt 09
universal compiler layer in the same tools/report_prototypes/compiler/ folder.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

SCHEMA = "usir-prototype/1"
MAGIC = b"USIR1"
SCALAR = "scalar"
VEC3 = "vec3"

# Semantics classes are deliberately explicit and never silently merged.
SEM_EXACT_SDF = "exact_sdf"
SEM_CONSERVATIVE_SDF = "conservative_sdf"
SEM_ZERO_SET_IMPLICIT = "zero_set_implicit"
SEM_APPROXIMATE_FIELD = "approximate_field"
SEM_SAMPLED_FIELD = "sampled_field"
SEMANTICS = (SEM_EXACT_SDF, SEM_CONSERVATIVE_SDF, SEM_ZERO_SET_IMPLICIT,
             SEM_APPROXIMATE_FIELD, SEM_SAMPLED_FIELD)
ERROR_CLASSES = ("exact", "zero_set_exact", "conservative", "empirical", "unknown")

# ---------------------------------------------------------------------------
# Operation table: op -> (output kind, input kinds)
# ---------------------------------------------------------------------------
# Metadata defaults for each operation are derived in _infer_meta below.
OPS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    # Coordinates / vectors
    "coord": (VEC3, ()),
    "vconst": (VEC3, ()),
    "vec3": (VEC3, (SCALAR, SCALAR, SCALAR)),
    "vadd": (VEC3, (VEC3, VEC3)),
    "vsub": (VEC3, (VEC3, VEC3)),
    "vmul": (VEC3, (VEC3, VEC3)),
    "vscale": (VEC3, (VEC3, SCALAR)),
    "vneg": (VEC3, (VEC3,)),
    "vdot": (SCALAR, (VEC3, VEC3)),
    "vlen": (SCALAR, (VEC3,)),
    "vcomp": (SCALAR, (VEC3,)),
    # Coordinate maps (world -> local)
    "translate": (VEC3, (VEC3,)),
    "rotate": (VEC3, (VEC3,)),
    "scale_point": (VEC3, (VEC3,)),
    "fold_x": (VEC3, (VEC3,)),
    "mirror_point": (VEC3, (VEC3,)),
    "repeat_point": (VEC3, (VEC3,)),
    "warp_twist": (VEC3, (VEC3,)),
    # Analytical SDF primitives (local Vec3 -> Scalar)
    "sphere": (SCALAR, (VEC3,)),
    "ellipsoid": (SCALAR, (VEC3,)),
    "box": (SCALAR, (VEC3,)),
    "rounded_box": (SCALAR, (VEC3,)),
    "capsule": (SCALAR, (VEC3,)),
    "cylinder": (SCALAR, (VEC3,)),
    "cone": (SCALAR, (VEC3,)),
    "torus": (SCALAR, (VEC3,)),
    "plane": (SCALAR, (VEC3,)),
    # Scalar arithmetic / elementary
    "const": (SCALAR, ()),
    "add": (SCALAR, (SCALAR, SCALAR)),
    "sub": (SCALAR, (SCALAR, SCALAR)),
    "mul": (SCALAR, (SCALAR, SCALAR)),
    "div": (SCALAR, (SCALAR, SCALAR)),
    "neg": (SCALAR, (SCALAR,)),
    "abs": (SCALAR, (SCALAR,)),
    "sqrt": (SCALAR, (SCALAR,)),
    "exp": (SCALAR, (SCALAR,)),
    "tanh": (SCALAR, (SCALAR,)),
    "min": (SCALAR, (SCALAR, SCALAR)),
    "max": (SCALAR, (SCALAR, SCALAR)),
    "sign": (SCALAR, (SCALAR,)),
    "clamp": (SCALAR, (SCALAR,)),
    "offset": (SCALAR, (SCALAR,)),
    "scale_bias": (SCALAR, (SCALAR,)),
    # CSG and smooth CSG
    "union": (SCALAR, (SCALAR, SCALAR)),
    "intersect": (SCALAR, (SCALAR, SCALAR)),
    "subtract": (SCALAR, (SCALAR, SCALAR)),
    "smooth_union": (SCALAR, (SCALAR, SCALAR)),
    "smooth_intersect": (SCALAR, (SCALAR, SCALAR)),
    "smooth_subtract": (SCALAR, (SCALAR, SCALAR)),
    "residual": (SCALAR, (SCALAR, SCALAR)),
    # Polynomial, gradient, structural groups, data-backed field families
    "poly": (SCALAR, (VEC3,)),
    "gradient": (VEC3, (SCALAR,)),
    "repeat_union": (SCALAR, (SCALAR,)),
    "symmetry_union": (SCALAR, (SCALAR,)),
    "rbf_field": (SCALAR, ()),
    "grid_sampled": (SCALAR, ()),
    "wavelet_field": (SCALAR, ()),
    "symbol_field": (SCALAR, ()),
    "tensor_field": (SCALAR, ()),
    "region_field": (SCALAR, ()),
}

# semantic primitive classes
_EXACT_SDF_PRIMS = {"sphere", "box", "rounded_box", "capsule", "cylinder", "torus", "plane"}
_ZERO_SET_PRIMS = {"ellipsoid"}
_CONSERVATIVE_PRIMS = {"cone"}
_VEC_OPS = {"coord", "vconst", "vec3", "vadd", "vsub", "vmul", "vscale", "vneg",
            "translate", "rotate", "scale_point", "fold_x", "mirror_point",
            "repeat_point", "warp_twist", "gradient"}


def _canon_obj(x):
    if isinstance(x, dict):
        return {str(k): _canon_obj(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple, np.ndarray)):
        return tuple(_canon_obj(v) for v in list(x))
    if isinstance(x, (bool, np.bool_)):
        return int(bool(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        if not math.isfinite(v):
            raise ValueError("non-finite parameter")
        if v == 0.0:
            return 0.0
        return round(v, 12)
    if isinstance(x, str):
        return x
    if isinstance(x, int):
        return int(x)
    if isinstance(x, Path):
        return str(x)
    return x


def _ftuple(vals, n=None) -> Tuple[float, ...]:
    t = tuple(float(v) for v in vals)
    if n is not None and len(t) != n:
        raise ValueError(f"expected {n} floats, got {len(t)}")
    if not all(math.isfinite(v) for v in t):
        raise ValueError("non-finite parameter")
    return t


def _norm_quat(q) -> Tuple[float, float, float, float]:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        raise ValueError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    for c in (x, y, z, w):
        if abs(c) > 1e-12:
            if c < 0:
                x, y, z, w = -x, -y, -z, -w
            break
    return (round(x, 12), round(y, 12), round(z, 12), round(w, 12))


def norm_quat(q) -> Tuple[float, float, float, float]:
    """Normalize quaternion and canonicalize sign (public helper)."""
    return _norm_quat(q)


def _normalize_vec3(v) -> Tuple[float, float, float]:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        raise ValueError("zero vector")
    a = a / n
    return tuple(round(float(x), 12) for x in a)


def canonical_params(op: str, params: Sequence[Any]) -> Tuple[Any, ...]:
    p = tuple(_canon_obj(v) for v in params)
    if op == "coord" or op in ("fold_x", "gradient"):
        if p:
            raise ValueError(f"{op} takes no params")
        return ()
    if op == "vconst":
        if len(p) != 3:
            raise ValueError("vconst expects 3 floats")
        return _ftuple(p, 3)
    if op in ("vec3", "vadd", "vsub", "vmul", "vscale", "vneg", "vdot", "vlen"):
        if p:
            raise ValueError(f"{op} takes no params")
        return ()
    if op == "vcomp":
        if len(p) != 1 or int(p[0]) not in (0, 1, 2):
            raise ValueError("vcomp expects axis 0/1/2")
        return (int(p[0]),)
    if op == "translate":
        if len(p) != 3:
            raise ValueError("translate expects (tx,ty,tz)")
        return _ftuple(p, 3)
    if op == "rotate":
        if len(p) != 4:
            raise ValueError("rotate expects quaternion (x,y,z,w)")
        return _norm_quat(p)
    if op == "scale_point":
        if len(p) != 3 or any(v <= 0 for v in _ftuple(p, 3)):
            raise ValueError("scale_point expects positive (sx,sy,sz)")
        return _ftuple(p, 3)
    if op == "mirror_point":
        if len(p) != 4:
            raise ValueError("mirror_point expects (n,n,d)")
        n = _normalize_vec3(p[:3])
        return (*n, round(float(p[3]), 12))
    if op == "repeat_point":
        if len(p) != 3 or any(v <= 0 for v in _ftuple(p, 3)):
            raise ValueError("repeat_point expects positive period")
        return _ftuple(p, 3)
    if op == "warp_twist":
        if len(p) != 5:
            raise ValueError("warp_twist expects (c1,c2,c3,c5,taper)")
        t = _ftuple(p, 5)
        if t[4] <= -0.95:
            raise ValueError("taper out of domain")
        return t
    if op == "sphere":
        if len(p) != 1 or float(p[0]) <= 0:
            raise ValueError("sphere expects radius>0")
        return _ftuple(p, 1)
    if op == "ellipsoid":
        if len(p) != 3 or any(v <= 0 for v in _ftuple(p, 3)):
            raise ValueError("ellipsoid expects positive radii")
        return _ftuple(p, 3)
    if op == "box":
        if len(p) != 3 or any(v <= 0 for v in _ftuple(p, 3)):
            raise ValueError("box expects positive half extents")
        return _ftuple(p, 3)
    if op == "rounded_box":
        if len(p) != 4:
            raise ValueError("rounded_box expects (hx,hy,hz,r)")
        t = _ftuple(p, 4)
        if min(t[:3]) <= 0 or t[3] < 0:
            raise ValueError("rounded_box invalid half extents/radius")
        if t[3] >= min(t[:3]):
            raise ValueError("rounded_box round must be < min half extent")
        return t
    if op == "capsule":
        if len(p) != 2:
            raise ValueError("capsule expects (half_len,r)")
        h, r = _ftuple(p, 2)
        if h < 0 or r <= 0:
            raise ValueError("capsule invalid half_len/r")
        return (h, r)
    if op == "cylinder":
        if len(p) != 2:
            raise ValueError("cylinder expects (radius,half_height)")
        r, h = _ftuple(p, 2)
        if r <= 0 or h <= 0:
            raise ValueError("cylinder invalid radius/height")
        return (r, h)
    if op == "cone":
        if len(p) != 3:
            raise ValueError("cone expects (r_bottom,r_top,half_height)")
        rb, rt, h = _ftuple(p, 3)
        if rb < 0 or rt < 0 or h <= 0:
            raise ValueError("cone invalid dimensions")
        return (rb, rt, h)
    if op == "torus":
        if len(p) != 2:
            raise ValueError("torus expects (major,minor)")
        R, r = _ftuple(p, 2)
        if R <= 0 or r <= 0:
            raise ValueError("torus invalid radii")
        return (R, r)
    if op == "plane":
        if len(p) != 4:
            raise ValueError("plane expects (n,d)")
        n = _normalize_vec3(p[:3])
        return (*n, round(float(p[3]), 12))
    if op == "const":
        if len(p) != 1:
            raise ValueError("const expects value")
        return _ftuple(p, 1)
    if op in ("add", "sub", "mul", "div", "min", "max", "union", "intersect", "subtract",
              "smooth_union", "smooth_intersect", "smooth_subtract"):
        if op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
            if len(p) != 1 or float(p[0]) <= 0:
                raise ValueError(f"{op} expects positive k")
            return _ftuple(p, 1)
        if p:
            raise ValueError(f"{op} takes no params")
        return ()
    if op in ("neg", "abs", "sqrt", "exp", "tanh", "sign"):
        if p:
            raise ValueError(f"{op} takes no params")
        return ()
    if op == "clamp":
        if len(p) != 2 or float(p[0]) > float(p[1]):
            raise ValueError("clamp expects lo<=hi")
        return _ftuple(p, 2)
    if op == "offset":
        if len(p) != 1:
            raise ValueError("offset expects c")
        return _ftuple(p, 1)
    if op == "scale_bias":
        if len(p) != 2:
            raise ValueError("scale_bias expects (scale,bias)")
        return _ftuple(p, 2)
    if op == "residual":
        if len(p) != 1 or p[0] not in ("add", "mul"):
            raise ValueError("residual expects mode add|mul")
        return (str(p[0]),)
    if op == "poly":
        if len(p) != 1 or not isinstance(p[0], tuple):
            raise ValueError("poly expects (terms,)")
        fused = {}
        for term in p[0]:
            if not (isinstance(term, tuple) and len(term) == 4):
                raise ValueError("poly term expects (i,j,k,c)")
            i, j, k, c = term
            if not all(isinstance(v, int) and v >= 0 for v in (i, j, k)):
                raise ValueError("poly exponents must be nonnegative ints")
            cf = float(c)
            if not math.isfinite(cf):
                raise ValueError("poly coefficient nonfinite")
            key = (int(i), int(j), int(k))
            fused[key] = fused.get(key, 0.0) + cf
        terms = [(i, j, k, round(c, 12)) for (i, j, k), c in sorted(fused.items())
                 if abs(round(c, 12)) > 0.0]
        return (tuple(terms),)
    if op in ("repeat_union", "symmetry_union"):
        if op == "repeat_union":
            if len(p) != 1 or not isinstance(p[0], tuple) or not p[0]:
                raise ValueError("repeat_union expects nonempty offsets tuple")
            offs = []
            for o in p[0]:
                off = _ftuple(o, 3)
                offs.append(off)
            offs = sorted(set(offs))
            return (tuple(offs),)
        if len(p) != 1:
            raise ValueError("symmetry_union expects symmetry plane")
        # symmetry plane is normal + offset, same as mirror_point
        return canonical_params("mirror_point", p[0])
    if op in ("rbf_field", "grid_sampled", "wavelet_field", "symbol_field",
              "tensor_field", "region_field"):
        if not p or not isinstance(p[0], str):
            raise ValueError(f"{op} expects data_id as first param")
        return p
    raise ValueError(f"unknown op {op}")


@dataclass
class DataBlock:
    data_id: str
    arrays: Dict[str, np.ndarray]
    meta: Dict[str, Any]

    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in self.arrays.values()))


class Module:
    """Typed universal SDF-IR module with hash-consing and explicit semantics."""

    def __init__(self, source_family: str = "unknown", name: str = "module",
                 domain_min: Sequence[float] = (-0.68, -0.68, -0.68),
                 domain_max: Sequence[float] = (0.68, 0.68, 0.68), intern: bool = True):
        self.schema = SCHEMA
        self.intern = bool(intern)
        self.source_family = str(source_family)
        self.name = str(name)
        self.domain_min = _ftuple(domain_min, 3)
        self.domain_max = _ftuple(domain_max, 3)
        if any(a >= b for a, b in zip(self.domain_min, self.domain_max)):
            raise ValueError("invalid domain")
        self.nodes: List["Node"] = []
        self._intern: Dict[tuple, int] = {}
        self.roots: Dict[str, int] = {}
        self.data: Dict[str, DataBlock] = {}
        self.notes: Dict[str, Any] = {}

    # -- data -------------------------------------------------------------
    def add_data(self, arrays: Dict[str, np.ndarray], meta: Optional[Dict[str, Any]] = None) -> str:
        arrs = {}
        for k, a in sorted(arrays.items()):
            aa = np.ascontiguousarray(np.asarray(a))
            if aa.dtype.kind not in "fiub":
                raise ValueError(f"unsupported data dtype for {k}: {aa.dtype}")
            arrs[str(k)] = aa
        m = _canon_obj(meta or {})
        h = hashlib.sha256()
        h.update(json.dumps({"meta": m}, sort_keys=True, separators=(",", ":")).encode())
        for k, a in arrs.items():
            h.update(k.encode())
            h.update(str(a.dtype).encode())
            h.update(json.dumps(list(a.shape)).encode())
            h.update(a.tobytes())
        did = h.hexdigest()[:24]
        if did not in self.data:
            self.data[did] = DataBlock(did, arrs, dict(m))
        return did

    # -- nodes ------------------------------------------------------------
    def add(self, op: str, args: Sequence[int] = (), params: Sequence[Any] = (),
            meta_override: Optional[Dict[str, Any]] = None) -> int:
        if op not in OPS:
            raise ValueError(f"unknown USIR op {op!r}")
        out_kind, in_kinds = OPS[op]
        if len(args) != len(in_kinds):
            raise ValueError(f"{op}: expected {len(in_kinds)} args, got {len(args)}")
        args_t = tuple(int(a) for a in args)
        for a, want in zip(args_t, in_kinds):
            if a < 0 or a >= len(self.nodes):
                raise ValueError(f"{op}: invalid node id {a}")
            if self.nodes[a].kind != want:
                raise ValueError(f"{op}: expected arg kind {want}, got {self.nodes[a].kind}")
        params_t = canonical_params(op, params)
        if op in ("rbf_field", "grid_sampled", "wavelet_field", "symbol_field",
                  "tensor_field", "region_field"):
            did = params_t[0]
            if did not in self.data:
                raise ValueError(f"{op}: missing data block {did}")
        arg_dig = tuple(self.nodes[a].digest for a in args_t)
        math_key = (op, out_kind, params_t, arg_dig)
        meta = self._infer_meta(op, args_t, params_t, meta_override or {})
        digest_payload = json.dumps([SCHEMA, op, out_kind, params_t, arg_dig],
                                    sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
        digest = hashlib.sha256(digest_payload).hexdigest()
        if self.intern and math_key in self._intern:
            return self._intern[math_key]
        nid = len(self.nodes)
        node = Node(nid, op, args_t, params_t, out_kind, meta, digest)
        self.nodes.append(node)
        if self.intern:
            self._intern[math_key] = nid
        return nid

    def set_root(self, name: str, nid: int) -> None:
        if not isinstance(nid, int) or nid < 0 or nid >= len(self.nodes):
            raise ValueError("invalid root id")
        self.roots[str(name)] = int(nid)

    def root(self, name: str = "field") -> int:
        if name not in self.roots:
            raise KeyError(name)
        return self.roots[name]

    def reachable(self, roots: Optional[Iterable[int]] = None) -> Set[int]:
        if roots is None:
            roots = self.roots.values()
        seen: Set[int] = set()
        stack = list(roots)
        while stack:
            nid = stack.pop()
            if nid in seen:
                continue
            if nid < 0 or nid >= len(self.nodes):
                raise ValueError(f"invalid node id {nid}")
            seen.add(nid)
            stack.extend(self.nodes[nid].args)
        return seen

    # -- metadata ---------------------------------------------------------
    def _infer_meta(self, op: str, args: Tuple[int, ...], params: Tuple[Any, ...],
                    ov: Dict[str, Any]) -> Dict[str, Any]:
        ch = [self.nodes[a].meta for a in args]
        val_half = max(abs(v) for v in (*self.domain_min, *self.domain_max))
        base = {
            "semantics": SEM_APPROXIMATE_FIELD,
            "distance": "approximate",
            "zero_set": "empirical",
            "error_bound": 0.0,
            "error_class": "exact",
            "lipschitz": 1.0,
            "lipschitz_class": "conservative",
            "gradient": True,
            "sign_class": "empirical",
            "value_bound": 2.0,
            "precision": "fp32",
            "lods": 1,
            "provenance": self.source_family,
            "preserve": (),
            "target_hints": (),
            "ray_step_safe": True,
        }
        if op == "coord" or op == "vconst":
            base.update(semantics=SEM_APPROXIMATE_FIELD, distance="none", zero_set="none",
                        error_class="exact", value_bound=(math.sqrt(3) * val_half if op == "coord"
                                                          else float(np.linalg.norm(params))),
                        gradient=(op == "coord"), sign_class="exact")
        elif op in _VEC_OPS or op == "vec3":
            if op in ("translate", "rotate"):
                base.update(semantics=(ch[0]["semantics"] if ch else SEM_APPROXIMATE_FIELD),
                            distance=(ch[0]["distance"] if ch else "exact"),
                            zero_set=(ch[0]["zero_set"] if ch else "exact"),
                            error_bound=(ch[0]["error_bound"] if ch else 0.0),
                            error_class=(ch[0]["error_class"] if ch else "exact"),
                            lipschitz=(ch[0]["lipschitz"] if ch else 1.0),
                            sign_class=(ch[0]["sign_class"] if ch else "exact"),
                            value_bound=(ch[0]["value_bound"] if ch else 2.0),
                            preserve=("rigid_transform", "zero_set", "distance", "lipschitz"))
            elif op in ("fold_x", "mirror_point"):
                base.update(semantics=SEM_CONSERVATIVE_SDF, distance="conservative",
                            zero_set="exact", error_bound=(ch[0]["error_bound"] if ch else 0.0),
                            error_class=(ch[0]["error_class"] if ch else "exact"),
                            lipschitz=(ch[0]["lipschitz"] if ch else 1.0),
                            sign_class="conservative", preserve=("reflection", "zero_set"))
            elif op == "scale_point":
                fac = max(1.0 / float(s) for s in params)
                base.update(semantics=SEM_ZERO_SET_IMPLICIT, distance="approximate",
                            zero_set="exact", error_bound=(ch[0]["error_bound"] if ch else 0.0),
                            error_class=(ch[0]["error_class"] if ch else "zero_set_exact"),
                            lipschitz=float((ch[0]["lipschitz"] if ch else 1.0) * fac),
                            lipschitz_class="conservative", sign_class="conservative",
                            preserve=("zero_set", "nonuniform_scale_metric_warning"))
            elif op == "repeat_point":
                base.update(semantics=(ch[0]["semantics"] if ch else SEM_APPROXIMATE_FIELD),
                            distance=(ch[0]["distance"] if ch else "approximate"),
                            zero_set=(ch[0]["zero_set"] if ch else "exact"),
                            error_bound=(ch[0]["error_bound"] if ch else 0.0),
                            error_class=(ch[0]["error_class"] if ch else "exact"),
                            lipschitz=(ch[0]["lipschitz"] if ch else 1.0),
                            preserve=("periodic_repetition", "zero_set"),
                            value_bound=(ch[0]["value_bound"] if ch else 2.0))
            elif op == "warp_twist":
                c1, c2, c3, c5, tap = params
                zmax = val_half
                dtheta = abs(c1) + 2 * abs(c2) * zmax + 3 * abs(c3) * zmax ** 2 + 5 * abs(c5) * zmax ** 4
                lip = float((ch[0]["lipschitz"] if ch else 1.0) *
                            max(1.0, 1.0 + abs(dtheta) * 2 * val_half) *
                            max(1.0, abs(1.0 + tap * val_half) / max(1.0 - abs(tap) * val_half, 0.05)))
                base.update(semantics=SEM_ZERO_SET_IMPLICIT, distance="approximate",
                            zero_set="exact", error_bound=(ch[0]["error_bound"] if ch else 0.0),
                            error_class=(ch[0]["error_class"] if ch else "zero_set_exact"),
                            lipschitz=lip, lipschitz_class="conservative",
                            sign_class="conservative", preserve=("warp_zero_set",),
                            value_bound=(ch[0]["value_bound"] if ch else 2.0))
            else:
                if op in ("vadd", "vsub", "vmul"):
                    eb = (ch[0]["error_bound"] + ch[1]["error_bound"]) if len(ch) == 2 else 0.0
                    base.update(semantics=SEM_APPROXIMATE_FIELD, distance="none",
                                zero_set="none", error_bound=float(eb),
                                error_class="conservative", sign_class="none",
                                lipschitz=2.0, gradient=True)
                elif op == "gradient":
                    base.update(semantics=SEM_APPROXIMATE_FIELD, distance="none",
                                zero_set="none", error_class=(ch[0]["error_class"] if ch else "exact"),
                                error_bound=float(ch[0]["error_bound"] if ch else 0.0),
                                sign_class="none", gradient=False)
                else:
                    base.update(semantics=SEM_APPROXIMATE_FIELD, distance="none",
                                zero_set="none", error_class="conservative",
                                sign_class="none", gradient=True)
        elif op in _EXACT_SDF_PRIMS:
            base.update(semantics=SEM_EXACT_SDF, distance="exact", zero_set="exact",
                        error_class="exact", error_bound=0.0, lipschitz=1.0,
                        lipschitz_class="exact", sign_class="exact", value_bound=2.0,
                        preserve=("exact_distance", "zero_set", "sign"))
        elif op in _ZERO_SET_PRIMS:
            base.update(semantics=SEM_ZERO_SET_IMPLICIT, distance="approximate",
                        zero_set="exact", error_class="zero_set_exact", error_bound=0.0,
                        lipschitz=1.0, lipschitz_class="conservative", sign_class="conservative",
                        value_bound=2.0, preserve=("zero_set", "sign",
                                                   "distance_metric_not_exact"))
        elif op in _CONSERVATIVE_PRIMS:
            base.update(semantics=SEM_CONSERVATIVE_SDF, distance="conservative",
                        zero_set="exact", error_class="conservative", error_bound=0.0,
                        lipschitz=2.0, lipschitz_class="conservative", sign_class="exact",
                        value_bound=2.0, preserve=("zero_set", "sign"))
        elif op == "const":
            base.update(semantics=SEM_APPROXIMATE_FIELD, distance="none", zero_set="none",
                        error_class="exact", value_bound=abs(float(params[0])),
                        gradient=False, sign_class="exact")
        elif op in ("union", "intersect", "subtract"):
            exact_children = all(m["error_class"] in ("exact", "zero_set_exact") for m in ch)
            zero_exact = all(m["zero_set"] == "exact" for m in ch)
            base.update(semantics=(SEM_CONSERVATIVE_SDF if all(m["semantics"] == SEM_EXACT_SDF for m in ch)
                                   else SEM_APPROXIMATE_FIELD),
                        distance=("conservative" if all(m["distance"] == "exact" for m in ch) else "approximate"),
                        zero_set=("exact" if zero_exact else "empirical"),
                        error_bound=float(max(m["error_bound"] for m in ch)),
                        error_class=("empirical" if any(m["error_class"] in ("empirical", "unknown") for m in ch) else "conservative"),
                        lipschitz=float(max(m["lipschitz"] for m in ch)),
                        lipschitz_class=("exact" if all(m["lipschitz_class"] == "exact" for m in ch) else "conservative"),
                        sign_class=("exact" if zero_exact and exact_children else "conservative"),
                        value_bound=float(max(m["value_bound"] for m in ch)),
                        gradient=all(m["gradient"] for m in ch),
                        preserve=("csg_zero_set", "csg_sign"),
                        ray_step_safe=True)
        elif op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
            k = float(params[0])
            base.update(semantics=SEM_CONSERVATIVE_SDF, distance="conservative",
                        zero_set="implicit",
                        error_bound=float(max(m["error_bound"] for m in ch) + k * 0.25),
                        error_class=("empirical" if any(m["error_class"] in ("empirical", "unknown") for m in ch) else "conservative"),
                        lipschitz=float(max(m["lipschitz"] for m in ch)),
                        lipschitz_class=("exact" if all(m["lipschitz_class"] == "exact" for m in ch) else "conservative"),
                        sign_class="conservative",
                        value_bound=float(max(m["value_bound"] for m in ch) + 0.25),
                        gradient=True,
                        preserve=("smooth_surface", "lipschitz", "zero_set_blended_not_hard_csg"),
                        ray_step_safe=True)
        elif op in ("add", "sub", "residual"):
            if op == "residual" and params[0] == "mul":
                va = ch[0]["value_bound"]; vb = ch[1]["value_bound"]
                eb = float(va * ch[1]["error_bound"] + vb * ch[0]["error_bound"] +
                           ch[0]["error_bound"] * ch[1]["error_bound"])
                lip = float(ch[0]["lipschitz"] * vb + ch[1]["lipschitz"] * va)
                vbound = float(va * vb)
            else:
                eb = float(ch[0]["error_bound"] + ch[1]["error_bound"])
                lip = float(ch[0]["lipschitz"] + ch[1]["lipschitz"])
                vbound = float(ch[0]["value_bound"] + ch[1]["value_bound"])
            base.update(semantics=SEM_APPROXIMATE_FIELD,
                        distance=("conservative" if op == "sub" and all(m["distance"] == "exact" for m in ch)
                                  else "approximate"),
                        zero_set=("empirical" if op != "sub" else "empirical"),
                        error_bound=eb, error_class=("empirical" if any(m["error_class"] in ("empirical", "unknown") for m in ch) else "conservative"),
                        lipschitz=lip, lipschitz_class="conservative",
                        sign_class="empirical", value_bound=vbound, gradient=True,
                        preserve=("algebraic_composition",))
        elif op in ("mul", "div"):
            va = ch[0]["value_bound"]; vb = ch[1]["value_bound"]
            if op == "mul":
                eb = float(va * ch[1]["error_bound"] + vb * ch[0]["error_bound"] +
                           ch[0]["error_bound"] * ch[1]["error_bound"])
                lip = float(ch[0]["lipschitz"] * vb + ch[1]["lipschitz"] * va)
                vbound = float(va * vb)
            else:
                den = max(vb - ch[1]["error_bound"], 1e-6)
                eb = float((ch[0]["error_bound"] + abs(ch[0]["value_bound"] / den) * ch[1]["error_bound"]) / den)
                lip = float((ch[0]["lipschitz"] + abs(ch[0]["value_bound"] / den) * ch[1]["lipschitz"]) / den)
                vbound = float(va / den)
            base.update(semantics=SEM_APPROXIMATE_FIELD, distance="approximate",
                        zero_set="empirical", error_bound=eb,
                        error_class=("empirical" if any(m["error_class"] in ("empirical", "unknown") for m in ch) else "conservative"),
                        lipschitz=lip, lipschitz_class="conservative", sign_class="empirical",
                        value_bound=vbound, gradient=True)
        elif op in ("neg", "abs", "sqrt", "exp", "tanh", "min", "max", "clamp", "offset", "scale_bias", "sign"):
            a0 = ch[0]
            if op == "neg":
                base.update(error_bound=a0["error_bound"], error_class=a0["error_class"],
                            lipschitz=a0["lipschitz"], value_bound=a0["value_bound"], sign_class="empirical")
            elif op == "abs":
                base.update(error_bound=a0["error_bound"], error_class=a0["error_class"],
                            lipschitz=a0["lipschitz"], value_bound=a0["value_bound"], sign_class="empirical")
            elif op == "sqrt":
                base.update(error_bound=a0["error_bound"], error_class="conservative",
                            lipschitz=a0["lipschitz"], value_bound=math.sqrt(max(a0["value_bound"], 0.0)),
                            sign_class="empirical", gradient=False,
                            preserve=("nonnegative_domain_required",))
            elif op == "exp":
                eb = float(math.exp(min(a0["value_bound"], 20.0)) * a0["error_bound"])
                base.update(error_bound=eb, error_class="conservative",
                            lipschitz=float(math.exp(min(a0["value_bound"], 20.0)) * a0["lipschitz"]),
                            value_bound=float(math.exp(min(a0["value_bound"], 20.0))),
                            sign_class="empirical")
            elif op == "tanh":
                base.update(error_bound=a0["error_bound"], error_class="conservative",
                            lipschitz=a0["lipschitz"], value_bound=1.0, sign_class="empirical")
            elif op in ("min", "max"):
                b = ch[1]
                base.update(error_bound=max(a0["error_bound"], b["error_bound"]),
                            error_class="conservative",
                            lipschitz=max(a0["lipschitz"], b["lipschitz"]),
                            value_bound=max(a0["value_bound"], b["value_bound"]),
                            sign_class="empirical")
            elif op == "clamp":
                lo, hi = params
                base.update(error_bound=a0["error_bound"], error_class=a0["error_class"],
                            lipschitz=a0["lipschitz"], value_bound=max(abs(lo), abs(hi)),
                            sign_class="empirical", gradient=False)
            elif op == "offset":
                d = float(params[0])
                base.update(error_bound=a0["error_bound"], error_class=a0["error_class"],
                            lipschitz=a0["lipschitz"],
                            value_bound=float(a0["value_bound"] + abs(d)), sign_class="empirical")
            elif op == "scale_bias":
                sc, bi = params
                base.update(error_bound=float(abs(sc) * a0["error_bound"]),
                            error_class="conservative",
                            lipschitz=float(abs(sc) * a0["lipschitz"]),
                            value_bound=float(abs(sc) * a0["value_bound"] + abs(bi)),
                            sign_class="empirical")
            else:  # sign
                base.update(error_bound=0.0, error_class="empirical",
                            lipschitz=0.0, value_bound=1.0, sign_class="empirical", gradient=False)
            base.setdefault("semantics", SEM_APPROXIMATE_FIELD)
            base.setdefault("distance", "approximate")
            base.setdefault("zero_set", "empirical")
            base.setdefault("preserve", ("scalar_arithmetic",))
            if any(m.get("error_class") in ("empirical", "unknown") for m in ch):
                base["error_class"] = "empirical"
        elif op == "poly":
            terms = params[0]
            H = val_half
            eb = float(sum(abs(c) * (H ** (i + j + k)) for i, j, k, c in terms))
            # conservative derivative bound on [-H,H]^3
            gx = sum(abs(c) * i * (H ** max(i - 1, 0)) * (H ** (j + k)) for i, j, k, c in terms if i > 0)
            gy = sum(abs(c) * j * (H ** max(j - 1, 0)) * (H ** (i + k)) for i, j, k, c in terms if j > 0)
            gz = sum(abs(c) * k * (H ** max(k - 1, 0)) * (H ** (i + j)) for i, j, k, c in terms if k > 0)
            lip = float(math.sqrt(gx * gx + gy * gy + gz * gz))
            base.update(semantics=SEM_APPROXIMATE_FIELD, distance="approximate",
                        zero_set="empirical", error_bound=0.0, error_class="empirical",
                        lipschitz=max(lip, 1e-9), lipschitz_class="conservative",
                        sign_class="empirical", value_bound=eb, gradient=True,
                        preserve=("polynomial_local_model",))
        elif op in ("repeat_union", "symmetry_union"):
            m = ch[0]
            if op == "repeat_union":
                base.update(semantics=m["semantics"], distance=m["distance"],
                            zero_set=m["zero_set"], error_bound=m["error_bound"],
                            error_class=m["error_class"], lipschitz=m["lipschitz"],
                            lipschitz_class=m["lipschitz_class"], sign_class=m["sign_class"],
                            value_bound=m["value_bound"], gradient=m["gradient"],
                            preserve=("finite_repeated_union", "zero_set", "distance"),
                            ray_step_safe=m["ray_step_safe"])
            else:
                base.update(semantics=SEM_CONSERVATIVE_SDF, distance="conservative",
                            zero_set="exact", error_bound=m["error_bound"],
                            error_class=m["error_class"], lipschitz=m["lipschitz"],
                            lipschitz_class="conservative", sign_class="conservative",
                            value_bound=m["value_bound"], gradient=m["gradient"],
                            preserve=("symmetry_union", "zero_set"), ray_step_safe=True)
        elif op in ("rbf_field", "grid_sampled", "wavelet_field", "symbol_field",
                    "tensor_field", "region_field"):
            db = self.data[params[0]]
            dm = db.meta
            eb = float(dm.get("error_bound", 0.0))
            lip = float(dm.get("lipschitz", 2.0))
            vb = float(dm.get("value_bound", 2.0))
            lods = int(dm.get("lods", 1))
            qb = float(dm.get("quant_bound", 0.0))
            if op == "rbf_field":
                base.update(semantics=SEM_APPROXIMATE_FIELD, distance="approximate",
                            zero_set="empirical", error_bound=eb,
                            error_class=dm.get("error_class", "empirical"),
                            lipschitz=lip, lipschitz_class="conservative",
                            sign_class="empirical", value_bound=vb, gradient=True,
                            lods=lods, precision=dm.get("precision", "fp32"),
                            preserve=("radial_basis_approximation",))
            elif op == "region_field":
                base.update(semantics=SEM_APPROXIMATE_FIELD, distance="approximate",
                            zero_set="empirical", error_bound=eb,
                            error_class=dm.get("error_class", "empirical"),
                            lipschitz=lip, lipschitz_class="conservative",
                            sign_class="empirical", value_bound=vb, gradient=True,
                            lods=lods, precision=dm.get("precision", "mixed"),
                            preserve=("hierarchical_local_polynomial", "lod_levels"))
            else:
                base.update(semantics=SEM_SAMPLED_FIELD, distance="approximate",
                            zero_set="empirical", error_bound=eb,
                            error_class=dm.get("error_class", "empirical"),
                            lipschitz=lip, lipschitz_class="conservative",
                            sign_class="empirical", value_bound=vb, gradient=(op == "grid_sampled"),
                            lods=lods, precision=dm.get("precision", "fp32"),
                            preserve=("sampled_interpolation",))
            base["quant_bound"] = qb
        if op not in ("rbf_field", "grid_sampled", "wavelet_field", "symbol_field",
                      "tensor_field", "region_field") and ch:
            base["lods"] = int(max(m.get("lods", 1) for m in ch))
        if ov:
            for k, v in ov.items():
                if k in ("preserve", "target_hints") and isinstance(v, (list, tuple)):
                    v = tuple(v)
                base[k] = _canon_obj(v)
        # clamp nonnegative error/lipschitz/value bound, enforce class consistency
        base["error_bound"] = float(max(0.0, float(base.get("error_bound", 0.0))))
        base["lipschitz"] = float(max(0.0, float(base.get("lipschitz", 1.0))))
        base["value_bound"] = float(max(0.0, float(base.get("value_bound", 2.0))))
        if base["error_class"] == "exact" and base["error_bound"] > 0:
            base["error_class"] = "conservative"
        if not base.get("ray_step_safe", True):
            pass
        # any non-exact/unknown semantic can still be ray stepped conservatively if
        # Lipschitz bound and a positive safety margin are declared; flag only
        # explicit unknown semantics.
        if base["error_class"] == "unknown" or base["lipschitz_class"] == "unknown":
            base["ray_step_safe"] = False
        return base

    # -- validation -------------------------------------------------------
    def validate(self, bounds: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        b = {"max_nodes": 200000, "max_depth": 4096, "max_bytes": 200_000_000}
        if bounds:
            b.update(bounds)
        errors: List[str] = []
        warnings: List[str] = []
        if len(self.nodes) > b["max_nodes"]:
            errors.append("module exceeds max_nodes")
        seen_data = set()
        depths: List[int] = []
        for i, nd in enumerate(self.nodes):
            if nd.op not in OPS:
                errors.append(f"node {i}: unknown op {nd.op}")
                continue
            out_k, in_k = OPS[nd.op]
            if nd.kind != out_k:
                errors.append(f"node {i}: kind mismatch")
            if len(nd.args) != len(in_k):
                errors.append(f"node {i}: arity mismatch")
            for a, want in zip(nd.args, in_k):
                if not (0 <= a < i):
                    errors.append(f"node {i}: non-topological/cycle arg {a}")
                elif self.nodes[a].kind != want:
                    errors.append(f"node {i}: arg {a} kind mismatch")
            try:
                cp = canonical_params(nd.op, nd.params)
                if cp != nd.params:
                    errors.append(f"node {i}: params not canonical")
            except Exception as exc:
                errors.append(f"node {i}: invalid params: {exc}")
            if nd.op in ("rbf_field", "grid_sampled", "wavelet_field", "symbol_field",
                         "tensor_field", "region_field"):
                did = nd.params[0]
                if did not in self.data:
                    errors.append(f"node {i}: missing data {did}")
                seen_data.add(did)
                # validate required data array fields
                errs = self._validate_data_node(nd.op, self.data.get(did))
                errors.extend(f"node {i}: {e}" for e in errs)
            d = 0 if not nd.args else 1 + max(depths[a] for a in nd.args if 0 <= a < len(depths))
            if d > b["max_depth"]:
                errors.append(f"node {i}: depth limit exceeded")
            depths.append(d)
            if not isinstance(nd.meta, dict):
                errors.append(f"node {i}: meta not dict")
            else:
                for mk in ("semantics", "distance", "zero_set", "error_bound", "error_class",
                           "lipschitz", "lipschitz_class", "gradient", "sign_class",
                           "value_bound", "precision", "lods", "provenance", "preserve"):
                    if mk not in nd.meta:
                        errors.append(f"node {i}: missing metadata {mk}")
                if nd.meta.get("semantics") not in SEMANTICS:
                    errors.append(f"node {i}: unknown semantics metadata")
                if nd.meta.get("error_class") not in ERROR_CLASSES:
                    errors.append(f"node {i}: unknown error_class metadata")
                for fld in ("error_bound", "lipschitz", "value_bound"):
                    v = nd.meta.get(fld)
                    if not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0:
                        errors.append(f"node {i}: invalid {fld}")
        if not self.roots:
            errors.append("module has no roots")
        for name, rid in self.roots.items():
            if not (0 <= rid < len(self.nodes)):
                errors.append(f"root {name}: invalid node id")
            elif self.nodes[rid].kind != SCALAR:
                errors.append(f"root {name}: must be scalar field")
        # unknown semantics warning
        for i, nd in enumerate(self.nodes):
            if nd.meta.get("error_class") == "unknown":
                warnings.append(f"node {i}: unknown error bound")
        try:
            raw = serialize_module(self)
            if len(raw) > b["max_bytes"]:
                errors.append("module serialized size exceeds max_bytes")
        except Exception as exc:
            errors.append(f"serialization failed: {exc}")
        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "node_count": len(self.nodes),
            "data_count": len(self.data),
            "reachable_nodes": len(self.reachable()) if self.roots and not errors else 0,
            "stats": self.stats(),
        }

    @staticmethod
    def _validate_data_node(op: str, db: Optional[DataBlock]) -> List[str]:
        if db is None:
            return ["missing data"]
        errs = []
        a = db.arrays
        def need(key, ndim=None, shape0=None):
            if key not in a:
                errs.append(f"data missing {key}")
                return
            arr = a[key]
            if ndim is not None and arr.ndim != ndim:
                errs.append(f"data {key} rank {arr.ndim} != {ndim}")
            if shape0 is not None and arr.shape[0] != shape0:
                errs.append(f"data {key} first dim mismatch")
            if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
                errs.append(f"data {key} non-finite")
        if op == "rbf_field":
            need("centers", 2); need("weights", 1)
            if "centers" in a and a["centers"].shape[1] != 3:
                errs.append("rbf centers must be (N,3)")
            if "centers" in a and "weights" in a and a["weights"].shape[0] != a["centers"].shape[0]:
                errs.append("rbf weights/centers length mismatch")
            eps = db.meta.get("epsilon", 1.0)
            if not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or float(eps) <= 0:
                errs.append("rbf epsilon invalid")
        elif op in ("grid_sampled", "wavelet_field", "symbol_field", "tensor_field"):
            need("gmin", 1); need("gmax", 1)
            if "gmin" in a and a["gmin"].shape[0] != 3:
                errs.append("gmin must be 3")
            if "gmax" in a and a["gmax"].shape[0] != 3:
                errs.append("gmax must be 3")
            if op == "grid_sampled":
                need("grid", 3)
                if "grid" in a and len(a["grid"].shape) == 3 and min(a["grid"].shape) < 2:
                    errs.append("grid dim < 2")
            if op == "wavelet_field":
                need("coeffs", 1); need("indices", 1)
                if "coeffs" in a and "indices" in a and a["coeffs"].shape[0] != a["indices"].shape[0]:
                    errs.append("wavelet coeffs/indices length mismatch")
                sh = db.meta.get("shape")
                if not isinstance(sh, (list, tuple)) or len(sh) != 3 or len(set(int(v) for v in sh)) != 1:
                    errs.append("wavelet shape meta must be cubic list of 3 ints")
            if op == "symbol_field":
                need("dictionary", 2); need("block_ids", 3)
                if "dictionary" in a and "block_ids" in a:
                    bdim = int(round(a["dictionary"].shape[1] ** (1.0 / 3.0)))
                    if bdim < 1 or bdim ** 3 != a["dictionary"].shape[1]:
                        errs.append("symbol dictionary block size not cubic")
                    if len(set(a["block_ids"].shape)) != 1:
                        errs.append("symbol block_ids must be cubic")
            if op == "tensor_field":
                need("cores", 1)
                for k in ("shape", "ranks", "core_offsets"):
                    if k not in db.meta:
                        errs.append(f"tensor meta missing {k}")
                if all(k in db.meta for k in ("shape", "ranks", "core_offsets")):
                    sh = db.meta["shape"]; rk = db.meta["ranks"]; of = db.meta["core_offsets"]
                    if len(sh) != 3 or len(rk) != 4 or len(of) != 4:
                        errs.append("tensor shapes/ranks/offsets invalid")
                    elif "cores" in a:
                        exp = sum(rk[i] * int(sh[i]) * rk[i + 1] for i in range(3))
                        if a["cores"].size != exp or int(of[-1]) != int(a["cores"].size):
                            errs.append("tensor core offsets/size mismatch")
        elif op == "region_field":
            for k in ("center", "half", "parent", "children", "depth", "basis", "coeff", "bits", "step"):
                need(k)
            if "center" in a and "half" in a:
                n = a["center"].shape[0]
                if a["center"].ndim != 2 or a["center"].shape[1] != 3:
                    errs.append("center must be (N,3)")
                if a["half"].shape != (n, 3):
                    errs.append("half shape mismatch")
                for k in ("parent", "children", "depth", "basis", "coeff", "bits", "step"):
                    if k in a and a[k].shape[0] != n:
                        errs.append(f"{k} length mismatch")
                if "children" in a and (a["children"].ndim != 2 or a["children"].shape[1] != 8):
                    errs.append("children must be (N,8)")
                if "coeff" in a and (a["coeff"].ndim != 2 or a["coeff"].shape[1] < 10):
                    errs.append("coeff must be (N,>=10)")
                if "parent" in a and n and int(a["parent"][0]) != -1:
                    errs.append("region root must have parent -1")
                # acyclicity / index checks
                if "children" in a:
                    for v in a["children"].ravel():
                        if v != -1 and not (0 <= int(v) < n):
                            errs.append("region child id out of range")
                            break
                if "parent" in a:
                    for j, p in enumerate(a["parent"]):
                        if j == 0:
                            continue
                        if not (0 <= int(p) < n):
                            errs.append("region parent id out of range")
                            break
        return errs

    def stats(self) -> Dict[str, Any]:
        reach = self.reachable() if self.roots else set(range(len(self.nodes)))
        ops: Dict[str, int] = {}
        sem: Dict[str, int] = {}
        for i in reach:
            nd = self.nodes[i]
            ops[nd.op] = ops.get(nd.op, 0) + 1
            sem[nd.meta["semantics"]] = sem.get(nd.meta["semantics"], 0) + 1
        return {
            "total_nodes": len(self.nodes),
            "reachable_nodes": len(reach),
            "dead_nodes": len(self.nodes) - len(reach),
            "data_blocks": len(self.data),
            "data_bytes": int(sum(d.nbytes() for d in self.data.values())),
            "op_histogram": dict(sorted(ops.items())),
            "semantics_histogram": dict(sorted(sem.items())),
            "source_family": self.source_family,
            "roots": dict(sorted(self.roots.items())),
        }

    # -- canonical serialization -----------------------------------------
    def canonical_json(self) -> Dict[str, Any]:
        # Preserve all module nodes (including currently dead nodes) so that a
        # naive baseline emit has measurable dead-code size and DCE is testable.
        ordered = list(range(len(self.nodes)))
        remap = {old: i for i, old in enumerate(ordered)}
        nodes_out = []
        for old in ordered:
            n = self.nodes[old]
            nodes_out.append({
                "id": remap[old],
                "op": n.op,
                "kind": n.kind,
                "args": [remap[a] for a in n.args],
                "params": _canon_obj(n.params),
                "meta": _canon_obj(n.meta),
            })
        roots_out = {k: remap[v] for k, v in sorted(self.roots.items()) if v in remap}
        used_data = sorted({n.params[0] for old in ordered for n in [self.nodes[old]]
                            if n.op in ("rbf_field", "grid_sampled", "wavelet_field",
                                        "symbol_field", "tensor_field", "region_field")})
        data_out = {}
        for did in used_data:
            db = self.data[did]
            data_out[did] = {"meta": _canon_obj(db.meta),
                             "arrays": {k: {"dtype": str(v.dtype), "shape": list(v.shape)}
                                        for k, v in sorted(db.arrays.items())}}
        return {
            "schema": self.schema,
            "name": self.name,
            "intern": bool(self.intern),
            "source_family": self.source_family,
            "domain": {"min": self.domain_min, "max": self.domain_max},
            "roots": roots_out,
            "nodes": nodes_out,
            "data": data_out,
            "notes": _canon_obj(self.notes),
        }

    def structural_hash(self) -> str:
        return hashlib.sha256(serialize_module(self)).hexdigest()


@dataclass
class Node:
    id: int
    op: str
    args: Tuple[int, ...]
    params: Tuple[Any, ...]
    kind: str
    meta: Dict[str, Any]
    digest: str


def serialize_module(mod: Module, include_private: bool = False) -> bytes:
    """Deterministic binary USIR1 payload: canonical JSON header + array blobs + CRC32."""
    doc = mod.canonical_json()
    used_data = sorted(doc["data"].keys())
    # encode arrays in canonical sorted order, raw little-endian bytes
    blobs = []
    for did in used_data:
        db = mod.data[did]
        for k in sorted(db.arrays.keys()):
            a = np.ascontiguousarray(db.arrays[k])
            # canonical little-endian dtype normalization
            if a.dtype.byteorder == ">":
                a = a.byteswap().newbyteorder("<")
            elif a.dtype.byteorder == "=" and struct.pack("<I", 1) != struct.pack(">I", 1):
                a = a.astype(a.dtype.newbyteorder("<"))
            blobs.append((did, k, str(a.dtype), list(a.shape), a.tobytes()))
    header = {"doc": doc, "blobs": [
        {"data_id": did, "key": k, "dtype": dt, "shape": sh, "nbytes": len(raw)}
        for did, k, dt, sh, raw in blobs
    ]}
    hb = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    body = bytearray()
    body += MAGIC
    body += struct.pack("<BBI", 1, 0, len(hb))
    body += hb
    for _, _, _, _, raw in blobs:
        # align to 8 bytes with deterministic zeros
        while len(body) % 8:
            body.append(0)
        body += raw
    crc = zlib.crc32(bytes(body)) & 0xFFFFFFFF
    return bytes(body) + struct.pack("<I", crc)


def deserialize_module(data: bytes) -> Module:
    if len(data) < 18 or data[:5] != MAGIC:
        raise ValueError("bad USIR magic")
    stored_crc = struct.unpack_from("<I", data, len(data) - 4)[0]
    if (zlib.crc32(data[:-4]) & 0xFFFFFFFF) != stored_crc:
        raise ValueError("USIR CRC32 mismatch")
    ver, flags, hlen = struct.unpack_from("<BBI", data, 5)
    if ver != 1:
        raise ValueError("unsupported USIR version")
    if 11 + hlen > len(data) - 4:
        raise ValueError("truncated USIR header")
    try:
        header = json.loads(data[11:11 + hlen].decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid USIR header JSON: {exc}")
    doc = header["doc"]
    if doc.get("schema") != SCHEMA:
        raise ValueError("unsupported USIR schema")
    off = 11 + hlen
    arrays_by_data: Dict[str, Dict[str, np.ndarray]] = {}
    for b in header["blobs"]:
        while off % 8:
            if data[off] != 0:
                raise ValueError("non-zero alignment padding")
            off += 1
        n = int(b["nbytes"])
        if off + n > len(data) - 4:
            raise ValueError("truncated USIR blob")
        raw = data[off:off + n]; off += n
        dt = np.dtype(b["dtype"])
        if dt.byteorder == ">":
            dt = dt.newbyteorder("<")
        arr = np.frombuffer(raw, dtype=dt).copy().reshape(tuple(b["shape"]))
        arrays_by_data.setdefault(b["data_id"], {})[b["key"]] = arr
    if off != len(data) - 4:
        # allow trailing zeros only if alignment? No trailing bytes accepted.
        raise ValueError("trailing bytes in USIR payload")
    dom = doc["domain"]
    mod = Module(source_family=doc.get("source_family", "unknown"), name=doc.get("name", "module"),
                 domain_min=dom["min"], domain_max=dom["max"], intern=bool(doc.get("intern", True)))
    for did in sorted(doc["data"].keys()):
        arrays = arrays_by_data.get(did, {})
        # verify declared arrays present with exact shape/dtype
        decl = doc["data"][did]
        for key, spec in decl["arrays"].items():
            if key not in arrays:
                raise ValueError(f"missing USIR data array {key}")
            if list(arrays[key].shape) != spec["shape"]:
                raise ValueError(f"USIR data shape mismatch for {key}")
        if len(arrays) != len(decl["arrays"]):
            raise ValueError("extra USIR data array")
        mod.add_data(arrays, decl.get("meta", {}))
    # nodes are already topologically ordered; remap identity
    for nd in doc["nodes"]:
        op = nd["op"]
        args = tuple(int(a) for a in nd["args"])
        meta_ov = dict(nd.get("meta", {}))
        params = nd["params"]
        # canonical_json converts tuples to tuples automatically via json list; add() canonicalizes
        # preserve original meta overrides only for fields not inferred identically?
        # We re-add with meta overrides for all fields so deserialized metadata is exact.
        full_meta_ov = dict(meta_ov)
        nid = mod.add(op, args, tuple(params), meta_override=full_meta_ov)
        if nid != nd["id"]:
            raise ValueError("USIR node order/non-canonical after deserialization")
    for name, rid in doc["roots"].items():
        mod.set_root(name, int(rid))
    mod.notes = dict(doc.get("notes", {}))
    v = mod.validate()
    if not v["valid"]:
        raise ValueError("deserialized USIR invalid: " + "; ".join(v["errors"][:5]))
    return mod


# ---------------------------------------------------------------------------
# Small convenience constructors used by frontends/tests
# ---------------------------------------------------------------------------
def field_module(source_family: str, name: str = "module", **kwargs) -> Tuple[Module, int]:
    m = Module(source_family=source_family, name=name, **kwargs)
    c = m.add("coord")
    return m, c


def mix_meta(meta: Dict[str, Any], **upd) -> Dict[str, Any]:
    out = dict(meta)
    out.update(upd)
    return out


if __name__ == "__main__":
    m = Module("test")
    c = m.add("coord")
    s = m.add("sphere", (c,), (0.4,))
    m.set_root("field", s)
    v = m.validate()
    raw = serialize_module(m)
    m2 = deserialize_module(raw)
    print("valid", v["valid"], "hash", m.structural_hash()[:12], "bytes", len(raw), "roundtrip", m2.structural_hash() == m.structural_hash())
    print(m.nodes[s].meta)
