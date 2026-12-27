"""Typed, hash-consed SDF-IR prototype (research prototype for the MVC report).

This module is intentionally small and self-contained.  It defines an immutable
typed DAG of field/vector nodes, deterministic structural hashing / hash-consing,
canonical serialization and a validation pass.  Optimization passes live in
passes.py, lowering/evaluation in lower.py and the rabbit-like model/pipeline
driver in model.py / run_prototype.py.

Scope: offline Python/NumPy compiler prototype, not integrated with the C++
runtime or .sdfc v1.6 format.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

SCALAR = "scalar"
VEC3 = "vec3"

SCHEMA = "sdf-ir-prototype/1"


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def canon_params(p):
    """Canonical immutable parameter representation (tuples, normalized floats)."""
    if isinstance(p, (list, tuple)):
        return tuple(canon_params(x) for x in p)
    if isinstance(p, bool):
        return int(p)
    if isinstance(p, int):
        return int(p)
    if isinstance(p, float):
        if p == 0.0:
            return 0.0
        return float(p)
    return p


def _float_tuple(t, n=None) -> bool:
    if not isinstance(t, tuple):
        return False
    if n is not None and len(t) != n:
        return False
    return all(_is_num(x) for x in t)


# op -> (output type, input argument types)
OPS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    # Coordinates and vector arithmetic
    "coord": (VEC3, ()),
    "const": (SCALAR, ()),
    "vconst": (VEC3, ()),
    "vec3": (VEC3, (SCALAR, SCALAR, SCALAR)),
    "vadd": (VEC3, (VEC3, VEC3)),
    "vsub": (VEC3, (VEC3, VEC3)),
    "vmul": (VEC3, (VEC3, VEC3)),
    "vscale": (VEC3, (VEC3, SCALAR)),
    "vdot": (SCALAR, (VEC3, VEC3)),
    "vlen": (SCALAR, (VEC3,)),
    "vcomp": (SCALAR, (VEC3,)),
    # Space / transform nodes (inverse object transforms)
    "translate": (VEC3, (VEC3,)),
    "rotate_y": (VEC3, (VEC3,)),
    "scale_point": (VEC3, (VEC3,)),
    "fold_x": (VEC3, (VEC3,)),
    "repeat": (VEC3, (VEC3,)),
    # Analytical SDF primitives (Vec3 -> Scalar)
    "sphere": (SCALAR, (VEC3,)),
    "ellipsoid": (SCALAR, (VEC3,)),
    "capsule": (SCALAR, (VEC3,)),
    "plane": (SCALAR, (VEC3,)),
    # Scalar arithmetic / elementary operations
    "add": (SCALAR, (SCALAR, SCALAR)),
    "sub": (SCALAR, (SCALAR, SCALAR)),
    "mul": (SCALAR, (SCALAR, SCALAR)),
    "div": (SCALAR, (SCALAR, SCALAR)),
    "neg": (SCALAR, (SCALAR,)),
    "abs": (SCALAR, (SCALAR,)),
    "min": (SCALAR, (SCALAR, SCALAR)),
    "max": (SCALAR, (SCALAR, SCALAR)),
    "lt": (SCALAR, (SCALAR, SCALAR)),
    "clamp": (SCALAR, (SCALAR,)),
    "sign": (SCALAR, (SCALAR,)),
    "sqrt": (SCALAR, (SCALAR,)),
    "offset": (SCALAR, (SCALAR,)),
    # CSG / smooth CSG / hybrid residual / polynomial / derivative nodes
    "union": (SCALAR, (SCALAR, SCALAR)),
    "intersect": (SCALAR, (SCALAR, SCALAR)),
    "subtract": (SCALAR, (SCALAR, SCALAR)),
    "smooth_union": (SCALAR, (SCALAR, SCALAR)),
    "smooth_intersect": (SCALAR, (SCALAR, SCALAR)),
    "smooth_subtract": (SCALAR, (SCALAR, SCALAR)),
    "residual": (SCALAR, (SCALAR, SCALAR)),
    "poly": (SCALAR, (VEC3,)),
    "gradient": (VEC3, (SCALAR,)),
}

OPCODES: Dict[str, int] = {op: i for i, op in enumerate(sorted(OPS))}


def validate_params(op: str, params) -> List[str]:
    errs: List[str] = []
    if not isinstance(params, tuple):
        return [f"{op}: params must be a tuple"]

    def need(cond: bool, msg: str):
        if not cond:
            errs.append(f"{op}: {msg}")

    if op == "const":
        need(len(params) == 1 and _is_num(params[0]), "const expects (value)")
    elif op == "vconst":
        need(_float_tuple(params, 3), "vconst expects (x,y,z)")
    elif op == "coord" or op in ("fold_x",):
        need(len(params) == 0, "expects no params")
    elif op in ("vadd", "vsub", "vmul", "vscale", "vdot", "vlen", "vec3", "union", "intersect",
                "subtract", "add", "sub", "mul", "div", "min", "max", "lt", "abs", "neg"):
        need(len(params) == 0, "expects no params")
    elif op == "vcomp":
        need(len(params) == 1 and isinstance(params[0], int) and params[0] in (0, 1, 2),
             "vcomp expects axis in {0,1,2}")
    elif op == "translate":
        need(_float_tuple(params, 3), "translate expects offset (x,y,z)")
    elif op == "rotate_y":
        need(len(params) == 1 and _is_num(params[0]), "rotate_y expects (angle)")
    elif op == "scale_point":
        need(_float_tuple(params, 3) and all(x > 0 for x in params),
             "scale_point expects positive (sx,sy,sz)")
    elif op == "repeat":
        need(_float_tuple(params, 3) and all(x > 0 for x in params),
             "repeat expects positive period (px,py,pz)")
    elif op == "sphere":
        need(len(params) == 2 and _float_tuple(params[0], 3) and _is_num(params[1])
             and params[1] > 0, "sphere expects (center, radius>0)")
    elif op == "ellipsoid":
        need(len(params) == 2 and _float_tuple(params[0], 3)
             and _float_tuple(params[1], 3) and all(x > 0 for x in params[1]),
             "ellipsoid expects (center, radii>0)")
    elif op == "capsule":
        need(len(params) == 3 and _float_tuple(params[0], 3) and _float_tuple(params[1], 3)
             and _is_num(params[2]) and params[2] > 0,
             "capsule expects (a, b, radius>0)")
    elif op == "plane":
        need(len(params) == 2 and _float_tuple(params[0], 3) and _is_num(params[1])
             and abs(sum(x * x for x in params[0]) - 1.0) < 1e-6,
             "plane expects (unit normal, offset)")
    elif op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
        need(len(params) == 1 and _is_num(params[0]) and params[0] >= 0.0,
             "smooth CSG expects (k>=0)")
    elif op == "residual":
        need(len(params) == 1 and params[0] in ("add", "mul"),
             "residual expects mode in {'add','mul'}")
    elif op == "poly":
        ok = len(params) == 2 and _float_tuple(params[0], 3) and isinstance(params[1], tuple)
        if ok:
            for term in params[1]:
                if not (isinstance(term, tuple) and len(term) == 4
                        and all(isinstance(term[j], int) and term[j] >= 0 for j in range(3))
                        and _is_num(term[3])):
                    ok = False
                    break
        need(ok, "poly expects (center, terms=((i,j,k,c),...))")
    elif op in ("clamp",):
        need(len(params) == 2 and _is_num(params[0]) and _is_num(params[1])
             and params[0] <= params[1], "clamp expects (lo<=hi)")
    elif op == "offset":
        need(len(params) == 1 and _is_num(params[0]), "offset expects (c)")
    elif op == "sign" or op == "sqrt" or op == "gradient":
        need(len(params) == 0, "expects no params")
    else:
        errs.append(f"unknown op {op}")
    return errs


def node_metadata(op: str, params) -> Dict[str, str]:
    """Semantic classification metadata carried by every IR node."""
    approx_ops = {"smooth_union", "smooth_intersect", "smooth_subtract",
                  "ellipsoid", "poly", "residual"}
    subgrad_ops = {"union", "intersect", "subtract", "abs", "min", "max", "lt",
                   "clamp", "sign", "fold_x"}
    piecewise_ops = {"repeat"}
    validity = "approx" if op in approx_ops else "exact"
    if op in subgrad_ops:
        dclass = "subgradient"
    elif op in piecewise_ops:
        dclass = "piecewise"
    else:
        dclass = "analytic"
    return {"validity": validity, "derivative_class": dclass}


@dataclass(frozen=True)
class Node:
    id: int
    op: str
    args: Tuple[int, ...]
    params: tuple
    out_type: str
    validity: str
    deriv_class: str
    digest: str
    key: tuple


class Graph:
    """Immutable-style node store.  `intern=True` enables hash-consing."""

    def __init__(self, intern: bool = True):
        self.intern = bool(intern)
        self.nodes: List[Node] = []
        self.interner: Dict[tuple, int] = {}
        self.roots: Dict[str, int] = {}

    def add(self, op: str, args: Sequence[int] = (), params=()) -> int:
        if op not in OPS:
            raise ValueError(f"unknown op: {op}")
        out_type, in_types = OPS[op]
        if len(args) != len(in_types):
            raise TypeError(f"{op}: expected {len(in_types)} args, got {len(args)}")
        for i, (a, want) in enumerate(zip(args, in_types)):
            if not isinstance(a, int) or a < 0 or a >= len(self.nodes):
                raise ValueError(f"{op}: arg {i} invalid node id {a}")
            got = self.nodes[a].out_type
            if got != want:
                raise TypeError(f"{op}: arg {i} type {got}, expected {want}")
        params = canon_params(params)
        perrs = validate_params(op, params)
        if perrs:
            raise ValueError("; ".join(perrs))
        arg_digests = tuple(self.nodes[a].digest for a in args)
        key = (op, out_type, params, arg_digests)
        if self.intern and key in self.interner:
            return self.interner[key]
        payload = json.dumps([SCHEMA, op, out_type, params, arg_digests],
                             sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
        digest = hashlib.sha256(payload).hexdigest()
        meta = node_metadata(op, params)
        nid = len(self.nodes)
        node = Node(nid, op, tuple(args), params, out_type,
                    meta["validity"], meta["derivative_class"], digest, key)
        self.nodes.append(node)
        if self.intern:
            self.interner[key] = nid
        return nid

    def node(self, nid: int) -> Node:
        return self.nodes[nid]

    def reachable(self, root_ids: Iterable[int]) -> Set[int]:
        seen: Set[int] = set()
        stack = list(root_ids)
        while stack:
            nid = stack.pop()
            if nid in seen:
                continue
            if nid < 0 or nid >= len(self.nodes):
                raise ValueError(f"invalid root/node id {nid}")
            seen.add(nid)
            stack.extend(self.nodes[nid].args)
        return seen

    def reachable_from_roots(self) -> Set[int]:
        return self.reachable(self.roots.values())

    def all_ids(self) -> List[int]:
        return list(range(len(self.nodes)))

    def validate(self, require_no_gradient: bool = False) -> Dict:
        errors: List[str] = []
        types: Dict[str, int] = {}
        op_hist: Dict[str, int] = {}
        if not self.roots:
            errors.append("graph has no roots")
        for nid, node in enumerate(self.nodes):
            types[node.out_type] = types.get(node.out_type, 0) + 1
            op_hist[node.op] = op_hist.get(node.op, 0) + 1
            out_type, in_types = OPS.get(node.op, (None, None))
            if out_type is None:
                errors.append(f"node {nid}: unknown op {node.op}")
                continue
            if node.out_type != out_type:
                errors.append(f"node {nid}: output type mismatch")
            if len(node.args) != len(in_types):
                errors.append(f"node {nid}: arg arity mismatch")
            for a, want in zip(node.args, in_types):
                if a >= nid:
                    errors.append(f"node {nid}: arg {a} not topologically earlier")
                elif self.nodes[a].out_type != want:
                    errors.append(f"node {nid}: arg type mismatch")
            errors.extend(f"node {nid}: {e}" for e in validate_params(node.op, node.params))
            if require_no_gradient and node.op == "gradient":
                errors.append(f"node {nid}: unresolved gradient node after derivative compilation")
        for name, rid in self.roots.items():
            if rid < 0 or rid >= len(self.nodes):
                errors.append(f"root {name}: invalid id {rid}")
        reach = self.reachable_from_roots() if not errors else set()
        return {
            "ok": len(errors) == 0,
            "errors": errors,
            "nodeCount": len(self.nodes),
            "reachableNodeCount": len(reach),
            "typeCounts": types,
            "opHistogram": dict(sorted(op_hist.items())),
            "interned": self.intern,
            "uniqueDigests": len({n.digest for n in self.nodes}),
        }


def serialize_ir(graph: Graph, root_ids: Optional[Iterable[int]] = None,
                 include_dead: bool = True) -> bytes:
    """Deterministic compact JSON serialization of IR nodes (no structural digests)."""
    if root_ids is None:
        ids = set(range(len(graph.nodes))) if include_dead else graph.reachable_from_roots()
        roots = dict(graph.roots)
    else:
        ids = graph.reachable(root_ids)
        roots = {f"root{i}": rid for i, rid in enumerate(root_ids)}
    ordered = sorted(ids)
    remap = {old: new for new, old in enumerate(ordered)}
    nodes_out = []
    for old in ordered:
        n = graph.nodes[old]
        nodes_out.append({
            "op": n.op,
            "args": [remap[a] for a in n.args],
            "type": n.out_type,
            "params": n.params,
            "validity": n.validity,
            "deriv": n.deriv_class,
        })
    doc = {
        "schema": SCHEMA,
        "roots": {k: remap[v] for k, v in sorted(roots.items()) if v in remap},
        "nodes": nodes_out,
    }
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
