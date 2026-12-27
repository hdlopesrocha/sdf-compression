"""Typed, hash-consed, bounded executable SDF program DAG (MESP prototype).

Implements the Phase-1 MESP representation layer used by the reproducible prototype:
  * typed scalar/vec3 DAG nodes over primitives, CSG, polynomial and coordinate transforms;
  * deterministic hash-consing (structural interning) and bounded validation;
  * CPU vectorized value + analytic forward-mode gradient evaluation;
  * compact deterministic binary serialization/deserialization with CRC32 validation.

This is a standalone research prototype (NumPy only). It does not modify the C++/GPU
runtime or any committed .sdfc asset.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import struct
import zlib
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Typed opcodes
# ---------------------------------------------------------------------------
VEC3 = 1
SCALAR = 2

OP_INFO: Dict[str, Tuple[str, str, Tuple[int, ...]]] = {
    # name: (type, opcode, allowed/required param counts)
    "point": ("vec3", 1, (0,)),
    "transform": ("vec3", 2, (9,)),
    "sphere": ("scalar", 10, (1,)),
    "ellipsoid": ("scalar", 11, (3,)),
    "box": ("scalar", 12, (3,)),
    "rounded_box": ("scalar", 13, (4,)),
    "capsule": ("scalar", 14, (2,)),
    "cylinder": ("scalar", 15, (2,)),
    "torus": ("scalar", 16, (2,)),
    "poly": ("scalar", 20, (1, 4, 10, 20, 35)),
    "union": ("scalar", 30, (0,)),
    "intersect": ("scalar", 31, (0,)),
    "subtract": ("scalar", 32, (0,)),
    "smooth_union": ("scalar", 33, (1,)),
    "smooth_intersect": ("scalar", 34, (1,)),
    "smooth_subtract": ("scalar", 35, (1,)),
    "add": ("scalar", 36, (0,)),
    "scale_bias": ("scalar", 37, (2,)),
}

OP_BY_CODE = {info[1]: name for name, info in OP_INFO.items()}

# Child signatures: which node types are accepted for each op.
# Vec3 operators take vec3 children; primitives/poly take one vec3; CSG/arithmetic take scalar.
VEC3_UNARY = {"transform"}
PRIM_OPS = {"sphere", "ellipsoid", "box", "rounded_box", "capsule", "cylinder", "torus", "poly"}
BINARY_SCALAR = {
    "union", "intersect", "subtract", "smooth_union", "smooth_intersect",
    "smooth_subtract", "add",
}

DEFAULT_BOUNDS = {
    "max_nodes": 128,
    "max_depth": 24,
    "max_params": 1024,
    "max_instructions": 256,
    "max_param_abs": 1.0e4,
    "max_serialized_bytes": 16384,
}


def _canon_float(x: float) -> float:
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("non-finite parameter")
    x = round(x, 7)
    if x == 0.0:
        x = 0.0
    return x


def _wrap_angle(a: float) -> float:
    a = float(a)
    a = (a + math.pi) % (2.0 * math.pi) - math.pi
    if abs(a + math.pi) < 1e-7:
        a = math.pi
    return _canon_float(a)


def canonical_params(op: str, params: Sequence[float]) -> Tuple[float, ...]:
    p = tuple(_canon_float(v) for v in params)
    if op not in OP_INFO:
        raise ValueError(f"unknown op {op}")
    if len(p) not in OP_INFO[op][2]:
        raise ValueError(f"op {op} expects param count {OP_INFO[op][2]}, got {len(p)}")
    if op == "point":
        return ()
    if op == "transform":
        tx, ty, tz, rx, ry, rz, sx, sy, sz = p
        if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
            raise ValueError("transform scale must be positive")
        return (tx, ty, tz, _wrap_angle(rx), _wrap_angle(ry), _wrap_angle(rz), sx, sy, sz)
    if op == "sphere":
        if p[0] <= 0:
            raise ValueError("sphere radius must be positive")
    elif op == "ellipsoid":
        if min(p) <= 0:
            raise ValueError("ellipsoid radii must be positive")
    elif op == "box":
        if min(p) <= 0:
            raise ValueError("box extents must be positive")
    elif op == "rounded_box":
        if min(p[:3]) <= 0 or p[3] < 0:
            raise ValueError("rounded_box extents must be positive and round >= 0")
    elif op in ("capsule", "cylinder"):
        if p[0] < 0 or p[1] <= 0:
            raise ValueError(f"{op} half-height/radius invalid")
    elif op == "torus":
        if p[0] <= 0 or p[1] <= 0:
            raise ValueError("torus radii must be positive")
    elif op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
        if p[0] <= 0:
            raise ValueError("smooth radius k must be positive")
    return p


@dataclass(frozen=True)
class Node:
    op: str
    children: Tuple[int, ...]
    params: Tuple[float, ...]

    @property
    def out_type(self) -> str:
        return OP_INFO[self.op][0]

    @property
    def opcode(self) -> int:
        return OP_INFO[self.op][1]


def _arity(op: str) -> int:
    if op == "point":
        return 0
    if op in VEC3_UNARY or op in PRIM_OPS or op == "scale_bias":
        return 1
    if op in BINARY_SCALAR:
        return 2
    raise ValueError(op)


class DAG:
    """Immutable-after-build executable program. Node ids are topological (children < parent)."""

    def __init__(self, nodes: Sequence[Node], root: int):
        self.nodes = tuple(nodes)
        self.root = int(root)
        self.validate()

    def validate(self, bounds: Dict[str, int] | None = None) -> dict:
        b = dict(DEFAULT_BOUNDS)
        if bounds:
            b.update(bounds)
        if not (0 <= self.root < len(self.nodes)):
            raise ValueError("root out of range")
        if len(self.nodes) > b["max_nodes"]:
            raise ValueError("program exceeds max_nodes")
        depths: List[int] = []
        n_params = 0
        for i, nd in enumerate(self.nodes):
            if nd.op not in OP_INFO:
                raise ValueError(f"node {i}: unknown op {nd.op}")
            exp_arity = _arity(nd.op)
            if len(nd.children) != exp_arity:
                raise ValueError(f"node {i}: arity mismatch")
            for c in nd.children:
                if not (0 <= c < i):
                    raise ValueError(f"node {i}: child {c} not topological / cycle")
            if len(nd.params) not in OP_INFO[nd.op][2]:
                raise ValueError(f"node {i}: param count mismatch")
            if any(not math.isfinite(float(v)) for v in nd.params):
                raise ValueError(f"node {i}: non-finite params")
            if any(abs(v) > b["max_param_abs"] for v in nd.params):
                raise ValueError(f"node {i}: parameter magnitude out of bounds")
            # Re-run semantic checks (positive radii, positive scale, etc.).
            canonical_params(nd.op, nd.params)
            t = nd.out_type
            if nd.op == "point":
                if len(nd.children) != 0:
                    raise ValueError("point takes no children")
            elif nd.op in VEC3_UNARY:
                if self.nodes[nd.children[0]].out_type != "vec3":
                    raise ValueError("transform child must be vec3")
            elif nd.op in PRIM_OPS:
                if self.nodes[nd.children[0]].out_type != "vec3":
                    raise ValueError(f"{nd.op} child must be vec3")
            elif nd.op in BINARY_SCALAR:
                if self.nodes[nd.children[0]].out_type != "scalar" or self.nodes[nd.children[1]].out_type != "scalar":
                    raise ValueError(f"{nd.op} children must be scalar")
            elif nd.op == "scale_bias":
                if self.nodes[nd.children[0]].out_type != "scalar":
                    raise ValueError("scale_bias child must be scalar")
            d = 0 if not nd.children else 1 + max(depths[c] for c in nd.children)
            if d > b["max_depth"]:
                raise ValueError("program exceeds max_depth")
            depths.append(d)
            n_params += len(nd.params)
        if self.nodes[self.root].out_type != "scalar":
            raise ValueError("root must be scalar")
        if n_params > b["max_params"]:
            raise ValueError("program exceeds max_params")
        instr = len(self.nodes)
        if instr > b["max_instructions"]:
            raise ValueError("program exceeds max_instructions")
        data = serialize_dag(self)
        if len(data) > b["max_serialized_bytes"]:
            raise ValueError("serialized program exceeds max bytes")
        return {
            "valid": True,
            "nodes": len(self.nodes),
            "max_depth": max(depths) if depths else 0,
            "params": n_params,
            "instructions": instr,
            "serialized_bytes": len(data),
            "root_depth": depths[self.root],
        }

    # --- structural inspection helpers ---
    def expanded_tree_nodes(self) -> int:
        memo: Dict[int, int] = {}

        def rec(i: int) -> int:
            if i in memo:
                return memo[i]
            total = 1 + sum(rec(c) for c in self.nodes[i].children)
            memo[i] = total
            return total

        return rec(self.root)

    def expanded_tree_params(self) -> int:
        memo: Dict[int, int] = {}

        def rec(i: int) -> int:
            if i in memo:
                return memo[i]
            total = len(self.nodes[i].params) + sum(rec(c) for c in self.nodes[i].children)
            memo[i] = total
            return total

        return rec(self.root)

    def op_counts(self) -> Dict[str, int]:
        reachable = self._reachable()
        counts: Dict[str, int] = {}
        for i in reachable:
            op = self.nodes[i].op
            counts[op] = counts.get(op, 0) + 1
        return dict(sorted(counts.items()))

    def _reachable(self) -> List[int]:
        seen = set()
        stack = [self.root]
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            stack.extend(self.nodes[i].children)
        return sorted(seen)

    def reachable_dag(self) -> "DAG":
        """Drop unreachable nodes and renumber topologically (preserves sharing)."""
        order = self._reachable()
        remap = {old: new for new, old in enumerate(order)}
        nodes = [
            Node(self.nodes[old].op,
                 tuple(remap[c] for c in self.nodes[old].children),
                 self.nodes[old].params)
            for old in order
        ]
        return DAG(nodes, remap[self.root])

    def structural_hash(self) -> str:
        h = hashlib.sha256()
        for i, nd in enumerate(self.nodes):
            h.update(nd.op.encode("utf-8"))
            h.update(struct.pack("<BB", nd.out_type == "vec3" and VEC3 or SCALAR, len(nd.children)))
            for c in nd.children:
                h.update(struct.pack("<H", c))
            h.update(struct.pack("<H", len(nd.params)))
            for p in nd.params:
                # Hash serialized f32 canonical values so byte-identical serialized programs
                # have identical structural hashes across decode/re-encode.
                h.update(struct.pack("<f", p))
        h.update(struct.pack("<H", self.root))
        return h.hexdigest()

    def to_json(self) -> str:
        return json.dumps({
            "root": self.root,
            "nodes": [
                {"op": n.op, "children": list(n.children), "params": list(n.params)}
                for n in self.nodes
            ],
        }, sort_keys=True, separators=(",", ":"))


class Builder:
    """Hash-consing builder: identical (op, children, canonical params) are interned."""

    def __init__(self):
        self.nodes: List[Node] = []
        self._intern: Dict[Tuple, int] = {}
        self.intern_hits = 0

    def add(self, op: str, children: Sequence[int] = (), params: Sequence[float] = ()) -> int:
        if op not in OP_INFO:
            raise ValueError(f"unknown op {op}")
        ch = tuple(int(c) for c in children)
        if len(ch) != _arity(op):
            raise ValueError(f"op {op} arity mismatch")
        for c in ch:
            if not (0 <= c < len(self.nodes)):
                raise ValueError("child must be existing node")
        cp = canonical_params(op, params)
        # Type check at construction time.
        typ = OP_INFO[op][0]
        if op == "point":
            pass
        elif op in VEC3_UNARY:
            if self.nodes[ch[0]].out_type != "vec3":
                raise ValueError("transform child must be vec3")
        elif op in PRIM_OPS:
            if self.nodes[ch[0]].out_type != "vec3":
                raise ValueError(f"{op} child must be vec3")
        elif op in BINARY_SCALAR:
            if self.nodes[ch[0]].out_type != "scalar" or self.nodes[ch[1]].out_type != "scalar":
                raise ValueError(f"{op} children must be scalar")
        elif op == "scale_bias":
            if self.nodes[ch[0]].out_type != "scalar":
                raise ValueError("scale_bias child must be scalar")
        key = (op, ch, cp)
        hit = self._intern.get(key)
        if hit is not None:
            self.intern_hits += 1
            return hit
        idx = len(self.nodes)
        self.nodes.append(Node(op, ch, cp))
        self._intern[key] = idx
        return idx

    def add_spec(self, spec) -> int:
        """Recursively compile a nested tuple/list genotype specification."""
        if spec[0] == "point":
            return self.add("point")
        op = spec[0]
        params = spec[1]
        children_specs = spec[2]
        if op in BINARY_SCALAR:
            c0 = self.add_spec(children_specs[0])
            c1 = self.add_spec(children_specs[1])
            return self.add(op, (c0, c1), params)
        c0 = self.add_spec(children_specs)
        return self.add(op, (c0,), params)

    def finish(self, root: int, prune: bool = True) -> DAG:
        dag = DAG(self.nodes, root)
        return dag.reachable_dag() if prune else dag


def compile_spec(spec) -> Tuple[DAG, int]:
    """Compile genotype spec -> hash-consed DAG; returns (dag, intern_hits)."""
    b = Builder()
    root = b.add_spec(spec)
    dag = b.finish(root)
    return dag, b.intern_hits


# ---------------------------------------------------------------------------
# Analysis helpers (monomials, poly fitting)
# ---------------------------------------------------------------------------
def poly_degree_for_count(count: int) -> int:
    table = {1: 0, 4: 1, 10: 2, 20: 3, 35: 4}
    if count not in table:
        raise ValueError("unsupported polynomial coefficient count")
    return table[count]


def poly_exponents(count: int) -> np.ndarray:
    deg = poly_degree_for_count(count)
    exps = []
    for d in range(deg + 1):
        for i in range(d + 1):
            for j in range(d - i + 1):
                k = d - i - j
                exps.append((i, j, k))
    arr = np.asarray(exps, dtype=np.int64)
    assert arr.shape == (count, 3), (count, arr.shape)
    return arr


def poly_basis(u: np.ndarray, count: int) -> np.ndarray:
    exps = poly_exponents(count)
    n = u.shape[0]
    B = np.ones((n, count), dtype=np.float64)
    for m, (i, j, k) in enumerate(exps):
        term = np.ones(n, dtype=np.float64)
        if i:
            term *= u[:, 0] ** i
        if j:
            term *= u[:, 1] ** j
        if k:
            term *= u[:, 2] ** k
        B[:, m] = term
    return B


def poly_basis_grad(u: np.ndarray, count: int) -> Tuple[np.ndarray, np.ndarray]:
    exp = poly_exponents(count)
    n = u.shape[0]
    B = np.zeros((n, count), dtype=np.float64)
    G = np.zeros((n, count, 3), dtype=np.float64)
    for m, (i, j, k) in enumerate(exp):
        B[:, m] = (u[:, 0] ** i) * (u[:, 1] ** j) * (u[:, 2] ** k)
        if i > 0:
            G[:, m, 0] = i * (u[:, 0] ** (i - 1)) * (u[:, 1] ** j) * (u[:, 2] ** k)
        if j > 0:
            G[:, m, 1] = j * (u[:, 0] ** i) * (u[:, 1] ** (j - 1)) * (u[:, 2] ** k)
        if k > 0:
            G[:, m, 2] = k * (u[:, 0] ** i) * (u[:, 1] ** j) * (u[:, 2] ** (k - 1))
    return B, G


# ---------------------------------------------------------------------------
# Evaluation (value + analytic gradient)
# ---------------------------------------------------------------------------
def _rot_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _safe_norm(v: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.sqrt(np.sum(v * v, axis=axis))


def evaluate(dag: DAG, points: np.ndarray, need_grad: bool = False):
    """Evaluate a DAG on points (N,3). Returns values (N,) or (values, grads)."""
    P = np.asarray(points, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError("points must be (N,3)")
    N = P.shape[0]
    vals: List[object] = [None] * len(dag.nodes)
    grads: List[object] = [None] * len(dag.nodes)
    jacs: List[object] = [None] * len(dag.nodes)
    ident = np.broadcast_to(np.eye(3, dtype=np.float64), (N, 3, 3))

    def leaf_grad(val_local: np.ndarray, g_local: np.ndarray, child: int) -> np.ndarray:
        J = jacs[child]
        return np.einsum("ni,nij->nj", g_local, J)

    for i, nd in enumerate(dag.nodes):
        op = nd.op
        p = nd.params
        if op == "point":
            vals[i] = P
            if need_grad:
                jacs[i] = ident
            continue
        if op == "transform":
            c = nd.children[0]
            q = vals[c]
            tx, ty, tz, rx, ry, rz, sx, sy, sz = p
            R = _rot_matrix(rx, ry, rz)
            sc = np.array([sx, sy, sz], dtype=np.float64)
            local = ((q - np.array([tx, ty, tz])) / sc) @ R.T
            vals[i] = local
            if need_grad:
                J = R[None, :, :] / sc[None, None, :]
                jacs[i] = np.broadcast_to(J, (N, 3, 3)).copy()
            continue

        c0 = nd.children[0]
        if op in PRIM_OPS:
            q = vals[c0]
            if op == "sphere":
                r = _safe_norm(q)
                val = r - p[0]
                g = q / np.maximum(r, 1e-12)[:, None]
                g[(r < 1e-12)] = np.array([1.0, 0.0, 0.0])
            elif op == "ellipsoid":
                rv = np.asarray(p, dtype=np.float64)
                qr = q / rv
                k0 = _safe_norm(qr)
                k1sq = np.sum((q / (rv * rv)) ** 2, axis=1)
                k1 = np.sqrt(k1sq)
                k0s = np.maximum(k0, 1e-9)
                k1s = np.maximum(k1, 1e-9)
                val = k0 * (k0 - 1.0) / k1s
                # exact analytic derivative of k0*(k0-1)/k1
                A = k0 * k0
                term1 = ((2.0 * q / (rv * rv)) - (q / (rv * rv * k0s[:, None]))) / k1s[:, None]
                term2 = ((A - k0) / (k1s ** 3))[:, None] * (q / (rv ** 4))
                g = term1 - term2
                val = np.where(k1 < 1e-9, -np.min(rv), val)
                g[k1 < 1e-9] = np.array([1.0, 0.0, 0.0])
            elif op in ("box", "rounded_box"):
                b = np.asarray(p[:3], dtype=np.float64)
                qa = np.abs(q)
                d = qa - b
                pos = np.maximum(d, 0.0)
                L = _safe_norm(pos)
                maxd = np.max(d, axis=1)
                val = L + np.minimum(maxd, 0.0)
                if op == "rounded_box":
                    val = val - p[3]
                sgn = np.where(q >= 0.0, 1.0, -1.0)
                g = np.where(L[:, None] > 1e-12,
                             sgn * pos / np.maximum(L, 1e-12)[:, None],
                             0.0)
                inside = L <= 1e-12
                if np.any(inside):
                    axis = np.argmax(d[inside], axis=1)
                    qi = q[inside]
                    gi = np.zeros((qi.shape[0], 3), dtype=np.float64)
                    gi[np.arange(qi.shape[0]), axis] = np.where(qi[np.arange(qi.shape[0]), axis] >= 0, 1.0, -1.0)
                    g[inside] = gi
            elif op == "capsule":
                h, r = p
                cy = np.clip(q[:, 1], -h, h)
                dv = np.stack([q[:, 0], q[:, 1] - cy, q[:, 2]], axis=1)
                dist = _safe_norm(dv)
                val = dist - r
                g = dv / np.maximum(dist, 1e-12)[:, None]
                tiny = dist < 1e-12
                if np.any(tiny):
                    qt = q[tiny]
                    rad = np.sqrt(qt[:, 0] ** 2 + qt[:, 2] ** 2)
                    gt = np.zeros((qt.shape[0], 3), dtype=np.float64)
                    ok = rad > 1e-12
                    gt[ok, 0] = qt[ok, 0] / rad[ok]
                    gt[ok, 2] = qt[ok, 2] / rad[ok]
                    gt[~ok, 0] = 1.0
                    g[tiny] = gt
            elif op == "cylinder":
                h, r = p
                rx = np.sqrt(q[:, 0] ** 2 + q[:, 2] ** 2)
                dx = rx - r
                dy = np.abs(q[:, 1]) - h
                posx = np.maximum(dx, 0.0)
                posy = np.maximum(dy, 0.0)
                L = np.sqrt(posx * posx + posy * posy)
                val = L + np.minimum(np.maximum(dx, dy), 0.0)
                ux = np.zeros((N, 3), dtype=np.float64)
                okr = rx > 1e-12
                ux[okr, 0] = q[okr, 0] / rx[okr]
                ux[okr, 2] = q[okr, 2] / rx[okr]
                ux[~okr, 0] = 1.0
                uy = np.zeros((N, 3), dtype=np.float64)
                sgnY = np.where(q[:, 1] >= 0.0, 1.0, -1.0)
                uy[:, 1] = sgnY
                g = np.zeros((N, 3), dtype=np.float64)
                out = L > 1e-12
                if np.any(out):
                    gxw = np.where(dx[out] > 0, posx[out] / L[out], 0.0)
                    gyw = np.where(dy[out] > 0, posy[out] / L[out], 0.0)
                    g[out] = ux[out] * gxw[:, None] + uy[out] * gyw[:, None]
                ins = ~out
                if np.any(ins):
                    side = dx[ins] > dy[ins]
                    gi = np.zeros((np.sum(ins), 3), dtype=np.float64)
                    gi[side] = ux[ins][side]
                    gi[~side] = uy[ins][~side]
                    g[ins] = gi
            elif op == "torus":
                Rmaj, rmin = p
                rxz = np.sqrt(q[:, 0] ** 2 + q[:, 2] ** 2)
                qx = rxz - Rmaj
                qy = q[:, 1]
                s = np.sqrt(qx * qx + qy * qy)
                val = s - rmin
                g = np.zeros((N, 3), dtype=np.float64)
                ok = s > 1e-12
                sx = np.where(ok, qx / np.maximum(s, 1e-12), 1.0)
                sy = np.where(ok, qy / np.maximum(s, 1e-12), 0.0)
                okr = rxz > 1e-12
                g[:, 0] = np.where(okr, sx * q[:, 0] / np.maximum(rxz, 1e-12), sx)
                g[:, 2] = np.where(okr, sx * q[:, 2] / np.maximum(rxz, 1e-12), 0.0)
                g[:, 1] = sy
            elif op == "poly":
                coeffs = np.asarray(p, dtype=np.float64)
                B, G = poly_basis_grad(q, len(p))
                val = B @ coeffs
                g = np.einsum("nmk,m->nk", G, coeffs)
            if need_grad:
                vals[i] = val
                # chain rule through the vec3 child (primitive operates in child's local space)
                grads[i] = leaf_grad(val, g, c0)
            else:
                vals[i] = val
            continue

        # Scalar composition nodes
        if op == "scale_bias":
            a, b = p
            vals[i] = a * vals[c0] + b
            if need_grad:
                grads[i] = a * grads[c0]
            continue

        c1 = nd.children[1]
        va, vb = vals[c0], vals[c1]
        if op in ("union", "intersect", "subtract"):
            if op == "union":
                choose_a = va <= vb
                val = np.minimum(va, vb)
                pick_a, pick_b = choose_a, ~choose_a
            elif op == "intersect":
                choose_a = va >= vb
                val = np.maximum(va, vb)
                pick_a, pick_b = choose_a, ~choose_a
            else:
                tmp = -vb
                choose_a = va >= tmp
                val = np.maximum(va, tmp)
                pick_a, pick_b = choose_a, ~choose_a
            vals[i] = val
            if need_grad:
                ga, gb = grads[c0], grads[c1]
                gb2 = -gb if op == "subtract" else gb
                grads[i] = np.where(pick_a[:, None], ga, gb2)
            continue

        if op == "add":
            vals[i] = va + vb
            if need_grad:
                grads[i] = grads[c0] + grads[c1]
            continue

        k = p[0]
        if op == "smooth_union":
            h = np.clip(0.5 + 0.5 * (vb - va) / k, 0.0, 1.0)
            val = vb * (1.0 - h) + va * h - k * h * (1.0 - h)
            vals[i] = val
            if need_grad:
                grads[i] = grads[c1] * (1.0 - h)[:, None] + grads[c0] * h[:, None]
        elif op == "smooth_intersect":
            # smax(va, vb, k) = -smin(-va, -vb, k)
            h = np.clip(0.5 + 0.5 * (va - vb) / k, 0.0, 1.0)
            val = va * h + vb * (1.0 - h) + k * h * (1.0 - h)
            vals[i] = val
            if need_grad:
                grads[i] = grads[c0] * h[:, None] + grads[c1] * (1.0 - h)[:, None]
        elif op == "smooth_subtract":
            # smax(va, -vb, k): h = clip(0.5 + 0.5*(va - (-vb))/k)
            h = np.clip(0.5 + 0.5 * (va + vb) / k, 0.0, 1.0)
            va_m = va
            vb_m = -vb
            val = va_m * h + vb_m * (1.0 - h) + k * h * (1.0 - h)
            vals[i] = val
            if need_grad:
                grads[i] = grads[c0] * h[:, None] - grads[c1] * (1.0 - h)[:, None]
        else:
            raise ValueError(op)
    if need_grad:
        return vals[dag.root], grads[dag.root]
    return vals[dag.root]


# ---------------------------------------------------------------------------
# Serialization (compact MESP1 binary DAG)
# ---------------------------------------------------------------------------
MAGIC = b"MESP"
VERSION = 1
HEADER_FMT = "<4sHHHHI"
HEADER_SIZE = struct.calcsize(HEADER_FMT) + 4  # + CRC32
NODE_FMT = "<BBBBHHHH"
NODE_SIZE = struct.calcsize(NODE_FMT)


def serialize_dag(dag: DAG) -> bytes:
    params_flat: List[float] = []
    recs = []
    for nd in dag.nodes:
        typ = VEC3 if nd.out_type == "vec3" else SCALAR
        c0 = nd.children[0] if len(nd.children) > 0 else 0
        c1 = nd.children[1] if len(nd.children) > 1 else 0
        off = len(params_flat)
        params_flat.extend(nd.params)
        recs.append(struct.pack(NODE_FMT, nd.opcode, typ, len(nd.children), 0,
                                c0, c1, off, len(nd.params)))
    body = b"".join(recs) + np.asarray(params_flat, dtype="<f4").tobytes()
    header = struct.pack(HEADER_FMT, MAGIC, VERSION, len(dag.nodes), dag.root, 0, len(params_flat))
    crc = zlib.crc32(header + body) & 0xFFFFFFFF
    return header + struct.pack("<I", crc) + body


def deserialize_dag(data: bytes) -> DAG:
    if len(data) < HEADER_SIZE:
        raise ValueError("truncated MESP header")
    magic, version, n_nodes, root, reserved, n_params = struct.unpack_from(HEADER_FMT, data, 0)
    if magic != MAGIC:
        raise ValueError("bad MESP magic")
    if version != VERSION:
        raise ValueError("unsupported MESP version")
    stored_crc = struct.unpack_from("<I", data, struct.calcsize(HEADER_FMT))[0]
    calc_crc = zlib.crc32(data[:struct.calcsize(HEADER_FMT)] + data[HEADER_SIZE:]) & 0xFFFFFFFF
    if stored_crc != calc_crc:
        raise ValueError("MESP CRC mismatch")
    if n_nodes <= 0 or n_nodes > 65535 or root >= n_nodes:
        raise ValueError("invalid MESP node count/root")
    off = HEADER_SIZE
    need = off + n_nodes * NODE_SIZE + n_params * 4
    if len(data) != need:
        raise ValueError("MESP payload size mismatch")
    pstart = off + n_nodes * NODE_SIZE
    pvals = np.frombuffer(data, dtype="<f4", count=n_params, offset=pstart).astype(np.float64)
    nodes = []
    for i in range(n_nodes):
        opc, typ, arity, flags, c0, c1, poff, pcnt = struct.unpack_from(NODE_FMT, data, off + i * NODE_SIZE)
        if opc not in OP_BY_CODE:
            raise ValueError("unknown MESP opcode")
        op = OP_BY_CODE[opc]
        if (typ == VEC3) != (OP_INFO[op][0] == "vec3"):
            raise ValueError("MESP node type/opcode mismatch")
        if flags != 0:
            raise ValueError("unexpected MESP node flags")
        if arity != _arity(op):
            raise ValueError("MESP node arity mismatch")
        if poff + pcnt > n_params:
            raise ValueError("MESP param range out of bounds")
        params = tuple(float(v) for v in pvals[poff:poff + pcnt])
        children = tuple([c0, c1][:arity])
        nodes.append(Node(op, children, params))
    dag = DAG(nodes, root)
    # Decode precision check: quantized params must still validate and produce finite values.
    return dag


# ---------------------------------------------------------------------------
# Convenience constructors for genotype specs (nested tuples)
# ---------------------------------------------------------------------------
def point_spec():
    return ("point", (), ())


def transform_spec(child, tx=0.0, ty=0.0, tz=0.0, rx=0.0, ry=0.0, rz=0.0,
                   sx=1.0, sy=1.0, sz=1.0):
    return ("transform", (tx, ty, tz, rx, ry, rz, sx, sy, sz), child)


def prim_spec(op, params, tx=0.0, ty=0.0, tz=0.0, rx=0.0, ry=0.0, rz=0.0,
              sx=1.0, sy=1.0, sz=1.0):
    return (op, tuple(params), transform_spec(point_spec(), tx, ty, tz, rx, ry, rz, sx, sy, sz))


def csg_spec(op, children, params=()):
    return (op, tuple(params), tuple(children))


def poly_spec(coeffs, scale=1.0, tx=0.0, ty=0.0, tz=0.0):
    return ("poly", tuple(coeffs), transform_spec(point_spec(), tx, ty, tz, 0.0, 0.0, 0.0,
                                                   scale, scale, scale))


def spec_from_dag(dag: DAG):
    """Convert a DAG (sharing dropped in nested form) back to a genotype spec (for tests)."""
    def rec(i):
        nd = dag.nodes[i]
        if nd.op == "point":
            return point_spec()
        ch = [rec(c) for c in nd.children]
        if len(ch) == 0:
            return (nd.op, tuple(nd.params), ())
        if len(ch) == 1:
            return (nd.op, tuple(nd.params), ch[0])
        return (nd.op, tuple(nd.params), (ch[0], ch[1]))
    return rec(dag.root)
