"""Lowering of the SDF-IR prototype to a linear SSA bytecode-like program and
vectorized NumPy executable evaluator."""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from sdf_ir import OPCODES, OPS, SCALAR, VEC3, Graph

EPS = 1e-9


def _scale_vec(v, s):
    s_arr = np.asarray(s)
    if s_arr.ndim > 0:
        return v * s_arr[..., None]
    return v * s


# ---------------------------------------------------------------------------
# Vectorized evaluator implementations.  `points` has shape (N,3).
# ---------------------------------------------------------------------------
def _ev_const(vals, args, params, points):
    return float(params[0])


def _ev_vconst(vals, args, params, points):
    return np.asarray(params, dtype=np.float64)


def _ev_coord(vals, args, params, points):
    return points


def _ev_vec3(vals, args, params, points):
    x, y, z = (vals[a] for a in args)
    x, y, z = np.broadcast_arrays(np.asarray(x), np.asarray(y), np.asarray(z))
    return np.stack([x, y, z], axis=-1)


def _ev_vadd(vals, args, params, points):
    return vals[args[0]] + vals[args[1]]


def _ev_vsub(vals, args, params, points):
    return vals[args[0]] - vals[args[1]]


def _ev_vmul(vals, args, params, points):
    return vals[args[0]] * vals[args[1]]


def _ev_vscale(vals, args, params, points):
    return _scale_vec(vals[args[0]], vals[args[1]])


def _ev_vdot(vals, args, params, points):
    return np.sum(vals[args[0]] * vals[args[1]], axis=-1)


def _ev_vlen(vals, args, params, points):
    v = vals[args[0]]
    return np.sqrt(np.sum(v * v, axis=-1))


def _ev_vcomp(vals, args, params, points):
    return vals[args[0]][..., int(params[0])]


def _ev_translate(vals, args, params, points):
    return vals[args[0]] - np.asarray(params, dtype=np.float64)


def _ev_rotate_y(vals, args, params, points):
    p = vals[args[0]]
    angle = float(params[0])
    c, s = math.cos(angle), math.sin(angle)
    # T(p) = R_y(-angle) p : object rotation by +angle around origin.
    lx = p[..., 0]
    ly = p[..., 1]
    lz = p[..., 2]
    x = c * lx - s * lz
    y = ly
    z = s * lx + c * lz
    return np.stack([x, y, z], axis=-1)


def _ev_scale_point(vals, args, params, points):
    p = vals[args[0]]
    return p / np.asarray(params, dtype=np.float64)


def _ev_fold_x(vals, args, params, points):
    p = vals[args[0]]
    out = np.array(p, dtype=np.float64, copy=True)
    out[..., 0] = np.abs(out[..., 0])
    return out


def _ev_repeat(vals, args, params, points):
    p = vals[args[0]]
    period = np.asarray(params, dtype=np.float64)
    return p - np.round(p / period) * period


def _ev_sphere(vals, args, params, points):
    p = vals[args[0]]
    center = np.asarray(params[0], dtype=np.float64)
    d = p - center
    return np.sqrt(np.sum(d * d, axis=-1)) - float(params[1])


def _ev_ellipsoid(vals, args, params, points):
    p = vals[args[0]]
    center = np.asarray(params[0], dtype=np.float64)
    radii = np.asarray(params[1], dtype=np.float64)
    d = p - center
    q = d / radii
    k0 = np.sqrt(np.sum(q * q, axis=-1))
    w = d / (radii * radii)
    k1 = np.sqrt(np.sum(w * w, axis=-1))
    return k0 * (k0 - 1.0) / np.maximum(k1, EPS)


def _ev_capsule(vals, args, params, points):
    p = vals[args[0]]
    a = np.asarray(params[0], dtype=np.float64)
    b = np.asarray(params[1], dtype=np.float64)
    r = float(params[2])
    ab = b - a
    ap = p - a
    t = np.clip(np.sum(ap * ab, axis=-1) / float(np.dot(ab, ab)), 0.0, 1.0)
    closest = a + t[..., None] * ab if np.ndim(t) > 0 else a + t * ab
    d = p - closest
    return np.sqrt(np.sum(d * d, axis=-1)) - r


def _ev_plane(vals, args, params, points):
    p = vals[args[0]]
    n = np.asarray(params[0], dtype=np.float64)
    return np.sum(p * n, axis=-1) - float(params[1])


def _ev_add(vals, args, params, points):
    return vals[args[0]] + vals[args[1]]


def _ev_sub(vals, args, params, points):
    return vals[args[0]] - vals[args[1]]


def _ev_mul(vals, args, params, points):
    return vals[args[0]] * vals[args[1]]


def _ev_div(vals, args, params, points):
    return vals[args[0]] / vals[args[1]]


def _ev_neg(vals, args, params, points):
    return -vals[args[0]]


def _ev_abs(vals, args, params, points):
    return np.abs(vals[args[0]])


def _ev_min(vals, args, params, points):
    return np.minimum(vals[args[0]], vals[args[1]])


def _ev_max(vals, args, params, points):
    return np.maximum(vals[args[0]], vals[args[1]])


def _ev_lt(vals, args, params, points):
    a, b = vals[args[0]], vals[args[1]]
    if np.ndim(a) == 0 and np.ndim(b) == 0:
        return 1.0 if a < b else 0.0
    return np.where(a < b, 1.0, 0.0)


def _ev_clamp(vals, args, params, points):
    x = vals[args[0]]
    return np.minimum(np.maximum(x, float(params[0])), float(params[1]))


def _ev_sign(vals, args, params, points):
    return np.sign(vals[args[0]])


def _ev_sqrt(vals, args, params, points):
    return np.sqrt(np.maximum(vals[args[0]], 0.0))


def _ev_offset(vals, args, params, points):
    return vals[args[0]] + float(params[0])


def _ev_union(vals, args, params, points):
    return np.minimum(vals[args[0]], vals[args[1]])


def _ev_intersect(vals, args, params, points):
    return np.maximum(vals[args[0]], vals[args[1]])


def _ev_subtract(vals, args, params, points):
    return np.maximum(vals[args[0]], -vals[args[1]])


def _smin_np(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _ev_smooth_union(vals, args, params, points):
    a, b = vals[args[0]], vals[args[1]]
    k = float(params[0])
    if k <= 1e-7:
        return np.minimum(a, b)
    return _smin_np(a, b, k)


def _ev_smooth_intersect(vals, args, params, points):
    a, b = vals[args[0]], vals[args[1]]
    k = float(params[0])
    if k <= 1e-7:
        return np.maximum(a, b)
    return -_smin_np(-a, -b, k)


def _ev_smooth_subtract(vals, args, params, points):
    a, b = vals[args[0]], vals[args[1]]
    k = float(params[0])
    if k <= 1e-7:
        return np.maximum(a, -b)
    return -_smin_np(-a, b, k)


def _ev_residual(vals, args, params, points):
    parent, delta = vals[args[0]], vals[args[1]]
    if params[0] == "add":
        return parent + delta
    return parent * (1.0 + delta)


def _ev_poly(vals, args, params, points):
    p = vals[args[0]]
    cx, cy, cz = params[0]
    dx = p[..., 0] - cx
    dy = p[..., 1] - cy
    dz = p[..., 2] - cz
    out = 0.0
    for i, j, k, c in params[1]:
        term = c
        if i:
            term = term * (dx ** i)
        if j:
            term = term * (dy ** j)
        if k:
            term = term * (dz ** k)
        out = out + term
    return out


def _ev_gradient(vals, args, params, points):
    raise RuntimeError("unresolved gradient node reached executable evaluator")


EVAL_IMPL = {
    "const": _ev_const, "vconst": _ev_vconst, "coord": _ev_coord, "vec3": _ev_vec3,
    "vadd": _ev_vadd, "vsub": _ev_vsub, "vmul": _ev_vmul, "vscale": _ev_vscale,
    "vdot": _ev_vdot, "vlen": _ev_vlen, "vcomp": _ev_vcomp,
    "translate": _ev_translate, "rotate_y": _ev_rotate_y, "scale_point": _ev_scale_point,
    "fold_x": _ev_fold_x, "repeat": _ev_repeat,
    "sphere": _ev_sphere, "ellipsoid": _ev_ellipsoid, "capsule": _ev_capsule,
    "plane": _ev_plane,
    "add": _ev_add, "sub": _ev_sub, "mul": _ev_mul, "div": _ev_div,
    "neg": _ev_neg, "abs": _ev_abs, "min": _ev_min, "max": _ev_max, "lt": _ev_lt,
    "clamp": _ev_clamp, "sign": _ev_sign, "sqrt": _ev_sqrt, "offset": _ev_offset,
    "union": _ev_union, "intersect": _ev_intersect, "subtract": _ev_subtract,
    "smooth_union": _ev_smooth_union, "smooth_intersect": _ev_smooth_intersect,
    "smooth_subtract": _ev_smooth_subtract, "residual": _ev_residual,
    "poly": _ev_poly, "gradient": _ev_gradient,
}


@dataclass(frozen=True)
class Instruction:
    op: str
    opcode: int
    dst: int
    args: Tuple[int, ...]
    params: tuple
    out_type: str


class Program:
    def __init__(self, root_name: str, instructions: List[Instruction], root_dst: int,
                 out_type: str):
        self.root_name = root_name
        self.instructions = instructions
        self.root_dst = root_dst
        self.out_type = out_type
        self._compiled = [(EVAL_IMPL[ins.op], ins.dst, ins.args, ins.params)
                          for ins in instructions]

    @property
    def instruction_count(self) -> int:
        return len(self.instructions)

    def op_histogram(self) -> Dict[str, int]:
        h: Dict[str, int] = {}
        for ins in self.instructions:
            h[ins.op] = h.get(ins.op, 0) + 1
        return dict(sorted(h.items()))

    def eval(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim == 1:
            points = points[None, :]
        vals: List[object] = [None] * len(self.instructions)
        for fn, dst, args, params in self._compiled:
            vals[dst] = fn(vals, args, params, points)
        return np.asarray(vals[self.root_dst])

    def encode(self) -> bytes:
        buf = bytearray()
        buf += b"SDFP"
        buf += struct.pack("<HHHH", 1, len(self.instructions), self.root_dst,
                           0 if self.out_type == SCALAR else 1)
        for ins in self.instructions:
            params_blob = json.dumps(ins.params, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("utf-8")
            buf += struct.pack("<BHB", ins.opcode, ins.dst, len(ins.args))
            for a in ins.args:
                buf += struct.pack("<H", a)
            buf += struct.pack("<BH", 0 if ins.out_type == SCALAR else 1, len(params_blob))
            buf += params_blob
        return bytes(buf)

    def encode_size(self) -> int:
        return len(self.encode())


def lower_graph(graph: Graph, root_name: str) -> Program:
    if root_name not in graph.roots:
        raise KeyError(f"root '{root_name}' not in graph roots {list(graph.roots)}")
    root_id = graph.roots[root_name]
    ids = sorted(graph.reachable([root_id]))
    remap = {old: i for i, old in enumerate(ids)}
    instructions: List[Instruction] = []
    for old in ids:
        node = graph.nodes[old]
        instructions.append(Instruction(
            op=node.op,
            opcode=OPCODES[node.op],
            dst=remap[old],
            args=tuple(remap[a] for a in node.args),
            params=node.params,
            out_type=node.out_type,
        ))
    return Program(root_name, instructions, remap[root_id], graph.nodes[root_id].out_type)


# ---------------------------------------------------------------------------
# Constant-folding helper: evaluate a node from Python/numpy constant args.
# Returns float or 3-tuple, or None when the op/arguments cannot be folded.
# ---------------------------------------------------------------------------
def fold_const_op(op: str, arg_vals, params):
    try:
        if op == "const":
            return float(params[0])
        if op == "vconst":
            return tuple(float(x) for x in params)
        if op in ("vadd", "vsub", "vmul"):
            a = np.asarray(arg_vals[0], dtype=np.float64)
            b = np.asarray(arg_vals[1], dtype=np.float64)
            r = {"vadd": a + b, "vsub": a - b, "vmul": a * b}[op]
            return tuple(float(x) for x in r)
        if op == "vec3":
            return tuple(float(x) for x in arg_vals)
        if op == "vscale":
            v = np.asarray(arg_vals[0], dtype=np.float64)
            s = float(arg_vals[1])
            return tuple(float(x) for x in v * s)
        if op == "vdot":
            a = np.asarray(arg_vals[0], dtype=np.float64)
            b = np.asarray(arg_vals[1], dtype=np.float64)
            return float(np.dot(a, b))
        if op == "vlen":
            v = np.asarray(arg_vals[0], dtype=np.float64)
            return float(np.sqrt(np.dot(v, v)))
        if op == "vcomp":
            return float(np.asarray(arg_vals[0], dtype=np.float64)[int(params[0])])
        if op in ("translate", "scale_point", "repeat"):
            p = np.asarray(arg_vals[0], dtype=np.float64)
            q = np.asarray(params, dtype=np.float64)
            if op == "translate":
                r = p - q
            elif op == "scale_point":
                r = p / q
            else:
                r = p - np.round(p / q) * q
            return tuple(float(x) for x in r)
        if op == "fold_x":
            p = np.asarray(arg_vals[0], dtype=np.float64)
            return (abs(float(p[0])), float(p[1]), float(p[2]))
        if op == "rotate_y":
            p = np.asarray(arg_vals[0], dtype=np.float64)
            c, s = math.cos(float(params[0])), math.sin(float(params[0]))
            return (float(c * p[0] - s * p[2]), float(p[1]),
                    float(s * p[0] + c * p[2]))
        if op == "sphere":
            p = np.asarray(arg_vals[0], dtype=np.float64)
            c = np.asarray(params[0], dtype=np.float64)
            return float(np.linalg.norm(p - c) - float(params[1]))
        if op == "ellipsoid":
            p = np.asarray(arg_vals[0], dtype=np.float64)
            c = np.asarray(params[0], dtype=np.float64)
            r = np.asarray(params[1], dtype=np.float64)
            d = p - c
            q = d / r
            k0 = float(np.linalg.norm(q))
            k1 = float(np.linalg.norm(d / (r * r)))
            return float(k0 * (k0 - 1.0) / max(k1, EPS))
        if op == "capsule":
            p = np.asarray(arg_vals[0], dtype=np.float64)
            a = np.asarray(params[0], dtype=np.float64)
            b = np.asarray(params[1], dtype=np.float64)
            ab = b - a
            t = float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0))
            return float(np.linalg.norm(p - (a + t * ab)) - float(params[2]))
        if op == "plane":
            p = np.asarray(arg_vals[0], dtype=np.float64)
            n = np.asarray(params[0], dtype=np.float64)
            return float(np.dot(p, n) - float(params[1]))
        if op == "poly":
            p = np.asarray(arg_vals[0], dtype=np.float64)
            cx, cy, cz = params[0]
            dx, dy, dz = p[0] - cx, p[1] - cy, p[2] - cz
            out = 0.0
            for i, j, k, c in params[1]:
                out += c * (dx ** i) * (dy ** j) * (dz ** k)
            return float(out)
        # Scalar ops with two/one numeric args
        if op in ("add", "sub", "mul", "div", "min", "max", "lt"):
            a, b = float(arg_vals[0]), float(arg_vals[1])
            if op == "add":
                return a + b
            if op == "sub":
                return a - b
            if op == "mul":
                return a * b
            if op == "div":
                if b == 0.0:
                    return None
                return a / b
            if op == "min":
                return min(a, b)
            if op == "max":
                return max(a, b)
            return 1.0 if a < b else 0.0
        if op in ("neg", "abs", "sign", "sqrt", "clamp", "offset"):
            a = float(arg_vals[0])
            if op == "neg":
                return -a
            if op == "abs":
                return abs(a)
            if op == "sign":
                return 1.0 if a > 0 else (-1.0 if a < 0 else 0.0)
            if op == "sqrt":
                return math.sqrt(a) if a >= 0.0 else None
            if op == "clamp":
                return min(max(a, float(params[0])), float(params[1]))
            return a + float(params[0])
        if op in ("union", "intersect", "subtract"):
            a, b = float(arg_vals[0]), float(arg_vals[1])
            if op == "union":
                return min(a, b)
            if op == "intersect":
                return max(a, b)
            return max(a, -b)
        if op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
            a, b, k = float(arg_vals[0]), float(arg_vals[1]), float(params[0])
            if k <= 1e-7:
                if op == "smooth_union":
                    return min(a, b)
                if op == "smooth_intersect":
                    return max(a, b)
                return max(a, -b)

            def smin(x, y):
                h = min(max(0.5 + 0.5 * (y - x) / k, 0.0), 1.0)
                return y * (1 - h) + x * h - k * h * (1 - h)
            if op == "smooth_union":
                return smin(a, b)
            if op == "smooth_intersect":
                return -smin(-a, -b)
            return -smin(-a, b)
        if op == "residual":
            parent, delta = float(arg_vals[0]), float(arg_vals[1])
            return parent + delta if params[0] == "add" else parent * (1.0 + delta)
    except Exception:
        return None
    return None
