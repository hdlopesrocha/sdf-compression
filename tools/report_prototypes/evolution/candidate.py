#!/usr/bin/env python3
"""Executable SDF candidate representation for Prompt 08 evolution.

Candidates are immutable canonical typed ASTs compiled into the existing
bounded structure grammar DAG (`sdf_grammar.Program`).  They support typed
primitives, transformations, boolean/smooth composition, compact local
residuals, parameterized reusable template subprograms (compiled to bounded
definitions/calls), explicit parameter domains, deterministic compact binary
serialization with CRC32, bounded execution limits, and analytic gradients.

No neural inference or search state is included in an exported candidate.
"""
from __future__ import annotations

import hashlib
import math
import struct
import sys
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STRUCT = ROOT / "tools" / "report_prototypes" / "structure"
if str(STRUCT) not in sys.path:
    sys.path.insert(0, str(STRUCT))
import sdf_grammar as sg
import sdf_program_compiler as spc

DEFAULT_BOUNDS = {
    "max_definitions": 8,
    "max_nodes": 96,
    "max_flat_nodes": 192,
    "max_call_depth": 3,
    "max_params": 1536,
    "max_instructions": 192,
    "max_serialized_bytes": 4096,
    "max_param_abs": 1e4,
}
MAX_AST_NODES = 80
PARAM_DOMAIN_CENTER = 1.5
PARAM_DOMAIN_SCALE = 2.5
PARAM_DOMAIN_MIN_RADIUS = 0.005
PARAM_DOMAIN_MAX_RADIUS = 2.0

# ---------------------------------------------------------------------------
# AST constructors and canonicalisation
# ---------------------------------------------------------------------------

def _f32(x: float) -> float:
    v = float(np.float32(float(x)))
    if not math.isfinite(v):
        raise ValueError("non-finite parameter")
    if v == 0.0:
        v = 0.0
    return v


def prim(op: str, params: Sequence[float]) -> tuple:
    cp = sg.canonical_primitive_params(op, params)
    return ("prim", op, tuple(_f32(v) for v in cp))


def combine(op: str, a: tuple, b: tuple, k: float = 0.0) -> tuple:
    if op not in sg.COMBINE_OPS:
        raise ValueError(f"unknown combine op {op}")
    if op in sg.COMBINE_K_PARAM:
        kk = _f32(max(float(k), 1e-4))
        params = (kk,)
    else:
        params = ()
    if op in ("union", "intersect", "smooth_union", "smooth_intersect", "add"):
        if repr(b) < repr(a):
            a, b = b, a
    return ("comb", op, params, a, b)


def xform(op: str, child: tuple, params: Sequence[float] = ()) -> tuple:
    if op not in sg.TRANSFORM_OPS:
        raise ValueError(f"unknown transform {op}")
    if op == "rotate":
        pp = tuple(_f32(v) for v in sg.normalize_quat(params))
    elif op in ("reflect", "symmetry_fold"):
        arr = np.asarray(params[:3], dtype=np.float64)
        ln = float(np.linalg.norm(arr))
        if ln < 1e-9:
            raise ValueError("zero reflection normal")
        arr = arr / ln
        pp = tuple(_f32(v) for v in (*arr, float(params[3])))
    elif op == "mirror_x":
        pp = ()
    else:
        pp = tuple(_f32(v) for v in params)
        if len(pp) != sg.PARAM_COUNTS[op]:
            raise ValueError(f"transform param count for {op}")
        if op in ("scale_uniform", "scale_anisotropic", "repeat_translate") and any(v <= 1e-9 for v in pp):
            raise ValueError("transform scale/period must be positive")
        if op == "repeat_radial" and (pp[0] < 2.0 or abs(pp[0] - round(pp[0])) > 1e-6):
            raise ValueError("repeat_radial sectors must be integer >=2")
    return ("xform", op, pp, child)


def residual(child: tuple, center: Sequence[float], half: Sequence[float], blend: float,
             coeffs: Sequence[float]) -> tuple:
    if len(coeffs) != 10:
        raise ValueError("residual requires 10 coefficients")
    c = [_f32(v) for v in center]
    h = [max(_f32(v), 1e-4) for v in half]
    b = _f32(np.clip(blend, 0.02, 0.45))
    cc = [_f32(v) for v in coeffs]
    return ("resid", tuple(c), tuple(h), b, tuple(cc), child)


def const(value: float) -> tuple:
    return ("const", _f32(value))


def param_ast(idx: int) -> tuple:
    return ("param", int(idx))


def template(body: tuple, args: Sequence[float], xf: Sequence[float] = ()) -> tuple:
    x = tuple(_f32(v) for v in (xf if len(xf) == 9 else (0, 0, 0, 1, 0, 0, 0, 1, 0)))
    return ("tpl", canonical_body(body), tuple(_f32(a) for a in args), x)


def canonical_body(ast: tuple) -> tuple:
    """Canonicalise a template body with parameter placeholders."""
    tag = ast[0]
    if tag == "param":
        return ast
    if tag == "prim":
        op = ast[1]; params = ast[2]
        vals = []
        for p in params:
            if isinstance(p, tuple) and p and p[0] == "param":
                vals.append(("param", int(p[1])))
            else:
                vals.append(_f32(p))
        # canonicalize only when no placeholder is present
        if all(isinstance(v, float) for v in vals):
            cp = sg.canonical_primitive_params(op, vals)
            return ("prim", op, tuple(_f32(v) for v in cp))
        return ("prim", op, tuple(vals))
    if tag == "const":
        if isinstance(ast[1], tuple):
            return ast
        return ("const", _f32(ast[1]))
    if tag == "comb":
        op, params, a, b = ast[1], ast[2], ast[3], ast[4]
        ca, cb = canonical_body(a), canonical_body(b)
        if op in ("union", "intersect", "smooth_union", "smooth_intersect", "add"):
            if repr(cb) < repr(ca):
                ca, cb = cb, ca
        return ("comb", op, tuple(_f32(v) for v in params), ca, cb)
    if tag == "xform":
        op, params, child = ast[1], ast[2], ast[3]
        cc = canonical_body(child)
        if op == "rotate":
            return ("xform", op, tuple(_f32(v) for v in sg.normalize_quat(params)), cc)
        if op in ("reflect", "symmetry_fold"):
            arr = np.asarray(params[:3], dtype=np.float64)
            n = float(np.linalg.norm(arr))
            if n < 1e-9:
                raise ValueError("zero normal")
            arr = arr / n
            return ("xform", op, tuple(_f32(v) for v in (*arr, float(params[3]))), cc)
        return ("xform", op, tuple(_f32(v) for v in params), cc)
    if tag == "resid":
        c, h, b, coeffs, child = ast[1], ast[2], ast[3], ast[4], ast[5]
        return ("resid", tuple(_f32(v) for v in c), tuple(max(_f32(v), 1e-4) for v in h),
                _f32(np.clip(float(b), 0.02, 0.45)), tuple(_f32(v) for v in coeffs), canonical_body(child))
    if tag == "tpl":
        return ("tpl", canonical_body(ast[1]), tuple(_f32(v) for v in ast[2]), tuple(_f32(v) for v in ast[3]))
    raise ValueError(f"unknown AST tag {tag!r}")


def ast_node_count(ast: tuple) -> int:
    tag = ast[0]
    if tag == "param" or tag in ("prim", "const"):
        return 1
    if tag == "comb":
        return 1 + ast_node_count(ast[3]) + ast_node_count(ast[4])
    if tag == "xform" or tag == "resid":
        return 1 + ast_node_count(ast[-1])
    if tag == "tpl":
        return 1 + ast_node_count(ast[1])
    return 1


def ast_to_string(ast: tuple) -> str:
    return repr(ast)


# ---------------------------------------------------------------------------
# Genome
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Genome:
    tree: tuple
    param_bits: int = 16  # 16 (FP16-like storage) or 32 (FP32 exact)

    def __post_init__(self):
        object.__setattr__(self, "tree", canonical_body(self.tree))
        if self.param_bits not in (16, 32):
            raise ValueError("param_bits must be 16 or 32")

    def structural_hash(self) -> str:
        # Hash canonical quantized storage bytes so structurally identical
        # candidates deduplicate even after FP16/FP32 parameter quantization.
        return hashlib.sha256(serialize_genome(self)).hexdigest()

    def key(self) -> str:
        return self.structural_hash()

    def with_tree(self, tree: tuple) -> "Genome":
        return Genome(tree, param_bits=self.param_bits)

    def compile(self) -> sg.Program:
        prog, info = compile_ast(self.tree, self.param_bits)
        return prog

    def validate(self, bounds: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        return validate_genome(self, bounds=bounds)

    def export_bytes(self, param_bits: Optional[int] = None) -> bytes:
        return serialize_genome(self, param_bits=param_bits)

    def export_program(self) -> sg.Program:
        return self.compile()

    def ast_size(self) -> int:
        return ast_node_count(self.tree)

    def stats(self) -> Dict[str, Any]:
        try:
            prog = self.compile()
            st = prog.stats()
            return {**st, "ast_nodes": self.ast_size(), "param_bits": self.param_bits}
        except Exception:
            return {"valid": False, "ast_nodes": self.ast_size(), "param_bits": self.param_bits}


# ---------------------------------------------------------------------------
# AST -> Program compilation
# ---------------------------------------------------------------------------

def _collect_template_bodies(ast: tuple, out: List[tuple]) -> None:
    tag = ast[0]
    if tag == "tpl":
        body = ast[1]
        if body not in out:
            out.append(body)
        # template bodies may themselves not contain templates
    elif tag == "comb":
        _collect_template_bodies(ast[3], out)
        _collect_template_bodies(ast[4], out)
    elif tag in ("xform", "resid"):
        _collect_template_bodies(ast[-1], out)


def _max_param_index(ast: tuple) -> int:
    tag = ast[0]
    if tag == "param":
        return int(ast[1])
    if tag == "prim":
        mx = -1
        for p in ast[2]:
            if isinstance(p, tuple) and p and p[0] == "param":
                mx = max(mx, int(p[1]))
        return mx
    if tag == "comb":
        return max(_max_param_index(ast[3]), _max_param_index(ast[4]))
    if tag in ("xform", "resid"):
        return _max_param_index(ast[-1])
    if tag == "tpl":
        return _max_param_index(ast[1])
    return -1


def _compile_template_body(body: tuple, num_params: int) -> Tuple[List[sg.Node], int]:
    nodes: List[sg.Node] = []
    memo: Dict[tuple, int] = {}

    def add(nd: sg.Node) -> int:
        key = (nd.kind, nd.op, nd.children, tuple(repr(p) for p in nd.params))
        if key in memo:
            return memo[key]
        idx = len(nodes)
        nodes.append(nd)
        memo[key] = idx
        return idx

    def rec(a: tuple) -> int:
        tag = a[0]
        if tag == "param":
            return add(sg.Node("const", "const", (), (sg.ParamRef(int(a[1])),)))
        if tag == "const":
            val = a[1]
            if isinstance(val, tuple):
                return add(sg.Node("const", "const", (), (sg.ParamRef(int(val[1])),)))
            return add(sg.Node("const", "const", (), (_f32(val),)))
        if tag == "prim":
            op = a[1]; params = []
            for p in a[2]:
                if isinstance(p, tuple) and p and p[0] == "param":
                    params.append(sg.ParamRef(int(p[1])))
                else:
                    params.append(_f32(p))
            if len(params) != sg.PARAM_COUNTS[op]:
                raise ValueError("primitive parameter count")
            return add(sg.Node("primitive", op, (), tuple(params)))
        if tag == "comb":
            op, params, left, right = a[1], a[2], a[3], a[4]
            cl, cr = rec(left), rec(right)
            if op in ("union", "intersect", "smooth_union", "smooth_intersect", "add"):
                if nodes[cr].canonical_key([], lambda p: repr(p)) < nodes[cl].canonical_key([], lambda p: repr(p)):
                    cl, cr = cr, cl
            k = float(params[0]) if params else 0.0
            p = (_f32(k),) if op in sg.COMBINE_K_PARAM else ()
            return add(sg.Node("combine", op, (cl, cr), p))
        if tag == "xform":
            op, params, child = a[1], a[2], a[3]
            cc = rec(child)
            if op == "rotate":
                pp = tuple(_f32(v) for v in sg.normalize_quat(params))
            elif op in ("reflect", "symmetry_fold"):
                arr = np.asarray(params[:3], dtype=np.float64); arr = arr / max(np.linalg.norm(arr), 1e-12)
                pp = tuple(_f32(v) for v in (*arr, float(params[3])))
            else:
                pp = tuple(_f32(v) for v in params)
            return add(sg.Node("transform", op, (cc,), pp))
        if tag == "resid":
            c, h, blend, coeffs, child = a[1], a[2], a[3], a[4], a[5]
            cc = rec(child)
            params = tuple(_f32(v) for v in list(c) + list(h) + [float(blend)] + list(coeffs))
            return add(sg.Node("residual", "local_poly", (cc,), params))
        if tag == "tpl":
            raise ValueError("nested templates are not supported")
        raise ValueError(f"unknown template AST {tag}")

    root = rec(body)
    return nodes, root


_COMPILE_CACHE: Dict[Tuple[str, int], Tuple[sg.Program, Dict[str, Any]]] = {}


def compile_ast(tree: tuple, param_bits: int = 16) -> Tuple[sg.Program, Dict[str, Any]]:
    key = (repr(tree), int(param_bits))
    if key in _COMPILE_CACHE:
        prog, info = _COMPILE_CACHE[key]
        return prog, info
    # ensure params quantized to requested storage precision before execution
    tree_q = _quantize_tree(tree, param_bits)
    bodies: List[tuple] = []
    _collect_template_bodies(tree_q, bodies)
    bodies_sorted = sorted(set(bodies), key=lambda b: repr(b))
    defs: List[sg.Definition] = []
    body_to_id: Dict[str, int] = {}
    for di, body in enumerate(bodies_sorted):
        n_prm = _max_param_index(body) + 1
        if n_prm > 16:
            raise ValueError("template parameter count exceeds bound")
        nodes, root = _compile_template_body(body, n_prm)
        d = sg.Definition(name=f"t{di}", num_params=n_prm, root=root, nodes=nodes)
        d.validate()
        defs.append(d)
        body_to_id[repr(body)] = di
    b = sg.ProgramBuilder(definitions=defs)

    def rec(a: tuple) -> int:
        tag = a[0]
        if tag == "param":
            raise ValueError("free parameter outside template")
        if tag == "const":
            if isinstance(a[1], tuple):
                raise ValueError("free param in const")
            return b.const(a[1])
        if tag == "prim":
            if any(isinstance(p, tuple) for p in a[2]):
                raise ValueError("free param in primitive")
            return b.primitive(a[1], a[2])
        if tag == "comb":
            op, params, left, right = a[1], a[2], a[3], a[4]
            cl, cr = rec(left), rec(right)
            k = float(params[0]) if params else None
            return b.combine(op, cl, cr, k)
        if tag == "xform":
            op, params, child = a[1], a[2], a[3]
            return b.transform(op, rec(child), params)
        if tag == "resid":
            c, h, bl, coeffs, child = a[1], a[2], a[3], a[4], a[5]
            return b.residual(rec(child), c, h, bl, coeffs)
        if tag == "tpl":
            body, args, xf = a[1], a[2], a[3]
            di = body_to_id[repr(body)]
            return b.call(di, args, xf)
        raise ValueError(f"unknown AST tag {tag}")

    root_id = rec(tree_q)
    prog = b.build(root_id, bounds=DEFAULT_BOUNDS)
    v = prog.validate(bounds=DEFAULT_BOUNDS)
    info = {"definitions": len(defs), "ast_nodes": ast_node_count(tree_q),
            "param_bits": param_bits, "valid": bool(v.get("valid"))}
    _COMPILE_CACHE[key] = (prog, info)
    return prog, info


def _quantize_num(x, bits: int):
    if isinstance(x, tuple):
        return x
    if bits == 16:
        return float(np.float16(float(x)))
    return _f32(float(x))


def _quantize_tree(a: tuple, bits: int) -> tuple:
    tag = a[0]
    if tag == "param":
        return a
    if tag == "prim":
        vals = []
        for p in a[2]:
            if isinstance(p, tuple):
                vals.append(p)
            else:
                vals.append(_quantize_num(p, bits))
        # validate concrete primitives after quantization
        if all(isinstance(v, float) for v in vals):
            vals = list(sg.canonical_primitive_params(a[1], vals))
            vals = [_quantize_num(v, bits) for v in vals]
            # check canonical again (radius can hit zero after quantizing tiny value)
            vals = list(sg.canonical_primitive_params(a[1], [max(_f32(v), 1e-3) if i >= 3 and a[1] != "plane" else _f32(v) for i, v in enumerate(vals)]))
        return ("prim", a[1], tuple(vals))
    if tag == "const":
        if isinstance(a[1], tuple):
            return a
        return ("const", _quantize_num(a[1], bits))
    if tag == "comb":
        return ("comb", a[1], tuple(_quantize_num(v, bits) for v in a[2]),
                _quantize_tree(a[3], bits), _quantize_tree(a[4], bits))
    if tag == "xform":
        return ("xform", a[1], tuple(_quantize_num(v, bits) for v in a[2]), _quantize_tree(a[3], bits))
    if tag == "resid":
        return ("resid", tuple(_quantize_num(v, bits) for v in a[1]),
                tuple(max(_quantize_num(v, bits), 1e-3) for v in a[2]), _quantize_num(a[3], bits),
                tuple(_quantize_num(v, bits) for v in a[4]), _quantize_tree(a[5], bits))
    if tag == "tpl":
        return ("tpl", _quantize_tree(a[1], bits), tuple(_quantize_num(v, bits) for v in a[2]),
                tuple(_quantize_num(v, bits) for v in a[3]))
    raise ValueError(tag)


def validate_genome(genome: Genome, bounds: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    bounds = dict(bounds or DEFAULT_BOUNDS)
    reason = []
    prog = None
    try:
        if ast_node_count(genome.tree) > MAX_AST_NODES:
            reason.append("ast_node_limit")
        prog = genome.compile()
        v = prog.validate(bounds=bounds)
        st = prog.stats()
        if st["flat_nodes"] > bounds["max_flat_nodes"]:
            reason.append("flat_node_limit")
        if st["flat_depth"] > 12:
            reason.append("depth_limit")
        raw = serialize_genome(genome)
        if len(raw) > bounds["max_serialized_bytes"]:
            reason.append("serialized_bytes_limit")
        # numeric sanity on a few fixed points
        P = np.array([[0.0, 0.0, 0.0], [0.25, -0.15, 0.1], [-0.3, 0.2, -0.1]], dtype=np.float64)
        f, g = prog.eval(P, gradient=True)
        if not (np.all(np.isfinite(f)) and np.all(np.isfinite(g))):
            reason.append("nonfinite_evaluation")
        comp, comp_stats = spc.compile_program(prog)
        return {
            "valid": len(reason) == 0,
            "reasons": reason,
            "program": prog,
            "compiled": comp,
            "compiled_stats": comp_stats,
            "program_stats": st,
            "bytes": len(raw),
        }
    except Exception as exc:
        return {"valid": False, "reasons": reason + [f"compile_error:{type(exc).__name__}:{exc}"],
                "program": None, "bytes": 10_000}


# ---------------------------------------------------------------------------
# Compact deterministic serialization with CRC32
# ---------------------------------------------------------------------------

MAGIC = b"EVO1"
TAG_CODES = {"prim": 1, "comb": 2, "xform": 3, "resid": 4, "const": 5, "param": 6, "tpl": 7}
CODE_TAGS = {v: k for k, v in TAG_CODES.items()}


def _enc_num(x: float, bits: int) -> bytes:
    if bits == 16:
        return struct.pack("<e", float(x))
    return struct.pack("<f", float(x))


def _dec_num(buf: bytes, off: int, bits: int):
    if bits == 16:
        v = float(struct.unpack_from("<e", buf, off)[0]); return v, off + 2
    v = float(struct.unpack_from("<f", buf, off)[0]); return v, off + 4


def _enc_tree(ast: tuple, bits: int, body_to_id: Dict[str, int]) -> bytes:
    out = bytearray()
    tag = ast[0]
    out.append(TAG_CODES[tag])
    if tag == "param":
        out += struct.pack("<H", int(ast[1]))
    elif tag == "const":
        if isinstance(ast[1], tuple):
            out.append(1)
            out += struct.pack("<H", int(ast[1][1]))
        else:
            out.append(0)
            out += _enc_num(ast[1], bits)
    elif tag == "prim":
        op = ast[1]
        out.append(sg.PRIMITIVES.index(op))
        out += struct.pack("<B", len(ast[2]))
        for p in ast[2]:
            if isinstance(p, tuple):
                out.append(1); out += struct.pack("<H", int(p[1]))
            else:
                out.append(0); out += _enc_num(p, bits)
    elif tag == "comb":
        op = ast[1]
        out.append(sg.COMBINE_OPS.index(op))
        out += struct.pack("<B", len(ast[2]))
        for prm in ast[2]:
            out += _enc_num(prm, bits)
        out += _enc_tree(ast[3], bits, body_to_id)
        out += _enc_tree(ast[4], bits, body_to_id)
    elif tag == "xform":
        op = ast[1]
        out.append(sg.TRANSFORM_OPS.index(op))
        params = ast[2]
        out += struct.pack("<B", len(params))
        for p in params:
            out += _enc_num(p, bits)
        out += _enc_tree(ast[3], bits, body_to_id)
    elif tag == "resid":
        params = tuple(ast[1]) + tuple(ast[2]) + (float(ast[3]),) + tuple(ast[4])
        out += struct.pack("<B", len(params))
        for p in params:
            out += _enc_num(p, bits)
        out += _enc_tree(ast[5], bits, body_to_id)
    elif tag == "tpl":
        body, args, xf = ast[1], ast[2], ast[3]
        out += struct.pack("<H", body_to_id[repr(body)])
        out += struct.pack("<B", len(args))
        for a in args:
            out += _enc_num(a, bits)
        out += struct.pack("<B", len(xf))
        for v in xf:
            out += _enc_num(v, bits)
    return bytes(out)


def _dec_tree(buf: bytes, off: int, bits: int, bodies: List[tuple]) -> Tuple[tuple, int]:
    tag = CODE_TAGS[buf[off]]; off += 1
    if tag == "param":
        idx = struct.unpack_from("<H", buf, off)[0]; off += 2
        return ("param", idx), off
    if tag == "const":
        flag = buf[off]; off += 1
        if flag == 1:
            idx = struct.unpack_from("<H", buf, off)[0]; off += 2
            return ("const", ("param", idx)), off
        v, off = _dec_num(buf, off, bits)
        return ("const", float(v)), off
    if tag == "prim":
        op = sg.PRIMITIVES[buf[off]]; off += 1
        n = buf[off]; off += 1
        params = []
        for _ in range(n):
            flag = buf[off]; off += 1
            if flag == 1:
                idx = struct.unpack_from("<H", buf, off)[0]; off += 2
                params.append(("param", idx))
            else:
                v, off = _dec_num(buf, off, bits)
                params.append(float(v))
        return ("prim", op, tuple(params)), off
    if tag == "comb":
        op = sg.COMBINE_OPS[buf[off]]; off += 1
        n = buf[off]; off += 1
        params = []
        for _ in range(n):
            v, off = _dec_num(buf, off, bits); params.append(float(v))
        a, off = _dec_tree(buf, off, bits, bodies)
        b, off = _dec_tree(buf, off, bits, bodies)
        return ("comb", op, tuple(params), a, b), off
    if tag == "xform":
        op = sg.TRANSFORM_OPS[buf[off]]; off += 1
        n = buf[off]; off += 1
        params = []
        for _ in range(n):
            v, off = _dec_num(buf, off, bits); params.append(float(v))
        child, off = _dec_tree(buf, off, bits, bodies)
        return ("xform", op, tuple(params), child), off
    if tag == "resid":
        n = buf[off]; off += 1
        params = []
        for _ in range(n):
            v, off = _dec_num(buf, off, bits); params.append(float(v))
        child, off = _dec_tree(buf, off, bits, bodies)
        return ("resid", tuple(params[:3]), tuple(params[3:6]), float(params[6]),
                tuple(params[7:17]), child), off
    if tag == "tpl":
        di = struct.unpack_from("<H", buf, off)[0]; off += 2
        na = buf[off]; off += 1
        args = []
        for _ in range(na):
            v, off = _dec_num(buf, off, bits); args.append(float(v))
        nx = buf[off]; off += 1
        xf = []
        for _ in range(nx):
            v, off = _dec_num(buf, off, bits); xf.append(float(v))
        if di >= len(bodies):
            raise ValueError("template index out of range")
        return ("tpl", bodies[di], tuple(args), tuple(xf)), off
    raise ValueError("unknown serialized AST tag")


def serialize_genome(genome: Genome, param_bits: Optional[int] = None) -> bytes:
    bits = int(param_bits if param_bits is not None else genome.param_bits)
    if bits not in (16, 32):
        raise ValueError("param bits must be 16 or 32")
    tree_q = _quantize_tree(genome.tree, bits)
    bodies: List[tuple] = []
    _collect_template_bodies(tree_q, bodies)
    bodies_sorted = sorted(set(bodies), key=lambda b: repr(b))
    body_to_id = {repr(b): i for i, b in enumerate(bodies_sorted)}
    body = bytearray()
    body += MAGIC
    body += struct.pack("<BBH", 1, bits, 0)
    body += struct.pack("<H", len(bodies_sorted))
    for b in bodies_sorted:
        body += _enc_tree(b, bits, body_to_id)
    body += _enc_tree(tree_q, bits, body_to_id)
    crc = zlib.crc32(bytes(body)) & 0xFFFFFFFF
    return bytes(body) + struct.pack("<I", crc)


def deserialize_genome(data: bytes) -> Genome:
    if len(data) < 12:
        raise ValueError("payload too short")
    if data[:4] != MAGIC:
        raise ValueError("bad magic")
    stored_crc = struct.unpack_from("<I", data, len(data) - 4)[0]
    if (zlib.crc32(data[:-4]) & 0xFFFFFFFF) != stored_crc:
        raise ValueError("CRC32 mismatch")
    off = 4
    ver, bits, flags = struct.unpack_from("<BBH", data, off); off += 4
    if ver != 1 or bits not in (16, 32):
        raise ValueError("unsupported version/precision")
    nbody = struct.unpack_from("<H", data, off)[0]; off += 2
    bodies = []
    for _ in range(nbody):
        b, off = _dec_tree(data, off, bits, bodies)
        bodies.append(b)
    tree, off = _dec_tree(data, off, bits, bodies)
    if off != len(data) - 4:
        raise ValueError("trailing payload bytes")
    return Genome(tree, param_bits=bits)


def from_program(program: sg.Program, param_bits: int = 32) -> Genome:
    """Convert an existing structure Program into an evolved Genome AST."""
    flat = program.flatten()

    def rec(idx: int) -> tuple:
        nd = flat.nodes[idx]
        if nd.kind == "const":
            return ("const", _f32(nd.params[0]))
        if nd.kind == "primitive":
            return prim(nd.op, nd.params)
        if nd.kind == "combine":
            k = float(nd.params[0]) if nd.params else 0.0
            return combine(nd.op, rec(nd.children[0]), rec(nd.children[1]), k)
        if nd.kind == "transform":
            return xform(nd.op, rec(nd.children[0]), nd.params)
        if nd.kind == "residual":
            return residual(rec(nd.children[0]), nd.params[:3], nd.params[3:6], nd.params[6], nd.params[7:17])
        raise ValueError(f"unsupported flat node {nd.kind}")

    return Genome(rec(flat.root), param_bits=param_bits)


# ---------------------------------------------------------------------------
# Wrapper for validation metrics
# ---------------------------------------------------------------------------

class ProgramModel:
    """Adapter exposing an evolved candidate with a metrics-compatible eval API."""
    def __init__(self, genome: Genome):
        self.genome = genome
        prog = genome.compile()
        self.program = prog
        self.compiled, self.compiled_stats = spc.compile_program(prog)
        self.bytes = len(serialize_genome(genome))
        self.param_bits = genome.param_bits
        stats = prog.stats()
        self.coeff_count = int(sum(len(n.params) for n in prog.flatten().nodes if n.kind in ("primitive", "residual")))
        self.nonzero_count = int(self.coeff_count)
        self.model_type = "function"
        self.analytic_gradient = True

    def eval(self, P, gradient: bool = False, stats: bool = False, max_depth: Optional[int] = None):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        if gradient:
            v, g = self.program.eval(P, gradient=True)
            if stats:
                return v, g, {"nodes_visited": 1.0, "traversal_depth": self.compiled_stats.get("depth", 1.0),
                              "residual_evals": float(self.compiled_stats.get("residual_evaluations", 0)),
                              "coeff_accesses": float(self.compiled_stats.get("coefficient_accesses", 0)),
                              "page_touches": 1.0, "fallbacks": 0.0, "points": len(P)}
            return v, g
        v = self.program.eval(P, gradient=False)
        if stats:
            return v, {"nodes_visited": 1.0, "traversal_depth": self.compiled_stats.get("depth", 1.0),
                       "residual_evals": float(self.compiled_stats.get("residual_evaluations", 0)),
                       "coeff_accesses": float(self.compiled_stats.get("coefficient_accesses", 0)),
                       "page_touches": 1.0, "fallbacks": 0.0, "points": len(P)}
        return v


if __name__ == "__main__":
    g = Genome(combine("smooth_union", prim("sphere", (0, 0, 0, 0.35)), prim("box", (0.2, 0, 0, 1, 0, 0, 0, 0.2, 0.15, 0.12)), 0.03))
    print("validate", g.validate()["valid"], "bytes", len(g.export_bytes()))
    b = g.export_bytes(); g2 = deserialize_genome(b)
    P = np.array([[0.0, 0.0, 0.0], [0.3, 0.1, 0.0]])
    print("eval diff", np.max(np.abs(g.compile().eval(P) - g2.compile().eval(P))))
    try:
        bad = bytearray(b); bad[-1] ^= 1; deserialize_genome(bytes(bad)); print("BAD")
    except Exception as e:
        print("reject", e)
