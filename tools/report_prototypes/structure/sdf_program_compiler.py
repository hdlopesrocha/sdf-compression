#!/usr/bin/env python3
"""Bounded structural-program compiler prototype.

Flattens definitions/calls into a topological program, applies constant
folding, transform fusion/identity elimination, common-subexpression
elimination and dead-code elimination, counts derivative propagation and
GPU-oriented execution metrics, and serializes a compact deterministic binary
program with CRC32 and validation.  It does not modify the production C++ or
Vulkan runtime; it targets the same bounded primitive/operator semantics used
by FLDD type 14 and reports where a runtime extension or fold lowering would
be required.
"""
from __future__ import annotations

import hashlib
import math
import struct
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import sdf_grammar as sg

MAGIC_COMPILED = b"SPC1"


@dataclass(frozen=True)
class FlatNode:
    kind: str
    op: str
    children: Tuple[int, ...]
    params: Tuple[float, ...]


def _node_key(nd: FlatNode, child_ids: Sequence[int]) -> str:
    # normalized parameter rounding for CSE key
    ps = ",".join(f"{float(p):.9g}" for p in nd.params)
    return f"{nd.kind}|{nd.op}|{tuple(child_ids)}|{ps}"


def _is_identity_transform(nd: FlatNode) -> bool:
    if nd.kind != "transform":
        return False
    if nd.op == "translate":
        return all(abs(v) < 1e-12 for v in nd.params)
    if nd.op == "rotate":
        q = sg.normalize_quat(nd.params)
        return abs(q[0] - 1.0) < 1e-9 and all(abs(v) < 1e-9 for v in q[1:])
    if nd.op == "scale_uniform":
        return abs(nd.params[0] - 1.0) < 1e-9
    if nd.op == "scale_anisotropic":
        return all(abs(v - 1.0) < 1e-9 for v in nd.params)
    if nd.op == "repeat_radial":
        return abs(nd.params[0] - 1.0) < 1e-9
    return False


def _compose_transform_chain(nodes: List[FlatNode], node_id: int) -> Tuple[Optional[FlatNode], int]:
    """Fuse nested translate/rotate/scale_uniform where exact."""
    nd = nodes[node_id]
    if nd.kind != "transform":
        return None, 0
    # recursive fusion of outer transform with child transform of same family
    child = nodes[nd.children[0]]
    if nd.op == "translate" and child.kind == "transform" and child.op == "translate":
        t = tuple(float(nd.params[i]) + float(child.params[i]) for i in range(3))
        return FlatNode("transform", "translate", child.children, t), 1
    if nd.op == "rotate" and child.kind == "transform" and child.op == "rotate":
        q = sg.quat_mul(nd.params, child.params)
        return FlatNode("transform", "rotate", child.children, q), 1
    if nd.op == "scale_uniform" and child.kind == "transform" and child.op == "scale_uniform":
        s = float(nd.params[0]) * float(child.params[0])
        return FlatNode("transform", "scale_uniform", child.children, (s,)), 1
    return None, 0


def optimize_flat(nodes: Sequence[FlatNode], root: int) -> Tuple[List[FlatNode], int, Dict[str, int]]:
    nodes_list = list(nodes)
    eliminated = 0
    stats = {"constant_fold": 0, "algebraic": 0, "cse": 0, "dce": 0}
    # iterative passes: constant fold/identity/transform fusion + CSE
    changed = True
    while changed:
        changed = False
        new_nodes: List[FlatNode] = []
        memo_map: Dict[int, int] = {}
        cse_key: Dict[str, int] = {}
        for i, nd in enumerate(nodes_list):
            mapped_children = tuple(memo_map[c] for c in nd.children)
            nd2 = FlatNode(nd.kind, nd.op, mapped_children, nd.params)
            # constant folding / identities
            if nd2.kind == "transform" and _is_identity_transform(nd2):
                memo_map[i] = mapped_children[0]; eliminated += 1; stats["algebraic"] += 1; changed = True
                continue
            if nd2.kind == "combine" and nd2.op == "add":
                ca = new_nodes[mapped_children[0]]; cb = new_nodes[mapped_children[1]]
                if ca.kind == "const" and abs(ca.params[0]) < 1e-12:
                    memo_map[i] = mapped_children[1]; eliminated += 1; stats["algebraic"] += 1; changed = True; continue
                if cb.kind == "const" and abs(cb.params[0]) < 1e-12:
                    memo_map[i] = mapped_children[0]; eliminated += 1; stats["algebraic"] += 1; changed = True; continue
                if ca.kind == "const" and cb.kind == "const":
                    val = ca.params[0] + cb.params[0]
                    key = _node_key(FlatNode("const", "const", (), (val,)), ())
                    if key in cse_key:
                        memo_map[i] = cse_key[key]
                    else:
                        nid = len(new_nodes); new_nodes.append(FlatNode("const", "const", (), (float(val),))); cse_key[key] = nid; memo_map[i] = nid
                    eliminated += 1; stats["constant_fold"] += 1; changed = True; continue
            if nd2.kind == "combine" and nd2.op in ("union", "intersect") and mapped_children[0] == mapped_children[1]:
                memo_map[i] = mapped_children[0]; eliminated += 1; stats["algebraic"] += 1; changed = True; continue
            if nd2.kind == "transform":
                fused, did = _compose_transform_chain(new_nodes + [nd2], len(new_nodes))
                # direct check against actual child node in new_nodes
                child_nd = new_nodes[mapped_children[0]]
                if nd2.op == "translate" and child_nd.kind == "transform" and child_nd.op == "translate":
                    t = tuple(float(nd2.params[k]) + float(child_nd.params[k]) for k in range(3))
                    nd2 = FlatNode("transform", "translate", child_nd.children, t)
                    eliminated += 1; stats["algebraic"] += 1; changed = True
                elif nd2.op == "rotate" and child_nd.kind == "transform" and child_nd.op == "rotate":
                    q = sg.quat_mul(nd2.params, child_nd.params)
                    nd2 = FlatNode("transform", "rotate", child_nd.children, q)
                    eliminated += 1; stats["algebraic"] += 1; changed = True
                elif nd2.op == "scale_uniform" and child_nd.kind == "transform" and child_nd.op == "scale_uniform":
                    s = float(nd2.params[0]) * float(child_nd.params[0])
                    nd2 = FlatNode("transform", "scale_uniform", child_nd.children, (s,))
                    eliminated += 1; stats["algebraic"] += 1; changed = True
            if nd2.kind == "residual":
                p = nd2.params
                if all(abs(v) < 1e-15 for v in p[7:17]):
                    memo_map[i] = mapped_children[0]; eliminated += 1; stats["algebraic"] += 1; changed = True; continue
            # CSE
            key = _node_key(nd2, nd2.children)
            if key in cse_key:
                memo_map[i] = cse_key[key]; eliminated += 1; stats["cse"] += 1; changed = True; continue
            nid = len(new_nodes)
            new_nodes.append(nd2); cse_key[key] = nid; memo_map[i] = nid
        # ensure nodes order remains topological (children indices always < parent
        # because we rebuild in original topological order, fuse may point to
        # earlier child indices; safe)
        nodes_list = new_nodes
        root = memo_map[root]
    # dead code elimination
    reachable = set(); stack = [root]
    while stack:
        i = stack.pop()
        if i in reachable:
            continue
        reachable.add(i)
        stack.extend(nodes_list[i].children)
    if len(reachable) < len(nodes_list):
        order = sorted(reachable)
        remap = {old: new for new, old in enumerate(order)}
        nodes_list = [FlatNode(nodes_list[i].kind, nodes_list[i].op,
                               tuple(remap[c] for c in nodes_list[i].children),
                               nodes_list[i].params) for i in order]
        root = remap[root]
        stats["dce"] = len(order)
    # re-validate flat
    # convert to sdf_grammar FlatNode compatible object with same fields
    return [FlatNode(n.kind, n.op, n.children, n.params) for n in nodes_list], root, stats


class CompiledProgram:
    """Linear SSA-like compiled field with bounded instruction/stack metrics."""

    def __init__(self, nodes: Sequence[FlatNode], root: int):
        self.nodes = list(nodes)
        self.root = int(root)
        self.validate()

    def validate(self) -> Dict[str, Any]:
        if len(self.nodes) == 0 or len(self.nodes) > sg.DEFAULT_BOUNDS["max_flat_nodes"]:
            raise ValueError("compiled program node budget invalid")
        if not (0 <= self.root < len(self.nodes)):
            raise ValueError("compiled program root invalid")
        for i, nd in enumerate(self.nodes):
            if nd.kind == "const":
                if nd.children or len(nd.params) != 1 or not math.isfinite(nd.params[0]):
                    raise ValueError("compiled const invalid")
            elif nd.kind == "primitive":
                if nd.children:
                    raise ValueError("compiled primitive children")
                sg.canonical_primitive_params(nd.op, nd.params)
            elif nd.kind == "combine":
                if len(nd.children) != 2 or any(not (0 <= c < i) for c in nd.children):
                    raise ValueError("compiled combine invalid")
                if nd.op not in sg.COMBINE_OPS:
                    raise ValueError("compiled combine op invalid")
            elif nd.kind == "transform":
                if len(nd.children) != 1 or not (0 <= nd.children[0] < i):
                    raise ValueError("compiled transform invalid")
                if nd.op not in sg.TRANSFORM_OPS:
                    raise ValueError("compiled transform op invalid")
                if len(nd.params) != sg.PARAM_COUNTS[nd.op]:
                    raise ValueError("compiled transform params invalid")
            elif nd.kind == "residual":
                if nd.op != "local_poly" or len(nd.children) != 1 or not (0 <= nd.children[0] < i):
                    raise ValueError("compiled residual invalid")
                if len(nd.params) != sg.PARAM_COUNTS["residual"]:
                    raise ValueError("compiled residual params invalid")
            else:
                raise ValueError("unknown compiled node kind")
            if any(not math.isfinite(float(p)) for p in nd.params):
                raise ValueError("non-finite compiled parameter")
        return {"valid": True, "instructions": len(self.nodes)}

    def depth(self) -> int:
        memo: Dict[int, int] = {}
        def rec(i):
            if i in memo:
                return memo[i]
            nd = self.nodes[i]
            d = 0 if not nd.children else 1 + max(rec(c) for c in nd.children)
            memo[i] = d
            return d
        return rec(self.root)

    def stats(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        primitive_evals = 0; combines = 0; transforms = 0; residuals = 0
        deriv_ops = 0
        for nd in self.nodes:
            key = f"{nd.kind}:{nd.op}"
            counts[key] = counts.get(key, 0) + 1
            if nd.kind == "primitive":
                primitive_evals += 1; deriv_ops += 2
            elif nd.kind == "combine":
                combines += 1; deriv_ops += 3
            elif nd.kind == "transform":
                transforms += 1; deriv_ops += 2
            elif nd.kind == "residual":
                residuals += 1; deriv_ops += 6
        # register demand estimated from live values (max frontier width) rather
        # than tree depth alone
        frontier = [0] * len(self.nodes)
        last_use: Dict[int, int] = {}
        for i, nd in enumerate(self.nodes):
            for c in nd.children:
                last_use[c] = i
        live = 0; max_live = 0
        for i, nd in enumerate(self.nodes):
            live += 1
            max_live = max(max_live, live)
            for c in nd.children:
                if last_use.get(c) == i:
                    live -= 1
        type14_requiring = []
        type14_supported = {"primitive", "combine", "const"}
        for nd in self.nodes:
            if nd.kind == "primitive" or nd.kind == "combine":
                continue
            if nd.kind == "residual":
                continue  # maps to FLDD polynomial residual instruction
            if nd.kind == "transform" and nd.op in ("translate", "rotate", "scale_uniform", "mirror_x", "reflect"):
                continue  # foldable into primitive center/quaternion/scale or fold flags
            type14_requiring.append(f"{nd.kind}:{nd.op}")
        return {
            "instructions": len(self.nodes),
            "depth": self.depth(),
            "op_counts": dict(sorted(counts.items())),
            "primitive_evaluations": int(primitive_evals),
            "combine_operations": int(combines),
            "transform_operations": int(transforms),
            "residual_evaluations": int(residuals),
            "analytic_gradient_operations": int(deriv_ops),
            "estimated_register_demand": int(max(1, max_live)),
            "coefficient_accesses": int(sum(len(n.params) for n in self.nodes if n.kind in ("primitive", "residual"))),
            "type14_lowering_requires_fold_flags_or_extension": sorted(set(type14_requiring)),
            "type14_subset_compatible_after_lowering": len(set(type14_requiring)) == 0,
        }

    def eval(self, P: np.ndarray, gradient: bool = False):
        # convert to sdf_grammar FlatProgram for execution
        fg_nodes = [sg.FlatNode(n.kind, n.op, n.children, n.params) for n in self.nodes]
        fp = sg.FlatProgram(fg_nodes, self.root)
        return fp.eval(P, gradient=gradient)


def compile_program(prog: sg.Program) -> Tuple[CompiledProgram, Dict[str, Any]]:
    flat = prog.flatten()
    nodes = [FlatNode(n.kind, n.op, n.children, n.params) for n in flat.nodes]
    root = flat.root
    before = len(nodes)
    opt_nodes, opt_root, stats = optimize_flat(nodes, root)
    compiled = CompiledProgram(opt_nodes, opt_root)
    cs = compiled.stats()
    return compiled, {
        "nodes_before_optimization": before,
        "nodes_after_optimization": len(opt_nodes),
        "nodes_eliminated": before - len(opt_nodes),
        "pass_eliminations": stats,
        **cs,
    }


def serialize_compiled(compiled: CompiledProgram) -> bytes:
    body = bytearray()
    body += struct.pack("<II", len(compiled.nodes), compiled.root)
    for nd in compiled.nodes:
        key = ("residual", "local_poly") if nd.kind == "residual" else ("const", "const") if nd.kind == "const" else (nd.kind, nd.op)
        if key not in sg.OPCODES:
            raise ValueError(f"cannot serialize compiled op {nd.kind}:{nd.op}")
        body.append(sg.OPCODES[key])
        body.append(len(nd.children))
        for c in nd.children:
            body += struct.pack("<I", int(c))
        body.append(len(nd.params))
        for p in nd.params:
            body += struct.pack("<f", float(p))
    header = MAGIC_COMPILED + struct.pack("<II", 1, len(body))
    crc = zlib.crc32(header + body) & 0xFFFFFFFF
    return header + struct.pack("<I", crc) + bytes(body)


def deserialize_compiled(data: bytes) -> CompiledProgram:
    if len(data) < 16 or data[:4] != MAGIC_COMPILED:
        raise ValueError("bad compiled program magic/truncated")
    version, body_len = struct.unpack_from("<II", data, 4)
    if version != 1:
        raise ValueError("unsupported compiled version")
    crc_stored = struct.unpack_from("<I", data, 12)[0]
    body = bytes(data[16:])
    if len(body) != body_len:
        raise ValueError("compiled program length mismatch")
    if (zlib.crc32(data[:12] + body) & 0xFFFFFFFF) != crc_stored:
        raise ValueError("compiled program CRC mismatch")
    off = 0
    nnodes, root = struct.unpack_from("<II", body, off); off += 8
    if nnodes > sg.DEFAULT_BOUNDS["max_flat_nodes"]:
        raise ValueError("compiled node budget exceeded")
    nodes = []
    for _ in range(nnodes):
        opcode = body[off]; off += 1
        key = sg.OPCODE_LOOKUP.get(opcode)
        if key is None:
            raise ValueError("unknown compiled opcode")
        nchild = body[off]; off += 1
        children = []
        for _ in range(nchild):
            children.append(struct.unpack_from("<I", body, off)[0]); off += 4
        nparam = body[off]; off += 1
        params = []
        for _ in range(nparam):
            params.append(float(struct.unpack_from("<f", body, off)[0])); off += 4
        kind, op = key
        nodes.append(FlatNode(kind, op, tuple(children), tuple(params)))
    if off != len(body):
        raise ValueError("compiled trailing bytes")
    return CompiledProgram(nodes, root)
