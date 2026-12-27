"""Real optimization passes for the typed SDF-IR prototype.

Passes implemented:
  * semantic/type/domain validation (delegates to Graph.validate)
  * constant folding
  * simple algebraic simplification / identities
  * canonicalization (hard commutative/associative/idempotent ops,
    smooth-k=0 lowering, polynomial term normalization, transform normalization)
  * CSE / hash-consing rebuild
  * dead-code elimination (DCE)
  * forward-mode derivative/gradient compilation (symbolic dual propagation)
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Dict, Tuple

from sdf_ir import SCALAR, VEC3, Graph, OPS, canon_params
from lower import EPS, fold_const_op


def _const_scalar(graph: Graph, nid: int):
    n = graph.nodes[nid]
    if n.op == "const":
        return float(n.params[0])
    return None


def _const_vec(graph: Graph, nid: int):
    n = graph.nodes[nid]
    if n.op == "vconst":
        return tuple(float(x) for x in n.params)
    return None


def _same(graph_a: Graph, ida: int, graph_b: Graph, idb: int) -> bool:
    return graph_a.nodes[ida].digest == graph_b.nodes[idb].digest


# ---------------------------------------------------------------------------
# Constant folding
# ---------------------------------------------------------------------------
def pass_constant_fold(graph: Graph) -> Tuple[Graph, Dict]:
    new = Graph(intern=graph.intern)
    mapping: Dict[int, int] = {}
    folded_scalar = 0
    folded_vec = 0
    for node in graph.nodes:
        args = tuple(mapping[a] for a in node.args)
        arg_vals = []
        all_const = True
        for a in args:
            an = new.nodes[a]
            if an.op == "const":
                arg_vals.append(float(an.params[0]))
            elif an.op == "vconst":
                arg_vals.append(tuple(float(x) for x in an.params))
            else:
                all_const = False
                break
        if all_const and node.op != "gradient":
            val = fold_const_op(node.op, arg_vals, node.params)
            if val is not None:
                if node.out_type == SCALAR and isinstance(val, (int, float)) and math.isfinite(float(val)):
                    mapping[node.id] = new.add("const", (), (float(val),))
                    folded_scalar += 1
                    continue
                if node.out_type == VEC3 and isinstance(val, tuple) and len(val) == 3 and all(
                        math.isfinite(float(x)) for x in val):
                    mapping[node.id] = new.add("vconst", (), tuple(float(x) for x in val))
                    folded_vec += 1
                    continue
        mapping[node.id] = new.add(node.op, args, node.params)
    new.roots = {k: mapping[v] for k, v in graph.roots.items()}
    return new, {
        "nodes_before": len(graph.nodes),
        "nodes_after": len(new.nodes),
        "folded_scalar_nodes": folded_scalar,
        "folded_vector_nodes": folded_vec,
        "folded_total": folded_scalar + folded_vec,
    }


# ---------------------------------------------------------------------------
# Algebraic simplification (identities and local rules)
# ---------------------------------------------------------------------------
def pass_algebraic_simplify(graph: Graph) -> Tuple[Graph, Dict]:
    new = Graph(intern=graph.intern)
    mapping: Dict[int, int] = {}
    counts = defaultdict(int)

    def mk(op, args=(), params=()):
        return new.add(op, args, params)

    for node in graph.nodes:
        op = node.op
        args = tuple(mapping[a] for a in node.args)
        res = None
        if op == "add":
            a, b = args
            ca, cb = _const_scalar(new, a), _const_scalar(new, b)
            if cb == 0.0:
                res, rule = a, "add_zero_right"
            elif ca == 0.0:
                res, rule = b, "add_zero_left"
            else:
                rule = None
        elif op == "sub":
            a, b = args
            ca, cb = _const_scalar(new, a), _const_scalar(new, b)
            if cb == 0.0:
                res, rule = a, "sub_zero_right"
            elif _same(new, a, new, b):
                res, rule = mk("const", (), (0.0,)), "sub_self"
            elif ca == 0.0:
                res, rule = mk("neg", (b,)), "zero_sub"
            else:
                rule = None
        elif op == "mul":
            a, b = args
            ca, cb = _const_scalar(new, a), _const_scalar(new, b)
            if ca == 0.0 or cb == 0.0:
                res, rule = mk("const", (), (0.0,)), "mul_zero"
            elif cb == 1.0:
                res, rule = a, "mul_one_right"
            elif ca == 1.0:
                res, rule = b, "mul_one_left"
            elif cb == -1.0:
                res, rule = mk("neg", (a,)), "mul_neg_one_right"
            elif ca == -1.0:
                res, rule = mk("neg", (b,)), "mul_neg_one_left"
            else:
                rule = None
        elif op == "div":
            a, b = args
            ca, cb = _const_scalar(new, a), _const_scalar(new, b)
            if cb == 1.0:
                res, rule = a, "div_one"
            elif ca == 0.0 and cb != 0.0:
                res, rule = mk("const", (), (0.0,)), "zero_div"
            else:
                rule = None
        elif op == "neg":
            (a,) = args
            ca = _const_scalar(new, a)
            if ca is not None:
                res, rule = mk("const", (), (-ca,)), "neg_const"
            elif new.nodes[a].op == "neg":
                res, rule = new.nodes[a].args[0], "double_neg"
            else:
                rule = None
        elif op == "abs":
            (a,) = args
            ca = _const_scalar(new, a)
            if ca is not None:
                res, rule = mk("const", (), (abs(ca),)), "abs_const"
            elif new.nodes[a].op == "abs":
                res, rule = a, "abs_idempotent"
            else:
                rule = None
        elif op in ("min", "max"):
            a, b = args
            if _same(new, a, new, b):
                res, rule = a, f"{op}_idempotent"
            else:
                ca, cb = _const_scalar(new, a), _const_scalar(new, b)
                if ca is not None and cb is not None:
                    val = min(ca, cb) if op == "min" else max(ca, cb)
                    res, rule = mk("const", (), (val,)), f"{op}_const"
                else:
                    rule = None
        elif op == "clamp":
            (a,) = args
            lo, hi = float(node.params[0]), float(node.params[1])
            ca = _const_scalar(new, a)
            if ca is not None:
                res, rule = mk("const", (), (min(max(ca, lo), hi),)), "clamp_const"
            elif lo == hi:
                res, rule = mk("const", (), (lo,)), "clamp_degenerate"
            else:
                rule = None
        elif op == "offset":
            (a,) = args
            c = float(node.params[0])
            ca = _const_scalar(new, a)
            if c == 0.0:
                res, rule = a, "offset_zero"
            elif ca is not None:
                res, rule = mk("const", (), (ca + c,)), "offset_const"
            else:
                rule = None
        elif op == "sign":
            (a,) = args
            ca = _const_scalar(new, a)
            if ca is not None:
                val = 1.0 if ca > 0 else (-1.0 if ca < 0 else 0.0)
                res, rule = mk("const", (), (val,)), "sign_const"
            elif new.nodes[a].op == "sign":
                res, rule = a, "sign_idempotent"
            else:
                rule = None
        elif op == "sqrt":
            (a,) = args
            ca = _const_scalar(new, a)
            if ca is not None and ca >= 0.0:
                res, rule = mk("const", (), (math.sqrt(ca),)), "sqrt_const"
            else:
                rule = None
        elif op == "union":
            a, b = args
            if _same(new, a, new, b):
                res, rule = a, "union_idempotent"
            else:
                rule = None
        elif op == "intersect":
            a, b = args
            if _same(new, a, new, b):
                res, rule = a, "intersect_idempotent"
            else:
                rule = None
        elif op == "residual":
            parent, delta = args
            cd = _const_scalar(new, delta)
            cp = _const_scalar(new, parent)
            mode = node.params[0]
            if mode == "add" and cd == 0.0:
                res, rule = parent, "residual_zero_delta"
            elif mode == "mul" and cd == 0.0:
                res, rule = parent, "residual_mul_zero_delta"
            elif mode == "mul" and cp == 0.0:
                res, rule = mk("const", (), (0.0,)), "residual_mul_zero_parent"
            else:
                rule = None
        elif op == "vcomp":
            (v,) = args
            axis = int(node.params[0])
            if new.nodes[v].op == "vec3":
                res, rule = new.nodes[v].args[axis], "vcomp_vec3"
            else:
                rule = None
        elif op == "vscale":
            v, s = args
            cs = _const_scalar(new, s)
            cvec = _const_vec(new, v)
            if cs == 1.0:
                res, rule = v, "vscale_one"
            elif cs == 0.0:
                res, rule = mk("vconst", (), (0.0, 0.0, 0.0)), "vscale_zero"
            elif new.nodes[v].op == "vscale":
                # vscale(vscale(v, s1), s2) -> vscale(v, s1*s2)
                inner_v, inner_s = new.nodes[v].args
                prod = mk("mul", (inner_s, s))
                res, rule = mk("vscale", (inner_v, prod)), "vscale_combine"
            elif cvec is not None and sum(1 for x in cvec if x in (0.0, 1.0, -1.0)) >= 2:
                # sparse/basis constant vector times scalar -> vec3 (enables sparse folding)
                comps = []
                for c in cvec:
                    if c == 0.0:
                        comps.append(mk("const", (), (0.0,)))
                    elif c == 1.0:
                        comps.append(s)
                    elif c == -1.0:
                        comps.append(mk("neg", (s,)))
                    else:
                        comps.append(mk("mul", (mk("const", (), (c,)), s)))
                res, rule = mk("vec3", tuple(comps)), "vscale_const_vector"
            elif new.nodes[v].op == "vec3" and sum(
                    1 for comp in new.nodes[v].args
                    if _const_scalar(new, comp) in (0.0, 1.0, -1.0)) >= 2:
                # sparse vec3 times scalar -> vec3(scale(a),scale(b),scale(c))
                comps = []
                for comp in new.nodes[v].args:
                    cc = _const_scalar(new, comp)
                    if cc == 0.0:
                        comps.append(mk("const", (), (0.0,)))
                    elif cc == 1.0:
                        comps.append(s)
                    elif cc == -1.0:
                        comps.append(mk("neg", (s,)))
                    else:
                        comps.append(mk("mul", (comp, s)))
                res, rule = mk("vec3", tuple(comps)), "vscale_vec3"
            else:
                rule = None
        elif op == "vadd":
            a, b = args
            ca, cb = _const_vec(new, a), _const_vec(new, b)
            if ca == (0.0, 0.0, 0.0):
                res, rule = b, "vadd_zero_left"
            elif cb == (0.0, 0.0, 0.0):
                res, rule = a, "vadd_zero_right"
            elif new.nodes[a].op == "vec3" and new.nodes[b].op == "vec3":
                ac, bc = new.nodes[a].args, new.nodes[b].args
                # only use componentwise folding when at least one operand is
                # zero on every axis (keeps the instruction count non-increasing)
                if all(_const_scalar(new, x) == 0.0 or _const_scalar(new, y) == 0.0
                       for x, y in zip(ac, bc)):
                    comps = []
                    for x, y in zip(ac, bc):
                        if _const_scalar(new, x) == 0.0:
                            comps.append(y)
                        elif _const_scalar(new, y) == 0.0:
                            comps.append(x)
                        else:
                            comps.append(mk("add", (x, y)))
                    res, rule = mk("vec3", tuple(comps)), "vadd_vec3_sparse"
                else:
                    rule = None
            else:
                rule = None
        elif op == "vsub":
            a, b = args
            cb = _const_vec(new, b)
            if cb == (0.0, 0.0, 0.0):
                res, rule = a, "vsub_zero_right"
            elif _same(new, a, new, b):
                res, rule = mk("vconst", (), (0.0, 0.0, 0.0)), "vsub_self"
            else:
                rule = None
        elif op == "vmul":
            a, b = args
            ca, cb = _const_vec(new, a), _const_vec(new, b)
            if ca == (1.0, 1.0, 1.0):
                res, rule = b, "vmul_one_left"
            elif cb == (1.0, 1.0, 1.0):
                res, rule = a, "vmul_one_right"
            elif ca == (0.0, 0.0, 0.0) or cb == (0.0, 0.0, 0.0):
                res, rule = mk("vconst", (), (0.0, 0.0, 0.0)), "vmul_zero"
            else:
                rule = None
        if res is not None:
            mapping[node.id] = res
            counts[rule] += 1
        else:
            mapping[node.id] = mk(op, args, node.params)
    new.roots = {k: mapping[v] for k, v in graph.roots.items()}
    return new, {
        "nodes_before": len(graph.nodes),
        "nodes_after": len(new.nodes),
        "rewrites_total": int(sum(counts.values())),
        "rewrite_breakdown": dict(sorted(counts.items())),
    }


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------
def _collect_assoc(graph: Graph, op: str, nid: int, out: list):
    node = graph.nodes[nid]
    if node.op == op:
        for a in node.args:
            _collect_assoc(graph, op, a, out)
    else:
        out.append(nid)


def _build_balanced(graph: Graph, op: str, leaves: list) -> int:
    if len(leaves) == 1:
        return leaves[0]
    mid = len(leaves) // 2
    left = _build_balanced(graph, op, leaves[:mid])
    right = _build_balanced(graph, op, leaves[mid:])
    return graph.add(op, (left, right))


def pass_canonicalize(graph: Graph) -> Tuple[Graph, Dict]:
    new = Graph(intern=graph.intern)
    mapping: Dict[int, int] = {}
    counts = defaultdict(int)

    def mk(op, args=(), params=()):
        return new.add(op, args, params)

    for node in graph.nodes:
        op = node.op
        args = tuple(mapping[a] for a in node.args)
        if op in ("add", "mul", "union", "intersect"):
            leaves = []
            for a in args:
                _collect_assoc(new, op, a, leaves)
            original_leaves = len(leaves)
            if op in ("union", "intersect"):
                seen = set()
                dedup = []
                for lid in leaves:
                    d = new.nodes[lid].digest
                    if d not in seen:
                        seen.add(d)
                        dedup.append(lid)
                if len(dedup) != len(leaves):
                    counts[f"{op}_idempotent_dedup"] += len(leaves) - len(dedup)
                leaves = dedup
            elif op in ("add", "mul"):
                const_ids = []
                nonconst = []
                for lid in leaves:
                    if new.nodes[lid].op == "const":
                        const_ids.append(lid)
                    else:
                        nonconst.append(lid)
                if const_ids:
                    vals = [float(new.nodes[c].params[0]) for c in const_ids]
                    if op == "add":
                        acc = float(sum(vals))
                        if acc == 0.0:
                            leaves = nonconst
                            counts["add_const_cancel"] += len(const_ids)
                        else:
                            leaves = nonconst + [mk("const", (), (acc,))]
                    else:
                        acc = 1.0
                        for v in vals:
                            acc *= v
                        if acc == 0.0:
                            mapping[node.id] = mk("const", (), (0.0,))
                            counts["mul_const_zero"] += 1
                            continue
                        if acc == 1.0:
                            leaves = nonconst
                            counts["mul_const_one"] += len(const_ids)
                        else:
                            leaves = nonconst + [mk("const", (), (acc,))]
            if len(leaves) == 0:
                mapping[node.id] = mk("const", (), (0.0,))
                counts[f"{op}_empty"] += 1
                continue
            if len(leaves) == 1:
                mapping[node.id] = leaves[0]
                counts[f"{op}_collapse"] += 1
                continue
            # deterministic structural sort (only for commutative/associative ops)
            leaves = sorted(leaves, key=lambda x: new.nodes[x].digest)
            counts[f"{op}_assoc_flattened"] += max(0, original_leaves - 2)
            mapping[node.id] = _build_balanced(new, op, leaves)
            continue

        if op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
            k = float(node.params[0])
            if k <= 1e-7:
                hard = {"smooth_union": "union", "smooth_intersect": "intersect",
                        "smooth_subtract": "subtract"}[op]
                mapping[node.id] = mk(hard, args, ())
                counts["smooth_k0_lowered"] += 1
                continue
            mapping[node.id] = mk(op, args, node.params)
            continue

        if op == "poly":
            center = node.params[0]
            comb = {}
            for i, j, k, c in node.params[1]:
                key = (int(i), int(j), int(k))
                comb[key] = comb.get(key, 0.0) + float(c)
            terms = []
            zero_dropped = 0
            for (i, j, k), c in sorted(comb.items()):
                if c != 0.0:
                    terms.append((i, j, k, float(c)))
                else:
                    zero_dropped += 1
            if len(comb) != len(node.params[1]):
                counts["poly_terms_combined"] += len(node.params[1]) - len(comb)
            if zero_dropped:
                counts["poly_zero_terms_dropped"] += zero_dropped
            terms.sort(key=lambda t: (t[0], t[1], t[2]))
            if not terms:
                mapping[node.id] = mk("const", (), (0.0,))
                counts["poly_empty_to_const"] += 1
                continue
            if all(i == 0 and j == 0 and k == 0 for i, j, k, _ in terms):
                mapping[node.id] = mk("const", (), (sum(t[3] for t in terms),))
                counts["poly_const_folded"] += 1
                continue
            mapping[node.id] = mk("poly", args, (center, tuple(terms)))
            continue

        if op == "rotate_y":
            angle = float(node.params[0])
            norm = (angle + math.pi) % (2.0 * math.pi) - math.pi
            if abs(norm - angle) > 1e-12:
                counts["rotate_angle_normalized"] += 1
            mapping[node.id] = mk("rotate_y", args, (norm,))
            continue

        mapping[node.id] = mk(op, args, node.params)
    new.roots = {k: mapping[v] for k, v in graph.roots.items()}
    return new, {
        "nodes_before": len(graph.nodes),
        "nodes_after": len(new.nodes),
        "rewrites_total": int(sum(counts.values())),
        "rewrite_breakdown": dict(sorted(counts.items())),
    }


# ---------------------------------------------------------------------------
# CSE / hash-consing rebuild
# ---------------------------------------------------------------------------
def pass_cse(graph: Graph) -> Tuple[Graph, Dict]:
    new = Graph(intern=True)
    mapping: Dict[int, int] = {}
    merged = 0
    for node in graph.nodes:
        args = tuple(mapping[a] for a in node.args)
        before = len(new.nodes)
        nid = new.add(node.op, args, node.params)
        if len(new.nodes) == before:
            merged += 1
        mapping[node.id] = nid
    new.roots = {k: mapping[v] for k, v in graph.roots.items()}
    return new, {
        "nodes_before": len(graph.nodes),
        "nodes_after": len(new.nodes),
        "merged_duplicate_nodes": merged,
        "unique_structural_hashes": len({n.digest for n in new.nodes}),
    }


# ---------------------------------------------------------------------------
# Dead-code elimination
# ---------------------------------------------------------------------------
def pass_dce(graph: Graph) -> Tuple[Graph, Dict]:
    reach = graph.reachable_from_roots()
    new = Graph(intern=graph.intern)
    mapping: Dict[int, int] = {}
    for old in sorted(reach):
        node = graph.nodes[old]
        args = tuple(mapping[a] for a in node.args)
        mapping[old] = new.add(node.op, args, node.params)
    new.roots = {k: mapping[v] for k, v in graph.roots.items()}
    removed = len(graph.nodes) - len(reach)
    return new, {
        "nodes_before": len(graph.nodes),
        "nodes_after": len(new.nodes),
        "dead_nodes_removed": removed,
    }


# ---------------------------------------------------------------------------
# Forward-mode derivative / gradient compilation
# ---------------------------------------------------------------------------
class _DualCompiler:
    """Forward-mode symbolic differentiation over the SDF-IR DAG.

    Computes a dual for each source node:
      scalar dual -> (value node, gradient Vec3 node)
      vec3 dual   -> (value node, (d/dx, d/dy, d/dz) Vec3 row nodes)
    Values are the already-rebuilt destination value nodes; all generated
    derivatives are explicit ordinary IR arithmetic/vector nodes.
    """

    def __init__(self, src: Graph, dst: Graph, mapping: Dict[int, int]):
        self.src = src
        self.dst = dst
        self.mapping = mapping
        self.memo: Dict[int, tuple] = {}
        self.eps = 1e-9

    # builder helpers ------------------------------------------------------
    def c(self, v: float) -> int:
        return self.dst.add("const", (), (float(v),))

    def vc(self, x: float, y: float, z: float) -> int:
        return self.dst.add("vconst", (), (float(x), float(y), float(z)))

    def add(self, op, args=(), params=()):
        return self.dst.add(op, args, params)

    def vec3(self, x, y, z):
        return self.dst.add("vec3", (x, y, z))

    def vadd(self, a, b):
        return self.dst.add("vadd", (a, b))

    def vsub(self, a, b):
        return self.dst.add("vsub", (a, b))

    def vscale(self, v, s):
        return self.dst.add("vscale", (v, s))

    def vdot(self, a, b):
        return self.dst.add("vdot", (a, b))

    def vlen(self, v):
        return self.dst.add("vlen", (v,))

    def vcomp(self, v, axis):
        return self.dst.add("vcomp", (v,), (int(axis),))

    def s(self, op, args=(), params=()):
        return self.dst.add(op, args, params)

    def value(self, src_id: int) -> int:
        if src_id not in self.mapping:
            raise KeyError(f"source node {src_id} was not rebuilt before differentiation")
        return self.mapping[src_id]

    def is_basis_rows(self, rows) -> bool:
        basis = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        for rid, want in zip(rows, basis):
            n = self.dst.nodes[rid]
            if n.op != "vconst" or tuple(float(x) for x in n.params) != want:
                return False
        return True

    def pullback(self, rows, local_grad_vec: int) -> int:
        if self.is_basis_rows(rows):
            return local_grad_vec
        lnode = self.dst.nodes[local_grad_vec]
        if lnode.op == "vscale":
            # pullback is linear in the local gradient coefficients
            inner, scale = lnode.args
            return self.vscale(self.pullback(rows, inner), scale)
        if lnode.op == "vec3":
            comps = lnode.args
        else:
            comps = tuple(self.vcomp(local_grad_vec, axis) for axis in range(3))
        terms = [self.vscale(rows[axis], comps[axis]) for axis in range(3)]
        return self.vadd(self.vadd(terms[0], terms[1]), terms[2])

    # dual evaluation ------------------------------------------------------
    def get_dual(self, nid: int) -> tuple:
        if nid in self.memo:
            return self.memo[nid]
        node = self.src.nodes[nid]
        op = node.op
        if op == "gradient":
            raise RuntimeError("nested gradient nodes are not supported in this prototype")
        val = self.value(nid)

        if op == "coord":
            rows = (self.vc(1, 0, 0), self.vc(0, 1, 0), self.vc(0, 0, 1))
            res = ("v", val, rows)
        elif op == "vconst":
            z = self.vc(0, 0, 0)
            res = ("v", val, (z, z, z))
        elif op == "vec3":
            dx, dy, dz = (self.get_dual(a) for a in node.args)
            res = ("v", val, (dx[2], dy[2], dz[2]))
        elif op in ("vadd", "vsub"):
            du, dv = (self.get_dual(a) for a in node.args)
            comb = self.vadd if op == "vadd" else self.vsub
            rows = tuple(comb(du[2][i], dv[2][i]) for i in range(3))
            res = ("v", val, rows)
        elif op == "vmul":
            du, dv = (self.get_dual(a) for a in node.args)
            uval, vval = du[1], dv[1]
            rows = []
            for i in range(3):
                left = self.vscale(du[2][i], self.vcomp(vval, i))
                right = self.vscale(dv[2][i], self.vcomp(uval, i))
                rows.append(self.vadd(left, right))
            res = ("v", val, tuple(rows))
        elif op == "vscale":
            dv, ds = self.get_dual(node.args[0]), self.get_dual(node.args[1])
            vval, vrows, sval, sgrad = dv[1], dv[2], ds[1], ds[2]
            rows = []
            for i in range(3):
                left = self.vscale(vrows[i], sval)
                right = self.vscale(sgrad, self.vcomp(vval, i))
                rows.append(self.vadd(left, right))
            res = ("v", val, tuple(rows))
        elif op == "vdot":
            du, dv = (self.get_dual(a) for a in node.args)
            uval, vval = du[1], dv[1]
            acc = self.vc(0, 0, 0)
            for i in range(3):
                t1 = self.vscale(du[2][i], self.vcomp(vval, i))
                t2 = self.vscale(dv[2][i], self.vcomp(uval, i))
                acc = self.vadd(acc, self.vadd(t1, t2))
            res = ("s", val, acc)
        elif op == "vlen":
            dv = self.get_dual(node.args[0])
            vval, vrows = dv[1], dv[2]
            acc = self.vc(0, 0, 0)
            for i in range(3):
                acc = self.vadd(acc, self.vscale(vrows[i], self.vcomp(vval, i)))
            guard = self.s("max", (val, self.c(self.eps)))
            grad = self.vscale(acc, self.s("div", (self.c(1.0), guard)))
            res = ("s", val, grad)
        elif op == "vcomp":
            dv = self.get_dual(node.args[0])
            axis = int(node.params[0])
            res = ("s", val, dv[2][axis])
        elif op == "translate":
            dp = self.get_dual(node.args[0])
            res = ("v", val, dp[2])
        elif op == "scale_point":
            dp = self.get_dual(node.args[0])
            sx, sy, sz = (float(x) for x in node.params)
            rows = (self.vscale(dp[2][0], self.c(1.0 / sx)),
                    self.vscale(dp[2][1], self.c(1.0 / sy)),
                    self.vscale(dp[2][2], self.c(1.0 / sz)))
            res = ("v", val, rows)
        elif op == "rotate_y":
            dp = self.get_dual(node.args[0])
            ang = float(node.params[0])
            cc, ss = self.c(math.cos(ang)), self.c(math.sin(ang))
            px, py, pz = dp[2]
            rx = self.vsub(self.vscale(px, cc), self.vscale(pz, ss))
            ry = py
            rz = self.vadd(self.vscale(px, ss), self.vscale(pz, cc))
            res = ("v", val, (rx, ry, rz))
        elif op == "fold_x":
            dp = self.get_dual(node.args[0])
            pval = dp[1]
            sx = self.s("sign", (self.vcomp(pval, 0),))
            rows = (self.vscale(dp[2][0], sx), dp[2][1], dp[2][2])
            res = ("v", val, rows)
        elif op == "repeat":
            dp = self.get_dual(node.args[0])
            res = ("v", val, dp[2])
        elif op == "const":
            res = ("s", val, self.vc(0, 0, 0))
        elif op in ("add", "sub"):
            da, db = (self.get_dual(a) for a in node.args)
            comb = self.vadd if op == "add" else self.vsub
            res = ("s", val, comb(da[2], db[2]))
        elif op == "neg":
            da = self.get_dual(node.args[0])
            res = ("s", val, self.vscale(da[2], self.c(-1.0)))
        elif op == "mul":
            da, db = (self.get_dual(a) for a in node.args)
            term_a = self.vscale(da[2], db[1])
            term_b = self.vscale(db[2], da[1])
            res = ("s", val, self.vadd(term_a, term_b))
        elif op == "div":
            da, db = (self.get_dual(a) for a in node.args)
            num = self.vsub(self.vscale(da[2], db[1]), self.vscale(db[2], da[1]))
            den = self.s("mul", (db[1], db[1]))
            res = ("s", val, self.vscale(num, self.s("div", (self.c(1.0), den))))
        elif op == "abs":
            da = self.get_dual(node.args[0])
            res = ("s", val, self.vscale(da[2], self.s("sign", (da[1],))))
        elif op in ("sign", "lt"):
            res = ("s", val, self.vc(0, 0, 0))
        elif op in ("min", "max"):
            da, db = (self.get_dual(a) for a in node.args)
            w = self.s("lt", (da[1], db[1]))
            one_minus_w = self.s("sub", (self.c(1.0), w))
            if op == "min":
                grad = self.vadd(self.vscale(da[2], w), self.vscale(db[2], one_minus_w))
            else:
                grad = self.vadd(self.vscale(da[2], one_minus_w), self.vscale(db[2], w))
            res = ("s", val, grad)
        elif op == "clamp":
            da = self.get_dual(node.args[0])
            lo, hi = float(node.params[0]), float(node.params[1])
            inside = self.s("mul", (self.s("lt", (self.c(lo), da[1])),
                                    self.s("lt", (da[1], self.c(hi)))))
            res = ("s", val, self.vscale(da[2], inside))
        elif op == "sqrt":
            da = self.get_dual(node.args[0])
            guard = self.s("max", (val, self.c(self.eps)))
            factor = self.s("div", (self.c(1.0), self.s("mul", (self.c(2.0), guard))))
            res = ("s", val, self.vscale(da[2], factor))
        elif op == "offset":
            da = self.get_dual(node.args[0])
            res = ("s", val, da[2])
        elif op == "union":
            da, db = (self.get_dual(a) for a in node.args)
            w = self.s("lt", (da[1], db[1]))
            one_minus_w = self.s("sub", (self.c(1.0), w))
            grad = self.vadd(self.vscale(da[2], w), self.vscale(db[2], one_minus_w))
            res = ("s", val, grad)
        elif op == "intersect":
            da, db = (self.get_dual(a) for a in node.args)
            w = self.s("lt", (da[1], db[1]))
            one_minus_w = self.s("sub", (self.c(1.0), w))
            grad = self.vadd(self.vscale(da[2], one_minus_w), self.vscale(db[2], w))
            res = ("s", val, grad)
        elif op == "subtract":
            da, db = (self.get_dual(a) for a in node.args)
            bneg_val = self.s("neg", (db[1],))
            bneg_grad = self.vscale(db[2], self.c(-1.0))
            w = self.s("lt", (da[1], bneg_val))
            one_minus_w = self.s("sub", (self.c(1.0), w))
            grad = self.vadd(self.vscale(da[2], one_minus_w), self.vscale(bneg_grad, w))
            res = ("s", val, grad)
        elif op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
            da, db = (self.get_dual(a) for a in node.args)
            k = float(node.params[0])
            if k <= 1e-7:
                if op == "smooth_subtract":
                    bneg_val = self.s("neg", (db[1],))
                    bneg_grad = self.vscale(db[2], self.c(-1.0))
                    w = self.s("lt", (da[1], bneg_val))
                    one_minus_w = self.s("sub", (self.c(1.0), w))
                    grad = self.vadd(self.vscale(da[2], one_minus_w),
                                     self.vscale(bneg_grad, w))
                else:
                    w = self.s("lt", (da[1], db[1]))
                    one_minus_w = self.s("sub", (self.c(1.0), w))
                    if op == "smooth_union":
                        grad = self.vadd(self.vscale(da[2], w),
                                         self.vscale(db[2], one_minus_w))
                    else:
                        grad = self.vadd(self.vscale(da[2], one_minus_w),
                                         self.vscale(db[2], w))
                res = ("s", val, grad)
            else:
                av, bv = da[1], db[1]

                def clamp_h(x):
                    return self.s("clamp", (x,), (0.0, 1.0))

                hk = self.c(0.5 / k)
                if op == "smooth_union":
                    # h = clamp(0.5 + 0.5*(b-a)/k, 0, 1); d/da = h, d/db = 1-h
                    h = clamp_h(self.s("add", (self.c(0.5),
                                               self.s("mul", (hk, self.s("sub", (bv, av)))))))
                    grad = self.vadd(self.vscale(da[2], h),
                                     self.vscale(db[2], self.s("sub", (self.c(1.0), h))))
                elif op == "smooth_intersect":
                    h = clamp_h(self.s("add", (self.c(0.5),
                                               self.s("mul", (hk, self.s("sub", (av, bv)))))))
                    grad = self.vadd(self.vscale(da[2], h),
                                     self.vscale(db[2], self.s("sub", (self.c(1.0), h))))
                else:
                    h = clamp_h(self.s("add", (self.c(0.5),
                                               self.s("mul", (hk, self.s("add", (av, bv)))))))
                    grad = self.vsub(self.vscale(da[2], h),
                                     self.vscale(db[2], self.s("sub", (self.c(1.0), h))))
                res = ("s", val, grad)
        elif op == "residual":
            dp, dd = (self.get_dual(a) for a in node.args)
            mode = node.params[0]
            if mode == "add":
                grad = self.vadd(dp[2], dd[2])
            else:
                factor = self.s("add", (self.c(1.0), dd[1]))
                grad = self.vadd(self.vscale(dp[2], factor),
                                 self.vscale(dd[2], dp[1]))
            res = ("s", val, grad)
        elif op == "poly":
            dp = self.get_dual(node.args[0])
            center, terms = node.params
            partial_grads = []
            for axis in range(3):
                dterms = {}
                for i, j, k, coef in terms:
                    exps = [int(i), int(j), int(k)]
                    exp = exps[axis]
                    if exp > 0:
                        exps[axis] -= 1
                        key = (exps[0], exps[1], exps[2])
                        dterms[key] = dterms.get(key, 0.0) + float(coef) * exp
                cleaned = tuple((a, b, c, float(coef))
                                for (a, b, c), coef in sorted(dterms.items())
                                if coef != 0.0)
                if not cleaned:
                    partial_grads.append(self.c(0.0))
                else:
                    partial_grads.append(self.dst.add("poly", (dp[1],), (center, cleaned)))
            local_grad = self.vec3(*partial_grads)
            res = ("s", val, self.pullback(dp[2], local_grad))
        elif op in ("sphere", "ellipsoid", "capsule", "plane"):
            dp = self.get_dual(node.args[0])
            pval = dp[1]
            eps = self.eps
            if op == "sphere":
                center, radius = node.params
                d = self.vsub(pval, self.vc(*center))
                length = self.vlen(d)
                inv = self.s("div", (self.c(1.0), self.s("max", (length, self.c(eps)))))
                local = self.vscale(d, inv)
            elif op == "ellipsoid":
                center, radii = node.params
                rx, ry, rz = (float(x) for x in radii)
                invr = self.vc(1.0 / rx, 1.0 / ry, 1.0 / rz)
                invr2 = self.vc(1.0 / (rx * rx), 1.0 / (ry * ry), 1.0 / (rz * rz))
                invr4 = self.vc(1.0 / (rx ** 4), 1.0 / (ry ** 4), 1.0 / (rz ** 4))
                u = self.vsub(pval, self.vc(*center))
                q = self.dst.add("vmul", (u, invr))
                w = self.dst.add("vmul", (q, invr))
                k0 = self.vlen(q)
                k1 = self.vlen(w)
                k0s = self.s("max", (k0, self.c(eps)))
                k1s = self.s("max", (k1, self.c(eps)))
                # df/du_i = u_i * (A / r_i^2 - B / r_i^4)
                # A=(2k0-1)/(k0*k1), B=k0*(k0-1)/k1^3
                A = self.s("div", (self.s("sub", (self.s("mul", (self.c(2.0), k0)),
                                                  self.c(1.0))),
                                   self.s("mul", (k0s, k1s))))
                numB = self.s("mul", (k0, self.s("sub", (k0, self.c(1.0)))))
                k1cub = self.s("mul", (k1s, self.s("mul", (k1s, k1s))))
                B = self.s("div", (numB, k1cub))
                F = self.vsub(self.vscale(invr2, A), self.vscale(invr4, B))
                local = self.dst.add("vmul", (u, F))
            elif op == "capsule":
                a, b, r = node.params
                av = self.vc(*a)
                ab_np = tuple(float(b[i]) - float(a[i]) for i in range(3))
                ab = self.vc(*ab_np)
                denom = float(sum(x * x for x in ab_np))
                pa = self.vsub(pval, av)
                t = self.s("clamp", (self.s("div", (self.vdot(pa, ab), self.c(denom))),),
                           (0.0, 1.0))
                closest_off = self.vscale(ab, t)
                d = self.vsub(pa, closest_off)
                length = self.vlen(d)
                inv = self.s("div", (self.c(1.0), self.s("max", (length, self.c(eps)))))
                local = self.vscale(d, inv)
            else:  # plane
                normal, offset = node.params
                local = self.vc(*normal)
            base_grad = self.pullback(dp[2], local)
            res = ("s", val, base_grad)
        else:
            raise NotImplementedError(f"derivative rule missing for op {op}")

        self.memo[nid] = res
        return res


def pass_derivative_compile(graph: Graph) -> Tuple[Graph, Dict]:
    new = Graph(intern=True)
    mapping: Dict[int, int] = {}
    for node in graph.nodes:
        if node.op == "gradient":
            continue
        args = tuple(mapping[a] for a in node.args)
        mapping[node.id] = new.add(node.op, args, node.params)
    base_count = len(new.nodes)
    gradient_ids = [n.id for n in graph.nodes if n.op == "gradient"]
    compiler = _DualCompiler(graph, new, mapping)
    replaced = 0
    for gid in gradient_ids:
        node = graph.nodes[gid]
        dual = compiler.get_dual(node.args[0])
        if dual[0] != "s":
            raise TypeError(f"gradient node {gid} expects scalar input")
        mapping[gid] = dual[2]
        replaced += 1
    new.roots = {k: mapping[v] for k, v in graph.roots.items()}
    return new, {
        "nodes_before": len(graph.nodes),
        "nodes_after": len(new.nodes),
        "gradient_nodes_replaced": replaced,
        "generated_derivative_nodes": len(new.nodes) - base_count,
    }


# ---------------------------------------------------------------------------
# Pass manager
# ---------------------------------------------------------------------------
PASS_FUNCS = {
    "validate": None,
    "constant_fold": pass_constant_fold,
    "algebraic_simplify": pass_algebraic_simplify,
    "canonicalize": pass_canonicalize,
    "cse": pass_cse,
    "dce": pass_dce,
    "derivative_compile": pass_derivative_compile,
}


def run_pass_pipeline(graph: Graph, pipeline, verbose=True):
    history = []
    current = graph
    for name in pipeline:
        t0 = time.perf_counter_ns()
        if name == "validate":
            report = current.validate()
            ok = report["ok"]
            stats = report
            if not ok:
                raise RuntimeError(f"validation failed: {report['errors'][:5]}")
            current_new = current
        else:
            fn = PASS_FUNCS[name]
            if fn is None:
                raise KeyError(name)
            current_new, stats = fn(current)
            current = current_new
        elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        entry = {
            "pass": name,
            "duration_ms": elapsed_ms,
            "nodes_in": stats.get("nodes_before", stats.get("nodeCount", len(current.nodes))),
            "nodes_out": stats.get("nodes_after", len(current.nodes)),
            "stats": stats,
        }
        history.append(entry)
        if verbose:
            print(f"[pass] {name:20s} {entry['nodes_in']:4d} -> {entry['nodes_out']:4d} "
                  f"nodes  {elapsed_ms:7.2f} ms  { {k: v for k, v in stats.items() if k not in ('nodes_before','nodes_after','errors','opHistogram','rewrite_breakdown')} }")
    return current, history
