#!/usr/bin/env python3
"""Bounded e-graph optimization for ProcProgram (Prompt 15).

Implements a real union-find e-graph over typed procedural program terms with
bounded equality saturation and a deterministic cost-based extractor.  Rewrite
rules cover identity transforms, zero offsets/additions, commutative and
associative unions/intersections, idempotence, transform-chain fusion,
smooth-union k=0 collapse, constant folding and double negation.  The module is
used as an optional optimizer and in the optimization ablation experiment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import pd_grammar as pg

ENodeKey = Tuple[str, str, Tuple[int, ...], Tuple[float, ...]]


def _params_key(params: Sequence[float]) -> Tuple[float, ...]:
    return tuple(round(float(p), 7) for p in params)


def _canon_quat(q: Sequence[float]) -> Tuple[float, ...]:
    v = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    v = v / n
    for c in v:
        if abs(c) > 1e-9:
            if c < 0:
                v = -v
            break
    return tuple(round(float(x), 6) for x in v)


def _canon_params(kind: str, op: str, params: Sequence[float]) -> Tuple[float, ...]:
    pr = _params_key(params)
    if kind == "transform" and op == "rotate":
        return _canon_quat(params)
    if kind == "transform" and op in ("reflect", "symmetry_fold") and len(params) == 4:
        n = np.asarray(params[:3], dtype=np.float64)
        ln = float(np.linalg.norm(n))
        if ln > 1e-12:
            n = n / ln
            for c in n:
                if abs(c) > 1e-9:
                    if c < 0:
                        n = -n
                    break
            return tuple(round(float(x), 6) for x in n) + (round(float(params[3]), 7),)
    return pr


class EGraph:
    """Union-find e-graph with a canonical enode index."""
    def __init__(self):
        self.parent: Dict[int, int] = {}
        self.classes: Dict[int, Dict[ENodeKey, int]] = {}
        self.index: Dict[ENodeKey, int] = {}
        self.next_id = 0

    def find(self, x: int) -> int:
        p = self.parent.setdefault(x, x)
        while p != x:
            gp = self.parent[p]
            self.parent[x] = gp
            x = p
            p = gp
        return x

    def _new_class(self) -> int:
        i = self.next_id
        self.next_id += 1
        self.parent[i] = i
        self.classes[i] = {}
        return i

    def canonical_node(self, kind: str, op: str, children: Sequence[int],
                       params: Sequence[float]) -> ENodeKey:
        ch = tuple(sorted(self.find(int(c)) for c in children))
        return (kind, op, ch, _canon_params(kind, op, params))

    def lookup(self, key: ENodeKey) -> Optional[int]:
        # exact canonical key lookup
        cid = self.index.get(key)
        if cid is None:
            return None
        return self.find(cid)

    def add_node(self, kind: str, op: str, children: Sequence[int],
                 params: Sequence[float]) -> int:
        key = self.canonical_node(kind, op, children, params)
        cid = self.lookup(key)
        if cid is not None:
            return cid
        cid = self._new_class()
        self.classes[cid] = {key: cid}
        self.index[key] = cid
        return cid

    def add(self, kind: str, op: str, children: Sequence[int],
            params: Sequence[float]) -> int:
        return self.add_node(kind, op, children, params)

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if ra > rb:
            ra, rb = rb, ra
        self.parent[rb] = ra
        for key, cid in list(self.classes.get(rb, {}).items()):
            self.classes.setdefault(ra, {})[key] = ra
            self.index[key] = ra
        self.classes.pop(rb, None)
        return True

    def rebuild(self) -> bool:
        old_entries = []
        for cid in list(self.classes):
            rc = self.find(cid)
            for key in list(self.classes[cid].keys()):
                old_entries.append((rc, key))
        new_classes: Dict[int, Dict[ENodeKey, int]] = {}
        new_index: Dict[ENodeKey, int] = {}
        changed = False
        merges = []
        for rc, key in old_entries:
            root = self.find(rc)
            kind, op, ch, pr = key
            canon = (kind, op, tuple(sorted(self.find(c) for c in ch)), pr)
            if canon != key:
                changed = True
            if canon in new_index:
                target = new_index[canon]
                if self.find(target) != self.find(root):
                    merges.append((target, root))
                    changed = True
                else:
                    own = self.find(root)
                    new_index[canon] = own
                    new_classes.setdefault(own, {})[canon] = own
            else:
                new_index[canon] = root
                new_classes.setdefault(root, {})[canon] = root
            # preserve originally attached root class bucket
            new_classes.setdefault(root, {})
        # apply merges
        for a, b in merges:
            self.union(a, b)
        if merges:
            # rebuild maps under merged roots
            merged_entries = []
            for cid in list(new_classes):
                rc = self.find(cid)
                for key in new_classes[cid]:
                    kind, op, ch, pr = key
                    canon = (kind, op, tuple(sorted(self.find(c) for c in ch)), pr)
                    merged_entries.append((rc, canon))
            new_classes = {}
            new_index = {}
            for rc, key in merged_entries:
                rc = self.find(rc)
                if key in new_index:
                    other = self.find(new_index[key])
                    if other != rc:
                        self.union(other, rc)
                        rc = self.find(rc)
                new_index[key] = rc
                new_classes.setdefault(rc, {})[key] = rc
        # ensure every live root has a bucket
        for i in range(self.next_id):
            if self.find(i) == i:
                new_classes.setdefault(i, {})
        self.classes = new_classes
        self.index = new_index
        return changed

    def all_enodes(self) -> List[Tuple[int, ENodeKey]]:
        out = []
        for cid, keys in self.classes.items():
            rc = self.find(cid)
            for key in list(keys.keys()):
                kind, op, ch, pr = key
                canon = (kind, op, tuple(sorted(self.find(c) for c in ch)), pr)
                out.append((self.find(cid), canon))
        return out

    def add_expression(self, kind: str, op: str, children: Sequence[int],
                       params: Sequence[float]) -> int:
        return self.add_node(kind, op, children, params)

    def lookup_any(self, key: ENodeKey) -> Optional[int]:
        return self.lookup(key)

    def eclass_count(self) -> int:
        return len([c for c in self.classes if self.find(c) == c])

    def enode_count(self) -> int:
        return len(self.index)


def egraph_from_program(prog: pg.ProcProgram) -> Tuple[EGraph, int]:
    g = EGraph()
    memo: Dict[int, int] = {}

    def rec(i: int) -> int:
        if i in memo:
            return memo[i]
        nd = prog.nodes[i]
        ch = [rec(c) for c in nd.children]
        cid = g.add_node(nd.kind, nd.op, ch, nd.params)
        memo[i] = cid
        return cid

    root = rec(prog.root)
    return g, root


def _enode_children_map(g: EGraph) -> Dict[int, List[int]]:
    # map eclass -> children eclasses appearing in its enodes (for matching)
    out: Dict[int, List[int]] = {}
    for cid, key in g.all_enodes():
        out.setdefault(cid, [])
        out[cid].extend(list(key[2]))
    return out


def _merge(g: EGraph, a: int, b: int) -> bool:
    return g.union(a, b)


def egraph_saturate(g: EGraph, root: int, max_iters: int = 5,
                    max_enodes: int = 2500) -> Dict[str, int]:
    applied = {"identity": 0, "commutativity": 0, "associativity": 0,
               "idempotence": 0, "fusion": 0, "constant": 0, "smooth_zero": 0,
               "double_negate": 0}
    for _ in range(max_iters):
        for _r in range(3):
            if not g.rebuild():
                break
        changed = False
        enodes = g.all_enodes()
        by_class: Dict[int, List[ENodeKey]] = {}
        for cid, key in enodes:
            by_class.setdefault(g.find(cid), []).append(key)

        def merge_into(cid: int, other: int, tag: str) -> None:
            nonlocal changed
            if g.find(cid) != g.find(other):
                g.union(cid, other)
                applied[tag] += 1
                changed = True

        for cid, key in enodes:
            kind, op, ch, pr = key
            if len(ch):
                if kind == "transform":
                    ident = False
                    if op == "translate" and len(pr) == 3 and all(abs(v) < 1e-9 for v in pr):
                        ident = True
                    elif op == "rotate" and len(pr) == 4 and abs(pr[0] - 1.0) < 1e-8 and all(abs(v) < 1e-8 for v in pr[1:]):
                        ident = True
                    elif op == "scale_uniform" and len(pr) == 1 and abs(pr[0] - 1.0) < 1e-8:
                        ident = True
                    elif op == "scale_anisotropic" and len(pr) == 3 and all(abs(v - 1.0) < 1e-8 for v in pr):
                        ident = True
                    elif op == "repeat_translate" and len(pr) == 6 and all(abs(v - 1.0) < 1e-8 for v in pr[3:]):
                        ident = True
                    elif op == "repeat_radial" and len(pr) == 2 and int(round(pr[0])) <= 1:
                        ident = True
                    if ident:
                        merge_into(cid, ch[0], "identity")
                if kind == "combine" and op == "offset" and len(pr) == 1 and abs(pr[0]) < 1e-12:
                    merge_into(cid, ch[0], "identity")
                if kind == "math" and op == "add_const" and len(pr) == 1 and abs(pr[0]) < 1e-12:
                    merge_into(cid, ch[0], "identity")
                if kind == "math" and op in ("negate", "scale", "add_const", "abs", "sin", "cos", "exp", "log"):
                    consts = [k for k in by_class.get(g.find(ch[0]), []) if k[0] == "const"]
                    if consts:
                        val = float(consts[0][3][0])
                        if op == "negate": nv = -val
                        elif op == "scale": nv = float(pr[0]) * val
                        elif op == "add_const": nv = val + float(pr[0])
                        elif op == "abs": nv = abs(val)
                        elif op == "sin": nv = math.sin(val)
                        elif op == "cos": nv = math.cos(val)
                        elif op == "exp": nv = math.exp(max(-20.0, min(20.0, val)))
                        else: nv = math.log(max(abs(val), 1e-6))
                        if math.isfinite(nv):
                            ccid = g.add_node("const", "const", (), (nv,))
                            merge_into(cid, ccid, "constant")
                if kind == "combine" and op in ("union", "intersect", "add", "smooth_union", "smooth_intersect"):
                    sw = (ch[1], ch[0])
                    c2 = g.add_node(kind, op, sw, pr)
                    merge_into(cid, c2, "commutativity")
                    if op in ("union", "intersect") and g.find(ch[0]) == g.find(ch[1]):
                        merge_into(cid, ch[0], "idempotence")
                    if op in ("union", "intersect", "add"):
                        for idx_child in (0, 1):
                            cc = g.find(ch[idx_child]); other = ch[1 - idx_child]
                            for k2 in list(by_class.get(cc, [])):
                                if k2[0] != "combine" or k2[1] != op:
                                    continue
                                a, b = k2[2][0], k2[2][1]
                                if idx_child == 0:
                                    nb = g.add_node(kind, op, (b, other), pr)
                                    nc = g.add_node(kind, op, (a, nb), pr)
                                    merge_into(cid, nc, "associativity")
                                else:
                                    na = g.add_node(kind, op, (other, a), pr)
                                    nc = g.add_node(kind, op, (na, b), pr)
                                    merge_into(cid, nc, "associativity")
                if kind == "combine" and op == "smooth_union" and len(pr) == 1 and pr[0] < 1e-9:
                    c2 = g.add_node("combine", "union", ch, ())
                    merge_into(cid, c2, "smooth_zero")
                if kind == "math" and op == "negate":
                    for k2 in list(by_class.get(g.find(ch[0]), [])):
                        if k2[0] == "math" and k2[1] == "negate":
                            merge_into(cid, k2[2][0], "double_negate")
                if kind == "transform" and op in ("translate", "rotate", "scale_uniform"):
                    for k2 in list(by_class.get(g.find(ch[0]), [])):
                        if k2[0] != "transform":
                            continue
                        if op == "translate" and k2[1] == "translate" and len(pr) == 3 and len(k2[3]) == 3:
                            tp = tuple(float(pr[i] + k2[3][i]) for i in range(3))
                            c2 = g.add_node("transform", "translate", (k2[2][0],), tp)
                            merge_into(cid, c2, "fusion")
                        if op == "rotate" and k2[1] == "rotate":
                            q = pg.sg.quat_mul(pr, k2[3])
                            c2 = g.add_node("transform", "rotate", (k2[2][0],), q)
                            merge_into(cid, c2, "fusion")
                        if op == "scale_uniform" and k2[1] == "scale_uniform":
                            sv = float(pr[0] * k2[3][0])
                            c2 = g.add_node("transform", "scale_uniform", (k2[2][0],), (sv,))
                            merge_into(cid, c2, "fusion")
                if kind == "combine" and op == "add":
                    for idx_child in (0, 1):
                        cc = g.find(ch[idx_child])
                        consts = [k for k in by_class.get(cc, []) if k[0] == "const"]
                        if consts and abs(float(consts[0][3][0])) < 1e-12:
                            merge_into(cid, ch[1 - idx_child], "identity")
            if g.enode_count() >= max_enodes:
                break
        if not changed and not g.rebuild():
            break
    for _r in range(3):
        if not g.rebuild():
            break
    return applied


def _node_cost(kind: str, op: str, params: Sequence[float]) -> float:
    kw = {"const": 0.5, "primitive": 6.0, "combine": 1.5, "transform": 1.5,
          "math": 1.0, "structural": 4.0}.get(kind, 2.0)
    return kw + 1.5 * len(params)


def egraph_extract(g: EGraph, root: int, max_iter: int = 200) -> pg.ProcProgram:
    # Fixed-point minimal expression cost per eclass and chosen enode.
    classes = [cid for cid in g.classes if g.find(cid) == cid]
    cost: Dict[int, float] = {c: float("inf") for c in classes}
    choice: Dict[int, Optional[ENodeKey]] = {c: None for c in classes}
    enodes = g.all_enodes()
    for c in classes:
        for cid, key in enodes:
            if g.find(cid) != c:
                continue
            if not key[2]:
                cst = _node_cost(key[0], key[1], key[3])
                if cst < cost[c]:
                    cost[c] = cst
                    choice[c] = key
    for _ in range(max_iter):
        changed = False
        for cid, key in enodes:
            c = g.find(cid)
            if not key[2] or any(cost.get(g.find(ch), float("inf")) == float("inf") for ch in key[2]):
                continue
            cst = _node_cost(key[0], key[1], key[3]) + sum(cost[g.find(ch)] for ch in key[2])
            if cst < cost[c] - 1e-12:
                cost[c] = cst
                choice[c] = key
                changed = True
        if not changed:
            break
    root_c = g.find(root)
    if choice.get(root_c) is None:
        raise ValueError("e-graph extraction failed: no finite expression")
    # Build ProcProgram nodes in post-order, with cycle guard.
    nodes: List[pg.Node] = []
    memo: Dict[int, int] = {}
    visiting = set()

    def build(cid: int) -> int:
        c = g.find(cid)
        if c in memo:
            return memo[c]
        if c in visiting:
            raise ValueError("cycle in extracted e-graph expression")
        visiting.add(c)
        key = choice.get(c)
        if key is None:
            raise ValueError("missing extracted node")
        kind, op, ch, pr = key
        child_ids = tuple(build(ch_i) for ch_i in ch)
        nd = pg.Node(kind, op, child_ids, tuple(float(x) for x in pr))
        nodes.append(nd)
        idx = len(nodes) - 1
        visiting.remove(c)
        memo[c] = idx
        return idx

    root_idx = build(root)
    prog = pg.ProcProgram(nodes, root_idx, [], metadata={"extractor": "egraph"})
    return prog


def egraph_optimize(prog: pg.ProcProgram, max_iters: int = 5) -> Tuple[pg.ProcProgram, Dict[str, Any]]:
    before = prog.stats()
    g, root = egraph_from_program(prog)
    applied = egraph_saturate(g, root, max_iters=max_iters)
    extracted = egraph_extract(g, root)
    # verify deterministic equivalence on random probe points
    rng = np.random.default_rng(1234)
    P = np.concatenate([rng.uniform(-0.62, 0.62, size=(128, 3)),
                        rng.uniform(-0.62, 0.62, size=(32, 3))], axis=0)
    v0 = prog.evaluate(P)
    v1 = extracted.evaluate(P)
    max_diff = float(np.max(np.abs(v0 - v1))) if np.all(np.isfinite(v1)) else float("inf")
    ok = bool(np.all(np.isfinite(v1)) and max_diff < 1e-3)
    chosen = extracted if ok and extracted.stats()["asset_raw_bytes"] <= before["asset_raw_bytes"] + 64 else prog
    chosen = chosen if ok else prog
    after = chosen.stats()
    info = {
        "egraph_enodes": int(g.enode_count()),
        "egraph_eclasses": int(g.eclass_count()),
        "rewrites_applied": applied,
        "verified_max_abs_diff": max_diff,
        "verified_equivalent": ok,
        "before_nodes": before["nodes"], "after_nodes": after["nodes"],
        "before_asset_raw_bytes": before["asset_raw_bytes"],
        "after_asset_raw_bytes": after["asset_raw_bytes"],
        "before_asset_zlib_bytes": before["asset_zlib_bytes"],
        "after_asset_zlib_bytes": after["asset_zlib_bytes"],
        "bytes_saved_asset_raw": before["asset_raw_bytes"] - after["asset_raw_bytes"],
        "bytes_saved_asset_zlib": before["asset_zlib_bytes"] - after["asset_zlib_bytes"],
    }
    return chosen, info
