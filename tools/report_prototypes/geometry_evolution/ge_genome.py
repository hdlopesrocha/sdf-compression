#!/usr/bin/env python3
"""Typed algorithm genome (DAG), validation, compilation, mutation, crossover
and structural/behavioral feature extraction for Prompt 16."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parents[2] / "tools" / "report_prototypes" / "procedural_discovery"),
           str(HERE.parents[2] / "tools" / "report_prototypes" / "structure"),
           str(HERE.parents[2] / "tools" / "report_prototypes" / "information_theory")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ge_operations as ops


@dataclass
class GNode:
    id: int
    op: str
    inputs: List[int] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)

    def clone(self) -> "GNode":
        return GNode(int(self.id), self.op, list(self.inputs), dict(self.params))

    def to_dict(self) -> Dict[str, Any]:
        return {"id": int(self.id), "op": self.op, "inputs": [int(x) for x in self.inputs],
                "params": dict(self.params)}


@dataclass
class Genome:
    nodes: List[GNode]
    root: int
    meta: Dict[str, Any] = field(default_factory=dict)

    def clone(self) -> "Genome":
        return Genome([n.clone() for n in self.nodes], int(self.root), dict(self.meta))

    def node_map(self) -> Dict[int, GNode]:
        return {n.id: n for n in self.nodes}

    def topo_order(self) -> List[int]:
        order: List[int] = []
        visiting = set(); done = set()
        nm = self.node_map()
        def dfs(i: int):
            if i in done:
                return
            if i in visiting:
                raise ValueError("genome cycle detected")
            if i not in nm:
                raise ValueError(f"missing node {i}")
            visiting.add(i)
            for c in nm[i].inputs:
                dfs(c)
            visiting.remove(i); done.add(i); order.append(i)
        dfs(self.root)
        return order

    def prune_renumber(self) -> "Genome":
        order = self.topo_order()
        remap = {old: i for i, old in enumerate(order)}
        nm = self.node_map()
        new_nodes = []
        for old in order:
            n = nm[old]
            new_nodes.append(GNode(remap[old], n.op, [remap[c] for c in n.inputs], dict(n.params)))
        return Genome(new_nodes, remap[self.root], dict(self.meta))

    def types(self) -> Dict[int, str]:
        out = {}
        for n in self.nodes:
            out[n.id] = ops.OP_CONTRACTS[n.op]["output"]
        return out

    def validate(self) -> None:
        if not self.nodes:
            raise ValueError("empty genome")
        if len(self.nodes) > 14:
            raise ValueError("genome exceeds max node budget")
        nm = self.node_map()
        if len(nm) != len(self.nodes):
            raise ValueError("duplicate node ids")
        if self.root not in nm:
            raise ValueError("root missing")
        types = {}
        # topological DFS also checks cycles and reachable; but allow unreachable? prune on creation; validate all topologically
        order = self.topo_order()
        # ensure all nodes are reachable/relevant (no orphan nodes) to keep genome canonical
        if len(order) != len(self.nodes):
            raise ValueError("unreachable/orphan nodes")
        for nid in order:
            n = nm[nid]
            if n.op not in ops.OP_CONTRACTS:
                raise ValueError(f"unknown op {n.op}")
            c = ops.OP_CONTRACTS[n.op]
            if len(n.inputs) != len(c["inputs"]):
                raise ValueError(f"{n.op}: wrong arity")
            input_types = []
            for idx, (inp, allowed) in enumerate(zip(n.inputs, c["inputs"])):
                if inp not in types:
                    raise ValueError(f"{n.op}: non-topological input {inp}")
                it = types[inp]
                if it not in allowed:
                    raise ValueError(f"{n.op}: input {idx} type {it} not in {allowed}")
                input_types.append(it)
            validate_params(n.op, n.params)
            types[nid] = c["output"]

    def signature(self) -> str:
        nm = self.node_map()
        cache: Dict[int, str] = {}
        def rec(i: int) -> str:
            if i in cache:
                return cache[i]
            n = nm[i]
            ps = json.dumps(n.params, sort_keys=True, separators=(",", ":"))
            key = f"{n.op}(" + ",".join(rec(c) for c in n.inputs) + f")[{ps}]"
            cache[i] = key
            return key
        return hashlib.sha256(rec(self.root).encode()).hexdigest()[:20]

    def to_dict(self) -> Dict[str, Any]:
        g = self.prune_renumber()
        return {"root": g.root, "nodes": [n.to_dict() for n in g.nodes],
                "signature": g.signature(), "meta": dict(g.meta)}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Genome":
        nodes = [GNode(int(n["id"]), str(n["op"]), [int(x) for x in n["inputs"]], dict(n["params"]))
                 for n in d["nodes"]]
        g = Genome(nodes, int(d["root"]), dict(d.get("meta", {})))
        g.validate()
        return g


_PARAM_COMBO_CACHE: Dict[str, List[Dict[str, Any]]] = {}


def _param_valid(op: str, params: Dict[str, Any]) -> bool:
    spec = ops.OP_CONTRACTS[op]["param_spec"]
    if set(params.keys()) != set(spec.keys()):
        return False
    for k, allowed in spec.items():
        v = params[k]
        if not any((v == a and type(v) is type(a)) or (v == a and isinstance(a, (int, float)) and isinstance(v, (int, float))) for a in allowed):
            # allow bool vs int careful
            if not any(v == a for a in allowed):
                return False
    if op == "source_poly":
        max_terms = len(ops._monomials(int(params["degree"])))
        if int(params["terms"]) > max_terms:
            return False
    if op == "adaptive_quantize_grid":
        if int(params["min_bits"]) > int(params["max_bits"]):
            return False
    if op == "hierarchical_detail":
        if int(params["coarse"]) >= int(params["fine"]):
            return False
    if op == "residual_grid":
        if int(params["N"]) % int(params["block"]) != 0:
            return False
    if op == "dictionary_codec":
        if int(params["block"]) not in (2, 4):
            return False
    if op == "gpu_pack":
        if params["format"] not in ("fp32", "fp16", "int8", "int4"):
            return False
    return True


def validate_params(op: str, params: Dict[str, Any]) -> None:
    if not _param_valid(op, params):
        raise ValueError(f"invalid parameters for {op}: {params}")


def param_combos(op: str) -> List[Dict[str, Any]]:
    if op in _PARAM_COMBO_CACHE:
        return _PARAM_COMBO_CACHE[op]
    spec = ops.OP_CONTRACTS[op]["param_spec"]
    keys = list(spec.keys())
    combos = []
    for vals in itertools.product(*[spec[k] for k in keys]):
        p = dict(zip(keys, vals))
        if _param_valid(op, p):
            combos.append(p)
    _PARAM_COMBO_CACHE[op] = combos
    return combos


def _defaults(op: str, rng: np.random.Generator) -> Dict[str, Any]:
    cs = param_combos(op)
    return dict(cs[int(rng.integers(0, len(cs)))])


def compile_genome(ctx: ops.GEContext, genome: Genome, shape: str) -> ops.BaseModel:
    genome.validate()
    nm = genome.node_map()
    models: Dict[int, ops.BaseModel] = {}
    keys: Dict[int, str] = {}
    for nid in genome.topo_order():
        n = nm[nid]
        inp = [models[i] for i in n.inputs]
        ink = tuple(keys[i] for i in n.inputs)
        m = ctx.compile_node(shape, n.op, n.params, inp, ink)
        models[nid] = m
        keys[nid] = m.structure_key()
    return models[genome.root]


def random_genome(rng: np.random.Generator, max_len: int = 4,
                  allowed_ops: Optional[Sequence[str]] = None,
                  use_composition: bool = True,
                  source_ops: Optional[Sequence[str]] = None) -> Genome:
    sources = list(source_ops or ops.SOURCE_OPS)
    if allowed_ops is not None:
        sources = [s for s in sources if s in allowed_ops]
    src_op = sources[int(rng.integers(0, len(sources)))]
    nodes = [GNode(0, src_op, [], _defaults(src_op, rng))]
    root = 0; root_type = ops.OP_CONTRACTS[src_op]["output"]
    target_len = int(rng.integers(1, max_len + 1))
    for _ in range(target_len - 1):
        candidates = []
        for op in ops.TRANSFORM_OPS:
            if allowed_ops is not None and op not in allowed_ops:
                continue
            c = ops.OP_CONTRACTS[op]
            if len(c["inputs"]) == 1 and root_type in c["inputs"][0]:
                candidates.append((op, [root]))
        if use_composition and allowed_ops is None or (use_composition and "blend_hybrid" in (allowed_ops or [])):
            # occasionally fold a second independent source via blend_hybrid
            if rng.random() < 0.10 and len(nodes) + 2 <= 14 and (allowed_ops is None or "blend_hybrid" in allowed_ops):
                src2 = sources[int(rng.integers(0, len(sources)))]
                nid = max(n.id for n in nodes) + 1
                nodes.append(GNode(nid, src2, [], _defaults(src2, rng)))
                p = _defaults("blend_hybrid", rng)
                bid = max(n.id for n in nodes) + 1
                nodes.append(GNode(bid, "blend_hybrid", [root, nid], p))
                root = bid; root_type = "field"
                continue
        if not candidates:
            break
        op, inp = candidates[int(rng.integers(0, len(candidates)))]
        nid = max(n.id for n in nodes) + 1
        nodes.append(GNode(nid, op, inp, _defaults(op, rng)))
        root = nid; root_type = ops.OP_CONTRACTS[op]["output"]
    g = Genome(nodes, root, {"origin": "random_init"})
    g.validate()
    return g.prune_renumber()


def seed_genomes(rng: np.random.Generator) -> List[Genome]:
    """Manually designed seed algorithms representing existing research codecs/families."""
    specs = [
        ("poly_d4_t16", ["source_poly"], [{"degree": 4, "terms": 16}], {}),
        ("fourier_t24", ["source_fourier"], [{"terms": 24, "maxfreq": 2}], {}),
        ("rbf32", ["source_rbf"], [{"centers": 32, "support": 0.9}], {}),
        ("local_taylor_2x2", ["source_local_taylor"], [{"cells": 2, "degree": 2}], {}),
        ("grid24_fp32", ["source_grid"], [{"N": 24}], {}),
        ("grid24_q8", ["source_grid", "quantize_grid"], [{"N": 24}, {"bits": 8, "block": 4}], {}),
        ("grid24_q8_entropy", ["source_grid", "quantize_grid", "entropy_codec"],
         [{"N": 24}, {"bits": 8, "block": 4}, {"method": "zlib"}], {}),
        ("grid24_q8_dictionary", ["source_grid", "quantize_grid", "dictionary_codec"],
         [{"N": 24}, {"bits": 8, "block": 4}, {"bits": 8, "block": 4, "entropy": "zlib"}], {}),
        ("grid24_adaptive", ["source_grid", "adaptive_quantize_grid"],
         [{"N": 24}, {"min_bits": 4, "max_bits": 8, "block": 4}], {}),
        ("grid24_q8_residual12", ["source_grid", "quantize_grid", "residual_grid"],
         [{"N": 24}, {"bits": 8, "block": 4}, {"N": 12, "bits": 6, "block": 4}], {}),
        ("primitive", ["source_primitive"], [{}], {}),
        ("structural2", ["source_structural"], [{"budget": 2, "fold": True}], {}),
        ("primitive_residual", ["source_primitive", "residual_grid"],
         [{"refine": 1}, {"N": 12, "bits": 8, "block": 4}], {}),
        ("poly_quant_residual_entropy", ["source_poly", "quantize_params", "residual_grid", "entropy_codec"],
         [{"degree": 4, "terms": 16}, {"bits": 8}, {"N": 12, "bits": 8, "block": 4}, {"method": "zlib"}], {}),
        ("fourier_residual_local_entropy", ["source_fourier", "residual_sparse", "entropy_codec"],
         [{"terms": 24, "maxfreq": 2}, {"N": 12, "bits": 8, "threshold": 0.01}, {"method": "zlib"}], {}),
        ("grid24_gpu_int8_residual_entropy", ["source_grid", "gpu_pack", "residual_grid", "entropy_codec"],
         [{"N": 24}, {"format": "int8"}, {"N": 12, "bits": 8, "block": 4}, {"method": "huffman"}], {}),
        ("grid16_hierarchical", ["source_grid", "quantize_grid", "hierarchical_detail"],
         [{"N": 24}, {"bits": 8, "block": 4}, {"coarse": 8, "fine": 16, "bits": 6}], {}),
        ("hybrid_blend_poly_fourier", ["source_poly", "source_fourier", "blend_hybrid"],
         [{"degree": 4, "terms": 16}, {"terms": 24, "maxfreq": 2}, {"mode": "weighted", "weight": 0.5}], {}),
    ]
    out = []
    for name, ops_list, params_list, meta in specs:
        nodes = []
        root = None
        # special handling binary blend: first two nodes sources then blend
        if ops_list[-1] == "blend_hybrid" and len(ops_list) == 3:
            nodes = [GNode(0, ops_list[0], [], params_list[0]),
                     GNode(1, ops_list[1], [], params_list[1]),
                     GNode(2, "blend_hybrid", [0, 1], params_list[2])]
            root = 2
        else:
            for i, op in enumerate(ops_list):
                inp = [] if i == 0 else [i - 1]
                nodes.append(GNode(i, op, inp, params_list[i]))
            root = len(nodes) - 1
        g = Genome(nodes, root, {"origin": "seed", "seed_name": name})
        try:
            g.validate()
            out.append(g.prune_renumber())
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# Mutations / crossover
# ---------------------------------------------------------------------------
def _replace_params_valid(op: str, params: Dict[str, Any], rng: np.random.Generator) -> Optional[Dict[str, Any]]:
    cs = param_combos(op)
    cur = json.dumps(params, sort_keys=True)
    choices = [p for p in cs if json.dumps(p, sort_keys=True) != cur]
    if not choices:
        return None
    return dict(choices[int(rng.integers(0, len(choices)))])


def _unary_insert_candidates(parent_type: str, consumer_allowed: Optional[Tuple[str, ...]] = None,
                             allowed_ops: Optional[Sequence[str]] = None) -> List[str]:
    cands = []
    for op in ops.TRANSFORM_OPS:
        if allowed_ops is not None and op not in allowed_ops:
            continue
        c = ops.OP_CONTRACTS[op]
        if len(c["inputs"]) != 1:
            continue
        if parent_type not in c["inputs"][0]:
            continue
        if consumer_allowed is not None and c["output"] not in consumer_allowed:
            continue
        cands.append(op)
    return cands


def mutate(genome: Genome, rng: np.random.Generator, *, mutation_types: Optional[Sequence[str]] = None,
           use_composition: bool = True, allowed_ops: Optional[Sequence[str]] = None) -> Optional[Genome]:
    if allowed_ops is not None and any(n.op not in allowed_ops for n in genome.nodes):
        return None
    g = genome.clone()
    g = g.prune_renumber()
    nm = g.node_map()
    types = g.types()
    mtypes = list(mutation_types or ["structural", "mathematical", "parameter", "execution"])
    mt = mtypes[int(rng.integers(0, len(mtypes)))]
    try:
        if mt == "structural":
            mode = int(rng.integers(0, 6))
            if mode == 0:  # add unary at root
                parent_type = types[g.root]
                cands = _unary_insert_candidates(parent_type, allowed_ops=allowed_ops)
                if cands:
                    op = cands[int(rng.integers(0, len(cands)))]
                    nid = max(n.id for n in g.nodes) + 1
                    g.nodes.append(GNode(nid, op, [g.root], _defaults(op, rng)))
                    g.root = nid
            elif mode == 1:  # insert unary between existing edge
                edges = []
                for n in g.nodes:
                    for idx, c in enumerate(n.inputs):
                        cands = _unary_insert_candidates(types[c], ops.OP_CONTRACTS[n.op]["inputs"][idx], allowed_ops=allowed_ops)
                        if cands:
                            edges.append((n.id, idx, c, cands))
                if edges:
                    par, idx, ch, cands = edges[int(rng.integers(0, len(edges)))]
                    op = cands[int(rng.integers(0, len(cands)))]
                    nid = max(n.id for n in g.nodes) + 1
                    g.nodes.append(GNode(nid, op, [ch], _defaults(op, rng)))
                    nm = g.node_map(); nm[par].inputs[idx] = nid
            elif mode == 2:  # remove unary node
                unary = [n for n in g.nodes if len(n.inputs) == 1]
                if unary:
                    victim = unary[int(rng.integers(0, len(unary)))]
                    # bypass victim with its single input
                    parent = victim.inputs[0]
                    if victim.id == g.root:
                        g.root = parent
                    else:
                        for n in g.nodes:
                            for i, c in enumerate(n.inputs):
                                if c == victim.id:
                                    n.inputs[i] = parent
                    g.nodes = [n for n in g.nodes if n.id != victim.id]
            elif mode == 3:  # replace operation preserving arity/type compatibility
                node = g.nodes[int(rng.integers(0, len(g.nodes)))]
                in_types = [types[i] for i in node.inputs]
                out_consumers = []
                for n in g.nodes:
                    for idx, c in enumerate(n.inputs):
                        if c == node.id:
                            out_consumers.append((n.id, idx, ops.OP_CONTRACTS[n.op]["inputs"][idx]))
                cands = []
                for op, c in ops.OP_CONTRACTS.items():
                    if op == node.op or len(c["inputs"]) != len(in_types):
                        continue
                    if allowed_ops is not None and op not in allowed_ops:
                        continue
                    if any(t not in allowed for t, allowed in zip(in_types, c["inputs"])):
                        continue
                    if any(c["output"] not in allowed for _, _, allowed in out_consumers):
                        continue
                    if node.id == g.root and c["output"] not in ("field", "grid", "param", "procedural"):
                        continue
                    cands.append(op)
                if cands:
                    op = cands[int(rng.integers(0, len(cands)))]
                    node.op = op; node.params = _defaults(op, rng)
            elif mode == 4:  # swap adjacent unary operations
                for _try in range(20):
                    n1 = g.nodes[int(rng.integers(0, len(g.nodes)))]
                    if len(n1.inputs) != 1:
                        continue
                    child = nm[n1.inputs[0]]
                    if len(child.inputs) != 1:
                        continue
                    # new order: child.op applied to child.input -> then n1.op
                    c1, c2 = ops.OP_CONTRACTS[child.op], ops.OP_CONTRACTS[n1.op]
                    if not child.inputs or types[child.inputs[0]] not in c1["inputs"][0]:
                        continue
                    if c1["output"] not in c2["inputs"][0]:
                        continue
                    # check consumers of n1 accept same output (output type unchanged)
                    # swap op/params on nodes: child gets n1.op? Build chain child.input -> n1.op -> child.op
                    # easiest create new nodes replacing both
                    root_chain = child.inputs[0]
                    new_op1 = n1.op; new_params1 = dict(n1.params)
                    new_op2 = child.op; new_params2 = dict(child.params)
                    # validate order child.input -> new_op1 -> new_op2
                    if types[root_chain] not in ops.OP_CONTRACTS[new_op1]["inputs"][0]:
                        continue
                    if ops.OP_CONTRACTS[new_op1]["output"] not in ops.OP_CONTRACTS[new_op2]["inputs"][0]:
                        continue
                    child.op, child.params, child.inputs = new_op1, new_params1, [root_chain]
                    n1.op, n1.params, n1.inputs = new_op2, new_params2, [child.id]
                    break
            elif mode == 5 and use_composition and (allowed_ops is None or "blend_hybrid" in allowed_ops or "residual_grid" in allowed_ops):
                # merge/split residual stage or wrap with blend
                if rng.random() < 0.5:
                    target = [n for n in g.nodes if n.op == "residual_grid"]
                    if target and (allowed_ops is None or "hierarchical_detail" in allowed_ops):
                        node = target[int(rng.integers(0, len(target)))]
                        p = node.params
                        node.op = "hierarchical_detail"
                        node.params = {"coarse": min(int(p["N"]), 8), "fine": max(int(p["N"]), 12), "bits": int(p["bits"])}
                        if node.params["coarse"] >= node.params["fine"]:
                            node.params["fine"] = node.params["coarse"] + 4
                else:
                    src = [n for n in g.nodes if len(n.inputs) == 0]
                    if src and len(g.nodes) <= 11 and rng.random() < 0.7 and (allowed_ops is None or "blend_hybrid" in allowed_ops):
                        s = src[int(rng.integers(0, len(src)))]
                        nid = max(n.id for n in g.nodes) + 1
                        g.nodes.append(GNode(nid, s.op, [], dict(s.params)))
                        bid = nid + 1
                        g.nodes.append(GNode(bid, "blend_hybrid", [g.root, nid], _defaults("blend_hybrid", rng)))
                        g.root = bid
        elif mt == "mathematical":
            node = g.nodes[int(rng.integers(0, len(g.nodes)))]
            # source family / residual family / quantization strategy swaps
            src_param = ["source_poly", "source_fourier", "source_rbf", "source_local_taylor"]
            res_ops = ["residual_grid", "residual_sparse", "hierarchical_detail", "local_residual_poly"]
            grid_ops = ["quantize_grid", "adaptive_quantize_grid", "gpu_pack"]
            if node.op in src_param:
                others = [o for o in src_param if o != node.op and (allowed_ops is None or o in allowed_ops)]
                node.op = others[int(rng.integers(0, len(others)))]
                node.params = _defaults(node.op, rng)
            elif node.op in res_ops:
                # only swap among ops whose output remains 'field'
                others = [o for o in res_ops if o != node.op and (allowed_ops is None or o in allowed_ops)]
                # consumers might require grid? check output type stays field
                node.op = others[int(rng.integers(0, len(others)))]
                node.params = _defaults(node.op, rng)
            elif node.op in grid_ops:
                others = [o for o in grid_ops if o != node.op and (allowed_ops is None or o in allowed_ops)]
                node.op = others[int(rng.integers(0, len(others)))]
                node.params = _defaults(node.op, rng)
            elif node.op in ("source_primitive", "source_structural") and (allowed_ops is None or ("source_primitive" in allowed_ops and "source_structural" in allowed_ops)):
                node.op = "source_structural" if node.op == "source_primitive" else "source_primitive"
                node.params = _defaults(node.op, rng)
            else:
                # fallback parameter mutation
                p2 = _replace_params_valid(node.op, node.params, rng)
                if p2:
                    node.params = p2
        elif mt == "parameter":
            node = g.nodes[int(rng.integers(0, len(g.nodes)))]
            p2 = _replace_params_valid(node.op, node.params, rng)
            if p2:
                node.params = p2
        elif mt == "execution":
            # prefer changing/adding execution layout or entropy ops/params
            exec_nodes = [n for n in g.nodes if n.op in ("gpu_pack", "entropy_codec", "dictionary_codec", "quantize_grid", "adaptive_quantize_grid")]
            if exec_nodes and rng.random() < 0.75:
                node = exec_nodes[int(rng.integers(0, len(exec_nodes)))]
                if node.op == "entropy_codec":
                    node.params = {"method": ["zlib", "huffman", "arithmetic"][int(rng.integers(0, 3))]}
                elif node.op == "gpu_pack":
                    node.params = {"format": ["fp32", "fp16", "int8", "int4"][int(rng.integers(0, 4))]}
                else:
                    p2 = _replace_params_valid(node.op, node.params, rng)
                    if p2:
                        node.params = p2
            else:
                root_type = types[g.root]
                choices = []
                if root_type == "grid":
                    for op in ("gpu_pack", "quantize_grid", "adaptive_quantize_grid", "dictionary_codec"):
                        if (allowed_ops is None or op in allowed_ops) and rng.random() < 0.5:
                            choices.append(op)
                if allowed_ops is None or "entropy_codec" in allowed_ops:
                    choices.append("entropy_codec")
                if not choices:
                    return None
                op = choices[int(rng.integers(0, len(choices)))]
                nid = max(n.id for n in g.nodes) + 1
                g.nodes.append(GNode(nid, op, [g.root], _defaults(op, rng)))
                g.root = nid
        g = g.prune_renumber()
        g.meta = dict(genome.meta)
        g.meta["mutation"] = mt
        g.validate()
        return g
    except Exception:
        return None


def crossover(a: Genome, b: Genome, rng: np.random.Generator,
              use_blend: bool = True) -> Optional[Genome]:
    if len(a.nodes) + len(b.nodes) > 20 and not use_blend:
        return None
    try:
        if use_blend and rng.random() < 0.5:
            # blend roots into new DAG
            ga = a.prune_renumber(); gb = b.prune_renumber()
            offset = max(n.id for n in ga.nodes) + 1
            nodes = [n.clone() for n in ga.nodes]
            for n in gb.nodes:
                nodes.append(GNode(offset + n.id, n.op, [offset + c for c in n.inputs], dict(n.params)))
            bid = max(n.id for n in nodes) + 1
            nodes.append(GNode(bid, "blend_hybrid", [ga.root, offset + gb.root], _defaults("blend_hybrid", rng)))
            g = Genome(nodes, bid, {"origin": "crossover_blend"})
            if len(g.nodes) > 14:
                return None
            g = g.prune_renumber(); g.validate()
            return g
        # subtree splice: replace one node in parent with compatible node from donor
        ga = a.prune_renumber(); gb = b.prune_renumber()
        for _ in range(30):
            parent = ga.clone(); donor = gb.clone()
            pn = parent.nodes[int(rng.integers(0, len(parent.nodes)))]
            dn = donor.nodes[int(rng.integers(0, len(donor.nodes)))]
            ptypes = parent.types(); dtypes = donor.types()
            # ensure donor node inputs available: clone donor's subgraph rooted at dn into parent
            sub_order = []
            visited = set()
            def dfs(i):
                if i in visited:
                    return
                visited.add(i)
                dnmap = donor.node_map()
                for c in dnmap[i].inputs:
                    dfs(c)
                sub_order.append(i)
            dfs(dn.id)
            # replace pn in parent with donor subtree if type compatible for consumers
            out_type = dtypes[dn.id]
            consumers = []
            for n in parent.nodes:
                for idx, c in enumerate(n.inputs):
                    if c == pn.id:
                        consumers.append((n.id, idx, ops.OP_CONTRACTS[n.op]["inputs"][idx]))
            if pn.id == parent.root:
                ok = out_type in ("field", "grid", "param", "procedural")
            else:
                ok = all(out_type in allowed for _, _, allowed in consumers)
            # input compatibility of parent node? if pn is itself replaced by donor node with its inputs, no need same inputs
            if not ok:
                continue
            offset = max(n.id for n in parent.nodes) + 1
            remap = {nid: offset + i for i, nid in enumerate(sub_order)}
            dnmap = donor.node_map()
            for old in sub_order:
                n = dnmap[old]
                inp = [remap[c] if c in remap else parent.root for c in n.inputs] if len(n.inputs) == 1 and n.inputs[0] not in remap else [remap[c] for c in n.inputs]
                # for leaf donor source inputs empty
                parent.nodes.append(GNode(remap[old], n.op, [remap[c] for c in n.inputs], dict(n.params)))
            new_root = remap[dn.id]
            # replace pn occurrences in consumers/root
            if pn.id == parent.root:
                parent.root = new_root
            else:
                for n in parent.nodes:
                    for i, c in enumerate(n.inputs):
                        if c == pn.id:
                            n.inputs[i] = new_root
            g = parent.prune_renumber()
            if len(g.nodes) > 14:
                continue
            g.validate()
            g.meta["origin"] = "crossover_splice"
            return g
        return None
    except Exception:
        return None


def novelty_features(genome: Genome, metrics: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Feature vector combining operation composition and behavior."""
    ops_order = list(ops.OP_CONTRACTS.keys())
    counts = {op: 0 for op in ops_order}
    for n in genome.nodes:
        counts[n.op] = counts.get(n.op, 0) + 1
    n = max(len(genome.nodes), 1)
    structural = [counts[op] / n for op in ops_order]
    # extra structural descriptors
    source_ops = [k for k, v in ops.OP_CONTRACTS.items() if v["kind"] == "source"]
    src = [1.0 if any(nd.op == s for nd in genome.nodes) else 0.0 for s in source_ops]
    depth = 0
    nm = genome.node_map(); memo = {}
    def dep(i):
        if i in memo: return memo[i]
        nd = nm[i]
        memo[i] = 0 if not nd.inputs else 1 + max(dep(c) for c in nd.inputs)
        return memo[i]
    depth = dep(genome.root)
    extra = [depth / 8.0, len(genome.nodes) / 14.0, sum(1 for nd in genome.nodes if len(nd.inputs) == 2)]
    if metrics:
        b = metrics.get("bytes", metrics.get("complete_bytes", 0.0))
        e = metrics.get("surface_rms", 0.0)
        mx = metrics.get("surface_max", 0.0)
        td = metrics.get("decode_ms", 0.0)
        tg = metrics.get("gpu_ms_surrogate", metrics.get("gpu_cost", 0.0))
        mem = metrics.get("memory_bytes", 0.0)
        comp = metrics.get("complexity", 0.0)
        behav = [math.log1p(max(b, 1.0)) / 12.0,
                 min(e, 1.0), min(mx, 1.0),
                 math.log1p(max(td, 0.0)) / 6.0,
                 math.log1p(max(tg, 0.0)) / 6.0,
                 math.log1p(max(mem, 1.0)) / 16.0,
                 min(comp, 31.0) / 32.0,
                 metrics.get("sign_mismatch", 0.0),
                 metrics.get("feasible", 0.0)]
    else:
        behav = [0.0] * 9
    feats = np.concatenate([np.asarray(structural + src + extra + behav, dtype=np.float64)])
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def structural_key_features(genome: Genome) -> Dict[str, Any]:
    return {"nodes": len(genome.nodes), "depth": genome.topo_order() and _depth(genome),
            "ops": [nd.op for nd in genome.nodes], "signature": genome.signature()}


def _depth(genome: Genome) -> int:
    nm = genome.node_map(); memo = {}
    def dep(i):
        if i in memo: return memo[i]
        nd = nm[i]; memo[i] = 0 if not nd.inputs else 1 + max(dep(c) for c in nd.inputs)
        return memo[i]
    return dep(genome.root)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    import ge_dataset, ge_operations
    ds = ge_dataset.build_dataset(); ctx = ge_operations.GEContext(ds)
    for g in seed_genomes(rng)[:6]:
        m = compile_genome(ctx, g, "sphere")
        ev = ge_operations.fast_metrics(m, ctx.get_split("sphere"), "val")
        dr = ge_operations.measure_decode(m, "sphere", g.signature())
        print(g.meta.get("seed_name"), g.signature(), len(g.nodes), round(ev["surface_rms"], 4), dr["raw_bytes"], dr["decode_sec_median"])
    for i in range(5):
        g = random_genome(rng); m = compile_genome(ctx, g, "sphere"); ev = ge_operations.fast_metrics(m, ctx.get_split("sphere"), "val")
        print("rand", [n.op for n in g.nodes], round(ev["surface_rms"], 4), ops_len := len(g.nodes))
        mm = mutate(g, rng)
        if mm:
            gm = compile_genome(ctx, mm, "sphere")
            print(" mut", [n.op for n in mm.nodes])


def structural_features(genome: Genome) -> np.ndarray:
    """Structural-only feature vector for offline neural proposal ranking."""
    f = novelty_features(genome, None)
    # behavior block is last 9 entries; structural block precedes it
    return np.asarray(f[:-9], dtype=np.float64)
