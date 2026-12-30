#!/usr/bin/env python3
"""Composite structural dictionary extraction, normalization and cost-aware reuse.

Extracts repeated structural subgraphs (ignoring numeric parameter values),
turns them into parameterized definitions, replaces occurrences with bounded
call instances, validates exact/approximate behavior, prunes unused entries,
merges duplicates, records lookup locality and measures definition/instance
bytes versus independent storage.  Also provides quantization tests and local
residual correction for quantized instance parameters.
"""
from __future__ import annotations

import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sdf_grammar as sg

COMMUTATIVE = {"union", "intersect", "smooth_union", "smooth_intersect", "add"}


def _node_signature_recursive(prog: sg.Program, nid: int, memo: Dict[int, str]) -> str:
    if nid in memo:
        return memo[nid]
    nd = prog.nodes[nid]
    if nd.kind == "call":
        sig = f"call:{nd.def_id}"
    else:
        child_sigs = [_node_signature_recursive(prog, c, memo) for c in nd.children]
        if nd.op in COMMUTATIVE:
            child_sigs = sorted(child_sigs)
        # numeric parameters replaced by '#': structural similarity ignores
        # diameters/orientations so shapes with different dimensions share one
        # normalized template.
        sig = f"{nd.kind}:{nd.op}:{nd.def_id}:{len(nd.args)}:{len(nd.xform)}:{nd.xform[8] if nd.xform else 0}:(" + ",".join(child_sigs) + ")"
    memo[nid] = sig
    return sig


def _reachable(prog: sg.Program) -> List[int]:
    seen = set()
    order = []
    stack = [prog.root]
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i); order.append(i)
        nd = prog.nodes[i]
        stack.extend(reversed(nd.children))
    return order


def _use_counts(prog: sg.Program) -> Dict[int, int]:
    reach = _reachable(prog)
    counts = {i: 0 for i in reach}
    counts[prog.root] += 1
    for i in reach:
        for c in prog.nodes[i].children:
            if c in counts:
                counts[c] += 1
    return counts


def _canonical_order(prog: sg.Program, root: int):
    """DFS subtree order using canonical child order for commutative ops."""
    sig_memo: Dict[int, str] = {}
    order: List[int] = []
    seen = set()
    ordered_children: Dict[int, Tuple[int, ...]] = {}

    def visit(i):
        if i in seen:
            return
        seen.add(i)
        nd = prog.nodes[i]
        ch = list(nd.children)
        if nd.op in COMMUTATIVE and len(ch) == 2:
            if _node_signature_recursive(prog, ch[1], sig_memo) < _node_signature_recursive(prog, ch[0], sig_memo):
                ch = [ch[1], ch[0]]
        ordered_children[i] = tuple(ch)
        for c in ch:
            visit(c)
        order.append(i)
    visit(root)
    idx = {old: new for new, old in enumerate(order)}
    links = []
    for old in order:
        links.append((idx[old], tuple(idx[c] for c in ordered_children[old])))
    return order, links


def _subtree_nodes(prog: sg.Program, root: int) -> Tuple[List[int], List[Tuple[int, int]]]:
    return _canonical_order(prog, root)


def _has_call_node(prog: sg.Program, root: int) -> bool:
    nodes, _ = _subtree_nodes(prog, root)
    return any(prog.nodes[i].kind == "call" for i in nodes)


def _collect_slot_values(prog: sg.Program, root: int) -> List[float]:
    nodes, links = _canonical_order(prog, root)
    vals: List[float] = []
    for i in nodes:
        nd = prog.nodes[i]
        if nd.kind == "const":
            vals.append(float(nd.params[0]))
        elif nd.kind == "call":
            vals.extend(float(a) for a in nd.args)
            vals.extend(float(x) for x in nd.xform)
        else:
            vals.extend(float(p) for p in nd.params)
    return vals


def _template_from_subtree(prog: sg.Program, root: int,
                           occurrence_roots: Optional[Sequence[int]] = None) -> Tuple[sg.Definition, int, List[List[float]], int]:
    """Create a parameter-slotted template; fixed values stay literal."""
    if occurrence_roots is None:
        occurrence_roots = [root]
    nodes, links = _canonical_order(prog, root)
    all_vals = [_collect_slot_values(prog, r) for r in occurrence_roots]
    nslots_raw = len(all_vals[0]) if all_vals else 0
    # determine which parameter positions vary across occurrences
    variable = []
    rep_vals = []
    for j in range(nslots_raw):
        vals = [a[j] for a in all_vals]
        rep = float(np.float32(vals[0]))
        rep_vals.append(rep)
        if any(abs(v - vals[0]) > 1e-6 for v in vals[1:]):
            variable.append(j)
    var_map = {pos: k for k, pos in enumerate(variable)}
    cursor = [0]
    dnodes = []
    for old_id, (local_id, children) in zip(nodes, links):
        nd = prog.nodes[old_id]
        def make_params(count):
            out = []
            for _ in range(count):
                pos = cursor[0]; cursor[0] += 1
                if pos in var_map:
                    out.append(sg.ParamRef(var_map[pos]))
                else:
                    out.append(float(rep_vals[pos]))
            return tuple(out)
        if nd.kind == "const":
            params = make_params(1)
        elif nd.kind == "primitive":
            params = make_params(len(nd.params))
        elif nd.kind == "combine":
            params = make_params(len(nd.params))
        elif nd.kind == "transform":
            params = make_params(len(nd.params))
        elif nd.kind == "residual":
            params = make_params(len(nd.params))
        else:
            raise ValueError("cannot template call nodes")
        dnodes.append(sg.Node(nd.kind, nd.op, children, params))
    nvar = len(variable)
    # Build args lists in the same canonical traversal slot order
    args_lists = [[float(a[pos]) for pos in variable] for a in all_vals]
    d = sg.Definition(name="dict_template", num_params=nvar, root=len(nodes) - 1, nodes=dnodes)
    d.validate()
    return d, nvar, args_lists, len(variable)


def _rebuild_with_defs(prog: sg.Program, new_def: Optional[sg.Definition] = None,
                       replacements: Optional[Dict[int, Tuple[int, List[float]]]] = None,
                       extra_defs: Optional[List[sg.Definition]] = None) -> sg.Program:
    replacements = replacements or {}
    defs = list(prog.definitions)
    def_id_new = None
    if new_def is not None:
        def_id_new = len(defs)
        defs.append(new_def)
    pb = sg.ProgramBuilder(definitions=defs)
    memo: Dict[int, int] = {}

    def rebuild(nid: int) -> int:
        if nid in memo:
            return memo[nid]
        if nid in replacements:
            def_id, args = replacements[nid]
            xform = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            out = pb.call(def_id, args, xform)
            memo[nid] = out
            return out
        nd = prog.nodes[nid]
        if nd.kind == "const":
            out = pb.const(float(nd.params[0]))
        elif nd.kind == "primitive":
            out = pb.primitive(nd.op, nd.params)
        elif nd.kind == "combine":
            ca = rebuild(nd.children[0]); cb = rebuild(nd.children[1])
            k = float(nd.params[0]) if nd.params else None
            out = pb.combine(nd.op, ca, cb, k)
        elif nd.kind == "transform":
            c = rebuild(nd.children[0])
            out = pb.transform(nd.op, c, nd.params)
        elif nd.kind == "residual":
            c = rebuild(nd.children[0])
            p = nd.params
            out = pb.residual(c, p[0:3], p[3:6], p[6], p[7:17])
        elif nd.kind == "call":
            out = pb.call(int(nd.def_id), nd.args, nd.xform)
        else:
            raise ValueError(nd.kind)
        memo[nid] = out
        return out

    new_root = rebuild(prog.root)
    new_prog = sg.Program(pb.nodes, new_root, defs)
    new_prog.validate()
    return new_prog


def prune_unused_definitions(prog: sg.Program) -> Tuple[sg.Program, int]:
    used = set()
    stack = [prog.root]
    while stack:
        nid = stack.pop()
        nd = prog.nodes[nid]
        if nd.children:
            stack.extend(nd.children)
        if nd.kind == "call" and nd.def_id is not None:
            if nd.def_id not in used:
                used.add(nd.def_id)
                for dn in prog.definitions[nd.def_id].nodes:
                    if dn.kind == "call" and dn.def_id is not None:
                        stack_extra = dn.def_id
                        # handle nested definitions below via loop over defs
    changed = True
    while changed:
        changed = False
        defs_to_scan = list(used)
        for di in defs_to_scan:
            for dn in prog.definitions[di].nodes:
                if dn.kind == "call" and dn.def_id is not None and dn.def_id not in used:
                    used.add(dn.def_id); changed = True
    if len(used) == len(prog.definitions):
        return prog, 0
    mapping = {}
    new_defs = []
    for di, d in enumerate(prog.definitions):
        if di in used:
            mapping[di] = len(new_defs)
            # remap nested calls according to old ids? keep if cycle-free and
            # preserve earlier ids; construct temporary placeholder mapped below
            new_defs.append(d)
    # rebuild definitions remapping call def_id
    remapped_defs = []
    for old_di in sorted(used):
        d = prog.definitions[old_di]
        nodes = []
        for nd in d.nodes:
            if nd.kind == "call" and nd.def_id is not None:
                if nd.def_id not in mapping:
                    # dropped definition referenced by a used definition: keep it
                    pass
            nodes.append(sg.Node(nd.kind, nd.op, nd.children, nd.params,
                                 mapping.get(nd.def_id, nd.def_id) if nd.kind == "call" else None,
                                 nd.args, nd.xform))
        ndef = sg.Definition(name=d.name, num_params=d.num_params, root=d.root, nodes=nodes)
        remapped_defs.append(ndef)
    pb = sg.ProgramBuilder(definitions=remapped_defs)
    memo = {}
    def rebuild(nid):
        if nid in memo:
            return memo[nid]
        nd = prog.nodes[nid]
        if nd.kind == "const":
            out = pb.const(nd.params[0])
        elif nd.kind == "primitive":
            out = pb.primitive(nd.op, nd.params)
        elif nd.kind == "combine":
            ca = rebuild(nd.children[0]); cb = rebuild(nd.children[1])
            out = pb.combine(nd.op, ca, cb, float(nd.params[0]) if nd.params else None)
        elif nd.kind == "transform":
            out = pb.transform(nd.op, rebuild(nd.children[0]), nd.params)
        elif nd.kind == "residual":
            p = nd.params
            out = pb.residual(rebuild(nd.children[0]), p[0:3], p[3:6], p[6], p[7:17])
        elif nd.kind == "call":
            out = pb.call(mapping[int(nd.def_id)], nd.args, nd.xform)
        else:
            raise ValueError(nd.kind)
        memo[nid] = out
        return out
    root = rebuild(prog.root)
    out = sg.Program(pb.nodes, root, remapped_defs)
    out.validate()
    pruned = len(prog.definitions) - len(used)
    return out, pruned


def merge_duplicate_definitions(prog: sg.Program) -> Tuple[sg.Program, int]:
    if not prog.definitions:
        return prog, 0
    # compute hashes; merge definitions with identical canonical hashes
    mapping = {}
    seen = {}
    merged = 0
    new_defs = []
    for di, d in enumerate(prog.definitions):
        # validate/hash
        d.validate()
        if d.hash in seen:
            mapping[di] = seen[d.hash]
            merged += 1
        else:
            mapping[di] = len(new_defs)
            seen[d.hash] = mapping[di]
            new_defs.append(d)
    if merged == 0:
        return prog, 0
    # remap definitions call references
    remapped_defs = []
    for d in new_defs:
        nodes = []
        for nd in d.nodes:
            if nd.kind == "call" and nd.def_id is not None:
                nodes.append(sg.Node(nd.kind, nd.op, nd.children, nd.params,
                                     mapping.get(nd.def_id, nd.def_id), nd.args, nd.xform))
            else:
                nodes.append(nd)
        remapped_defs.append(sg.Definition(name=d.name, num_params=d.num_params,
                                           root=d.root, nodes=nodes))
    pb = sg.ProgramBuilder(definitions=remapped_defs)
    memo = {}
    def rebuild(nid):
        if nid in memo:
            return memo[nid]
        nd = prog.nodes[nid]
        if nd.kind == "const":
            out = pb.const(nd.params[0])
        elif nd.kind == "primitive":
            out = pb.primitive(nd.op, nd.params)
        elif nd.kind == "combine":
            out = pb.combine(nd.op, rebuild(nd.children[0]), rebuild(nd.children[1]),
                             float(nd.params[0]) if nd.params else None)
        elif nd.kind == "transform":
            out = pb.transform(nd.op, rebuild(nd.children[0]), nd.params)
        elif nd.kind == "residual":
            p = nd.params
            out = pb.residual(rebuild(nd.children[0]), p[0:3], p[3:6], p[6], p[7:17])
        elif nd.kind == "call":
            out = pb.call(mapping.get(int(nd.def_id), int(nd.def_id)), nd.args, nd.xform)
        else:
            raise ValueError(nd.kind)
        memo[nid] = out
        return out
    out = sg.Program(pb.nodes, rebuild(prog.root), remapped_defs)
    out.validate()
    return out, merged


def order_definitions_by_locality(prog: sg.Program) -> sg.Program:
    if len(prog.definitions) <= 1:
        return prog
    usage = [0] * len(prog.definitions)
    for nd in prog.nodes:
        if nd.kind == "call" and nd.def_id is not None:
            usage[nd.def_id] += 1
    for d in prog.definitions:
        for nd in d.nodes:
            if nd.kind == "call" and nd.def_id is not None:
                usage[nd.def_id] += 1
    order = sorted(range(len(prog.definitions)), key=lambda i: (-usage[i], i))
    # definitions may only reference earlier ids; stable topological order
    # preserving dependencies: sort by dependency height then usage would break
    # optimal frequency order; only reorder if no nested calls
    if any(nd.kind == "call" for d in prog.definitions for nd in d.nodes):
        return prog
    mapping = {old: new for new, old in enumerate(order)}
    new_defs = [prog.definitions[old] for old in order]
    pb = sg.ProgramBuilder(definitions=new_defs)
    memo = {}
    def rebuild(nid):
        if nid in memo:
            return memo[nid]
        nd = prog.nodes[nid]
        if nd.kind == "const":
            out = pb.const(nd.params[0])
        elif nd.kind == "primitive":
            out = pb.primitive(nd.op, nd.params)
        elif nd.kind == "combine":
            out = pb.combine(nd.op, rebuild(nd.children[0]), rebuild(nd.children[1]),
                             float(nd.params[0]) if nd.params else None)
        elif nd.kind == "transform":
            out = pb.transform(nd.op, rebuild(nd.children[0]), nd.params)
        elif nd.kind == "residual":
            p = nd.params
            out = pb.residual(rebuild(nd.children[0]), p[0:3], p[3:6], p[6], p[7:17])
        elif nd.kind == "call":
            out = pb.call(mapping[int(nd.def_id)], nd.args, nd.xform)
        else:
            raise ValueError(nd.kind)
        memo[nid] = out
        return out
    root = rebuild(prog.root)
    out = sg.Program(pb.nodes, root, new_defs)
    out.validate()
    return out


def build_structural_dictionary(prog: sg.Program, max_entries: int = 8,
                                verify_points: Optional[np.ndarray] = None,
                                min_nodes: int = 2) -> Dict[str, Any]:
    t0 = time.perf_counter()
    original_bytes = len(sg.serialize_program(prog))
    original = prog
    if verify_points is None:
        rng = np.random.default_rng(5150)
        verify_points = rng.uniform(-0.6, 0.6, size=(128, 3))
    original_vals = original.eval(verify_points)
    current = prog
    entries = []
    total_merged = 0
    total_pruned = 0
    for _ in range(max_entries):
        reach = _reachable(current)
        use = _use_counts(current)
        memo: Dict[int, str] = {}
        groups: Dict[str, List[int]] = {}
        for nid in reach:
            sig = _node_signature_recursive(current, nid, memo)
            groups.setdefault(sig, []).append(nid)
        candidates = []
        for sig, ids in groups.items():
            # only composite subtrees that contain no call nodes and are used
            # multiple times through distinct nodes or repeated DAG references
            if len(ids) < 2 and not any(use.get(i, 0) >= 2 for i in ids):
                continue
            first = ids[0]
            nodes, _ = _subtree_nodes(current, first)
            if len(nodes) < min_nodes:
                continue
            if any(current.nodes[i].kind in ("call", "const") for i in nodes):
                continue
            # representative must not contain these other nodes; skip overlaps
            occurrence_nodes = [i for i in ids if not _has_call_node(current, i)]
            if len(occurrence_nodes) < 2:
                continue
            # estimate raw subtree serialized size saving
            rep_nd = current.nodes[first]
            # approximate: parameter+node count; actual acceptance uses bytes
            complexity = sum(1 + len(current.nodes[i].params) + len(current.nodes[i].children) for i in nodes)
            candidates.append((complexity * (len(occurrence_nodes) - 1), sig, occurrence_nodes))
        if not candidates:
            break
        candidates.sort(key=lambda x: -x[0])
        accepted_any = False
        for score, sig, ids in candidates[:12]:
            try:
                d, nslots, args_lists, _ = _template_from_subtree(current, ids[0], ids)
                def_id = len(current.definitions)
                replacements = {i: (def_id, args_lists[k]) for k, i in enumerate(ids)}
                cand = _rebuild_with_defs(current, new_def=d, replacements=replacements)
                cand_bytes = len(sg.serialize_program(cand))
                if cand_bytes >= len(sg.serialize_program(current)):
                    continue
                # exactness validation (float32 serialization implemented only
                # when comparing via deserialized candidate)
                cand2 = sg.deserialize_program(sg.serialize_program(cand))
                vals_orig = original.eval(verify_points)
                vals_new = cand2.eval(verify_points)
                err = float(np.max(np.abs(vals_new - vals_orig)))
                if err > 2e-4:
                    continue
                current = cand
                entries.append({
                    "entry_id": len(entries), "template_hash": d.hash,
                    "occurrences": len(ids), "parameter_slots": nslots,
                    "template_nodes": len(d.nodes),
                    "definition_bytes": len(sg._definition_payload(d)) + 8,
                    "call_instance_bytes": 16 + 4 * nslots,
                    "bytes_before": len(sg.serialize_program(original)) if not entries else None,
                    "bytes_after": cand_bytes,
                    "max_value_diff_vs_original": err,
                })
                accepted_any = True
                break
            except Exception:
                continue
        if not accepted_any:
            break
    # duplicate merge, unused pruning, locality ordering
    current, merged = merge_duplicate_definitions(current)
    total_merged += merged
    current, pruned = prune_unused_definitions(current)
    total_pruned += pruned
    current = order_definitions_by_locality(current)
    final_bytes = len(sg.serialize_program(current))
    # compute usage/locality on final program
    usage = [0] * len(current.definitions)
    for nd in current.nodes:
        if nd.kind == "call" and nd.def_id is not None:
            usage[nd.def_id] += 1
    avg_call_index = (float(np.mean([nd.def_id for nd in current.nodes if nd.kind == "call"]))
                      if any(nd.kind == "call" for nd in current.nodes) else None)
    return {
        "program": current,
        "entries": entries,
        "entry_count": len(current.definitions),
        "merged_duplicates": total_merged,
        "pruned_unused": total_pruned,
        "original_bytes": original_bytes,
        "dictionary_program_bytes": final_bytes,
        "definition_bytes_total": sum(len(sg._definition_payload(d)) + 8 for d in current.definitions),
        "instance_bytes_total": sum(16 + 4 * len(nd.args) + 4 * len(nd.xform)
                                    for nd in current.nodes if nd.kind == "call"),
        "bytes_saved": original_bytes - final_bytes,
        "compression_gain_fraction": (original_bytes - final_bytes) / max(original_bytes, 1),
        "definition_usage_counts": usage,
        "average_call_definition_index": avg_call_index,
        "invalid_indirection_note": "calls are bounded by Program validation (max call depth, acyclic earlier-only definition references)",
        "runtime_sec": time.perf_counter() - t0,
    }


def quantize_program_parameters(prog: sg.Program, mode: str = "fp16") -> sg.Program:
    """Quantize primitive/transform/combine numeric parameters (except centers? all geometry)."""
    def q(v: float) -> float:
        if mode == "fp16":
            return float(np.float16(v))
        if mode == "int8_step":
            return float(round(v * 127.0) / 127.0)
        if mode == "fp32":
            return float(np.float32(v))
        raise ValueError(mode)
    pb = sg.ProgramBuilder(definitions=list(prog.definitions))
    memo = {}
    def rebuild(nid):
        if nid in memo:
            return memo[nid]
        nd = prog.nodes[nid]
        if nd.kind == "const":
            out = pb.const(q(float(nd.params[0])))
        elif nd.kind == "primitive":
            p = list(nd.params)
            # preserve positive radii/scales after quantization
            p2 = []
            for i, v in enumerate(p):
                vv = q(float(v))
                if i >= 3 and nd.op != "plane":
                    vv = max(vv, 1e-4)
                if nd.op == "plane" and i < 3:
                    vv = q(float(v))
                p2.append(vv)
            out = pb.primitive(nd.op, p2)
        elif nd.kind == "combine":
            ca = rebuild(nd.children[0]); cb = rebuild(nd.children[1])
            k = None
            if nd.params:
                k = max(abs(q(float(nd.params[0]))), 1e-4)
            out = pb.combine(nd.op, ca, cb, k)
        elif nd.kind == "transform":
            p = list(nd.params)
            if nd.op == "rotate":
                p = list(sg.normalize_quat(p))
            elif nd.op in ("scale_uniform", "scale_anisotropic", "repeat_translate", "repeat_radial"):
                p = [max(abs(q(float(v))), 1e-4) for v in p]
            elif nd.op in ("reflect", "symmetry_fold"):
                n = np.asarray(p[:3], dtype=np.float64); n /= max(np.linalg.norm(n), 1e-9)
                p = [*n.tolist(), float(q(float(p[3])))]
            else:
                p = [q(float(v)) for v in p]
            out = pb.transform(nd.op, rebuild(nd.children[0]), p)
        elif nd.kind == "residual":
            p = list(nd.params)
            p[0:3] = [q(float(v)) for v in p[0:3]]
            p[3:6] = [max(abs(q(float(v))), 1e-3) for v in p[3:6]]
            p[6] = float(np.clip(q(float(p[6])), 0.02, 0.45))
            p[7:17] = [q(float(v)) for v in p[7:17]]
            out = pb.residual(rebuild(nd.children[0]), p[0:3], p[3:6], p[6], p[7:17])
        elif nd.kind == "call":
            # quantize instance arguments
            args = [q(float(a)) for a in nd.args]
            out = pb.call(int(nd.def_id), args, nd.xform)
        else:
            raise ValueError(nd.kind)
        memo[nid] = out
        return out
    root = rebuild(prog.root)
    return sg.Program(pb.nodes, root, list(prog.definitions))


def fit_local_residual_correction(base_prog: sg.Program, ref_values: np.ndarray,
                                  field_points: np.ndarray, bounds_min: np.ndarray,
                                  bounds_max: np.ndarray, blend: float = 0.08,
                                  center: Optional[np.ndarray] = None,
                                  half: Optional[np.ndarray] = None) -> Tuple[sg.Program, np.ndarray, int, np.ndarray]:
    """Fit a single bounded quadratic residual node around `base_prog`."""
    if center is None:
        center = 0.5 * (bounds_min + bounds_max)
    if half is None:
        half = 0.5 * (bounds_max - bounds_min)
    P = np.asarray(field_points, dtype=np.float64)
    u = (P - center[None, :]) / half[None, :]
    A = np.stack([
        np.ones(len(P)), u[:, 0], u[:, 1], u[:, 2],
        u[:, 0] ** 2, u[:, 0] * u[:, 1], u[:, 0] * u[:, 2],
        u[:, 1] ** 2, u[:, 1] * u[:, 2], u[:, 2] ** 2,
    ], axis=1)
    base_val = base_prog.eval(P)
    target = np.asarray(ref_values, dtype=np.float64) - base_val
    # windowed fit: evaluate window weight at points; Eq residual field is w*poly
    # Solve weighted least squares accounting for window magnitude so coefficients
    # are fitted where the window is nonzero.
    w = np.ones(len(P))
    for ax in range(3):
        s = np.clip((1.0 - np.abs(u[:, ax])) / max(2.0 * blend, 1e-6), 0.0, 1.0)
        w *= s * s * (3.0 - 2.0 * s)
    A_w = A * w[:, None]
    coef, *_ = np.linalg.lstsq(A_w, target, rcond=None)
    pb = sg.ProgramBuilder()
    # rebuild base with new defs? base_prog may have definitions/calls; clone via
    # serialization/rebuild is complex; reconstruct base program with same defs.
    pb = sg.ProgramBuilder(definitions=list(base_prog.definitions))
    memo = {}
    def rebuild(nid):
        if nid in memo:
            return memo[nid]
        nd = base_prog.nodes[nid]
        if nd.kind == "const":
            out = pb.const(nd.params[0])
        elif nd.kind == "primitive":
            out = pb.primitive(nd.op, nd.params)
        elif nd.kind == "combine":
            out = pb.combine(nd.op, rebuild(nd.children[0]), rebuild(nd.children[1]),
                             float(nd.params[0]) if nd.params else None)
        elif nd.kind == "transform":
            out = pb.transform(nd.op, rebuild(nd.children[0]), nd.params)
        elif nd.kind == "residual":
            p = nd.params
            out = pb.residual(rebuild(nd.children[0]), p[0:3], p[3:6], p[6], p[7:17])
        elif nd.kind == "call":
            out = pb.call(int(nd.def_id), nd.args, nd.xform)
        else:
            raise ValueError(nd.kind)
        memo[nid] = out
        return out
    base_root = rebuild(base_prog.root)
    new_root = pb.residual(base_root, center.tolist(), half.tolist(), blend, coef.tolist())
    out = sg.Program(pb.nodes, new_root, list(base_prog.definitions))
    out.validate()
    residual_node_bytes = 3 + (17 * 5) + 4 + 2  # node header + params + pointer
    return out, coef, residual_node_bytes, w


def dictionary_cost_analysis(program: sg.Program, test_points: np.ndarray,
                             ref_values: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Compare independent storage vs shared structural dictionary for a program."""
    original_bytes = len(sg.serialize_program(program))
    res = build_structural_dictionary(program, verify_points=test_points)
    new_prog = res["program"]
    vals_old = program.eval(test_points)
    vals_new = new_prog.eval(test_points)
    out = {
        **{k: v for k, v in res.items() if k != "program"},
        "max_value_diff": float(np.max(np.abs(vals_old - vals_new))),
        "independent_program_bytes": original_bytes,
        "shared_program_bytes": len(sg.serialize_program(new_prog)),
        "shared_definition_count": len(new_prog.definitions),
    }
    # quantized instance parameters with residual correction
    q_prog = quantize_program_parameters(program, "fp16") if not new_prog.definitions else quantize_program_parameters(new_prog, "fp16")
    q_err = float(np.sqrt(np.mean((q_prog.eval(test_points) - vals_old) ** 2)))
    out["quantized_instance_fp16_field_rmse"] = q_err
    out["quantized_instance_fp16_field_max"] = float(np.max(np.abs(q_prog.eval(test_points) - vals_old)))
    if ref_values is not None:
        bounds_min = test_points.min(axis=0); bounds_max = test_points.max(axis=0)
        fixed, coef, nbytes, w = fit_local_residual_correction(q_prog, ref_values, test_points,
                                                              bounds_min, bounds_max)
        f = fixed.eval(test_points)
        out["quantized_plus_residual_field_rmse"] = float(np.sqrt(np.mean((f - vals_old) ** 2)))
        out["quantized_plus_residual_field_max"] = float(np.max(np.abs(f - vals_old)))
        out["residual_node_bytes"] = int(nbytes)
    return out
