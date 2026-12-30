#!/usr/bin/env python3
"""Cross-object procedural library (Prompt 15).

Two genuinely executable artifacts are measured:
  * PDL1 skeleton library: canonical program skeletons (typed op topology and
    parameter schemas) discovered across objects are stored once; each object
    stores a skeleton reference plus its parameter stream.  Programs are
    reconstructed from the library and verified against the originals.
  * primitive-template reuse statistics and tolerant template snapping:
    discovered primitive shape templates are clustered across objects and the
    geometry error from snapping to a shared canonical template is measured.

All bytes are actual complete container bytes (raw and zlib-6), including
headers, skeleton table and per-object metadata/payloads.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import time
import zlib
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import pd_grammar as pg
import pd_discovery as disc

MAGIC_LIB = b"PDL1"
VERSION = 1
KIND_IDS = pg.KIND_IDS
OP_IDS = pg.OP_IDS
OP_LOOKUP = pg.OP_LOOKUP


def _reachable_nodes(prog: pg.ProcProgram) -> Tuple[List[int], int]:
    reach = set()
    def mark(i):
        if i in reach:
            return
        reach.add(i)
        for c in prog.nodes[i].children:
            mark(c)
    mark(prog.root)
    order = sorted(reach)
    remap = {old: new for new, old in enumerate(order)}
    return order, remap


def _canonical_descriptor(nd: pg.Node, child_positions: Sequence[int]) -> Tuple[str, str, Tuple[int, ...], int]:
    return (nd.kind, nd.op, tuple(int(x) for x in child_positions), len(nd.params))


def extract_skeleton(prog: pg.ProcProgram) -> Dict[str, Any]:
    """Extract a definitions-free skeleton + parameter vector from a program."""
    if prog.definitions:
        # flatten one level of instance definitions where possible? For library
        # accounting we require self-contained programs; represent definitions
        # as part of the payload (fallback: include definitions separately).
        pass
    order, remap = _reachable_nodes(prog)
    descriptors = []
    params: List[float] = []
    for old in order:
        nd = prog.nodes[old]
        ch = tuple(remap[c] for c in nd.children)
        descriptors.append(_canonical_descriptor(nd, ch))
        params.extend(float(x) for x in nd.params)
    root_new = remap[prog.root]
    # include definitions count/op schemas in signature for programs with defs
    defs_sig = []
    def_params = []
    for d in prog.definitions:
        sub = extract_skeleton(d)
        defs_sig.append(sub["descriptors"])
        def_params.append(sub["params"])
    key_obj = {"nodes": descriptors, "root": root_new, "defs": defs_sig}
    key = json.dumps(key_obj, sort_keys=True, separators=(",", ":"))
    return {"descriptors": descriptors, "params": params, "root": root_new,
            "defs": defs_sig, "def_params": def_params,
            "skeleton_key": hashlib.sha256(key.encode()).hexdigest(),
            "key_obj": key_obj}


def reconstruct_program(skel: Dict[str, Any], params: Sequence[float]) -> pg.ProcProgram:
    nodes: List[pg.Node] = []
    pos = 0
    for kind, op, ch, npar in skel["descriptors"]:
        pr = tuple(float(x) for x in params[pos:pos + npar])
        pos += npar
        nodes.append(pg.Node(kind, op, tuple(ch), pr))
    if pos != len(params):
        raise ValueError("skeleton parameter count mismatch")
    defs: List[pg.ProcProgram] = []
    dpos = 0
    for di, def_skel in enumerate(skel.get("defs", [])):
        dparams = skel.get("def_params", [[]])[di] if skel.get("def_params") else []
        sub_skel = {"descriptors": def_skel, "params": list(dparams)}
        # def_params may store params list already
        defs.append(reconstruct_program(sub_skel, list(dparams)))
        dpos += 1
    return pg.ProcProgram(nodes, int(skel["root"]), defs)


def _pack_skeleton_table(skeletons: Sequence[Dict[str, Any]]) -> bytes:
    # compact deterministic binary skeleton table
    out = bytearray()
    out += struct.pack("<I", len(skeletons))
    for sk in skeletons:
        out += struct.pack("<I", int(sk["root"]))
        out += struct.pack("<I", len(sk["descriptors"]))
        for kind, op, ch, npar in sk["descriptors"]:
            out += struct.pack("<BH", KIND_IDS[kind], OP_IDS[(kind, op)])
            out += struct.pack("<H", len(ch))
            for c in ch:
                out += struct.pack("<H", int(c))
            out += struct.pack("<H", int(npar))
        defs = sk.get("defs", [])
        out += struct.pack("<I", len(defs))
        for def_desc in defs:
            out += struct.pack("<I", len(def_desc))
            for kind, op, ch, npar in def_desc:
                out += struct.pack("<BH", KIND_IDS[kind], OP_IDS[(kind, op)])
                out += struct.pack("<H", len(ch))
                for c in ch:
                    out += struct.pack("<H", int(c))
                out += struct.pack("<H", int(npar))
    return bytes(out)


def _unpack_skeleton_table(buf: bytes) -> List[Dict[str, Any]]:
    off = 0
    def rd(fmt):
        nonlocal off
        sz = struct.calcsize(fmt)
        if off + sz > len(buf):
            raise ValueError("truncated skeleton table")
        vals = struct.unpack_from(fmt, buf, off); off += sz
        return vals
    n, = rd("<I")
    if n > 4096:
        raise ValueError("too many skeletons")
    skels = []
    for _ in range(n):
        root, = rd("<I")
        nn, = rd("<I")
        if nn > pg.MAX_NODES:
            raise ValueError("skeleton node count invalid")
        descs = []
        for _ in range(nn):
            kid, oid, nch = rd("<BH H")
            if kid >= len(pg.KINDS):
                raise ValueError("bad kind id")
            kop = OP_LOOKUP.get(oid)
            if kop is None or kop[0] != pg.KINDS[kid]:
                raise ValueError("bad op id")
            ch = tuple(rd("<" + "H" * nch)) if nch else ()
            npar, = rd("<H")
            descs.append([pg.KINDS[kid], kop[1], list(ch), int(npar)])
        ndefs, = rd("<I")
        defs = []
        for _ in range(ndefs):
            dn, = rd("<I")
            dd = []
            for _ in range(dn):
                kid, oid, nch = rd("<BH H")
                kop = OP_LOOKUP[oid]
                ch = list(rd("<" + "H" * nch)) if nch else []
                npar, = rd("<H")
                dd.append([pg.KINDS[kid], kop[1], ch, int(npar)])
            defs.append(dd)
        skels.append({"root": int(root), "descriptors": descs, "defs": defs})
    if off != len(buf):
        raise ValueError("trailing skeleton table bytes")
    return skels


def encode_container(shapes: Dict[str, Dict[str, Any]], skeleton_table: Sequence[Dict[str, Any]],
                     inline_skeletons: Optional[Sequence[Dict[str, Any]]] = None) -> bytes:
    """Encode PDL1 container. shapes[name] = {skeleton_id or inline_id, root, params, def_params, metadata}"""
    inline = list(inline_skeletons or [])
    header = {"format": "PDL1", "version": VERSION,
              "shapes": [
                  {"name": name, "skeleton_id": int(s["skeleton_id"]),
                   "inline_id": s.get("inline_id"), "params": len(s["params"]),
                   "metadata": s.get("metadata", {})}
                  for name, s in sorted(shapes.items())],
              "n_skeletons": len(skeleton_table), "n_inline_skeletons": len(inline)}
    hb = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    payload = bytearray()
    # shared skeleton table
    st = _pack_skeleton_table(skeleton_table)
    payload += struct.pack("<I", len(st)) + st
    it = _pack_skeleton_table(inline)
    payload += struct.pack("<I", len(it)) + it
    for name, s in sorted(shapes.items()):
        # reorder params according to the actual skeleton descriptor order for
        # this shape (including inline skeleton for held-out shapes)
        params = [float(x) for x in s["params"]]
        pb = struct.pack("<" + "f" * len(params), *params) if params else b""
        payload += struct.pack("<I", len(pb)) + pb
        dp = s.get("def_params", [])
        for arr in dp:
            ab = struct.pack("<" + "f" * len(arr), *[float(x) for x in arr]) if arr else b""
            payload += struct.pack("<I", len(ab)) + ab
    body = MAGIC_LIB + struct.pack("<II", VERSION, len(hb)) + hb + bytes(payload)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def decode_container(raw: bytes) -> Tuple[Dict[str, Any], Dict[str, pg.ProcProgram]]:
    raw = bytes(raw)
    if len(raw) < 20 or raw[:4] != MAGIC_LIB:
        raise ValueError("bad PDL1 magic or truncated")
    ver, hlen = struct.unpack_from("<II", raw, 4)
    if ver != VERSION:
        raise ValueError("unsupported PDL1 version")
    if 12 + hlen + 4 > len(raw):
        raise ValueError("bad PDL1 header length")
    body = raw[:-4]
    crc, = struct.unpack_from("<I", raw, len(raw) - 4)
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
        raise ValueError("PDL1 CRC mismatch")
    header = json.loads(raw[12:12 + hlen].decode("utf-8"))
    off = 12 + hlen
    def rd(fmt):
        nonlocal off
        sz = struct.calcsize(fmt)
        if off + sz > len(body):
            raise ValueError("truncated PDL1 payload")
        vals = struct.unpack_from(fmt, body, off); off += sz
        return vals
    slen, = rd("<I")
    if off + slen > len(body):
        raise ValueError("truncated shared skeleton table")
    shared = _unpack_skeleton_table(body[off:off + slen]); off += slen
    ilen, = rd("<I")
    if off + ilen > len(body):
        raise ValueError("truncated inline skeleton table")
    inline = _unpack_skeleton_table(body[off:off + ilen]); off += ilen
    programs: Dict[str, pg.ProcProgram] = {}
    for entry in header["shapes"]:
        name = entry["name"]
        pbytes_len, = rd("<I")
        if off + pbytes_len > len(body):
            raise ValueError("truncated shape params")
        npar = pbytes_len // 4
        params = list(struct.unpack_from("<" + "f" * npar, body, off)) if npar else []
        off += pbytes_len
        if entry.get("inline_id") is not None and int(entry["inline_id"]) >= 0:
            skel = inline[int(entry["inline_id"])]
        else:
            skel = shared[int(entry["skeleton_id"])]
        # definitions: stored count unknown from header; we need reconstruct
        # def_params. Header metadata carries definition param counts.
        dcount = int(entry.get("metadata", {}).get("n_defs", 0))
        def_params = []
        for _ in range(dcount):
            dlen, = rd("<I")
            if off + dlen > len(body):
                raise ValueError("truncated definition params")
            dn = dlen // 4
            arr = list(struct.unpack_from("<" + "f" * dn, body, off)) if dn else []
            off += dlen
            def_params.append(arr)
        sk = {"descriptors": skel["descriptors"], "root": skel["root"],
              "defs": skel.get("defs", []), "def_params": def_params}
        prog = reconstruct_program(sk, params)
        programs[name] = prog
    if off != len(body):
        raise ValueError("trailing PDL1 payload bytes")
    return header, programs


def build_skeleton_library(programs: Dict[str, pg.ProcProgram],
                           metadata: Optional[Dict[str, Dict[str, Any]]] = None,
                           train_names: Optional[Sequence[str]] = None,
                           base_skeletons: Optional[Dict[str, Dict[str, Any]]] = None,
                           include_inline: bool = True) -> Dict[str, Any]:
    """Build a PDL1 skeleton library, optionally sharing a fixed train table
    for held-out objects (any unseen skeleton is encoded inline)."""
    t0 = time.perf_counter()
    extracted = {name: extract_skeleton(prog) for name, prog in programs.items()}
    # independent byte baseline: complete PDA1 assets including minimal metadata
    independent_raw = 0; independent_zlib = 0; independent_by_shape = {}
    for name, prog in programs.items():
        asset = pg.serialize_asset(prog, {"name": name})
        z = len(zlib.compress(asset, 6))
        independent_raw += len(asset); independent_zlib += z
        independent_by_shape[name] = {"raw_bytes": len(asset), "zlib_bytes": z}
    # shared table: use base_skeletons (train) if given, else all object skeletons
    table_keys: List[str] = []
    table_by_key: Dict[str, Dict[str, Any]] = {}
    key_shape_count = Counter(extracted[name]["skeleton_key"] for name in extracted)
    if base_skeletons is not None:
        for key, sk in base_skeletons.items():
            table_by_key[key] = sk; table_keys.append(key)
    else:
        for name in sorted(extracted):
            sk = extracted[name]
            key = sk["skeleton_key"]
            if key not in table_by_key:
                table_by_key[key] = {"root": sk["root"], "descriptors": sk["descriptors"],
                                     "defs": sk["defs"]}
                table_keys.append(key)
    table_list = [table_by_key[k] for k in table_keys]
    key_to_id = {k: i for i, k in enumerate(table_keys)}
    shapes_enc: Dict[str, Dict[str, Any]] = {}
    inline_list: List[Dict[str, Any]] = []
    inline_keys: Dict[str, int] = {}
    reused = 0; inline_count = 0
    reused_cross_object = 0
    for name in sorted(extracted):
        sk = extracted[name]
        key = sk["skeleton_key"]
        meta = dict((metadata or {}).get(name, {}) or {})
        meta["n_defs"] = len(sk.get("def_params", []))
        entry = {"params": sk["params"], "def_params": sk.get("def_params", []),
                 "metadata": meta}
        if key in key_to_id:
            entry["skeleton_id"] = key_to_id[key]
            entry["inline_id"] = -1
            reused += 1
            if key_shape_count[key] >= 2:
                reused_cross_object += 1
        elif include_inline:
            if key not in inline_keys:
                inline_keys[key] = len(inline_list)
                inline_list.append({"root": sk["root"], "descriptors": sk["descriptors"],
                                    "defs": sk["defs"]})
            entry["skeleton_id"] = -1
            entry["inline_id"] = inline_keys[key]
            inline_count += 1
        else:
            entry["skeleton_id"] = -1
            entry["inline_id"] = -1
        shapes_enc[name] = entry
    raw = encode_container(shapes_enc, table_list, inline_list)
    z = zlib.compress(raw, 6)
    # decode and verify exact reconstruction
    header, decoded = decode_container(raw)
    verify = {}
    max_diff_all = 0.0
    rng = np.random.default_rng(2026)
    P = rng.uniform(-0.55, 0.55, size=(128, 3))
    all_ok = True
    for name, prog in programs.items():
        if name not in decoded:
            all_ok = False; verify[name] = {"ok": False, "error": "missing"}; continue
        v0 = prog.evaluate(P); v1 = decoded[name].evaluate(P)
        md = float(np.max(np.abs(v0 - v1))) if np.all(np.isfinite(v1)) else float("inf")
        max_diff_all = max(max_diff_all, md)
        ok = bool(np.all(np.isfinite(v1)) and md < 1e-4)
        all_ok = all_ok and ok
        verify[name] = {"ok": ok, "max_abs_diff": md, "params": len(extracted[name]["params"])}
    stats = {
        "shapes": len(programs), "unique_skeletons": len(table_list),
        "inline_skeletons": len(inline_list),
        "shapes_reusing_shared_skeleton": int(reused_cross_object),
        "shapes_stored_in_library_table": int(reused),
        "cross_object_shared_skeleton_keys": int(sum(1 for k, c in key_shape_count.items() if c >= 2)),
        "reuse_fraction": float(reused_cross_object / max(len(programs), 1)),
        "stored_table_coverage_fraction": float(reused / max(len(programs), 1)),
        "independent_raw_bytes": int(independent_raw),
        "independent_zlib_bytes": int(independent_zlib),
        "library_raw_bytes": int(len(raw)),
        "library_zlib_bytes": int(len(z)),
        "raw_bytes_saved": int(independent_raw - len(raw)),
        "zlib_bytes_saved": int(independent_zlib - len(z)),
        "raw_savings_fraction": float((independent_raw - len(raw)) / max(independent_raw, 1)),
        "zlib_savings_fraction": float((independent_zlib - len(z)) / max(independent_zlib, 1)),
        "verified_reconstruction": bool(all_ok),
        "max_abs_diff": float(max_diff_all),
        "independent_by_shape": independent_by_shape,
        "verify_by_shape": verify,
        "skeleton_table_bytes": int(len(_pack_skeleton_table(table_list))),
        "build_time_sec": time.perf_counter() - t0,
        "container": raw,
        "skeletons": {k: {"root": v["root"], "descriptors": v["descriptors"],
                          "defs": v.get("defs", [])} for k, v in table_by_key.items()},
    }
    return stats


def primitive_template_analysis(programs: Dict[str, pg.ProcProgram],
                                quant_steps: Sequence[float] = (0.0, 0.01, 0.02)) -> Dict[str, Any]:
    """Count cross-object primitive shape templates and measure geometry error
    when snapping templates to shared quantized canonical templates."""
    records = []
    # collect primitive nodes from reachable main nodes (including definitions'
    # nodes separately labelled by object)
    per_shape: Dict[str, List[Dict[str, Any]]] = {}
    op_counts = Counter()
    for name, prog in programs.items():
        items = []
        visited_defs = set()
        def walk_nodes(prog_use: pg.ProcProgram, label_scope: str):
            reach = set()
            def mark(i):
                if i in reach:
                    return
                reach.add(i)
                for c in prog_use.nodes[i].children:
                    mark(c)
            mark(prog_use.root)
            for i in sorted(reach):
                nd = prog_use.nodes[i]
                if nd.kind == "primitive" and nd.op in ("sphere",) + disc.ORIENTED_OPS:
                    tail = np.asarray(nd.params[3:4] if nd.op == "sphere" else nd.params[7:], dtype=float)
                    center = np.asarray(nd.params[:3], dtype=float)
                    items.append({"op": nd.op, "tail": tail, "center": center,
                                  "scope": label_scope})
                    op_counts[nd.op] += 1
        walk_nodes(prog, "main")
        per_shape[name] = items
    total_prims = sum(len(v) for v in per_shape.values())
    result = {"total_shared_candidate_primitives": int(total_prims),
              "operator_counts": dict(op_counts), "quant_steps": []}
    rng = np.random.default_rng(771)
    P_probe = rng.uniform(-0.55, 0.55, size=(192, 3))
    base_fields = {name: prog.evaluate(P_probe) for name, prog in programs.items()}
    for step in quant_steps:
        buckets: Dict[Tuple[Any, ...], List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)
        for name, items in per_shape.items():
            for it in items:
                if step <= 0:
                    key_tail = tuple(round(float(x), 6) for x in it["tail"])
                else:
                    key_tail = tuple(round(float(x) / step) for x in it["tail"])
                buckets[(it["op"], key_tail)].append((name, it))
        reused_groups = 0; reused_prims = 0; reused_objects = set()
        template_table = 0
        for key, members in buckets.items():
            objs = {n for n, _ in members}
            if len(objs) >= 2:
                reused_groups += 1; reused_prims += len(members); reused_objects.update(objs)
                tail_len = len(members[0][1]["tail"])
                template_table += 4 * tail_len + 4
        # measure snapping error per object by rewriting primitive tails to
        # canonical bucket mean inside the actual discovered field program
        snap_errors = {}
        for name, prog in programs.items():
            items = per_shape[name]
            if not items:
                snap_errors[name] = {"field_rms_delta": 0.0, "max_abs_delta": 0.0,
                                     "snapped_primitives": 0}
                continue
            b = pg.ProgramBuilder()
            snapped_counter = [0]
            def import_node(i: int, memo: Dict[int, int]) -> int:
                if i in memo:
                    return memo[i]
                nd = prog.nodes[i]
                ch = [import_node(c, memo) for c in nd.children]
                if nd.kind == "primitive" and nd.op in ("sphere",) + disc.ORIENTED_OPS:
                    tail = np.asarray(nd.params[3:4] if nd.op == "sphere" else nd.params[7:], dtype=float)
                    if step <= 0:
                        key_tail = tuple(round(float(x), 6) for x in tail)
                    else:
                        key_tail = tuple(round(float(x) / step) for x in tail)
                    members = buckets[(nd.op, key_tail)]
                    if len({n for n, _ in members}) >= 2:
                        canon = np.mean(np.stack([m["tail"] for _, m in members]), axis=0)
                        p_new = list(nd.params)
                        if nd.op == "sphere":
                            p_new[3] = float(canon[0])
                        else:
                            p_new[7:] = [float(x) for x in canon]
                        idx = b.add_node(nd.kind, nd.op, ch, tuple(p_new))
                        memo[i] = idx
                        snapped_counter[0] += 1
                        return idx
                idx = b.add_node(nd.kind, nd.op, ch, nd.params)
                memo[i] = idx
                return idx
            # only rewrite definitions-free programs; programs with definitions
            # keep original geometry for snapping delta measurement
            if prog.definitions:
                snap_errors[name] = {"field_rms_delta": 0.0, "max_abs_delta": 0.0,
                                     "snapped_primitives": 0, "note": "definitions preserved"}
                continue
            try:
                root = import_node(prog.root, {})
                new_prog = b.build(root, prog.metadata)
                f_new = new_prog.evaluate(P_probe)
                diff = f_new - base_fields[name]
                snap_errors[name] = {"field_rms_delta": float(np.sqrt(np.mean(diff ** 2))),
                                     "max_abs_delta": float(np.max(np.abs(diff))),
                                     "snapped_primitives": int(snapped_counter[0])}
            except Exception as exc:
                snap_errors[name] = {"error": str(exc), "field_rms_delta": None, "max_abs_delta": None}
        result["quant_steps"].append({
            "step": float(step),
            "unique_templates": len(buckets),
            "reused_template_groups_across_objects": int(reused_groups),
            "reused_primitives_across_objects": int(reused_prims),
            "reused_objects": int(len(reused_objects)),
            "primitive_reuse_fraction": float(reused_prims / max(total_prims, 1)),
            "template_table_bytes_est": int(template_table),
            "mean_field_rms_delta": float(np.mean([v["field_rms_delta"] for v in snap_errors.values()
                                                   if isinstance(v.get("field_rms_delta"), (int, float)) and math.isfinite(v["field_rms_delta"])] or [0.0])),
            "max_field_rms_delta": float(np.max([v["field_rms_delta"] for v in snap_errors.values()
                                                 if isinstance(v.get("field_rms_delta"), (int, float)) and math.isfinite(v["field_rms_delta"])] or [0.0])),
            "mean_max_abs_delta": float(np.mean([v["max_abs_delta"] for v in snap_errors.values()
                                                 if isinstance(v.get("max_abs_delta"), (int, float)) and math.isfinite(v["max_abs_delta"])] or [0.0])),
            "snap_error_count": int(sum(1 for v in snap_errors.values() if v.get("error"))),
            "first_snap_error": next((v.get("error") for v in snap_errors.values() if v.get("error")), None),
            "snapped_primitives_total": int(sum(v.get("snapped_primitives", 0) for v in snap_errors.values())),
        })
    return result
