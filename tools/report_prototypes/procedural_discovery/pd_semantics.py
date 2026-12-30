#!/usr/bin/env python3
"""Semantic validation suite for the Prompt 15 typed procedural grammar.

Builds a genuine executable ProcProgram for every registered (kind, op),
checks finite evaluation, deterministic serialization roundtrip and
exact/approximate guarantee-class metadata, and exercises malformed-stream
rejection.
"""
from __future__ import annotations

import copy
import struct
import zlib
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

import pd_grammar as pg


def op_catalog() -> List[Dict[str, Any]]:
    rows = []
    for (kind, op), sem in sorted(pg.OP_SEMANTICS.items()):
        rows.append({"kind": kind, "op": op, **sem})
    return rows


def _sphere(b: pg.ProgramBuilder, c=(0.0, 0.0, 0.0), r=0.18):
    return b.primitive("sphere", (float(c[0]), float(c[1]), float(c[2]), float(r)))


def semantic_suite() -> Dict[str, pg.ProcProgram]:
    """Return one executable program per registered kind/op (some shared programs
    cover several common ops via dedicated nodes)."""
    suite: Dict[str, pg.ProcProgram] = {}

    def add(name: str, build_fn):
        b = pg.ProgramBuilder()
        res = build_fn(b)
        if isinstance(res, tuple):
            root, defs = res
            for d in defs:
                b.add_definition(d)
            # instance def_id references definitions; build after adding defs
        else:
            root = res
        prog = b.build(root, {"name": f"semantic_{name}", "strategy": "semantic_suite"})
        prog.validate()
        suite[name] = prog

    prim_params = {
        "sphere": (0.0, 0.0, 0.0, 0.18),
        "ellipsoid": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.18, 0.14, 0.10),
        "box": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.14, 0.12, 0.10),
        "rounded_box": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.14, 0.12, 0.10, 0.02),
        "capsule": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.12, 0.05),
        "cylinder": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.12, 0.08),
        "cone": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.12, 0.08, 0.03),
        "torus": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.16, 0.05),
        "plane": (0.0, 1.0, 0.0, 0.0),
        "circle2d": (0.0, 0.0, 0.15),
        "box2d": (0.0, 0.0, 0.15, 0.10),
        "rounded_box2d": (0.0, 0.0, 0.15, 0.10, 0.02),
        "gyroid": (4.0, 0.0),
    }
    for op, params in prim_params.items():
        add(f"primitive_{op}", lambda b, op=op, params=params: b.primitive(op, params))

    def two_sphere_combine(b, op, params=()):
        s1 = _sphere(b, (-0.08, 0, 0), 0.14)
        s2 = _sphere(b, (0.08, 0, 0), 0.14)
        if op in ("union", "intersect", "subtract", "add"):
            return b.combine(op, s1, s2)
        if op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
            return b.combine(op, s1, s2, (0.04,))
        if op in ("offset", "shell"):
            return b.combine(op, s1, params=(0.02 if op == "offset" else 0.015,))
        raise ValueError(op)

    for op in ("union", "intersect", "subtract", "smooth_union", "smooth_intersect", "smooth_subtract", "add", "offset", "shell"):
        add(f"combine_{op}", lambda b, op=op: two_sphere_combine(b, op))
    for axis, op in ((0, "extrude"), (1, "extrude"), (2, "extrude")):
        add(f"combine_extrude_axis{axis}", lambda b, op=op, axis=axis: b.combine(
            "extrude", b.primitive("box2d", (0.0, 0.0, 0.12, 0.10)), params=(0.10, float(axis))))
    add("combine_revolution", lambda b: b.combine(
        "revolution", b.primitive("circle2d", (0.12, 0.0, 0.05)), params=()))
    add("combine_sweep", lambda b: b.combine(
        "sweep", b.primitive("circle2d", (0.0, 0.0, 0.05)), params=(0.0, -0.2, 0.0, 0.0, 0.2, 0.0)))

    trans = {
        "translate": ((0.05, 0.0, 0.0),),
        "rotate": ((0.9238795, 0.0, 0.3826834, 0.0),),
        "scale_uniform": ((1.2,),),
        "scale_anisotropic": ((1.2, 0.9, 1.0),),
        "reflect": ((1.0, 0.0, 0.0, 0.0),),
        "shear": ((0.1, 0.05, 0.1),),
        "repeat_translate": ((0.25, 1.0, 1.0, 2.0, 1.0, 1.0),),
        "repeat_radial": ((4.0, 0.0),),
        "symmetry_fold": ((1.0, 0.0, 0.0, 0.0),),
        "warp": ((0.01, 0.01, 0.0, 0.0, 4.0, 0.0),),
    }
    for op, (params,) in trans.items():
        add(f"transform_{op}", lambda b, op=op, params=params: b.transform(
            op, _sphere(b, (0.06, 0, 0), 0.14), params))
    for kind in (0, 1, 2):
        add(f"transform_warp_kind{kind}", lambda b, kind=kind: b.transform(
            "warp", _sphere(b, (0.06, 0, 0), 0.14), (0.02, 0.02, 0.02, float(kind), 5.0, 0.3)))
    # sym_fold also on plane-side sphere
    add("transform_symmetry_fold_offcenter", lambda b: b.transform(
        "symmetry_fold", _sphere(b, (0.18, 0, 0), 0.10), (1.0, 0.0, 0.0, 0.0)))

    add("math_poly", lambda b: b.math("poly", (), (2.0, 2.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.5)))
    add("math_rational", lambda b: b.math("rational", (
        b.math("poly", (), (1.0, 2.0, 0.0, 0.0, 1.0)),
        b.math("poly", (), (2.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0)))))
    add("math_fourier", lambda b: b.math("fourier", (), (2.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 1.0, 0.0, 0.5)))
    add("math_rbf", lambda b: b.math("rbf", (), (2.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.5, 0.12, 0.0, 0.0, -0.3, 0.3)))
    add("math_spline", lambda b: b.math("spline", (), (3.0, 0.0, -0.2, 0.3, 0.0, 0.8, 0.25)))
    add("math_piecewise", lambda b: b.math(
        "piecewise", (b.math("poly", (), (1.0, 1.0, 0.0, 0.0, 1.0)),),
        (2.0, -0.2, 0.1, 0.2, -0.1)))
    for op in ("sin", "cos", "exp", "log", "abs", "negate"):
        add(f"math_{op}", lambda b, op=op: b.math(op, (_sphere(b, (0.0, 0.0, 0.0), 0.15),)))
    add("math_scale", lambda b: b.math("scale", (_sphere(b, (0.0, 0.0, 0.0), 0.15),), (2.0,)))
    add("math_add_const", lambda b: b.math("add_const", (_sphere(b, (0.0, 0.0, 0.0), 0.15),), (0.05,)))
    add("const", lambda b: b.const(0.25))

    def build_instance(b: pg.ProgramBuilder):
        db = pg.ProgramBuilder()
        d = db.build(_sphere(db, (0.0, 0.0, 0.0), 0.10), {"name": "instance_def"})
        b.add_definition(d)
        return b.instance(0, translate=(0.1, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0), scale=1.0)

    add("structural_instance", build_instance)
    add("structural_recursive_grid", lambda b: b.structural(
        "recursive_grid", (_sphere(b, (0.0, 0.0, 0.0), 0.10),), (1.0, 0.8, 0.18)))
    add("structural_local_residual", lambda b: b.structural(
        "local_residual", (_sphere(b, (0.0, 0.0, 0.0), 0.18),),
        (0.0, 0.0, 0.0, 0.2, 0.2, 0.2, 0.5, 0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0)))
    return suite


def coverage_summary(suite: Dict[str, pg.ProcProgram]) -> Dict[str, Any]:
    catalog = op_catalog()
    all_keys = {(r["kind"], r["op"]) for r in catalog}
    covered = set()
    for prog in suite.values():
        for nd in prog.nodes:
            covered.add((nd.kind, nd.op))
        for d in prog.definitions:
            for nd in d.nodes:
                covered.add((nd.kind, nd.op))
    return {"catalog_count": len(all_keys), "covered_count": len(covered),
            "missing": sorted([list(k) for k in (all_keys - covered)]),
            "extra": sorted([list(k) for k in (covered - all_keys)])}


def malformed_programs(raw: bytes) -> List[Tuple[str, bytes]]:
    cases: List[Tuple[str, bytes]] = []
    cases.append(("empty", b""))
    cases.append(("bad_magic", b"XXXX" + raw[4:]))
    cases.append(("truncated_header", raw[:8]))
    cases.append(("truncated_body", raw[:max(16, len(raw) - 4)]))
    if len(raw) > 20:
        b = bytearray(raw); b[-1] ^= 0xFF
        cases.append(("corrupt_crc", bytes(b)))
        b = bytearray(raw); b[4:8] = struct.pack("<I", 999)
        cases.append(("unsupported_version", bytes(b)))
        b = bytearray(raw); b += b"\x00"
        cases.append(("trailing_bytes", bytes(b)))
        # corrupt a node opcode / parameter count / child index
        b = bytearray(raw); b[17] = 255 if len(b) > 17 else b[17]
        cases.append(("corrupt_node_header", bytes(b)))
        # extension: mutate CRC and body opcode to unknown op id
        body = bytearray(raw[16:])
        if len(body) > 16:
            # body layout: root u32, nnodes u32, first node kind u8, opid u16
            body[9:11] = struct.pack("<H", 65535)
            prefix = raw[:12]
            crc = zlib.crc32(prefix + bytes(body)) & 0xFFFFFFFF
            cases.append(("unknown_opcode_with_valid_crc", prefix + struct.pack("<I", crc) + bytes(body)))
    return cases


def verify_program_roundtrip(prog: pg.ProcProgram, P: np.ndarray) -> Dict[str, Any]:
    raw = pg.serialize_program(prog)
    dec = pg.deserialize_program(raw)
    v0 = prog.evaluate(P)
    v1 = dec.evaluate(P)
    asset = pg.serialize_asset(prog, {"name": "semantic", "strategy": "roundtrip"})
    meta, dec2 = pg.parse_asset(asset)
    v2 = dec2.evaluate(P)
    diff = float(np.max(np.abs(v0 - v1))) if np.all(np.isfinite(v1)) else float("inf")
    diff2 = float(np.max(np.abs(v0 - v2))) if np.all(np.isfinite(v2)) else float("inf")
    return {"evaluated_finite": bool(np.all(np.isfinite(v0))),
            "program_bytes": len(raw), "asset_raw_bytes": len(asset),
            "asset_zlib_bytes": len(zlib.compress(asset, 6)),
            "roundtrip_max_abs_diff": diff,
            "asset_roundtrip_max_abs_diff": diff2,
            "roundtrip_ok": bool(np.all(np.isfinite(v0)) and diff < 1e-4 and diff2 < 1e-4),
            "serialization_deterministic": pg.serialize_program(prog) == raw,
            "asset_deterministic": pg.serialize_asset(prog, {"name": "semantic", "strategy": "roundtrip"}) == asset,
            "guarantee_class": prog.guarantee_class()}
