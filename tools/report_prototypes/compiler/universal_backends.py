#!/usr/bin/env python3
"""Backends for USIR: CPU reference, deterministic asset packing, GLSL codegen,
SPIR-V compilation/validation/inspection and actual Vulkan compute execution.

The Vulkan path invokes the standalone research runner (universal_gpu_runner.cpp)
on generated shaders; it does not touch production shaders, codecs or formats.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import universal_ir as uir
import universal_eval as ue
from universal_ir import Module, OPS, SCALAR, VEC3

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNNER_CPP = HERE / "universal_gpu_runner.cpp"
RUNNER_BIN = Path("/tmp/opencode/usir_universal_gpu_runner")
TMP_DIR = Path("/tmp/opencode/usir_compiler_tmp")
COMPILER_VERSION = "usir-prototype-0.1"


class TargetUnsupported(RuntimeError):
    pass


DEFAULT_PROFILES = {
    "cpu_reference": {
        "target": "cpu_reference", "float_precision": "fp64", "support_sets": "all",
        "max_const_floats": 10_000_000, "remarks": "NumPy vectorized reference evaluator",
    },
    "vulkan_glsl": {
        "target": "vulkan_glsl", "float_precision": "fp32", "support_sets": "expression_data",
        "max_const_floats": 6000, "glsl_opt": "-O", "spirv_opt": "glslc-O",
        "subgroup": "none", "preferred_workgroup": 128,
    },
    "vulkan_glsl_debug": {
        "target": "vulkan_glsl", "float_precision": "fp32", "support_sets": "expression_data",
        "max_const_floats": 6000, "glsl_opt": "-O0", "spirv_opt": "none",
        "subgroup": "none", "preferred_workgroup": 128,
    },
}


def profile_of(target: str = "cpu_reference", **overrides) -> Dict[str, Any]:
    if target in DEFAULT_PROFILES:
        p = dict(DEFAULT_PROFILES[target])
    else:
        p = dict(DEFAULT_PROFILES["vulkan_glsl"])
        p["target"] = target
    p.update(overrides)
    return p


# ---------------------------------------------------------------------------
# Deterministic compiled asset container (USC1)
# ---------------------------------------------------------------------------
def pack_asset(module: Module, target: str, profile: Dict[str, Any], payload: bytes,
               validation: Optional[Dict[str, Any]] = None, options: Optional[Dict[str, Any]] = None,
               data_payload: bytes = b"") -> bytes:
    body = uir.serialize_module(module)
    header = {
        "magic": "USC1",
        "compiler_version": COMPILER_VERSION,
        "target": target,
        "profile": {k: v for k, v in sorted(profile.items()) if k not in ("remarks",)},
        "options": options or {},
        "roots": {name: {
            "semantics": module.nodes[rid].meta.get("semantics"),
            "distance": module.nodes[rid].meta.get("distance"),
            "zero_set": module.nodes[rid].meta.get("zero_set"),
            "error_bound": module.nodes[rid].meta.get("error_bound"),
            "error_class": module.nodes[rid].meta.get("error_class"),
            "lipschitz": module.nodes[rid].meta.get("lipschitz"),
            "lipschitz_class": module.nodes[rid].meta.get("lipschitz_class"),
            "lods": module.nodes[rid].meta.get("lods"),
            "precision": module.nodes[rid].meta.get("precision"),
            "valid": module.validate()["valid"],
        } for name, rid in sorted(module.roots.items())},
        "validation": validation or {},
        "module_sha256": module.structural_hash(),
        "payload_kind": "target_binary" if target != "cpu_reference" else "usir_module",
        "options_validation": "metadata only; no production .sdfc compatibility implied",
    }
    hb = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    out = bytearray()
    out += b"USC1"
    out += struct.pack("<BBI", 1, 0, len(hb))
    out += hb
    while len(out) % 8:
        out.append(0)
    out += struct.pack("<I", len(payload))
    out += payload
    out += struct.pack("<I", len(data_payload))
    out += data_payload
    out += struct.pack("<I", len(body))
    out += body
    crc = zlib.crc32(bytes(out)) & 0xFFFFFFFF
    return bytes(out) + struct.pack("<I", crc)


def unpack_asset_header(data: bytes) -> Dict[str, Any]:
    if len(data) < 20 or data[:4] != b"USC1":
        raise ValueError("bad USC1 magic")
    crc = struct.unpack_from("<I", data, len(data) - 4)[0]
    if (zlib.crc32(data[:-4]) & 0xFFFFFFFF) != crc:
        raise ValueError("USC1 CRC32 mismatch")
    ver, flags, hlen = struct.unpack_from("<BBI", data, 4)
    if ver != 1:
        raise ValueError("unsupported USC1 version")
    off = 10
    if off + hlen > len(data) - 4:
        raise ValueError("truncated USC1 header")
    header = json.loads(data[off:off + hlen].decode())
    return header


# ---------------------------------------------------------------------------
# CPU backend
# ---------------------------------------------------------------------------
class CPUProgram:
    def __init__(self, module: Module, root: str = "field", profile: Optional[Dict[str, Any]] = None):
        self.module = module
        self.root = root
        self.profile = profile or profile_of("cpu_reference")
        self.compile_ms = 0.0
        self.asset_bytes = len(uir.serialize_module(module))
        self.reachable = module.reachable()
        self.instruction_count = len(self.reachable)
        # live-value estimate (maximum simultaneously live SSA nodes)
        order = sorted(self.reachable)
        uses = {i: 0 for i in order}
        for nid in order:
            for a in module.nodes[nid].args:
                uses[a] = uses.get(a, 0) + 1
        live = 0; max_live = 0
        for nid in order:
            live += 1
            max_live = max(max_live, live)
            for a in module.nodes[nid].args:
                uses[a] -= 1
                if uses[a] == 0 and a in self.reachable:
                    live -= 1
        self.estimated_registers = int(max_live)
        self.footprint_bytes = int(len(module.reachable()) * 16 + sum(d.nbytes() for d in module.data.values()))

    def evaluate(self, P: np.ndarray, want_grad: bool = False, lod: Optional[int] = None):
        return ue.evaluate(self.module, P, root=self.root, want_grad=want_grad, lod=lod)


def compile_cpu(module: Module, root: str = "field", profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    v = module.validate()
    if not v["valid"]:
        return {"supported": False, "target": "cpu_reference", "reason": v["errors"][:3]}
    prog = CPUProgram(module, root, profile)
    prog.compile_ms = (time.perf_counter() - t0) * 1000.0
    asset = pack_asset(module, "cpu_reference", prog.profile, b"", validation={"valid": True},
                       options={"root": root})
    return {
        "supported": True, "target": "cpu_reference", "program": prog,
        "compile_ms": prog.compile_ms, "asset_bytes": len(asset),
        "payload_bytes": prog.asset_bytes, "instructions": prog.instruction_count,
        "estimated_registers": prog.estimated_registers, "algorithm": "vectorized_numpy_reference",
        "profile": prog.profile,
    }


# ---------------------------------------------------------------------------
# GLSL code generator
# ---------------------------------------------------------------------------
def _g(x: float) -> str:
    v = float(x)
    if not math.isfinite(v):
        raise TargetUnsupported("non-finite constant in GLSL literal")
    if v == 0.0:
        return "0.0"
    s = f"{v:.9g}"
    if "e" in s or "E" in s:
        mant, exp = re.split("[eE]", s)
        if "." not in mant:
            mant += ".0"
        return f"{mant}e{int(exp)}"
    if "." not in s:
        s += ".0"
    return s


def _gs(x: float) -> str:
    # avoid negative zero and keep small values
    return _g(x)


def _gv(v) -> str:
    return "vec3(" + ", ".join(_g(float(x)) for x in v) + ")"


def _quat_matrix(q):
    x, y, z, w = uir.norm_quat(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _supported_for_gpu(module: Module, root_id: int, profile: Dict[str, Any]) -> Optional[str]:
    reach = module.reachable([root_id])
    max_const = int(profile.get("max_const_floats", 6000))
    for nid in reach:
        nd = module.nodes[nid]
        if nd.op == "gradient":
            return "gradient node unsupported in forward value shader (use CPU backend or compile derivatives)"
        if nd.op in ("grid_sampled", "wavelet_field", "symbol_field", "tensor_field"):
            db = module.data[nd.params[0]]
            if nd.op == "grid_sampled":
                g = db.arrays["grid"]
            else:
                g = ue.get_reconstructed_grid(module, nid)
            if g.size > max_const:
                return f"{nd.op} reconstructed grid {g.size} floats exceeds profile max_const_floats={max_const}"
        if nd.op == "region_field":
            db = module.data[nd.params[0]]
            # active regions at finest LOD (or profile lod)
            lod = profile.get("lod")
            if lod is None:
                active = [i for i in range(len(db.arrays["center"]))
                          if np.all(db.arrays["children"][i] < 0)]
            else:
                active = []
                def collect(i):
                    ch = db.arrays["children"][i]
                    if int(db.arrays["depth"][i]) >= int(lod) or np.all(ch < 0):
                        active.append(i); return
                    for c in ch:
                        if c >= 0: collect(int(c))
                collect(0)
            if len(active) * 10 > max_const:
                return f"region_field coefficients {len(active)*10} exceed profile max_const_floats={max_const}"
        if nd.op == "rbf_field":
            db = module.data[nd.params[0]]
            n = len(db.arrays["centers"])
            if n * 4 > max_const:
                return f"rbf centers {n} exceed profile max_const_floats={max_const}"
    return None


def generate_glsl_sdf(module: Module, root: str = "field", profile: Optional[Dict[str, Any]] = None,
                      data_plan_out: Optional[Dict[str, Any]] = None) -> str:
    """Emit a GLSL function `float usir_sdf(vec3 p)` for the module root.

    Data-backed nodes are placed in a single SSBO float array (`usir_data`) to
    avoid per-thread constant-array spills and to exercise realistic memory
    access; the runner binds the data file at binding 2.
    """
    profile = profile or profile_of("vulkan_glsl")
    if root not in module.roots:
        raise TargetUnsupported(f"missing root {root}")
    root_id = module.roots[root]
    reason = _supported_for_gpu(module, root_id, profile)
    if reason:
        raise TargetUnsupported(reason)
    helpers_emitted: Dict[int, str] = {}
    helper_blocks: List[str] = []
    used_names: Set[str] = set()
    # Pre-allocate all data-backed values into one flat float32 data array.
    data_floats: List[float] = []
    data_plan: Dict[int, Dict[str, Any]] = {}
    reach_all = sorted(module.reachable([root_id]))
    def alloc(vals) -> int:
        arr = np.asarray(vals, dtype=np.float64).ravel()
        off = len(data_floats)
        data_floats.extend(float(v) for v in arr)
        return off
    for nid in reach_all:
        nd = module.nodes[nid]
        if nd.op == "rbf_field":
            db = module.data[nd.params[0]]
            C = np.asarray(db.arrays["centers"], dtype=np.float64)
            W = np.asarray(db.arrays["weights"], dtype=np.float64)
            data_plan[nid] = {"off_c": alloc(C), "off_w": alloc(W), "n": len(C),
                              "epsilon": float(db.meta.get("epsilon", 1.0))}
        elif nd.op in ("grid_sampled", "wavelet_field", "symbol_field", "tensor_field"):
            db = module.data[nd.params[0]]
            grid = ue.get_reconstructed_grid(module, nid)
            data_plan[nid] = {"off_grid": alloc(grid), "dim": int(grid.shape[0]),
                              "gmin": np.asarray(db.arrays["gmin"], dtype=np.float64),
                              "gmax": np.asarray(db.arrays["gmax"], dtype=np.float64)}
        elif nd.op == "region_field":
            db = module.data[nd.params[0]]
            A = db.arrays
            centers = np.asarray(A["center"], dtype=np.float64)
            half = np.asarray(A["half"], dtype=np.float64)
            children = np.asarray(A["children"], dtype=np.int64)
            depths = np.asarray(A["depth"], dtype=np.int64)
            coeffs = np.asarray(A["coeff"], dtype=np.float64)
            lod = profile.get("lod")
            active: List[int] = []
            if lod is None:
                active = [i for i in range(len(centers)) if np.all(children[i] < 0)]
            else:
                def collect(i):
                    if int(depths[i]) >= int(lod) or np.all(children[i] < 0):
                        active.append(i); return
                    for c in children[i]:
                        if c >= 0: collect(int(c))
                collect(0)
            active = sorted(active) if active else [0]
            data_plan[nid] = {"active": active, "n": len(active),
                              "off_c": alloc(centers[active]),
                              "off_h": alloc(half[active]),
                              "off_co": alloc(coeffs[active])}
    if data_plan_out is not None:
        data_plan_out.clear()
        data_plan_out.update({"floats": data_floats, "plan": data_plan,
                              "data_bytes": np.asarray(data_floats, dtype=np.float32).tobytes()})

    def ensure_helper(child_id: int) -> str:
        child_id = int(child_id)
        if child_id in helpers_emitted:
            return helpers_emitted[child_id]
        name = f"usir_sub_{child_id}"
        helpers_emitted[child_id] = name
        code = emit_function(child_id, name)
        helper_blocks.append(code)
        return name

    def emit_function(rid: int, fname: str) -> str:
        reach = module.reachable([rid])
        order = sorted(reach)
        L: List[str] = [f"float {fname}(vec3 p) {{"]
        for nid in order:
            nd = module.nodes[nid]
            op = nd.op
            args = nd.args
            kind = nd.kind
            pre = "v" if kind == VEC3 else "s"
            var = f"{pre}{nid}"
            if op in ("coord",):
                L.append(f"    vec3 {var} = p;")
            elif op == "vconst":
                L.append(f"    vec3 {var} = {_gv(nd.params)};")
            elif op == "vec3":
                L.append(f"    vec3 {var} = vec3(s{args[0]}, s{args[1]}, s{args[2]});")
            elif op in ("vadd", "vsub", "vmul"):
                sym = {"vadd": "+", "vsub": "-", "vmul": "*"}[op]
                L.append(f"    vec3 {var} = v{args[0]} {sym} v{args[1]};")
            elif op == "vneg":
                L.append(f"    vec3 {var} = -v{args[0]};")
            elif op == "vscale":
                L.append(f"    vec3 {var} = v{args[0]} * s{args[1]};")
            elif op == "vdot":
                L.append(f"    float {var} = dot(v{args[0]}, v{args[1]});")
            elif op == "vlen":
                L.append(f"    float {var} = length(v{args[0]});")
            elif op == "vcomp":
                comp = ["x", "y", "z"][int(nd.params[0])]
                L.append(f"    float {var} = v{args[0]}.{comp};")
            elif op == "translate":
                L.append(f"    vec3 {var} = v{args[0]} - {_gv(nd.params)};")
            elif op == "rotate":
                R = _quat_matrix(nd.params)
                c = f"v{args[0]}"
                L.append(f"    vec3 {var} = vec3(" +
                         f"{_g(R[0,0])}*{c}.x + {_g(R[1,0])}*{c}.y + {_g(R[2,0])}*{c}.z, " +
                         f"{_g(R[0,1])}*{c}.x + {_g(R[1,1])}*{c}.y + {_g(R[2,1])}*{c}.z, " +
                         f"{_g(R[0,2])}*{c}.x + {_g(R[1,2])}*{c}.y + {_g(R[2,2])}*{c}.z);")
            elif op == "scale_point":
                L.append(f"    vec3 {var} = v{args[0]} / {_gv(nd.params)};")
            elif op == "fold_x":
                L.append(f"    vec3 {var} = vec3(abs(v{args[0]}.x), v{args[0]}.y, v{args[0]}.z);")
            elif op == "mirror_point":
                n = _gv(nd.params[:3]); d = _g(nd.params[3])
                L.append(f"    vec3 {var} = v{args[0]} - 2.0*(dot(v{args[0]}, {n}) - {d})*{n};")
            elif op == "repeat_point":
                p = _gv(nd.params)
                L.append(f"    vec3 {var} = v{args[0]} - round(v{args[0]} / {p}) * {p};")
            elif op == "warp_twist":
                c1, c2, c3, c5, tap = [float(v) for v in nd.params]
                q = f"v{args[0]}"
                L.append(f"    float th{nid} = {_g(c1)}*{q}.z + {_g(c2)}*{q}.z*{q}.z + {_g(c3)}*{q}.z*{q}.z*{q}.z + {_g(c5)}*{q}.z*{q}.z*{q}.z*{q}.z;")
                L.append(f"    float ct{nid} = cos(th{nid}); float st{nid} = sin(th{nid});")
                L.append(f"    float sw{nid} = 1.0 / (1.0 + {_g(tap)}*{q}.z);")
                L.append(f"    vec3 {var} = vec3(sw{nid}*(ct{nid}*{q}.x + st{nid}*{q}.y), sw{nid}*(-st{nid}*{q}.x + ct{nid}*{q}.y), {q}.z);")
            # primitives
            elif op == "sphere":
                L.append(f"    float {var} = length(v{args[0]}) - {_g(nd.params[0])};")
            elif op == "ellipsoid":
                rx, ry, rz = nd.params
                q = f"v{args[0]}"
                L.append(f"    vec3 e{nid} = {q} / vec3({_g(rx)}, {_g(ry)}, {_g(rz)});")
                L.append(f"    float k0{nid} = length(e{nid});")
                L.append(f"    vec3 w{nid} = {q} / vec3({_g(rx*rx)}, {_g(ry*ry)}, {_g(rz*rz)});")
                L.append(f"    float k1{nid} = max(length(w{nid}), 1e-12);")
                L.append(f"    float {var} = k0{nid} * (k0{nid} - 1.0) / k1{nid};")
            elif op in ("box", "rounded_box"):
                if op == "rounded_box":
                    b = nd.params[:3]; r = float(nd.params[3])
                else:
                    b = nd.params; r = 0.0
                q = f"v{args[0]}"
                bb = tuple(float(v) - r for v in b)
                L.append(f"    vec3 b{nid} = abs({q}) - {_gv(bb)};")
                L.append(f"    float {var} = length(max(b{nid}, 0.0)) + min(max(b{nid}.x, max(b{nid}.y, b{nid}.z)), 0.0) - {_g(r)};")
            elif op == "capsule":
                h, r = float(nd.params[0]), float(nd.params[1])
                q = f"v{args[0]}"
                L.append(f"    float cy{nid} = clamp({q}.z, {_g(-h)}, {_g(h)});")
                L.append(f"    float {var} = length({q} - vec3(0.0, 0.0, cy{nid})) - {_g(r)};")
            elif op == "cylinder":
                rad, h = float(nd.params[0]), float(nd.params[1])
                q = f"v{args[0]}"
                L.append(f"    float dr{nid} = length({q}.xy) - {_g(rad)};")
                L.append(f"    float dz{nid} = abs({q}.z) - {_g(h)};")
                L.append(f"    float {var} = length(max(vec2(dr{nid}, dz{nid}), 0.0)) + min(max(dr{nid}, dz{nid}), 0.0);")
            elif op == "cone":
                rb, rt, hh = [float(v) for v in nd.params]
                q = f"v{args[0]}"
                L.append(f"    float tc{nid} = clamp(({q}.z + {_g(hh)}) / {_g(2.0*hh)}, 0.0, 1.0);")
                L.append(f"    float rr{nid} = {_g(rb)} + ({_g(rt)} - {_g(rb)}) * tc{nid};")
                L.append(f"    float dr{nid} = length({q}.xy) - rr{nid};")
                L.append(f"    float dz{nid} = abs({q}.z) - {_g(hh)};")
                L.append(f"    float {var} = length(max(vec2(dr{nid}, dz{nid}), 0.0)) + min(max(dr{nid}, dz{nid}), 0.0);")
            elif op == "torus":
                R = float(nd.params[0]); r = float(nd.params[1])
                q = f"v{args[0]}"
                L.append(f"    float q2{nid} = length({q}.xy) - {_g(R)};")
                L.append(f"    float {var} = length(vec2(q2{nid}, {q}.z)) - {_g(r)};")
            elif op == "plane":
                n = _gv(nd.params[:3]); d = _g(nd.params[3])
                L.append(f"    float {var} = dot(v{args[0]}, {n}) - {d};")
            elif op == "const":
                L.append(f"    float {var} = {_g(nd.params[0])};")
            elif op in ("add", "sub", "mul", "div", "min", "max"):
                sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}.get(op)
                if sym:
                    L.append(f"    float {var} = s{args[0]} {sym} s{args[1]};")
                else:
                    fn = "min" if op == "min" else "max"
                    L.append(f"    float {var} = {fn}(s{args[0]}, s{args[1]});")
            elif op == "neg":
                L.append(f"    float {var} = -s{args[0]};")
            elif op == "abs":
                L.append(f"    float {var} = abs(s{args[0]});")
            elif op == "sqrt":
                L.append(f"    float {var} = sqrt(max(s{args[0]}, 0.0));")
            elif op == "exp":
                L.append(f"    float {var} = exp(clamp(s{args[0]}, -60.0, 60.0));")
            elif op == "tanh":
                L.append(f"    float {var} = tanh(s{args[0]});")
            elif op == "sign":
                L.append(f"    float {var} = sign(s{args[0]});")
            elif op == "clamp":
                L.append(f"    float {var} = clamp(s{args[0]}, {_g(nd.params[0])}, {_g(nd.params[1])});")
            elif op == "offset":
                L.append(f"    float {var} = s{args[0]} + {_g(nd.params[0])};")
            elif op == "scale_bias":
                L.append(f"    float {var} = s{args[0]} * {_g(nd.params[0])} + {_g(nd.params[1])};")
            elif op in ("union", "intersect", "subtract"):
                if op == "union":
                    L.append(f"    float {var} = min(s{args[0]}, s{args[1]});")
                elif op == "intersect":
                    L.append(f"    float {var} = max(s{args[0]}, s{args[1]});")
                else:
                    L.append(f"    float {var} = max(s{args[0]}, -s{args[1]});")
            elif op in ("smooth_union", "smooth_intersect", "smooth_subtract"):
                k = _g(nd.params[0])
                if op == "smooth_union":
                    L.append(f"    float {var} = usir_smin(s{args[0]}, s{args[1]}, {k});")
                elif op == "smooth_intersect":
                    L.append(f"    float {var} = -usir_smin(-s{args[0]}, -s{args[1]}, {k});")
                else:
                    L.append(f"    float {var} = -usir_smin(-s{args[0]}, s{args[1]}, {k});")
            elif op == "residual":
                if nd.params[0] == "add":
                    L.append(f"    float {var} = s{args[0]} + s{args[1]};")
                else:
                    L.append(f"    float {var} = s{args[0]} * (1.0 + s{args[1]});")
            elif op == "poly":
                c = f"v{args[0]}"
                terms = []
                if len(nd.params[0]) == 0:
                    L.append(f"    float {var} = 0.0;")
                else:
                    expr = []
                    for i, j, k, cf in nd.params[0]:
                        parts = [_g(cf)]
                        if i: parts.append(f"pow({c}.x, {_g(float(i))})")
                        if j: parts.append(f"pow({c}.y, {_g(float(j))})")
                        if k: parts.append(f"pow({c}.z, {_g(float(k))})")
                        expr.append(" * ".join(parts))
                    L.append(f"    float {var} = " + " + ".join(expr) + ";")
            elif op == "repeat_union":
                fn = ensure_helper(args[0])
                offs = nd.params[0]
                init = f"{fn}(v{args[0]} - {_gv(offs[0])})"
                # NOTE: repeat_union child should be evaluated at p - offset, where p is the
                # coordinate input to this field node. We use p variable of function; if node arg
                # is coord node (usually) use p; if child is general vec3, we need apply offset
                # to the coordinate input child: substitute arg vec value.
                # Correct generic semantics: min_k eval_child_with_coord(v_arg - offset)?
                # Our IR/evaluator repeat_union evaluates child field at P - offset (world query),
                # not at v{args[0]} - offset. Our nodes repeat_union are scalar taking scalar child,
                # not vec3 coordinate; child root is a scalar field function of p. So helper takes
                # world point p; here `p` is function input. Use p - offset.
                lines = []
                exprs = [f"{fn}(p - {_gv(off)})" for off in offs]
                L.append(f"    float {var} = " + "min(".join([]) if False else f"    float {var} = " + "min(" * (len(exprs)-1) + exprs[0] + "".join(f", {e})" for e in exprs[1:]) + ";")
            elif op == "symmetry_union":
                fn = ensure_helper(args[0])
                n = _gv(nd.params[:3]); d = _g(nd.params[3])
                L.append(f"    vec3 pm{nid} = p - 2.0*(dot(p, {n}) - {d})*{n};")
                L.append(f"    float {var} = min({fn}(p), {fn}(pm{nid}));")
            elif op == "rbf_field":
                dp = data_plan[nid]; n = int(dp["n"]); oc = dp["off_c"]; ow = dp["off_w"]; eps = dp["epsilon"]
                L.append(f"    float {var} = 0.0;")
                L.append(f"    for (int ri{nid} = 0; ri{nid} < {n}; ++ri{nid}) {{ vec3 dd = p - vec3(usir_data[{oc}+3*ri{nid}], usir_data[{oc}+3*ri{nid}+1], usir_data[{oc}+3*ri{nid}+2]); {var} += usir_data[{ow}+ri{nid}] * exp(-{_g(eps*eps)} * dot(dd, dd)); }}")
            elif op in ("grid_sampled", "wavelet_field", "symbol_field", "tensor_field"):
                dp = data_plan[nid]; dim = int(dp["dim"]); og = dp["off_grid"]
                gmin = dp["gmin"]; gmax = dp["gmax"]
                L.append(f"    vec3 gp{nid} = clamp((p - {_gv(gmin)}) / {_gv(gmax - gmin)}, 0.0, 1.0) * {_g(float(dim-1))};")
                L.append(f"    ivec3 gi{nid} = clamp(ivec3(floor(gp{nid})), ivec3(0), ivec3({dim-2}));")
                L.append(f"    vec3 gf{nid} = clamp(gp{nid} - vec3(gi{nid}), 0.0, 1.0);")
                L.append(f"    int bx{nid} = gi{nid}.x, by{nid} = gi{nid}.y, bz{nid} = gi{nid}.z;")
                L.append(f"    int gb{nid} = {og} + bz{nid}*{dim*dim} + by{nid}*{dim} + bx{nid};")
                L.append(f"    float c000{nid} = usir_data[gb{nid}];")
                L.append(f"    float c100{nid} = usir_data[gb{nid}+1];")
                L.append(f"    float c010{nid} = usir_data[gb{nid}+{dim}];")
                L.append(f"    float c110{nid} = usir_data[gb{nid}+{dim}+1];")
                L.append(f"    float c001{nid} = usir_data[gb{nid}+{dim*dim}];")
                L.append(f"    float c101{nid} = usir_data[gb{nid}+{dim*dim}+1];")
                L.append(f"    float c011{nid} = usir_data[gb{nid}+{dim*dim}+{dim}];")
                L.append(f"    float c111{nid} = usir_data[gb{nid}+{dim*dim}+{dim}+1];")
                L.append(f"    float c00{nid} = mix(c000{nid}, c100{nid}, gf{nid}.x);")
                L.append(f"    float c10{nid} = mix(c010{nid}, c110{nid}, gf{nid}.x);")
                L.append(f"    float c01{nid} = mix(c001{nid}, c101{nid}, gf{nid}.x);")
                L.append(f"    float c11{nid} = mix(c011{nid}, c111{nid}, gf{nid}.x);")
                L.append(f"    float {var} = mix(mix(c00{nid}, c10{nid}, gf{nid}.y), mix(c01{nid}, c11{nid}, gf{nid}.y), gf{nid}.z);")
            elif op == "region_field":
                dp = data_plan[nid]; n = int(dp["n"]); oc = dp["off_c"]; oh = dp["off_h"]; oo = dp["off_co"]
                db_rf = module.data[nd.params[0]]
                rc0 = np.asarray(db_rf.arrays["center"][0], dtype=np.float64)
                rh0 = np.asarray(db_rf.arrays["half"][0], dtype=np.float64)
                lo_lit = _gv(rc0 - rh0); hi_lit = _gv(rc0 + rh0)
                L.append(f"    vec3 rq{nid} = clamp(p, {lo_lit}, {hi_lit});")
                L.append(f"    int rsel{nid} = -1;")
                L.append(f"    vec3 bestc{nid} = vec3(-1e9);")
                # On exact box boundaries the CPU octree chooses the positive octant; choose the
                # containing leaf with lexicographically largest center so GPU/CPU agree there too.
                L.append(f"    for (int ri{nid} = 0; ri{nid} < {n}; ++ri{nid}) {{ vec3 rc = vec3(usir_data[{oc}+3*ri{nid}], usir_data[{oc}+3*ri{nid}+1], usir_data[{oc}+3*ri{nid}+2]); vec3 rh = vec3(usir_data[{oh}+3*ri{nid}], usir_data[{oh}+3*ri{nid}+1], usir_data[{oh}+3*ri{nid}+2]); if (all(lessThanEqual(abs(rq{nid} - rc), rh + vec3(1e-5)))) {{ bool better = (rsel{nid} < 0) || (rc.x > bestc{nid}.x + 1e-7) || (abs(rc.x - bestc{nid}.x) <= 1e-7 && (rc.y > bestc{nid}.y + 1e-7 || (abs(rc.y - bestc{nid}.y) <= 1e-7 && rc.z > bestc{nid}.z + 1e-7))); if (better) {{ rsel{nid} = ri{nid}; bestc{nid} = rc; }} }} }}")
                L.append(f"    if (rsel{nid} < 0) rsel{nid} = 0;")
                L.append(f"    int cb{nid} = {oc} + 3*rsel{nid}; int hb{nid} = {oh} + 3*rsel{nid}; int ob{nid} = {oo} + 10*rsel{nid};")
                L.append(f"    vec3 rc{nid} = vec3(usir_data[cb{nid}], usir_data[cb{nid}+1], usir_data[cb{nid}+2]);")
                L.append(f"    vec3 rh{nid} = max(vec3(usir_data[hb{nid}], usir_data[hb{nid}+1], usir_data[hb{nid}+2]), vec3(1e-9));")
                L.append(f"    vec3 ru{nid} = (rq{nid} - rc{nid}) / rh{nid};")
                L.append(f"    float c0{nid} = usir_data[ob{nid}+0]; float c1{nid} = usir_data[ob{nid}+1]; float c2{nid} = usir_data[ob{nid}+2]; float c3{nid} = usir_data[ob{nid}+3];")
                L.append(f"    float c4{nid} = usir_data[ob{nid}+4]; float c5{nid} = usir_data[ob{nid}+5]; float c6{nid} = usir_data[ob{nid}+6]; float c7{nid} = usir_data[ob{nid}+7]; float c8{nid} = usir_data[ob{nid}+8]; float c9{nid} = usir_data[ob{nid}+9];")
                L.append(f"    float {var} = c0{nid} + c1{nid}*ru{nid}.x + c2{nid}*ru{nid}.y + c3{nid}*ru{nid}.z + c4{nid}*ru{nid}.x*ru{nid}.x + c5{nid}*ru{nid}.x*ru{nid}.y + c6{nid}*ru{nid}.x*ru{nid}.z + c7{nid}*ru{nid}.y*ru{nid}.y + c8{nid}*ru{nid}.y*ru{nid}.z + c9{nid}*ru{nid}.z*ru{nid}.z;")
            else:
                raise TargetUnsupported(f"GLSL backend does not support op {op}")
        L.append(f"    return s{rid};")
        L.append("}")
        return "\n".join(L)

    main_code = emit_function(root_id, "usir_sdf")
    # helper blocks were appended during main_code emission (order might place helper after? emit main_code may call ensure_helper which appends to helper_blocks before main returns; order list fine)
    helpers = "\n".join(helper_blocks)
    common = """#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer InBuf { vec4 points[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBuf { float values[]; };
layout(std430, set = 0, binding = 2) readonly buffer DataBuf { float usir_data[]; };
layout(push_constant) uniform PC { uint count; uint width; uint height; uint mode; } pc;
float usir_smin(float a, float b, float k) {
    if (k <= 1e-7) return min(a, b);
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return b + h * (a - b) - k * h * (1.0 - h);
}
"""
    return common + "\n" + helpers + "\n" + main_code


def generate_glsl_eval_shader(module: Module, root: str = "field", profile: Optional[Dict[str, Any]] = None,
                              data_plan_out: Optional[Dict[str, Any]] = None) -> str:
    sdf = generate_glsl_sdf(module, root=root, profile=profile, data_plan_out=data_plan_out)
    return sdf + """

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.count) return;
    vec3 p = points[i].xyz;
    values[i] = usir_sdf(p);
}
"""


def generate_glsl_march_shader(module: Module, root: str = "field", profile: Optional[Dict[str, Any]] = None,
                               data_plan_out: Optional[Dict[str, Any]] = None) -> str:
    profile = profile or profile_of("vulkan_glsl")
    root_id = module.roots[root]
    lip = float(module.nodes[root_id].meta.get("lipschitz", 1.0))
    # conservative ray step factor: exact/conservative fields with lip<=1 use 1; otherwise 1/lip
    step_factor = 1.0 / max(lip, 1.0) if lip > 1.0001 else 1.0
    sdf = generate_glsl_sdf(module, root=root, profile=profile, data_plan_out=data_plan_out)
    march = f"""

void main() {{
    uint pixid = gl_GlobalInvocationID.x;
    uint npix = pc.width * pc.height;
    if (pixid >= npix) return;
    float px = float(pixid % pc.width);
    float py = float(pixid / pc.width);
    float aspect = float(pc.width) / float(pc.height);
    vec2 uv = (vec2(px, py) + 0.5) / vec2(float(pc.width), float(pc.height)) * 2.0 - 1.0;
    uv.x *= aspect;
    vec3 ro = vec3(0.0, 0.0, 2.4);
    vec3 target = vec3(0.0, 0.0, 0.0);
    vec3 fwd = normalize(target - ro);
    vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, fwd);
    vec3 rd = normalize(fwd + 0.75 * uv.x * right + 0.75 * uv.y * up);
    float t = 0.0;
    float tmax = 4.0;
    float eps = 0.001;
    float hit = -1.0;
    for (int i = 0; i < 96; ++i) {{
        vec3 p = ro + rd * t;
        float f = usir_sdf(p);
        if (!(f == f)) break;
        if (f < eps) {{ hit = t; break; }}
        t += max(f * {_g(step_factor)}, 0.002);
        if (t > tmax) break;
    }}
    values[pixid] = hit;
}}
"""
    return sdf + march


# ---------------------------------------------------------------------------
# SPIR-V tools
# ---------------------------------------------------------------------------
_OPCODE_NAMES = {
    0: "OpNop", 5: "OpName", 12: "OpExtInst", 15: "OpEntryPoint", 16: "OpExecutionMode",
    54: "OpFunction", 55: "OpFunctionParameter", 56: "OpFunctionEnd", 57: "OpFunctionCall",
    59: "OpVariable", 61: "OpLoad", 62: "OpStore", 65: "OpAccessChain", 66: "OpInBoundsAccessChain",
    79: "OpVectorShuffle", 80: "OpCompositeConstruct", 81: "OpCompositeExtract", 82: "OpCompositeInsert",
    127: "OpFNegate", 128: "OpFAdd", 129: "OpFSub", 130: "OpFMul", 131: "OpFDiv", 133: "OpFRem",
    134: "OpFMod", 135: "OpVectorTimesScalar", 136: "OpMatrixTimesScalar", 142: "OpFma",
    148: "OpDot", 149: "OpIAdd", 151: "OpISub", 153: "OpIMul", 169: "OpSelect",
    245: "OpPhi", 246: "OpLoopMerge", 247: "OpSelectionMerge", 248: "OpLabel",
    249: "OpBranch", 250: "OpBranchConditional", 251: "OpSwitch", 252: "OpKill", 253: "OpReturn",
}

_SPIRV_CACHE: Dict[str, Dict[str, Any]] = {}


def _spirv_stats(spv: bytes) -> Dict[str, Any]:
    if len(spv) < 20 or len(spv) % 4:
        raise ValueError("invalid SPIR-V binary length")
    words = np.frombuffer(spv, dtype="<u4")
    if int(words[0]) != 0x07230203:
        raise ValueError("bad SPIR-V magic")
    i = 5
    n_instr = 0
    counts: Dict[str, int] = {}
    while i < len(words):
        w = int(words[i])
        op = w & 0xFFFF
        wc = w >> 16
        if wc <= 0 or i + wc > len(words):
            raise ValueError(f"malformed SPIR-V instruction at word {i}")
        name = _OPCODE_NAMES.get(op, f"op{op}")
        counts[name] = counts.get(name, 0) + 1
        n_instr += 1
        i += wc
    mem = sum(counts.get(k, 0) for k in ("OpLoad", "OpStore", "OpAccessChain", "OpInBoundsAccessChain", "OpVariable"))
    branches = sum(counts.get(k, 0) for k in ("OpBranch", "OpBranchConditional", "OpSwitch"))
    loops = counts.get("OpLoopMerge", 0)
    calls = counts.get("OpFunctionCall", 0)
    arith = sum(counts.get(k, 0) for k in ("OpFNegate", "OpFAdd", "OpFSub", "OpFMul", "OpFDiv",
                                           "OpFRem", "OpFMod", "OpVectorTimesScalar", "OpDot", "OpIAdd",
                                           "OpISub", "OpIMul", "OpFma"))
    ext = counts.get("OpExtInst", 0)
    return {"instructions": n_instr, "words": int(len(words)), "bytes": len(spv),
            "memory_ops": mem, "branch_ops": branches, "loops": loops, "calls": calls,
            "arithmetic_ops": arith, "ext_insts": ext, "opcode_counts": dict(sorted(counts.items()))}


def compile_glsl_source(glsl_src: str, profile: Optional[Dict[str, Any]] = None,
                        tag: str = "kernel") -> Dict[str, Any]:
    profile = profile or profile_of("vulkan_glsl")
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    key_src = glsl_src + json.dumps({k: profile.get(k) for k in ("glsl_opt", "spirv_opt", "target", "lod")}, sort_keys=True)
    h = hashlib.sha256(key_src.encode()).hexdigest()[:20]
    src_path = TMP_DIR / f"{tag}_{h}.comp"
    spv_path = TMP_DIR / f"{tag}_{h}.spv"
    t0 = time.perf_counter()
    src_path.write_text(glsl_src)
    opt = profile.get("glsl_opt", "-O")
    cmd = ["glslc", "--target-env=vulkan1.2", opt, str(src_path), "-o", str(spv_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    if r.returncode != 0:
        return {"supported": False, "valid": False, "reason": "glslc failed: " + (r.stderr or r.stdout)[-800:],
                "compile_ms": compile_ms, "profile": profile}
    # optionally apply spirv-opt -O if profile requests and glslc was O0
    if profile.get("spirv_opt") == "spirv-opt-O":
        t1 = time.perf_counter()
        opt_path = TMP_DIR / f"{tag}_{h}_opt.spv"
        ro = subprocess.run(["spirv-opt", "-O", str(spv_path), "-o", str(opt_path)],
                            capture_output=True, text=True, timeout=180)
        if ro.returncode == 0 and opt_path.exists():
            spv_path = opt_path
            compile_ms += (time.perf_counter() - t1) * 1000.0
    spv = spv_path.read_bytes()
    t1 = time.perf_counter()
    rv = subprocess.run(["spirv-val", str(spv_path)], capture_output=True, text=True, timeout=60)
    val_ms = (time.perf_counter() - t1) * 1000.0
    valid = rv.returncode == 0
    stats = _spirv_stats(spv) if valid else {}
    return {
        "supported": True, "valid": valid,
        "reason": "" if valid else (rv.stderr or rv.stdout)[-500:],
        "source": glsl_src, "source_bytes": len(glsl_src.encode()),
        "spv_bytes": len(spv), "spv_path": str(spv_path), "spv_sha256": hashlib.sha256(spv).hexdigest(),
        "compile_ms": compile_ms, "validate_ms": val_ms, "spirv_stats": stats,
        "glsl_opt": opt, "spirv_opt": profile.get("spirv_opt"),
        "profile": profile,
    }


def compile_gpu(module: Module, root: str = "field", profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    profile = profile or profile_of("vulkan_glsl")
    root_id = module.roots.get(root)
    if root_id is None:
        return {"supported": False, "target": profile.get("target", "vulkan_glsl"), "reason": "missing root"}
    v = module.validate()
    if not v["valid"]:
        return {"supported": False, "target": profile.get("target", "vulkan_glsl"), "reason": "invalid module: " + "; ".join(v["errors"][:2])}
    t0 = time.perf_counter()
    eval_plan: Dict[str, Any] = {}; march_plan: Dict[str, Any] = {}
    try:
        eval_src = generate_glsl_eval_shader(module, root=root, profile=profile, data_plan_out=eval_plan)
        march_src = generate_glsl_march_shader(module, root=root, profile=profile, data_plan_out=march_plan)
    except TargetUnsupported as exc:
        return {"supported": False, "target": profile.get("target", "vulkan_glsl"), "reason": str(exc)}
    data_bytes = bytes(eval_plan.get("data_bytes", b""))
    if len(march_plan.get("data_bytes", b"")) > len(data_bytes):
        data_bytes = bytes(march_plan["data_bytes"])
    ev = compile_glsl_source(eval_src, profile, tag="eval")
    if not ev.get("valid"):
        return {"supported": False, "target": profile.get("target", "vulkan_glsl"),
                "reason": ev.get("reason", "glslc/val failed"), "eval": ev, "profile": profile}
    mr = compile_glsl_source(march_src, profile, tag="march")
    if not mr.get("valid"):
        return {"supported": False, "target": profile.get("target", "vulkan_glsl"),
                "reason": mr.get("reason", "march glslc/val failed"), "eval": ev, "march": mr, "profile": profile}
    # estimated registers from IR plus data/constants overhead
    reach = module.reachable([root_id])
    uses = {i: 0 for i in reach}
    for nid in reach:
        for a in module.nodes[nid].args: uses[a] = uses.get(a, 0) + 1
    live = 0; max_live = 0
    for nid in sorted(reach):
        live += 1; max_live = max(max_live, live)
        for a in module.nodes[nid].args:
            uses[a] -= 1
            if uses[a] == 0: live -= 1
    est_regs = int(max_live * 2 + 8)
    validation = {"valid": True, "spirv_valid": True, "eval_spirv_sha256": ev["spv_sha256"],
                  "march_spirv_sha256": mr["spv_sha256"]}
    _ev_path = Path(ev["spv_path"])
    data_path = _ev_path.with_name(_ev_path.stem + "_" + module.structural_hash()[:12] + ".data")
    data_path.write_bytes(data_bytes if data_bytes else np.zeros(1, dtype=np.float32).tobytes())
    asset = pack_asset(module, "vulkan_glsl", profile,
                       payload=ev["spv_path"] and Path(ev["spv_path"]).read_bytes() or b"",
                       validation=validation, options={"root": root}, data_payload=data_bytes)
    return {
        "supported": True, "target": profile.get("target", "vulkan_glsl"),
        "eval": ev, "march": mr, "profile": profile,
        "compile_ms": (time.perf_counter() - t0) * 1000.0,
        "spv_bytes": ev["spv_bytes"] + mr["spv_bytes"],
        "eval_spv_bytes": ev["spv_bytes"], "march_spv_bytes": mr["spv_bytes"],
        "instructions": ev["spirv_stats"]["instructions"] + mr["spirv_stats"]["instructions"],
        "eval_instructions": ev["spirv_stats"]["instructions"],
        "march_instructions": mr["spirv_stats"]["instructions"],
        "estimated_registers": est_regs,
        "asset_bytes": len(asset),
        "spirv_stats": {"eval": ev["spirv_stats"], "march": mr["spirv_stats"]},
        "gpu_memory_bytes_estimate": int(ev["spv_bytes"] + mr["spv_bytes"] + sum(
            d.nbytes() for d in module.data.values())),
        "profile": profile, "asset_container": asset,
        "data_path": str(data_path), "data_bytes": len(data_bytes),
        "data_floats": len(data_bytes) // 4,
    }


def compile_target(module: Module, target: str = "cpu_reference", root: str = "field",
                   profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if target in ("cpu_reference", "cpu"):
        return compile_cpu(module, root=root, profile=profile or profile_of("cpu_reference"))
    if target in ("vulkan_glsl", "vulkan_glsl_debug"):
        return compile_gpu(module, root=root, profile=profile or profile_of(target))
    # generic vulkan target name with overridden profile
    if target.startswith("vulkan"):
        p = profile or profile_of("vulkan_glsl")
        p["target"] = target
        return compile_gpu(module, root=root, profile=p)
    return {"supported": False, "target": target, "reason": "unknown target backend"}


# ---------------------------------------------------------------------------
# Actual Vulkan compute execution via standalone runner
# ---------------------------------------------------------------------------
def ensure_gpu_runner(force: bool = False) -> Tuple[bool, str]:
    if not shutil.which("g++"):
        return False, "g++ not available"
    if not RUNNER_CPP.exists():
        return False, "runner source missing"
    if RUNNER_BIN.exists() and not force and RUNNER_BIN.stat().st_mtime >= RUNNER_CPP.stat().st_mtime:
        return True, str(RUNNER_BIN)
    RUNNER_BIN.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["g++", "-O2", "-std=c++17", "-I", str(ROOT / "third_party" / "vk"),
           str(RUNNER_CPP), "-lvulkan", "-o", str(RUNNER_BIN)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        return False, (r.stderr or r.stdout)[-800:]
    return True, str(RUNNER_BIN)


def run_gpu_eval(spv_path: str, points: np.ndarray, iters: int = 7, warmup: int = 3,
                 tmp_tag: str = "eval", data_path: Optional[str] = None) -> Dict[str, Any]:
    ok, msg = ensure_gpu_runner()
    if not ok:
        return {"ok": False, "reason": msg}
    P = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    inp = np.zeros((len(P), 4), dtype=np.float32); inp[:, :3] = P
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    pin = TMP_DIR / f"{tmp_tag}_in.bin"; pout = TMP_DIR / f"{tmp_tag}_out.bin"
    inp.tofile(pin)
    cmd = [msg, "--spv", str(spv_path), "--mode", "eval", "--in", str(pin),
           "--count", str(len(P)), "--out", str(pout), "--iters", str(iters), "--warmup", str(warmup)]
    if data_path:
        cmd += ["--data", str(data_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        return {"ok": False, "reason": (r.stderr or r.stdout)[-600:]}
    try:
        info = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {"ok": False, "reason": f"bad runner json: {exc}: {r.stdout[-300:]}"}
    out = np.fromfile(pout, dtype=np.float32) if pout.exists() else np.array([], dtype=np.float32)
    info["ok"] = True; info["values"] = out.astype(np.float64)
    return info


def run_gpu_march(spv_path: str, width: int, height: int, iters: int = 7, warmup: int = 3,
                  tmp_tag: str = "march", data_path: Optional[str] = None) -> Dict[str, Any]:
    ok, msg = ensure_gpu_runner()
    if not ok:
        return {"ok": False, "reason": msg}
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    pout = TMP_DIR / f"{tmp_tag}_out.bin"
    cmd = [msg, "--spv", str(spv_path), "--mode", "march", "--width", str(width),
           "--height", str(height), "--out", str(pout), "--iters", str(iters), "--warmup", str(warmup)]
    if data_path:
        cmd += ["--data", str(data_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        return {"ok": False, "reason": (r.stderr or r.stdout)[-600:]}
    try:
        info = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {"ok": False, "reason": f"bad runner json: {exc}: {r.stdout[-300:]}"}
    out = np.fromfile(pout, dtype=np.float32) if pout.exists() else np.array([], dtype=np.float32)
    info["ok"] = True; info["values"] = out.astype(np.float64).reshape(height, width)
    return info


def cpu_ray_march(field_fn, width: int, height: int, step_factor: float = 1.0,
                  max_steps: int = 96, eps: float = 0.001, tmax: float = 4.0) -> np.ndarray:
    """CPU reference matching the generated GLSL fixed camera sphere tracer."""
    w = int(width); h = int(height)
    xs = np.arange(w, dtype=np.float64)
    ys = np.arange(h, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="xy")  # shape (h,w); flat index y*w+x
    px = (X.ravel() + 0.5) / w * 2.0 - 1.0
    py = (Y.ravel() + 0.5) / h * 2.0 - 1.0
    aspect = w / h
    px = px * aspect
    ro = np.array([0.0, 0.0, 2.4])
    fwd = np.array([0.0, 0.0, -1.0])
    right = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, 1.0, 0.0])
    rd = fwd[None, :] + 0.75 * px[:, None] * right[None, :] + 0.75 * py[:, None] * up[None, :]
    rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
    t = np.zeros(len(rd), dtype=np.float64)
    hit = np.full(len(rd), -1.0, dtype=np.float64)
    alive = np.ones(len(rd), dtype=bool)
    for _ in range(max_steps):
        if not np.any(alive):
            break
        idx = np.nonzero(alive)[0]
        P = ro[None, :] + rd[idx] * t[idx, None]
        f = np.asarray(field_fn(P), dtype=np.float64)
        finite = np.isfinite(f)
        bad = ~finite
        alive[idx[bad]] = False
        hit_now = f < eps
        hit_idx = idx[hit_now]
        hit[hit_idx] = t[hit_idx]
        alive[hit_idx] = False
        cont = ~hit_now & finite
        idx2 = idx[cont]
        t[idx2] += np.maximum(f[cont] * step_factor, 0.002)
        over = t[idx2] > tmax
        alive[idx2[over]] = False
    return hit.reshape(h, w)
