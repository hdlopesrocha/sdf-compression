#!/usr/bin/env python3
"""Representation-specific GPU execution: actual Vulkan/SPIR-V evaluation and
ray-march/ray-intersection measurements through the existing standalone USIR
runner.  No production runtime or shader is modified.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "structure"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from base import BaseModel, DOMAIN_HALF, fd_gradient, normalize_rows
import universal_backends as ub
import implicit_models as im
import local_models as lm
import structural as sm
import hybrid as hy
import parametric as pm

GPU_TMP = Path("/tmp/opencode/ugr_gpu")
GPU_TMP.mkdir(parents=True, exist_ok=True)

COMMON_HEADER = """#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer InBuf { vec4 points[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBuf { float values[]; };
layout(std430, set = 0, binding = 2) readonly buffer DataBuf { float usir_data[]; };
layout(push_constant) uniform PC { uint count; uint width; uint height; uint mode; } pc;
float ugr_smin(float a, float b, float k) {
    if (k <= 1e-7) return min(a, b);
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return b + h * (a - b) - k * h * (1.0 - h);
}
"""


def _wdata(name: str, floats: List[float]) -> str:
    p = GPU_TMP / name
    arr = np.asarray(floats, dtype=np.float32)
    arr.tofile(p)
    return str(p)


def _wrap_field_shader(field_function_code: str, step_factor: float) -> str:
    return COMMON_HEADER + field_function_code + f"""

void main() {{
    if (pc.mode == 0u) {{
        uint i = gl_GlobalInvocationID.x;
        if (i >= pc.count) return;
        values[i] = ugr_field(points[i].xyz);
        return;
    }}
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
    // Restrict implicit-field/ray-marching queries to the fitted domain box.
    float tmin = 0.0; float tmax = 4.0;
    vec3 bmin = vec3(-{DOMAIN_HALF:.8f}); vec3 bmax = vec3({DOMAIN_HALF:.8f});
    for (int a = 0; a < 3; ++a) {{
        float o = ro[a]; float d = rd[a];
        if (abs(d) < 1e-7) {{
            if (o < bmin[a] || o > bmax[a]) {{ tmax = -1.0; break; }}
        }} else {{
            float t1 = (bmin[a] - o) / d; float t2 = (bmax[a] - o) / d;
            if (t1 > t2) {{ float tmp = t1; t1 = t2; t2 = tmp; }}
            tmin = max(tmin, t1); tmax = min(tmax, t2);
        }}
    }}
    float hit = -1.0;
    if (tmax >= tmin) {{
        float t = max(tmin, 0.0) + 0.0005;
        float eps = 0.001;
        for (int i = 0; i < 96; ++i) {{
            if (t > tmax) break;
            vec3 p = ro + rd * t;
            float f = ugr_field(p);
            if (!(f == f)) break;
            if (f < eps) {{ hit = t; break; }}
            t += max(f * {step_factor:.8f}, 0.002);
        }}
    }}
    values[pixid] = hit;
}}
"""


def _glsl_poly_powers(prefix: str, maxd: int, expr: str) -> str:
    lines = [f"    float {prefix}[{maxd + 1}];", f"    {prefix}[0] = 1.0;"]
    for i in range(1, maxd + 1):
        lines.append(f"    {prefix}[{i}] = {prefix}[{i-1}] * ({expr});")
    return "\n".join(lines)


def _emit_poly_field(model: im.PolynomialImplicitModel, fname: str, off: int) -> Tuple[str, List[float]]:
    exps = model.ar["exponents"].astype(int); coeff = model.ar["coeffs"]
    T = len(exps); maxd = int(np.max(exps)) if T else 0
    data = [float(T)]
    for t in range(T):
        data.extend([float(exps[t, 0]), float(exps[t, 1]), float(exps[t, 2]), float(coeff[t])])
    code = f"float {fname}(vec3 p) {{\n    vec3 u = p / {DOMAIN_HALF:.8f};\n" + _glsl_poly_powers("px", maxd, "u.x") + "\n" + _glsl_poly_powers("py", maxd, "u.y") + "\n" + _glsl_poly_powers("pz", maxd, "u.z")
    code += f"\n    float s = 0.0;\n    int T = int(usir_data[{off}]);\n    for (int t = 0; t < T; ++t) {{\n        int b = {off + 1} + t * 4;\n        int ex = int(usir_data[b]); int ey = int(usir_data[b + 1]); int ez = int(usir_data[b + 2]);\n        s += usir_data[b + 3] * px[ex] * py[ey] * pz[ez];\n    }}\n    return s;\n}}\n"
    return code, data


def _emit_rational_field(model: im.RationalImplicitModel, fname: str, off: int) -> Tuple[str, List[float]]:
    ep = model.ar["exponents_p"].astype(int); cp = model.ar["coeffs_p"]
    eq = model.ar["exponents_q"].astype(int); cq = model.ar["coeffs_q"]
    nP, nQ = len(ep), len(eq); maxd = int(max(np.max(ep), np.max(eq)))
    data = [float(nP), float(nQ)]
    for t in range(nP):
        data.extend([float(ep[t, 0]), float(ep[t, 1]), float(ep[t, 2]), float(cp[t])])
    for t in range(nQ):
        data.extend([float(eq[t, 0]), float(eq[t, 1]), float(eq[t, 2]), float(cq[t])])
    code = f"float {fname}(vec3 p) {{\n    vec3 u = p / {DOMAIN_HALF:.8f};\n" + _glsl_poly_powers("px", maxd, "u.x") + "\n" + _glsl_poly_powers("py", maxd, "u.y") + "\n" + _glsl_poly_powers("pz", maxd, "u.z")
    code += f"\n    int nP = int(usir_data[{off}]); int nQ = int(usir_data[{off + 1}]);\n    float num = 0.0; float den = 0.0;\n    for (int t = 0; t < nP; ++t) {{ int b = {off + 2} + t * 4; num += usir_data[b + 3] * px[int(usir_data[b])] * py[int(usir_data[b+1])] * pz[int(usir_data[b+2])]; }}\n    for (int t = 0; t < nQ; ++t) {{ int b = {off + 2 + 4 * nP} + t * 4; den += usir_data[b + 3] * px[int(usir_data[b])] * py[int(usir_data[b+1])] * pz[int(usir_data[b+2])]; }}\n    if (abs(den) < 1e-4) den = (den >= 0.0 ? 1e-4 : -1e-4);\n    return num / den;\n}}\n"
    return code, data


def _emit_spectral_field(model: im.SpectralFourierModel, fname: str, off: int) -> Tuple[str, List[float]]:
    freqs = model.ar["freqs"].astype(int); kinds = model.ar["kinds"].astype(int); coeff = model.ar["coeffs"]
    T = len(coeff)
    data = [float(T)]
    for t in range(T):
        data.extend([float(freqs[t, 0]), float(freqs[t, 1]), float(freqs[t, 2]), float(kinds[t]), float(coeff[t])])
    code = f"float {fname}(vec3 p) {{\n    vec3 u = p / {DOMAIN_HALF:.8f};\n    int T = int(usir_data[{off}]); float s = 0.0;\n    for (int t = 0; t < T; ++t) {{\n        int b = {off + 1} + t * 5;\n        vec3 k = vec3(usir_data[b], usir_data[b+1], usir_data[b+2]);\n        float ang = 3.141592653589793 * dot(k, u);\n        float c = usir_data[b+4]; float kind = usir_data[b+3];\n        s += c * (kind < 0.5 ? cos(ang) : sin(ang));\n    }}\n    return s;\n}}\n"
    return code, data


def _emit_rbf_field(model: im.CompactRBFModel, fname: str, off: int) -> Tuple[str, List[float]]:
    C = model.ar["centers"]; w = model.ar["weights"]; aff = model.ar["affine"]; h = float(model.ar["support"][0])
    n = len(C)
    data = [float(n), float(h)]
    for i in range(n):
        data.extend([float(C[i, 0]), float(C[i, 1]), float(C[i, 2]), float(w[i])])
    data.extend([float(aff[0]), float(aff[1]), float(aff[2]), float(aff[3])])
    code = f"float {fname}(vec3 p) {{\n    int N = int(usir_data[{off}]); float h = usir_data[{off + 1}]; float s = 0.0;\n    for (int i = 0; i < N; ++i) {{\n        int b = {off + 2} + i * 4;\n        vec3 c = vec3(usir_data[b], usir_data[b+1], usir_data[b+2]);\n        float q = length(p - c) / h;\n        if (q < 1.0) {{ float w = pow(1.0 - q, 4.0) * (4.0 * q + 1.0); s += w * usir_data[b+3]; }}\n    }}\n    vec3 u = p / {DOMAIN_HALF:.8f};\n    int ab = {off + 2 + 4 * n};\n    s += usir_data[ab] + usir_data[ab+1]*u.x + usir_data[ab+2]*u.y + usir_data[ab+3]*u.z;\n    return s;\n}}\n"
    return code, data


def _emit_hermite_field(model: lm.LocalHermiteModel, fname: str, off: int) -> Tuple[str, List[float]]:
    depth = int(model.meta["depth"]); nside = int(model.meta["grid_n"]); h = float(model.meta["cell_size"])
    degree = int(model.meta["degree"]); exps = model.ar["exponents"].astype(int); coeffs = model.ar["coeffs"]
    T = len(exps); maxd = degree; half = h / 2.0
    data = [float(x) for x in coeffs.reshape(-1)]
    exp_lines = "\n".join(f"const ivec3 EX{i} = ivec3({int(e[0])}, {int(e[1])}, {int(e[2])});" for i, e in enumerate(exps))
    ex_array = ", ".join(f"EX{i}" for i in range(T))
    code = f"""{exp_lines}
float {fname}(vec3 p) {{
    int nside = {nside}; float h = {h:.10f}; float halfv = {half:.10f}; int T = {T}; int degree = {degree};
    vec3 gi = floor((p + {DOMAIN_HALF:.8f}) / h);
    ivec3 ij = ivec3(clamp(gi, vec3(0.0), vec3(float(nside - 1))));
    int idx = (ij.x * nside + ij.y) * nside + ij.z;
    vec3 center = vec3(-{DOMAIN_HALF:.8f}) + (vec3(ij) + 0.5) * h;
    vec3 u = (p - center) / halfv;
    float px[{maxd + 1}]; px[0] = 1.0; float py[{maxd + 1}]; py[0] = 1.0; float pz[{maxd + 1}]; pz[0] = 1.0;
    for (int i = 1; i <= {maxd}; ++i) {{ px[i] = px[i-1] * u.x; py[i] = py[i-1] * u.y; pz[i] = pz[i-1] * u.z; }}
    ivec3 exps[{max(T, 1)}] = ivec3[]({ex_array});
    float s = 0.0;
    for (int t = 0; t < T; ++t) {{
        ivec3 e = exps[t];
        s += usir_data[{off} + idx * T + t] * px[e.x] * py[e.y] * pz[e.z];
    }}
    return s;
}}
"""
    return code, data


def _emit_sparse_field(model: lm.SparseOctreeModel, fname: str, off: int) -> Tuple[str, List[float]]:
    lo = model.ar["lo"]; hi = model.ar["hi"]; st = model.ar["status"]; corners = model.ar["corners"]
    n = len(lo); margin = float(model.meta.get("margin", 0.035))
    data = [float(n), float(margin)]
    for i in range(n):
        data.extend([float(lo[i, 0]), float(lo[i, 1]), float(lo[i, 2]), float(hi[i, 0]), float(hi[i, 1]), float(hi[i, 2]), float(st[i])])
        for k in range(8):
            data.append(float(corners[i, k]))
    code = f"""float {fname}(vec3 p) {{
    int N = int(usir_data[{off}]); float margin = usir_data[{off + 1}];
    for (int i = 0; i < N; ++i) {{
        int b = {off + 2} + i * 15;
        vec3 lo = vec3(usir_data[b], usir_data[b+1], usir_data[b+2]);
        vec3 hi = vec3(usir_data[b+3], usir_data[b+4], usir_data[b+5]);
        if (all(greaterThanEqual(p, lo)) && all(lessThanEqual(p, hi))) {{
            int status = int(usir_data[b+6]);
            if (status == 1) {{
                vec3 U = (p - lo) / max(hi - lo, vec3(1e-6));
                float u = U.x; float v = U.y; float w = U.z;
                float c0 = usir_data[b+7]; float c1 = usir_data[b+8]; float c2 = usir_data[b+9]; float c3 = usir_data[b+10];
                float c4 = usir_data[b+11]; float c5 = usir_data[b+12]; float c6 = usir_data[b+13]; float c7 = usir_data[b+14];
                float c00 = c0 * (1.0 - u) + c1 * u; float c01 = c2 * (1.0 - u) + c3 * u;
                float c10 = c4 * (1.0 - u) + c5 * u; float c11 = c6 * (1.0 - u) + c7 * u;
                return (c00 * (1.0 - v) + c01 * v) * (1.0 - w) + (c10 * (1.0 - v) + c11 * v) * w;
            }}
            return status == 2 ? -margin : margin;
        }}
    }}
    return margin;
}}
"""
    return code, data


def _quat_matrix(q) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]], dtype=np.float64)


def _emit_primitive_value(op: str, params, in_var: str, out_var: str, uid: int) -> str:
    p = [float(v) for v in params]
    if op == "plane":
        n = p[:3]; off = p[3]
        return f"    float {out_var} = dot({in_var}, vec3({n[0]:.10g},{n[1]:.10g},{n[2]:.10g})) - {off:.10g};\n"
    if op == "sphere":
        c = p[:3]; r = p[3]
        return f"    float {out_var} = length({in_var} - vec3({c[0]:.10g},{c[1]:.10g},{c[2]:.10g})) - {r:.10g};\n"
    c = p[:3]; q = p[3:7]; tail = p[7:]
    R = _quat_matrix(q)
    # qlocal = (P-c) @ R => component i = dot(P-c, R[:,i])
    cols = ", ".join(f"vec3({R[0,i]:.10g},{R[1,i]:.10g},{R[2,i]:.10g})" for i in range(3))
    d = f"({in_var} - vec3({c[0]:.10g},{c[1]:.10g},{c[2]:.10g}))"
    lines = [f"    vec3 ql{uid} = vec3(dot({d}, {cols.split(', ')[0]}), dot({d}, {cols.split(', ')[1]}), dot({d}, {cols.split(', ')[2]}));"]
    L = f"ql{uid}"
    if op == "ellipsoid":
        rx, ry, rz = tail[:3]
        lines.append(f"    vec3 a{uid} = {L} / vec3({rx:.10g},{ry:.10g},{rz:.10g});")
        lines.append(f"    float k0_{uid} = length(a{uid});")
        lines.append(f"    vec3 b{uid} = {L} / vec3({rx*rx:.10g},{ry*ry:.10g},{rz*rz:.10g});")
        lines.append(f"    float k1_{uid} = max(length(b{uid}), 1e-12);")
        lines.append(f"    float {out_var} = k0_{uid} * (k0_{uid} - 1.0) / k1_{uid};")
    elif op in ("box", "rounded_box"):
        b = list(tail[:3]); r = 0.0
        if op == "rounded_box":
            r = min(float(tail[3]), 0.999 * min(b)); b = [v - r for v in b]
        lines.append(f"    vec3 bb{uid} = abs({L}) - vec3({b[0]:.10g},{b[1]:.10g},{b[2]:.10g});")
        lines.append(f"    float {out_var} = length(max(bb{uid}, 0.0)) + min(max(bb{uid}.x, max(bb{uid}.y, bb{uid}.z)), 0.0) - {r:.10g};")
    elif op == "capsule":
        h, r = tail[0], tail[1]
        lines.append(f"    float cy{uid} = clamp({L}.y, {-h:.10g}, {h:.10g});")
        lines.append(f"    float {out_var} = length({L} - vec3(0.0, cy{uid}, 0.0)) - {r:.10g};")
    elif op == "cylinder":
        h, r = tail[0], tail[1]
        lines.append(f"    float dr{uid} = length({L}.xz) - {r:.10g}; float dz{uid} = abs({L}.y) - {h:.10g};")
        lines.append(f"    float {out_var} = length(max(vec2(dr{uid}, dz{uid}), 0.0)) + min(max(dr{uid}, dz{uid}), 0.0);")
    elif op == "cone":
        h, r1, r2 = tail[0], tail[1], tail[2]
        lines.append(f"    float t{uid} = ({L}.y + {h:.10g}) / {2*h:.10g}; float ry{uid} = {r1:.10g} + ({r2-r1:.10g}) * t{uid};")
        lines.append(f"    float side{uid} = length({L}.xz) - ry{uid}; float cap{uid} = abs({L}.y) - {h:.10g};")
        lines.append(f"    float {out_var} = max(side{uid}, cap{uid});")
    elif op == "torus":
        major, r = tail[0], tail[1]
        lines.append(f"    float rad{uid} = length({L}.xz); float tx{uid} = rad{uid} - {major:.10g};")
        lines.append(f"    float {out_var} = sqrt(tx{uid}*tx{uid} + {L}.y*{L}.y) - {r:.10g};")
    else:
        raise ub.TargetUnsupported(f"primitive op {op} unsupported in geometry GPU emitter")
    return "".join(lines)


def _emit_structural_field(model: sm.StructuralProgramModel, fname: str, off: int) -> Tuple[str, List[float]]:
    prog = model.program
    # support primitive/const/combine nodes directly; no definitions/transforms in automatically fitted programs
    lines = [f"float {fname}(vec3 p) {{", "    float root = 0.0;"]
    vars_map = {}
    for i, nd in enumerate(prog.nodes):
        if nd.kind == "primitive":
            v = f"n{i}"
            lines.append(_emit_primitive_value(nd.op, nd.params, "p", v, i).rstrip())
            vars_map[i] = v
        elif nd.kind == "const":
            v = f"n{i}"; lines.append(f"    float {v} = {float(nd.params[0]):.10g};"); vars_map[i] = v
        elif nd.kind == "combine":
            a = vars_map.get(nd.children[0]); b = vars_map.get(nd.children[1])
            if a is None or b is None:
                raise ub.TargetUnsupported("combine child missing in structural GPU emitter")
            v = f"n{i}"; op = nd.op
            if op == "union":
                expr = f"min({a}, {b})"
            elif op == "subtract":
                expr = f"max({a}, -{b})"
            elif op == "intersect":
                expr = f"max({a}, {b})"
            elif op == "add":
                expr = f"{a} + {b}"
            elif op in ("smooth_union", "smooth_subtract", "smooth_intersect") and len(nd.params) >= 1:
                k = float(nd.params[0])
                if op == "smooth_union":
                    expr = f"ugr_smin({a}, {b}, {k:.10g})"
                elif op == "smooth_subtract":
                    expr = f"-ugr_smin(-{a}, {b}, {k:.10g})"
                else:
                    expr = f"-ugr_smin(-{a}, -{b}, {k:.10g})"
            else:
                raise ub.TargetUnsupported(f"combine op {op} unsupported")
            lines.append(f"    float {v} = {expr};"); vars_map[i] = v
        else:
            raise ub.TargetUnsupported(f"structural node kind {nd.kind} unsupported in GPU emitter")
    rv = vars_map.get(prog.root)
    if rv is None:
        raise ub.TargetUnsupported("structural program root not emitted")
    lines.append(f"    return {rv};")
    lines.append("}")
    return "\n".join(lines) + "\n", []


def emit_model_field_glsl(model: Any, fname: str = "ugr_field", off: int = 0) -> Tuple[str, List[float]]:
    if isinstance(model, im.PolynomialImplicitModel):
        return _emit_poly_field(model, fname, off)
    if isinstance(model, im.RationalImplicitModel):
        return _emit_rational_field(model, fname, off)
    if isinstance(model, im.SpectralFourierModel):
        return _emit_spectral_field(model, fname, off)
    if isinstance(model, im.CompactRBFModel):
        return _emit_rbf_field(model, fname, off)
    if isinstance(model, lm.LocalHermiteModel):
        return _emit_hermite_field(model, fname, off)
    if isinstance(model, lm.SparseOctreeModel):
        return _emit_sparse_field(model, fname, off)
    if isinstance(model, sm.StructuralProgramModel):
        return _emit_structural_field(model, fname, off)
    if isinstance(model, hy.HybridModel):
        c1, d1 = emit_model_field_glsl(model.base, fname + "_base", off)
        c2, d2 = emit_model_field_glsl(model.residual, fname + "_res", off + len(d1))
        code = c1 + "\n" + c2 + f"\nfloat {fname}(vec3 p) {{ return {fname}_base(p) + {fname}_res(p); }}\n"
        return code, d1 + d2
    raise ub.TargetUnsupported(f"no GPU emitter for {model.family}")


def _parse_radv_stats(text: str) -> Dict[str, Any]:
    out = {}
    for key, pat in [("sgprs", r"SGPRs:\s*(\d+)"), ("vgprs", r"VGPRs:\s*(\d+)"),
                     ("spilled_vgprs", r"Spilled VGPRs:\s*(\d+)"),
                     ("scratch_memory", r"Scratch:\s*(\d+)")]:
        m = re.search(pat, text)
        if m:
            out[key] = int(m.group(1))
    return out


def _radv_probe(spv_path: str, data_path: Optional[str], mode: str, points: Optional[np.ndarray],
                width: int = 64, height: int = 48) -> Dict[str, Any]:
    ok, runner = ub.ensure_gpu_runner()
    if not ok:
        return {"available": False, "reason": runner}
    tag = f"radv_{Path(spv_path).stem}_{mode}"
    inp = GPU_TMP / f"{tag}_in.bin"; outp = GPU_TMP / f"{tag}_out.bin"
    if mode == "eval":
        P = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        arr = np.zeros((len(P), 4), dtype=np.float32); arr[:, :3] = P
        arr.tofile(inp)
        cmd = [runner, "--spv", spv_path, "--mode", "eval", "--in", str(inp), "--count", str(len(P)),
               "--out", str(outp), "--iters", "1", "--warmup", "0"]
    else:
        cmd = [runner, "--spv", spv_path, "--mode", "march", "--width", str(width), "--height", str(height),
               "--out", str(outp), "--iters", "1", "--warmup", "0"]
    if data_path:
        cmd += ["--data", data_path]
    env = dict(os.environ); env["RADV_DEBUG"] = "shaderstats"
    # RADV may skip compile stats when the pipeline is served from the disk
    # shader cache; disable that cache for the probe so stats are deterministic.
    env["MESA_SHADER_CACHE_DISABLE"] = "true"
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env)
        text = (r.stderr or "") + "\n" + (r.stdout or "")
        st = _parse_radv_stats(text)
        st["available"] = bool(st)
        return st
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def _empirical_step_factor(model: Any) -> Tuple[float, float]:
    rng = np.random.default_rng(7788)
    P = rng.uniform(-0.45, 0.45, size=(32, 3))
    d = normalize_rows(rng.normal(size=(32, 3)))
    eps = 1.0e-3
    v0 = np.asarray(model.field(P), dtype=np.float64)
    v1 = np.asarray(model.field(P + d * eps), dtype=np.float64)
    lip = float(np.nanpercentile(np.abs(v1 - v0) / eps, 95)) if np.all(np.isfinite(v0)) and np.all(np.isfinite(v1)) else 1.0
    lip = max(1.0, min(lip, 50.0))
    return float(1.0 / lip), lip


def measure_field_gpu(model: Any, split: Dict[str, Any], points: Optional[np.ndarray] = None,
                      width: int = 96, height: int = 72, iters: int = 5, warmup: int = 2,
                      include_radv: bool = True, return_mask: bool = False) -> Dict[str, Any]:
    """Actual Vulkan evaluation + fixed-camera ray-march measurement."""
    P = np.asarray(points if points is not None else split["test"]["P"], dtype=np.float64).reshape(-1, 3)
    P = P[:min(len(P), 512)]
    cpu_vals = np.asarray(model.field(P), dtype=np.float64)
    tag = f"{model.family}_{model.shape_name}_{abs(hash((model.family, model.variant, str(model.config), model.precision))) % 100000}"
    res: Dict[str, Any] = {"family": model.family, "variant": model.variant, "shape": model.shape_name,
                           "precision": model.precision, "method": "actual Vulkan compute via USIR standalone runner",
                           "eval": None, "march": None, "radv": {}}
    if isinstance(model, im.USIRSDFBaselineModel):
        comp = ub.compile_gpu(model.module, root="field")
        if not (comp.get("supported") and comp.get("eval", {}).get("valid") and comp.get("march", {}).get("valid")):
            res["error"] = comp.get("reason", "USIR GPU compile failed")
            return res
        ev = ub.run_gpu_eval(comp["eval"]["spv_path"], P, iters=iters, warmup=warmup, tmp_tag=tag + "_ev", data_path=comp.get("data_path"))
        mr = ub.run_gpu_march(comp["march"]["spv_path"], width, height, iters=iters, warmup=warmup, tmp_tag=tag + "_mr", data_path=comp.get("data_path"))
        spv_eval = comp["eval"]["spv_path"]; spv_march = comp["march"]["spv_path"]
        data_path = comp.get("data_path")
        compile_eval_ms = comp["eval"].get("compile_ms"); compile_march_ms = comp["march"].get("compile_ms")
        instr_eval = comp["eval"].get("spirv_stats", {}).get("instructions"); instr_march = comp["march"].get("spirv_stats", {}).get("instructions")
        stats_eval = comp["eval"].get("spirv_stats", {}); stats_march = comp["march"].get("spirv_stats", {})
        spv_bytes = comp["eval"].get("spv_bytes", 0) + comp["march"].get("spv_bytes", 0)
    else:
        try:
            field_code, data = emit_model_field_glsl(model, "ugr_field", 0)
        except Exception as exc:
            res["error"] = f"GLSL generation failed: {type(exc).__name__}: {exc}"
            return res
        step_factor, lip = _empirical_step_factor(model) if model.family != "hybrid" else _empirical_step_factor(model)
        src = _wrap_field_shader(field_code, step_factor)
        comp = ub.compile_glsl_source(src, ub.profile_of("vulkan_glsl"), tag=tag)
        if not comp.get("valid"):
            res["error"] = comp.get("reason", "shader compile failed")
            return res
        data_path = _wdata(f"{tag}.data", data) if len(data) > 0 else None
        ev = ub.run_gpu_eval(comp["spv_path"], P, iters=iters, warmup=warmup, tmp_tag=tag + "_ev", data_path=data_path)
        mr = ub.run_gpu_march(comp["spv_path"], width, height, iters=iters, warmup=warmup, tmp_tag=tag + "_mr", data_path=data_path)
        spv_eval = comp["spv_path"]; spv_march = spv_eval
        compile_eval_ms = comp.get("compile_ms"); compile_march_ms = comp.get("compile_ms")
        instr_eval = comp.get("spirv_stats", {}).get("instructions"); instr_march = instr_eval
        stats_eval = comp.get("spirv_stats", {}); stats_march = stats_eval
        spv_bytes = comp.get("spv_bytes", 0)
        res["step_factor"] = step_factor; res["empirical_lipschitz_estimate"] = lip
        res["shader_source_bytes"] = comp.get("source_bytes")
    if ev.get("ok") and len(ev.get("values", [])) == len(P):
        diff = np.abs(ev["values"] - cpu_vals)
        res["eval"] = {"ok": True, "gpu_ms_median": ev.get("gpu_ms_median"),
                       "gpu_ns_per_item": ev.get("gpu_ns_per_item"),
                       "cpu_gpu_max_abs_diff": float(np.max(diff)) if len(diff) else 0.0,
                       "cpu_gpu_mean_abs_diff": float(np.mean(diff)) if len(diff) else 0.0,
                       "items": int(len(P)), "iterations": int(iters)}
        if include_radv:
            res["radv"]["eval"] = _radv_probe(spv_eval, data_path, "eval", P[:64])
    else:
        res["eval"] = {"ok": False, "reason": ev.get("reason", "runner failed")}
    if mr.get("ok"):
        vals = np.asarray(mr.get("values", []), dtype=np.float64)
        res["march"] = {"ok": True, "gpu_ms_median": mr.get("gpu_ms_median"), "width": int(width),
                        "height": int(height), "hit_fraction": float(np.mean(vals >= 0.0)) if vals.size else None,
                        "iterations": int(iters)}
        if return_mask:
            res["march_mask"] = (vals >= 0.0).astype(np.uint8)
        if include_radv:
            res["radv"]["march"] = _radv_probe(spv_march, data_path, "march", None, width=32, height=24)
    else:
        res["march"] = {"ok": False, "reason": mr.get("reason", "runner failed")}
    res["static"] = {"spv_instructions_eval": instr_eval, "spv_instructions_march": instr_march,
                     "spv_bytes": spv_bytes, "compile_ms_eval": compile_eval_ms,
                     "compile_ms_march": compile_march_ms,
                     "estimate_helper_regs": int((stats_eval.get("arithmetic_ops", 0) + 8) * 2 / 8 + 4) if stats_eval else None,
                     "eval_opcode_mix": {k: stats_eval.get(k) for k in ("memory_ops", "branch_ops", "loops", "calls", "arithmetic_ops", "ext_insts")} if stats_eval else None}
    return res


# ---------------------------------------------------------------------------
# Parametric patch GPU evaluation + tessellated ray-triangle intersection
# ---------------------------------------------------------------------------
PATCH_EVAL_SHADER = """#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer InBuf { vec4 points[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBuf { float values[]; };
layout(std430, set = 0, binding = 2) readonly buffer DataBuf { float data[]; };
layout(push_constant) uniform PC { uint count; uint width; uint height; uint mode; } pc;
float binom(int n, int k) {
    float r = 1.0;
    for (int i = 1; i <= k; ++i) r = r * float(n - k + i) / float(i);
    return r;
}
float bern(int i, int deg, float t) {
    return binom(deg, i) * pow(t, float(i)) * pow(1.0 - t, float(deg - i));
}
void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= pc.count) return;
    float u = clamp(points[idx].x, 0.0, 1.0);
    float v = clamp(points[idx].y, 0.0, 1.0);
    int pid = int(points[idx].z);
    int npatches = int(data[0]); int deg = int(data[1]); int nctrl = (deg + 1) * (deg + 1);
    pid = clamp(pid, 0, max(npatches - 1, 0));
    int coff = 2 + pid * nctrl * 3;
    int foff = 2 + npatches * nctrl * 3;
    float flip = data[foff + pid];
    vec3 pos = vec3(0.0); vec3 du = vec3(0.0); vec3 dv = vec3(0.0);
    int t = 0;
    for (int i = 0; i <= deg; ++i) {
        for (int j = 0; j <= deg; ++j) {
            float b = bern(i, deg, u) * bern(j, deg, v);
            int b0 = coff + t * 3;
            pos += b * vec3(data[b0], data[b0 + 1], data[b0 + 2]);
            t += 1;
        }
    }
    // output a scalar linear combination of full 3D patch position (all coordinates computed)
    values[idx] = dot(pos, vec3(1.0, 2.718281828, 3.141592653589793));
}
"""

PATCH_RAY_SHADER = """#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer InBuf { vec4 points[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBuf { float values[]; };
layout(std430, set = 0, binding = 2) readonly buffer DataBuf { float data[]; };
layout(push_constant) uniform PC { uint count; uint width; uint height; uint mode; } pc;
bool ray_tri(vec3 ro, vec3 rd, vec3 a, vec3 b, vec3 c, out float t) {
    vec3 e1 = b - a; vec3 e2 = c - a;
    vec3 p = cross(rd, e2); float det = dot(e1, p);
    if (abs(det) < 1e-9) return false;
    float inv = 1.0 / det; vec3 tv = ro - a;
    float u = dot(tv, p) * inv; if (u < 0.0 || u > 1.0) return false;
    vec3 q = cross(tv, e1); float v = dot(rd, q) * inv;
    if (v < 0.0 || u + v > 1.0) return false;
    t = dot(e2, q) * inv;
    return t > 1e-5;
}
void main() {
    uint pixid = gl_GlobalInvocationID.x;
    uint npix = pc.width * pc.height;
    if (pixid >= npix) return;
    float px = float(pixid % pc.width); float py = float(pixid / pc.width);
    float aspect = float(pc.width) / float(pc.height);
    vec2 uv = (vec2(px, py) + 0.5) / vec2(float(pc.width), float(pc.height)) * 2.0 - 1.0;
    uv.x *= aspect;
    vec3 ro = vec3(0.0, 0.0, 2.4); vec3 target = vec3(0.0, 0.0, 0.0);
    vec3 fwd = normalize(target - ro);
    vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, fwd);
    vec3 rd = normalize(fwd + 0.75 * uv.x * right + 0.75 * uv.y * up);
    int ntris = int(data[0]);
    float best = -1.0;
    for (int ti = 0; ti < ntris; ++ti) {
        int b = 1 + ti * 9;
        vec3 a = vec3(data[b], data[b+1], data[b+2]);
        vec3 bb = vec3(data[b+3], data[b+4], data[b+5]);
        vec3 cc = vec3(data[b+6], data[b+7], data[b+8]);
        float t;
        if (ray_tri(ro, rd, a, bb, cc, t)) {
            if (best < 0.0 || t < best) best = t;
        }
    }
    values[pixid] = best;
}
"""


def _cpu_ray_triangles(width: int, height: int, tris: np.ndarray) -> np.ndarray:
    w = int(width); h = int(height)
    xs = (np.arange(w) + 0.5) / w * 2 - 1; ys = (np.arange(h) + 0.5) / h * 2 - 1
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    aspect = w / h
    px = X.ravel() * aspect; py = Y.ravel()
    ro = np.array([0.0, 0.0, 2.4]); fwd = np.array([0.0, 0.0, -1.0])
    right = np.array([1.0, 0.0, 0.0]); up = np.array([0.0, 1.0, 0.0])
    rd = fwd[None, :] + 0.75 * px[:, None] * right[None, :] + 0.75 * py[:, None] * up[None, :]
    rd /= np.linalg.norm(rd, axis=1, keepdims=True)
    best = np.full(len(rd), -1.0, dtype=np.float64)
    # vectorized over rays for each triangle (small pixel count)
    for tri in np.asarray(tris, dtype=np.float64):
        a, b, c = tri
        e1 = b - a; e2 = c - a
        p = np.cross(rd, e2[None, :]); det = np.einsum("ij,j->i", p, e1)
        good = np.abs(det) > 1e-9
        inv = np.zeros_like(det); inv[good] = 1.0 / det[good]
        tv = ro[None, :] - a[None, :]
        u = np.einsum("ij,ij->i", tv, p) * inv
        q = np.cross(tv, e1[None, :])
        v = np.einsum("ij,ij->i", rd, q) * inv
        t = np.einsum("ij,j->i", q, e2) * inv
        hit = good & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 1e-5)
        upd = hit & ((best < 0) | (t < best))
        best[upd] = t[upd]
    return best.reshape(h, w)


def measure_patch_gpu(model: pm.BezierPatchModel, split: Dict[str, Any], width: int = 96, height: int = 72,
                      iters: int = 5, warmup: int = 2, include_radv: bool = True,
                      tess_seg: int = 3, return_mask: bool = False) -> Dict[str, Any]:
    res: Dict[str, Any] = {"family": model.family, "variant": model.variant, "shape": model.shape_name,
                           "precision": model.precision, "method": "parametric patch evaluation kernel + tessellated ray-triangle intersection kernel",
                           "eval": None, "ray_intersection": None, "radv": {}}
    deg = model._degree
    npatches = int(model.meta.get("patches", 0))
    nctrl = (deg + 1) ** 2
    controls = model.ar["controls"].reshape(npatches, nctrl, 3)
    flips = model.ar["flips"].astype(np.float64)
    data = [float(npatches), float(deg)] + [float(v) for v in controls.reshape(-1)] + [float(v) for v in flips]
    data_path = _wdata(f"patch_{model.shape_name}_{abs(hash((model.shape_name, npatches, deg, model.precision)))%100000}.data", data)
    comp = ub.compile_glsl_source(PATCH_EVAL_SHADER, ub.profile_of("vulkan_glsl"),
                                  tag=f"patch_eval_{model.shape_name}_{npatches}_{deg}")
    if not comp.get("valid"):
        res["error"] = comp.get("reason")
        res["ray_intersection"] = {"ok": False, "reason": "eval shader compile failed"}
        return res
    # deterministic uv/patch samples (all patches sampled)
    ngrid = 8
    ts = np.linspace(0.0, 1.0, ngrid)
    U, V = np.meshgrid(ts, ts, indexing="ij")
    uv = np.stack([U.ravel(), V.ravel()], axis=1)
    per_patch = min(64, len(uv))
    input_pts = []
    expected = []
    for pid in range(npatches):
        for k in range(per_patch):
            u, v = uv[k]
            input_pts.append([u, v, float(pid)])
        pos, _, _ = model.patch_eval(np.full(per_patch, pid), uv[:per_patch, 0], uv[:per_patch, 1])
        expected.append(pos @ np.array([1.0, 2.718281828, 3.141592653589793]))
    input_pts = np.asarray(input_pts, dtype=np.float64)
    expected = np.concatenate(expected, axis=0)
    ev = ub.run_gpu_eval(comp["spv_path"], input_pts, iters=iters, warmup=warmup,
                         tmp_tag=f"patch_{model.shape_name}", data_path=data_path)
    if ev.get("ok") and len(ev.get("values", [])) == len(expected):
        diff = np.abs(ev["values"] - expected)
        res["eval"] = {"ok": True, "gpu_ms_median": ev.get("gpu_ms_median"),
                       "gpu_ns_per_item": ev.get("gpu_ns_per_item"),
                       "items": int(len(input_pts)), "cpu_gpu_max_abs_diff": float(np.max(diff)),
                       "cpu_gpu_mean_abs_diff": float(np.mean(diff)),
                       "patches_sampled": npatches, "uv_samples_per_patch": per_patch,
                       "output": "scalar linear combination of full 3D patch position"}
        if include_radv:
            res["radv"]["eval"] = _radv_probe(comp["spv_path"], data_path, "eval", input_pts[:64])
    else:
        res["eval"] = {"ok": False, "reason": ev.get("reason")}
    res["static_eval"] = {"spv_instructions": comp.get("spirv_stats", {}).get("instructions"),
                          "spv_bytes": comp.get("spv_bytes"), "compile_ms": comp.get("compile_ms"),
                          "eval_opcode_mix": {k: comp.get("spirv_stats", {}).get(k) for k in ("memory_ops", "branch_ops", "loops", "arithmetic_ops", "ext_insts")}}
    # ray-triangle tessellated proxy
    tris = model.tessellate(nseg=tess_seg)
    tdata = [float(len(tris))] + [float(v) for v in tris.reshape(-1)]
    tdata_path = _wdata(f"patch_tri_{model.shape_name}_{abs(hash((model.shape_name, npatches, deg, tess_seg)))%100000}.data", tdata)
    comp2 = ub.compile_glsl_source(PATCH_RAY_SHADER, ub.profile_of("vulkan_glsl"),
                                   tag=f"patch_ray_{model.shape_name}_{len(tris)}")
    if not comp2.get("valid"):
        res["ray_intersection"] = {"ok": False, "reason": comp2.get("reason")}
        return res
    mr = ub.run_gpu_march(comp2["spv_path"], width, height, iters=iters, warmup=warmup,
                          tmp_tag=f"patch_ray_{model.shape_name}", data_path=tdata_path)
    if mr.get("ok"):
        vals = np.asarray(mr.get("values", []), dtype=np.float64)
        # CPU hit agreement on 32x24
        cpu = _cpu_ray_triangles(32, 24, tris)
        gpu_small_m = ub.run_gpu_march(comp2["spv_path"], 32, 24, iters=1, warmup=1,
                                       tmp_tag=f"patch_ray_small_{model.shape_name}", data_path=tdata_path)
        agree = None
        if gpu_small_m.get("ok"):
            gsmall = np.asarray(gpu_small_m.get("values", []), dtype=np.float64)
            hit_mask_gpu = gsmall >= 0; hit_mask_cpu = cpu >= 0
            union = int(np.sum(hit_mask_gpu | hit_mask_cpu))
            agree = float(np.sum(hit_mask_gpu & hit_mask_cpu) / union) if union else 1.0
        res["ray_intersection"] = {"ok": True, "gpu_ms_median": mr.get("gpu_ms_median"),
                                   "width": int(width), "height": int(height),
                                   "triangles": int(len(tris)), "tessellation": f"{tess_seg}x{tess_seg} quads per patch",
                                   "hit_fraction": float(np.mean(vals >= 0.0)) if vals.size else None,
                                   "cpu_hit_iou_32x24": agree,
                                   "note": "direct ray-triangle intersection over a runtime-tessellated patch proxy; not SDF ray marching"}
        if return_mask:
            res["ray_mask"] = (vals >= 0.0).astype(np.uint8)
        if include_radv:
            res["radv"]["ray"] = _radv_probe(comp2["spv_path"], tdata_path, "march", None, width=32, height=24)
    else:
        res["ray_intersection"] = {"ok": False, "reason": mr.get("reason")}
    res["static_ray"] = {"spv_instructions": comp2.get("spirv_stats", {}).get("instructions"),
                         "spv_bytes": comp2.get("spv_bytes"), "compile_ms": comp2.get("compile_ms"),
                         "ray_opcode_mix": {k: comp2.get("spirv_stats", {}).get(k) for k in ("memory_ops", "branch_ops", "loops", "arithmetic_ops")}}
    return res


# ---------------------------------------------------------------------------
# Adaptive region planner: actual GPU kernels per selected region type
# ---------------------------------------------------------------------------
def _emit_region_poly_field(par: Dict[str, Any], fname: str = "ugr_field") -> Tuple[str, List[float]]:
    exps = par["exponents"].astype(int); coeffs = par["coeffs"]
    c = par["center"]; V = par["axes"]; sc = par["scales"]
    T = len(exps); maxd = int(np.max(exps)) if T else 0
    exp_lines = "\n".join(f"const ivec3 EX{i} = ivec3({int(e[0])}, {int(e[1])}, {int(e[2])});" for i, e in enumerate(exps))
    ex_array = ", ".join(f"EX{i}" for i in range(T))
    data = [float(v) for v in coeffs]
    code = f"""{exp_lines}
float {fname}(vec3 p) {{
    vec3 d = p - vec3({c[0]:.10g},{c[1]:.10g},{c[2]:.10g});
    vec3 u = vec3(dot(d, vec3({V[0,0]:.10g},{V[1,0]:.10g},{V[2,0]:.10g})) / {sc[0]:.10g},
                  dot(d, vec3({V[0,1]:.10g},{V[1,1]:.10g},{V[2,1]:.10g})) / {sc[1]:.10g},
                  dot(d, vec3({V[0,2]:.10g},{V[1,2]:.10g},{V[2,2]:.10g})) / {sc[2]:.10g});
    float px[{maxd+1}]; px[0]=1.0; float py[{maxd+1}]; py[0]=1.0; float pz[{maxd+1}]; pz[0]=1.0;
    for (int i = 1; i <= {maxd}; ++i) {{ px[i]=px[i-1]*u.x; py[i]=py[i-1]*u.y; pz[i]=pz[i-1]*u.z; }}
    ivec3 exps[{max(T,1)}] = ivec3[]({ex_array});
    float s = 0.0;
    for (int t = 0; t < {T}; ++t) {{ ivec3 e = exps[t]; s += usir_data[t] * px[e.x] * py[e.y] * pz[e.z]; }}
    return s;
}}
"""
    return code, data


def _emit_region_rbf_field(par: Dict[str, Any], fname: str = "ugr_field") -> Tuple[str, List[float]]:
    C = par["centers"]; w = par["weights"]; aff = par["affine"]; h = par["support"]
    origin = par["origin"]; scale = par["scale"]; n = len(C)
    data = []
    for i in range(n):
        data.extend([float(C[i, 0]), float(C[i, 1]), float(C[i, 2]), float(w[i])])
    data.extend([float(v) for v in aff])
    code = f"""float {fname}(vec3 p) {{
    float s = 0.0; float h = {h:.10g};
    for (int i = 0; i < {n}; ++i) {{
        int b = i * 4;
        vec3 c = vec3(usir_data[b], usir_data[b+1], usir_data[b+2]);
        float q = length(p - c) / h;
        if (q < 1.0) s += pow(1.0 - q, 4.0) * (4.0 * q + 1.0) * usir_data[b+3];
    }}
    vec3 d = (p - vec3({origin[0]:.10g},{origin[1]:.10g},{origin[2]:.10g})) / {scale:.10g};
    int ab = {4 * n};
    s += usir_data[ab] + usir_data[ab+1]*d.x + usir_data[ab+2]*d.y + usir_data[ab+3]*d.z;
    return s;
}}
"""
    return code, data


def _measure_region_candidate_gpu(cand, query_pts: np.ndarray, tag: str, iters: int = 3, warmup: int = 1) -> Dict[str, Any]:
    kind = cand.kind
    if kind == "primitive":
        uid = 0
        pval = "p"
        prim = _emit_primitive_value(cand.model.op, cand.model.params, "p", "ugr_field", 0)
        # _emit_primitive_value emits a statement, wrap into function
        body = prim.replace("    float ugr_field =", "    return ")
        # ensure return statement
        if "return" not in body:
            line = prim.strip().replace("float ugr_field =", "return ")
            body = "    " + line
        code = f"float ugr_field(vec3 p) {{\n{body}\n}}\n"
        data: List[float] = []
        expected = cand.model.field(query_pts)
        is_patch = False
    elif kind == "local_implicit":
        code, data = _emit_region_poly_field(cand.model)
        expected = im._local_poly_field(cand.model, query_pts) if hasattr(im, "_local_poly_field") else None
        # _local_poly_field lives in decomposition; avoid cyclic import by computing inline
        if expected is None:
            from decomposition import _local_poly_field
            expected = _local_poly_field(cand.model, query_pts)
        is_patch = False
    elif kind == "local_rbf":
        code, data = _emit_region_rbf_field(cand.model)
        from decomposition import _local_rbf_field
        expected = _local_rbf_field(cand.model, query_pts)
        is_patch = False
    elif kind == "bezier_patch":
        ctrl = cand.model.ctrl; deg = cand.model.degree; flip = cand.model.flip
        nctrl = (deg + 1) ** 2
        dlist = [1.0, float(deg)] + [float(v) for v in ctrl.reshape(-1)] + [float(flip)]
        dpath = _wdata(f"adapt_patch_{tag}.data", dlist)
        comp = ub.compile_glsl_source(PATCH_EVAL_SHADER, ub.profile_of("vulkan_glsl"), tag=f"adapt_patch_{tag}")
        if not comp.get("valid"):
            return {"kind": kind, "ok": False, "reason": comp.get("reason")}
        ng = 8; ts = np.linspace(0, 1, ng); U, V = np.meshgrid(ts, ts, indexing="ij")
        uv = np.stack([U.ravel(), V.ravel()], axis=1)[:64]
        inp = np.column_stack([uv[:, 0], uv[:, 1], np.zeros(len(uv))])
        pos, _, _ = cand.model.model.patch_eval(np.zeros(len(uv), dtype=np.int64), uv[:, 0], uv[:, 1])
        exp = pos @ np.array([1.0, 2.718281828, 3.141592653589793])
        ev = ub.run_gpu_eval(comp["spv_path"], inp, iters=iters, warmup=warmup, tmp_tag=f"adapt_{tag}", data_path=dpath)
        if not ev.get("ok"):
            return {"kind": kind, "ok": False, "reason": ev.get("reason")}
        diff = np.abs(ev["values"] - exp)
        return {"kind": kind, "ok": True, "gpu_ns_per_item": ev.get("gpu_ns_per_item"),
                "gpu_ms_median": ev.get("gpu_ms_median"), "items": int(len(inp)),
                "cpu_gpu_max_abs_diff": float(np.max(diff)), "precision_note": "patch uv parameter query"}
    else:
        return {"kind": kind, "ok": False, "reason": "unsupported region candidate kind"}
    # compile field shader
    src = _wrap_field_shader(code, 1.0)
    comp = ub.compile_glsl_source(src, ub.profile_of("vulkan_glsl"), tag=f"adapt_{tag}")
    if not comp.get("valid"):
        return {"kind": kind, "ok": False, "reason": comp.get("reason")}
    data_path = _wdata(f"adapt_{tag}.data", data) if data else None
    ev = ub.run_gpu_eval(comp["spv_path"], query_pts, iters=iters, warmup=warmup, tmp_tag=f"adapt_{tag}", data_path=data_path)
    if not ev.get("ok"):
        return {"kind": kind, "ok": False, "reason": ev.get("reason")}
    expected = np.asarray(expected, dtype=np.float64)
    diff = np.abs(ev["values"] - expected) if len(expected) == len(ev["values"]) else np.array([np.nan])
    return {"kind": kind, "ok": True, "gpu_ns_per_item": ev.get("gpu_ns_per_item"),
            "gpu_ms_median": ev.get("gpu_ms_median"), "items": int(len(query_pts)),
            "cpu_gpu_max_abs_diff": float(np.nanmax(diff)) if len(diff) else None,
            "spv_instructions": comp.get("spirv_stats", {}).get("instructions")}


def measure_adaptive_gpu(model: Any, split: Dict[str, Any], iters: int = 3, warmup: int = 1) -> Dict[str, Any]:
    P = np.asarray(split["test"]["surface_P"], dtype=np.float64)
    lab = model._assign(P)
    per_region = []
    total_points = 0
    weighted_ns = 0.0
    any_ok = False
    for r in model.regions:
        m = lab == r["region_id"]
        pts = P[m]
        if len(pts) == 0:
            # deterministic fallback samples inside region bbox
            bmin = np.asarray(r["bbox_min"]); bmax = np.asarray(r["bbox_max"])
            rng = np.random.default_rng(1000 + r["region_id"])
            pts = rng.uniform(bmin, bmax, size=(16, 3))
        pts = pts[:32]
        tag = f"{model.shape_name}_{r['region_id']}_{r['selected_kind']}"
        res = _measure_region_candidate_gpu(r["selected"], pts, tag, iters=iters, warmup=warmup)
        res["region_id"] = r["region_id"]; res["selected_kind"] = r["selected_kind"]
        res["query_points"] = int(len(pts))
        if res.get("ok") and res.get("gpu_ns_per_item") is not None:
            any_ok = True
            weighted_ns += float(res["gpu_ns_per_item"]) * len(pts)
            total_points += len(pts)
        per_region.append(res)
    return {
        "family": model.family, "variant": model.variant, "shape": model.shape_name,
        "method": "composite of actual per-region Vulkan evaluation kernels weighted by region query share (mixed representation; no single fused dispatch)",
        "regions": len(model.regions), "per_region": per_region,
        "composite_gpu_ns_per_point": (weighted_ns / total_points) if total_points else None,
        "total_query_points": int(total_points), "any_kernel_ok": bool(any_ok),
    }
