#!/usr/bin/env python3
"""GLSL emission and actual Vulkan/SPIR-V execution of procedural programs.

Each ProcProgram is compiled to GLSL node functions (fully unrolled on the
typed program DAG), assembled into an evaluation compute shader and a
sphere-tracing render compute shader, compiled with glslc/spirv-val and executed
on the local Vulkan device via the repository's existing runner.  CPU/GPU
agreement is measured on field evaluation and ray-marched hit masks/depth.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(HERE), str(ROOT / "tools" / "report_prototypes" / "structure"),
           str(ROOT / "tools" / "report_prototypes" / "compiler"),
           str(ROOT / "tools" / "report_prototypes" / "universal_geometry"),
           str(ROOT / "tools" / "report_prototypes" / "universal_compiler")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pd_grammar as pg
import sdf_grammar as sg
import universal_backends as ub
import gpu as ug_gpu

GPU_TMP = Path("/tmp/opencode/pd_gpu"); GPU_TMP.mkdir(parents=True, exist_ok=True)
DOMAIN_HALF = 0.62

HEADER = """#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer InBuf { vec4 points[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBuf { float values[]; };
layout(std430, set = 0, binding = 2) readonly buffer DataBuf { float usir_data[]; };
layout(push_constant) uniform PC { uint count; uint width; uint height; uint mode; } pc;
"""

HELPERS = """
float pd_ipow(float x, int n) {
    float r = 1.0;
    for (int k = 0; k < n; ++k) r *= x;
    return r;
}
float pd_smin(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / max(k, 1e-9), 0.0, 1.0);
    return b + h * (a - b) - max(k, 1e-9) * h * (1.0 - h);
}
float pd_smax(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (a - b) / max(k, 1e-9), 0.0, 1.0);
    return a + h * (b - a) + max(k, 1e-9) * h * (1.0 - h);
}
"""


def _f(x: float) -> str:
    return f"{float(x):.9g}" if abs(float(x)) > 1e-12 else "0.0"


def _vec3(v: Sequence[float]) -> str:
    return f"vec3({_f(v[0])},{_f(v[1])},{_f(v[2])})"


def _rotate_q_expr(qvec: str, qmat: List[List[float]]) -> str:
    # q_local = qvec @ R(q), where qmat[i][j] = R_ij (row-major)
    rows = []
    for j in range(3):
        col = f"vec3({_f(qmat[0][j])},{_f(qmat[1][j])},{_f(qmat[2][j])})"
        rows.append(f"dot({qvec}, {col})")
    return f"vec3({rows[0]}, {rows[1]}, {rows[2]})"


def _primitive_body(op: str, p: Sequence[float]) -> str:
    if op == "plane":
        n = np.asarray(p[:3], dtype=float); n = n / max(float(np.linalg.norm(n)), 1e-12)
        return f"return dot(p, {_vec3(n)}) - {_f(p[3])};"
    if op == "sphere":
        c = p[:3]; r = p[3]
        return f"return length(p - {_vec3(c)}) - {_f(r)};"
    if op == "gyroid":
        kf = max(float(p[0]), 1e-9); th = float(p[1])
        return (f"vec3 q = p * {_f(kf)}; return (sin(q.x)*cos(q.y)+sin(q.y)*cos(q.z)+sin(q.z)*cos(q.x)-{_f(th)})/{_f(kf)};")
    if op == "circle2d":
        return f"return length(p.xy - vec2({_f(p[0])},{_f(p[1])})) - {_f(p[2])};"
    if op == "box2d":
        cx, cy, hx, hy = p[:4]
        return (f"vec2 q = abs(p.xy - vec2({_f(cx)},{_f(cy)})) - vec2({_f(hx)},{_f(hy)}); "
                f"return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0);")
    if op == "rounded_box2d":
        cx, cy, hx, hy, rd = p[:5]
        bx, by = max(hx - rd, 1e-6), max(hy - rd, 1e-6)
        return (f"vec2 q = abs(p.xy - vec2({_f(cx)},{_f(cy)})) - vec2({_f(bx)},{_f(by)}); "
                f"return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - {_f(rd)};")
    c = p[:3]; q = p[3:7]; R = sg.quat_to_matrix(q); tail = p[7:]
    lines = [f"vec3 d = p - {_vec3(c)};",
             f"vec3 q = {_rotate_q_expr('d', R)};"]
    if op == "ellipsoid":
        r = np.maximum(np.asarray(tail), 1e-6)
        lines.append(f"vec3 r = {_vec3(r)};")
        lines.append("vec3 a = q / r; float k0 = length(a); vec3 b = q / (r*r); float k1 = length(b);")
        lines.append("return k0 * (k0 - 1.0) / max(k1, 1e-9);")
    elif op in ("box", "rounded_box"):
        b = np.asarray(tail[:3], dtype=float)
        if op == "rounded_box":
            rr = min(float(tail[3]), 0.999 * float(np.min(b)))
            b = b - rr
            lines.append(f"vec3 qa = abs(q) - {_vec3(b)}; return length(max(qa, vec3(0.0))) + min(max(qa.x, max(qa.y, qa.z)), 0.0) - {_f(rr)};")
        else:
            lines.append(f"vec3 qa = abs(q) - {_vec3(b)}; return length(max(qa, vec3(0.0))) + min(max(qa.x, max(qa.y, qa.z)), 0.0);")
    elif op == "capsule":
        h, r = float(tail[0]), float(tail[1])
        lines.append(f"float cy = clamp(q.y, {_f(-h)}, {_f(h)}); vec3 diff = q - vec3(0.0, cy, 0.0); return length(diff) - {_f(r)};")
    elif op == "cylinder":
        h, r = float(tail[0]), float(tail[1])
        lines.append(f"float rad = length(q.xz); float dx = rad - {_f(r)}; float dy = abs(q.y) - {_f(h)};")
        lines.append("vec2 outv = max(vec2(dx, dy), vec2(0.0)); return min(max(dx, dy), 0.0) + length(outv);")
    elif op == "cone":
        h, r1, r2 = float(tail[0]), float(tail[1]), float(tail[2])
        lines.append(f"float t = (q.y + {_f(h)}) / {_f(2.0*h)}; float ry = {_f(r1)} + {_f(r2-r1)} * t;")
        lines.append(f"float side = length(q.xz) - ry; float cap = abs(q.y) - {_f(h)}; return max(side, cap);")
    elif op == "torus":
        Rmaj, r = float(tail[0]), float(tail[1])
        lines.append(f"float tx = length(q.xz) - {_f(Rmaj)}; float ty = q.y; return length(vec2(tx, ty)) - {_f(r)};")
    else:
        raise ValueError(f"unsupported primitive {op}")
    return " ".join(lines)


def _node_functions(prog: pg.ProcProgram, prefix: str) -> Tuple[Dict[int, str], str]:
    """Emit GLSL functions for all nodes reachable from prog.root."""
    reachable = set()
    def mark(i):
        if i in reachable:
            return
        reachable.add(i)
        for c in prog.nodes[i].children:
            mark(c)
    mark(prog.root)
    names = {i: f"{prefix}n{i}" for i in reachable}
    funcs = []

    def def_name(di: int) -> str:
        return f"{prefix}d{di}_field"

    # definitions of this program
    for di, d in enumerate(prog.definitions):
        sub_funcs, _ = _node_functions(d, f"{prefix}d{di}_")
        funcs.extend(sub_funcs)
        funcs.append(f"float {prefix}d{di}_field(vec3 p) {{ return {prefix}d{di}_n{d.root}(p); }}")

    for i in sorted(reachable):
        nd = prog.nodes[i]
        k, op, ch, p = nd.kind, nd.op, nd.children, nd.params
        c = [names[x] for x in ch]
        name = names[i]
        body = ""
        if k == "const":
            body = f"return {_f(p[0])};"
        elif k == "primitive":
            body = _primitive_body(op, p)
        elif k == "combine":
            if op == "union":
                body = f"return min({c[0]}(p), {c[1]}(p));"
            elif op == "intersect":
                body = f"return max({c[0]}(p), {c[1]}(p));"
            elif op == "subtract":
                body = f"return max({c[0]}(p), -{c[1]}(p));"
            elif op == "add":
                body = f"return {c[0]}(p) + {c[1]}(p);"
            elif op == "smooth_union":
                body = f"return pd_smin({c[0]}(p), {c[1]}(p), {_f(p[0])});"
            elif op == "smooth_intersect":
                body = f"return pd_smax({c[0]}(p), {c[1]}(p), {_f(p[0])});"
            elif op == "smooth_subtract":
                body = (f"float a = {c[0]}(p); float b = -{c[1]}(p); float kk = {_f(p[0])}; "
                        f"float h = clamp(0.5 + 0.5*(a-b)/max(kk,1e-9), 0.0, 1.0); "
                        f"return a + h*(b-a) + max(kk,1e-9)*h*(1.0-h);")
            elif op == "offset":
                body = f"return {c[0]}(p) - {_f(p[0])};"
            elif op == "shell":
                body = f"return abs({c[0]}(p)) - {_f(p[0])};"
            elif op == "extrude":
                h = float(p[0]); axis = int(round(p[1]))
                if axis == 2:
                    body = f"return max({c[0]}(p), abs(p.z) - {_f(h)});"
                elif axis == 0:
                    body = f"return max({c[0]}(vec3(p.y, p.z, p.x)), abs(p.x) - {_f(h)});"
                else:
                    body = f"return max({c[0]}(vec3(p.z, p.x, p.y)), abs(p.y) - {_f(h)});"
            elif op == "revolution":
                body = f"vec3 q = vec3(length(p.xz), p.y, 0.0); return {c[0]}(q);"
            elif op == "sweep":
                a0 = np.asarray(p[:3]); b0 = np.asarray(p[3:6]); ba = b0 - a0
                L2 = max(float(ba @ ba), 1e-12); dirv = ba / max(math.sqrt(L2), 1e-12)
                ref = np.array([0.0, 0.0, 1.0]) if abs(dirv[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
                u = np.cross(dirv, ref); u /= max(float(np.linalg.norm(u)), 1e-12); v = np.cross(dirv, u)
                body = (f"vec3 aa = {_vec3(a0)}; vec3 bb = {_vec3(ba)}; float tt = clamp(dot(p-aa, bb)/{_f(L2)}, 0.0, 1.0); "
                        f"vec3 diff = p - (aa + tt*bb); vec3 q = vec3(dot(diff, {_vec3(u)}), dot(diff, {_vec3(v)}), 0.0); "
                        f"return {c[0]}(q);")
        elif k == "transform":
            if op == "translate":
                body = f"return {c[0]}(p - {_vec3(p[:3])});"
            elif op == "rotate":
                R = sg.quat_to_matrix(p)
                body = f"return {c[0]}({_rotate_q_expr('p', R)});"
            elif op == "scale_uniform":
                s = float(p[0])
                body = f"return {_f(s)} * {c[0]}(p / {_f(s)});"
            elif op == "scale_anisotropic":
                s = np.asarray(p, dtype=float); smin = float(np.min(s))
                body = f"return {_f(smin)} * {c[0]}(p / {_vec3(s)});"
            elif op in ("reflect", "symmetry_fold"):
                n = np.asarray(p[:3], dtype=float); n = n / max(float(np.linalg.norm(n)), 1e-12); off = float(p[3])
                if op == "reflect":
                    body = (f"vec3 n = {_vec3(n)}; float d = dot(p, n) - {_f(off)}; "
                            f"return {c[0]}(p - 2.0*d*n);")
                else:
                    body = (f"vec3 n = {_vec3(n)}; float d = dot(p, n) - {_f(off)}; vec3 q = p - 2.0*d*n; "
                            f"return min({c[0]}(p), {c[0]}(q));")
            elif op == "shear":
                xy, xz, yz = p
                body = (f"vec3 q = vec3(p.x - {_f(xy)}*p.y - {_f(xz)}*p.z, p.y - {_f(yz)}*p.z, p.z); "
                        f"return {c[0]}(q);")
            elif op == "repeat_translate":
                per = p[:3]; nx, ny, nz = [int(round(v)) for v in p[3:6]]
                body = ("float best = 1e9;")
                for ix in range(nx):
                    for iy in range(ny):
                        for iz in range(nz):
                            off = [(ix - (nx - 1) / 2.0) * per[0],
                                   (iy - (ny - 1) / 2.0) * per[1],
                                   (iz - (nz - 1) / 2.0) * per[2]]
                            body += f" best = min(best, {c[0]}(p - {_vec3(off)}));"
                body += " return best;"
            elif op == "repeat_radial":
                cnt = int(round(p[0])); phase = float(p[1])
                body = "float best = 1e9;"
                for kk in range(cnt):
                    ang = phase + 2.0 * math.pi * kk / cnt
                    cc, ss = math.cos(-ang), math.sin(-ang)
                    body += (f" best = min(best, {c[0]}(vec3({_f(cc)}*p.x - {_f(ss)}*p.z, p.y, "
                             f"{_f(ss)}*p.x + {_f(cc)}*p.z)));")
                body += " return best;"
            elif op == "warp":
                amp = list(p[:3]); kind = int(round(p[3])); freq = float(p[4]); phase = float(p[5])
                if kind == 0:
                    body = (f"vec3 disp = {_vec3(amp)} * sin({_f(freq)} * (p.x+p.y+p.z) + {_f(phase)}); "
                            f"return {c[0]}(p - disp);")
                elif kind == 1:
                    body = (f"float r = max(length(p), 1e-6); vec3 disp = {_vec3(amp)} * sin({_f(freq)}*r + {_f(phase)}) / r * p; "
                            f"return {c[0]}(p + disp);")
                else:
                    body = (f"float ang = {_f(amp[0])} * sin({_f(freq)}*p.y + {_f(phase)}); "
                            f"float cc = cos(-ang); float ss = sin(-ang); "
                            f"return {c[0]}(vec3(cc*p.x - ss*p.z, p.y, ss*p.x + cc*p.z));")
        elif k == "math":
            if op == "poly":
                n = int(round(p[0])); terms = []
                for ti in range(n):
                    ex, ey, ez, coef = p[1 + 4 * ti:1 + 4 * ti + 4]
                    exi, eyi, ezi = int(round(ex)), int(round(ey)), int(round(ez))
                    fac = [f"pd_ipow(p.x,{exi})"] if exi else []
                    if eyi: fac.append(f"pd_ipow(p.y,{eyi})")
                    if ezi: fac.append(f"pd_ipow(p.z,{ezi})")
                    prod = "*".join(fac) if fac else "1.0"
                    terms.append(f"({_f(coef)})*({prod})")
                body = "return " + (" + ".join(terms) if terms else "0.0") + ";"
            elif op == "rational":
                body = f"float b = {c[1]}(p); return {c[0]}(p) / (abs(b) < 1e-4 ? (b >= 0.0 ? 1e-4 : -1e-4) : b);"
            elif op == "fourier":
                n = int(round(p[0])); terms = [_f(p[1])]
                for i in range(n):
                    amp, kx, ky, kz, ph = p[2 + 5 * i:2 + 5 * i + 5]
                    terms.append(f"({_f(amp)})*cos(3.141592653589793*({_f(kx)}*p.x + {_f(ky)}*p.y + {_f(kz)}*p.z) + {_f(ph)})")
                body = "return " + " + ".join(terms) + ";"
            elif op == "rbf":
                n = int(round(p[0])); terms = [_f(p[1])]
                for i in range(n):
                    cx, cy, cz, w, sup = p[2 + 5 * i:2 + 5 * i + 5]
                    terms.append(f"({_f(w)}) * (pow(max(1.0 - length(p - {_vec3([cx,cy,cz])}) / max({_f(sup)},1e-6), 0.0), 4.0) * "
                                 f"(4.0*min(length(p - {_vec3([cx,cy,cz])}) / max({_f(sup)},1e-6), 1.0) + 1.0))")
                body = "return " + " + ".join(terms) + ";"
            elif op == "spline":
                n = int(round(p[0])); rs = [p[1 + 2 * i] for i in range(n)]; vs = [p[2 + 2 * i] for i in range(n)]
                lines = [f"float x = length(p); float y = {_f(vs[0])};"]
                for i in range(1, n):
                    lines.append(f"y = mix(y, {_f(vs[i])}, clamp((x - {_f(rs[i-1])}) / max({_f(rs[i]-rs[i-1])}, 1e-9), 0.0, 1.0));")
                lines.append("return y;")
                body = " ".join(lines)
            elif op == "piecewise":
                n = int(round(p[0])); xs = [p[1 + 2 * i] for i in range(n)]; ys = [p[2 + 2 * i] for i in range(n)]
                lines = [f"float x = {c[0]}(p); float y = {_f(ys[0])};"]
                for i in range(1, n):
                    lines.append(f"y = mix(y, {_f(ys[i])}, clamp((x - {_f(xs[i-1])}) / max({_f(xs[i]-xs[i-1])}, 1e-9), 0.0, 1.0));")
                lines.append("return y;")
                body = " ".join(lines)
            elif op in ("sin", "cos", "exp", "log", "abs", "negate"):
                expr = f"{c[0]}(p)"
                if op == "sin": body = f"return sin({expr});"
                elif op == "cos": body = f"return cos({expr});"
                elif op == "exp": body = f"return exp(clamp({expr}, -20.0, 20.0));"
                elif op == "log": body = f"return log(max(abs({expr}), 1e-6));"
                elif op == "abs": body = f"return abs({expr});"
                else: body = f"return -({expr});"
            elif op == "scale":
                body = f"return {_f(p[0])} * {c[0]}(p);"
            elif op == "add_const":
                body = f"return {c[0]}(p) + {_f(p[0])};"
        elif k == "structural":
            if op == "instance":
                di = int(round(p[0])); t = p[1:4]; q = p[4:8]; s = float(p[8])
                R = sg.quat_to_matrix(q)
                body = (f"vec3 d = (p - {_vec3(t)}) / {_f(s)}; vec3 q = {_rotate_q_expr('d', R)}; "
                        f"return {_f(s)} * {def_name(di)}(q);")
            elif op == "recursive_grid":
                depth = int(round(p[0])); scale = float(p[1]); spacing = float(p[2])
                # bounded unrolled recursion
                expr = f"{c[0]}(p)"
                for dlev in range(1, depth + 1):
                    offset = spacing * (scale ** (dlev - 1))
                    expr = (f"pd_smin({expr}, {_f(scale)} * {c[0]}((p - vec3({_f(offset)},0.0,0.0)) / {_f(scale ** dlev)}), 1e9)")
                # exact recursion min over scaled copies; use explicit recursive helper
                lines = [f"float r = {c[0]}(p);"]
                # build nested expression F_d(p) = min(child(p), scale*F_{d-1}((p-offset)/scale))
                def rec_expr(qexpr: str, d: int) -> str:
                    base = f"{c[0]}({qexpr})"
                    if d <= 0:
                        return base
                    off = spacing * (scale ** (d - 1))
                    sub = f"(({qexpr}) - vec3({_f(off)},0.0,0.0)) / {_f(scale)}"
                    return f"min({base}, {_f(scale)} * {rec_expr(sub, d - 1)})"
                body = f"return {rec_expr('p', depth)};"
            elif op == "local_residual":
                center = p[:3]; h = p[3:6]; blend = max(float(p[6]), 1e-6); cf = p[7:17]
                lines = [f"float base = {c[0]}(p);",
                         f"vec3 U = (p - {_vec3(center)}) / {_vec3(h)};",
                         f"vec3 ex = max(abs(U) - vec3(1.0), vec3(0.0)) / {_f(blend)};",
                         "float w = pow(clamp(1.0-ex.x,0.0,1.0),2.0)*pow(clamp(1.0-ex.y,0.0,1.0),2.0)*pow(clamp(1.0-ex.z,0.0,1.0),2.0);",
                         f"float poly = {_f(cf[0])} + {_f(cf[1])}*U.x + {_f(cf[2])}*U.y + {_f(cf[3])}*U.z + "
                         f"{_f(cf[4])}*U.x*U.x + {_f(cf[5])}*U.y*U.y + {_f(cf[6])}*U.z*U.z + "
                         f"{_f(cf[7])}*U.x*U.y + {_f(cf[8])}*U.x*U.z + {_f(cf[9])}*U.y*U.z;",
                         "return base + w * poly;"]
                body = " ".join(lines)
        if not body:
            raise ValueError(f"GLSL emission unsupported node {k}/{op}")
        funcs.append(f"float {name}(vec3 p) {{ {body} }}")
    return funcs, names


def emit_field_code(prog: pg.ProcProgram) -> str:
    funcs, names = _node_functions(prog, "pd_")
    return "\n".join(funcs) + f"\nfloat pd_field(vec3 p) {{ return {names[prog.root]}(p); }}\n"


def build_shaders(prog: pg.ProcProgram) -> Dict[str, str]:
    field = emit_field_code(prog)
    eval_main = """
void main() {
    uint pid = gl_GlobalInvocationID.x;
    if (pid >= pc.count) return;
    values[pid] = pd_field(points[pid].xyz);
}
"""
    march_main = """
float pd_trace(vec3 ro, vec3 rd) {
    float t = 0.02;
    for (int i = 0; i < 120; ++i) {
        if (t > 4.0) break;
        vec3 p = ro + rd * t;
        float f = pd_field(p);
        if (!(f == f)) break;
        if (abs(f) < 0.002) return t;
        t += max(abs(f) * 0.8, 0.0015);
    }
    return -1.0;
}
void main() {
    uint pixid = gl_GlobalInvocationID.x;
    uint npix = pc.width * pc.height;
    if (pixid >= npix) return;
    float px = float(pixid % pc.width);
    float py = float(pixid / pc.width);
    float aspect = float(pc.width) / float(pc.height);
    vec2 uv = (vec2(px, py) + 0.5) / vec2(float(pc.width), float(pc.height)) * 2.0 - 1.0;
    uv.x *= aspect;
    vec3 ro = vec3(0.0, 0.0, 2.4);
    vec3 fwd = normalize(-ro);
    vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, fwd);
    vec3 rd = normalize(fwd + 0.75 * uv.x * right + 0.75 * uv.y * up);
    values[pixid] = pd_trace(ro, rd);
}
"""
    return {"eval_source": HEADER + HELPERS + field + eval_main,
            "march_source": HEADER + HELPERS + field + march_main,
            "field_source": field}


def cpu_march(field_fn, width: int = 96, height: int = 72) -> np.ndarray:
    w, h = int(width), int(height)
    X, Y = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float), indexing="xy")
    px = ((X.ravel() + 0.5) / w * 2.0 - 1.0) * (w / h)
    py = (Y.ravel() + 0.5) / h * 2.0 - 1.0
    ro = np.array([0.0, 0.0, 2.4])
    fwd = np.array([0.0, 0.0, -1.0]); right = np.array([1.0, 0.0, 0.0]); up = np.array([0.0, 1.0, 0.0])
    rd = fwd[None, :] + 0.75 * px[:, None] * right[None, :] + 0.75 * py[:, None] * up[None, :]
    rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
    t = np.full(len(px), 0.02, dtype=np.float64)
    hit = np.full(len(px), -1.0, dtype=np.float64)
    alive = np.ones(len(px), dtype=bool)
    for _ in range(120):
        idx = np.nonzero(alive & (t <= 4.0))[0]
        if len(idx) == 0:
            break
        P = ro[None, :] + rd[idx] * t[idx, None]
        f = np.asarray(field_fn(P), dtype=np.float64).reshape(-1)
        finite = np.isfinite(f)
        alive[idx[~finite]] = False
        hitm = finite & (np.abs(f) < 0.002)
        hit[idx[hitm]] = t[idx[hitm]]
        alive[idx[hitm]] = False
        move = finite & ~hitm
        t[idx[move]] += np.maximum(np.abs(f[move]) * 0.8, 0.0015)
        alive[idx[move & (t[idx] > 4.0)]] = False
    return hit.reshape(h, w)


def _compile(src: str, tag: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    h = hashlib.sha256(src.encode()).hexdigest()[:10]
    comp = ub.compile_glsl_source(src, ub.profile_of("vulkan_glsl"), tag=f"pd_{tag}_{h}")
    comp["wall_sec"] = time.perf_counter() - t0
    return comp


def _write_data(tag: str) -> str:
    p = GPU_TMP / f"{tag}_data.bin"
    p.write_bytes(np.zeros(4, dtype="<f4").tobytes())
    return str(p)


def measure_program_gpu(prog: pg.ProcProgram, shape_name: str, width: int = 96,
                        height: int = 72, iters: int = 3, warmup: int = 1,
                        include_radv: bool = True, include_render: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    shaders = build_shaders(prog)
    eval_comp = _compile(shaders["eval_source"], f"{shape_name}_eval")
    out: Dict[str, Any] = {
        "shape": shape_name,
        "field_source_bytes": len(shaders["field_source"].encode()),
        "eval": {"ok": False, "source_bytes": eval_comp.get("source_bytes"),
                 "compile_ms": eval_comp.get("compile_ms"),
                 "spv_bytes": eval_comp.get("spv_bytes"), "valid": bool(eval_comp.get("valid")),
                 "spirv_stats": eval_comp.get("spirv_stats", {})},
        "march": {"ok": False, "valid": False, "include_render": bool(include_render)},
    }
    if not eval_comp.get("valid"):
        out["error"] = eval_comp.get("reason", "eval shader compile failed")
        out["total_sec"] = time.perf_counter() - t0
        return out
    xs = np.linspace(-0.5, 0.5, 6)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(np.float32)
    data_path = _write_data(hashlib.sha256(shaders["eval_source"].encode()).hexdigest()[:10])
    run = ub.run_gpu_eval(eval_comp["spv_path"], pts, iters=iters, warmup=warmup,
                          tmp_tag=f"pd_{shape_name}_eval", data_path=data_path)
    if run.get("ok"):
        gv = np.asarray(run["values"], dtype=np.float64).reshape(-1)
        cv = prog.evaluate(pts.astype(np.float64))
        diff = np.abs(gv - cv)
        out["eval"].update({
            "ok": True, "gpu_ms_median": run.get("gpu_ms_median"),
            "gpu_ms_min": run.get("gpu_ms_min"), "gpu_ns_per_item": run.get("gpu_ns_per_item"),
            "cpu_gpu_max_abs_diff": float(np.max(diff)),
            "cpu_gpu_mean_abs_diff": float(np.mean(diff)),
            "cpu_gpu_rms_diff": float(np.sqrt(np.mean(diff ** 2))),
            "finite_gpu": bool(np.all(np.isfinite(gv))),
            "n_points": int(len(pts)),
        })
    else:
        out["eval"]["error"] = run.get("reason", "runner failed")
    if include_render:
        march_comp = _compile(shaders["march_source"], f"{shape_name}_march")
        out["march"].update({"source_bytes": march_comp.get("source_bytes"),
                             "compile_ms": march_comp.get("compile_ms"),
                             "spv_bytes": march_comp.get("spv_bytes"),
                             "valid": bool(march_comp.get("valid")),
                             "spirv_stats": march_comp.get("spirv_stats", {})})
        if march_comp.get("valid"):
            mr = ub.run_gpu_march(march_comp["spv_path"], width, height, iters=iters,
                                  warmup=warmup, tmp_tag=f"pd_{shape_name}_march", data_path=data_path)
            if mr.get("ok"):
                gpud = np.asarray(mr["values"], dtype=np.float64)
                cpud = cpu_march(prog.value_fn(), width, height)
                hit_g = gpud >= 0.0; hit_c = cpud >= 0.0
                inter = int(np.sum(hit_g & hit_c)); union = int(np.sum(hit_g | hit_c))
                both = hit_g & hit_c
                depth_err = np.abs(gpud[both] - cpud[both]) if np.any(both) else np.array([0.0])
                out["march"].update({
                    "ok": True, "gpu_ms_median": mr.get("gpu_ms_median"),
                    "gpu_ms_min": mr.get("gpu_ms_min"),
                    "hit_fraction_gpu": float(np.mean(hit_g)),
                    "hit_fraction_cpu": float(np.mean(hit_c)),
                    "hit_mask_iou": float(inter / union) if union else 1.0,
                    "depth_mae": float(np.mean(depth_err)),
                    "depth_max_abs": float(np.max(depth_err)),
                    "depth_images_match_tol_0.01": float(np.mean(np.abs(gpud - cpud) <= 0.01)),
                    "width": int(width), "height": int(height),
                })
                if include_radv:
                    radv = ug_gpu._radv_probe(march_comp["spv_path"], data_path, "march", None,
                                               width=min(width, 32), height=min(height, 24))
                    out["march"]["radv"] = radv
            else:
                out["march"]["error"] = mr.get("reason", "runner failed")
        else:
            out["march"]["error"] = march_comp.get("reason", "march shader compile failed")
    out["total_sec"] = time.perf_counter() - t0
    return out
