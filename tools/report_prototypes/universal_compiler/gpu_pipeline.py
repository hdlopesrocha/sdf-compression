#!/usr/bin/env python3
"""Actual Vulkan/SPIR-V execution for universal mixed-representation objects:
unified dispatch shader vs specialized per-strategy shader pipelines, with
RADV resource statistics, depth/hit-mask agreement and dispatch/divergence
measurements."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UGR = ROOT / "tools" / "report_prototypes" / "universal_geometry"
for p in (str(HERE), str(UGR), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "structure"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import representations as rp
from representations import (
    UniversalRepresentation, AnalyticPrimitive, LocalTaylorField, ImplicitModelAdapter,
    LocalHermiteAdapter, SparseOctreeAdapter, StructuralProgramAdapter, HybridResidualAdapter,
    BezierPatchAdapter, NURBSPatchAdapter, TriangleMeshAdapter, USIRAdapter,
)
from hybrid_scene import UniversalObject, SpatialRegion
from compiler import ExecutionPlanner
import universal_backends as ub
import gpu as ug_gpu

GPU_TMP = Path("/tmp/opencode/ugc_gpu"); GPU_TMP.mkdir(parents=True, exist_ok=True)
DOMAIN_HALF = 0.62

SHADER_HEADER = """#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer InBuf { vec4 points[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBuf { float values[]; };
layout(std430, set = 0, binding = 2) readonly buffer DataBuf { float usir_data[]; };
layout(push_constant) uniform PC { uint count; uint width; uint height; uint mode; } pc;
bool ugc_box_interval(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax, out float t0, out float t1) {
    t0 = 0.0; t1 = 1e9;
    for (int a = 0; a < 3; ++a) {
        float o = ro[a]; float d = rd[a];
        if (abs(d) < 1e-8) {
            if (o < bmin[a] || o > bmax[a]) return false;
        } else {
            float x1 = (bmin[a] - o) / d; float x2 = (bmax[a] - o) / d;
            float lo = min(x1, x2); float hi = max(x1, x2);
            t0 = max(t0, lo); t1 = min(t1, hi);
        }
    }
    return t1 >= t0;
}
float ugc_ipow(float x, float e) {
    float r = 1.0; int n = int(e + 0.5);
    for (int k = 0; k < n; ++k) r *= x;
    return r;
}
bool ugc_ray_tri(vec3 ro, vec3 rd, vec3 a, vec3 b, vec3 c, float tmin, float tmax, out float t) {
    vec3 e1 = b - a; vec3 e2 = c - a; vec3 pv = cross(rd, e2);
    float det = dot(e1, pv);
    if (abs(det) < 1e-10) return false;
    float inv = 1.0 / det; vec3 tv = ro - a;
    float u = dot(tv, pv) * inv;
    if (u < -1e-5 || u > 1.0 + 1e-5) return false;
    vec3 qv = cross(tv, e1);
    float v = dot(rd, qv) * inv;
    if (v < -1e-5 || u + v > 1.0 + 1e-5) return false;
    t = dot(e2, qv) * inv;
    return t > tmin && t < tmax;
}
"""


def _fmt(x: float) -> str:
    return f"{float(x):.9g}"


def _emit_analytic_field(rep: AnalyticPrimitive, fname: str) -> str:
    p = rep.params
    if rep.op == "sphere":
        c = p["center"]; r = float(p["radius"])
        return f"float {fname}(vec3 p){{ return length(p - vec3({_fmt(c[0])},{_fmt(c[1])},{_fmt(c[2])})) - {_fmt(r)}; }}\n"
    if rep.op == "box":
        c = p["center"]; h = p["half"]
        return (f"float {fname}(vec3 p){{ vec3 q = abs(p - vec3({_fmt(c[0])},{_fmt(c[1])},{_fmt(c[2])})) - "
                f"vec3({_fmt(h[0])},{_fmt(h[1])},{_fmt(h[2])}); return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0); }}\n")
    if rep.op == "torus":
        c = p["center"]; R = float(p["major_radius"]); r = float(p["minor_radius"])
        return (f"float {fname}(vec3 p){{ vec3 q = p - vec3({_fmt(c[0])},{_fmt(c[1])},{_fmt(c[2])}); "
                f"float q2 = length(q.xy) - {_fmt(R)}; return length(vec2(q2, q.z)) - {_fmt(r)}; }}\n")
    raise ValueError(rep.op)


def _emit_local_taylor_field(model: LocalTaylorField, fname: str, off: int) -> Tuple[str, List[float]]:
    nc = len(model.ar["centers"]); nx, ny, nz = [int(v) for v in model.meta["config"]["cells"]]
    lo = np.asarray(model.meta["bbox_min"], dtype=np.float64); hi = np.asarray(model.meta["bbox_max"], dtype=np.float64)
    span = np.maximum(hi - lo, 1e-9)
    exps = np.asarray(model.ar["exponents"], dtype=np.int64); terms = len(exps)
    data = [float(nc), float(nx), float(ny), float(nz), float(lo[0]), float(lo[1]), float(lo[2]),
            float(span[0]), float(span[1]), float(span[2]), float(terms)]
    for t in range(terms):
        data.extend([float(exps[t, 0]), float(exps[t, 1]), float(exps[t, 2])])
    eoff = off + 11
    coff = eoff + 3 * terms
    for i in range(nc):
        c = model.ar["centers"][i]; h = model.ar["halves"][i]
        data.extend([float(c[0]), float(c[1]), float(c[2])])
    hoff = off + 11 + 3 * terms + 3 * nc
    for i in range(nc):
        h = model.ar["halves"][i]
        data.extend([float(h[0]), float(h[1]), float(h[2])])
    koff = hoff + 3 * nc
    data.extend([float(v) for v in model.ar["coeffs"].reshape(-1)])
    code = f"""
float {fname}(vec3 p) {{
    int nc = int(usir_data[{off}]); int nx = int(usir_data[{off+1}]); int ny = int(usir_data[{off+2}]); int nz = int(usir_data[{off+3}]);
    vec3 lo = vec3(usir_data[{off+4}], usir_data[{off+5}], usir_data[{off+6}]);
    vec3 span = vec3(usir_data[{off+7}], usir_data[{off+8}], usir_data[{off+9}]);
    int T = int(usir_data[{off+10}]);
    vec3 rel = clamp((p - lo) / max(span, vec3(1e-7)), 0.0, 0.999999);
    ivec3 idx = ivec3(floor(rel * vec3(float(nx), float(ny), float(nz))));
    idx = clamp(idx, ivec3(0), ivec3(nx-1, ny-1, nz-1));
    int ci = (idx.x * ny + idx.y) * nz + idx.z;
    int cb = {off+11} + 3 * T + ci * 3;
    vec3 c = vec3(usir_data[cb], usir_data[cb+1], usir_data[cb+2]);
    int hb = {hoff} + ci * 3;
    vec3 h = max(vec3(usir_data[hb], usir_data[hb+1], usir_data[hb+2]), vec3(1e-8));
    vec3 u = (p - c) / h;
    float s = 0.0;
    for (int t = 0; t < T; ++t) {{
        int eb = {eoff} + t * 3;
        float ex = usir_data[eb]; float ey = usir_data[eb+1]; float ez = usir_data[eb+2];
        float b = ugc_ipow(u.x, ex) * ugc_ipow(u.y, ey) * ugc_ipow(u.z, ez);
        s += usir_data[{koff} + ci * T + t] * b;
    }}
    return s;
}}
"""
    return code, data


def _emit_triangles(rep, off: int, data: List[float]) -> Tuple[str, List[float], int]:
    if isinstance(rep, TriangleMeshAdapter):
        tris = rep.triangles()
    elif hasattr(rep, "tessellate"):
        tris = rep.tessellate()
    else:
        raise ValueError(f"no triangles for {rep.family}")
    tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    data = [float(len(tris))] + [float(x) for x in tris.reshape(-1)]
    return "", data, len(tris)


def _trace_function(region: SpatialRegion, strategy: str, fname: str, step_scale: float,
                    tri_info: Optional[Dict[str, Any]], idx: int) -> str:
    lo, hi = region.bounds()
    bmin = f"vec3({_fmt(lo[0])},{_fmt(lo[1])},{_fmt(lo[2])})"
    bmax = f"vec3({_fmt(hi[0])},{_fmt(hi[1])},{_fmt(hi[2])})"
    fn = f"ugc_trace_{idx}"
    rep = region.representation
    if strategy == "analytic_ray" and isinstance(rep, AnalyticPrimitive) and rep.op == "sphere":
        p = rep.params; c = p["center"]; r = float(p["radius"])
        return f"""
float {fn}(vec3 ro, vec3 rd) {{
    float t0, t1; if (!ugc_box_interval(ro, rd, {bmin}, {bmax}, t0, t1)) return -1.0;
    t0 = max(t0, 1e-4); t1 = min(t1, 4.0);
    vec3 oc = ro - vec3({_fmt(c[0])},{_fmt(c[1])},{_fmt(c[2])});
    float b = dot(oc, rd); float cc = dot(oc, oc) - {_fmt(r*r)};
    float disc = b*b - cc; if (disc < 0.0) return -1.0;
    float sd = sqrt(disc); float ta = -b - sd; float tb = -b + sd;
    float t = (ta >= t0) ? ta : tb;
    if (t < t0 || t > t1) return -1.0;
    return t;
}}
"""
    if strategy == "analytic_ray" and isinstance(rep, AnalyticPrimitive) and rep.op == "box":
        p = rep.params; c = p["center"]; h = p["half"]
        return f"""
float {fn}(vec3 ro, vec3 rd) {{
    float t0, t1; if (!ugc_box_interval(ro, rd, {bmin}, {bmax}, t0, t1)) return -1.0;
    vec3 c = vec3({_fmt(c[0])},{_fmt(c[1])},{_fmt(c[2])});
    vec3 hh = vec3({_fmt(h[0])},{_fmt(h[1])},{_fmt(h[2])});
    float ta, tb; if (!ugc_box_interval(ro, rd, c - hh, c + hh, ta, tb)) return -1.0;
    ta = max(ta, max(t0, 1e-4)); tb = min(tb, min(t1, 4.0));
    if (ta > tb) return -1.0;
    return ta;
}}
"""
    if strategy in ("patch_ray_triangle", "mesh_ray_triangle"):
        nt = int(tri_info["count"]); off = int(tri_info["offset"])
        return f"""
float {fn}(vec3 ro, vec3 rd) {{
    float t0, t1; if (!ugc_box_interval(ro, rd, {bmin}, {bmax}, t0, t1)) return -1.0;
    t0 = max(t0, 1e-4); t1 = min(t1, 4.0);
    float best = 1e9; int nt = {nt}; int off = {off};
    for (int ti = 0; ti < nt; ++ti) {{
        int b = off + 1 + ti * 9;
        vec3 a = vec3(usir_data[b], usir_data[b+1], usir_data[b+2]);
        vec3 bb = vec3(usir_data[b+3], usir_data[b+4], usir_data[b+5]);
        vec3 c = vec3(usir_data[b+6], usir_data[b+7], usir_data[b+8]);
        float t;
        if (ugc_ray_tri(ro, rd, a, bb, c, t0, min(t1, best), t)) best = t;
    }}
    return best < 1e8 ? best : -1.0;
}}
"""
    # field march strategy (generic / structural / conservative)
    ss = step_scale
    if strategy == "field_march_conservative":
        ss *= 0.55
    max_steps = 112 if strategy == "field_march_conservative" else 84
    return f"""
float {fn}(vec3 ro, vec3 rd) {{
    float t0, t1; if (!ugc_box_interval(ro, rd, {bmin}, {bmax}, t0, t1)) return -1.0;
    t0 = max(t0, 1e-4); t1 = min(t1, 4.0);
    if (t1 < t0) return -1.0;
    float t = t0;
    for (int i = 0; i < {max_steps}; ++i) {{
        if (t > t1) break;
        vec3 p = ro + rd * t;
        float f = {fname}(p);
        if (!(f == f)) break;
        if (abs(f) < 0.002) return t;
        t += max(abs(f) * {_fmt(ss)}, 0.0015);
    }}
    return -1.0;
}}
"""


def _strategy_for(region: SpatialRegion, strategies: Dict[str, str]) -> str:
    return strategies.get(region.region_id, "field_march")


def build_shader_source(obj: UniversalObject, strategies: Dict[str, str],
                        region_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Generate GLSL source and float data buffer for selected regions."""
    selected = [r for r in obj.regions if region_ids is None or r.region_id in set(region_ids)]
    field_code = [] ; data: List[float] = []; trace_code = []; tri_meta = {}
    used_fields = {}
    for i, r in enumerate(selected):
        rep = r.representation
        strat = _strategy_for(r, strategies)
        fname = f"ugc_field_{i}"
        emit_field = strat not in ("analytic_ray", "patch_ray_triangle", "mesh_ray_triangle")
        step_scale = 0.8
        if emit_field:
            if isinstance(rep, AnalyticPrimitive):
                fc = _emit_analytic_field(rep, fname); field_code.append(fc)
                step_scale = 0.9
            elif isinstance(rep, LocalTaylorField):
                fc, d = _emit_local_taylor_field(rep, fname, len(data)); data.extend(d); field_code.append(fc)
                step_scale = max(0.08, min(0.85, float(rep._empirical_step_scale())))
            elif isinstance(rep, ImplicitModelAdapter):
                fc, d = ug_gpu.emit_model_field_glsl(rep.model, fname, len(data)); data.extend(d); field_code.append(fc)
                step_scale = max(0.06, min(0.8, float(rep._empirical_step_scale())))
            elif isinstance(rep, LocalHermiteAdapter):
                fc, d = ug_gpu.emit_model_field_glsl(rep.model, fname, len(data)); data.extend(d); field_code.append(fc)
                step_scale = max(0.06, min(0.8, float(rep._empirical_step_scale())))
            elif isinstance(rep, SparseOctreeAdapter):
                fc, d = ug_gpu.emit_model_field_glsl(rep.model, fname, len(data)); data.extend(d); field_code.append(fc)
                step_scale = max(0.03, min(0.5, float(rep._empirical_step_scale())))
            elif isinstance(rep, StructuralProgramAdapter):
                fc, d = ug_gpu.emit_model_field_glsl(rep.model, fname, len(data)); data.extend(d); field_code.append(fc)
                step_scale = max(0.06, min(0.8, float(rep._empirical_step_scale())))
            elif isinstance(rep, HybridResidualAdapter):
                fc, d = ug_gpu.emit_model_field_glsl(rep.model, fname, len(data)); data.extend(d); field_code.append(fc)
                step_scale = max(0.05, min(0.8, float(rep._empirical_step_scale())))
            elif isinstance(rep, USIRAdapter):
                # analytic sphere/CSG USIR modules are not supported by the generic emitter here
                raise NotImplementedError("USIR modules are measured through the dedicated USIR GPU path")
            else:
                raise NotImplementedError(f"GPU emitter for {rep.family}")
        tri_info = None
        if strat in ("patch_ray_triangle", "mesh_ray_triangle"):
            _, d, nt = _emit_triangles(rep, len(data), data)
            tri_info = {"offset": len(data), "count": nt}
            data.extend(d)
            tri_meta[r.region_id] = tri_info
        trace_code.append(_trace_function(r, strat, fname, step_scale, tri_info, i))
    calls = "\n".join(f"    {{ float t = ugc_trace_{i}(ro, rd); if (t > 0.0 && t < best) best = t; }}" for i in range(len(selected)))
    main = f"""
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
    vec3 fwd = normalize(-ro);
    vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, fwd);
    vec3 rd = normalize(fwd + 0.75 * uv.x * right + 0.75 * uv.y * up);
    float best = 1e9;
{calls}
    values[pixid] = best < 1e8 ? best : -1.0;
}}
"""
    src = SHADER_HEADER + "\n".join(field_code) + "\n" + "\n".join(trace_code) + main
    return {"source": src, "data": data, "strategies": {r.region_id: _strategy_for(r, strategies) for r in selected},
            "regions": [r.region_id for r in selected]}


def _write_data(tag: str, data: List[float]) -> Optional[str]:
    if not data:
        return None
    p = GPU_TMP / f"{tag}.data"
    np.asarray(data, dtype=np.float32).tofile(p)
    return str(p)


def _compile_and_run(src: str, data: List[float], width: int, height: int, iters: int,
                     warmup: int, tag: str, include_radv: bool = True,
                     mode: str = "march", points: Optional[np.ndarray] = None) -> Dict[str, Any]:
    h = hashlib.sha256((src + tag[:0]).encode()).hexdigest()[:10]
    spv_tag = f"ugc_{tag}_{h}"
    t0 = time.perf_counter()
    comp = ub.compile_glsl_source(src, ub.profile_of("vulkan_glsl"), tag=spv_tag)
    compile_wall = time.perf_counter() - t0
    if not comp.get("valid"):
        return {"ok": False, "error": comp.get("reason", "shader compile failed"),
                "compile_ms": comp.get("compile_ms"), "source_bytes": len(src)}
    data_path = _write_data(spv_tag, data)
    if mode == "march":
        run = ub.run_gpu_march(comp["spv_path"], width, height, iters=iters, warmup=warmup,
                               tmp_tag=spv_tag + "_run", data_path=data_path)
    else:
        run = ub.run_gpu_eval(comp["spv_path"], points, iters=iters, warmup=warmup,
                              tmp_tag=spv_tag + "_run", data_path=data_path)
    if not run.get("ok"):
        return {"ok": False, "error": run.get("reason", "runner failed"), "compile_ms": comp.get("compile_ms"),
                "source_bytes": len(src), "spv_bytes": comp.get("spv_bytes")}
    radv = ug_gpu._radv_probe(comp["spv_path"], data_path, "march", None, width=min(width, 32), height=min(height, 24)) if include_radv else {"available": False}
    vals = np.asarray(run["values"], dtype=np.float64)
    if mode == "march":
        vals = vals.reshape(int(height), int(width))
    return {
        "ok": True, "tag": spv_tag, "values": vals,
        "gpu_ms_median": run.get("gpu_ms_median"), "gpu_ms_min": run.get("gpu_ms_min"),
        "gpu_ns_per_item": run.get("gpu_ns_per_item"),
        "source_bytes": comp.get("source_bytes"), "spv_bytes": comp.get("spv_bytes"),
        "compile_ms": comp.get("compile_ms"), "compile_wall_sec": compile_wall,
        "spirv_stats": comp.get("spirv_stats", {}), "radv": radv,
        "shader_path": comp["spv_path"], "data_path": data_path,
    }


def camera_rays(width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    px = (np.arange(width)[None, :] + 0.5) / width * 2.0 - 1.0
    py = (np.arange(height)[:, None] + 0.5) / height * 2.0 - 1.0
    X, Y = np.meshgrid(px, py)
    aspect = width / height
    X = X.ravel() * aspect; Y = Y.ravel()
    ro = np.tile(np.array([0.0, 0.0, 2.4]), (width * height, 1))
    fwd = np.array([0.0, 0.0, -1.0]); right = np.array([1.0, 0.0, 0.0]); up = np.array([0.0, 1.0, 0.0])
    rd = fwd[None, :] + 0.75 * X[:, None] * right[None, :] + 0.75 * Y[:, None] * up[None, :]
    rd = rd / np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
    return ro, rd


def divergence_proxy(obj: UniversalObject, width: int, height: int) -> Dict[str, Any]:
    ro, rd = camera_rays(width, height)
    active = np.zeros((height * width, len(obj.regions)), dtype=bool)
    for j, r in enumerate(obj.regions):
        te, tx, valid = rp._ray_box_interval(ro, rd, r.bbox_min, r.bbox_max, 0.0, 4.0)
        active[:, j] = valid
    count = active.sum(axis=1).reshape(height, width)
    return {
        "ray_count": int(width * height),
        "active_regions_mean": float(np.mean(count)),
        "active_regions_max": int(np.max(count)),
        "pixels_single_region_fraction": float(np.mean(count == 1)),
        "pixels_multiple_regions_fraction": float(np.mean(count > 1)),
        "pixels_no_region_fraction": float(np.mean(count == 0)),
        "active_pixel_fraction_per_region": {r.region_id: float(np.mean(active[:, j])) for j, r in enumerate(obj.regions)},
    }


def _hit_consistency(vals_a: np.ndarray, vals_b: np.ndarray) -> Dict[str, Any]:
    a = np.asarray(vals_a, dtype=np.float64); b = np.asarray(vals_b, dtype=np.float64)
    ha = a > 0; hb = b > 0
    inter = int(np.sum(ha & hb)); union = int(np.sum(ha | hb))
    both = ha & hb
    diff = np.abs(a[both] - b[both]) if np.any(both) else np.array([])
    return {
        "hit_mask_iou": float(inter / union) if union else 1.0,
        "hit_mask_agreement_fraction": float(np.mean(ha == hb)),
        "hit_fraction_a": float(np.mean(ha)), "hit_fraction_b": float(np.mean(hb)),
        "common_hits": int(np.sum(both)),
        "depth_max_abs_diff": float(np.max(diff)) if len(diff) else 0.0,
        "depth_mean_abs_diff": float(np.mean(diff)) if len(diff) else 0.0,
    }


def measure_unified_vs_specialized(obj: UniversalObject, strategies: Dict[str, str],
                                   width: int = 96, height: int = 72, iters: int = 3,
                                   warmup: int = 1, include_radv: bool = True) -> Dict[str, Any]:
    """Compile and execute actual Vulkan unified shader vs specialized strategy-group shaders."""
    t0 = time.perf_counter()
    unified_build = build_shader_source(obj, strategies, None)
    unified = _compile_and_run(unified_build["source"], unified_build["data"], width, height,
                               iters, warmup, f"unified_{obj.name}", include_radv=include_radv)
    if not unified.get("ok"):
        return {"ok": False, "stage": "unified", "unified": unified, "error": unified.get("error")}
    # group regions by strategy for specialized pipelines
    groups: Dict[str, List[str]] = {}
    for r in obj.regions:
        st = _strategy_for(r, strategies)
        groups.setdefault(st, []).append(r.region_id)
    spec_results = []
    combined = np.full((int(height), int(width)), -1.0, dtype=np.float64)
    for gi, (st, rids) in enumerate(sorted(groups.items())):
        b = build_shader_source(obj, strategies, rids)
        res = _compile_and_run(b["source"], b["data"], width, height, iters, warmup,
                               f"spec_{obj.name}_{st}_{gi}", include_radv=include_radv)
        res["strategy"] = st; res["regions"] = list(rids)
        spec_results.append(res)
        if res.get("ok"):
            v = res["values"]
            mask = v > 0
            better = mask & ((combined <= 0) | (v < combined))
            combined[better] = v[better]
    spec_ok = all(r.get("ok") for r in spec_results)
    spec_gpu_ms = float(sum(float(r.get("gpu_ms_median") or 0.0) for r in spec_results if r.get("ok")))
    spec_compile_ms = float(sum(float(r.get("compile_ms") or 0.0) for r in spec_results if r.get("ok")))
    spec_spv_bytes = int(sum(int(r.get("spv_bytes") or 0) for r in spec_results if r.get("ok")))
    spec_source_bytes = int(sum(int(r.get("source_bytes") or 0) for r in spec_results if r.get("ok")))
    # Dispatch/wall overhead estimate: time runner invocations of already-compiled SPIR-V
    # (unified one dispatch vs specialized K dispatches), excluding shader compilation.
    t_u0 = time.perf_counter()
    ub.run_gpu_march(unified["shader_path"], width, height, 1, 0,
                     tmp_tag=f"ugc_dispatch_u_{obj.name}", data_path=unified.get("data_path"))
    u_wall_ms = (time.perf_counter() - t_u0) * 1000.0
    t_s0 = time.perf_counter()
    for gi, r in enumerate(spec_results):
        if r.get("ok"):
            ub.run_gpu_march(r["shader_path"], width, height, 1, 0,
                             tmp_tag=f"ugc_dispatch_s_{obj.name}_{gi}", data_path=r.get("data_path"))
    s_wall_ms = (time.perf_counter() - t_s0) * 1000.0
    per_dispatch_overhead_ms = max(0.0, (s_wall_ms - u_wall_ms) / max(len(groups) - 1, 1)) if len(groups) > 1 and u_wall_ms > 0 and s_wall_ms > 0 else None
    result = {
        "ok": True, "object": obj.name, "width": int(width), "height": int(height),
        "iterations": int(iters), "warmup": int(warmup),
        "strategies": dict(strategies), "dispatch_count_unified": 1,
        "dispatch_count_specialized": len(groups),
        "specialized_groups": [{k: v for k, v in r.items() if k not in ("values",)} for r in spec_results],
        "unified": {k: v for k, v in unified.items() if k != "values"},
        "unified_values": unified["values"],
        "specialized_combined_values": combined,
        "specialized_total_gpu_ms": spec_gpu_ms,
        "specialized_total_compile_ms": spec_compile_ms,
        "specialized_total_spv_bytes": spec_spv_bytes,
        "specialized_total_source_bytes": spec_source_bytes,
        "specialized_ok": bool(spec_ok),
        "unified_gpu_ms": float(unified.get("gpu_ms_median") or 0.0),
        "speedup_specialized_vs_unified": float(spec_gpu_ms / unified["gpu_ms_median"]) if unified.get("gpu_ms_median") else None,
        "gpu_ms_saved_by_unified": float(spec_gpu_ms - float(unified.get("gpu_ms_median") or 0.0)),
        "agreement_unified_vs_specialized": _hit_consistency(unified["values"], combined) if spec_ok else None,
        "divergence_proxy": divergence_proxy(obj, width, height),
        "dispatch_probe_unified_wall_ms": float(u_wall_ms),
        "dispatch_probe_specialized_wall_ms": float(s_wall_ms),
        "estimated_process_dispatch_overhead_ms": per_dispatch_overhead_ms,
        "dispatch_overhead_note": "per-dispatch overhead measured as wall-time difference between multi-invocation specialized runner and single unified runner, including research-runner process/launch overhead",
        "measure_wall_sec": time.perf_counter() - t0,
    }
    return result


def measure_unified_strategy_variant(obj: UniversalObject, strategies: Dict[str, str],
                                     tag: str, width: int = 96, height: int = 72,
                                     iters: int = 3, warmup: int = 1, include_radv: bool = True,
                                     return_values: bool = False) -> Dict[str, Any]:
    b = build_shader_source(obj, strategies, None)
    res = _compile_and_run(b["source"], b["data"], width, height, iters, warmup, f"strat_{ obj.name}_{tag}", include_radv=include_radv)
    if not res.get("ok"):
        return {"ok": False, "error": res.get("error"), "tag": tag}
    out = {"ok": True, "tag": tag, "strategies": dict(strategies),
           "gpu_ms_median": res.get("gpu_ms_median"), "source_bytes": res.get("source_bytes"),
           "spv_bytes": res.get("spv_bytes"), "spirv_stats": res.get("spirv_stats"),
           "radv": res.get("radv"), "compile_ms": res.get("compile_ms")}
    if return_values:
        out["values"] = res["values"]
    return out


def cpu_reference_render(obj: UniversalObject, width: int, height: int, max_rays: Optional[int] = None) -> np.ndarray:
    """CPU depth render for consistency checks on sampled rays (actual geometry, not GPU)."""
    ro, rd = camera_rays(width, height)
    idx = np.arange(len(ro))
    if max_rays is not None and len(idx) > max_rays:
        # sample a dense central region where the object projects, to avoid
        # all-miss samples on small fixed-camera objects
        xs = np.linspace(int(width * 0.18), max(int(width * 0.82), int(width * 0.18) + 1) - 1,
                         max(2, int(round(math.sqrt(max_rays * 16 / 9)))))
        ys = np.linspace(int(height * 0.18), max(int(height * 0.82), int(height * 0.18) + 1) - 1,
                         max(2, int(round(math.sqrt(max_rays * 9 / 16)))))
        xi = np.unique(np.clip(np.round(xs).astype(int), 0, width - 1))
        yi = np.unique(np.clip(np.round(ys).astype(int), 0, height - 1))
        idx = np.asarray([int(y) * width + int(x) for y in yi for x in xi], dtype=np.int64)[:max_rays]
    vals = np.full(len(idx), -1.0, dtype=np.float64)
    for k, i in enumerate(idx):
        res = obj.ray_intersect(ro[i], rd[i], t_min=1e-4, t_max=4.0)
        if res.hit[0]:
            vals[k] = res.t[0]
    return vals, idx


def measure_usir_gpu(adapter: USIRAdapter, points: np.ndarray, width: int = 96, height: int = 72,
                     iters: int = 3, warmup: int = 1, include_radv: bool = True,
                     return_values: bool = False) -> Dict[str, Any]:
    """Actual GPU execution for a USIRAdapter through the existing USIR GPU backend."""
    t0 = time.perf_counter()
    comp = ub.compile_gpu(adapter.module, root="field")
    if not comp.get("supported") or not comp.get("eval", {}).get("valid") or not comp.get("march", {}).get("valid"):
        return {"ok": False, "error": comp.get("reason", "USIR GPU compile failed"), "compile_supported": bool(comp.get("supported"))}
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cpu_vals = np.asarray(adapter.evaluate_implicit(P).values, dtype=np.float64)
    ev = ub.run_gpu_eval(comp["eval"]["spv_path"], P, iters=iters, warmup=warmup,
                         tmp_tag=f"ugc_usir_ev_{hashlib.sha256(P.tobytes()).hexdigest()[:8]}",
                         data_path=comp.get("data_path"))
    mr = ub.run_gpu_march(comp["march"]["spv_path"], width, height, iters=iters, warmup=warmup,
                          tmp_tag=f"ugc_usir_mr_{hashlib.sha256(P.tobytes()).hexdigest()[:8]}",
                          data_path=comp.get("data_path"))
    res: Dict[str, Any] = {"ok": True, "compile_ms": comp.get("compile_ms"), "spv_bytes": comp.get("spv_bytes"),
                           "eval_spv_bytes": comp.get("eval_spv_bytes"), "march_spv_bytes": comp.get("march_spv_bytes"),
                           "instructions_eval": comp.get("eval_instructions"), "instructions_march": comp.get("march_instructions"),
                           "estimated_registers": comp.get("estimated_registers"), "asset_bytes": comp.get("asset_bytes"),
                           "data_bytes": comp.get("data_bytes"), "eval": None, "march": None}
    if ev.get("ok") and len(ev.get("values", [])) == len(P):
        diff = np.abs(np.asarray(ev["values"], dtype=np.float64) - cpu_vals)
        res["eval"] = {"ok": True, "gpu_ms_median": ev.get("gpu_ms_median"),
                       "gpu_ns_per_item": ev.get("gpu_ns_per_item"),
                       "cpu_gpu_max_abs_diff": float(np.max(diff)) if len(diff) else 0.0,
                       "cpu_gpu_mean_abs_diff": float(np.mean(diff)) if len(diff) else 0.0,
                       "items": int(len(P))}
    else:
        res["eval"] = {"ok": False, "reason": ev.get("reason")}
    if mr.get("ok"):
        vals = np.asarray(mr.get("values", []), dtype=np.float64)
        res["march"] = {"ok": True, "gpu_ms_median": mr.get("gpu_ms_median"),
                        "width": int(width), "height": int(height),
                        "hit_fraction": float(np.mean(vals >= 0.0)) if vals.size else None,
                        "iterations": int(iters)}
        if return_values:
            res["values"] = vals.reshape(int(height), int(width))
    else:
        res["march"] = {"ok": False, "reason": mr.get("reason")}
    if include_radv:
        res["radv"] = {"eval": ug_gpu._radv_probe(comp["eval"]["spv_path"], comp.get("data_path"), "eval", P[:64]),
                       "march": ug_gpu._radv_probe(comp["march"]["spv_path"], comp.get("data_path"), "march", None,
                                                   width=min(width, 32), height=min(height, 24))}
    res["wall_sec"] = time.perf_counter() - t0
    return res
