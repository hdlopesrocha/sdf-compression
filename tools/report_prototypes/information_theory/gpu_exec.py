#!/usr/bin/env python3
"""Actual Vulkan/SPIR-V execution of fixed-width grid-field representations
with different storage/precision/decode trade-offs (fp32, packed fp16,
block-scaled int8 and int4).  Raw packed uint32 words are written directly to
the runner data file so bit-packed values are preserved exactly, including
patterns that would be NaN if interpreted as floats.
"""
from __future__ import annotations

import hashlib
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UGR = ROOT / "tools" / "report_prototypes" / "universal_geometry"
UGC = ROOT / "tools" / "report_prototypes" / "universal_compiler"
COMP = ROOT / "tools" / "report_prototypes" / "compiler"
for p in (str(HERE), str(UGR), str(UGC), str(COMP)):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import it_codecs as itc
import universal_backends as ub
import gpu as ug_gpu

GRID_HALF = 0.62
GPU_TMP = Path("/tmp/opencode/it_gpu"); GPU_TMP.mkdir(parents=True, exist_ok=True)

SHADER_HEADER = """#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer InBuf { vec4 points[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBuf { float values[]; };
layout(std430, set = 0, binding = 2) readonly buffer DataBuf { float usir_data[]; };
layout(push_constant) uniform PC { uint count; uint width; uint height; uint mode; } pc;
"""


def _fmt(x: float) -> str:
    return f"{float(x):.9g}"


def pack_gpu_data(grid: np.ndarray, mode: str, block: int = 4) -> Dict[str, Any]:
    grid = np.asarray(grid, dtype=np.float64)
    n = grid.shape[0]
    if mode == "fp32":
        words = np.asarray(grid.reshape(-1), dtype="<f4").view(np.uint32)
        raw = words.astype("<u4").tobytes()
        return {"raw_bytes": raw, "n": n, "block": block, "mode": mode,
                "data_words": int(len(words)), "data_bytes": len(raw),
                "quant_error_max": 0.0, "levels": None, "nblocks": 0}
    if mode == "fp16":
        h = grid.reshape(-1).astype(np.float16 * 0 if False else np.float16)
        u = h.view(np.uint16).astype(np.uint32)
        if len(u) % 2:
            u = np.concatenate([u, np.zeros(1, dtype=np.uint32)])
        words = (u[0::2] | (u[1::2] << 16)).astype(np.uint32)
        raw = words.astype("<u4").tobytes()
        dec = h.astype(np.float32)
        return {"raw_bytes": raw, "n": n, "block": block, "mode": mode,
                "data_words": int(len(words)), "data_bytes": len(raw),
                "quant_error_max": float(np.max(np.abs(dec - grid.reshape(-1)))),
                "levels": None, "nblocks": 0}
    if mode in ("int8", "int4"):
        bits = 8 if mode == "int8" else 4
        levels = (1 << bits) - 1
        block = int(block); nb = n // block
        q = np.zeros(grid.shape, dtype=np.uint32)
        mins = np.zeros((nb, nb, nb), dtype=np.float32)
        maxs = np.zeros((nb, nb, nb), dtype=np.float32)
        dec = np.zeros_like(grid)
        for bi in range(nb):
            for bj in range(nb):
                for bk in range(nb):
                    sub = grid[bi * block:(bi + 1) * block,
                               bj * block:(bj + 1) * block,
                               bk * block:(bk + 1) * block]
                    mn = float(np.min(sub)); mx = float(np.max(sub))
                    if mx - mn < 1e-12:
                        mx = mn + 1e-12
                    qs = np.clip(np.round((sub - mn) / (mx - mn) * levels), 0, levels).astype(np.uint32)
                    q[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block, bk * block:(bk + 1) * block] = qs
                    mins[bi, bj, bk] = mn; maxs[bi, bj, bk] = mx
                    dec[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block, bk * block:(bk + 1) * block] = mn + qs / levels * (mx - mn)
        qflat = q.reshape(-1)
        per = 4 if bits == 8 else 8
        shift = bits
        mask = levels
        nwords = (len(qflat) + per - 1) // per
        words = np.zeros(nwords, dtype=np.uint32)
        for k in range(per):
            seg = qflat[k::per]
            words[:len(seg)] |= (seg & mask) << (shift * k)
        meta = np.concatenate([mins.reshape(-1).astype("<f4"), maxs.reshape(-1).astype("<f4")])
        raw = words.astype("<u4").tobytes() + meta.tobytes()
        return {"raw_bytes": raw, "n": n, "block": block, "mode": mode,
                "data_words": int(len(words) + len(meta)), "data_bytes": len(raw),
                "quant_error_max": float(np.max(np.abs(dec - grid))),
                "levels": int(levels), "nblocks": int(nb ** 3),
                "packed_words": int(len(words)), "meta_floats": int(len(meta))}
    raise ValueError(mode)


def _grid_field_code(mode: str, n: int, block: int) -> str:
    header = f"""
const int IT_N = {n};
const int IT_BLOCK = {block};
const int IT_NB = {n // block};
const float IT_HALF = {_fmt(GRID_HALF)};
"""
    if mode == "fp32":
        return header + """
float it_grid_value(int idx) { return usir_data[idx]; }
"""
    if mode == "fp16":
        return header + """
float it_grid_value(int idx) {
    int w = idx >> 1;
    uint word = floatBitsToUint(usir_data[w]);
    vec2 h = unpackHalf2x16(word);
    return ((idx & 1) == 0) ? h.x : h.y;
}
"""
    if mode == "int8":
        shift = 8; mask = 255; per = 4
    else:
        shift = 4; mask = 15; per = 8
    scale_base = (((n * n * n) + per - 1) // per)
    nblocks = (n // block) ** 3
    return header + f"""
float it_grid_value(int idx) {{
    int w = idx / {per};
    int k = idx - w * {per};
    uint word = floatBitsToUint(usir_data[w]);
    uint q = (word >> (k * {shift})) & {mask}u;
    int i = idx / (IT_N * IT_N);
    int rem = idx - i * IT_N * IT_N;
    int j = rem / IT_N;
    int kz = rem - j * IT_N;
    int bi = i / IT_BLOCK; int bj = j / IT_BLOCK; int bk = kz / IT_BLOCK;
    int bidx = (bi * IT_NB + bj) * IT_NB + bk;
    float mn = usir_data[{scale_base} + bidx];
    float mx = usir_data[{scale_base} + {nblocks} + bidx];
    return mn + (float(q) * {_fmt(1.0 / mask)}) * (mx - mn);
}}
"""


def _field_fn(mode: str, n: int, block: int) -> str:
    return _grid_field_code(mode, n, block) + f"""
float it_field(vec3 p) {{
    vec3 u = (clamp(p, vec3(-IT_HALF), vec3(IT_HALF)) + IT_HALF) / (2.0 * IT_HALF) * float(IT_N - 1);
    ivec3 i0 = ivec3(floor(u));
    vec3 t = u - vec3(i0);
    i0 = clamp(i0, ivec3(0), ivec3(IT_N - 1));
    ivec3 i1 = min(i0 + ivec3(1), ivec3(IT_N - 1));
    int N = IT_N;
    int x0 = i0.x, y0 = i0.y, z0 = i0.z;
    int x1 = i1.x, y1 = i1.y, z1 = i1.z;
    float c00 = mix(it_grid_value((x0*N + y0)*N + z0), it_grid_value((x1*N + y0)*N + z0), t.x);
    float c10 = mix(it_grid_value((x0*N + y1)*N + z0), it_grid_value((x1*N + y1)*N + z0), t.x);
    float c01 = mix(it_grid_value((x0*N + y0)*N + z1), it_grid_value((x1*N + y0)*N + z1), t.x);
    float c11 = mix(it_grid_value((x0*N + y1)*N + z1), it_grid_value((x1*N + y1)*N + z1), t.x);
    return mix(mix(c00, c10, t.y), mix(c01, c11, t.y), t.z);
}}
"""


def build_grid_shader(mode: str, n: int, block: int = 4) -> Dict[str, str]:
    field_code = _field_fn(mode, n, block)
    eval_main = """
void main() {
    uint pid = gl_GlobalInvocationID.x;
    if (pid >= pc.count) return;
    values[pid] = it_field(points[pid].xyz);
}
"""
    march_main = """
float it_trace(vec3 ro, vec3 rd) {
    float t = 0.02;
    for (int i = 0; i < 120; ++i) {
        if (t > 4.0) break;
        vec3 p = ro + rd * t;
        float f = it_field(p);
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
    values[pixid] = it_trace(ro, rd);
}
"""
    return {"eval_source": SHADER_HEADER + field_code + eval_main,
            "march_source": SHADER_HEADER + field_code + march_main}


def _compile_run_raw(src: str, raw_bytes: bytes, *, width: int, height: int, iters: int,
                     warmup: int, tag: str, include_radv: bool, mode: str,
                     points: np.ndarray | None = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    h = hashlib.sha256(src.encode()).hexdigest()[:10]
    spv_tag = f"it_{tag}_{h}"
    comp = ub.compile_glsl_source(src, ub.profile_of("vulkan_glsl"), tag=spv_tag)
    compile_wall = time.perf_counter() - t0
    if not comp.get("valid"):
        return {"ok": False, "error": comp.get("reason", "shader compile failed")}
    data_path = GPU_TMP / f"{spv_tag}.data"
    data_path.write_bytes(raw_bytes)
    if mode == "eval":
        run = ub.run_gpu_eval(comp["spv_path"], points, iters=iters, warmup=warmup,
                              tmp_tag=spv_tag + "_run", data_path=str(data_path))
    else:
        run = ub.run_gpu_march(comp["spv_path"], width, height, iters=iters, warmup=warmup,
                               tmp_tag=spv_tag + "_run", data_path=str(data_path))
    if not run.get("ok"):
        return {"ok": False, "error": run.get("reason", "runner failed"),
                "compile_ms": comp.get("compile_ms"), "spv_bytes": comp.get("spv_bytes")}
    radv = (ug_gpu._radv_probe(comp["spv_path"], str(data_path), "march", None,
                               width=min(width, 32), height=min(height, 24))
            if include_radv else {"available": False})
    vals = np.asarray(run["values"], dtype=np.float64)
    if mode == "march":
        vals = vals.reshape(int(height), int(width))
    return {"ok": True, "tag": spv_tag, "values": vals,
            "gpu_ms_median": run.get("gpu_ms_median"), "gpu_ms_min": run.get("gpu_ms_min"),
            "gpu_ns_per_item": run.get("gpu_ns_per_item"),
            "source_bytes": comp.get("source_bytes"), "spv_bytes": comp.get("spv_bytes"),
            "compile_ms": comp.get("compile_ms"), "compile_wall_sec": compile_wall,
            "spirv_stats": comp.get("spirv_stats", {}), "radv": radv,
            "shader_path": comp["spv_path"], "data_path": str(data_path)}


def measure_format(shape_name: str, grid: np.ndarray, mode: str, block: int = 4,
                   width: int = 96, height: int = 72, iters: int = 3, warmup: int = 1,
                   include_radv: bool = True, tag_suffix: str = "",
                   serial_fn=None) -> Dict[str, Any]:
    packed = pack_gpu_data(grid, mode, block=block)
    n = int(packed["n"])
    src = build_grid_shader(mode, n, block=block)
    xs = np.linspace(-0.5, 0.5, 6)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(np.float32)
    tag = f"{shape_name}_{mode}{tag_suffix}"
    ev = _compile_run_raw(src["eval_source"], packed["raw_bytes"], width=width, height=height,
                          iters=iters, warmup=warmup, tag=tag + "_eval", include_radv=False,
                          mode="eval", points=pts)
    mr = _compile_run_raw(src["march_source"], packed["raw_bytes"], width=width, height=height,
                          iters=iters, warmup=warmup, tag=tag + "_march", include_radv=include_radv,
                          mode="march")
    out = {"shape": shape_name, "mode": mode, "n": n, "block": block,
           "data_bytes": int(packed["data_bytes"]),
           "quant_error_max": float(packed["quant_error_max"]),
           "eval": {k: ev.get(k) for k in ("ok", "gpu_ms_median", "gpu_ns_per_item", "compile_ms",
                                           "source_bytes", "spv_bytes", "spirv_stats", "error")},
           "march": {k: mr.get(k) for k in ("ok", "gpu_ms_median", "gpu_ms_min", "compile_ms",
                                            "source_bytes", "spv_bytes", "spirv_stats", "radv", "error")},
           "eval_ok": bool(ev.get("ok")), "march_ok": bool(mr.get("ok"))}
    if ev.get("ok"):
        gv = np.asarray(ev["values"], dtype=np.float64).reshape(-1)
        cpu_vals = itc.trilinear_eval(grid, pts.astype(np.float64), GRID_HALF)
        out["cpu_gpu_eval_max_abs_diff"] = float(np.max(np.abs(gv - cpu_vals)))
        out["eval_values_gpu"] = gv
    if mr.get("ok"):
        vals = np.asarray(mr["values"], dtype=np.float64)
        out["hit_fraction"] = float(np.mean(vals >= 0))
        out["depth_max"] = float(np.max(vals[vals >= 0])) if np.any(vals >= 0) else None
        out["depth_gpu"] = vals
    if serial_fn is not None:
        out["serialized"] = serial_fn(shape_name, grid, mode, block)
    return out


if __name__ == "__main__":
    import it_dataset
    d = it_dataset.build_dataset()
    sp = d["shapes"]["sphere"]
    grid = itc.sample_grid(sp["_fn"], 24)
    for mode in ("fp32", "fp16", "int8", "int4"):
        r = measure_format("sphere", grid, mode, width=32, height=24, iters=1, warmup=0, include_radv=False)
        print(mode, r["data_bytes"], r["eval_ok"], r["march_ok"], r.get("eval", {}).get("gpu_ms_median"),
              r.get("march", {}).get("gpu_ms_median"), r.get("cpu_gpu_eval_max_abs_diff"), r.get("quant_error_max"))
