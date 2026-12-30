#!/usr/bin/env python3
"""Emit GLSL for any compiled GE algorithm model and execute it on the local
Vulkan device via the repository's existing shader runner.  Used for actual
finalist/promotion-gate GPU differential tests and GPU execution timings."""
from __future__ import annotations

import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(HERE), str(ROOT / "tools" / "report_prototypes" / "procedural_discovery"),
           str(ROOT / "tools" / "report_prototypes" / "compiler"),
           str(ROOT / "tools" / "report_prototypes" / "universal_geometry"),
           str(ROOT / "tools" / "report_prototypes" / "information_theory")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ge_operations as ops
import pd_gpu as pgpu
import universal_backends as ub
import gpu as ug_gpu

GPU_TMP = Path("/tmp/opencode/ge_gpu"); GPU_TMP.mkdir(parents=True, exist_ok=True)
HALF = ops.HALF

HEADER = """#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer InBuf { vec4 points[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBuf { float values[]; };
layout(std430, set = 0, binding = 2) readonly buffer DataBuf { float ge_data[]; };
layout(push_constant) uniform PC { uint count; uint width; uint height; uint mode; } pc;
const float GE_HALF = %s;
float ge_ipow(float x, int n) { float r = 1.0; for (int k = 0; k < n; ++k) r *= x; return r; }
float ge_trilinear(vec3 p, int n, int off) {
    vec3 u = (clamp(p, vec3(-GE_HALF), vec3(GE_HALF)) + GE_HALF) / (2.0 * GE_HALF) * float(n - 1);
    ivec3 i0 = ivec3(floor(u));
    vec3 t = u - vec3(i0);
    i0 = clamp(i0, ivec3(0), ivec3(n - 1));
    ivec3 i1 = min(i0 + ivec3(1), ivec3(n - 1));
    int x0 = i0.x, y0 = i0.y, z0 = i0.z, x1 = i1.x, y1 = i1.y, z1 = i1.z;
    int base = off;
    float c000 = ge_data[base + (x0*n + y0)*n + z0];
    float c100 = ge_data[base + (x1*n + y0)*n + z0];
    float c010 = ge_data[base + (x0*n + y1)*n + z0];
    float c110 = ge_data[base + (x1*n + y1)*n + z0];
    float c001 = ge_data[base + (x0*n + y0)*n + z1];
    float c101 = ge_data[base + (x1*n + y0)*n + z1];
    float c011 = ge_data[base + (x0*n + y1)*n + z1];
    float c111 = ge_data[base + (x1*n + y1)*n + z1];
    float c00 = mix(c000, c100, t.x); float c10 = mix(c010, c110, t.x);
    float c01 = mix(c001, c101, t.x); float c11 = mix(c011, c111, t.x);
    return mix(mix(c00, c10, t.y), mix(c01, c11, t.y), t.z);
}
""" % f"{HALF:.9g}"

EVAL_MAIN = """
void main() {
    uint pid = gl_GlobalInvocationID.x;
    if (pid >= pc.count) return;
    values[pid] = ge_field(points[pid].xyz);
}
"""
MARCH_MAIN = """
float ge_trace(vec3 ro, vec3 rd) {
    float t = 0.02;
    for (int i = 0; i < 110; ++i) {
        if (t > 4.0) break;
        vec3 p = ro + rd * t;
        float f = ge_field(p);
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
    values[pixid] = ge_trace(ro, rd);
}
"""


class Emitter:
    def __init__(self):
        self.data: List[float] = []
        self.funcs: List[str] = []
        self.ids: Dict[int, int] = {}
        self.counter = 0
        self.extra_code: List[str] = []
        self.proc_counter = 0

    def add_data(self, arr: np.ndarray) -> int:
        flat = np.asarray(arr, dtype=np.float64).reshape(-1)
        off = len(self.data)
        self.data.extend([float(x) for x in flat])
        return off

    def emit(self, model: ops.BaseModel) -> str:
        key = id(model)
        if key in self.ids:
            return f"ge_m{self.ids[key]}"
        idx = self.counter; self.counter += 1
        self.ids[key] = idx
        name = f"ge_m{idx}"
        body = ""
        if isinstance(model, ops.GridModel):
            off = self.add_data(model.grid)
            body = f"return ge_trilinear(p, {model.N}, {off});"
        elif isinstance(model, ops.VectorModel):
            off = self.add_data(model.values)
            if model.kind == "poly":
                exps = model.kind_meta["exps"]
                terms = []
                for t, (ex, ey, ez) in enumerate(exps):
                    fac = []
                    if ex: fac.append(f"ge_ipow(p.x,{int(ex)})")
                    if ey: fac.append(f"ge_ipow(p.y,{int(ey)})")
                    if ez: fac.append(f"ge_ipow(p.z,{int(ez)})")
                    prod = "*".join(fac) if fac else "1.0"
                    terms.append(f"ge_data[{off + t}]*({prod})")
                body = "return " + (" + ".join(terms) if terms else "0.0") + ";"
            elif model.kind == "fourier":
                terms_meta = model.kind_meta["terms"]
                terms = [f"ge_data[{off}]"]
                for i, (kx, ky, kz, ph) in enumerate(terms_meta):
                    terms.append(f"ge_data[{off + 1 + i}]*cos(3.141592653589793*({_f(kx)}*p.x+{_f(ky)}*p.y+{_f(kz)}*p.z)+{_f(ph)})")
                body = "return " + " + ".join(terms) + ";"
            elif model.kind == "rbf":
                n = int(model.kind_meta["n"]); support = float(model.kind_meta["support"])
                # Serialized layout: [bias, centers(3*n), weights(n)].
                body = (f"float res = ge_data[{off}]; float sup = {_f(max(support,1e-6))}; "
                        f"for (int j = 0; j < {n}; ++j) {{ int cb = {off + 1} + j*3; "
                        f"vec3 c = vec3(ge_data[cb], ge_data[cb+1], ge_data[cb+2]); "
                        f"float w = ge_data[{off + 1 + 3 * n} + j]; "
                        f"float r = length(p - c) / sup; float q = max(1.0 - r, 0.0); "
                        f"res += w * pow(q, 4.0) * (4.0*min(r,1.0)+1.0); }} return res;")
            elif model.kind == "local_taylor":
                cells = int(model.kind_meta["cells"]); exps = model.kind_meta["exps"]
                lines = [f"vec3 cp = clamp(p, vec3(-GE_HALF), vec3(GE_HALF));",
                         f"ivec3 ci = clamp(ivec3(floor((cp + GE_HALF) / (2.0*GE_HALF) * float({cells}))), ivec3(0), ivec3({cells - 1}));",
                         f"int cell = (ci.x*{cells} + ci.y)*{cells} + ci.z;",
                         f"vec3 center = vec3(-GE_HALF + (float(ci.x)+0.5)*{_f(2*HALF/cells)}, -GE_HALF + (float(ci.y)+0.5)*{_f(2*HALF/cells)}, -GE_HALF + (float(ci.z)+0.5)*{_f(2*HALF/cells)});",
                         f"vec3 u = (p - center) / {_f(HALF/cells)}; int base = {off} + cell*{len(exps)}; float res = 0.0;"]
                for t, (ex, ey, ez) in enumerate(exps):
                    fac = []
                    if ex: fac.append(f"ge_ipow(u.x,{int(ex)})")
                    if ey: fac.append(f"ge_ipow(u.y,{int(ey)})")
                    if ez: fac.append(f"ge_ipow(u.z,{int(ez)})")
                    prod = "*".join(fac) if fac else "1.0"
                    lines.append(f"res += ge_data[base + {t}]*({prod});")
                lines.append("return res;")
                body = " ".join(lines)
        elif isinstance(model, ops.ProceduralModel):
            self.proc_counter += 1
            prefix = f"geproc{self.proc_counter}_"
            funcs, names = pgpu._node_functions(model.prog, prefix)
            self.extra_code.extend(funcs)
            body = f"return {names[model.prog.root]}(p);"
        elif isinstance(model, ops.ResidualGridModel):
            a = self.emit(model.child); b = self.emit(model.residual)
            body = f"return {a}(p) + {b}(p);"
        elif isinstance(model, ops.ResidualSparseModel):
            a = self.emit(model.child)
            off = self.add_data(model.dense_grid)
            body = f"return {a}(p) + ge_trilinear(p, {model.N}, {off});"
        elif isinstance(model, ops.HierarchicalDetailModel):
            a = self.emit(model.child)
            terms = [f"{a}(p)"]
            for lv in model.levels:
                terms.append(f"{self.emit(lv)}(p)")
            body = "return " + " + ".join(terms) + ";"
        elif isinstance(model, ops.LocalResidualPolyModel):
            a = self.emit(model.child)
            off = self.add_data(model.values)
            cells = model.cells; exps = model.exps
            lines = [f"float base = {a}(p);",
                     "vec3 cp = clamp(p, vec3(-GE_HALF), vec3(GE_HALF));",
                     f"ivec3 ci = clamp(ivec3(floor((cp + GE_HALF) / (2.0*GE_HALF) * float({cells}))), ivec3(0), ivec3({cells - 1}));",
                     f"int cell = (ci.x*{cells} + ci.y)*{cells} + ci.z;",
                     f"vec3 center = vec3(-GE_HALF + (float(ci.x)+0.5)*{_f(2*HALF/cells)}, -GE_HALF + (float(ci.y)+0.5)*{_f(2*HALF/cells)}, -GE_HALF + (float(ci.z)+0.5)*{_f(2*HALF/cells)});",
                     f"vec3 u = (p - center) / {_f(HALF/cells)}; int cbase = {off} + cell*{len(exps)}; float lr = 0.0;"]
            for t, (ex, ey, ez) in enumerate(exps):
                fac = []
                if ex: fac.append(f"ge_ipow(u.x,{int(ex)})")
                if ey: fac.append(f"ge_ipow(u.y,{int(ey)})")
                if ez: fac.append(f"ge_ipow(u.z,{int(ez)})")
                prod = "*".join(fac) if fac else "1.0"
                lines.append(f"lr += ge_data[cbase + {t}]*({prod});")
            lines.append("return base + lr;")
            body = " ".join(lines)
        elif isinstance(model, ops.DictionaryModel):
            off = self.add_data(model.grid)
            body = f"return ge_trilinear(p, {model.N}, {off});"
        elif isinstance(model, ops.EntropyModel):
            a = self.emit(model.child)
            body = f"return {a}(p);"
        elif isinstance(model, ops.BlendModel):
            a = self.emit(model.a); b = self.emit(model.b)
            if model.mode == "weighted":
                body = f"return {_f(model.weight)}*{a}(p) + {_f(1.0-model.weight)}*{b}(p);"
            elif model.mode == "sum":
                body = f"return {a}(p) + {b}(p);"
            elif model.mode == "min":
                body = f"return min({a}(p), {b}(p));"
            else:
                body = f"return max({a}(p), {b}(p));"
        else:
            raise ValueError(f"GPU emit unsupported model {type(model)}")
        self.funcs.append(f"float {name}(vec3 p) {{ {body} }}")
        return name


def _f(x: Any) -> str:
    s = f"{float(x):.9g}"
    return s if "e" not in s else f"{float(x):.6g}"


def build_shaders(root_model: ops.BaseModel) -> Dict[str, Any]:
    em = Emitter()
    root_name = em.emit(root_model)
    data = np.asarray(em.data if em.data else [0.0], dtype=np.float32)
    code = "\n".join(em.extra_code + em.funcs) + f"\nfloat ge_field(vec3 p) {{ return {root_name}(p); }}\n"
    base = HEADER + code
    return {"eval_source": base + EVAL_MAIN, "march_source": base + MARCH_MAIN,
            "field_source": code, "data": data.astype("<f4").tobytes(),
            "data_floats": int(len(data)),
            "source_bytes": len(base.encode())}


def _compile(src: str, tag: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    h = hashlib.sha256(src.encode()).hexdigest()[:10]
    comp = ub.compile_glsl_source(src, ub.profile_of("vulkan_glsl"), tag=f"ge_{tag}_{h}")
    comp["wall_sec"] = time.perf_counter() - t0
    return comp


def cpu_march(field_fn, width: int, height: int) -> np.ndarray:
    w, h = int(width), int(height)
    X, Y = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float), indexing="xy")
    px = ((X.ravel() + 0.5) / w * 2.0 - 1.0) * (w / h)
    py = (Y.ravel() + 0.5) / h * 2.0 - 1.0
    ro = np.array([0.0, 0.0, 2.4]); fwd = np.array([0.0, 0.0, -1.0])
    right = np.array([1.0, 0.0, 0.0]); up = np.array([0.0, 1.0, 0.0])
    rd = fwd[None, :] + 0.75 * px[:, None] * right[None, :] + 0.75 * py[:, None] * up[None, :]
    rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
    t = np.full(len(px), 0.02, dtype=np.float64)
    hit = np.full(len(px), -1.0, dtype=np.float64)
    alive = np.ones(len(px), dtype=bool)
    for _ in range(110):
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


def measure_model_gpu(model: ops.BaseModel, shape_name: str, width: int = 64, height: int = 48,
                      iters: int = 2, warmup: int = 1, include_march: bool = True,
                      include_radv: bool = False, geometry_points: Optional[np.ndarray] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sh = build_shaders(model)
    out: Dict[str, Any] = {
        "shape": shape_name, "field_source_bytes": sh["source_bytes"],
        "data_floats": sh["data_floats"], "data_bytes": len(sh["data"]),
        "eval": {"source_bytes": sh["source_bytes"], "data_bytes": len(sh["data"])},
        "march": {"included": bool(include_march)},
        "total_sec": None,
    }
    ec = _compile(sh["eval_source"], f"{shape_name}_eval")
    out["eval"].update({"valid": bool(ec.get("valid")), "compile_ms": ec.get("compile_ms"),
                        "spv_bytes": ec.get("spv_bytes"), "disk_spv_bytes": ec.get("spv_bytes"),
                        "spirv_stats": ec.get("spirv_stats", {})})
    if not ec.get("valid"):
        out["eval"]["ok"] = False; out["eval"]["error"] = ec.get("reason", "compile failed")
        out["total_sec"] = time.perf_counter() - t0; return out
    data_path = GPU_TMP / f"ge_{hashlib.sha256(sh['data'] + sh['field_source'].encode()).hexdigest()[:12]}.bin"
    data_path.write_bytes(sh["data"])
    if geometry_points is None:
        xs = np.linspace(-0.5, 0.5, 6)
        X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(np.float32)
    else:
        pts = np.asarray(geometry_points, dtype=np.float32).reshape(-1, 3)
    run = ub.run_gpu_eval(ec["spv_path"], pts, iters=iters, warmup=warmup,
                          tmp_tag=f"ge_{shape_name}_eval", data_path=str(data_path))
    if run.get("ok"):
        gv = np.asarray(run["values"], dtype=np.float64).reshape(-1)
        cv = model.field(pts.astype(np.float64))
        fin = np.isfinite(gv) & np.isfinite(cv)
        diff = np.abs(gv[fin] - cv[fin]) if np.any(fin) else np.array([float("inf")])
        out["eval"].update({"ok": True, "gpu_ms_median": run.get("gpu_ms_median"),
                            "gpu_ms_min": run.get("gpu_ms_min"), "gpu_ns_per_item": run.get("gpu_ns_per_item"),
                            "cpu_gpu_max_abs_diff": float(np.max(diff)) if np.any(fin) else float("inf"),
                            "cpu_gpu_mean_abs_diff": float(np.mean(diff)) if np.any(fin) else float("inf"),
                            "finite_gpu": bool(np.all(np.isfinite(gv))), "n_points": int(len(pts))})
    else:
        out["eval"].update({"ok": False, "error": run.get("reason", "runner failed")})
    if include_march:
        mc = _compile(sh["march_source"], f"{shape_name}_march")
        out["march"].update({"valid": bool(mc.get("valid")), "compile_ms": mc.get("compile_ms"),
                             "spv_bytes": mc.get("spv_bytes"), "spirv_stats": mc.get("spirv_stats", {})})
        if mc.get("valid"):
            mr = ub.run_gpu_march(mc["spv_path"], width, height, iters=iters, warmup=warmup,
                                  tmp_tag=f"ge_{shape_name}_march", data_path=str(data_path))
            if mr.get("ok"):
                gpud = np.asarray(mr["values"], dtype=np.float64).reshape(height, width)
                cpud = cpu_march(model.field, width, height)
                hit_g = gpud >= 0.0; hit_c = cpud >= 0.0
                inter = int(np.sum(hit_g & hit_c)); union = int(np.sum(hit_g | hit_c))
                both = hit_g & hit_c
                de = np.abs(gpud[both] - cpud[both]) if np.any(both) else np.array([0.0])
                out["march"].update({"ok": True, "gpu_ms_median": mr.get("gpu_ms_median"),
                                     "gpu_ms_min": mr.get("gpu_ms_min"),
                                     "hit_fraction_gpu": float(np.mean(hit_g)),
                                     "hit_fraction_cpu": float(np.mean(hit_c)),
                                     "hit_mask_iou": float(inter / union) if union else 1.0,
                                     "depth_mae": float(np.mean(de)), "depth_max_abs": float(np.max(de)),
                                     "depth_match_tol_0.01": float(np.mean(np.abs(gpud - cpud) <= 0.01)),
                                     "width": int(width), "height": int(height),
                                     "spv_path": mc["spv_path"], "data_path": str(data_path)})
                if include_radv:
                    radv = ug_gpu._radv_probe(mc["spv_path"], str(data_path), "march", None,
                                               width=min(width, 32), height=min(height, 24))
                    out["march"]["radv"] = radv
            else:
                out["march"].update({"ok": False, "error": mr.get("reason", "runner failed")})
        else:
            out["march"].update({"ok": False, "error": mc.get("reason", "march compile failed")})
    out["total_sec"] = time.perf_counter() - t0
    return out


def calibrate_anchor_gpu(iters: int = 2, warmup: int = 1) -> Dict[str, Any]:
    """Measure actual Vulkan grid shader timings for the four storage formats
    used to calibrate the evolution GPU-cost surrogate."""
    import ge_dataset as gd
    ds = gd.build_dataset()
    sp = ds["shapes"]["sphere"]
    xs = np.linspace(-HALF, HALF, 24)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    grid = np.asarray(sp["_fn"](pts), dtype=np.float64).reshape(24, 24, 24)
    import it_codecs as itc
    out = {}
    # Use Prompt 14 packed-grid GPU shader directly for format decode/eval/march.
    import importlib.util
    spec = importlib.util.spec_from_file_location("_it_gpu_exec_ge", ROOT / "tools" / "report_prototypes" / "information_theory" / "gpu_exec.py")
    itg = importlib.util.module_from_spec(spec); spec.loader.exec_module(itg)
    for mode in ("fp32", "fp16", "int8", "int4"):
        r = itg.measure_format("sphere", grid, mode, block=4, width=64, height=48,
                               iters=iters, warmup=warmup, include_radv=False, tag_suffix="_ge_cal")
        out[mode] = {"eval_ok": r.get("eval_ok"), "march_ok": r.get("march_ok"),
                     "data_bytes": r.get("data_bytes"),
                     "eval_ms": r.get("eval", {}).get("gpu_ms_median"),
                     "march_ms": r.get("march", {}).get("gpu_ms_median")}
    return out


if __name__ == "__main__":
    import ge_genome as gg
    import ge_dataset as gd
    ds = gd.build_dataset(); ctx = ops.GEContext(ds); rng = np.random.default_rng(0)
    seeds = {g.meta.get("seed_name"): g for g in gg.seed_genomes(rng)}
    for sname in ("poly_d4_t16", "grid24_q8_residual12", "fourier_residual_local_entropy"):
        g = seeds[sname]; m = gg.compile_genome(ctx, g, "sphere")
        r = measure_model_gpu(m, "sphere", width=32, height=24, iters=1, warmup=0, include_radv=False)
        print(sname, r["eval"].get("ok"), r["march"].get("ok"), "diff", r["eval"].get("cpu_gpu_max_abs_diff"), "iou", r["march"].get("hit_mask_iou"), "srcB", r.get("field_source_bytes"), "err", r["eval"].get("error"), r["march"].get("error"))
    print("anchors", calibrate_anchor_gpu(iters=1, warmup=0))
