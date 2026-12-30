#!/usr/bin/env python3
"""Reproducible Prompt 10 SDF Runtime Scheduler & Execution Planner benchmark.

Steps:
  * audit the existing production runtime (read-only) and record actual
    `sdfc render` profile measurements as separate protocol context;
  * build 10 controlled procedural scenes (3-frame sequence: stable, identical
    static frame, rapid camera worst case) with an exact primitive field and an
    occupied octree whose leaf lists include every primitive intersecting an
    expanded leaf cell;
  * compile all GLSL compute kernels to SPIR-V (glslc + spirv-val) and measure
    actual GPU pass timings/counters with the standalone Vulkan runner;
  * compare 10 scheduling strategies under one protocol, plus smooth-camera
    temporal stability, budget planning, queue-overflow/adversarial checks;
  * calibrate a pass/plan cost model on actual Vulkan timestamps and run a
    budget planner on held-out scenes;
  * write assets/prototypes/runtime_scheduler_results.json (+ cost model and
    cost model JSON), figures under docs/report/figures/prototypes/ and
    RESULTS.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import scene_library as sl
import scheduler_model as sm

SCENE_DIR = Path("/tmp/opencode/scheduler_scenes")
RUN_DIR = Path("/tmp/opencode/scheduler_runs")
SHADER_SRC = HERE / "shaders"
SHADER_OUT = Path("/tmp/opencode/sched_shaders")
RUNNER_BIN = Path("/tmp/opencode/scheduler_gpu_runner")
RUNNER_CPP = HERE / "scheduler_gpu_runner.cpp"
RESULTS_PATH = ROOT / "assets" / "prototypes" / "runtime_scheduler_results.json"
MODEL_PATH = ROOT / "assets" / "prototypes" / "runtime_scheduler_cost_model.json"
MD_PATH = HERE / "RESULTS.md"
FIG_DIR = ROOT / "docs" / "report" / "figures" / "prototypes"
REPORT_REL = "sdf_runtime_scheduler_execution_planner.tex"

S_WIDTH, S_HEIGHT = sl.WIDTH, sl.HEIGHT
NPIX = S_WIDTH * S_HEIGHT
SCENES = ["terrain", "vegetation", "organic", "mechanical", "repeated",
          "thin", "transparent_reflective", "high_detail_foreground",
          "large_distant", "rapid_camera"]
STRATEGIES = ["baseline", "front_to_back", "hierarchical_pruning", "adaptive_lod",
              "active_compaction", "persistent_queue", "wavefront", "temporal",
              "frame_budget", "combined"]
MAIN_STRATEGIES = ["baseline", "front_to_back", "hierarchical_pruning", "adaptive_lod",
                   "active_compaction", "persistent_queue", "wavefront", "temporal", "combined"]
TRAIN_SCENES = ["terrain", "vegetation", "organic", "mechanical", "repeated", "thin"]
TEST_SCENES = ["transparent_reflective", "high_detail_foreground", "large_distant", "rapid_camera"]
TEMPORAL_SCENES = ["mechanical", "transparent_reflective", "high_detail_foreground", "rapid_camera"]

COUNTER_NAMES = {
    0: "field_samples", 1: "primitive_evals", 2: "ray_steps", 3: "node_tests",
    4: "leaf_visits", 5: "shadow_queries", 6: "reflection_queries",
    7: "transmission_queries", 8: "skipped_queries", 9: "hits", 10: "background",
    11: "max_step_failures", 12: "queue_pushes", 13: "queue_overflow",
    14: "queue_shadow", 15: "queue_reflection", 16: "queue_transmission",
    17: "active_ray_attempts", 18: "lod_changes", 19: "persistent_counter",
    20: "compact_active", 21: "temporal_hits", 22: "temporal_invalidations",
    23: "deferred_shadow", 24: "deferred_reflection", 25: "deferred_transmission",
    27: "compact_inline_fallback",
}
COUNTER_ARRAY_LEN = 32


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def cmd_version(cmd: str, args: Sequence[str]) -> str:
    try:
        r = subprocess.run([cmd, *args], capture_output=True, text=True, timeout=15)
        return ((r.stdout or r.stderr).strip().splitlines() or ["unknown"])[0][:180]
    except Exception as exc:
        return f"unavailable: {exc}"


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "unknown"


# ---------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------
def compile_runner_and_shaders() -> Dict[str, Any]:
    t0 = time.perf_counter()
    SHADER_OUT.mkdir(parents=True, exist_ok=True)
    shader_files = sorted(SHADER_SRC.glob("*.comp"))
    records = []
    for src in shader_files:
        out = SHADER_OUT / (src.stem + ".spv")
        r = subprocess.run(["glslc", "--target-env=vulkan1.2", "-O", "-I", str(SHADER_SRC), str(src), "-o", str(out)],
                           capture_output=True, text=True, timeout=180)
        ok_c = r.returncode == 0
        valid = False
        if ok_c:
            rv = subprocess.run(["spirv-val", str(out)], capture_output=True, text=True, timeout=60)
            valid = rv.returncode == 0
        rec = {"shader": src.name, "compiled": ok_c, "valid": valid,
               "bytes": out.stat().st_size if out.exists() else 0,
               "reason": (r.stderr or r.stdout)[-400:] if not ok_c else ""}
        if ok_c and out.exists():
            data = out.read_bytes()
            words = np.frombuffer(data, dtype="<u4")
            n_instr = 0; branch = 0; mem = 0; ext = 0
            i = 5
            while i < len(words):
                w = int(words[i]); op = w & 0xFFFF; wc = w >> 16
                if wc <= 0 or i + wc > len(words): break
                n_instr += 1
                if op in (249, 250, 251): branch += 1
                if op in (59, 61, 62, 65, 66): mem += 1
                if op == 12: ext += 1
                i += wc
            rec.update({"words": int(len(words)), "instructions": n_instr,
                        "branches": branch, "memory_ops": mem, "ext_insts": ext})
        records.append(rec)
    if not all(r["compiled"] and r["valid"] for r in records):
        bad = [r for r in records if not r["compiled"] or not r["valid"]]
        raise RuntimeError(f"shader compilation/validation failed: {bad}")
    # Workgroup-size variants for the GPU mapping granularity experiment.
    wg_variants = []
    for wg in (32, 128):
        vdir = Path(str(SHADER_OUT) + f"_wg{wg}")
        vdir.mkdir(parents=True, exist_ok=True)
        for stem in ("trace_baseline", "trace_prune", "lod_select", "trace_adaptive"):
            src = SHADER_SRC / f"{stem}.comp"
            out = vdir / f"{stem}.spv"
            rv = subprocess.run(["glslc", "--target-env=vulkan1.2", "-O", f"-DWG_SIZE={wg}",
                                 "-I", str(SHADER_SRC), str(src), "-o", str(out)],
                                capture_output=True, text=True, timeout=180)
            okc = rv.returncode == 0
            validv = False
            if okc:
                vv = subprocess.run(["spirv-val", str(out)], capture_output=True, text=True, timeout=60)
                validv = vv.returncode == 0
            wg_variants.append({"shader": src.name, "wg_size": wg, "directory": str(vdir),
                                "compiled": okc, "valid": validv,
                                "bytes": out.stat().st_size if out.exists() else 0,
                                "reason": (rv.stderr or rv.stdout)[-300:] if not okc else ""})
            if not (okc and validv):
                raise RuntimeError(f"workgroup variant compile failed: {src.name} wg={wg}: {rv.stderr[-500:]}")
    r = subprocess.run(["g++", "-O2", "-std=c++17", "-I", str(ROOT / "third_party" / "vk"),
                        str(RUNNER_CPP), "-lvulkan", "-o", str(RUNNER_BIN)],
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError("runner compile failed: " + r.stderr[-1000:])
    return {"shaders": records, "workgroup_variants": wg_variants, "runner_built": True,
            "compile_sec": time.perf_counter() - t0,
            "glslc_version": cmd_version("glslc", ["--version"]),
            "spirv_val_version": cmd_version("spirv-val", ["--version"]),
            "compiler": cmd_version("g++", ["--version"])}


# ---------------------------------------------------------------------------
# Runner invocation / metrics
# ---------------------------------------------------------------------------
def sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def run_runner(scene: str, scene_meta: Dict[str, Any], strategy: str, extra_args: Sequence[str] = (),
               repeats: int = 4, warmup: int = 2, frames_limit: int = 64,
               queue_capacity: int = 0, persistent_groups: int = 64,
               max_lod: Optional[int] = None, hysteresis: float = 0.0,
               target_px: Optional[float] = None,
               radv_stats: bool = False, prefix_tag: str = "",
               shaders_dir: Optional[Path] = None, local_size: int = 64) -> Dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    prefix = RUN_DIR / f"{sanitize(prefix_tag or (scene + '_' + strategy))}"
    args = [str(RUNNER_BIN), "--scene", scene, "--shaders", str(shaders_dir or SHADER_OUT),
            "--strategy", strategy, "--out-prefix", str(prefix),
            "--repeats", str(repeats), "--warmup", str(warmup), "--local-size", str(local_size),
            "--frames-limit", str(frames_limit), "--persistent-groups", str(persistent_groups),
            "--hysteresis", str(hysteresis), "--target-px", str(target_px if target_px is not None else scene_meta.get("target_px", 2.0))]
    if max_lod is not None:
        args += ["--max-lod", str(max_lod)]
    if queue_capacity:
        args += ["--queue-capacity", str(queue_capacity)]
    args += list(extra_args)
    env = dict(os.environ)
    if radv_stats:
        env["RADV_DEBUG"] = "shaderstats"
        env["MESA_SHADER_CACHE_DISABLE"] = "true"
    t0 = time.perf_counter()
    proc = subprocess.run(args, capture_output=True, text=True, timeout=300, env=env)
    wall = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"runner failed {strategy} {scene}: {proc.stderr[-1200:]}\n{proc.stdout[-400:]}")
    data = json.loads(proc.stdout)
    data["_args"] = args
    data["_subprocess_wall_ms"] = wall
    data["_stderr"] = proc.stderr if radv_stats else ""
    return data


def load_outputs(data: Dict[str, Any], num_frames: int) -> Dict[str, np.ndarray]:
    px = np.fromfile(data["output_files"]["pixels_frames"], dtype=np.uint32)
    dp = np.fromfile(data["output_files"]["depth_frames"], dtype=np.float32)
    rs0 = np.fromfile(data["output_files"]["raystats_frame0"], dtype=np.uint32)
    rsl = np.fromfile(data["output_files"]["raystats_last"], dtype=np.uint32)
    w, h = data["width"], data["height"]
    n = w * h
    return {
        "pixels": px[: num_frames * n].reshape(num_frames, h, w),
        "depth": dp[: num_frames * n].reshape(num_frames, h, w),
        "raystats0": rs0.reshape(h, w, 4),
        "raystats_last": rsl.reshape(h, w, 4),
    }


def cleanup_outputs(data: Dict[str, Any]):
    for p in list(data.get("output_files", {}).values()):
        try:
            Path(p).unlink(missing_ok=True)
        except Exception:
            pass


def unpack_pixels(p: np.ndarray) -> np.ndarray:
    u = p.astype(np.uint32)
    r = (u & 255).astype(np.float32) / 255.0
    g = ((u >> 8) & 255).astype(np.float32) / 255.0
    b = ((u >> 16) & 255).astype(np.float32) / 255.0
    return np.stack([r, g, b], axis=-1)


def image_metrics(pred_px: np.ndarray, pred_depth: np.ndarray,
                  ref_px: np.ndarray, ref_depth: np.ndarray) -> Dict[str, Any]:
    a = unpack_pixels(pred_px); b = unpack_pixels(ref_px)
    diff = a - b
    mse = float(np.mean(diff * diff))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12))) if mse > 0 else 120.0
    mae = float(np.mean(np.abs(diff)))
    maxd = float(np.max(np.abs(diff)))
    pm = pred_depth >= 0.0; rm = ref_depth >= 0.0
    union = int(np.sum(pm | rm)); inter = int(np.sum(pm & rm))
    both = pm & rm
    depth_rmse = float(np.sqrt(np.mean((pred_depth[both] - ref_depth[both]) ** 2))) if np.any(both) else 0.0
    depth_max = float(np.max(np.abs(pred_depth[both] - ref_depth[both]))) if np.any(both) else 0.0
    depth_mae = float(np.mean(np.abs(pred_depth[both] - ref_depth[both]))) if np.any(both) else 0.0
    return {
        "psnr_db": psnr, "rgb_mae": mae, "rgb_max_abs": maxd,
        "hit_iou": inter / union if union else 1.0,
        "hit_mismatch_pixels": int(np.sum(pm != rm)),
        "hit_mask_agreement": float(np.mean(pm == rm)),
        "depth_rmse": depth_rmse, "depth_mae": depth_mae, "depth_max": depth_max,
        "hit_fraction_pred": float(np.mean(pm)), "hit_fraction_ref": float(np.mean(rm)),
    }


def ray_stats_summary(rs: np.ndarray, npix: int) -> Dict[str, Any]:
    arr = rs.reshape(npix, 4)
    steps = arr[:, 0].astype(np.float64); fields = arr[:, 1].astype(np.float64)
    nodes = arr[:, 2].astype(np.float64); lod = arr[:, 3]
    active = steps > 0
    def stats(v):
        if not len(v) or float(np.max(v)) == 0.0:
            return {"mean": 0.0, "max": 0.0, "p95": 0.0, "std": 0.0}
        return {"mean": float(np.mean(v)), "max": float(np.max(v)),
                "p95": float(np.percentile(v, 95)), "std": float(np.std(v))}
    st = stats(steps); fs = stats(fields); ns = stats(nodes)
    v = steps[active] if np.any(active) else steps
    st_active = stats(v)
    hist = {}
    for l in range(0, 3):
        hist[str(l)] = int(np.sum((lod == l) & active))
    hist["no_hit_or_nonadaptive"] = int(np.sum((lod == 255) | (~active)))
    return {
        "active_primary_rays": int(np.sum(active)),
        "active_fraction": float(np.mean(active)),
        "steps": st, "field_samples": fs, "node_tests": ns,
        "steps_active": st_active,
        "divergence_proxy_steps_p95_over_mean": float(st["p95"] / max(st["mean"], 1e-9)),
        "divergence_proxy_steps_max_over_mean": float(st["max"] / max(st["mean"], 1e-9)),
        "divergence_proxy_field_p95_over_mean": float(fs["p95"] / max(fs["mean"], 1e-9)),
        "lod_histogram": hist,
    }


def counters_dict(raw: Sequence[int]) -> Dict[str, int]:
    return {name: int(raw[idx]) for idx, name in COUNTER_NAMES.items() if idx < len(raw)}


def parse_radv_stats(stderr: str, pipeline_order: List[str]) -> List[Dict[str, Any]]:
    blocks = re.split(r"Compute Shader:\s*\n", stderr)[1:]
    out = []
    for i, blk in enumerate(blocks):
        d: Dict[str, Any] = {"pipeline": pipeline_order[i] if i < len(pipeline_order) else f"pipeline_{i}"}
        for key, pat, typ in [
            ("sgprs", r"SGPRs:\s*(\d+)", int), ("vgprs", r"VGPRs:\s*(\d+)", int),
            ("spilled_sgprs", r"Spilled SGPRs:\s*(\d+)", int),
            ("spilled_vgprs", r"Spilled VGPRs:\s*(\d+)", int),
            ("code_size_bytes", r"Code size:\s*(\d+)", int),
            ("lds_bytes", r"LDS size:\s*(\d+)", int),
            ("scratch_bytes", r"Scratch size:\s*(\d+)", int),
            ("instructions", r"Instructions:\s*(\d+)", int),
            ("valu", r"VALU:\s*(\d+)", int), ("vmem", r"VMEM:\s*(\d+)", int),
        ]:
            m = re.search(pat, blk)
            if m:
                d[key] = typ(m.group(1))
        out.append(d)
    return out


def run_medians(data: Dict[str, Any]) -> Dict[str, Any]:
    reps = data.get("repeat_frame_gpu_ms", [])
    wr = data.get("repeat_frame_wall_ms", [])
    frames = data.get("frames", len(reps[0]) if reps else 0)
    gpu_frames = []
    wall_frames = []
    for f in range(frames):
        gs = [r[f] for r in reps if f < len(r)]
        ws = [w[f] for w in wr if f < len(w)]
        gpu_frames.append(float(statistics.median(gs)) if gs else 0.0)
        wall_frames.append(float(statistics.median(ws)) if ws else 0.0)
    totals_g = data.get("repeat_gpu_ms", [])
    totals_w = data.get("repeat_wall_ms", [])
    return {
        "frame_gpu_ms": gpu_frames, "frame_wall_ms": wall_frames,
        "total_gpu_ms": float(statistics.median(totals_g)) if totals_g else 0.0,
        "total_wall_ms": float(statistics.median(totals_w)) if totals_w else 0.0,
        "mean_gpu_ms": float(np.mean(gpu_frames)) if gpu_frames else 0.0,
        "max_gpu_ms": float(np.max(gpu_frames)) if gpu_frames else 0.0,
    }


def memory_bytes(meta: Dict[str, Any], strategy: str, queue_capacity: Optional[int] = None) -> int:
    npix = int(meta["width"] * meta["height"])
    scene = meta["num_prims"] * 64 + meta["num_nodes"] * 112 + meta["num_leaf_prim_entries"] * 4
    common = npix * 4 + npix * 4 + npix * 96 + npix * 16 + meta["num_nodes"] * 4 + 64 * 4 + 128
    cap = int(queue_capacity or npix)
    # all strategies allocate the same candidate queue buffer for fair memory reporting;
    # compaction/wavefront counters track actual queue use separately.
    queue = max(cap, 1) * 3 * 4
    return int(scene + common + queue)


def summarize_run(data: Dict[str, Any], meta: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None,
                  keep_outputs: bool = False) -> Dict[str, Any]:
    tm = run_medians(data)
    frames = data["frames"]
    outs = load_outputs(data, frames)
    nframes_out = outs["pixels"].shape[0]
    last_frames = data.get("last_repeat_frames", [])
    counters_frames = []
    passes_frames = []
    for f in range(min(frames, len(last_frames))):
        counters_frames.append(counters_dict(last_frames[f].get("counters", [])))
        passes_frames.append(last_frames[f].get("passes", []))
    while len(counters_frames) < frames:
        counters_frames.append({}); passes_frames.append([])
    quality = {}
    if baseline is not None:
        b_px = baseline["pixels"]; b_dp = baseline["depth"]
        for f in range(min(frames, nframes_out)):
            bf = min(f, b_px.shape[0] - 1)
            quality[f"frame{f}"] = image_metrics(outs["pixels"][f], outs["depth"][f], b_px[bf], b_dp[bf])
    # temporal static frame difference frame0 vs frame1 if frame1 exists
    if nframes_out >= 2:
        a = unpack_pixels(outs["pixels"][0]); b = unpack_pixels(outs["pixels"][1])
        temporal_diff = float(np.mean(np.abs(a - b)))
        temporal_psnr = float(10 * np.log10(1.0 / max(float(np.mean((a - b) ** 2)), 1e-12))) if temporal_diff > 0 else 120.0
    else:
        temporal_diff = 0.0; temporal_psnr = 120.0
    ray0 = ray_stats_summary(outs["raystats0"], int(meta["width"] * meta["height"]))
    rayl = ray_stats_summary(outs["raystats_last"], int(meta["width"] * meta["height"]))
    temporal_flags = []
    for f in range(min(frames, len(last_frames))):
        temporal_flags.append({
            "frame": f, "temporal_hit": bool(last_frames[f].get("temporal_hit", False)),
            "temporal_invalidation": bool(last_frames[f].get("temporal_invalidation", False)),
            "queue_shadow": int(last_frames[f].get("queue_shadow", 0)),
            "queue_refl": int(last_frames[f].get("queue_refl", 0)),
            "queue_trans": int(last_frames[f].get("queue_trans", 0)),
            "compact_active": int(last_frames[f].get("active", 0)),
        })
    host_overheads = [tm["frame_wall_ms"][i] - tm["frame_gpu_ms"][i] for i in range(frames)]
    res = {
        "strategy": data["strategy"], "scene_meta": {
            "width": meta["width"], "height": meta["height"], "frames": meta["frames"],
            "target_px": meta.get("target_px", 2.0)},
        "config": {
            "repeats": data.get("repeats"), "warmup": data.get("warmup"),
            "local_size": data.get("local_size"),
            "queue_capacity": data.get("queue_capacity"),
            "persistent_groups": data.get("persistent_groups"),
            "max_lod": data.get("max_lod"), "hysteresis": data.get("hysteresis"),
            "skip_shadow": data.get("skip_shadow"), "skip_reflection": data.get("skip_reflection"),
            "pipeline_order": data.get("pipeline_order", []),
            "args": data.get("_args", []),
        },
        "gpu_ms": {
            "frame0": tm["frame_gpu_ms"][0] if frames else 0.0,
            "frame1": tm["frame_gpu_ms"][1] if frames > 1 else None,
            "frame2": tm["frame_gpu_ms"][2] if frames > 2 else None,
            "mean": tm["mean_gpu_ms"], "max": tm["max_gpu_ms"],
            "per_frame": tm["frame_gpu_ms"],
            "total_sequence": tm["total_gpu_ms"],
            "worst_case": float(max(tm["frame_gpu_ms"])) if tm["frame_gpu_ms"] else 0.0,
        },
        "wall_ms": {
            "frame0": tm["frame_wall_ms"][0] if frames else 0.0,
            "frame1": tm["frame_wall_ms"][1] if frames > 1 else None,
            "frame2": tm["frame_wall_ms"][2] if frames > 2 else None,
            "mean": float(np.mean(tm["frame_wall_ms"])) if frames else 0.0,
            "per_frame": tm["frame_wall_ms"],
            "total_sequence": tm["total_wall_ms"],
        },
        "host_scheduling_overhead_ms": {
            "frame0": host_overheads[0] if frames else 0.0,
            "frame2": host_overheads[2] if frames > 2 else None,
            "per_frame": host_overheads,
        },
        "passes_last_repeat": passes_frames,
        "passes_per_frame": [len(p) for p in passes_frames],
        "queue_submits_per_frame": [len(p) for p in passes_frames],
        "sync_events_per_frame": [len(p) + 1 for p in passes_frames],
        "counters": counters_frames,
        "quality": quality,
        "temporal_frame0_vs_frame1_mae": temporal_diff,
        "temporal_frame0_vs_frame1_psnr": temporal_psnr,
        "temporal_flags": temporal_flags,
        "ray_stats_frame0": ray0,
        "ray_stats_last": rayl,
        "gpu_memory_bytes": memory_bytes(meta, data["strategy"], data.get("queue_capacity")),
        "device": data.get("device", ""), "driver": data.get("driver", ""),
        "timestamp_period_ns": data.get("timestamp_period_ns"),
        "subprocess_wall_ms": data.get("_subprocess_wall_ms"),
    }
    if keep_outputs:
        res["_outputs"] = outs
    if baseline is not None:
        # add baseline metrics for convenience
        res["baseline_reference"] = baseline.get("label", "baseline_frame0")
    cleanup_outputs(data)
    return res


def capture_shader_stats(shader_manifest: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run one pipeline-creation pass per unique strategy with RADV_DEBUG=shaderstats
    and parse actual compiler register/spill/code-size stats."""
    stats: Dict[str, Any] = {}
    unique = {
        "baseline": "baseline", "front_to_back": "front_to_back",
        "hierarchical_pruning": "hierarchical_pruning", "adaptive_lod": "adaptive_lod",
        "active_compaction": "active_compaction", "persistent_queue": "persistent_queue",
        "wavefront": "wavefront", "combined": "combined", "temporal": "adaptive_lod",
        "frame_budget": "adaptive_lod",
    }
    # terrain scene meta required; use placeholder target; stats don't depend on scene
    meta = sl.build_scene_file("terrain", sl.scene_definitions()["terrain"], SCENE_DIR / "terrain.scene")
    for st in ["baseline", "front_to_back", "hierarchical_pruning", "adaptive_lod",
               "active_compaction", "persistent_queue", "wavefront", "combined"]:
        data = run_runner(str(SCENE_DIR / "terrain.scene"), meta, st, repeats=0, warmup=0,
                          frames_limit=1, hysteresis=1.0, radv_stats=True,
                          prefix_tag=f"stats_{st}")
        stats[st] = parse_radv_stats(data.get("_stderr", ""), data.get("pipeline_order", []))
        cleanup_outputs(data)
    for alias, src in unique.items():
        if alias not in stats:
            stats[alias] = stats[src]
    return stats


# ---------------------------------------------------------------------------
# Production runtime audit (existing path, read-only context)
# ---------------------------------------------------------------------------
def production_audit() -> Dict[str, Any]:
    bin_path = ROOT / "build" / "sdfc"
    rows = []
    for alg in ["none", "hybrid", "adaptive", "xdf"]:
        asset = ROOT / "assets" / "algorithms" / f"{alg}.sdfc"
        out_png = Path(f"/tmp/opencode/sched_prod_{alg}.png")
        cmd = [str(bin_path), "render", "--asset", str(asset), "--out", str(out_png),
               "--width", "640", "--height", "480", "--lod", "auto", "--target-px", "1.0",
               "--profile-batches", "3", "--profile-frames", "2"]
        t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        wall = (time.perf_counter() - t0) * 1000.0
        text = (r.stdout or "") + "\n" + (r.stderr or "")
        prof = re.search(r"^RenderProfile (.*)$", text, flags=re.M)
        row: Dict[str, Any] = {
            "algorithm": alg, "asset": f"assets/algorithms/{alg}.sdfc",
            "asset_bytes": asset.stat().st_size if asset.exists() else 0,
            "returncode": r.returncode, "subprocess_wall_ms": wall,
        }
        if prof:
            kv = dict(re.findall(r"([A-Za-z0-9_]+)=([^\s]+)", prof.group(1)))
            for k, v in kv.items():
                try:
                    row[k] = int(v) if re.fullmatch(r"[+-]?\d+", v) else float(v)
                except Exception:
                    row[k] = v
            row["render_profile_line"] = prof.group(1)
        if r.returncode != 0:
            row["error"] = text[-500:]
        rows.append(row)
    rt_src = (ROOT / "src" / "runtime" / "Runtime.cpp").read_text()
    ray_src = (ROOT / "shaders" / "raymarch.comp").read_text()
    audit = {
        "inspected_files": [
            "src/runtime/Runtime.cpp", "src/runtime/Runtime.hpp", "src/app/main.cpp",
            "shaders/raymarch.comp", "shaders/field_query.comp", "shaders/lod_select.comp",
            "shaders/lod_activate.comp", "shaders/common/*.glsl",
            "assets/algorithms/comparison.json", "assets/calibration/current.json",
            "tools/report_prototypes/traversal/run_prototype.py",
            "tools/report_prototypes/runtime/run_prototype.py",
            "docs/ARCHITECTURE.md", "docs/FORMAT.md",
        ],
        "production_dispatch_order": [
            "lod_select.comp (node-parallel dispatch ceil(nodeCount/64))",
            "lod_activate.comp (node-parallel dispatch ceil(nodeCount/64))",
            "raymarch.comp (8x8 pixel workgroups; primary + inline secondary/material/shadow/reflection/refraction)",
        ],
        "synchronization_map": {
            "host_to_device": "host-mapped RuntimeParams / RenderSettings / asset buffers; per-frame Host->Compute memory barrier before LOD/raymarch",
            "device_stages": "compute barriers between lod_select -> lod_activate -> raymarch; raymarch writes pixels/pick/stats",
            "device_to_host": "endSingleTime queue wait + Compute->Host barrier; host copies full pixels/pick/stats each frame",
            "profiling": "Vulkan timestamp queries around lod_select, lod_activate and raymarch when device timestamp support exists",
            "counts_in_Runtime.cpp": {
                "vkCmdPipelineBarrier": rt_src.count("vkCmdPipelineBarrier"),
                "vkQueueSubmit": rt_src.count("vkQueueSubmit"),
                "vkCmdDispatch": rt_src.count("vkCmdDispatch"),
                "timestamp_writes": rt_src.count("writeTimestamp"),
            },
        },
        "existing_execution_mechanisms": [
            "node-parallel LOD selection/activation passes",
            "one-ray-per-pixel primary raymarch compute dispatch (8x8 workgroups)",
            "inline secondary shadow/reflection/transmission queries inside raymarch material path",
            "host tiled-band submission (--tile-bands) and profile batches/frames CLI",
            "GPU runtime counters, field-query batch dispatch and continuous LOD motion/time",
            "CPU prototype octree hierarchy-first traversal (Prompt SAIT) and runtime tensor-train direct/cache policy prototype",
        ],
        "gaps": [
            "no active-ray compaction or persistent/wavefront primary work queue in production raymarch",
            "no cross-ray scheduling or priority queue; every pixel always evaluates full material/secondary work",
            "no frame-budget controller or progressive refinement scheduling",
            "no validated frame-to-frame hit/LOD cache in production runtime beyond temporal LOD transitions/hysteresis state",
            "secondary rays are executed inline per primary ray; no query-type compaction/wavefront scheduler",
        ],
        "production_profile_rows": rows,
        "protocol_note": "These production rabbit profiles use the existing 640x480 production renderer and are audit/context only; they are never merged with the controlled runtime-scheduler scene matrix.",
    }
    return audit


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------
def main() -> Dict[str, Any]:
    t_start = time.perf_counter()
    phase_sec: Dict[str, float] = {}
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    print("[sched] compiling shaders and runner...")
    t0 = time.perf_counter()
    build_info = compile_runner_and_shaders()
    phase_sec["compile"] = time.perf_counter() - t0
    print("[sched] building controlled scene library...")
    t0 = time.perf_counter()
    scene_meta = sl.build_all(SCENE_DIR)
    for name in SCENES:
        scene_meta[name]["scene_file"] = str(SCENE_DIR / f"{name}.scene")
    phase_sec["scenes"] = time.perf_counter() - t0
    print("[sched] auditing production runtime profiles...")
    t0 = time.perf_counter()
    audit = production_audit()
    phase_sec["audit"] = time.perf_counter() - t0
    print("[sched] capturing RADV shader register/spill stats...")
    t0 = time.perf_counter()
    radv_stats = capture_shader_stats(build_info["shaders"])
    phase_sec["radv_stats"] = time.perf_counter() - t0

    # Main matrix: baseline then other strategies; baseline arrays held for quality reference.
    print("[sched] running main 10-scene x strategy matrix (3-frame sequence each)...")
    t0 = time.perf_counter()
    baseline_outputs: Dict[str, Dict[str, Any]] = {}
    baseline_run_records: Dict[str, Dict[str, Any]] = {}
    main_records: Dict[str, Dict[str, Dict[str, Any]]] = {s: {} for s in SCENES}
    pass_rows: List[Dict[str, Any]] = []

    for scene in SCENES:
        meta = scene_meta[scene]
        # baseline first
        data = run_runner(meta["scene_file"], meta, "baseline", repeats=4, warmup=2, frames_limit=3,
                          hysteresis=0.0, target_px=meta["target_px"], prefix_tag=f"main_{scene}_baseline")
        # keep outputs for quality + gallery
        outs = load_outputs(data, 3)
        baseline_outputs[scene] = outs
        # summarize custom with baseline=None (self reference) but keep quality self
        rec = summarize_run(data, meta, baseline=None)
        rec["quality"] = {}
        for f in range(3):
            rec["quality"][f"frame{f}"] = image_metrics(outs["pixels"][f], outs["depth"][f], outs["pixels"][f], outs["depth"][f])
        rec["quality_self_frame0"] = rec["quality"]["frame0"]
        rec["quality_self_frame2"] = rec["quality"]["frame2"]
        rec["shader_stats_radv"] = radv_stats["baseline"]
        baseline_run_records[scene] = rec
        main_records[scene]["baseline"] = rec
        for f in range(3):
            for p in rec["passes_last_repeat"][f]:
                pass_rows.append({"scene": scene, "strategy": "baseline", "pass": p["name"],
                                  "gpu_ms": float(p["gpu_ms"]), "meta": meta, "frame": f})
        cleanup_outputs(data)

        for strat in MAIN_STRATEGIES:
            if strat == "baseline":
                continue
            extra: List[str] = []
            hyst = 1.0 if strat in ("adaptive_lod", "temporal", "combined") else 0.0
            data = run_runner(meta["scene_file"], meta, strat, repeats=4, warmup=2, frames_limit=3,
                              hysteresis=hyst, target_px=meta["target_px"],
                              prefix_tag=f"main_{scene}_{strat}")
            ref = {"pixels": baseline_outputs[scene]["pixels"], "depth": baseline_outputs[scene]["depth"]}
            rec = summarize_run(data, meta, baseline=ref)
            rec["shader_stats_radv"] = radv_stats[strat]
            main_records[scene][strat] = rec
            for f in range(3):
                for p in rec["passes_last_repeat"][f]:
                    pass_rows.append({"scene": scene, "strategy": strat, "pass": p["name"],
                                      "gpu_ms": float(p["gpu_ms"]), "meta": meta, "frame": f})
            cleanup_outputs(data)
        print(f"  scene {scene}: baseline {baseline_run_records[scene]['gpu_ms']['frame0']:.3f} ms; " +
              ", ".join(f"{s}={main_records[scene][s]['gpu_ms']['frame0']:.3f}" for s in MAIN_STRATEGIES if s != 'baseline'))
    phase_sec["main_matrix"] = time.perf_counter() - t0

    # Save baseline scene frame0 renders as PNG + montage later.
    gallery_dir = Path("/tmp/opencode/sched_gallery"); gallery_dir.mkdir(parents=True, exist_ok=True)
    gallery_imgs = []
    for scene in SCENES:
        px = baseline_outputs[scene]["pixels"][0]
        rgba = np.zeros((S_HEIGHT, S_WIDTH, 3), dtype=np.uint8)
        rgba[..., 0] = (px & 255).astype(np.uint8)
        rgba[..., 1] = ((px >> 8) & 255).astype(np.uint8)
        rgba[..., 2] = ((px >> 16) & 255).astype(np.uint8)
        Image.fromarray(rgba).save(gallery_dir / f"{scene}.png")
        gallery_imgs.append((scene, rgba))

    # Temporal smooth-camera stability experiment (one snapshot per scene reused
    # for timings, quality and frame-to-frame flicker; never reuses stale cache).
    print("[sched] running smooth-camera temporal stability experiment...")
    t0 = time.perf_counter()
    defs = sl.scene_definitions()
    temporal_rows = []
    temporal_sequences: Dict[str, Dict[str, Any]] = {}
    def frame_deltas(pix: np.ndarray, frames: int) -> float:
        arr = [unpack_pixels(pix[f]) for f in range(frames)]
        return float(np.mean([np.mean(np.abs(arr[f + 1] - arr[f])) for f in range(frames - 1)])) if frames > 1 else 0.0
    for scene in TEMPORAL_SCENES:
        smooth_path = SCENE_DIR / f"{scene}_smooth.scene"
        smooth_meta = sl.build_smooth_scene(scene, defs[scene], smooth_path, frames=8)
        smooth_meta["scene_file"] = str(smooth_path)
        smooth_meta["target_px"] = scene_meta[scene]["target_px"]
        bdata = run_runner(str(smooth_path), smooth_meta, "baseline", repeats=3, warmup=2, frames_limit=8,
                           target_px=smooth_meta["target_px"], prefix_tag=f"smooth_{scene}_baseline")
        brec = summarize_run(bdata, smooth_meta, baseline=None, keep_outputs=True)
        bouts = brec.pop("_outputs")
        bframes = bouts["pixels"]
        bflick = frame_deltas(bframes, 8)
        brec["flicker_mae"] = bflick
        brec["quality_self"] = {f"frame{f}": image_metrics(bouts["pixels"][f], bouts["depth"][f], bouts["pixels"][f], bouts["depth"][f]) for f in range(8)}
        scene_res = {"scene": scene, "baseline": brec, "strategies": {}}
        for label, strat, hyst in [("adaptive_no_hysteresis", "adaptive_lod", 0.0),
                                   ("adaptive_hysteresis", "adaptive_lod", 1.0),
                                   ("temporal_hysteresis", "temporal", 1.0)]:
            data = run_runner(str(smooth_path), smooth_meta, strat, repeats=3, warmup=2, frames_limit=8,
                              hysteresis=hyst, target_px=smooth_meta["target_px"],
                              prefix_tag=f"smooth_{scene}_{label}")
            rec = summarize_run(data, smooth_meta,
                                baseline={"pixels": bframes, "depth": bouts["depth"]},
                                keep_outputs=True)
            outs = rec.pop("_outputs")
            sflick = frame_deltas(outs["pixels"], 8)
            lod_changes_total = sum(c.get("lod_changes", 0) for c in rec["counters"])
            temporal_hits = sum(1 for tf in rec["temporal_flags"] if tf.get("temporal_hit"))
            scene_res["strategies"][label] = {
                "strategy": strat, "hysteresis": hyst,
                "gpu_ms_frame0": rec["gpu_ms"]["frame0"], "gpu_ms_mean": rec["gpu_ms"]["mean"],
                "gpu_ms_per_frame": rec["gpu_ms"]["per_frame"],
                "wall_ms_mean": rec["wall_ms"]["mean"],
                "lod_changes_total": lod_changes_total,
                "temporal_hits": temporal_hits,
                "temporal_invalidations": sum(1 for tf in rec["temporal_flags"] if tf.get("temporal_invalidation")),
                "quality": rec["quality"],
                "flicker_mae": sflick,
                "flicker_ratio_vs_baseline": sflick / max(bflick, 1e-9),
                "counters_mean": {k: float(np.mean([c.get(k, 0) for c in rec["counters"]])) for k in ("field_samples", "primitive_evals", "node_tests", "lod_changes")},
                "ray_stats_frame0": rec["ray_stats_frame0"],
            }
        temporal_sequences[scene] = scene_res
        temporal_rows.append({
            "scene": scene,
            "baseline_flicker_mae": bflick,
            "baseline_gpu_mean_ms": brec["gpu_ms"]["mean"],
            "strategies": {k: {"flicker_mae": v["flicker_mae"],
                               "flicker_ratio_vs_baseline": v["flicker_ratio_vs_baseline"],
                               "lod_changes_total": v["lod_changes_total"],
                               "gpu_ms_mean": v["gpu_ms_mean"],
                               "gpu_ms_per_frame": v["gpu_ms_per_frame"],
                               "psnr_mean": float(np.mean([q["psnr_db"] for q in v["quality"].values()])),
                               "quality": v["quality"]}
                           for k, v in scene_res["strategies"].items()},
        })
    phase_sec["temporal_smooth"] = time.perf_counter() - t0

    # Plan calibration rows (6 candidate plans x 10 scenes, frame0 static)
    print("[sched] calibrating adaptive plan costs across plans and scenes...")
    t0 = time.perf_counter()
    plan_rows = []
    plan_cache_records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for scene in SCENES:
        meta = scene_meta[scene]
        ref = {"pixels": baseline_outputs[scene]["pixels"], "depth": baseline_outputs[scene]["depth"]}
        for plan in sm.PLAN_CATALOG:
            args = sm.plan_runner_args(plan)
            data = run_runner(meta["scene_file"], meta, "frame_budget", extra_args=args,
                              repeats=3, warmup=2, frames_limit=1, hysteresis=1.0,
                              target_px=meta["target_px"], prefix_tag=f"plan_{scene}_{plan['name']}")
            rec = summarize_run(data, meta, baseline={"pixels": ref["pixels"][:1], "depth": ref["depth"][:1]})
            row = {
                "scene": scene, "plan": dict(plan), "gpu_ms": rec["gpu_ms"]["frame0"],
                "wall_ms": rec["wall_ms"]["frame0"], "quality": rec["quality"]["frame0"],
                "counters": rec["counters"][0], "predicted_placeholder": 0.0,
                "meta": meta,
            }
            plan_rows.append(row)
            plan_cache_records[(scene, plan["name"])] = rec
            cleanup_outputs(data)
    phase_sec["plan_calibration"] = time.perf_counter() - t0

    # Fit cost models
    print("[sched] fitting calibrated scheduling cost models...")
    cost_model = sm.LinearPassCostModel()
    cost_model.fit(pass_rows, plan_rows, TRAIN_SCENES, TEST_SCENES, lam=0.5)
    MODEL_PATH.write_text(json.dumps(cost_model.to_dict(), indent=2) + "\n")
    planner = sm.BudgetPlanner(cost_model)

    # Main frame_budget strategy row at 60% of baseline stable GPU time
    print("[sched] running main frame-budget strategy rows...")
    t0 = time.perf_counter()
    budget_main_rows = []
    for scene in SCENES:
        meta = scene_meta[scene]
        base_ms = baseline_run_records[scene]["gpu_ms"]["frame0"]
        budget = max(base_ms * 0.60, 0.05)
        plan_dec = planner.plan(meta, budget)
        plan = plan_dec["selected_plan"]
        args = sm.plan_runner_args(plan)
        data = run_runner(meta["scene_file"], meta, "frame_budget", extra_args=args,
                          repeats=4, warmup=2, frames_limit=3, hysteresis=1.0,
                          target_px=meta["target_px"], prefix_tag=f"main_{scene}_frame_budget")
        ref = {"pixels": baseline_outputs[scene]["pixels"], "depth": baseline_outputs[scene]["depth"]}
        rec = summarize_run(data, meta, baseline=ref)
        rec["shader_stats_radv"] = radv_stats["frame_budget"]
        rec["budget_plan"] = plan_dec
        rec["budget_actual_frame0_ms"] = rec["gpu_ms"]["frame0"]
        rec["budget_overrun_ms"] = max(0.0, rec["gpu_ms"]["frame0"] - budget)
        rec["budget_overrun_fraction"] = max(0.0, rec["gpu_ms"]["frame0"] / max(budget, 1e-9) - 1.0)
        rec["budget_compliant"] = bool(rec["gpu_ms"]["frame0"] <= budget * 1.05)
        main_records[scene]["frame_budget"] = rec
        budget_main_rows.append({"scene": scene, "budget_ms": budget, "plan": plan["name"],
                                 "predicted_ms": plan_dec["predicted_gpu_ms"],
                                 "actual_ms": rec["gpu_ms"]["frame0"], "budget_exhausted": plan_dec["budget_exhausted"],
                                 "overrun_ms": rec["budget_overrun_ms"], "compliant": rec["budget_compliant"],
                                 "quality": rec["quality"].get("frame0", {}),
                                 "deferred_shadow_events": rec["counters"][0].get("deferred_shadow", 0),
                                 "deferred_reflection_events": rec["counters"][0].get("deferred_reflection", 0),
                                 "deferred_transmission_events": rec["counters"][0].get("deferred_transmission", 0),
                                 "passes_per_frame": rec["passes_per_frame"][0],
                                 "sync_events_per_frame": rec["sync_events_per_frame"][0]})
        for f in range(3):
            for p in rec["passes_last_repeat"][f]:
                pass_rows.append({"scene": scene, "strategy": "frame_budget", "pass": p["name"],
                                  "gpu_ms": float(p["gpu_ms"]), "meta": meta, "frame": f})
        cleanup_outputs(data)
    phase_sec["budget_main"] = time.perf_counter() - t0

    # Budget sweep on held-out scenes at fractions of baseline stable GPU
    print("[sched] running frame-budget sweep on held-out scenes...")
    t0 = time.perf_counter()
    budget_sweep_rows = []
    budget_sweep_scenes = TEST_SCENES
    fractions = [0.35, 0.50, 0.65, 0.80, 1.00]
    for scene in budget_sweep_scenes:
        meta = scene_meta[scene]
        base_ms = baseline_run_records[scene]["gpu_ms"]["frame0"]
        ref = {"pixels": baseline_outputs[scene]["pixels"], "depth": baseline_outputs[scene]["depth"]}
        for frac in fractions:
            budget = max(base_ms * frac, 0.05)
            plan_dec = planner.plan(meta, budget)
            plan = plan_dec["selected_plan"]
            args = sm.plan_runner_args(plan)
            data = run_runner(meta["scene_file"], meta, "frame_budget", extra_args=args,
                              repeats=3, warmup=2, frames_limit=1, hysteresis=1.0,
                              target_px=meta["target_px"], prefix_tag=f"budget_{scene}_{frac}")
            rec = summarize_run(data, meta, baseline={"pixels": ref["pixels"][:1], "depth": ref["depth"][:1]})
            actual = rec["gpu_ms"]["frame0"]
            budget_sweep_rows.append({
                "scene": scene, "fraction_of_baseline": frac, "budget_ms": budget,
                "selected_plan": plan["name"], "predicted_gpu_ms": plan_dec["predicted_gpu_ms"],
                "actual_gpu_ms": actual, "actual_wall_ms": rec["wall_ms"]["frame0"],
                "budget_exhausted": plan_dec["budget_exhausted"],
                "mandatory_executed": True,
                "overrun_ms": max(0.0, actual - budget),
                "overrun_fraction": max(0.0, actual / max(budget, 1e-9) - 1.0),
                "compliant_within_5pct": bool(actual <= budget * 1.05),
                "deferred_low_priority": plan_dec["deferred_low_priority"],
                "quality_vs_baseline": rec["quality"]["frame0"],
                "field_samples": rec["counters"][0].get("field_samples", 0),
                "primitive_evals": rec["counters"][0].get("primitive_evals", 0),
                "deferred_shadow_events": rec["counters"][0].get("deferred_shadow", 0),
                "deferred_reflection_events": rec["counters"][0].get("deferred_reflection", 0),
                "deferred_transmission_events": rec["counters"][0].get("deferred_transmission", 0),
                "gpu_ms": actual,
                "plan_priority": plan["priority"],
                "passes_per_frame": rec["passes_per_frame"][0],
                "sync_events_per_frame": rec["sync_events_per_frame"][0],
            })
            cleanup_outputs(data)
    phase_sec["budget_sweep"] = time.perf_counter() - t0

    # Adversarial / correctness checks: queue overflow fallback + missing output etc.
    print("[sched] running queue-overflow and adversarial checks...")
    t0 = time.perf_counter()
    adv_checks: List[Dict[str, Any]] = []
    # active compaction queue overflow (capacity 16 on terrain frame0)
    meta = scene_meta["terrain"]
    data = run_runner(meta["scene_file"], meta, "active_compaction", queue_capacity=16,
                      repeats=2, warmup=1, frames_limit=1, target_px=meta["target_px"],
                      prefix_tag="adv_compact_overflow")
    rec = summarize_run(data, meta, baseline={"pixels": baseline_outputs["terrain"]["pixels"][:1],
                                              "depth": baseline_outputs["terrain"]["depth"][:1]})
    c = rec["counters"][0]
    adv_checks.append({
        "name": "active_compaction_queue_overflow_capacity16",
        "strategy": "active_compaction", "scene": "terrain", "queue_capacity": 16,
        "queue_overflow": c.get("queue_overflow", 0), "inline_fallbacks": c.get("compact_inline_fallback", 0),
        "primary_quality": rec["quality"]["frame0"],
        "primary_visibility_preserved": bool(rec["quality"]["frame0"]["hit_iou"] > 0.999),
        "all_geometry_processed": bool(c.get("compact_inline_fallback", 0) == c.get("queue_overflow", 0)),
    })
    cleanup_outputs(data)
    # wavefront secondary queue overflow
    meta = scene_meta["transparent_reflective"]
    data = run_runner(meta["scene_file"], meta, "wavefront", queue_capacity=8,
                      repeats=2, warmup=1, frames_limit=1, target_px=meta["target_px"],
                      prefix_tag="adv_wavefront_overflow")
    rec = summarize_run(data, meta, baseline={"pixels": baseline_outputs["transparent_reflective"]["pixels"][:1],
                                              "depth": baseline_outputs["transparent_reflective"]["depth"][:1]})
    c = rec["counters"][0]
    qo = c.get("queue_overflow", 0)
    # total secondary queries fallback inline when overflow; quality should stay close to baseline
    adv_checks.append({
        "name": "wavefront_secondary_queue_overflow_capacity8",
        "strategy": "wavefront", "scene": "transparent_reflective", "queue_capacity": 8,
        "queue_overflow": qo,
        "queued_shadow": c.get("queue_shadow", 0), "queued_refl": c.get("queue_reflection", 0),
        "queued_trans": c.get("queue_transmission", 0),
        "secondary_queries": c.get("shadow_queries", 0) + c.get("reflection_queries", 0) + c.get("transmission_queries", 0),
        "primary_quality": rec["quality"]["frame0"],
        "primary_visibility_preserved": bool(rec["quality"]["frame0"]["hit_iou"] > 0.999 and rec["quality"]["frame0"]["psnr_db"] > 40.0),
        "overflow_handled_inline": bool(qo > 0 and rec["quality"]["frame0"]["psnr_db"] > 40.0),
    })
    cleanup_outputs(data)
    phase_sec["adversarial"] = time.perf_counter() - t0

    # Representative render/diff tiles for visual validation (untimed capture, frame0).
    print("[sched] capturing representative quality render/diff tiles...")
    t0 = time.perf_counter()
    quality_scenes = ["terrain", "transparent_reflective", "high_detail_foreground", "rapid_camera"]
    quality_capture: Dict[str, Dict[str, Any]] = {}
    for scene in quality_scenes:
        meta = scene_meta[scene]
        quality_capture[scene] = {}
        specs = [("adaptive_lod", "adaptive_lod", 1.0, []),
                 ("combined", "combined", 1.0, [])]
        plan = main_records[scene]["frame_budget"]["budget_plan"]["selected_plan"]
        specs.append(("frame_budget", "frame_budget", 1.0, sm.plan_runner_args(plan)))
        for label, strat, hyst, extra in specs:
            data = run_runner(meta["scene_file"], meta, strat, extra_args=extra,
                              repeats=0, warmup=0, frames_limit=1, hysteresis=hyst,
                              target_px=meta["target_px"], prefix_tag=f"quality_{scene}_{label}")
            outs = load_outputs(data, 1)
            quality_capture[scene][label] = {
                "pixels": outs["pixels"][0].copy(),
                "depth": outs["depth"][0].copy(),
                "gpu_ms": main_records[scene][strat]["gpu_ms"]["frame0"],
                "quality": main_records[scene][strat]["quality"]["frame0"],
                "strategy": strat,
            }
            cleanup_outputs(data)
    phase_sec["quality_captures"] = time.perf_counter() - t0

    # GPU mapping granularity sweep: workgroup sizes 32/64/128 and persistent group pool sizes.
    print("[sched] running workgroup/persistent-group mapping sweep...")
    t0 = time.perf_counter()
    mapping_rows: List[Dict[str, Any]] = []
    map_scenes = ["terrain", "vegetation", "high_detail_foreground"]
    wg_dirs = {32: Path(str(SHADER_OUT) + "_wg32"), 64: SHADER_OUT, 128: Path(str(SHADER_OUT) + "_wg128")}
    for scene in map_scenes:
        meta = scene_meta[scene]
        ref = {"pixels": baseline_outputs[scene]["pixels"][:1], "depth": baseline_outputs[scene]["depth"][:1]}
        for strat in ("baseline", "hierarchical_pruning", "adaptive_lod"):
            for wg in (32, 64, 128):
                data = run_runner(meta["scene_file"], meta, strat, repeats=4, warmup=2, frames_limit=1,
                                  hysteresis=0.0, target_px=meta["target_px"],
                                  shaders_dir=wg_dirs[wg], local_size=wg,
                                  prefix_tag=f"map_{scene}_{strat}_wg{wg}")
                rec = summarize_run(data, meta, baseline=ref if strat != "baseline" else None)
                mapping_rows.append({
                    "kind": "workgroup_size", "scene": scene, "strategy": strat,
                    "local_size": wg, "gpu_ms_frame0": rec["gpu_ms"]["frame0"],
                    "wall_ms_frame0": rec["wall_ms"]["frame0"],
                    "passes_per_frame": rec["passes_per_frame"][0],
                    "quality": rec["quality"].get("frame0", {}),
                })
                cleanup_outputs(data)
        for groups in (16, 64, 256):
            data = run_runner(meta["scene_file"], meta, "persistent_queue", repeats=4, warmup=2,
                              frames_limit=1, persistent_groups=groups, target_px=meta["target_px"],
                              prefix_tag=f"map_{scene}_persistent_g{groups}")
            rec = summarize_run(data, meta, baseline=ref)
            mapping_rows.append({
                "kind": "persistent_groups", "scene": scene, "strategy": "persistent_queue",
                "persistent_groups": groups, "gpu_ms_frame0": rec["gpu_ms"]["frame0"],
                "wall_ms_frame0": rec["wall_ms"]["frame0"],
                "passes_per_frame": rec["passes_per_frame"][0],
                "quality": rec["quality"].get("frame0", {}),
            })
            cleanup_outputs(data)
    phase_sec["mapping_sweep"] = time.perf_counter() - t0

    # Summaries, checks, model diagnostics
    adaptive_plan_rows = plan_rows
    # add pass rows from budget main before refit diagnostics? pass model already fit; budget main not needed for fit
    print("[sched] assembling metrics and figures...")
    t0 = time.perf_counter()

    # Strategy summary across scenes
    strat_summary = {}
    for strat in STRATEGIES:
        recs = [main_records[s][strat] for s in SCENES]
        g0 = [r["gpu_ms"]["frame0"] for r in recs]
        g1 = [r["gpu_ms"]["frame1"] for r in recs]
        g2 = [r["gpu_ms"]["frame2"] for r in recs]
        wmean = [r["wall_ms"]["mean"] for r in recs]
        q0 = [r["quality"]["frame0"] for r in recs]
        q2 = [r["quality"]["frame2"] for r in recs]
        fields0 = [r["counters"][0].get("field_samples", 0) for r in recs]
        prims0 = [r["counters"][0].get("primitive_evals", 0) for r in recs]
        qov = [r["counters"][0].get("queue_overflow", 0) for r in recs]
        qpush = [r["counters"][0].get("queue_pushes", 0) for r in recs]
        dshad = [r["counters"][0].get("deferred_shadow", 0) for r in recs]
        drefl = [r["counters"][0].get("deferred_reflection", 0) for r in recs]
        activefrac = [r["ray_stats_frame0"]["active_fraction"] for r in recs]
        divsteps = [r["ray_stats_frame0"]["divergence_proxy_steps_p95_over_mean"] for r in recs]
        divfield = [r["ray_stats_frame0"]["divergence_proxy_field_p95_over_mean"] for r in recs]
        passes0 = [r["passes_per_frame"][0] if r.get("passes_per_frame") else 0 for r in recs]
        host_over = [r["host_scheduling_overhead_ms"]["frame0"] for r in recs]
        base_g0 = [main_records[s]["baseline"]["gpu_ms"]["frame0"] for s in SCENES]
        base_g2 = [main_records[s]["baseline"]["gpu_ms"]["frame2"] for s in SCENES]
        speedups0 = [b / max(a, 1e-9) for a, b in zip(g0, base_g0)]
        speedups2 = [b / max(a, 1e-9) for a, b in zip(g2, base_g2)]
        vgprs = [p.get("vgprs", 0) for p in radv_stats[strat] if "vgprs" in p]
        spills = [p.get("spilled_vgprs", 0) for p in radv_stats[strat] if "spilled_vgprs" in p]
        sgprs = [p.get("sgprs", 0) for p in radv_stats[strat] if "sgprs" in p]
        sspills = [p.get("spilled_sgprs", 0) for p in radv_stats[strat] if "spilled_sgprs" in p]
        codes = [p.get("code_size_bytes", 0) for p in radv_stats[strat] if "code_size_bytes" in p]
        strat_summary[strat] = {
            "mean_gpu_ms_frame0": float(np.mean(g0)), "median_gpu_ms_frame0": float(np.median(g0)),
            "mean_gpu_ms_frame1_static_cache": float(np.mean([x for x in g1 if x is not None])),
            "mean_gpu_ms_frame2_rapid": float(np.mean(g2)),
            "worst_case_gpu_ms": float(np.max(g2)),
            "mean_wall_ms": float(np.mean(wmean)),
            "mean_host_overhead_ms": float(np.mean(host_over)),
            "mean_speedup_vs_baseline_frame0": float(np.mean(speedups0)),
            "geomean_speedup_vs_baseline_frame0": float(np.exp(np.mean(np.log(np.maximum(speedups0, 1e-9))))),
            "mean_speedup_vs_baseline_rapid": float(np.mean(speedups2)),
            "mean_psnr_db_frame0": float(np.mean([q["psnr_db"] for q in q0])),
            "mean_psnr_db_frame2": float(np.mean([q["psnr_db"] for q in q2])),
            "mean_rgb_mae_frame0": float(np.mean([q["rgb_mae"] for q in q0])),
            "mean_hit_iou_frame0": float(np.mean([q["hit_iou"] for q in q0])),
            "mean_depth_rmse_frame0": float(np.mean([q["depth_rmse"] for q in q0])),
            "mean_field_samples_frame0": float(np.mean(fields0)),
            "mean_primitive_evals_frame0": float(np.mean(prims0)),
            "queue_overflows_total": int(sum(qov)),
            "mean_queue_pushes_frame0": float(np.mean(qpush)),
            "mean_deferred_shadow_frame0": float(np.mean(dshad)),
            "mean_deferred_reflection_frame0": float(np.mean(drefl)),
            "mean_active_ray_fraction_primary": float(np.mean(activefrac)),
            "mean_divergence_steps_p95_over_mean": float(np.mean(divsteps)),
            "mean_divergence_field_p95_over_mean": float(np.mean(divfield)),
            "mean_passes_per_frame0": float(np.mean(passes0)),
            "max_sgprs": int(max(sgprs)) if sgprs else 0,
            "spilled_sgprs_total": int(sum(sspills)),
            "max_vgprs": int(max(vgprs)) if vgprs else 0,
            "spilled_vgprs_total": int(sum(spills)),
            "max_code_size_bytes": int(max(codes)) if codes else 0,
            "gpu_memory_bytes_median": int(np.median([r["gpu_memory_bytes"] for r in recs])),
            "radv_shader_stats": radv_stats[strat],
        }
    # checks
    base_recs = [main_records[s]["baseline"] for s in SCENES]
    all_exact_ok = all(
        main_records[s]["persistent_queue"]["quality"]["frame0"]["hit_iou"] > 0.999 and
        main_records[s]["persistent_queue"]["quality"]["frame0"]["psnr_db"] > 45.0
        for s in SCENES
    )
    hierarchy_ok = all(
        main_records[s]["hierarchical_pruning"]["quality"]["frame0"]["psnr_db"] > 40.0 and
        main_records[s]["hierarchical_pruning"]["quality"]["frame0"]["hit_iou"] > 0.98
        for s in SCENES
    )
    checks = {
        "all_scenes_built": len(scene_meta) == 10,
        "all_10_strategies_measured": all(all(s in main_records[sc] for s in STRATEGIES) for sc in SCENES),
        "all_persistent_queue_outputs_match_baseline_within_45dB": all_exact_ok,
        "all_hierarchical_outputs_above_40dB_and_0.98_IoU": hierarchy_ok,
        "overflow_checks_preserve_primary_visibility": all(c.get("primary_visibility_preserved") for c in adv_checks),
        "cost_model_plan_heldout_has_rows": bool(cost_model.diagnostics.get("plan_metrics", {}).get("heldout", {}).get("rows", 0) > 0),
        "temporal_static_reuse_detected": any(
            main_records[s]["temporal"]["temporal_flags"][1]["temporal_hit"] for s in SCENES),
        "temporal_rapid_camera_invalidates": all(
            main_records[s]["temporal"]["temporal_flags"][2]["temporal_invalidation"] for s in SCENES),
        "budget_sweep_mandatory_always_executed": all(r["mandatory_executed"] for r in budget_sweep_rows),
        "temporal_static_reuse_zero_gpu_frame1": all(
            abs(float(main_records[s]["temporal"]["gpu_ms"]["frame1"] or 0.0)) <= 1e-9 for s in SCENES),
        "workgroup_variants_compiled_and_valid": all(
            v["compiled"] and v["valid"] for v in build_info.get("workgroup_variants", [])),
        "mapping_sweep_complete": len(mapping_rows) == 36,
        "all_mapping_persistent_outputs_visible": all(
            r["quality"].get("hit_iou", 0.0) > 0.999 for r in mapping_rows
            if r["kind"] == "persistent_groups"),
        "transparent_scene_transmission_executed": all(
            main_records["transparent_reflective"][st]["counters"][0].get("transmission_queries", 0) > 0
            for st in STRATEGIES),
    }

    # Figures
    figures = make_figures(scene_meta, main_records, strat_summary, budget_sweep_rows,
                           budget_main_rows, temporal_sequences, temporal_rows,
                           plan_rows, cost_model, adv_checks, gallery_imgs, radv_stats,
                           quality_capture, mapping_rows, baseline_outputs)

    total_sec = time.perf_counter() - t_start
    phase_sec["figures"] = time.perf_counter() - t0
    phase_sec["total"] = total_sec

    # Curate headline metrics
    def mean_of(strat, key): return strat_summary[strat][key]
    best_gpu_strategy = min(STRATEGIES, key=lambda s: mean_of(s, "mean_gpu_ms_frame0"))
    quality_strategies = [s for s in STRATEGIES if mean_of(s, "mean_psnr_db_frame0") >= 40.0]
    best_high_quality = min(quality_strategies, key=lambda s: mean_of(s, "mean_gpu_ms_frame0"))
    metrics = {
        "Scenes / strategies": f"{len(SCENES)} scenes / {len(STRATEGIES)} strategies (3-frame stable+static+rapid sequences)",
        "Baseline mean GPU ms/frame (frame0)": round(mean_of("baseline", "mean_gpu_ms_frame0"), 4),
        "Best mean GPU frame0 strategy": f"{best_gpu_strategy} ({mean_of(best_gpu_strategy, 'mean_gpu_ms_frame0'):.4f} ms, x{mean_of(best_gpu_strategy, 'geomean_speedup_vs_baseline_frame0'):.2f} geomean)",
        "Best >=40 dB mean GPU strategy": f"{best_high_quality} ({mean_of(best_high_quality, 'mean_gpu_ms_frame0'):.4f} ms, PSNR {mean_of(best_high_quality, 'mean_psnr_db_frame0'):.2f} dB, x{mean_of(best_high_quality, 'geomean_speedup_vs_baseline_frame0'):.2f})",
        "Hierarchical pruning mean GPU / speedup": f"{mean_of('hierarchical_pruning','mean_gpu_ms_frame0'):.4f} ms / x{mean_of('hierarchical_pruning','geomean_speedup_vs_baseline_frame0'):.2f}",
        "Adaptive LOD mean GPU / speedup": f"{mean_of('adaptive_lod','mean_gpu_ms_frame0'):.4f} ms / x{mean_of('adaptive_lod','geomean_speedup_vs_baseline_frame0'):.2f}",
        "Active compaction mean GPU / speedup": f"{mean_of('active_compaction','mean_gpu_ms_frame0'):.4f} ms / x{mean_of('active_compaction','geomean_speedup_vs_baseline_frame0'):.2f}",
        "Persistent queue mean GPU / speedup": f"{mean_of('persistent_queue','mean_gpu_ms_frame0'):.4f} ms / x{mean_of('persistent_queue','geomean_speedup_vs_baseline_frame0'):.2f}",
        "Wavefront mean GPU / speedup": f"{mean_of('wavefront','mean_gpu_ms_frame0'):.4f} ms / x{mean_of('wavefront','geomean_speedup_vs_baseline_frame0'):.2f}",
        "Temporal mean GPU / rapid worst": f"{mean_of('temporal','mean_gpu_ms_frame0'):.4f} ms / {mean_of('temporal','mean_gpu_ms_frame2_rapid'):.4f} ms",
        "Combined mean GPU / speedup": f"{mean_of('combined','mean_gpu_ms_frame0'):.4f} ms / x{mean_of('combined','geomean_speedup_vs_baseline_frame0'):.2f}",
        "Frame-budget mean GPU / PSNR": f"{mean_of('frame_budget','mean_gpu_ms_frame0'):.4f} ms / {mean_of('frame_budget','mean_psnr_db_frame0'):.2f} dB",
        "Budget sweep compliant / total": f"{sum(1 for r in budget_sweep_rows if r['compliant_within_5pct'])} / {len(budget_sweep_rows)} within 5%",
        "Plan cost model heldout R2 / MAE (ms)": f"{cost_model.diagnostics['plan_metrics']['heldout'].get('r2', float('nan')):.3f} / {cost_model.diagnostics['plan_metrics']['heldout'].get('mae', float('nan')):.4f}",
        "Pass cost model heldout R2 / MAE (ms)": f"{cost_model.diagnostics['pass_metrics']['heldout'].get('r2', float('nan')):.3f} / {cost_model.diagnostics['pass_metrics']['heldout'].get('mae', float('nan')):.4f}",
        "Max VGPRs / spilled VGPRs": f"{max(s['max_vgprs'] for s in strat_summary.values())} / {sum(s['spilled_vgprs_total'] for s in strat_summary.values())}",
        "Adversarial overflow checks passed": f"{sum(1 for c in adv_checks if c.get('primary_visibility_preserved'))} / {len(adv_checks)}",
        "Workgroup / persistent mapping rows": f"{len(mapping_rows)} (WG 32/64/128 + persistent groups 16/64/256)",
        "Total prototype runtime (s)": round(total_sec, 2),
    }

    results = {
        "schema": "runtime-scheduler-prototype-results-v1",
        "report": REPORT_REL,
        "algorithm": "Prompt 10 SDF Runtime Scheduler & Execution Planner research prototype: CPU priority/budget/temporal planner + standalone Vulkan compute scheduler kernels with actual timestamp measurements",
        "status": "success" if all(checks.values()) else "partial",
        "description": "Runtime scheduling and execution-planning architecture for SDF evaluation, hierarchical traversal, structural/data-family execution, adaptive LOD, active-ray compaction, persistent/wavefront work distribution, temporal reuse, frame-budget scheduling and combined scheduling; controlled 10-scene benchmark with stable and rapid-camera protocol, calibrated cost model and explicit negative results.",
        "environment": {
            "cpu_model": cpu_model(), "platform": "Linux", "python": sys.version.split()[0],
            "numpy": np.__version__,
            "gpu_device": baseline_run_records["terrain"].get("device", ""),
            "gpu_driver": baseline_run_records["terrain"].get("driver", ""),
            "timestamp_period_ns": baseline_run_records["terrain"].get("timestamp_period_ns"),
            "glslc": build_info["glslc_version"], "spirv_val": build_info["spirv_val_version"],
            "compiler": build_info["compiler"],
        },
        "protocol": {
            "scene_resolution": [S_WIDTH, S_HEIGHT],
            "scene_frames": ["frame0 stable base camera", "frame1 identical static camera (temporal reuse test)", "frame2 rapid camera move (worst case)"],
            "main_repeats": 4, "main_warmup": 2,
            "plan_repeats": 3, "plan_warmup": 2,
            "budget_sweep_repeats": 3, "budget_sweep_warmup": 2,
            "smooth_camera_frames": 8,
            "sdf_eps": 0.0015, "sdf_step_scale": 0.9, "sdf_max_steps": 128, "ray_tmax": 12.0,
            "precision": "float32 GLSL compute; actual Vulkan timestamp queries per pass; host wall time includes queue waits/submits",
            "production_profile_protocol": "existing sdfc render 640x480 auto-LOD rabbit; separate audit context only, never merged",
            "scene_primitives": "exact analytical sphere/box/rounded_box/capsule/cylinder/torus union/hard-subtract with 1-Lipschitz conservative octree interval bounds and leaf-local primitive lists",
        },
        "runtime_seconds": {"total": total_sec, "phases": phase_sec},
        "production_runtime_audit": audit,
        "shader_build": build_info,
        "scene_library": {k: {kk: vv for kk, vv in v.items() if kk != "camera_frames"} for k, v in scene_meta.items()},
        "benchmark_scenes": scene_meta,
        "strategies": {
            "baseline": "existing-runtime faithful baseline: one ray per invocation, direct brute-force primitive SDF evaluation, inline shadow/reflection/transmission shading",
            "front_to_back": "per-pixel octree traversal with front-to-back child entry ordering and leaf-local primitive evaluation; no interval classification pruning",
            "hierarchical_pruning": "front-to-back octree traversal plus conservative node interval pruning (skip all-positive/all-negative surface-free nodes)",
            "adaptive_lod": "hierarchical pruning + separate node-parallel projected-error LOD selection pass with per-leaf empirical error and hysteresis",
            "active_compaction": "broad-phase occupied-node ray test compacts active pixels into a global queue, host reads active count and dispatches tracing only for active rays; queue-overflow inline fallback",
            "persistent_queue": "fixed persistent workgroup pool pulling pixel work from a global atomic queue; baseline direct field + inline shading per item",
            "wavefront": "primary visibility pass queues shadow/reflection/transmission query items into compacted per-type queues; host dispatches secondary kernels by queue count, then resolve pass",
            "temporal": "adaptive LOD with temporal LOD hysteresis plus exact-camera validated previous-frame hit/depth reuse; any camera/scene change invalidates hit cache",
            "frame_budget": "priority-ranked adaptive plan (mandatory primary+transmission always; optional shadows/detail/reflection) selected from calibrated plan cost model under a frame budget; execution on GPU",
            "combined": "LOD select + active-ray compaction + hierarchical pruning + adaptive LOD + inline shading (combines proven components)",
        },
        "main_matrix": main_records,
        "strategy_summary": strat_summary,
        "temporal_stability": {
            "protocol": "8-frame small smooth orbital/zoom camera sequence; adaptive no-hysteresis vs adaptive hysteresis vs temporal hysteresis",
            "rows": temporal_rows,
            "sequences": temporal_sequences,
            "static_reuse_main": {s: {
                "temporal_frame1_hit": main_records[s]["temporal"]["temporal_flags"][1]["temporal_hit"],
                "temporal_frame1_gpu_ms": main_records[s]["temporal"]["gpu_ms"]["frame1"],
                "temporal_frame2_invalidated": main_records[s]["temporal"]["temporal_flags"][2]["temporal_invalidation"],
                "baseline_frame1_gpu_ms": main_records[s]["baseline"]["gpu_ms"]["frame1"],
            } for s in SCENES},
        },
        "plan_calibration": {
            "plans": sm.PLAN_CATALOG,
            "rows": [{k: v for k, v in r.items() if k != "meta"} for r in plan_rows],
        },
        "cost_model": {
            "path": "assets/prototypes/runtime_scheduler_cost_model.json",
            "diagnostics": cost_model.diagnostics,
            "plan_predictions": [
                {"scene": r["scene"], "plan": r["plan"]["name"], "measured_gpu_ms": r["gpu_ms"],
                 "predicted_gpu_ms": cost_model.predict_plan_ms(r["meta"], r["plan"])}
                for r in plan_rows
            ],
        },
        "frame_budget_experiment": {
            "main_rows": budget_main_rows,
            "sweep_rows": budget_sweep_rows,
            "sweep_policy": "candidate catalog ordered by explicit priority: mandatory primary+transmission > shadows > medium detail(LOD1) > fine detail(LOD2) > reflections; budget-exhausted mandatory plan still runs and is flagged",
            "budget_exhausted_runs": sum(1 for r in budget_sweep_rows if r["budget_exhausted"]),
        },
        "adversarial_checks": adv_checks,
        "gpu_mapping_sweep": {
            "protocol": "untimed-quality/timed repeats=4 warmup=2 frame0; workgroup size 32/64/128 compiled with -DWG_SIZE for trace_baseline/trace_prune/trace_adaptive + lod_select; persistent groups 16/64/256",
            "rows": mapping_rows,
        },
        "temporal_reuse_rules": {
            "hit_cache_reuse_condition": "exact scene_hash + geometry_hash + params_hash (when supplied) + bitwise-equal camera basis within camera_eps",
            "invalidation": "any scene/geometry/parameter/camera change invalidates hit/depth cache and retraces; moving geometry and parameter invalidation are unit-tested on CPU",
            "lod_history": "reused only as selection hint, revalidated every frame against projected error and hysteresis dead-band",
        },
        "checks": checks,
        "metrics": metrics,
        "figures": figures,
        "notes": [
            "All controlled experiment GPU numbers are real Vulkan timestamp measurements of generated compute kernels from the standalone research runner; CPU planning/cost-model code is isolated under tools/report_prototypes/runtime_scheduler/.",
            "The controlled scenes are procedural exact SDF primitive unions/subtractions; the production runtime audit uses existing .sdfc assets and is reported separately with a different protocol.",
            "Baseline is one-ray-per-pixel direct primitive field evaluation with inline secondary queries; hierarchical strategies use the occupied octree with leaf-local primitive lists and conservative interval bounds from 1-Lipschitz scene fields.",
            "Register counts (VGPRs/SGPRs/spills/code size) are actual RADV compiler statistics captured with RADV_DEBUG=shaderstats at pipeline creation; timing excludes pipeline compilation.",
            "The temporal strategy reuses a previous frame's hit/depth buffer ONLY when scene identity and the complete camera basis match bitwise within tolerance; any rapid camera change invalidates the cache and retraces (reported in frame2). LOD history is a hint revalidated every frame against projected error.",
            "Frame-budget planner always executes mandatory primary visibility and transmission; it defers optional shadows/detail/reflection under the priority plan, records budget exhaustion/overrun honestly instead of silently violating the budget.",
            "Negative results are retained: persistent queues and wavefront multi-pass scheduling are slower on several scenes; active compaction adds broad-phase/host-sync overhead when active rays are a large fraction or per-ray work dominates; hierarchy can lose to brute force on tiny primitive counts due node traversal/register pressure.",
            "Conservative visibility/transparency guarantees are enforced in the prototype: active-ray compaction only rejects rays that miss every occupied node (never opaque/transparent surface rays); queue overflow traces inline; the frame-budget planner always executes primary visibility and transmission for transparent materials; hierarchical pruning only drops nodes whose conservative 1-Lipschitz interval cannot contain the zero set.",
            "GPU mappings compared include one-ray-per-pixel baseline, active-ray compaction, persistent workgroups, wavefront secondary passes, combined hybrid passes, plus auxiliary workgroup-size (32/64/128) and persistent-group (16/64/256) sweeps. Subgroup intrinsics and batched multi-ray evaluation remain future work and are not claimed.",
            "No production codec, shader, runtime implementation or .sdfc/FLDD format was modified; production integration is deliberately gated on demonstrated benefits.",
        ],
        "limitations": [
            "The controlled scenes use exact short analytical primitive lists (10-145 primitives) with representative procedural geometry, not committed production assets; absolute timings are not comparable to the 640x480 production rabbit benchmark.",
            "The GPU kernels are standalone research shaders with one large common include; compiler register allocation (up to ~168 VGPRs) and local stack arrays may differ from a hand-tuned production shader. Register pressure is measured via RADV shaderstats, but hardware occupancy is not directly exposed. Subgroup-level warp primitives and batched multi-ray tensor evaluation were not implemented; workgroup sizes 32/64/128 and persistent group-pool sizes 16/64/256 are measured instead.",
            "Secondary shading is a simplified single-bounce model (diffuse + shadow, mirror reflection, transmission through glass) rather than full production PBR material lab / multi-bounce refraction; images validate scheduling correctness, not final production appearance.",
            "The adaptive LOD uses empirical projected-error samples per leaf and hysteresis, not formal global error certificates; coarse LOD levels intentionally trade image/detail error for cost and are measured against baseline.",
            "Temporal reuse caches only exact-camera hit/depth results plus LOD history hints; reprojected motion-vector hit reuse, shadow-map caching and structural subexpression cache across frames are investigated/listed but not implemented in the GPU prototype.",
            "Frame-budget decisions use a calibrated host-side linear surrogate; predicted plan costs can differ from measured GPU time on held-out scenes (overruns and exhaustions are reported). A real production implementation would need GPU-side timestamp feedback and tighter calibration.",
            "Wavefront secondary queues and active-ray compaction require host dispatch boundaries in this prototype; queue overhead and host waits are included in wall time and reported separately from GPU timestamp time. Queue overflow falls back inline for correctness, but a production queue would need device-side continuation.",
            "Only one GPU (AMD Radeon RADV Rembrandt) and one resolution (256x192) are measured; power/clock state and background desktop GPU load can affect absolute timestamps, mitigated with warmup/repeats/medians.",
        ],
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    write_markdown(results)
    print(f"[sched] wrote {RESULTS_PATH} ({RESULTS_PATH.stat().st_size/1024:.0f} KiB), {MODEL_PATH.name}, {MD_PATH.name}, {len(figures)} figures, runtime {total_sec:.1f} s")
    return results


# ---------------------------------------------------------------------------
# Figures & Markdown (implemented below)
# ---------------------------------------------------------------------------
def make_figures(scene_meta, main_records, strat_summary, budget_sweep_rows,
                 budget_main_rows, temporal_sequences, temporal_rows,
                 plan_rows, cost_model, adv_checks, gallery_imgs, radv_stats,
                 quality_capture=None, mapping_rows=None, baseline_outputs=None):
    figures = []
    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.25,
                         "figure.dpi": 150, "savefig.bbox": "tight"})

    def save(fig, name, caption):
        p = FIG_DIR / name
        fig.savefig(p)
        plt.close(fig)
        figures.append({"path": f"docs/report/figures/prototypes/{name}", "caption": caption})

    # 1 Architecture diagram
    fig, ax = plt.subplots(figsize=(11.6, 5.0))
    ax.set_xlim(0, 12.2); ax.set_ylim(0, 5.6); ax.axis("off")
    def box(x, y, w, h, col, txt, fs=7.1):
        from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=col, ec="#35424a", lw=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)
    box(0.2, 4.0, 2.25, 1.25, "#e8f1f5", "Scene / representation\nexact primitive octree + leaf\nprimitive lists; 10 controlled scenes\n(structural/data geometry gaps)")
    box(2.75, 4.0, 2.15, 1.25, "#dcece6", "Work decomposition\nprimary visibility (mandatory)\ntransmission (mandatory)\nshadows / detail LOD / reflection")
    box(5.2, 4.0, 2.45, 1.25, "#f5e9d5", "Scheduler / planner\npriority queues + dependencies\ntemporal validity + hysteresis\nframe-budget cost model")
    box(7.95, 4.0, 2.15, 1.25, "#efe0ee", "GPU work distribution\none-ray baseline / hierarchy\nactive compaction / persistent\nwavefront / combined passes")
    box(10.4, 4.0, 1.6, 1.25, "#e2e8f7", "Vulkan runner\nactual timestamps\ncounters / RADV stats\nRGB-D validation")
    from matplotlib.patches import FancyArrowPatch
    for x0, x1 in [(2.45, 2.75), (4.90, 5.20), (7.65, 7.95), (10.10, 10.40)]:
        ax.add_patch(FancyArrowPatch((x0, 4.62), (x1, 4.62), arrowstyle="-|>", mutation_scale=10, lw=1.1, color="#35424a"))
    ax.add_patch(plt.Rectangle((0.2, 1.35), 11.8, 1.45, fc="#f7f7f4", ec="#58656b"))
    ax.text(0.4, 2.55, "Ten compared strategies: baseline direct field • front-to-back traversal • hierarchical interval pruning • adaptive projected-error LOD + hysteresis • active-ray compaction • persistent work queue • wavefront secondary queries • temporal reuse/invalidation • frame-budget priority plan • combined",
            fontsize=7.0, va="top")
    ax.text(0.4, 1.95, "Mandatory work is never dropped by the budget planner (primary visibility + transmission); optional shadows/detail/reflection are deferred explicitly. Temporal hit/depth cache reuses only validated identical camera/scene state; LOD history is revalidated every frame.",
            fontsize=6.9, va="top")
    ax.text(0.2, 0.78, "Controlled protocol: 256×192, 10 scenes × 3-frame sequence (stable, identical static frame, rapid camera), actual Vulkan timestamp timings + RADV VGPR/SGPR/spill stats; 8-frame smooth-camera temporal stability study; held-out scene budget sweep.",
            fontsize=7.0)
    ax.text(0.2, 0.28, "Research prototype isolated under tools/report_prototypes/runtime_scheduler/ — production runtime, shaders, codecs and .sdfc compatibility untouched.",
            fontsize=7.0, color="#7a3b1d")
    save(fig, "runtime_scheduler_architecture.png",
         "Runtime scheduler architecture: work decomposition, priority/temporal/budget planning, GPU work distribution and ten controlled strategies.")

    # 2 Main performance per strategy
    order = ["baseline", "front_to_back", "hierarchical_pruning", "adaptive_lod",
             "active_compaction", "persistent_queue", "wavefront", "temporal", "frame_budget", "combined"]
    labels = ["baseline", "front-back", "hi-prune", "adaptive LOD", "compaction", "persistent", "wavefront", "temporal", "frame-budget", "combined"]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8))
    x = np.arange(len(order))
    means = [strat_summary[s]["mean_gpu_ms_frame0"] for s in order]
    rapid = [strat_summary[s]["mean_gpu_ms_frame2_rapid"] for s in order]
    axes[0].bar(x - 0.2, means, width=0.4, label="stable frame0", color="#2a9d8f")
    axes[0].bar(x + 0.2, rapid, width=0.4, label="rapid frame2", color="#d17a22")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=38, ha="right", fontsize=6.5)
    axes[0].set_ylabel("mean actual GPU ms"); axes[0].set_title("Mean GPU time: stable vs rapid camera"); axes[0].legend(fontsize=6.5)
    sp = [strat_summary[s]["geomean_speedup_vs_baseline_frame0"] for s in order]
    axes[1].bar(x, sp, color=["#888888"] + ["#577590"] * 8 + ["#6a4c93"])
    axes[1].axhline(1.0, color="k", lw=0.8, ls="--")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=38, ha="right", fontsize=6.5)
    axes[1].set_ylabel("geomean speedup vs baseline"); axes[1].set_title("Speedup on stable frame0 (>1 better)")
    overhead = [strat_summary[s]["mean_host_overhead_ms"] for s in order]
    axes[2].bar(x, overhead, color="#c43d3d")
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels, rotation=38, ha="right", fontsize=6.5)
    axes[2].set_ylabel("wall − GPU ms"); axes[2].set_title("Measured host/scheduling overhead per frame")
    fig.suptitle("Main 10-scene controlled matrix: actual Vulkan GPU time, speedup and wall/scheduling overhead", fontsize=9)
    save(fig, "runtime_scheduler_main_performance.png",
         "Main matrix performance: mean stable/rapid GPU times, geomean speedup versus baseline and measured host/scheduling overhead.")

    # 3 Scene x strategy heatmap (stable frame0 GPU ms and speedup)
    mat = np.array([[main_records[s][st]["gpu_ms"]["frame0"] for st in order] for s in SCENES])
    base = mat[:, 0:1]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))
    im = axes[0].imshow(mat, aspect="auto", cmap="viridis")
    axes[0].set_yticks(range(len(SCENES))); axes[0].set_yticklabels([s.replace("_", " ") for s in SCENES], fontsize=6.5)
    axes[0].set_xticks(range(len(order))); axes[0].set_xticklabels(labels, rotation=38, ha="right", fontsize=6.5)
    axes[0].set_title("Stable-frame GPU ms (lower better)")
    plt.colorbar(im, ax=axes[0], fraction=0.04, label="ms")
    speed = base / np.maximum(mat, 1e-9)
    im2 = axes[1].imshow(np.log2(speed), aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
    axes[1].set_yticks(range(len(SCENES))); axes[1].set_yticklabels([s.replace("_", " ") for s in SCENES], fontsize=6.5)
    axes[1].set_xticks(range(len(order))); axes[1].set_xticklabels(labels, rotation=38, ha="right", fontsize=6.5)
    axes[1].set_title("log2 speedup vs baseline (red faster, blue slower)")
    plt.colorbar(im2, ax=axes[1], fraction=0.04, label="log2 speedup")
    fig.suptitle("Per-scene scheduling effects: no single strategy dominates all scenes", fontsize=9)
    save(fig, "runtime_scheduler_scene_matrix.png",
         "Per-scene × strategy GPU time and log2 speedup versus baseline, highlighting strategy/scene dependence.")

    # 4 Work counters and quality table
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.6))
    axes[0, 0].bar(x, [strat_summary[s]["mean_field_samples_frame0"] / 1e3 for s in order], color="#577590")
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(labels, rotation=38, ha="right", fontsize=6.5)
    axes[0, 0].set_ylabel("thousands"); axes[0, 0].set_title("Mean SDF field evaluations per frame")
    axes[0, 1].bar(x, [strat_summary[s]["mean_primitive_evals_frame0"] / 1e6 for s in order], color="#8d5fd3")
    axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(labels, rotation=38, ha="right", fontsize=6.5)
    axes[0, 1].set_ylabel("millions"); axes[0, 1].set_title("Mean primitive SDF evaluations per frame")
    axes[1, 0].bar(x, [strat_summary[s]["mean_psnr_db_frame0"] for s in order], color="#2a9d8f")
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(labels, rotation=38, ha="right", fontsize=6.5)
    axes[1, 0].set_ylim(0, 70); axes[1, 0].set_ylabel("PSNR dB vs baseline")
    axes[1, 0].set_title("Image correctness/quality (stable frame0)")
    axes[1, 1].bar(x - 0.2, [strat_summary[s]["mean_hit_iou_frame0"] for s in order], width=0.4, label="hit mask IoU")
    axes[1, 1].bar(x + 0.2, [min(1.0, strat_summary[s]["mean_psnr_db_frame0"] / 60.0) for s in order], width=0.4, label="PSNR/60")
    axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(labels, rotation=38, ha="right", fontsize=6.5)
    axes[1, 1].set_ylim(0, 1.1); axes[1, 1].legend(fontsize=6.5); axes[1, 1].set_title("Silhouette/depth agreement")
    fig.suptitle("Work accounting and quality validation across strategies", fontsize=9)
    save(fig, "runtime_scheduler_work_quality.png",
         "Work counters (field/primitive evaluations) and image quality/visibility validation for every strategy.")

    # 5 Temporal stability
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.7))
    labels_t = []
    lod_no, lod_yes, flick_no, flick_yes, gpu_no, gpu_yes = [], [], [], [], [], []
    for sc in TEMPORAL_SCENES:
        res = temporal_sequences[sc]
        labels_t.append(sc.replace("_", " "))
        no = res["strategies"]["adaptive_no_hysteresis"]; yes = res["strategies"]["adaptive_hysteresis"]
        lod_no.append(no["lod_changes_total"]); lod_yes.append(yes["lod_changes_total"])
        flick_no.append(no.get("flicker_mae", 0.0)); flick_yes.append(yes.get("flicker_mae", 0.0))
        gpu_no.append(no["gpu_ms_mean"]); gpu_yes.append(yes["gpu_ms_mean"])
    xx = np.arange(len(labels_t))
    axes[0].bar(xx - 0.2, lod_no, width=0.4, label="no hysteresis"); axes[0].bar(xx + 0.2, lod_yes, width=0.4, label="hysteresis")
    axes[0].set_xticks(xx); axes[0].set_xticklabels(labels_t, rotation=20, ha="right", fontsize=6.5)
    axes[0].set_title("LOD changes over 8-frame smooth camera"); axes[0].legend(fontsize=6.5)
    axes[1].bar(xx - 0.2, flick_no, width=0.4, label="no hysteresis"); axes[1].bar(xx + 0.2, flick_yes, width=0.4, label="hysteresis")
    axes[1].set_xticks(xx); axes[1].set_xticklabels(labels_t, rotation=20, ha="right", fontsize=6.5)
    axes[1].set_title("Frame-to-frame MAE (flicker)"); axes[1].legend(fontsize=6.5)
    axes[2].bar(xx - 0.2, gpu_no, width=0.4, label="no hysteresis"); axes[2].bar(xx + 0.2, gpu_yes, width=0.4, label="hysteresis")
    axes[2].set_xticks(xx); axes[2].set_xticklabels(labels_t, rotation=20, ha="right", fontsize=6.5)
    axes[2].set_ylabel("mean GPU ms/frame"); axes[2].set_title("LOD scheduling GPU cost"); axes[2].legend(fontsize=6.5)
    fig.suptitle("Temporal LOD stability and temporal-reuse validation on smooth-camera sequences", fontsize=9)
    save(fig, "runtime_scheduler_temporal.png",
         "Temporal stability: LOD changes, frame-to-frame flicker and GPU cost with/without hysteresis on smooth-camera sequences.")

    # 6 Cost model
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.7))
    xs = [r["gpu_ms"] for r in plan_rows]; ys = [cost_model.predict_plan_ms(r["meta"], r["plan"]) for r in plan_rows]
    train_mask = [r["scene"] in TRAIN_SCENES for r in plan_rows]
    axes[0].scatter([x for x, m in zip(xs, train_mask) if m], [y for y, m in zip(ys, train_mask) if m], s=18, alpha=0.7, label="train scene")
    axes[0].scatter([x for x, m in zip(xs, train_mask) if not m], [y for y, m in zip(ys, train_mask) if not m], s=22, marker="^", alpha=0.8, label="held-out scene")
    lo, hi = min(xs + ys), max(xs + ys)
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    axes[0].set_xlabel("measured GPU ms"); axes[0].set_ylabel("predicted GPU ms"); axes[0].set_title("Adaptive plan GPU cost model"); axes[0].legend(fontsize=6.5)
    # pass model scatter
    pass_x, pass_y = [], []
    for scene in SCENES:
        for st in order:
            for fr in main_records[scene][st]["passes_last_repeat"][:1]:
                for p in fr:
                    pass_x.append(float(p["gpu_ms"]))
                    pass_y.append(cost_model.predict_pass_ms(scene_meta[scene], st, p["name"]))
    axes[1].scatter(pass_x, pass_y, s=12, alpha=0.6)
    lo, hi = min(pass_x + pass_y), max(pass_x + pass_y)
    axes[1].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    axes[1].set_xlabel("measured pass ms"); axes[1].set_ylabel("predicted pass ms"); axes[1].set_title("Pass GPU cost model (frame0 passes)")
    # register pressure
    vg = [strat_summary[s]["max_vgprs"] for s in order]
    sg = [max([p.get("sgprs", 0) for p in radv_stats[s]] or [0]) for s in order]
    axes[2].bar(x - 0.2, vg, width=0.4, label="max VGPRs")
    axes[2].bar(x + 0.2, sg, width=0.4, label="max SGPRs")
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels, rotation=38, ha="right", fontsize=6.5)
    axes[2].set_ylabel("registers/conservative per thread"); axes[2].set_title("Actual RADV register pressure"); axes[2].legend(fontsize=6.5)
    fig.suptitle("Calibrated scheduling cost models and measured register pressure", fontsize=9)
    save(fig, "runtime_scheduler_cost_model.png",
         "Cost model measured-vs-predicted plan/pass GPU costs and actual RADV register pressure statistics.")

    # 7 Budget sweep
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.7))
    for scene in TEST_SCENES:
        rows = sorted([r for r in budget_sweep_rows if r["scene"] == scene], key=lambda r: r["budget_ms"])
        if not rows:
            continue
        axes[0].plot([r["budget_ms"] for r in rows], [r["actual_gpu_ms"] for r in rows], marker="o", label=scene.replace("_", " "))
        axes[1].plot([r["actual_gpu_ms"] for r in rows], [r["quality_vs_baseline"]["psnr_db"] for r in rows], marker="o", label=scene.replace("_", " "))
    lo = min(r["budget_ms"] for r in budget_sweep_rows); hi = max(r["budget_ms"] for r in budget_sweep_rows)
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=0.8, label="actual=budget")
    axes[0].set_xlabel("budget ms"); axes[0].set_ylabel("actual GPU ms"); axes[0].set_title("Budget compliance"); axes[0].legend(fontsize=5.8)
    axes[1].set_xlabel("actual GPU ms"); axes[1].set_ylabel("PSNR dB vs baseline"); axes[1].set_title("Quality/time trade-off under budget"); axes[1].legend(fontsize=5.8)
    plan_names = sorted(set(r["selected_plan"] for r in budget_sweep_rows))
    counts = [sum(1 for r in budget_sweep_rows if r["selected_plan"] == p) for p in plan_names]
    axes[2].barh(range(len(plan_names)), counts, color="#577590")
    axes[2].set_yticks(range(len(plan_names))); axes[2].set_yticklabels([p.replace("_", " ") for p in plan_names], fontsize=5.8)
    axes[2].set_xlabel("number of held-out budget decisions"); axes[2].set_title("Planner-selected priority plans")
    fig.suptitle("Frame-budget scheduling on held-out scenes: actual GPU time, quality and selected plans", fontsize=9)
    save(fig, "runtime_scheduler_budget.png",
         "Frame-budget sweep on held-out scenes: actual versus configured budget, quality/time trade-off and selected priority plans.")

    # 8 Scene gallery montage (10 baseline renders)
    fig, axes = plt.subplots(2, 5, figsize=(12.0, 5.0))
    for ax, (name, img) in zip(axes.ravel(), gallery_imgs):
        ax.imshow(img); ax.set_title(name.replace("_", " "), fontsize=7); ax.axis("off")
    fig.suptitle("Controlled runtime-scheduler scene library (baseline frame0 renders, 256×192)", fontsize=9)
    save(fig, "runtime_scheduler_scene_gallery.png",
         "Controlled scene library: baseline renders of the ten procedural benchmark scenes.")

    # 9 Representative quality/diff tiles
    if quality_capture and baseline_outputs:
        qscenes = list(quality_capture.keys())
        fig, axes = plt.subplots(len(qscenes), 4, figsize=(11.6, 2.7 * len(qscenes)))
        if len(qscenes) == 1:
            axes = axes[None, :]
        labels_q = ["adaptive_lod", "combined", "frame_budget"]
        for row, scene in enumerate(qscenes):
            b = unpack_pixels(baseline_outputs[scene]["pixels"][0])
            axes[row, 0].imshow(b); axes[row, 0].axis("off")
            axes[row, 0].set_title(f"{scene.replace('_', ' ')}: baseline", fontsize=7)
            for col, label in enumerate(labels_q, start=1):
                cap = quality_capture[scene][label]
                img = unpack_pixels(cap["pixels"])
                d = np.mean(np.abs(img - b), axis=-1) * 4.0
                axes[row, col].imshow(np.clip(d, 0.0, 1.0), cmap="magma", vmin=0.0, vmax=1.0)
                axes[row, col].axis("off")
                q = cap["quality"]
                extra = ""
                if label == "frame_budget":
                    extra = f" ({main_records[scene]['frame_budget']['budget_plan']['selected_plan']['name'].split('_')[0]} plan)"
                axes[row, col].set_title(f"{label.replace('_', ' ')} |diff|×4{extra}\nPSNR {q['psnr_db']:.1f} dB, IoU {q['hit_iou']:.4f}, {cap['gpu_ms']:.2f} ms", fontsize=6.5)
        fig.suptitle("Representative frame0 image quality |diff| ×4: adaptive/combined differences are tiny; coarse budget plans trade quality for latency", fontsize=9)
        fig.tight_layout()
        save(fig, "runtime_scheduler_quality_diffs.png",
             "Representative baseline renders and amplified absolute difference maps for adaptive LOD, combined and frame-budget strategies with measured PSNR/hit IoU.")

    # 10 Mapping granularity, queue counts and divergence
    if mapping_rows:
        fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.6))
        # workgroup size normalized to 64
        wg_rows = [r for r in mapping_rows if r["kind"] == "workgroup_size"]
        wg_sizes = [32, 64, 128]
        for strat in ("baseline", "hierarchical_pruning", "adaptive_lod"):
            vals = []
            for wg in wg_sizes:
                sub = [r for r in wg_rows if r["strategy"] == strat and r["local_size"] == wg]
                base64 = [r for r in wg_rows if r["strategy"] == strat and r["local_size"] == 64]
                ratios = []
                for r in sub:
                    ref = next((x for x in base64 if x["scene"] == r["scene"]), None)
                    if ref and ref["gpu_ms_frame0"] > 0:
                        ratios.append(r["gpu_ms_frame0"] / ref["gpu_ms_frame0"])
                vals.append(float(np.mean(ratios)) if ratios else 1.0)
            axes[0, 0].plot(wg_sizes, vals, marker="o", label=strat.replace("_", " "))
        axes[0, 0].axhline(1.0, color="k", ls="--", lw=0.8)
        axes[0, 0].set_xticks(wg_sizes); axes[0, 0].set_xlabel("workgroup size (local_size_x)")
        axes[0, 0].set_ylabel("GPU time / WG64 time"); axes[0, 0].set_title("Workgroup-size sweep (3 scenes)")
        axes[0, 0].legend(fontsize=6.5)
        pg_rows = [r for r in mapping_rows if r["kind"] == "persistent_groups"]
        for scene in sorted(set(r["scene"] for r in pg_rows)):
            vals = []
            for g in (16, 64, 256):
                sub = [r for r in pg_rows if r["scene"] == scene and r["persistent_groups"] == g]
                vals.append(sub[0]["gpu_ms_frame0"] if sub else 0.0)
            axes[0, 1].plot([16, 64, 256], vals, marker="o", label=scene.replace("_", " "))
        axes[0, 1].set_xscale("log", base=2); axes[0, 1].set_xticks([16, 64, 256]); axes[0, 1].set_xticklabels(["16", "64", "256"])
        axes[0, 1].set_xlabel("persistent workgroups"); axes[0, 1].set_ylabel("GPU ms/frame")
        axes[0, 1].set_title("Persistent work-pool size sweep"); axes[0, 1].legend(fontsize=6.5)
        # active/queued fraction per scene for compaction & wavefront
        ss = [s for s in SCENES]
        xx = np.arange(len(ss))
        comp_frac = [100.0 * main_records[s]["active_compaction"]["counters"][0].get("active_ray_attempts", 0) / NPIX for s in ss]
        wave_frac = [100.0 * sum(main_records[s]["wavefront"]["counters"][0].get(k, 0) for k in ("queue_shadow", "queue_reflection", "queue_transmission")) / NPIX for s in ss]
        axes[1, 0].bar(xx - 0.2, comp_frac, width=0.4, label="compaction active rays")
        axes[1, 0].bar(xx + 0.2, wave_frac, width=0.4, label="wavefront queued queries")
        axes[1, 0].set_xticks(xx); axes[1, 0].set_xticklabels([s.replace("_", " ") for s in ss], rotation=35, ha="right", fontsize=6)
        axes[1, 0].set_ylabel("% of pixels"); axes[1, 0].set_title("Queue/compaction occupancy fraction (frame0)")
        axes[1, 0].legend(fontsize=6.5)
        # divergence proxy per strategy
        div_steps = [strat_summary[st]["mean_divergence_steps_p95_over_mean"] for st in order]
        div_field = [strat_summary[st]["mean_divergence_field_p95_over_mean"] for st in order]
        axes[1, 1].bar(x - 0.2, div_steps, width=0.4, label="ray steps p95/mean")
        axes[1, 1].bar(x + 0.2, div_field, width=0.4, label="field evals p95/mean")
        axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(labels, rotation=38, ha="right", fontsize=6)
        axes[1, 1].set_ylabel("divergence proxy"); axes[1, 1].set_title("Per-pixel work divergence proxy"); axes[1, 1].legend(fontsize=6.5)
        fig.suptitle("GPU mapping sweep, queue occupancy and divergence proxies", fontsize=9)
        fig.tight_layout()
        save(fig, "runtime_scheduler_mapping.png",
             "Auxiliary GPU-mapping experiments: workgroup-size and persistent-pool sweeps, active/queued pixel fractions and per-pixel divergence proxies.")

    return figures


def write_markdown(results: Dict[str, Any]):
    env = results["environment"]; ss = results["strategy_summary"]
    lines = [
        "# SDF Runtime Scheduler & Execution Planner — Results (Prompt 10)",
        "",
        "Research prototype only; production runtime, shaders, codecs and `.sdfc` compatibility are unchanged.",
        "",
        "## Environment and protocol",
        "",
        f"- CPU: {env['cpu_model']}; GPU: {env['gpu_device']} ({env['gpu_driver']}, timestamp period {env.get('timestamp_period_ns')} ns)",
        f"- Tools: {env['glslc']}; {env['spirv_val']}; {env['compiler']}",
        "- Controlled protocol: 10 procedural scenes, 256×192, 3-frame sequence (stable, identical static camera, rapid camera), real Vulkan timestamp GPU pass timing + host wall timing; RADV shader compiler register/spill stats; 8-frame smooth-camera temporal study.",
        f"- Total prototype runtime: {results['runtime_seconds']['total']:.1f} s",
        "",
        "## Headline metrics",
        "",
    ]
    for k, v in results["metrics"].items():
        lines.append(f"- **{k}:** {v}")
    lines += ["", "## Strategy summary (mean over 10 scenes)", "",
              "| Strategy | Stable GPU ms | Rapid GPU ms | Geomean speedup | Host overhead ms | PSNR dB | Hit IoU | Field evals/frame | Prim evals/frame | Max VGPRs |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for st in STRATEGIES:
        s = ss[st]
        lines.append(f"| {st} | {s['mean_gpu_ms_frame0']:.4f} | {s['mean_gpu_ms_frame2_rapid']:.4f} | "
                     f"{s['geomean_speedup_vs_baseline_frame0']:.2f}× | {s['mean_host_overhead_ms']:.4f} | "
                     f"{s['mean_psnr_db_frame0']:.2f} | {s['mean_hit_iou_frame0']:.4f} | "
                     f"{s['mean_field_samples_frame0']:,.0f} | {s['mean_primitive_evals_frame0']:,.0f} | {s['max_vgprs']} |")
    lines += ["", "## Production runtime audit (separate protocol context)", ""]
    for row in results["production_runtime_audit"]["production_profile_rows"]:
        if row.get("returncode") == 0:
            lines.append(f"- `{row['algorithm']}` rabbit 640×480: finest/best march {row.get('bestMarchMs', 0):.2f} ms, total {row.get('bestTotalMs', 0):.2f} ms, hit rate {row.get('hitRate', 0):.4f}, avg steps {row.get('avgSteps', 0):.2f}")
    lines += ["", "## Temporal stability", ""]
    for row in results["temporal_stability"]["rows"]:
        lines.append(f"- {row['scene']}: baseline flicker {row['baseline_flicker_mae']:.5f}; " +
                     "; ".join(f"{k}: LOD changes {v['lod_changes_total']}, flicker {v['flicker_mae']:.5f}, PSNR {v['psnr_mean']:.2f} dB" for k, v in row["strategies"].items()))
    lines += ["", "## Frame-budget sweep", ""]
    for r in results["frame_budget_experiment"]["sweep_rows"]:
        lines.append(f"- {r['scene']} budget {r['budget_ms']:.3f} ms ({r['fraction_of_baseline']:.0%} baseline): plan {r['selected_plan']}, predicted {r['predicted_gpu_ms']:.3f}, actual {r['actual_gpu_ms']:.3f} ms, exhausted={r['budget_exhausted']}, PSNR {r['quality_vs_baseline']['psnr_db']:.2f} dB")
    lines += ["", "## Adversarial checks", ""]
    for c in results["adversarial_checks"]:
        lines.append(f"- {c['name']}: overflow={c.get('queue_overflow')}, preserved={c.get('primary_visibility_preserved')}, quality={c.get('primary_quality', {}).get('psnr_db', 0):.2f} dB, IoU={c.get('primary_quality', {}).get('hit_iou', 0):.4f}")
    if "gpu_mapping_sweep" in results:
        lines += ["", "## GPU mapping sweep (actual GPU times)", ""]
        for r in results["gpu_mapping_sweep"]["rows"]:
            if r["kind"] == "workgroup_size":
                lines.append(f"- {r['scene']} / {r['strategy']} / WG {r['local_size']}: {r['gpu_ms_frame0']:.4f} ms (frame0)")
            else:
                lines.append(f"- {r['scene']} / persistent groups {r['persistent_groups']}: {r['gpu_ms_frame0']:.4f} ms, hit IoU {r['quality'].get('hit_iou', 0):.4f}")
    lines += ["", "## Figures", ""]
    for f in results["figures"]:
        rel = os.path.relpath(ROOT / f["path"], HERE).replace(os.sep, "/")
        lines += [f"![{f['caption']}]({rel})", "", f"*{f['caption']}*", ""]
    lines += ["## Notes", ""] + [f"- {n}" for n in results["notes"]]
    lines += ["", "## Limitations", ""] + [f"- {n}" for n in results["limitations"]]
    lines += ["", "Raw measurements: [`assets/prototypes/runtime_scheduler_results.json`](../../../assets/prototypes/runtime_scheduler_results.json) · Cost model: [`assets/prototypes/runtime_scheduler_cost_model.json`](../../../assets/prototypes/runtime_scheduler_cost_model.json) · Report: [`docs/report/sdf_runtime_scheduler_execution_planner.tex`](../../../docs/report/sdf_runtime_scheduler_execution_planner.tex)", ""]
    MD_PATH.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
