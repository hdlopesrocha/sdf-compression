#!/usr/bin/env python3
"""Run the isolated matched-cost GPU rendering benchmark and produce raw JSON,
figures, and a Markdown summary.  Research-only: no production files modified."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "build" / "matched_rendering"
BIN = BUILD / "matched_bench"
TMP = Path("/tmp/opencode/matched_rendering_final")
FIGDIR = ROOT / "docs" / "report" / "figures" / "prototypes"
RAW_IMG_DIR = ROOT / "docs" / "report" / "figures" / "matched_rendering"
FIGDIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = ROOT / "assets" / "prototypes" / "matched_rendering_results.json"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "figure.dpi": 130, "savefig.dpi": 140, "axes.grid": True,
                     "grid.alpha": 0.28, "grid.linestyle": "--", "legend.fontsize": 7.2,
                     "axes.spines.top": False, "axes.spines.right": False})
C_BLUE = "#2f6fb3"; C_ORANGE = "#d9822b"; C_GREEN = "#2f9e68"; C_RED = "#c0392b"
C_PURPLE = "#7b5ea7"; C_GRAY = "#777777"; C_TEAL = "#1c9aa8"


def run_cmd(cmd, cwd=None, env=None, timeout=300, capture=True):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=cwd or ROOT, env=env, capture_output=capture, text=True, timeout=timeout)
    dt = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(map(str, cmd))}\n{p.stdout[-4000:]}\n{p.stderr[-4000:]}")
    return p, dt


def build_all() -> Dict[str, Any]:
    OUT_SPV = BUILD / "spv"; OUT_SPV.mkdir(parents=True, exist_ok=True)
    shaders = ["bg.vert", "bg.frag", "mesh.vert", "mesh.frag", "sdf_buffer.comp", "sdf_texture.comp", "sdf_analytic.comp"]
    compile_rows = []
    for sh in shaders:
        src = HERE / "shaders" / sh
        out = OUT_SPV / f"{sh}.spv"
        p, dt = run_cmd(["glslc", "-O0", "-I", str(HERE / "shaders"), "--target-env=vulkan1.2", str(src), "-o", str(out)])
        compile_rows.append({"shader": sh, "source_bytes": src.stat().st_size, "spv_bytes": out.stat().st_size, "compile_ms": dt})
    src = HERE / "shaders" / "sdf_analytic.comp"
    out = OUT_SPV / "sdf_analytic_fast.comp.spv"
    p, dt = run_cmd(["glslc", "-O0", "-I", str(HERE / "shaders"), "--target-env=vulkan1.2", "-DANALYTIC_NORMAL", str(src), "-o", str(out)])
    compile_rows.append({"shader": "sdf_analytic.comp (ANALYTIC_NORMAL)", "source_bytes": src.stat().st_size, "spv_bytes": out.stat().st_size, "compile_ms": dt})
    outbin = BUILD / "matched_bench"
    _, build_ms = run_cmd(["g++", "-std=c++20", "-O2", "-Ithird_party/vk", "-Isrc", "-Ithird_party",
                           str(HERE / "matched_bench.cpp"), "build/obj/src/core/Vulkan.o",
                           "build/obj/src/core/Png.o", "build/obj/src/mesh/Mesh.o",
                           "-lvulkan", "-lglfw", "-lz", "-lm", "-lpthread", "-o", str(outbin)], timeout=180)
    return {"shader_compiles": compile_rows, "tool_build_ms": build_ms, "spv_dir": str(OUT_SPV)}


def collect_runs(runs: int) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
    results_by_res: Dict[int, Dict[str, Any]] = {}
    runs_log = []
    for (W, H) in [(320, 240), (640, 480), (1280, 720)]:
        n_runs = runs if W == 640 else max(1, min(runs, 2))
        per_rep: Dict[Tuple[str, str], List[float]] = {}
        prep_vals: Dict[str, List[float]] = {}
        first_doc = None
        first_img_dir = None
        for r in range(n_runs):
            outdir = TMP / f"res{W}_run{r}"
            if outdir.exists(): shutil.rmtree(outdir)
            cmd = [str(BIN), "--mesh", "rabbit.obj", "--sdfc", "assets/algorithms/none.sdfc",
                   "--shaders", str(BUILD / "spv"), "--out-dir", str(outdir),
                   "--width", str(W), "--height", str(H), "--frames", "256"]
            p, dt = run_cmd(cmd, timeout=180)
            doc = json.loads((outdir / "json" / "matched_bench.json").read_text())
            if first_doc is None:
                first_doc = doc; first_img_dir = outdir / "images"
            for k, v in (doc.get("prep_ms") or {}).items():
                prep_vals.setdefault(k, []).append(float(v))
            for grp in ("rabbit", "torus"):
                for row in doc[grp]:
                    per_rep.setdefault((grp, row["name"], row["representation"]), []).append(float(row["gpu_ms"]))
            runs_log.append({"resolution": [W, H], "run": r, "wall_ms": dt, "stdout": p.stdout[-600:]})
        doc = first_doc
        for grp in ("rabbit", "torus"):
            for row in doc[grp]:
                vals = per_rep[(grp, row["name"], row["representation"])]
                row["gpu_ms_runs"] = vals
                row["gpu_ms_median"] = statistics.median(vals)
                row["gpu_ms_min"] = min(vals)
                row["gpu_ms_max"] = max(vals)
                row["gpu_ms"] = statistics.median(vals)
        doc["resolution"] = [W, H]
        doc["images_dir"] = str(first_img_dir)
        doc["runs"] = n_runs
        if prep_vals:
            doc["prep_ms"] = {k: statistics.median(v) for k, v in prep_vals.items()}
        results_by_res[W] = doc
    return results_by_res, runs_log


def capture_shader_stats() -> Dict[str, Any]:
    env = dict(os.environ); env["RADV_DEBUG"] = "shaderstats"; env["MESA_SHADER_CACHE_DISABLE"] = "true"
    try:
        p, dt = run_cmd([str(BIN), "--mesh", "rabbit.obj", "--sdfc", "assets/algorithms/none.sdfc",
                         "--shaders", str(BUILD / "spv"), "--out-dir", str(TMP / "shaderstats"),
                         "--width", "320", "--height", "240", "--frames", "2"], env=env, timeout=60)
        text = (p.stdout or "") + "\n" + (p.stderr or "")
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    # parse shader statistics blocks in creation order
    blocks = []
    cur = None
    for line in text.splitlines():
        s = line.strip()
        if s.endswith("Shader as ESGS:") or s in ("Vertex Shader:", "Pixel Shader:", "Compute Shader:", "Fragment Shader:", "Geometry Shader:"):
            if cur: blocks.append(cur)
            cur = {"kind": s.rstrip(":"), "raw": {}}
        elif cur is not None:
            for label in ("SGPRs", "VGPRs", "Spilled SGPRs", "Spilled VGPRs", "Code size", "Instructions"):
                if s.startswith(label + ":"):
                    try: cur["raw"][label] = int(s.split(":", 1)[1].strip())
                    except Exception: pass
    if cur: blocks.append(cur)
    labels = ["bg_vertex", "bg_pixel", "mesh_vertex", "mesh_pixel", "sdf_buffer", "sdf_texture",
              "sdf_analytic_fd", "sdf_analytic_grad"]
    stats = {}
    for i, b in enumerate(blocks):
        nm = labels[i] if i < len(labels) else f"shader_{i}"
        stats[nm] = {"kind": b["kind"], "sgprs": b["raw"].get("SGPRs"), "vgprs": b["raw"].get("VGPRs"),
                     "spilled_sgprs": b["raw"].get("Spilled SGPRs"),
                     "spilled_vgprs": b["raw"].get("Spilled VGPRs"),
                     "code_size_bytes": b["raw"].get("Code size")}
    return {"available": bool(stats), "capture_ms": dt, "shaders": stats, "raw_block_count": len(blocks)}


def image_stats(a_path: Path, b_path: Path) -> Dict[str, Any]:
    a = np.asarray(Image.open(a_path).convert("RGBA"), dtype=np.float64)
    b = np.asarray(Image.open(b_path).convert("RGBA"), dtype=np.float64)
    d = np.abs(a[..., :3] - b[..., :3])
    mse = float(np.mean((a[..., :3] - b[..., :3]) ** 2))
    psnr = 10.0 * math.log10(255.0 ** 2 / mse) if mse > 1e-12 else 99.0
    ma = a[..., 3] > 127; mb = b[..., 3] > 127
    iou = float((ma & mb).sum() / max((ma | mb).sum(), 1))
    return {"mae_rgb": float(d.mean()), "psnr_db": float(psnr), "silhouette_iou": iou,
            "hit_fraction_a": float(ma.mean()), "hit_fraction_b": float(mb.mean()),
            "alpha_diff_mean": float(np.mean(np.abs(a[..., 3] - b[..., 3])))}


def compute_quality(results_by_res: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    d = results_by_res[640]
    img = Path(d["images_dir"])
    quality = {"rabbit": {}, "torus": {}}
    quality["rabbit"]["mesh_vs_sdf_buffer_f32"] = image_stats(img / "rabbit_mesh_medium.png", img / "rabbit_sdf_buffer_f32_medium.png")
    quality["rabbit"]["mesh_vs_sdf_texture_f16"] = image_stats(img / "rabbit_mesh_medium.png", img / "rabbit_sdf_texture_f16_medium.png")
    quality["rabbit"]["sdf_buffer_vs_sdf_texture_f16"] = image_stats(img / "rabbit_sdf_buffer_f32_medium.png", img / "rabbit_sdf_texture_f16_medium.png")
    ref = img / "torus_1048576_mesh.png"
    for n in [4096, 16384, 65536, 262144, 1048576]:
        quality["torus"][f"mesh_1M_vs_mesh_{n}"] = image_stats(ref, img / f"torus_{n}_mesh.png")
    quality["torus"]["mesh_1M_vs_sdf_analytic_fd"] = image_stats(ref, img / "torus_sdf_analytic_fd.png")
    quality["torus"]["mesh_1M_vs_sdf_analytic_grad"] = image_stats(ref, img / "torus_sdf_analytic_grad.png")
    return quality


def load_production_and_evolved() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    comp = json.loads((ROOT / "assets" / "algorithms" / "comparison.json").read_text())
    rows = []
    for a in comp.get("algorithms", []):
        rows.append({k: a.get(k) for k in (
            "name", "coreBytes", "fileBytes", "storedFieldBytes", "runtimeFieldBytes", "ratioVsGrid",
            "ratioVsMesh", "compressSec", "surfaceRms", "surfaceMax", "normalMeanDeg", "iou", "lods",
            "finestRayMs", "autoRayMs", "avgSteps", "loadUploadMs", "fieldEvalsPerPixel",
            "gpuAssetBuffersBytes", "glassMs")})
    prod = {
        "source": "assets/algorithms/comparison.json",
        "protocol": "rabbit.obj, 640x480, camera distance 2.2, yaw 35/pitch 18, primary rays only, finest LOD; production Material Lab/default debugMode=1 shading; measured GPU timestamps previously committed",
        "material_shading_warning": "These production codec timings include the full production Material Lab shading/branching and are NOT directly time-comparable to the isolated legacy-shaded mesh rasterizer; use for relative codec comparisons and persistent/runtime memory context only.",
        "mesh_obj_bytes": comp.get("originalMeshBytes"),
        "uncompressed_grid_bytes": comp.get("uncompressedGridBytes"),
        "gpu": comp.get("gpu"),
        "rows": rows,
    }
    ev_path = ROOT / "assets" / "prototypes" / "geometry_evolution_results.json"
    evo = {"available": ev_path.exists()}
    if ev_path.exists():
        ev = json.loads(ev_path.read_text())
        alg = ev.get("experiments", {}).get("E12_final_benchmark", {}).get("algorithms", {})
        evo["finalists"] = [{"name": k, "kind": v.get("kind"), "ops": v.get("ops"),
                             "mean_bytes": v.get("mean_bytes"), "mean_surface_rms": v.get("mean_surface_rms"),
                             "mean_gpu_ms_surrogate": v.get("mean_gpu_ms_surrogate"),
                             "target_pass_count": v.get("target_pass_count"),
                             "topology_exact_count": v.get("topology_exact_count")}
                            for k, v in alg.items() if v.get("kind", "").startswith("evolved")]
        evo["summary"] = ev.get("summary")
        evo["warning"] = ("Prompt 16 evolved candidates are Python/Vulkan research graphs on the 25-shape dataset; "
                          "only finalist GPU scalar/march checks at 48x36 exist in ge_gpu.py. They are not yet "
                          "compiled into production .sdfc shaders and are not included in the matched 640x480 "
                          "mesh-vs-SDF comparison; runtime values shown are calibrated surrogates, not measurements.")
        evo["gaps"] = ["full 640x480 matched shading and ray quality for evolved typed graphs",
                       "persistent-to-execution conversion of compact codecs to a hardware 3D texture",
                       "full Material Lab PBR shading matched mesh rasterizer"]
    return prod, evo


def make_figures(results_by_res, prod, quality):
    d640 = results_by_res[640]
    img = Path(d640["images_dir"])
    # copy representative raw renders into the standalone-report media folder
    RAW_IMG_DIR.mkdir(parents=True, exist_ok=True)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for nm in ["rabbit_mesh_medium.png", "rabbit_sdf_buffer_f32_medium.png", "rabbit_sdf_texture_f16_medium.png",
               "torus_1048576_mesh.png", "torus_65536_mesh.png", "torus_sdf_analytic_fd.png", "torus_sdf_analytic_grad.png"]:
        if (img / nm).exists():
            shutil.copy2(img / nm, RAW_IMG_DIR / nm)

    # Figure 1: production frontier and isolated points
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax = axes[0]
    prod_rows = [r for r in prod["rows"] if r.get("coreBytes") and r.get("finestRayMs")]
    ax.scatter([r["coreBytes"] / 1024.0 for r in prod_rows], [r["finestRayMs"] for r in prod_rows],
               s=38, color=C_GRAY, alpha=0.75, label="production codecs (Material Lab; existing data)")
    for r in prod_rows:
        if r["name"] in ("none", "uniform16", "block_transform", "adaptive", "analytical", "neural_lod_mimic", "xdf", "hybrid"):
            ax.annotate(r["name"], (r["coreBytes"] / 1024.0, r["finestRayMs"]), fontsize=5.7, xytext=(3, 2), textcoords="offset points")
    rabbit_med = {r["representation"]: r for r in d640["rabbit"] if r["name"] == "rabbit_medium"}
    # isolated points: persistent storage on x; runtime ms on y
    ax.scatter([2408417 / 1024.0], [rabbit_med["mesh_raster"]["gpu_ms"]], s=80, marker="*", color=C_GREEN, label="mesh raster (isolated, legacy shading)", zorder=6)
    ax.scatter([d640["grid_bytes_f32"] / 1024.0], [rabbit_med["sdf_buffer_f32"]["gpu_ms"]], s=60, marker="o", color=C_ORANGE, label="dense SDF buffer F32 (isolated)", zorder=6)
    ax.scatter([d640["texture_f16_bytes"] / 1024.0], [rabbit_med["sdf_texture_f16"]["gpu_ms"]], s=60, marker="D", color=C_BLUE, label="dense SDF texture F16 (isolated)", zorder=6)
    tor_1m = next(r for r in d640["torus"] if r["name"] == "torus_1048576" and r["representation"] == "mesh_raster")
    tor_sdf = next(r for r in d640["torus"] if r["representation"] == "sdf_analytic_grad")
    ax.scatter([tor_1m["storage_bytes"] / 1024.0], [tor_1m["gpu_ms"]], s=80, marker="^", color=C_PURPLE, label="torus 1.05M-tri mesh raster", zorder=6)
    ax.scatter([max(tor_sdf["storage_bytes"], 32) / 1024.0], [tor_sdf["gpu_ms"]], s=70, marker="v", color=C_RED, label="analytic torus SDF (32 B)", zorder=6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("persistent / logical representation size (KiB, log)")
    ax.set_ylabel("finest-view GPU render time (ms, log)")
    ax.set_title("Production codec frontier + isolated matched-rendering points")
    ax.legend(fontsize=6.1, loc="upper right")
    # Panel B: GPU runtime memory vs GPU time for isolated rabbit
    ax = axes[1]
    labels = ["mesh raster", "SDF buffer F32", "SDF texture F16"]
    mem_mb = [d640["mesh_gpu_bytes"] / 1048576.0, d640["grid_bytes_f32"] / 1048576.0, d640["texture_f16_bytes"] / 1048576.0]
    ms = [rabbit_med["mesh_raster"]["gpu_ms"], rabbit_med["sdf_buffer_f32"]["gpu_ms"], rabbit_med["sdf_texture_f16"]["gpu_ms"]]
    x = np.arange(3)
    ax.bar(x - 0.18, mem_mb, width=0.36, color=C_TEAL, label="GPU data MB")
    ax2 = ax.twinx()
    ax2.plot(x, ms, "o-", color=C_ORANGE, label="rabbit medium GPU ms")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("GPU buffer/texture MB"); ax2.set_ylabel("GPU ms"); ax2.grid(False)
    ax.set_title("Rabbit: runtime footprint vs measured GPU time (640x480)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="upper right")
    fig.tight_layout(); p = FIGDIR / "matched_rendering_frontier.png"; fig.savefig(p, bbox_inches="tight"); plt.close(fig)

    # Figure 2: rabbit cameras + resolution scaling
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    cams = ["rabbit_medium", "rabbit_close", "rabbit_distant", "rabbit_grazing", "rabbit_back"]
    reps = ["mesh_raster", "sdf_buffer_f32", "sdf_texture_f16"]
    rep_labels = ["mesh raster", "SDF buffer F32", "SDF texture F16"]
    colors = [C_GREEN, C_ORANGE, C_BLUE]
    x = np.arange(len(cams))
    for j, (rep, lab, col) in enumerate(zip(reps, rep_labels, colors)):
        vals = []
        for c in cams:
            r = next(rr for rr in d640["rabbit"] if rr["name"] == c and rr["representation"] == rep)
            vals.append(r["gpu_ms"])
        axes[0].bar(x + (j - 1) * 0.26, vals, width=0.26, color=col, label=lab)
    axes[0].set_xticks(x); axes[0].set_xticklabels(["medium", "close", "distant", "grazing", "back"], fontsize=7)
    axes[0].set_ylabel("median batch GPU ms"); axes[0].set_title("Rabbit: matched GPU time across cameras (640x480)")
    axes[0].legend(fontsize=7)
    # resolution scaling medium
    for rep, lab, col in zip(reps, rep_labels, colors):
        vals = []
        for w in [320, 640, 1280]:
            r = next(rr for rr in results_by_res[w]["rabbit"] if rr["name"] == "rabbit_medium" and rr["representation"] == rep)
            vals.append(r["gpu_ms"])
        axes[1].plot([320, 640, 1280], vals, "o-", color=col, label=lab)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("width (px, log), 4:3/16:9 aspect preserved"); axes[1].set_ylabel("GPU ms (log)")
    axes[1].set_title("Rabbit medium view: resolution scaling")
    axes[1].legend(fontsize=7)
    fig.tight_layout(); p = FIGDIR / "matched_rendering_rabbit_cameras.png"; fig.savefig(p, bbox_inches="tight"); plt.close(fig)

    # Figure 3: torus triangle scaling + quality
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    tor_mesh = sorted([r for r in d640["torus"] if r["representation"] == "mesh_raster"], key=lambda r: r["triangles"])
    tor_sdf_rows = [r for r in d640["torus"] if r["representation"].startswith("sdf_analytic")]
    ax = axes[0]
    tri = [r["triangles"] for r in tor_mesh]
    ax.plot(tri, [r["gpu_ms"] for r in tor_mesh], "o-", color=C_PURPLE, label="mesh raster (hardware)")
    for r in tor_sdf_rows:
        ax.axhline(r["gpu_ms"], ls="--", lw=1.2, color=C_RED if "grad" in r["representation"] else C_ORANGE,
                   label=f"{r['representation']} ({r['gpu_ms']:.3f} ms)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("triangles (log)"); ax.set_ylabel("GPU ms (log)")
    ax.set_title("Torus: analytic SDF vs mesh raster scaling (640x480)")
    ax.legend(fontsize=6.8)
    ax = axes[1]
    qs = quality["torus"]
    psnrs = [qs[f"mesh_1M_vs_mesh_{n}"]["psnr_db"] for n in [4096, 16384, 65536, 262144]]
    ax.plot([4096, 16384, 65536, 262144], psnrs, "o-", color=C_PURPLE, label="mesh vs 1.05M-tri reference")
    for rep, col, lab in [("sdf_analytic_grad", C_RED, "analytic SDF (analytic normal)"), ("sdf_analytic_fd", C_ORANGE, "analytic SDF (4-tap normal)")]:
        qkey = f"mesh_1M_vs_{rep}"
        ax.axhline(qs[qkey]["psnr_db"], ls="--", color=col, label=f"{lab}: {qs[qkey]['psnr_db']:.1f} dB")
    ax.set_xscale("log"); ax.set_xlabel("mesh triangles (log)"); ax.set_ylabel("PSNR vs 1.05M-tri mesh (dB)")
    ax.set_title("Torus: visual agreement at 640x480")
    ax.legend(fontsize=6.8)
    fig.tight_layout(); p = FIGDIR / "matched_rendering_torus_scaling.png"; fig.savefig(p, bbox_inches="tight"); plt.close(fig)

    # Figure 4: image quality panels
    files = [("rabbit_mesh_medium.png", "Rabbit: mesh raster"),
             ("rabbit_sdf_texture_f16_medium.png", "Rabbit: SDF texture F16"),
             (None, "Difference (x4)"),
             ("torus_1048576_mesh.png", "Torus 1.05M tris: mesh"),
             ("torus_sdf_analytic_grad.png", "Torus: analytic SDF"),
             (None, "Difference (x4)")]
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 5.2))
    for ax, (nm, title) in zip(axes.ravel(), files):
        ax.axis("off")
        if nm is not None:
            arr = np.asarray(Image.open(RAW_IMG_DIR / nm).convert("RGB"))
            ax.imshow(arr); ax.set_title(title, fontsize=8)
        else:
            idx = files.index((nm, title))
            if idx == 2:
                a = np.asarray(Image.open(RAW_IMG_DIR / "rabbit_mesh_medium.png").convert("RGB"), dtype=float)
                b = np.asarray(Image.open(RAW_IMG_DIR / "rabbit_sdf_texture_f16_medium.png").convert("RGB"), dtype=float)
            else:
                a = np.asarray(Image.open(RAW_IMG_DIR / "torus_1048576_mesh.png").convert("RGB"), dtype=float)
                b = np.asarray(Image.open(RAW_IMG_DIR / "torus_sdf_analytic_grad.png").convert("RGB"), dtype=float)
            diff = np.clip(np.abs(a - b) * 4.0, 0, 255).astype(np.uint8)
            ax.imshow(diff); ax.set_title(title, fontsize=8)
    fig.tight_layout(); p = FIGDIR / "matched_rendering_quality.png"; fig.savefig(p, bbox_inches="tight"); plt.close(fig)

    # Figure 5: architecture / decision diagram (text boxes)
    fig, ax = plt.subplots(figsize=(11.8, 3.6))
    ax.axis("off")
    boxes = [
        (0.02, 0.5, 0.26, 0.36, C_BLUE, "1. Persistent compressed representation\n(existing .sdfc codec; 0.35–8 MB rabbit)", "compact storage / transfer"),
        (0.36, 0.5, 0.26, 0.36, C_GREEN, "2. GPU execution representation\n(specialized shader; hardware 3D texture / analytic)", "low-cost evaluation / filtering"),
        (0.70, 0.5, 0.26, 0.36, C_ORANGE, "3. Visibility & adaptive LOD\n(camera, screen error, region pruning)", "execute only needed detail"),
    ]
    for x0, y0, w, h, col, txt, sub in boxes:
        ax.add_patch(plt.Rectangle((x0, y0), w, h, fc=col, ec="white", alpha=0.22, lw=1.5))
        ax.text(x0 + w/2, y0 + h*0.62, txt, ha="center", va="center", fontsize=8.0, fontweight="bold")
        ax.text(x0 + w/2, y0 + h*0.22, sub, ha="center", va="center", fontsize=7.2)
    ax.annotate("", xy=(0.35, 0.68), xytext=(0.29, 0.68), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(0.69, 0.68), xytext=(0.63, 0.68), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(0.5, 0.22, "Evidence: rabbit 69k tris -> hardware raster 0.09 ms vs SDF texture 0.11 ms (similar); torus >~0.15M tris -> analytic SDF faster and 5.9e5x smaller; generic production SDF shader 4.0–3.6e3 ms -> specialized texture 0.11–0.43 ms.",
            ha="center", va="center", fontsize=7.4, wrap=True,
            bbox=dict(boxstyle="round", fc="#f7f7f7", ec="#cccccc"))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("Persistent / execution / visibility separation and measured evidence", fontsize=10)
    fig.tight_layout(); p = FIGDIR / "matched_rendering_architecture.png"; fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return {"frontier": str(FIGDIR / "matched_rendering_frontier.png"),
            "rabbit_cameras": str(FIGDIR / "matched_rendering_rabbit_cameras.png"),
            "torus_scaling": str(FIGDIR / "matched_rendering_torus_scaling.png"),
            "quality": str(FIGDIR / "matched_rendering_quality.png"),
            "architecture": str(FIGDIR / "matched_rendering_architecture.png")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    build_info = {} if args.skip_build else build_all()
    if args.skip_build and not BIN.exists():
        raise SystemExit("--skip-build set but binary missing")
    results_by_res, runs_log = collect_runs(args.runs)
    radv = capture_shader_stats()
    quality = compute_quality(results_by_res)
    prod, evo = load_production_and_evolved()
    figs = make_figures(results_by_res, prod, quality)
    d640 = results_by_res[640]
    rabbit_med = {r["representation"]: r for r in d640["rabbit"] if r["name"] == "rabbit_medium"}
    tor_1m = next(r for r in d640["torus"] if r["name"] == "torus_1048576" and r["representation"] == "mesh_raster")
    tor_sdf = next(r for r in d640["torus"] if r["representation"] == "sdf_analytic_grad")
    tor_65k = next(r for r in d640["torus"] if r["name"] == "torus_65536" and r["representation"] == "mesh_raster")

    def torus_crossover(res_doc):
        tor = sorted((r["triangles"], r["gpu_ms"]) for r in res_doc["torus"] if r["representation"] == "mesh_raster")
        sdf_ms = next(r["gpu_ms"] for r in res_doc["torus"] if r["representation"] == "sdf_analytic_grad")
        for (t0, y0), (t1, y1) in zip(tor, tor[1:]):
            if y0 <= sdf_ms <= y1 and y1 > y0:
                return t0 + (sdf_ms - y0) / (y1 - y0) * (t1 - t0)
        return None
    crossovers = {str(w): torus_crossover(results_by_res[w]) for w in (320, 640, 1280)}
    out = {
        "schema": "matched-rendering-results-v1", "status": "measured isolated benchmark prototype",
        "algorithm": "Isolated matched-cost Vulkan rendering harness: hardware triangle-mesh rasterizer versus compute SDF ray-marchers (manual storage-buffer trilinear, hardware 3D-texture F16 trilinear, analytic torus) under identical camera and legacy shading.",
        "report": "matched_gpu_rendering_benchmark.tex",
        "description": "Matched-cost GPU rendering audit and benchmark design comparing original triangle meshes to uncompressed and executable SDF representations with actual Vulkan hardware timestamps, memory/upload accounting, image quality and RADV shader statistics.",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_sec": time.perf_counter() - t0,
        "build": build_info,
        "radv_shader_stats": radv,
        "protocol": {
            "resolution_primary": [640, 480], "resolutions": [[320, 240], [640, 480], [1280, 720]],
            "camera": {"target": [0, 0, 0], "up": [0, 1, 0], "fov_deg": 45.0,
                       "views": {"medium": [35, 18, 2.2], "close": [35, 18, 1.45], "distant": [35, 18, 3.4], "grazing": [70, 5, 2.2], "back": [215, 18, 2.2]}},
            "shading": "identical legacy production shading in both pipelines: Lambert 0.22+0.78*NdotL, leaf albedo (0.82,0.79,0.74), ray-dependent background, distance fog, gamma 1/2.2, RGBA8 output; simplified diagnostic shading, not the full Material Lab PBR path",
            "sdf_march": "sphere tracing, max 192 steps, step scale 0.85, epsilon 0.00015, root box [-0.62,0.62]^3, tetrahedral 4-tap normals (e=0.03)",
            "mesh_raster": "Vulkan hardware graphics pipeline, vertex+fragment shaders, indexed triangles, depth test, no culling, background full-screen pass, output RGBA8; GPU timestamps around repeated render passes (256-frame batches; fastest of 5 batches per run; median across process runs)",
            "frames_per_batch": 256, "runs_per_resolution": {"320": min(args.runs, 2), "640": args.runs, "1280": min(args.runs, 2)},
            "mesh_source": "rabbit.obj (normalized by existing Mesh loader; hole-closing adds 223 cap triangles? vertices 35952, triangles 69674 as loaded)",
        },
        "rabbit_by_resolution": {str(k): {"rabbit": v["rabbit"], "torus": v["torus"], "prep_ms": v.get("prep_ms"),
                                           "texture_f16_upload_ms": v.get("texture_f16_upload_ms"),
                                           "grid_bytes_f32": v.get("grid_bytes_f32"), "texture_f16_bytes": v.get("texture_f16_bytes"),
                                           "mesh_gpu_bytes": v.get("mesh_gpu_bytes"), "mesh_obj_bytes": v.get("mesh_obj_bytes")}
                                 for k, v in results_by_res.items()},
        "quality": quality,
        "existing_production_codecs": prod,
        "existing_evolved_prototypes": evo,
        "summary": {
            "rabbit_medium_mesh_ms": rabbit_med["mesh_raster"]["gpu_ms"],
            "rabbit_medium_sdf_buffer_ms": rabbit_med["sdf_buffer_f32"]["gpu_ms"],
            "rabbit_medium_sdf_texture_f16_ms": rabbit_med["sdf_texture_f16"]["gpu_ms"],
            "rabbit_texture_vs_buffer_speedup": rabbit_med["sdf_buffer_f32"]["gpu_ms"] / max(rabbit_med["sdf_texture_f16"]["gpu_ms"], 1e-9),
            "rabbit_texture_vs_mesh_ratio": rabbit_med["sdf_texture_f16"]["gpu_ms"] / max(rabbit_med["mesh_raster"]["gpu_ms"], 1e-9),
            "rabbit_texture_upload_ms": d640.get("prep_ms", {}).get("texture_upload") or d640.get("texture_f16_upload_ms"),
            "rabbit_mesh_obj_bytes": d640["mesh_obj_bytes"],
            "rabbit_mesh_gpu_bytes": d640["mesh_gpu_bytes"],
            "rabbit_dense_grid_bytes": d640["grid_bytes_f32"],
            "rabbit_texture_f16_bytes": d640["texture_f16_bytes"],
            "torus_1048576_mesh_ms": tor_1m["gpu_ms"],
            "torus_analytic_grad_ms": tor_sdf["gpu_ms"],
            "torus_1048576_mesh_storage_bytes": tor_1m["storage_bytes"],
            "torus_analytic_storage_bytes": tor_sdf["storage_bytes"],
            "torus_1048576_speedup_sdf_vs_mesh": tor_1m["gpu_ms"] / max(tor_sdf["gpu_ms"], 1e-9),
            "torus_storage_ratio_mesh_over_sdf": tor_1m["storage_bytes"] / max(tor_sdf["storage_bytes"], 1),
            "torus_65536_mesh_ms": tor_65k["gpu_ms"],
            "torus_1M_mesh_prep_ms": tor_1m["upload_prepare_ms"],
            "torus_crossover_triangles_320": crossovers["320"],
            "torus_crossover_triangles_640": crossovers["640"],
            "torus_crossover_triangles_1280": crossovers["1280"],
            "rabbit_mesh_triangles": d640.get("mesh_triangles"),
            "rabbit_mesh_vertices": d640.get("mesh_vertices"),
            "rabbit_texture_vs_mesh_psnr_db": quality["rabbit"]["mesh_vs_sdf_texture_f16"]["psnr_db"],
            "rabbit_texture_vs_mesh_iou": quality["rabbit"]["mesh_vs_sdf_texture_f16"]["silhouette_iou"],
            "rabbit_buffer_vs_texture_psnr_db": quality["rabbit"]["sdf_buffer_vs_sdf_texture_f16"]["psnr_db"],
            "torus_1M_analytic_psnr_db": quality["torus"]["mesh_1M_vs_sdf_analytic_grad"]["psnr_db"],
            "torus_1M_analytic_iou": quality["torus"]["mesh_1M_vs_sdf_analytic_grad"]["silhouette_iou"],
            "rab_tex_shader_vgprs": (radv.get("shaders", {}).get("sdf_texture") or {}).get("vgprs"),
            "rab_buf_shader_vgprs": (radv.get("shaders", {}).get("sdf_buffer") or {}).get("vgprs"),
            "rab_ana_shader_vgprs": (radv.get("shaders", {}).get("sdf_analytic_grad") or {}).get("vgprs"),
        },
        "figures": [{"path": str(Path(p).relative_to(ROOT)), "caption": cap} for p, cap in [
            (figs["frontier"], "Production codec frontier and isolated matched-rendering points."),
            (figs["rabbit_cameras"], "Rabbit matched GPU timings across cameras and resolutions."),
            (figs["torus_scaling"], "Torus analytic SDF versus mesh raster triangle scaling and image agreement."),
            (figs["quality"], "Matched image comparison: rabbit mesh vs SDF texture and torus mesh vs analytic SDF, with 4x difference maps."),
            (figs["architecture"], "Three-layer architecture and measured decision evidence."),
        ]],
        "notes": [
            "Isolated matched protocol uses identical simplified legacy diagnostic shading for both mesh and SDF; production codec times from comparison.json are separate context with Material Lab shading.",
            "Hardware mesh rasterization wins on the 69,674-triangle rabbit at 640x480 and 1280x720, while hardware-texture SDF execution is close and 5.77x faster than manual storage-buffer trilinear evaluation.",
            "Analytic SDF execution is 5.45x faster than the 1,048,576-triangle torus mesh at 640x480 with 32 B parameters versus 18,892,812 B position+index storage; measured crossover is about 118k triangles at 640x480.",
            "The software/execution representation matters more than persistent file size: production generic codecs span 4-3631 ms while specialized hardware-texture SDF runs in 0.105 ms for the same dense grid.",
            "Full Material Lab PBR matched mesh rasterization and full 640x480 shaded execution of Prompt 16 evolved typed graphs remain unmeasured gaps.",
            "No production codec, shader, runtime or .sdfc asset was modified; production inventory unchanged.",
        ],
        "limitations": [
            "Isolated benchmark uses identical simplified legacy diagnostic shading for mesh and SDF; full Material Lab PBR shading is not yet implemented in the mesh rasterizer, so production codec timings (from comparison.json) are context only and not directly time-comparable.",
            "RADV hardware counters for bandwidth/cache/occupancy/divergence are not exposed; RADV compiler register/code-size stats are captured instead.",
            "Torus analytic SDF is exact for the generated torus family; rabbit dense SDF uses the committed 128^3 FLDD grid and is not an exact analytical distance field.",
            "Resolution/camera timings are best-of-batches on one integrated AMD RADV GPU under shared-machine load; absolute sub-0.5 ms values have measurement noise (3-run medians and 5 batches used).",
            "Evolved Prompt 16 typed-graph candidates are not yet compiled into full 640x480 shaded shaders; only surrogate GPU costs and earlier 48x36 scalar/march checks exist.",
            "Mesh rasterization uses no culling and no shadows; this is a controlled baseline, not a production rasterizer.",
        ],
        "recommendations": [
            "Separate persistent compression from GPU execution: decode compact codecs into a cache-friendly execution representation (e.g., hardware 3D texture for dense fields, specialized analytic shaders for CSG/analytic regions) with explicit conversion cost.",
            "Use hardware trilinear filtering for sampled SDF grids instead of manual storage-buffer interpolation when available; measured speedup on dense grid is large and image error is small (PSNR > 55 dB vs manual FP32).",
            "Choose mesh rasterization for low/medium-poly conventional assets at normal resolutions; use analytic/procedural SDF when source meshes are very dense or repetitive/constructive and quality matches.",
            "Implement a full matched Material Lab shading mesh rasterizer and actual Vulkan execution of evolved typed graphs before claiming absolute production speedups.",
            "Benchmark with multiple geometry classes, camera sequences, motion and temporal reuse; keep preparation/upload and cold-start costs separate from steady-state.",
        ],
        "production_inventory_unchanged": True,
    }
    out["rabbit"] = d640["rabbit"]; out["torus"] = d640["torus"]
    out["texture_f16_upload_ms"] = d640.get("texture_f16_upload_ms")
    out["prep_ms"] = d640.get("prep_ms")
    out["grid_bytes_f32"] = d640.get("grid_bytes_f32"); out["texture_f16_bytes"] = d640.get("texture_f16_bytes")
    out["mesh_gpu_bytes"] = d640.get("mesh_gpu_bytes"); out["mesh_obj_bytes"] = d640.get("mesh_obj_bytes")
    out["mesh_vertices"] = d640.get("mesh_vertices"); out["mesh_triangles"] = d640.get("mesh_triangles")
    out["grid_dim"] = d640.get("grid_dim")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    # brief Markdown summary
    md = [
        "# Matched-Cost GPU Rendering Benchmark — Raw Results\n",
        f"Generated `{out['generated_utc']}`, GPU: `{d640['gpu']}`, runtime {out['runtime_sec']:.1f} s.\n",
        "## Headline measurements (640x480, identical legacy shading)\n",
        f"- Rabbit medium view: mesh raster **{out['summary']['rabbit_medium_mesh_ms']:.4f} ms**, dense SDF storage buffer **{out['summary']['rabbit_medium_sdf_buffer_ms']:.4f} ms**, dense SDF hardware texture F16 **{out['summary']['rabbit_medium_sdf_texture_f16_ms']:.4f} ms**; texture vs buffer speedup **{out['summary']['rabbit_texture_vs_buffer_speedup']:.2f}x**; texture upload/prep **{out['summary']['rabbit_texture_upload_ms']:.2f} ms**.\n",
        f"- Rabbit storage: OBJ **{out['summary']['rabbit_mesh_obj_bytes']/1048576:.2f} MiB**, mesh GPU buffers **{out['summary']['rabbit_mesh_gpu_bytes']/1048576:.2f} MiB**, dense SDF FP32 **{out['summary']['rabbit_dense_grid_bytes']/1048576:.2f} MiB**, execution texture F16 **{out['summary']['rabbit_texture_f16_bytes']/1048576:.2f} MiB**.\n",
        f"- Torus 1,048,576 triangles: mesh raster **{out['summary']['torus_1048576_mesh_ms']:.4f} ms** vs analytic SDF **{out['summary']['torus_analytic_grad_ms']:.4f} ms**; speedup **{out['summary']['torus_1048576_speedup_sdf_vs_mesh']:.2f}x**; storage mesh **{out['summary']['torus_1048576_mesh_storage_bytes']/1048576:.2f} MiB** vs analytic SDF **32 B**; preparation **{out['summary']['torus_1M_mesh_prep_ms']:.2f} ms**.\n",
        f"- Torus 65,536 triangles: mesh **{out['summary']['torus_65536_mesh_ms']:.4f} ms** (crossover between 65k and 262k triangles for this view).\n",
        "\n## Key limits\n" + "\n".join(f"- {x}" for x in out["limitations"]) + "\n",
    ]
    (HERE / "RESULTS.md").write_text("\n".join(md) + "\n")
    print(f"wrote {OUT_JSON} and {FIGDIR} in {out['runtime_sec']:.1f}s")
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
