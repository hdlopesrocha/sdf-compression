#!/usr/bin/env python3
"""Perceptual Rate-Distortion Layer (PRDL) prototype on the rabbit SDF assets.

This is an offline, reproducible research prototype for docs/report/perceptual_sdf_compression.tex.
It does NOT modify the codec/runtime/shaders/format:

  1. renders the uncompressed reference asset (`none.sdfc`) and a set of existing compressed
     candidate assets (`assets/algorithms/*.sdfc`) through the existing `build/sdfc render` CLI
     on a multi-view camera set, multiple material/lighting conditions, and a held-out glass
     secondary-ray condition;
  2. computes display-referred image/perceptual metrics against the reference (full/masked
     RGB MSE + PSNR, Gaussian-window SSIM, L1 luminance, importance-weighted L1, Sobel gradient
     error, silhouette IoU from solid-background visibility masks) and per-view visibility /
     structural-importance maps (silhouette band + edge energy + local contrast);
  3. ranks existing codecs by geometric-only criteria from assets/algorithms/comparison.json
     versus measured multi-view perceptual quality, and runs a perceptual weighted
     rate-distortion selector (minimise storage + lambda * perceptual distortion under
     geometric/topology floors) compared with geometric-only RD allocation;
  4. writes assets/prototypes/perceptual_results.json, multi-view figures under
     docs/report/figures/prototypes/perceptual_*.png and prints measured data for RESULTS.md.

All numbers are measured from CLI stdout / PNG pixels / comparison.json; nothing is hand-edited.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parents[3]
BIN_DEFAULT = ROOT / "build" / "sdfc"
SHADER_DIR_DEFAULT = ROOT / "build" / "shaders"
COMP_PATH = ROOT / "assets" / "algorithms" / "comparison.json"
ALG_DIR = ROOT / "assets" / "algorithms"
FIG_DIR = ROOT / "docs" / "report" / "figures" / "prototypes"
OUT_JSON = ROOT / "assets" / "prototypes" / "perceptual_results.json"
REPORT_REL = "docs/report/perceptual_sdf_compression.tex"

REFERENCE = "none"
CANDIDATES = [
    "uniform16",
    "narrowband",
    "wavelet",
    "lifting_wavelet",
    "block_transform",
    "tensor_train",
    "symbol",
    "adaptive",
    "neural_evolutionary",
    "neural_lod_mimic_lipschitz_interp",
    "analytical",
]
ALL_ASSETS = [REFERENCE] + CANDIDATES

VIEWS = [
    {"name": "front",    "yaw": 35,  "pitch": 18, "distance": 2.20, "fov": 45},
    {"name": "side",     "yaw": 100, "pitch": 8,  "distance": 2.20, "fov": 45},
    {"name": "back",     "yaw": 170, "pitch": 20, "distance": 2.20, "fov": 45},
    {"name": "opposite", "yaw": 250, "pitch": 12, "distance": 2.20, "fov": 45},
    {"name": "high",     "yaw": 60,  "pitch": 55, "distance": 2.00, "fov": 45},
    {"name": "close",    "yaw": 35,  "pitch": 10, "distance": 1.55, "fov": 45},
]
VIEW_BY_NAME = {v["name"]: v for v in VIEWS}

CONDITIONS = {
    "neutral": {
        "description": "neutral opaque material, photosphere sky, eval effort 1 (primary rays)",
        "args": ["--material", "neutral", "--sky", "photosphere", "--eval-effort", "1"],
        "views": [v["name"] for v in VIEWS],
    },
    "stone": {
        "description": "rough diffuse stone material, photosphere sky, eval effort 2 (shadows enabled)",
        "args": ["--material", "stone", "--sky", "photosphere", "--eval-effort", "2"],
        "views": [v["name"] for v in VIEWS],
    },
    "metal": {
        "description": "smooth metallic material, photosphere sky, eval effort 2 (traced reflections + shadows)",
        "args": ["--material", "metal", "--sky", "photosphere", "--eval-effort", "2"],
        "views": [v["name"] for v in VIEWS],
    },
    "glass": {
        "description": "held-out transmissive glass material, photosphere sky, eval effort 2 (reflection/refraction defaults 8/4)",
        "args": ["--material", "glass", "--sky", "photosphere", "--eval-effort", "2"],
        "views": ["front", "side"],
    },
}
MASK_ARGS = ["--material", "neutral", "--sky", "solid", "--eval-effort", "1"]
WIDTH, HEIGHT = 320, 240


# ----------------------------------------------------------------------------- utilities
def round_floats(x, nd=6):
    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        return round(x, nd)
    if isinstance(x, dict):
        return {k: round_floats(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [round_floats(v, nd) for v in x]
    if isinstance(x, (np.floating,)):
        return round(float(x), nd)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def render_key(asset, view, cond):
    return f"{asset}__{view}__{cond}"


def run_render(bin_path, shader_dir, asset, view_name, cond_name, args, out_dir,
               lods, force=False, timeout=180):
    view = VIEW_BY_NAME[view_name]
    out_png = out_dir / "renders" / f"{render_key(asset, view_name, cond_name)}.png"
    meta_path = out_dir / "renders" / f"{render_key(asset, view_name, cond_name)}.json"
    if not force and out_png.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("asset") == asset and meta.get("view") == view_name and meta.get("condition") == cond_name:
                return meta
        except Exception:
            pass
    out_dir.joinpath("renders").mkdir(parents=True, exist_ok=True)
    asset_path = ALG_DIR / f"{asset}.sdfc"
    cmd = [
        str(bin_path), "render",
        "--asset", str(asset_path),
        "--out", str(out_png),
        "--width", str(WIDTH), "--height", str(HEIGHT),
        "--yaw", str(view["yaw"]), "--pitch", str(view["pitch"]),
        "--distance", str(view["distance"]), "--fov", str(view["fov"]),
        "--lod", "manual", "--manual-lod", str(max(lods - 1, 0)),
        "--settle", "1", "--shader-dir", str(shader_dir),
    ] + list(args)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=timeout)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        raise RuntimeError(f"render failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout[-3000:]}")
    txt = p.stdout
    gpu_ms = None
    m = re.search(r"GPU/CPU time ([0-9.]+) ms", txt)
    if m:
        gpu_ms = float(m.group(1))
    hit_rate = avg_steps = avg_res = None
    m = re.search(r"([0-9.]+)% hits, avg steps ([0-9.]+), avg residual accesses ([0-9.]+)", txt)
    if m:
        hit_rate, avg_steps, avg_res = float(m.group(1)) / 100.0, float(m.group(2)), float(m.group(3))
    lod_avg = None
    m = re.search(r"selectedLOD avg=([0-9.]+)", txt)
    if m:
        lod_avg = float(m.group(1))
    counts = {}
    for key in ("reflRays", "reflSteps", "transRays", "transSteps", "transFallbacks",
                "transBounces", "shadowRays", "shadowSteps", "matShaded", "blended"):
        m = re.search(rf"\b{key}=(\d+)", txt)
        if m:
            counts[key] = int(m.group(1))
    meta = {
        "asset": asset, "view": view_name, "condition": cond_name,
        "png": str(out_png), "cmd": " ".join(cmd),
        "width": WIDTH, "height": HEIGHT,
        "wall_ms": wall_ms, "gpu_ms": gpu_ms,
        "hit_rate": hit_rate, "avg_steps": avg_steps, "avg_residual_accesses": avg_res,
        "selected_lod_avg": lod_avg, "counts": counts,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


# ----------------------------------------------------------------------------- pixel metrics
def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def load_mask(path):
    raw = np.asarray(Image.open(path).convert("RGB"))
    bg = raw[0, 0].astype(np.int32)
    mask = np.any(np.abs(raw.astype(np.int32) - bg) > 1, axis=2)
    return mask.astype(bool)


def luma(img):
    return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]


def gaussian_blur(img, sigma=1.5, radius=None):
    if radius is None:
        radius = int(3.5 * sigma + 0.5)
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (xs / sigma) ** 2)
    k /= k.sum()
    h, w = img.shape
    p = np.pad(img, ((0, 0), (radius, radius)), mode="reflect")
    tmp = np.zeros((h, w), dtype=np.float32)
    for i, ki in enumerate(k):
        tmp += ki * p[:, i:i + w]
    p = np.pad(tmp, ((radius, radius), (0, 0)), mode="reflect")
    out = np.zeros((h, w), dtype=np.float32)
    for i, ki in enumerate(k):
        out += ki * p[i:i + h, :]
    return out


def ssim_maps(ref_l, cand_l, mask):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu1 = gaussian_blur(ref_l)
    mu2 = gaussian_blur(cand_l)
    mu1sq, mu2sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = gaussian_blur(ref_l * ref_l) - mu1sq
    s2 = gaussian_blur(cand_l * cand_l) - mu2sq
    s12 = gaussian_blur(ref_l * cand_l) - mu12
    smap = ((2 * mu12 + C1) * (2 * s12 + C2)) / ((mu1sq + mu2sq + C1) * (s1 + s2 + C2) + 1e-12)
    full = float(smap.mean())
    msum = float(mask.sum())
    masked = float((smap * mask).sum() / msum) if msum > 0 else full
    return full, masked, smap


def sobel(l):
    p = np.pad(l, 1, mode="edge")
    gx = (p[0:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[0:-2, 0:-2] + 2 * p[1:-1, 0:-2] + p[2:, 0:-2])
    gy = (p[2:, 0:-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[0:-2, 0:-2] + 2 * p[0:-2, 1:-1] + p[0:-2, 2:])
    return np.sqrt(gx * gx + gy * gy)


def dilate(mask, radius):
    h, w = mask.shape
    p = np.pad(mask, radius, mode="constant", constant_values=False)
    out = np.zeros_like(mask)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out |= p[dy:dy + h, dx:dx + w]
    return out


def erode(mask, radius=1):
    return ~dilate(~mask, radius)


def structural_importance(ref_rgb, mask):
    """View/condition-dependent structural importance proxy:
    edge/gradient energy + silhouette band + local luminance contrast + uniform floor.
    Returns normalized weight map (mean 1 over mask) and component maps."""
    L = luma(ref_rgb)
    G = sobel(L)
    msum = max(int(mask.sum()), 1)
    gp = float(np.percentile(G[mask], 95)) if mask.any() else 1.0
    Gn = np.clip(G / (gp + 1e-8), 0.0, 2.0)
    lc = np.abs(L - gaussian_blur(L, sigma=4.0))
    lcp = float(np.percentile(lc[mask], 95)) if mask.any() else 1.0
    lcn = np.clip(lc / (lcp + 1e-8), 0.0, 2.0)
    boundary = mask & ~erode(mask, 1)
    band = dilate(boundary, 4) & mask
    raw = mask.astype(np.float32) * (0.40 * Gn + 0.30 * band.astype(np.float32)
                                     + 0.20 * lcn + 0.10)
    if mask.any() and raw[mask].mean() > 0:
        raw = raw / raw[mask].mean()
    raw[~mask] = 0.0
    stats = {
        "object_fraction": float(mask.mean()),
        "mask_pixels": int(mask.sum()),
        "silhouette_band_fraction_of_object": float(band.sum() / msum),
        "mean_gradient": float(G[mask].mean()) if mask.any() else 0.0,
        "mean_local_contrast": float(lc[mask].mean()) if mask.any() else 0.0,
        "mean_weight_over_object": float(raw[mask].mean()) if mask.any() else 0.0,
        "p95_weight_over_object": float(np.percentile(raw[mask], 95)) if mask.any() else 0.0,
    }
    return raw.astype(np.float32), stats, {"luma": L, "gradient": G, "boundary": boundary, "band": band}


def silhouette_metrics(ref_mask, cand_mask):
    inter = float(np.logical_and(ref_mask, cand_mask).sum())
    union = float(np.logical_or(ref_mask, cand_mask).sum())
    xor = float(np.logical_xor(ref_mask, cand_mask).sum())
    iou = inter / union if union > 0 else 1.0
    return {"silhouette_iou": iou, "silhouette_xor_frac": xor / union if union > 0 else 0.0,
            "ref_object_fraction": float(ref_mask.mean()),
            "cand_object_fraction": float(cand_mask.mean())}


def pair_metrics(ref_rgb, cand_rgb, ref_mask, cand_mask, weights, sil):
    diff = ref_rgb - cand_rgb
    full_mse = float(np.mean(diff * diff))
    msum = max(int(ref_mask.sum()), 1)
    mse_mask = float(np.mean(diff[ref_mask] ** 2)) if ref_mask.any() else full_mse
    psnr_full = float(10.0 * math.log10(1.0 / max(full_mse, 1e-12)))
    psnr_mask = float(10.0 * math.log10(1.0 / max(mse_mask, 1e-12)))
    ref_l, cand_l = luma(ref_rgb), luma(cand_rgb)
    dl = np.abs(ref_l - cand_l)
    l1_mask = float(dl[ref_mask].mean()) if ref_mask.any() else float(dl.mean())
    wsum = float(weights.sum())
    weighted_l1 = float((weights * dl).sum() / wsum) if wsum > 0 else l1_mask
    ssim_full, ssim_mask, _ = ssim_maps(ref_l, cand_l, ref_mask)
    g_ref, g_cand = sobel(ref_l), sobel(cand_l)
    gd = np.abs(g_cand - g_ref)
    grad_abs = float(gd[ref_mask].mean()) if ref_mask.any() else float(gd.mean())
    grad_ref_mean = float(g_ref[ref_mask].mean()) if ref_mask.any() else float(g_ref.mean())
    grad_rel = grad_abs / max(grad_ref_mean, 1e-6)
    # Mass-weighted (importance-weighted) gradient error: emphasizes edges/silhouette bands.
    weighted_grad_rel = float((weights * gd).sum() / max(float((weights * g_ref).sum()), 1e-6))
    # Bounded composite perceptual quality score (higher is better); heuristic proxy documented in JSON.
    ssim_comp = float(np.clip(0.5 * (ssim_full + ssim_mask), 0.0, 1.0))
    psnr_comp = float(np.clip(psnr_mask / 50.0, 0.0, 1.0))
    sil_comp = float(np.clip(sil["silhouette_iou"], 0.0, 1.0))
    edge_comp = float(math.exp(-min(grad_rel, 20.0)))
    imp_comp = float(math.exp(-min(weighted_l1 / 0.05, 20.0)))
    pqs = 0.30 * ssim_comp + 0.20 * psnr_comp + 0.20 * sil_comp + 0.15 * edge_comp + 0.15 * imp_comp
    return {
        "full_mse": full_mse, "masked_mse": mse_mask,
        "psnr_full_db": psnr_full, "psnr_mask_db": psnr_mask,
        "l1_mask": l1_mask, "weighted_l1": weighted_l1,
        "ssim_full": ssim_full, "ssim_mask": ssim_mask,
        "grad_error_abs": grad_abs, "grad_error_rel": grad_rel,
        "weighted_grad_error_rel": weighted_grad_rel,
        "perceptual_quality_score": pqs,
        **sil,
    }


def quantile(vals, q):
    if not vals:
        return None
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q))


def mean(vals):
    return float(np.mean(vals)) if vals else None


# ----------------------------------------------------------------------------- main pipeline
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", default=str(BIN_DEFAULT), help="sdfc binary (default build/sdfc)")
    ap.add_argument("--shader-dir", default=str(SHADER_DIR_DEFAULT))
    ap.add_argument("--work-dir", default="/tmp/opencode/perceptual_prototype")
    ap.add_argument("--force", action="store_true", help="re-render all images")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    bin_path = Path(args.bin)
    shader_dir = Path(args.shader_dir)
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    if not bin_path.exists():
        raise SystemExit(f"missing sdfc binary: {bin_path}")
    comp_data = json.loads(COMP_PATH.read_text())
    comp_by_name = {a["name"]: a for a in comp_data["algorithms"]}
    for name in ALL_ASSETS:
        if name not in comp_by_name:
            raise SystemExit(f"asset {name} missing from comparison.json")
        if not (ALG_DIR / f"{name}.sdfc").exists():
            raise SystemExit(f"missing asset file for {name}")

    # ---------------- render everything (reference + candidates, masks, conditions)
    render_meta = {}   # (asset, view, cond) -> meta
    total_render_wall_ms = 0.0
    n_renders = 0
    t_render0 = time.perf_counter()

    for asset in ALL_ASSETS:
        lods = int(comp_by_name[asset].get("lods", 1))
        for view in VIEWS:
            vn = view["name"]
            # mask render (solid background, neutral, effort 1)
            m = run_render(bin_path, shader_dir, asset, vn, "mask", MASK_ARGS, out_dir, lods, force=args.force)
            render_meta[(asset, vn, "mask")] = m
            total_render_wall_ms += m["wall_ms"]
            n_renders += 1
            for cname, cspec in CONDITIONS.items():
                if vn not in cspec["views"]:
                    continue
                m = run_render(bin_path, shader_dir, asset, vn, cname, cspec["args"], out_dir, lods, force=args.force)
                render_meta[(asset, vn, cname)] = m
                total_render_wall_ms += m["wall_ms"]
                n_renders += 1
        print(f"[render] {asset}: done ({n_renders} renders, {time.perf_counter()-t_render0:.1f}s)", flush=True)
    t_render = time.perf_counter() - t_render0

    # ---------------- load masks
    masks = {}
    for asset in ALL_ASSETS:
        for v in VIEWS:
            vn = v["name"]
            p = out_dir / "renders" / f"{render_key(asset, vn, 'mask')}.png"
            msk = load_mask(p)
            if msk.sum() < 20:
                raise RuntimeError(f"empty mask for {asset}/{vn}: {p}")
            masks[(asset, vn)] = msk

    # ---------------- reference importance maps and visibility stats
    importance_cache = {}
    importance_stats = {}
    ref_masks_by_view = {v["name"]: masks[(REFERENCE, v["name"])] for v in VIEWS}
    # screen-space multi-view visibility envelope (fraction of views where a screen pixel hits object)
    vis_envelope = np.mean([ref_masks_by_view[v["name"]].astype(np.float32) for v in VIEWS], axis=0)
    mean_importance_map = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    n_imp_maps = 0
    for cname, cspec in CONDITIONS.items():
        for vn in cspec["views"]:
            ref_png = out_dir / "renders" / f"{render_key(REFERENCE, vn, cname)}.png"
            ref_rgb = load_rgb(ref_png)
            msk = ref_masks_by_view[vn]
            w, st, comps = structural_importance(ref_rgb, msk)
            importance_cache[(vn, cname)] = (w, st, comps)
            importance_stats[f"{vn}/{cname}"] = st
            if cname == "neutral":
                mean_importance_map += w
                n_imp_maps += 1
    if n_imp_maps:
        mean_importance_map /= n_imp_maps
    multi_view_importance_stats = {
        "screen_space_visibility_mean_fraction": float(vis_envelope.mean()),
        "screen_space_visibility_p95": float(np.percentile(vis_envelope, 95)),
        "mean_importance_over_neutral_views": float(mean_importance_map.mean()),
        "views": list(ref_masks_by_view),
    }

    # ---------------- metrics for every candidate x pair
    candidate_metrics = {}
    per_pair_store = {}
    for asset in CANDIDATES:
        pairs = []
        for cname, cspec in CONDITIONS.items():
            for vn in cspec["views"]:
                sil = silhouette_metrics(ref_masks_by_view[vn], masks[(asset, vn)])
                ref_png = out_dir / "renders" / f"{render_key(REFERENCE, vn, cname)}.png"
                cand_png = out_dir / "renders" / f"{render_key(asset, vn, cname)}.png"
                ref_rgb = load_rgb(ref_png)
                cand_rgb = load_rgb(cand_png)
                w, st, _ = importance_cache[(vn, cname)]
                m = pair_metrics(ref_rgb, cand_rgb, ref_masks_by_view[vn], masks[(asset, vn)], w, sil)
                m.update({"view": vn, "condition": cname})
                meta = render_meta[(asset, vn, cname)]
                m.update({
                    "render_gpu_ms": meta.get("gpu_ms"),
                    "render_wall_ms": meta.get("wall_ms"),
                    "hit_rate": meta.get("hit_rate"),
                    "avg_steps": meta.get("avg_steps"),
                })
                pairs.append(m)
        per_pair_store[asset] = pairs
        pqs_vals = [p["perceptual_quality_score"] for p in pairs]
        psnr_vals = [p["psnr_mask_db"] for p in pairs]
        psnr_full_vals = [p["psnr_full_db"] for p in pairs]
        iou_vals = [p["silhouette_iou"] for p in pairs]
        # condition means
        cond_means = {}
        for cname, cspec in CONDITIONS.items():
            cp = [p for p in pairs if p["condition"] == cname]
            cond_means[cname] = {
                "n_pairs": len(cp),
                "mean_pqs": mean([p["perceptual_quality_score"] for p in cp]),
                "mean_psnr_mask_db": mean([p["psnr_mask_db"] for p in cp]),
                "mean_psnr_full_db": mean([p["psnr_full_db"] for p in cp]),
                "mean_ssim_full": mean([p["ssim_full"] for p in cp]),
                "mean_ssim_mask": mean([p["ssim_mask"] for p in cp]),
                "mean_silhouette_iou": mean([p["silhouette_iou"] for p in cp]),
                "mean_grad_error_rel": mean([p["grad_error_rel"] for p in cp]),
                "mean_weighted_l1": mean([p["weighted_l1"] for p in cp]),
                "mean_weighted_grad_error_rel": mean([p["weighted_grad_error_rel"] for p in cp]),
                "mean_render_gpu_ms": mean([p["render_gpu_ms"] for p in cp if p["render_gpu_ms"] is not None]),
            }
        view_means = {}
        for v in VIEWS:
            vn = v["name"]
            vp = [p for p in pairs if p["view"] == vn]
            view_means[vn] = {
                "n_pairs": len(vp),
                "mean_pqs": mean([p["perceptual_quality_score"] for p in vp]),
                "mean_psnr_mask_db": mean([p["psnr_mask_db"] for p in vp]),
                "mean_ssim_full": mean([p["ssim_full"] for p in vp]),
                "mean_silhouette_iou": mean([p["silhouette_iou"] for p in vp]),
            }
        worst = min(pairs, key=lambda p: p["perceptual_quality_score"])
        worst_psnr = min(pairs, key=lambda p: p["psnr_mask_db"])
        gpu_vals = [p["render_gpu_ms"] for p in pairs if p["render_gpu_ms"] is not None]
        wall_vals = [p["render_wall_ms"] for p in pairs if p["render_wall_ms"] is not None]
        c = comp_by_name[asset]
        candidate_metrics[asset] = {
            "storage": {
                "coreBytes": c["coreBytes"], "fileBytes": c["fileBytes"],
                "coreKB": c["coreBytes"] / 1024.0, "fileKB": c["fileBytes"] / 1024.0,
                "ratioVsGrid": c.get("ratioVsGrid"), "ratioVsMesh": c.get("ratioVsMesh"),
                "lods": c.get("lods"),
            },
            "geometric": {
                "surfaceRms": c.get("surfaceRms"), "surfaceMax": c.get("surfaceMax"),
                "surfaceMean": c.get("surfaceMean"), "normalMeanDeg": c.get("normalMeanDeg"),
                "sdfRms": c.get("sdfRms"), "gradDev": c.get("gradDev"),
                "iou": c.get("iou"), "componentsComp": c.get("componentsComp"),
                "thinRecall": c.get("thinRecall"),
                "thresholdSatisfied": c.get("thresholdSatisfied"),
                "finestRayMs": c.get("finestRayMs"), "autoRayMs": c.get("autoRayMs"),
            },
            "perceptual": {
                "n_pairs": len(pairs),
                "mean_pqs": mean(pqs_vals),
                "mean_psnr_mask_db": mean(psnr_vals),
                "mean_psnr_full_db": mean(psnr_full_vals),
                "mean_ssim_full": mean([p["ssim_full"] for p in pairs]),
                "mean_ssim_mask": mean([p["ssim_mask"] for p in pairs]),
                "mean_silhouette_iou": mean(iou_vals),
                "mean_l1_mask": mean([p["l1_mask"] for p in pairs]),
                "mean_weighted_l1": mean([p["weighted_l1"] for p in pairs]),
                "mean_grad_error_abs": mean([p["grad_error_abs"] for p in pairs]),
                "mean_grad_error_rel": mean([p["grad_error_rel"] for p in pairs]),
                "mean_weighted_grad_error_rel": mean([p["weighted_grad_error_rel"] for p in pairs]),
                "tail_pqs_p10": quantile(pqs_vals, 10),
                "tail_psnr_mask_p10_db": quantile(psnr_vals, 10),
                "tail_ssim_p10": quantile([p["ssim_full"] for p in pairs], 10),
                "tail_silhouette_iou_p10": quantile(iou_vals, 10),
                "min_psnr_mask_db": min(psnr_vals),
                "max_psnr_mask_db": max(psnr_vals),
                "worst_pair": {"view": worst["view"], "condition": worst["condition"],
                               "pqs": worst["perceptual_quality_score"],
                               "psnr_mask_db": worst["psnr_mask_db"]},
                "worst_psnr_pair": {"view": worst_psnr["view"], "condition": worst_psnr["condition"],
                                    "psnr_mask_db": worst_psnr["psnr_mask_db"]},
                "condition_means": cond_means,
                "view_means": view_means,
            },
            "runtime": {
                "render_count": len(pairs),
                "measured_gpu_ms_mean": mean(gpu_vals),
                "measured_gpu_ms_median": quantile(gpu_vals, 50),
                "measured_gpu_ms_max": max(gpu_vals) if gpu_vals else None,
                "measured_wall_ms_mean": mean(wall_vals),
                "total_gpu_ms": sum(gpu_vals) if gpu_vals else None,
                "finestRayMs_comparison": c.get("finestRayMs"),
                "autoRayMs_comparison": c.get("autoRayMs"),
            },
            "per_pair": pairs,
        }
        print(f"[metrics] {asset}: mean PQS={candidate_metrics[asset]['perceptual']['mean_pqs']:.4f} "
              f"PSNR={candidate_metrics[asset]['perceptual']['mean_psnr_mask_db']:.2f}dB "
              f"SSIM={candidate_metrics[asset]['perceptual']['mean_ssim_full']:.4f} "
              f"IoU={candidate_metrics[asset]['perceptual']['mean_silhouette_iou']:.4f}", flush=True)

    # ---------------- geometric vs perceptual ranking
    def geom_key(n):
        c = comp_by_name[n]
        return (float(c.get("surfaceRms", 1e9)), int(c.get("coreBytes", 0)))

    geom_order = sorted(CANDIDATES, key=geom_key)
    perc_order = sorted(CANDIDATES, key=lambda n: (-candidate_metrics[n]["perceptual"]["mean_pqs"],
                                                    candidate_metrics[n]["storage"]["coreBytes"]))
    geom_rank = {n: i + 1 for i, n in enumerate(geom_order)}
    perc_rank = {n: i + 1 for i, n in enumerate(perc_order)}

    def rankdata(vals):
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(len(vals), dtype=np.float64)
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        return ranks

    def spearman(a, b):
        ra, rb = rankdata(np.asarray(a)), rankdata(np.asarray(b))
        ra = ra - ra.mean(); rb = rb - rb.mean()
        denom = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
        return float((ra * rb).sum() / denom) if denom > 0 else 0.0

    surf = [comp_by_name[n]["surfaceRms"] for n in CANDIDATES]
    norm = [comp_by_name[n]["normalMeanDeg"] for n in CANDIDATES]
    pqs = [candidate_metrics[n]["perceptual"]["mean_pqs"] for n in CANDIDATES]
    psnrm = [candidate_metrics[n]["perceptual"]["mean_psnr_mask_db"] for n in CANDIDATES]
    ssimv = [candidate_metrics[n]["perceptual"]["mean_ssim_full"] for n in CANDIDATES]
    bytesv = [comp_by_name[n]["coreBytes"] for n in CANDIDATES]
    ranking = {
        "geometric_order_surface_rms_asc": geom_order,
        "perceptual_order_mean_pqs_desc": perc_order,
        "geometric_rank": geom_rank,
        "perceptual_rank": perc_rank,
        "rank_displacement_perceptual_minus_geometric": {n: perc_rank[n] - geom_rank[n] for n in CANDIDATES},
        "spearman": {
            "surfaceRms_vs_mean_pqs": spearman(surf, pqs),
            "surfaceRms_vs_mean_psnr_mask": spearman(surf, psnrm),
            "surfaceRms_vs_mean_ssim": spearman(surf, ssimv),
            "normalMeanDeg_vs_mean_pqs": spearman(norm, pqs),
            "coreBytes_vs_mean_pqs": spearman(bytesv, pqs),
        },
        "largest_disagreements": sorted(
            [{"candidate": n, "geometric_rank": geom_rank[n], "perceptual_rank": perc_rank[n],
              "surfaceRms": comp_by_name[n]["surfaceRms"],
              "mean_pqs": candidate_metrics[n]["perceptual"]["mean_pqs"],
              "coreKB": candidate_metrics[n]["storage"]["coreKB"]}
             for n in CANDIDATES],
            key=lambda d: -abs(d["perceptual_rank"] - d["geometric_rank"]))[:5],
    }

    # ---------------- perceptual weighted rate-distortion allocation / selection
    # Normalize rate and distortions to [0,1] across candidates for a transparent lambda sweep.
    rate_norm = {n: comp_by_name[n]["coreBytes"] / max(bytesv) for n in CANDIDATES}
    geom_raw = {n: float(comp_by_name[n]["surfaceRms"]) for n in CANDIDATES}
    geom_max = max(geom_raw.values())
    geom_dist = {n: geom_raw[n] / geom_max for n in CANDIDATES}   # 0 good (min error) .. 1 bad
    perc_raw = {n: 1.0 - candidate_metrics[n]["perceptual"]["mean_pqs"] for n in CANDIDATES}
    perc_min, perc_max = min(perc_raw.values()), max(perc_raw.values())
    perc_dist = {n: (perc_raw[n] - perc_min) / max(perc_max - perc_min, 1e-12) for n in CANDIDATES}
    lambdas = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]

    def sweep(dist):
        out = []
        for lam in lambdas:
            best = min(CANDIDATES, key=lambda n: dist[n] + lam * rate_norm[n])
            out.append({
                "lambda": lam, "selected": best,
                "objective": dist[best] + lam * rate_norm[best],
                "coreKB": candidate_metrics[best]["storage"]["coreKB"],
                "mean_pqs": candidate_metrics[best]["perceptual"]["mean_pqs"],
                "surfaceRms": geom_raw[best],
            })
        return out

    geom_sweep = sweep(geom_dist)
    perc_sweep = sweep(perc_dist)

    def pareto_front(dist):
        pts = sorted(CANDIDATES, key=lambda n: (comp_by_name[n]["coreBytes"], dist[n]))
        front = []
        best_d = float("inf")
        for n in pts:
            if dist[n] < best_d - 1e-12:
                front.append(n)
                best_d = dist[n]
        return front

    geom_front = pareto_front(geom_dist)
    perc_front = pareto_front(perc_dist)

    # Fixed-rate-budget selection: geometric-best vs perceptual-best under the same byte cap.
    budget_caps_kb = [400.0, 450.0, 500.0, 700.0, 1000.0, 1500.0, 2500.0, 5000.0]
    budget_table = []
    for cap in budget_caps_kb:
        feasible = [n for n in CANDIDATES if candidate_metrics[n]["storage"]["coreKB"] <= cap]
        if not feasible:
            continue
        gpick = min(feasible, key=lambda n: geom_raw[n])
        ppick = max(feasible, key=lambda n: candidate_metrics[n]["perceptual"]["mean_pqs"])
        budget_table.append({
            "budget_coreKB": cap,
            "n_feasible": len(feasible),
            "geometric_pick": gpick,
            "geometric_pick_surfaceRms": geom_raw[gpick],
            "geometric_pick_mean_pqs": candidate_metrics[gpick]["perceptual"]["mean_pqs"],
            "geometric_pick_coreKB": candidate_metrics[gpick]["storage"]["coreKB"],
            "perceptual_pick": ppick,
            "perceptual_pick_surfaceRms": geom_raw[ppick],
            "perceptual_pick_mean_pqs": candidate_metrics[ppick]["perceptual"]["mean_pqs"],
            "perceptual_pick_coreKB": candidate_metrics[ppick]["storage"]["coreKB"],
            "perceptual_pick_tail_pqs_p10": candidate_metrics[ppick]["perceptual"]["tail_pqs_p10"],
        })

    # Constrained geometric floor vs equal-perceptual-quality byte minimization.
    geom_floor_rms = 0.0009
    normal_floor_deg = 12.0
    geom_floor_feasible = [n for n in CANDIDATES
                           if geom_raw[n] <= geom_floor_rms
                           and comp_by_name[n].get("normalMeanDeg", 999.0) <= normal_floor_deg]
    geom_floor_pick = min(geom_floor_feasible,
                          key=lambda n: candidate_metrics[n]["storage"]["coreBytes"]) if geom_floor_feasible else None
    constrained = {
        "geometric_floor": {"surfaceRms_max": geom_floor_rms, "normalMeanDeg_max": normal_floor_deg,
                            "feasible": geom_floor_feasible,
                            "selected_min_bytes": geom_floor_pick},
    }
    if geom_floor_pick is not None:
        target_pqs = candidate_metrics[geom_floor_pick]["perceptual"]["mean_pqs"]
        perc_feasible = [n for n in CANDIDATES
                         if candidate_metrics[n]["perceptual"]["mean_pqs"] >= target_pqs]
        perc_pick = min(perc_feasible, key=lambda n: candidate_metrics[n]["storage"]["coreBytes"])
        constrained["equal_perceptual_quality_threshold"] = {
            "target_mean_pqs": target_pqs,
            "feasible": perc_feasible,
            "selected_min_bytes": perc_pick,
            "geometric_pick": geom_floor_pick,
            "perceptual_pick": perc_pick,
            "bytes_saved": candidate_metrics[geom_floor_pick]["storage"]["coreBytes"]
                           - candidate_metrics[perc_pick]["storage"]["coreBytes"],
            "pqs_delta": candidate_metrics[perc_pick]["perceptual"]["mean_pqs"] - target_pqs,
            "surface_rms_delta": geom_raw[perc_pick] - geom_raw[geom_floor_pick],
        }

    # Representative RD operating points: lowest-lambda perceptual pick and balanced lambda pick
    # Use the lambda sweep entries; also record the lambda=3 selection for visual comparison.
    def sel_at(sweep_list, lam):
        return next((e for e in sweep_list if abs(e["lambda"] - lam) < 1e-12), None)
    selection = {
        "rate_metric": "coreBytes (assets/algorithms/comparison.json)",
        "distortion_metrics": {
            "geometric": "surfaceRms normalized by max candidate surfaceRms",
            "perceptual": "1 - mean_pqs normalized to [0,1] over candidates",
        },
        "lambdas": lambdas,
        "geometric_rd_sweep": geom_sweep,
        "perceptual_rd_sweep": perc_sweep,
        "geometric_pareto_front": geom_front,
        "perceptual_pareto_front": perc_front,
        "fixed_budget_selection": budget_table,
        "constrained_selection": constrained,
        "visual_comparison_lambda": 3.0,
        "visual_geometric_pick": sel_at(geom_sweep, 3.0)["selected"] if sel_at(geom_sweep, 3.0) else geom_order[0],
        "visual_perceptual_pick": sel_at(perc_sweep, 3.0)["selected"] if sel_at(perc_sweep, 3.0) else perc_order[0],
    }

    # ---------------- runtime / totals
    render_total_after = time.perf_counter() - t_render0
    elapsed_before_figs = time.perf_counter() - t_start
    runtime_summary = {
        "binary": str(bin_path),
        "shader_dir": str(shader_dir),
        "binary_sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
        "raymarch_spv_sha256": hashlib.sha256((shader_dir / "raymarch.spv").read_bytes()).hexdigest(),
        "resolution": {"width": WIDTH, "height": HEIGHT},
        "views": VIEWS,
        "conditions": {k: {"description": v["description"], "views": v["views"], "args": v["args"]}
                       for k, v in CONDITIONS.items()},
        "render_count": n_renders,
        "rendering_wall_seconds": render_total_after,
        "summed_render_wall_ms": total_render_wall_ms,
        "elapsed_before_figures_seconds": elapsed_before_figs,
        "reference_runtime": {
            "mean_gpu_ms": mean([m["gpu_ms"] for (a, vn, c), m in render_meta.items()
                                 if a == REFERENCE and c not in ("mask",) and m["gpu_ms"] is not None]),
        },
        "per_asset_runtime": {n: candidate_metrics[n]["runtime"] for n in CANDIDATES},
    }

    # ---------------- assemble result JSON
    metric_definitions = {
        "display_domain": "8-bit tone-mapped sRGB PNGs produced by sdfc render (display-referred, values 0..1)",
        "rgb_mse": "mean squared RGB error over full frame; masked MSE uses reference silhouette mask",
        "psnr_db": "10*log10(1/MSE) with peak 1.0; full-frame and reference-mask variants",
        "ssim": "single-scale SSIM on Rec.709 luminance, 11x11 Gaussian window sigma=1.5, C1=0.01^2, C2=0.03^2; full-frame and mask-weighted",
        "l1_mask": "mean absolute luminance error over reference object mask",
        "weighted_l1": "structural-importance-weighted absolute luminance error (weights mean 1 over object mask)",
        "grad_error_rel": "Sobel gradient magnitude L1 error on luminance over mask, divided by mean reference gradient",
        "weighted_grad_error_rel": "importance-weighted Sobel gradient magnitude error / importance-weighted reference gradient",
        "silhouette_iou": "IoU of foreground masks from solid-background neutral renders (reference vs candidate); XOR fraction also recorded",
        "structural_importance": "per-view/condition proxy: 0.40 edge-energy + 0.30 silhouette band (4 px, dilated boundary) + 0.20 local contrast (|L - blur_sigma4(L)|) + 0.10 floor, normalized to mean 1 over reference mask",
        "perceptual_quality_score": "PQS = 0.30*SSIM_comp + 0.20*clip(PSNR_mask/50) + 0.20*silhouette_IoU + 0.15*exp(-grad_error_rel) + 0.15*exp(-weighted_L1/0.05); heuristic research proxy, higher is better",
        "tail_pqs_p10": "10th percentile PQS across all view/condition pairs (worst-case tail proxy)",
        "surfaceRms": "geometric surface RMS residual from assets/algorithms/comparison.json",
        "coreBytes": "core serialized payload bytes from assets/algorithms/comparison.json",
    }

    figures = {}

    # ---------------- figure generation
    if not args.no_figures:
        plt.rcParams.update({
            "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
            "figure.facecolor": "white", "axes.facecolor": "white",
        })

        def png_path(asset, vn, cond):
            return out_dir / "renders" / f"{render_key(asset, vn, cond)}.png"

        # Fig 1: multi-view reference montage
        fig = plt.figure(figsize=(15, 9.6), dpi=130)
        gs = GridSpec(4, 6, figure=fig, hspace=0.22, wspace=0.06)
        cond_order = ["neutral", "stone", "metal"]
        for r, cname in enumerate(cond_order):
            for c, v in enumerate(VIEWS):
                ax = fig.add_subplot(gs[r, c])
                ax.imshow(load_rgb(png_path(REFERENCE, v["name"], cname)))
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"{v['name']}\nyaw {v['yaw']}° pitch {v['pitch']}° d={v['distance']}", fontsize=8)
                if c == 0:
                    ax.set_ylabel(cname, fontsize=10)
                for spine in ax.spines.values():
                    spine.set_visible(False)
        glass_views = CONDITIONS["glass"]["views"]
        for c, vn in enumerate(glass_views):
            ax = fig.add_subplot(gs[3, c])
            ax.imshow(load_rgb(png_path(REFERENCE, vn, "glass")))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"glass / {vn}", fontsize=8)
            if c == 0:
                ax.set_ylabel("glass\n(held-out)", fontsize=10)
            for spine in ax.spines.values():
                spine.set_visible(False)
        ax_note = fig.add_subplot(gs[3, 2:])
        ax_note.axis("off")
        ax_note.text(0.02, 0.72,
                     "Reference: assets/algorithms/none.sdfc (128^3 FP32 trilinear grid), 320x240.\n"
                     "Conditions: neutral/photosphere effort 1; stone & metal/photosphere effort 2;\n"
                     "glass/photosphere effort 2 (default 8 reflection / 4 refraction steps) on 2 views.\n"
                     "Each asset is rendered at its finest LOD (--lod manual --manual-lod Lmax).",
                     fontsize=9, va="top")
        fig.suptitle("PRDL prototype — reference renders across 6 camera views and 4 material/lighting conditions", fontsize=12)
        p = FIG_DIR / "perceptual_multiview_reference.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig)
        figures["multiview_reference"] = str(p.relative_to(ROOT))

        # Fig 2: visibility / structural importance maps
        fig = plt.figure(figsize=(13.2, 11.5), dpi=130)
        gs = GridSpec(4, 3, figure=fig, hspace=0.25, wspace=0.10, height_ratios=[1, 1, 1, 1.05])
        imp_views = ["front", "side", "high"]
        for r, vn in enumerate(imp_views):
            ref_rgb = load_rgb(png_path(REFERENCE, vn, "neutral"))
            msk = ref_masks_by_view[vn]
            w, st, comps = importance_cache[(vn, "neutral")]
            ax = fig.add_subplot(gs[r, 0]); ax.imshow(ref_rgb); ax.set_xticks([]); ax.set_yticks([])
            ax.set_ylabel(vn, fontsize=10)
            ax.set_title("reference (neutral)" if r == 0 else "", fontsize=9)
            ax = fig.add_subplot(gs[r, 1]); ax.imshow(msk, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title("visibility / silhouette mask" if r == 0 else "", fontsize=9)
            ax = fig.add_subplot(gs[r, 2])
            im = ax.imshow(w, cmap="inferno", vmin=0, vmax=max(float(np.percentile(w[msk], 99)), 0.1))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title("structural importance weight" if r == 0 else "", fontsize=9)
            if r == 2:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
        ax1 = fig.add_subplot(gs[3, 0]); ax1.imshow(vis_envelope, cmap="viridis", vmin=0, vmax=1)
        ax1.set_xticks([]); ax1.set_yticks([]); ax1.set_title("multi-view screen visibility (mean mask over 6 views)", fontsize=9)
        ax2 = fig.add_subplot(gs[3, 1])
        im2 = ax2.imshow(mean_importance_map, cmap="inferno")
        ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_title("mean structural importance (neutral views)", fontsize=9)
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7)
        ax3 = fig.add_subplot(gs[3, 2]); ax3.axis("off")
        ax3.text(0.0, 0.95,
                 "Importance proxy (computed from reference render per view/condition):\n"
                 "  0.40 Sobel edge energy\n"
                 "  0.30 silhouette band (4 px around object boundary)\n"
                 "  0.20 local luminance contrast (sigma=4 blur)\n"
                 "  0.10 uniform floor (anti-erasure)\n"
                 "Normalized to mean 1 over the object mask;\n"
                 "silhouette masks are measured from solid-background renders.\n\n"
                 f"multi-view visibility mean fraction: {multi_view_importance_stats['screen_space_visibility_mean_fraction']:.3f}\n"
                 f"front object fraction: {importance_stats['front/neutral']['object_fraction']:.3f}\n"
                 f"front silhouette-band fraction of object: {importance_stats['front/neutral']['silhouette_band_fraction_of_object']:.3f}",
                 fontsize=8.2, va="top", family="monospace")
        fig.suptitle("PRDL prototype — visibility masks and structural importance maps", fontsize=12)
        p = FIG_DIR / "perceptual_importance_maps.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig)
        figures["importance_maps"] = str(p.relative_to(ROOT))

        # Fig 3: representative codec renders + error heatmaps (neutral & metal, front)
        panel_assets = [REFERENCE, "uniform16", "tensor_train", "symbol", "analytical"]
        fig = plt.figure(figsize=(13.5, 13.2), dpi=130)
        gs = GridSpec(len(panel_assets), 4, figure=fig, hspace=0.16, wspace=0.06)
        ref_neutral = load_rgb(png_path(REFERENCE, "front", "neutral"))
        ref_metal = load_rgb(png_path(REFERENCE, "front", "metal"))
        for r, asset in enumerate(panel_assets):
            for cidx, (cname, ref_rgb) in enumerate([("neutral", ref_neutral), ("metal", ref_metal)]):
                rgb = ref_rgb if asset == REFERENCE else load_rgb(png_path(asset, "front", cname))
                ax = fig.add_subplot(gs[r, 2 * cidx]); ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"{cname}: render", fontsize=9)
                if cidx == 0:
                    if asset == REFERENCE:
                        kb = comp_by_name[REFERENCE]["coreBytes"] / 1024.0
                    else:
                        kb = candidate_metrics[asset]["storage"]["coreKB"]
                    ax.set_ylabel(f"{asset}\n{kb:.0f} KB", fontsize=8)
                if asset != REFERENCE:
                    diff = np.abs(ref_rgb - rgb)
                    err = 0.2126 * diff[..., 0] + 0.7152 * diff[..., 1] + 0.0722 * diff[..., 2]
                    axm = fig.add_subplot(gs[r, 2 * cidx + 1])
                    vmax = max(float(np.percentile(err, 99.5)), 0.02)
                    axm.imshow(err, cmap="magma", vmin=0, vmax=min(vmax, 0.5))
                    axm.set_xticks([]); axm.set_yticks([])
                    if r == 0:
                        axm.set_title(f"{cname}: |Δluma| error", fontsize=9)
                    pp = per_pair_store[asset]
                    pr = next(p for p in pp if p["view"] == "front" and p["condition"] == cname)
                    axm.text(4, HEIGHT - 8, f"PSNR {pr['psnr_mask_db']:.2f} dB\nSSIM {pr['ssim_full']:.3f}",
                             color="white", fontsize=6.8, va="bottom",
                             bbox=dict(facecolor="black", alpha=0.45, pad=1.2, edgecolor="none"))
                else:
                    axm = fig.add_subplot(gs[r, 2 * cidx + 1]); axm.axis("off")
                    axm.text(0.03, 0.5, "reference anchor\n(no error)", fontsize=9, va="center", color="#444444")
        fig.suptitle("PRDL prototype — representative renders and display-referred error maps (front view)", fontsize=12)
        p = FIG_DIR / "perceptual_codec_renders.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig)
        figures["codec_renders_and_errors"] = str(p.relative_to(ROOT))

        # Fig 4: error vs importance-weighted error (front neutral + metal for 3 codecs)
        imp_assets = ["tensor_train", "symbol", "analytical"]
        fig = plt.figure(figsize=(13.2, 7.6), dpi=130)
        gs = GridSpec(3, 4, figure=fig, hspace=0.18, wspace=0.07)
        ref_rgb = load_rgb(png_path(REFERENCE, "front", "neutral"))
        w_neutral, _, _ = importance_cache[("front", "neutral")]
        msk_front = ref_masks_by_view["front"]
        for r, asset in enumerate(imp_assets):
            rgb = load_rgb(png_path(asset, "front", "neutral"))
            diff = np.abs(ref_rgb - rgb)
            err = 0.2126 * diff[..., 0] + 0.7152 * diff[..., 1] + 0.0722 * diff[..., 2]
            werr = err * w_neutral
            vmax = max(float(np.percentile(err[msk_front], 99.5)), 0.01)
            ax = fig.add_subplot(gs[r, 0]); ax.imshow(ref_rgb); ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title("reference (neutral front)", fontsize=9)
            ax.set_ylabel(asset, fontsize=8)
            ax = fig.add_subplot(gs[r, 1]); im = ax.imshow(err, cmap="magma", vmin=0, vmax=min(vmax, 0.5))
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title("|Δluma|", fontsize=9)
            ax = fig.add_subplot(gs[r, 2]); imw = ax.imshow(werr, cmap="magma", vmin=0, vmax=min(vmax * 2.0, 1.0))
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title("|Δluma| × importance", fontsize=9)
            ax = fig.add_subplot(gs[r, 3])
            imw2 = ax.imshow(w_neutral, cmap="inferno")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title("importance weight map", fontsize=9)
            pr = next(p for p in per_pair_store[asset] if p["view"] == "front" and p["condition"] == "neutral")
            ax.text(4, HEIGHT - 8,
                    f"L1 {pr['l1_mask']:.4f}\nwL1 {pr['weighted_l1']:.4f}",
                    color="white", fontsize=6.8, va="bottom",
                    bbox=dict(facecolor="black", alpha=0.45, pad=1.2, edgecolor="none"))
        fig.suptitle("PRDL prototype — display error vs importance-weighted error (neutral front view)", fontsize=12)
        p = FIG_DIR / "perceptual_error_importance.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig)
        figures["error_importance_maps"] = str(p.relative_to(ROOT))

        # Fig 5: geometric vs perceptual ranking and multi-view metrics
        fig = plt.figure(figsize=(15.5, 6.2), dpi=130)
        gs = GridSpec(1, 3, figure=fig, wspace=0.28, width_ratios=[1.15, 0.85, 1.15])
        ax = fig.add_subplot(gs[0, 0])
        xs = [comp_by_name[n]["surfaceRms"] for n in CANDIDATES]
        ys = [candidate_metrics[n]["perceptual"]["mean_pqs"] for n in CANDIDATES]
        sizes = [40 + 70 * math.log10(candidate_metrics[n]["storage"]["coreKB"] + 1) for n in CANDIDATES]
        ax.scatter(xs, ys, s=sizes, c=[candidate_metrics[n]["storage"]["coreKB"] for n in CANDIDATES],
                   cmap="viridis", norm=Normalize(vmin=0, vmax=max(candidate_metrics[n]["storage"]["coreKB"] for n in CANDIDATES)),
                   edgecolors="black", linewidths=0.5, alpha=0.9)
        for n, x, y in zip(CANDIDATES, xs, ys):
            ax.annotate(n.replace("neural_lod_mimic_lipschitz_interp", "nlm_lipschitz_interp")
                        .replace("neural_evolutionary", "neural_evol")
                        .replace("lifting_wavelet", "lift_wavelet")
                        .replace("block_transform", "block_tf")
                        .replace("tensor_train", "tensor_train"),
                        (x, y), fontsize=6.3, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("geometric surface RMS residual (comparison.json, log)")
        ax.set_ylabel("measured multi-view mean PQS (higher better)")
        ax.set_title(f"Geometric error vs perceptual quality\nSpearman ρ = {ranking['spearman']['surfaceRms_vs_mean_pqs']:.3f}")
        ax.grid(True, alpha=0.25)
        ax = fig.add_subplot(gs[0, 1])
        y_pos = np.arange(len(CANDIDATES))
        order = geom_order
        ax.barh(y_pos - 0.18, [geom_rank[n] for n in order], height=0.34, label="geometric rank (surfaceRms)", color="#4c78a8")
        ax.barh(y_pos + 0.18, [perc_rank[n] for n in order], height=0.34, label="perceptual rank (mean PQS)", color="#f58518")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([n.replace("neural_lod_mimic_lipschitz_interp", "nlm_interp")
                            .replace("neural_evolutionary", "neural_evol")
                            .replace("lifting_wavelet", "lift_wavelet")
                            .replace("block_transform", "block_tf") for n in order], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("rank (1 = best)")
        ax.set_title("Codec ranking disagreement")
        ax.legend(fontsize=6.5, loc="lower right")
        ax.grid(True, axis="x", alpha=0.25)
        ax = fig.add_subplot(gs[0, 2])
        metric_names = ["mean_pqs", "mean_psnr_mask_db", "mean_ssim_full",
                        "mean_silhouette_iou", "mean_grad_error_rel", "mean_weighted_l1"]
        labels = ["mean PQS", "PSNR (dB)", "SSIM", "IoU", "grad err (rel)", "weighted L1"]
        order_perc = perc_order
        mat = np.array([[candidate_metrics[n]["perceptual"][k] for k in metric_names] for n in order_perc], dtype=float)
        # normalize each column to [0,1]; lower-is-better columns are inverted for display
        mat_n = np.zeros_like(mat)
        for j, k in enumerate(metric_names):
            col = mat[:, j]
            lo, hi = col.min(), col.max()
            norm_col = (col - lo) / (hi - lo) if hi > lo else np.ones_like(col)
            lower_better = k in ("mean_grad_error_rel", "mean_weighted_l1")
            mat_n[:, j] = 1.0 - norm_col if lower_better else norm_col
        im = ax.imshow(mat_n, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
        ax.set_yticks(range(len(order_perc)))
        ax.set_yticklabels([n.replace("neural_lod_mimic_lipschitz_interp", "nlm_interp")
                            .replace("neural_evolutionary", "neural_evol")
                            .replace("lifting_wavelet", "lift_wavelet")
                            .replace("block_transform", "block_tf") for n in order_perc], fontsize=7)
        ax.set_title("Perceptual metric profile (normalized; green = better)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6.5)
        fig.suptitle("PRDL prototype — geometric-only ranking vs measured multi-view perceptual ranking", fontsize=12)
        p = FIG_DIR / "perceptual_ranking_comparison.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig)
        figures["ranking_comparison"] = str(p.relative_to(ROOT))

        # Fig 6: per-view/condition heatmaps of PSNR and PQS
        col_specs = []
        for cname in ["neutral", "stone", "metal"]:
            for v in VIEWS:
                col_specs.append((cname, v["name"]))
        for vn in CONDITIONS["glass"]["views"]:
            col_specs.append(("glass", vn))
        fig, axes = plt.subplots(2, 1, figsize=(15.5, 8.6), dpi=130, sharex=True)
        for ax, key, title, cmap in [
            (axes[0], "psnr_mask_db", "masked PSNR (dB) vs reference across views & conditions", "viridis"),
            (axes[1], "perceptual_quality_score", "perceptual quality score (PQS) across views & conditions", "magma"),
        ]:
            mat = np.zeros((len(CANDIDATES), len(col_specs)), dtype=float)
            for i, asset in enumerate(CANDIDATES):
                for j, (cname, vn) in enumerate(col_specs):
                    pp = next(p for p in per_pair_store[asset] if p["view"] == vn and p["condition"] == cname)
                    mat[i, j] = pp[key]
            im = ax.imshow(mat, aspect="auto", cmap=cmap)
            ax.set_yticks(range(len(CANDIDATES)))
            ax.set_yticklabels([n.replace("neural_lod_mimic_lipschitz_interp", "nlm_interp")
                                .replace("neural_evolutionary", "neural_evol")
                                .replace("lifting_wavelet", "lift_wavelet")
                                .replace("block_transform", "block_tf") for n in CANDIDATES], fontsize=7)
            ax.set_xticks(range(len(col_specs)))
            ax.set_xticklabels([f"{c}/{v}" for c, v in col_specs], rotation=60, ha="right", fontsize=6.5)
            ax.set_title(title, fontsize=10)
            # condition separators
            for sep_idx in [6, 12, 18]:
                ax.axvline(sep_idx - 0.5, color="white", lw=1.2)
            fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01).ax.tick_params(labelsize=6.5)
        fig.suptitle("PRDL prototype — multi-view / multi-material / glass image metrics per candidate", fontsize=12)
        fig.tight_layout()
        p = FIG_DIR / "perceptual_view_metrics_heatmap.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig)
        figures["view_metrics_heatmap"] = str(p.relative_to(ROOT))

        # Fig 7: rate-distortion allocation comparison
        fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=130)
        ax = axes[0]
        xs = [candidate_metrics[n]["storage"]["coreKB"] for n in CANDIDATES]
        ys = [geom_raw[n] for n in CANDIDATES]
        ax.scatter(xs, ys, s=48, color="#4c78a8", edgecolors="black", linewidths=0.5, zorder=3)
        for n, x, y in zip(CANDIDATES, xs, ys):
            ax.annotate(n.replace("neural_lod_mimic_lipschitz_interp", "nlm_interp")
                        .replace("neural_evolutionary", "neural_evol")
                        .replace("lifting_wavelet", "lift_wavelet")
                        .replace("block_transform", "block_tf"),
                        (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points")
        front_pts = [(candidate_metrics[n]["storage"]["coreKB"], geom_raw[n]) for n in geom_front]
        front_pts.sort()
        ax.plot([p[0] for p in front_pts], [p[1] for p in front_pts], "--", color="#4c78a8", alpha=0.7, label="geometric Pareto")
        for lam in (0.1, 1.0, 10.0):
            e = sel_at(geom_sweep, lam)
            if e:
                ax.scatter([e["coreKB"]], [e["surfaceRms"]], marker="*", s=110, color="#f58518",
                           edgecolors="black", zorder=4)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("core payload (KB, log)"); ax.set_ylabel("geometric surface RMS (log)")
        ax.set_title("Geometric-only distortion vs rate")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=6.5)

        ax = axes[1]
        ys = [1.0 - candidate_metrics[n]["perceptual"]["mean_pqs"] for n in CANDIDATES]
        ax.scatter(xs, ys, s=48, color="#e45756", edgecolors="black", linewidths=0.5, zorder=3)
        for n, x, y in zip(CANDIDATES, xs, ys):
            ax.annotate(n.replace("neural_lod_mimic_lipschitz_interp", "nlm_interp")
                        .replace("neural_evolutionary", "neural_evol")
                        .replace("lifting_wavelet", "lift_wavelet")
                        .replace("block_transform", "block_tf"),
                        (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points")
        front_pts = [(candidate_metrics[n]["storage"]["coreKB"], 1.0 - candidate_metrics[n]["perceptual"]["mean_pqs"]) for n in perc_front]
        front_pts.sort()
        ax.plot([p[0] for p in front_pts], [p[1] for p in front_pts], "--", color="#e45756", alpha=0.7, label="perceptual Pareto")
        for lam in (0.1, 1.0, 10.0):
            e = sel_at(perc_sweep, lam)
            if e:
                ax.scatter([e["coreKB"]], [1.0 - e["mean_pqs"]], marker="*", s=110, color="#54a24b",
                           edgecolors="black", zorder=4)
        ax.set_xscale("log")
        ax.set_xlabel("core payload (KB, log)"); ax.set_ylabel("perceptual distortion (1 - mean PQS)")
        ax.set_title("Measured perceptual distortion vs rate")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=6.5)

        ax = axes[2]
        budgets = [b for b in budget_table if b["budget_coreKB"] in (450.0, 500.0, 700.0, 1500.0, 5000.0)]
        if budgets:
            labels = [f"≤{b['budget_coreKB']:.0f} KB" for b in budgets]
            x = np.arange(len(budgets))
            wbar = 0.36
            gq = [b["geometric_pick_mean_pqs"] for b in budgets]
            pq = [b["perceptual_pick_mean_pqs"] for b in budgets]
            ax.bar(x - wbar / 2, gq, width=wbar, label="geometric-best under budget", color="#4c78a8")
            ax.bar(x + wbar / 2, pq, width=wbar, label="perceptual-best under budget", color="#f58518")
            for i, b in enumerate(budgets):
                ax.text(x[i] - wbar / 2, gq[i] + 0.005,
                        b["geometric_pick"].replace("neural_lod_mimic_lipschitz_interp", "nlm")
                        .replace("neural_evolutionary", "neural_evol")
                        .replace("lifting_wavelet", "lift_wavelet")
                        .replace("block_transform", "block_tf"),
                        ha="center", fontsize=5.8, rotation=90, va="bottom")
                ax.text(x[i] + wbar / 2, pq[i] + 0.005,
                        b["perceptual_pick"].replace("neural_lod_mimic_lipschitz_interp", "nlm")
                        .replace("neural_evolutionary", "neural_evol")
                        .replace("lifting_wavelet", "lift_wavelet")
                        .replace("block_transform", "block_tf"),
                        ha="center", fontsize=5.8, rotation=90, va="bottom")
            ax.set_xticks(x); ax.set_xticklabels(labels)
            ax.set_ylabel("measured multi-view mean PQS")
            ax.set_ylim(0, 1.08)
            ax.set_title("Equal-byte-budget selection: geometric vs perceptual")
            ax.legend(fontsize=6.5, loc="lower right")
            ax.grid(True, axis="y", alpha=0.25)
        fig.suptitle("PRDL prototype — perceptual weighted rate-distortion allocation over existing codecs", fontsize=12)
        fig.tight_layout()
        p = FIG_DIR / "perceptual_rd_allocation.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig)
        figures["rd_allocation"] = str(p.relative_to(ROOT))

        # Fig 8: selected codecs visual comparison
        gpick = selection["visual_geometric_pick"]
        ppick = selection["visual_perceptual_pick"]
        cols = [("front", "neutral"), ("front", "metal"), ("side", "neutral"), ("front", "glass")]
        rows = [REFERENCE, gpick, ppick]
        if gpick == ppick:
            rows = [REFERENCE, gpick]
        fig, axes = plt.subplots(len(rows), len(cols), figsize=(12.5, 3.2 * len(rows)), dpi=130)
        if len(rows) == 1:
            axes = axes[None, :]
        for r, asset in enumerate(rows):
            for c, (vn, cname) in enumerate(cols):
                ax = axes[r, c]
                rgb = load_rgb(png_path(asset, vn, cname))
                ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"{cname} / {vn}", fontsize=9)
                if c == 0:
                    kb = candidate_metrics[asset]["storage"]["coreKB"] if asset != REFERENCE else comp_by_name[REFERENCE]["coreBytes"] / 1024
                    tag = "reference" if asset == REFERENCE else ("geometric pick" if asset == gpick else "perceptual pick")
                    ax.set_ylabel(f"{tag}\n{asset}\n{kb:.0f} KB", fontsize=7.5)
                if asset != REFERENCE:
                    ref_rgb = load_rgb(png_path(REFERENCE, vn, cname))
                    diff = np.clip(np.abs(ref_rgb - rgb) * 3.0, 0, 1)
                    # blend error contour indicator in top-right corner text
                    pp = next(p for p in per_pair_store[asset] if p["view"] == vn and p["condition"] == cname)
                    ax.text(4, HEIGHT - 8, f"PSNR {pp['psnr_mask_db']:.1f} dB\nPQS {pp['perceptual_quality_score']:.3f}",
                            color="white", fontsize=6.5, va="bottom",
                            bbox=dict(facecolor="black", alpha=0.45, pad=1.0, edgecolor="none"))
        fig.suptitle("PRDL prototype — RD-selected codecs (λ=3) rendered on held-out views/conditions", fontsize=12)
        fig.tight_layout()
        p = FIG_DIR / "perceptual_selected_comparison.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig)
        figures["selected_comparison"] = str(p.relative_to(ROOT))

    # ---------------- write RESULTS JSON
    elapsed_total = time.perf_counter() - t_start
    results = {
        "report": REPORT_REL,
        "algorithm": (
            "Offline PRDL prototype: multi-view / multi-material / held-out glass evaluation of existing "
            "sdfc codecs through build/sdfc render; display-referred image metrics (MSE/PSNR, SSIM, L1, "
            "Sobel gradient, silhouette IoU) + structural importance maps (silhouette band, edge energy, "
            "local contrast); perceptual quality score; geometric-only ranking vs measured perceptual "
            "ranking; perceptual-weighted rate-distortion codec selection (lambda sweep + equal-byte-budget "
            "selection + constrained minimum-bytes selection) compared against geometric-only RD allocation."
        ),
        "status": "measured_complete",
        "metrics": {
            "resolution": {"width": WIDTH, "height": HEIGHT, "pixels": WIDTH * HEIGHT},
            "views": VIEWS,
            "conditions": {k: {"description": v["description"], "args": v["args"], "views": v["views"]}
                           for k, v in CONDITIONS.items()},
            "metric_definitions": metric_definitions,
            "reference": {
                "asset": "assets/algorithms/none.sdfc",
                "description": "Uncompressed dense 128^3 FP32 trilinear SDF grid; used as image reference",
                "geometric": {
                    k: comp_by_name[REFERENCE].get(k) for k in
                    ["coreBytes", "fileBytes", "surfaceRms", "surfaceMax", "normalMeanDeg",
                     "sdfRms", "lods", "finestRayMs", "autoRayMs"]
                },
                "visibility_and_importance": {
                    "multi_view": multi_view_importance_stats,
                    "by_view_condition": importance_stats,
                },
            },
            "candidates": candidate_metrics,
            "ranking": ranking,
            "selection": selection,
            "runtime": runtime_summary,
        },
        "notes": [
            "All numeric values are measured by tools/report_prototypes/perceptual/run_perceptual_prototype.py from the existing build/sdfc render CLI, rendered PNG pixels, and assets/algorithms/comparison.json; no values are synthetic or hand-entered.",
            "Images are 320x240 8-bit tone-mapped sRGB display-referred PNGs; metrics are computed on those display values, not on linear HDR radiance.",
            "Reference is assets/algorithms/none.sdfc (dense FP32 128^3 grid, not the source mesh); candidate assets are rendered at their finest LOD with --lod manual --manual-lod (lods-1).",
            "Conditions: neutral (photosphere, effort 1, primary rays), stone (effort 2, shadows), metal (effort 2, traced reflections + shadows), glass (held-out transmissive condition, 2 views, effort 2 default 8/4 reflection/refraction steps).",
            "Structural importance is a view/condition-dependent proxy from the reference render (Sobel edge energy 0.40 + 4px silhouette band 0.30 + local contrast 0.20 + 0.10 floor); it is a heuristic, not a calibrated human-perception model.",
            "PQS is a heuristic bounded composite of SSIM, masked PSNR, silhouette IoU, relative gradient error and importance-weighted L1; raw metrics are reported alongside it.",
            "Geometric-only ranking uses surfaceRms from comparison.json; the perceptual ranking uses measured multi-view mean PQS.",
            "Perceptual RD selection compares geometric-only vs perceptual-weighted selection at equal lambda sweeps, equal byte budgets, and a geometric floor constraint (surfaceRms <= 0.0009, normalMeanDeg <= 12).",
            "The prototype invokes the existing sdfc render CLI (default build/sdfc, --shader-dir build/shaders); binary/shader SHA-256 hashes and exact paths used are recorded in metrics.runtime. A byte-identical snapshot of build/sdfc and build/shaders was used to avoid concurrent repository rebuild races. Runtime excludes first-time Mesa/RADV shader-cache compilation.",
        ],
        "figures": figures,
        "limitations": [
            "Heuristic perceptual proxy (PQS/SSIM/PSNR/gradient/IoU) is not human-validated; SSIM and PSNR are known to be imperfect for synthetic SDF renders, specular highlights and glass.",
            "Reference is the 128^3 FP32 trilinear grid none.sdfc rendered by the same ray marcher, not a high-resolution mesh or analytic ground truth; reference bias is possible, especially at silhouettes and grazing views.",
            "Finite camera/condition sampling: 6 views x 3 primary/shading conditions + 2 held-out glass views at 320x240; no adaptive worst-case viewpoint search, lighting sweep or temporal/LOD-transition flicker measurement.",
            "Structural importance maps are 2D screen-space proxies per view/condition and are not baked per-volume regions; multi-view screen-space visibility envelope is not a 3D visibility guarantee.",
            "Perceptual quality score weights (0.30/0.20/0.20/0.15/0.15) and importance weights are fixed heuristics chosen for this prototype, not tuned/calibrated; ranking can change with alternative weights.",
            "Only 10 existing codecs are evaluated; no new codec/format/runtime metadata is implemented, and no actual bitstream is modified. Selection is among pre-existing assets.",
            "Single hardware/driver/configuration (AMD Radeon integrated RADV, Vulkan timestamps, 320x240); GPU timings are noisy and only indicative; offline rendering cost is reported separately from online runtime cost.",
            "Glass uses bounded default secondary steps (reflection 8 / refraction 4) and effort 2; fallback/absorption behavior and higher-fidelity secondary paths are not exhaustively swept.",
        ],
    }
    results = round_floats(results, 6)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[done] wrote {OUT_JSON.relative_to(ROOT)} in {elapsed_total:.1f}s "
          f"(render phase {t_render:.1f}s, {n_renders} renders, {len(CANDIDATES)} candidates)")
    print("[ranking] geometric:", " < ".join(geom_order))
    print("[ranking] perceptual:", " < ".join(perc_order))
    print("[selections]")
    for b in budget_table:
        print(f"  budget<={b['budget_coreKB']:.0f}KB: geom={b['geometric_pick']} (PQS {b['geometric_pick_mean_pqs']:.3f}) "
              f"vs perc={b['perceptual_pick']} (PQS {b['perceptual_pick_mean_pqs']:.3f}, rms {b['perceptual_pick_surfaceRms']:.5f})")
    print("[constrained]", json.dumps(round_floats(constrained, 6)))


if __name__ == "__main__":
    main()
