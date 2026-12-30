#!/usr/bin/env python3
"""Core fit/evaluation cache and experiment helpers for Prompt 12."""
from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "multiresolution",
          ROOT / "tools" / "report_prototypes" / "structure"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import dataset as ugr_ds
import implicit_models as im
import metrics as met
import specs as spc
import decomposition as dec
import compression as comp
import gpu as ugpu
from base import TARGET_SURFACE_MAX, TARGET_SURFACE_RMS


def prepare_dataset() -> Dict[str, Any]:
    d = ugr_ds.build_dataset()
    d = im.attach_reference_fns(d)
    return d


def fit_and_light(dataset: Dict[str, Any], progress: Callable[[str], None] = print) -> Dict[str, Any]:
    t0 = time.perf_counter()
    shapes = dataset["shape_names"]
    pool: Dict[str, Dict[str, Dict[str, Any]]] = {}
    failed = []
    for si, name in enumerate(shapes):
        split = dataset["shapes"][name]
        pool[name] = {}
        for entry in spc.CONFIGS:
            if not spc.available_for_shape(entry, name, split):
                continue
            tag = entry["tag"]
            tf0 = time.perf_counter()
            try:
                model = entry["factory"](name, split)
                fit_sec = time.perf_counter() - tf0
                lv = met.evaluate_light(model, split, "val", timing=True)
                lt = met.evaluate_light(model, split, "test", timing=False)
                pool[name][tag] = {"entry": entry, "model": model, "fit_sec": fit_sec,
                                   "light_val": lv, "light_test": lt, "fit_error": None}
            except Exception as exc:
                failed.append({"shape": name, "tag": tag, "error": f"{type(exc).__name__}: {exc}"})
        progress(f"[fit] {si+1}/{len(shapes)} {name}: {len(pool[name])} configs, elapsed {time.perf_counter()-t0:.1f}s")
    return {"pool": pool, "failed_fits": failed, "fit_wall_sec": time.perf_counter() - t0}


def select_representative(pool_shape: Dict[str, Dict[str, Any]], family: str) -> Tuple[str, Dict[str, Any]]:
    entries = [(tag, x) for tag, x in pool_shape.items() if x["entry"]["family"] == family]
    if not entries:
        raise KeyError(f"no fitted configs for family {family}")
    feasible = [(tag, x) for tag, x in entries if x["light_val"]["passed"]]
    if feasible:
        tag, x = min(feasible, key=lambda t: (t[1]["light_val"]["zlib_bytes"], t[1]["light_val"]["surface_rms"], t[0]))
        return tag, x
    tag, x = min(entries, key=lambda t: (t[1]["light_val"]["surface_rms"] if t[1]["light_val"]["surface_rms"] is not None else 1e9,
                                          t[1]["light_val"]["zlib_bytes"], t[0]))
    return tag, x


def evaluate_full_representatives(dataset: Dict[str, Any], pool: Dict[str, Any],
                                  families: Optional[Sequence[str]] = None,
                                  progress: Callable[[str], None] = print) -> Dict[str, Any]:
    families = list(families or spc.FAMILIES)
    full: Dict[str, Dict[str, Any]] = {}
    t0 = time.perf_counter()
    for si, name in enumerate(dataset["shape_names"]):
        split = dataset["shapes"][name]
        full[name] = {}
        for fam in families:
            try:
                tag, x = select_representative(pool[name], fam)
            except KeyError:
                continue
            try:
                rec = met.evaluate_model(x["model"], split, full=True, timing=True)
                rec["config_tag"] = tag
                rec["fit_sec"] = x["fit_sec"]
                full[name][fam] = rec
            except Exception as exc:
                full[name][fam] = {"error": f"{type(exc).__name__}: {exc}", "family": fam,
                                   "shape": name, "config_tag": tag, "fit_sec": x["fit_sec"]}
        progress(f"[full] {si+1}/{len(dataset['shape_names'])} {name}: {len(full[name])} families, elapsed {time.perf_counter()-t0:.1f}s")
    return full


def adaptive_boundary_metrics(model: dec.AdaptiveRegionModel, split: Dict[str, Any], part: str = "test") -> Dict[str, Any]:
    P = split[part]["surface_P"]; Nref = split[part]["surface_normal"]
    Ptr = model._P_train; labtr = model._labels
    if len(Ptr) < 2 or len(P) == 0:
        return {"boundary_points": 0, "boundary_surface_rms": None, "boundary_surface_max": None,
                "boundary_normal_mean_deg": None, "boundary_region_pairs": 0}
    d2 = np.sum((P[:, None, :] - Ptr[None, :, :]) ** 2, axis=2)
    order = np.argsort(d2, axis=1)
    i0 = order[:, 0]; i1 = order[:, 1] if order.shape[1] > 1 else order[:, 0]
    r0 = labtr[i0]; r1 = labtr[i1]
    boundary = r0 != r1
    pairs = sorted({tuple(sorted((int(a), int(b)))) for a, b in zip(r0[boundary], r1[boundary])})
    out = model.query_surface(P[boundary]) if np.any(boundary) else None
    if out is None or not np.any(boundary):
        return {"boundary_points": int(np.sum(boundary)), "boundary_surface_rms": None,
                "boundary_surface_max": None, "boundary_normal_mean_deg": None,
                "boundary_region_pairs": len(pairs)}
    res = out["distance"]
    cos = np.clip(np.sum(np.asarray(out["normal"]) * Nref[boundary], axis=1), -1, 1)
    ang = np.degrees(np.arccos(cos))
    return {"boundary_points": int(np.sum(boundary)),
            "boundary_fraction": float(np.mean(boundary)),
            "boundary_surface_rms": float(np.sqrt(np.mean(res ** 2))),
            "boundary_surface_max": float(np.max(res)),
            "boundary_normal_mean_deg": float(np.mean(ang)),
            "boundary_region_pairs": len(pairs)}


class GPUCache:
    def __init__(self, width: int = 96, height: int = 72, iters: int = 3, warmup: int = 1):
        self.width = int(width); self.height = int(height)
        self.iters = int(iters); self.warmup = int(warmup)
        self.cache: Dict[str, Dict[str, Any]] = {}

    def measure(self, model: Any, split: Dict[str, Any], tag: str, precision: Optional[str] = None,
                return_mask: bool = False) -> Dict[str, Any]:
        key = f"{split['name']}|{model.family}|{tag}|{precision or getattr(model,'precision','fp32')}"
        if key in self.cache:
            cached = self.cache[key]
            has_mask = ("march_mask" in cached) or ("ray_mask" in cached) or model.family == "adaptive_region_selection"
            if not return_mask or has_mask:
                return cached
        t0 = time.perf_counter()
        try:
            if model.family == "parametric_patches":
                res = ugpu.measure_patch_gpu(model, split, width=self.width, height=self.height,
                                             iters=self.iters, warmup=self.warmup, return_mask=return_mask)
            elif model.family == "adaptive_region_selection":
                res = ugpu.measure_adaptive_gpu(model, split, iters=self.iters, warmup=self.warmup)
            else:
                res = ugpu.measure_field_gpu(model, split, points=split["test"]["P"][:208],
                                             width=self.width, height=self.height,
                                             iters=self.iters, warmup=self.warmup, return_mask=return_mask)
        except Exception as exc:
            res = {"error": f"{type(exc).__name__}: {exc}", "family": model.family,
                   "shape": split["name"], "eval": None, "march": None}
        res["key"] = key; res["gpu_tag"] = tag; res["precision_key"] = precision or getattr(model, "precision", "fp32")
        res["measure_wall_sec"] = time.perf_counter() - t0
        self.cache[key] = res
        return res


def light_row_map(pool: Dict[str, Any], families: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    rows = []
    families = set(families) if families else None
    for sh, tags in pool.items():
        for tag, x in tags.items():
            if families is not None and x["entry"]["family"] not in families:
                continue
            lv = dict(x["light_val"]); lt = dict(x["light_test"])
            rows.append({"shape": sh, "family": x["entry"]["family"], "tag": tag,
                         "config": x["entry"]["config"], "fit_sec": x["fit_sec"],
                         "val": lv, "test": lt})
    return rows


def aggregate_rows(rows: List[Dict[str, Any]], value_fn: Callable[[Dict[str, Any]], Optional[float]]) -> Optional[float]:
    vals = [value_fn(r) for r in rows]
    vals = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None
