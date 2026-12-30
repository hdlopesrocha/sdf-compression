#!/usr/bin/env python3
"""Representation-specific LOD study and joint representation/compression
optimization (adaptive quantization, shared patch dictionary, Pareto search)."""
from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import metrics as met
import specs as spc
import compression as comp


def _field_query_family(fam: str) -> bool:
    return fam not in ("parametric_patches", "adaptive_region_selection")


def _iou_mask(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    a = np.asarray(a, dtype=bool).ravel(); b = np.asarray(b, dtype=bool).ravel()
    if a.size != b.size or a.size == 0:
        return None
    inter = float(np.sum(a & b)); union = float(np.sum(a | b))
    return inter / union if union > 0 else 1.0


def evaluate_lod(dataset: Dict[str, Any], pool: Dict[str, Any], gpu_cache: Any,
                 progress=print) -> Dict[str, Any]:
    shapes = dataset["shape_names"]
    rows: List[Dict[str, Any]] = []
    transitions: List[Dict[str, Any]] = []
    gpu_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    # GPU LOD measurements first (fixed subset) so their masks can feed silhouette IoU
    silhouette = {}
    for fam in spc.GPU_LOD_FAMILIES:
        tags = [t for t in spc.LOD_CONFIGS.get(fam, []) if t in pool.get(spc.GPU_LOD_SHAPES[0], {})]
        for sh in spc.GPU_LOD_SHAPES:
            prev_mask = None; prev_tag = None
            for li, tag in enumerate(spc.LOD_CONFIGS.get(fam, [])):
                x = pool.get(sh, {}).get(tag)
                if x is None:
                    continue
                g = gpu_cache.measure(x["model"], dataset["shapes"][sh], tag, return_mask=True)
                mask = g.get("march_mask") if "march_mask" in g else g.get("ray_mask")
                iou = _iou_mask(prev_mask, mask) if prev_mask is not None and mask is not None else None
                gpu_rows.append({"shape": sh, "family": fam, "level": li, "tag": tag,
                                 "eval_ok": bool((g.get("eval") or {}).get("ok")),
                                 "march_ok": bool((g.get("march") or g.get("ray_intersection") or {}).get("ok")),
                                 "eval_ns_per_point": (g.get("eval") or {}).get("gpu_ns_per_item"),
                                 "march_ms": (g.get("march") or g.get("ray_intersection") or {}).get("gpu_ms_median"),
                                 "silhouette_iou_prev": iou,
                                 "mean_cpu_gpu_diff": (g.get("eval") or {}).get("cpu_gpu_max_abs_diff")})
                silhouette[(sh, fam, li)] = iou
                if mask is not None:
                    prev_mask = mask
                prev_tag = tag
                # strip mask after computing IoU to keep JSON bounded
                for k in ("march_mask", "ray_mask"):
                    g.pop(k, None)
        progress(f"[lod-gpu] {fam} measured on {spc.GPU_LOD_SHAPES}, elapsed {time.perf_counter()-t0:.1f}s")
    # Topology/transition evaluation on subset of shapes for field families
    topo_shapes = set(spc.GPU_LOD_SHAPES)
    topo_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for sh in shapes:
        split = dataset["shapes"][sh]
        for fam, tags in spc.LOD_CONFIGS.items():
            prev = None
            for li, tag in enumerate(tags):
                x = pool.get(sh, {}).get(tag)
                if x is None:
                    continue
                lv = x["light_val"]; lt = x["light_test"]; model = x["model"]
                topo = None
                if _field_query_family(fam) and sh in topo_shapes:
                    topo = met._topology_metrics(model, split)
                seam = model.seam_metrics() if fam == "parametric_patches" and hasattr(model, "seam_metrics") else None
                row = {
                    "shape": sh, "family": fam, "level": li, "tag": tag,
                    "val_surface_rms": lv["surface_rms"], "val_surface_max": lv["surface_max"],
                    "val_passed": lv["passed"], "test_surface_rms": lt["surface_rms"],
                    "test_surface_max": lt["surface_max"], "test_passed": lt["passed"],
                    "normal_mean_deg": lt["normal_mean_deg"], "zlib_bytes": lt["zlib_bytes"],
                    "cpu_eval_us_per_point": lv["cpu_eval_us_per_point"],
                    "topology": topo, "seam": seam,
                    "silhouette_iou_prev": silhouette.get((sh, fam, li)),
                    "gpu_measured": any(g["shape"] == sh and g["family"] == fam and g["level"] == li for g in gpu_rows),
                }
                rows.append(row)
                if prev is not None:
                    tr = {
                        "shape": sh, "family": fam, "from_level": li - 1, "to_level": li,
                        "test_rms_delta": (lt["surface_rms"] - prev["lt"]["surface_rms"]) if (lt["surface_rms"] is not None and prev["lt"]["surface_rms"] is not None) else None,
                        "zlib_bytes_delta": lt["zlib_bytes"] - prev["lt"]["zlib_bytes"],
                        "rms_improves_or_equal": bool(lt["surface_rms"] <= prev["lt"]["surface_rms"] + 1e-9) if (lt["surface_rms"] is not None and prev["lt"]["surface_rms"] is not None) else None,
                        "storage_increases_or_equal": bool(lt["zlib_bytes"] >= prev["lt"]["zlib_bytes"] - 1e-9),
                        "topology_changed": (bool(topo["topology_exact"] != prev["topo"]["topology_exact"]) if (topo is not None and prev["topo"] is not None) else None),
                        "topology_exact": bool(topo["topology_exact"]) if topo is not None else None,
                        "seam_gap_delta": (seam.get("seam_gap_rms", 0.0) - prev["seam"].get("seam_gap_rms", 0.0)) if (seam is not None and prev["seam"] is not None) else None,
                        "silhouette_iou_prev": silhouette.get((sh, fam, li)),
                    }
                    transitions.append(tr)
                prev = {"lt": lt, "topo": topo, "seam": seam, "tag": tag}
    summary = {}
    for fam in spc.LOD_CONFIGS:
        frows = [r for r in rows if r["family"] == fam]
        ftrans = [t for t in transitions if t["family"] == fam]
        levels = sorted({r["level"] for r in frows})
        level_summary = []
        for li in levels:
            lr = [r for r in frows if r["level"] == li]
            level_summary.append({
                "level": li, "tags": sorted({r["tag"] for r in lr}), "shapes": len(lr),
                "mean_val_rms": float(np.mean([r["val_surface_rms"] for r in lr if r["val_surface_rms"] is not None])) if lr else None,
                "mean_test_rms": float(np.mean([r["test_surface_rms"] for r in lr if r["test_surface_rms"] is not None])) if lr else None,
                "mean_normal_deg": float(np.mean([r["normal_mean_deg"] for r in lr if r["normal_mean_deg"] is not None])) if lr else None,
                "mean_zlib_bytes": float(np.mean([r["zlib_bytes"] for r in lr])) if lr else None,
                "mean_cpu_us": float(np.mean([r["cpu_eval_us_per_point"] for r in lr if r["cpu_eval_us_per_point"] is not None])) if lr else None,
                "val_pass_count": int(sum(1 for r in lr if r["val_passed"])),
                "test_pass_count": int(sum(1 for r in lr if r["test_passed"])),
                "topology_checked": int(sum(1 for r in lr if r["topology"] is not None)),
                "topology_exact_count": int(sum(1 for r in lr if r["topology"] and r["topology"]["topology_exact"])),
                "mean_seam_gap_rms": float(np.mean([r["seam"]["seam_gap_rms"] for r in lr if r["seam"] and r["seam"].get("seam_gap_rms") is not None])) if any(r["seam"] for r in lr) else None,
                "mean_silhouette_iou_prev": float(np.mean([r["silhouette_iou_prev"] for r in lr if r["silhouette_iou_prev"] is not None])) if any(r["silhouette_iou_prev"] is not None for r in lr) else None,
            })
        sil = [t["silhouette_iou_prev"] for t in ftrans if t["silhouette_iou_prev"] is not None]
        summary[fam] = {
            "levels": len(levels),
            "level_summary": level_summary,
            "transitions": len(ftrans),
            "error_improvement_rate": float(np.mean([t["rms_improves_or_equal"] for t in ftrans if t["rms_improves_or_equal"] is not None])) if any(t["rms_improves_or_equal"] is not None for t in ftrans) else None,
            "storage_increase_rate": float(np.mean([t["storage_increases_or_equal"] for t in ftrans])) if ftrans else None,
            "topology_checked_transitions": int(sum(1 for t in ftrans if t["topology_changed"] is not None)),
            "topology_change_count": int(sum(1 for t in ftrans if t["topology_changed"] is True)),
            "mean_silhouette_iou_prev": float(np.mean(sil)) if sil else None,
            "min_silhouette_iou_prev": float(np.min(sil)) if sil else None,
            "gpu_levels_measured": int(sum(1 for g in gpu_rows if g["family"] == fam)),
            "mean_gpu_eval_ns": float(np.mean([g["eval_ns_per_point"] for g in gpu_rows if g["family"] == fam and g["eval_ns_per_point"] is not None])) if any(g["family"] == fam for g in gpu_rows) else None,
            "mean_gpu_march_ms": float(np.mean([g["march_ms"] for g in gpu_rows if g["family"] == fam and g["march_ms"] is not None])) if any(g["family"] == fam for g in gpu_rows) else None,
            "notes": "LOD levels are distinct configuration budgets, not a strict nested hierarchy unless family supports it; seam gaps/ topology and silhouette IoU are measured per transition, not assumed.",
        }
    return {"protocol": {"shapes": len(shapes), "families": list(spc.LOD_CONFIGS.keys()),
                         "topology_shapes": sorted(topo_shapes), "gpu_shapes": spc.GPU_LOD_SHAPES,
                         "gpu_families": spc.GPU_LOD_FAMILIES},
            "rows": rows, "transitions": transitions, "summary": summary, "gpu_rows": gpu_rows,
            "wall_sec": time.perf_counter() - t0}


def joint_optimization(dataset: Dict[str, Any], pool: Dict[str, Any], full: Dict[str, Any],
                       gpu_cache: Any, progress=print) -> Dict[str, Any]:
    t0 = time.perf_counter()
    shapes = dataset["shape_names"]
    # Shared patch template dictionary (degree-3 patch16 fits across shapes)
    patch_models = {sh: pool[sh]["patch16_c3"]["model"] for sh in shapes
                    if "patch16_c3" in pool.get(sh, {})}
    dictionary = None; dict_err = None
    try:
        dictionary = comp.PatchTemplateDictionary.build(patch_models, K=4, degree=3)
    except Exception as exc:
        dict_err = f"{type(exc).__name__}: {exc}"
    # precompute dictionary variants per shape for patch8/patch16
    dict_variants: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if dictionary is not None:
        for sh in shapes:
            dict_variants[sh] = {}
            for base_tag in ("patch16_c3", "patch8_c3"):
                x = pool.get(sh, {}).get(base_tag)
                if x is None:
                    continue
                try:
                    enc = comp.encode_patch_model_with_dictionary(x["model"], dictionary)
                    lv = met.evaluate_light(enc["decoded_model"], dataset["shapes"][sh], "val", timing=False)
                    lt = met.evaluate_light(enc["decoded_model"], dataset["shapes"][sh], "test", timing=False)
                    lv["cpu_eval_us_per_point"] = x["light_val"].get("cpu_eval_us_per_point")
                    lt["cpu_eval_us_per_point"] = x["light_test"].get("cpu_eval_us_per_point")
                    dict_variants[sh][base_tag] = {"encoding": enc, "light_val": lv, "light_test": lt}
                except Exception as exc:
                    dict_variants[sh][base_tag] = {"error": f"{type(exc).__name__}: {exc}"}
    quant_ablation_rows = []
    per_shape: Dict[str, Any] = {}
    joint_models: Dict[str, Dict[str, Any]] = {}
    gpu_rows: List[Dict[str, Any]] = []
    n_shapes = max(len(shapes), 1)
    for si, sh in enumerate(shapes):
        split = dataset["shapes"][sh]
        candidates: List[Dict[str, Any]] = []
        models_for_shape: Dict[str, Any] = {}

        def add_candidate(key: str, fam: str, tag: str, model: Any, lv: Dict[str, Any], lt: Dict[str, Any],
                          precision: str, extra: Optional[Dict[str, Any]] = None):
            cand = {"key": key, "family": fam, "tag": tag, "precision": precision,
                    "val": lv, "test": lt, "model": model}
            if extra:
                cand.update(extra)
            candidates.append(cand)
            models_for_shape[key] = model

        # all fp32 fitted configs
        for tag, x in pool[sh].items():
            fam = x["entry"]["family"]
            add_candidate(tag, fam, tag, x["model"], x["light_val"], x["light_test"], getattr(x["model"], "precision", "fp32"))
        # precision variants of each family representative
        for fam in spc.FAMILIES:
            if fam == "adaptive_region_selection":
                continue
            try:
                from benchmark_core import select_representative
                tag, x = select_representative(pool[sh], fam)
            except KeyError:
                continue
            model = x["model"]
            if fam in ("sdf_baseline", "structural_program"):
                continue
            for mode in ("fp16", "int16"):
                try:
                    qm = model.with_precision(mode)
                    if qm is model:
                        continue
                    lv = met.evaluate_light(qm, split, "val", timing=False)
                    lt = met.evaluate_light(qm, split, "test", timing=False)
                    lv["cpu_eval_us_per_point"] = x["light_val"].get("cpu_eval_us_per_point")
                    lt["cpu_eval_us_per_point"] = x["light_test"].get("cpu_eval_us_per_point")
                    key = f"{tag}@{mode}"
                    add_candidate(key, fam, key, qm, lv, lt, mode, {"base_tag": tag, "quantization": mode})
                    quant_ablation_rows.append({
                        "shape": sh, "family": fam, "base_tag": tag, "precision": mode,
                        "base_zlib_bytes": x["light_test"]["zlib_bytes"], "quant_zlib_bytes": lt["zlib_bytes"],
                        "base_test_rms": x["light_test"]["surface_rms"], "quant_test_rms": lt["surface_rms"],
                        "base_val_rms": x["light_val"]["surface_rms"], "quant_val_rms": lv["surface_rms"],
                        "base_val_passed": x["light_val"]["passed"], "quant_val_passed": lv["passed"],
                        "bytes_reduction_fraction": (1.0 - lt["zlib_bytes"] / max(x["light_test"]["zlib_bytes"], 1)),
                    })
                except Exception as exc:
                    quant_ablation_rows.append({"shape": sh, "family": fam, "base_tag": tag, "precision": mode,
                                                "error": f"{type(exc).__name__}: {exc}"})
        # dictionary-encoded patch variants
        for base_tag, dv in dict_variants.get(sh, {}).items():
            if "encoding" not in dv:
                continue
            e = dv["encoding"]; lv = dv["light_val"]; lt = dv["light_test"]
            key = f"{base_tag}@dictK4"
            add_candidate(key, "parametric_patches_dictionary", key, e["decoded_model"], lv, lt, "int8_residual",
                          {"base_tag": base_tag, "dictionary_shared_bytes": e["shared_zlib_bytes"],
                           "dictionary_standalone_bytes": e["zlib_bytes"],
                           "dictionary_amortized_dataset_bytes": e["shared_zlib_bytes"] + (dictionary.zlib_bytes / n_shapes if dictionary else 0.0),
                           "dictionary_control_error": e["patch_control_max_abs_error"]})
        # select by validation target, minimum complete serialized bytes
        feasible = [c for c in candidates if c["val"]["passed"]]
        if feasible:
            selected = min(feasible, key=lambda c: (c["val"]["zlib_bytes"], c["val"]["surface_rms"], c["key"]))
            selection_rule = "feasible_on_validation_min_zlib_bytes"
        else:
            selected = min(candidates, key=lambda c: (c["val"]["surface_rms"] if c["val"]["surface_rms"] is not None else 1e9,
                                                      c["val"]["zlib_bytes"], c["key"]))
            selection_rule = "no_validation_feasible_candidate_min_validation_rms"
        # full evaluation of selected model (on test split)
        full_rec = met.evaluate_model(selected["model"], split, full=True, timing=True)
        full_rec["config_tag"] = selected["key"]
        # test Pareto front over (zlib_bytes, test surface rms)
        pts = [(float(c["test"]["zlib_bytes"]), float(c["test"]["surface_rms"] if c["test"]["surface_rms"] is not None else 1e9)) for c in candidates]
        front_idx = comp.pareto_indices(pts) if any(math.isfinite(p[0]) and math.isfinite(p[1]) for p in pts) else []
        pareto = []
        for idx in front_idx:
            c = candidates[idx]
            pareto.append({"key": c["key"], "family": c["family"], "precision": c["precision"],
                           "zlib_bytes": c["test"]["zlib_bytes"], "test_surface_rms": c["test"]["surface_rms"],
                           "test_surface_max": c["test"]["surface_max"], "val_passed": c["val"]["passed"]})
        pareto.sort(key=lambda r: (r["zlib_bytes"], r["test_surface_rms"]))
        # best single family fp32 comparison (by validation rule among base configs only)
        base_cands = [c for c in candidates if "quantization" not in c and "dictionary_shared_bytes" not in c]
        base_feas = [c for c in base_cands if c["val"]["passed"]]
        base_sel = min(base_feas, key=lambda c: (c["val"]["zlib_bytes"], c["val"]["surface_rms"], c["key"])) if base_feas else min(base_cands, key=lambda c: (c["val"]["surface_rms"] if c["val"]["surface_rms"] is not None else 1e9, c["val"]["zlib_bytes"], c["key"]))
        per_shape[sh] = {
            "shape": sh, "candidate_count": len(candidates),
            "selected": {k: v for k, v in selected.items() if k != "model"},
            "selected_key": selected["key"], "selection_rule": selection_rule,
            "full_selected": full_rec,
            "pareto_front_test": pareto, "pareto_size": len(pareto),
            "best_base_fp32": {"key": base_sel["key"], "family": base_sel["family"],
                               "val": base_sel["val"], "test": base_sel["test"]},
            "bytes_saved_vs_fp32_base": (base_sel["test"]["zlib_bytes"] - selected["test"]["zlib_bytes"]),
            "families_in_feasible": sorted({c["family"] for c in candidates if c["val"]["passed"]}),
            "precision_counts": {p: sum(1 for c in candidates if c["precision"] == p) for p in sorted({c["precision"] for c in candidates})},
        }
        joint_models[sh] = models_for_shape
        # GPU selected finalists on representative shapes (cached)
        if sh in spc.GPU_REPRESENTATIVE_SHAPES:
            g = gpu_cache.measure(selected["model"], split, selected["key"], precision=selected["precision"])
            gpu_rows.append({"shape": sh, "key": selected["key"], "family": selected["family"],
                             "precision": selected["precision"], "result": g})
        progress(f"[joint] {si+1}/{len(shapes)} {sh}: {len(candidates)} candidates, selected {selected['key']} ({selected['val']['zlib_bytes']} B zlib), elapsed {time.perf_counter()-t0:.1f}s")
    # dictionary summary
    dict_summary = {"available": dictionary is not None, "error": dict_err,
                    "K": 4 if dictionary else None, "degree": 3 if dictionary else None,
                    "dictionary_raw_bytes": dictionary.raw_bytes if dictionary else None,
                    "dictionary_zlib_bytes": dictionary.zlib_bytes if dictionary else None,
                    "shapes_encoded": len([sh for sh, d in dict_variants.items() if d]),
                    "variants": []}
    if dictionary is not None:
        for base_tag in ("patch16_c3", "patch8_c3"):
            rows_d = []
            for sh in shapes:
                if base_tag not in pool.get(sh, {}) or base_tag not in dict_variants.get(sh, {}):
                    continue
                if "encoding" not in dict_variants[sh][base_tag]:
                    continue
                base = pool[sh][base_tag]; e = dict_variants[sh][base_tag]["encoding"]
                q16 = None
                # compute fp16 bytes/rms lazily if not in candidates? find candidate added above
                dict_summary["variants"].append({
                    "shape": sh, "base_tag": base_tag,
                    "fp32_zlib_bytes": base["light_test"]["zlib_bytes"],
                    "fp32_rms": base["light_test"]["surface_rms"],
                    "dict_standalone_zlib_bytes": e["zlib_bytes"],
                    "dict_shared_zlib_bytes": e["shared_zlib_bytes"],
                    "dict_amortized_dataset_bytes": e["shared_zlib_bytes"] + dictionary.zlib_bytes / n_shapes,
                    "dict_rms": dict_variants[sh][base_tag]["light_test"]["surface_rms"],
                    "control_max_abs_error": e["patch_control_max_abs_error"],
                })
    # quantization aggregate
    quant_ok = [r for r in quant_ablation_rows if "error" not in r]
    quant_summary = {
        "rows": len(quant_ablation_rows), "ok": len(quant_ok),
        "mean_bytes_reduction_fraction": float(np.mean([r["bytes_reduction_fraction"] for r in quant_ok])) if quant_ok else None,
        "mean_val_rms_increase": float(np.mean([(r["quant_val_rms"] - r["base_val_rms"]) for r in quant_ok if r["quant_val_rms"] is not None and r["base_val_rms"] is not None])) if quant_ok else None,
        "pass_retention_count": int(sum(1 for r in quant_ok if r["base_val_passed"] and r["quant_val_passed"])),
        "base_pass_count": int(sum(1 for r in quant_ok if r["base_val_passed"])),
    }
    # dataset total bytes for patch dictionary
    if dictionary is not None:
        ds_patch16_fp32 = sum(pool[sh]["patch16_c3"]["light_test"]["zlib_bytes"] for sh in shapes if "patch16_c3" in pool.get(sh, {}))
        ds_patch16_shared = sum(dict_variants[sh]["patch16_c3"]["encoding"]["shared_zlib_bytes"] for sh in shapes if "patch16_c3" in dict_variants.get(sh, {}) and "encoding" in dict_variants[sh]["patch16_c3"]) + dictionary.zlib_bytes
        dict_summary["dataset_patch16_fp32_total_bytes"] = ds_patch16_fp32
        dict_summary["dataset_patch16_shared_dictionary_total_bytes"] = ds_patch16_shared
        dict_summary["dataset_total_bytes_saved"] = ds_patch16_fp32 - ds_patch16_shared
        dict_summary["dataset_total_saving_fraction"] = (1.0 - ds_patch16_shared / max(ds_patch16_fp32, 1)) if ds_patch16_fp32 else None
    return {"protocol": {"selection": "validation target (surface RMS <= 0.025 and max <= 0.09), minimum complete serialized zlib bytes; fallback minimum validation RMS",
                         "quantization": "fp32, fp16, int16",
                         "shared_dictionary": "K=4 centered degree-3 patch templates + fp32 center/scale + int8 residual; dictionary bytes included in standalone size and amortized over dataset for shared mode",
                         "pareto_objectives": ["zlib_bytes", "test_surface_rms"]},
            "shapes": per_shape, "quantization_ablation": {"summary": quant_summary, "rows": quant_ablation_rows},
            "shared_dictionary": dict_summary, "gpu_rows": gpu_rows,
            "wall_sec": time.perf_counter() - t0}
