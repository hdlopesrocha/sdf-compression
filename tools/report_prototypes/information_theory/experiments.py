#!/usr/bin/env python3
"""The ten required Prompt 14 experiments, ablations and practical estimator."""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import it_dataset
import it_codecs as itc
import metrics_eval
import entropy as ent
import bounds as bnd
import allocation as al
import model_wrappers as mw

ROOT = Path(__file__).resolve().parents[3]
TARGET_RMS = 0.025
TARGET_MAX = 0.09


def compact_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    keys = ["surface_rms", "surface_max", "surface_mean", "surface_p95", "coverage_fraction",
            "normal_mean_deg", "normal_p95_deg", "normal_max_deg",
            "curvature_proxy_mean_abs_error", "curvature_proxy_ref_mean",
            "field_rmse", "field_max", "field_mae", "sign_mismatch_fraction",
            "sign_mismatch_all", "occupancy_iou", "components", "components_ref",
            "components_match", "cavities", "cavities_ref", "cavities_match",
            "topology_exact", "thin_feature_recall", "cpu_eval_us_per_point",
            "target_passed", "passed_rms", "passed_max", "nonfinite_surface_points"]
    out = {k: m.get(k) for k in keys}
    out["distortions"] = metrics_eval.distortion_vector(m)
    return out


def row_from_codec(shape: str, method: str, codec: Any, stats: Dict[str, Any],
                   m: Dict[str, Any], *, config: Optional[Dict[str, Any]] = None,
                   decode_sec: Optional[float] = None, encode_sec: Optional[float] = None,
                   extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    row = {
        "shape": shape, "method": method, "family": getattr(codec, "family", None),
        "variant": getattr(codec, "variant", None), "config": config or {},
        "complete_raw_bytes": int(stats.get("raw_bytes", 0)),
        "complete_zlib_bytes": int(stats.get("zlib_bytes", 0)),
        "payload_bytes": int(stats.get("payload_bytes", 0)),
        "header_bytes": int(stats.get("header_bytes", 0)),
        "raw_bits": int(stats.get("raw_bytes", 0)) * 8,
        "zlib_bits": int(stats.get("zlib_bytes", 0)) * 8,
        "decode_sec": decode_sec if decode_sec is not None else getattr(codec, "decode_sec", None),
        "encode_sec": encode_sec if encode_sec is not None else getattr(codec, "encode_sec", None),
        "metrics": compact_metrics(m),
    }
    if extra:
        row.update(extra)
    return row


class BenchContext:
    def __init__(self, dataset: Dict[str, Any], grid_n: int = 24):
        self.dataset = dataset
        self.shape_names = list(dataset["shape_names"])
        self.grid_n = int(grid_n)
        self.split = {n: dataset["shapes"][n] for n in self.shape_names}
        self.ref_grids: Dict[str, np.ndarray] = {}
        self.importance: Dict[str, Dict[str, Any]] = {}
        self.baseline_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.measurements: List[Dict[str, Any]] = []
        self._grid_instance_cache: Dict[Tuple[str, str], Any] = {}

    def grid(self, shape: str, n: Optional[int] = None) -> np.ndarray:
        n = self.grid_n if n is None else int(n)
        if shape not in self.ref_grids:
            self.ref_grids[shape] = itc.sample_grid(self.split[shape]["_fn"], self.grid_n)
        if n == self.grid_n:
            return self.ref_grids[shape]
        key = (shape, f"grid{n}")
        if key not in self._grid_instance_cache:
            self._grid_instance_cache[key] = itc.sample_grid(self.split[shape]["_fn"], n)
        return self._grid_instance_cache[key]

    def imp(self, shape: str) -> Dict[str, Any]:
        if shape not in self.importance:
            self.importance[shape] = al.geometric_importance(self.split[shape], self.grid(shape), 4)
        return self.importance[shape]

    def eval_codec(self, shape: str, codec: Any, *, full: bool = True, timing: bool = True) -> Dict[str, Any]:
        return metrics_eval.evaluate_field_fn(codec.field, self.split[shape], part="test",
                                              full=full, timing=timing)

    def add_measurements(self, rows: List[Dict[str, Any]]) -> None:
        for r in rows:
            self.measurements.append({
                "shape": r.get("shape"), "method": r.get("method"),
                "complete_zlib_bytes": r.get("complete_zlib_bytes"),
                "complete_raw_bytes": r.get("complete_raw_bytes"),
                "surface_rms": (r.get("metrics") or {}).get("surface_rms"),
                "surface_max": (r.get("metrics") or {}).get("surface_max"),
                "target_passed": (r.get("metrics") or {}).get("target_passed"),
            })


# ===========================================================================
# E1: Existing compression baselines
# ===========================================================================
BASELINE_SPECS = [
    ("float32_grid_N24", "float32_grid", {}, {"N": 24}),
    ("usir_grid_d12", "usir_sdf", {"kind": "grid", "dim": 12}, {}),
    ("usir_grid_d18", "usir_sdf", {"kind": "grid", "dim": 18}, {}),
    ("polynomial_implicit_d4", "polynomial_implicit", {"degree": 4}, {}),
    ("compact_rbf_32", "compact_rbf", {"n_centers": 32, "support": 0.9}, {}),
    ("local_taylor_2x2x2_d3", "local_taylor_field", {"cells": (2, 2, 2), "degree": 3}, {}),
    ("local_taylor_3x3x3_d3", "local_taylor_field", {"cells": (3, 3, 3), "degree": 3}, {}),
    ("structural_program_p2", "structural_program", {"max_primitives": 2, "segment_k": 2}, {}),
]


def baseline_record(ctx: BenchContext, shape: str, spec) -> Dict[str, Any]:
    method, family, cfg, extra = spec
    key = (shape, method)
    if key in ctx.baseline_cache:
        return ctx.baseline_cache[key]
    sp = ctx.split[shape]
    t0 = time.perf_counter()
    if family == "float32_grid":
        codec, stats, _ = itc.wrap_simple_existing_grid_baseline(shape, sp["_fn"], extra["N"])
        dec_sec = codec.decode_sec; enc_sec = codec.encode_sec
        param_count = extra["N"] ** 3
        variant = codec.variant
    else:
        adapter, fit_sec = mw.fit_existing_adapter(sp, shape, family, cfg)
        w = mw.wrap_existing_codec(shape, adapter, cfg)
        codec = w["codec"]; stats = w["serialized"]
        dec_sec = w["decode_sec"]; enc_sec = fit_sec
        param_count = w["parameter_count"]
        variant = w["variant"]
    m = ctx.eval_codec(shape, codec, full=True, timing=True)
    row = row_from_codec(shape, method, codec, stats, m, config=dict(cfg, **extra),
                         decode_sec=dec_sec, encode_sec=enc_sec,
                         extra={"parameter_count": param_count,
                                "baseline_family": family,
                                "complete_wall_sec": time.perf_counter() - t0})
    rec = {"row": row, "codec": codec, "stats": stats, "metrics": m,
           "adapter": getattr(codec, "adapter", None)}
    ctx.baseline_cache[key] = rec
    return rec


def experiment_existing_baselines(ctx: BenchContext, log=print) -> Dict[str, Any]:
    log("[E1] existing compression baselines on 14 shapes")
    rows = []
    for shape in ctx.shape_names:
        shape_rows = []
        for spec in BASELINE_SPECS:
            rec = baseline_record(ctx, shape, spec)
            r = rec["row"]
            shape_rows.append(r); rows.append(r)
            log(f"  [E1] {shape:22s} {spec[0]:24s} z={r['complete_zlib_bytes']:6d}B "
                f"rms={r['metrics']['surface_rms']:.4f} max={r['metrics']['surface_max']:.4f} pass={r['metrics']['target_passed']}")
        ctx.add_measurements(shape_rows)
    by_method = {}
    for spec in BASELINE_SPECS:
        mname = spec[0]
        mr = [r for r in rows if r["method"] == mname]
        by_method[mname] = {
            "shapes": len(mr),
            "mean_complete_zlib_bytes": float(np.mean([r["complete_zlib_bytes"] for r in mr])),
            "median_complete_zlib_bytes": float(np.median([r["complete_zlib_bytes"] for r in mr])),
            "mean_surface_rms": float(np.mean([r["metrics"]["surface_rms"] for r in mr])),
            "mean_surface_max": float(np.mean([r["metrics"]["surface_max"] for r in mr])),
            "mean_normal_deg": float(np.mean([r["metrics"]["normal_mean_deg"] for r in mr if r["metrics"]["normal_mean_deg"] is not None])),
            "mean_sign_mismatch": float(np.mean([r["metrics"]["sign_mismatch_fraction"] for r in mr])),
            "topology_exact_fraction": float(np.mean([1.0 if r["metrics"]["topology_exact"] else 0.0 for r in mr])),
            "target_pass_count": int(sum(1 for r in mr if r["metrics"]["target_passed"])),
            "mean_decode_sec": float(np.mean([r["decode_sec"] for r in mr if r["decode_sec"] is not None])) if any(r["decode_sec"] is not None for r in mr) else None,
            "mean_cpu_eval_us_per_point": float(np.mean([r["metrics"]["cpu_eval_us_per_point"] for r in mr])),
        }
    # production rabbit context from committed comparison.json (separate protocol!)
    prod_context = None
    comp_path = ROOT / "assets" / "algorithms" / "comparison.json"
    if comp_path.exists():
        try:
            comp = json.loads(comp_path.read_text())
            algs = comp.get("algorithms", [])
            items = []
            for a in algs:
                items.append({"name": a.get("name"), "core_bytes": a.get("coreBytes"),
                              "surface_rms": a.get("surfaceRms"),
                              "compression_ratio": a.get("ratioVsGrid")})
            items = [x for x in items if x.get("core_bytes") is not None]
            # sort by core bytes
            items_sorted = sorted(items, key=lambda x: x["core_bytes"])
            prod_context = {
                "note": "Production sdfc compare rabbit.obj benchmark is a separate experiment/protocol; shown only as context and never merged into the 14-shape Prompt 14 comparison.",
                "algorithms_measured": len(items), "best_core_bytes_codec": items_sorted[0] if items_sorted else None,
                "smallest_10_codecs": items_sorted[:10],
            }
        except Exception as exc:
            prod_context = {"error": f"{type(exc).__name__}: {exc}"}
    summary = {"methods": by_method,
               "mean_complete_zlib_bytes_across_methods": float(np.mean([by_method[s[0]]["mean_complete_zlib_bytes"] for s in BASELINE_SPECS])),
               "target_pass_counts": {s[0]: by_method[s[0]]["target_pass_count"] for s in BASELINE_SPECS}}
    return {"id": "E1", "title": "Existing compression baselines on the shared 14-shape protocol",
            "protocol": "Eight existing/repository baselines (float32 grid, USIR sampled SDF grids at dimensions 12/18, polynomial implicit, compact RBF, local Taylor cells 2^3/3^3, structural program) fitted/evaluated on identical splits; complete ITG1 container bytes (header + payload, zlib-6 file size) and full test metrics measured. Production rabbit benchmark is separate context only.",
            "rows": rows, "summary": summary, "production_reference_context": prod_context}


# ===========================================================================
# E2: MDL representation selection
# ===========================================================================
MDL_CANDIDATE_SPECS = [
    ("grid_b6", "grid_b6"),
    ("grid_b8", "grid_b8"),
    ("usir_grid_d12", "baseline"),
    ("polynomial_implicit_d4", "baseline"),
    ("compact_rbf_32", "baseline"),
    ("local_taylor_2x2x2_d3", "baseline"),
    ("local_taylor_3x3x3_d3", "baseline"),
    ("structural_program_p2", "baseline"),
]


def _grid_candidate(ctx: BenchContext, shape: str, bits: int, entropy: str = "zlib",
                    predictor: str = "none", N: Optional[int] = None,
                    scale_mode: str = "global") -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    N = ctx.grid_n if N is None else int(N)
    return itc.wrap_grid_codec(shape, N, bits, fn=ctx.split[shape]["_fn"], predictor=predictor,
                               entropy=entropy, scale_mode=scale_mode)


def experiment_mdl_selection(ctx: BenchContext, log=print) -> Dict[str, Any]:
    log("[E2] MDL-based representation selection")
    rows = []; selection_rows = []
    for shape in ctx.shape_names:
        sp = ctx.split[shape]; fn = sp["_fn"]
        candidates = []
        for key, source in MDL_CANDIDATE_SPECS:
            if source == "baseline":
                spec = next(s for s in BASELINE_SPECS if s[0] == key)
                rec = baseline_record(ctx, shape, spec)
                codec, stats, m_test = rec["codec"], rec["stats"], rec["metrics"]
                val_surface = metrics_eval.evaluate_field_fn(codec.field, sp, part="val", full=False, timing=False)
                param_count = rec["row"]["parameter_count"]
                decode_sec = rec["row"]["decode_sec"]; enc_sec = rec["row"]["encode_sec"]
                fam = codec.family; variant = codec.variant
            elif key.startswith("grid_b"):
                bits = int(key.split("_b")[1])
                codec, stats, enc = _grid_candidate(ctx, shape, bits)
                m_test = ctx.eval_codec(shape, codec, full=True, timing=True)
                val_surface = metrics_eval.evaluate_field_fn(codec.field, sp, part="val", full=False, timing=False)
                param_count = int(ctx.grid_n ** 3)
                decode_sec = codec.decode_sec; enc_sec = codec.encode_sec
                fam = codec.family; variant = codec.variant
            else:
                raise KeyError(key)
            # validation record (use val split; target)
            val_m = val_surface
            base_row = {
                "shape": shape, "candidate": key, "residual": False, "family": fam, "variant": variant,
                "complete_zlib_bytes": int(stats["zlib_bytes"]),
                "complete_raw_bytes": int(stats["raw_bytes"]),
                "payload_bytes": int(stats["payload_bytes"]),
                "parameter_count": int(param_count),
                "decode_sec": decode_sec, "encode_sec": enc_sec,
                "val": compact_metrics(val_m),
                "test": compact_metrics(m_test),
                "target_passed_val": bool(val_m["surface_rms"] <= TARGET_RMS and val_m["surface_max"] <= TARGET_MAX),
                "target_passed_test": bool(m_test["target_passed"]),
            }
            candidates.append(base_row)
            # Add two-part residual description
            try:
                comp = mw.build_composite_residual(shape, codec, fn, residual_n=12, residual_bits=6)
                cm_val = metrics_eval.evaluate_field_fn(comp["codec"].field, sp, part="val", full=False, timing=False)
                cm_test = ctx.eval_codec(shape, comp["codec"], full=True, timing=True)
                cres = comp["codec"].serialize()
                rrow = {
                    "shape": shape, "candidate": key + "+residual12_b6", "residual": True,
                    "base_candidate": key, "family": "mdl_composite", "variant": comp["codec"].variant,
                    "complete_zlib_bytes": int(cres["zlib_bytes"]),
                    "complete_raw_bytes": int(cres["raw_bytes"]),
                    "payload_bytes": int(cres["payload_bytes"]),
                    "base_zlib_bytes": int(stats["zlib_bytes"]),
                    "residual_zlib_bytes": int(comp["residual_serialized"]["zlib_bytes"]),
                    "parameter_count": int(param_count + 12 ** 3),
                    "decode_sec": comp["codec"].decode_sec, "encode_sec": comp["encode_sec"],
                    "val": compact_metrics(cm_val), "test": compact_metrics(cm_test),
                    "target_passed_val": bool(cm_val["surface_rms"] <= TARGET_RMS and cm_val["surface_max"] <= TARGET_MAX),
                    "target_passed_test": bool(cm_test["target_passed"]),
                }
                candidates.append(rrow)
            except Exception as exc:
                candidates.append({"shape": shape, "candidate": key + "+residual12_b6", "error": f"{type(exc).__name__}: {exc}"})
        # selection rules
        valid = [c for c in candidates if "error" not in c]
        feats = [c for c in valid if c["target_passed_val"]]
        def pick_error(desc):
            return min(desc, key=lambda c: (c["val"]["surface_rms"], c["complete_zlib_bytes"], c["candidate"]))
        def pick_param(desc):
            return min(desc, key=lambda c: (c["parameter_count"], c["val"]["surface_rms"], c["candidate"]))
        def pick_bytes(desc):
            if feats:
                return min(feats, key=lambda c: (c["complete_zlib_bytes"], c["val"]["surface_rms"], c["candidate"]))
            return min(valid, key=lambda c: (c["val"]["surface_rms"], c["complete_zlib_bytes"], c["candidate"]))
        # MDL rate-distortion beta sweep and decoder-aware selection
        betas = [0.0, 1e3, 1e4, 5e4, 2e5, 1e6]
        rd_best = {}
        for beta in betas:
            sel = min(valid, key=lambda c: (c["complete_zlib_bytes"] + beta * c["val"]["surface_rms"], c["complete_zlib_bytes"], c["candidate"]))
            rd_best[str(beta)] = {"candidate": sel["candidate"], "zlib_bytes": sel["complete_zlib_bytes"],
                                  "val_rms": sel["val"]["surface_rms"], "test_rms": sel["test"]["surface_rms"],
                                  "test_zlib_bytes": sel["complete_zlib_bytes"], "target_passed_test": sel["target_passed_test"]}
        # decoder-aware: bytes + 16 bytes-equivalent per parameter proxy;
        # constrained to validation-feasible descriptions where available.
        dec_pool = feats if feats else valid
        dec_sel = min(dec_pool, key=lambda c: (c["complete_zlib_bytes"] + 16.0 * c["parameter_count"] + 1e5 * (c["decode_sec"] or 0.0),
                                               c["val"]["surface_rms"], c["candidate"]))
        # model-only candidates ablation
        base_only = [c for c in valid if not c["residual"]]
        feats_base = [c for c in base_only if c["target_passed_val"]]
        mdl_base = min(feats_base, key=lambda c: (c["complete_zlib_bytes"], c["val"]["surface_rms"], c["candidate"])) if feats_base else min(base_only, key=lambda c: c["val"]["surface_rms"])
        selections = {
            "error_only": pick_error(valid),
            "parameter_count": pick_param(valid),
            "mdl_bytes_target": pick_bytes(valid),
            "mdl_decoder_aware": dec_sel,
            "mdl_model_only_ablation": mdl_base,
        }
        # fixed beta chosen from sweep (mid lambda 1e4) for headline
        fixed_beta = 1e4
        selections["mdl_rate_distortion_beta1e4"] = min(valid, key=lambda c: (c["complete_zlib_bytes"] + fixed_beta * c["val"]["surface_rms"], c["complete_zlib_bytes"]))
        rd_pool = feats if feats else valid
        selections["mdl_rate_distortion_constrained_beta1e4"] = min(rd_pool, key=lambda c: (c["complete_zlib_bytes"] + fixed_beta * c["val"]["surface_rms"], c["complete_zlib_bytes"]))
        sel_rec = {"shape": shape, "candidates": candidates,
                   "candidate_count": len(valid), "val_feasible_count": len(feats),
                   "beta_sweep": rd_best,
                   "selections": {k: {"candidate": v["candidate"], "complete_zlib_bytes": v["complete_zlib_bytes"],
                                      "complete_raw_bytes": v["complete_raw_bytes"],
                                      "val": v["val"], "test": v["test"],
                                      "target_passed_val": v["target_passed_val"],
                                      "target_passed_test": v["target_passed_test"],
                                      "decode_sec": v["decode_sec"]}
                                  for k, v in selections.items()}}
        selection_rows.append(sel_rec)
        rows.extend(candidates)
        ctx.add_measurements([r for r in candidates if "error" not in r and "method" in r])
        # also register baseline rows in measurement log under candidate names for estimator
        ctx.add_measurements([{"shape": shape, "method": "mdl_" + c["candidate"],
                               "complete_zlib_bytes": c["complete_zlib_bytes"],
                               "complete_raw_bytes": c["complete_raw_bytes"],
                               "metrics": {"surface_rms": c["test"]["surface_rms"],
                                           "surface_max": c["test"]["surface_max"],
                                           "target_passed": c["target_passed_test"]}}
                              for c in valid])
        log(f"  [E2] {shape:22s} feasible={len(feats)}/{len(valid)} "
            f"mdl={selections['mdl_bytes_target']['candidate']} z={selections['mdl_bytes_target']['complete_zlib_bytes']} "
            f"rms={selections['mdl_bytes_target']['test']['surface_rms']:.4f} err_only={selections['error_only']['candidate']}")
    # summary
    rule_stats = {}
    for rule in ("error_only", "parameter_count", "mdl_bytes_target", "mdl_decoder_aware",
                 "mdl_model_only_ablation", "mdl_rate_distortion_beta1e4",
                 "mdl_rate_distortion_constrained_beta1e4"):
        rs = [s["selections"][rule] for s in selection_rows]
        rule_stats[rule] = {
            "mean_zlib_bytes": float(np.mean([r["complete_zlib_bytes"] for r in rs])),
            "median_zlib_bytes": float(np.median([r["complete_zlib_bytes"] for r in rs])),
            "mean_test_rms": float(np.mean([r["test"]["surface_rms"] for r in rs])),
            "mean_test_max": float(np.mean([r["test"]["surface_max"] for r in rs])),
            "test_target_pass_count": int(sum(1 for r in rs if r["target_passed_test"])),
            "val_target_pass_count": int(sum(1 for r in rs if r["target_passed_val"])),
            "mean_decode_sec": float(np.mean([r["decode_sec"] for r in rs if r["decode_sec"] is not None])),
            "selected_candidates": {c: sum(1 for r in rs if r["candidate"] == c) for c in sorted({r["candidate"] for r in rs})},
        }
    summary = {"rules": rule_stats,
               "mdl_saves_bytes_vs_error_only": float(rule_stats["error_only"]["mean_zlib_bytes"] - rule_stats["mdl_bytes_target"]["mean_zlib_bytes"]),
               "mdl_rms_delta_vs_error_only": float(rule_stats["mdl_bytes_target"]["mean_test_rms"] - rule_stats["error_only"]["mean_test_rms"]),
               "mdl_saves_bytes_vs_parameter_count": float(rule_stats["parameter_count"]["mean_zlib_bytes"] - rule_stats["mdl_bytes_target"]["mean_zlib_bytes"]),
               "residual_ablation_bytes": float(rule_stats["mdl_model_only_ablation"]["mean_zlib_bytes"] - rule_stats["mdl_bytes_target"]["mean_zlib_bytes"]),
               "note": "All selection rules use validation splits only; test metrics are reported afterwards. Residual description adds quantized residual grid bytes and decoder work; complete zlib bytes include headers."}
    return {"id": "E2", "title": "MDL-based representation selection",
            "protocol": "Eight representation candidates (two quantized grid rates, USIR grid, polynomial, RBF, two local Taylor resolutions, structural program) with optional class-two-part quantized residual corrections (12^3 residual grid, 6 bits). Validation-only description selection compared across error-only, parameter-count, complete-byte constrained MDL, decoder-aware MDL and beta-sweep rate-distortion MDL. All complete serialized container bytes include model, residual, metadata and headers.",
            "rows": rows, "selection_rows": selection_rows, "summary": summary}


# ===========================================================================
# E3: Entropy-aware structural compression
# ===========================================================================
def _apply_byte_entropy(payload: bytes, kind: str) -> Tuple[bytes, Any]:
    syms = list(payload)
    if kind == "raw":
        return payload, lambda b: bytes(b)
    if kind == "zlib":
        z = __import__("zlib").compress(payload, 6)
        return z, lambda b: __import__("zlib").decompress(b)
    if kind == "huffman":
        enc = ent.huffman_encode(syms)
        return enc["data"], ent.huffman_decode
    if kind == "arithmetic":
        enc = ent.arithmetic_encode(syms)
        return enc["data"], ent.arithmetic_decode
    raise ValueError(kind)


def experiment_entropy_structural(ctx: BenchContext, log=print) -> Dict[str, Any]:
    log("[E3] entropy-aware structural compression and repetition dictionaries")
    rows = []
    for shape in ctx.shape_names:
        sp = ctx.split[shape]
        # (a) structural program bytecode entropy coding
        struct_rec = baseline_record(ctx, shape, next(s for s in BASELINE_SPECS if s[0] == "structural_program_p2"))
        adapter = struct_rec["adapter"]
        payload = adapter.serialize_payload()
        method_rows = {}
        for kind in ("raw", "zlib", "huffman", "arithmetic"):
            t0 = time.perf_counter()
            comp_bytes, decoder = _apply_byte_entropy(payload, kind)
            raw = itc.make_container(shape, "entropy_structural", f"structural_payload_{kind}",
                                     {"source_family": "structural_program", "payload_coder": kind,
                                      "source_payload_bytes": len(payload)}, comp_bytes)
            td = time.perf_counter()
            h, p = itc.parse_container(raw)
            dec_payload = decoder(p)
            if bytes(dec_payload) != payload:
                raise RuntimeError(f"structural byte entropy roundtrip failed {kind}")
            decode_sec = time.perf_counter() - td
            stats = itc.container_stats(raw)
            # original structural program geometry metrics are independent of byte coding
            m = struct_rec["metrics"]
            row = row_from_codec(shape, f"structural_payload_{kind}", struct_rec["codec"], stats, m,
                                 config={"payload_coder": kind}, decode_sec=decode_sec,
                                 encode_sec=time.perf_counter() - t0,
                                 extra={"payload_only_bytes": len(comp_bytes),
                                        "source_payload_bytes": len(payload),
                                        "roundtrip_exact": True,
                                        "compression_ratio_payload": len(payload) / max(len(comp_bytes), 1)})
            row["method"] = f"structural_payload_{kind}"
            rows.append(row); method_rows[kind] = row
        # (b) repeated-block dictionary on quantized global grid
        ind, ind_stats, ind_enc = itc.wrap_grid_codec(shape, ctx.grid_n, 8, fn=sp["_fn"],
                                                      predictor="none", entropy="huffman")
        ind_m = ctx.eval_codec(shape, ind, full=True, timing=True)
        r_ind = row_from_codec(shape, "grid_q8_huffman_independent", ind, ind_stats, ind_m,
                               config={"N": ctx.grid_n, "bits": 8, "entropy": "huffman"})
        rows.append(r_ind)
        for entropy_kind in ("huffman", "arithmetic"):
            dict_codec, dict_stats, dict_enc = itc.wrap_dictionary_codec(shape, sp["_fn"], N=ctx.grid_n,
                                                                         bits=8, block=4, entropy=entropy_kind)
            d_m = ctx.eval_codec(shape, dict_codec, full=True, timing=True)
            r_dict = row_from_codec(shape, f"grid_q8_dictionary_{entropy_kind}", dict_codec, dict_stats, d_m,
                                    config={"N": ctx.grid_n, "bits": 8, "block": 4, "entropy": entropy_kind},
                                    extra={"dictionary_size": dict_enc["dictionary_size"],
                                           "block_count": dict_enc["block_count"],
                                           "reuse_fraction": dict_enc["reuse_fraction"],
                                           "dictionary_zlib_bytes": dict_enc["dictionary_zlib_bytes"],
                                           "index_table_bytes": dict_enc["index_table_bytes"],
                                           "index_bitstream_bytes": dict_enc["index_bitstream_bytes"],
                                           "dictionary_codes": dict_enc["codes"]})
            if entropy_kind == "huffman":
                r_dict["bytes_saved_vs_independent"] = r_ind["complete_zlib_bytes"] - r_dict["complete_zlib_bytes"]
                r_dict["rms_delta_vs_independent"] = d_m["surface_rms"] - ind_m["surface_rms"]
            rows.append(r_dict)
        ctx.add_measurements([r for r in rows if r["shape"] == shape])
        sr = [r for r in rows if r["shape"] == shape and r["method"].startswith("structural_payload")]
        log(f"  [E3] {shape:22s} structural payload raw={len(payload)}B "
            + " ".join(f"{r['method'].split('_')[-1]}:{r['complete_zlib_bytes']}B" for r in sr)
            + f" dict_huff={next(r['complete_zlib_bytes'] for r in rows if r['shape']==shape and r['method']=='grid_q8_dictionary_huffman')}B "
              f"reuse={next(r['reuse_fraction'] for r in rows if r['shape']==shape and r['method']=='grid_q8_dictionary_huffman'):.3f}")
    # summary
    methods = sorted({r["method"] for r in rows})
    method_summary = {}
    for mname in methods:
        rs = [r for r in rows if r["method"] == mname]
        method_summary[mname] = {
            "mean_complete_zlib_bytes": float(np.mean([r["complete_zlib_bytes"] for r in rs])),
            "mean_complete_raw_bytes": float(np.mean([r["complete_raw_bytes"] for r in rs])),
            "mean_surface_rms": float(np.mean([r["metrics"]["surface_rms"] for r in rs])),
            "mean_decode_sec": float(np.mean([r["decode_sec"] for r in rs if r["decode_sec"] is not None])),
            "mean_payload_only_bytes": float(np.mean([r.get("payload_only_bytes", r["payload_bytes"]) for r in rs])),
        }
    struct_raw = method_summary["structural_payload_raw"]["mean_complete_zlib_bytes"]
    struct_zlib = method_summary["structural_payload_zlib"]["mean_complete_zlib_bytes"]
    struct_huff = method_summary["structural_payload_huffman"]["mean_complete_zlib_bytes"]
    ind_b = method_summary["grid_q8_huffman_independent"]["mean_complete_zlib_bytes"]
    dict_h = method_summary["grid_q8_dictionary_huffman"]["mean_complete_zlib_bytes"]
    dict_a = method_summary["grid_q8_dictionary_arithmetic"]["mean_complete_zlib_bytes"]
    reuse_vals = [r["reuse_fraction"] for r in rows if r["method"] == "grid_q8_dictionary_huffman"]
    dict_save = [r.get("bytes_saved_vs_independent", 0) for r in rows if r["method"] == "grid_q8_dictionary_huffman"]
    summary = {
        "methods": method_summary,
        "structural_payload_raw_bytes_mean": struct_raw,
        "structural_payload_zlib_bytes_mean": struct_zlib,
        "structural_payload_huffman_bytes_mean": struct_huff,
        "structural_payload_huffman_saving_vs_raw_container": struct_raw - struct_huff,
        "grid_dictionary_huffman_bytes_mean": dict_h,
        "grid_dictionary_arithmetic_bytes_mean": dict_a,
        "grid_independent_huffman_bytes_mean": ind_b,
        "dictionary_saving_vs_independent_mean": ind_b - dict_h,
        "dictionary_saving_vs_independent_min": float(np.min(dict_save)),
        "dictionary_saving_vs_independent_max": float(np.max(dict_save)),
        "dictionary_reuse_fraction_mean": float(np.mean(reuse_vals)),
        "dictionary_reuse_fraction_max": float(np.max(reuse_vals)),
        "note": "Structural bytecode payloads are small; ITG1 headers and entropy tables can dominate changes. Dictionary coding only wins where repeated blocks actually occur; all overheads are included."
    }
    return {"id": "E3", "title": "Entropy-aware structural compression and repeated-block dictionaries",
            "protocol": "Existing structural program raw serialized payloads coded with raw, zlib, canonical Huffman and static arithmetic byte coders inside identical ITG1 containers (roundtrip verified); repeated 4x4x4 quantized grid blocks encoded with a shared dictionary plus Huffman/arithmetic index maps and per-block metadata on all 14 shapes. Complete serialized bytes include headers, dictionaries, tables and metadata.",
            "rows": rows, "summary": summary}


# ===========================================================================
# E4: Conditional spatial coding
# ===========================================================================
def _spatial_context_stats(grid: np.ndarray, predictor: str) -> Dict[str, Any]:
    q = itc.quantize_uniform(grid, 8)["q"]
    res, _ = itc.predictor_transform(q, 0, predictor)
    zig = itc._zigzag(res)
    # context: 4-bin bucket from previous residual symbol in grid scan order
    flat = zig.reshape(-1).astype(np.int64)
    ctx = [0] * len(flat)
    prev = 0
    for i in range(len(flat)):
        ctx[i] = min(3, int(prev).bit_length() // 2)
        prev = int(flat[i])
    ce = ent.conditional_entropy(flat, ctx)
    h0 = ent.shannon_entropy(flat)
    mm = ent.miller_madow_entropy(flat)
    cs = ent.chao_shen_entropy(flat)
    # q-order1 entropy
    qflat = q.reshape(-1).astype(np.int64)
    o1 = ent.order1_entropy_rate(qflat)
    return {"predictor": predictor, "H0_bits_per_symbol": h0["entropy_bits_per_symbol"],
            "H0_total_bits": h0["entropy_bits"], "miller_madow_bits_per_symbol": mm["miller_madow_bits_per_symbol"],
            "chao_shen_bits_per_symbol": cs["chao_shen_bits_per_symbol"],
            "H_cond_bits_per_symbol": ce["conditional_bits_per_symbol"],
            "H_cond_total_bits": ce["H_X_given_C_bits"],
            "mutual_information_bits": ce["MI_bits"],
            "predictability_fraction_context": ce["predictability_fraction"],
            "order1_H_bits": o1["H_order1_bits"], "order1_MI_bits": o1["mutual_information_bits"],
            "zero_fraction": float(np.mean(res == 0)),
            "alphabet_size": len(np.unique(flat))}


def experiment_conditional_spatial(ctx: BenchContext, log=print) -> Dict[str, Any]:
    log("[E4] conditional spatial coding and entropy estimators")
    rows = []; entropy_rows = []
    for shape in ctx.shape_names:
        sp = ctx.split[shape]
        g = ctx.grid(shape)
        for pred in ("none", "delta_x", "delta_linear"):
            entropy_rows.append({"shape": shape, **_spatial_context_stats(g, pred)})
        configs = []
        for pred in ("none", "delta_x", "delta_linear"):
            for ent_name in ("zlib", "huffman", "arithmetic", "context_huffman"):
                configs.append((pred, ent_name))
        for pred, ent_name in configs:
            try:
                codec, stats, enc = itc.wrap_grid_codec(shape, ctx.grid_n, 8, fn=sp["_fn"],
                                                        predictor=pred, entropy=ent_name,
                                                        scale_mode="global")
                m = ctx.eval_codec(shape, codec, full=True, timing=True)
                r = row_from_codec(shape, f"q8_{pred}_{ent_name}", codec, stats, m,
                                   config={"N": ctx.grid_n, "bits": 8, "predictor": pred,
                                           "entropy": ent_name, "scale_mode": "global"},
                                   extra={"codes": enc["codes"],
                                          "quantized_entropy_bits": enc["quantized_entropy_bits"],
                                          "encoded_symbols": enc["n_symbols"]})
                rows.append(r)
            except Exception as exc:
                rows.append({"shape": shape, "method": f"q8_{pred}_{ent_name}",
                             "error": f"{type(exc).__name__}: {exc}"})
        ctx.add_measurements([r for r in rows if r["shape"] == shape and "error" not in r])
        log(f"  [E4] {shape:22s} " + " ".join(
            f"{r['method'].replace('q8_','')}:{r['complete_zlib_bytes']}B" for r in rows
            if r["shape"] == shape and "error" not in r and r["method"] in
            ("q8_none_huffman", "q8_none_context_huffman", "q8_delta_linear_huffman", "q8_delta_linear_context_huffman", "q8_delta_linear_zlib")))
    ok = [r for r in rows if "error" not in r]
    method_summary = {}
    for mname in sorted({r["method"] for r in ok}):
        rs = [r for r in ok if r["method"] == mname]
        method_summary[mname] = {
            "mean_complete_zlib_bytes": float(np.mean([r["complete_zlib_bytes"] for r in rs])),
            "mean_complete_raw_bytes": float(np.mean([r["complete_raw_bytes"] for r in rs])),
            "mean_surface_rms": float(np.mean([r["metrics"]["surface_rms"] for r in rs])),
            "mean_decode_sec": float(np.mean([r["decode_sec"] for r in rs if r["decode_sec"] is not None])),
            "mean_sign_mismatch": float(np.mean([r["metrics"]["sign_mismatch_fraction"] for r in rs])),
            "topology_exact_fraction": float(np.mean([1.0 if r["metrics"]["topology_exact"] else 0.0 for r in rs])),
        }
    # savings from context conditioning for matching predictor/entropy families
    context_savings = {}
    for pred in ("none", "delta_x", "delta_linear"):
        a = method_summary[f"q8_{pred}_huffman"]["mean_complete_zlib_bytes"]
        b = method_summary[f"q8_{pred}_context_huffman"]["mean_complete_zlib_bytes"]
        context_savings[pred] = {"huffman_bytes": a, "context_huffman_bytes": b,
                                 "saving_bytes": a - b, "saving_fraction": (a - b) / max(a, 1.0)}
    pred_savings = {}
    for ent_name in ("zlib", "huffman", "arithmetic", "context_huffman"):
        a = method_summary[f"q8_none_{ent_name}"]["mean_complete_zlib_bytes"]
        b = method_summary[f"q8_delta_linear_{ent_name}"]["mean_complete_zlib_bytes"]
        pred_savings[ent_name] = {"none_bytes": a, "delta_linear_bytes": b,
                                  "saving_bytes": a - b, "saving_fraction": (a - b) / max(a, 1.0)}
    summary = {
        "methods": method_summary,
        "context_conditioning_savings": context_savings,
        "spatial_prediction_savings": pred_savings,
        "best_method_by_mean_bytes": min(method_summary, key=lambda k: method_summary[k]["mean_complete_zlib_bytes"]),
        "entropy_mean": {
            "H0_bits_per_symbol": float(np.mean([e["H0_bits_per_symbol"] for e in entropy_rows if e["predictor"] == "none"])),
            "H_cond_bits_per_symbol": float(np.mean([e["H_cond_bits_per_symbol"] for e in entropy_rows if e["predictor"] == "delta_linear"])),
            "predictability_fraction_context_delta_linear": float(np.mean([e["predictability_fraction_context"] for e in entropy_rows if e["predictor"] == "delta_linear"])),
        },
        "note": "Conditional spatial coding is evaluated with actual Huffman streams per context including table and stream overhead; entropy estimates use plug-in/Miller-Madow/Chao-Shen and conditional entropies on identical quantized symbols."
    }
    return {"id": "E4", "title": "Conditional spatial coding and entropy estimation",
            "protocol": "8-bit global trilinear grid fields encoded with predictors none/delta_x/delta_linear and zlib, canonical Huffman, static arithmetic or context-conditioned Huffman (contexts from previous residual symbol in spatial scan order); actual byte sizes include tables/metadata and decode time is measured. Plug-in, Miller-Madow, Chao-Shen, order-1 and conditional entropy/mutual information estimates are computed for each shape.",
            "rows": rows, "entropy_estimates": entropy_rows, "summary": summary}


# ===========================================================================
# E5: Adaptive quantization
# ===========================================================================
def experiment_adaptive_quantization(ctx: BenchContext, log=print) -> Dict[str, Any]:
    log("[E5] adaptive quantization and precision allocation")
    rows = []
    opts = [2, 4, 6, 8, 10]
    for shape in ctx.shape_names:
        sp = ctx.split[shape]; fn = sp["_fn"]; g = ctx.grid(shape)
        imp = ctx.imp(shape)
        configs = []
        for bits in (4, 6, 8):
            bm = al.uniform_bits_map(ctx.grid_n // 4, bits)
            configs.append((f"bitpack_uniform_b{bits}", "bitpacked", {"bits_map": bm, "bits": bits, "mode": "uniform"}))
        for bits in (6, 8):
            configs.append((f"block_affine_zlib_b{bits}", "block_affine", {"bits": bits}))
        for target in (4.0, 5.0, 6.0):
            configs.append((f"feature_bits_mean{target:.0f}", "bitpacked",
                            {"bits_map": al.feature_bits_map(imp["weights"], opts, target), "bits": target, "mode": "feature"}))
            configs.append((f"sensitivity_bits_mean{target:.0f}", "bitpacked",
                            {"bits_map": al.greedy_sensitivity_bits(imp["weights"], imp["ranges"], opts, target),
                             "bits": target, "mode": "sensitivity"}))
        # error-budget allocation targeting estimated error of uniform 6-bit
        curve = al.quant_error_curve(imp["ranges"], imp["weights"], opts)  # options x blocks
        err6 = curve[opts.index(6)]
        target_mse = float(np.mean(err6))
        eb_bm = al.error_budget_bits(imp["weights"], imp["ranges"], opts, target_mse)
        configs.append((f"error_budget_target_mean", "bitpacked",
                        {"bits_map": eb_bm, "bits": float(np.mean(eb_bm)), "mode": "error_budget"}))
        for label, kind, cfg in configs:
            try:
                if kind == "bitpacked":
                    codec, stats, enc = itc.wrap_bitpacked_codec(shape, ctx.grid_n, cfg["bits_map"], fn=fn, block=4)
                    m = ctx.eval_codec(shape, codec, full=True, timing=True)
                    mean_bits = float(np.mean(cfg["bits_map"]))
                    hist = {int(k): int(v) for k, v in zip(*np.unique(cfg["bits_map"], return_counts=True))}
                    r = row_from_codec(shape, f"adaptive_{label}", codec, stats, m,
                                       config={"N": ctx.grid_n, "block": 4, "bits_map_mean": mean_bits,
                                               "bits_map_min": int(np.min(cfg["bits_map"])),
                                               "bits_map_max": int(np.max(cfg["bits_map"])),
                                               "allocation": cfg["mode"]},
                                       extra={"bits_map_histogram": hist,
                                              "packed_bytes": enc["packed_bytes"],
                                              "metadata_bytes": enc["metadata_bytes"],
                                              "quant_error_rms": enc["quant_error_rms"],
                                              "quant_error_max": enc["quant_error_max"],
                                              "mean_bits": mean_bits})
                else:
                    codec, stats, enc = itc.wrap_grid_codec(shape, ctx.grid_n, cfg["bits"], fn=fn,
                                                            predictor="none", entropy="zlib", scale_mode="block")
                    m = ctx.eval_codec(shape, codec, full=True, timing=True)
                    r = row_from_codec(shape, f"adaptive_{label}", codec, stats, m,
                                       config={"N": ctx.grid_n, "block": 4, "bits": cfg["bits"],
                                               "allocation": "block_affine_zlib"},
                                       extra={"mean_bits": float(cfg["bits"]),
                                              "metadata_bytes": stats["payload_bytes"]})
                rows.append(r)
            except Exception as exc:
                rows.append({"shape": shape, "method": f"adaptive_{label}", "error": f"{type(exc).__name__}: {exc}"})
        ctx.add_measurements([r for r in rows if r["shape"] == shape and "error" not in r])
        log(f"  [E5] {shape:22s} " + " ".join(
            f"{r['method'].replace('adaptive_','')}:{r['complete_zlib_bytes']}B/{r['metrics']['surface_rms']:.4f}"
            for r in rows if r["shape"] == shape and "error" not in r and
            r["method"] in ("adaptive_bitpack_uniform_b6", "adaptive_feature_bits_mean6",
                            "adaptive_sensitivity_bits_mean6")))
    ok = [r for r in rows if "error" not in r]
    method_summary = {}
    for mname in sorted({r["method"] for r in ok}):
        rs = [r for r in ok if r["method"] == mname]
        method_summary[mname] = {
            "mean_complete_zlib_bytes": float(np.mean([r["complete_zlib_bytes"] for r in rs])),
            "mean_complete_raw_bytes": float(np.mean([r["complete_raw_bytes"] for r in rs])),
            "mean_surface_rms": float(np.mean([r["metrics"]["surface_rms"] for r in rs])),
            "mean_surface_max": float(np.mean([r["metrics"]["surface_max"] for r in rs])),
            "mean_sign_mismatch": float(np.mean([r["metrics"]["sign_mismatch_fraction"] for r in rs])),
            "mean_normal_deg": float(np.mean([r["metrics"]["normal_mean_deg"] for r in rs])),
            "topology_exact_fraction": float(np.mean([1.0 if r["metrics"]["topology_exact"] else 0.0 for r in rs])),
            "mean_thin_recall": float(np.mean([r["metrics"]["thin_feature_recall"] for r in rs if r["metrics"]["thin_feature_recall"] is not None])),
            "mean_mean_bits": float(np.mean([r.get("mean_bits", 0.0) for r in rs])),
            "mean_decode_sec": float(np.mean([r["decode_sec"] for r in rs if r["decode_sec"] is not None])),
        }
    # compare adaptive at matching mean bits
    comparisons = {}
    for target in (4.0, 5.0, 6.0):
        pairs = [
            (f"bitpack_uniform_b{int(target)}" if target in (4.0, 6.0) else None,
             f"feature_bits_mean{int(target)}"), (None, f"sensitivity_bits_mean{int(target)}")]
        comp = {"feature": method_summary[f"adaptive_feature_bits_mean{int(target)}"],
                "sensitivity": method_summary[f"adaptive_sensitivity_bits_mean{int(target)}"]}
        if f"adaptive_bitpack_uniform_b{int(target)}" in method_summary:
            comp["uniform"] = method_summary[f"adaptive_bitpack_uniform_b{int(target)}"]
        comparisons[f"mean{int(target)}"] = comp
    summary = {"methods": method_summary,
               "matching_bit_comparisons": comparisons,
               "note": "Bit-packed adaptive codecs use exact per-block bit packing and compressed global affine metadata; block-affine zlib stores per-block min/max metadata and is a separate legacy-style baseline."}
    return {"id": "E5", "title": "Adaptive quantization and precision allocation",
            "protocol": "24^3 grid fields quantized with uniform per-block bit packing (4/6/8 bits), block-affine quantized coefficients + zlib, curvature/surface-density feature allocation, greedy sensitivity allocation and error-budget allocation at matched mean bit depths; complete ITG1 bytes include bit-packed data and compressed bit-depth/min/max metadata; full geometric metrics measured on test splits.",
            "rows": rows, "summary": summary}


# ===========================================================================
# E6: Sensitivity-driven bit allocation and quantization sensitivity
# ===========================================================================
def _spearman(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if len(x) < 3:
        return None
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def experiment_sensitivity_allocation(ctx: BenchContext, log=print) -> Dict[str, Any]:
    log("[E6] sensitivity-driven bit allocation and parameter sensitivity")
    rows = []; sensitivity_rows = []; param_sensitivity = []
    opts = [2, 4, 6, 8, 10]
    for shape in ctx.shape_names:
        sp = ctx.split[shape]; fn = sp["_fn"]; g = ctx.grid(shape); imp = ctx.imp(shape)
        # actual block perturbation sensitivity on validation surface points
        P_val = np.asarray(sp["val"]["surface_P"], dtype=np.float64)
        basis_vals = itc.trilinear_eval(g, P_val)
        rng = np.random.default_rng(12345)
        nb = ctx.grid_n // 4
        all_blocks = [(bi, bj, bk) for bi in range(nb) for bj in range(nb) for bk in range(nb)]
        # stratified sample by weight to cover sensitive and insensitive blocks
        ws = imp["weights"]
        order = np.argsort(ws.reshape(-1))
        sample_idx = np.unique(np.linspace(0, len(order) - 1, min(40, len(order))).astype(int))
        actual = []; proxy = []
        for fi in sample_idx:
            bi, bj, bk = all_blocks[int(fi)]
            b = 4; levels = (1 << b) - 1
            step = imp["ranges"][bi, bj, bk] / max(levels, 1)
            gg = g.copy()
            sl = (slice(bi * 4, (bi + 1) * 4), slice(bj * 4, (bj + 1) * 4), slice(bk * 4, (bk + 1) * 4))
            gg[sl] += step * 0.5
            delta = itc.trilinear_eval(gg, P_val) - basis_vals
            actual.append(float(np.sqrt(np.mean(delta ** 2))))
            proxy.append(float(imp["weights"][bi, bj, bk] * step * step))
        actual_a = np.asarray(actual); proxy_a = np.asarray(proxy)
        if np.std(actual_a) > 1e-15 and np.std(proxy_a) > 1e-15:
            pear = float(np.corrcoef(actual_a, proxy_a)[0, 1])
        else:
            pear = None
        sensitivity_rows.append({"shape": shape, "sampled_blocks": len(sample_idx),
                                 "pearson_actual_vs_proxy": pear,
                                 "spearman_actual_vs_proxy": _spearman(actual_a, proxy_a),
                                 "mean_actual_delta_rms": float(np.mean(actual_a)),
                                 "proxy_summary": imp["importance_summary"]})
        # parameter sensitivity: q coefficient LSB vs global scale precision
        qn = itc.quantize_uniform(g, 6)
        dec = qn["decoded"]
        m_base = metrics_eval.evaluate_field_fn(lambda Q: itc.trilinear_eval(dec, Q), sp, full=False, timing=False)
        q_shifts = {}
        for delta_q in (0.5, 1.0):
            q2 = np.clip(qn["q"].astype(np.float64) + delta_q, 0, qn["levels"])
            d2 = qn["min"] + q2 / qn["levels"] * (qn["max"] - qn["min"])
            mm = metrics_eval.evaluate_field_fn(lambda Q, d2=d2: itc.trilinear_eval(d2, Q), sp, full=False, timing=False)
            q_shifts[f"q_offset_{delta_q}lsb"] = {"surface_rms": mm["surface_rms"],
                                                  "rms_delta_vs_base": mm["surface_rms"] - m_base["surface_rms"]}
        scale_prec = {}
        for pbits in (16, 12, 8):
            rng_field = qn["max"] - qn["min"]
            step = rng_field / qn["levels"]
            qstep = max(1e-12, round(step / (rng_field * (2 ** (-pbits)))) * (rng_field * (2 ** (-pbits))) if False else step)
            # quantize field scale to pbits fractional magnitude relative to range:
            quantum = rng_field * (2.0 ** (-pbits))
            step_q = max(quantum, round(step / quantum) * quantum)
            d3 = qn["min"] + qn["q"].astype(np.float64) * step_q
            mm = metrics_eval.evaluate_field_fn(lambda Q, d3=d3: itc.trilinear_eval(d3, Q), sp, full=False, timing=False)
            scale_prec[f"scale_bits_{pbits}"] = {"surface_rms": mm["surface_rms"],
                                                 "rms_delta_vs_base": mm["surface_rms"] - m_base["surface_rms"],
                                                 "step": step_q}
        param_sensitivity.append({"shape": shape, "base_bits": 6, "base_surface_rms": m_base["surface_rms"],
                                  "coefficient_sensitivity": q_shifts, "scale_sensitivity": scale_prec})
        # allocation sweep
        for target in (4.0, 5.0, 6.0, 7.0):
            methods = {
                "uniform": al.uniform_bits_map(nb, int(target)) if float(target).is_integer() else None,
                "feature": al.feature_bits_map(imp["weights"], opts, target),
                "sensitivity": al.greedy_sensitivity_bits(imp["weights"], imp["ranges"], opts, target),
            }
            if 4.0 <= target <= 7.0:
                curve = al.quant_error_curve(imp["ranges"], imp["weights"], opts)
                # error target interpolated from option nearest target
                nearest = opts[min(range(len(opts)), key=lambda i: abs(opts[i] - target))]
                tgt_mse = float(np.mean(curve[opts.index(nearest)])) * (0.5 if target < nearest else 1.0)
                methods["error_budget"] = al.error_budget_bits(imp["weights"], imp["ranges"], opts, tgt_mse)
            for mname, bm in methods.items():
                if bm is None:
                    continue
                codec, stats, enc = itc.wrap_bitpacked_codec(shape, ctx.grid_n, bm, fn=fn, block=4)
                m = ctx.eval_codec(shape, codec, full=True, timing=True)
                hist = {int(k): int(v) for k, v in zip(*np.unique(bm, return_counts=True))}
                rows.append(row_from_codec(shape, f"sensalloc_{mname}_mean{target:.0f}", codec, stats, m,
                                           config={"target_mean_bits": target, "allocation": mname, "block": 4},
                                           extra={"mean_bits": float(np.mean(bm)),
                                                  "bits_map_histogram": hist,
                                                  "packed_bytes": enc["packed_bytes"],
                                                  "metadata_bytes": enc["metadata_bytes"],
                                                  "quant_error_rms": enc["quant_error_rms"]}))
        ctx.add_measurements([r for r in rows if r["shape"] == shape])
        log(f"  [E6] {shape:22s} sensitivity corr={pear if pear is None else round(pear,3)} "
            + " ".join(f"{r['method'].split('_',1)[1]}:{r['complete_zlib_bytes']}B/{r['metrics']['surface_rms']:.4f}"
                       for r in rows if r["shape"] == shape and r["method"].endswith("mean5")))
    method_summary = {}
    for mname in sorted({r["method"] for r in rows}):
        rs = [r for r in rows if r["method"] == mname]
        method_summary[mname] = {
            "mean_complete_zlib_bytes": float(np.mean([r["complete_zlib_bytes"] for r in rs])),
            "mean_surface_rms": float(np.mean([r["metrics"]["surface_rms"] for r in rs])),
            "mean_surface_max": float(np.mean([r["metrics"]["surface_max"] for r in rs])),
            "mean_sign_mismatch": float(np.mean([r["metrics"]["sign_mismatch_fraction"] for r in rs])),
            "topology_exact_fraction": float(np.mean([1.0 if r["metrics"]["topology_exact"] else 0.0 for r in rs])),
            "mean_mean_bits": float(np.mean([r["mean_bits"] for r in rs])),
            "mean_decode_sec": float(np.mean([r["decode_sec"] for r in rs if r["decode_sec"] is not None])),
        }
    by_target = {}
    for target in (4, 5, 6, 7):
        key = f"mean{target}"
        by_target[key] = {m.replace(f"_mean{target}", "").replace("sensalloc_", ""): method_summary[m]
                          for m in sorted(r["method"] for r in rows if r["method"].endswith(f"mean{target}"))}
    summary = {
        "methods": method_summary,
        "by_target": by_target,
        "sensitivity_correlation": {
            "mean_pearson": float(np.mean([r["pearson_actual_vs_proxy"] for r in sensitivity_rows if r["pearson_actual_vs_proxy"] is not None])),
            "mean_spearman": float(np.mean([r["spearman_actual_vs_proxy"] for r in sensitivity_rows if r["spearman_actual_vs_proxy"] is not None])),
            "per_shape": sensitivity_rows,
        },
        "parameter_sensitivity": param_sensitivity,
        "note": "Greedy sensitivity allocation uses only encoder-side importance weights and block ranges; no test data is used. Parameter sensitivity contrasts quantizing coefficient q values vs global scale precision."
    }
    return {"id": "E6", "title": "Sensitivity-driven bit allocation and parameter sensitivity",
            "protocol": "Block perturbation response on validation surface points correlates with the local importance proxy; coefficient LSB and scale-precision perturbations isolate parameter sensitivity; uniform/feature/sensitivity/error-budget allocation compared at mean bit budgets 4/5/6/7 with actual bit-packed bytes and full geometry metrics.",
            "rows": rows, "sensitivity_rows": sensitivity_rows, "parameter_sensitivity": param_sensitivity,
            "summary": summary}


# ===========================================================================
# E7: Predictive residual coding
# ===========================================================================
def _residual_stats(q: np.ndarray, predictor: str) -> Dict[str, Any]:
    res, maxabs = itc.predictor_transform(q, 0, predictor)
    flat = res.reshape(-1).astype(np.float64)
    nz = int(np.sum(flat != 0))
    if len(flat) > 1 and np.std(flat) > 1e-12:
        ac1 = float(np.corrcoef(flat[:-1], flat[1:])[0, 1])
    else:
        ac1 = None
    zig = itc._zigzag(res).reshape(-1).astype(np.int64)
    h0 = ent.shannon_entropy(zig)
    return {"predictor": predictor, "residual_zero_fraction": 1.0 - nz / max(len(flat), 1),
            "residual_mean_abs": float(np.mean(np.abs(flat))),
            "residual_max_abs": int(maxabs), "residual_lag1_autocorr": ac1,
            "residual_zigzag_entropy_bits_per_symbol": h0["entropy_bits_per_symbol"],
            "residual_zigzag_total_bits": h0["entropy_bits"]}


def experiment_predictive_residual(ctx: BenchContext, log=print) -> Dict[str, Any]:
    log("[E7] predictive residual coding and sparsity")
    rows = []; res_stats = []
    configs = []
    for pred in ("none", "delta_x", "delta_linear"):
        for ent_name in ("zlib", "huffman", "arithmetic", "context_huffman"):
            configs.append((pred, ent_name, 0))
    for pred in ("delta_y", "delta_z"):
        configs.append((pred, "zlib", 0))
    for thr in (1, 2, 3):
        configs.append(("delta_linear", "zlib", thr))
    configs.append(("delta_linear", "huffman", 1))
    for shape in ctx.shape_names:
        sp = ctx.split[shape]; fn = sp["_fn"]; g = ctx.grid(shape)
        q = itc.quantize_uniform(g, 8)["q"]
        for pred in ("none", "delta_x", "delta_y", "delta_z", "delta_linear"):
            res_stats.append({"shape": shape, **_residual_stats(q, pred)})
        for pred, ent_name, thr in configs:
            try:
                codec, stats, enc = itc.wrap_grid_codec(shape, ctx.grid_n, 8, fn=fn,
                                                        predictor=pred, entropy=ent_name,
                                                        scale_mode="global",
                                                        sparse_residual_threshold=thr)
                m = ctx.eval_codec(shape, codec, full=True, timing=True)
                method = f"res_{pred}_{ent_name}" + (f"_sparse{thr}" if thr else "")
                r = row_from_codec(shape, method, codec, stats, m,
                                   config={"N": ctx.grid_n, "bits": 8, "predictor": pred,
                                           "entropy": ent_name, "scale_mode": "global",
                                           "sparse_threshold": thr},
                                   extra={"codes": enc["codes"], "n_symbols": enc["n_symbols"],
                                          "sparse_threshold": thr,
                                          "quantized_entropy_bits": enc["quantized_entropy_bits"],
                                          "residual_zero_fraction": next(x["residual_zero_fraction"] for x in res_stats if x["shape"] == shape and x["predictor"] == pred)})
                rows.append(r)
            except Exception as exc:
                rows.append({"shape": shape, "method": f"res_{pred}_{ent_name}_sparse{thr}",
                             "error": f"{type(exc).__name__}: {exc}"})
        ctx.add_measurements([r for r in rows if r["shape"] == shape and "error" not in r])
        log(f"  [E7] {shape:22s} " + " ".join(
            f"{r['method'].replace('res_','')}:{r['complete_zlib_bytes']}B/{r['metrics']['surface_rms']:.4f}"
            for r in rows if r["shape"] == shape and "error" not in r and r["method"] in
            ("res_none_zlib", "res_delta_x_zlib", "res_delta_linear_zlib",
             "res_delta_linear_arithmetic", "res_delta_linear_context_huffman")))
    ok = [r for r in rows if "error" not in r]
    method_summary = {}
    for mname in sorted({r["method"] for r in ok}):
        rs = [r for r in ok if r["method"] == mname]
        method_summary[mname] = {
            "mean_complete_zlib_bytes": float(np.mean([r["complete_zlib_bytes"] for r in rs])),
            "mean_complete_raw_bytes": float(np.mean([r["complete_raw_bytes"] for r in rs])),
            "mean_surface_rms": float(np.mean([r["metrics"]["surface_rms"] for r in rs])),
            "mean_surface_max": float(np.mean([r["metrics"]["surface_max"] for r in rs])),
            "mean_sign_mismatch": float(np.mean([r["metrics"]["sign_mismatch_fraction"] for r in rs])),
            "topology_exact_fraction": float(np.mean([1.0 if r["metrics"]["topology_exact"] else 0.0 for r in rs])),
            "mean_decode_sec": float(np.mean([r["decode_sec"] for r in rs if r["decode_sec"] is not None])),
        }
    stats_summary = {}
    for pred in ("none", "delta_x", "delta_y", "delta_z", "delta_linear"):
        rs = [s for s in res_stats if s["predictor"] == pred]
        stats_summary[pred] = {
            "mean_zero_fraction": float(np.mean([r["residual_zero_fraction"] for r in rs])),
            "mean_abs": float(np.mean([r["residual_mean_abs"] for r in rs])),
            "mean_lag1_autocorr": float(np.mean([r["residual_lag1_autocorr"] for r in rs if r["residual_lag1_autocorr"] is not None])),
            "mean_entropy_bits_per_symbol": float(np.mean([r["residual_zigzag_entropy_bits_per_symbol"] for r in rs])),
        }
    summary = {"methods": method_summary, "predictor_residual_stats": stats_summary,
               "best_method_by_mean_bytes": min(method_summary, key=lambda k: method_summary[k]["mean_complete_zlib_bytes"]),
               "note": "Sparse residuals threshold small quantized residuals to zero (lossy); complete bytes include sparse mask; raw/zlib/Huffman/arithmetic/context coding actual streams include all tables and headers."}
    return {"id": "E7", "title": "Predictive residual coding, sparsity and entropy coding",
            "protocol": "8-bit global quantized grids coded with none/delta_x/delta_y/delta_z/delta_linear predictors and zlib/Huffman/arithmetic/context-Huffman entropy coders, plus sparse residual thresholds on the best spatial predictor. Residual zero fraction, lag-1 autocorrelation, residual entropy, actual serialized container bytes and full geometry metrics are measured on every shape.",
            "rows": rows, "residual_statistics": res_stats, "summary": summary}


# ===========================================================================
# E8: Hierarchical entropy coding
# ===========================================================================
def _hierarchical_conditional_stats(fine_grid: np.ndarray, coarse_grid: np.ndarray) -> Dict[str, Any]:
    n = fine_grid.shape[0]; nc = coarse_grid.shape[0]
    xs = itc.grid_coords(n); X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    coarse_pred = itc.trilinear_eval(coarse_grid, pts).reshape(n, n, n)
    residual = fine_grid - coarse_pred
    qf = itc.quantize_uniform(fine_grid, 8)["q"].reshape(-1).astype(np.int64)
    qr = itc.quantize_uniform(residual, 8)["q"].reshape(-1).astype(np.int64)
    # context: quantized coarse value bucket into 8 bins across coarse range
    cflat = coarse_pred.reshape(-1)
    cmin, cmax = float(np.min(cflat)), float(np.max(cflat))
    ctx = np.clip(((cflat - cmin) / max(cmax - cmin, 1e-12) * 8).astype(np.int64), 0, 7)
    h_fine = ent.shannon_entropy(qf)
    h_res = ent.shannon_entropy(qr)
    cond = ent.conditional_entropy(qr, ctx)
    return {"H_fine_bits_per_symbol": h_fine["entropy_bits_per_symbol"],
            "H_fine_total_bits": h_fine["entropy_bits"],
            "H_residual_bits_per_symbol": h_res["entropy_bits_per_symbol"],
            "H_residual_total_bits": h_res["entropy_bits"],
            "H_residual_given_coarse_bits_per_symbol": cond["conditional_bits_per_symbol"],
            "H_residual_given_coarse_total_bits": cond["H_X_given_C_bits"],
            "coarse_residual_predictability": cond["predictability_fraction"],
            "mutual_information_bits": cond["MI_bits"]}


def experiment_hierarchical(ctx: BenchContext, log=print) -> Dict[str, Any]:
    log("[E8] hierarchical multiresolution entropy coding")
    rows = []; cond_stats = []
    for shape in ctx.shape_names:
        sp = ctx.split[shape]; fn = sp["_fn"]
        g24 = ctx.grid(shape); g12 = ctx.grid(shape, 12)
        cond_stats.append({"shape": shape, "N_fine": 24, "N_coarse": 12,
                           **_hierarchical_conditional_stats(g24, g12)})
        configs = []
        for ent_name in ("zlib", "huffman", "arithmetic"):
            configs.append((f"independent_q8_{ent_name}", "independent", {}, ent_name))
        for levels in ([12, 24], [6, 12, 24]):
            for ent_name in ("zlib", "huffman"):
                for pred in ("none", "delta_x"):
                    configs.append((f"hier_{'-'.join(map(str,levels))}_{pred}_{ent_name}",
                                    "hier", {"levels": levels, "bits": 8, "predictor": pred, "entropy": ent_name},
                                    ent_name))
        for label, kind, cfg, ent_name in configs:
            try:
                if kind == "independent":
                    codec, stats, enc = itc.wrap_grid_codec(shape, 24, 8, fn=fn, predictor="none",
                                                            entropy=ent_name, scale_mode="global")
                    lev_info = None
                else:
                    codec, stats, enc = itc.wrap_hierarchical_codec(shape, fn, cfg["levels"], bits=cfg["bits"],
                                                                    predictor=cfg["predictor"], entropy=cfg["entropy"])
                    lev_info = enc["levels"]
                m = ctx.eval_codec(shape, codec, full=True, timing=True)
                r = row_from_codec(shape, label, codec, stats, m,
                                   config=cfg or {"N": 24, "bits": 8, "entropy": ent_name},
                                   extra={"level_info": lev_info,
                                          "decode_sec": codec.decode_sec})
                rows.append(r)
            except Exception as exc:
                rows.append({"shape": shape, "method": label, "error": f"{type(exc).__name__}: {exc}"})
        ctx.add_measurements([r for r in rows if r["shape"] == shape and "error" not in r])
        log(f"  [E8] {shape:22s} " + " ".join(
            f"{r['method']}:{r['complete_zlib_bytes']}B" for r in rows
            if r["shape"] == shape and "error" not in r and r["method"] in
            ("independent_q8_zlib", "hier_6-12-24_none_zlib", "hier_6-12-24_delta_x_huffman")))
    ok = [r for r in rows if "error" not in r]
    method_summary = {}
    for mname in sorted({r["method"] for r in ok}):
        rs = [r for r in ok if r["method"] == mname]
        method_summary[mname] = {
            "mean_complete_zlib_bytes": float(np.mean([r["complete_zlib_bytes"] for r in rs])),
            "mean_complete_raw_bytes": float(np.mean([r["complete_raw_bytes"] for r in rs])),
            "mean_surface_rms": float(np.mean([r["metrics"]["surface_rms"] for r in rs])),
            "mean_decode_sec": float(np.mean([r["decode_sec"] for r in rs if r["decode_sec"] is not None])),
            "mean_header_metadata_bytes": float(np.mean([r["header_bytes"] + r["payload_bytes"] for r in rs])),
        }
    ind_z = method_summary["independent_q8_zlib"]["mean_complete_zlib_bytes"]
    best_hier = min((v["mean_complete_zlib_bytes"], k) for k, v in method_summary.items() if k.startswith("hier_"))
    ind_h = method_summary["independent_q8_huffman"]["mean_complete_zlib_bytes"]
    best_hier_h = min((v["mean_complete_zlib_bytes"], k) for k, v in method_summary.items() if k.startswith("hier_") and k.endswith("huffman"))
    summary = {
        "methods": method_summary,
        "independent_zlib_bytes": ind_z,
        "best_hierarchical_zlib_or_huf": {"bytes": best_hier[0], "method": best_hier[1],
                                          "saving_vs_independent_zlib": ind_z - best_hier[0]},
        "independent_huffman_bytes": ind_h,
        "best_hierarchical_huffman": {"bytes": best_hier_h[0], "method": best_hier_h[1],
                                      "saving_vs_independent_huffman": ind_h - best_hier_h[0]},
        "conditional_entropy_mean": {
            "H_fine_bits_per_symbol": float(np.mean([c["H_fine_bits_per_symbol"] for c in cond_stats])),
            "H_residual_bits_per_symbol": float(np.mean([c["H_residual_bits_per_symbol"] for c in cond_stats])),
            "H_residual_given_coarse_bits_per_symbol": float(np.mean([c["H_residual_given_coarse_bits_per_symbol"] for c in cond_stats])),
            "coarse_residual_predictability": float(np.mean([c["coarse_residual_predictability"] for c in cond_stats])),
        },
        "note": "Hierarchical codecs encode coarse level and predictor residuals at 8 bits with complete per-level metadata/tables included; conditional entropy estimate conditions quantized fine residual on quantized coarse prediction bucket."
    }
    return {"id": "E8", "title": "Hierarchical multiresolution entropy coding",
            "protocol": "Independent 24^3 8-bit grids versus 2-level (12->24) and 3-level (6->12->24) hierarchical residual grids with trilinear coarse prediction, zlib/Huffman entropy coding and optional block-local delta_x predictor; actual bytes include all per-level streams, metadata and tables; conditional entropy of fine residuals given coarse context estimated separately.",
            "rows": rows, "conditional_entropy": cond_stats, "summary": summary}


# ===========================================================================
# E9: Joint rate-distortion optimization
# ===========================================================================
def _dget(p: Dict[str, Any], key: str):
    cur = p
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _pareto_front(points: List[Dict[str, Any]], rate_key: str, dist_key: str) -> List[Dict[str, Any]]:
    pts = [p for p in points if _dget(p, rate_key) is not None and _dget(p, dist_key) is not None]
    pts = sorted(pts, key=lambda p: (_dget(p, rate_key), _dget(p, dist_key)))
    front = []; best_d = float("inf")
    for p in pts:
        d = _dget(p, dist_key)
        if d < best_d - 1e-15:
            front.append(p); best_d = d
    return front


def experiment_joint_rd(ctx: BenchContext, log=print) -> Dict[str, Any]:
    log("[E9] joint rate-distortion optimization")
    rows = []; per_shape = []
    opts = [2, 4, 6, 8, 10]
    lams = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    lambdas_select = [5e3, 2e4, 1e5, 5e5, 2e6]
    for shape in ctx.shape_names:
        sp = ctx.split[shape]; fn = sp["_fn"]
        shape_points = []
        # grid configs sweep (N, bits, predictor, entropy)
        cfg_list = []
        for N in (12, 16, 24):
            for bits in (4, 6, 8):
                for pred in ("none", "delta_linear"):
                    cfg_list.append((f"rdgrid_N{N}_b{bits}_{pred}_zlib", {"N": N, "bits": bits,
                                    "predictor": pred, "entropy": "zlib", "scale_mode": "global"}, "grid"))
        for pred in ("delta_linear",):
            for ent_name in ("huffman", "arithmetic"):
                cfg_list.append((f"rdgrid_N24_b8_{pred}_{ent_name}", {"N": 24, "bits": 8,
                                "predictor": pred, "entropy": ent_name, "scale_mode": "global"}, "grid"))
        for label, cfg, kind in cfg_list:
            N = cfg["N"]
            g = ctx.grid(shape, N) if N != ctx.grid_n else ctx.grid(shape)
            codec, stats, enc = itc.wrap_grid_codec(shape, N, cfg["bits"], fn=fn,
                                                    predictor=cfg["predictor"], entropy=cfg["entropy"],
                                                    scale_mode=cfg["scale_mode"])
            m = ctx.eval_codec(shape, codec, full=True, timing=True)
            r = row_from_codec(shape, label, codec, stats, m, config=cfg,
                               extra={"codes": enc["codes"], "n_symbols": enc["n_symbols"]})
            r["method"] = label; rows.append(r); shape_points.append(r)
        # adaptive per-block Lagrangian allocation sweep
        imp = ctx.imp(shape)
        for lam in lams:
            bm, est = al.rd_optimal_bits(imp["weights"], imp["ranges"], opts, lam, block=4)
            codec, stats, enc = itc.wrap_bitpacked_codec(shape, ctx.grid_n, bm, fn=fn, block=4)
            m = ctx.eval_codec(shape, codec, full=True, timing=True)
            label = f"rd_adaptive_lambda{lam}"
            r = row_from_codec(shape, label, codec, stats, m,
                               config={"allocation": "lagrangian_rd", "lambda_est": lam,
                                       "bits_map_mean": float(np.mean(bm))},
                               extra={"mean_bits": float(np.mean(bm)),
                                      "estimated_weighted_mse": est,
                                      "packed_bytes": enc["packed_bytes"],
                                      "metadata_bytes": enc["metadata_bytes"],
                                      "bits_map_histogram": {int(k): int(v) for k, v in zip(*np.unique(bm, return_counts=True))}})
            r["method"] = label; rows.append(r); shape_points.append(r)
        # Pareto fronts from prompt14 sweep
        pfront_rmse = _pareto_front(shape_points, "complete_zlib_bytes", "metrics.surface_rms")
        pfront_bal = _pareto_front(shape_points, "complete_zlib_bytes", "metrics.distortions.D_balanced")
        # lambda selection
        sel_records = {}
        for lam in lambdas_select:
            sel = min(shape_points, key=lambda p: (p["complete_zlib_bytes"] * 8 + lam * p["metrics"]["surface_rms"],
                                                   p["complete_zlib_bytes"]))
            sel_records[f"lambda_{lam:.0e}"] = {"method": sel["method"],
                                                 "complete_zlib_bytes": sel["complete_zlib_bytes"],
                                                 "surface_rms": sel["metrics"]["surface_rms"],
                                                 "surface_max": sel["metrics"]["surface_max"],
                                                 "sign_mismatch": sel["metrics"]["sign_mismatch_fraction"],
                                                 "topology_exact": sel["metrics"]["topology_exact"],
                                                 "normal_mean_deg": sel["metrics"]["normal_mean_deg"],
                                                 "config": sel.get("config", {})}
        # constrained target optimum
        feasible = [p for p in shape_points if p["metrics"]["target_passed"]]
        target_best = min(feasible, key=lambda p: p["complete_zlib_bytes"]) if feasible else None
        # baseline points comparison from E1 cache if available
        base_pts = []
        for key, rec in ctx.baseline_cache.items():
            if key[0] != shape:
                continue
            r = rec["row"]
            base_pts.append({"method": r["method"], "complete_zlib_bytes": r["complete_zlib_bytes"],
                             "bytes": r["complete_zlib_bytes"],
                             "surface_rms": r["metrics"]["surface_rms"],
                             "surface_max": r["metrics"]["surface_max"],
                             "target_passed": r["metrics"]["target_passed"]})
        base_feasible = [p for p in base_pts if p["target_passed"]]
        base_best = min(base_feasible, key=lambda p: p["complete_zlib_bytes"]) if base_feasible else None
        rec = {
            "shape": shape, "points": len(shape_points),
            "pareto_front_surface_rms": [{"method": p["method"], "bytes": p["complete_zlib_bytes"],
                                          "surface_rms": p["metrics"]["surface_rms"]} for p in pfront_rmse],
            "pareto_front_balanced": [{"method": p["method"], "bytes": p["complete_zlib_bytes"],
                                       "balanced": p["metrics"]["distortions"]["D_balanced"]} for p in pfront_bal],
            "lambda_selections": sel_records,
            "target_constrained_min_bytes": None if target_best is None else {
                "method": target_best["method"], "bytes": target_best["complete_zlib_bytes"],
                "surface_rms": target_best["metrics"]["surface_rms"],
                "surface_max": target_best["metrics"]["surface_max"],
                "topology_exact": target_best["metrics"]["topology_exact"]},
            "baseline_best_target_bytes": base_best,
            "baseline_points": base_pts,
            "best_any_surface_rms": min(p["metrics"]["surface_rms"] for p in shape_points),
            "min_bytes_point": {"method": min(shape_points, key=lambda p: p["complete_zlib_bytes"])["method"],
                                "bytes": min(p["complete_zlib_bytes"] for p in shape_points)},
        }
        per_shape.append(rec)
        ctx.add_measurements(shape_points)
        log(f"  [E9] {shape:22s} points={len(shape_points)} front={len(pfront_rmse)} "
            f"best_target={rec['target_constrained_min_bytes']} "
            f"lambda1e5={sel_records['lambda_1e+05']['method']}")
    # global summary
    lam_summary = {}
    for lam in lambdas_select:
        key = f"lambda_{lam:.0e}"
        rs = [s["lambda_selections"][key] for s in per_shape]
        lam_summary[key] = {
            "mean_complete_zlib_bytes": float(np.mean([r["complete_zlib_bytes"] for r in rs])),
            "mean_surface_rms": float(np.mean([r["surface_rms"] for r in rs])),
            "mean_surface_max": float(np.mean([r["surface_max"] for r in rs])),
            "target_pass_count": int(sum(1 for r in rs if r["surface_rms"] <= TARGET_RMS and r["surface_max"] <= TARGET_MAX)),
            "selected_methods": {m: sum(1 for r in rs if r["method"] == m) for m in sorted({r["method"] for r in rs})},
        }
    target_b = [s["target_constrained_min_bytes"] for s in per_shape if s["target_constrained_min_bytes"]]
    base_b = [s["baseline_best_target_bytes"] for s in per_shape if s["baseline_best_target_bytes"]]
    summary = {
        "shapes": len(per_shape),
        "mean_points_per_shape": float(np.mean([s["points"] for s in per_shape])),
        "mean_pareto_front_size_surface_rms": float(np.mean([len(s["pareto_front_surface_rms"]) for s in per_shape])),
        "mean_pareto_front_size_balanced": float(np.mean([len(s["pareto_front_balanced"]) for s in per_shape])),
        "target_constrained_shapes": len(target_b),
        "mean_target_constrained_min_bytes": float(np.mean([x["bytes"] for x in target_b])) if target_b else None,
        "mean_target_constrained_surface_rms": float(np.mean([x["surface_rms"] for x in target_b])) if target_b else None,
        "baseline_shapes_with_target": len(base_b),
        "mean_baseline_best_target_bytes": float(np.mean([x["bytes"] for x in base_b])) if base_b else None,
        "rd_optimization_saving_vs_baseline_mean_bytes": (float(np.mean([x["bytes"] for x in base_b])) - float(np.mean([x["bytes"] for x in target_b]))) if target_b and base_b else None,
        "lambda_summary": lam_summary,
        "note": "Joint configurations include N=12/16/24 grids, 4/6/8-bit global quantization, none/delta_linear predictors, zlib/Huffman/arithmetic entropy coding and per-block Lagrangian adaptive allocation sweeps. Pareto fronts and target-constrained minima use complete zlib container bytes."
    }
    return {"id": "E9", "title": "Joint rate-distortion optimization",
            "protocol": "Joint sweep over grid resolution, quantization bit depth, spatial predictor, entropy coder and Lagrangian per-block allocation on all 14 shapes; complete serialized bytes vs surface/balanced distortion Pareto fronts and lambda selections computed; baseline best target-feasible container bytes compared on the same shapes.",
            "rows": rows, "per_shape": per_shape, "summary": summary}


# ===========================================================================
# E10: Joint storage and GPU execution optimization
# ===========================================================================
def _serialized_gpu_equivalent(shape: str, grid: np.ndarray, mode: str, block: int = 4) -> Dict[str, Any]:
    if mode == "fp32":
        payload = grid.astype("<f4").tobytes()
        raw = itc.make_container(shape, "gpu_fp32_grid", "N24_fp32", {"N": grid.shape[0], "dtype": "float32"}, payload)
        td = time.perf_counter(); h, p = itc.parse_container(raw); _ = np.frombuffer(p, dtype="<f4")
        dec = time.perf_counter() - td
        st = itc.container_stats(raw)
        return {**st, "decode_sec": dec}
    if mode == "fp16":
        payload = grid.reshape(-1).astype("<f2").tobytes()
        raw = itc.make_container(shape, "gpu_fp16_grid", "N24_fp16", {"N": grid.shape[0], "dtype": "float16"}, payload)
        td = time.perf_counter(); h, p = itc.parse_container(raw); _ = np.frombuffer(p, dtype="<f2")
        dec = time.perf_counter() - td
        st = itc.container_stats(raw)
        return {**st, "decode_sec": dec}
    if mode in ("int8", "int4"):
        bits = 8 if mode == "int8" else 4
        codec, stats, enc = itc.wrap_grid_codec(shape, grid.shape[0], bits, fn=None, values=grid,
                                                predictor="none", entropy="zlib", scale_mode="block")
        return {**stats, "decode_sec": codec.decode_sec,
                "codes": enc["codes"], "quantized_entropy_bits": enc["quantized_entropy_bits"]}
    raise ValueError(mode)


def experiment_storage_gpu(ctx: BenchContext, log=print) -> Dict[str, Any]:
    import gpu_exec as gx
    log("[E10] joint storage and GPU execution optimization (actual Vulkan)")
    shapes = [s for s in ["sphere", "rabbit", "aircraft_assembly", "sharp_box"] if s in ctx.shape_names]
    formats = ["fp32", "fp16", "int8", "int4"]
    rows = []; per_shape = []
    for shape in shapes:
        sp = ctx.split[shape]
        grid = ctx.grid(shape)
        shape_rows = {}
        for mode in formats:
            t0 = time.perf_counter()
            ser = _serialized_gpu_equivalent(shape, grid, mode)
            g = gx.measure_format(shape, grid, mode, block=4, width=96, height=72, iters=3, warmup=1,
                                  include_radv=(shape == "sphere"), tag_suffix="e10")
            # strip large arrays before recording; keep only summary stats
            gpu_depth = g.pop("depth_gpu", None)
            gpu_eval_values = g.pop("eval_values_gpu", None)
            row = {
                "shape": shape, "mode": mode, "grid_n": int(grid.shape[0]), "block": 4,
                "serialized_raw_bytes": int(ser["raw_bytes"]),
                "serialized_zlib_bytes": int(ser["zlib_bytes"]),
                "serialized_header_bytes": int(ser["header_bytes"]),
                "serialized_payload_bytes": int(ser["payload_bytes"]),
                "cpu_decode_sec": ser.get("decode_sec"),
                "gpu_data_bytes": int(g["data_bytes"]),
                "gpu_data_fraction_of_fp32": None,
                "quant_error_max": float(g.get("quant_error_max", 0.0)),
                "eval_ok": g["eval_ok"], "march_ok": g["march_ok"],
                "gpu_eval_ms": (g.get("eval") or {}).get("gpu_ms_median"),
                "gpu_eval_ns_per_item": (g.get("eval") or {}).get("gpu_ns_per_item"),
                "gpu_march_ms": (g.get("march") or {}).get("gpu_ms_median"),
                "march_hit_fraction": g.get("hit_fraction"),
                "cpu_gpu_eval_max_abs_diff": g.get("cpu_gpu_eval_max_abs_diff"),
                "source_bytes": (g.get("march") or {}).get("source_bytes"),
                "spv_bytes": (g.get("march") or {}).get("spv_bytes"),
                "spv_instructions": (g.get("march") or {}).get("spirv_stats", {}).get("instructions"),
                "spv_memory_ops": (g.get("march") or {}).get("spirv_stats", {}).get("memory_ops"),
                "spv_branch_ops": (g.get("march") or {}).get("spirv_stats", {}).get("branch_ops"),
                "spv_arith_ops": (g.get("march") or {}).get("spirv_stats", {}).get("arithmetic_ops"),
                "radv": (g.get("march") or {}).get("radv"),
                "measure_wall_sec": time.perf_counter() - t0,
            }
            shape_rows[mode] = {"row": row, "depth": gpu_depth}
            rows.append(row)
        # agreement vs fp32 GPU reference
        ref = shape_rows["fp32"]
        ref_depth = ref["depth"]; fp32_data = ref["row"]["gpu_data_bytes"]
        for mode in formats:
            row = shape_rows[mode]["row"]
            row["gpu_data_fraction_of_fp32"] = float(row["gpu_data_bytes"] / max(fp32_data, 1))
            dep = shape_rows[mode]["depth"]
            if ref_depth is not None and dep is not None:
                ref_hit = ref_depth >= 0; hit = dep >= 0
                union = int(np.sum(ref_hit | hit)); inter = int(np.sum(ref_hit & hit))
                both = ref_hit & hit
                diff = np.abs(ref_depth[both] - dep[both]) if np.any(both) else np.array([])
                row["hit_mask_iou_vs_fp32"] = float(inter / union) if union else 1.0
                row["depth_max_abs_diff_vs_fp32"] = float(np.max(diff)) if len(diff) else 0.0
                row["depth_mean_abs_diff_vs_fp32"] = float(np.mean(diff)) if len(diff) else 0.0
            # memory footprint vs serialized tradeoff
            row["gpu_ready_vs_serialized_ratio"] = row["gpu_data_bytes"] / max(row["serialized_zlib_bytes"], 1)
        # Pareto: minimize serialized bytes and GPU march ms; select weighted sums for lambdas
        pts = [shape_rows[m]["row"] for m in formats if shape_rows[m]["row"]["march_ok"] and shape_rows[m]["row"]["gpu_march_ms"] is not None]
        front = _pareto_front(pts, "serialized_zlib_bytes", "gpu_march_ms")
        lambda_sel = {}
        for lam in (1e4, 1e5, 1e6):
            sel = min(pts, key=lambda r: r["serialized_zlib_bytes"] + lam * r["gpu_march_ms"])
            lambda_sel[f"lambda_{lam:.0e}"] = {"mode": sel["mode"],
                                               "serialized_zlib_bytes": sel["serialized_zlib_bytes"],
                                               "gpu_data_bytes": sel["gpu_data_bytes"],
                                               "gpu_march_ms": sel["gpu_march_ms"],
                                               "gpu_eval_ms": sel["gpu_eval_ms"],
                                               "quant_error_max": sel["quant_error_max"]}
        per_shape.append({"shape": shape, "formats": {m: shape_rows[m]["row"] for m in formats},
                          "pareto_storage_gpu_ms": [{"mode": p["mode"], "serialized_zlib_bytes": p["serialized_zlib_bytes"],
                                                     "gpu_data_bytes": p["gpu_data_bytes"], "gpu_march_ms": p["gpu_march_ms"]} for p in front],
                          "lambda_selections": lambda_sel})
        log(f"  [E10] {shape:22s} " + " ".join(
            f"{m}:{shape_rows[m]['row']['serialized_zlib_bytes']}B/gpu{shape_rows[m]['row']['gpu_data_bytes']}B/"
            f"march={shape_rows[m]['row']['gpu_march_ms']:.4f}ms/iq={shape_rows[m]['row'].get('hit_mask_iou_vs_fp32')}"
            for m in formats))
    # summary
    mode_summary = {}
    for mode in formats:
        rs = [r for r in rows if r["mode"] == mode]
        mode_summary[mode] = {
            "mean_serialized_zlib_bytes": float(np.mean([r["serialized_zlib_bytes"] for r in rs])),
            "mean_gpu_data_bytes": float(np.mean([r["gpu_data_bytes"] for r in rs])),
            "mean_gpu_eval_ms": float(np.mean([r["gpu_eval_ms"] for r in rs if r["gpu_eval_ms"] is not None])),
            "mean_gpu_march_ms": float(np.mean([r["gpu_march_ms"] for r in rs if r["gpu_march_ms"] is not None])),
            "mean_spv_instructions": float(np.mean([r["spv_instructions"] for r in rs if r["spv_instructions"] is not None])),
            "mean_quant_error_max": float(np.mean([r["quant_error_max"] for r in rs])),
            "min_hit_mask_iou_vs_fp32": float(min(r.get("hit_mask_iou_vs_fp32", 1.0) for r in rs)),
            "mean_cpu_decode_sec": float(np.mean([r["cpu_decode_sec"] for r in rs if r["cpu_decode_sec"] is not None])),
            "gpu_success_count": int(sum(1 for r in rs if r["eval_ok"] and r["march_ok"])),
        }
    summary = {"formats": mode_summary, "shapes": shapes,
               "note": "Actual Vulkan execution of fixed-width storage formats; serialized ITG1 file bytes include headers/metadata and entropy-coded equivalents, while GPU data bytes are the packed uniform/SSBO buffers used by the shader. Times are single-machine observations on the RADV device."}
    return {"id": "E10", "title": "Joint storage and GPU execution optimization",
            "protocol": "Four fixed-width GPU-ready grid formats (fp32, packed fp16, block-scaled int8, block-scaled int4) executed as actual Vulkan/SPIR-V compute shaders for field eval and fixed-camera ray marching on four representative shapes; serialized ITG1 bytes, GPU buffer bytes, decode time, GPU time, SPIR-V instruction counts, RADV resources, CPU/GPU agreement and fp32-reference hit-mask/depth agreement measured. Pareto front and weighted storage+GPU selections computed.",
            "rows": rows, "per_shape": per_shape, "summary": summary}


# ===========================================================================
# Ablations
# ===========================================================================
def build_ablations(ctx: BenchContext, results: Dict[str, Any]) -> Dict[str, Any]:
    ex = results["experiments"]

    def rows_of(exp_key):
        return ex.get(exp_key, {}).get("rows", [])

    def find_mean(exp_key, method):
        rs = [r for r in rows_of(exp_key) if r.get("method") == method and "error" not in r]
        if not rs:
            return None
        return {
            "shapes": len(rs),
            "mean_complete_zlib_bytes": float(np.mean([r["complete_zlib_bytes"] for r in rs])),
            "mean_complete_raw_bytes": float(np.mean([r["complete_raw_bytes"] for r in rs])),
            "mean_surface_rms": float(np.mean([r["metrics"]["surface_rms"] for r in rs])),
            "mean_surface_max": float(np.mean([r["metrics"]["surface_max"] for r in rs])),
            "mean_sign_mismatch": float(np.mean([r["metrics"]["sign_mismatch_fraction"] for r in rs])),
            "mean_decode_sec": float(np.mean([r["decode_sec"] for r in rs if r["decode_sec"] is not None])),
        }

    comp = []
    specs = [
        ("existing_float32_grid", "existing_baselines", "float32_grid_N24"),
        ("uniform_q8_zlib", "conditional_spatial_coding", "q8_none_zlib"),
        ("uniform_q8_huffman", "conditional_spatial_coding", "q8_none_huffman"),
        ("uniform_q8_arithmetic", "conditional_spatial_coding", "q8_none_arithmetic"),
        ("spatial_delta_linear_q8_zlib", "conditional_spatial_coding", "q8_delta_linear_zlib"),
        ("spatial_delta_linear_q8_huffman", "conditional_spatial_coding", "q8_delta_linear_huffman"),
        ("spatial_delta_linear_q8_arithmetic", "conditional_spatial_coding", "q8_delta_linear_arithmetic"),
        ("spatial_delta_linear_q8_context_huffman", "conditional_spatial_coding", "q8_delta_linear_context_huffman"),
        ("sparse_residual_delta_linear_zlib_sparse1", "predictive_residual_coding", "res_delta_linear_zlib_sparse1"),
        ("sparse_residual_delta_linear_huffman_sparse1", "predictive_residual_coding", "res_delta_linear_huffman_sparse1"),
        ("hierarchical_6_12_24_none_zlib", "hierarchical_entropy_coding", "hier_6-12-24_none_zlib"),
        ("hierarchical_6_12_24_delta_x_huffman", "hierarchical_entropy_coding", "hier_6-12-24_none_huffman"),
        ("adaptive_uniform_bitpack_b6", "adaptive_quantization", "adaptive_bitpack_uniform_b6"),
        ("adaptive_feature_bitpack_mean6", "adaptive_quantization", "adaptive_feature_bits_mean6"),
        ("adaptive_sensitivity_bitpack_mean6", "adaptive_quantization", "adaptive_sensitivity_bits_mean6"),
        ("adaptive_sensitivity_alloc_mean6", "sensitivity_bit_allocation", "sensalloc_sensitivity_mean6"),
        ("adaptive_sensitivity_alloc_mean5", "sensitivity_bit_allocation", "sensalloc_sensitivity_mean5"),
        ("dictionary_huffman_q8", "entropy_structural_compression", "grid_q8_dictionary_huffman"),
        ("structural_payload_zlib", "entropy_structural_compression", "structural_payload_zlib"),
    ]
    for label, exp_key, method in specs:
        r = find_mean(exp_key, method)
        if r:
            comp.append({"component": label, "experiment": exp_key, "method": method, **r})
    # MDL selection rows
    mdl = ex.get("mdl_representation_selection", {}).get("summary", {}).get("rules", {})
    for rule in ("error_only", "parameter_count", "mdl_model_only_ablation", "mdl_bytes_target", "mdl_decoder_aware", "mdl_rate_distortion_constrained_beta1e4"):
        if rule in mdl:
            comp.append({"component": f"mdl_{rule}", "experiment": "mdl_representation_selection",
                         "rule": rule, "mean_complete_zlib_bytes": mdl[rule]["mean_zlib_bytes"],
                         "mean_surface_rms": mdl[rule]["mean_test_rms"],
                         "mean_surface_max": mdl[rule]["mean_test_max"],
                         "mean_decode_sec": mdl[rule]["mean_decode_sec"],
                         "target_pass_count": mdl[rule]["test_target_pass_count"]})
    # relative deltas against first reference / preceding logical stage
    base_bytes = comp[0]["mean_complete_zlib_bytes"] if comp else None
    for c in comp:
        if base_bytes:
            c["ratio_vs_float32_grid_bytes"] = c["mean_complete_zlib_bytes"] / base_bytes
    # technique isolations from summaries
    summary = {
        "composition": comp,
        "isolations": {
            "prediction_savings_delta_linear_vs_none_zlib_bytes": find_mean("conditional_spatial_coding", "q8_none_zlib")["mean_complete_zlib_bytes"] - find_mean("conditional_spatial_coding", "q8_delta_linear_zlib")["mean_complete_zlib_bytes"] if find_mean("conditional_spatial_coding", "q8_none_zlib") and find_mean("conditional_spatial_coding", "q8_delta_linear_zlib") else None,
            "entropy_coder_huffman_vs_zlib_q8": find_mean("conditional_spatial_coding", "q8_none_zlib")["mean_complete_zlib_bytes"] - find_mean("conditional_spatial_coding", "q8_none_huffman")["mean_complete_zlib_bytes"] if find_mean("conditional_spatial_coding", "q8_none_zlib") and find_mean("conditional_spatial_coding", "q8_none_huffman") else None,
            "context_conditioning_delta_linear_huffman_bytes": find_mean("conditional_spatial_coding", "q8_delta_linear_huffman")["mean_complete_zlib_bytes"] - find_mean("conditional_spatial_coding", "q8_delta_linear_context_huffman")["mean_complete_zlib_bytes"] if find_mean("conditional_spatial_coding", "q8_delta_linear_huffman") and find_mean("conditional_spatial_coding", "q8_delta_linear_context_huffman") else None,
            "adaptive_sensitivity_vs_uniform_b6_bytes": find_mean("adaptive_quantization", "adaptive_bitpack_uniform_b6")["mean_complete_zlib_bytes"] - find_mean("adaptive_quantization", "adaptive_sensitivity_bits_mean6")["mean_complete_zlib_bytes"] if find_mean("adaptive_quantization", "adaptive_bitpack_uniform_b6") and find_mean("adaptive_quantization", "adaptive_sensitivity_bits_mean6") else None,
            "adaptive_sensitivity_vs_uniform_b6_rms": find_mean("adaptive_quantization", "adaptive_sensitivity_bits_mean6")["mean_surface_rms"] - find_mean("adaptive_quantization", "adaptive_bitpack_uniform_b6")["mean_surface_rms"] if find_mean("adaptive_quantization", "adaptive_bitpack_uniform_b6") and find_mean("adaptive_quantization", "adaptive_sensitivity_bits_mean6") else None,
            "dictionary_vs_independent_q8_huffman_bytes": find_mean("entropy_structural_compression", "grid_q8_huffman_independent")["mean_complete_zlib_bytes"] - find_mean("entropy_structural_compression", "grid_q8_dictionary_huffman")["mean_complete_zlib_bytes"] if find_mean("entropy_structural_compression", "grid_q8_huffman_independent") and find_mean("entropy_structural_compression", "grid_q8_dictionary_huffman") else None,
        },
        "parameter_sensitivity_mean": {},
    }
    ps = ex.get("sensitivity_bit_allocation", {}).get("parameter_sensitivity", [])
    if ps:
        vals = {}
        for k in ps[0]["coefficient_sensitivity"]:
            vals[k] = float(np.mean([p["coefficient_sensitivity"][k]["rms_delta_vs_base"] for p in ps]))
        for k in ps[0]["scale_sensitivity"]:
            vals[k] = float(np.mean([p["scale_sensitivity"][k]["rms_delta_vs_base"] for p in ps]))
        summary["parameter_sensitivity_mean"] = vals
    return summary


# ===========================================================================
# Practical information-limit estimator
# ===========================================================================
def build_practical_estimator(ctx: BenchContext, results: Dict[str, Any]) -> Dict[str, Any]:
    ex = results["experiments"]
    eps_list = [0.01, 0.025, 0.05]
    # collect measurements per shape
    by_shape = {s: [] for s in ctx.shape_names}
    for m in ctx.measurements:
        if (m.get("shape") in by_shape and m.get("complete_zlib_bytes") is not None
                and m.get("surface_rms") is not None):
            by_shape[m["shape"]].append(m)
    # entropy stats from E4
    e4_stats = ex.get("conditional_spatial_coding", {}).get("entropy_estimates", [])
    # structural reuse from E3
    e3_rows = ex.get("entropy_structural_compression", {}).get("rows", [])
    reuse_by_shape = {}
    for r in e3_rows:
        if r.get("method") == "grid_q8_dictionary_huffman" and "reuse_fraction" in r:
            reuse_by_shape[r["shape"]] = r["reuse_fraction"]
    rows = []
    for shape in ctx.shape_names:
        desc = ctx.dataset["metadata"][shape]["descriptors"]
        grid = ctx.grid(shape)
        lbs = [bnd.lower_bound_record(shape, desc, eps, grid) for eps in eps_list]
        lb = next(x for x in lbs if abs(x["epsilon"] - 0.025) < 1e-12)
        # strongest conditional geometry lower bound at target epsilon
        cond = lb["conditional_lower_bounds"]
        geom_candidates = [cond["c0_bump_packing"]["bits"], cond["c2_bump_packing"]["bits"]]
        if lb.get("analytic_parameter") and lb["analytic_parameter"].get("bits") is not None:
            geom_candidates.append(lb["analytic_parameter"]["bits"])
        topo_bits = cond["topology_descriptor"]["bits"] or 0.0
        conditional_lb_bits = float(max(geom_candidates) + topo_bits)
        conditional_lb_bytes = conditional_lb_bits / 8.0
        spectral = lb.get("spectral_estimate") or {}
        # entropy-based estimate from best predictor stats
        ests = [e for e in e4_stats if e["shape"] == shape]
        if ests:
            best_e = min(ests, key=lambda e: e["H_cond_bits_per_symbol"] if e.get("H_cond_bits_per_symbol") is not None else 1e18)
            entropy_bits = float(best_e["H_cond_total_bits"] or best_e["H0_total_bits"])
            predictability = float(best_e["predictability_fraction_context"] or 0.0)
            h0 = float(best_e["H0_bits_per_symbol"] or 0.0)
            hcond = float(best_e["H_cond_bits_per_symbol"] or 0.0)
            entropy_predictor = best_e["predictor"]
        else:
            entropy_bits = None; predictability = None; h0 = None; hcond = None; entropy_predictor = None
        statistical_bits = (entropy_bits + topo_bits) if entropy_bits is not None else None
        # practical best target-passing measurement
        meas = by_shape[shape]
        feasible = [m for m in meas if (m.get("surface_rms") is not None and m["surface_rms"] <= TARGET_RMS
                                         and (m.get("surface_max") is None or m["surface_max"] <= TARGET_MAX))]
        best_feas = min(feasible, key=lambda m: (m["complete_zlib_bytes"], m.get("surface_rms") or 1e9)) if feasible else None
        best_any = min([m for m in meas if m.get("complete_zlib_bytes") is not None],
                       key=lambda m: m["complete_zlib_bytes"]) if meas else None
        # baseline USIR d18
        base_rec = ctx.baseline_cache.get((shape, "usir_grid_d18"))
        base_row = base_rec["row"] if base_rec else None
        baseline_bytes = base_row["complete_zlib_bytes"] if base_row else None
        baseline_rms = base_row["metrics"]["surface_rms"] if base_row else None
        # distances (clearly named)
        def ratio(a, b):
            if a is None or b is None or b <= 0:
                return None
            return float(a / b)
        mid_eps = next(x for x in lbs if abs(x["epsilon"] - 0.025) < 1e-12)
        ea = {}
        for e in lbs:
            cond_e = e["conditional_lower_bounds"]
            cand = [cond_e["c0_bump_packing"]["bits"], cond_e["c2_bump_packing"]["bits"]]
            if e.get("analytic_parameter"):
                cand.append(e["analytic_parameter"]["bits"])
            ea[str(e["epsilon"])] = {
                "c0_bump_packing_bits": cond_e["c0_bump_packing"]["bits"],
                "c2_bump_packing_bits": cond_e["c2_bump_packing"]["bits"],
                "analytic_parameter_bits": (e.get("analytic_parameter") or {}).get("bits"),
                "topology_descriptor_bits": cond_e["topology_descriptor"]["bits"],
                "covering_entropy_bits": cond_e["covering_entropy"]["bits"],
                "strongest_conditional_geometry_bits": float(max([x for x in cand if x is not None] or [0.0])),
            }
        row = {
            "shape": shape, "target_epsilon": 0.025,
            "surface_area": desc.get("surface_area"), "curvature_p95_half": lb["curvature_bound_p95_half"],
            "conditional_lower_bounds": {
                "category": "conditional mathematical lower bounds (construction-based, not tight/universal)",
                "c0_bump_packing_bits": cond["c0_bump_packing"]["bits"],
                "c2_bump_packing_bits": cond["c2_bump_packing"]["bits"],
                "analytic_parameter_bound": lb.get("analytic_parameter"),
                "topology_descriptor_bits": topo_bits,
                "strongest_conditional_geometry_bits": float(max(geom_candidates)),
                "strongest_conditional_total_bits": conditional_lb_bits,
                "strongest_conditional_total_bytes": conditional_lb_bytes,
                "covering_entropy_bits": cond["covering_entropy"]["bits"],
                "covering_entropy_resolution_bits": cond["covering_entropy"]["bits"],
                "epsilon_sweep": ea,
            },
            "statistical_estimates": {
                "category": "statistical / empirical estimators (not proven lower bounds)",
                "spectral_entropy_bits": spectral.get("spectral_entropy_bits"),
                "spectral_effective_coefficients": spectral.get("effective_coefficients"),
                "spectral_estimate_bits": spectral.get("estimate_bits"),
                "spectral_estimate_bytes": None if spectral.get("estimate_bits") is None else spectral["estimate_bits"] / 8.0,
                "entropy_estimated_bits": entropy_bits,
                "entropy_estimated_bytes_no_metadata": None if entropy_bits is None else entropy_bits / 8.0,
                "entropy_predictor": entropy_predictor,
                "H0_bits_per_symbol": h0, "H_conditional_bits_per_symbol": hcond,
                "predictability_fraction_context": predictability,
                "structural_reuse_fraction": reuse_by_shape.get(shape),
                "irreducible_conditional_entropy_bits": entropy_bits,
            },
            "practical": {
                "baseline_method": "usir_grid_d18",
                "baseline_complete_zlib_bytes": baseline_bytes,
                "baseline_surface_rms": baseline_rms,
                "best_target_feasible_method": best_feas.get("method") if best_feas else None,
                "best_target_feasible_bytes": best_feas.get("complete_zlib_bytes") if best_feas else None,
                "best_target_feasible_surface_rms": best_feas.get("surface_rms") if best_feas else None,
                "min_bytes_any_accuracy_method": best_any.get("method") if best_any else None,
                "min_bytes_any_accuracy": best_any.get("complete_zlib_bytes") if best_any else None,
                "usir_baseline_bytes_over_conditional_bound": ratio(baseline_bytes, conditional_lb_bytes),
                "best_practical_bytes_over_conditional_bound": ratio(best_feas.get("complete_zlib_bytes") if best_feas else None, conditional_lb_bytes),
                "usir_baseline_bytes_over_statistical_estimate": ratio(baseline_bytes, (statistical_bits / 8.0) if statistical_bits else None),
                "best_practical_bytes_over_statistical_estimate": ratio(best_feas.get("complete_zlib_bytes") if best_feas else None, (statistical_bits / 8.0) if statistical_bits else None),
                "usir_baseline_bytes_over_best_practical": ratio(baseline_bytes, best_feas.get("complete_zlib_bytes") if best_feas else None),
            },
        }
        rows.append(row)
    def mean_of(path_fn):
        vals = [path_fn(r) for r in rows if path_fn(r) is not None]
        return float(np.mean(vals)) if vals else None
    summary = {
        "target_epsilon": 0.025,
        "definitions": {
            "conditional_lower_bounds": "Construction-based lower bounds for specified surface/analytic classes with explicit assumptions; strongest conditional value uses max of applicable bounds plus topology descriptor bits. Not a universal lower bound or tight estimate.",
            "statistical_estimates": "Plug-in/conditional entropy, spectral effective-dimension and structural reuse estimates on finite sampled grids; statistical, model-dependent, and can over/under-estimate true information.",
            "practical": "Actual complete zlib-6 ITG1 serialized bytes measured on the same 14-shape test protocol; empirical achievable upper bounds, not limits.",
        },
        "mean_conditional_total_bytes": mean_of(lambda r: r["conditional_lower_bounds"]["strongest_conditional_total_bytes"]),
        "mean_statistical_entropy_bytes_no_metadata": mean_of(lambda r: r["statistical_estimates"]["entropy_estimated_bytes_no_metadata"]),
        "mean_spectral_estimate_bytes": mean_of(lambda r: r["statistical_estimates"]["spectral_estimate_bytes"]),
        "mean_baseline_bytes": mean_of(lambda r: r["practical"]["baseline_complete_zlib_bytes"]),
        "mean_best_practical_target_bytes": mean_of(lambda r: r["practical"]["best_target_feasible_bytes"]),
        "mean_predictability_fraction_context": mean_of(lambda r: r["statistical_estimates"]["predictability_fraction_context"]),
        "mean_structural_reuse_fraction": mean_of(lambda r: r["statistical_estimates"]["structural_reuse_fraction"]),
        "mean_usir_baseline_over_conditional_bound": mean_of(lambda r: r["practical"]["usir_baseline_bytes_over_conditional_bound"]),
        "mean_best_practical_over_conditional_bound": mean_of(lambda r: r["practical"]["best_practical_bytes_over_conditional_bound"]),
        "mean_usir_baseline_over_best_practical": mean_of(lambda r: r["practical"]["usir_baseline_bytes_over_best_practical"]),
        "note": "Ratios compare measured serialized bytes against conditional or statistical estimates; they are not proofs of optimality or distance to a universal Shannon limit."
    }
    return {"rows": rows, "summary": summary}
