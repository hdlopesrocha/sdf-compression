#!/usr/bin/env python3
"""Experiment suite for Prompt 15 procedural geometry discovery.

Runs all measurements in-session on one deterministic 25-shape shared protocol:
typed grammar semantics, dataset/protocol, primitive rule discovery, symmetry
and repetition discovery/folding, symbolic regression, recursive decomposition,
hybrid residual codes, DAG/e-graph optimization, cross-object library,
offline neural guidance, actual Vulkan/SPIR-V execution, automatic
representation selection against existing codecs, ablations/multiple seeds,
confidence/failure analysis and organic/mechanical group evaluation.
"""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import math
import os
import resource
import statistics
import struct
import subprocess
import sys
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(HERE), str(ROOT / "tools" / "report_prototypes" / "structure"),
           str(ROOT / "tools" / "report_prototypes" / "information_theory"),
           str(ROOT / "tools" / "report_prototypes" / "universal_geometry"),
           str(ROOT / "tools" / "report_prototypes" / "universal_compiler"),
           str(ROOT / "tools" / "report_prototypes" / "compiler"),
           str(ROOT / "tools" / "report_prototypes" / "multiresolution")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pd_dataset as pdd
import pd_grammar as pg
import pd_egraph as pe
import pd_discovery as disc
import pd_semantics as ps
import pd_library as pl
import pd_neural as pn
import pd_gpu as pgpu
import metrics_eval as me
import it_codecs as itc
import model_wrappers as mw

TARGET_RMS = disc.TARGET_RMS
TARGET_MAX = disc.TARGET_MAX
SCHEMA = "pd-procedural-discovery-results-v1"

METRIC_KEYS = [
    "surface_rms", "surface_max", "surface_mean", "surface_p95", "coverage_fraction",
    "normal_mean_deg", "normal_p95_deg", "normal_max_deg",
    "curvature_proxy_mean_abs_error", "curvature_proxy_ref_mean",
    "field_rmse", "field_max", "field_mae", "sign_mismatch_fraction",
    "sign_mismatch_all", "occupancy_iou", "components", "components_ref",
    "components_match", "cavities", "cavities_ref", "cavities_match",
    "topology_exact", "thin_feature_recall", "cpu_eval_us_per_point",
    "target_rms", "target_max", "target_passed", "passed_rms", "passed_max",
    "nonfinite_surface_points",
]


def compact_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: m.get(k) for k in METRIC_KEYS if k in m}
    try:
        out["distortions"] = me.distortion_vector(m)
    except Exception:
        pass
    return out


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return f"<{len(obj)} bytes>"
    return obj


def device_info() -> Dict[str, Any]:
    info = {"vulkan_device": "unknown", "driver": "unknown",
            "backend": "existing universal_compiler gpu runner (Vulkan GLSL/SPIR-V)"}
    try:
        out = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if "deviceName" in line and not info.get("_dev"):
                info["vulkan_device"] = line.split("=", 1)[1].strip(); info["_dev"] = True
            if "driverInfo" in line and not info.get("_drv"):
                info["driver"] = line.split("=", 1)[1].strip(); info["_drv"] = True
    except Exception:
        pass
    info.pop("_dev", None); info.pop("_drv", None)
    info["cpu_count"] = os.cpu_count()
    info["numpy"] = np.__version__
    info["python"] = sys.version.split()[0]
    return info


def production_hashes(root: Path = ROOT) -> Dict[str, Any]:
    paths = []
    for rel in ("src", "include", "shaders", "assets/algorithms"):
        p = root / rel
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".o"):
                    paths.append(f)
        elif p.is_file():
            paths.append(p)
    for rel in ("CMakeLists.txt",):
        p = root / rel
        if p.is_file():
            paths.append(p)
    h = hashlib.sha256(); files = []
    for f in sorted(set(paths)):
        rel = str(f.relative_to(root)); fb = hashlib.sha256(f.read_bytes()).hexdigest()
        h.update(rel.encode()); h.update(fb.encode())
        files.append({"path": rel, "sha256": fb})
    return {"combined_sha256": h.hexdigest(), "file_count": len(files)}


def program_asset_record(prog: pg.ProcProgram, shape: str) -> Dict[str, Any]:
    meta = dict(prog.metadata or {})
    meta.setdefault("name", shape)
    meta["format"] = "PDA1"
    raw = pg.serialize_asset(prog, meta)
    z = zlib.compress(raw, 6)
    st = prog.stats()
    return {
        "nodes": st["nodes"], "parameters": st["parameters"], "definitions": st["definitions"],
        "depth": st["depth"], "guarantee_class": st["guarantee_class"],
        "ops": st["ops"], "program_bytes": st["program_bytes"],
        "asset_raw_bytes": len(raw), "asset_zlib_bytes": len(z),
        "program_sha256": hashlib.sha256(pg.serialize_program(prog)).hexdigest(),
        "asset_sha256": hashlib.sha256(raw).hexdigest(),
    }


def _mean(vals: Sequence[Any]) -> Optional[float]:
    xs = [float(v) for v in vals if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v))]
    return float(np.mean(xs)) if xs else None


def _median(vals: Sequence[Any]) -> Optional[float]:
    xs = [float(v) for v in vals if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v))]
    return float(np.median(xs)) if xs else None


def eval_program_record(prog: pg.ProcProgram, split: Dict[str, Any], shape: str,
                        *, full_test: bool = True) -> Dict[str, Any]:
    val_fast = disc.fast_field_metrics(prog.value_fn(), split, "val")
    test_m = disc.full_metrics(prog, split, "test", full=full_test, timing=True)
    return {"asset": program_asset_record(prog, shape), "val": val_fast,
            "test": compact_metrics(test_m)}


def _group_class_membership(dataset: Dict[str, Any]) -> Dict[str, List[str]]:
    organic = []
    mechanical = []
    for name in dataset["shape_names"]:
        m = dataset["metadata"][name]
        tags = set(m.get("tags", []))
        if name in ("rabbit", "terrain", "procedural_tree", "humanoid_figure", "adversarial_rock") or tags & {"organic", "terrain", "rock", "plant", "human"}:
            organic.append(name)
        if name in ("mechanical_assembly", "aircraft_assembly", "repeated_architecture", "rounded_box", "capsule", "composite_smooth_union", "nested_shell", "mixed_smooth_sharp") or tags & {"mechanical", "aircraft", "architecture", "csg", "sharp"}:
            mechanical.append(name)
    return {"organic": sorted(set(organic)), "mechanical": sorted(set(mechanical))}


def _ground_truth_symmetry(meta: Dict[str, Any], sym: Dict[str, Any]) -> Dict[str, Any]:
    exp = meta.get("expected_symmetry", {}) or {}
    refs = sym.get("reflections", []) or []
    rots = sym.get("rotations", []) or []
    out: Dict[str, Any] = {"expected": exp, "checked": False, "matched": None, "details": {}}
    planes = []
    if "reflection_plane" in exp:
        planes.append(exp["reflection_plane"])
    if "reflection_planes" in exp:
        planes.extend(exp["reflection_planes"])
    axes = []
    if "rotation_axis" in exp:
        axes.append((exp["rotation_axis"], exp.get("rotation_order")))
    if planes:
        out["checked"] = True
        found = 0
        for pl in planes:
            n = np.asarray(pl[:3], dtype=float); n = n / max(float(np.linalg.norm(n)), 1e-12)
            off = float(pl[3]) if len(pl) > 3 else 0.0
            ok = False
            for r in refs:
                rn = np.asarray(r.get("normal", [1, 0, 0]), dtype=float)
                rn = rn / max(float(np.linalg.norm(rn)), 1e-12)
                if abs(abs(float(np.dot(rn, n))) - 1.0) < 0.03 and abs(float(r.get("offset", 0.0)) - off) < 0.04:
                    if float(r.get("rmse", 1e9)) < 0.006:
                        ok = True; break
            found += int(ok)
        out["details"]["reflection_planes_matched"] = found
        out["details"]["reflection_planes_expected"] = len(planes)
        out["matched"] = bool(found == len(planes))
    if axes:
        out["checked"] = True
        ok_all = True
        for ax, order in axes:
            a = np.asarray(ax, dtype=float); a = a / max(float(np.linalg.norm(a)), 1e-12)
            ok = False
            for r in rots:
                ra = np.asarray(r.get("axis", [0, 1, 0]), dtype=float)
                ra = ra / max(float(np.linalg.norm(ra)), 1e-12)
                ord_ok = order is None or r.get("order") == order or abs(float(r.get("angle", 0)) - 2 * math.pi / order) < 0.05
                if abs(abs(float(np.dot(ra, a))) - 1.0) < 0.03 and ord_ok and float(r.get("rmse", 1e9)) < 0.006:
                    ok = True; break
            ok_all = ok_all and ok
        out["details"]["rotation_axes_matched"] = bool(ok_all)
        out["matched"] = bool(out["matched"]) if out.get("matched") is not None else bool(ok_all)
    return out


def _ground_truth_repetition(meta: Dict[str, Any], detections: List[Dict[str, Any]],
                             items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    exp = meta.get("expected_repetition", {}) or {}
    if not exp:
        return {"expected": exp, "checked": False, "matched": None}
    etype = str(exp.get("type", ""))
    ecount = exp.get("count")
    ops = [it.get("op") for it in items]
    matched = False; matched_count = False; matched_type = False
    for d in detections:
        if not d.get("accepted", d.get("accepted", False)):
            pass
        d_type = d.get("type")
        d_count = d.get("count")
        if int(d_count or -1) == int(ecount) if ecount is not None else False:
            matched_count = True
        if etype in ("linear", "grid") and d_type == etype:
            matched_type = True
        if etype == "circular" and d_type == "circular":
            matched_type = True
        if etype == "radial" and d_type == "circular":
            matched_type = True
        if etype in ("recursive", "semantic_bilateral"):
            matched_type = False
        if matched_type and matched_count:
            matched = True
            break
    return {"expected": exp, "checked": True,
            "matched": bool(matched), "type_match": bool(matched_type),
            "count_match": bool(matched_count),
            "detected_count": [d.get("count") for d in detections]}


def redundantize_program(prog: pg.ProcProgram, shape: str) -> pg.ProcProgram:
    """Create a semantically equivalent but intentionally redundant program for
    optimizer/e-graph experiments.  Uses the definitions-free unfolded program."""
    if prog.definitions:
        raise ValueError("redundantize expects definitions-free program")
    order = sorted(disc.reachable_nodes if hasattr(disc, "reachable_nodes") else [])
    # compute reachable locally
    reach = set()
    def mark(i):
        if i in reach:
            return
        reach.add(i)
        for c in prog.nodes[i].children:
            mark(c)
    mark(prog.root)
    order = sorted(reach)
    remap = {old: new for new, old in enumerate(order)}

    def copy_block(offset: int) -> Tuple[List[pg.Node], int]:
        block = []
        for old in order:
            nd = prog.nodes[old]
            ch = tuple(offset + remap[c] for c in nd.children)
            block.append(pg.Node(nd.kind, nd.op, ch, nd.params))
        return block, offset + remap[prog.root]

    nodes, root1 = copy_block(0)
    block2, root2 = copy_block(len(nodes))
    nodes.extend(block2)
    def add(nd: pg.Node) -> int:
        nodes.append(nd)
        return len(nodes) - 1
    n = add(pg.Node("transform", "translate", (root1,), (0.0, 0.0, 0.0)))
    n = add(pg.Node("transform", "rotate", (n,), (1.0, 0.0, 0.0, 0.0)))
    n = add(pg.Node("transform", "scale_uniform", (n,), (1.0,)))
    n = add(pg.Node("math", "add_const", (n,), (0.0,)))
    n = add(pg.Node("math", "scale", (n,), (1.0,)))
    n = add(pg.Node("math", "negate", (n,), ()))
    n = add(pg.Node("math", "negate", (n,), ()))
    u = add(pg.Node("combine", "union", (n, root2), ()))
    su = add(pg.Node("combine", "smooth_union", (u, root1), (1e-12,)))
    return pg.ProcProgram(nodes, su, [], metadata=dict(prog.metadata or {}))


class ProcCodec:
    def __init__(self, shape: str, prog: pg.ProcProgram):
        self.shape_name = shape
        self.prog = prog
        meta = dict(prog.metadata or {}); meta["name"] = shape; meta["format"] = "PDA1"
        self.raw_container = pg.serialize_asset(prog, meta)
        self.family = "procedural"
        self.variant = str(meta.get("strategy", "procedural"))
        self.decode_sec = 0.0; self.encode_sec = 0.0; self.config = {}

    def field(self, P: np.ndarray) -> np.ndarray:
        return self.prog.evaluate(P)

    def serialize(self) -> Dict[str, Any]:
        raw = self.raw_container
        z = zlib.compress(raw, 6)
        return {"raw_bytes": len(raw), "zlib_bytes": len(z),
                "header_bytes": 0, "payload_bytes": len(raw),
                "container_sha256": hashlib.sha256(raw).hexdigest()}


# ===========================================================================
# Main experiment driver
# ===========================================================================
def run_experiments(seed: int = 20261230, log=print,
                    shape_subset: Optional[Sequence[str]] = None,
                    skip_gpu: bool = False,
                    skip_multiseed: bool = False,
                    skip_neural_guided: bool = False) -> Dict[str, Any]:
    t_start = time.perf_counter()
    log("[E2] building shared benchmark dataset")
    dataset = pdd.build_dataset()
    names = list(shape_subset) if shape_subset else list(dataset["shape_names"])
    splits = {n: dataset["shapes"][n] for n in names}
    meta = {n: dataset["metadata"][n] for n in names}
    # Ensure names in dataset metadata for subset
    dataset_summary = pdd.dataset_summary(dataset)
    if shape_subset:
        dataset_summary["shape_names"] = names
        dataset_summary["shape_count"] = len(names)
        dataset_summary["shapes"] = {n: dataset_summary["shapes"][n] for n in names}
    groups = _group_class_membership(dataset)
    groups = {k: [n for n in v if n in names] for k, v in groups.items()}

    # State kept in memory for downstream experiments
    base_progs: Dict[str, pg.ProcProgram] = {}
    base_info: Dict[str, Any] = {}
    base_records: Dict[str, Any] = {}
    unfolded_progs: Dict[str, pg.ProcProgram] = {}
    final_progs: Dict[str, pg.ProcProgram] = {}
    final_records: Dict[str, Any] = {}
    sym_infos: Dict[str, Any] = {}
    sym_summaries: Dict[str, Any] = {}
    sym_fold_results: Dict[str, Any] = {}
    rep_fold_results: Dict[str, Any] = {}
    sym_variant_progs: Dict[str, pg.ProcProgram] = {}
    rep_variant_progs: Dict[str, pg.ProcProgram] = {}
    sym_variant_records: Dict[str, Any] = {}
    rep_variant_records: Dict[str, Any] = {}
    final_variant_name: Dict[str, str] = {}
    symbolic_progs: Dict[str, pg.ProcProgram] = {}
    symbolic_info: Dict[str, Any] = {}
    symbolic_records: Dict[str, Any] = {}
    recursive_progs: Dict[str, pg.ProcProgram] = {}
    recursive_info: Dict[str, Any] = {}
    recursive_records: Dict[str, Any] = {}
    hybrid_progs: Dict[str, pg.ProcProgram] = {}
    hybrid_info: Dict[str, Any] = {}
    hybrid_records: Dict[str, Any] = {}
    grid_res_records: Dict[str, Any] = {}

    # ------------------------------------------------------------------ E1
    log("[E1] grammar semantics, serialization and malformed-stream rejection")
    t0 = time.perf_counter()
    suite = ps.semantic_suite()
    cov = ps.coverage_summary(suite)
    probe = np.random.default_rng(11).uniform(-0.45, 0.45, size=(24, 3))
    suite_rows = {}
    all_ok = True
    for sname, prog in suite.items():
        r = ps.verify_program_roundtrip(prog, probe)
        r["guarantee_class"] = prog.guarantee_class()
        suite_rows[sname] = r
        all_ok = all_ok and r["roundtrip_ok"] and r["evaluated_finite"]
    catalog = ps.op_catalog()
    class_counts = Counter(r["class"] for r in catalog)
    kind_counts = Counter(r["kind"] for r in catalog)
    malformed = ps.malformed_programs(pg.serialize_program(suite["primitive_ellipsoid"]))
    malformed_rejected = 0; malformed_details = []
    for mname, data in malformed:
        try:
            pg.deserialize_program(data)
            rejected = False
        except Exception as exc:
            rejected = True
        malformed_rejected += int(rejected)
        malformed_details.append({"case": mname, "rejected": rejected})
    E1 = {
        "ops_count": len(catalog), "kind_counts": dict(kind_counts),
        "semantic_class_counts": dict(class_counts), "catalog": catalog,
        "suite_programs": len(suite), "suite_all_valid": bool(all_ok),
        "coverage": cov, "suite_results": suite_rows,
        "malformed_cases": len(malformed), "malformed_rejected": malformed_rejected,
        "malformed_details": malformed_details,
        "exact_vs_approximate_note": "Every (kind, op) declares exact_sdf, conservative_sdf, approximate_sdf, generic_implicit or residual semantics; zero-set validity and distance validity are explicit and not conflated.",
        "runtime_sec": time.perf_counter() - t0,
    }

    # ------------------------------------------------------------------ E2
    log("[E2] dataset and protocol summary")
    E2 = {
        "dataset_summary": dataset_summary,
        "groups": groups,
        "protocol": {
            "split_policy": "discovery uses separate surface_fit + train-surface points only; validation selects models; test is reported once",
            "target_surface_rms": TARGET_RMS, "target_surface_max": TARGET_MAX,
            "surface_metric": "|f(P)| / max(||grad f||, 0.05) on reference surface test points",
            "topology_grid": "14^3 shared grid; 6-connected components and cavities",
            "complete_bytes": "PDA1 procedural asset or ITG1 existing codec container, raw and zlib-6 complete bytes including headers/metadata/tables/CRC",
            "same_experiment_baselines": "all procedural methods and existing codecs are evaluated on identical splits/test points/metrics",
        },
    }

    # ------------------------------------------------------------------ E3
    log("[E3] automatic primitive/rule discovery on benchmark shapes")
    t0 = time.perf_counter()
    E3_rows = []
    for idx, name in enumerate(names):
        sp = splits[name]
        res = disc.discover_primitives_strategy(
            sp, seed=seed, include_symmetry=False, include_repetition=False,
            max_candidates=120, max_primitives=14)
        prog = res["program"]
        base_progs[name] = prog
        info = res["info"]
        base_info[name] = info
        unfolded = disc.build_program_from_items(info["items"], name, "primitive_unfolded")
        unfolded_progs[name] = unfolded
        rec = eval_program_record(prog, sp, name, full_test=True)
        base_records[name] = rec
        vals = rec["val"]; test = rec["test"]
        E3_rows.append({
            "shape": name, "category": meta[name]["category"],
            "tags": meta[name]["tags"],
            "assigned_groups": [g for g, members in groups.items() if name in members],
            "primitives": info["chosen_primitive_count"],
            "candidate_count_raw": info["candidate_count_raw"],
            "candidate_count_kept": info["candidate_count_kept"],
            "pool": info.get("pool_name"), "starts_tried": info.get("starts_tried"),
            "fit_time_sec": info["fit_time_sec"],
            "assemble_time_sec": info["assemble_time_sec"],
            "discovery_time_sec": info["discovery_time_sec"],
            "prefixes": info["prefixes"],
            "asset": rec["asset"], "val": {k: vals.get(k) for k in ("surface_rms", "surface_max", "field_rmse", "sign_mismatch", "nonfinite")},
            "test": {k: test.get(k) for k in ("surface_rms", "surface_max", "field_rmse", "sign_mismatch_fraction", "topology_exact", "components", "components_match", "cavities", "cavities_match", "thin_feature_recall", "normal_mean_deg", "cpu_eval_us_per_point", "target_passed", "passed_rms", "passed_max")},
            "guarantee_class": rec["asset"]["guarantee_class"],
            "ops": rec["asset"]["ops"],
        })
        log(f"    {name:26s} prim={info['chosen_primitive_count']:2d} test_rms={test['surface_rms']:.4f} bytes={rec['asset']['asset_zlib_bytes']:5d} t={res['info']['discovery_time_sec']:.2f}s")
    E3_agg = {
        "shape_count": len(E3_rows),
        "mean_primitives": _mean([r["primitives"] for r in E3_rows]),
        "mean_asset_raw_bytes": _mean([r["asset"]["asset_raw_bytes"] for r in E3_rows]),
        "mean_asset_zlib_bytes": _mean([r["asset"]["asset_zlib_bytes"] for r in E3_rows]),
        "mean_val_surface_rms": _mean([r["val"]["surface_rms"] for r in E3_rows]),
        "mean_test_surface_rms": _mean([r["test"]["surface_rms"] for r in E3_rows]),
        "mean_test_surface_max": _mean([r["test"]["surface_max"] for r in E3_rows]),
        "test_target_passed": int(sum(1 for r in E3_rows if r["test"]["target_passed"])),
        "val_target_passed": int(sum(1 for r in E3_rows if (r["val"]["surface_rms"] <= TARGET_RMS and r["val"]["surface_max"] <= TARGET_MAX))),
        "topology_exact_test": int(sum(1 for r in E3_rows if r["test"]["topology_exact"])),
        "mean_discovery_time_sec": _mean([r["discovery_time_sec"] for r in E3_rows]),
        "total_discovery_time_sec": float(sum(r["discovery_time_sec"] for r in E3_rows)),
        "primitives_histogram": dict(Counter(r["primitives"] for r in E3_rows)),
        "pool_counts": dict(Counter(str(r["pool"]) for r in E3_rows)),
    }
    E3 = {"rows": E3_rows, "aggregates": E3_agg, "runtime_sec": time.perf_counter() - t0}

    # ------------------------------------------------------------------ E4
    log("[E4] symmetry/repetition/transform discovery and folding")
    t0 = time.perf_counter()
    E4_rows = []
    for name in names:
        sp = splits[name]
        prog = base_progs[name]
        items = base_info[name]["items"]
        sym_info = disc.detect_symmetry(sp)
        sym_infos[name] = sym_info
        sym_sum = disc.summarize_symmetry(sym_info)
        sym_summaries[name] = sym_sum
        sym_fold = disc.fold_symmetry_program(prog, items, sp, sym_info)
        sym_fold_results[name] = sym_fold
        rep_fold = disc.fold_repetition_program(prog, items, sp)
        rep_fold_results[name] = rep_fold
        sym_prog = sym_fold.get("program", prog)
        rep_prog = rep_fold.get("program", prog)
        sym_variant_progs[name] = sym_prog
        rep_variant_progs[name] = rep_prog
        # evaluate variants for ablation/test records
        if sym_fold.get("accepted"):
            sym_variant_records[name] = eval_program_record(sym_prog, sp, name, full_test=True)
        else:
            sym_variant_records[name] = base_records[name]
        if rep_fold.get("accepted"):
            rep_variant_records[name] = eval_program_record(rep_prog, sp, name, full_test=True)
        else:
            rep_variant_records[name] = base_records[name]
        # choose final: among base, sym folded, rep folded by validation objective
        choices = [("base", prog, base_records[name])]
        if sym_fold.get("accepted"):
            choices.append(("symmetry_folded", sym_prog, sym_variant_records[name]))
        if rep_fold.get("accepted"):
            choices.append(("repetition_folded", rep_prog, rep_variant_records[name]))
        def val_obj(rec):
            v = rec["val"]
            return (v["surface_rms"] + 0.25 * v["field_rmse"] + 0.02 * v["sign_mismatch"] +
                    1.8e-5 * rec["asset"]["asset_raw_bytes"])
        best_name, best_prog, best_rec = min(choices, key=lambda x: val_obj(x[2]))
        final_variant_name[name] = best_name
        final_progs[name] = best_prog
        final_records[name] = best_rec
        sym_gt = _ground_truth_symmetry(meta[name], sym_info)
        rep_gt = _ground_truth_repetition(meta[name], rep_fold.get("detections", []), items)
        E4_rows.append({
            "shape": name,
            "symmetry_summary": sym_sum,
            "symmetry_ground_truth": sym_gt,
            "symmetry_folding": {k: v for k, v in sym_fold.items() if k != "program"},
            "repetition_folding": {k: v for k, v in rep_fold.items() if k != "program"},
            "repetition_ground_truth": rep_gt,
            "final_variant_selected": best_name,
            "final_asset": best_rec["asset"],
            "final_val": {k: best_rec["val"].get(k) for k in ("surface_rms", "surface_max", "field_rmse", "sign_mismatch")},
            "final_test": {k: best_rec["test"].get(k) for k in ("surface_rms", "surface_max", "field_rmse", "sign_mismatch_fraction", "topology_exact", "target_passed", "cpu_eval_us_per_point")},
            "symmetry_runtime_sec": sym_info.get("runtime_sec"),
        })
        log(f"    {name:26s} final={best_name:18s} sym_fold={sym_fold.get('accepted')} rep_fold={rep_fold.get('accepted')} bytes={best_rec['asset']['asset_zlib_bytes']:5d} rms={best_rec['test']['surface_rms']:.4f}")
    dets_all = [d for r in E4_rows for d in r["repetition_folding"].get("detections", [])]
    sym_checked = [r for r in E4_rows if r["symmetry_ground_truth"]["checked"]]
    rep_checked = [r for r in E4_rows if r["repetition_ground_truth"]["checked"]]
    E4_agg = {
        "mean_symmetry_runtime_sec": _mean([r["symmetry_runtime_sec"] for r in E4_rows]),
        "total_symmetry_runtime_sec": float(sum(r["symmetry_runtime_sec"] or 0 for r in E4_rows)),
        "shapes_with_detected_reflection": int(sum(1 for r in E4_rows if r["symmetry_summary"]["best_reflection"] is not None)),
        "shapes_with_detected_rotation": int(sum(1 for r in E4_rows if r["symmetry_summary"]["best_rotation"] is not None)),
        "symmetry_ground_truth_checked": len(sym_checked),
        "symmetry_ground_truth_matched": int(sum(1 for r in sym_checked if r["symmetry_ground_truth"]["matched"])),
        "symmetry_folding_attempted": int(sum(1 for r in E4_rows if r["symmetry_folding"].get("attempted"))),
        "symmetry_folding_accepted": int(sum(1 for r in E4_rows if r["symmetry_folding"].get("accepted"))),
        "symmetry_asset_bytes_saved_accepted": int(sum(r["symmetry_folding"].get("asset_bytes_saved", 0) or 0 for r in E4_rows if r["symmetry_folding"].get("accepted"))),
        "repetition_detections": len(dets_all),
        "repetition_detections_accepted": int(sum(1 for d in dets_all if d.get("accepted"))),
        "repetition_folding_attempted": int(sum(1 for r in E4_rows if r["repetition_folding"].get("attempted"))),
        "repetition_folding_accepted": int(sum(1 for r in E4_rows if r["repetition_folding"].get("accepted"))),
        "repetition_asset_bytes_saved_accepted": int(sum(r["repetition_folding"].get("asset_bytes_saved", 0) or 0 for r in E4_rows if r["repetition_folding"].get("accepted"))),
        "repetition_ground_truth_checked": len(rep_checked),
        "repetition_ground_truth_matched": int(sum(1 for r in rep_checked if r["repetition_ground_truth"]["matched"])),
        "repetition_type_matched": int(sum(1 for r in rep_checked if r["repetition_ground_truth"]["type_match"])),
        "repetition_count_matched": int(sum(1 for r in rep_checked if r["repetition_ground_truth"]["count_match"])),
        "final_variant_counts": dict(Counter(r["final_variant_selected"] for r in E4_rows)),
        "mean_final_asset_zlib_bytes": _mean([r["final_asset"]["asset_zlib_bytes"] for r in E4_rows]),
        "mean_final_test_surface_rms": _mean([r["final_test"]["surface_rms"] for r in E4_rows]),
        "final_test_target_passed": int(sum(1 for r in E4_rows if r["final_test"]["target_passed"])),
    }
    E4 = {"rows": E4_rows, "aggregates": E4_agg, "runtime_sec": time.perf_counter() - t0}

    # ------------------------------------------------------------------ E5
    log("[E5] symbolic regression (sparse polynomial, Fourier, RBF, radial spline)")
    t0 = time.perf_counter()
    E5_rows = []
    for name in names:
        sp = splits[name]
        res = disc.symbolic_regression(sp, seed=seed)
        prog = res["program"]; info = res["info"]
        symbolic_progs[name] = prog; symbolic_info[name] = info
        rec = eval_program_record(prog, sp, name, full_test=True)
        symbolic_records[name] = rec
        E5_rows.append({
            "shape": name, "family": info.get("family"),
            "selected_record": info.get("selected_record"),
            "family_best": info.get("family_best"),
            "candidates": info.get("candidates"),
            "discovery_time_sec": info.get("discovery_time_sec"),
            "asset": rec["asset"], "val": {k: rec["val"].get(k) for k in ("surface_rms", "surface_max", "field_rmse", "sign_mismatch")},
            "test": {k: rec["test"].get(k) for k in ("surface_rms", "surface_max", "field_rmse", "sign_mismatch_fraction", "topology_exact", "target_passed")},
        })
    E5 = {"rows": E5_rows, "aggregates": {
        "shape_count": len(E5_rows),
        "selected_family_counts": dict(Counter(r["family"] for r in E5_rows)),
        "mean_asset_zlib_bytes": _mean([r["asset"]["asset_zlib_bytes"] for r in E5_rows]),
        "mean_val_surface_rms": _mean([r["val"]["surface_rms"] for r in E5_rows]),
        "mean_test_surface_rms": _mean([r["test"]["surface_rms"] for r in E5_rows]),
        "test_target_passed": int(sum(1 for r in E5_rows if r["test"]["target_passed"])),
        "mean_discovery_time_sec": _mean([r["discovery_time_sec"] for r in E5_rows]),
        "candidate_count": int(sum(len(r["candidates"] or []) for r in E5_rows)),
    }, "runtime_sec": time.perf_counter() - t0}

    # ------------------------------------------------------------------ E6
    log("[E6] recursive decomposition and geometric grammars")
    t0 = time.perf_counter()
    E6_rows = []
    for name in names:
        sp = splits[name]
        res = disc.recursive_decomposition(sp, max_depth=3, seed=seed)
        prog = res["program"]; info = res["info"]
        recursive_progs[name] = prog; recursive_info[name] = info
        rec = eval_program_record(prog, sp, name, full_test=True)
        recursive_records[name] = rec
        E6_rows.append({
            "shape": name, "selected_depth": info.get("selected_depth"),
            "selected_primitive_count": info.get("selected_primitive_count"),
            "records": info.get("records"), "discovery_time_sec": info.get("discovery_time_sec"),
            "asset": rec["asset"], "val": {k: rec["val"].get(k) for k in ("surface_rms", "surface_max", "field_rmse")},
            "test": {k: rec["test"].get(k) for k in ("surface_rms", "surface_max", "field_rmse", "topology_exact", "target_passed")},
        })
    E6 = {"rows": E6_rows, "aggregates": {
        "shape_count": len(E6_rows),
        "depth_counts": dict(Counter(str(r["selected_depth"]) for r in E6_rows)),
        "mean_asset_zlib_bytes": _mean([r["asset"]["asset_zlib_bytes"] for r in E6_rows]),
        "mean_test_surface_rms": _mean([r["test"]["surface_rms"] for r in E6_rows]),
        "test_target_passed": int(sum(1 for r in E6_rows if r["test"]["target_passed"])),
        "mean_discovery_time_sec": _mean([r["discovery_time_sec"] for r in E6_rows]),
    }, "runtime_sec": time.perf_counter() - t0}

    # ------------------------------------------------------------------ E7
    log("[E7] hybrid procedural + residual codes")
    t0 = time.perf_counter()
    E7_rows = []
    for name in names:
        sp = splits[name]
        base_prog = final_progs[name]
        sweep = disc.hybrid_residual_sweep(base_prog, sp, patch_counts=(0, 1, 2, 4, 8), seed=seed)
        sel_prog = sweep["program"]
        hybrid_progs[name] = sel_prog; hybrid_info[name] = sweep
        # full test for selected local residual program
        sel_rec = eval_program_record(sel_prog, sp, name, full_test=True)
        hybrid_records[name] = sel_rec
        # grid residual comparison using existing composite residual codec
        base_codec = ProcCodec(name, base_prog)
        grid_rows = []
        for rn, rb in ((8, 6), (12, 6)):
            try:
                comp = mw.build_composite_residual(name, base_codec, sp["_fn"],
                                                   residual_n=rn, residual_bits=rb)
                codec = comp["codec"]
                vs = me.evaluate_field_fn(codec.field, sp, part="test", full=True, timing=True)
                vv = me.evaluate_field_fn(codec.field, sp, part="val", full=False, timing=False)
                stats = comp["serialized"]
                grid_rows.append({"residual_n": rn, "residual_bits": rb,
                                  "raw_bytes": stats.get("raw_bytes"), "zlib_bytes": stats.get("zlib_bytes"),
                                  "val": {k: vv.get(k) for k in ("surface_rms", "surface_max", "field_rmse", "sign_mismatch_fraction")},
                                  "test": compact_metrics(vs), "encode_sec": comp.get("encode_sec")})
            except Exception as exc:
                grid_rows.append({"residual_n": rn, "residual_bits": rb, "error": str(exc)})
        grid_res_records[name] = grid_rows
        E7_rows.append({
            "shape": name, "base_asset": program_asset_record(base_prog, name),
            "selected_local": sweep["selected"], "records": sweep["records"],
            "selected_local_asset": sel_rec["asset"],
            "selected_local_val": {k: sel_rec["val"].get(k) for k in ("surface_rms", "surface_max", "field_rmse")},
            "selected_local_test": {k: sel_rec["test"].get(k) for k in ("surface_rms", "surface_max", "field_rmse", "topology_exact", "target_passed")},
            "grid_residual": grid_rows, "sweep_time_sec": sweep["sweep_time_sec"],
        })
    E7 = {"rows": E7_rows, "aggregates": {
        "shape_count": len(E7_rows),
        "selected_patch_counts": dict(Counter(str(r["selected_local"]["patches"]) for r in E7_rows)),
        "base_mean_zlib_bytes": _mean([r["base_asset"]["asset_zlib_bytes"] for r in E7_rows]),
        "selected_local_mean_zlib_bytes": _mean([r["selected_local_asset"]["asset_zlib_bytes"] for r in E7_rows]),
        "base_mean_test_rms": _mean([r["base_asset"] and final_records[r["shape"]]["test"]["surface_rms"] for r in E7_rows]),
        "selected_local_mean_test_rms": _mean([r["selected_local_test"]["surface_rms"] for r in E7_rows]),
        "local_test_passed": int(sum(1 for r in E7_rows if r["selected_local_test"]["target_passed"])),
        "grid_residual_mean_zlib_bytes": _mean([g.get("zlib_bytes") for r in E7_rows for g in r["grid_residual"] if g.get("zlib_bytes") is not None]),
        "grid_residual_mean_test_rms": _mean([g.get("test", {}).get("surface_rms") for r in E7_rows for g in r["grid_residual"] if g.get("test", {}).get("surface_rms") is not None]),
    }, "runtime_sec": time.perf_counter() - t0}

    # ------------------------------------------------------------------ E8
    log("[E8] optimization, DAG sharing and bounded e-graphs")
    t0 = time.perf_counter()
    E8_rows = []
    rng_probe = np.random.default_rng(8802)
    P_opt = rng_probe.uniform(-0.55, 0.55, size=(128, 3))
    for name in names:
        sp = splits[name]
        unfolded = unfolded_progs[name]
        red = redundantize_program(unfolded, name)
        f_ref = red.evaluate(P_opt)
        # linear optimizer only
        opt_lin, lin_stats = pg.optimize_program(red)
        f_lin = opt_lin.evaluate(P_opt)
        max_lin = float(np.max(np.abs(f_lin - f_ref))) if np.all(np.isfinite(f_lin)) else float("inf")
        lin_asset = program_asset_record(opt_lin, name)
        # linear + e-graph pipeline
        eg_res = disc.optimize_program_pipeline(red, use_egraph=True)
        eg_prog = eg_res["program"]
        eg_asset = program_asset_record(eg_prog, name)
        red_asset = program_asset_record(red, name)
        # direct optimization of delivered final program
        direct = disc.optimize_program_pipeline(final_progs[name], use_egraph=True)
        direct_asset = program_asset_record(direct["program"], name)
        E8_rows.append({
            "shape": name,
            "redundant": {"nodes": red_asset["nodes"], "raw_bytes": red_asset["asset_raw_bytes"],
                          "zlib_bytes": red_asset["asset_zlib_bytes"]},
            "linear_only": {"nodes": lin_asset["nodes"], "raw_bytes": lin_asset["asset_raw_bytes"],
                            "zlib_bytes": lin_asset["asset_zlib_bytes"],
                            "max_abs_diff": max_lin, "equivalent": bool(max_lin < 1e-3),
                            "stats": lin_stats},
            "with_egraph": {"nodes": eg_asset["nodes"], "raw_bytes": eg_asset["asset_raw_bytes"],
                            "zlib_bytes": eg_asset["asset_zlib_bytes"],
                            "equivalent": bool(eg_res["equivalent"]),
                            "max_abs_diff": eg_res["max_abs_diff"],
                            "egraph": {k: v for k, v in (eg_res.get("egraph") or {}).items()},
                            "runtime_sec": eg_res["runtime_sec"]},
            "direct_final": {"before_raw": program_asset_record(final_progs[name], name)["asset_raw_bytes"],
                             "after_raw": direct_asset["asset_raw_bytes"],
                             "before_zlib": program_asset_record(final_progs[name], name)["asset_zlib_bytes"],
                             "after_zlib": direct_asset["asset_zlib_bytes"],
                             "equivalent": bool(direct["equivalent"]),
                             "max_abs_diff": direct["max_abs_diff"]},
        })
    for row in E8_rows:
        for k in ("redundant", "linear_only", "with_egraph"):
            row[k]["raw_bytes_saved"] = row["redundant"]["raw_bytes"] - row[k]["raw_bytes"]
            row[k]["zlib_bytes_saved"] = row["redundant"]["zlib_bytes"] - row[k]["zlib_bytes"]
    E8 = {"rows": E8_rows, "aggregates": {
        "shape_count": len(E8_rows),
        "redundant_nodes_mean": _mean([r["redundant"]["nodes"] for r in E8_rows]),
        "linear_nodes_mean": _mean([r["linear_only"]["nodes"] for r in E8_rows]),
        "egraph_nodes_mean": _mean([r["with_egraph"]["nodes"] for r in E8_rows]),
        "redundant_raw_mean": _mean([r["redundant"]["raw_bytes"] for r in E8_rows]),
        "linear_raw_mean": _mean([r["linear_only"]["raw_bytes"] for r in E8_rows]),
        "egraph_raw_mean": _mean([r["with_egraph"]["raw_bytes"] for r in E8_rows]),
        "redundant_zlib_mean": _mean([r["redundant"]["zlib_bytes"] for r in E8_rows]),
        "linear_zlib_mean": _mean([r["linear_only"]["zlib_bytes"] for r in E8_rows]),
        "egraph_zlib_mean": _mean([r["with_egraph"]["zlib_bytes"] for r in E8_rows]),
        "linear_raw_saved_total": int(sum(r["linear_only"]["raw_bytes_saved"] for r in E8_rows)),
        "egraph_raw_saved_total": int(sum(r["with_egraph"]["raw_bytes_saved"] for r in E8_rows)),
        "linear_zlib_saved_total": int(sum(r["linear_only"]["zlib_bytes_saved"] for r in E8_rows)),
        "egraph_zlib_saved_total": int(sum(r["with_egraph"]["zlib_bytes_saved"] for r in E8_rows)),
        "all_equivalent": bool(all(r["linear_only"]["equivalent"] and r["with_egraph"]["equivalent"] for r in E8_rows)),
        "direct_final_bytes_saved_total": int(sum(r["direct_final"]["before_raw"] - r["direct_final"]["after_raw"] for r in E8_rows)),
        "rewrites_total": dict(sum((Counter(r["with_egraph"]["egraph"].get("rewrites_applied", {})) for r in E8_rows), Counter())),
    }, "runtime_sec": time.perf_counter() - t0}

    # ------------------------------------------------------------------ E9
    log("[E9] cross-object procedural library")
    t0 = time.perf_counter()
    full_lib = pl.build_skeleton_library(
        {n: unfolded_progs[n] for n in names},
        metadata={n: {"strategy": "primitive_unfolded"} for n in names})
    lib_json = {k: v for k, v in full_lib.items() if k not in ("container", "skeletons", "verify_by_shape")}
    # held-out split: deterministic hash of shape names
    order_hash = sorted(names, key=lambda n: hashlib.sha256(n.encode()).hexdigest())
    split_idx = max(1, int(round(0.68 * len(order_hash))))
    train_names = order_hash[:split_idx]; held_names = order_hash[split_idx:]
    train_progs = {n: unfolded_progs[n] for n in train_names}
    held_progs = {n: unfolded_progs[n] for n in held_names}
    train_lib = pl.build_skeleton_library(train_progs, metadata={n: {"strategy": "primitive_unfolded"} for n in train_names})
    train_table = train_lib["skeletons"]
    held_lib = pl.build_skeleton_library(held_progs, metadata={n: {"strategy": "primitive_unfolded"} for n in held_names},
                                         base_skeletons=train_table, include_inline=True)
    held_indep_z = sum(held_lib["independent_by_shape"][n]["zlib_bytes"] for n in held_names)
    held_table_bytes = len(pl._pack_skeleton_table(list(train_table.values())))
    held_incremental_z = held_lib["library_zlib_bytes"]
    # compare heldout programs with definitions-free assets vs library inline
    E9 = {
        "full_library": lib_json,
        "heldout_split": {
            "train_shapes": train_names, "heldout_shapes": held_names,
            "train_unique_skeletons": train_lib["unique_skeletons"],
            "heldout_shapes_reusing_train_skeleton": held_lib["shapes_reusing_shared_skeleton"],
            "heldout_reuse_fraction": held_lib["reuse_fraction"],
            "heldout_independent_bytes_raw": sum(held_lib["independent_by_shape"][n]["raw_bytes"] for n in held_names),
            "heldout_independent_bytes_zlib": held_indep_z,
            "heldout_library_container_raw": held_lib["library_raw_bytes"],
            "heldout_library_container_zlib": held_lib["library_zlib_bytes"],
            "train_skeleton_table_bytes": held_table_bytes,
            "heldout_incremental_raw_bytes_est_excluding_shared_table": int(held_lib["library_raw_bytes"] - held_table_bytes),
            "heldout_bytes_saved_raw_total_container": int(sum(held_lib["independent_by_shape"][n]["raw_bytes"] for n in held_names) - held_lib["library_raw_bytes"]),
            "heldout_bytes_saved_zlib_total_container": held_indep_z - held_lib["library_zlib_bytes"],
            "heldout_verified_reconstruction": held_lib["verified_reconstruction"],
        },
        "primitive_templates": pl.primitive_template_analysis(
            {n: unfolded_progs[n] for n in names}, quant_steps=(0.0, 0.01, 0.02, 0.05)),
        "runtime_sec": time.perf_counter() - t0,
    }

    # ------------------------------------------------------------------ E10
    log("[E10] offline neural guidance (no runtime neural inference)")
    t0 = time.perf_counter()
    neural = pn.train_guidance_model(seed=seed, n_per_class=80, epochs=100)
    model = neural.pop("model")
    bench_guidance = pn.evaluate_benchmark_guidance(dataset, model)
    guided_rows = []
    if not skip_neural_guided:
        for name in names:
            sp = splits[name]
            Pdisc, _ = disc.discovery_cloud(sp)
            probs = model.predict_proba(pn.cloud_features(Pdisc)[None, :])[0]
            top_idx = list(np.argsort(probs)[::-1])
            top_ops = [pn.OPS[int(i)] for i in top_idx[:4]]
            t1 = time.perf_counter()
            res = disc.discover_primitives_strategy(
                sp, seed=seed, include_symmetry=False, include_repetition=False,
                allowed_ops=top_ops, max_candidates=90, max_primitives=14,
                neural_priority={op: float(probs[pn.OP_TO_IDX[op]]) for op in top_ops})
            dt = time.perf_counter() - t1
            prog = res["program"]
            vm = disc.fast_field_metrics(prog.value_fn(), sp, "val")
            tm = disc.fast_field_metrics(prog.value_fn(), sp, "test")
            asset = program_asset_record(prog, name)
            base_r = base_records[name]
            guided_rows.append({
                "shape": name, "allowed_top_ops": top_ops,
                "top_probs": [float(probs[int(i)]) for i in top_idx[:4]],
                "guided_time_sec": dt, "primitives": res["info"]["chosen_primitive_count"],
                "asset_zlib_bytes": asset["asset_zlib_bytes"],
                "val_surface_rms": vm["surface_rms"],
                "test_surface_rms": tm["surface_rms"], "test_surface_max": tm["surface_max"],
                "pass_test": bool(tm["surface_rms"] <= TARGET_RMS and tm["surface_max"] <= TARGET_MAX),
                "unguided_time_sec": base_info[name]["discovery_time_sec"],
                "unguided_asset_zlib_bytes": base_r["asset"]["asset_zlib_bytes"],
                "unguided_test_rms": base_r["test"]["surface_rms"],
                "val_delta": float(vm["surface_rms"] - base_r["val"]["surface_rms"]),
                "test_delta": float(tm["surface_rms"] - base_r["test"]["surface_rms"]),
                "bytes_delta": int(asset["asset_zlib_bytes"] - base_r["asset"]["asset_zlib_bytes"]),
                "time_delta_sec": float(dt - base_info[name]["discovery_time_sec"]),
            })
    E10 = {
        "model": neural,
        "synthetic_confusion_matrix": neural.get("confusion_matrix"),
        "benchmark_guidance": bench_guidance,
        "guided_discovery_rows": guided_rows,
        "aggregates": {
            "shape_count": len(guided_rows),
            "guided_mean_time_sec": _mean([r["guided_time_sec"] for r in guided_rows]),
            "unguided_mean_time_sec": _mean([r["unguided_time_sec"] for r in guided_rows]),
            "guided_mean_test_rms": _mean([r["test_surface_rms"] for r in guided_rows]),
            "unguided_mean_test_rms": _mean([r["unguided_test_rms"] for r in guided_rows]),
            "guided_pass_test": int(sum(1 for r in guided_rows if r["pass_test"])),
            "guided_mean_asset_zlib_bytes": _mean([r["asset_zlib_bytes"] for r in guided_rows]),
            "unguided_mean_asset_zlib_bytes": _mean([r["unguided_asset_zlib_bytes"] for r in guided_rows]),
            "guided_regressions_over_0.01_rms": int(sum(1 for r in guided_rows if r["test_delta"] > 0.01)),
            "runtime_neural_parameters_in_program": 0,
        },
        "runtime_sec": time.perf_counter() - t0,
    }

    # ------------------------------------------------------------------ E11
    log("[E11] Vulkan/SPIR-V GPU compilation and execution of procedural programs")
    t0 = time.perf_counter()
    E11_rows = []
    if skip_gpu:
        log("    (GPU skipped by flag)")
    else:
        for name in names:
            sp = splits[name]
            prog = final_progs[name]
            g = pgpu.measure_program_gpu(prog, name, width=64, height=48, iters=2, warmup=1,
                                         include_radv=True, include_render=True)
            row = {
                "shape": name,
                "eval_ok": bool(g["eval"].get("ok")), "march_ok": bool(g["march"].get("ok")),
                "field_source_bytes": g.get("field_source_bytes"),
                "eval": {k: g["eval"].get(k) for k in ("ok", "source_bytes", "compile_ms", "spv_bytes", "valid", "gpu_ms_median", "gpu_ns_per_item", "cpu_gpu_max_abs_diff", "cpu_gpu_mean_abs_diff", "cpu_gpu_rms_diff", "finite_gpu", "error")},
                "march": {k: g["march"].get(k) for k in ("ok", "source_bytes", "compile_ms", "spv_bytes", "valid", "gpu_ms_median", "gpu_ms_min", "hit_fraction_gpu", "hit_fraction_cpu", "hit_mask_iou", "depth_mae", "depth_max_abs", "depth_images_match_tol_0.01", "error")},
                "radv": (g["march"].get("radv") or {}),
                "eval_spirv_stats": g["eval"].get("spirv_stats", {}),
                "march_spirv_stats": g["march"].get("spirv_stats", {}),
                "total_sec": g.get("total_sec"),
            }
            E11_rows.append(row)
            log(f"    {name:26s} eval={row['eval_ok']} march={row['march_ok']} eval_ms={row['eval'].get('gpu_ms_median')} march_ms={row['march'].get('gpu_ms_median')} iou={row['march'].get('hit_mask_iou')} diff={row['eval'].get('cpu_gpu_max_abs_diff')}")
    E11_agg = {
        "shape_count": len(E11_rows),
        "eval_compiled_ok": int(sum(1 for r in E11_rows if r["eval_ok"])),
        "march_compiled_ok": int(sum(1 for r in E11_rows if r["march_ok"])),
        "mean_eval_compile_ms": _mean([r["eval"].get("compile_ms") for r in E11_rows]),
        "mean_march_compile_ms": _mean([r["march"].get("compile_ms") for r in E11_rows]),
        "mean_eval_spv_bytes": _mean([r["eval"].get("spv_bytes") for r in E11_rows]),
        "mean_march_spv_bytes": _mean([r["march"].get("spv_bytes") for r in E11_rows]),
        "mean_eval_source_bytes": _mean([r["eval"].get("source_bytes") for r in E11_rows]),
        "mean_eval_gpu_ms": _mean([r["eval"].get("gpu_ms_median") for r in E11_rows]),
        "mean_march_gpu_ms": _mean([r["march"].get("gpu_ms_median") for r in E11_rows]),
        "max_cpu_gpu_eval_abs_diff": max([r["eval"].get("cpu_gpu_max_abs_diff") or 0.0 for r in E11_rows] + [0.0]),
        "mean_hit_mask_iou": _mean([r["march"].get("hit_mask_iou") for r in E11_rows]),
        "min_hit_mask_iou": min([r["march"].get("hit_mask_iou") for r in E11_rows if r["march"].get("hit_mask_iou") is not None]) if any(r["march"].get("hit_mask_iou") is not None for r in E11_rows) else None,
        "mean_depth_mae": _mean([r["march"].get("depth_mae") for r in E11_rows]),
        "radv_probe_available": int(sum(1 for r in E11_rows if r.get("radv", {}).get("available"))),
        "mean_radv_vgprs": _mean([r.get("radv", {}).get("vgprs") for r in E11_rows]),
        "max_radv_vgprs": max([r.get("radv", {}).get("vgprs") or 0 for r in E11_rows] + [0]),
        "mean_radv_sgprs": _mean([r.get("radv", {}).get("sgprs") for r in E11_rows]),
        "max_radv_spilled_vgprs": max([r.get("radv", {}).get("spilled_vgprs") or 0 for r in E11_rows] + [0]),
    }
    E11 = {"rows": E11_rows, "aggregates": E11_agg, "runtime_sec": time.perf_counter() - t0}

    # ------------------------------------------------------------------ E12
    log("[E12] automatic representation selection (procedural vs existing codecs)")
    t0 = time.perf_counter()
    EXISTING_SPECS = [
        ("existing_float32_grid_N24", "float32_grid", {}, {"N": 24}),
        ("existing_quantized_grid_N24_b6_huffman", "grid", {}, {"N": 24, "bits": 6}),
        ("existing_quantized_grid_N24_b8_huffman", "grid", {}, {"N": 24, "bits": 8}),
        ("existing_usir_grid_d12", "usir_sdf", {"kind": "grid", "dim": 12}, {}),
        ("existing_polynomial_implicit_d4", "polynomial_implicit", {"degree": 4}, {}),
        ("existing_compact_rbf_32", "compact_rbf", {"n_centers": 32, "support": 0.9}, {}),
        ("existing_structural_program_p2", "structural_program", {"max_primitives": 2, "segment_k": 2}, {}),
    ]
    E12_rows = []
    candidate_store: Dict[str, List[Dict[str, Any]]] = {}
    for name in names:
        sp = splits[name]
        rows_for_shape: List[Dict[str, Any]] = []

        def add_proc_candidate(method: str, prog: pg.ProcProgram, rec: Dict[str, Any]):
            rows_for_shape.append({
                "shape": name, "method": method, "family": "procedural", "procedural": True,
                "bytes_raw": rec["asset"]["asset_raw_bytes"],
                "bytes_zlib": rec["asset"]["asset_zlib_bytes"],
                "val": {k: rec["val"].get(k) for k in ("surface_rms", "surface_max", "field_rmse", "sign_mismatch")},
                "test": rec["test"], "asset": rec["asset"],
            })

        add_proc_candidate("procedural_primitive_base", base_progs[name], base_records[name])
        add_proc_candidate("procedural_final", final_progs[name], final_records[name])
        add_proc_candidate("procedural_symbolic", symbolic_progs[name], symbolic_records[name])
        add_proc_candidate("procedural_recursive", recursive_progs[name], recursive_records[name])
        add_proc_candidate("procedural_hybrid_local", hybrid_progs[name], hybrid_records[name])
        # best grid residual candidate by val objective
        if grid_res_records.get(name):
            best_grid = min([g for g in grid_res_records[name] if "test" in g and g.get("val")],
                            key=lambda g: ((g["val"].get("surface_rms") or 1e9) + 0.25 * (g["val"].get("field_rmse") or 0.0) + 5e-6 * g["zlib_bytes"]),
                            default=None)
            if best_grid is not None:
                rows_for_shape.append({
                    "shape": name, "method": f"procedural_hybrid_grid_N{best_grid['residual_n']}",
                    "family": "procedural_hybrid_grid", "procedural": True,
                    "bytes_raw": best_grid["raw_bytes"], "bytes_zlib": best_grid["zlib_bytes"],
                    "val": best_grid.get("val", {"surface_rms": None, "surface_max": None, "field_rmse": None, "sign_mismatch": None}),
                    "test": best_grid["test"],
                })
        # existing codecs
        for cname, fam, cfg, extra in EXISTING_SPECS:
            try:
                t_enc = time.perf_counter()
                if fam == "float32_grid":
                    codec, stats, _ = itc.wrap_simple_existing_grid_baseline(name, sp["_fn"], extra["N"])
                elif fam == "grid":
                    codec, stats, _ = itc.wrap_grid_codec(name, extra["N"], extra["bits"],
                                                          block=4, predictor="none", entropy="huffman",
                                                          fn=sp["_fn"])
                else:
                    adapter, fit_sec = mw.fit_existing_adapter(sp, name, fam, cfg)
                    w = mw.wrap_existing_codec(name, adapter, cfg)
                    codec = w["codec"]; stats = w["serialized"]
                enc_sec = time.perf_counter() - t_enc
                vm = me.evaluate_field_fn(codec.field, sp, part="val", full=False, timing=False)
                tm = me.evaluate_field_fn(codec.field, sp, part="test", full=True, timing=True)
                rows_for_shape.append({
                    "shape": name, "method": cname, "family": fam, "procedural": False,
                    "bytes_raw": int(stats.get("raw_bytes", 0)),
                    "bytes_zlib": int(stats.get("zlib_bytes", 0)),
                    "val": {k: vm.get(k) for k in ("surface_rms", "surface_max", "field_rmse", "sign_mismatch_fraction")},
                    "test": compact_metrics(tm),
                    "encode_sec": enc_sec,
                })
            except Exception as exc:
                rows_for_shape.append({"shape": name, "method": cname, "family": fam,
                                       "procedural": False, "error": str(exc)})
        # Normalize val keys for all rows (field_rmse/sign key differences)
        for row in rows_for_shape:
            if "error" in row:
                continue
            v = row.get("val", {})
            row["val_clean"] = {
                "surface_rms": v.get("surface_rms"),
                "surface_max": v.get("surface_max"),
                "field_rmse": v.get("field_rmse"),
                "sign_mismatch": v.get("sign_mismatch", v.get("sign_mismatch_fraction")),
            }
        candidate_store[name] = rows_for_shape

        def select_rule(rule: str):
            valid = [r for r in rows_for_shape if "error" not in r and r.get("val_clean", {}).get("surface_rms") is not None]
            if rule == "validation_feasible_min_bytes":
                feasible = [r for r in valid if r["val_clean"]["surface_rms"] <= TARGET_RMS and
                            (r["val_clean"]["surface_max"] is None or r["val_clean"]["surface_max"] <= TARGET_MAX)]
                pool = feasible or valid
                return min(pool, key=lambda r: (r["bytes_zlib"], r["val_clean"]["surface_rms"]))
            if rule == "validation_mdl":
                def obj(r):
                    c = r["val_clean"]
                    return (float(c["surface_rms"]) + 0.25 * float(c.get("field_rmse") or 0.0) +
                            0.02 * float(c.get("sign_mismatch") or 0.0) + 5e-6 * float(r["bytes_zlib"]))
                return min(valid, key=obj)
            if rule == "oracle_test_min_bytes":
                feasible = [r for r in valid if r["test"].get("target_passed")]
                if not feasible:
                    return None
                return min(feasible, key=lambda r: (r["bytes_zlib"], r["test"].get("surface_rms", 1e9)))
            return None

        sel_feas = select_rule("validation_feasible_min_bytes")
        sel_mdl = select_rule("validation_mdl")
        sel_oracle = select_rule("oracle_test_min_bytes")
        existing_rows = [r for r in rows_for_shape if not r.get("procedural") and "error" not in r]
        existing_feasible = [r for r in existing_rows if r["test"].get("target_passed")]
        best_existing = (min(existing_feasible, key=lambda r: r["bytes_zlib"])
                         if existing_feasible else (min(existing_rows, key=lambda r: r["bytes_zlib"]) if existing_rows else None))
        E12_rows.append({
            "shape": name, "candidates": len(rows_for_shape),
            "selected_feasible_min_bytes": {
                "method": sel_feas["method"], "procedural": sel_feas["procedural"],
                "bytes_zlib": sel_feas["bytes_zlib"], "bytes_raw": sel_feas["bytes_raw"],
                "val": sel_feas["val_clean"],
                "test": {k: sel_feas["test"].get(k) for k in ("surface_rms", "surface_max", "field_rmse", "sign_mismatch_fraction", "topology_exact", "target_passed")},
            } if sel_feas else None,
            "selected_mdl": {
                "method": sel_mdl["method"], "procedural": sel_mdl["procedural"],
                "bytes_zlib": sel_mdl["bytes_zlib"], "bytes_raw": sel_mdl["bytes_raw"],
                "val": sel_mdl["val_clean"],
                "test": {k: sel_mdl["test"].get(k) for k in ("surface_rms", "surface_max", "field_rmse", "sign_mismatch_fraction", "topology_exact", "target_passed")},
            } if sel_mdl else None,
            "oracle_test_min_bytes": {
                "method": sel_oracle["method"], "procedural": sel_oracle["procedural"],
                "bytes_zlib": sel_oracle["bytes_zlib"],
                "test": {k: sel_oracle["test"].get(k) for k in ("surface_rms", "surface_max", "target_passed")},
            } if sel_oracle else None,
            "best_existing": {
                "method": best_existing["method"], "bytes_zlib": best_existing["bytes_zlib"],
                "test_target_passed": bool(best_existing["test"].get("target_passed")),
                "test_rms": best_existing["test"].get("surface_rms"),
            } if best_existing else None,
            "candidate_summary": [
                {"method": r["method"], "procedural": r.get("procedural"),
                 "bytes_zlib": r.get("bytes_zlib"), "bytes_raw": r.get("bytes_raw"),
                 "val_rms": r.get("val_clean", {}).get("surface_rms"),
                 "val_max": r.get("val_clean", {}).get("surface_max"),
                 "test_rms": (r.get("test") or {}).get("surface_rms"),
                 "test_max": (r.get("test") or {}).get("surface_max"),
                 "test_passed": (r.get("test") or {}).get("target_passed"),
                 "topology_exact": (r.get("test") or {}).get("topology_exact"),
                 "error": r.get("error")}
                for r in rows_for_shape
            ],
        })
        log(f"    {name:26s} selected={sel_feas['method'] if sel_feas else None} bytes={sel_feas['bytes_zlib'] if sel_feas else None} pass={sel_feas['test'].get('target_passed') if sel_feas else None}")
    # aggregates
    feas_rows = [r["selected_feasible_min_bytes"] for r in E12_rows if r["selected_feasible_min_bytes"]]
    mdl_rows = [r["selected_mdl"] for r in E12_rows if r["selected_mdl"]]
    oracle_rows = [r["oracle_test_min_bytes"] for r in E12_rows if r["oracle_test_min_bytes"]]
    best_exist = [r["best_existing"] for r in E12_rows if r["best_existing"]]
    def _sel_agg(rows):
        return {
            "count": len(rows),
            "mean_bytes_zlib": _mean([r["bytes_zlib"] for r in rows]),
            "procedural_selected": int(sum(1 for r in rows if r["procedural"])),
            "test_passed": int(sum(1 for r in rows if r["test"].get("target_passed"))),
            "mean_test_rms": _mean([r["test"].get("surface_rms") for r in rows]),
            "methods": dict(Counter(r["method"] for r in rows)),
        }
    E12_agg = {
        "validation_feasible_min_bytes": _sel_agg(feas_rows),
        "validation_mdl": _sel_agg(mdl_rows),
        "oracle_test_min_bytes": _sel_agg(oracle_rows),
        "best_existing_mean_zlib_bytes": _mean([r["bytes_zlib"] for r in best_exist]),
        "best_existing_test_passed": int(sum(1 for r in best_exist if r["test_target_passed"])),
        "best_existing_mean_test_rms": _mean([r["test_rms"] for r in best_exist]),
        "procedural_savings_vs_best_existing_mean_bytes": (
            (_mean([r["bytes_zlib"] for r in best_exist]) - _mean([r["bytes_zlib"] for r in feas_rows]))
            if feas_rows and best_exist else None),
        "selection_signed_diff_vs_oracle_mean_bytes": (
            _mean([r["selected_feasible_min_bytes"]["bytes_zlib"] - r["oracle_test_min_bytes"]["bytes_zlib"]
                   for r in E12_rows if r["selected_feasible_min_bytes"] and r["oracle_test_min_bytes"]])
            if oracle_rows and feas_rows else None),
        "selection_regret_when_selected_tests_pass_mean_bytes": (
            _mean([r["selected_feasible_min_bytes"]["bytes_zlib"] - r["oracle_test_min_bytes"]["bytes_zlib"]
                   for r in E12_rows if r["selected_feasible_min_bytes"] and r["oracle_test_min_bytes"]
                   and r["selected_feasible_min_bytes"]["test"].get("target_passed")])
            if oracle_rows and feas_rows else None),
        "selection_val_feasible_test_failed_count": int(sum(
            1 for r in E12_rows if r["selected_feasible_min_bytes"] and not r["selected_feasible_min_bytes"]["test"].get("target_passed"))),
        "selection_oracle_available_shapes": len(oracle_rows),
    }
    E12 = {"rows": E12_rows, "aggregates": E12_agg, "existing_specs": [s[0] for s in EXISTING_SPECS],
           "runtime_sec": time.perf_counter() - t0}

    # ------------------------------------------------------------------ E13
    log("[E13] ablations and multiple seeds")
    t0 = time.perf_counter()
    # multi-seed subset
    mul_rows = []
    if not skip_multiseed:
        seed_shapes = [n for n in ("sphere", "torus", "composite_smooth_union", "mechanical_assembly",
                                   "repeated_architecture", "rotational_ring6", "terrain", "rabbit",
                                   "procedural_tree", "humanoid_figure") if n in names]
        if not seed_shapes:
            seed_shapes = names[:min(6, len(names))]
        for s in sorted({0, 1, 2}):
            for name in seed_shapes:
                sp = splits[name]
                if s == 0:
                    prog = base_progs[name]; dt = base_info[name]["discovery_time_sec"]
                    vm = base_records[name]["val"]; tm_fast = disc.fast_field_metrics(prog.value_fn(), sp, "test")
                    asset = base_records[name]["asset"]
                elif s == 0 and name not in base_progs:
                    continue
                else:
                    t1 = time.perf_counter()
                    res = disc.discover_primitives_strategy(sp, seed=seed + s * 17, include_symmetry=False,
                                                            include_repetition=False, max_candidates=100,
                                                            max_primitives=14)
                    dt = time.perf_counter() - t1
                    prog = res["program"]
                    vm = disc.fast_field_metrics(prog.value_fn(), sp, "val")
                    tm_fast = disc.fast_field_metrics(prog.value_fn(), sp, "test")
                    asset = program_asset_record(prog, name)
                mul_rows.append({"seed": s, "shape": name,
                                 "val_surface_rms": vm["surface_rms"],
                                 "test_surface_rms": tm_fast["surface_rms"],
                                 "test_surface_max": tm_fast["surface_max"],
                                 "test_passed": bool(tm_fast["surface_rms"] <= TARGET_RMS and tm_fast["surface_max"] <= TARGET_MAX),
                                 "bytes_zlib": asset["asset_zlib_bytes"],
                                 "discovery_time_sec": dt})
    else:
        log("    (multi-seed skipped by flag)")
    # aggregate multi-seed per shape and overall
    mul_agg_rows = []
    for name in sorted({r["shape"] for r in mul_rows}):
        rs = [r for r in mul_rows if r["shape"] == name]
        mul_agg_rows.append({
            "shape": name, "seeds": [r["seed"] for r in rs],
            "mean_test_rms": _mean([r["test_surface_rms"] for r in rs]),
            "std_test_rms": float(np.std([r["test_surface_rms"] for r in rs])) if len(rs) > 1 else 0.0,
            "mean_bytes_zlib": _mean([r["bytes_zlib"] for r in rs]),
            "std_bytes_zlib": float(np.std([r["bytes_zlib"] for r in rs])) if len(rs) > 1 else 0.0,
            "pass_count": int(sum(1 for r in rs if r["test_passed"])),
            "n_seeds": len(rs),
            "consistent_pass": bool(all(r["test_passed"] for r in rs) or not any(r["test_passed"] for r in rs)),
        })
    # Component ablations based on actual cached variant records
    def variant_agg(label: str, records_by_shape: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        rows = [records_by_shape[n] for n in names if n in records_by_shape]
        return {"variant": label, "shape_count": len(rows),
                "mean_zlib_bytes": _mean([r["asset"]["asset_zlib_bytes"] for r in rows]),
                "mean_raw_bytes": _mean([r["asset"]["asset_raw_bytes"] for r in rows]),
                "mean_test_surface_rms": _mean([r["test"].get("surface_rms") for r in rows]),
                "mean_test_surface_max": _mean([r["test"].get("surface_max") for r in rows]),
                "test_passed": int(sum(1 for r in rows if r["test"].get("target_passed"))),
                "topology_exact": int(sum(1 for r in rows if r["test"].get("topology_exact")))}
    base_recs = {n: base_records[n] for n in names}
    final_recs = {n: final_records[n] for n in names}
    # Disable one final structural variant at a time: if the final delivered
    # program used that transform, fall back to the base primitive program;
    # otherwise the delivered program is unchanged.
    no_sym = {n: (base_records[n] if final_variant_name.get(n) == "symmetry_folded" else final_records[n]) for n in names}
    no_rep = {n: (base_records[n] if final_variant_name.get(n) == "repetition_folded" else final_records[n]) for n in names}
    ablations = [
        variant_agg("full_procedural_final", final_recs),
        variant_agg("primitive_only_no_folding", base_recs),
        variant_agg("no_symmetry_folding", no_sym),
        variant_agg("no_repetition_folding", no_rep),
        variant_agg("no_hybrid_local_residual", final_recs),
        variant_agg("with_hybrid_local_residual", hybrid_records),
    ]
    # selection ablations from E12 (same validation-feasible minimum-byte rule)
    for label, pred in (("selection_procedural_only", True), ("selection_existing_only", False)):
        rows = []
        for r in E12_rows:
            cands = [c for c in r["candidate_summary"]
                     if c.get("procedural") == pred and not c.get("error")
                     and c.get("val_rms") is not None and c.get("bytes_zlib") is not None]
            feasible = [c for c in cands if c["val_rms"] <= TARGET_RMS and
                        (c.get("val_max") is None or c["val_max"] <= TARGET_MAX)]
            pool = feasible or cands
            sel = min(pool, key=lambda c: (c["bytes_zlib"], c["val_rms"])) if pool else None
            if sel:
                rows.append(sel)
        ablations.append({
            "variant": label, "shape_count": len(rows),
            "mean_zlib_bytes": _mean([r["bytes_zlib"] for r in rows]),
            "mean_test_surface_rms": _mean([r["test_rms"] for r in rows]),
            "test_passed": int(sum(1 for r in rows if r["test_passed"])),
            "procedural_selected": int(sum(1 for r in rows if r.get("procedural"))),
            "val_feasible_selected": int(sum(1 for r in rows if r["val_rms"] <= TARGET_RMS and (r.get("val_max") is None or r["val_max"] <= TARGET_MAX))),
        })
    E13 = {
        "multi_seed": {
            "rows": mul_rows, "aggregates_by_shape": mul_agg_rows,
            "shape_count": len({r["shape"] for r in mul_rows}),
            "total_runs": len(mul_rows),
            "overall_mean_test_rms": _mean([r["test_surface_rms"] for r in mul_rows]),
            "overall_std_test_rms_within_shape": _mean([a["std_test_rms"] for a in mul_agg_rows]),
            "mean_std_bytes_within_shape": _mean([a["std_bytes_zlib"] for a in mul_agg_rows]),
            "consistent_pass_shapes": int(sum(1 for a in mul_agg_rows if a["consistent_pass"])),
        },
        "ablations": ablations,
        "runtime_sec": time.perf_counter() - t0,
    }

    # ------------------------------------------------------------------ E14
    log("[E14] confidence calibration, uncertainty and failure cases")
    t0 = time.perf_counter()
    # bootstrap CI of test surface RMS for each final procedural program
    rng_boot = np.random.default_rng(1414)
    boot_rows = []
    for name in names:
        sp = splits[name]
        prog = final_progs[name]
        P_s = np.asarray(sp["test"]["surface_P"], dtype=np.float64)
        fs = prog.evaluate(P_s)
        G = np.zeros_like(P_s)
        eps = 1.5e-4
        for a in range(3):
            d = np.zeros(3); d[a] = eps
            G[:, a] = (prog.evaluate(P_s + d) - prog.evaluate(P_s - d)) / (2 * eps)
        res = np.abs(fs) / np.maximum(np.linalg.norm(G, axis=1), 0.05)
        n = len(res)
        rms0 = float(np.sqrt(np.mean(res ** 2)))
        vals = []
        for _ in range(200):
            idx = rng_boot.integers(0, n, size=n)
            vals.append(float(np.sqrt(np.mean(res[idx] ** 2))))
        lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        boot_rows.append({"shape": name, "surface_rms": rms0, "ci95_low": lo, "ci95_high": hi,
                          "ci_width": hi - lo, "n_test_surface_points": int(n)})
    # calibration over all candidate rows in E12
    calib = []
    for r in E12_rows:
        for c in r["candidate_summary"]:
            if c.get("error") or c.get("val_rms") is None or c.get("val_max") is None:
                continue
            vr = float(c["val_rms"]); vm = float(c["val_max"])
            margin_rms = (TARGET_RMS - vr) / TARGET_RMS
            margin_max = (TARGET_MAX - vm) / TARGET_MAX
            z = 3.0 * margin_rms + 2.0 * margin_max
            conf = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))))
            y = 1.0 if c.get("test_passed") else 0.0
            calib.append({"shape": r["shape"], "method": c["method"], "confidence": conf,
                          "test_passed": bool(y), "val_rms": vr, "test_rms": c.get("test_rms")})
    brier = float(np.mean([(c["confidence"] - c["test_passed"]) ** 2 for c in calib])) if calib else None
    bins = np.linspace(0.0, 1.0, 6)
    reliability = []
    for i in range(len(bins) - 1):
        group = [c for c in calib if (bins[i] <= c["confidence"] < bins[i + 1]) or (i == len(bins) - 2 and c["confidence"] == 1.0)]
        if group:
            reliability.append({
                "bin_low": float(bins[i]), "bin_high": float(bins[i + 1]),
                "count": len(group),
                "mean_confidence": _mean([c["confidence"] for c in group]),
                "empirical_pass_rate": _mean([1.0 if c["test_passed"] else 0.0 for c in group]),
            })
    ece = float(sum((r["count"] / len(calib)) * abs((r["mean_confidence"] or 0) - (r["empirical_pass_rate"] or 0)) for r in reliability)) if calib else None
    failures_proc = []
    for name in names:
        sp = splits[name]
        rec = final_records[name]
        tm = rec["test"]
        if not tm.get("target_passed") or not tm.get("topology_exact"):
            failures_proc.append({
                "shape": name, "category": meta[name]["category"],
                "test_rms": tm.get("surface_rms"), "test_max": tm.get("surface_max"),
                "target_passed": tm.get("target_passed"), "topology_exact": tm.get("topology_exact"),
                "components": tm.get("components"), "components_ref": tm.get("components_ref"),
                "cavities": tm.get("cavities"), "cavities_ref": tm.get("cavities_ref"),
                "val_rms": rec["val"].get("surface_rms"), "val_max": rec["val"].get("surface_max"),
                "reason": "target/error budget or topology mismatch (genuine failure / limitation)",
            })
    sym_misses = [{"shape": r["shape"], "expected": r["symmetry_ground_truth"]["expected"],
                   "matched": r["symmetry_ground_truth"]["matched"]}
                  for r in E4_rows if r["symmetry_ground_truth"]["checked"] and not r["symmetry_ground_truth"]["matched"]]
    rep_misses = [{"shape": r["shape"], "expected": r["repetition_ground_truth"]["expected"],
                   "matched": r["repetition_ground_truth"]["matched"],
                   "detections": r["repetition_ground_truth"]["detected_count"]}
                  for r in E4_rows if r["repetition_ground_truth"]["checked"] and not r["repetition_ground_truth"]["matched"]]
    val_test_gaps = [{"shape": r["shape"], "method": r["selected_feasible_min_bytes"]["method"],
                      "val_rms": r["selected_feasible_min_bytes"]["val"]["surface_rms"],
                      "test_rms": r["selected_feasible_min_bytes"]["test"]["surface_rms"],
                      "test_passed": r["selected_feasible_min_bytes"]["test"]["target_passed"]}
                     for r in E12_rows if r["selected_feasible_min_bytes"] and not r["selected_feasible_min_bytes"]["test"]["target_passed"]]
    neural_misses = [{"shape": r["shape"], "allowed_top_ops": r["allowed_top_ops"],
                      "test_delta": r["test_delta"]} for r in guided_rows if r["test_delta"] > 0.01]
    E14 = {
        "bootstrap_ci": boot_rows,
        "bootstrap_mean_ci_width": _mean([r["ci_width"] for r in boot_rows]),
        "calibration": {"brier_score": brier, "ece": ece, "reliability": reliability,
                        "candidate_count": len(calib),
                        "calibration_note": "heuristic validation-margin logistic confidence; not a certified probabilistic guarantee and candidate rows share shapes"},
        "failure_cases": failures_proc,
        "symmetry_misses": sym_misses,
        "repetition_misses": rep_misses,
        "selection_val_test_gaps": val_test_gaps,
        "neural_guidance_regressions": neural_misses,
        "runtime_sec": time.perf_counter() - t0,
    }

    # ------------------------------------------------------------------ E15
    log("[E15] organic vs mechanical group evaluation")
    t0 = time.perf_counter()
    def group_stats(group_names: Sequence[str], method: str, record_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        rows = [record_map[n] for n in group_names if n in record_map]
        if not rows:
            return {"method": method, "shape_count": 0}
        return {
            "method": method, "shape_count": len(rows),
            "mean_asset_zlib_bytes": _mean([r["asset"]["asset_zlib_bytes"] for r in rows]),
            "mean_test_surface_rms": _mean([r["test"].get("surface_rms") for r in rows]),
            "mean_test_surface_max": _mean([r["test"].get("surface_max") for r in rows]),
            "test_target_passed": int(sum(1 for r in rows if r["test"].get("target_passed"))),
            "topology_exact": int(sum(1 for r in rows if r["test"].get("topology_exact"))),
        }
    E15_groups = {}
    for gname, members in groups.items():
        if not members:
            continue
        # selection records for group
        sel_records = {}
        for r in E12_rows:
            if r["shape"] not in members:
                continue
            s = r["selected_feasible_min_bytes"]
            if s:
                sel_records[r["shape"]] = {
                    "asset": {"asset_zlib_bytes": s["bytes_zlib"], "asset_raw_bytes": s["bytes_raw"]},
                    "val": s["val"], "test": s["test"]}
        E15_groups[gname] = {
            "shapes": list(members),
            "methods": [
                group_stats(members, "procedural_final", final_records),
                group_stats(members, "procedural_primitive_base", base_records),
                group_stats(members, "procedural_symbolic", symbolic_records),
                group_stats(members, "procedural_recursive", recursive_records),
                group_stats(members, "procedural_hybrid_local", hybrid_records),
                group_stats(members, "selected_validation_feasible_min_bytes", sel_records),
            ],
        }
    E15 = {"groups": E15_groups, "runtime_sec": time.perf_counter() - t0}

    # ------------------------------------------------------------------ summary
    final_proc_pass = sum(1 for n in names if final_records[n]["test"].get("target_passed"))
    summary = {
        "shape_count": len(names),
        "grammar_ops": len(catalog),
        "primitive_discovery_mean_test_rms": E3_agg["mean_test_surface_rms"],
        "primitive_discovery_test_passed": E3_agg["test_target_passed"],
        "procedural_final_mean_zlib_bytes": E4_agg["mean_final_asset_zlib_bytes"],
        "procedural_final_mean_test_rms": E4_agg["mean_final_test_surface_rms"],
        "procedural_final_test_passed": final_proc_pass,
        "procedural_final_topology_exact": int(sum(1 for n in names if final_records[n]["test"].get("topology_exact"))),
        "symbolic_mean_test_rms": E5["aggregates"]["mean_test_surface_rms"],
        "symbolic_test_passed": E5["aggregates"]["test_target_passed"],
        "recursive_mean_test_rms": E6["aggregates"]["mean_test_surface_rms"],
        "recursive_test_passed": E6["aggregates"]["test_target_passed"],
        "hybrid_selected_test_passed": E7["aggregates"]["local_test_passed"],
        "symmetry_folding_savings_bytes_total": E4_agg["symmetry_asset_bytes_saved_accepted"],
        "repetition_folding_savings_bytes_total": E4_agg["repetition_asset_bytes_saved_accepted"],
        "optimizer_egraph_bytes_saved_total_raw": E8["aggregates"]["egraph_raw_saved_total"],
        "library_full_zlib_saved_bytes": lib_json["zlib_bytes_saved"],
        "library_full_reuse_fraction": lib_json["reuse_fraction"],
        "library_verified": lib_json["verified_reconstruction"],
        "neural_synthetic_top1": neural["synthetic_test_top1_accuracy"],
        "neural_synthetic_top3": neural["synthetic_test_top3_accuracy"],
        "neural_guided_mean_test_rms": E10["aggregates"].get("guided_mean_test_rms"),
        "gpu_eval_compiled_ok": E11_agg["eval_compiled_ok"],
        "gpu_march_compiled_ok": E11_agg["march_compiled_ok"],
        "gpu_mean_eval_ms": E11_agg["mean_eval_gpu_ms"],
        "gpu_mean_march_ms": E11_agg["mean_march_gpu_ms"],
        "gpu_max_cpu_diff": E11_agg["max_cpu_gpu_eval_abs_diff"],
        "gpu_mean_hit_iou": E11_agg["mean_hit_mask_iou"],
        "selection_selected_mean_zlib_bytes": E12_agg["validation_feasible_min_bytes"]["mean_bytes_zlib"],
        "selection_best_existing_mean_zlib_bytes": E12_agg["best_existing_mean_zlib_bytes"],
        "selection_procedural_selected": E12_agg["validation_feasible_min_bytes"]["procedural_selected"],
        "selection_test_passed": E12_agg["validation_feasible_min_bytes"]["test_passed"],
        "selection_savings_bytes_vs_best_existing": E12_agg["procedural_savings_vs_best_existing_mean_bytes"],
        "selection_regret_vs_oracle_bytes": E12_agg.get("selection_regret_when_selected_tests_pass_mean_bytes"),
        "selection_signed_diff_vs_oracle_bytes": E12_agg.get("selection_signed_diff_vs_oracle_mean_bytes"),
        "multiseed_shapes": E13["multi_seed"]["shape_count"],
        "multiseed_runs": E13["multi_seed"]["total_runs"],
        "calibration_brier": E14["calibration"]["brier_score"],
        "calibration_ece": E14["calibration"]["ece"],
        "failure_case_count": len(failures_proc),
        "organic_shape_count": len(groups.get("organic", [])),
        "mechanical_shape_count": len(groups.get("mechanical", [])),
    }

    results = {
        "schema": SCHEMA,
        "prompt": 15,
        "name": "Universal Procedural Geometry Discovery & Synthesis",
        "status": "measured prototype",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "seed": seed,
        "environment": device_info(),
        "production_inventory": production_hashes(ROOT),
        "runtime_sec": time.perf_counter() - t_start,
        "dataset": dataset_summary,
        "groups": groups,
        "limits": [
            "Controlled deterministic 25-shape benchmark; results characterize this protocol, not arbitrary scanned/industrial geometry.",
            "Primitive discovery uses heuristic segmentation, analytic fits and greedy search; it is not exhaustive program search and provides no optimality guarantee.",
            "Symbolic/recursive/hybrid strategies are bounded families (polynomial/Fourier/RBF/spline, kd-tree leaves, local quadratic patches), not universal function classes.",
            "Validation selects models; test is reported once. Held-out generalization failures occur on organic/high-curvature geometry and are reported individually.",
            "Neural guidance is a small offline NumPy MLP trained on synthetic analytic primitive clouds; it is not used at runtime and does not guarantee candidate optimality.",
            "Cross-object library savings are measured on serialized complete containers of the benchmark programs; savings are modest when parameter payloads dominate skeleton code.",
            "GPU timings are single-machine AMD RADV observations subject to shared-machine noise; CPU/GPU agreement is measured on fixed field-evaluation grids.",
            "Confidence calibration is a heuristic validation-margin logistic score, not a certified probabilistic guarantee; candidate rows are correlated by shape.",
            "No production codec, shader, runtime, .sdfc/FLDD asset or prior Prompt 06-14 artifact is modified.",
        ],
        "recommendations": [
            "Use procedural programs first for analytic/repeated/symmetric/mechanical objects where compact executable structure fits the validation target; keep validation-based automatic selection against existing codecs for organic and adversarial shapes.",
            "Combine rule discovery with explicit symmetry/repetition folding and DAG/e-graph cleanup; these structural rewrites reduce serialized bytes without changing geometry on verified shapes.",
            "Use local residual patches selectively: they help smooth/composite shapes but can overfit and increase validation error on irregular shapes; compare complete bytes and validation error before accepting.",
            "Use offline neural priors only to order/prune candidate fits and validate on held-out shapes; actual program serialization must remain purely geometric with zero neural weights.",
            "Compile discovered programs to GLSL/SPIR-V for actual GPU execution and check numerical agreement; keep an evaluated-CPU fallback for programs exceeding shader/bounds budgets.",
            "Report failures and multi-seed variance honestly; do not select procedural representation on shapes where validation feasibility or topology preservation fails.",
        ],
        "experiments": {
            "E1_grammar_semantics": E1,
            "E2_dataset_protocol": E2,
            "E3_primitive_rule_discovery": E3,
            "E4_symmetry_repetition": E4,
            "E5_symbolic_regression": E5,
            "E6_recursive_decomposition": E6,
            "E7_hybrid_residual": E7,
            "E8_optimization_egraph": E8,
            "E9_cross_object_library": E9,
            "E10_neural_guidance": E10,
            "E11_vulkan_gpu": E11,
            "E12_representation_selection": E12,
            "E13_ablations_multiseed": E13,
            "E14_confidence_failures": E14,
            "E15_organic_mechanical": E15,
        },
        "summary": summary,
    }
    results["counts"] = {
        "shapes": len(names), "grammar_ops": len(catalog),
        "figures": 0,  # filled by figure generator / driver
        "experiments": 15,
    }
    log(f"[done] total {time.perf_counter() - t_start:.1f}s; final procedural pass {final_proc_pass}/{len(names)}; selection mean bytes {summary['selection_selected_mean_zlib_bytes']}")
    return results
