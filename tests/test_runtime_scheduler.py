#!/usr/bin/env python3
"""Automated tests for the Prompt 10 SDF Runtime Scheduler & Execution Planner.

Covers deterministic scene construction and conservative interval bounds,
GLSL/SPIR-V compilation, standalone Vulkan runner execution, CPU/GPU depth
consistency, all ten scheduling strategies, active-ray/wavefront overflow
fallback, LOD hysteresis, temporal reuse/invalidation, budget planning and
exhaustion, prior-production renderer regression, adversarial/thin scenes and
committed benchmark artifact consistency.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCHED = os.path.join(ROOT, "tools", "report_prototypes", "runtime_scheduler")
if SCHED not in sys.path:
    sys.path.insert(0, SCHED)

import scene_library as sl
import scheduler_model as sm

passed = 0
failed = 0
failures = []


def check(cond, name, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        failed += 1
        failures.append(name)
        print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))


def make_defn():
    p = []
    sl.add_rbox(p, (0, -0.32, 0), (0.55, 0.05, 0.42), 0.025, mat=0, lod=0)
    sl.add_sphere(p, (-0.22, 0.02, 0.05), 0.24, mat=1, lod=0)       # glass
    sl.add_sphere(p, (-0.22, 0.02, 0.05), 0.09, mat=3, lod=2)       # inner emissive
    sl.add_sphere(p, (0.24, 0.03, 0.02), 0.22, mat=2, lod=0)        # mirror
    sl.add_cylinder(p, (0.0, -0.10, 0.0), 0.07, 0.18, mat=0, op=1, lod=0)  # bore subtract
    sl.add_box(p, (0.0, 0.42, 0.0), (0.05, 0.05, 0.05), mat=0, lod=2)
    for i in range(12):
        a = 2.0 * math.pi * i / 12
        sl.add_sphere(p, (0.48 * math.cos(a), -0.25 + 0.02 * (i % 5), 0.36 * math.sin(a)),
                      0.03 + 0.01 * (i % 3), mat=0 if i % 3 else 2, lod=1 if i % 2 else 2)
    for i in range(6):
        sl.add_torus(p, (-0.38 + 0.15 * i, 0.24, 0.30), 0.05, 0.012, mat=2, lod=2)
    sl.add_capsule(p, (-0.45, 0.05, -0.3), (0.45, 0.1, -0.3), 0.02, mat=0, lod=1)
    return {"prims": p, "description": "runtime-scheduler unit-test scene", "max_depth": 4, "target_px": 2.5}


def compile_all(tmp: Path):
    shaders_dir = tmp / "shaders"
    shaders_dir.mkdir(parents=True, exist_ok=True)
    src_dir = Path(SCHED) / "shaders"
    n_ok = 0
    n_total = 0
    for src in sorted(src_dir.glob("*.comp")):
        n_total += 1
        out = shaders_dir / (src.stem + ".spv")
        r = subprocess.run(["glslc", "--target-env=vulkan1.2", "-O", "-I", str(src_dir), str(src), "-o", str(out)],
                           capture_output=True, text=True, timeout=120)
        v = subprocess.run(["spirv-val", str(out)], capture_output=True, text=True, timeout=60) if r.returncode == 0 else None
        if r.returncode == 0 and v is not None and v.returncode == 0:
            n_ok += 1
    runner = tmp / "scheduler_gpu_runner"
    r = subprocess.run(["g++", "-O2", "-std=c++17", "-I", os.path.join(ROOT, "third_party", "vk"),
                        os.path.join(SCHED, "scheduler_gpu_runner.cpp"), "-lvulkan", "-o", str(runner)],
                       capture_output=True, text=True, timeout=180)
    variant_ok = {}
    for wg in (32, 128):
        vdir = tmp / f"shaders_wg{wg}"
        vdir.mkdir(exist_ok=True)
        all_ok = True
        for stem in ("trace_baseline", "trace_prune", "lod_select", "trace_adaptive"):
            src = src_dir / f"{stem}.comp"
            out = vdir / f"{stem}.spv"
            rr = subprocess.run(["glslc", "--target-env=vulkan1.2", "-O", f"-DWG_SIZE={wg}",
                                 "-I", str(src_dir), str(src), "-o", str(out)],
                                capture_output=True, text=True, timeout=120)
            vv = subprocess.run(["spirv-val", str(out)], capture_output=True, text=True, timeout=60) if rr.returncode == 0 else None
            all_ok = all_ok and rr.returncode == 0 and vv is not None and vv.returncode == 0
        variant_ok[wg] = all_ok
    return shaders_dir, runner, r.returncode == 0, n_ok, n_total, variant_ok


def parse_header(path: Path):
    raw = path.read_bytes()
    magic, np_, nn, nlp, nf, w, h, flags = struct.unpack_from("<8s7I", raw, 0)
    return {
        "magic": magic, "num_prims": np_, "num_nodes": nn, "num_leaf_primes": nlp,
        "num_frames": nf, "width": w, "height": h, "flags": flags,
        "offsets": {
            "prims": 36,
            "nodes": 36 + np_ * 64,
            "leaf": 36 + np_ * 64 + nn * 112,
            "cams": 36 + np_ * 64 + nn * 112 + nlp * 4,
        },
        "bytes": raw,
    }


def run_raw(runner: Path, shaders_dir: Path, scene: Path, meta: dict, strategy: str, *,
            frames: int = 3, hyst: float = 0.0, extra=(), qcap: int = 0,
            persistent_groups: int = 64, local_size: int = 64, prefix_dir: Path,
            tag: str = "run"):
    prefix = prefix_dir / tag
    args = [str(runner), "--scene", str(scene), "--shaders", str(shaders_dir),
            "--strategy", strategy, "--out-prefix", str(prefix),
            "--repeats", "1", "--warmup", "0", "--frames-limit", str(frames),
            "--persistent-groups", str(persistent_groups), "--local-size", str(local_size),
            "--hysteresis", str(hyst), "--target-px", str(meta.get("target_px", 2.5))]
    if qcap:
        args += ["--queue-capacity", str(qcap)]
    args += list(extra)
    p = subprocess.run(args, capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        raise RuntimeError(f"runner failed: {p.stderr[-1000:]}")
    data = json.loads(p.stdout)
    w, h = data["width"], data["height"]
    n = w * h
    px = np.fromfile(data["output_files"]["pixels_frames"], dtype=np.uint32)
    dp = np.fromfile(data["output_files"]["depth_frames"], dtype=np.float32)
    rs0 = np.fromfile(data["output_files"]["raystats_frame0"], dtype=np.uint32)
    rsl = np.fromfile(data["output_files"]["raystats_last"], dtype=np.uint32)
    outs = {
        "pixels": px[: frames * n].reshape(frames, h, w),
        "depth": dp[: frames * n].reshape(frames, h, w),
        "raystats0": rs0.reshape(h, w, 4),
        "raystats_last": rsl.reshape(h, w, 4),
    }
    return data, outs


def cleanup(data):
    for f in data.get("output_files", {}).values():
        try:
            Path(f).unlink(missing_ok=True)
        except Exception:
            pass


def unpack_pixels(p):
    u = p.astype(np.uint32)
    return np.stack([(u & 255) / 255.0, ((u >> 8) & 255) / 255.0, ((u >> 16) & 255) / 255.0], axis=-1).astype(np.float32)


def image_quality(pred_px, pred_depth, ref_px, ref_depth):
    a = unpack_pixels(pred_px)
    b = unpack_pixels(ref_px)
    mse = float(np.mean((a - b) ** 2))
    psnr = float(10.0 * math.log10(1.0 / max(mse, 1e-12))) if mse > 0 else 120.0
    pm = pred_depth >= 0.0
    rm = ref_depth >= 0.0
    union = int(np.sum(pm | rm))
    inter = int(np.sum(pm & rm))
    both = pm & rm
    drmse = float(np.sqrt(np.mean((pred_depth[both] - ref_depth[both]) ** 2))) if np.any(both) else 0.0
    return {"psnr_db": psnr, "hit_iou": (inter / union if union else 1.0),
            "hit_mismatch": int(np.sum(pm != rm)), "depth_rmse": drmse,
            "hit_frac": float(np.mean(pm))}


def counters_of(data, frame=0):
    raw = data["last_repeat_frames"][frame]["counters"]
    return {name: int(raw[idx]) for idx, name in {
        0: "field_samples", 1: "primitive_evals", 2: "ray_steps", 3: "node_tests",
        4: "leaf_visits", 5: "shadow_queries", 6: "reflection_queries", 7: "transmission_queries",
        8: "skipped_queries", 9: "hits", 10: "background", 12: "queue_pushes",
        13: "queue_overflow", 14: "queue_shadow", 15: "queue_reflection", 16: "queue_transmission",
        17: "active_ray_attempts", 18: "lod_changes", 21: "temporal_hits",
        22: "temporal_invalidations", 23: "deferred_shadow", 24: "deferred_reflection",
        25: "deferred_transmission", 27: "compact_inline_fallback",
    }.items() if idx < len(raw)}


def main():
    tmp = Path(tempfile.mkdtemp(prefix="rtsched_test_"))
    try:
        # ------------------------------------------------------------ compilation
        shaders_dir, runner, runner_ok, n_ok, n_total, variant_ok = compile_all(tmp)
        check(n_total == 14 and n_ok == n_total,
              "all 14 scheduler compute shaders compile and pass spirv-val", f"{n_ok}/{n_total}")
        check(runner_ok, "standalone Vulkan scheduler runner compiles")
        check(variant_ok.get(32) and variant_ok.get(128),
              "workgroup-size 32/128 variant shaders compile and validate")

        # --------------------------------------------------------- scene library
        defn = make_defn()
        scene_path = tmp / "test.scene"
        meta = sl.build_scene_file("test_scene", defn, scene_path, width=128, height=96)
        hdr = parse_header(scene_path)
        check(hdr["magic"] == b"SCHD1\x00\x00\x00" and hdr["num_prims"] == len(defn["prims"]) ==
              meta["num_prims"] and hdr["width"] == 128 and hdr["height"] == 96 and hdr["num_frames"] == 3,
              "SCHD1 scene header matches metadata and dimensions")
        # all primitive types packed with their type id in a.w
        prims = hdr["bytes"][hdr["offsets"]["prims"]:hdr["offsets"]["nodes"]]
        packed_types = [struct.unpack_from("<f", prims, i * 64 + 12)[0] for i in range(len(defn["prims"]))]
        check(all(abs(packed_types[i] - defn["prims"][i].typ) < 1e-6 for i in range(len(defn["prims"]))) and
              set(int(t) for t in packed_types) == {0, 1, 2, 3, 4, 5},
              "primitive packing preserves type ids for all six primitive types",
              f"types={sorted(set(int(t) for t in packed_types))}")
        # determinism and camera sequence
        path_b = tmp / "test_b.scene"
        meta_b = sl.build_scene_file("test_scene", defn, path_b, width=128, height=96)
        meta_cmp = {k: v for k, v in meta.items() if k != "scene_file"}
        meta_b_cmp = {k: v for k, v in meta_b.items() if k != "scene_file"}
        check(scene_path.read_bytes() == path_b.read_bytes() and meta_cmp == meta_b_cmp,
              "scene build is byte-deterministic")
        cam_bytes = hdr["bytes"][hdr["offsets"]["cams"]:hdr["offsets"]["cams"] + 3 * 64]
        check(cam_bytes[0:64] == cam_bytes[64:128] and cam_bytes[0:64] != cam_bytes[128:192],
              "3-frame sequence has identical static frame1 and distinct rapid frame2")
        # transparent/reflective materials present and subtractive CSG exercised
        mats = set(p.mat for p in defn["prims"])
        ops = set(p.op for p in defn["prims"])
        check(1 in mats and 2 in mats and 1 in ops and meta["material_counts"]["glass"] > 0,
              "test scene exercises glass/metal materials and subtractive CSG")

        # tree validations: leaf primitive coverage and conservative bounds
        tree = sl.SceneTree(defn["prims"], max_depth=4, leaf_margin=0.04)
        leaves = [n for n in tree.nodes if n["is_leaf"]]
        all_valid = True
        for nd in leaves:
            bmin = nd["bmin"] - tree.leaf_margin
            bmax = nd["bmax"] + tree.leaf_margin
            expected = set()
            for i, (mn, mx) in enumerate(tree.p_aabb):
                if sl._overlap(mn, mx, bmin, bmax):
                    expected.add(i)
            if not expected.issubset(set(nd["leaf_ids"])):
                all_valid = False
                break
        check(all_valid and len(leaves) > 100 and tree.nodes[0]["is_leaf"] == 0,
              "every leaf local primitive list covers all AABBs intersecting expanded leaf cell",
              f"leaves={len(leaves)}")
        rng = np.random.default_rng(77)
        interval_ok = True
        prune_positive = 0
        prune_negative = 0
        surface_cells = 0
        for nd in tree.nodes:
            if nd["lo"] > 0.0:
                prune_positive += 1
            if nd["hi"] < 0.0:
                prune_negative += 1
            if nd["lo"] <= 0.0 <= nd["hi"] and nd["is_leaf"]:
                surface_cells += 1
        for nd in leaves:
            pts = rng.uniform(nd["bmin"], nd["bmax"], size=(3, 3))
            vals = sl.eval_scene_np(defn["prims"], pts)
            if np.any(vals < nd["lo"] - 1e-6) or np.any(vals > nd["hi"] + 1e-6):
                interval_ok = False
                break
        check(interval_ok and prune_positive > 0 and prune_negative > 0 and surface_cells > 0,
              "1-Lipschitz interval bounds conservatively contain sampled fields and yield prunable/occupied cells",
              f"prune+={prune_positive}, prune-={prune_negative}, surface={surface_cells}")
        # interval classification semantics: lo>0 nodes all outside, hi<0 nodes all inside
        cls_ok = True
        for nd in [n for n in tree.nodes if n["lo"] > 0.0][:25] + [n for n in tree.nodes if n["hi"] < 0.0][:25]:
            pts = rng.uniform(nd["bmin"], nd["bmax"], size=(4, 3))
            vals = sl.eval_scene_np(defn["prims"], pts)
            if nd["lo"] > 0.0 and not np.all(vals > 0.0):
                cls_ok = False
            if nd["hi"] < 0.0 and not np.all(vals < 0.0):
                cls_ok = False
        check(cls_ok, "interval pruning classification (all-positive outside / all-negative inside) is sound")
        # primitive evaluations match analytic formulas
        sp = sl.Prim(0, (0, 0, 0), (0.5, 0, 0, 0), (0, 0, 0, 0), 0, 0, 0)
        bx = sl.Prim(1, (0, 0, 0), (0.5, 0.25, 0.1, 0), (0, 0, 0, 0), 0, 0, 0)
        q = np.array([[0.5, 0, 0], [0.75, 0, 0], [0.0, 0.0, 0.0]])
        check(abs(sl.eval_prim_np(0, np.array(sp.a), sp.b, sp.c, q[:1])[0]) < 1e-9 and
              abs(sl.eval_prim_np(1, np.array(bx.a), bx.b, bx.c, q[1:2])[0] - 0.25) < 1e-9 and
              sl.eval_prim_np(1, np.array(bx.a), bx.b, bx.c, q[2:3])[0] < 0,
              "CPU primitive SDF formulas (sphere/box inside-outside) are exact")
        # smooth scene for LOD hysteresis
        center = (np.array(meta["root_min"]) + np.array(meta["root_max"])) * 0.5
        frames = []
        base_pos = center + np.array([0.35, 0.18, 1.0])
        for dist in (1.0, 1.15, 1.3, 1.15, 1.0):
            frames.append((center + (base_pos - center) * dist, center))
        smooth_meta = sl.build_scene_file("test_smooth", defn, tmp / "smooth.scene", width=128,
                                          height=96, camera_frames=frames)
        check(smooth_meta["frames"] == 5, "smooth 5-frame camera sequence built for LOD tests")

        # ------------------------------------------------------- CPU scheduler model
        # projected-error LOD selector
        cam = [0.0, 0.0, 5.0]
        ctr = [0.0, 0.0, 0.0]
        l0 = sm.select_lod_projected(0.01, 0.02, ctr, cam, 0.2, 0.414, 192, target_px=2.0)
        l2 = sm.select_lod_projected(0.20, 0.40, ctr, cam, 0.2, 0.414, 192, target_px=2.0)
        # e0=0.11 -> projected > 5 px -> ideal 1, e1=0.24 -> > 11 px -> ideal 2 actually
        l_hyst = sm.select_lod_projected(0.022, 0.30, ctr, cam, 0.2, 0.414, 192, target_px=1.0,
                                         old_lod=0, hysteresis=True)
        l_nohyst = sm.select_lod_projected(0.022, 0.30, ctr, cam, 0.2, 0.414, 192, target_px=1.0,
                                           old_lod=0, hysteresis=False)
        l_cap = sm.select_lod_projected(0.20, 0.40, ctr, cam, 0.2, 0.414, 192, target_px=2.0, max_lod=1)
        check(l0 == 0 and l2 == 2 and l_nohyst == 2 and l_hyst == 0 and l_cap == 1,
              "projected-error LOD selector uses pixel error thresholds, hysteresis dead-band and max cap",
              f"l0={l0} l2={l2} nohyst={l_nohyst} hyst={l_hyst} cap={l_cap}")
        l_down = sm.select_lod_projected(0.085, 0.06, ctr, [0.0, 0.0, 20.0], 0.2, 0.414, 192,
                                         target_px=1.0, old_lod=2, hysteresis=True)
        l_down_no = sm.select_lod_projected(0.085, 0.06, ctr, [0.0, 0.0, 20.0], 0.2, 0.414, 192,
                                            target_px=1.0, old_lod=2, hysteresis=False)
        check(l_down_no == 0 and l_down == 2,
              "hysteresis holds coarse LOD until projected error falls below 0.75x target")
        # priority queue describing work items
        def item(i, priority, kind="primary", **kw):
            d = {"id": f"id{i}", "kind": kind, "pixel": i, "priority": priority,
                 "estimated_cost_ms": 0.01}
            d.update(kw)
            return d
        q = sm.PriorityWorkQueue(capacity=16)
        q.submit(item(0, 20, "reflection"))
        q.submit(item(1, 5, "primary"))
        q.submit(item(2, 5, "shadow"))
        q.submit(item(3, 50, "background"))
        pops = [q.pop().item_id for _ in range(4)]
        check(pops == ["id1", "id2", "id0", "id3"],
              "priority queue pops deterministic priority/sequence order", str(pops))
        q2 = sm.PriorityWorkQueue(capacity=8)
        q2.submit(item(0, 1, "primary", id="base"))
        q2.submit(item(1, 2, "shadow", id="shadow", required_inputs=("base",)))
        first = q2.pop()
        second = q2.pop()
        check(first is not None and first.item_id == "base" and second is not None and second.item_id == "shadow",
              "priority queue respects dependency readiness")
        q3 = sm.PriorityWorkQueue(capacity=8)
        q3.submit(item(0, 1, required_inputs=("never_completes",)))
        check(q3.pop() is None, "blocked queue returns no item when dependencies are unsatisfied")
        q4 = sm.PriorityWorkQueue(capacity=8)
        reject_cases = [
            item(0, 1, kind="unknown"), item(1, 1, id=""), item(2, -1),
            item(3, 1, estimated_cost_ms=-1.0), item(4, 1, estimated_cost_ms=float("nan")),
        ]
        res_rej = [q4.submit(x) for x in reject_cases]
        check(all(r == "rejected_invalid" for r in res_rej) and q4.rejected_invalid == 5 and
              len(q4.items) == 0,
              "invalid work items (kind/id/pixel/cost) are rejected and counted")
        q5 = sm.PriorityWorkQueue(capacity=2)
        s1 = q5.submit(item(0, 5, "primary", mandatory=True))
        s2 = q5.submit(item(1, 20, "reflection"))
        s3 = q5.submit(item(2, 10, "shadow"))
        # new shadow (priority 10) outranks optional reflection (priority 20): evicts reflection
        check(s1 == "accepted" and s2 == "accepted" and s3 == "accepted_evicted_optional" and
              q5.deferred == 1 and len(q5.items) == 2 and
              any(x.item_id == "id0" for x in q5.items) and
              all(x.item_id != "id1" for x in q5.items),
              "full queue evicts lowest-priority optional item while preserving mandatory work")
        q6 = sm.PriorityWorkQueue(capacity=2)
        q6.submit(item(0, 5, "primary", mandatory=True))
        q6.submit(item(1, 6, "shadow", mandatory=True))
        s4 = q6.submit(item(2, 100, "background"))
        check(s4 == "deferred_overflow" and len(q6.items) == 2 and q6.deferred == 1 and
              all(x.mandatory for x in q6.items),
              "overflow defers new work instead of evicting mandatory items")
        # budget planner catalog/priorities and mandatory semantics
        cat = sm.PLAN_CATALOG
        check([p["priority"] for p in cat] == sorted([p["priority"] for p in cat], reverse=True) and
              len(cat) == 6 and cat[-1]["name"] == "lod0_no_shadow_no_reflection" and
              all(len(sm.plan_runner_args(p)) == 6 for p in cat),
              "priority plan catalog is ordered and maps to explicit runner flags")
        model_path = os.path.join(ROOT, "assets", "prototypes", "runtime_scheduler_cost_model.json")
        model_json = json.load(open(model_path)) if os.path.exists(model_path) else {}
        cm = sm.LinearPassCostModel()
        cm.pass_w = model_json.get("pass_weights")
        cm.pass_b = model_json.get("pass_intercept", 0.0)
        cm.plan_w = model_json.get("plan_weights")
        cm.plan_b = model_json.get("plan_intercept", 0.0)
        cm.diagnostics = model_json.get("diagnostics", {})
        check(len(cm.plan_w or []) == len(sm.PLAN_FEATURE_NAMES) and
              cm.diagnostics.get("plan_metrics", {}).get("heldout", {}).get("rows", 0) == 24 and
              cm.diagnostics.get("plan_metrics", {}).get("heldout", {}).get("r2", -9) > 0.0 and
              cm.diagnostics.get("pass_metrics", {}).get("heldout", {}).get("rows", 0) > 100,
              "committed calibrated cost model loads with concrete held-out plan/pass diagnostics")
        planner = sm.BudgetPlanner(cm)
        hi = planner.plan(meta, 1000.0)
        lo = planner.plan(meta, 1e-6)
        check(hi["selected_plan"]["name"] == "full_lod2_shadow_reflection" and
              hi["budget_exhausted"] is False and hi["mandatory_executed"] is True and
              hi["deferred_low_priority"] == [],
              "high frame budget selects full priority plan without deferral")
        check(lo["selected_plan"]["name"] == "lod0_no_shadow_no_reflection" and
              lo["budget_exhausted"] is True and lo["mandatory_executed"] is True and
              lo["predicted_gpu_ms"] > lo["budget_ms"] and
              set(lo["deferred_low_priority"]) == {"reflection", "fine_detail", "shadows"},
              "exhausted frame budget still selects mandatory plan and flags all deferred optional work")
        # generic planner consistency at a mid budget
        preds = [cm.predict_plan_ms(meta, p) for p in cat]
        mid_budget = preds[-2] + 1e-4
        mid = planner.plan(meta, mid_budget)
        fit_idx = [i for i, p in enumerate(preds) if p <= mid_budget]
        check((not fit_idx and mid["budget_exhausted"] and mid["selected_plan"]["name"] == cat[-1]["name"]) or
              (fit_idx and mid["selected_plan"]["name"] == cat[fit_idx[0]]["name"] and not mid["budget_exhausted"]),
              "planner chooses the highest-priority fitted catalog plan")
        # temporal invalidation rules
        scene_hash = "sceneA"; geom_hash = "geomA"; pars_hash = "paramsA"
        camA = np.zeros(16, dtype=np.float64)
        camB = camA.copy(); camB[0] = 0.5
        prev = {"scene_hash": scene_hash, "geometry_hash": geom_hash, "params_hash": pars_hash, "camera": camA}
        d0 = sm.temporal_decision(None, scene_hash, camA)
        d1 = sm.temporal_decision(prev, scene_hash, camA, geom_hash, pars_hash)
        d2 = sm.temporal_decision(prev, scene_hash, camB, geom_hash, pars_hash)
        d3 = sm.temporal_decision(prev, "sceneB", camA, geom_hash, pars_hash)
        d4 = sm.temporal_decision(prev, scene_hash, camA, "geomB", pars_hash)
        d5 = sm.temporal_decision(prev, scene_hash, camA, geom_hash, "paramsB")
        d6 = sm.temporal_decision(prev, scene_hash, np.zeros(4), geom_hash, pars_hash)
        check(d0["reuse_hit_cache"] is False and d1["reuse_hit_cache"] is True and
              d1["invalidated"] is False and d1["reason"] == "camera_scene_params_unchanged",
              "temporal cache reuses only identical validated state")
        check(d2["reuse_hit_cache"] is False and d2["invalidated"] is True and
              d2["reason"].startswith("camera_changed") and d2["reuse_lod_history"] is True,
              "camera change invalidates hit cache but keeps revalidated LOD hint")
        check(d3["invalidated"] and d3["reason"] == "scene_hash_changed" and not d3["reuse_lod_history"],
              "scene change invalidates temporal hit cache and LOD history")
        check(d4["invalidated"] and d4["reason"] == "moving_geometry_changed" and
              d5["invalidated"] and d5["reason"] == "material_or_option_params_changed",
              "moving geometry and parameter/option changes invalidate temporal cache")
        check(d6["invalidated"] and d6["reason"] == "invalid_previous_camera_shape" and not d6["reuse_hit_cache"],
              "malformed previous camera state is rejected instead of reused")

        # -------------------------------------------------------- GPU runner tests
        data_b, outs_b = run_raw(runner, shaders_dir, scene_path, meta, "baseline", frames=3,
                                 prefix_dir=tmp, tag="gpu_baseline")
        check(outs_b["pixels"].shape == (3, 96, 128) and outs_b["depth"].shape == (3, 96, 128) and
              np.any(outs_b["depth"][0] >= 0.0) and np.any(outs_b["depth"][0] < 0.0),
              "Vulkan baseline produces RGB-D frames with hits and background")
        data_b2, outs_b2 = run_raw(runner, shaders_dir, scene_path, meta, "baseline", frames=3,
                                   prefix_dir=tmp, tag="gpu_baseline2")
        check(np.array_equal(outs_b["pixels"], outs_b2["pixels"]) and
              np.array_equal(outs_b["depth"], outs_b2["depth"]),
              "baseline GPU outputs are bit-deterministic across runs")
        cleanup(data_b2)
        # CPU/GPU consistency on sampled pixels (camera ray and traceDirect identical)
        W, H = meta["width"], meta["height"]
        cam0 = meta["camera_frames"][0]
        ro, fwd, right, up = sl.camera_basis(cam0["position"], cam0["target"], W / H)
        tan_half = math.tan(math.radians(sl.FOV_DEG) * 0.5)
        prims = defn["prims"]
        def cpu_trace(px):
            x = px % W + 0.5; y = px // W + 0.5
            ndcx = x / W * 2.0 - 1.0; ndcy = 1.0 - y / H * 2.0
            rd = fwd + right * ndcx * (W / H) * tan_half + up * ndcy * tan_half
            rd = rd / np.linalg.norm(rd)
            t = 0.0; eps = 0.0015
            for _ in range(128):
                d = float(sl.eval_scene_np(prims, (ro + rd * t)[None, :])[0])
                if d < eps:
                    return t
                t += max(d * 0.9, eps * 0.5)
                if t > 12.0:
                    break
            return -1.0
        rrng = np.random.default_rng(101)
        sample_px = rrng.integers(0, W * H, size=96)
        gd = outs_b["depth"][0].reshape(-1)
        agree = 0
        diffs = []
        for px in sample_px:
            cv = cpu_trace(int(px)); gv = float(gd[px])
            if (cv >= 0) == (gv >= 0):
                agree += 1
                if cv >= 0:
                    diffs.append(abs(cv - gv))
        check(agree == len(sample_px) and len(diffs) > 5 and max(diffs) < 1e-4,
              "CPU scalar trace and GPU baseline depth agree on sampled pixels",
              f"agree={agree}/{len(sample_px)} maxdiff={max(diffs) if diffs else 1:.2e}")
        check(np.all(np.isfinite(outs_b["depth"])) and float(np.max(outs_b["depth"])) < 12.0 + 1e-3,
              "GPU depth output is finite and bounded by tmax")

        ref = {"pixels": outs_b["pixels"], "depth": outs_b["depth"]}
        strategy_runs = {}
        for strat, hyst in [("front_to_back", 0.0), ("hierarchical_pruning", 0.0),
                            ("adaptive_lod", 1.0), ("active_compaction", 0.0),
                            ("persistent_queue", 0.0), ("wavefront", 0.0),
                            ("temporal", 1.0), ("combined", 1.0)]:
            d, o = run_raw(runner, shaders_dir, scene_path, meta, strat, frames=3, hyst=hyst,
                           prefix_dir=tmp, tag="gpu_" + strat)
            strategy_runs[strat] = (d, o)
            c = counters_of(d, 0)
            q0 = image_quality(o["pixels"][0], o["depth"][0], ref["pixels"][0], ref["depth"][0])
            q2 = image_quality(o["pixels"][2], o["depth"][2], ref["pixels"][2], ref["depth"][2])
            if strat in ("front_to_back", "hierarchical_pruning", "active_compaction", "wavefront"):
                check(q0["psnr_db"] > 40.0 and q0["hit_iou"] > 0.999 and
                      q2["hit_iou"] > 0.999 and q2["psnr_db"] > 40.0,
                      f"{strat} preserves visibility/depth vs baseline stable and rapid frames",
                      f"PSNR0={q0['psnr_db']:.2f} IoU0={q0['hit_iou']:.4f} PSNR2={q2['psnr_db']:.2f}")
            elif strat in ("adaptive_lod", "combined"):
                check(q0["psnr_db"] > 35.0 and q0["hit_iou"] > 0.999 and q2["hit_iou"] > 0.999,
                      f"{strat} adaptive LOD output matches baseline visibility with measured quality",
                      f"PSNR0={q0['psnr_db']:.2f} hit_mismatch={q0['hit_mismatch']}")
            elif strat == "persistent_queue":
                check(np.array_equal(o["pixels"], ref["pixels"]) and np.array_equal(o["depth"], ref["depth"]),
                      "persistent work-queue mapping is pixel/depth identical to baseline")
            elif strat == "temporal":
                f1 = d["last_repeat_frames"][1]; f2 = d["last_repeat_frames"][2]
                check(f1["temporal_hit"] is True and f1["gpu_ms"] == 0.0 and
                      not f1["temporal_invalidation"] and
                      np.array_equal(o["pixels"][1], o["pixels"][0]) and
                      np.array_equal(o["depth"][1], o["depth"][0]),
                      "temporal strategy reuses identical static frame with zero GPU passes and exact hit/depth")
                check(f2["temporal_invalidation"] is True and not f2["temporal_hit"] and
                      f2["gpu_ms"] > 0.0 and q2["hit_iou"] > 0.999,
                      "temporal strategy invalidates on rapid camera frame2 and retraces",
                      f"gpu2={f2['gpu_ms']:.3f} ms, hits={c.get('hits', 0)}")
            if strat == "active_compaction":
                check(0 < c.get("active_ray_attempts", 0) <= W * H and c.get("queue_pushes", 0) > 0,
                      "active-ray compaction compacts only occupied-hit rays",
                      f"active={c.get('active_ray_attempts')} / {W*H}")
                d_ov, o_ov = run_raw(runner, shaders_dir, scene_path, meta, strat, frames=1, qcap=2,
                                     prefix_dir=tmp, tag="gpu_comp_overflow")
                cov = counters_of(d_ov, 0)
                qov = image_quality(o_ov["pixels"][0], o_ov["depth"][0], ref["pixels"][0], ref["depth"][0])
                check(cov.get("queue_overflow", 0) > 0 and
                      cov.get("compact_inline_fallback", 0) == cov.get("queue_overflow", 0) and
                      qov["hit_iou"] > 0.999 and qov["psnr_db"] > 40.0,
                      "active compaction queue overflow falls back inline without losing geometry",
                      f"overflow={cov.get('queue_overflow')} fallback={cov.get('compact_inline_fallback')} PSNR={qov['psnr_db']:.2f}")
                cleanup(d_ov)
            if strat == "wavefront":
                qsum = c.get("queue_shadow", 0) + c.get("queue_reflection", 0) + c.get("queue_transmission", 0)
                sec = c.get("shadow_queries", 0) + c.get("reflection_queries", 0) + c.get("transmission_queries", 0)
                check(qsum > 0 and c.get("queue_shadow", 0) > 0 and c.get("queue_reflection", 0) > 0 and
                      c.get("queue_transmission", 0) > 0 and sec > 0 and
                      c.get("transmission_queries", 0) > 0,
                      "wavefront separates shadow/reflection/transmission query queues and executes them",
                      f"queues={qsum} secondary={sec} transmission={c.get('transmission_queries')}")
                d_wov, o_wov = run_raw(runner, shaders_dir, scene_path, meta, strat, frames=1, qcap=2,
                                       prefix_dir=tmp, tag="gpu_wave_overflow")
                cw = counters_of(d_wov, 0)
                qw = image_quality(o_wov["pixels"][0], o_wov["depth"][0], ref["pixels"][0], ref["depth"][0])
                secw = cw.get("shadow_queries", 0) + cw.get("reflection_queries", 0) + cw.get("transmission_queries", 0)
                check(cw.get("queue_overflow", 0) > 0 and secw > 0 and
                      qw["hit_iou"] > 0.999 and qw["psnr_db"] > 40.0,
                      "wavefront secondary queue overflow falls back inline and preserves shading/visibility",
                      f"overflow={cw.get('queue_overflow')} secondary={secw} PSNR={qw['psnr_db']:.2f}")
                cleanup(d_wov)
            if strat == "hierarchical_pruning":
                check(c.get("field_samples", 0) < counters_of(data_b, 0).get("field_samples", 1) and
                      c.get("node_tests", 0) > 0 and c.get("leaf_visits", 0) > 0,
                      "hierarchical pruning visits octree nodes/leaves with fewer field samples than baseline",
                      f"fields {c.get('field_samples')} vs {counters_of(data_b, 0).get('field_samples')}")
            if strat == "adaptive_lod":
                check(c.get("field_samples", 0) <= counters_of(strategy_runs["hierarchical_pruning"][0], 0).get("field_samples", 0) + 5,
                      "adaptive LOD reuses hierarchical field evaluation budget")
            if strat == "persistent_queue":
                check(d["repeat_frame_gpu_ms"][0][0] >= 0.0 and c.get("hits", 0) > 0,
                      "persistent queue executes all pixel work through atomic pool")
            cleanup(d) if strat not in ("hierarchical_pruning", "adaptive_lod") else None

        # explicit frame-budget plan (mandatory low-detail no-shadow/no-reflection)
        low_args = sm.plan_runner_args(sm.PLAN_CATALOG[-1])
        d_low, o_low = run_raw(runner, shaders_dir, scene_path, meta, "frame_budget", frames=1,
                               hyst=1.0, extra=low_args, prefix_dir=tmp, tag="gpu_budget_low")
        cl = counters_of(d_low, 0)
        ql = image_quality(o_low["pixels"][0], o_low["depth"][0], ref["pixels"][0], ref["depth"][0])
        check(cl.get("deferred_shadow", 0) > 0 and cl.get("deferred_reflection", 0) > 0 and
              cl.get("deferred_transmission", 0) == 0 and cl.get("transmission_queries", 0) > 0,
              "frame budget defers optional shadows/reflection but always executes mandatory transmission",
              f"deferred_shadow={cl.get('deferred_shadow')} deferred_refl={cl.get('deferred_reflection')} trans={cl.get('transmission_queries')}")
        check(ql["hit_frac"] > 0.05 and np.any(o_low["pixels"][0] > 0) and
              cl.get("hits", 0) > 0 and cl.get("field_samples", 0) > 0,
              "budget-exhausted/mandatory plan still writes complete primary visibility output")
        cleanup(d_low)
        full_args = sm.plan_runner_args(sm.PLAN_CATALOG[0])
        d_full, o_full = run_raw(runner, shaders_dir, scene_path, meta, "frame_budget", frames=1,
                                 hyst=1.0, extra=full_args, prefix_dir=tmp, tag="gpu_budget_full")
        cf = counters_of(d_full, 0)
        qfull = image_quality(o_full["pixels"][0], o_full["depth"][0], ref["pixels"][0], ref["depth"][0])
        check(cf.get("deferred_shadow", 0) == 0 and cf.get("deferred_reflection", 0) == 0 and
              qfull["hit_iou"] > 0.999 and qfull["psnr_db"] > 35.0,
              "full frame-budget plan performs all optional queries with high visibility agreement",
              f"PSNR={qfull['psnr_db']:.2f} IoU={qfull['hit_iou']:.4f}")
        cleanup(d_full)

        # LOD hysteresis on smooth camera sequence
        d_no, _o_no = run_raw(runner, shaders_dir, tmp / "smooth.scene", smooth_meta, "adaptive_lod",
                              frames=5, hyst=0.0, prefix_dir=tmp, tag="gpu_smooth_no")
        d_yes, _o_yes = run_raw(runner, shaders_dir, tmp / "smooth.scene", smooth_meta, "adaptive_lod",
                                frames=5, hyst=1.0, prefix_dir=tmp, tag="gpu_smooth_yes")
        ch_no = sum(counters_of(d_no, f).get("lod_changes", 0) for f in range(5))
        ch_yes = sum(counters_of(d_yes, f).get("lod_changes", 0) for f in range(5))
        check(ch_no > 0 and ch_yes < ch_no and ch_yes <= max(2.0, 0.10 * ch_no),
              "LOD hysteresis strongly suppresses projected-error LOD changes on smooth camera motion",
              f"no_hyst={ch_no} hyst={ch_yes}")
        check(all(np.all(np.isfinite(_o_no["depth"][f])) for f in range(5)) and
              all(np.all(np.isfinite(_o_yes["depth"][f])) for f in range(5)),
              "LOD transitions keep depth finite across smooth camera sequence")
        cleanup(d_no); cleanup(d_yes)

        # workgroup variant + persistent group mapping output checks
        d_wg, o_wg = run_raw(runner, shaders_dir=tmp / "shaders_wg32", scene=scene_path, meta=meta,
                             strategy="hierarchical_pruning", frames=1, local_size=32,
                             prefix_dir=tmp, tag="gpu_wg32")
        qwg = image_quality(o_wg["pixels"][0], o_wg["depth"][0], ref["pixels"][0], ref["depth"][0])
        check(d_wg.get("local_size") == 32 and qwg["hit_iou"] > 0.999 and qwg["psnr_db"] > 40.0,
              "workgroup-size 32 variant runs with correct dispatch and preserves visibility",
              f"PSNR={qwg['psnr_db']:.2f}")
        cleanup(d_wg)
        d_pg, o_pg = run_raw(runner, shaders_dir, scene_path, meta, "persistent_queue",
                             frames=1, persistent_groups=16, prefix_dir=tmp, tag="gpu_pg16")
        check(np.array_equal(o_pg["pixels"][0], ref["pixels"][0]) and
              np.array_equal(o_pg["depth"][0], ref["depth"][0]),
              "persistent pool size 16 processes exact full pixel set")
        cleanup(d_pg)
        # adversarial runner rejection checks
        bad_scene = tmp / "bad.scene"
        bad_scene.write_bytes(b"not-a-schedule-scene")
        pr = subprocess.run([str(runner), "--scene", str(bad_scene), "--shaders", str(shaders_dir),
                             "--strategy", "baseline", "--out-prefix", str(tmp / "bad")],
                            capture_output=True, text=True, timeout=60)
        pr2 = subprocess.run([str(runner), "--scene", str(scene_path), "--shaders", str(shaders_dir),
                              "--strategy", "not_a_strategy", "--out-prefix", str(tmp / "bad2")],
                             capture_output=True, text=True, timeout=60)
        check(pr.returncode != 0 and pr2.returncode != 0,
              "runner rejects malformed scenes and unknown strategies with explicit errors")
        # cleanup held outputs
        cleanup(data_b)
        for st, (d, _o) in strategy_runs.items():
            cleanup(d)

        # ------------------------------------------------- production regression
        sdfc = os.path.join(ROOT, "build", "sdfc")
        prod_png = tmp / "prod_render.png"
        prd = subprocess.run([sdfc, "render", "--asset", os.path.join(ROOT, "assets", "algorithms", "none.sdfc"),
                              "--out", str(prod_png), "--width", "96", "--height", "72",
                              "--lod", "auto", "--target-px", "1.0"],
                             cwd=ROOT, capture_output=True, text=True, timeout=180)
        check(prd.returncode == 0 and prod_png.exists(),
              "existing production sdfc renderer still renders committed .sdfc asset")
        if prod_png.exists():
            im = Image.open(prod_png)
            arr = np.asarray(im.convert("RGB"))
            check(im.size == (96, 72) and arr.size > 0 and float(arr.std()) > 0.5,
                  "production regression render is non-degenerate PNG with correct dimensions")
        check(os.path.getsize(os.path.join(ROOT, "assets", "algorithms", "none.sdfc")) > 0 and
              open(os.path.join(ROOT, "assets", "algorithms", "none.sdfc"), "rb").read(4) == b"SDFC",
              "committed .sdfc format compatibility remains intact")

        # ------------------------------------------- committed artifact checks
        res_path = os.path.join(ROOT, "assets", "prototypes", "runtime_scheduler_results.json")
        md_path = os.path.join(SCHED, "RESULTS.md")
        report_tex = os.path.join(ROOT, "docs", "report", "sdf_runtime_scheduler_execution_planner.tex")
        check(os.path.exists(res_path) and os.path.exists(model_path) and os.path.exists(md_path),
              "committed runtime-scheduler results JSON, cost-model JSON and RESULTS.md exist")
        if os.path.exists(res_path):
            data = json.load(open(res_path))
            expected_scenes = {"terrain", "vegetation", "organic", "mechanical", "repeated", "thin",
                               "transparent_reflective", "high_detail_foreground", "large_distant", "rapid_camera"}
            expected_strats = {"baseline", "front_to_back", "hierarchical_pruning", "adaptive_lod",
                               "active_compaction", "persistent_queue", "wavefront", "temporal",
                               "frame_budget", "combined"}
            check(data.get("schema") == "runtime-scheduler-prototype-results-v1" and
                  data.get("status") == "success" and set(data.get("benchmark_scenes", {}).keys()) == expected_scenes and
                  len(data.get("benchmark_scenes", {})) == 10,
                  "committed results cover all 10 controlled scenes with success status")
            check(set(data.get("strategies", {}).keys()) == expected_strats and
                  all(set(data.get("main_matrix", {}).get(sc, {}).keys()) == expected_strats
                      for sc in expected_scenes),
                  "committed main matrix covers all 10 strategies x 10 scenes")
            check(all(bool(v) for v in data.get("checks", {}).values()) and
                  len(data.get("checks", {})) >= 14,
                  "all committed scheduler prototype checks pass",
                  f"checks={len(data.get('checks', {}))}")
            # verify summary/matrix numerical consistency
            mean_base = float(np.mean([data["main_matrix"][sc]["baseline"]["gpu_ms"]["frame0"]
                                       for sc in expected_scenes]))
            check(abs(mean_base - data["strategy_summary"]["baseline"]["mean_gpu_ms_frame0"]) < 1e-6 and
                  abs(mean_base - data["metrics"]["Baseline mean GPU ms/frame (frame0)"]) < 0.002,
                  "committed baseline mean GPU time matches raw matrix and headline metric",
                  f"{mean_base:.4f} ms")
            check(all(data["main_matrix"][sc]["temporal"]["temporal_flags"][1]["temporal_hit"] and
                      data["main_matrix"][sc]["temporal"]["temporal_flags"][2]["temporal_invalidation"]
                      for sc in expected_scenes),
                  "committed temporal static reuse/invalidation results exist for all scenes")
            check(all(data["main_matrix"][sc]["persistent_queue"]["quality"]["frame0"]["psnr_db"] > 45.0
                      for sc in expected_scenes) and
                  all(data["main_matrix"][sc]["hierarchical_pruning"]["quality"]["frame0"]["hit_iou"] > 0.98
                      for sc in expected_scenes),
                  "committed persistent/hierarchical quality validations pass across all scenes")
            check(data["cost_model"]["diagnostics"]["plan_metrics"]["heldout"]["rows"] == 24 and
                  data["cost_model"]["diagnostics"]["plan_metrics"]["heldout"]["r2"] > 0.0 and
                  data["cost_model"]["diagnostics"]["pass_metrics"]["heldout"]["rows"] > 100,
                  "committed cost-model diagnostics include held-out plan/pass validation")
            sweep = data["frame_budget_experiment"]["sweep_rows"]
            check(len(sweep) == 20 and all(r["mandatory_executed"] for r in sweep) and
                  data["frame_budget_experiment"]["budget_exhausted_runs"] >= 1 and
                  all(r["deferred_transmission_events"] == 0 for r in sweep),
                  "committed frame-budget sweep reports exhaustion/overrun honestly and keeps transmission mandatory")
            check(len(data["gpu_mapping_sweep"]["rows"]) == 36 and
                  any(r["kind"] == "workgroup_size" and r["local_size"] == 32 for r in data["gpu_mapping_sweep"]["rows"]) and
                  any(r["kind"] == "persistent_groups" and r["persistent_groups"] == 256 for r in data["gpu_mapping_sweep"]["rows"]),
                  "committed GPU mapping sweep includes workgroup and persistent-pool rows")
            figs = data.get("figures", [])
            check(len(figs) == 10 and all(os.path.exists(os.path.join(ROOT, f["path"])) for f in figs) and
                  all(os.path.getsize(os.path.join(ROOT, f["path"])) > 1024 for f in figs),
                  "all 10 committed runtime-scheduler figures exist and are non-empty")
            check(all("radv_shader_stats" in data["strategy_summary"][st] and
                      data["strategy_summary"][st]["radv_shader_stats"]
                      for st in expected_strats) and
                  data["strategy_summary"]["baseline"]["max_vgprs"] > 0 and
                  all(v == 0 for st in expected_strats for v in
                      [p.get("spilled_vgprs", 0) for p in data["strategy_summary"][st]["radv_shader_stats"]]),
                  "committed RADV compiler stats report register pressure and zero VGPR spills")
            check(len(data["adversarial_checks"]) == 2 and
                  all(c.get("primary_visibility_preserved") for c in data["adversarial_checks"]),
                  "committed adversarial overflow checks preserve primary visibility")
            check("GPU mapping sweep" in open(md_path).read() and "runtime_scheduler_architecture.png" in open(md_path).read(),
                  "RESULTS.md lists mapping sweep and committed figures")
            check(os.path.exists(report_tex) and
                  "Henrique Lopes Rocha" in open(report_tex).read() and
                  "https://hdlopesrocha.github.io/" in open(report_tex).read() and
                  "pdfauthor={Henrique Lopes Rocha}" in open(report_tex).read(),
                  "standalone report source exists with required author/URL/PDF metadata")
        # report must not accidentally contain an email address in author metadata
        if os.path.exists(report_tex):
            check("@" not in open(report_tex).read().split("\\begin{document}")[0].split("\\author")[-1].split("\\date")[0],
                  "standalone report author block contains no email address")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n=== RUNTIME SCHEDULER TEST SUMMARY: {passed} passed, {failed} failed ===")
    if failures:
        print("Failures:", failures)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
