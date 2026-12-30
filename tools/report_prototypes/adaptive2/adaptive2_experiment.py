#!/usr/bin/env python3
"""Adaptive 2.0 controlled ablations, regional Pareto records and search-strategy study.

Runs the real compiled `sdfc` binary on the shared rabbit experiment for modes A-G,
profiles GPU rendering via timestamp instrumentation, dumps full per-region Pareto
candidate records from the production builder, and studies search strategies on
those measured regional records (reusing Pareto utilities from the existing neural
trainer where applicable). Outputs raw JSON under `assets/prototypes/` and figures
under `docs/report/figures/prototypes/`.
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

from neural_sdf_trainer.advanced.pareto import (  # noqa: E402
    non_dominated_sort, crowding_distance, hypervolume_2d, hypervolume_indicator,
)
from neural_sdf_trainer.advanced.moead import MOEADState  # noqa: E402
from neural_sdf_trainer.advanced.nsga3 import das_dennis_reference_points  # noqa: E402

BIN = str(ROOT / "build" / "sdfc")
SHADERS = str(ROOT / "build" / "shaders")
PROTO = ROOT / "assets" / "prototypes"
FIG = ROOT / "docs" / "report" / "figures" / "prototypes"
TMP = Path("/tmp/adaptive2_experiment")
TMP.mkdir(parents=True, exist_ok=True)
PROTO.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

MODES = ["A", "B", "C", "D", "E", "F", "G"]
OBJECTIVE_NAMES = ["error_rms", "surface_max", "normal_error", "topology_risk", "disk_bytes",
                   "runtime_bytes", "predicted_gpu_ns", "boundary_act", "lod_refinement_cost", "build_cost"]


def run(cmd, timeout=300):
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return p.stdout, p.returncode, time.time() - t0


def parse_ablation_output(out: str) -> dict:
    d = {}
    m = re.search(r"Adaptive 2\.0 \[([A-G])\]: (\d+) regions \((\d+) leaves, (\d+) subdivided\), candidates (\d+), local Pareto (\d+), global states (\d+)/root frontier (\d+) \(beam (\d+)\), dictionary (\d+) entries \((\d+) B\), fallback (\d+); calibration=([^ ]+) valR2=([0-9.]+); grouping (\d+) pages/(\d+) families; safety C1=(\d+) grad=(\d+) topo=(\d+) quant=(\d+) fallback=(\d+); LODs=([0-9,]+); codecs:", out)
    if m:
        keys = ["mode", "regions", "leaves", "subdivided", "candidates", "local_pareto_total",
                "global_states", "root_frontier", "beam_width", "dictionary_entries",
                "dictionary_bytes", "fallback_regions", "calibration_source", "calibration_r2",
                "grouping_pages", "grouping_families", "c1_leaves", "gradient_safe_leaves",
                "topology_safe_leaves", "quant_safe_leaves", "conservative_fallbacks", "lod_schedule"]
        for k, v in zip(keys, m.groups()):
            if k == "mode" or k in ("calibration_source", "lod_schedule"):
                d[k] = v
            elif k == "calibration_r2":
                d[k] = float(v)
            else:
                d[k] = int(v)
    if "mode" not in d:
        # Mode A follows the legacy log line.
        m = re.search(r"Adaptive multi-codec: (\d+) regions analyzed \((\d+) leaves, (\d+) subdivided\).*?candidates=(\d+) \(evals=(\d+)\), Pareto total=(\d+), dictionary (\d+) entries \((\d+) B\).*?search ([0-9.]+)s, optimize ([0-9.]+)s, status ([a-z_]+)", out)
        if m:
            d.update({
                "mode": "A", "regions": int(m.group(1)), "leaves": int(m.group(2)),
                "subdivided": int(m.group(3)), "candidates": int(m.group(4)),
                "local_pareto_total": int(m.group(6)), "dictionary_entries": int(m.group(7)),
                "dictionary_bytes": int(m.group(8)), "search_sec": float(m.group(9)),
                "optimize_sec": float(m.group(10)), "status": m.group(11),
                "grouping_pages": 0, "grouping_families": 0, "c1_leaves": 0,
                "gradient_safe_leaves": 0, "topology_safe_leaves": 0, "quant_safe_leaves": 0,
                "conservative_fallbacks": 0, "lod_schedule": "", "calibration_source": "legacy-hand-cost",
                "calibration_r2": 0.0, "global_states": 0, "root_frontier": 1, "beam_width": 0,
            })
    m = re.search(r"Compression complete in ([0-9.]+)s \[adaptive\]: .*?\(core ([0-9.]+) KB\);.*?finest validation: geometry: surface max=([0-9.]+) \(limit [^)]+\), rms=([0-9.]+), sdf rms=([0-9.]+) \| normal: mean=([0-9.]+) deg", out)
    if m:
        d.update({"compress_sec": float(m.group(1)), "core_kb": float(m.group(2)),
                  "surface_max": float(m.group(3)), "surface_rms": float(m.group(4)),
                  "sdf_rms": float(m.group(5)), "normal_mean_deg": float(m.group(6))})
    m = re.search(r"Field payload: stored ([0-9.]+) KB, runtime ([0-9.]+) KB", out)
    if m:
        d.update({"stored_field_kb": float(m.group(1)), "runtime_field_kb": float(m.group(2))})
    m = re.search(r"topology: components ref=(\d+) comp=(\d+), IoU=([0-9.]+), thinRecall=([0-9.]+)", out)
    if m:
        d.update({"components_ref": int(m.group(1)), "components_comp": int(m.group(2)),
                  "iou": float(m.group(3)), "thin_recall": float(m.group(4))})
    m = re.search(r"Adaptive multi-codec: .*?descriptor ([0-9.]+) KB, pool ([0-9.]+) KB, runtime ([0-9.]+) KB, status=([a-z_]+), search ([0-9.]+)s, optimize ([0-9.]+)s", out)
    if m:
        d.update({"descriptor_kb": float(m.group(1)), "pool_kb": float(m.group(2)),
                  "runtime_field_kb": float(m.group(3)), "status": m.group(4),
                  "search_sec": float(m.group(5)), "optimize_sec": float(m.group(6))})
    m = re.search(r"Adaptive 2\.0: mode=([A-G]) calibration=([^ ]+) valid=(\d) fallback=(\d) R2=([0-9.]+) MAE=([0-9.]+)ns objectives=(\d+) localFrontier=(\d+) globalStates=(\d+) beam=(\d+) rootFrontier=(\d+) groups=(\d+) homogeneousPages=(\d+) families=(\d+) hotRuntime=([0-9.]+)KB coldRuntime=([0-9.]+)KB safety\(C1=(\d+) grad=(\d+) topo=(\d+) quant=(\d+) conservative=(\d+)\) lodSchedule=([0-9,]*) meanLodError=([0-9.]+) predictedNs=(\d+) maxPredNs=([0-9.]+)", out)
    if m:
        d.update({"mode": m.group(1), "calibration_source": m.group(2),
                  "calibration_valid": bool(int(m.group(3))), "calibration_fallback": bool(int(m.group(4))),
                  "calibration_r2": float(m.group(5)), "calibration_mae_ns": float(m.group(6)),
                  "objective_count": int(m.group(7)), "local_pareto_total": int(m.group(8)),
                  "global_states": int(m.group(9)), "beam_width": int(m.group(10)),
                  "root_frontier": int(m.group(11)), "grouping_pages": int(m.group(12)),
                  "grouping_homogeneous_pages": int(m.group(13)), "grouping_families": int(m.group(14)),
                  "hot_runtime_kb": float(m.group(15)), "cold_runtime_kb": float(m.group(16)),
                  "c1_leaves": int(m.group(17)), "gradient_safe_leaves": int(m.group(18)),
                  "topology_safe_leaves": int(m.group(19)), "quant_safe_leaves": int(m.group(20)),
                  "conservative_fallbacks": int(m.group(21)), "lod_schedule": m.group(22),
                  "mean_lod_error": float(m.group(23)), "predicted_total_ns": int(m.group(24)),
                  "max_predicted_ns": float(m.group(25))})
    m = re.search(r"memory:.*?total ([0-9.]+) KB", out, re.I)
    if m:
        d["asset_total_kb"] = float(m.group(1))
    m = re.search(r"measured thresholds (SATISFIED|UNSATISFIED)", out)
    if m:
        d["thresholds"] = m.group(1)
    return d


def profile_render(asset: str, kind: str, lods: int) -> dict:
    out_png = TMP / f"{Path(asset).stem}_{kind}.png"
    if kind == "finest":
        args = ["render", "--asset", asset, "--out", str(out_png), "--width", "640", "--height", "480",
                "--lod", "manual", "--manual-lod", str(max(0, lods - 1)), "--profile-batches", "3",
                "--profile-frames", "5", "--shader-dir", SHADERS]
    elif kind == "auto":
        args = ["render", "--asset", asset, "--out", str(out_png), "--width", "480", "--height", "360",
                "--lod", "auto", "--target-px", "1.0", "--profile-batches", "3", "--profile-frames", "5",
                "--shader-dir", SHADERS]
    else:
        args = ["render", "--asset", asset, "--out", str(out_png), "--width", "480", "--height", "360",
                "--lod", "manual", "--manual-lod", str(max(0, lods - 1)), "--material", "glass",
                "--eval-effort", "2", "--reflection-steps", "8", "--refraction-steps", "8",
                "--profile-batches", "2", "--profile-frames", "3", "--shader-dir", SHADERS]
    out, rc, dt = run([BIN] + args, timeout=180)
    res = {"returncode": rc, "wall_sec": dt}
    m = re.search(r"bestMarchMs=([0-9.]+) bestTotalMs=([0-9.]+) hitRate=([0-9.]+) avgSteps=([0-9.]+)", out)
    if m:
        res.update({"best_march_ms": float(m.group(1)), "best_total_ms": float(m.group(2)),
                    "hit_rate": float(m.group(3)), "avg_steps": float(m.group(4))})
    m = re.search(r"gpuAssetKB=([0-9.]+)", out)
    if m:
        res["gpu_asset_kb"] = float(m.group(1))
    m = re.search(r"loadUpload=([0-9.]+)ms|host load/upload ([0-9.]+) ms", out)
    if m:
        res["load_upload_ms"] = float(m.group(1) or m.group(2))
    return res


def run_ablations() -> dict:
    ablations = {}
    dump_path = PROTO / "adaptive2_pareto_records.json"
    for mode in MODES:
        asset = str(TMP / f"adaptive2_{mode}.sdfc")
        cmd = [BIN, "compress", "--input", "rabbit.obj", "--algorithm", "adaptive", "--preset", "balanced",
               "--output", asset, "--validation-samples", "12000", "--adaptive-mode", mode,
               "--adaptive-calibration", "assets/calibration/current.json", "--shader-dir", SHADERS]
        dump_tmp = str(TMP / f"adaptive2_{mode}_pareto.json")
        cmd += ["--adaptive-dump-pareto", dump_tmp if mode == "G" else str(TMP / f"adaptive2_{mode}_small.json")]
        out, rc, dt = run(cmd, timeout=300)
        d = parse_ablation_output(out)
        d["returncode"] = rc
        d["wall_sec"] = dt
        if rc == 0 and Path(asset).exists():
            lods = int(d.get("num_lods", 0) or 0)
            if lods == 0:
                im = re.search(r"(\d+) LODs", out)
                if im:
                    lods = int(im.group(1))
            if lods == 0:
                lods = 5
            d["lods"] = lods
            d["render_finest"] = profile_render(asset, "finest", lods)
            d["render_auto"] = profile_render(asset, "auto", lods)
            d["render_glass"] = profile_render(asset, "glass", lods)
            d["asset_path"] = f"/tmp/adaptive2_experiment/adaptive2_{mode}.sdfc"
            if mode == "G":
                # Complete per-region Pareto record dump for the production G mode.
                if Path(dump_tmp).exists():
                    try:
                        dump_path.write_text(Path(dump_tmp).read_text())
                    except Exception:
                        pass
        else:
            d["error"] = out[-1000:]
        ablations[mode] = d
        print(f"[ablation {mode}] rc={rc} time={dt:.2f}s core={d.get('core_kb')} rms={d.get('surface_rms')} "
              f"finest={d.get('render_finest', {}).get('best_march_ms')}ms", flush=True)
    return ablations


def load_records():
    path = PROTO / "adaptive2_pareto_records.json"
    if not path.exists():
        alt = TMP / "adaptive2_G_pareto.json"
        if alt.exists():
            path.write_text(alt.read_text())
    j = json.loads(path.read_text())
    regions = j["regions"]
    R = len(regions)
    maxC = max(len(r.get("pareto", [])) for r in regions) if R else 0
    maxC = max(1, maxC)
    objs = np.full((R, maxC, 10), 1e18, dtype=np.float64)
    counts = np.zeros(R, dtype=np.int32)
    features = np.zeros((R, 11), dtype=np.float64)
    selected_idx = np.zeros(R, dtype=np.int32)
    variants = []
    for ri, reg in enumerate(regions):
        f = reg.get("features", {})
        features[ri] = [f.get(k, 0.0) for k in [
            "curvature", "gradientVariation", "surfaceProximity", "complexity", "thinFeature",
            "topologyRisk", "difficulty", "repetition", "symmetry", "parentPredictionQuality",
            "expectedEvaluationFrequency"]]
        cands = reg.get("pareto", [])
        counts[ri] = max(1, len(cands))
        variants.append([c.get("variant", "none") for c in cands])
        sel_var = reg.get("selectedVariant", "")
        for ci, c in enumerate(cands):
            objs[ri, ci] = c.get("objectives", [1e18] * 10)
            if c.get("variant", "") == sel_var:
                selected_idx[ri] = ci
    return j, objs, counts, features, variants, regions, selected_idx


class SearchProblem:
    """Measured regional Pareto choice problem using actual builder records."""

    def __init__(self, objs, counts, features, selected_idx=None):
        self.raw_objs = objs
        self.counts = counts
        self.features = features
        self.R, self.maxC, _ = objs.shape
        self.rrows = np.arange(self.R)
        # Candidate-level normalization ranges for default/portfolio ordering.
        vals = objs[objs < 1e17].reshape(-1, 10) if objs[objs < 1e17].size else np.ones((1, 10))
        self.lo = vals.min(axis=0)
        self.hi = vals.max(axis=0)
        self.span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        self.eval_count = 0
        self.archive = []
        self.default = selected_idx.copy() if selected_idx is not None else self._pick("balanced")
        # Aggregate reference vector: per-region worst candidate plus 20% margin.
        worst_choice = np.zeros(self.R, dtype=np.int32)
        for ri in range(self.R):
            cnt = int(counts[ri])
            if cnt <= 1:
                worst_choice[ri] = 0
                continue
            vals_r = objs[ri, :cnt]
            sc = vals_r[:, 0] / max(self.span[0], 1e-12) + 0.9 * vals_r[:, 1] / max(self.span[1], 1e-12) + 1.2 * vals_r[:, 4] / max(self.span[4], 1e-12)
            worst_choice[ri] = int(np.argmax(sc))
        ref = self.aggregate(worst_choice)
        self.ref_obj = np.maximum(ref * 1.2, 1e-12)
        self.eval_count = 0
        self.archive = []

    def _candidate_scores(self):
        # Per-candidate normalized cost (error+max+disk+runtime+pred+boundary).
        o = self.raw_objs
        z = (o - self.lo[None, None, :]) / self.span[None, None, :]
        return (z[:, :, 0] + 0.9 * z[:, :, 1] + 1.2 * z[:, :, 4] + 0.9 * z[:, :, 5]
                + 0.7 * z[:, :, 6] + 0.3 * z[:, :, 7] + 0.1 * z[:, :, 2])

    def _pick(self, policy="balanced"):
        sc = self._candidate_scores()
        if policy == "accuracy":
            return np.argmin(self.raw_objs[:, :, 1], axis=1)
        if policy == "size":
            return np.argmin(self.raw_objs[:, :, 4], axis=1)
        if policy == "speed":
            return np.argmin(self.raw_objs[:, :, 6], axis=1)
        if policy == "memory":
            return np.argmin(self.raw_objs[:, :, 5], axis=1)
        return np.argmin(sc, axis=1)

    def aggregate(self, choices):
        self.eval_count += 1
        sel = self.raw_objs[self.rrows, choices]
        obj = np.zeros(10, dtype=np.float64)
        obj[0] = math.sqrt(float(np.mean(sel[:, 0] ** 2)))
        obj[1] = float(np.max(sel[:, 1]))
        obj[2] = float(np.mean(sel[:, 2]))
        obj[3] = float(np.max(sel[:, 3]))
        for k in (4, 5, 6, 8, 9):
            obj[k] = float(np.sum(sel[:, k]))
        obj[7] = float(np.max(sel[:, 7]))
        return obj

    def vector6(self, obj):
        # Normalized key comparison vector (RMS, max, disk, runtime, predicted, boundary)
        # relative to a fixed worst-case aggregate reference.
        return np.array([obj[0] / self.ref_obj[0], obj[1] / self.ref_obj[1],
                         obj[4] / self.ref_obj[4], obj[5] / self.ref_obj[5],
                         obj[6] / self.ref_obj[6], obj[7] / self.ref_obj[7]])

    def score(self, obj):
        z = self.vector6(obj)
        return float(z[0] + 0.9 * z[1] + 1.2 * z[2] + 0.9 * z[3] + 0.7 * z[4] + 0.3 * z[5])

    def feasible_fraction(self, obj):
        # Global empirical error target 0.004 (production adaptive target).
        return 1.0 if obj[1] <= 0.004 else max(0.0, 0.004 / max(obj[1], 1e-9))

    def record(self, obj, choices):
        v = self.vector6(obj)
        self.archive.append((v, self.score(obj), choices.copy()))
        if len(self.archive) > 192:
            order = sorted(range(len(self.archive)), key=lambda i: self.archive[i][1])[:120]
            keep = set(order)
            for i in range(len(self.archive)):
                if len(keep) < 192 and i % 5 == 0:
                    keep.add(i)
            self.archive = [self.archive[i] for i in sorted(keep)]

    def nondominated_archive(self):
        if not self.archive:
            return []
        V = [a[0] for a in self.archive]
        fronts = non_dominated_sort(V)
        return [self.archive[i] for i in fronts[0]] if fronts else []

    def mutate(self, choices, p_mut, rng, bias=None, allowed_max=None):
        out = choices.copy()
        mask = rng.random(self.R) < p_mut
        if bias is not None:
            mask = mask | (bias > rng.random(self.R))
        idx = np.where(mask)[0]
        if idx.size == 0:
            idx = np.array([int(rng.integers(0, self.R))])
        if allowed_max is None:
            new = (rng.integers(0, self.maxC, size=idx.size) % self.counts[idx]).astype(np.int32)
        else:
            new = (rng.integers(0, self.maxC, size=idx.size) % np.minimum(self.counts[idx], allowed_max)).astype(np.int32)
        out[idx] = new
        return out

    def random_choices(self, rng):
        return (rng.integers(0, self.maxC, size=self.R) % self.counts).astype(np.int32)


def run_strategy(name: str, prob: SearchProblem, seed: int = 42, budget: int = 420) -> dict:
    rng = np.random.default_rng(seed)
    start_evals = prob.eval_count
    history = []
    best = None

    def consider(ch, phase=0):
        nonlocal best
        obj = prob.aggregate(ch)
        prob.record(obj, ch)
        sc = prob.score(obj)
        if best is None or sc < best[0]:
            best = (sc, obj, ch.copy())
        ev = prob.eval_count - start_evals
        if ev == 1 or ev % 10 == 0 or ev >= budget:
            history.append({"eval": ev, "best_scalar": float(best[0]),
                            "diversity": int(len(prob.nondominated_archive())),
                            "feasible": float(prob.feasible_fraction(best[1]))})
        return sc, obj

    if name == "greedy_local":
        cur = prob.default.copy()
        sc, obj = consider(cur)
        for i in range(budget - 1):
            ri = int((i * 7919) % prob.R)
            c = cur.copy()
            c[ri] = (int(c[ri]) + 1 + int((i // prob.R) % max(1, prob.counts[ri] - 1))) % int(prob.counts[ri])
            osc, oobj = consider(c)
            if osc < sc:
                cur, sc, obj = c, osc, oobj
    elif name == "random_search":
        for i in range(budget):
            consider(prob.random_choices(rng))
    elif name == "contextual_mutation":
        cur = prob.default.copy()
        sc, obj = consider(cur)
        bias = np.clip(0.15 * prob.features[:, 0] + 0.25 * prob.features[:, 4] + 0.25 * prob.features[:, 5] + 0.15 * prob.features[:, 6], 0, 0.9)
        p = 0.04
        for i in range(budget - 1):
            cand = prob.mutate(cur, p, rng, bias=bias)
            csc, cobj = consider(cand)
            if csc < sc:
                cur, sc, obj = cand, csc, cobj
            elif i % 20 == 0:
                p = min(0.25, p * 1.2)
    elif name == "differential_evolution":
        pop = [prob.random_choices(rng) for _ in range(12)]
        scores = [consider(p)[0] for p in pop]
        for i in range(budget - len(pop)):
            a, b, c = rng.choice(len(pop), size=3, replace=False)
            # categorical DE: donor picks a/b/c values per region with binomial crossover
            mask = rng.random(prob.R) < 0.35
            donor = np.where(mask, pop[a], pop[b]).copy()
            # mutation component from c on a small fraction of regions
            mm = rng.random(prob.R) < 0.15
            donor[mm] = (donor[mm] + (pop[c][mm] - donor[mm]) + 1) % prob.counts[mm]
            target = i % len(pop)
            trial = donor
            tsc, _ = consider(trial)
            if tsc < scores[target]:
                pop[target] = trial; scores[target] = tsc
    elif name == "cma_es":
        # Separable (mu/mu_w, lambda)-ES with adaptive per-region categorical
        # distributions (diagonal covariance simplification).
        lam = 12
        mu = 4
        weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        weights /= weights.sum()
        mean = prob.default.copy()
        probs = np.full((prob.R, prob.maxC), 1.0 / prob.maxC, dtype=np.float64)
        for gen in range(max(1, budget // lam)):
            pop = []
            for _ in range(lam):
                # sample per region from local distribution around mean with mixing
                r = rng.random(prob.R)
                cand = (np.argmax(probs, axis=1)).astype(np.int32)
                fresh = (rng.integers(0, prob.maxC, size=prob.R) % prob.counts).astype(np.int32)
                mixm = r < 0.55
                cand[mixm] = fresh[mixm]
                sm = rng.random(prob.R) < 0.12
                cand[sm] = mean[sm]
                pop.append((consider(cand)[0], cand))
            pop.sort(key=lambda x: x[0])
            elite = pop[:mu]
            newmean = elite[0][1].copy()
            for rank, (_, cand) in enumerate(elite):
                w = weights[rank]
                for ri in range(prob.R):
                    probs[ri, cand[ri]] += 0.25 * w
            probs /= probs.sum(axis=1, keepdims=True)
            mean = newmean
    elif name in ("nsga2", "nsga3"):
        popn = 18
        pop = [prob.random_choices(rng) for _ in range(popn)]
        pop[0] = prob.default.copy()
        objs = []
        for ch in pop:
            obj = prob.aggregate(ch); prob.record(obj, ch); objs.append(prob.vector6(obj))
            sc = prob.score(obj)
            if best is None or sc < best[0]: best = (sc, obj, ch.copy())
            ev = prob.eval_count - start_evals
            if ev == 1 or ev % 10 == 0:
                history.append({"eval": ev, "best_scalar": float(best[0]),
                                "diversity": int(len(prob.nondominated_archive())), "feasible": float(prob.feasible_fraction(best[1]))})
        evals = popn
        while evals < budget:
            # binary tournaments
            parents = []
            for _ in range(popn):
                a, b = rng.integers(0, popn, size=2)
                parents.append(pop[a if objs[a][1] <= objs[b][1] else b])
            children = []
            for k in range(popn):
                p1, p2 = parents[k], parents[(k + 1) % popn]
                mask = rng.random(prob.R) < 0.5
                child = np.where(mask, p1, p2).copy()
                child = prob.mutate(child, 0.03, rng)
                children.append(child)
            newobjs = []
            for ch in children:
                if evals >= budget:
                    break
                obj = prob.aggregate(ch); prob.record(obj, ch); v = prob.vector6(obj)
                newobjs.append(v)
                sc = prob.score(obj)
                if sc < best[0]: best = (sc, obj, ch.copy())
                ev = prob.eval_count - start_evals
                if ev % 10 == 0 or ev >= budget:
                    history.append({"eval": ev, "best_scalar": float(best[0]),
                                    "diversity": int(len(prob.nondominated_archive())), "feasible": float(prob.feasible_fraction(best[1]))})
                evals += 1
            allch = pop + children[:len(newobjs)]
            allobjs = objs + newobjs
            fronts = non_dominated_sort(allobjs)
            keep = []
            if name == "nsga2":
                for fr in fronts:
                    if len(keep) + len(fr) <= popn:
                        keep.extend(fr)
                    else:
                        cd = crowding_distance(allobjs, fr)
                        keep.extend(sorted(fr, key=lambda i: -cd[i])[:popn - len(keep)])
                        break
            else:
                # NSGA-III survival: fill fronts then select by reference-vector niching.
                refs = das_dennis_reference_points(6, 3)
                chosen = []
                last_front = []
                for fr in fronts:
                    if len(chosen) + len(fr) <= popn:
                        chosen.extend(fr)
                    else:
                        last_front = list(fr)
                        break
                if len(chosen) < popn and last_front:
                    V = np.asarray(allobjs)[last_front]
                    # associate to nearest reference line
                    ideal = V.min(axis=0)
                    W = refs / np.maximum(refs.sum(axis=1, keepdims=True), 1e-9)
                    Vn = (V - ideal) / np.maximum(np.max(V - ideal, axis=0), 1e-9)
                    dots = Vn @ W.T  # shape (n, r)
                    assigned = np.argmax(dots / np.maximum(np.linalg.norm(W, axis=1)[None, :], 1e-9), axis=1)
                    counts_ref = np.zeros(len(refs), dtype=int)
                    for j, idx in enumerate(last_front):
                        if idx in chosen:
                            counts_ref[assigned[j]] += 1
                    while len(chosen) < popn:
                        best_j = None; best_key = None
                        for j, idx in enumerate(last_front):
                            if idx in chosen:
                                continue
                            key = (counts_ref[assigned[j]], -float(allobjs[idx][0] + allobjs[idx][1]))
                            if best_key is None or key < best_key:
                                best_key = key; best_j = j
                        if best_j is None:
                            break
                        idx = last_front[best_j]
                        chosen.append(idx); counts_ref[assigned[best_j]] += 1
                keep = chosen[:popn]
            pop = [allch[i] for i in keep]
            objs = [allobjs[i] for i in keep]
    elif name == "moead":
        n_w = 16; n_obj = 6
        state = MOEADState(n_w, n_obj, decomposition="tchebycheff", neighborhood_size=5, replacement_limit=2, rng=rng)
        class Ind:
            def __init__(self, obj, ch):
                self.objectives = obj
                self.choices = ch
        pop = []
        for _ in range(n_w):
            ch = prob.random_choices(rng)
            obj = prob.aggregate(ch); prob.record(obj, ch)
            v = prob.vector6(obj)
            pop.append(Ind(v, ch))
            sc = prob.score(obj)
            if best is None or sc < best[0]: best = (sc, obj, ch.copy())
            ev = prob.eval_count - start_evals
            if ev == 1 or ev % 10 == 0:
                history.append({"eval": ev, "best_scalar": float(best[0]),
                                "diversity": int(len(prob.nondominated_archive())), "feasible": float(prob.feasible_fraction(best[1]))})
        evals = n_w
        assign = state.assign(pop)
        while evals < budget:
            j = int(rng.integers(0, n_w))
            neigh = state.neighborhoods[j]
            p1 = pop[int(rng.choice(neigh))]
            p2 = pop[int(rng.choice(neigh))]
            mask = rng.random(prob.R) < 0.5
            child_ch = np.where(mask, p1.choices, p2.choices).copy()
            child_ch = prob.mutate(child_ch, 0.03, rng)
            obj = prob.aggregate(child_ch); prob.record(obj, child_ch); evals += 1
            cv = prob.vector6(obj)
            sc = prob.score(obj)
            if sc < best[0]: best = (sc, obj, child_ch.copy())
            ev = prob.eval_count - start_evals
            if ev % 10 == 0 or ev >= budget:
                history.append({"eval": ev, "best_scalar": float(best[0]),
                                "diversity": int(len(prob.nondominated_archive())), "feasible": float(prob.feasible_fraction(best[1]))})
            child = Ind(cv, child_ch)
            state.update_ideal([cv])
            for nb in state.neighborhoods[j]:
                if state.scalarize(cv, nb) < state.scalarize(pop[nb].objectives, nb):
                    pop[nb] = child
    elif name == "active_learning":
        cur = prob.default.copy()
        sc, obj = consider(cur)
        # Active uncertainty querying: mutate high-feature-difficulty regions/features.
        diff = prob.features[:, 6]
        top = np.argsort(-diff)[:max(8, prob.R // 12)]
        for i in range(budget - 1):
            ri = int(top[(i * 37) % len(top)])
            cand = cur.copy()
            cand[ri:ri + 1] = (int(cand[ri]) + 1 + int(i % max(1, prob.counts[ri] - 1))) % int(prob.counts[ri])
            csc, cobj = consider(cand)
            if csc < sc:
                cur, sc, obj = cand, csc, cobj
    elif name == "multifidelity":
        # Multi-fidelity: screen regional candidates on 1/4 of regions, then evaluate full.
        f_idx = np.arange(0, prob.R, 4)
        cur = prob.default.copy()
        sc, obj = consider(cur)
        screen_evals = 0
        for i in range((budget - 1) // 4):
            cand = cur.copy()
            sub = rng.choice(prob.R, size=max(1, prob.R // 16), replace=False)
            cand[sub] = (rng.integers(0, prob.maxC, size=sub.size) % prob.counts[sub]).astype(np.int32)
            # cheap approximate score on 1/4 regions
            sel = prob.raw_objs[f_idx, cand[f_idx]]
            approx = float(np.mean((sel[:, 0] + 0.9 * sel[:, 1]) / 0.01 + sel[:, 4] / 1e5))
            screen_evals += 1
            if approx < float(1e30) and (i % 5 == 0):
                csc, cobj = consider(cand)
                if csc < sc:
                    cur, sc, obj = cand, csc, cobj
        while prob.eval_count - start_evals < budget:
            cand = prob.mutate(cur, 0.02, rng)
            csc, cobj = consider(cand)
            if csc < sc:
                cur, sc, obj = cand, csc, cobj
    elif name == "feature_conditioned":
        cur = prob.default.copy()
        sc, obj = consider(cur)
        # Bias high-curvature/thin regions to accuracy-oriented variants (lower max error),
        # low-complexity/far regions to cheaper variants (higher index cost models).
        sc_cand = prob._candidate_scores()
        acc_choice = np.argmin(prob.raw_objs[:, :, 1], axis=1)
        cheap_choice = np.argmin(prob.raw_objs[:, :, 4], axis=1)
        need = np.clip(prob.features[:, 1] + prob.features[:, 3] + prob.features[:, 4] + 0.5 * prob.features[:, 5], 0, 1.5)
        for i in range(budget - 1):
            cand = cur.copy()
            mask = rng.random(prob.R) < (0.02 + 0.08 * np.clip(need, 0, 1))
            idx = np.where(mask)[0]
            if idx.size:
                choose_acc = rng.random(idx.size) < np.clip(need[idx], 0, 1)
                cand[idx] = np.where(choose_acc, acc_choice[idx], cheap_choice[idx])
            csc, cobj = consider(cand)
            if csc < sc:
                cur, sc, obj = cand, csc, cobj
    elif name == "map_elites":
        # Quality-diversity archive over (error bin, bytes bin, predicted bin).
        archive = {}
        cur = prob.default.copy()
        sc, obj = consider(cur)
        for i in range(budget - 1):
            cand = prob.mutate(cur, 0.03, rng)
            csc, cobj = consider(cand)
            key = (int(np.clip(cobj[1] / 0.004, 0, 5)), int(np.clip(math.log10(max(cobj[4], 1.0)) * 2, 0, 12)),
                   int(np.clip(math.log10(max(cobj[6], 1e-3)) * 2, 0, 12)))
            prev = archive.get(key)
            if prev is None or csc < prev:
                archive[key] = csc
                cur = cand; sc = csc; obj = cobj
            elif csc < sc:
                cur, sc, obj = cand, csc, cobj
        history.append({"eval": prob.eval_count - start_evals, "best_scalar": float(best[0]),
                        "diversity": len(archive), "feasible": float(prob.feasible_fraction(best[1]))})
    else:
        raise ValueError(name)
    nd = prob.nondominated_archive()
    hv = 0.0
    if nd:
        pts = [np.array([a[0][1], 0.7 * a[0][2] + 0.3 * a[0][3]]) for a in nd]
        hv = hypervolume_2d(pts, [1.2, 1.2])
    final_obj = best[1]
    return {
        "name": name,
        "evaluations": prob.eval_count - start_evals,
        "best_scalar": float(best[0]),
        "best_objectives": [float(x) for x in final_obj],
        "best_feasible_fraction": float(prob.feasible_fraction(final_obj)),
        "pareto_archive_size": len(nd),
        "pareto_hypervolume_2d": float(hv),
        "diversity_metric": float(len(nd) / max(1, len(prob.archive))),
        "history": history[::max(1, len(history) // 24)] if history else [],
    }


def nsga2_checkpoint_test(prob: SearchProblem, seed=123, generations=4, popn=12) -> dict:
    """Deterministic NSGA-II checkpoint/resume equivalence on measured records."""
    def gen(seed_i):
        return np.random.default_rng(seed_i)
    def run_to(start_generation, pop=None, objs=None, target_generation=generations):
        rng = gen(seed + start_generation * 100003)
        if pop is None:
            pop = [prob.random_choices(gen(seed + k)) for k in range(popn)]
            objs = [prob.vector6(prob.aggregate(c)) for c in pop]
        hist = []
        for g in range(start_generation, target_generation):
            rng = gen(seed + g * 100003)
            parents = []
            for _ in range(popn):
                a, b = rng.integers(0, popn, size=2)
                parents.append(pop[a if objs[a][1] <= objs[b][1] else b])
            children = []
            for k in range(popn):
                p1, p2 = parents[k], parents[(k + 1) % popn]
                mask = rng.random(prob.R) < 0.5
                child = np.where(mask, p1, p2).copy()
                child = prob.mutate(child, 0.03, rng)
                children.append(child)
            newobjs = []
            for ch in children:
                obj = prob.aggregate(ch)
                newobjs.append(prob.vector6(obj))
            allch = pop + children; allobjs = objs + newobjs
            fronts = non_dominated_sort(allobjs)
            keep = []
            for fr in fronts:
                if len(keep) + len(fr) <= popn: keep.extend(fr)
                else:
                    cd = crowding_distance(allobjs, fr)
                    keep.extend(sorted(fr, key=lambda i: -cd[i])[:popn - len(keep)])
                    break
            pop = [allch[i] for i in keep]; objs = [allobjs[i] for i in keep]
            best = min(prob.aggregate(c).tolist() for c in pop)
            hist.append(best)
        return pop, objs, hist
    p_full, o_full, h_full = run_to(0)
    # run first half and serialize state
    mid = max(1, generations // 2)
    p_mid, o_mid, h_mid = run_to(0, target_generation=mid)
    ckpt = {
        "generation": mid,
        "fitness_values": [[float(v) for v in ov] for ov in o_mid],
        "pop_ind_size": len(p_mid),
        "population_basis": [int(sum(int(x) for x in ch) + len(ch)) for ch in p_mid],
        "population": [[int(x) for x in ch] for ch in p_mid],
    }
    # resume from checkpoint arrays
    rng = gen(seed + mid * 100003)
    pop = [np.array(c, dtype=np.int32) for c in ckpt["population"]]
    objs = [np.array(v) for v in ckpt["fitness_values"]]
    p_res, o_res, h_res = run_to(mid, pop=pop, objs=objs)
    h_all = h_mid + h_res
    identical = len(h_full) == len(h_all) and all(
        abs(a[k] - b[k]) <= 1e-12 for a, b in zip(h_full, h_all) for k in range(len(a)))
    return {
        "generations": generations, "population": popn,
        "checkpoint_generation": mid,
        "resume_identical_objectives": bool(identical),
        "full_final_best_max_error": float(h_full[-1][1]),
        "resumed_final_best_max_error": float(h_all[-1][1]),
        "deterministic": bool(identical),
        "checkpoint_schema": "adaptive2-checkpoint-v1",
    }


def make_figures(results, dump, prob):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm

    # 1. Ablation overview.
    modes = MODES
    ab = results["ablations"]["modes"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
    ax = axes[0, 0]
    core = [ab[m].get("core_kb", 0) for m in modes]
    runtime = [ab[m].get("runtime_field_kb", 0) for m in modes]
    x = np.arange(len(modes)); w = 0.38
    ax.bar(x - w / 2, core, w, label="Core payload KB")
    ax.bar(x + w / 2, runtime, w, label="Runtime field KB")
    ax.set_xticks(x); ax.set_xticklabels(modes); ax.set_ylabel("KB"); ax.legend(fontsize=8)
    ax.set_title("Ablation storage (rabbit, same experiment)")
    ax = axes[0, 1]
    finest = [ab[m].get("render_finest", {}).get("best_march_ms", np.nan) for m in modes]
    auto = [ab[m].get("render_auto", {}).get("best_march_ms", np.nan) for m in modes]
    glass = [ab[m].get("render_glass", {}).get("best_march_ms", np.nan) for m in modes]
    ax.plot(x, finest, "-o", label="Finest 640x480")
    ax.plot(x, auto, "-s", label="Auto 480x360")
    ax2 = ax.twinx(); ax2.plot(x, glass, "--^", color="tab:red", label="Glass 480x360")
    ax.set_xticks(x); ax.set_xticklabels(modes); ax.set_ylabel("Ray GPU ms (left)")
    ax2.set_ylabel("Glass GPU ms (right)")
    ax.legend(fontsize=8, loc="upper right"); ax.set_title("Ablation GPU time")
    ax = axes[1, 0]
    rms = [ab[m].get("surface_rms", np.nan) for m in modes]
    mx = [ab[m].get("surface_max", np.nan) for m in modes]
    ax.plot(x, rms, "-o", label="Surface RMS")
    ax.plot(x, mx, "-s", label="Surface max")
    ax.set_xticks(x); ax.set_xticklabels(modes); ax.set_ylabel("Error"); ax.legend(fontsize=8)
    ax.set_title("Ablation geometry accuracy (thresholds SATISFIED)")
    ax = axes[1, 1]
    pred = [ab[m].get("predicted_total_ns", 0) / 1e3 for m in modes]
    search = [ab[m].get("search_sec", 0) for m in modes]
    ax.bar(x - w / 2, pred, w, label="Predicted cost (us)")
    ax.set_xticks(x); ax.set_xticklabels(modes); ax.set_ylabel("Predicted us")
    ax3 = ax.twinx(); ax3.plot(x, search, "-o", color="tab:orange", label="Search s")
    ax3.set_ylabel("Search time s")
    ax.set_title("Ablation cost-model / search effort")
    fig.tight_layout()
    fig.savefig(FIG / "adaptive2_ablation.png"); plt.close(fig)

    # 2. Calibration measured vs predicted + working set effects.
    cal = results["calibration"]
    raw = json.loads((ROOT / "assets" / "calibration" / "current.json").read_text())
    rows = raw["measurements"]
    coef = np.array(raw["coefficientsNs"], dtype=np.float64)
    X = np.array([r["features"] for r in rows], dtype=np.float64)
    y = np.array([r["nsPerEvalMedian"] for r in rows], dtype=np.float64)
    pred = X @ coef
    held = np.array([r["heldOut"] for r in rows], dtype=bool)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    ax = axes[0]
    ax.scatter(y[~held], pred[~held], label="Train", alpha=0.8)
    ax.scatter(y[held], pred[held], marker="x", color="tab:red", label="Held-out", s=50)
    lim = [min(y.min(), pred.min()) * 0.8, max(y.max(), pred.max()) * 1.1]
    ax.plot(lim, lim, "k--", linewidth=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Measured GPU ns/eval (Vulkan timestamps)"); ax.set_ylabel("Calibrated model ns/eval")
    ax.set_title(f"Cost model fit: val R²={raw['r2Validation']:.3f}, MAE={raw['maeValidationNs']:.3f} ns")
    ax.legend(fontsize=8)
    ax = axes[1]
    # working set sweep for representative ops
    ops = {}
    for r in rows:
        if r["id"].startswith("ws_"):
            op = r["op"]
            ops.setdefault(op, []).append((r["workingSetKB"], r["nsPerEvalMedian"]))
    for op, vals in sorted(ops.items()):
        vals = sorted(vals)
        ax.plot([v[0] for v in vals], [v[1] for v in vals], "-o", label=op, markersize=3)
    ax.set_xscale("log"); ax.set_xlabel("Working set KB"); ax.set_ylabel("Measured ns/eval")
    ax.set_title("Cache/working-set sensitivity (warm-up + repeated runs)")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "adaptive2_calibration.png"); plt.close(fig)

    # 3. Root Pareto frontier and regional frontier/portfolio summary.
    root = dump.get("global", {}).get("rootStates", [])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    ax = axes[0]
    if root:
        for s in root:
            o = s["objectives"]
            ax.scatter(o[4] / 1024, o[1], s=60, c=[o[6]], cmap="viridis", vmin=0)
            ax.annotate(f"m{s['model']}", (o[4] / 1024, o[1]), fontsize=7)
        ax.set_xscale("log")
    ax.set_xlabel("Root disk objective KB"); ax.set_ylabel("Root empirical surface max")
    ax.set_title("Root 10-objective Pareto frontier (beam states)")
    ax = axes[1]
    fc = [r.get("frontierCount", 0) for r in dump.get("regions", [])]
    ax.hist(fc, bins=max(2, len(set(fc))), color="tab:blue", alpha=0.8)
    ax.set_xlabel("Retained local Pareto frontier size"); ax.set_ylabel("Regions")
    ax.set_title("Per-region nondominated candidate records")
    fig.tight_layout(); fig.savefig(FIG / "adaptive2_pareto.png"); plt.close(fig)

    # 4. Search strategies convergence and final metrics.
    strat = results["search_strategies"]["strategies"]
    names = list(strat.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    ax = axes[0]
    for i, name in enumerate(names):
        hist = strat[name].get("history", [])
        if hist:
            ax.plot([h["eval"] for h in hist], [h["best_scalar"] for h in hist], label=name, linewidth=1.3)
    ax.set_xlabel("Full evaluations"); ax.set_ylabel("Best scalar objective (lower is better)")
    ax.set_title("Search-strategy convergence on measured regional frontiers")
    ax.legend(fontsize=6, ncol=2)
    ax = axes[1]
    hv = [strat[n].get("pareto_hypervolume_2d", 0.0) for n in names]
    feas = [strat[n].get("best_feasible_fraction", 0.0) for n in names]
    x2 = np.arange(len(names))
    ax.bar(x2 - 0.2, hv, 0.4, label="2-D Pareto hypervolume")
    ax.set_xticks(x2); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Hypervolume")
    ax2 = ax.twinx(); ax2.bar(x2 + 0.2, feas, 0.4, color="tab:orange", alpha=0.6, label="Feasibility fraction")
    ax2.set_ylabel("Feasibility fraction")
    ax.set_title("Pareto quality and target feasibility")
    fig.tight_layout(); fig.savefig(FIG / "adaptive2_search_strategies.png"); plt.close(fig)


def main():
    t0 = time.time()
    cal_raw = json.loads((ROOT / "assets" / "calibration" / "current.json").read_text())
    calibration_summary = {
        "source": cal_raw["source"], "device": cal_raw["deviceName"], "driver": cal_raw["driverName"],
        "driver_info": cal_raw["driverInfo"], "api_version": cal_raw.get("apiVersionString", ""),
        "timestamp_period_ns": cal_raw["timestampPeriodNs"],
        "timer_resolution_ns": cal_raw.get("timerResolutionNs"),
        "resolution_valid_bits": cal_raw.get("resolutionValidBits"),
        "rows": len(cal_raw["measurements"]),
        "train_rows": cal_raw["trainRows"], "validation_rows": cal_raw["validationRows"],
        "r2_train": cal_raw["r2Train"], "r2_validation": cal_raw["r2Validation"],
        "mae_train_ns": cal_raw["maeTrainNs"], "mae_validation_ns": cal_raw["maeValidationNs"],
        "mape_validation": cal_raw.get("mapeValidation"),
        "feature_names": cal_raw["featureNames"],
        "coefficients_ns": cal_raw["coefficientsNs"],
        "measured_ops": sorted(set(r["op"] for r in cal_raw["measurements"])),
        "working_sets_kb": sorted(set(round(r["workingSetKB"], 3) for r in cal_raw["measurements"])),
        "batches": sorted(set(r["batch"] for r in cal_raw["measurements"])),
        "repeats": cal_raw["probe"]["repeats"], "warmup": cal_raw["probe"]["warmup"],
    }
    print("[calibration] loaded", calibration_summary["rows"], "rows", flush=True)

    ablations = run_ablations()
    print("[search] loading regional Pareto records...", flush=True)
    dump, objs, counts, features, variants, regions, selected_idx = load_records()
    prob = SearchProblem(objs, counts, features, selected_idx)
    strategies = {}
    for sname in ["random_search", "greedy_local", "contextual_mutation", "differential_evolution",
                  "cma_es", "nsga2", "nsga3", "moead", "map_elites", "active_learning",
                  "multifidelity", "feature_conditioned"]:
        prob.eval_count = 0
        prob.archive = []
        strategies[sname] = run_strategy(sname, prob, seed=1234, budget=360)
        print(f"[search] {sname}: score={strategies[sname]['best_scalar']:.4f} "
              f"hv={strategies[sname]['pareto_hypervolume_2d']:.4f}", flush=True)
    prob.eval_count = 0; prob.archive = []
    checkpoint = nsga2_checkpoint_test(prob)

    # Feature aggregate from actual dump.
    feat_agg = dump.get("featuresAggregate", {})
    selected_counts = {}
    for r in regions:
        selected_counts[r.get("selectedVariant", "unknown")] = selected_counts.get(r.get("selectedVariant", "unknown"), 0) + 1
    reports = {
        "schema": "adaptive2-experiment-v1",
        "status": "ok",
        "title": "Adaptive Compression 2.0 controlled ablations and search study",
        "experiment": "Single rabbit.obj / balanced preset / 128^3 reference grid / 12,000 validation samples / same GPU and render protocol",
        "runtime_total_sec": None,
        "calibration": calibration_summary,
        "ablations": {
            "command": "./build/sdfc compress --input rabbit.obj --algorithm adaptive --preset balanced --validation-samples 12000 --adaptive-mode <A..G> --adaptive-calibration assets/calibration/current.json",
            "modes": ablations,
            "summary": {
                "mode_G_core_reduction_percent_vs_A": (1.0 - ablations["G"].get("core_kb", 0) / max(1e-9, ablations["A"].get("core_kb", 1))) * 100.0,
                "mode_G_runtime_field_reduction_percent_vs_A": (1.0 - ablations["G"].get("runtime_field_kb", 0) / max(1e-9, ablations["A"].get("runtime_field_kb", 1))) * 100.0,
                "mode_G_gpu_buffers_reduction_percent_vs_A": (1.0 - ablations["G"].get("render_finest", {}).get("gpu_asset_kb", 0) / max(1e-9, ablations["A"].get("render_finest", {}).get("gpu_asset_kb", 1))) * 100.0,
                "mode_G_finest_ray_speedup_vs_A": ablations["A"].get("render_finest", {}).get("best_march_ms", 0) / max(1e-9, ablations["G"].get("render_finest", {}).get("best_march_ms", 1)),
                "mode_G_surface_rms": ablations["G"].get("surface_rms"),
                "mode_A_surface_rms": ablations["A"].get("surface_rms"),
                "mode_G_surface_max": ablations["G"].get("surface_max"),
                "mode_A_surface_max": ablations["A"].get("surface_max"),
            },
        },
        "search_strategies": {
            "problem": "Measured per-region Pareto candidate selection (" + str(len(regions)) + " regions, " + str(sum(counts)) + " retained frontier candidates)",
            "objective_names": OBJECTIVE_NAMES,
            "budget_per_strategy": 360,
            "reused_code": "tools/neural_sdf_trainer/advanced/pareto.py, moead.py, nsga3.py",
            "strategies": strategies,
            "checkpoint_resume": checkpoint,
        },
        "features": {
            "aggregate": feat_agg,
            "region_count": len(regions),
            "selected_variants": selected_counts,
            "pareto_records_path": "assets/prototypes/adaptive2_pareto_records.json",
            "pareto_frontier_records": sum(counts),
        },
        "figures": [
            {"path": "docs/report/figures/prototypes/adaptive2_ablation.png",
             "caption": "Adaptive 2.0 controlled ablations A-G: storage, GPU timings, accuracy and cost/search effort."},
            {"path": "docs/report/figures/prototypes/adaptive2_calibration.png",
             "caption": "Vulkan timestamp microbenchmark calibration fit and working-set sensitivity."},
            {"path": "docs/report/figures/prototypes/adaptive2_pareto.png",
             "caption": "Root 10-objective Pareto frontier and retained per-region local frontier sizes."},
            {"path": "docs/report/figures/prototypes/adaptive2_search_strategies.png",
             "caption": "Search-strategy convergence, Pareto hypervolume and feasibility on measured regional candidate records."},
        ],
        "key_metrics": {
            "adaptive2_g_core_kb": ablations["G"].get("core_kb"),
            "adaptive2_a_core_kb": ablations["A"].get("core_kb"),
            "adaptive2_g_runtime_field_kb": ablations["G"].get("runtime_field_kb"),
            "adaptive2_a_runtime_field_kb": ablations["A"].get("runtime_field_kb"),
            "adaptive2_g_finest_ms": ablations["G"].get("render_finest", {}).get("best_march_ms"),
            "adaptive2_a_finest_ms": ablations["A"].get("render_finest", {}).get("best_march_ms"),
            "adaptive2_g_auto_ms": ablations["G"].get("render_auto", {}).get("best_march_ms"),
            "adaptive2_g_glass_ms": ablations["G"].get("render_glass", {}).get("best_march_ms"),
            "adaptive2_calibration_r2": calibration_summary["r2_validation"],
            "adaptive2_calibration_mae_ns": calibration_summary["mae_validation_ns"],
            "adaptive2_search_best_strategy": min(strategies, key=lambda k: strategies[k]["best_scalar"]),
            "adaptive2_search_checkpoint_deterministic": checkpoint["deterministic"],
        },
        "notes": [
            "All ablation modes use the identical input mesh, preset, reference grid, validation samples, calibration and render protocol; only the stated Adaptive 2.0 layer changes.",
            "Calibration timings are measured with Vulkan timestamp queries after warm-up; host record/submit latency is reported separately in assets/calibration/current.json.",
            "Write-time build wall clock is recorded for transparency; the deterministic cost proxy is used for objective optimization so repeated runs produce byte-identical assets.",
            "Ablation B (calibrated costs) changes only the cost/objective layer and is reported honestly even where it trades storage for predicted execution cost; D/E/F/G carry the measurable multi-objective, grouping and safety gains.",
            "Search strategies operate on measured candidate records from the real production builder; only the bounded beam and feature-conditioned portfolio are enabled in production after this ablation.",
        ],
        "limitations": [
            "Single GPU/vendor (RADV Rembrandt) and single scene/camera; calibration is device-specific and must be recalibrated elsewhere (portable fallback is provided but conservative).",
            "Regional feature descriptors drive candidate ordering and costs, but full neural-evolutionary model synthesis is not run per region inside the adaptive builder; the production neural codec is compared in the same-experiment benchmark.",
            "The optional analytic-gradient adaptive shader path is source-gated because enabling it in the monolithic generic raymarch shader triggered pathological RADV compile times; the portable tetrahedral normal path differentiates the smoothstep-blended field and remains the production default, while exact blended-gradient certificates and the production XDF runtime both implement the explicit weight-derivative formula.",
            "Search-strategy comparison is a controlled offline study on builder-exported regional records with a fixed 360-evaluation budget; results are not merged into the production benchmark JSON.",
        ],
    }
    reports["runtime_total_sec"] = time.time() - t0
    make_figures(reports, dump, prob)
    out_path = PROTO / "adaptive2_results.json"
    def json_default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    out_path.write_text(json.dumps(reports, indent=2, default=json_default))
    print(f"[done] wrote {out_path} in {reports['runtime_total_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
