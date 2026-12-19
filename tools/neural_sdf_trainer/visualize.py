"""Lightweight browser-based training visualization dashboard (stdlib only, no Vulkan/Flask dependency)."""
from __future__ import annotations
import json
import os
import pickle
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np

try:
    from .model import SDFModel, load_model_any
    from .mesh import load_obj, TriangleBVH, generate_dataset, load_dataset
    from .evolution import TrainConfig, train, select_pareto_solutions, model_stats, evaluate_metrics
except Exception:
    pass


class DashboardState:
    def __init__(self, model_dir="", model_path="", initial_config=None):
        self.lock = threading.RLock()
        self.model_dir = model_dir or (os.path.dirname(os.path.abspath(model_path)) if model_path else "models/rabbit_evolved")
        self.model_path = model_path
        from .advanced.config import ADVANCED_DEFAULTS
        self.config = {
            "input": getattr(initial_config, "input", "rabbit.obj") if initial_config else "rabbit.obj",
            "output_dir": self.model_dir,
            "population": int(getattr(initial_config, "population", 8)) if initial_config else 8,
            "generations": int(getattr(initial_config, "generations", 4)) if initial_config else 4,
            "samples": int(getattr(initial_config, "samples", 500)) if initial_config else 500,
            "seed": int(getattr(initial_config, "seed", 42)) if initial_config else 42,
            "error_target": 0.006, "max_depth": 3, "max_nodes": 160, "max_lods": 4,
            "mutation_rate": 0.75, "crossover_rate": 0.65, "elitism": 2,
            "time_limit": float(getattr(initial_config, "time_limit", 30.0)) if initial_config else 30.0,
            "use_neural": True,
        }
        for k in ("preset", "evolution_strategy", "parameter_optimizer", "mutation_policy",
                  "diversity_strategy", "neural_architecture", "evaluation_strategy",
                  "active_learning", "topology_loss", "optimize_lods", "simplify_candidates",
                  "quantization_aware", "optimizer_max_evals", "novelty_weight", "island_count",
                  "active_learning_batch", "refine_pareto_candidates"):
            self.config[k] = ADVANCED_DEFAULTS.get(k)
        self.status = {"phase": "idle", "generation": 0, "best": None, "history": [], "paused": False,
                       "message": "Ready", "started": False}
        self.summary = {}
        self.model = None
        self.dataset = None
        self.val_dataset = None
        self.reference_points = []
        self.thread = None
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.status_dict = {}
        self.last_checkpoint = os.path.join(self.model_dir, "checkpoint.pkl")
        self.load_existing()

    def load_existing(self):
        if self.model is None:
            candidates = []
            if self.model_path:
                candidates.append(self.model_path)
            candidates += [os.path.join(self.model_dir, "model.json"), os.path.join(self.model_dir, "model.nevs")]
            for cand in candidates:
                if cand and os.path.exists(cand):
                    try:
                        self.model = load_model_any(cand)
                        break
                    except Exception:
                        pass
        sp = os.path.join(self.model_dir, "training_summary.json")
        if os.path.exists(sp) and not self.summary:
            try:
                with open(sp, "r", encoding="utf-8") as f:
                    self.summary = json.load(f)
            except Exception:
                self.summary = {}
        dp = os.path.join(self.model_dir, "dataset.npz")
        if os.path.exists(dp) and self.dataset is None:
            try:
                self.dataset = load_dataset(dp)
            except Exception:
                pass

    def ensure_dataset(self):
        if self.dataset is not None:
            return self.dataset
        dp = os.path.join(self.model_dir, "dataset.npz")
        if os.path.exists(dp):
            self.dataset = load_dataset(dp)
            return self.dataset
        cfg = self.config
        mesh = load_obj(cfg["input"])
        bvh = TriangleBVH(mesh)
        self.dataset = generate_dataset(mesh, bvh, samples=int(cfg["samples"]), seed=int(cfg["seed"]), root_half=0.62)
        os.makedirs(self.model_dir, exist_ok=True)
        from .mesh import save_dataset
        save_dataset(self.dataset, dp, {"source": os.path.basename(cfg["input"]), "samples": int(cfg["samples"]),
                                        "seed": int(cfg["seed"]), "root_half": 0.62})
        return self.dataset

    def start_training(self):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return False, "training already running"
            cfgd = dict(self.config)
            self.pause_event.clear(); self.stop_event.clear()
            self.status.update({"phase": "starting", "generation": 0, "paused": False, "message": "Training started", "started": True})
            self.status_dict = self.status
            def runner():
                try:
                    ts_kwargs = dict(
                        input_path=cfgd["input"], output_dir=cfgd.get("output_dir", self.model_dir),
                        population=int(cfgd["population"]), generations=int(cfgd["generations"]),
                        seed=int(cfgd["seed"]), samples=int(cfgd["samples"]),
                        validation_samples=max(32, int(cfgd["samples"]) // 5),
                        error_target=float(cfgd["error_target"]), max_depth=int(cfgd["max_depth"]),
                        max_nodes=int(cfgd["max_nodes"]), max_lods=int(cfgd["max_lods"]),
                        mutation_rate=float(cfgd["mutation_rate"]), crossover_rate=float(cfgd["crossover_rate"]),
                        elitism=int(cfgd["elitism"]), time_limit=float(cfgd["time_limit"]),
                        use_neural=bool(cfgd.get("use_neural", True)))
                    for k in ("preset", "evolution_strategy", "parameter_optimizer", "mutation_policy",
                              "diversity_strategy", "neural_architecture", "evaluation_strategy",
                              "active_learning", "topology_loss", "optimize_lods", "simplify_candidates",
                              "quantization_aware", "optimizer_max_evals", "novelty_weight", "island_count",
                              "active_learning_batch", "refine_pareto_candidates"):
                        if k in cfgd:
                            ts_kwargs[k] = cfgd[k]
                    ts = TrainConfig(
                        **ts_kwargs,
                        pause_event=self.pause_event, stop_event=self.stop_event, status_dict=self.status_dict,
                        checkpoint_path=self.last_checkpoint, verbose=False)
                    t0 = time.time()
                    res = train(ts)
                    with self.lock:
                        self.summary = res["summary"]
                        self.model = res["main_model"]
                        self.dataset = res["dataset"]
                        self.val_dataset = res["validation"]
                        self.status.update({"phase": "complete", "generation": len(res["history"]),
                                            "history": res["history"], "best": res["history"][-1] if res["history"] else None,
                                            "pareto_count": res["summary"].get("pareto_count", 0),
                                            "message": f"Training complete in {time.time() - t0:.1f}s"})
                except Exception as exc:
                    with self.lock:
                        self.status.update({"phase": "error", "message": f"Training error: {exc}"})
            self.thread = threading.Thread(target=runner, daemon=True)
            self.thread.start()
            return True, "started"

    def export_selected(self, solution: str = "balanced"):
        from .evolution import Individual
        # Prefer re-export from checkpoint to ensure exact selected solution files.
        out_dir = os.path.join(self.model_dir, "export")
        os.makedirs(out_dir, exist_ok=True)
        saved = []
        if os.path.exists(self.last_checkpoint):
            try:
                with open(self.last_checkpoint, "rb") as f: ck = pickle.load(f)
                pop = ck.get("population", [])
                cfg = TrainConfig(output_dir=self.model_dir, seed=int(ck.get("seed", self.config["seed"])))
                selected = select_pareto_solutions(pop, cfg)
                from .evolution import save_individual_artifacts
                if solution in selected:
                    nevs, js = save_individual_artifacts(selected[solution], out_dir, solution, cfg, {"pareto_name": solution})
                    saved += [nevs, js]
            except Exception:
                pass
        if not saved:
            for name in ("model.nevs", "model.json"):
                src = os.path.join(self.model_dir, name)
                if os.path.exists(src):
                    import shutil
                    dst = os.path.join(out_dir, name)
                    shutil.copy2(src, dst); saved.append(dst)
        return saved

    def save_checkpoint(self):
        # Training already saves checkpoints; explicit save copies a timestamped snapshot.
        if not os.path.exists(self.last_checkpoint):
            return None
        import shutil
        dst = os.path.join(self.model_dir, "checkpoint_saved.pkl")
        shutil.copy2(self.last_checkpoint, dst)
        return dst

    def load_checkpoint(self, path=None):
        path = path or self.last_checkpoint
        if not os.path.exists(path):
            return False, "checkpoint not found"
        try:
            with open(path, "rb") as f: ck = pickle.load(f)
            self.status.update({"phase": "loaded", "generation": int(ck.get("generation", 0)),
                                "history": ck.get("history", []), "message": "Checkpoint loaded"})
            self.summary = {}
            self.load_existing()
            return True, "loaded"
        except Exception as exc:
            return False, str(exc)

    def state_payload(self):
        with self.lock:
            ds = self.dataset
            model = self.model
            adv = dict(self.summary.get("advanced", {})) if isinstance(self.summary, dict) else {}
            payload = {
                "status": dict(self.status), "config": dict(self.config), "summary": self.summary,
                "model_summary": None, "scatter": None, "pareto": self.summary.get("pareto_solutions", []),
                "candidates": [], "expression": None, "dictionary": [], "lods": self.summary.get("lod_metrics", []),
                "lod_detail": self.summary.get("lod_diagnostics", {}),
                "history": self.status.get("history") or self.summary.get("history", []),
                "advanced": adv,
                "optimization": adv.get("optimization", self.status.get("optimization", {})),
                "parameter_optimizer_history": adv.get("parameter_optimizer_history", []),
                "mutation_bandit": adv.get("mutation_bandit", self.status.get("mutation_bandit", {})),
                "archive": adv.get("archive", self.status.get("archive", {})),
                "archive_hypervolume_history": adv.get("archive_hypervolume_history", []),
                "map_elites": adv.get("map_elites", self.status.get("map_elites", {})),
                "novelty": adv.get("novelty", {}),
                "evaluation": adv.get("evaluation_stats", self.summary.get("evaluation_stats", {})),
                "islands": adv.get("islands", {}),
                "active_learning": adv.get("active_learning_history", self.summary.get("active_learning", [])),
                "classifier": adv.get("classifier", {}),
                "proposal_history": adv.get("proposal_history", []),
                "refinement_history": adv.get("refinement_history", []),
                "neural_architecture": self.summary.get("neural_architecture", adv.get("neural_architecture", "mlp")),
                "neural_loss_components": self.summary.get("neural_loss_components", {}),
            }
            if model is not None:
                try:
                    st = model_stats(model)
                    meta_m = (model.metadata or {}).get("metrics", {})
                    payload["model_summary"] = {
                        **st, "nodes": len(model.nodes), "max_depth": model.max_depth, "max_lods": model.max_lods,
                        "lod_depth": list(model.lod_depth),
                        "selection": (model.metadata or {}).get("selection", "?"),
                        "metrics": meta_m,
                    }
                    # Geometry/topology/compression diagnostics exposed in the dashboard.
                    payload["geometry"] = {
                        "sdf_rms": meta_m.get("sdf_rms"), "sdf_max": meta_m.get("sdf_max"),
                        "surface_rms": meta_m.get("surface_rms"), "surface_max": meta_m.get("surface_max"),
                        "normal_mean_deg": meta_m.get("normal_mean_deg"),
                        "gradient_mag_dev": meta_m.get("gradient_mag_dev"),
                        "lipschitz_empirical": meta_m.get("lipschitz_empirical"),
                        "topology": {k: v for k, v in meta_m.items() if str(k).startswith("topology_")},
                        "thin_feature_sign_error": meta_m.get("topology_thin_feature_sign_error"),
                    }
                    payload["compression"] = {
                        "primitives": meta_m.get("primitives", st.get("primitives")),
                        "instructions": meta_m.get("instructions", st.get("instructions")),
                        "dictionary_entries": meta_m.get("dictionary_entries", st.get("dictionary_entries")),
                        "serialized_bytes": meta_m.get("serialized_bytes", st.get("serialized_bytes")),
                        "fldd_bytes": meta_m.get("fldd_bytes"), "core_bytes": meta_m.get("core_bytes"),
                        "gpu_eval_cost": meta_m.get("gpu_eval_cost"),
                        "fldd_valid": meta_m.get("flld_valid"),
                    }
                    payload["dictionary"] = [{"index": i, "kind": int(e.get("kind", 0)), "usage": int(e.get("usage", 0)),
                                              "complexity": int(e.get("complexity", 0)), "error": float(e.get("error", 0.0)),
                                              "lip": float(e.get("lip", 0.0)), "tree": e["tree"].to_dict() if e.get("tree") is not None else None}
                                             for i, e in enumerate(model.dicts)]
                    payload["expression"] = model.root_tree.to_dict() if model.root_tree is not None else None
                    if ds is not None:
                        # Subsample points for 2D projections / error map.
                        pos = np.asarray(ds["pos"], dtype=np.float64); ref = np.asarray(ds["ref"], dtype=np.float64)
                        stride = max(1, len(pos) // 500)
                        p = pos[::stride]; r = ref[::stride]
                        pred = model.evaluate(p, lod=-1, terms=2)
                        err = pred - r
                        payload["scatter"] = {"points": p.tolist(), "ref": r.tolist(), "pred": [float(x) for x in pred],
                                              "error": [float(x) for x in err], "count": int(len(p))}
                        # primitive markers projected for overlay
                        marks = []
                        for ni, nd in enumerate(model.nodes[:200]):
                            if nd.kind != 0 or nd.tree is None: continue
                            for lf in nd.tree.leaves():
                                if hasattr(lf, "center"):
                                    marks.append({"node": ni, "center": [float(x) for x in lf.center],
                                                  "kind": type(lf).__name__, "type": getattr(lf, "type", -1)})
                        payload["primitives"] = marks[:200]
                        # error heat map on a coarse 8x8x8 spatial grid using sample residuals.
                        grid_w = 8
                        buckets = np.zeros((grid_w, grid_w, grid_w), dtype=np.float64)
                        counts = np.zeros((grid_w, grid_w, grid_w), dtype=np.float64)
                        idx = np.clip(((pos + model.root_half) / (2 * model.root_half) * grid_w).astype(int), 0, grid_w - 1)
                        full_pred = model.evaluate(pos[::max(1, len(pos) // 300)], lod=-1, terms=2)
                        # use scatter error if available for speed
                        ep = np.abs(np.asarray(payload["scatter"]["error"])) if payload["scatter"] else np.abs(err)
                        ppos = pos[::stride] if len(ep) == len(pos[::stride]) else pos[:len(ep)]
                        ii = np.clip(((ppos + model.root_half) / (2 * model.root_half) * grid_w).astype(int), 0, grid_w - 1)
                        for k in range(min(len(ep), len(ii))):
                            cl = np.clip(ii[k], 0, grid_w - 1)
                            buckets[cl[2], cl[1], cl[0]] += float(ep[k]); counts[cl[2], cl[1], cl[0]] += 1
                        heat = np.where(counts > 0, buckets / np.maximum(counts, 1), 0.0)
                        payload["error_heatmap"] = {"dims": [grid_w, grid_w, grid_w], "max": float(heat.max()), "values": heat.tolist()}
                except Exception as exc:
                    payload["model_error"] = str(exc)
            # Candidates from checkpoint.
            if os.path.exists(self.last_checkpoint):
                try:
                    with open(self.last_checkpoint, "rb") as f: ck = pickle.load(f)
                    pop = ck.get("population", [])
                    if "mutation_bandit" in ck and not payload.get("mutation_bandit"):
                        payload["mutation_bandit"] = ck["mutation_bandit"]
                    if "pareto_archive" in ck and not payload.get("archive"):
                        entries = ck["pareto_archive"].get("entries", [])
                        payload["archive"] = {"size": len(entries),
                                              "hypervolume_history": ck["pareto_archive"].get("hypervolume_history", [])}
                        if not payload.get("pareto"):
                            payload["pareto"] = [{"name": f"archive_{k}", "uid": int(getattr(e, "uid", k)),
                                                  "sdf_rms": float(getattr(e, "metrics", {}).get("sdf_rms", 0.0)),
                                                  "serialized_bytes": int(getattr(e, "metrics", {}).get("serialized_bytes", 0)),
                                                  "objectives_raw": [float(x) for x in getattr(e, "objectives_raw", [])]}
                                                 for k, e in enumerate(entries[:32])]
                    if "map_elites" in ck and not payload.get("map_elites"):
                        me = ck["map_elites"]
                        payload["map_elites"] = {"size": len(me.get("cells", [])), "capacity": me.get("capacity", 0),
                                                 "coverage": len(me.get("cells", [])) / max(1, float(np.prod(me.get("resolutions", [1])))) if me.get("resolutions") else 0.0,
                                                 "descriptors": me.get("descriptors", [])}
                    payload["candidates"] = [{"uid": int(i.uid), "generation": int(i.generation),
                                              "parents": [int(x) for x in i.parents], "mutations": i.mutations[-6:],
                                              "rank": int(getattr(i, "rank", 0)),
                                              "novelty": float(getattr(i, "novelty", 0.0)),
                                              "mutation_arm": str(getattr(i, "mutation_arm", "")),
                                              "metrics": {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                                                          for k, v in i.metrics.items() if isinstance(v, (int, float, str, bool, np.floating, np.integer))},
                                              "objectives": [float(x) for x in i.objectives_raw]}
                                             for i in pop[:40]]
                except Exception:
                    pass
            return payload


def _html() -> str:
    return r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Neural Evolutionary SDF Trainer</title>
<style>
body{margin:0;background:#0b1020;color:#dce8ff;font-family:system-ui,Segoe UI,Roboto,sans-serif}
header{padding:12px 18px;background:#111a33;border-bottom:1px solid #23325a;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
h1{font-size:18px;margin:0;color:#7ef0d4}.btn{background:#1b2a4d;color:#dce8ff;border:1px solid #355084;border-radius:6px;padding:6px 10px;cursor:pointer}
.btn:hover{background:#28406e}.layout{display:grid;grid-template-columns:320px 1fr;gap:12px;padding:12px}
.panel{background:#111a30;border:1px solid #24355c;border-radius:8px;padding:10px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.metric{display:inline-block;min-width:130px;margin:4px;padding:8px;background:#0e1730;border-radius:6px}
.metric b{color:#7ef0d4;font-size:16px}.label{color:#8fa5d4;font-size:11px;text-transform:uppercase}
canvas{width:100%;height:320px;background:#081126;border-radius:6px}pre{white-space:pre-wrap;font-size:11px;max-height:260px;overflow:auto}
select,input{background:#0b1530;color:#dce8ff;border:1px solid #30477a;border-radius:4px;padding:4px}
table{width:100%;border-collapse:collapse;font-size:12px}td,th{padding:3px 5px;border-bottom:1px solid #223257;text-align:left}
</style></head><body>
<header><h1>Neural Evolutionary SDF Trainer</h1>
<button class="btn" onclick="api('start')">Start training</button>
<button class="btn" onclick="api('pause')">Pause</button>
<button class="btn" onclick="api('resume')">Resume</button>
<button class="btn" onclick="api('stop')">Stop</button>
<button class="btn" onclick="api('save')">Save checkpoint</button>
<button class="btn" onclick="api('load')">Load checkpoint</button>
<select id="solution"><option>balanced</option><option>maximum_accuracy</option><option>maximum_compression</option><option>minimum_gpu_cost</option><option>minimum_memory</option><option>custom_budget</option></select>
<button class="btn" onclick="api('export',{solution:document.getElementById('solution').value})">Export selected candidate</button>
<span id="status" style="color:#ffd479"></span></header>
<div class="layout"><div>
<div class="panel"><div class="label">Training configuration</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:6px">
<label>Input<input id="cfg_input" style="width:100%"></label>
<label>Population<input id="cfg_population" type="number" style="width:100%"></label>
<label>Generations<input id="cfg_generations" type="number" style="width:100%"></label>
<label>Samples<input id="cfg_samples" type="number" style="width:100%"></label>
<label>Seed<input id="cfg_seed" type="number" style="width:100%"></label>
<label>Max depth<input id="cfg_max_depth" type="number" style="width:100%"></label>
<label>Max nodes<input id="cfg_max_nodes" type="number" style="width:100%"></label>
<label>Max LODs<input id="cfg_max_lods" type="number" style="width:100%"></label>
<label>Error target<input id="cfg_error_target" type="number" step="0.001" style="width:100%"></label>
<label>Time limit<input id="cfg_time_limit" type="number" style="width:100%"></label>
<label>Preset<select id="cfg_preset" style="width:100%"><option>baseline</option><option>accuracy</option><option>maximum_compression</option><option>balanced</option><option>maximum_quality_diversity</option><option>hybrid_advanced</option></select></label>
<label>Evolution<select id="cfg_evolution_strategy" style="width:100%"><option>nsga2</option><option>nsga3</option><option>moead</option></select></label>
<label>Parameter optimizer<select id="cfg_parameter_optimizer" style="width:100%"><option>none</option><option>cmaes</option><option>differential-evolution</option><option>adam</option><option>lbfgs</option><option>hybrid</option></select></label>
<label>Mutation policy<select id="cfg_mutation_policy" style="width:100%"><option>fixed</option><option>ucb1</option><option>thompson</option><option>contextual</option></select></label>
<label>Diversity<select id="cfg_diversity_strategy" style="width:100%"><option>none</option><option>novelty</option><option>map-elites</option><option>islands</option></select></label>
<label>Neural architecture<select id="cfg_neural_architecture" style="width:100%"><option>mlp</option><option>siren</option><option>hash-mlp</option><option>ensemble</option></select></label>
<label>Evaluation<select id="cfg_evaluation_strategy" style="width:100%"><option>single</option><option>multi-fidelity</option></select></label>
</div><div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:6px">
<label><input id="cfg_active_learning" type="checkbox"> Active learning</label>
<label><input id="cfg_topology_loss" type="checkbox"> Topology loss</label>
<label><input id="cfg_optimize_lods" type="checkbox"> Optimize LODs</label>
<label><input id="cfg_simplify_candidates" type="checkbox"> Simplify</label>
</div><button class="btn" style="margin-top:8px" onclick="saveConfig()">Apply config</button></div>
<div class="panel" style="margin-top:12px"><div class="label">Dashboard</div><div id="metrics" style="margin-top:6px"></div></div>
<div class="panel" style="margin-top:12px"><div class="label">Optimization / mutation bandit</div><pre id="optInfo"></pre></div>
<div class="panel" style="margin-top:12px"><div class="label">Archives / diversity / multi-fidelity</div><pre id="archiveInfo"></pre></div>
<div class="panel" style="margin-top:12px"><div class="label">Neural, geometry and LOD diagnostics</div><pre id="diagInfo"></pre></div>
<div class="panel" style="margin-top:12px"><div class="label">Pareto frontier (size vs error)</div><canvas id="paretoCanvas" style="height:220px"></canvas></div>
<div class="panel" style="margin-top:12px"><div class="label">Fitness history</div><canvas id="historyCanvas" style="height:180px"></canvas></div>
</div>
<div><div class="grid">
<div class="panel"><div class="label">Reference SDF (x–y projection)</div><canvas id="refCanvas"></canvas></div>
<div class="panel"><div class="label">Current reconstruction</div><canvas id="recCanvas"></canvas></div>
<div class="panel"><div class="label">Spatial error heatmap (coarse cells)</div><canvas id="errCanvas"></canvas></div>
<div class="panel"><div class="label">Selected candidate</div><canvas id="selCanvas"></canvas></div>
</div>
<div class="grid" style="margin-top:12px">
<div class="panel"><div class="label">Expression tree / root model</div><pre id="expr"></pre></div>
<div class="panel"><div class="label">Shape dictionary</div><pre id="dict"></pre></div>
</div>
<div class="grid" style="margin-top:12px">
<div class="panel"><div class="label">LOD hierarchy</div><pre id="lods"></pre></div>
<div class="panel"><div class="label">Pareto solutions / selected metrics</div><pre id="paretoInfo"></pre></div>
</div>
<div class="panel" style="margin-top:12px"><div class="label">Evolution inspection (candidates)</div><div style="max-height:260px;overflow:auto"><table id="candTable"></table></div></div>
</div></div>
<script>
let state=null;
async function api(action,extra){let body=extra||{}; if(action==='config') body={config:extra}; let r=await fetch('/api/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}); let j=await r.json(); if(j.message) document.getElementById('status').textContent=j.message; await refresh();}
async function saveConfig(){let cfg={}; let numeric=['population','generations','samples','seed','max_depth','max_nodes','max_lods','time_limit']; for(let k of ['input','preset','evolution_strategy','parameter_optimizer','mutation_policy','diversity_strategy','neural_architecture','evaluation_strategy'].concat(numeric)){let el=document.getElementById('cfg_'+k); if(el){cfg[k]=numeric.includes(k)?Number(el.value):el.value;}} let et=document.getElementById('cfg_error_target'); if(et) cfg.error_target=Number(et.value); for(let k of ['active_learning','topology_loss','optimize_lods','simplify_candidates']){let el=document.getElementById('cfg_'+k); if(el) cfg[k]=!!el.checked;} await api('config',cfg);}
function scatter(canvasId, pts, values, colorFn){let c=document.getElementById(canvasId),ctx=c.getContext('2d'); let W=c.width=c.clientWidth*2,H=c.height=c.clientHeight*2; ctx.clearRect(0,0,W,H); ctx.fillStyle='#081126';ctx.fillRect(0,0,W,H); let minx=-0.65,maxx=0.65,miny=-0.65,maxy=0.65; let sx=x=> (x-minx)/(maxx-minx)*(W-50)+25; let sy=y=> H-((y-miny)/(maxy-miny)*(H-50)+25); for(let i=0;i<pts.length;i++){let p=pts[i]; let col=colorFn(values[i],p); ctx.fillStyle=col; ctx.beginPath(); ctx.arc(sx(p[0]),sy(p[1]),4,0,6.283); ctx.fill();}}
function heatColor(v,mx){let t=Math.max(0,Math.min(1,mx>0?v/mx:0)); let r=Math.round(30+225*t),g=Math.round(240*(1-t)+40*t),b=Math.round(200*(1-t)+60*t); return `rgb(${r},${g},${b})`;}
function drawAll(){
 if(!state)return; document.getElementById('status').textContent=(state.status.phase||'idle')+' | gen '+(state.status.generation||0)+' | '+(state.status.message||'');
 for(let k of ['input','population','generations','samples','seed','max_depth','max_nodes','max_lods','error_target','time_limit','preset','evolution_strategy','parameter_optimizer','mutation_policy','diversity_strategy','neural_architecture','evaluation_strategy']){let el=document.getElementById('cfg_'+k); if(el && document.activeElement!==el) el.value=state.config[k];}
 for(let k of ['active_learning','topology_loss','optimize_lods','simplify_candidates']){let el=document.getElementById('cfg_'+k); if(el) el.checked=!!state.config[k];}
 let ms=state.model_summary||{}; let metrics=state.summary&&state.summary.selected_metrics?state.summary.selected_metrics:(ms.metrics||{});
 let html=''; for(let k of ['sdf_rms','surface_max','surface_rms','normal_mean_deg','primitives','instructions','dictionary_entries','serialized_bytes','fldd_bytes','memory_bytes','gpu_eval_cost','nodes','max_depth','max_lods']){ if(metrics[k]!==undefined) html+=`<span class="metric"><div class="label">${k}</div><b>${typeof metrics[k]==='number'?Number(metrics[k]).toFixed(4):metrics[k]}</b></span>`;}
 html+=`<span class="metric"><div class="label">generation</div><b>${state.status.generation||0}</b></span>`;
 document.getElementById('metrics').innerHTML=html;
 document.getElementById('optInfo').textContent=JSON.stringify({optimization:state.optimization, mutation_bandit:state.mutation_bandit},null,1).slice(0,6000);
 document.getElementById('archiveInfo').textContent=JSON.stringify({archive:state.archive, map_elites:state.map_elites, novelty:state.novelty, islands:state.islands, evaluation:state.evaluation},null,1).slice(0,6000);
 document.getElementById('diagInfo').textContent=JSON.stringify({geometry:state.geometry, compression:state.compression, neural_architecture:state.neural_architecture, neural_loss_components:state.neural_loss_components, classifier:state.classifier, active_learning:state.active_learning, lods:state.lods, lod_detail:state.lod_detail},null,1).slice(0,8000);
 if(state.scatter){let sc=state.scatter; scatter('refCanvas',sc.points,sc.ref,v=>heatColor(v,0.3)); scatter('recCanvas',sc.points,sc.pred,v=>heatColor(v,0.3)); scatter('selCanvas',sc.points,sc.error,v=>heatColor(Math.abs(v),Math.max(1e-4,state.summary?.selected_metrics?.surface_max||0.05)));
   // error heatmap cells as 2D x-y max over z
   let c=document.getElementById('errCanvas'),ctx=c.getContext('2d'); let W=c.width=c.clientWidth*2,H=c.height=c.clientHeight*2; ctx.clearRect(0,0,W,H); let hm=state.error_heatmap; if(hm){let n=hm.dims[0],headerH=0; let cell=Math.min(W,H)/n; let ox=(W-n*cell)/2,oy=(H-n*cell)/2; for(let z=0;z<n;z++)for(let y=0;y<n;y++)for(let x=0;x<n;x++){let v=hm.values[z][y][x]; if(v>0){ctx.fillStyle=heatColor(v,hm.max); ctx.fillRect(ox+x*cell,oy+(n-1-y)*cell,cell,cell);}}}}
 document.getElementById('expr').textContent=JSON.stringify(state.expression,null,1).slice(0,6000);
 document.getElementById('dict').textContent=JSON.stringify(state.dictionary,null,1).slice(0,6000);
 document.getElementById('lods').textContent=JSON.stringify(state.lods,null,1);
 document.getElementById('paretoInfo').textContent=JSON.stringify({pareto:state.pareto,history:state.history.slice(-8)},null,1).slice(0,6000);
 let tb='<tr><th>uid</th><th>gen</th><th>rms</th><th>prims</th><th>nodes</th><th>bytes</th><th>mutations</th></tr>'; for(let cand of (state.candidates||[])){let m=cand.metrics||{}; tb+=`<tr><td>${cand.uid}</td><td>${cand.generation}</td><td>${Number(m.sdf_rms||0).toFixed(5)}</td><td>${m.primitives||'-'}</td><td>${m.nodes||'-'}</td><td>${m.serialized_bytes||'-'}</td><td>${(cand.mutations||[]).join(',')}</td></tr>`;} document.getElementById('candTable').innerHTML=tb;
 // Pareto scatter
 let pc=document.getElementById('paretoCanvas'),pctx=pc.getContext('2d'); let PW=pc.width=pc.clientWidth*2,PH=pc.height=pc.clientHeight*2;pctx.clearRect(0,0,PW,PH);pctx.fillStyle='#081126';pctx.fillRect(0,0,PW,PH);
 let pts=(state.pareto||[]).map(p=>({x:Math.log10(Math.max(1,p.serialized_bytes||1)),y:Math.log10(Math.max(1e-6,p.sdf_rms||1e-6)),name:p.name}));
 if(pts.length){let x0=Math.min(...pts.map(p=>p.x))-0.2,x1=Math.max(...pts.map(p=>p.x))+0.2,y0=Math.min(...pts.map(p=>p.y))-0.2,y1=Math.max(...pts.map(p=>p.y))+0.2;pts.forEach(p=>{let px=40+(p.x-x0)/(x1-x0||1)*(PW-80),py=PH-30-(p.y-y0)/(y1-y0||1)*(PH-60);pctx.fillStyle='#7ef0d4';pctx.beginPath();pctx.arc(px,py,6,0,6.283);pctx.fill();pctx.fillStyle='#dce8ff';pctx.font='18px sans-serif';pctx.fillText(p.name,px+8,py+4);});}
 // History chart
 let hc=document.getElementById('historyCanvas'),hctx=hc.getContext('2d');let HW=hc.width=hc.clientWidth*2,HH=hc.height=hc.clientHeight*2;hctx.clearRect(0,0,HW,HH);hctx.fillStyle='#081126';hctx.fillRect(0,0,HW,HH); let hist=state.history||[]; if(hist.length){let vals=hist.map(h=>h.best_sdf_rms||0);let mx=Math.max(...vals,1e-6);hctx.strokeStyle='#7ef0d4';hctx.lineWidth=3;hctx.beginPath();vals.forEach((v,i)=>{let x=30+i/Math.max(1,vals.length-1)*(HW-60),y=HH-25-(v/mx)*(HH-50);if(i===0)hctx.moveTo(x,y);else hctx.lineTo(x,y);});hctx.stroke();}
}
async function refresh(){let r=await fetch('/api/state'); state=await r.json(); drawAll();}
setInterval(refresh,900); refresh(); window.addEventListener('resize',drawAll);
</script></body></html>'''


def run_visualizer(model_dir="", model_path="", host="127.0.0.1", port=8765, no_browser=False, initial_config=None):
    st = DashboardState(model_dir=model_dir, model_path=model_path, initial_config=initial_config)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass
        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else (json.dumps(body).encode("utf-8") if ctype == "application/json" else str(body).encode("utf-8"))
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, _html(), "text/html; charset=utf-8")
            elif parsed.path == "/api/state":
                self._send(200, st.state_payload())
            else:
                self._send(404, {"message": "not found"})
        def do_POST(self):
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length else b"{}"
            try: payload = json.loads(body.decode("utf-8") or "{}")
            except Exception: payload = {}
            if parsed.path == "/api/start":
                ok, msg = st.start_training(); self._send(200, {"message": msg, "ok": ok})
            elif parsed.path == "/api/pause":
                st.pause_event.set(); st.status["paused"] = True; st.status["message"] = "Paused"; self._send(200, {"message": "paused"})
            elif parsed.path == "/api/resume":
                st.pause_event.clear(); st.status["paused"] = False; st.status["message"] = "Resumed"; self._send(200, {"message": "resumed"})
            elif parsed.path == "/api/stop":
                st.stop_event.set(); st.pause_event.clear(); st.status["message"] = "Stop requested"; self._send(200, {"message": "stop requested"})
            elif parsed.path == "/api/save":
                p = st.save_checkpoint(); self._send(200, {"message": f"saved {p}" if p else "no checkpoint to save"})
            elif parsed.path == "/api/load":
                ok, msg = st.load_checkpoint(payload.get("path")); self._send(200, {"message": msg, "ok": ok})
            elif parsed.path == "/api/export":
                saved = st.export_selected(payload.get("solution", "balanced")); self._send(200, {"message": f"exported {len(saved)} files", "files": saved})
            elif parsed.path == "/api/config":
                cfg = payload.get("config", payload)
                with st.lock:
                    for k, v in cfg.items():
                        if k in st.config:
                            st.config[k] = type(st.config[k])(v) if isinstance(st.config[k], (int, float)) else v
                self._send(200, {"message": "config updated", "config": st.config})
            else:
                self._send(404, {"message": "not found"})
    srv = ThreadingHTTPServer((host, int(port)), Handler)
    url = f"http://{host}:{int(port)}/"
    print(f"[neural_sdf_trainer] visualization dashboard at {url} (Ctrl+C to stop)")
    if not no_browser:
        try: webbrowser.open(url)
        except Exception: pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        st.stop_event.set(); srv.server_close()
