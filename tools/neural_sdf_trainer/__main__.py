"""Command-line interface for the standalone Neural Evolutionary SDF trainer."""
from __future__ import annotations
import argparse
import copy
import json
import os
import pickle
import sys
import time
import numpy as np


def _parse_points(s: str):
    pts = []
    if not s: return np.zeros((0, 3), dtype=np.float64)
    for item in s.split(";"):
        item = item.strip()
        if not item: continue
        vals = [float(x) for x in item.split(",")]
        if len(vals) >= 3: pts.append(vals[:3])
    return np.asarray(pts, dtype=np.float64)


def _load_model_for_cli(path: str, pareto: str = ""):
    from .model import SDFModel, load_model_any
    if os.path.isdir(path):
        if pareto:
            for cand in (os.path.join(path, "pareto", pareto + ".nevs"), os.path.join(path, pareto + ".json"),
                         os.path.join(path, pareto + ".nevs"), os.path.join(path, pareto + ".json")):
                if os.path.exists(cand):
                    return load_model_any(cand), cand
        for cand in (os.path.join(path, "model.json"), os.path.join(path, "model.nevs")):
            if os.path.exists(cand):
                return load_model_any(cand), cand
        raise FileNotFoundError(f"no model.json/model.nevs in directory {path}")
    return load_model_any(path), path


def cmd_dataset(args):
    from .mesh import load_obj, TriangleBVH, generate_dataset, save_dataset
    mesh = load_obj(args.input)
    bvh = TriangleBVH(mesh)
    ds = generate_dataset(mesh, bvh, samples=args.samples, seed=args.seed, root_half=args.root_half,
                          sampling_version=int(getattr(args, "sampling_version", 3)),
                          thin_threshold=float(getattr(args, "thin_feature_threshold", 0.075)))
    out = args.output or os.path.join(args.output_dir or ".", "dataset.npz")
    meta = {"source": os.path.basename(args.input), "source_path": args.input, "samples": int(args.samples),
            "seed": int(args.seed), "root_half": float(args.root_half),
            "mesh_hash": getattr(mesh, "mesh_hash", ""),
            "sampling_version": int(getattr(args, "sampling_version", 3)),
            "thin_feature_threshold": float(getattr(args, "thin_feature_threshold", 0.075)),
            "method": str(ds.get("method", "exact-triangle-closest+3ray-majority-parity")),
            "normalization": {"center": mesh.original_center.tolist(), "scale": mesh.normalization_scale,
                              "bounds": [mesh.normalized_bounds[0].tolist(), mesh.normalized_bounds[1].tolist()]},
            "open_boundary_edges": mesh.boundary_edges, "capped_triangles": mesh.capped_triangles,
            "strategy_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(ds["strategy"], return_counts=True))}}
    save_dataset(ds, out, meta)
    print(f"[neural_sdf_trainer] wrote dataset {out}: {len(ds['pos'])} samples, strategies={meta['strategy_counts']}, "
          f"boundary edges={mesh.boundary_edges}, capped triangles={mesh.capped_triangles}")
    if args.json:
        print(json.dumps(meta, indent=2))


def _bool_arg(value):
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "on", "y"):
        return True
    if s in ("0", "false", "no", "off", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got '{value}'")


def _add_advanced_train_args(parser):
    from .advanced.config import CHOICES, PRESETS, ADVANCED_DEFAULTS
    parser.add_argument("--preset", default="baseline", choices=list(PRESETS.keys()))
    parser.add_argument("--evolution", dest="evolution_strategy", default=None, choices=CHOICES["evolution_strategy"])
    parser.add_argument("--parameter-optimizer", dest="parameter_optimizer", default=None,
                        choices=CHOICES["parameter_optimizer"])
    parser.add_argument("--mutation-policy", dest="mutation_policy", default=None,
                        choices=CHOICES["mutation_policy"])
    parser.add_argument("--diversity", dest="diversity_strategy", default=None,
                        choices=CHOICES["diversity_strategy"])
    parser.add_argument("--neural-architecture", dest="neural_architecture", default=None,
                        choices=CHOICES["neural_architecture"])
    parser.add_argument("--evaluation", dest="evaluation_strategy", default=None,
                        choices=CHOICES["evaluation_strategy"])
    parser.add_argument("--active-learning", dest="active_learning", nargs="?", const=True, default=None,
                        type=_bool_arg, help="enable active learning (or explicit true/false)")
    parser.add_argument("--topology-loss", dest="topology_loss", nargs="?", const=True, default=None,
                        type=_bool_arg)
    parser.add_argument("--topology-objective", dest="topology_objective", nargs="?", const=True, default=None,
                        type=_bool_arg)
    parser.add_argument("--optimize-lods", dest="optimize_lods", nargs="?", const=True, default=None,
                        type=_bool_arg)
    parser.add_argument("--quantization-aware", dest="quantization_aware", nargs="?", const=True, default=None,
                        type=_bool_arg)
    parser.add_argument("--simplify-candidates", dest="simplify_candidates", nargs="?", const=True, default=None,
                        type=_bool_arg)
    parser.add_argument("--refine-pareto-candidates", type=int, default=None)
    parser.add_argument("--optimizer-max-evals", type=int, default=None)
    parser.add_argument("--optimizer-population", type=int, default=None)
    parser.add_argument("--optimizer-context-samples", type=int, default=None)
    parser.add_argument("--optimizer-promote-fraction", type=float, default=None)
    parser.add_argument("--cma-sigma", type=float, default=None)
    parser.add_argument("--de-strategy", default=None, choices=["rand1bin", "best1bin"])
    parser.add_argument("--de-differential-weight", type=float, default=None)
    parser.add_argument("--de-crossover-probability", type=float, default=None)
    parser.add_argument("--lbfgs-steps", type=int, default=None)
    parser.add_argument("--lbfgs-memory", type=int, default=None)
    parser.add_argument("--adam-steps", type=int, default=None)
    parser.add_argument("--adam-lr", type=float, default=None)
    parser.add_argument("--mutation-bandit-c", type=float, default=None)
    parser.add_argument("--mutation-bandit-alpha", type=float, default=None)
    parser.add_argument("--mutation-bandit-exploration", type=float, default=None)
    parser.add_argument("--pareto-archive-size", type=int, default=None)
    parser.add_argument("--map-elites-descriptors", default=None,
                        help="comma-separated behavior descriptors")
    parser.add_argument("--map-elites-resolutions", default=None,
                        help="comma-separated bin resolutions")
    parser.add_argument("--map-elites-capacity", type=int, default=None)
    parser.add_argument("--novelty-k", type=int, default=None)
    parser.add_argument("--novelty-weight", type=float, default=None)
    parser.add_argument("--island-count", type=int, default=None)
    parser.add_argument("--island-migration-interval", type=int, default=None)
    parser.add_argument("--island-migration-size", type=int, default=None)
    parser.add_argument("--island-strategies", default=None, help="comma-separated strategy per island")
    parser.add_argument("--multifidelity-stage1-fraction", type=float, default=None)
    parser.add_argument("--multifidelity-promote-fraction", type=float, default=None)
    parser.add_argument("--siren-hidden", type=int, default=None)
    parser.add_argument("--siren-layers", type=int, default=None)
    parser.add_argument("--siren-first-omega", type=float, default=None)
    parser.add_argument("--siren-hidden-omega", type=float, default=None)
    parser.add_argument("--hash-levels", type=int, default=None)
    parser.add_argument("--hash-features", type=int, default=None)
    parser.add_argument("--hash-table-size", type=int, default=None)
    parser.add_argument("--hash-base-resolution", type=int, default=None)
    parser.add_argument("--hash-growth", type=float, default=None)
    parser.add_argument("--ensemble-size", type=int, default=None)
    parser.add_argument("--neural-loss-weights", default=None,
                        help="JSON object e.g. '{\"sdf\":1.0,\"normal\":0.35,\"eikonal\":0.08}'")
    parser.add_argument("--neural-early-stopping-patience", type=int, default=None)
    parser.add_argument("--classifier-top-k", type=int, default=None)
    parser.add_argument("--classifier-confidence-threshold", type=float, default=None)
    parser.add_argument("--no-classifier-guidance", action="store_true")
    parser.add_argument("--active-learning-interval", type=int, default=None)
    parser.add_argument("--active-learning-batch", type=int, default=None)
    parser.add_argument("--active-learning-max-total", type=int, default=None)
    parser.add_argument("--dataset-sampling-version", type=int, default=None)
    parser.add_argument("--thin-feature-threshold", type=float, default=None)
    parser.add_argument("--topology-grid-res", type=int, default=None)
    parser.add_argument("--topology-weight", type=float, default=None)
    parser.add_argument("--lod-weights", default=None, help="comma-separated per-LOD importance weights")
    parser.add_argument("--lod-objective-weight", type=float, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--max-evals-total", type=int, default=None)
    parser.add_argument("--allow-config-change", action="store_true",
                        help="allow resume even if immutable configuration fields differ")


def _advanced_train_kwargs(args):
    from .advanced.config import PRESETS, ADVANCED_DEFAULTS
    vals = {k: copy.deepcopy(v) for k, v in ADVANCED_DEFAULTS.items() if k not in ("preset",)}
    preset = getattr(args, "preset", "baseline") or "baseline"
    for k, v in PRESETS.get(preset, {}).items():
        vals[k] = copy.deepcopy(v)
    # CLI values override preset defaults.
    names = [
        "evolution_strategy", "parameter_optimizer", "mutation_policy", "diversity_strategy",
        "neural_architecture", "evaluation_strategy", "active_learning", "topology_loss",
        "topology_objective", "optimize_lods", "quantization_aware", "simplify_candidates",
        "refine_pareto_candidates", "optimizer_max_evals", "optimizer_population",
        "optimizer_context_samples", "optimizer_promote_fraction", "cma_sigma", "de_strategy",
        "de_differential_weight", "de_crossover_probability", "lbfgs_steps", "lbfgs_memory",
        "adam_steps", "adam_lr", "mutation_bandit_c", "mutation_bandit_alpha",
        "mutation_bandit_exploration", "pareto_archive_size", "map_elites_capacity",
        "novelty_k", "novelty_weight", "island_count", "island_migration_interval",
        "island_migration_size", "multifidelity_stage1_fraction", "multifidelity_promote_fraction",
        "siren_hidden", "siren_layers", "siren_first_omega", "siren_hidden_omega",
        "hash_levels", "hash_features", "hash_table_size", "hash_base_resolution", "hash_growth",
        "ensemble_size", "neural_early_stopping_patience", "classifier_top_k",
        "classifier_confidence_threshold", "active_learning_interval", "active_learning_batch",
        "active_learning_max_total", "dataset_sampling_version", "thin_feature_threshold",
        "topology_grid_res", "topology_weight", "lod_objective_weight", "checkpoint_interval",
        "max_evals_total",
    ]
    for name in names:
        val = getattr(args, name, None)
        if val is not None:
            vals[name] = val
    if getattr(args, "no_classifier_guidance", False):
        vals["classifier_guidance"] = False
    if getattr(args, "allow_config_change", False):
        vals["resume_allow_config_change"] = True
    if getattr(args, "map_elites_descriptors", None):
        vals["map_elites_descriptors"] = [s.strip() for s in args.map_elites_descriptors.split(",") if s.strip()]
    if getattr(args, "map_elites_resolutions", None):
        vals["map_elites_resolutions"] = [int(s.strip()) for s in args.map_elites_resolutions.split(",") if s.strip()]
    if getattr(args, "island_strategies", None):
        vals["island_strategies"] = [s.strip() for s in args.island_strategies.split(",") if s.strip()]
    if getattr(args, "lod_weights", None):
        vals["lod_weights"] = [float(s.strip()) for s in args.lod_weights.split(",") if s.strip()]
    if getattr(args, "neural_loss_weights", None):
        try:
            vals["neural_loss_weights"] = json.loads(args.neural_loss_weights)
        except Exception as exc:
            raise ValueError(f"invalid --neural-loss-weights JSON: {exc}")
    vals["preset"] = preset
    return vals


def cmd_train(args):
    from .evolution import TrainConfig, train
    adv = _advanced_train_kwargs(args)
    cfg = TrainConfig(
        input_path=args.input, output_dir=args.output_dir or args.model or "models/rabbit_evolved",
        population=args.population, generations=args.generations, seed=args.seed,
        samples=args.samples, validation_samples=args.validation_samples, epochs=args.epochs,
        hidden=args.hidden, device=args.device, max_depth=args.max_depth, max_nodes=args.max_nodes,
        max_lods=args.max_lods, max_tree_depth=args.max_tree_depth, max_primitives=args.max_primitives,
        max_dictionary=args.max_dictionary, max_instructions=args.max_instructions,
        mutation_rate=args.mutation_rate, crossover_rate=args.crossover_rate, elitism=args.elitism,
        param_steps=args.param_steps, error_target=args.error_target, time_limit=args.time_limit,
        root_half=args.root_half, quant_bits=args.quant_bits, use_neural=not args.no_neural,
        use_dictionary=not args.no_dictionary, enable_dictionary_mutations=not args.no_dictionary,
        enable_refinement=not args.no_refinement, adaptive_probe_budget=args.probe_budget,
        refinement_per_generation=args.refinement_per_generation, pareto_selection=args.pareto_selection,
        checkpoint_path=args.checkpoint, resume_checkpoint=args.resume, compute_ablation=not args.no_ablation,
        verbose=not args.quiet, **adv,
    )
    if args.resume and not cfg.resume_checkpoint:
        cfg.resume_checkpoint = args.resume
    if args.resume and args.generations == 6:
        cfg.generations = 8
    res = train(cfg)
    if args.json:
        print(json.dumps(res["summary"], indent=2, default=str))
    else:
        print(f"[neural_sdf_trainer] model exported: {res['files']['model_nevs']} and {res['files']['model_json']}")
    return 0


def cmd_train_ehsc(args):
    from .ehsc import EHSCConfig, train_ehsc
    eff = args.effective_quant_bits if getattr(args, "effective_quant_bits", 0) and int(args.effective_quant_bits) > 0 else None
    strategies = [s.strip() for s in (args.strategies or "").split(",") if s.strip()]
    if not strategies:
        strategies = ["accuracy", "primitive_reduction", "structural", "dictionary",
                      "octree_pruning", "residual", "quantization", "symmetry", "hybrid"]
    cfg = EHSCConfig(
        input_path=args.input, output_dir=args.output_dir or args.model or "models/rabbit_ehsc",
        population=args.population, generations=args.generations, seed=args.seed,
        samples=args.samples, validation_samples=args.validation_samples, epochs=args.epochs,
        hidden=args.hidden, device=args.device, max_depth=args.max_depth, max_nodes=args.max_nodes,
        max_lods=args.max_lods, max_tree_depth=args.max_tree_depth, max_primitives=args.max_primitives,
        max_dictionary=args.max_dictionary, max_instructions=args.max_instructions,
        mutation_rate=args.mutation_rate, crossover_rate=args.crossover_rate, elitism=args.elitism,
        param_steps=args.param_steps, error_target=args.error_target, time_limit=args.time_limit,
        root_half=args.root_half, quant_bits=args.quant_bits, use_neural=not args.no_neural,
        use_dictionary=not args.no_dictionary, enable_dictionary_mutations=not args.no_dictionary,
        enable_refinement=not args.no_refinement, adaptive_probe_budget=args.probe_budget,
        refinement_probes_per_child=args.probes_per_child,
        adaptive_near_probe_fraction=args.near_probe_fraction,
        refinement_snapshot_interval=args.snapshot_interval,
        root_selection_tolerance=args.root_selection_tolerance,
        surface_fit_weight=args.surface_fit_weight,
        refinement_per_generation=args.refinement_per_generation, pareto_selection=args.pareto_selection,
        profile=args.profile or "balanced", strategies=strategies,
        population_per_strategy=args.population_per_strategy,
        custom_max_bytes=args.max_bytes, hard_surface_max=args.hard_surface_max,
        hard_surface_rms=args.hard_surface_rms, hard_normal_deg=args.hard_normal_deg,
        hard_topology_proxy=args.hard_topology_proxy, effective_quant_bits=eff,
        quantization_aware=not args.no_quantization_aware,
        use_adaptive_sampling=not args.no_adaptive_sampling,
        enable_pruning=not args.no_pruning, enable_residual_templates=not args.no_residual_templates,
        enable_composite_dictionary=not args.no_composite_dictionary,
        enable_structural_mutations=not args.no_structural_mutations,
        enable_symmetry=not args.no_symmetry, enable_quantization_evolution=not args.no_quantization_evolution,
        checkpoint_path=args.checkpoint, resume_checkpoint=args.resume, compute_ablation=not args.no_ablation,
        verbose=not args.quiet,
    )
    if getattr(args, "root_opt_iters", 0):
        cfg.root_opt_iters = int(args.root_opt_iters)
    res = train_ehsc(cfg)
    print(f"[neural_sdf_trainer] EHSC model exported: {res['files']['model_nevs']} and {res['files']['model_json']}")
    if args.json:
        print(json.dumps(res["summary"], indent=2))
    return 0


def cmd_evaluate(args):
    from .model import SDFModel
    from .mesh import load_obj, TriangleBVH, generate_dataset
    model, mpath = _load_model_for_cli(args.model, args.pareto)
    if args.points:
        pts = _parse_points(args.points)
        vals = model.evaluate(pts, lod=args.lod, terms=args.terms)
        for p, v in zip(pts, vals):
            print(f"point({p[0]:.5f},{p[1]:.5f},{p[2]:.5f}): sdf={float(v):.6f}")
        if args.json:
            print(json.dumps({"model": mpath, "lod": args.lod, "points": pts.tolist(), "sdf": [float(x) for x in vals]}, indent=2))
        return 0
    # Generate validation samples and evaluate metrics + CPU runtime.
    mesh = load_obj(args.input)
    bvh = TriangleBVH(mesh)
    ds = generate_dataset(mesh, bvh, samples=args.samples, seed=args.seed, root_half=model.root_half or 0.62)
    pos = np.asarray(ds["pos"], dtype=np.float64); ref = np.asarray(ds["ref"], dtype=np.float64)
    t0 = time.perf_counter()
    pred = model.evaluate(pos, lod=args.lod, terms=args.terms)
    dt = time.perf_counter() - t0
    err = pred - ref
    rms = float(np.sqrt(np.mean(err * err))); mae = float(np.mean(np.abs(err))); mx = float(np.max(np.abs(err)))
    # Surface displacement metrics on surface/near samples.
    prox = np.asarray(ds["proximity"], dtype=np.float64)
    sm = prox <= max(0.03, 0.06 * model.root_half)
    if np.count_nonzero(sm) < 8: sm = np.ones(len(ref), bool)
    surf_rms = float(np.sqrt(np.mean(err[sm] ** 2))); surf_max = float(np.max(np.abs(err[sm])))
    # Finite-difference normal error on subset.
    normals = np.asarray(ds["normal"], dtype=np.float64)
    idx = np.where(sm)[0]
    if len(idx) > 64: idx = idx[np.linspace(0, len(idx) - 1, 64).astype(int)]
    normal_deg = 0.0
    if len(idx):
        pp = pos[idx]; h = 2e-3; g = np.zeros_like(pp)
        for ax in range(3):
            dp = np.zeros(3); dp[ax] = h
            g[:, ax] = (model.evaluate(pp + dp, lod=args.lod, terms=args.terms) - model.evaluate(pp - dp, lod=args.lod, terms=args.terms)) / (2 * h)
        gn = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-8)
        nr = normals[idx] / np.maximum(np.linalg.norm(normals[idx], axis=1, keepdims=True), 1e-8)
        normal_deg = float(np.mean(np.degrees(np.arccos(np.clip(np.abs(np.sum(gn * nr, axis=1)), 0.0, 1.0)))))
    stats = model.validate_fldd()[1] if model.validate_fldd()[0] else "invalid"
    out = {"model": mpath, "lod": args.lod, "terms": args.terms, "samples": int(len(pos)),
           "sdf_rms": rms, "sdf_mae": mae, "sdf_max": mx, "surface_rms": surf_rms,
           "surface_max": surf_max, "normal_mean_deg": normal_deg,
           "cpu_eval_time_ms": dt * 1000.0, "cpu_eval_us_per_point": dt * 1e6 / max(len(pos), 1),
           "nodes": len(model.nodes), "lods": int(model.max_lods), "fldd_validation": stats}
    # LOD sweep if requested.
    if args.all_lods:
        out["lods"] = []
        for l in range(model.max_lods):
            pr = model.evaluate(pos, lod=l, terms=args.terms)
            e = pr - ref
            out["lods"].append({"lod": l, "depth_cutoff": int(model.lod_depth[l]) if l < len(model.lod_depth) else 0,
                                "sdf_rms": float(np.sqrt(np.mean(e * e))), "sdf_max": float(np.max(np.abs(e)))})
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f: json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def cmd_inspect(args):
    from .model import load_model_any, SDFModel
    path = args.model
    if os.path.isdir(path): path = os.path.join(path, "model.nevs")
    base = path[:-5] if path.endswith(".nevs") else path
    if os.path.exists(base + ".json"):
        m = SDFModel.load_json(base + ".json")
        meta = m.metadata or {}
        from .evolution import model_stats
        st = model_stats(m)
        print(f"Neural evolutionary model: {base}.json / {path}")
        print(f"  nodes={len(m.nodes)} depth={m.max_depth} lods={m.max_lods} lodDepth={m.lod_depth} quantBits={m.quant_bits} blendDelta={m.blend_delta}")
        print(f"  primitives={st['primitives']} instructions={st['instructions']} dictionary={st['dictionary_entries']} refs={st['dictionary_refs']} estimatedBytes={st['serialized_bytes']}")
        print(f"  selection={meta.get('selection','?')} generations={meta.get('generations_completed', meta.get('generation','?'))} "
              f"candidates={meta.get('candidate_count', meta.get('candidates','?'))} pareto={meta.get('pareto_count','?')} "
              f"guidanceDelta={meta.get('neural_guidance_delta',0)} errorMapMax={meta.get('error_map_max',0)} trainingTime={meta.get('training_time_sec',0)}")
        print(f"  dictionary entries: {[e.get('kind',0) for e in m.dicts]}")
        if meta.get("metrics"):
            print("  exported metrics: " + json.dumps(meta["metrics"]))
        return 0
    # Parse summary JSON from NEVS header without full JSON model.
    import struct
    with open(path, "rb") as f:
        hdr = f.read(96)
        if hdr[:4] != b"NEVS":
            print("not a NEVS model", file=sys.stderr); return 1
        version, jl, flddN, nodeN, maxLods = struct.unpack_from("<IIIII", hdr, 4)
        js = f.read(jl).decode("utf-8", "ignore")
    try:
        meta = json.loads(js)
    except Exception:
        meta = {}
    print(f"Neural evolutionary model: {path} (NEVS v{version})")
    print(f"  nodes={nodeN} maxLods={maxLods} FLDD words={flddN}")
    print("  metadata: " + json.dumps({k: meta.get(k) for k in ("selection", "generations_completed", "population_size",
          "candidate_count", "pareto_count", "training_time_sec", "neural_guidance_delta", "error_map_max") if k in meta}))
    return 0


def cmd_export_lod(args):
    from .model import SDFModel
    from .evolution import _finalize_lods_and_bounds, model_stats
    model, _ = _load_model_for_cli(args.model, args.pareto)
    _finalize_lods_and_bounds(model)
    out_dir = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(args.model)), "lods_export")
    os.makedirs(out_dir, exist_ok=True)
    from .mesh import load_obj, TriangleBVH, generate_dataset
    ds = None
    if args.input:
        mesh = load_obj(args.input); bvh = TriangleBVH(mesh)
        ds = generate_dataset(mesh, bvh, samples=args.samples, seed=args.seed, root_half=model.root_half)
    records = []
    for l in range(model.max_lods):
        variant = model.copy()
        cutoff = int(model.lod_depth[l]) if l < len(model.lod_depth) else model.max_depth
        variant.lod_depth = [cutoff]
        variant.max_lods = 1
        variant.metadata = {"lod": l, "depth_cutoff": cutoff, "selection": model.metadata.get("selection", "lod_export")}
        meta = dict(variant.metadata)
        if ds is not None:
            pred = model.evaluate(np.asarray(ds["pos"], dtype=np.float64), lod=l, terms=2)
            ref = np.asarray(ds["ref"], dtype=np.float64)
            meta.update({"validation_sdf_rms": float(np.sqrt(np.mean((pred - ref) ** 2))),
                         "validation_sdf_max": float(np.max(np.abs(pred - ref)))})
        jsonp = os.path.join(out_dir, f"lod{l}.json")
        nevs = os.path.join(out_dir, f"lod{l}.nevs")
        variant.write_json(jsonp, meta)
        variant.write_nevs(nevs)
        records.append({"lod": l, "depth_cutoff": cutoff, "json": jsonp, "nevs": nevs, **{k: meta[k] for k in meta if k.startswith("validation")}})
    with open(os.path.join(out_dir, "lod_manifest.json"), "w") as f:
        json.dump({"lods": records, "source_model": args.model}, f, indent=2)
    print(f"[neural_sdf_trainer] exported {len(records)} LOD variants to {out_dir}")
    if args.json: print(json.dumps(records, indent=2))
    return 0


def cmd_export_pareto(args):
    from .evolution import TrainConfig, Individual, select_pareto_solutions, save_individual_artifacts
    ckpt = args.checkpoint
    if not ckpt and args.model_dir:
        ckpt = os.path.join(args.model_dir, "checkpoint.pkl")
    if not ckpt or not os.path.exists(ckpt):
        print("export-pareto requires --checkpoint or --model-dir containing checkpoint.pkl", file=sys.stderr); return 1
    with open(ckpt, "rb") as f: ck = pickle.load(f)
    pop = ck.get("population", [])
    cfg = TrainConfig(output_dir=args.output_dir or os.path.dirname(os.path.abspath(ckpt)), seed=int(ck.get("seed", 42)))
    selected = select_pareto_solutions(pop, cfg)
    out_dir = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(ckpt)), "pareto")
    os.makedirs(out_dir, exist_ok=True)
    files = {}
    for name, ind in selected.items():
        nevs, jsonp = save_individual_artifacts(ind, out_dir, name, cfg, {"pareto_name": name})
        files[name] = {"nevs": nevs, "json": jsonp}
    print(json.dumps({"exported": files}, indent=2))
    return 0


def cmd_benchmark(args):
    from .model import load_model_any
    from .mesh import load_obj, TriangleBVH, generate_dataset
    model, mpath = _load_model_for_cli(args.model, args.pareto)
    mesh = load_obj(args.input); bvh = TriangleBVH(mesh)
    ds = generate_dataset(mesh, bvh, samples=args.samples, seed=args.seed, root_half=model.root_half)
    pos = np.asarray(ds["pos"], dtype=np.float64); ref = np.asarray(ds["ref"], dtype=np.float64)
    t0 = time.perf_counter()
    pred = model.evaluate(pos, lod=-1, terms=2)
    cpu_ms = (time.perf_counter() - t0) * 1000.0
    err = pred - ref
    out = {"model": mpath, "samples": int(len(pos)),
           "sdf_rms": float(np.sqrt(np.mean(err * err))), "sdf_max": float(np.max(np.abs(err))),
           "cpu_eval_ms": cpu_ms, "cpu_eval_us_per_point": cpu_ms * 1000.0 / len(pos),
           "source": args.input, "note": "CPU trainer evaluation; GPU timing is measured by sdfc compare/render."}
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f: json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def cmd_visualize(args):
    from .visualize import run_visualizer
    run_visualizer(model_dir=args.model_dir, model_path=args.model, host=args.host, port=args.port,
                   no_browser=args.no_browser, initial_config=args)
    return 0


def cmd_benchmark_advanced(args):
    from .advanced.benchmark import run_benchmark
    from .advanced.synthetic import make_synthetic_shapes
    out_dir = args.output_dir or "/tmp/neural_sdf_advanced_benchmark"
    shapes = [s.strip() for s in args.shapes.split(",") if s.strip()] if args.shapes else None
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    exp_ids = [s.strip() for s in args.experiments.split(",") if s.strip()] if args.experiments else None
    budget = {}
    if args.population:
        budget["population"] = int(args.population)
    if args.generations:
        budget["generations"] = int(args.generations)
    if args.samples:
        budget["samples"] = int(args.samples)
    if args.epochs:
        budget["epochs"] = int(args.epochs)
    if args.max_nodes:
        budget["max_nodes"] = int(args.max_nodes)
    if args.time_limit:
        budget["time_limit"] = float(args.time_limit)
    summary = run_benchmark(
        out_dir, shapes=shapes, seeds=seeds, experiment_ids=exp_ids,
        budget_overrides=budget or None, verify_runtime=bool(args.verify_runtime),
        json_path=args.output_json or os.path.join(out_dir, "advanced_benchmark.json"),
        md_path=args.output_md or os.path.join(out_dir, "advanced_benchmark.md"),
        synthetic_dir=args.shape_dir or None,
    )
    print(f"[neural_sdf_trainer] benchmark complete: {len(summary['records'])} runs")
    if args.json:
        print(json.dumps({"aggregated": summary["aggregated"]}, indent=2, default=str))
    return 0


def cmd_train_lod_mimic(args):
    from .lod_mimic import LodMimicConfig, train_lod_mimic
    out_dir = args.output_dir or args.model or "models/rabbit_lod_mimic"
    cfg = LodMimicConfig(
        input_path=args.input, output_dir=out_dir, seed=args.seed,
        samples=args.samples, validation_samples=args.validation_samples,
        max_depth=args.max_depth, max_nodes=args.max_nodes, max_lods=args.max_lods,
        error_target=args.error_target, adaptive_probe_budget=args.probe_budget,
        refinement_probes_per_child=args.probes_per_child,
        adaptive_near_probe_fraction=args.near_probe_fraction,
        root_opt_iters=args.root_opt_iters, root_clusters=args.root_clusters,
        lod_heads=args.lod_heads, student_hidden=args.hidden,
        student_epochs=args.epochs, student_lr=args.lr,
        student_surface_samples=args.student_surface_samples,
        student_near_samples=args.student_near_samples,
        quant_bits=args.quant_bits, root_half=args.root_half,
        warm_start_model=getattr(args, "warm_start_model", ""),
        normal_loss_weight=getattr(args, "normal_weight", 0.0),
        normal_refit_weight=getattr(args, "normal_refit_weight", 0.15),
        normal_refit_surface_samples=getattr(args, "normal_surface_samples", 60000),
        normal_refit_near_samples=getattr(args, "normal_near_samples", 30000),
        normal_refit_min_points=getattr(args, "normal_min_points", 6),
        normal_refit_ridge=getattr(args, "normal_ridge", 0.005),
        normal_refit_guard=getattr(args, "normal_guard", 1.15),
        normal_refit_seed=getattr(args, "normal_seed", 123),
        lipschitz_mode=bool(getattr(args, "lipschitz_mode", False) or getattr(args, "lipschitz_weight", 0.0) > 0.0
                             or getattr(args, "lipschitz_refit_weight", 0.0) > 0.0
                             or getattr(args, "lipschitz_eikonal_weight", 0.0) > 0.0),
        lipschitz_loss_weight=float(getattr(args, "lipschitz_weight", 0.0)),
        lipschitz_eikonal_weight=float(getattr(args, "lipschitz_eikonal_weight", 0.0)),
        lipschitz_cap=float(getattr(args, "lipschitz_cap", 1.0)),
        normal_unit_weight=float(getattr(args, "normal_unit_weight", 0.0)),
        lipschitz_refit_weight=float(getattr(args, "lipschitz_refit_weight", 0.0)),
        lipschitz_refit_iters=int(getattr(args, "lipschitz_refit_iters", 6)),
        lipschitz_domain_samples=int(getattr(args, "lipschitz_domain_samples", 0)),
        lipschitz_leaf_corners=True,
        lipschitz_root_ellipsoid=not bool(getattr(args, "no_lipschitz_root_ellipsoid", False)),
        lipschitz_residual_window=bool(getattr(args, "lipschitz_window", False)) and not bool(getattr(args, "no_lipschitz_window", False)),
        lipschitz_residual_scale=float(getattr(args, "lipschitz_residual_scale", 1.0)),
        lipschitz_linear_blend=bool(getattr(args, "lipschitz_linear_blend", False)),
        lipschitz_lattice_samples=not bool(getattr(args, "no_lipschitz_lattice", False)),
        lipschitz_lattice_radius=float(getattr(args, "lipschitz_lattice_radius", 0.95)),
        lipschitz_domain_weight=float(getattr(args, "lipschitz_domain_weight", 3.0)),
        lipschitz_audit_volume_samples=1200,
        blend_delta=(float(args.lipschitz_blend_delta) if float(getattr(args, "lipschitz_blend_delta", 0.0)) > 0.0 else None),
        interp_mode=bool(getattr(args, "interp_mode", False) or float(getattr(args, "interp_weight", 0.0)) > 0.0
                         or int(getattr(args, "interp_epochs", 0)) > 0
                         or float(getattr(args, "interp_refit_weight", 0.0)) > 0.0
                         or float(getattr(args, "interp_endpoint_weight", 0.0)) > 0.0),
        interp_weight=float(getattr(args, "interp_weight", 0.0)),
        interp_epochs=int(getattr(args, "interp_epochs", 0)),
        interp_lr=float(getattr(args, "interp_lr", 0.01)),
        interp_alphas=int(getattr(args, "interp_alphas", 5)),
        interp_refit_weight=float(getattr(args, "interp_refit_weight", 0.0)),
        interp_endpoint_weight=float(getattr(args, "interp_endpoint_weight", 0.0)),
        interp_refit_passes=int(getattr(args, "interp_refit_passes", 1)),
        interp_eval_alphas=int(getattr(args, "interp_eval_alphas", 9)),
        evolutionary_nlm=bool(getattr(args, "evolutionary_nlm", False)),
        evolutionary_mixed_nlm=bool(getattr(args, "evolutionary_mixed_nlm", False)),
        evolutionary_skeleton_nlm=bool(getattr(args, "evolutionary_skeleton_nlm", False)),
        mixed_root_surface_samples=int(getattr(args, "mixed_root_surface_samples", 1000)),
        skeleton_root_surface_samples=int(getattr(args, "skeleton_root_surface_samples", 1000)),
        skeleton_max_anchor_offset=float(getattr(args, "skeleton_max_anchor_offset", 0.12)),
        skeleton_anchor_weight=float(getattr(args, "skeleton_anchor_weight", 0.015)),
        dataset_cache=not args.no_cache, verbose=not args.quiet,
    )
    res = train_lod_mimic(cfg)
    if args.json:
        print(json.dumps(res["summary"], indent=2, default=str))
    else:
        print(f"[neural_sdf_trainer] Neural LOD Mimic model exported: {res['files']['model_nevs']} and {res['files']['model_json']}")
    return 0


def _add_lod_mimic_train_args(p, normal_variant: bool = False, lipschitz_variant: bool = False,
                              interp_variant: bool = False, evolutionary_variant: bool = False,
                              mixed_variant: bool = False, skeleton_variant: bool = False):
    if skeleton_variant:
        evolutionary_variant = True
        mixed_variant = False
    if mixed_variant:
        evolutionary_variant = True
    if evolutionary_variant:
        interp_variant = True
    if interp_variant:
        lipschitz_variant = True
    p.add_argument("--input", default="rabbit.obj")
    p.add_argument("--output-dir", default=""); p.add_argument("--model", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples", type=int, default=1400)
    p.add_argument("--validation-samples", type=int, default=800)
    p.add_argument("--max-depth", type=int, default=5)
    p.add_argument("--max-nodes", type=int, default=3600)
    p.add_argument("--max-lods", type=int, default=6)
    p.add_argument("--error-target", type=float, default=0.0012)
    p.add_argument("--probe-budget", type=int, default=60000)
    p.add_argument("--probes-per-child", type=int, default=15)
    p.add_argument("--near-probe-fraction", type=float, default=0.30)
    p.add_argument("--root-opt-iters", type=int,
                   default=(12000 if skeleton_variant else (20000 if mixed_variant else (3000 if evolutionary_variant else 700))))
    p.add_argument("--root-clusters", type=int, default=8)
    p.add_argument("--mixed-root-surface-samples", type=int, default=1000,
                   help="dense exact-surface samples added to the mixed-shape LOD-0 root fit context")
    p.add_argument("--skeleton-root-surface-samples", type=int, default=1000,
                   help="dense exact-surface samples added to the rabbit-skeleton LOD-0 root fit context")
    p.add_argument("--skeleton-max-anchor-offset", type=float, default=0.12,
                   help="maximum center offset (normalized units) of each skeleton shape from its bone anchor")
    p.add_argument("--skeleton-anchor-weight", type=float, default=0.015,
                   help="soft center-anchor prior weight during skeleton root optimization")
    p.add_argument("--lod-heads", type=int, default=6)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--epochs", type=int, default=(300 if evolutionary_variant else (200 if (normal_variant or lipschitz_variant) else 60)))
    p.add_argument("--lr", type=float, default=0.02 if (normal_variant or lipschitz_variant) else 0.009)
    p.add_argument("--student-surface-samples", type=int, default=768)
    p.add_argument("--student-near-samples", type=int, default=512)
    p.add_argument("--quant-bits", type=int, default=16)
    p.add_argument("--root-half", type=float, default=0.62)
    p.add_argument("--warm-start", dest="warm_start_model",
                   default=("models/rabbit_evolved/model.json" if evolutionary_variant else
                            ("models/rabbit_lod_mimic_lipschitz/model.json" if interp_variant else
                             ("models/rabbit_lod_mimic_normal/model.json" if lipschitz_variant
                              else ("models/rabbit_lod_mimic/model.json" if normal_variant else "")))))
    p.add_argument("--normal-weight", type=float, default=1.0 if (normal_variant or lipschitz_variant) else 0.0,
                   help="auxiliary normal-vector loss weight (0 = classic Neural LOD Mimic; >0 = normal-aware mode)")
    p.add_argument("--normal-refit-weight", type=float, default=0.15,
                   help="normal gradient constraint weight for leaf quadratic refit")
    p.add_argument("--normal-surface-samples", type=int, default=(90000 if evolutionary_variant else 60000))
    p.add_argument("--normal-near-samples", type=int, default=(45000 if evolutionary_variant else 30000))
    p.add_argument("--normal-min-points", type=int, default=6)
    p.add_argument("--normal-ridge", type=float, default=0.005)
    p.add_argument("--normal-guard", type=float, default=1.15)
    p.add_argument("--normal-seed", type=int, default=123)
    p.add_argument("--lipschitz-mode", action="store_true",
                   help="enable Lipschitz-constrained mode (conservative root, windowed residual hierarchy, gradient hinge)")
    p.add_argument("--lipschitz-weight", type=float, default=2.0 if lipschitz_variant else 0.0,
                   help="student analytic 1-Lipschitz gradient hinge weight")
    p.add_argument("--lipschitz-eikonal-weight", type=float, default=0.35 if lipschitz_variant else 0.0,
                   help="student analytic eikonal gradient-target weight")
    p.add_argument("--lipschitz-cap", type=float, default=1.0)
    p.add_argument("--lipschitz-refit-weight", type=float, default=20.0 if lipschitz_variant else 0.0,
                   help="leaf/internal refit 1-Lipschitz hinge weight")
    p.add_argument("--lipschitz-refit-iters", type=int, default=6)
    p.add_argument("--normal-unit-weight", type=float, default=0.1 if lipschitz_variant else 0.0,
                   help="student normal-head unit-norm penalty weight")
    p.add_argument("--lipschitz-domain-samples", type=int, default=0,
                   help="extra random volume probes for Lipschitz refit/audit")
    p.add_argument("--lipschitz-residual-scale", type=float,
                   default=1.0 if interp_variant else (0.8 if lipschitz_variant else 1.0),
                   help="post-refit safety scale applied to residual polynomials")
    p.add_argument("--lipschitz-window", action="store_true",
                   help="enable compact-support residual windowing (ablation)")
    p.add_argument("--no-lipschitz-window", action="store_true",
                   help="keep residual polynomials unwindowed (default)")
    p.add_argument("--lipschitz-linear-blend", action="store_true",
                   default=lipschitz_variant and not interp_variant,
                   help="use linear octree blend weights (default for Lipschitz NLM; the interpolation-aware "
                        "variant defaults to smoothstep C1 octree blending for lower surface error)")
    p.add_argument("--no-lipschitz-linear-blend", dest="lipschitz_linear_blend", action="store_false")
    p.add_argument("--no-lipschitz-lattice", action="store_true",
                   help="disable deterministic per-node 15-point lattice probes")
    p.add_argument("--no-lipschitz-root-ellipsoid", action="store_true",
                   help="disable conservative 1-Lipschitz ellipsoid root projection")
    p.add_argument("--lipschitz-blend-delta", type=float, default=(0.08 if evolutionary_variant else (0.15 if lipschitz_variant else 0.0)),
                   help="blend band width for the Lipschitz hierarchy (0 keeps model default)")
    p.add_argument("--lipschitz-lattice-radius", type=float, default=0.95,
                   help="normalized radius of per-node value/gradient lattice probes")
    p.add_argument("--lipschitz-domain-weight", type=float, default=0.85 if interp_variant else 3.0,
                   help="value-fit weight for per-node lattice/domain probes")
    p.add_argument("--interp-mode", action="store_true",
                   default=interp_variant,
                   help="enable adjacent-LOD interpolation-aware mode (extends Lipschitz NLM; optimized LOD cutoff "
                        "schedule, student blend loss + endpoint/interpolation residual refit)")
    p.add_argument("--interp-weight", type=float, default=0.75 if interp_variant else 0.0,
                   help="coupled adjacent-LOD interpolation blend loss weight during student fine-tuning")
    p.add_argument("--interp-epochs", type=int, default=(120 if evolutionary_variant else (80 if interp_variant else 0)),
                   help="joint coupled student fine-tuning epochs for the interpolation blend loss")
    p.add_argument("--interp-lr", type=float, default=0.01,
                   help="learning rate for coupled interpolation student fine-tuning")
    p.add_argument("--interp-alphas", type=int, default=5,
                   help="number of fractional alpha samples per adjacent LOD pair for interpolation constraints")
    p.add_argument("--interp-refit-weight", type=float, default=0.5 if interp_variant else 0.0,
                   help="residual refit extra weight for adjacent-LOD interpolation blend constraints")
    p.add_argument("--interp-endpoint-weight", type=float, default=1.0 if interp_variant else 0.0,
                   help="residual refit extra weight for endpoint LOD field constraints at every node")
    p.add_argument("--interp-refit-passes", type=int, default=(6 if evolutionary_variant else (4 if interp_variant else 1)),
                   help="multi-pass interpolation-aware residual refit passes")
    p.add_argument("--interp-eval-alphas", type=int, default=9,
                   help="number of fractional alpha samples used for interpolation validation metrics")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_train_lod_mimic)

def _add_ehsc_train_args(p):
    p.add_argument("--input", default="rabbit.obj")
    p.add_argument("--output-dir", default=""); p.add_argument("--model", default="")
    p.add_argument("--profile", default="balanced",
                   choices=["maximum_accuracy", "high_accuracy", "balanced", "high_compression",
                            "extreme_compression", "custom_budget"])
    p.add_argument("--strategies", default="accuracy,primitive_reduction,structural,dictionary,octree_pruning,residual,quantization,symmetry,hybrid")
    p.add_argument("--population-per-strategy", type=int, default=2)
    p.add_argument("--population", type=int, default=18); p.add_argument("--generations", type=int, default=6)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--samples", type=int, default=1400)
    p.add_argument("--validation-samples", type=int, default=800)
    p.add_argument("--epochs", type=int, default=45); p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-depth", type=int, default=5); p.add_argument("--max-nodes", type=int, default=3200)
    p.add_argument("--max-lods", type=int, default=6); p.add_argument("--max-tree-depth", type=int, default=8)
    p.add_argument("--max-primitives", type=int, default=24); p.add_argument("--max-dictionary", type=int, default=64)
    p.add_argument("--max-instructions", type=int, default=512)
    p.add_argument("--mutation-rate", type=float, default=0.75); p.add_argument("--crossover-rate", type=float, default=0.65)
    p.add_argument("--elitism", type=int, default=2); p.add_argument("--param-steps", type=int, default=8)
    p.add_argument("--error-target", type=float, default=0.003); p.add_argument("--time-limit", type=float, default=300.0)
    p.add_argument("--root-half", type=float, default=0.62); p.add_argument("--quant-bits", type=int, default=16)
    p.add_argument("--effective-quant-bits", type=int, default=0, help="0=off, 8=8-bit significand effective precision")
    p.add_argument("--probe-budget", type=int, default=16000)
    p.add_argument("--probes-per-child", type=int, default=27,
                   help="deterministic local probes per child (prefix of 27-point quadratic design)")
    p.add_argument("--near-probe-fraction", type=float, default=0.25,
                   help="fraction of adaptive probe budget spent on distributed exact near-surface probes")
    p.add_argument("--snapshot-interval", type=int, default=16,
                   help="capture progressive refinement snapshot every N splits (0=off)")
    p.add_argument("--surface-fit-weight", type=float, default=4.0,
                   help="weight of free dense zero-level surface samples in residual fits")
    p.add_argument("--root-selection-tolerance", type=float, default=0.20,
                   help="prefer the simplest root proposal within this relative accuracy margin of the best root")
    p.add_argument("--refinement-per-generation", type=int, default=0)
    p.add_argument("--pareto-selection", default="balanced")
    p.add_argument("--max-bytes", type=int, default=0, help="custom_budget hard core-byte budget")
    p.add_argument("--hard-surface-max", type=float, default=0.025)
    p.add_argument("--hard-surface-rms", type=float, default=0.02)
    p.add_argument("--hard-normal-deg", type=float, default=35.0)
    p.add_argument("--hard-topology-proxy", type=float, default=0.12)
    p.add_argument("--root-opt-iters", type=int, default=0)
    p.add_argument("--checkpoint", default=""); p.add_argument("--resume", default="")
    p.add_argument("--no-neural", action="store_true"); p.add_argument("--no-dictionary", action="store_true")
    p.add_argument("--no-refinement", action="store_true"); p.add_argument("--no-ablation", action="store_true")
    p.add_argument("--no-pareto", action="store_true"); p.add_argument("--quiet", action="store_true")
    p.add_argument("--no-quantization-aware", action="store_true")
    p.add_argument("--no-adaptive-sampling", action="store_true")
    p.add_argument("--no-pruning", action="store_true")
    p.add_argument("--no-residual-templates", action="store_true")
    p.add_argument("--no-composite-dictionary", action="store_true")
    p.add_argument("--no-structural-mutations", action="store_true")
    p.add_argument("--no-symmetry", action="store_true")
    p.add_argument("--no-quantization-evolution", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_train_ehsc)

def build_parser():
    p = argparse.ArgumentParser(prog="python -m neural_sdf_trainer",
                                description="Standalone Neural Evolutionary SDF trainer and exporter")
    p.add_argument("--version", action="version", version="neural_sdf_trainer 1.0")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("dataset", help="Generate deterministic reference SDF dataset")
    d.add_argument("--input", required=True); d.add_argument("--output", default="")
    d.add_argument("--output-dir", default="")
    d.add_argument("--samples", type=int, default=1200); d.add_argument("--seed", type=int, default=42)
    d.add_argument("--root-half", type=float, default=0.62); d.add_argument("--json", action="store_true")
    d.add_argument("--sampling-version", type=int, default=3)
    d.add_argument("--thin-feature-threshold", type=float, default=0.075)
    d.set_defaults(func=cmd_dataset)

    tr = sub.add_parser("train", help="Train neural proposal + evolutionary hierarchical SDF model")
    tr.add_argument("--input", default="rabbit.obj")
    tr.add_argument("--output-dir", default=""); tr.add_argument("--model", default="")
    tr.add_argument("--population", type=int, default=12); tr.add_argument("--generations", type=int, default=6)
    tr.add_argument("--seed", type=int, default=42); tr.add_argument("--samples", type=int, default=900)
    tr.add_argument("--validation-samples", type=int, default=160)
    tr.add_argument("--epochs", type=int, default=45); tr.add_argument("--hidden", type=int, default=32)
    tr.add_argument("--device", default="auto")
    tr.add_argument("--max-depth", type=int, default=4); tr.add_argument("--max-nodes", type=int, default=320)
    tr.add_argument("--max-lods", type=int, default=5); tr.add_argument("--max-tree-depth", type=int, default=8)
    tr.add_argument("--max-primitives", type=int, default=64); tr.add_argument("--max-dictionary", type=int, default=64)
    tr.add_argument("--max-instructions", type=int, default=512)
    tr.add_argument("--mutation-rate", type=float, default=0.75); tr.add_argument("--crossover-rate", type=float, default=0.65)
    tr.add_argument("--elitism", type=int, default=2); tr.add_argument("--param-steps", type=int, default=8)
    tr.add_argument("--error-target", type=float, default=0.006); tr.add_argument("--time-limit", type=float, default=600.0)
    tr.add_argument("--root-half", type=float, default=0.62); tr.add_argument("--quant-bits", type=int, default=16)
    tr.add_argument("--probe-budget", type=int, default=2000)
    tr.add_argument("--refinement-per-generation", type=int, default=0)
    tr.add_argument("--pareto-selection", default="balanced")
    tr.add_argument("--checkpoint", default=""); tr.add_argument("--resume", nargs="?", const="__auto__", default=None)
    tr.add_argument("--no-neural", action="store_true"); tr.add_argument("--no-dictionary", action="store_true")
    tr.add_argument("--no-refinement", action="store_true"); tr.add_argument("--no-ablation", action="store_true")
    tr.add_argument("--no-pareto", action="store_true"); tr.add_argument("--quiet", action="store_true")
    tr.add_argument("--json", action="store_true")
    _add_advanced_train_args(tr)
    tr.set_defaults(func=cmd_train)

    eh = sub.add_parser("train-ehsc", help="Train evolved hierarchical SDF compression (EHSC) strategy")
    _add_ehsc_train_args(eh)
    eh2 = sub.add_parser("ehsc", help="Alias for train-ehsc (Evolved Hierarchical SDF Compression)")
    _add_ehsc_train_args(eh2)
    nlm = sub.add_parser("train-lod-mimic", help="Train Neural LOD Mimic (per-octree-LOD neural SDF distillation)")
    _add_lod_mimic_train_args(nlm)
    nlm2 = sub.add_parser("lod-mimic", help="Alias for train-lod-mimic")
    _add_lod_mimic_train_args(nlm2)
    nlmn = sub.add_parser("train-lod-mimic-normal",
                          help="Train Neural LOD Mimic + Normal (joint SDF and normal-vector distillation)")
    _add_lod_mimic_train_args(nlmn, normal_variant=True)
    nlmn2 = sub.add_parser("lod-mimic-normal", help="Alias for train-lod-mimic-normal")
    _add_lod_mimic_train_args(nlmn2, normal_variant=True)
    nlml = sub.add_parser("train-lod-mimic-lipschitz",
                          help="Train Lipschitz-constrained Neural LOD Mimic + Normal (1-Lipschitz/eikonal SDF distillation)")
    _add_lod_mimic_train_args(nlml, lipschitz_variant=True)
    nlml2 = sub.add_parser("lod-mimic-lipschitz", help="Alias for train-lod-mimic-lipschitz")
    _add_lod_mimic_train_args(nlml2, lipschitz_variant=True)
    nlmli = sub.add_parser("train-lod-mimic-lipschitz-interp",
                           help="Train interpolation-aware Lipschitz-constrained Neural LOD Mimic (adjacent-LOD blend loss + multi-pass endpoint/interpolation refit)")
    _add_lod_mimic_train_args(nlmli, interp_variant=True)
    nlmli2 = sub.add_parser("lod-mimic-lipschitz-interp", help="Alias for train-lod-mimic-lipschitz-interp")
    _add_lod_mimic_train_args(nlmli2, interp_variant=True)
    nevo = sub.add_parser("train-neural-evolutionary-lod-mimic",
                          help="Train Neural Evolutionary hierarchy + all NLM techniques (normal-aware Lipschitz/eikonal students, conservative multi-ellipsoid root, smoothstep blending, interpolation-aware six-pass refit and descriptor lip)")
    _add_lod_mimic_train_args(nevo, evolutionary_variant=True)
    nevo.set_defaults(evolutionary_nlm=True)
    for alias in ("neural-evolutionary-lod-mimic", "train-evolved-nlm", "evolved-nlm"):
        ap_alias = sub.add_parser(alias, help="Alias for train-neural-evolutionary-lod-mimic")
        _add_lod_mimic_train_args(ap_alias, evolutionary_variant=True)
        ap_alias.set_defaults(evolutionary_nlm=True)
    nevo_mixed = sub.add_parser("train-neural-evolutionary-mixed-lod-mimic",
                                help="Train Neural Evolutionary hierarchy + mixed-shape NLM (all nine basic SDF primitive types with non-uniform scale and quaternion rotations in the LOD-0 root, plus all NLM techniques)")
    _add_lod_mimic_train_args(nevo_mixed, evolutionary_variant=True, mixed_variant=True)
    nevo_mixed.set_defaults(evolutionary_nlm=True, evolutionary_mixed_nlm=True)
    for alias in ("neural-evolutionary-mixed-lod-mimic", "train-evolved-mixed-nlm", "evolved-mixed-nlm",
                  "train-nevo-mixed-nlm", "nevo-mixed-nlm"):
        ap_alias = sub.add_parser(alias, help="Alias for train-neural-evolutionary-mixed-lod-mimic")
        _add_lod_mimic_train_args(ap_alias, evolutionary_variant=True, mixed_variant=True)
        ap_alias.set_defaults(evolutionary_nlm=True, evolutionary_mixed_nlm=True)
    nevo_skel = sub.add_parser("train-neural-evolutionary-skeleton-lod-mimic",
                               help="Train Neural Evolutionary hierarchy + rabbit-skeleton NLM (detailed 69-joint/68-bone rabbit skeleton with 19-vertebra spine, ribs, rotated head/arms/legs, 25 shapes placed around bones using all nine basic SDF primitive types with scale/rotation, plus all NLM techniques)")
    _add_lod_mimic_train_args(nevo_skel, evolutionary_variant=True, skeleton_variant=True)
    nevo_skel.set_defaults(evolutionary_nlm=True, evolutionary_skeleton_nlm=True)
    for alias in ("neural-evolutionary-skeleton-lod-mimic", "train-evolved-skeleton-nlm", "evolved-skeleton-nlm",
                  "train-nevo-skeleton-nlm", "nevo-skeleton-nlm", "train-neural-evolutionary-skeleton-nlm",
                  "neural-evolutionary-skeleton-nlm"):
        ap_alias = sub.add_parser(alias, help="Alias for train-neural-evolutionary-skeleton-lod-mimic")
        _add_lod_mimic_train_args(ap_alias, evolutionary_variant=True, skeleton_variant=True)
        ap_alias.set_defaults(evolutionary_nlm=True, evolutionary_skeleton_nlm=True)

    rs = sub.add_parser("resume", help="Resume training from a checkpoint")
    for action in tr._actions:
        if action.dest in ("help", "func"): continue
        rs._add_action(copy.copy(action))
    rs.set_defaults(func=lambda a: _resume_cmd(a, tr))

    ev = sub.add_parser("evaluate", help="Evaluate a model against reference samples or explicit points")
    ev.add_argument("--model", required=True); ev.add_argument("--pareto", default="")
    ev.add_argument("--input", default="rabbit.obj"); ev.add_argument("--samples", type=int, default=300)
    ev.add_argument("--seed", type=int, default=2718); ev.add_argument("--lod", type=int, default=-1)
    ev.add_argument("--terms", type=int, default=2); ev.add_argument("--all-lods", action="store_true")
    ev.add_argument("--points", default=""); ev.add_argument("--output", default=""); ev.add_argument("--json", action="store_true")
    ev.set_defaults(func=cmd_evaluate)

    ins = sub.add_parser("inspect", help="Inspect a neural model JSON/NEVS artifact")
    ins.add_argument("--model", required=True); ins.add_argument("--pareto", default="")
    ins.set_defaults(func=cmd_inspect)

    el = sub.add_parser("export-lod", help="Export independently evaluable LOD variants")
    el.add_argument("--model", required=True); el.add_argument("--pareto", default="")
    el.add_argument("--input", default=""); el.add_argument("--samples", type=int, default=200)
    el.add_argument("--seed", type=int, default=31415); el.add_argument("--output-dir", default="")
    el.add_argument("--json", action="store_true")
    el.set_defaults(func=cmd_export_lod)

    ep = sub.add_parser("export-pareto", help="Re-export Pareto solutions from a checkpoint")
    ep.add_argument("--model-dir", default=""); ep.add_argument("--checkpoint", default=""); ep.add_argument("--output-dir", default="")
    ep.set_defaults(func=cmd_export_pareto)

    bm = sub.add_parser("benchmark", help="Benchmark trainer model CPU evaluation and accuracy")
    bm.add_argument("--model", required=True); bm.add_argument("--pareto", default="")
    bm.add_argument("--input", default="rabbit.obj"); bm.add_argument("--samples", type=int, default=400)
    bm.add_argument("--seed", type=int, default=99); bm.add_argument("--output", default="")
    bm.set_defaults(func=cmd_benchmark)

    ab = sub.add_parser("benchmark-advanced", help="Run comparative advanced trainer benchmarks with medians across seeds")
    ab.add_argument("--output-dir", default=""); ab.add_argument("--shapes", default="torus")
    ab.add_argument("--shape-dir", default=""); ab.add_argument("--seeds", default="11,23")
    ab.add_argument("--experiments", default="")
    ab.add_argument("--population", type=int, default=0); ab.add_argument("--generations", type=int, default=0)
    ab.add_argument("--samples", type=int, default=0); ab.add_argument("--epochs", type=int, default=0)
    ab.add_argument("--max-nodes", type=int, default=0); ab.add_argument("--time-limit", type=float, default=0.0)
    ab.add_argument("--verify-runtime", action="store_true")
    ab.add_argument("--output-json", default=""); ab.add_argument("--output-md", default="")
    ab.add_argument("--json", action="store_true")
    ab.set_defaults(func=cmd_benchmark_advanced)

    vis = sub.add_parser("visualize", help="Launch the standalone training visualization dashboard")
    vis.add_argument("--model-dir", default=""); vis.add_argument("--model", default="")
    vis.add_argument("--host", default="127.0.0.1"); vis.add_argument("--port", type=int, default=8765)
    vis.add_argument("--no-browser", action="store_true")
    vis.add_argument("--input", default="rabbit.obj"); vis.add_argument("--population", type=int, default=8)
    vis.add_argument("--generations", type=int, default=4); vis.add_argument("--samples", type=int, default=500)
    vis.add_argument("--seed", type=int, default=42); vis.add_argument("--time-limit", type=float, default=30.0)
    vis.set_defaults(func=cmd_visualize)
    return p


def _resume_cmd(a, train_parser):
    from .evolution import TrainConfig, train
    ckpt = getattr(a, "checkpoint", "") or a.resume
    if not ckpt or ckpt == "__auto__":
        model_dir = a.output_dir or a.model or "models/rabbit_evolved"
        ckpt = os.path.join(model_dir, "checkpoint.pkl")
    adv = _advanced_train_kwargs(a)
    cfg = TrainConfig(input_path=a.input, output_dir=a.output_dir or a.model or os.path.dirname(os.path.abspath(ckpt)),
                      population=a.population, generations=a.generations, seed=a.seed, samples=a.samples,
                      validation_samples=a.validation_samples, epochs=a.epochs, hidden=a.hidden, device=a.device,
                      max_depth=a.max_depth, max_nodes=a.max_nodes, max_lods=a.max_lods,
                      max_tree_depth=a.max_tree_depth, max_primitives=a.max_primitives,
                      max_dictionary=a.max_dictionary, max_instructions=a.max_instructions,
                      mutation_rate=a.mutation_rate, crossover_rate=a.crossover_rate, elitism=a.elitism,
                      param_steps=a.param_steps, error_target=a.error_target, time_limit=a.time_limit,
                      root_half=a.root_half, quant_bits=a.quant_bits, use_neural=not a.no_neural,
                      use_dictionary=not a.no_dictionary, enable_dictionary_mutations=not a.no_dictionary,
                      enable_refinement=not a.no_refinement, adaptive_probe_budget=a.probe_budget,
                      pareto_selection=a.pareto_selection, resume_checkpoint=ckpt,
                      compute_ablation=not a.no_ablation, verbose=not a.quiet, **adv)
    res = train(cfg)
    print(f"[neural_sdf_trainer] resumed/exported: {res['files']['model_nevs']}")
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "resume", None) == "__auto__":
        if not getattr(args, "output_dir", "") and not getattr(args, "model", ""):
            args.resume = "models/rabbit_evolved/checkpoint.pkl"
        else:
            args.resume = os.path.join(args.output_dir or args.model, "checkpoint.pkl")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
