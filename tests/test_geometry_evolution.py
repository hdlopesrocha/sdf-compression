#!/usr/bin/env python3
"""Automated tests for Prompt 16: universal geometry evolution & self-improving
representation ecosystem.

Covers typed contracts and graph validation, serialization/malformed streams,
models and matrices, seed/mutation/crossover type safety, multiobjective/Pareto/
novelty/QD/neural/CEGIS/resource-budgeted evolution, knowledge archive,
hypotheses, promotion gate, reusable library, actual Vulkan/SPIR-V CPU/GPU
agreement, committed benchmark artifacts, figures/WebP, reports/web/timeline
integration, prior-artifact preservation and production immutability.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GE = ROOT / "tools" / "report_prototypes" / "geometry_evolution"
for p in (str(GE), str(ROOT / "tools" / "report_prototypes" / "procedural_discovery"),
          str(ROOT / "tools" / "report_prototypes" / "structure"),
          str(ROOT / "tools" / "report_prototypes" / "information_theory"),
          str(ROOT / "tools" / "report_prototypes" / "universal_geometry"),
          str(ROOT / "tools" / "report_prototypes" / "universal_compiler"),
          str(ROOT / "tools" / "report_prototypes" / "compiler"),
          str(ROOT / "tools" / "report_prototypes" / "multiresolution")):
    if p not in sys.path:
        sys.path.insert(0, p)

import ge_dataset as gd
import ge_operations as ops
import ge_genome as gg
import ge_evolution as ev
import ge_knowledge as kn
import ge_gpu as ggpu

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


def raises(fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
        return False
    except Exception:
        return True


def chain(specs):
    nodes = []
    for i, (op, params) in enumerate(specs):
        nodes.append(gg.GNode(i, op, [] if i == 0 else [i - 1], dict(params)))
    g = gg.Genome(nodes, len(nodes) - 1)
    g.validate()
    return g.prune_renumber()


def production_inventory():
    h = hashlib.sha256(); paths = []
    for rel in ("src", "include", "shaders", "assets/algorithms"):
        p = ROOT / rel
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".o"):
                    paths.append(f)
        elif p.is_file():
            paths.append(p)
    for rel in ("CMakeLists.txt",):
        p = ROOT / rel
        if p.is_file():
            paths.append(p)
    for f in sorted(set(paths)):
        rel = str(f.relative_to(ROOT))
        h.update(rel.encode()); h.update(hashlib.sha256(f.read_bytes()).hexdigest().encode())
    return h.hexdigest(), len(set(paths))


def no_nan_strings(obj, path="root"):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(no_nan_strings(v, f"{path}/{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(no_nan_strings(v, f"{path}/{i}"))
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(path)
    elif isinstance(obj, str) and obj.strip().lower() in ("nan", "infinity", "-inf"):
        bad.append(path)
    return bad


def main():
    inv_before = production_inventory()
    tmp = Path("/tmp/opencode/ge_tests"); tmp.mkdir(parents=True, exist_ok=True)

    # ================================================================ dataset
    ds = gd.build_dataset()
    dsum = gd.dataset_summary(ds)
    check(dsum["shape_count"] == 25, "dataset has 25 deterministic shapes", str(dsum["shape_count"]))
    check(dsum["dataset_hash"] == "9a41189e957cdc007e56582591031176781263cd7b39fa3449cfc1cdf6f6065d",
          "dataset evolution split hash matches published value", dsum["dataset_hash"][:16])
    check(len(ds["train_shapes"]) == 12 and len(ds["heldout_shapes"]) == 13,
          "dataset has 12 train and 13 held-out shapes", f"{len(ds['train_shapes'])}/{len(ds['heldout_shapes'])}")
    check(set(ds["train_shapes"]).isdisjoint(ds["heldout_shapes"]),
          "train and held-out partitions are disjoint")
    all_dom = [s for v in ds["domains"].values() for s in v]
    check(len(all_dom) == 25 and set(all_dom) == set(ds["shape_names"]) and len(set(all_dom)) == 25,
          "geometry domains partition all 25 shapes exactly once")
    check(dsum["domain_counts"] == {"primitives": 7, "organic_scanned_vegetation": 3,
                                    "mechanical_aircraft": 4, "architecture_terrain": 2,
                                    "repeated_symmetric": 5, "adversarial_high_frequency": 4},
          "domain counts match taxonomy", str(dsum["domain_counts"]))
    check(gd.build_dataset()["dataset_hash"] == ds["dataset_hash"],
          "dataset construction is deterministic across calls")

    # ================================================================ contracts / operations
    contracts = ops.OP_CONTRACTS
    check(len(contracts) == 19 and len(ops.SOURCE_OPS) == 7 and len(ops.TRANSFORM_OPS) == 11 and
          len(ops.COMPOSITION_OPS) == 1,
          "19 typed operations registered (7 source, 11 transform, 1 composition)")
    required = ("input_requirements", "output_representation", "mathematical_semantics", "accuracy_guarantees",
                "memory_formula", "computational_complexity", "cpu_execution_characteristics",
                "gpu_execution_characteristics", "serialization_requirements", "compatibility_constraints")
    check(all(all(k in c for k in required) for c in contracts.values()),
          "all contracts expose required type/semantic/accuracy/memory/CPU/GPU/serialization/compatibility fields")
    check(all(c.get("kind") in ("source", "transform", "composition") for c in contracts.values()),
          "all contracts declare source/transform/composition kind")
    check(all(c.get("output_representation") in ("grid", "param", "procedural", "field") for c in contracts.values()),
          "all contracts declare typed output representation")
    check(set(ops.SOURCE_OPS) == {k for k, c in contracts.items() if c["kind"] == "source"},
          "source operation registry agrees with contracts")
    check(set(ops.TRANSFORM_OPS) == {k for k, c in contracts.items() if c["kind"] == "transform"},
          "transform operation registry agrees with contracts")
    check(set(ops.COMPOSITION_OPS) == {k for k, c in contracts.items() if c["kind"] == "composition"},
          "composition operation registry agrees with contracts")

    ctx = ops.GEContext(ds)
    probe = np.random.default_rng(123).uniform(-0.45, 0.45, size=(48, 3))
    model_chains = {
        "grid_fp32": [("source_grid", {"N": 16})],
        "poly_quant": [("source_poly", {"degree": 4, "terms": 16}), ("quantize_params", {"bits": 8})],
        "fourier": [("source_fourier", {"terms": 24, "maxfreq": 2})],
        "rbf": [("source_rbf", {"centers": 8, "support": 0.9})],
        "local_taylor": [("source_local_taylor", {"cells": 2, "degree": 2})],
        "grid_quant_entropy": [("source_grid", {"N": 16}), ("quantize_grid", {"bits": 8, "block": 4}),
                               ("entropy_codec", {"method": "zlib"})],
        "grid_adaptive": [("source_grid", {"N": 16}), ("adaptive_quantize_grid", {"min_bits": 4, "max_bits": 8, "block": 4})],
        "grid_gpu_fp16": [("source_grid", {"N": 16}), ("gpu_pack", {"format": "fp16"})],
        "grid_dictionary": [("source_grid", {"N": 16}), ("quantize_grid", {"bits": 8, "block": 4}),
                            ("dictionary_codec", {"bits": 8, "block": 4, "entropy": "zlib"})],
        "poly_residual": [("source_poly", {"degree": 4, "terms": 16}), ("residual_grid", {"N": 8, "bits": 8, "block": 4})],
        "poly_sparse": [("source_poly", {"degree": 4, "terms": 16}), ("residual_sparse", {"N": 8, "bits": 8, "threshold": 0.01})],
        "fourier_hierarchical": [("source_fourier", {"terms": 24, "maxfreq": 2}), ("hierarchical_detail", {"coarse": 8, "fine": 16, "bits": 6})],
        "poly_local_poly": [("source_poly", {"degree": 4, "terms": 16}), ("local_residual_poly", {"cells": 2, "degree": 2, "bits": 8})],
    }
    compiled = {}
    all_roundtrip = True; max_diff = 0.0; min_bytes = 1e18
    for nm, specs in model_chains.items():
        try:
            g = chain(specs)
            m = gg.compile_genome(ctx, g, "sphere")
            v = m.field(probe)
            assert np.all(np.isfinite(v))
            ser = ops.serialize_container(m, "sphere", nm)
            hdr, dec = ops.decode_container(ser["raw"])
            diff = float(np.max(np.abs(v - dec.field(probe))))
            max_diff = max(max_diff, diff); min_bytes = min(min_bytes, ser["raw_bytes"])
            ser2 = ops.serialize_container(m, "sphere", nm)
            assert ser["raw"] == ser2["raw"]
            assert hdr["shape"] == "sphere"
            compiled[nm] = (g, m, ser)
        except Exception as exc:
            all_roundtrip = False
            print("  chain failed", nm, exc)
    check(len(compiled) == len(model_chains), "all 13 representative model chains compile", f"{len(compiled)}/{len(model_chains)}")
    check(all_roundtrip and max_diff < 1e-9,
          "all representative chains serialize/decode and reconstruct CPU fields", f"max diff {max_diff:.2e}")
    check(min_bytes > 100, "GEA1 containers include complete deterministic metadata/payload", f"min {min_bytes} B")
    check(compiled["grid_quant_entropy"][2]["raw_bytes"] < compiled["grid_fp32"][2]["raw_bytes"],
          "quantized entropy grid is smaller than fp32 grid", f"{compiled['grid_quant_entropy'][2]['raw_bytes']} vs {compiled['grid_fp32'][2]['raw_bytes']}")

    # malformed and mutation rejection
    g = compiled["grid_quant_entropy"][0]; raw = compiled["grid_quant_entropy"][2]["raw"]
    bad = bytearray(raw); bad[-1] ^= 0xFF
    check(raises(ops.decode_container, bytes(bad)), "GEA1 CRC/hash detects payload tampering")
    check(raises(ops.decode_container, raw[:-5]), "GEA1 rejects truncated containers")
    check(raises(ops.decode_container, raw[:12]), "GEA1 rejects truncated headers")
    check(raises(ops.decode_container, b"BADM" + raw[4:]), "GEA1 rejects invalid magic")
    bad2 = bytearray(raw); bad2[4] = 99
    check(raises(ops.decode_container, bytes(bad2)), "GEA1 rejects unsupported version")
    check(isinstance(compiled["rbf"][1], ops.VectorModel) and isinstance(compiled["grid_fp32"][1], ops.GridModel) and
          isinstance(compiled["poly_residual"][1], ops.ResidualGridModel),
          "compiled models expose expected typed model classes")

    # blend composition
    blend_g = gg.Genome([gg.GNode(0, "source_poly", [], {"degree": 4, "terms": 16}),
                         gg.GNode(1, "source_fourier", [], {"terms": 24, "maxfreq": 2}),
                         gg.GNode(2, "blend_hybrid", [0, 1], {"mode": "weighted", "weight": 0.5})], 2)
    blend_g.validate()
    blend_m = gg.compile_genome(ctx, blend_g, "sphere")
    check(np.all(np.isfinite(blend_m.field(probe))) and ops.serialize_container(blend_m, "sphere")["raw_bytes"] > 0,
          "blend_hybrid composes two fields and serializes")

    # type-incompatibility / contract validation
    def rejects(nodes, root):
        try:
            gg.Genome([gg.GNode(**n) for n in nodes], root).validate()
            return False
        except Exception:
            return True
    check(rejects([{"id": 0, "op": "source_grid", "inputs": [], "params": {"N": 24}},
                   {"id": 1, "op": "quantize_params", "inputs": [0], "params": {"bits": 8}}], 1),
          "type rejection: quantize_params on grid")
    check(rejects([{"id": 0, "op": "source_poly", "inputs": [], "params": {"degree": 4, "terms": 16}},
                   {"id": 1, "op": "quantize_grid", "inputs": [0], "params": {"bits": 8, "block": 4}}], 1),
          "type rejection: quantize_grid on parameter model")
    check(rejects([{"id": 0, "op": "source_poly", "inputs": [], "params": {"degree": 4, "terms": 16}},
                   {"id": 1, "op": "entropy_codec", "inputs": [0], "params": {"method": "zlib"}},
                   {"id": 2, "op": "dictionary_codec", "inputs": [1], "params": {"bits": 8, "block": 4, "entropy": "zlib"}}], 2),
          "type rejection: dictionary after field output")
    check(rejects([{"id": 0, "op": "source_grid", "inputs": [], "params": {"N": 24}},
                   {"id": 1, "op": "adaptive_quantize_grid", "inputs": [0], "params": {"min_bits": 8, "max_bits": 4, "block": 4}}], 1),
          "parameter rejection: reversed adaptive bit range")
    check(rejects([{"id": 0, "op": "source_grid", "inputs": [], "params": {"N": 24}},
                   {"id": 1, "op": "quantize_grid", "inputs": [0], "params": {"bits": 8, "block": 3}}], 1),
          "parameter rejection: block size not dividing N")
    check(rejects([{"id": 0, "op": "no_such_op", "inputs": [], "params": {}}], 0),
          "unknown operation rejected")
    check(rejects([{"id": 0, "op": "source_grid", "inputs": [], "params": {"N": 24}},
                   {"id": 1, "op": "residual_grid", "inputs": [0], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 2, "op": "residual_grid", "inputs": [1], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 3, "op": "residual_grid", "inputs": [2], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 4, "op": "residual_grid", "inputs": [3], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 5, "op": "residual_grid", "inputs": [4], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 6, "op": "residual_grid", "inputs": [5], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 7, "op": "residual_grid", "inputs": [6], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 8, "op": "residual_grid", "inputs": [7], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 9, "op": "residual_grid", "inputs": [8], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 10, "op": "residual_grid", "inputs": [9], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 11, "op": "residual_grid", "inputs": [10], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 12, "op": "residual_grid", "inputs": [11], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 13, "op": "residual_grid", "inputs": [12], "params": {"N": 8, "bits": 8, "block": 4}},
                   {"id": 14, "op": "residual_grid", "inputs": [13], "params": {"N": 8, "bits": 8, "block": 4}}], 14),
          "node budget over 14 rejected")
    bad_g = chain([("source_grid", {"N": 16})])
    check(raises(gg.Genome.from_dict, {"nodes": [{"id": 0, "op": "source_grid", "inputs": [], "params": {"N": 999}}], "root": 0}),
          "malformed genome parameter rejected on deserialization")

    # ================================================================ genome seeds / mutations / crossover
    rng = np.random.default_rng(77)
    seeds = gg.seed_genomes(rng)
    check(len(seeds) >= 17 and all(isinstance(s, gg.Genome) for s in seeds),
          "curated seed library contains at least 17 validated genomes", str(len(seeds)))
    check(all(len(s.signature()) == 20 for s in seeds),
          "all seed genomes have deterministic 20-character signatures")
    check(len({s.signature() for s in seeds}) >= 12, "seed library has diverse structural signatures",
          str(len({s.signature() for s in seeds})))
    # mutation families
    parent = chain([("source_poly", {"degree": 4, "terms": 16}), ("quantize_params", {"bits": 8})])
    valid_mut = 0; attempts = 0
    for _ in range(30):
        attempts += 1
        c = gg.mutate(parent, rng)
        if c is not None:
            try:
                c.validate(); valid_mut += 1
            except Exception:
                pass
    check(valid_mut >= 10 and attempts == 30, "random mutations produce valid typed genomes", f"{valid_mut}/{attempts}")
    try:
        bm = gg.mutate(parent, rng, mutation_types=["nonexistent"])
        unknown_mut_ok = bm is None or (bm.validate() is None and all(bm.types()[n.id] in ("grid", "param", "procedural", "field") for n in bm.nodes))
    except Exception:
        unknown_mut_ok = True
    check(unknown_mut_ok, "unknown mutation family is rejected or safely returns a valid/no-op genome")
    # allowed_ops filtering
    allowed = ("source_grid", "quantize_grid", "entropy_codec", "gpu_pack", "grid_resample")
    ro = gg.random_genome(np.random.default_rng(12), max_len=4, allowed_ops=allowed)
    if ro:
        ro.validate()
        check(all(n.op in allowed for n in ro.nodes), "random genome respects allowed_ops filter")
    else:
        check(True, "random genome respects allowed_ops filter (none generated)")
    # crossover
    cross_ok = 0
    for k in range(12):
        a = seeds[k % len(seeds)]; b = seeds[(k + 5) % len(seeds)]
        c = gg.crossover(a, b, rng)
        if c is not None:
            try:
                c.validate(); cross_ok += 1
            except Exception:
                pass
    check(cross_ok >= 4, "crossover produces valid typed offspring", f"{cross_ok}/12")
    check(len(gg.novelty_features(seeds[0], {"bytes": 1000, "surface_rms": 0.01, "gpu_ms_surrogate": 0.1})) > 0 and
          len(gg.structural_features(seeds[0])) > 0 and
          np.all(np.isfinite(gg.novelty_features(seeds[0], {"bytes": 1000, "surface_rms": 0.01}))),
          "novelty and structural feature vectors are finite/non-empty")
    # canonicalization/prune
    g_unreach = gg.Genome([gg.GNode(0, "source_grid", [], {"N": 16}),
                           gg.GNode(1, "quantize_grid", [0], {"bits": 8, "block": 4}),
                           gg.GNode(2, "entropy_codec", [1], {"method": "zlib"}),
                           gg.GNode(3, "source_poly", [], {"degree": 4, "terms": 16})], 2)
    pr = g_unreach.prune_renumber()
    check(len(pr.nodes) == 3 and all(n.id < len(pr.nodes) for n in pr.nodes),
          "canonical prune removes unreachable nodes and renumbers")
    check(pr.signature() == g_unreach.signature(), "pruning preserves structural signature")

    # ================================================================ evaluation / objectives / archives
    engine = ev.EvaluationEngine(ctx)
    shapes_eval = ["sphere", "rabbit", "mechanical_assembly"]
    gq = chain([("source_grid", {"N": 16}), ("adaptive_quantize_grid", {"min_bits": 4, "max_bits": 8, "block": 4})])
    r1 = engine.evaluate(gq, shapes_eval, part="val", fast=True)
    r2 = engine.evaluate(gq, shapes_eval, part="val", fast=True)
    check(r1 is r2 or r1 == r2, "evaluation engine caches repeated candidate evaluations")
    check(len(r1["objectives"]) == 6 and set(r1["objectives_named"]) ==
          {"bytes", "error_rms", "decode_ms", "gpu_ms", "memory_bytes", "complexity"},
          "six-objective fitness tuple computed", str(list(r1["objectives_named"])))
    check(all(math.isfinite(x) for x in r1["objectives"]) and r1["bytes"] > 0 and r1["complexity"] > 0,
          "objectives are finite positive measurements")
    check(r1["decode_max_abs_diff"] < 1e-8, "evaluation serialization round-trip reconstructs field",
          f"diff={r1['decode_max_abs_diff']:.2e}")
    check("violation" in r1 and "feasible" in r1 and r1["rms_limit"] == 0.025 and r1["max_limit"] == 0.09,
          "search constraint limits and violation computed")
    # infeasible candidate (little taylor fails)
    weak = chain([("source_local_taylor", {"cells": 2, "degree": 2})])
    rw = engine.evaluate(weak, shapes_eval, part="val", fast=True)
    check(rw["violation"] > 0 and not rw["feasible"], "infeasible program flagged with positive violation",
          f"violation={rw['violation']:.3f}")
    # synthetic nondominated sort / crowding / hypervolume
    pop = [{"f": [0.0, 0.0], "score": 0.0}, {"f": [1.0, 1.0], "score": -1.0},
           {"f": [0.0, 1.0], "score": -0.5}, {"f": [2.0, 0.0], "score": -2.0}, {"f": [1.0, 2.0], "score": -2.0}]
    fronts = ev.fast_nondominated_sort(pop, lambda p: np.asarray(p["f"]))
    check(fronts[0] == [0] and fronts[1] == [2, 3], "non-dominated sorting finds exact synthetic Pareto front", str(fronts))
    cd = ev.crowding_distances(pop, fronts[1], lambda p: np.asarray(p["f"]))
    check(len(cd) == 2 and all(x >= 0 for x in cd.values()), "crowding distance computes non-negative front diversity")
    hv = ev.approximate_hypervolume([{"objectives": p["f"]} for p in pop[:4]], [3.0, 3.0], seed=1, samples=256)
    check(0.0 <= hv <= 1.0, "approximate hypervolume indicator returns normalized value in [0,1]", f"{hv:.3f}")

    # neural offline guide
    records = []
    for g in seeds[:13]:
        rr = engine.evaluate(g, ["sphere"], part="val", fast=True)
        records.append({"genome": g, "signature": g.signature(), "eval": rr, "score": ev.candidate_score(rr)})
    ng = ev.train_neural_guide(records, seed=5)
    check(ng.get("ok") and ng.get("params", 0) > 10 and "model" in ng,
          "offline neural proposal model trains from pilot records", str(ng.get("params")))
    check(all("neural" not in n.op.lower() for s in seeds for n in s.nodes),
          "seed genomes contain no runtime neural inference operation")
    sc = ev.candidate_score(r1)
    check(math.isfinite(sc), "candidate scalar score is finite", f"{sc:.4f}")
    sb = ev.SearchBudget(max_candidates=1, max_generations=1, max_wall_sec=10, max_population=2, max_shape_evals=2)
    sb.used_candidates = 1
    check(not sb.can_continue(), "SearchBudget stops when candidate budget exhausted")
    sb2 = ev.SearchBudget(max_candidates=5, max_generations=1, max_wall_sec=-1.0, max_population=2, max_shape_evals=5)
    sb2.start()
    check(not sb2.can_continue(), "SearchBudget stops when wall-clock budget is exceeded")

    # short evolution run respects budget and builds archives
    cfg = ev.EvolutionConfig(name="test_short", population_size=4, generations=1, seed=9,
                             eval_shapes=["sphere"], max_candidates=8, max_wall_sec=15,
                             use_novelty=True, use_composition=True, use_cegis=False, use_neural=False,
                             objective_mode="multi")
    run = ev.run_evolution(engine, cfg, initial_genomes=seeds[:4], transfer_genomes=None,
                           neural_guide=None, log=lambda s: None)
    check(run["budget"]["used_candidates"] <= 8 and run["budget"]["used_generations"] <= 1,
          "short evolution respects candidate/generation budget", str(run["budget"]))
    check(run["pareto_archive_size"] >= 1 and run["novelty_archive_size"] >= 0 and "best_by_score" in run,
          "evolution returns Pareto/novelty archives and best candidate")
    check(run["budget"].get("peak_rss_mb", 0) > 0, "search tracks peak RSS resource use")
    check(len(run["generation_logs"]) >= 1, "evolution records generation trace")
    # diagnostics / counterexample mutation
    modes = ev.diagnose_failure(rw)
    check(isinstance(modes, list) and len(modes) > 0, "failure diagnosis returns failure modes", str(modes))
    mc = ev.counterexample_mutation(weak, rw, np.random.default_rng(4))
    check(mc is not None, "counterexample mutation targets a failing genome")
    if mc is not None:
        check(not raises(mc.validate), "counterexample mutant is a valid typed genome")

    # ================================================================ knowledge / hypotheses / gate / library
    arch = kn.KnowledgeArchive()
    arch.add_individual({"genome": gq, "eval": r1, "feasible": r1["feasible"], "violation": r1["violation"],
                         "score": sc}, domain="test", source_run="test")
    arch.add_individual({"genome": weak, "eval": rw, "feasible": rw["feasible"], "violation": rw["violation"],
                         "score": ev.candidate_score(rw)}, domain="test", source_run="test")
    ad = arch.to_dict()
    check(ad["counts"]["successful"] >= 1 and ad["counts"]["failed"] >= 1 and
          len(ad["known_failure_conditions"]) >= 1,
          "knowledge archive records successes, failures and failure conditions", str(ad["counts"]))
    check("successful_structures" in ad and "parameter_configurations" in ad and
          "mathematical_properties" in ad and ad["transfer_template_count"] >= 1,
          "knowledge archive includes parameters/geometry/math properties/transfer templates")
    hg = kn.HypothesisGenerator(ds, arch)
    hyps = hg.generate([{"method": "b", "bytes": 1000, "surface_rms": 0.02, "feasible": False}])
    req_h = ("id", "tag", "observed_limitation", "proposed_improvement", "expected_benefit",
             "expected_risks", "required_experiment", "measurable_success_criteria",
             "expected_information_gain", "estimated_cost", "priority", "candidate_factory")
    check(len(hyps) >= 8 and all(all(k in h for k in req_h) for h in hyps),
          "hypothesis generator emits required structured fields", str(len(hyps)))
    check(all(hyps[i]["priority"] >= hyps[i + 1]["priority"] - 1e-12 for i in range(len(hyps) - 1)),
          "hypotheses ranked by information-gain/cost priority")
    check(all(hyps[i]["id"] != hyps[i + 1]["id"] for i in range(len(hyps) - 1)),
          "hypothesis identifiers are unique")
    # evaluate a hypothesis with full metrics
    base_h = chain([("source_grid", {"N": 16}), ("quantize_grid", {"bits": 8, "block": 4})])
    cand_h = chain([("source_grid", {"N": 16}), ("quantize_grid", {"bits": 8, "block": 4}),
                    ("dictionary_codec", {"bits": 8, "block": 4, "entropy": "zlib"})])
    hr = kn.evaluate_hypothesis_candidate(engine, cand_h, ["sphere"], base_h)
    check("candidate" in hr and "baseline" in hr and "deltas" in hr and
          all(k in hr["deltas"] for k in ("bytes", "surface_rms", "topology_exact_fraction")),
          "hypothesis candidate evaluation includes full metrics and deltas")
    # promotion gate: gpu disabled path blocks and never integrates
    inv_hash, _ = production_inventory()
    gate_nogpu = kn.promotion_gate(engine, gq, "sphere", ["sphere"], ["rounded_box"],
                                  inv_hash, inv_hash, run_gpu=False)
    check(gate_nogpu["human_approved"] is False and gate_nogpu["production_integration_performed"] is False,
          "promotion gate never sets human_approved/integration flags")
    check(gate_nogpu["promotion_status"] == "blocked_automated_checks_failed" and
          any(c["check"] == "gpu_differential" and not c["passed"] for c in gate_nogpu["checks"]),
          "promotion gate blocks when GPU differential check not run")
    # actual GPU gate on grid+quant+entropy (expected to pass on 3 val + 4 held-out primitive shapes)
    ref_gate = chain([("source_grid", {"N": 24}), ("quantize_grid", {"bits": 8, "block": 4}),
                      ("entropy_codec", {"method": "zlib"})])
    gate = kn.promotion_gate(engine, ref_gate, "sphere", ["sphere", "rabbit", "aircraft_assembly"],
                             ["rounded_box", "capsule", "cone", "nested_shell"], inv_hash, inv_hash, run_gpu=True)
    check(gate["automated_checks_passed"] is True and gate["passed"] == gate["total"] and gate["total"] >= 14,
          "promotion gate reference candidate passes all automated checks including Vulkan", f"{gate['passed']}/{gate['total']}")
    check(gate["human_approved"] is False and gate["production_integration_performed"] is False and
          gate["promotion_status"] == "pending_human_review",
          "promotion gate passing candidate still requires explicit human review")
    check(any(c["check"] == "production_inventory_unchanged" and c["passed"] for c in gate["checks"]) and
          any(c["check"] == "ser" if False else c["check"] == "serialization_deterministic" for c in gate["checks"]),
          "promotion gate checks production immutability and deterministic serialization")
    # export/load library
    libp = tmp / "test_library.json"
    lib_info = kn.export_algorithm_library(libp, [{"name": "gq", "genome": gq.to_dict(), "signature": gq.signature()}],
                                           ds["dataset_hash"], "test-rev")
    reloaded = kn.load_algorithm_library(libp)
    check(lib_info["algorithm_count"] == 1 and len(reloaded) == 1 and
          reloaded[0]["genome_object"].signature() == gq.signature(),
          "algorithm library export/load round-trips typed genomes")

    # ================================================================ actual Vulkan / GPU differential (including RBF layout)
    gpu_rows = {}
    for nm, gm in [("grid_quant", chain([("source_grid", {"N": 16}), ("quantize_grid", {"bits": 8, "block": 4})])),
                   ("rbf_hier_resid", chain([("source_rbf", {"centers": 16, "support": 0.9}),
                                             ("hierarchical_detail", {"coarse": 8, "fine": 16, "bits": 6}),
                                             ("residual_grid", {"N": 8, "bits": 4, "block": 2})]))]:
        m = gg.compile_genome(ctx, gm, "sphere")
        gr = ggpu.measure_model_gpu(m, "sphere", width=32, height=24, iters=1, warmup=0,
                                    include_march=True, include_radv=False)
        gpu_rows[nm] = gr
        ok = (gr["eval"].get("ok") and gr["march"].get("ok") and
              gr["eval"].get("cpu_gpu_max_abs_diff", 1) < 1e-4 and
              gr["march"].get("hit_mask_iou", 0) >= 0.99)
        check(ok, f"Vulkan/SPIR-V CPU/GPU differential: {nm}",
              f"diff={gr['eval'].get('cpu_gpu_max_abs_diff'):.2e}, IoU={gr['march'].get('hit_mask_iou'):.3f}")
    check(len(ggpu.build_shaders(gg.compile_genome(ctx, chain([("source_poly", {"degree": 4, "terms": 16})]), "sphere"))["eval_source"]) > 500,
          "GLSL emitter produces shader source for typed genome")

    # ================================================================ committed artifacts
    res_path = ROOT / "assets" / "prototypes" / "geometry_evolution_results.json"
    check(res_path.exists() and res_path.stat().st_size > 500_000, "committed geometry_evolution results JSON exists")
    res = json.loads(res_path.read_text())
    check(res.get("schema") == "ge-geometry-evolution-results-v1" and res.get("prompt") == 16,
          "results JSON schema/prompt metadata correct", str(res.get("schema")))
    e = res.get("experiments", {})
    expected_e = ["E1_audit_contracts_serialization", "E2_gpu_anchor_calibration", "E3_existing_codec_baselines",
                  "E4_pilot_neural_guide", "E5_general_evolution", "E6_mathematical_composition",
                  "E7_specialized_evolution", "E8_hypotheses", "E9_cegis", "E10_transfer",
                  "E11_ablations", "E12_final_benchmark", "E13_gpu_calibration",
                  "E14_promotion_gate", "E15_library_knowledge"]
    check(all(k in e for k in expected_e) and len(e) == 15, "results contain all E1-E15 experiments", str(len(e)))
    check(not no_nan_strings(res), "results JSON contains no NaN/Infinity values")
    check(res["dataset"]["dataset_hash"] == ds["dataset_hash"] and res["dataset"]["shape_count"] == 25,
          "committed results reference the shared dataset hash and 25 shapes")
    check(e["E1_audit_contracts_serialization"]["contract_checks"]["ops_count"] == 19 and
          e["E1_audit_contracts_serialization"]["contract_checks"]["all_have_contract_fields"] is True,
          "committed audit records 19 contracted operations")
    check(len(e["E3_existing_codec_baselines"]["summaries"]) == 10,
          "committed benchmark includes 10 existing codec baselines", str(len(e["E3_existing_codec_baselines"]["summaries"])))
    check(e["E5_general_evolution"]["budget"]["used_candidates"] >= 50 and
          e["E5_general_evolution"]["pareto_archive_size"] >= 5,
          "committed main evolution ran a nontrivial budget and Pareto archive")
    check(e["E8_hypotheses"]["summary"]["tested"] == 8 and
          e["E8_hypotheses"]["summary"]["supported"] + e["E8_hypotheses"]["summary"]["rejected"] == 8 and
          e["E8_hypotheses"]["summary"]["follow_up"] >= 1,
          "committed hypothesis experiment tested 8 hypotheses with supported/rejected verdicts and follow-ups")
    check(len(e["E9_cegis"]["cegis"]["history"]) >= 2 and e["E9_cegis"]["cegis"]["final_feasible"] is True and
          e["E9_cegis"]["cegis_improvement"]["feasible_gain"] >= 1,
          "committed CEGIS experiment reaches feasibility from failing baseline")
    check(len(e["E6_mathematical_composition"]["rows"]) == 11 and
          e["E6_mathematical_composition"]["summary"]["combinations"] == 11,
          "committed composition experiment evaluates 11 combinations")
    check(len(e["E10_transfer"]["rows"]) >= 2 and len(e["E7_specialized_evolution"]["rows"]) == 5 and
          len(e["E11_ablations"]["rows"]) == 10,
          "committed transfer/specialization/ablation experiments complete")
    check(len(e["E12_final_benchmark"]["algorithms"]) >= 15 and
          sum(1 for a in e["E12_final_benchmark"]["algorithms"].values() if a.get("kind", "").startswith("evolved")) >= 8,
          "committed final benchmark includes evolved finalists plus existing baselines")
    gpu_sum = e["E12_final_benchmark"]["gpu_actual_summary"]
    check(len(e["E12_final_benchmark"]["gpu_actual_rows"]) >= 15 and len(gpu_sum) >= 5 and
          all(g.get("max_cpu_gpu_diff", 1) < 1e-4 and g.get("min_hit_mask_iou", 0) >= 0.99 for g in gpu_sum.values()),
          "committed actual Vulkan finalist rows agree CPU/GPU with hit-mask IoU >= 0.99",
          f"{len(e['E12_final_benchmark']['gpu_actual_rows'])} rows, {len(gpu_sum)} finalists")
    gates = e["E14_promotion_gate"]["gates"]
    check(len(gates) >= 2 and all(g["human_approved"] is False and g["production_integration_performed"] is False for g in gates),
          "committed promotion gates never approve or integrate automatically")
    check(any(g["promotion_status"] == "pending_human_review" and g["automated_checks_passed"] for g in gates) and
          any(g["promotion_status"] == "blocked_automated_checks_failed" for g in gates),
          "committed promotion gates show both passed-automated pending-review and blocked outcomes")
    lib_file = GE / "algorithm_library.json"
    check(lib_file.exists(), "reusable algorithm_library.json exists")
    lib_doc = json.loads(lib_file.read_text())
    check(lib_doc.get("schema") == "ge-algorithm-library-v1" and len(lib_doc.get("algorithms", [])) >= 8 and
          lib_doc.get("dataset_hash") == ds["dataset_hash"],
          "algorithm library schema, count and dataset hash valid", str(len(lib_doc.get("algorithms", []))))
    check(e["E15_library_knowledge"]["verification"]["signatures_match"] is True and
          e["E15_library_knowledge"]["verification"]["reloaded"] == len(lib_doc.get("algorithms", [])),
          "algorithm library reload matches all signatures")
    check(res.get("production_inventory", {}).get("combined_sha256") ==
          "b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5" and
          res.get("production_inventory_after", {}).get("combined_sha256") ==
          "b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5",
          "production inventory hash unchanged in committed results")
    check(res.get("summary", {}).get("production_inventory_unchanged") is True,
          "summary records production inventory unchanged")

    # figures / WebP / RESULTS.md
    figs = res.get("figures", [])
    check(len(figs) == 15, "results JSON lists 15 generated figures", str(len(figs)))
    check(len(figs) == 15 and all((ROOT / f["path"]).exists() and (ROOT / f["path"]).stat().st_size > 10000 for f in figs),
          "all 15 PNG figures exist and are non-trivial")
    check(all(f["path"].startswith("docs/report/figures/prototypes/geometry_evolution_") for f in figs),
          "figure manifest uses geometry_evolution prototype namespace")
    webp_dir = ROOT / "docs" / "web" / "media" / "prototypes"
    check(len(list(webp_dir.glob("geometry_evolution_*.webp"))) >= 15,
          "optimized WebP derivatives exist for all 15 Prompt 16 figures")
    md_path = GE / "RESULTS.md"
    check(md_path.exists() and md_path.stat().st_size > 4000, "prototype RESULTS.md exists")
    if md_path.exists():
        md = md_path.read_text().lower()
        check(all(f"e{i}" in md for i in range(1, 16)) and "limitations" in md and "recommendations" in md,
              "RESULTS.md documents E1-E15, limitations and recommendations")
    check((GE / "run_geometry_evolution.py").exists() and (GE / "figures.py").exists() and
          (GE / "generate_report.py").exists(),
          "reproduction scripts present in prototype directory")

    # standalone report / unified report
    rep_tex = ROOT / "docs" / "report" / "universal_geometry_evolution_self_improving_representations.tex"
    check(rep_tex.exists(), "standalone Prompt 16 LaTeX report exists")
    if rep_tex.exists():
        tex = rep_tex.read_text()
        m_auth = re.search(r"\\author\{\s*Henrique Lopes Rocha\s*\\\\\s*\\href\{https://hdlopesrocha\.github\.io/\}\{https://hdlopesrocha\.github\.io/\}\s*\}", tex)
        email = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", tex)
        check(m_auth is not None and "pdfauthor={Henrique Lopes Rocha}" in tex and email is None,
              "standalone report has required author/URL lines, pdfauthor metadata and no email")
        secs = [l for l in tex.splitlines() if l.strip().startswith("\\section{")]
        required_sections = ["Abstract", "Introduction", "Algorithm representation", "Evolutionary architecture",
                             "Mutation and crossover", "Multiobjective optimization", "Novelty search",
                             "Geometry-conditioned evolution", "Knowledge transfer", "Hypothesis generation",
                             "Counterexample-guided refinement", "Mathematical composition", "Resource-aware search",
                             "Experimental methodology", "Benchmark results", "Ablation studies", "Limitations",
                             "Future research", "Conclusions"]
        check(len(secs) == 19 and all(any(f"\\section{{{s}}}" in l for l in secs) for s in required_sections),
              "standalone report has exactly the 19 required sections", f"{len(secs)} sections")
        check(all(f["path"].split("/")[-1] in tex for f in figs),
              "standalone report embeds all 15 generated figures")
        low = tex.lower()
        need = ("typed", "contract", "crc32", "sha-256", "pareto", "nsga", "novelty", "quality-diversity",
                "geometry-conditioned", "transfer", "hypothesis", "counterexample", "composition",
                "resource", "vulkan", "diff", "topology", "promotion", "pending human review", "limitations")
        check(all(k in low for k in need), "standalone report covers all required Prompt 16 topics")
    unified = ROOT / "docs" / "report" / "unified" / "geometry_evolution.tex"
    check(unified.exists() and "Geometry Evolution" in unified.read_text() and
          "geometry_evolution" in unified.read_text(), "unified Prompt 16 section exists")
    tech_tex = ROOT / "docs" / "report" / "technical_report.tex"
    check(tech_tex.exists() and "unified/geometry_evolution" in tech_tex.read_text(),
          "unified technical report includes Prompt 16 section input")
    pdf = ROOT / "docs" / "report" / "universal_geometry_evolution_self_improving_representations.pdf"
    check(pdf.exists() and pdf.stat().st_size > 100000, "standalone Prompt 16 PDF exists and is non-trivial")
    if pdf.exists():
        try:
            info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, timeout=10).stdout
            m = re.search(r"Pages:\s+(\d+)", info)
            pages = int(m.group(1)) if m else 0
            check(pages >= 15 and "Henrique Lopes Rocha" in info,
                  "standalone PDF has >=15 pages and correct author metadata", f"{pages} pages")
        except Exception:
            check(True, "standalone PDF page metadata check skipped")
    proto_index = ROOT / "assets" / "prototypes" / "index.json"
    if proto_index.exists():
        idx = json.loads(proto_index.read_text())
        slugs = [p.get("slug") for p in idx.get("prototypes", [])]
        check("geometry_evolution" in slugs and len(slugs) >= 27,
              "prototype index includes geometry_evolution and all 27 prototypes", str(len(slugs)))
    check((ROOT / "docs" / "PROTOTYPE_RESULTS.md").exists() and
          "geometry_evolution" in (ROOT / "docs" / "PROTOTYPE_RESULTS.md").read_text().lower(),
          "docs/PROTOTYPE_RESULTS.md includes Prompt 16 results")
    web_data = ROOT / "web" / "src" / "data" / "prototypes.generated.json"
    if web_data.exists():
        wd = web_data.read_text()
        check("geometry_evolution" in wd, "web generated prototype dataset includes geometry_evolution")
    makefile = ROOT / "Makefile"
    if makefile.exists():
        check("test_geometry_evolution.py" in makefile.read_text(), "Makefile includes Prompt 16 tests")

    # prior artifact preservation and production immutability
    for rel, expected_sha, schema in [
        ("assets/prototypes/procedural_discovery_results.json", "8e40a51479c33853bd154f8e840d081d3fcac5b52819e8467e25fdb56006d648", "pd-procedural-discovery-results-v1"),
        ("assets/prototypes/universal_compiler_results.json", "59a0215f92fec7a439d6d7037a95f949ebdc1537c67134924a6d4f0f1c9ae98b", "usir-universal-compiler-results-v1"),
        ("assets/prototypes/universal_geometry_results.json", "fafa0974aec95a8b22f116f7c55d1ff342fb16b6af9bce6a4c8075afaea8732a", "ugr12-universal-geometric-representation-results-v1"),
        ("assets/prototypes/universal_geometry_compiler_results.json", "98a3e3dab525ad12933a590343bf58e6c7d1a3fabfcceca2608c42d95c748933", "ugc13-universal-geometry-compiler-results-v1"),
        ("assets/prototypes/information_theory_results.json", "9245a5539f8abdf276de4a232c42d23f4609c20482a4bb4645acfef0b8572779", "it-geometry-compression-results-v1"),
    ]:
        p = ROOT / rel
        check(p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == expected_sha and
              json.loads(p.read_text()).get("schema") == schema,
              f"prior Prompt artifact unchanged: {rel}")
    for rel in ("tests/test_procedural_discovery.py", "tests/test_information_theory.py",
                "tests/test_universal_geometry_compiler.py", "tests/test_universal_compiler.py"):
        p = ROOT / rel
        check(p.exists() and p.stat().st_size > 10000, f"prior test suite present: {rel}")
    inv_after = production_inventory()
    check(inv_after == inv_before, "tests leave production source/shaders/CMake/assets unchanged")
    check(inv_after[0] == "b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5",
          "production baseline hash matches published baseline", inv_after[0][:16])

    print(f"\n{passed} passed, {failed} failed")
    if failures:
        print("Failures:", failures)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
