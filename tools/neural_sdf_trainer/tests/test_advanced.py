"""Comprehensive tests for advanced hybrid evolutionary optimization components."""
import json
import math
import os
import pickle
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if os.path.join(ROOT, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tools"))

from neural_sdf_trainer.model import (
    SDFModel, ExprTree, NodeRecord, PrimitiveNode, DictRefNode, PolyNode, OperatorNode,
    OP_UNION, OP_INTERSECT, OP_SUBTRACT, OP_ADD, OP_SMOOTH_UNION,
    primitive_sdf_local, quat_matrix,
)
from neural_sdf_trainer.mesh import (
    load_obj, TriangleBVH, generate_dataset, save_dataset, load_dataset,
)
from neural_sdf_trainer.evolution import (
    TrainConfig, Individual, _prepare_individual, model_stats, evaluate_metrics,
    build_neural_proposals, _finalize_lods_and_bounds, assign_ranks, weighted_fitness,
    apply_mutation_arm, mutate_individual_policy, mutation_simplify,
)
from neural_sdf_trainer.neural import NumpyMLP, NeuralSDFField, PrimitiveTypeClassifier, train_neural_field, featurize
from neural_sdf_trainer.advanced.config import ADVANCED_DEFAULTS, PRESETS, validate_config
from neural_sdf_trainer.advanced.optimizers import (
    CMAESOptimizer, DifferentialEvolutionOptimizer, AdamContinuousOptimizer, LBFGSOptimizer,
    TreeParameterCodec, optimize_individual_parameters, _quat_from_rotvec,
)
from neural_sdf_trainer.advanced.nsga3 import (
    das_dennis_reference_points, normalize_nsga3, associate_to_reference_points,
    assign_nsga3, nsga3_survivor_selection,
)
from neural_sdf_trainer.advanced.moead import (
    generate_weight_vectors, decompose_objective, MOEADState,
)
from neural_sdf_trainer.advanced.pareto import ParetoArchive, dominates, hypervolume_2d
from neural_sdf_trainer.advanced.map_elites import MapElitesArchive, behavior_features
from neural_sdf_trainer.advanced.novelty import NoveltySearch, structural_distance
from neural_sdf_trainer.advanced.islands import IslandModel
from neural_sdf_trainer.advanced.mutation import (
    MutationBandit, MUTATION_ARMS, compute_mutation_reward, mutation_context,
)
from neural_sdf_trainer.advanced.simplification import simplify_tree, simplify_individual
from neural_sdf_trainer.advanced.neural_architectures import (
    NumpySIREN, HashMLP, NeuralEnsemble, train_advanced_neural_field,
)
from neural_sdf_trainer.advanced.evaluation import (
    exact_model_sizes, quantized_copy, MultiFidelityEvaluator, subset_dataset, candidate_eval_key,
)
from neural_sdf_trainer.advanced.lod import evaluate_lods
from neural_sdf_trainer.advanced.topology import (
    occupancy_grid, topology_from_occupancy, topology_diagnostics, reference_occupancy_grid,
)
from neural_sdf_trainer.advanced.active_learning import ActiveLearner, dataset_content_hash
from neural_sdf_trainer.advanced.checkpoint import (
    CHECKPOINT_VERSION, CHECKPOINT_MAGIC, save_checkpoint, load_checkpoint,
)
from neural_sdf_trainer.advanced.synthetic import make_synthetic_shapes
from neural_sdf_trainer.advanced.benchmark import summarize_results, write_benchmark_report, _extract_run_record


def _write_cube_obj(path):
    verts = [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
             (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]
    faces = [(1, 2, 3, 4), (5, 8, 7, 6), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 8, 4), (4, 8, 5, 1)]
    with open(path, "w") as f:
        for v in verts:
            f.write("v %f %f %f\n" % v)
        for a, b, c, d in faces:
            f.write(f"f {a} {b} {c}\n")
            f.write(f"f {a} {c} {d}\n")


def _sphere_tree(radius=0.35, center=(0.0, 0.0, 0.0), typ=0, shape=None):
    shape = np.zeros(8) if shape is None else np.asarray(shape, dtype=np.float64)
    if shape.sum() == 0:
        shape[0] = radius
    return ExprTree(PrimitiveNode(typ, np.asarray(center, dtype=np.float64),
                                  np.array([0.0, 0.0, 0.0, 1.0]), np.ones(3), shape,
                                  1.0, 0.0, 0, np.zeros(4)))


def _dummy_ind(uid, obj_raw, metrics=None, tree=None):
    ind = Individual(tree=(tree or _sphere_tree()).copy(), nodes=[], uid=uid)
    ind.objectives_raw = np.asarray(obj_raw, dtype=np.float64)
    # Normalize positive raw objectives by simple scaling for tests.
    ind.objectives = np.asarray([math.log1p(max(0.0, float(x))) for x in obj_raw], dtype=np.float64)
    ind.metrics = dict(metrics or {
        "sdf_rms": float(obj_raw[0]), "surface_max": float(obj_raw[1]), "normal_mean_deg": float(obj_raw[2]) * 45.0,
        "primitives": int(obj_raw[3]) if len(obj_raw) > 3 else 1,
        "complexity": float(obj_raw[4]) if len(obj_raw) > 4 else 1.0,
        "dictionary_entries": int(obj_raw[5]) if len(obj_raw) > 5 else 0,
        "serialized_bytes": int(obj_raw[6]) if len(obj_raw) > 6 else 500,
        "gpu_eval_cost": float(obj_raw[7]) if len(obj_raw) > 7 else 2.0,
        "memory_bytes": int(obj_raw[8]) if len(obj_raw) > 8 else 500,
        "instructions": 3, "nodes": 1,
    })
    ind.scalar_fitness = weighted_fitness(ind, TrainConfig())
    return ind


class AdvancedOptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="nevs_adv_")
        cls.obj = os.path.join(cls.tmp, "cube.obj")
        _write_cube_obj(cls.obj)
        cls.mesh = load_obj(cls.obj)
        cls.bvh = TriangleBVH(cls.mesh)
        cls.dataset = generate_dataset(cls.mesh, cls.bvh, samples=96, seed=5, root_half=0.62)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_cmaes_de_lbfgs_adam_convergence_and_stability(self):
        bounds = np.tile([-5.0, 5.0], (3, 1))
        target = np.array([0.7, -0.4, 1.1])
        def quadratic(x):
            return float(np.sum((x - target) ** 2))
        x0 = np.array([-1.0, 1.5, 0.2])
        res_cma = CMAESOptimizer(population=12, sigma=0.4, seed=1).optimize(
            quadratic, x0, bounds, max_evals=260, rng=np.random.default_rng(3))
        self.assertLess(res_cma.best_f, float(quadratic(x0)) * 0.25)
        self.assertGreater(res_cma.best_f, 0.0)
        self.assertTrue(np.all(res_cma.best_x >= bounds[:, 0]))
        self.assertTrue(np.all(res_cma.best_x <= bounds[:, 1]))
        res_de = DifferentialEvolutionOptimizer(population=12, seed=1, strategy="rand1bin").optimize(
            quadratic, x0, bounds, max_evals=260, rng=np.random.default_rng(4))
        self.assertLess(res_de.best_f, 0.01)
        self.assertGreaterEqual(float(np.mean(res_de.state["diversity"])), 0.0)
        res_bf = DifferentialEvolutionOptimizer(population=12, seed=1, strategy="best1bin").optimize(
            quadratic, x0, bounds, max_evals=200, rng=np.random.default_rng(5))
        self.assertLess(res_bf.best_f, 0.05)
        res_lb = LBFGSOptimizer(memory=4, steps=12).optimize(
            quadratic, x0, bounds, max_evals=200)
        self.assertLess(res_lb.best_f, 1e-8)
        res_ad = AdamContinuousOptimizer(steps=25, lr=0.1).optimize(
            quadratic, x0, bounds, max_evals=200)
        self.assertLess(res_ad.best_f, quadratic(x0))
        # Non-smooth L1-like function must remain finite and valid.
        res_l1 = LBFGSOptimizer(memory=3, steps=5).optimize(
            lambda x: float(np.sum(np.abs(x - target))), x0, bounds, max_evals=120)
        self.assertTrue(math.isfinite(res_l1.best_f))
        # Deterministic explicit seed.
        r1 = CMAESOptimizer(population=8, sigma=0.3, seed=9).optimize(quadratic, x0, bounds, max_evals=80, rng=np.random.default_rng(11))
        r2 = CMAESOptimizer(population=8, sigma=0.3, seed=9).optimize(quadratic, x0, bounds, max_evals=80, rng=np.random.default_rng(11))
        self.assertAlmostEqual(r1.best_f, r2.best_f, places=12)
        self.assertTrue(np.allclose(r1.best_x, r2.best_x))

    def test_parameter_codec_bounds_quaternion_and_real_tree_optimization(self):
        shape = np.array([0.2, 0.14, 0.09, 0, 0, 0, 0, 0])
        prim = PrimitiveNode(1, np.array([0.03, -0.02, 0.01]),
                             _quat_from_rotvec(np.array([0.1, -0.2, 0.05])), np.ones(3), shape,
                             1.0, 0.0, 0, np.zeros(4))
        tree = ExprTree(OperatorNode(OP_UNION, prim, _sphere_tree(radius=0.12, center=(0.1, 0.0, 0.0)).root))
        dicts = [{"id": 0, "kind": 0, "flags": 0, "version": 1,
                  "tree": _sphere_tree(radius=0.18), "radius": 0.2, "error": 0.0,
                  "lip": 1.8, "usage": 1, "complexity": 1}]
        codec = TreeParameterCodec(tree, dicts, root_half=0.62)
        self.assertGreater(codec.dim, 10)
        z0 = codec.encode()
        decoded = codec.decode(z0)
        self.assertIsNotNone(decoded)
        tr0, dc0 = decoded
        self.assertEqual(codec.structure_signature(tr0, dc0), codec.structure_signature(tree, dicts))
        q = np.array([0.0, 0.5, 0.0, 0.5])
        for i, n in enumerate([tr0.root, tr0.root.left, tr0.root.right, dc0[0]["tree"].root]):
            if isinstance(n, PrimitiveNode):
                self.assertAlmostEqual(float(np.linalg.norm(n.quat)), 1.0, places=8)
                self.assertTrue(np.all(np.isfinite(n.center)))
                self.assertTrue(np.all(np.abs(n.scale) > 0.0))
        # Out-of-bounds vector is clipped and invalid non-finite vector rejected.
        z_over = np.full(codec.dim, 1e6)
        self.assertIsNotNone(codec.decode(z_over))
        self.assertIsNone(codec.decode(np.full(codec.dim, np.nan)))
        # Real tree parameter optimization fits a translated sphere without changing discrete types.
        rng = np.random.default_rng(4)
        pts = rng.uniform(-0.4, 0.4, (80, 3))
        c_true = np.array([0.10, -0.05, 0.03])
        ref = np.linalg.norm(pts - c_true, axis=1) - 0.22
        ds = {"pos": pts, "ref": ref, "weight": np.ones(len(pts)), "proximity": np.abs(ref),
              "root_half": 0.62}
        ind = Individual(tree=_sphere_tree(radius=0.22, center=(0.0, 0.0, 0.0)), nodes=[], uid=1)
        ind.metrics = {"sdf_rms": float(np.sqrt(np.mean((ind.tree.eval(pts, [], np.zeros(3), 0.62) - ref) ** 2)))}
        cfg = TrainConfig(parameter_optimizer="lbfgs", optimizer_max_evals=90,
                          optimizer_context_samples=80, root_half=0.62, seed=7,
                          lbfgs_steps=6, lbfgs_fd_eps=1e-4)
        out, stats = optimize_individual_parameters(ind, cfg, np.random.default_rng(7), dataset=ds)
        self.assertTrue(stats["attempted"])
        self.assertTrue(stats["structure_preserved"])
        self.assertIsInstance(out.tree.root, PrimitiveNode)
        self.assertEqual(int(out.tree.root.type), 0)
        self.assertTrue(np.all(np.isfinite(out.tree.root.center)))
        self.assertLessEqual(stats["final_loss"], stats["initial_loss"] + 1e-12)
        for opt_name in ("cmaes", "differential-evolution", "adam", "hybrid"):
            cfg2 = TrainConfig(parameter_optimizer=opt_name, optimizer_max_evals=20,
                               optimizer_population=6, optimizer_context_samples=32, root_half=0.62)
            out2, st2 = optimize_individual_parameters(ind, cfg2, np.random.default_rng(2), dataset=ds)
            self.assertTrue(st2["structure_preserved"])
            self.assertIsInstance(out2.tree.root, PrimitiveNode)
            self.assertEqual(int(out2.tree.root.type), 0)
            self.assertTrue(math.isfinite(float(st2["final_loss"])))

    def test_nsga3_reference_association_and_selection(self):
        pts = das_dennis_reference_points(3, 3)
        self.assertEqual(len(pts), 10)
        self.assertTrue(np.allclose(pts.sum(axis=1), 1.0))
        self.assertEqual(das_dennis_reference_points(2, 4).shape, (5, 2))
        F = np.array([[0.0, 10.0], [10.0, 0.0], [5.0, 5.0], [2.0, 2.0]])
        norm = normalize_nsga3(F)
        self.assertTrue(np.allclose(norm["ideal"], [0.0, 0.0]))
        self.assertTrue(np.all(norm["normalized"] >= -1e-9))
        self.assertTrue(np.all(norm["intercepts"] > 0))
        refs = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
        assoc = associate_to_reference_points(np.array([[0.99, 0.01], [0.01, 0.99], [0.5, 0.5]]), refs)
        self.assertEqual(assoc["reference_index"].tolist(), [0, 1, 2])
        self.assertTrue(np.all(assoc["distance"] < 0.05))
        pop = [_dummy_ind(i, [float(i + 1), float(6 - i), 0.2 * i, 1 + i % 3, 1, 0, 100.0 + 10 * i, 2.0, 120.0])
               for i in range(12)]
        details = assign_nsga3(pop)
        self.assertGreaterEqual(len(details["fronts"]), 2)
        self.assertEqual(details["reference_points"].shape[1], len(pop[0].objectives))
        self.assertEqual(len(details["association"]), len(pop))
        self.assertTrue(all(hasattr(ind, "niche") for ind in pop))
        sel = nsga3_survivor_selection(pop, 6)
        self.assertEqual(len(sel), 6)
        self.assertEqual(len(set(sel)), 6)
        # Four-objective population must work without hard-coded dimensionality.
        pop4 = [_dummy_ind(i, [float((i * 3 + j) % 7 + 1) for j in range(4)] + [1, 0, 100.0, 2.0, 120.0])
                for i in range(8)]
        d4 = assign_nsga3(pop4)
        self.assertEqual(d4["normalized"].shape, (8, 9))

    def test_moead_decomposition_replacement_and_state(self):
        w = generate_weight_vectors(3, 9, method="lattice")
        self.assertEqual(w.shape, (9, 3))
        self.assertTrue(np.allclose(w.sum(axis=1), 1.0))
        self.assertTrue(np.all(w >= 0))
        wu = generate_weight_vectors(4, 7, method="uniform", rng=np.random.default_rng(3))
        self.assertEqual(wu.shape, (7, 4))
        self.assertTrue(np.allclose(wu.sum(axis=1), 1.0))
        f = np.array([1.0, 2.0, 3.0]); ww = np.array([0.2, 0.3, 0.5])
        self.assertAlmostEqual(decompose_objective(f, ww, mode="weighted-sum"), 2.3)
        z = np.array([0.0, 0.0, 0.0])
        self.assertAlmostEqual(decompose_objective(f, ww, z, mode="tchebycheff", eps=0.0), 1.5)
        state = MOEADState(8, 9, decomposition="tchebycheff", rng=np.random.default_rng(2))
        pop = [_dummy_ind(i, [0.1 + 0.05 * i, 0.4 - 0.03 * i, 0.2, 1 + i % 3, 1, 0, 200.0 + i, 2.0, 250.0])
               for i in range(8)]
        info = state.assign(pop)
        self.assertEqual(info["scalar"].shape, (8, 8))
        self.assertTrue(np.all(np.isfinite(state.ideal)))
        child = _dummy_ind(99, [0.01, 0.01, 0.1, 1, 1, 0, 150.0, 1.5, 180.0])
        pop_copy = [p.copy() for p in pop]
        replaced = state.replace_neighborhood(pop_copy, 0, child)
        self.assertGreaterEqual(replaced, 1)
        self.assertLessEqual(replaced, state.replacement_limit)
        state2 = MOEADState.from_state_dict(state.state_dict())
        self.assertTrue(np.allclose(state2.weights, state.weights))
        self.assertTrue(np.allclose(state2.ideal, state.ideal))
        self.assertEqual(state2.replacements, state.replacements)
        sel = state.environmental_selection(pop + [child], 6)
        self.assertEqual(len(sel), 6)

    def test_pareto_archive_hypervolume_dominance_and_serialization(self):
        self.assertTrue(dominates(np.array([1.0, 2.0]), np.array([1.0, 3.0])))
        self.assertFalse(dominates(np.array([1.0, 2.0]), np.array([1.0, 2.0])))
        self.assertAlmostEqual(hypervolume_2d([[1.0, 1.0]], [3.0, 3.0]), 4.0)
        self.assertAlmostEqual(hypervolume_2d([[1.0, 2.0], [2.0, 1.0]], [3.0, 3.0]), 3.0)
        ar = ParetoArchive(capacity=4, reference_point=8.0)
        a = _dummy_ind(1, [0.1, 0.2, 0.2, 1, 1, 0, 100.0, 2.0, 120.0], tree=_sphere_tree(0.30))
        b = _dummy_ind(2, [0.2, 0.1, 0.2, 1, 1, 0, 110.0, 2.0, 125.0], tree=_sphere_tree(0.31))
        dom = _dummy_ind(3, [0.3, 0.3, 0.3, 1, 1, 0, 130.0, 2.0, 140.0], tree=_sphere_tree(0.32))
        self.assertTrue(ar.insert(a))
        self.assertTrue(ar.insert(b))
        self.assertFalse(ar.insert(dom))
        self.assertFalse(ar.insert(a.copy()))  # duplicate genotype/objective
        self.assertEqual(len(ar), 2)
        self.assertGreater(ar.hypervolume(), 0.0)
        ar2 = ParetoArchive.from_state_dict(ar.state_dict())
        self.assertEqual(len(ar2), 2)
        self.assertAlmostEqual(ar2.hypervolume(), ar.hypervolume())
        # Historical persistence across later dominated/better populations.
        c = _dummy_ind(4, [0.05, 0.4, 0.2, 1, 1, 0, 150.0, 2.0, 160.0], tree=_sphere_tree(0.33))
        ar.insert(c)
        self.assertGreaterEqual(len(ar), 3)
        ar3 = ParetoArchive(capacity=2, reference_point=8.0)
        for i in range(6):
            ar3.insert(_dummy_ind(10 + i, [float(0.1 + 0.05 * (i % 3)), float(0.1 + 0.05 * i), 0.2, 1, 1, 0, 100.0 + i, 2.0, 120.0],
                                  tree=_sphere_tree(0.20 + 0.02 * i)))
        self.assertLessEqual(len(ar3), 2)
        self.assertGreaterEqual(ar3.coverage(), 0.0)
        self.assertLessEqual(ar3.coverage(), 1.0)
        self.assertGreater(len(ar3.hypervolume_history), 0)
        stats = ar.stats() if hasattr(ar, "stats") else ar.coverage_stats()
        self.assertIn("coverage", stats)

    def test_map_elites_insertion_replacement_pruning_and_restore(self):
        me = MapElitesArchive(descriptors=["primitives", "tree_depth"], resolutions=[3, 3], capacity=16)
        tree1 = _sphere_tree(0.3)
        tree2 = ExprTree(OperatorNode(OP_UNION, _sphere_tree(0.2, (-0.2, 0, 0)).root, _sphere_tree(0.2, (0.2, 0, 0)).root))
        ind1 = _dummy_ind(1, [0.2, 0.3, 0.4, 1, 1, 0, 400.0, 2.0, 500.0], tree=tree1)
        ind1.metrics.update({"primitives": 1, "tree_depth": 1, "scalar_fitness": 1.0})
        ind1.scalar_fitness = 1.0
        ok, rep = me.insert(ind1)
        self.assertTrue(ok); self.assertFalse(rep)
        ind1_better = ind1.copy(); ind1_better.metrics["sdf_rms"] = 0.05; ind1_better.scalar_fitness = 0.2
        ok, rep = me.insert(ind1_better)
        self.assertTrue(ok); self.assertTrue(rep)
        self.assertEqual(len(me), 1)
        self.assertLess(me.cells[me.cell_key(ind1)].scalar_fitness, 0.5)
        ind2 = _dummy_ind(2, [0.25, 0.35, 0.4, 2, 2, 0, 500.0, 3.0, 600.0], tree=tree2)
        ind2.metrics.update({"primitives": 12, "tree_depth": 2, "scalar_fitness": 0.8})
        ind2.scalar_fitness = 0.8
        ok, rep = me.insert(ind2)
        self.assertTrue(ok)
        self.assertEqual(len(me), 2)
        stats = me.stats()
        self.assertEqual(stats["size"], 2)
        self.assertGreater(stats["coverage"], 0.0)
        me2 = MapElitesArchive.from_state_dict(me.state_dict())
        self.assertEqual(len(me2), len(me))
        self.assertEqual(me2.stats()["descriptors"], me.stats()["descriptors"])
        self.assertIsNotNone(me2.best())
        # Capacity pruning bounds archive size.
        me3 = MapElitesArchive(descriptors=["primitives"], resolutions=[4], capacity=2)
        for i in range(8):
            ind = ind1.copy(); ind.uid = 100 + i; ind.metrics["primitives"] = float(i % 4 + 1); ind.scalar_fitness = 10.0 - i
            me3.insert(ind)
        self.assertLessEqual(len(me3), 2)

    def test_novelty_structural_distance_and_archive(self):
        tree1 = _sphere_tree(0.3)
        tree2 = ExprTree(OperatorNode(OP_SMOOTH_UNION, _sphere_tree(0.3).root,
                                      _sphere_tree(0.2, (0.2, 0.0, 0.0)).root, 0.05))
        tree3 = ExprTree(OperatorNode(OP_SUBTRACT, PrimitiveNode(2, np.zeros(3), np.array([0, 0, 0, 1.0]),
                                                                np.ones(3), np.array([0.4, 0.4, 0.4, 0, 0, 0, 0, 0])),
                                      _sphere_tree(0.15).root))
        a = _dummy_ind(1, [0.1, 0.2, 0.2, 1, 1, 0, 100.0, 2.0, 120.0], tree=tree1)
        b = _dummy_ind(2, [0.1, 0.2, 0.2, 1, 1, 0, 100.0, 2.0, 120.0], tree=tree1)
        c = _dummy_ind(3, [0.2, 0.3, 0.3, 3, 5, 0, 500.0, 5.0, 650.0], tree=tree3)
        d = _dummy_ind(4, [0.15, 0.2, 0.2, 2, 3, 0, 300.0, 3.0, 350.0], tree=tree2)
        self.assertAlmostEqual(structural_distance(a, b), 0.0, places=6)
        self.assertGreater(structural_distance(a, c), 0.1)
        self.assertGreater(structural_distance(a, d), 0.05)
        ns = NoveltySearch(k=2, archive_size=8, threshold=0.0, seed=3)
        self.assertEqual(ns.novelty_score(a), 1.0)
        ns.update(a, force=True)
        score_b = ns.novelty_score(b)
        score_c = ns.novelty_score(c)
        self.assertLess(score_b, score_c)
        ns.update(c, force=True)
        self.assertGreaterEqual(len(ns.archive), 2)
        ns2 = NoveltySearch.from_state_dict(ns.state_dict())
        self.assertEqual(len(ns2.archive), len(ns.archive))

    def test_island_model_migration_and_dictionary_copy(self):
        im = IslandModel(island_count=3, migration_interval=2, migration_size=1,
                         strategies=["nsga2", "nsga3", "moead"])
        inds = []
        for i in range(9):
            ind = _dummy_ind(i, [0.1 + 0.01 * i, 0.2, 0.3, 1 + i % 2, 1, 0, 100.0 + i, 2.0, 120.0])
            ind.dicts = [{"id": 0, "kind": 0, "flags": 0, "version": 1,
                          "tree": _sphere_tree(0.2 + 0.01 * i), "radius": 0.2, "error": 0.0,
                          "lip": 1.5, "usage": 1, "complexity": 1}]
            inds.append(ind)
        islands = im.split(inds)
        self.assertEqual(sum(len(x) for x in islands), 9)
        self.assertTrue(all(len(x) == 3 for x in islands))
        self.assertEqual(im.strategy_for(0), "nsga2"); self.assertEqual(im.strategy_for(1), "nsga3")
        # No migration on off-interval.
        before = [len(x) for x in islands]
        islands2 = im.migrate([list(x) for x in islands], 1)
        self.assertEqual([len(x) for x in islands2], before)
        self.assertEqual(im.migrations, 0)
        # Migration at interval moves validated copies between islands.
        islands3 = im.migrate([list(x) for x in islands], 2)
        self.assertEqual(im.migrations, 1)
        self.assertIn("moved", im.migration_history[-1])
        self.assertGreater(im.migration_history[-1]["moved"], 0)
        for isl in islands3:
            for ind in isl:
                self.assertTrue(ind.tree.stats(True)["valid"])
                for ent in ind.dicts:
                    self.assertTrue(ent["tree"].stats(False)["valid"])
        # Flatten preserves total count and dictionaries are deep-copied.
        flat = im.flatten(islands3)
        self.assertEqual(len(flat), 9)
        # Migrants are deep copies, not shared dictionary/model objects.
        self.assertTrue(any(ind is not orig for ind in flat for orig in inds))

    def test_bandit_exploration_reward_update_and_adaptive_mutation(self):
        for policy in ("ucb1", "thompson", "contextual"):
            b = MutationBandit(policy=policy, min_trials=1, exploration=0.0, seed=4)
            selected = []
            for i in range(len(MUTATION_ARMS)):
                arm = b.select([0.1, 0.2, 0.3, 0.1, 0.1, 0.2, 0.1, 0.0])
                selected.append(arm)
                b.update(arm, 0.8 if i % 2 == 0 else -0.4, success=True, accepted=i % 2 == 0,
                         improved=i % 2 == 0, elapsed=0.01, evals=1, context=[0.1] * 8)
            self.assertEqual(set(selected), set(MUTATION_ARMS))
            self.assertEqual(b.total_attempts, len(MUTATION_ARMS))
            for arm in b.arms:
                st = b.stats[arm]
                self.assertEqual(st.attempts, 1)
                self.assertEqual(st.evals if hasattr(st, "evals") else st.total_evals, 1)
            b.observe_outcome(selected[0], 0.9, provisional=0.5, accepted=True, improved=True)
            self.assertAlmostEqual(b.stats[selected[0]].average_reward, b.stats[selected[0]].total_reward, places=9)
            b2 = MutationBandit.from_state_dict(b.state_dict())
            self.assertEqual(b2.total_attempts, b.total_attempts)
            self.assertEqual(b2.policy, policy)
            self.assertIn(b.select([0.1] * 8), MUTATION_ARMS)
        # Reward normalization and invalidity penalty.
        r_good = compute_mutation_reward({"sdf_rms": 0.2, "serialized_bytes": 5000, "gpu_eval_cost": 8, "primitives": 4},
                                          {"sdf_rms": 0.05, "serialized_bytes": 3000, "gpu_eval_cost": 5, "primitives": 3},
                                          accepted=True, archive_improved=True, novelty_delta=0.1)
        r_bad = compute_mutation_reward({"sdf_rms": 0.05}, {"sdf_rms": 0.5}, accepted=False, invalid=True)
        self.assertGreater(r_good, 0.0); self.assertLess(r_bad, 0.0)
        self.assertLessEqual(r_good, 1.0); self.assertGreaterEqual(r_bad, -1.0)
        ctx = mutation_context(_dummy_ind(1, [0.1, 0.2, 0.2, 2, 3, 0, 400.0, 2.0, 500.0]), generation=3,
                               population_size=8, diversity=0.5)
        self.assertEqual(len(ctx), 8)

    def test_compression_aware_simplification(self):
        p = _sphere_tree(0.3).root
        tree = ExprTree(OperatorNode(OP_UNION, p.copy(), p.copy()))
        st0 = tree.stats(True)
        simp, info = simplify_tree(tree)
        st1 = simp.stats(True)
        self.assertTrue(st1["valid"])
        self.assertLess(st1["instructions"], st0["instructions"])
        self.assertEqual(st1["primitives"], 1)
        # Algebraic additive zero fold and vanishing smooth radius.
        zero = PolyNode(np.zeros(10))
        tree2 = ExprTree(OperatorNode(OP_ADD, tree2_leaf := _sphere_tree(0.2).root, zero))
        simp2, _ = simplify_tree(tree2)
        self.assertIsInstance(simp2.root, PrimitiveNode)
        smooth = OperatorNode(OP_SMOOTH_UNION, _sphere_tree(0.2).root, _sphere_tree(0.1, (0.1, 0, 0)).root, 0.0)
        simp3, _ = simplify_tree(ExprTree(smooth))
        self.assertEqual(int(simp3.root.op), OP_UNION)
        # Individual simplification accepts only structural improvement.
        cfg = TrainConfig(root_half=0.62, max_primitives=10, max_instructions=64)
        ind = Individual(tree=ExprTree(OperatorNode(OP_UNION, _sphere_tree(0.3).root, _sphere_tree(0.3).root)), nodes=[])
        changed, inf = simplify_individual(ind, 16)
        self.assertTrue(changed)
        self.assertIsInstance(ind.tree.root, PrimitiveNode)
        # Bandit mutation arm applies simplify and preserves validity.
        ind2 = Individual(tree=ExprTree(OperatorNode(OP_UNION, _sphere_tree(0.3).root, _sphere_tree(0.3).root)), nodes=[])
        ok, invalid, elapsed = apply_mutation_arm(ind2, np.random.default_rng(1), np.zeros((4, 3)), cfg, "simplify")
        self.assertTrue(ok); self.assertFalse(invalid)
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertTrue(ind2.tree.stats(True)["valid"])

    def test_neural_architectures_losses_and_ensemble_uncertainty(self):
        rng = np.random.default_rng(3)
        pts = rng.uniform(-0.4, 0.4, (80, 3))
        ref = np.linalg.norm(pts, axis=1) - 0.35
        normals = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-8)
        ds = {"pos": pts.astype(np.float32), "ref": ref.astype(np.float32),
              "normal": normals.astype(np.float32), "weight": np.ones(80, dtype=np.float32)}
        loss_w = {"sdf": 1.0, "normal": 0.4, "eikonal": 0.1, "curvature": 0.0, "sign": 0.05, "surface": 0.5}
        for arch, kwargs in [("siren", {"siren_config": {"hidden": 12, "layers": 2, "first_omega": 8.0}}),
                             ("hash-mlp", {"hash_config": {"levels": 3, "features": 3, "table_size": 64, "hidden": 12}}),
                             ("ensemble", {"ensemble_size": 2})]:
            field, info = train_advanced_neural_field(ds, root_half=0.62, epochs=4, seed=5,
                                                      architecture=arch, loss_weights=loss_w, hidden=12, **kwargs)
            self.assertEqual(info["architecture"], arch)
            vals = field.sdf(pts[:5])
            self.assertTrue(np.all(np.isfinite(vals)))
            sdf, grad = field.sdf_and_gradient(pts[:3])
            self.assertEqual(sdf.shape, (3,))
            self.assertEqual(grad.shape, (3, 3))
            self.assertTrue(np.all(np.isfinite(grad)))
            if "loss_components_final" in info:
                comps = info["loss_components_final"]
                for key in ("sdf", "normal", "eikonal", "total"):
                    self.assertIn(key, comps)
                self.assertGreaterEqual(float(comps["eikonal"]), 0.0)
                self.assertLess(float(info["final_loss"]), float(info["initial_loss"]))
            # state roundtrip includes neural optimizer moments/state.
            sd = field.mlp.state_dict()
            from neural_sdf_trainer.advanced.neural_architectures import reconstruct_architecture
            restored = reconstruct_architecture(sd, root_half=0.62)
            field2 = NeuralSDFField(restored, 0.62)
            self.assertTrue(np.allclose(field.sdf(pts[:5]), field2.sdf(pts[:5]), atol=1e-9))
            if "mW" in sd:
                self.assertTrue(all(np.allclose(a, b) for a, b in zip(sd["mW"], restored.state_dict()["mW"])))
        # Gradient check for SIREN matches finite differences.
        siren = NumpySIREN(16, 8, 4, 2, first_omega=6.0, seed=2)
        field = NeuralSDFField(siren, 0.62)
        p = pts[:2]
        _, g = field.sdf_and_gradient(p)
        fd = np.zeros_like(p)
        h = 1e-5
        for ax in range(3):
            dp = np.zeros(3); dp[ax] = h
            fd[:, ax] = (field.sdf(p + dp) - field.sdf(p - dp)) / (2 * h)
        self.assertTrue(np.allclose(g, fd, atol=2e-3, rtol=5e-2))
        # Hash encoding is deterministic and consistent for scalar/batch.
        hm = HashMLP(levels=3, features=3, table_size=32, hidden=8, seed=4)
        e1 = hm.encode_points(pts[:3], 0.62)
        e2 = hm.encode_points(pts[:3], 0.62)
        self.assertTrue(np.array_equal(e1, e2))
        self.assertEqual(e1.shape, (3, 3 * 3 + 4))
        # Ensemble disagreement is non-zero and bounded finite.
        members = [NumpyMLP(16, 8, 4, seed=10 + k, depth=2) for k in range(3)]
        for m in members:
            m.W[0] = m.W[0] * (1.0 + 0.2 * (members.index(m) - 1))
        ens = NeuralEnsemble(members, 0.62)
        ens.encode_points = lambda pp, rh=0.62: featurize(pp, rh)
        ens.analytic_input_grad = True
        field_e = NeuralSDFField(ens, 0.62)
        unc = field_e.uncertainty(pts[:5])
        self.assertEqual(unc.shape, (5,))
        self.assertTrue(np.all(np.isfinite(unc)) and np.all(unc >= 0))
        self.assertGreater(float(np.max(unc)), 0.0)

    def test_classifier_augmentation_topk_and_proposal_integration(self):
        clf = PrimitiveTypeClassifier(seed=3).train(seed=3, per_class=6, epochs=3, n_augment=2, noise_std=0.02)
        self.assertTrue(clf.trained)
        self.assertEqual(clf.augmentation_counts["n_augment"], 2)
        self.assertGreater(clf.augmentation_counts["synthetic_examples"], 9 * 6)
        # Test on noisy/rotated/translated/scaled sphere patches: probabilities are finite and top-k ordered.
        rng = np.random.default_rng(2)
        offs = np.array([[(ix - 1) * 0.22, (iy - 1) * 0.22, (iz - 1) * 0.22]
                         for iz in range(3) for iy in range(3) for ix in range(3)])
        feats = []
        for _ in range(6):
            axis = rng.normal(0, 1, 3); axis /= np.linalg.norm(axis); ang = rng.uniform(-math.pi, math.pi)
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)
            world = offs @ R.T + rng.uniform(-0.08, 0.08, 3)
            local = world / rng.uniform(0.8, 1.2)
            vals = primitive_sdf_local(0, np.array([0.25, 0, 0, 0, 0, 0, 0, 0]), local)
            vals = vals + rng.normal(0, 0.005, vals.shape)
            feats.append(vals / 0.22)
        feats = np.asarray(feats)
        probs = clf.predict_proba(feats)
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-6))
        order, top_p = clf.predict_topk(feats, k=3)
        self.assertEqual(order.shape, (len(feats), 3))
        self.assertTrue(np.all(np.diff(top_p, axis=1) <= 1e-9))

        class FixedClassifier(PrimitiveTypeClassifier):
            def __init__(self, typ, conf):
                super().__init__()
                self.trained = True
                self._typ = typ; self._conf = conf
            def _patch_features(self, eval_fn, centers, half=0.22):
                return np.ones((len(centers), 27), dtype=np.float64)
            def predict_topk(self, features, k=3):
                order = np.tile(np.array([self._typ, (self._typ + 1) % 9, (self._typ + 2) % 9]), (len(features), 1))
                p = np.tile(np.array([self._conf, (1 - self._conf) * 0.6, (1 - self._conf) * 0.4]), (len(features), 1))
                return order, p
        mlp = NumpyMLP(16, 12, 4, seed=4, depth=2)
        field = NeuralSDFField(mlp, 0.62)
        stats = []
        proposals = build_neural_proposals(field, np.random.default_rng(5), count=1, root_half=0.62,
                                           classifier=FixedClassifier(7, 0.95), feature_fn=field.sdf,
                                           use_classifier=True, top_k=2, proposal_stats=stats)
        self.assertGreaterEqual(len(proposals), 1)
        from neural_sdf_trainer.evolution import iter_nodes
        leaf_types = [int(n.type) for n, _ in iter_nodes(proposals[0].root) if isinstance(n, PrimitiveNode)]
        self.assertTrue(len(leaf_types) > 0)
        self.assertTrue(all(t == 7 for t in leaf_types), leaf_types)
        self.assertEqual(stats[0]["mode"], "classifier")
        stats_low = []
        proposals_low = build_neural_proposals(field, np.random.default_rng(5), count=1, root_half=0.62,
                                               classifier=FixedClassifier(7, 0.05), feature_fn=field.sdf,
                                               use_classifier=True, top_k=2, confidence_threshold=0.5,
                                               proposal_stats=stats_low)
        self.assertEqual(stats_low[0]["mode"], "explore")

    def test_curvature_and_thin_feature_sampling_and_active_learning(self):
        shapes = make_synthetic_shapes(os.path.join(self.tmp, "synth"))
        m_star = load_obj(shapes["high_curvature"])
        m_sphere = load_obj(shapes["sphere"])
        self.assertGreater(float(np.mean(m_star.triangle_curvature)), float(np.mean(m_sphere.triangle_curvature)))
        self.assertTrue(np.any(m_star.triangle_curvature > 0))
        # Genuine curvature sampling weights high-curvature faces, not triangle sliver ratios.
        bvh_star = TriangleBVH(m_star)
        ds = generate_dataset(m_star, bvh_star, samples=160, seed=4, root_half=0.62)
        for col in ("curvature", "thickness", "strategy", "weight"):
            self.assertIn(col, ds)
        self.assertEqual(len(ds["pos"]), 160)
        self.assertIn(3, set(ds["strategy"].tolist()))
        curv_strat3 = ds["curvature"][ds["strategy"] == 3]
        self.assertGreaterEqual(len(curv_strat3), 1)
        self.assertGreater(float(np.mean(curv_strat3)), 0.0)
        # Thin shell thickness detection via bounded BVH rays.
        m_thin = load_obj(shapes["thin_shell"])
        bvh_thin = TriangleBVH(m_thin)
        ds_thin = generate_dataset(m_thin, bvh_thin, samples=120, seed=6, root_half=0.62,
                                   thin_threshold=0.075)
        thin_mask = ds_thin["strategy"] == 4
        self.assertGreaterEqual(int(np.count_nonzero(thin_mask)), 1)
        self.assertLess(float(np.median(ds_thin["thickness"][thin_mask])), 0.08)
        self.assertTrue(np.all(np.isfinite(ds_thin["thickness"])))
        # Active learning adds exact reference samples and updates content hash.
        model = SDFModel()
        p = PrimitiveNode(0, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3), np.array([0.35, 0, 0, 0, 0, 0, 0, 0]))
        model.nodes = [NodeRecord(center=np.zeros(3), half=0.62, parent=-1, first_child=-1, depth=0,
                                  kind=0, tree=ExprTree(p), flags=1)]
        model.max_lods = 1; model.lod_depth = [0]
        ds_cube = generate_dataset(self.mesh, self.bvh, samples=80, seed=8, root_half=0.62)
        before_hash = dataset_content_hash(ds_cube)
        cfg = TrainConfig(active_learning=True, active_learning_batch=6, active_learning_max_total=10,
                          seed=9, root_half=0.62, thin_feature_threshold=0.075)
        al = ActiveLearner(cfg, ds_cube, self.bvh)
        r1 = al.propose(model, field=None, max_points=6, add_to_dataset=True)
        self.assertEqual(r1["added"], 6)
        self.assertEqual(len(ds_cube["pos"]), 86)
        self.assertTrue(np.all(np.isfinite(ds_cube["ref"])))
        self.assertTrue(np.all(ds_cube["strategy"][-6:] == 6))
        self.assertNotEqual(dataset_content_hash(ds_cube), before_hash)
        r2 = al.propose(model, field=None, max_points=10, add_to_dataset=True)
        self.assertLessEqual(r2["added"], 4)  # bounded by max_total=10
        r3 = al.propose(model, field=None, max_points=10, add_to_dataset=True)
        self.assertEqual(r3["added"], 0)
        self.assertEqual(al.reference_queries, 10)

    def test_multifidelity_promotion_rejection_cache_and_quantization_sizes(self):
        ds = self.dataset
        cfg = TrainConfig(root_half=0.62, error_target=0.08, population=2, max_lods=1,
                          quant_bits=16, quantization_aware=True, evaluation_strategy="multi-fidelity",
                          topology_loss=False, optimize_lods=False)
        good = Individual(tree=_sphere_tree(0.35, (0.0, 0.0, 0.0), typ=2,
                                            shape=np.array([0.45, 0.45, 0.45, 0, 0, 0, 0, 0])),
                          nodes=[], uid=1)
        bad = Individual(tree=_sphere_tree(1.8, (0.0, 0.0, 0.0)), nodes=[], uid=2)
        ev = MultiFidelityEvaluator(cfg, ds)
        res_bad = ev.evaluate(bad, compute_normal=True)
        self.assertEqual(res_bad.get("final_stage"), 1)
        self.assertGreaterEqual(ev.stats["early_rejected"], 1)
        res_good = ev.evaluate(good, compute_normal=True)
        self.assertEqual(res_good.get("final_stage"), 3)
        self.assertGreaterEqual(ev.stats["promoted_stage3"], 1)
        self.assertIn("flld_valid", res_good["metrics"])
        self.assertIn("quantization_sdf_error", res_good["metrics"])
        self.assertGreaterEqual(float(res_good["metrics"]["quantization_sdf_error"]), 0.0)
        key = candidate_eval_key(good, ds, 1, cfg, False, False, False)
        before_hits = ev.stats["cache_hits"]
        _ = ev.evaluate_stage(good, 1, compute_normal=False, topology=False, lods=False)
        _ = ev.evaluate_stage(good, 1, compute_normal=False, topology=False, lods=False)
        self.assertGreater(ev.stats["cache_hits"], before_hits)
        # Exact serialized measurement equals compiled FLDD length + header/record overhead.
        model = good.to_model(cfg)
        sizes = exact_model_sizes(model)
        words = model.compile_fldd()
        self.assertEqual(sizes["fldd_bytes"], len(words) * 4)
        self.assertTrue(sizes["flld_valid"])
        self.assertGreater(sizes["min_nevs_bytes"], sizes["fldd_bytes"])
        qm = quantized_copy(model, 16)
        self.assertEqual(qm.quant_bits, 16)
        # Quantized evaluation is used by _prepare_individual and stats are measured from compiled model.
        ev.train_ind = _prepare_individual(good.copy(), ds, cfg, force_full=True)
        self.assertIn("fldd_bytes", ev.train_ind.metrics)
        self.assertEqual(ev.train_ind.metrics["serialized_bytes"], exact_model_sizes(
            quantized_copy(model, 16))["min_nevs_bytes"])
        # Subset selection retains extremes and is deterministic.
        s1 = subset_dataset(ds, 0.2, seed=3, min_points=24)
        s2 = subset_dataset(ds, 0.2, seed=3, min_points=24)
        self.assertTrue(np.array_equal(s1["pos"], s2["pos"]))
        self.assertLessEqual(len(s1["pos"]), max(24, int(0.2 * len(ds["pos"])) + 10))

    def test_lod_objectives_and_topology_diagnostics(self):
        # Build a small hierarchy with root sphere and relative residual children.
        tree = _sphere_tree(0.35)
        ind = Individual(tree=tree, nodes=[], uid=1)
        ind.root_node(0.62)
        cfg = TrainConfig(root_half=0.62, max_depth=2, max_nodes=17, max_lods=3, error_target=0.05,
                          adaptive_probe_budget=0, use_neural=False, optimize_lods=True)
        model = ind.to_model(cfg)
        model.nodes.append(NodeRecord(center=np.array([0.15, 0, 0]), half=0.31, parent=0, depth=1,
                                      kind=2, tree=ExprTree(PolyNode(np.array([0.01, 0.02, 0, 0, 0, 0, 0, 0, 0, 0]))), flags=3))
        model.nodes.append(NodeRecord(center=np.array([0.20, 0, 0]), half=0.155, parent=1, depth=2,
                                      kind=2, tree=ExprTree(PolyNode(np.array([0.002, 0.001, 0, 0, 0, 0, 0, 0, 0, 0]))), flags=3))
        model.nodes[0].first_child = 1
        model.max_lods = 3; model.lod_depth = [0, 1, 2]
        _finalize_lods_and_bounds(model)
        lod_info = evaluate_lods(model, self.dataset, 3, weights=[1.0, 2.0, 1.0], compute_normal=False)
        self.assertEqual(lod_info["lods_count"], 3)
        self.assertEqual(len(lod_info["lods"]), 3)
        self.assertEqual(len(lod_info["bytes_per_lod"]), 3)
        self.assertGreaterEqual(lod_info["transition_rms"], 0.0)
        manual = sum(w * x["sdf_rms"] for w, x in zip(lod_info["weights"], lod_info["lods"]))
        self.assertAlmostEqual(lod_info["weighted_error"], manual, places=10)
        for l in lod_info["lods"]:
            self.assertTrue(math.isfinite(l["sdf_rms"]))
            self.assertGreater(l["serialized_bytes"], 0)
        cfg_lod = TrainConfig(root_half=0.62, error_target=0.05, optimize_lods=True,
                              quant_bits=16, quantization_aware=True, max_lods=3)
        ind2 = _prepare_individual(ind.copy(), self.dataset, cfg_lod, force_full=True)
        self.assertIn("lod_weighted_error", ind2.metrics)
        self.assertIn("lod_transition_rms", ind2.metrics)
        self.assertEqual(len(ind2.objectives_raw), 10)
        cfg_no = TrainConfig(root_half=0.62, error_target=0.05, optimize_lods=False,
                             quant_bits=16, quantization_aware=True, max_lods=3)
        ind3 = _prepare_individual(ind.copy(), self.dataset, cfg_no, force_full=True)
        self.assertEqual(len(ind3.objectives_raw), 9)
        # Topology: sphere shell (outer minus inner) has one component and one cavity.
        outer = PrimitiveNode(0, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3), np.array([0.55, 0, 0, 0, 0, 0, 0, 0]))
        inner = PrimitiveNode(0, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3), np.array([0.28, 0, 0, 0, 0, 0, 0, 0]))
        shell_model = SDFModel()
        shell_model.nodes = [NodeRecord(center=np.zeros(3), half=0.62, parent=-1, first_child=-1, depth=0, kind=0,
                                        tree=ExprTree(OperatorNode(OP_SUBTRACT, outer, inner)), flags=1)]
        shell_model.max_lods = 1; shell_model.lod_depth = [0]
        occ, _ = occupancy_grid(shell_model, 0.62, res=14)
        topo = topology_from_occupancy(occ)
        self.assertEqual(topo["components"], 1)
        self.assertEqual(topo["cavities"], 1)
        self.assertTrue(isinstance(topo["euler_characteristic"], int))
        diag = topology_diagnostics(shell_model, self.dataset, root_half=0.62, grid_res=10)
        self.assertTrue(diag["empirical"])
        self.assertFalse(diag["certified"])
        self.assertIn("topology_discrepancy", diag)
        self.assertGreaterEqual(diag["sign_agreement"], 0.0)
        self.assertLessEqual(diag["occupancy_iou"], 1.0)
        # Two disconnected spheres -> two components.
        s1 = PrimitiveNode(0, np.array([-0.35, 0, 0]), np.array([0, 0, 0, 1.0]), np.ones(3), np.array([0.2, 0, 0, 0, 0, 0, 0, 0]))
        s2 = PrimitiveNode(0, np.array([0.35, 0, 0]), np.array([0, 0, 0, 1.0]), np.ones(3), np.array([0.2, 0, 0, 0, 0, 0, 0, 0]))
        two_model = SDFModel()
        two_model.nodes = [NodeRecord(center=np.zeros(3), half=0.62, parent=-1, first_child=-1, depth=0, kind=0,
                                      tree=ExprTree(OperatorNode(OP_UNION, s1, s2)), flags=1)]
        two_model.max_lods = 1; two_model.lod_depth = [0]
        occ2, _ = occupancy_grid(two_model, 0.62, res=14)
        self.assertEqual(topology_from_occupancy(occ2)["components"], 2)

    def test_checkpoint_versioning_resume_and_deterministic_continuation(self):
        # Direct serialization / compatibility.
        ckpt_path = os.path.join(self.tmp, "direct_ckpt.pkl")
        cfg = TrainConfig(input_path=self.obj, output_dir=os.path.join(self.tmp, "ck"), seed=17, samples=80,
                          max_depth=2, max_lods=3)
        ck = {"magic": CHECKPOINT_MAGIC, "checkpoint_version": CHECKPOINT_VERSION,
              "config": {"input_path": self.obj, "seed": 17, "samples": 80, "root_half": 0.62,
                         "quant_bits": 16, "max_depth": 2, "max_lods": 3, "evolution_strategy": "nsga2",
                         "parameter_optimizer": "none", "mutation_policy": "fixed", "diversity_strategy": "none",
                         "neural_architecture": "mlp", "evaluation_strategy": "single"},
              "dataset_identity": {"mesh_hash": self.mesh.mesh_hash},
              "generation": 2, "population": [], "history": [{"generation": 0}],
              "dataset": {"pos": np.zeros((2, 3))}}
        save_checkpoint(ckpt_path, ck)
        loaded = load_checkpoint(ckpt_path, cfg)
        self.assertEqual(loaded["checkpoint_version"], CHECKPOINT_VERSION)
        self.assertEqual(loaded["generation"], 2)
        # Incompatible configuration must not silently mix.
        cfg_bad = TrainConfig(input_path=self.obj, output_dir=os.path.join(self.tmp, "ck"), seed=17, samples=40)
        with self.assertRaises(ValueError):
            load_checkpoint(ckpt_path, cfg_bad)
        loaded_ok = load_checkpoint(ckpt_path, cfg_bad, allow_config_change=True)
        self.assertEqual(loaded_ok["generation"], 2)
        # Legacy v1 checkpoint remains loadable with compatibility defaults.
        legacy_path = os.path.join(self.tmp, "legacy.pkl")
        with open(legacy_path, "wb") as f:
            pickle.dump({"generation": 1, "seed": 3, "population": [], "history": []}, f)
        legacy = load_checkpoint(legacy_path, cfg)
        self.assertTrue(legacy.get("legacy_checkpoint"))
        # End-to-end deterministic continuation (fresh 3 generations vs interrupted at 2 and resumed to 3).
        from neural_sdf_trainer.evolution import train
        kw = dict(input_path=self.obj, preset="balanced", population=4, seed=23, samples=80,
                  validation_samples=24, epochs=2, hidden=8, max_depth=2, max_nodes=24, max_lods=3,
                  max_primitives=8, max_dictionary=8, time_limit=60, adaptive_probe_budget=48,
                  compute_ablation=False, verbose=False, refine_pareto_candidates=2,
                  optimizer_max_evals=24, optimizer_population=6, optimizer_context_samples=24,
                  active_learning_interval=1, active_learning_batch=4, active_learning_max_total=4,
                  topology_grid_res=6)
        r3 = train(TrainConfig(output_dir=os.path.join(self.tmp, "det_a"), generations=3, **kw))
        _ = train(TrainConfig(output_dir=os.path.join(self.tmp, "det_b"), generations=2, **kw))
        ck_b = os.path.join(self.tmp, "det_b", "checkpoint.pkl")
        self.assertTrue(os.path.exists(ck_b))
        with open(ck_b, "rb") as f:
            ck_state = pickle.load(f)
        self.assertEqual(ck_state.get("checkpoint_version"), CHECKPOINT_VERSION)
        for key in ("rng_state", "pareto_archive", "map_elites", "novelty_search", "mutation_bandit",
                    "dataset", "val_dataset", "population", "history", "neural_state"):
            self.assertIn(key, ck_state)
        r2r = train(TrainConfig(output_dir=os.path.join(self.tmp, "det_b"), generations=3,
                                resume_checkpoint=ck_b, **kw))
        self.assertEqual(r3["main_model"].compile_fldd(), r2r["main_model"].compile_fldd())
        for k in ("sdf_rms", "surface_max", "normal_mean_deg", "primitives", "instructions",
                  "serialized_bytes", "nodes", "lod_weighted_error", "topology_discrepancy"):
            self.assertAlmostEqual(float(r3["main_individual"].metrics.get(k, 0.0)),
                                   float(r2r["main_individual"].metrics.get(k, 0.0)), places=10)
        self.assertEqual(r3["main_individual"].tree.to_dict(), r2r["main_individual"].tree.to_dict())

    def test_config_validation_malformed_inputs_and_dashboard_payload(self):
        cfg = TrainConfig()
        self.assertEqual(validate_config(cfg), [])
        bad = TrainConfig(evolution_strategy="invalid", optimizer_population=0)
        errs = validate_config(bad)
        self.assertTrue(any("evolution_strategy" in e for e in errs))
        self.assertTrue(any("optimizer_population" in e for e in errs))
        from neural_sdf_trainer.evolution import train
        with self.assertRaises(ValueError):
            train(TrainConfig(input_path=self.obj, preset="not-a-preset", output_dir=os.path.join(self.tmp, "bad"),
                              generations=0, population=2, samples=64, verbose=False))
        with self.assertRaises(ValueError):
            MutationBandit(policy="not-a-policy")
        # Exhausted budget optimizers return safely.
        bounds = np.tile([-1.0, 1.0], (2, 1))
        res = CMAESOptimizer(population=4, seed=1).optimize(lambda x: float(np.sum(x * x)),
                                                           np.zeros(2), bounds, max_evals=1)
        self.assertTrue(math.isfinite(res.best_f))
        res_de = DifferentialEvolutionOptimizer(population=4, seed=1).optimize(
            lambda x: float(np.sum(x * x)), np.zeros(2), bounds, max_evals=2)
        self.assertTrue(math.isfinite(res_de.best_f))
        # Dashboard payload exposes advanced sections and new controls.
        from neural_sdf_trainer.visualize import DashboardState
        out_dir = os.path.join(self.tmp, "dash_adv")
        res_train = train(TrainConfig(input_path=self.obj, output_dir=out_dir, preset="balanced",
                                      population=3, generations=1, seed=4, samples=64, validation_samples=24,
                                      epochs=1, hidden=8, max_depth=1, max_nodes=9, max_lods=2,
                                      adaptive_probe_budget=16, compute_ablation=False, verbose=False,
                                      active_learning=False, optimizer_max_evals=12, optimizer_population=4,
                                      optimizer_context_samples=16, topology_grid_res=6, refine_pareto_candidates=1))
        st = DashboardState(model_dir=out_dir)
        payload = st.state_payload()
        for key in ("advanced", "optimization", "mutation_bandit", "archive", "map_elites",
                    "evaluation", "geometry", "compression", "lod_detail"):
            self.assertIn(key, payload)
        # Config controls are stored and serializable.
        parsed = json.loads(json.dumps(res_train["summary"], default=str))
        self.assertEqual(parsed["advanced"]["preset"], "balanced")
        self.assertIn("mutation_bandit", parsed)

    def test_existing_model_compatibility_and_export_roundtrip(self):
        # Existing committed artifact remains loadable and validates through the current compiler.
        mpath = os.path.join(ROOT, "models", "rabbit_evolved", "model.json")
        if os.path.exists(mpath):
            m = SDFModel.load_json(mpath)
            self.assertGreater(len(m.nodes), 100)
            self.assertGreaterEqual(m.max_lods, 5)
            ok, msg = m.validate_fldd()
            self.assertTrue(ok, msg)
        # Tiny advanced model exports valid FLDD/NEVS and JSON round-trips.
        from neural_sdf_trainer.evolution import train
        out_dir = os.path.join(self.tmp, "export_adv")
        res = train(TrainConfig(input_path=self.obj, output_dir=out_dir, preset="accuracy",
                                population=3, generations=1, seed=13, samples=64, validation_samples=24,
                                epochs=2, hidden=8, max_depth=2, max_nodes=24, max_lods=3,
                                adaptive_probe_budget=64, compute_ablation=False, verbose=False,
                                optimizer_max_evals=16, optimizer_population=4, optimizer_context_samples=16,
                                topology_grid_res=6, refine_pareto_candidates=1, active_learning=False))
        self.assertTrue(os.path.exists(res["files"]["model_nevs"]))
        self.assertTrue(os.path.exists(os.path.join(out_dir, "checkpoint_final.pkl")))
        model = SDFModel.load_json(res["files"]["model_json"])
        ok, msg = model.validate_fldd()
        self.assertTrue(ok, msg)
        pts = np.array([[0.0, 0.0, 0.0], [0.2, 0.1, -0.05], [0.4, 0.3, 0.2]])
        self.assertTrue(np.allclose(model.evaluate(pts), res["main_model"].evaluate(pts), atol=1e-5))
        mstats = model_stats(model)
        self.assertTrue(mstats["flld_valid"])
        self.assertEqual(mstats["serialized_bytes"], int(exact_model_sizes(model)["min_nevs_bytes"]))
        self.assertTrue(np.isfinite(mstats["gpu_eval_cost"]))
        self.assertGreater(int(mstats["active_path_instructions_max"]), 0)

    def test_dataset_solid_volume_balance_and_metrics(self):
        ds = generate_dataset(self.mesh, self.bvh, samples=128, seed=5, root_half=0.62)
        strat = ds["strategy"]
        self.assertIn(0, set(strat.tolist()))
        self.assertIn(5, set(strat.tolist()))
        vol_mask = (strat == 0) | (strat == 5)
        n_vol = int(np.count_nonzero(vol_mask))
        n_in = int(np.count_nonzero(strat == 5))
        n_out = int(np.count_nonzero(strat == 0))
        self.assertGreaterEqual(n_in, 10)
        self.assertGreaterEqual(n_out, 10)
        self.assertLessEqual(abs(n_in - n_out), max(2, int(0.2 * n_vol)))
        self.assertGreater(float(ds["solid_weight_fraction"]), 0.25)
        self.assertLess(float(ds["solid_weight_fraction"]), 0.45)
        weight = np.asarray(ds["weight"], dtype=np.float64)
        self.assertAlmostEqual(float(weight[vol_mask].sum() / weight.sum()),
                               float(ds["solid_weight_fraction"]), places=4)
        # Solid-volume metrics must expose wrong occupancy even when a model looks locally smooth.
        from neural_sdf_trainer.evolution import solid_accuracy_score, fit_node_correction
        box = PrimitiveNode(2, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3),
                            np.array([0.5, 0.5, 0.5, 0, 0, 0, 0, 0]))
        plane = PrimitiveNode(8, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3), np.zeros(8))
        def mk(root):
            model = SDFModel()
            model.nodes = [NodeRecord(center=np.zeros(3), half=0.62, parent=-1, first_child=-1, depth=0,
                                      kind=0, tree=ExprTree(root), flags=1)]
            model.max_lods = 1; model.lod_depth = [0]; model._ensure_bounds()
            return model
        good = evaluate_metrics(mk(box), ds, compute_normal=False)
        bad = evaluate_metrics(mk(plane), ds, compute_normal=False)
        for key in ("volume_rms", "volume_max", "interior_rms", "exterior_rms",
                    "sign_mismatch_rate", "interior_sign_error", "exterior_sign_error",
                    "volume_sign_accuracy"):
            self.assertIn(key, good)
            self.assertIn(key, bad)
        self.assertLessEqual(good["sign_mismatch_rate"], 0.03)
        self.assertGreater(bad["sign_mismatch_rate"], 0.25)
        self.assertGreater(float(bad["volume_rms"]), 3.0 * float(good["volume_rms"]))
        self.assertLess(float(bad["volume_sign_accuracy"]), 0.8)
        self.assertGreater(solid_accuracy_score(bad, 0.62), solid_accuracy_score(good, 0.62))
        # Weighted correction fit is finite and honors the solid/probe weight vector.
        rng = np.random.default_rng(1)
        pts = rng.uniform(-0.5, 0.5, (40, 3))
        tgt = 0.2 * pts[:, 0] + 0.05
        c, mx, wr = fit_node_correction(pts, tgt, np.zeros(3), 0.5, weights=np.ones(len(pts)))
        self.assertTrue(np.all(np.isfinite(c)))
        self.assertGreaterEqual(float(wr), 0.0)
        self.assertGreaterEqual(float(mx), 0.0)

    def test_neural_field_fits_solid_and_surface_not_only_surface(self):
        ds = generate_dataset(self.mesh, self.bvh, samples=160, seed=5, root_half=0.62,
                              sampling_version=3)
        field, info = train_neural_field(
            ds, root_half=0.62, epochs=120, seed=5, hidden=32, lr=0.008, device="cpu",
            loss_weights={"sdf": 1.0, "normal": 0.35, "eikonal": 0.08,
                          "curvature": 0.0, "sign": 0.35, "surface": 0.55})
        comps = info.get("loss_components_final", {})
        for key in ("sdf", "surface", "sign", "normal", "eikonal", "total"):
            self.assertIn(key, comps)
        self.assertLess(float(info["final_loss"]), float(info["initial_loss"]))
        self.assertGreaterEqual(float(info.get("solid_weight_fraction", 0.0)), 0.20)
        rng = np.random.default_rng(2)
        pts = rng.uniform(-0.62, 0.62, (1200, 3))
        sd, _ = self.bvh.signed_distance(pts)
        pred = field.sdf(pts)
        self.assertTrue(np.all(np.isfinite(pred)))
        far = np.abs(sd) > 0.10
        self.assertGreaterEqual(float(np.mean((pred[far] <= 0) == (sd[far] <= 0))), 0.95)
        deep_in = sd < -0.08
        deep_out = sd > 0.08
        self.assertGreaterEqual(float(np.mean(pred[deep_in] < 0.0)), 0.90)
        self.assertGreaterEqual(float(np.mean(pred[deep_out] > 0.0)), 0.90)

    def test_refinement_preserves_solid_volume_and_sign(self):
        from neural_sdf_trainer.evolution import (
            TrainConfig, Individual, refine_individual_spatial, ReferenceEvaluator,
            evaluate_metrics, _finalize_lods_and_bounds,
        )
        from neural_sdf_trainer.advanced.synthetic import make_synthetic_shapes
        from neural_sdf_trainer.mesh import load_obj, TriangleBVH, generate_dataset
        shapes = make_synthetic_shapes(os.path.join(self.tmp, "solid_shapes"))
        mesh = load_obj(shapes["sphere"])
        bvh = TriangleBVH(mesh)
        ds = generate_dataset(mesh, bvh, samples=200, seed=11, root_half=0.62, sampling_version=3)
        # Deliberately wrong solid volume: a plane half-space predicts ~half the volume incorrectly.
        plane = PrimitiveNode(8, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3), np.zeros(8))
        ind = Individual(tree=ExprTree(plane), dicts=[], nodes=[], uid=0)
        ind.root_node(0.62)
        cfg = TrainConfig(root_half=0.62, max_depth=2, max_nodes=48, error_target=0.01,
                          adaptive_probe_budget=1500, use_neural=False, enable_refinement=True)
        before = evaluate_metrics(ind.to_model(cfg), ds, compute_normal=False)
        self.assertGreater(before["sign_mismatch_rate"], 0.3)
        ref_eval = ReferenceEvaluator(bvh, budget=1500)
        added = refine_individual_spatial(ind, ds, cfg, ref_eval, np.random.default_rng(3),
                                          max_new_nodes=40, target_error=0.01)
        self.assertGreaterEqual(added, 8)
        self.assertGreater(ref_eval.used, 0)
        _finalize_lods_and_bounds(ind.to_model(cfg))
        after = evaluate_metrics(ind.to_model(cfg), ds, compute_normal=False)
        self.assertLess(after["sign_mismatch_rate"], 0.05)
        self.assertLess(after["interior_sign_error"], 0.05)
        self.assertLess(after["exterior_sign_error"], 0.05)
        self.assertLess(after["volume_rms"], 0.05)
        self.assertLessEqual(after["surface_max"], 0.08)
        rng = np.random.default_rng(4)
        pts = rng.uniform(-0.62, 0.62, (2500, 3))
        sd, _ = bvh.signed_distance(pts)
        pred = np.asarray(ind.to_model(cfg).evaluate(pts, terms=2), dtype=np.float64)
        self.assertLess(float(np.mean((pred <= 0) != (sd <= 0))), 0.03)
        far_out = sd > 0.12
        deep_in = sd < -0.12
        self.assertLess(float(np.mean(pred[far_out] <= 0.0)), 0.01)
        self.assertLess(float(np.mean(pred[deep_in] >= 0.0)), 0.01)

    def test_multi_generation_learning_improves_every_generation_monotonically(self):
        from neural_sdf_trainer.evolution import train
        out_dir = os.path.join(self.tmp, "multi_gen_learning")
        cfg = TrainConfig(input_path=self.obj, output_dir=out_dir, preset="baseline",
                          population=4, generations=4, seed=23, samples=120, validation_samples=40,
                          epochs=4, hidden=8, max_depth=2, max_nodes=24, max_lods=3,
                          max_primitives=8, max_dictionary=8, max_instructions=128,
                          time_limit=60, adaptive_probe_budget=64, compute_ablation=False,
                          verbose=False, refine_pareto_candidates=1, optimizer_max_evals=16,
                          optimizer_population=4, optimizer_context_samples=16, topology_grid_res=6)
        res = train(cfg)
        summary = res["summary"]
        history = summary["history"]
        self.assertGreaterEqual(summary["generations_completed"], 4)
        self.assertEqual(history[-1]["generation"], summary["generations_completed"])
        self.assertGreaterEqual(len(history), 5)
        # Each generation attempts new candidates while best-so-far error, balanced fitness,
        # accuracy, fewest-primitive structure and serialized size cannot regress.
        for prev, cur in zip(history[:-1], history[1:]):
            self.assertLessEqual(cur["best_sdf_rms"], prev["best_sdf_rms"] + 1e-9)
            self.assertLessEqual(cur["best_accuracy_score"], prev["best_accuracy_score"] + 1e-9)
            self.assertLessEqual(cur["best_fitness"], prev["best_fitness"] + 1e-9)
            self.assertLessEqual(cur["min_primitives"], prev["min_primitives"])
            self.assertLessEqual(cur["min_serialized_bytes"], prev["min_serialized_bytes"])
            self.assertLessEqual(cur["min_instructions"], prev["min_instructions"])
        # Actual learning happened across generations, not just non-worsening bookkeeping.
        self.assertTrue(
            history[-1]["best_fitness"] < history[0]["best_fitness"] - 1e-9
            or history[-1]["best_sdf_rms"] < history[0]["best_sdf_rms"] - 1e-9)
        self.assertTrue(any(bool(r.get("improved_fitness_vs_prev")) or bool(r.get("improved_sdf_rms_vs_prev"))
                            for r in history[1:]))
        self.assertLessEqual(float(summary["sdf_rms"]), float(history[0]["best_sdf_rms"]) + 1e-6)
        for key in ("primitives", "instructions", "nodes", "serialized_bytes"):
            self.assertIn(key, summary)
        # Mutation outcomes are fed back to the bandit (previously rewards were recorded on
        # already-consumed parents, leaving the mutation learner untrained).
        bandit = summary.get("mutation_bandit", {})
        self.assertGreater(int(bandit.get("total_attempts", 0)), 0)
        self.assertTrue(any(int(a.get("attempts", 0)) > 0 for a in bandit.get("arms", [])))
        self.assertGreater(len(summary.get("advanced", {}).get("mutation_history", [])), 0)

    def test_benchmark_summary_tools_and_synthetic_shapes(self):
        shapes = make_synthetic_shapes(os.path.join(self.tmp, "synthetic_all"))
        for required in ("sphere", "ellipsoid", "box", "rounded_box", "capsule", "cylinder", "torus",
                         "intersecting_primitives", "repeated_structures", "symmetric_geometry",
                         "thin_shell", "narrow_passage", "cavity", "disconnected_components", "high_curvature"):
            self.assertIn(required, shapes)
            self.assertTrue(os.path.exists(shapes[required]))
        rec = {"experiment": "x", "category": "c", "label": "X", "shape": "torus", "seed": 1,
               "wall_time_sec": 1.5, "metrics": {"sdf_rms": 0.1, "serialized_bytes": 1234, "fldd_bytes": 1000,
                                                  "primitives": 2, "instructions": 3, "lod_weighted_error": 0.2,
                                                  "topology_discrepancy": 0.1},
               "validation": {"sdf_rms": 0.12}, "candidate_count": 4, "pareto_archive_size": 2,
               "pareto_archive_coverage": 0.5, "map_elites_size": 1, "map_elites_coverage": 0.1,
               "history_last_hypervolume": 0.5, "evaluation_stats": {}, "optimization_stats": {},
               "active_learning_added": 0}
        rec2 = dict(rec); rec2["seed"] = 2; rec2["metrics"] = dict(rec["metrics"], sdf_rms=0.2)
        summary = {"generated": "now", "base_budget": {}, "seeds": [1, 2], "shapes": ["torus"],
                   "records": [rec, rec2], "aggregated": summarize_results([rec, rec2])}
        jp = os.path.join(self.tmp, "bench.json"); mp = os.path.join(self.tmp, "bench.md")
        write_benchmark_report(summary, jp, mp)
        self.assertTrue(os.path.exists(jp) and os.path.exists(mp))
        with open(jp) as jf:
            loaded = json.load(jf)
        self.assertEqual(len(loaded["aggregated"]), 1)
        self.assertAlmostEqual(loaded["aggregated"][0]["metrics"]["sdf_rms"]["median"], 0.15)
        self.assertGreater(loaded["aggregated"][0]["metrics"]["sdf_rms"]["std"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
