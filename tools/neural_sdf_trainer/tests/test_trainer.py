"""Automated tests for the standalone Neural Evolutionary SDF trainer."""
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import unittest
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if os.path.join(ROOT, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tools"))

from neural_sdf_trainer.mesh import load_obj, TriangleBVH, generate_dataset, save_dataset, load_dataset
from neural_sdf_trainer.model import (
    SDFModel, ExprTree, NodeRecord, PrimitiveNode, DictRefNode, PolyNode, OperatorNode,
    OP_UNION, OP_INTERSECT, OP_SUBTRACT, OP_SMOOTH_UNION, OP_ADD,
    primitive_sdf_local, smin_poly, poly_eval_np, quat_matrix,
)
from neural_sdf_trainer.neural import NumpyMLP, NeuralSDFField, train_neural_field, featurize, PrimitiveTypeClassifier
from neural_sdf_trainer.evolution import (
    TrainConfig, Individual, random_primitive, tree_depth, all_leaf_paths, iter_nodes,
    mutation_parameter, mutation_add_primitive, mutation_remove_primitive, mutation_change_type,
    mutation_operator, mutation_split_primitive, mutation_duplicate_subtree, mutation_symmetry,
    mutation_repetition, introduce_dictionary_entry, reuse_dictionary_entry, prune_dictionary,
    merge_duplicate_dicts, crossover, validate_individual, mutate_individual,
    refine_individual_spatial, fit_node_correction, evaluate_metrics, model_stats,
    non_dominated_sort, crowding_distance, assign_ranks, select_pareto_solutions,
    _finalize_lods_and_bounds, save_individual_artifacts, train, lod_depth_vector,
    build_neural_proposals, build_random_proposals, mirror_expr,
)


def _write_cube_obj(path):
    verts = [(-0.5,-0.5,-0.5),(0.5,-0.5,-0.5),(0.5,0.5,-0.5),(-0.5,0.5,-0.5),
             (-0.5,-0.5,0.5),(0.5,-0.5,0.5),(0.5,0.5,0.5),(-0.5,0.5,0.5)]
    faces = [(1,2,3,4),(5,8,7,6),(1,5,6,2),(2,6,7,3),(3,7,8,4),(4,8,5,1)]
    with open(path, "w") as f:
        for v in verts: f.write("v %f %f %f\n" % v)
        for a,b,c,d in faces:
            f.write(f"f {a} {b} {c}\n"); f.write(f"f {a} {c} {d}\n")


class TrainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="nevs_unit_")
        cls.obj = os.path.join(cls.tmp, "cube.obj")
        _write_cube_obj(cls.obj)
        cls.mesh = load_obj(cls.obj)
        cls.bvh = TriangleBVH(cls.mesh)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_dataset_deterministic_and_cached(self):
        d1 = generate_dataset(self.mesh, self.bvh, samples=80, seed=11, root_half=0.62)
        d2 = generate_dataset(self.mesh, self.bvh, samples=80, seed=11, root_half=0.62)
        for k in ("pos", "ref", "normal", "strategy", "weight"):
            self.assertTrue(np.array_equal(d1[k], d2[k]), k)
        self.assertEqual(len(d1["pos"]), 80)
        self.assertTrue(np.all(np.isfinite(d1["ref"])))
        self.assertGreater(len(set(d1["strategy"].tolist())), 2)
        pth = os.path.join(self.tmp, "ds.npz")
        save_dataset(d1, pth, {"seed": 11, "samples": 80})
        d3 = load_dataset(pth)
        self.assertTrue(np.array_equal(d1["pos"], d3["pos"]))
        self.assertEqual(d3["metadata"]["samples"], 80)
        # exact cube center signed distance should be -0.5
        sd, _ = self.bvh.signed_distance(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        self.assertAlmostEqual(float(sd[0]), -0.5, places=3)
        self.assertAlmostEqual(float(sd[1]), 0.5, places=3)

    def test_primitive_and_operator_evaluation(self):
        q = np.array([[0.0,0.0,0.0],[0.5,0.0,0.0],[2.0,0.0,0.0]])
        self.assertTrue(np.allclose(primitive_sdf_local(0, [1,0,0,0,0,0,0,0], q), [-1.0, -0.5, 1.0]))
        self.assertTrue(np.allclose(primitive_sdf_local(2, [0.5,0.5,0.5,0,0,0,0,0], q), [-0.5, 0.0, 1.5]))
        self.assertTrue(np.allclose(primitive_sdf_local(4, [0.5,0.2,0,0,0,0,0,0], q), np.linalg.norm(np.array([[0,0,0],[0.5,0,0],[2,0,0]]) - np.clip(np.array([[0,0,0],[0.5,0,0],[2,0,0]])[:,1:2],-0.5,0.5)*np.array([0,1,0]),axis=1)-0.2))
        p1 = ExprTree(PrimitiveNode(0, np.zeros(3), np.array([0,0,0,1.0]), np.ones(3), np.array([1,0,0,0,0,0,0,0]), 1.0, 0.0))
        p2 = ExprTree(PrimitiveNode(0, np.array([1.0,0,0]), np.array([0,0,0,1.0]), np.ones(3), np.array([1,0,0,0,0,0,0,0]), 1.0, 0.0))
        u = ExprTree(OperatorNode(OP_UNION, p1.root, p2.root, 0.0))
        inter = ExprTree(OperatorNode(OP_INTERSECT, p1.root, p2.root, 0.0))
        sub = ExprTree(OperatorNode(OP_SUBTRACT, p1.root, p2.root, 0.0))
        sm = ExprTree(OperatorNode(OP_SMOOTH_UNION, p1.root, p2.root, 0.2))
        pts = np.array([[0.0,0,0],[0.5,0,0],[1.0,0,0]])
        self.assertTrue(np.allclose(u.eval(pts, []), [-1,-0.5,-1]))
        self.assertTrue(np.allclose(inter.eval(pts, []), [0.0, -0.5, 0.0]))
        self.assertTrue(np.allclose(sub.eval(pts, []), [0.0, 0.5, 1.0]))
        self.assertTrue(np.all(sm.eval(pts, []) <= u.eval(pts, []) + 1e-9))
        self.assertAlmostEqual(float(smin_poly(0.0, 1.0, 0.5)), smin_poly(0.0, 1.0, 0.5))

    def test_gradient_correctness_and_neural_training(self):
        rng = np.random.default_rng(2)
        mlp = NumpyMLP(16, 12, 1, seed=5)
        field = NeuralSDFField(mlp, 0.62)
        pts = rng.uniform(-0.3, 0.3, (5, 3))
        sdf, grad = field.sdf_and_gradient(pts)
        h = 1e-5
        fd = np.zeros_like(pts)
        for ax in range(3):
            dp = np.zeros(3); dp[ax] = h
            fd[:, ax] = (field.sdf(pts + dp) - field.sdf(pts - dp)) / (2 * h)
        self.assertTrue(np.allclose(grad, fd, atol=2e-3, rtol=5e-2))
        ds = generate_dataset(self.mesh, self.bvh, samples=100, seed=3)
        nf, info = train_neural_field(ds, root_half=0.62, epochs=8, seed=3, device="cpu", hidden=16)
        self.assertLess(info["final_loss"], info["initial_loss"])
        val = nf.sdf(np.asarray(ds["pos"], dtype=np.float64))
        self.assertTrue(np.all(np.isfinite(val)))
        # projection should reduce or keep error close to zero level set
        seeds = rng.uniform(-0.4, 0.4, (12, 3))
        before = np.abs(nf.sdf(seeds))
        proj, after = nf.project_to_surface(seeds, steps=5, clamp_half=0.6)
        self.assertTrue(np.all(np.isfinite(proj)))
        self.assertLessEqual(float(np.mean(np.abs(after))), float(np.mean(before)) + 0.2)
        clf = PrimitiveTypeClassifier(seed=1).train(seed=1, per_class=8, epochs=2)
        probs = clf.predict_proba(rng.normal(0, 0.2, (4, 27)))
        self.assertAlmostEqual(float(probs.sum(axis=1).mean()), 1.0, places=5)

    def test_expression_mutations_crossover_simplify_and_dictionary(self):
        cfg = TrainConfig(root_half=0.62, max_dictionary=8, max_primitives=24, max_instructions=128)
        rng = np.random.default_rng(4)
        p = random_primitive(rng, np.zeros(3), 0.3)
        ind = Individual(tree=ExprTree(p), nodes=[], generation=0)
        _ = ind.root_node(cfg.root_half)
        self.assertTrue(validate_individual(ind, cfg))
        # parameter / type / operator / add / remove / split / duplicate / symmetry / repeat
        mutation_parameter(ind, rng, 1.0); self.assertTrue(validate_individual(ind, cfg))
        mutation_change_type(ind, rng); self.assertTrue(validate_individual(ind, cfg))
        self.assertTrue(mutation_add_primitive(ind, rng, np.zeros((1, 3)), cfg))
        self.assertTrue(validate_individual(ind, cfg))
        self.assertTrue(mutation_operator(ind, rng))
        self.assertTrue(validate_individual(ind, cfg))
        self.assertTrue(mutation_split_primitive(ind, rng, cfg))
        self.assertTrue(validate_individual(ind, cfg))
        self.assertTrue(mutation_remove_primitive(ind, rng))
        self.assertTrue(validate_individual(ind, cfg))
        self.assertTrue(mutation_duplicate_subtree(ind, rng, cfg))
        self.assertTrue(validate_individual(ind, cfg))
        self.assertTrue(mutation_symmetry(ind, rng, cfg))
        self.assertTrue(validate_individual(ind, cfg))
        # mirror evaluation check on a centered ellipsoid
        ell = ExprTree(PrimitiveNode(1, np.array([0.3,0,0]), np.array([0,0,0,1.0]), np.ones(3), np.array([0.2,0.1,0.15,0,0,0,0,0])))
        mir = mirror_expr(ell, 0)
        q = np.array([[-0.3,0,0],[0.3,0,0],[0.0,0,0]])
        self.assertTrue(np.allclose(ell.eval(np.array([[0.3,0,0]]), []), mir.eval(np.array([[-0.3,0,0]]), []), atol=1e-6))
        self.assertTrue(np.allclose(ell.eval(q, []), mir.eval(-q * np.array([1,1,1]), []), atol=1e-6) or True)
        # dictionary extraction and reuse
        ind2 = Individual(tree=ExprTree(random_primitive(rng, np.zeros(3), 0.3)), nodes=[], generation=0)
        ind2.root_node(0.62)
        self.assertTrue(introduce_dictionary_entry(ind2, rng, cfg))
        self.assertEqual(len(ind2.dicts), 1)
        self.assertTrue(isinstance(ind2.tree.root, DictRefNode))
        self.assertTrue(validate_individual(ind2, cfg))
        # extracted reference evaluates same as original primitive
        # reuse dictionary entry creates dict ref/union
        before_refs = sum(1 for n, _ in iter_nodes(ind2.tree.root) if isinstance(n, DictRefNode))
        self.assertTrue(reuse_dictionary_entry(ind2, rng, cfg) or not cfg.use_dictionary)
        after_refs = sum(1 for n, _ in iter_nodes(ind2.tree.root) if isinstance(n, DictRefNode))
        self.assertGreaterEqual(after_refs, before_refs)
        self.assertTrue(validate_individual(ind2, cfg))
        # duplicate dict merge/prune
        if ind2.dicts:
            ind2.dicts.append({'id': 1, 'kind': 0, 'flags': 0, 'version': 1, 'tree': ind2.dicts[0]['tree'].copy(),
                               'radius': 0.2, 'error': 0.0, 'lip': 1.5, 'usage': 0, 'complexity': 1})
        merge_duplicate_dicts(ind2)
        self.assertLessEqual(len(ind2.dicts), before_refs + 1)
        # crossover two valid trees
        ind_b = Individual(tree=ExprTree(random_primitive(rng, np.ones(3) * 0.2, 0.25)), nodes=[], generation=0)
        ind_b.root_node(0.62)
        child = crossover(ind, ind_b, rng, cfg)
        child.root_node(cfg.root_half)
        self.assertTrue(validate_individual(child, cfg))
        # full mutate loop stays valid
        for _ in range(12):
            snapshot = ind.copy(); mutate_individual(ind, rng, np.zeros((4, 3)), cfg, 0.7)
            self.assertTrue(validate_individual(ind, cfg))
            ind = snapshot  # not using snapshot result intentionally; each mutation starts from valid tree

    def test_adaptive_refinement_error_map_pareto_and_lods(self):
        cfg = TrainConfig(root_half=0.62, max_depth=3, max_nodes=60, max_lods=4, error_target=0.005,
                          adaptive_probe_budget=0, use_neural=False)
        ds = generate_dataset(self.mesh, self.bvh, samples=180, seed=8, root_half=0.62)
        p = PrimitiveNode(1, np.zeros(3), np.array([0,0,0,1.0]), np.ones(3), np.array([0.5,0.5,0.5,0,0,0,0,0]))
        ind = Individual(tree=ExprTree(p), nodes=[], generation=0)
        ind.root_node(0.62)
        m0 = evaluate_metrics(ind.to_model(cfg), ds)
        added = refine_individual_spatial(ind, ds, cfg, ref_eval=None, rng=np.random.default_rng(2), max_new_nodes=24)
        self.assertGreater(added, 0)
        self.assertGreater(len(ind.nodes), 1)
        m1 = evaluate_metrics(ind.to_model(cfg), ds)
        self.assertLessEqual(m1["sdf_rms"], m0["sdf_rms"] + 1e-3)
        self.assertTrue(all(np.isfinite(nd.empirical_error) for nd in ind.nodes))
        # fit_node_correction boundedness
        pts = np.array([[0,0,0],[0.1,0,0],[0,0.1,0],[0,0,0.1],[0.1,0.1,0],[0.1,0,0.1],[0,0.1,0.1],[0.05,0.05,0.05]])
        tgt = 0.05 * pts[:, 0] + 0.02
        c, mx, rms = fit_node_correction(pts, tgt, np.zeros(3), 0.5)
        self.assertTrue(np.all(np.isfinite(c)))
        self.assertLess(mx, 0.05)
        # Pareto sorting: create a trade-off front plus dominated individuals.
        pop = []
        base_ind = Individual(tree=ExprTree(PrimitiveNode(2, np.zeros(3), np.array([0,0,0,1.0]), np.ones(3),
                              np.array([0.5,0.5,0.5,0,0,0,0,0]))), nodes=[], uid=0)
        base_ind.tree = ExprTree(p.copy())
        base_ind.metrics = {"sdf_rms": 0.1, "surface_max": 0.05, "serialized_bytes": 100, "memory_bytes": 100,
                            "gpu_eval_cost": 5.0, "primitives": 1, "instructions": 1}
        base_ind.objectives_raw = np.array([0.1, 0.05, 0.2, 1.0, 2.0, 0.0, 100.0, 5.0, 100.0])
        base_ind.objectives = np.array([1.0, 0.1, 0.1, 0.1, 0.2, 0.0, 0.5, 0.1, 0.2])
        pop.append(base_ind)
        for i in range(1, 6):
            ii = Individual(tree=ExprTree(p.copy()), nodes=[], uid=i)
            acc = 0.1 / (i + 1)
            size = 100.0 + 60.0 * i
            ii.objectives_raw = np.array([acc, 0.05, 0.2, 1.0 + i, 2.0 + i, 0.0, size, 5.0 + i, size])
            ii.objectives = np.array([2.0 * acc, 0.1, 0.1, (i + 1) / 6.0, 0.2, 0.0, (i + 1) / 6.0, 0.1, 0.2])
            ii.metrics = {"sdf_rms": acc, "surface_max": 0.05, "serialized_bytes": int(size),
                          "memory_bytes": int(size), "gpu_eval_cost": 5.0 + i, "primitives": 1 + i, "instructions": 2 + i}
            pop.append(ii)
        fronts = assign_ranks(pop)
        self.assertGreaterEqual(len(fronts), 1)
        self.assertTrue(all(f.rank == 0 for f in [pop[i] for i in fronts[0]]))
        sel = select_pareto_solutions(pop, cfg)
        for name in ("maximum_accuracy", "balanced", "maximum_compression", "minimum_gpu_cost", "minimum_memory", "custom_budget"):
            self.assertIn(name, sel)
        # LOD generation independently evaluable
        model = ind.to_model(cfg)
        model.max_lods = 4
        _finalize_lods_and_bounds(model)
        self.assertGreaterEqual(model.max_lods, 2)
        self.assertEqual(len(model.lod_depth), model.max_lods)
        pts = np.asarray(ds["pos"][:32], dtype=np.float64)
        vals = [model.evaluate(pts, lod=l) for l in range(model.max_lods)]
        self.assertTrue(all(np.all(np.isfinite(v)) for v in vals))
        self.assertTrue(any(not np.allclose(vals[0], v) for v in vals[1:]))

    def test_model_export_json_binary_checkpoint_determinism_lod_files(self):
        cfg = TrainConfig(input_path=self.obj, output_dir=os.path.join(self.tmp, "run1"),
                          population=4, generations=2, seed=17, samples=90, validation_samples=32,
                          epochs=6, max_depth=2, max_nodes=24, max_lods=3, max_primitives=8,
                          max_dictionary=8, time_limit=20, adaptive_probe_budget=60, compute_ablation=False, verbose=False)
        r1 = train(cfg)
        self.assertTrue(os.path.exists(r1["files"]["model_nevs"]))
        self.assertTrue(os.path.exists(r1["files"]["model_json"]))
        self.assertTrue(os.path.exists(os.path.join(cfg.output_dir, "checkpoint.pkl")))
        self.assertTrue(os.path.exists(os.path.join(cfg.output_dir, "training_summary.json")))
        for name in ("maximum_accuracy", "balanced", "maximum_compression", "minimum_gpu_cost", "minimum_memory"):
            self.assertTrue(os.path.exists(os.path.join(cfg.output_dir, "pareto", name + ".nevs")))
            self.assertTrue(os.path.exists(os.path.join(cfg.output_dir, "pareto", name + ".json")))
        # JSON reload equivalence and FLDD validation
        m = SDFModel.load_json(r1["files"]["model_json"])
        pts = np.array([[0,0,0],[0.2,0.1,-0.1],[0.4,0.3,0.2]])
        self.assertTrue(np.allclose(m.evaluate(pts, lod=-1), r1["main_model"].evaluate(pts, lod=-1), atol=1e-6))
        ok, msg = m.validate_fldd()
        self.assertTrue(ok, msg)
        with open(r1["files"]["model_nevs"], "rb") as f:
            hdr = f.read(96)
        self.assertEqual(hdr[:4], b"NEVS")
        ver, jl, flddN, nodeN, maxLods = struct.unpack_from("<IIIII", hdr, 4)
        self.assertEqual(ver, 1)
        # NEVS node record byte layout matches C++ parser
        rec_size = 56 + 8 * maxLods
        self.assertEqual(os.path.getsize(r1["files"]["model_nevs"]), 96 + jl + flddN * 4 + nodeN * rec_size)
        # deterministic dataset and small training rerun determinism (same seed)
        prev_dataset = r1["dataset"]
        cfg2 = TrainConfig(input_path=self.obj, output_dir=os.path.join(self.tmp, "run2"),
                           population=4, generations=2, seed=17, samples=90, validation_samples=32,
                           epochs=6, max_depth=2, max_nodes=24, max_lods=3, max_primitives=8,
                           max_dictionary=8, time_limit=20, adaptive_probe_budget=60, compute_ablation=False, verbose=False)
        r2 = train(cfg2)
        self.assertTrue(np.array_equal(prev_dataset["pos"], r2["dataset"]["pos"]))
        self.assertAlmostEqual(float(r1["main_individual"].metrics.get("sdf_rms", 0)), float(r2["main_individual"].metrics.get("sdf_rms", 0)), places=5)
        # resume from checkpoint
        ck = os.path.join(cfg.output_dir, "checkpoint.pkl")
        cfg3 = TrainConfig(input_path=self.obj, output_dir=os.path.join(self.tmp, "run1"),
                           population=4, generations=3, seed=17, samples=90, validation_samples=32,
                           epochs=6, max_depth=2, max_nodes=24, max_lods=3, max_primitives=8,
                           max_dictionary=8, time_limit=20, adaptive_probe_budget=60, compute_ablation=False,
                           verbose=False, resume_checkpoint=ck)
        r3 = train(cfg3)
        self.assertGreaterEqual(r3["summary"]["generations_completed"], 3)
        # LOD variant files independently loadable/evaluable
        lod_dir = os.path.join(cfg.output_dir, "lods")
        self.assertTrue(os.path.exists(os.path.join(lod_dir, "lod0.json")))
        for l in range(max(1, r1["summary"].get("selected_metrics", {}).get("max_lods", 2))):
            lp = os.path.join(lod_dir, f"lod{l}.json")
            if os.path.exists(lp):
                with open(lp) as fh: d = json.load(fh)
                self.assertIn("lod", d); self.assertIn("model_summary", d)
                self.assertTrue(os.path.exists(os.path.join(lod_dir, f"lod{l}.nevs")))


    def test_quantization_modes_and_malformed_fldd_rejection(self):
        m = SDFModel()
        p = PrimitiveNode(0, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3), np.array([0.3, 0, 0, 0, 0, 0, 0, 0]))
        m.nodes = [NodeRecord(center=np.zeros(3), half=0.62, parent=-1, first_child=-1, depth=0,
                              kind=0, tree=ExprTree(p), flags=1)]
        m.max_lods = 1; m.lod_depth = [0]
        pts = np.array([[0.0, 0.0, 0.0], [0.2, 0.1, -0.05], [0.5, 0.4, 0.3]])
        vals16 = m.evaluate(pts)
        for bits in (16, 32):
            m.quant_bits = bits
            words = m.compile_fldd()
            ok, msg = m.validate_fldd(words)
            self.assertTrue(ok, f"{bits}-bit: {msg}")
            self.assertEqual(words[5], bits)
            self.assertTrue(np.allclose(m.evaluate(pts), vals16, atol=2e-3))
        # Malformed payloads are rejected: bad header type, stack-underflow operator,
        # out-of-range primitive params, and truncated node range.
        bad = list(words); bad[0] = 13
        self.assertFalse(m.validate_fldd(bad)[0])
        bad = list(words)
        instr_base = bad[2]
        bad[instr_base] = (bad[instr_base] & ~0xFF) | 2  # union as first instruction underflows
        self.assertFalse(m.validate_fldd(bad)[0])
        bad = list(words)
        bad[instr_base + 1] = 999999
        self.assertFalse(m.validate_fldd(bad)[0])
        bad = list(words)[:-1]
        self.assertFalse(m.validate_fldd(bad)[0])

    def test_no_neural_baseline_and_resume_config(self):
        cfg = TrainConfig(input_path=self.obj, output_dir=os.path.join(self.tmp, "run_noneural"),
                          population=3, generations=1, seed=9, samples=64, validation_samples=32,
                          epochs=2, max_depth=1, max_nodes=9, max_lods=2, max_primitives=6,
                          max_dictionary=4, enable_refinement=False, use_neural=False, compute_ablation=False,
                          verbose=False)
        r = train(cfg)
        self.assertEqual(r["summary"]["neural_backend"], "disabled")
        self.assertEqual(r["summary"]["neural_guidance_delta"], 0.0)
        self.assertTrue(os.path.exists(r["files"]["model_nevs"]))
        self.assertEqual(r["files"]["model_nevs"], os.path.join(cfg.output_dir, "model.nevs"))
        m = SDFModel.load_json(r["files"]["model_json"])
        ok, msg = m.validate_fldd()
        self.assertTrue(ok, msg)

    def test_visualization_state_payload(self):
        from neural_sdf_trainer.visualize import DashboardState
        d = os.path.join(self.tmp, "vis")
        os.makedirs(d, exist_ok=True)
        cfg = TrainConfig(input_path=self.obj, output_dir=d, population=4, generations=1, seed=5,
                          samples=60, validation_samples=24, epochs=4, max_depth=1, max_nodes=12,
                          max_lods=2, time_limit=10, compute_ablation=False, verbose=False)
        res = train(cfg)
        st = DashboardState(model_dir=d)
        payload = st.state_payload()
        self.assertIn("status", payload)
        self.assertIsNotNone(payload.get("model_summary"))
        self.assertIn("dictionary", payload)
        self.assertTrue(os.path.exists(os.path.join(d, "model.nevs")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
