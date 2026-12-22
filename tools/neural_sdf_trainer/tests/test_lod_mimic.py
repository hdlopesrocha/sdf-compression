"""Automated tests for the Neural LOD Mimic (per-octree-LOD neural distillation) trainer."""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if os.path.join(ROOT, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tools"))

from neural_sdf_trainer.mesh import load_obj, TriangleBVH, generate_dataset
from neural_sdf_trainer.model import SDFModel, PrimitiveNode, OperatorNode, PolyNode, FOLD_LIPSCHITZ_ELLIPSOID
from neural_sdf_trainer.neural import NumpyMLP, featurize, coupled_interp_loss_and_grads
from neural_sdf_trainer.lod_mimic import (
    LodMimicConfig, LodMimicStudentEnsemble,
    _student_dataset, train_lod_students, train_lod_mimic,
    evaluate_interpolation_metrics, evaluate_interpolation_lipschitz_metrics,
)
from neural_sdf_trainer.evolution import interp_lod_depth_vector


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


class LodMimicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="nlm_unit_")
        cls.obj = os.path.join(cls.tmp, "cube.obj")
        _write_cube_obj(cls.obj)
        cls.mesh = load_obj(cls.obj)
        cls.bvh = TriangleBVH(cls.mesh)
        cls.train_ds = generate_dataset(cls.mesh, cls.bvh, samples=80, seed=17, root_half=0.62)
        cls.val_ds = generate_dataset(cls.mesh, cls.bvh, samples=48, seed=29, root_half=0.62)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_student_dataset_ensemble_and_lod_weighting(self):
        cfg = LodMimicConfig(input_path=self.obj, output_dir=os.path.join(self.tmp, "students"),
                             root_half=0.62, seed=17, samples=80, validation_samples=48,
                             max_depth=2, max_lods=3, lod_heads=3, student_hidden=8,
                             student_epochs=5, student_lr=0.01, student_surface_samples=20,
                             student_near_samples=12, verbose=False)
        ds = _student_dataset(self.train_ds, self.bvh, cfg)
        self.assertGreaterEqual(len(ds["pos"]), 80)
        self.assertTrue(np.all(np.isfinite(ds["pos"])))
        self.assertTrue(np.all(np.isfinite(ds["ref"])))
        self.assertTrue(np.all(ds["weight"] > 0))
        self.assertEqual(ds["pos"].shape[1], 3)

        students, info = train_lod_students(self.train_ds, self.val_ds, self.bvh, cfg)
        self.assertIsInstance(students, LodMimicStudentEnsemble)
        self.assertEqual(len(students.heads), 3)
        self.assertEqual(info["lod_heads"], 3)
        self.assertEqual(info["lod_depths"], [0, 1, 2])
        self.assertEqual(len(info["lod_metrics"]), 3)
        scales = [m["near_scale"] for m in info["lod_metrics"]]
        self.assertGreater(scales[0], scales[-1])
        for m in info["lod_metrics"]:
            self.assertIn("train", m)
            self.assertIn("validation", m)
            for k in ("sdf_rms", "sdf_max", "surface_rms", "surface_max", "weighted_mse"):
                self.assertTrue(np.isfinite(m["validation"][k]), (m["lod"], k))
            self.assertGreater(m["train_loss_final"], 0.0)
        self.assertLess(info["lod_metrics"][0]["train_loss_final"],
                        info["lod_metrics"][0]["train_loss_initial"])

        pts = np.asarray([[0.0, 0.0, 0.0], [0.2, 0.1, -0.05], [-0.3, 0.22, 0.1]], dtype=np.float64)
        pred = students.predict(pts)
        for key in ("subdivision_prob", "expected_error", "sdf_heads"):
            self.assertIn(key, pred)
        self.assertEqual(pred["sdf_heads"].shape, (3, len(pts)))
        self.assertTrue(np.all(np.isfinite(pred["sdf_heads"])))
        self.assertTrue(np.all((0.0 <= pred["subdivision_prob"]) & (pred["subdivision_prob"] <= 1.0)))
        self.assertTrue(np.all(np.isfinite(pred["expected_error"])))
        self.assertTrue(np.allclose(students.sdf(pts, lod=0), pred["sdf_heads"][0], atol=1e-12))
        self.assertTrue(np.allclose(students.sdf(pts), pred["sdf_heads"].mean(axis=0), atol=1e-12))
        sd = students.state_dict()
        self.assertEqual(len(sd["heads"]), 3)
        self.assertEqual(sd["lod_depths"], [0, 1, 2])

    def test_tiny_training_lods_and_warm_start(self):
        out = os.path.join(self.tmp, "tiny")
        cfg = LodMimicConfig(
            input_path=self.obj, output_dir=out, seed=11,
            samples=64, validation_samples=32, max_depth=2, max_nodes=25, max_lods=3,
            lod_heads=3, student_hidden=8, student_epochs=4, student_lr=0.009,
            student_surface_samples=24, student_near_samples=16,
            root_clusters=2, root_opt_iters=20, adaptive_probe_budget=600,
            refinement_probes_per_child=9, error_target=1e-4,
            quant_bits=16, dataset_cache=False, verbose=False, time_limit=20.0,
        )
        res = train_lod_mimic(cfg)
        with open(os.path.join(out, "training_summary.json")) as sf:
            summary = json.load(sf)
        self.assertEqual(summary["project"], "neural_lod_mimic")
        self.assertEqual(summary["algorithm"], "neural_lod_mimic")
        self.assertEqual(summary["strategy"], "NEURAL_LOD_MIMIC")
        self.assertEqual(summary["method"]["runtime"],
                         "analytical FLDD type 14 (no neural inference at runtime)")
        self.assertEqual(summary["warm_start"], "")
        self.assertGreater(summary["refinement"]["nodes"], 1)
        self.assertEqual(len(summary["lod_metrics"]), 3)
        self.assertEqual(len(summary["student_lod_metrics"]), 3)
        self.assertEqual(summary["exact_serialized_bytes"], summary["selected_metrics"]["core_bytes"])
        self.assertLess(summary["lod_metrics"][-1]["surface_rms"],
                        summary["lod_metrics"][0]["surface_rms"])
        self.assertLess(summary["student_lod_metrics"][-1]["validation"]["surface_rms"],
                        summary["student_lod_metrics"][0]["validation"]["surface_rms"])
        self.assertTrue(np.isfinite(summary["student_average_surface_rms"]))
        self.assertTrue(np.isfinite(summary["neural_guidance_delta"]))
        for pth in ("model.nevs", "model.json", "training_summary.json",
                    "lod_mimic_dataset.npz", "validation.npz"):
            self.assertTrue(os.path.exists(os.path.join(out, pth)), pth)
        self.assertEqual(len(res["students"].heads), 3)
        model = SDFModel.load_json(os.path.join(out, "model.json"))
        ok, msg = model.validate_fldd()
        self.assertTrue(ok, msg)
        pts = np.asarray([[0.0, 0.0, 0.0], [0.2, 0.1, -0.05], [0.4, 0.25, 0.2]])
        self.assertTrue(np.all(np.isfinite(model.evaluate(pts, lod=2, terms=2))))
        for rec in summary["lod_metrics"]:
            lp = os.path.join(out, "lods", f"lod{rec['lod']}.nevs")
            lj = os.path.join(out, "lods", f"lod{rec['lod']}.json")
            self.assertTrue(os.path.exists(lp) and os.path.exists(lj))
            lm = SDFModel.load_json(lj)
            self.assertTrue(lm.validate_fldd()[0])
            self.assertTrue(np.all(np.isfinite(lm.evaluate(pts, terms=2))))

        # Warm-start path: reuses the prior hierarchy while retraining students and revalidating LODs.
        warm_out = os.path.join(self.tmp, "tiny_warm")
        wcfg = LodMimicConfig(
            input_path=self.obj, output_dir=warm_out, seed=11,
            samples=64, validation_samples=32, max_depth=2, max_nodes=25, max_lods=3,
            lod_heads=3, student_hidden=8, student_epochs=2, student_lr=0.009,
            student_surface_samples=24, student_near_samples=16,
            root_clusters=2, root_opt_iters=20, adaptive_probe_budget=100,
            refinement_probes_per_child=9, error_target=1e-4,
            warm_start_model=os.path.join(out, "model.json"),
            quant_bits=16, dataset_cache=False, verbose=False,
        )
        train_lod_mimic(wcfg)
        with open(os.path.join(warm_out, "training_summary.json")) as sf:
            wsummary = json.load(sf)
        self.assertEqual(wsummary["warm_start"], os.path.join(out, "model.json"))
        self.assertEqual(wsummary["root_fit"]["method"], "warm_start_prior")
        self.assertEqual(len(wsummary["lod_metrics"]), 3)
        self.assertTrue(os.path.exists(os.path.join(warm_out, "model.nevs")))
        for l in range(3):
            self.assertTrue(os.path.exists(os.path.join(warm_out, "lods", f"lod{l}.nevs")))

    def test_normal_aware_mode_and_normal_constrained_refit(self):
        out = os.path.join(self.tmp, "tiny_normal")
        cfg = LodMimicConfig(
            input_path=self.obj, output_dir=out, seed=11,
            samples=64, validation_samples=32, max_depth=2, max_nodes=25, max_lods=3,
            lod_heads=3, student_hidden=8, student_epochs=6, student_lr=0.012,
            student_surface_samples=24, student_near_samples=16,
            root_clusters=2, root_opt_iters=20, adaptive_probe_budget=600,
            refinement_probes_per_child=9, error_target=1e-4,
            quant_bits=16, dataset_cache=False, verbose=False, time_limit=20.0,
            normal_loss_weight=0.5, normal_refit_weight=0.15,
            normal_refit_surface_samples=300, normal_refit_near_samples=120,
            normal_refit_min_points=2, normal_refit_ridge=0.005,
            normal_refit_guard=1.15, normal_refit_seed=123,
        )
        res = train_lod_mimic(cfg)
        with open(os.path.join(out, "training_summary.json")) as sf:
            summary = json.load(sf)
        self.assertEqual(summary["algorithm"], "neural_lod_mimic_normal")
        self.assertEqual(summary["strategy"], "NEURAL_LOD_MIMIC_NORMAL")
        self.assertEqual(summary["project"], "neural_lod_mimic_normal")
        self.assertEqual(summary["neural"]["output_dim"], 4)
        self.assertAlmostEqual(summary["normal_loss_weight"], 0.5)
        self.assertGreater(len(summary["student_lod_metrics"]), 0)
        for m in summary["student_lod_metrics"]:
            self.assertIn("normal_mean_deg", m["validation"])
            self.assertTrue(np.isfinite(m["validation"]["normal_mean_deg"]))
        self.assertGreater(len(summary["lod_metrics"]), 0)
        self.assertIn("normal_refit", summary)
        self.assertGreaterEqual(summary["normal_refit"].get("fitted", 0), 1)
        self.assertEqual(len(res["students"].heads), 3)
        self.assertEqual(res["students"].heads[0].dims[-1], 4)
        model = SDFModel.load_json(os.path.join(out, "model.json"))
        ok, msg = model.validate_fldd()
        self.assertTrue(ok, msg)
        pts = np.asarray([[0.0, 0.0, 0.0], [0.2, 0.1, -0.05], [-0.3, 0.22, 0.1]])
        self.assertTrue(np.all(np.isfinite(model.evaluate(pts, lod=2, terms=2))))

    def test_lipschitz_penalty_numeric_gradients(self):
        rng = np.random.default_rng(3)
        pts = rng.uniform(-0.55, 0.55, size=(9, 3))
        mlp = NumpyMLP(16, 6, 4, seed=7, depth=2)
        lw = rng.uniform(0.2, 1.5, size=len(pts))
        ew = rng.uniform(0.1, 1.0, size=len(pts))
        kw = dict(root_half=0.62, lip_weights=lw, eik_weights=ew, cap=0.85, lip_weight=0.8, eik_weight=0.4)
        X = featurize(pts, 0.62)
        loss, grads = mlp.lipschitz_penalty(X, pts, **kw)
        self.assertTrue(np.isfinite(loss))
        eps = 1e-6
        max_err = 0.0
        for li in range(3):
            for arr, grad in ((mlp.W[li], grads[li][0]), (mlp.b[li], grads[li][1])):
                for idx in np.ndindex(arr.shape):
                    orig = arr[idx]
                    arr[idx] = orig + eps
                    lp, _ = mlp.lipschitz_penalty(X, pts, **kw)
                    arr[idx] = orig - eps
                    lm, _ = mlp.lipschitz_penalty(X, pts, **kw)
                    arr[idx] = orig
                    max_err = max(max_err, abs((lp - lm) / (2.0 * eps) - grad[idx]))
        self.assertLess(max_err, 1e-5)

    def test_lipschitz_mode_windowed_root_and_refit(self):
        out = os.path.join(self.tmp, "tiny_lipschitz")
        cfg = LodMimicConfig(
            input_path=self.obj, output_dir=out, seed=11,
            samples=72, validation_samples=40, max_depth=2, max_nodes=30, max_lods=3,
            lod_heads=3, student_hidden=8, student_epochs=4, student_lr=0.012,
            student_surface_samples=24, student_near_samples=16,
            root_clusters=2, root_opt_iters=20, adaptive_probe_budget=500,
            refinement_probes_per_child=9, error_target=1e-4,
            quant_bits=16, dataset_cache=False, verbose=False, time_limit=20.0,
            normal_loss_weight=0.5, normal_refit_weight=0.15,
            normal_refit_surface_samples=200, normal_refit_near_samples=80,
            normal_refit_min_points=2, normal_refit_ridge=0.005,
            normal_refit_guard=1.15, normal_refit_seed=123,
            lipschitz_mode=True, lipschitz_loss_weight=1.0, lipschitz_eikonal_weight=0.25,
            lipschitz_cap=1.0, normal_unit_weight=0.1, lipschitz_refit_weight=10.0,
            lipschitz_refit_iters=3, lipschitz_domain_samples=60,
            lipschitz_root_ellipsoid=True, lipschitz_residual_window=True,
            lipschitz_lattice_samples=True,
        )
        res = train_lod_mimic(cfg)
        with open(os.path.join(out, "training_summary.json")) as sf:
            summary = json.load(sf)
        self.assertEqual(summary["algorithm"], "neural_lod_mimic_lipschitz")
        self.assertEqual(summary["strategy"], "NEURAL_LOD_MIMIC_LIPSCHITZ")
        self.assertEqual(summary["project"], "neural_lod_mimic_lipschitz")
        self.assertTrue(summary["lipschitz_mode"])
        self.assertIn("lipschitz", summary)
        self.assertTrue(summary["lipschitz_root_projection"].get("applied", False))
        self.assertGreater(summary["lipschitz_root_projection"].get("flagged", 0), 0)
        self.assertIn("gradient_before", summary["normal_refit"])
        self.assertIn("gradient_after_samples", summary["normal_refit"])
        self.assertGreaterEqual(summary["normal_refit"].get("fitted", 0), 1)
        self.assertEqual(len(res["students"].heads), 3)
        self.assertEqual(res["students"].heads[0].dims[-1], 4)
        model = SDFModel.load_json(os.path.join(out, "model.json"))
        ok, msg = model.validate_fldd()
        self.assertTrue(ok, msg)
        # Root ellipsoids are conservative 1-Lipschitz primitives.
        def walk(n):
            if isinstance(n, PrimitiveNode):
                if n.type == 1:
                    self.assertTrue(int(n.fold_flags) & FOLD_LIPSCHITZ_ELLIPSOID)
                    self.assertLessEqual(abs(float(n.amp)), 1.0 + 1e-9)
            elif isinstance(n, OperatorNode):
                walk(n.left); walk(n.right)
        walk(model.nodes[0].tree.root)
        # Every quadratic residual node is windowed and carries descriptor flag 128 in FLDD.
        poly_nodes = [nd for nd in model.nodes if nd.kind == 2 and nd.tree is not None and isinstance(nd.tree.root, PolyNode)]
        self.assertTrue(poly_nodes)
        self.assertTrue(all(nd.residual_window for nd in poly_nodes))
        words = model.compile_fldd()
        desc_base = int(words[1])
        for i, nd in enumerate(model.nodes):
            if nd.kind == 2 and nd.residual_window:
                flags = (int(words[desc_base + 12 * i]) >> 8) & 0xFF
                self.assertTrue(flags & 128, i)
        pts = np.asarray([[0.0, 0.0, 0.0], [0.2, 0.1, -0.05], [-0.3, 0.22, 0.1]])
        self.assertTrue(np.all(np.isfinite(model.evaluate(pts, lod=2, terms=2))))


    def test_interp_lod_depth_schedule(self):
        self.assertEqual(interp_lod_depth_vector(6, 6), [0, 2, 3, 4, 5, 6])
        self.assertEqual(interp_lod_depth_vector(3, 2), [0, 1, 2])
        self.assertEqual(interp_lod_depth_vector(1, 4), [0])
        for max_lods, depth in [(2, 6), (3, 6), (4, 6), (5, 6), (6, 6), (3, 3), (4, 3), (5, 4)]:
            sched = interp_lod_depth_vector(max_lods, depth)
            self.assertEqual(len(sched), min(max_lods, depth + 1))
            self.assertEqual(sched[0], 0)
            self.assertEqual(sched[-1], depth)
            self.assertTrue(all(sched[i] < sched[i + 1] for i in range(len(sched) - 1)))

    def test_coupled_interpolation_objective_numeric_gradients(self):
        rng = np.random.default_rng(5)
        pts = rng.uniform(-0.5, 0.5, size=(8, 3))
        X = featurize(pts, 0.62)
        Y = rng.normal(0.0, 0.2, size=(len(pts), 1))
        normals = rng.normal(0.0, 1.0, size=(len(pts), 3))
        nweights = np.where(np.arange(len(pts)) % 2 == 0, 1.0, 0.0)
        heads = [NumpyMLP(16, 4, 4, seed=11, depth=2), NumpyMLP(16, 4, 4, seed=29, depth=2)]
        hweights = [rng.uniform(0.6, 1.4, size=(len(pts), 1)),
                    rng.uniform(0.6, 1.4, size=(len(pts), 1))]
        kw = dict(
            root_half=0.62, normal_targets=normals, normal_weights=nweights,
            normal_loss_weight=0.4, normal_unit_weight=0.1,
            lipschitz_weight=0.7, lipschitz_eikonal_weight=0.2, lipschitz_cap=0.9,
            interp_weight=0.6, interp_alphas=[0.25, 0.5, 0.75], l2=1e-5,
        )
        loss, grads = coupled_interp_loss_and_grads(heads, X, Y, hweights, pts, **kw)
        self.assertTrue(np.isfinite(loss))
        eps = 1e-6
        max_err = 0.0
        for hi, head in enumerate(heads):
            for li in range(3):
                for arr, grad in ((head.W[li], grads[hi][li][0]), (head.b[li], grads[hi][li][1])):
                    for idx in np.ndindex(arr.shape):
                        orig = arr[idx]
                        arr[idx] = orig + eps
                        lp, _ = coupled_interp_loss_and_grads(heads, X, Y, hweights, pts, **kw)
                        arr[idx] = orig - eps
                        lm, _ = coupled_interp_loss_and_grads(heads, X, Y, hweights, pts, **kw)
                        arr[idx] = orig
                        max_err = max(max_err, abs((lp - lm) / (2.0 * eps) - grad[idx]))
        self.assertLess(max_err, 2e-5)
        # Interpolation weight must strictly affect the coupled objective.
        kw0 = dict(kw); kw0["interp_weight"] = 0.0
        loss0, _ = coupled_interp_loss_and_grads(heads, X, Y, hweights, pts, **kw0)
        self.assertNotAlmostEqual(loss, loss0, places=8)

    def test_interpolation_aware_mode_training_and_metrics(self):
        out = os.path.join(self.tmp, "tiny_interp")
        cfg = LodMimicConfig(
            input_path=self.obj, output_dir=out, seed=11,
            samples=72, validation_samples=40, max_depth=2, max_nodes=30, max_lods=3,
            lod_heads=3, student_hidden=8, student_epochs=4, student_lr=0.012,
            student_surface_samples=24, student_near_samples=16,
            root_clusters=2, root_opt_iters=20, adaptive_probe_budget=500,
            refinement_probes_per_child=9, error_target=1e-4,
            quant_bits=16, dataset_cache=False, verbose=False, time_limit=20.0,
            normal_loss_weight=0.5, normal_refit_weight=0.15,
            normal_refit_surface_samples=200, normal_refit_near_samples=80,
            normal_refit_min_points=2, normal_refit_ridge=0.005,
            normal_refit_guard=1.15, normal_refit_seed=123,
            lipschitz_mode=True, lipschitz_loss_weight=1.0, lipschitz_eikonal_weight=0.25,
            lipschitz_cap=1.0, normal_unit_weight=0.1, lipschitz_refit_weight=10.0,
            lipschitz_refit_iters=3, lipschitz_domain_samples=60,
            lipschitz_root_ellipsoid=True, lipschitz_residual_window=False,
            lipschitz_lattice_samples=True,
            interp_mode=True, interp_weight=0.5, interp_epochs=3, interp_lr=0.012,
            interp_alphas=3, interp_refit_weight=0.15, interp_endpoint_weight=0.2,
            interp_refit_passes=2, interp_eval_alphas=5,
        )
        res = train_lod_mimic(cfg)
        with open(os.path.join(out, "training_summary.json")) as sf:
            summary = json.load(sf)
        self.assertEqual(summary["algorithm"], "neural_lod_mimic_lipschitz_interp")
        self.assertEqual(summary["strategy"], "NEURAL_LOD_MIMIC_LIPSCHITZ_INTERP")
        self.assertEqual(summary["project"], "neural_lod_mimic_lipschitz_interp")
        self.assertTrue(summary["interpolation_mode"])
        self.assertIn("interpolation", summary)
        self.assertEqual(summary["interpolation"]["refitPasses"], 2)
        self.assertEqual(summary["normal_refit"]["interp_refit_passes"], 2)
        self.assertEqual(len(summary["normal_refit"]["interp_pass_stats"]), 2)
        self.assertGreater(len(summary["interpolation_metrics"]["pairs"]), 0)
        self.assertGreater(len(summary["interpolation_metrics"]["alphas"]), 0)
        self.assertIn("beforeRefit", summary["interpolation"])
        self.assertIn("afterRefit", summary["interpolation"])
        self.assertIn("studentMetrics", summary["interpolation"])
        self.assertIn("lipschitzAudit", summary["interpolation"])
        self.assertTrue(summary["neural"]["interp_mode"])
        self.assertGreater(len(summary["neural"]["interp_alphas"]), 0)
        self.assertIn("before", summary["neural"]["interp_metrics"])
        self.assertIn("after", summary["neural"]["interp_metrics"])
        self.assertIn("interpolation_lipschitz", summary)
        self.assertIn("lipschitz_condition_satisfied", summary["interpolation_lipschitz"])
        self.assertIn("interpolationAudit", summary["lipschitz"])
        self.assertEqual(len(res["students"].heads), 3)
        model = SDFModel.load_json(os.path.join(out, "model.json"))
        ok, msg = model.validate_fldd()
        self.assertTrue(ok, msg)
        self.assertTrue(model.metadata.get("interpolationMode"))
        self.assertIn("interpolation", model.metadata)
        self.assertIn("lodCutoffs", model.metadata["interpolation"])
        self.assertEqual(model.metadata["interpolation"]["lodCutoffs"], list(model.lod_depth))
        self.assertEqual(model.lod_depth[0], 0)
        self.assertEqual(model.lod_depth[-1], model.max_depth)
        self.assertFalse(bool(summary.get("lipschitz_linear_blend", False)))
        self.assertIn("domain_weight", summary["normal_refit"])
        self.assertIn("domainWeight", summary["lipschitz"])
        pts = np.asarray([[0.0, 0.0, 0.0], [0.2, 0.1, -0.05], [-0.3, 0.22, 0.1], [0.1, -0.2, 0.15]])
        # Continuous LOD timeline equals exact linear blends of adjacent LOD fields.
        mid = model.evaluate_lod_time(pts, 0.37, terms=2)
        self.assertTrue(np.all(np.isfinite(mid)))
        fa = model.evaluate(pts, lod=0, terms=2)
        fb = model.evaluate(pts, lod=1, terms=2)
        self.assertTrue(np.allclose(mid, 0.63 * fa + 0.37 * fb, atol=1e-10))
        self.assertTrue(np.allclose(model.evaluate_lod_time(pts, 999.0, terms=2),
                                    model.evaluate(pts, lod=2, terms=2), atol=1e-10))
        val = {"pos": pts, "ref": model.evaluate(pts, lod=2, terms=2),
               "weight": np.ones(len(pts)), "proximity": np.zeros(len(pts))}
        im = evaluate_interpolation_metrics(model, val, cfg, eval_alphas=3)
        self.assertEqual(im["lods"], 3)
        self.assertGreater(len(im["pairs"]), 0)
        il = evaluate_interpolation_lipschitz_metrics(model, pts, alphas=[0.5])
        self.assertIn("grad_norm_max", il)
        self.assertGreaterEqual(il["grad_norm_max"], 0.0)

    def test_evolutionary_nlm_mode_and_metadata(self):
        base_out = os.path.join(self.tmp, "evo_base")
        base_cfg = LodMimicConfig(
            input_path=self.obj, output_dir=base_out, seed=7,
            samples=72, validation_samples=40, max_depth=2, max_nodes=30, max_lods=3,
            lod_heads=3, student_hidden=8, student_epochs=3, student_lr=0.012,
            student_surface_samples=24, student_near_samples=16,
            root_clusters=2, root_opt_iters=20, adaptive_probe_budget=400,
            refinement_probes_per_child=9, error_target=1e-4,
            quant_bits=16, dataset_cache=False, verbose=False, time_limit=20.0,
        )
        train_lod_mimic(base_cfg)
        out = os.path.join(self.tmp, "evo_nlm")
        cfg = LodMimicConfig(
            input_path=self.obj, output_dir=out, seed=7,
            samples=72, validation_samples=40, max_depth=2, max_nodes=30, max_lods=3,
            lod_heads=3, student_hidden=8, student_epochs=3, student_lr=0.012,
            student_surface_samples=24, student_near_samples=16,
            root_clusters=2, root_opt_iters=20, adaptive_probe_budget=100,
            refinement_probes_per_child=9, error_target=1e-4,
            quant_bits=16, dataset_cache=False, verbose=False, time_limit=20.0,
            warm_start_model=os.path.join(base_out, "model.json"),
            evolutionary_nlm=True,
            interp_weight=0.5, interp_epochs=2, interp_lr=0.012, interp_alphas=3,
            interp_refit_weight=0.15, interp_endpoint_weight=0.2,
            interp_eval_alphas=3, interp_refit_passes=1,
            normal_refit_surface_samples=150,
            normal_refit_near_samples=60, normal_refit_min_points=2,
            lipschitz_refit_iters=2, lipschitz_domain_samples=40,
        )
        res = train_lod_mimic(cfg)
        with open(os.path.join(out, "training_summary.json")) as sf:
            summary = json.load(sf)
        self.assertEqual(summary["project"], "neural_evolutionary_lod_mimic")
        self.assertEqual(summary["algorithm"], "neural_evolutionary_lod_mimic")
        self.assertEqual(summary["strategy"], "NEURAL_EVOLUTIONARY_LOD_MIMIC")
        self.assertTrue(summary["evolutionary_nlm_mode"])
        self.assertEqual(summary["base_model"], "neural_evolutionary")
        self.assertTrue(summary["interpolation_mode"])
        self.assertTrue(summary["lipschitz_mode"])
        self.assertEqual(summary["warm_start"], os.path.join(base_out, "model.json"))
        interp = summary["interpolation"]
        self.assertEqual(interp["baseModel"], "neural_evolutionary")
        self.assertTrue(interp["allNlmTechniques"])
        self.assertEqual(interp["spatialBlend"], "smoothstep")
        self.assertEqual(interp["refitPasses"], 1)
        self.assertGreater(len(interp["lodCutoffs"]), 0)
        self.assertEqual(len(summary["interpolation_metrics"]["pairs"]), 2)
        self.assertFalse(bool(summary["lipschitz_linear_blend"]))
        self.assertIn("lipschitz_descriptor_lip", summary)
        self.assertTrue(summary["lipschitz_descriptor_covers_empirical"])
        self.assertEqual(len(res["students"].heads), 3)
        model = SDFModel.load_json(os.path.join(out, "model.json"))
        ok, msg = model.validate_fldd()
        self.assertTrue(ok, msg)
        self.assertEqual(model.metadata["algorithm"], "neural_evolutionary_lod_mimic")
        self.assertTrue(model.metadata.get("evolutionaryNlmMode"))
        self.assertEqual(model.metadata.get("baseModel"), "neural_evolutionary")
        self.assertEqual(model.metadata["interpolation"]["baseModel"], "neural_evolutionary")
        self.assertEqual(interp["lodCutoffs"], list(model.lod_depth))
        self.assertTrue(model.metadata["interpolation"]["allNlmTechniques"])
        self.assertFalse(bool(model.linear_blend))
        pts = np.asarray([[0.0, 0.0, 0.0], [0.2, 0.1, -0.05], [0.1, -0.2, 0.15]])
        mid = model.evaluate_lod_time(pts, 0.25, terms=2)
        self.assertTrue(np.allclose(mid, 0.75 * model.evaluate(pts, lod=0, terms=2)
                                    + 0.25 * model.evaluate(pts, lod=1, terms=2), atol=1e-10))

    def test_mixed_shape_root_mode_and_metadata(self):
        base_out = os.path.join(self.tmp, "mixed_base")
        base_cfg = LodMimicConfig(
            input_path=self.obj, output_dir=base_out, seed=11,
            samples=72, validation_samples=40, max_depth=2, max_nodes=30, max_lods=3,
            lod_heads=3, student_hidden=8, student_epochs=3, student_lr=0.012,
            student_surface_samples=24, student_near_samples=16,
            root_clusters=2, root_opt_iters=20, adaptive_probe_budget=300,
            refinement_probes_per_child=9, error_target=1e-4,
            quant_bits=16, dataset_cache=False, verbose=False, time_limit=20.0,
        )
        train_lod_mimic(base_cfg)
        out = os.path.join(self.tmp, "mixed_nlm")
        cfg = LodMimicConfig(
            input_path=self.obj, output_dir=out, seed=11,
            samples=72, validation_samples=40, max_depth=2, max_nodes=30, max_lods=3,
            lod_heads=3, student_hidden=8, student_epochs=3, student_lr=0.012,
            student_surface_samples=24, student_near_samples=16,
            root_opt_iters=30, mixed_root_surface_samples=20,
            adaptive_probe_budget=100, refinement_probes_per_child=9, error_target=1e-4,
            quant_bits=16, dataset_cache=False, verbose=False, time_limit=20.0,
            warm_start_model=os.path.join(base_out, "model.json"),
            evolutionary_mixed_nlm=True,
            interp_weight=0.5, interp_epochs=2, interp_lr=0.012, interp_alphas=3,
            interp_refit_weight=0.15, interp_endpoint_weight=0.2,
            interp_eval_alphas=3, interp_refit_passes=1,
            normal_refit_surface_samples=150,
            normal_refit_near_samples=60, normal_refit_min_points=2,
            lipschitz_refit_iters=2, lipschitz_domain_samples=40,
        )
        res = train_lod_mimic(cfg)
        with open(os.path.join(out, "training_summary.json")) as sf:
            summary = json.load(sf)
        self.assertEqual(summary["project"], "neural_evolutionary_mixed_lod_mimic")
        self.assertEqual(summary["algorithm"], "neural_evolutionary_mixed_lod_mimic")
        self.assertEqual(summary["strategy"], "NEURAL_EVOLUTIONARY_MIXED_LOD_MIMIC")
        self.assertTrue(summary["evolutionary_nlm_mode"])
        self.assertTrue(summary["evolutionary_mixed_nlm_mode"])
        self.assertEqual(summary["root_shape_mode"], "mixed_shapes")
        self.assertTrue(summary["root_uses_scale_rotation"])
        self.assertEqual(summary["base_model"], "neural_evolutionary")
        self.assertEqual(len(summary["root_primitive_types"]), 17)
        root_fit = summary["root_fit"]
        self.assertEqual(root_fit["method"], "mixed_shape_deterministic_hill_climb")
        self.assertEqual(root_fit["primitive_count"], 17)
        self.assertTrue(root_fit["all_basic_types_used"])
        self.assertEqual(set(root_fit["primitive_type_counts"]), {
            "sphere", "ellipsoid", "box", "rounded_box", "capsule",
            "cylinder", "cone", "torus", "plane",
        })
        self.assertGreaterEqual(root_fit["nonuniform_scale_primitives"], 1)
        self.assertGreaterEqual(root_fit["rotated_primitives"], 1)
        self.assertEqual(summary["interpolation"]["rootShapeMode"], "mixed_shapes")
        self.assertTrue(summary["lipschitz_descriptor_covers_empirical"])
        self.assertEqual(len(summary["interpolation_metrics"]["pairs"]), 2)
        model = SDFModel.load_json(os.path.join(out, "model.json"))
        ok, msg = model.validate_fldd()
        self.assertTrue(ok, msg)
        self.assertEqual(model.metadata["algorithm"], "neural_evolutionary_mixed_lod_mimic")
        self.assertTrue(model.metadata.get("evolutionaryMixedNlmMode"))
        self.assertEqual(model.metadata.get("rootShapeMode"), "mixed_shapes")
        self.assertTrue(model.metadata.get("rootUsesScaleRotation"))
        prims = []
        def collect(n):
            if isinstance(n, PrimitiveNode):
                prims.append(n)
            elif isinstance(n, OperatorNode):
                collect(n.left); collect(n.right)
        collect(model.nodes[0].tree.root)
        self.assertEqual(len(prims), 17)
        self.assertEqual(set(int(p.type) for p in prims), set(range(9)))
        self.assertTrue(any(np.max(np.abs(p.scale - 1.0)) > 0.02 for p in prims))
        self.assertTrue(any(abs(abs(float(p.quat[3])) - 1.0) > 0.02 for p in prims))
        self.assertTrue(all((int(p.fold_flags) & FOLD_LIPSCHITZ_ELLIPSOID) for p in prims if int(p.type) == 1))
        self.assertTrue(summary["lipschitz_root_projection"]["applied"])
        self.assertEqual(summary["lipschitz_root_projection"]["flagged"], 3)
        self.assertEqual(summary["lipschitz"]["rootProjection"]["primitive_counts"]["plane"], 1)
        self.assertLessEqual(summary["lipschitz_root_projection"]["root_gradient"]["grad_norm_max"], 1.05)
        self.assertEqual(len(res["students"].heads), 3)

    def test_skeleton_root_mode_and_metadata(self):
        from neural_sdf_trainer.skeleton import build_rabbit_skeleton
        sk = build_rabbit_skeleton()
        self.assertEqual(len(sk["joints"]), 69)
        self.assertEqual(len(sk["bones"]), 68)
        self.assertEqual(len(sk["vertebral_column"]), 19)
        self.assertEqual(sk["summary"]["vertebra_count"], 19)
        self.assertEqual(sk["summary"]["rib_pair_count"], 5)
        self.assertTrue(sk["summary"]["all_basic_types_used"])
        self.assertIn("head", sk["pose"])
        self.assertIn("forelimbs", sk["pose"])
        self.assertIn("hindlimbs", sk["pose"])
        for side in ("L", "R"):
            for joint in ("shoulder", "elbow", "wrist"):
                self.assertIn(joint, sk["pose"]["forelimbs"][side])
            for joint in ("hip", "knee", "hock"):
                self.assertIn(joint, sk["pose"]["hindlimbs"][side])
        self.assertGreaterEqual(len(sk["animation_rules"]), 10)

        base_out = os.path.join(self.tmp, "skeleton_base")
        base_cfg = LodMimicConfig(
            input_path=self.obj, output_dir=base_out, seed=13,
            samples=72, validation_samples=40, max_depth=2, max_nodes=30, max_lods=3,
            lod_heads=3, student_hidden=8, student_epochs=3, student_lr=0.012,
            student_surface_samples=24, student_near_samples=16,
            root_clusters=2, root_opt_iters=20, adaptive_probe_budget=300,
            refinement_probes_per_child=9, error_target=1e-4,
            quant_bits=16, dataset_cache=False, verbose=False, time_limit=20.0,
        )
        train_lod_mimic(base_cfg)
        out = os.path.join(self.tmp, "skeleton_nlm")
        cfg = LodMimicConfig(
            input_path=self.obj, output_dir=out, seed=13,
            samples=72, validation_samples=40, max_depth=2, max_nodes=30, max_lods=3,
            lod_heads=3, student_hidden=8, student_epochs=3, student_lr=0.012,
            student_surface_samples=24, student_near_samples=16,
            root_opt_iters=40, skeleton_root_surface_samples=20,
            skeleton_max_anchor_offset=0.12, skeleton_anchor_weight=0.015,
            adaptive_probe_budget=100, refinement_probes_per_child=9, error_target=1e-4,
            quant_bits=16, dataset_cache=False, verbose=False, time_limit=20.0,
            warm_start_model=os.path.join(base_out, "model.json"),
            evolutionary_nlm=True, evolutionary_skeleton_nlm=True,
            interp_weight=0.5, interp_epochs=2, interp_lr=0.012, interp_alphas=3,
            interp_refit_weight=0.15, interp_endpoint_weight=0.2,
            interp_eval_alphas=3, interp_refit_passes=1,
            normal_refit_surface_samples=150,
            normal_refit_near_samples=60, normal_refit_min_points=2,
            lipschitz_refit_iters=2, lipschitz_domain_samples=40,
        )
        res = train_lod_mimic(cfg)
        with open(os.path.join(out, "training_summary.json")) as sf:
            summary = json.load(sf)
        self.assertEqual(summary["project"], "neural_evolutionary_skeleton_lod_mimic")
        self.assertEqual(summary["algorithm"], "neural_evolutionary_skeleton_lod_mimic")
        self.assertEqual(summary["strategy"], "NEURAL_EVOLUTIONARY_SKELETON_LOD_MIMIC")
        self.assertTrue(summary["evolutionary_nlm_mode"])
        self.assertTrue(summary["evolutionary_mixed_nlm_mode"])
        self.assertTrue(summary["evolutionary_skeleton_nlm_mode"])
        self.assertEqual(summary["root_shape_mode"], "skeleton_shapes")
        self.assertTrue(summary["root_uses_scale_rotation"])
        self.assertEqual(summary["base_model"], "neural_evolutionary")
        self.assertEqual(len(summary["root_primitive_types"]), 25)
        root_fit = summary["root_fit"]
        self.assertEqual(root_fit["method"], "skeleton_anchored_mixed_shape_deterministic_hill_climb")
        self.assertEqual(root_fit["primitive_count"], 25)
        self.assertTrue(root_fit["all_basic_types_used"])
        self.assertEqual(root_fit["skeleton_joint_count"], 69)
        self.assertEqual(root_fit["skeleton_bone_count"], 68)
        self.assertEqual(root_fit["vertebra_count"], 19)
        self.assertEqual(root_fit["rib_pair_count"], 5)
        self.assertEqual(root_fit["primitive_type_counts"], {
            "sphere": 1, "ellipsoid": 4, "box": 2, "rounded_box": 3,
            "capsule": 9, "cylinder": 1, "cone": 3, "torus": 1, "plane": 1,
        })
        self.assertEqual(root_fit["skeleton_anchored_primitives"], 25)
        self.assertLessEqual(root_fit["max_anchor_deviation"], root_fit["max_anchor_offset"] + 1e-5)
        self.assertGreaterEqual(root_fit["nonuniform_scale_primitives"], 1)
        self.assertGreaterEqual(root_fit["rotated_primitives"], 1)
        self.assertTrue(summary["skeleton"]["all_basic_types_used"])
        self.assertEqual(summary["skeleton"]["joint_count"], 69)
        self.assertEqual(summary["skeleton"]["bone_count"], 68)
        self.assertTrue(os.path.exists(os.path.join(out, "skeleton.json")))
        self.assertTrue(os.path.exists(os.path.join(out, "skeleton.overlay")))
        overlay_text = open(os.path.join(out, "skeleton.overlay")).read()
        self.assertIn("J skull head C4", overlay_text)
        self.assertIn("J shoulder_L forelimb T5", overlay_text)
        self.assertIn("J hip_R hindlimb S2", overlay_text)
        self.assertIn("B ", overlay_text)
        self.assertIn("R head_yaw skull", overlay_text)
        self.assertEqual(summary["interpolation"]["rootShapeMode"], "skeleton_shapes")
        self.assertTrue(summary["lipschitz_descriptor_covers_empirical"])
        self.assertEqual(len(summary["interpolation_metrics"]["pairs"]), 2)
        model = SDFModel.load_json(os.path.join(out, "model.json"))
        ok, msg = model.validate_fldd()
        self.assertTrue(ok, msg)
        self.assertEqual(model.metadata["algorithm"], "neural_evolutionary_skeleton_lod_mimic")
        self.assertTrue(model.metadata.get("evolutionarySkeletonNlmMode"))
        self.assertTrue(model.metadata.get("evolutionaryMixedNlmMode"))
        self.assertEqual(model.metadata.get("rootShapeMode"), "skeleton_shapes")
        self.assertTrue(model.metadata.get("rootUsesScaleRotation"))
        self.assertEqual(model.metadata.get("skeletonSummary", {}).get("joint_count"), 69)
        prims = []
        def collect(n):
            if isinstance(n, PrimitiveNode):
                prims.append(n)
            elif isinstance(n, OperatorNode):
                collect(n.left); collect(n.right)
        collect(model.nodes[0].tree.root)
        self.assertEqual(len(prims), 25)
        self.assertEqual(set(int(p.type) for p in prims), set(range(9)))
        self.assertTrue(any(np.max(np.abs(p.scale - 1.0)) > 0.02 for p in prims))
        self.assertTrue(any(abs(abs(float(p.quat[3])) - 1.0) > 0.02 for p in prims))
        self.assertTrue(all((int(p.fold_flags) & FOLD_LIPSCHITZ_ELLIPSOID) for p in prims if int(p.type) == 1))
        self.assertTrue(summary["lipschitz_root_projection"]["applied"])
        self.assertEqual(summary["lipschitz_root_projection"]["flagged"], 4)
        self.assertEqual(summary["lipschitz"]["rootProjection"]["primitive_counts"]["plane"], 1)
        self.assertLessEqual(summary["lipschitz_root_projection"]["root_gradient"]["grad_norm_max"], 1.05)
        self.assertEqual(len(res["students"].heads), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
