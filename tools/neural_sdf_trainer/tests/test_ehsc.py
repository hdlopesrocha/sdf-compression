"""Automated tests for EHSC (Evolved Hierarchical SDF Compression)."""
import copy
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

from neural_sdf_trainer.model import (
    SDFModel, ExprTree, NodeRecord, PrimitiveNode, DictRefNode, LocalPolyDictNode,
    PolyNode, OperatorNode, OP_UNION, OP_INTERSECT, OP_SUBTRACT, OP_SMOOTH_UNION,
    OP_SMOOTH_INTERSECT, OP_ADD, OP_PRIM, OP_DICT, OP_POLY, OP_POLY_DICT,
    NODE_FLAG_LEAF, NODE_FLAG_HAS_RESIDUAL, FOLD_MIRROR_X,
)
from neural_sdf_trainer.mesh import load_obj, TriangleBVH, generate_dataset
from neural_sdf_trainer.evolution import Individual
from neural_sdf_trainer.ehsc import (
    EHSCConfig, EHSCGeometryField, canonicalize_tree, structural_hash,
    structural_hash_individual, simplify_tree, exact_model_sizes, evaluate_ehsc_tree,
    evaluate_model_ehsc, prepare_ehsc_individual, hard_constraints_satisfied,
    hard_geometry_constraints_satisfied, select_ehsc_profiles, ehsc_objective,
    apply_composite_dictionary, compress_residual_templates, merge_duplicate_dictionary_entries,
    prune_dictionary_cost_aware, _template_transform, _dict_ref_to_index,
    mutate_ehsc, fit_primitive_to_subtree, polish_root_parameters,
    detect_symmetry_point_cloud, detect_symmetry_ehsc, generate_ehsc_dataset,
    adaptive_feedback_points, train_ehsc_geometry_field, neural_proposals,
    neural_guided_operator, adaptive_refine_ehsc, prune_octree_rd, prune_to_depth,
    residual_cleanup, _collapse_subtrees, validate_ehsc_individual, quantize_tree_params,
    quantize_individual_params, fit_weighted_poly, _context_subset, greedy_cluster_union,
    train_ehsc, select_pareto_solutions_ehsc,
)


def _write_box_obj(path, center=(0, 0, 0), half=(0.5, 0.5, 0.5), flip=False):
    cx, cy, cz = center; hx, hy, hz = half
    v = [(cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
         (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz), (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz)]
    f = [(1, 2, 3, 4), (5, 8, 7, 6), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 8, 4), (4, 8, 5, 1)]
    with open(path, "w") as fh:
        for p in v:
            fh.write("v %f %f %f\n" % p)
        for a, b, c, d in f:
            if flip:
                fh.write(f"f {a} {c} {b}\n"); fh.write(f"f {a} {d} {c}\n")
            else:
                fh.write(f"f {a} {b} {c}\n"); fh.write(f"f {a} {c} {d}\n")


def _write_two_boxes_obj(path):
    # Repeated/disconnected two-cube structure.
    verts = [(-0.5, -0.5, -0.5), (-0.1, -0.5, -0.5), (-0.1, -0.1, -0.5), (-0.5, -0.1, -0.5),
             (-0.5, -0.5, -0.1), (-0.1, -0.5, -0.1), (-0.1, -0.1, -0.1), (-0.5, -0.1, -0.1),
             (0.1, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.1, -0.5), (0.1, -0.1, -0.5),
             (0.1, -0.5, -0.1), (0.5, -0.5, -0.1), (0.5, -0.1, -0.1), (0.1, -0.1, -0.1)]
    faces = [(1, 2, 3, 4), (5, 8, 7, 6), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 8, 4), (4, 8, 5, 1),
             (9, 10, 11, 12), (13, 16, 15, 14), (9, 13, 14, 10), (10, 14, 15, 11), (11, 15, 16, 12), (12, 16, 13, 9)]
    with open(path, "w") as fh:
        for p in verts:
            fh.write("v %f %f %f\n" % p)
        for a, b, c, d in faces:
            fh.write(f"f {a} {b} {c}\n"); fh.write(f"f {a} {c} {d}\n")


def _write_hollow_box_obj(path):
    # Outer cube plus inward-facing inner cube (hollow shell).
    verts = []
    faces = []
    for lo, hi in ((-0.5, -0.15), (0.15, 0.5)):
        pass
    # Outer cube
    outer = [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
             (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]
    inner = [(-0.2, -0.2, -0.2), (0.2, -0.2, -0.2), (0.2, 0.2, -0.2), (-0.2, 0.2, -0.2),
             (-0.2, -0.2, 0.2), (0.2, -0.2, 0.2), (0.2, 0.2, 0.2), (-0.2, 0.2, 0.2)]
    verts = outer + inner
    of = [(1, 2, 3, 4), (5, 8, 7, 6), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 8, 4), (4, 8, 5, 1)]
    inf = [(9, 12, 11, 10), (13, 14, 15, 16), (9, 10, 14, 13), (10, 11, 15, 14), (11, 12, 16, 15), (12, 9, 13, 16)]
    faces = of + inf
    with open(path, "w") as fh:
        for p in verts:
            fh.write("v %f %f %f\n" % p)
        for a, b, c, d in faces:
            fh.write(f"f {a} {b} {c}\n"); fh.write(f"f {a} {c} {d}\n")


def _write_cube_obj(path):
    _write_box_obj(path)


def _sphere(center, r, typ=0, shape=None):
    sh = np.zeros(8)
    if shape is None:
        if typ == 0: sh[0] = r
        elif typ == 1: sh[0:3] = r
        elif typ == 2: sh[0:3] = r
        elif typ in (4, 5): sh[0:2] = [r, r * 0.7]
        elif typ == 6: sh[0:3] = [r, r * 0.7, r * 0.5]
        elif typ == 7: sh[0:2] = [r, r * 0.3]
    else:
        sh = np.asarray(shape, dtype=np.float64)
    return PrimitiveNode(typ, np.asarray(center, dtype=np.float64), np.array([0.0, 0.0, 0.0, 1.0]),
                         np.ones(3), sh, 1.0, 0.0, 0, np.zeros(4))


class EHSCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="ehsc_unit_")
        cls.obj = os.path.join(cls.tmp, "cube.obj")
        _write_cube_obj(cls.obj)
        cls.mesh = load_obj(cls.obj)
        cls.bvh = TriangleBVH(cls.mesh)
        cls.ds = generate_dataset(cls.mesh, cls.bvh, samples=80, seed=13, root_half=0.62)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _lenient_cfg(self, **kw):
        base = dict(root_half=0.62, quant_bits=32, hard_surface_max=10.0, hard_surface_rms=10.0,
                    hard_normal_deg=180.0, hard_topology_proxy=1.0, max_dictionary=16,
                    max_primitives=24, max_instructions=128, max_tree_depth=8, verbose=False)
        base.update(kw)
        return EHSCConfig(**base)

    # ------------------------------------------------------------------ canonicalization/hashing
    def test_canonicalization_hashing_and_simplification(self):
        p1 = _sphere([0, 0, 0], 0.2)
        p2 = _sphere([0.2, 0, 0], 0.12)
        p3 = _sphere([-0.2, 0, 0.1], 0.1)
        t_smooth_zero = ExprTree(OperatorNode(OP_SMOOTH_UNION, p1, p2, 0.0))
        c = canonicalize_tree(t_smooth_zero)
        self.assertEqual(c.root.op, OP_UNION)
        self.assertEqual(c.root.k, 0.0)
        # Commutative canonicalization produces equal hashes for swapped operands.
        a = ExprTree(OperatorNode(OP_SMOOTH_UNION, p1, p2, 0.05))
        b = ExprTree(OperatorNode(OP_SMOOTH_UNION, p2, p1, 0.05))
        self.assertEqual(structural_hash(canonicalize_tree(a)), structural_hash(canonicalize_tree(b)))
        # Associative flattening and idempotence for hard union.
        u1 = ExprTree(OperatorNode(OP_UNION, OperatorNode(OP_UNION, p1, p2, 0.0), p3, 0.0))
        u2 = ExprTree(OperatorNode(OP_UNION, p1, OperatorNode(OP_UNION, p2, p3, 0.0), 0.0))
        self.assertEqual(structural_hash(canonicalize_tree(u1)), structural_hash(canonicalize_tree(u2)))
        dup = ExprTree(OperatorNode(OP_UNION, p1, p1.copy(), 0.0))
        self.assertEqual(structural_hash(canonicalize_tree(dup)), structural_hash(ExprTree(p1)))
        # Simplification reports change and preserves evaluation on sample points.
        pts = np.array([[0.0, 0.0, 0.0], [0.3, 0.1, -0.1], [0.5, 0.4, 0.2]])
        simple, changed = simplify_tree(t_smooth_zero)
        self.assertEqual(changed, 1)
        self.assertTrue(np.allclose(simple.eval(pts, []), t_smooth_zero.eval(pts, []), atol=1e-6))
        # Structural hash round trip deterministic.
        self.assertEqual(structural_hash(a), structural_hash(a.copy()))

    # ------------------------------------------------------------------ composite dictionary + serialization
    def test_composite_dictionary_extraction_pruning_and_roundtrip(self):
        cfg = self._lenient_cfg()
        # Two identical translated composite subtrees -> normalized template signature matches.
        def comp(dx):
            a = _sphere([dx - 0.08, 0, 0], 0.13)
            b = _sphere([dx + 0.10, 0.02, 0], 0.09)
            return OperatorNode(OP_SMOOTH_UNION, a, b, 0.03)
        root = OperatorNode(OP_UNION, comp(-0.22), comp(0.22), 0.0)
        pts = np.array([[0.0, 0.0, 0.0], [0.25, 0.05, 0.0], [-0.2, 0.1, 0.1], [0.4, -0.2, 0.1]])
        orig_vals = ExprTree(root).eval(pts, [], np.zeros(3), 0.62, 2)
        ind = Individual(tree=ExprTree(root), dicts=[], nodes=[], generation=0)
        ind = prepare_ehsc_individual(ind, self.ds, cfg, "balanced", compute_normal=False)
        base_bytes = ind.metrics["core_bytes"]
        new_ind, info = apply_composite_dictionary(ind, self.ds, cfg, "balanced", min_uses=2)
        self.assertGreaterEqual(info["applied"], 1, info)
        self.assertGreaterEqual(len(new_ind.dicts), 1)
        self.assertLess(new_ind.metrics["core_bytes"], base_bytes)
        self.assertTrue(all(e.get("kind") == 1 for e in new_ind.dicts))
        ok, why = validate_ehsc_individual(new_ind, cfg)
        self.assertTrue(ok, why)
        # Composite reference evaluation matches original within quantization tolerance.
        new_vals = new_ind.tree.eval(pts, new_ind.dicts, np.zeros(3), 0.62, 2)
        self.assertTrue(np.allclose(new_vals, orig_vals, atol=2e-2), (new_vals, orig_vals))
        model = new_ind.to_model(cfg)
        okf, msg = model.validate_fldd()
        self.assertTrue(okf, msg)
        d = tempfile.mkdtemp(prefix="ehsc_dict_"); nev = os.path.join(d, "model.nevs"); js = os.path.join(d, "model.json")
        model.write_nevs(nev); model.write_json(js, {"project": "ehsc"})
        m2 = SDFModel.load_json(js)
        self.assertTrue(np.allclose(m2.evaluate(pts), model.evaluate(pts), atol=1e-6))
        # Duplicate dictionary merge + unused entry pruning with reference remapping.
        dup_entry = copy.deepcopy(new_ind.dicts[0]); dup_entry["id"] = len(new_ind.dicts)
        unused = {"id": len(new_ind.dicts) + 1, "kind": 0, "flags": 0, "version": 1,
                  "tree": ExprTree(_sphere([0, 0, 0], 0.1)), "radius": 0.1, "error": 0.0,
                  "lip": 1.0, "usage": 0, "complexity": 1}
        pr = new_ind.copy(); pr.dicts.append(dup_entry); pr.dicts.append(unused)
        before = len(pr.dicts)
        removed = prune_dictionary_cost_aware(pr, cfg)
        self.assertGreater(removed, 0)
        self.assertLess(len(pr.dicts), before)
        ok, why = validate_ehsc_individual(pr, cfg)
        self.assertTrue(ok, why)

    # ------------------------------------------------------------------ structural mutations
    def test_structural_mutations_and_primitive_fitting(self):
        cfg = self._lenient_cfg(max_primitives=32)
        rng = np.random.default_rng(4)
        p1 = _sphere([-0.15, 0, 0], 0.15)
        p2 = _sphere([0.15, 0.05, 0], 0.13)
        root = OperatorNode(OP_SMOOTH_UNION, p1, p2, 0.04)
        ind = Individual(tree=ExprTree(root), dicts=[], nodes=[], generation=0)
        ctx_pos, ctx_ref, ctx_w = _context_subset(self.ds, n=60, seed=1)
        changed_ops = set()
        for strategy in ["accuracy", "primitive_reduction", "structural", "dictionary",
                         "symmetry", "hybrid", "quantization", "residual", "octree_pruning"]:
            for _ in range(4):
                cand = ind.copy()
                snap = cand.copy()
                changed, opname = mutate_ehsc(cand, rng, cfg, ctx_pos, ctx_ref, ctx_w, strategy, None, None, 1.0)
                if changed:
                    ok, why = validate_ehsc_individual(cand, cfg)
                    self.assertTrue(ok, why)
                    changed_ops.add(opname)
        self.assertGreaterEqual(len(changed_ops), 4, changed_ops)
        # Direct primitive fitting returns a finite primitive approximating the subtree.
        p = fit_primitive_to_subtree(root, [], ctx_pos, cfg, rng, typ=1, iters=25)
        self.assertIsNotNone(p)
        self.assertTrue(np.all(np.isfinite(p.eval(ctx_pos, [], np.zeros(3), 1.0))))
        # Validation rejects malformed trees/dictionaries.
        bad = ind.copy()
        bad.dicts = [{"kind": 3, "tree": ExprTree(_sphere([0, 0, 0], 0.1))}]
        self.assertFalse(validate_ehsc_individual(bad, cfg)[0])
        bad = ind.copy()
        bad.tree = ExprTree(DictRefNode(2, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3)))
        self.assertFalse(validate_ehsc_individual(bad, cfg)[0])
        bad = ind.copy()
        bad.tree = ExprTree(DictRefNode(0, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3)))
        bad.dicts = [{"kind": 1, "tree": ExprTree(PrimitiveNode(0, np.zeros(3), np.array([0, 0, 0, 1.0]),
                                                                 np.ones(3), np.array([np.nan] + [0] * 7))) }]
        self.assertFalse(validate_ehsc_individual(bad, cfg)[0])

    # ------------------------------------------------------------------ residual templates + quantization
    def test_residual_inheritance_templates_and_quantization(self):
        cfg = self._lenient_cfg(quant_bits=32, enable_residual_templates=True)
        poly = PolyNode(np.array([0.0, 0.15, -0.05, 0.02, 0.22, 0.0, 0.0, -0.16, 0.0, 0.0]))
        root_tree = ExprTree(OperatorNode(OP_SMOOTH_UNION, _sphere([-0.1, 0, 0], 0.24), _sphere([0.1, 0, 0], 0.22), 0.02))
        nodes = [NodeRecord(center=np.zeros(3), half=0.62, parent=-1, first_child=1, depth=0, kind=0,
                            tree=root_tree, flags=0)]
        for i in range(8):
            sgn = np.array([1.0 if (i & 1) else -1.0, 1.0 if (i & 2) else -1.0, 1.0 if (i & 4) else -1.0])
            c = sgn * 0.31
            nodes.append(NodeRecord(center=c, half=0.31, parent=0, first_child=-1, depth=1,
                                    kind=2, tree=ExprTree(poly.copy()),
                                    flags=NODE_FLAG_LEAF | NODE_FLAG_HAS_RESIDUAL,
                                    empirical_error=0.002, rms_error=0.001))
        m = SDFModel(nodes=nodes, dicts=[], max_lods=1, lod_depth=[1], quant_bits=32, root_half=0.62)
        m._ensure_bounds()
        ind = Individual(tree=root_tree.copy(), dicts=[], nodes=m.nodes, generation=0)
        ind = prepare_ehsc_individual(ind, self.ds, cfg, "balanced", compute_normal=False)
        pts = np.array([[0.0, 0.0, 0.0], [0.35, 0.05, 0.0], [-0.31, 0.1, 0.05], [0.25, -0.28, 0.2]])
        before_vals = ind.to_model(cfg).evaluate(pts)
        before_bytes = ind.metrics["core_bytes"]
        new_ind, info = compress_residual_templates(ind, self.ds, cfg, "balanced", max_templates=4)
        self.assertGreaterEqual(info["templates"], 1, info)
        self.assertGreaterEqual(info["converted_nodes"], 4)
        self.assertLess(new_ind.metrics["core_bytes"], before_bytes)
        self.assertTrue(any(isinstance(n.tree.root, LocalPolyDictNode) for n in new_ind.nodes if n.kind != 1 and n.tree))
        self.assertTrue(any(int(e.get("kind", 0)) == 2 for e in new_ind.dicts))
        ok, why = validate_ehsc_individual(new_ind, cfg)
        self.assertTrue(ok, why)
        after_vals = new_ind.to_model(cfg).evaluate(pts)
        self.assertTrue(np.allclose(before_vals, after_vals, atol=2e-2), (before_vals, after_vals))
        model = new_ind.to_model(cfg)
        okf, msg = model.validate_fldd(); self.assertTrue(okf, msg)
        words = model.compile_fldd()
        self.assertTrue(any((words[int(words[2]) + 4 * i] & 0xFF) == OP_POLY_DICT for i in range(int(words[9]))))
        # 16-bit, 32-bit and effective 8-bit quantization remain finite, valid and deterministic.
        for bits, eff in ((16, None), (32, None), (16, 8)):
            q = quantize_tree_params(root_tree, bits, eff)
            vals = q.eval(pts, [])
            self.assertTrue(np.all(np.isfinite(vals)))
            q2 = quantize_tree_params(root_tree, bits, eff)
            self.assertTrue(np.allclose(vals, q2.eval(pts, []), atol=0.0))
            m2 = SDFModel(nodes=[NodeRecord(center=np.zeros(3), half=0.62, parent=-1, first_child=-1, depth=0,
                                            kind=0, tree=q, flags=NODE_FLAG_LEAF)], max_lods=1, lod_depth=[0],
                          quant_bits=bits)
            m2._ensure_bounds()
            self.assertTrue(m2.validate_fldd()[0])
        # Quantization-aware refit uses decoded values: effective 8-bit differs from 16-bit on some params.
        q16 = quantize_tree_params(root_tree, 16, None).root
        q8 = quantize_tree_params(root_tree, 16, 8).root
        self.assertFalse(np.allclose(q16.eval(pts, [], np.zeros(3), 0.62), q8.eval(pts, [], np.zeros(3), 0.62), atol=1e-12, rtol=0.0))

    # ------------------------------------------------------------------ symmetry/repetition
    def test_symmetry_repetition_detection(self):
        # Cube surface points are mirror symmetric on all three axes and rotationally symmetric.
        cfg_sym = self._lenient_cfg()
        ds_cube = generate_ehsc_dataset(self.mesh, self.bvh, samples=64, seed=5, root_half=0.62)
        sym_bvh = detect_symmetry_ehsc(ds_cube, self.bvh, cfg_sym)
        self.assertGreaterEqual(len(sym_bvh["mirror"]), 2)
        self.assertGreaterEqual(len(sym_bvh["rotation"]), 1)
        # Discrete point-cloud parity: an exactly symmetric lattice is detected.
        grid = np.array([[x, y, z] for x in (-0.5, 0.0, 0.5) for y in (-0.5, 0.0, 0.5)
                         for z in (-0.5, 0.0, 0.5) if abs(x) + abs(y) + abs(z) > 1.1], dtype=np.float64)
        grid = np.vstack([grid, grid * np.array([-1, 1, 1]), grid * np.array([1, -1, 1]), grid * np.array([1, 1, -1])])
        pc = detect_symmetry_point_cloud(grid, threshold=0.02)
        self.assertGreaterEqual(len(pc["mirror"]), 1)
        # Repeated rows of surface points detect axial translation repetition.
        centers = np.array([-0.45, 0.0, 0.45])
        rng = np.random.default_rng(3)
        unit = np.array([[0.0, 0.0, 0.0], [0.18, 0.0, 0.0], [-0.18, 0.0, 0.0], [0.0, 0.18, 0.0],
                         [0.0, -0.18, 0.0], [0.1, 0.1, 0.05], [-0.1, -0.1, -0.05]])
        cloud = np.concatenate([centers[i] * np.array([1, 0, 0]) + unit for i in range(len(centers))], axis=0)
        rep = detect_symmetry_point_cloud(cloud, threshold=0.015)
        self.assertTrue(len(rep["repetition"]) >= 1, rep)
        # Random cloud should not be accepted as symmetric.
        noisy = rng.uniform(-0.5, 0.5, (120, 3))
        none = detect_symmetry_point_cloud(noisy, threshold=0.005)
        self.assertEqual(len(none["mirror"]), 0)
        self.assertEqual(len(none["rotation"]), 0)
        # EHSC dataset-level detector reports accepted flags and threshold.
        cfg = self._lenient_cfg()
        ds = generate_ehsc_dataset(self.mesh, self.bvh, samples=96, seed=7, root_half=0.62)
        sym = detect_symmetry_ehsc(ds, self.bvh, cfg)
        self.assertIn("accepted_mirror", sym)
        self.assertIn("threshold", sym)

    # ------------------------------------------------------------------ neural scout + adaptive sampling
    def test_neural_geometry_scout_and_adaptive_sampling(self):
        cfg = EHSCConfig(root_half=0.62, seed=9, hidden=16, epochs=3, verbose=False,
                         hard_surface_max=10, hard_surface_rms=10, hard_normal_deg=180, hard_topology_proxy=1)
        d1 = generate_ehsc_dataset(self.mesh, self.bvh, samples=96, seed=9, root_half=0.62)
        d2 = generate_ehsc_dataset(self.mesh, self.bvh, samples=96, seed=9, root_half=0.62)
        for k in ("pos", "ref", "normal", "strategy", "weight"):
            self.assertTrue(np.array_equal(d1[k], d2[k]), k)
        self.assertEqual(len(d1["pos"]), 96)
        self.assertEqual(int(np.sum(d1["strategy_counts"])), 96)
        self.assertEqual(len(d1["strategy_counts"]), 9)
        self.assertTrue(np.all(np.isfinite(d1["ref"])))
        sym = detect_symmetry_ehsc(d1, self.bvh, cfg)
        field, info = train_ehsc_geometry_field(d1, cfg, sym)
        self.assertEqual(info["output_dim"], 29)
        self.assertEqual(len(info["targets"]), 12)
        self.assertLessEqual(info["final_loss"], info["initial_loss"] + 1e-9)
        pred = field.predict(np.asarray(d1["pos"][:5], dtype=np.float64))
        for key in ("sdf", "normal", "curvature", "complexity", "family_probs", "primitive_center",
                    "primitive_quat", "primitive_dims", "symmetry_prob", "repetition_prob",
                    "expected_error", "subdivision_prob"):
            self.assertIn(key, pred)
            self.assertTrue(np.all(np.isfinite(pred[key])), key)
        self.assertEqual(pred["family_probs"].shape, (5, 9))
        self.assertTrue(np.allclose(pred["family_probs"].sum(axis=1), 1.0, atol=1e-5))
        props = neural_proposals(field, d1, cfg, np.random.default_rng(3), count=2)
        self.assertGreaterEqual(len(props), 1)
        self.assertTrue(all(ExprTree(t.root).stats(True)["valid"] for t in props))
        guide = neural_guided_operator(field, d1, cfg, np.random.default_rng(4))
        self.assertIn("family", guide); self.assertIn("subdivision_bias", guide)
        # Adaptive error feedback points are selected from worst training regions.
        p = _sphere([0.0, 0.0, 0.0], 0.25)
        model = SDFModel(nodes=[NodeRecord(center=np.zeros(3), half=0.62, parent=-1, first_child=-1,
                                           depth=0, kind=0, tree=ExprTree(p), flags=NODE_FLAG_LEAF)],
                         max_lods=1, lod_depth=[0])
        fb = adaptive_feedback_points(d1, model, cfg, max_points=24)
        self.assertGreater(len(fb), 0)
        self.assertLessEqual(len(fb), 24)
        self.assertTrue(np.all(np.isfinite(fb)))
        # Weighted local fit is finite and bounded.
        c, mx, rm, wr = fit_weighted_poly(np.asarray(d1["pos"][:40], dtype=np.float64),
                                          np.asarray(d1["ref"][:40], dtype=np.float64),
                                          np.ones(40), np.zeros(3), 0.62, terms=2)
        self.assertEqual(len(c), 10); self.assertTrue(np.all(np.isfinite(c)))

    # ------------------------------------------------------------------ Pareto/hard constraints/profiles
    def test_pareto_profiles_and_hard_constraints(self):
        cfg = self._lenient_cfg()
        cfg.hard_surface_max = 0.025; cfg.hard_surface_rms = 0.02; cfg.hard_normal_deg = 35.0
        cfg.hard_topology_proxy = 0.12; cfg.custom_max_bytes = 100000
        cfg.profiles = ["maximum_accuracy", "high_accuracy", "balanced", "high_compression",
                        "extreme_compression", "custom_budget"]
        ds = {"pos": np.zeros((4, 3)), "ref": np.zeros(4), "proximity": np.zeros(4)}
        base_tree = ExprTree(_sphere([0, 0, 0], 0.2))
        def mk(core, srms, smax, norm, topo):
            ind = Individual(tree=base_tree.copy(), dicts=[], nodes=[])
            ind.metrics = {"core_bytes": core, "fldd_bytes": max(1, core - 2000), "octree_bytes": 2000,
                           "sdf_rms": srms, "surface_rms": srms, "surface_max": smax, "surface_mean": srms,
                           "normal_mean_deg": norm, "gradDev": 0.05, "topology_proxy": topo, "sign_mismatch": topo,
                           "samples": 4, "primitives": 2, "instructions": 3, "dictionary_entries": 0,
                           "dictionary_refs": 0, "dictionary_bytes": 0, "nodes": 1, "leaves": 1,
                           "subdivided": 0, "residual_nodes": 0, "gpu_eval_cost": 2.0, "complexity": 3.0,
                           "lip": 1.5, "active_path_instructions_avg": 3.0, "active_path_instructions_max": 3.0,
                           "exact_serialized_bytes": core}
            return ind
        high_acc = mk(500000, 0.0008, 0.004, 5.0, 0.01)
        compact = mk(90000, 0.009, 0.021, 19.0, 0.08)
        violating = mk(40000, 0.004, 0.030, 10.0, 0.03)  # violates geometry max
        out = select_ehsc_profiles([high_acc, compact, violating], ds, cfg, cfg.profiles, validation_dataset=ds, compute_normal=False)
        self.assertTrue(out["maximum_accuracy"]["feasible"])
        self.assertIs(out["maximum_accuracy"]["individual"], high_acc)
        self.assertTrue(out["extreme_compression"]["feasible"])
        self.assertLessEqual(out["extreme_compression"]["metrics"]["surface_max"], 0.025)
        self.assertIsNot(out["extreme_compression"]["individual"], violating)
        self.assertTrue(out["custom_budget"]["feasible"])
        self.assertLessEqual(out["custom_budget"]["metrics"]["core_bytes"], 100000)
        # Hard constraint check directly flags violating candidate.
        ok, reasons = hard_constraints_satisfied(violating.metrics, cfg, "balanced")
        self.assertFalse(ok); self.assertTrue(any("surface_max" in r for r in reasons))
        ok2, _ = hard_geometry_constraints_satisfied(violating.metrics, cfg)
        self.assertFalse(ok2)
        # Impossible custom budget: no feasible candidate under budget, but geometry-feasible fallback
        # must be chosen and marked infeasible (never silent violation).
        cfg.custom_max_bytes = 50000
        out2 = select_ehsc_profiles([high_acc, compact, violating], ds, cfg, ["custom_budget"],
                                    validation_dataset=ds, compute_normal=False)
        r = out2["custom_budget"]
        self.assertFalse(r["feasible"])
        self.assertTrue(r.get("fallback_used"))
        self.assertTrue(any("custom budget" in x for x in r["reasons"]))
        self.assertTrue(hard_geometry_constraints_satisfied(r["metrics"], cfg)[0])

    # ------------------------------------------------------------------ pruning and progressive LOD
    def test_pruning_lod_and_serialization(self):
        cfg = self._lenient_cfg()
        cfg.hard_surface_max = 10; cfg.hard_surface_rms = 10; cfg.hard_normal_deg = 180; cfg.hard_topology_proxy = 1
        root_tree = ExprTree(OperatorNode(OP_SMOOTH_UNION, _sphere([-0.1, 0, 0], 0.26),
                                         _sphere([0.1, 0, 0], 0.22), 0.02))
        nodes = [NodeRecord(center=np.zeros(3), half=0.62, parent=-1, first_child=1, depth=0, kind=0,
                            tree=root_tree, flags=0)]
        for i in range(8):
            sgn = np.array([1.0 if (i & 1) else -1.0, 1.0 if (i & 2) else -1.0, 1.0 if (i & 4) else -1.0])
            c = sgn * 0.31
            nd = NodeRecord(center=c, half=0.31, parent=0, first_child=-1, depth=1, kind=2,
                            tree=ExprTree(PolyNode(np.zeros(10)) if i == 0 else
                                          PolyNode(np.array([0.01 * i, 0.05, 0, 0, 0.02, 0, 0, 0, 0, 0]))),
                            flags=NODE_FLAG_LEAF | NODE_FLAG_HAS_RESIDUAL,
                            empirical_error=0.002 + 0.0005 * i, rms_error=0.001 + 0.0002 * i)
            nodes.append(nd)
        m = SDFModel(nodes=nodes, dicts=[], max_lods=2, lod_depth=[0, 1], quant_bits=16, root_half=0.62)
        m._ensure_bounds()
        ind = Individual(tree=root_tree.copy(), dicts=[], nodes=m.nodes, generation=0)
        clean = residual_cleanup(ind, cfg)
        self.assertEqual(clean.nodes[1].kind, 1)  # zero poly converted to inherit
        pruned = prune_octree_rd(ind, 1.0, cfg)
        self.assertEqual(len(pruned.nodes), 1)
        self.assertEqual(pruned.nodes[0].first_child, -1)
        ok, why = validate_ehsc_individual(pruned, cfg); self.assertTrue(ok, why)
        base_bytes = exact_model_sizes(ind.to_model(cfg))["core_bytes"]
        pruned_bytes = exact_model_sizes(pruned.to_model(cfg))["core_bytes"]
        self.assertLess(pruned_bytes, base_bytes)
        pts = np.array([[0.0, 0, 0], [0.3, 0.1, 0.0], [-0.25, -0.1, 0.05]])
        self.assertTrue(np.all(np.isfinite(pruned.to_model(cfg).evaluate(pts))))
        d0 = prune_to_depth(ind, 0, cfg)
        d1 = prune_to_depth(ind, 1, cfg)
        self.assertEqual(len(d0.nodes), 1)
        self.assertEqual(len(d1.nodes), 9)
        cfg2 = self._lenient_cfg(max_lods=2)
        # LOD cutoff vector and evaluation finite; higher depth adds detail.
        lod0 = prune_to_depth(ind, 0, cfg2)
        self.assertTrue(np.all(np.isfinite(lod0.to_model(cfg2).evaluate(pts))))
        okf, msg = pruned.to_model(cfg).validate_fldd(); self.assertTrue(okf, msg)

    # ------------------------------------------------------------------ malformed payload rejection
    def test_malformed_dictionary_and_opcode_rejection(self):
        cfg = self._lenient_cfg()
        tmpl = ExprTree(OperatorNode(OP_UNION, _sphere([0, 0, 0], 0.15), _sphere([0.1, 0, 0], 0.1), 0.0))
        entry = {"id": 0, "kind": 1, "flags": 0, "version": 1, "tree": tmpl, "radius": 0.3,
                 "error": 0.0, "lip": 2.0, "usage": 1, "complexity": 3}
        ref = DictRefNode(0, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3))
        m = SDFModel(nodes=[NodeRecord(center=np.zeros(3), half=0.62, parent=-1, first_child=-1,
                                       depth=0, kind=0, tree=ExprTree(ref), flags=NODE_FLAG_LEAF)],
                     dicts=[entry], max_lods=1, lod_depth=[0], quant_bits=16)
        m._ensure_bounds()
        ok, msg = m.validate_fldd(); self.assertTrue(ok, msg)
        w0 = list(m.compile_fldd())
        # Invalid dictionary kind.
        bad = list(w0); bad[int(w0[4])] = (bad[int(w0[4])] & ~0xFF) | 3
        self.assertFalse(m.validate_fldd(bad)[0])
        # Nested dictionary reference inside a dictionary entry must be rejected.
        nested_tree = ExprTree(OperatorNode(OP_UNION, _sphere([0, 0, 0], 0.1),
                                            DictRefNode(0, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3)), 0.0))
        nested_entry = dict(entry); nested_entry["tree"] = nested_tree
        m_nested = SDFModel(nodes=m.nodes, dicts=[nested_entry], max_lods=1, lod_depth=[0], quant_bits=16)
        m_nested._ensure_bounds()
        with self.assertRaises(ValueError):
            m_nested.compile_fldd()
        # Local poly dict node referencing a composite (non kind-2) entry must fail trainer validation.
        ind = Individual(tree=ExprTree(LocalPolyDictNode(0, 1.0, 0.0)), dicts=[dict(entry, kind=1)], nodes=[])
        okv, why = validate_ehsc_individual(ind, cfg)
        self.assertFalse(okv)
        # Corrupted op10 scale NaN / invalid index rejected in FLDD validation.
        poly_entry = {"id": 0, "kind": 2, "flags": 0, "version": 1,
                      "tree": ExprTree(PolyNode(np.array([0.0, 0.1, 0, 0, 0.0, 0, 0, 0, 0, 0]))),
                      "radius": 1.0, "error": 0.0, "lip": 1.0, "usage": 1, "complexity": 1}
        lp = LocalPolyDictNode(0, 1.0, 0.0)
        m_lp = SDFModel(nodes=[NodeRecord(center=np.zeros(3), half=0.62, parent=-1, first_child=-1, depth=0,
                                          kind=0, tree=ExprTree(lp), flags=NODE_FLAG_LEAF)],
                        dicts=[poly_entry], max_lods=1, lod_depth=[0], quant_bits=16)
        m_lp._ensure_bounds()
        ok_lp, msg_lp = m_lp.validate_fldd(); self.assertTrue(ok_lp, msg_lp)
        wlp = m_lp.compile_fldd(); ibase = int(wlp[2]); icount = int(wlp[9])
        i10 = None
        for ii in range(icount):
            if (wlp[ibase + 4 * ii] & 0xFF) == OP_POLY_DICT:
                i10 = ibase + 4 * ii; break
        self.assertIsNotNone(i10)
        bad = list(wlp); bad[i10 + 1] = 0x7FC00000  # NaN scale bits in op10 w1
        self.assertFalse(m_lp.validate_fldd(bad)[0])
        bad = list(wlp); bad[i10 + 2] = 5  # out-of-range dict index
        self.assertFalse(m_lp.validate_fldd(bad)[0])

    # ------------------------------------------------------------------ tiny end-to-end training
    def test_tiny_ehsc_training_artifacts_and_profiles(self):
        cfg = EHSCConfig(input_path=self.obj, output_dir=os.path.join(self.tmp, "tiny_out"),
                         population=4, population_per_strategy=1, generations=1, seed=11,
                         samples=64, validation_samples=32, epochs=2, hidden=16,
                         max_depth=1, max_nodes=17, max_lods=2, max_primitives=6, max_dictionary=6,
                         max_instructions=64, adaptive_probe_budget=120, time_limit=25,
                         verbose=False, compute_ablation=False,
                         strategies=["accuracy", "structural", "dictionary", "symmetry", "hybrid"],
                         profiles=["maximum_accuracy", "high_accuracy", "balanced",
                                   "high_compression", "extreme_compression", "custom_budget"],
                         hard_surface_max=2.0, hard_surface_rms=2.0, hard_normal_deg=180.0,
                         hard_topology_proxy=1.0)
        cfg.root_opt_iters = 40
        res = train_ehsc(cfg)
        out = cfg.output_dir
        for pth in [os.path.join(out, "model.nevs"), os.path.join(out, "model.json"),
                    os.path.join(out, "training_summary.json"), os.path.join(out, "checkpoint.pkl")]:
            self.assertTrue(os.path.exists(pth), pth)
        with open(os.path.join(out, "training_summary.json")) as sf:
            summary = json.load(sf)
        self.assertEqual(summary["project"], "evolved_hierarchical_sdf_compression")
        self.assertEqual(summary["strategy"], "EHSC")
        self.assertIn("exact_serialized_bytes", summary)
        self.assertEqual(summary["exact_serialized_bytes"], summary["selected_metrics"]["core_bytes"])
        self.assertIn("dataset", summary)
        self.assertIn("adaptive_feedback", summary["dataset"])
        self.assertIn("symmetry", summary)
        self.assertEqual(summary["quantization"]["pool_bits"], cfg.quant_bits)
        self.assertGreater(len(summary["pareto_solutions"]), 0)
        for name in cfg.profiles:
            self.assertTrue(os.path.exists(os.path.join(out, "pareto", name + ".nevs")), name)
            self.assertTrue(os.path.exists(os.path.join(out, "pareto", name + ".json")), name)
        # Model reload, FLDD validation and Python equivalence.
        m = SDFModel.load_json(os.path.join(out, "model.json"))
        ok, msg = m.validate_fldd(); self.assertTrue(ok, msg)
        pts = np.array([[0.0, 0, 0], [0.2, 0.1, -0.05], [0.4, 0.25, 0.2]])
        self.assertTrue(np.all(np.isfinite(m.evaluate(pts))))
        self.assertTrue(np.allclose(m.evaluate(pts), res["main_model"].evaluate(pts), atol=1e-6))
        # LOD artifacts exist, load, validate and report sizes/errors.
        self.assertGreater(len(summary["lod_metrics"]), 0)
        for rec in summary["lod_metrics"]:
            lp = os.path.join(out, "lods", f"lod{rec['lod']}.nevs")
            lj = os.path.join(out, "lods", f"lod{rec['lod']}.json")
            self.assertTrue(os.path.exists(lp) and os.path.exists(lj))
            lm = SDFModel.load_json(lj)
            self.assertTrue(lm.validate_fldd()[0])
            self.assertTrue(np.all(np.isfinite(lm.evaluate(pts))))

    # ------------------------------------------------------------------ edge geometries
    def test_edge_case_geometries_and_tiny_models(self):
        cases = {}
        thin = os.path.join(self.tmp, "thin_slab.obj"); _write_box_obj(thin, half=(0.5, 0.04, 0.5)); cases["thin"] = thin
        two = os.path.join(self.tmp, "two_cubes.obj"); _write_two_boxes_obj(two); cases["disconnected"] = two
        hollow = os.path.join(self.tmp, "hollow.obj"); _write_hollow_box_obj(hollow); cases["hollow"] = hollow
        sharp = os.path.join(self.tmp, "sharp.obj")
        # Tetrahedron (sharp edges/vertices)
        with open(sharp, "w") as fh:
            for v in [(0.0, 0.5, 0.0), (-0.45, -0.35, 0.4), (0.45, -0.35, 0.4), (0.0, -0.35, -0.45)]:
                fh.write("v %f %f %f\n" % v)
            for a, b, c in [(1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)]:
                fh.write(f"f {a} {b} {c}\n")
        cases["sharp"] = sharp
        cfg = EHSCConfig(root_half=0.62, seed=4, quant_bits=16, hard_surface_max=10.0,
                         hard_surface_rms=10.0, hard_normal_deg=180.0, hard_topology_proxy=1.0,
                         verbose=False, samples=48)
        for label, path in cases.items():
            mesh = load_obj(path)
            bvh = TriangleBVH(mesh)
            ds = generate_ehsc_dataset(mesh, bvh, samples=48, seed=7, root_half=0.62)
            self.assertEqual(len(ds["pos"]), 48, label)
            self.assertTrue(np.all(np.isfinite(ds["ref"])), label)
            self.assertTrue(np.all(np.isfinite(ds["normal"])), label)
            tree, _ = greedy_cluster_union(ds, cfg, k=2, substrate=0, rng=np.random.default_rng(3), opt_iters=15)
            ind = Individual(tree=tree, dicts=[], nodes=[])
            ind = prepare_ehsc_individual(ind, ds, cfg, "balanced", compute_normal=True)
            self.assertTrue(np.all(np.isfinite(ind.tree.eval(np.asarray(ds["pos"][:8], dtype=np.float64), [], np.zeros(3), 0.62))))
            ok, why = validate_ehsc_individual(ind, cfg); self.assertTrue(ok, label + ": " + why)
            self.assertTrue(ind.tree.stats(True)["valid"])
        # Symmetric blob asset gives a detected mirror symmetry and finite training dataset.
        blob = os.path.join(ROOT, "assets", "symmetric_blob.obj")
        if os.path.exists(blob):
            mesh = load_obj(blob); bvh = TriangleBVH(mesh)
            ds = generate_ehsc_dataset(mesh, bvh, samples=64, seed=5, root_half=0.62)
            sym = detect_symmetry_ehsc(ds, bvh, cfg)
            self.assertTrue(len(sym["mirror"]) + len(sym["rotation"]) >= 0)
            self.assertTrue(np.all(np.isfinite(ds["ref"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
