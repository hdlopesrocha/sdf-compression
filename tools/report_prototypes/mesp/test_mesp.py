"""Unit tests for the standalone MESP prototype (run with unittest)."""
from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mesp_core import (  # noqa: E402
    Builder, DAG, Node, canonical_params, compile_spec, deserialize_dag, evaluate,
    poly_basis, poly_exponents, prim_spec, serialize_dag, transform_spec, point_spec,
)


class TestMespCore(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.P = self.rng.uniform(-0.5, 0.5, (64, 3))

    def test_hash_consing_shared_subexpression(self):
        p = prim_spec("sphere", (0.25,), tx=0.1, rz=0.3)
        spec = ("smooth_union", (0.05,), (p, p))
        dag, hits = compile_spec(spec)
        self.assertGreater(hits, 0)
        self.assertLess(len(dag.nodes), dag.expanded_tree_nodes())
        # point + transform + sphere + smooth_union
        self.assertEqual(len(dag.nodes), 4)
        self.assertEqual(dag.expanded_tree_nodes(), 7)

    def test_serialization_roundtrip_and_crc(self):
        spec = ("add", (), (
            prim_spec("rounded_box", (0.2, 0.15, 0.12, 0.04), tx=0.1, rz=0.4),
            ("poly", (0.01, -0.02, 0.03, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0),
             transform_spec(point_spec(), sx=0.62, sy=0.62, sz=0.62)),
        ))
        dag, _ = compile_spec(spec)
        blob = serialize_dag(dag)
        dag2 = deserialize_dag(blob)
        self.assertEqual(serialize_dag(dag2), blob)
        self.assertEqual(dag.structural_hash(), dag2.structural_hash())
        self.assertLess(np.max(np.abs(evaluate(dag, self.P) - evaluate(dag2, self.P))), 1e-5)
        bad = bytearray(blob)
        bad[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            deserialize_dag(bytes(bad))
        with self.assertRaises(ValueError):
            deserialize_dag(blob[:8])

    def test_gradients_match_finite_difference(self):
        specs = [
            prim_spec("sphere", (0.3,), tx=0.05, ty=-0.02, rz=0.4),
            prim_spec("ellipsoid", (0.22, 0.30, 0.17), tx=0.02, rz=0.3),
            prim_spec("box", (0.2, 0.16, 0.11), tx=-0.03, rz=0.2),
            prim_spec("rounded_box", (0.2, 0.16, 0.11, 0.04), tx=0.03, rz=0.3),
            prim_spec("capsule", (0.22, 0.08), ty=0.02, rz=0.3),
            prim_spec("cylinder", (0.20, 0.11), tx=0.01, rz=0.2),
            prim_spec("torus", (0.22, 0.07), tx=0.02, rz=0.3),
            ("poly", (0.05, -0.02, 0.03, 0.01, 0.02, -0.01, 0.015, 0.0, 0.0, 0.0),
             transform_spec(point_spec(), sx=0.62, sy=0.62, sz=0.62)),
            ("smooth_union", (0.05,), (
                prim_spec("sphere", (0.24,), tx=-0.1),
                prim_spec("box", (0.15, 0.15, 0.15), tx=0.12),
            )),
            ("smooth_subtract", (0.06,), (
                prim_spec("box", (0.25, 0.25, 0.25)),
                prim_spec("sphere", (0.18,), tx=0.15),
            )),
        ]
        h = 1e-6
        for spec in specs:
            dag, _ = compile_spec(spec)
            val, grad = evaluate(dag, self.P, need_grad=True)
            finite = np.zeros_like(grad)
            for k in range(3):
                Pp = self.P.copy()
                Pm = self.P.copy()
                Pp[:, k] += h
                Pm[:, k] -= h
                finite[:, k] = (evaluate(dag, Pp) - evaluate(dag, Pm)) / (2 * h)
            self.assertLess(np.max(np.abs(grad - finite)), 1e-5, msg=f"gradient mismatch: {spec[0]}")

    def test_poly_basis_matches_node_evaluation(self):
        coeffs = np.array([0.02, -0.01, 0.03, 0.01, 0.005, -0.004, 0.002, 0.001, -0.002, 0.003])
        spec = ("poly", tuple(coeffs),
                transform_spec(point_spec(), sx=0.62, sy=0.62, sz=0.62))
        dag, _ = compile_spec(spec)
        u = self.P / 0.62
        expected = poly_basis(u, 10) @ coeffs
        self.assertLess(np.max(np.abs(evaluate(dag, self.P) - expected)), 1e-9)

    def test_validation_rejects_malformed_programs(self):
        # non-scalar root
        with self.assertRaises(ValueError):
            DAG([Node("point", (), ())], 0)
        # non-finite parameter
        with self.assertRaises(ValueError):
            canonical_params("sphere", (float("nan"),))
        # negative radius
        with self.assertRaises(ValueError):
            canonical_params("sphere", (-0.2,))
        # bad arity
        with self.assertRaises(ValueError):
            DAG([Node("point", (), ()), Node("sphere", (), (0.2,))], 1)
        # non-topological / cycle-like reference
        with self.assertRaises(ValueError):
            DAG([Node("point", (), ()), Node("transform", (2,), (0, 0, 0, 0, 0, 0, 1, 1, 1)),
                 Node("sphere", (1,), (0.2,))], 2)
        # budget rejection
        b = Builder()
        cur = b.add("point")
        cur = b.add("sphere", (cur,), (0.2,))
        cur = b.add("scale_bias", (cur,), (1.0, 0.0))
        cur = b.add("scale_bias", (cur,), (1.0, 0.0))
        dag = b.finish(cur)
        with self.assertRaises(ValueError):
            dag.validate({"max_nodes": 2})

    def test_structural_hash_deterministic(self):
        spec = prim_spec("sphere", (0.25,), tx=0.1, ty=-0.2, tz=0.3, rz=0.4)
        d1, _ = compile_spec(spec)
        d2, _ = compile_spec(spec)
        self.assertEqual(d1.structural_hash(), d2.structural_hash())
        self.assertEqual(serialize_dag(d1), serialize_dag(d2))


if __name__ == "__main__":
    unittest.main()
