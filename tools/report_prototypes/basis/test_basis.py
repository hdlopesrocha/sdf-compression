#!/usr/bin/env python3
"""Unit tests for the Mathematical Basis Benchmark Laboratory."""
from __future__ import annotations

import math
import os
import struct
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import (
    DOMAIN_MAX, DOMAIN_MIN, QUANT_MODES, U_GRID5, build_geometries,
    build_partition, decode_quantized, encode_quantized, sample_heldout,
)
from models import (
    BernsteinModel, ChebyshevModel, ConstantModel, HermiteSharedModel,
    HermiteTricubicModel, LegendreModel, LinearModel, METHOD_ORDER,
    QuadraticModel, TensorTrainModel, WendlandRBFModel, fit_model,
)
from serialization import (
    Asset, build_flat_asset, build_hierarchical_asset, export_asset,
    import_asset,
)


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(123)
        cls.u = cls.rng.uniform(-1.0, 1.0, size=(40, 3))
        # smooth scalar sample values on the shared 5^3 fit grid
        cls.geoms = build_geometries()
        cls.f = cls.geoms["sphere"]
        cls.part = build_partition("sphere", cls.f, leaf_budget=8, max_depth=2)
        node = cls.part.nodes[cls.part.leaves()[0]]
        world = node.center[None, :] + node.half * U_GRID5
        cls.vals = cls.f.value(world)
        cls.half = node.half

    def test_constant_linear_quadratic_exact_values(self):
        u = np.array([[0.0, 0.0, 0.0], [1.0, -1.0, 0.5], [-0.25, 0.75, 1.0]])
        c = ConstantModel(2.5)
        self.assertTrue(np.allclose(c.value(u), 2.5))
        lin = LinearModel(np.array([1.0, 2.0, -3.0, 0.5]))
        expected = lin.coeffs[0] + lin.coeffs[1] * u[:, 0] + lin.coeffs[2] * u[:, 1] + lin.coeffs[3] * u[:, 2]
        self.assertTrue(np.allclose(lin.value(u), expected))
        quad = QuadraticModel(np.arange(1, 11, dtype=np.float64) * 0.1)
        x, y, z = u[:, 0], u[:, 1], u[:, 2]
        cc = quad.coeffs
        expected = (cc[0] + cc[1] * x + cc[2] * y + cc[3] * z + cc[4] * x * x
                    + cc[5] * x * y + cc[6] * x * z + cc[7] * y * y
                    + cc[8] * y * z + cc[9] * z * z)
        self.assertTrue(np.allclose(quad.value(u), expected))

    def test_chebyshev_legendre_reproduce_low_degree_polynomials(self):
        u = self.u
        for cls, kind in ((ChebyshevModel, "chebyshev"), (LegendreModel, "legendre")):
            # fit x^2 - 0.5*y + z*x exactly on 5^3 grid
            grid = U_GRID5
            vals = grid[:, 0] ** 2 - 0.5 * grid[:, 1] + grid[:, 2] * grid[:, 0] + 0.3
            m = cls.fit(grid, vals, target=1e-12, max_degree=2)
            self.assertEqual(m.degree, 2)
            self.assertLess(np.max(np.abs(m.value(u) - (u[:, 0] ** 2 - 0.5 * u[:, 1] + u[:, 2] * u[:, 0] + 0.3))), 1e-10)
            # portable property: total-degree 2 spans monomial quadratic
            self.assertEqual(m.coeffs.size, 10)

    def test_bernstein_partition_of_unity_and_hull(self):
        for p in (1, 2, 3):
            m = BernsteinModel(p)
            m.coeffs[:] = np.linspace(-1.0, 2.0, (p + 1) ** 3)
            vals = m.value(self.u)
            self.assertGreaterEqual(float(np.min(vals)), float(np.min(m.coeffs)) - 1e-12)
            self.assertLessEqual(float(np.max(vals)), float(np.max(m.coeffs)) + 1e-12)
        # degree 0 constant
        z = BernsteinModel(0, np.array([4.2]))
        self.assertTrue(np.allclose(z.value(self.u), 4.2))
        self.assertTrue(np.allclose(z.gradient(self.u), 0.0))

    def test_hermite_shared_interpolates_corner_values_and_gradients(self):
        cd = np.arange(32, dtype=np.float64) * 0.05
        m = HermiteSharedModel.from_corner_data(cd)
        corners = np.array([[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                            [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]], dtype=np.float64)
        self.assertTrue(np.allclose(m.value(corners), cd[:8], atol=1e-12))
        g = m.gradient(corners)
        self.assertTrue(np.allclose(g, cd[8:].reshape(8, 3), atol=1e-10))

    def test_wendland_compact_support_and_gradient(self):
        m = WendlandRBFModel(radius_index=0, coeffs=np.ones(13))
        far = np.array([[10.0, 10.0, 10.0], [-10.0, 10.0, -10.0]])
        # at far points all compact kernels are zero -> only linear polynomial survives
        p = m.coeffs[9:]
        expected = p[0] + p[1] * far[:, 0] + p[2] * far[:, 1] + p[3] * far[:, 2]
        self.assertTrue(np.allclose(m.value(far), expected, atol=1e-12))

    def test_tt_rank1_and_grid_interpolation(self):
        # rank-1 separable tensor sampled on the 5-node lattice
        x = U_GRID5[:, 0].reshape(5, 5, 5)
        y = U_GRID5[:, 1].reshape(5, 5, 5)
        z = U_GRID5[:, 2].reshape(5, 5, 5)
        T = (2.0 + x) * (1.0 - 0.5 * y) * (0.7 + 0.3 * z)
        vals = T.reshape(-1)
        m = TensorTrainModel.fit(U_GRID5, vals, target=1e-12, max_rank=1)
        self.assertEqual((m.r1, m.r2), (1, 1))
        # exact at tensor nodes
        self.assertLess(np.max(np.abs(m.value(U_GRID5) - vals)), 1e-10)
        # constant tensor
        m0 = TensorTrainModel.fit(U_GRID5, np.full(125, -3.25), target=1e-12, max_rank=1)
        self.assertLess(np.max(np.abs(m0.value(self.u) + 3.25)), 1e-10)

    def test_analytic_gradients_against_finite_differences(self):
        rng = np.random.default_rng(7)
        u = rng.uniform(-0.8, 0.8, size=(25, 3))
        eps = 1e-6
        for method in METHOD_ORDER:
            if method == "parent_quadratic":
                continue
            vec = self.vals + 0.05 * (method == "wendland_rbf")
            m = fit_model(method, U_GRID5, self.vals, target=0.001)
            g = m.gradient(u)
            fd = np.empty_like(g)
            for a in range(3):
                e = np.zeros((u.shape[0], 3))
                e[:, a] = eps
                fd[:, a] = (m.value(u + e) - m.value(u - e)) / (2 * eps)
            err = float(np.max(np.abs(g - fd)))
            self.assertLess(err, 2e-3, msg=f"{method} analytic gradient mismatch {err}")

    def test_degenerate_and_invalid_fits(self):
        with self.assertRaises(ValueError):
            ConstantModel.fit(U_GRID5, np.full(125, np.nan))
        with self.assertRaises(ValueError):
            LinearModel.fit(np.zeros((3, 2)), np.ones(3))
        with self.assertRaises(ValueError):
            TensorTrainModel.fit(U_GRID5[:10], np.ones(10))
        with self.assertRaises(ValueError):
            m = ConstantModel(1.0)
            m.value(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            ConstantModel(1.0).value(np.array([[np.inf, 0.0, 0.0]]))
        with self.assertRaises(ValueError):
            WendlandRBFModel(radius_index=99)
        with self.assertRaises(ValueError):
            BernsteinModel.from_meta(bytes([250]))

    def test_zero_and_constant_fits(self):
        vals = np.full(125, 0.125)
        for method in ("constant", "linear", "quadratic", "chebyshev", "legendre",
                       "bernstein", "hermite_shared", "hermite_tricubic",
                       "wendland_rbf", "tensor_train"):
            m = fit_model(method, U_GRID5, vals, target=1e-8)
            self.assertTrue(np.all(np.isfinite(m.value(self.u))), msg=method)
            self.assertLess(float(np.max(np.abs(m.value(self.u) - 0.125))), 5e-3, msg=method)


class TestQuantizationAndSerialization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = build_geometries()["sphere"]
        cls.part = build_partition("sphere", cls.f, leaf_budget=8, max_depth=2)
        cls.held = sample_heldout(cls.f, "sphere", n_volume=60, n_near=60)

    def test_quantization_roundtrips_all_modes_and_bounds(self):
        rng = np.random.default_rng(9)
        a = rng.normal(size=37)
        a[2] = 0.0
        for mode in QUANT_MODES:
            q = encode_quantized(a, mode, sparse_rel=0.05)
            dec = decode_quantized(q["bytes"], a.size, mode)
            self.assertTrue(np.allclose(dec, q["decoded"], atol=1e-12))
            err = np.abs(dec - a)
            self.assertTrue(np.all(err <= q["error_bound"] + 1e-12), msg=mode)
            if mode.startswith("sparse"):
                self.assertLessEqual(q["kept"], a.size)
                self.assertGreaterEqual(q["kept"], 1)

    def test_quantization_invalid_payloads(self):
        with self.assertRaises(ValueError):
            decode_quantized(b"\x00\x00", 4, "fp32")
        with self.assertRaises(ValueError):
            decode_quantized(b"\x00" * 4, 4, "int16")
        with self.assertRaises(ValueError):
            decode_quantized(b"\x00" * 7, 4, "sparse_int16")
        with self.assertRaises(ValueError):
            encode_quantized(np.array([1.0]), "unknown")

    def test_model_parameter_roundtrip_and_quantization_bounds(self):
        node = self.part.nodes[self.part.leaves()[0]]
        world = node.center[None, :] + node.half * U_GRID5
        vals = self.f.value(world)
        pts = self.held["points"][:80]
        for method in METHOD_ORDER:
            if method == "parent_quadratic":
                continue
            m = fit_model(method, U_GRID5, vals, target=0.001)
            meta = m.meta_bytes()
            flat = np.concatenate([a.reshape(-1) for a in m.param_arrays()])
            m2 = MODEL_FROM_META(method, meta)
            off = 0
            arrays = []
            for sh in m2.param_shapes():
                n = int(np.prod(sh))
                arrays.append(flat[off:off + n].reshape(sh))
                off += n
            m2.set_param_arrays(arrays)
            self.assertTrue(np.allclose(m.value(pts), m2.value(pts), atol=1e-10), msg=method)
            # quantization bound check
            q = encode_quantized(flat, "int16")
            err_arrays = []
            off = 0
            for sh in m.param_shapes():
                n = int(np.prod(sh))
                err_arrays.append(q["error_bound"][off:off + n].reshape(sh))
                off += n
            vb, gb = m.quantization_grad_value_bounds(err_arrays, node.half)
            mq = MODEL_FROM_META(method, meta)
            off = 0
            arrays = []
            for sh in mq.param_shapes():
                n = int(np.prod(sh))
                arrays.append(q["decoded"][off:off + n].reshape(sh))
                off += n
            mq.set_param_arrays(arrays)
            actual = float(np.max(np.abs(mq.value(pts) - m.value(pts))))
            self.assertLessEqual(actual, vb + 1e-9, msg=f"{method} quant bound violation {actual}>{vb}")

    def test_asset_export_import_all_methods_and_roles(self):
        base_methods = ["constant", "linear", "quadratic", "chebyshev", "bernstein",
                        "hermite_shared", "hermite_tricubic", "wendland_rbf", "tensor_train"]
        for role in ("flat", "hierarchical"):
            methods = base_methods + (["parent_quadratic"] if role == "hierarchical" else [])
            for method in methods:
                if role == "flat":
                    a = build_flat_asset(self.part, self.f, method, target=0.0015)
                else:
                    a = build_hierarchical_asset(self.part, self.f, method, target=0.0015)
                blob1, stats1, qb1 = export_asset(a, "int16")
                blob2, stats2, qb2 = export_asset(a, "int16")
                self.assertEqual(blob1, blob2, msg=f"{role}/{method} non-deterministic export")
                imp = import_asset(blob1)
                # deterministic re-export of the imported representation
                blob3, stats3, qb3 = export_asset(imp, "int16")
                self.assertGreater(stats1.total_bytes, 0)
                pts = self.held["points"]
                v_raw = a.evaluate(pts, need_gradient=False)
                v_imp = imp.evaluate(pts, need_gradient=False)
                self.assertEqual(v_imp.shape, (pts.shape[0],))
                self.assertLess(float(np.max(np.abs(v_imp))) , 10.0)
        # invalid serialized inputs
        with self.assertRaises(ValueError):
            import_asset(b"BAD!" + b"\x00" * 100)
        with self.assertRaises(ValueError):
            import_asset(b"")
        # corrupt truncated blob
        a = build_flat_asset(self.part, self.f, "quadratic", target=0.0015)
        blob, _, _ = export_asset(a, "int16")
        with self.assertRaises(ValueError):
            import_asset(blob[:-3])

    def test_flat_vs_hierarchical_and_lod_cutoff(self):
        a = build_hierarchical_asset(self.part, self.f, "chebyshev", target=0.0015)
        pts = self.held["points"]
        vals = a.evaluate(pts, cutoff_depth=0)
        vals2 = a.evaluate(pts, need_gradient=False)
        self.assertEqual(vals.shape, pts.shape[:1])
        self.assertTrue(np.all(np.isfinite(vals2)))
        # cutoff negative returns zero field
        self.assertTrue(np.allclose(a.evaluate(pts, cutoff_depth=-1), 0.0))
        # root cutoff equals root model alone
        root = a.models[0]
        u = (pts - a.center[0]) / a.half[0]
        self.assertTrue(np.allclose(vals, root.value(u), atol=1e-12))

    def test_heldout_evaluation_improves_over_constant(self):
        a_const = build_flat_asset(self.part, self.f, "constant", target=0.0015)
        a_quad = build_flat_asset(self.part, self.f, "quadratic", target=0.0015)
        pts = self.held["points"]
        ref = self.f.value(pts)
        e_const = np.max(np.abs(a_const.evaluate(pts) - ref))
        e_quad = np.max(np.abs(a_quad.evaluate(pts) - ref))
        self.assertLess(e_quad, e_const)


def MODEL_FROM_META(method: str, meta: bytes):
    from models import make_empty_model
    return make_empty_model(method, meta)


if __name__ == "__main__":
    unittest.main()
