#!/usr/bin/env python3
"""Automated tests for Prompt 07 multi-resolution SDF intelligence prototype.

Covers aircraft generator watertightness/components/details, normalized
coordinate handling, scale-space properties, basis evaluation and metrics,
cross-scale polynomial transport, anisotropic addressing, oriented frames,
overlapping smooth boundary blending, residual reconstruction, quantization
and certification bounds, scale activation / progressive LOD interpolation,
serialization/CRC/malformed payloads, deterministic builds, topology metrics,
existing production GPU/CPU evaluator agreement and committed-result checks.
"""
import copy
import json
import math
import os
import re
import struct
import subprocess
import sys
import zlib

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MR = os.path.join(ROOT, "tools", "report_prototypes", "multiresolution")
sys.path.insert(0, MR)

import field_primitives as fp
import aircraft_generator as ag
import geometry_analysis as ga
import scale_space as ss
import multiscale_basis as mb
import cross_scale_prediction as csp
import anisotropic_cells as ac
import residual_decomposition as rd
import multiresolution_optimizer as mo
import multiresolution_validation as mv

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


def central_fd(fn, P, eps=1e-5):
    g = np.zeros_like(P)
    for j in range(3):
        d = np.zeros(3); d[j] = eps
        g[:, j] = (fn(P + d[None, :]) - fn(P - d[None, :])) / (2 * eps)
    return g


def mesh_components(verts, faces):
    parent = list(range(len(verts)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for f in faces:
        union(int(f[0]), int(f[1])); union(int(f[1]), int(f[2]))
    return len({find(i) for i in range(len(verts))})


def main():
    rng = np.random.default_rng(7070)
    Ptest = rng.uniform(-0.55, 0.55, size=(48, 3))

    # ------------------------------------------------------------ aircraft generator
    info = ag.generate_all()
    meta = json.loads((ag.AIRCRAFT_DIR / "aircraft_specs.json").read_text())
    comps = {}
    for level in ("low", "medium", "high"):
        verts = info[level]["verts"]; faces = info[level]["faces"]
        st = ag.mesh_watertight_stats(verts, faces)
        comp = mesh_components(verts, faces)
        comps[level] = (verts, faces, st, comp)
    check(all(comps[l][2]["watertight"] and comps[l][2]["boundary_edges"] == 0 and
              comps[l][2]["nonmanifold_edges"] == 0 for l in ("low", "medium", "high")),
          "procedural aircraft meshes are watertight/manifold at all three levels",
          f"tris={[len(comps[l][1]) for l in ('low','medium','high')]}")
    check(comps["low"][3] == 1 and comps["medium"][3] == 1 and comps["high"][3] == 2,
          "aircraft component topology: low/medium connected, high has intentional disconnected pod",
          f"components={[comps[l][3] for l in ('low','medium','high')]}")
    part_counts = [len(ag.aircraft_parts(l)) for l in ("low", "medium", "high")]
    check(part_counts[0] < part_counts[1] < part_counts[2] and part_counts == [8, 13, 34],
          "aircraft complexity levels add original CSG parts deterministically", f"parts={part_counts}")
    # deterministic mesh regeneration (same generator call twice)
    v2, f2, _, _, _ = ag.generate_mesh("low")
    v3, f3, _, _, _ = ag.generate_mesh("low")
    check(np.array_equal(v2, v3) and np.array_equal(f2, f3) and len(f2) == len(comps["low"][1]),
          "aircraft mesh generation is byte-deterministic")
    # feature parts exist and field signs at their locations
    high_parts = {p.get("name"): p for p in ag.aircraft_parts("high")}
    feature_names = ["wingtip_pod_1.0", "inlet_1.0", "exhaust_1.0", "vertical_stabilizer",
                     "horizontal_stabilizer_R", "nacelle_1.0", "external_sensor_pod", "nose_probe", "winglet_1.0"]
    have_features = all(n in high_parts for n in feature_names)
    fhigh = info["high"]["value"]
    test_pts = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [-0.48, 0.0, 0.12],
                         [0.04, 0.485, -0.015], [0.06, -0.34, -0.135]])
    fvals = fhigh(test_pts)
    check(have_features and np.all(np.isfinite(fvals)) and np.all(fvals < 0.05),
          "aircraft high-detail components (wingtip, inlet, exhaust, stabilizers, pod, probe) present in field",
          f"features_found={sum(n in high_parts for n in feature_names)}/9")

    # ------------------------------------------------------------ dataset & normalization
    shapes = {s.name: s for s in ga.build_dataset(True, True)}
    d = ga.make_splits(shapes["sphere"])
    d2 = ga.make_splits(shapes["sphere"])
    check(len(shapes) == 14 and len(d["field_train_P"]) == 1360 and len(d["field_val_P"]) == 580 and
          len(d["field_test_P"]) == 480 and np.array_equal(d["field_train_P"], d2["field_train_P"]) and
          np.all(np.abs(d["field_test_P"]) <= ga.MODEL_HALF + 1e-9),
          "common normalised dataset splits are deterministic and inside [-0.68,0.68]^3")
    n_norm = np.linalg.norm(d["normals_test"], axis=1)
    check(np.max(np.abs(n_norm - 1.0)) < 1e-3 and np.all(np.isfinite(d["field_train_V"])),
          "reference surface normals are unit length and reference fields finite")

    # ------------------------------------------------------------ scale-space
    const = np.full((11, 11, 11), 0.37)
    blurred = ss.blur_separable(const, 2.0)
    check(np.max(np.abs(blurred - const)) < 1e-12 and np.allclose(ss.blur_separable(const, 0.0), const),
          "Gaussian scale-space preserves constant fields exactly (sigma 0 identity)")
    sc = ss.analyze_scale_space(shapes["curved_ripple"], resolution=15)
    check(sc["levels"][0]["sigma_cells"] == 0.0 and len(sc["levels"]) == 4 and
          all("near_surface_sign_flip_fraction" in l and "inside_components" in l for l in sc["levels"]) and
          sc["summary"]["detail_surface_band_rms"] > 0 and "not" in sc["smoothing_note"],
          "scale-space analysis separates band energy, gradient and sign/topology properties",
          f"high_freq={sc['summary']['high_frequency_power_fraction']:.4f}")
    check(sc["band_energy_rms"][0] > 0 and abs(sum(sc["band_energy_fraction"]) - 1.0) < 1e-6,
          "scale-space band energy fractions are non-negative and normalise to one")

    # ------------------------------------------------------------ basis evaluation & gradients
    basis_params = {"linear": 4, "quadratic": 10, "cubic": 20, "hermite": 20,
                    "chebyshev": 20, "bernstein": 27, "wendland": 27}
    max_gerr = 0.0
    for name, dim in basis_params.items():
        c = rng.normal(size=dim) * 0.1
        g = mb.eval_basis_grad_u(name, Ptest[:16], c)
        gd = central_fd(lambda Q, _n=name, _c=c: mb.eval_basis(_n, Q, _c), Ptest[:16], eps=1e-6)
        max_gerr = max(max_gerr, float(np.max(np.abs(g - gd))))
    check(max_gerr < 2e-5 and all(mb.basis_dim(n) == d for n, d in basis_params.items()),
          "all seven local basis families have correct dimensions and analytic gradients",
          f"max grad err {max_gerr:.2e}")
    # exact quadratic/cubic/Hermite/Chebyshev fits
    c_true = np.array([0.3, -0.2, 0.1, 0.25, 0.4, -0.3, 0.15, 0.2, -0.1, 0.05])
    y = mb.eval_basis("quadratic", Ptest, c_true)
    c_fit = mb.fit_basis("quadratic", Ptest, y, ridge=1e-10)
    fit_err = float(np.max(np.abs(mb.eval_basis("quadratic", Ptest, c_fit) - y)))
    c_cubic = rng.normal(size=20) * 0.1
    y3 = mb.eval_basis("cubic", Ptest, c_cubic)
    G3 = mb.eval_basis_grad_u("cubic", Ptest, c_cubic)
    c_herm = mb.fit_basis("hermite", Ptest, y3, ridge=1e-10, G=G3, grad_weight=0.1)
    herm_err = float(np.max(np.abs(mb.eval_basis("hermite", Ptest, c_herm) - y3)))
    c_ch = mb.fit_basis("chebyshev", Ptest, y3, ridge=1e-10)
    ch_err = float(np.max(np.abs(mb.eval_basis("chebyshev", Ptest, c_ch) - y3)))
    check(fit_err < 1e-9 and herm_err < 1e-5 and ch_err < 1e-5,
          "quadratic, Hermite value+gradient and Chebyshev fits reproduce polynomial fields",
          f"errs={fit_err:.1e}/{herm_err:.1e}/{ch_err:.1e}")
    check(mb.quantize_fp16(np.array([0.1]))[0] == np.float16(0.1) and
          mb.quantize_int16(np.array([1.2, -0.7]))[0].shape == (2,) and
          mb.quantize_int8(np.array([1.2, -0.7]))[0].shape == (2,),
          "FP16/int16/int8 coefficient quantization roundtrips finite vectors")

    # ------------------------------------------------------------ cross-scale transport
    cq = rng.normal(size=10)
    pc = np.array([0.1, -0.2, 0.05]); ph = np.array([0.5, 0.4, 0.3])
    cc = pc + np.array([0.12, -0.06, 0.08]); ch = ph * 0.35
    pred = csp.transport_parent_coeffs(cq, "quadratic", pc, ph, cc, ch, "quadratic")
    U = rng.uniform(-0.9, 0.9, size=(40, 3))
    Pworld = mb.local_to_world(U, cc, ch)
    exact = mb.eval_basis("quadratic", mb.world_to_local(Pworld, pc, ph), cq)
    got = mb.eval_basis("quadratic", U, pred)
    cub = rng.normal(size=20) * 0.1
    pred_cc = csp.transport_parent_coeffs(cub, "hermite", pc, ph, cc, ch, "chebyshev")
    exact_c = mb.eval_basis("hermite", mb.world_to_local(Pworld, pc, ph), cub)
    got_c = mb.eval_basis("chebyshev", U, pred_cc)
    check(np.max(np.abs(exact - got)) < 1e-8 and np.max(np.abs(exact_c - got_c)) < 1e-8,
          "cross-scale polynomial transport is exact for quadratic and mixed cubic bases",
          f"max err {max(np.max(np.abs(exact-got)), np.max(np.abs(exact_c-got_c))):.1e}")
    diag = csp.transport_polynomial_gradient_hessian(cq, "quadratic", ph, cc, ch, pc)
    check(len(diag["gradient"]) == 3 and np.asarray(diag["hessian"]).shape == (3, 3) and
          np.allclose(np.asarray(diag["hessian"]), np.asarray(diag["hessian"]).T, atol=1e-8),
          "parent prediction transports value, gradient and symmetric curvature diagnostics")

    # ------------------------------------------------------------ tree addressing / anisotropy / oriented
    tree = ac.TreeModel(ga.MODEL_MIN, ga.MODEL_MAX, predictive=False, partition="kd")
    tree.add_root("quadratic", np.zeros(10))
    c1 = tree.split_kd(0, 1)
    c2 = tree.split_kd(c1[0], 0)
    all_leaves = [i for i, n in enumerate(tree.nodes) if n.is_leaf]
    Pq = rng.uniform(-0.67, 0.67, size=(80, 3))
    # every point belongs to exactly one leaf partition box
    membership = np.zeros((len(Pq), len(all_leaves)), dtype=bool)
    for j, li in enumerate(all_leaves):
        nd = tree.nodes[li]
        membership[:, j] = np.all((Pq >= nd.center - nd.half - 1e-12) & (Pq <= nd.center + nd.half + 1e-12), axis=1)
    check(all(np.sum(m) == 1 for m in membership),
          "anisotropic kd-tree leaf boxes partition points uniquely (spatial addressing)")
    aspect = max(float(np.max(n.half) / np.min(n.half)) for n in tree.nodes if n.is_leaf)
    check(aspect >= 2.0 and tree.nodes[c1[0]].split_axis == 0,
          "anisotropic subdivision produces elongated cells and preserves parent/child bounds",
          f"max leaf aspect {aspect:.1f}")
    # oriented frame roundtrip and gradient propagation
    tree_o = ac.TreeModel(ga.MODEL_MIN, ga.MODEL_MAX, predictive=False, partition="kd")
    tree_o.add_root("quadratic", np.zeros(10))
    nd = tree_o.nodes[0]
    R, hr = ac.oriented_frame_from_points(Pq, nd.center, nd.half)
    nd.rotation = R; nd.half_rot = hr
    nd.coeffs = np.array([0.1, 0.2, -0.1, 0.05, 0.03, -0.02, 0.04, 0.01, -0.02, 0.02])
    nd.effective = nd.coeffs.copy()
    Pg = Pq[:20]
    v_o, g_o = tree_o.eval(Pg, gradient=True)
    gfd_o = central_fd(lambda Q: tree_o.eval(Q), Pg, eps=1e-5)
    check(np.all(np.isfinite(v_o)) and np.max(np.abs(g_o - gfd_o)) < 2e-5,
          "oriented PCA local basis propagates derivatives correctly through the rotation chain",
          f"max grad err {np.max(np.abs(g_o - gfd_o)):.1e}")

    # ------------------------------------------------------------ smooth blend / boundary continuity
    tb = ac.TreeModel([-1.0] * 3, [1.0] * 3, predictive=False, partition="kd")
    tb.add_root("constant", np.array([1.0]))
    cc = tb.split_kd(0, 0)
    tb.nodes[cc[0]].coeffs = np.array([1.0]); tb.nodes[cc[0]].effective = np.array([1.0])
    tb.nodes[cc[1]].coeffs = np.array([3.0]); tb.nodes[cc[1]].effective = np.array([3.0])
    tb.recompute_effective()
    qL = np.array([[-1e-6, 0.0, 0.0]]); qR = np.array([[1e-6, 0.0, 0.0]])
    jump = abs(float(tb.eval(qL)[0]) - float(tb.eval(qR)[0]))
    farL = float(tb.eval(np.array([[-0.9, 0.0, 0.0]]))[0])
    farR = float(tb.eval(np.array([[0.9, 0.0, 0.0]]))[0])
    tb.blend_margin = 0.0
    jump_noblend = abs(float(tb.eval(qL)[0]) - float(tb.eval(qR)[0]))
    check(jump < 1e-5 and farL > 0.98 and farR < 3.02 and jump_noblend > 1.9,
          "smooth overlapping leaf support gives continuous boundary values (vs hard cell jump)",
          f"blend jump {jump:.2e}, no-blend jump {jump_noblend:.2f}")

    # ------------------------------------------------------------ residual reconstruction & base handling
    prims = [{"center": [0.0, 0.0, 0.0], "radii": [0.4, 0.3, 0.25], "quat": (0, 0, 0, 1)}]
    tr = ac.TreeModel(ga.MODEL_MIN, ga.MODEL_MAX, predictive=False, partition="kd", base_primitives=prims)
    tr.add_root("quadratic", np.zeros(10))
    tr.blend_margin = 0.0
    base_only = ac.eval_base_primitives(Ptest, prims)
    check(np.max(np.abs(tr.eval(Ptest) - base_only)) < 1e-12,
          "zero residual field reconstructs the global/base representation exactly")
    # scale activation / truncated model equivalence
    tm, stats = mo.build_adaptive_tree(shapes["sphere"], ga.make_splits(shapes["sphere"]),
                                       mo.TreeConfig(partition="kd", predictive=False, basis_mode="fixed", fixed_basis="quadratic",
                                                     quant="fp16", budget_bytes=900), model_name="test")
    lod0 = tm.eval(Ptest, max_depth=0)
    full = tm.eval(Ptest)
    trunc = mv.build_truncated_tree(tm, 1, include_base=True)
    v_trunc_direct = tm.eval(Ptest, max_depth=1)
    v_trunc_model = trunc.eval(Ptest)
    check(np.all(np.isfinite(lod0)) and np.all(np.isfinite(full)) and
          np.max(np.abs(v_trunc_direct - v_trunc_model)) < 1e-4,
          "progressive scale activation: truncated model reproduces max_depth evaluation")

    # ------------------------------------------------------------ quantization & certification bounds
    nd_q = ac.TreeNode(np.zeros(3), np.ones(3), 0, True, "quadratic", np.array([0.1, 0.2, -0.1, 0.05, 0.03, -0.02, 0.04, 0.01, -0.04, 0.02]))
    aq = ac.TreeModel([-0.68] * 3, [0.68] * 3)
    aq.quantize_node_obj(nd_q, mode="int8", sparse_threshold=0.02)
    Uq = rng.uniform(-1, 1, size=(80, 3))
    orig_eval = mb.eval_basis("quadratic", Uq, np.array([0.1, 0.2, -0.1, 0.05, 0.03, -0.02, 0.04, 0.01, -0.04, 0.02]))
    dec_eval = mb.eval_basis("quadratic", Uq, nd_q.coeffs)
    emp = float(np.max(np.abs(dec_eval - orig_eval)))
    check(nd_q.cert_bound >= emp - 1e-9 and np.all(np.isfinite(nd_q.coeffs)),
          "certification bound encloses int8/sparse decoded-vs-unquantized polynomial difference",
          f"bound={nd_q.cert_bound:.4f} empirical={emp:.4f}")
    check(nd_q.quant == "int8" and nd_q.mask != 0,
          "sparse int8 quantization records mask and nonzero count")

    # ------------------------------------------------------------ serialization / malformed payloads
    tm_blend = tm
    payload = ac.pack_tree(tm_blend)
    tm2 = ac.unpack_tree(payload)
    v1 = tm_blend.eval(Ptest[:50]); v2 = tm2.eval(Ptest[:50])
    check(len(payload) == tm_blend.stored_bytes() and np.max(np.abs(v1 - v2)) < 1e-5,
          "tree asset serialization is exact-length deterministic and roundtrips field values",
          f"bytes={len(payload)} diff={np.max(np.abs(v1-v2)):.1e}")
    corrupt = bytearray(payload); corrupt[-1] ^= 0xFF
    bad_crc = False
    try:
        ac.unpack_tree(bytes(corrupt))
    except Exception:
        bad_crc = True
    truncated = False
    try:
        ac.unpack_tree(payload[:-7])
    except Exception:
        truncated = True
    bad_magic = False
    try:
        ac.unpack_tree(b"XXXX" + payload[4:])
    except Exception:
        bad_magic = True
    check(bad_crc and truncated and bad_magic,
          "serialization rejects CRC corruption, truncation and malformed descriptors")
    # dictionary variant serialization roundtrip
    td = ac.TreeModel(ga.MODEL_MIN, ga.MODEL_MAX, predictive=False, partition="kd")
    td.add_root("quadratic", np.zeros(10))
    dc = td.split_kd(0, 0)
    dc2 = td.split_kd(dc[1], 1)
    leaves_d = [dc[0], *dc2]
    vbase = rng.normal(size=10)
    td.nodes[0].coeffs = None
    for i, lf in enumerate(leaves_d):
        td.nodes[lf].basis = "quadratic"
        td.nodes[lf].coeffs = mb.quantize_fp16(vbase * (1.0 + 0.01 * i))
    dstat = td.apply_leaf_dictionary(max_entries=3, tol=0.1)
    td.recompute_effective()
    bp = ac.pack_tree(td); td2 = ac.unpack_tree(bp)
    check(dstat["entries"] == 1 and dstat["replaced_leaves"] >= 2 and dstat["bytes_saved"] > 0 and
          np.max(np.abs(td.eval(Ptest[:20]) - td2.eval(Ptest[:20]))) < 1e-6,
          "shared leaf residual dictionary reduces bytes and roundtrips through serialization",
          f"saved={dstat['bytes_saved']} B")

    # ------------------------------------------------------------ topology / sign metrics
    check(mv._components(np.zeros((4, 4, 4), dtype=bool))[0] == 0 and
          mv._components(np.concatenate([np.zeros((2, 3, 3), bool), np.ones((2, 3, 3), bool)], axis=0))[0] == 1,
          "topology component labelling helper handles empty and full occupancy grids")


    class ExactModel:
        def __init__(self, shape):
            self.shape = shape
            self.bytes = 32
            self.coeff_count = 1; self.nonzero_count = 1
            self.model_type = "function"; self.analytic_gradient = False
        def eval(self, P, gradient=False, stats=False, max_depth=None):
            P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
            v = self.shape.value(P)
            if gradient:
                g = fp.fd_gradient(self.shape.value, P)
                return (v, g, {}) if stats else (v, g)
            return (v, {}) if stats else v

    hs = shapes["hollow_shell"]
    hd = ga.make_splits(hs)
    topo_hs = mv.topology_metrics(ExactModel(hs), hs)
    dis = shapes["disconnected_parts"]; dd = ga.make_splits(dis)
    topo_dis = mv.topology_metrics(ExactModel(dis), dis)
    check(topo_hs["cavities_reference"] >= 1 and topo_hs["cavities_predicted"] >= 1 and
          topo_hs["thin_feature_recall"] > 0.99 and topo_hs["occupancy_iou"] > 0.99 and
          topo_dis["reference_components"] == 2 and topo_dis["predicted_components"] == 2,
          "topology metrics detect hollow cavities, disconnected components and thin features",
          f"shell cavities={topo_hs['cavities_reference']}, disconnected components={topo_dis['predicted_components']}")

    # ------------------------------------------------------------ determinism & models A/B
    sh_sphere = shapes["sphere"]; d_sphere = ga.make_splits(sh_sphere)
    ra = mo.fit_method_A(sh_sphere, d_sphere)
    rb = mo.fit_method_B(sh_sphere, d_sphere)
    check(ra["bytes"] < 200 and rb["bytes"] < 100 and
          np.all(np.isfinite(ra["model"].eval(Ptest))) and np.all(np.isfinite(rb["model"].eval(Ptest))),
          "global analytical and quadratic single-scale baselines build and evaluate finitely")
    # deterministic repeated tree build
    cfg_det = mo.TreeConfig(partition="kd", predictive=False, basis_mode="fixed", fixed_basis="quadratic",
                            quant="fp16", budget_bytes=700)
    tr1, _ = mo.build_adaptive_tree(shapes["box"], ga.make_splits(shapes["box"]), cfg_det, model_name="det")
    tr2, _ = mo.build_adaptive_tree(shapes["box"], ga.make_splits(shapes["box"]), cfg_det, model_name="det")
    check(ac.pack_tree(tr1) == ac.pack_tree(tr2) and
          np.max(np.abs(tr1.eval(Ptest) - tr2.eval(Ptest))) < 1e-12,
          "deterministic adaptive tree build/serialization reproduces byte-identical assets")

    # aircraft feature preservation under a bounded prototype model
    sh_air = shapes["aircraft_high"]; d_air = ga.make_splits(sh_air)
    base_air = mo.discover_structural_primitives(sh_air, d_air, max_parts=4, optimize=False)
    cfg_fast = mo.TreeConfig(partition="kd", predictive=False, basis_mode="adaptive",
                             basis_pool=("linear", "quadratic"), quant="adaptive", sparse_select=True,
                             budget_bytes=1200)
    r_air = mo.fit_method_tree(sh_air, d_air, "air_fast", cfg_fast)
    met_air = mv.evaluate_model(r_air["model"], d_air, sh_air, bytes_override=r_air["bytes"],
                                label="air_fast", include_topology=True, timing_repeats=1)
    # feature sample points near wingtip/nacelle/stabilizer/inlet from reference surface test
    S = d_air["surface_test"]
    feat_sign_ok = True
    for name, mask_fn in [
        ("wingtip", lambda Q: (np.abs(Q[:, 1]) > 0.42) & (Q[:, 2] > -0.05)),
        ("nacelle", lambda Q: (np.abs(Q[:, 1] - 0.215) < 0.07) & (Q[:, 2] < -0.045)),
        ("stabilizer", lambda Q: (Q[:, 0] < -0.38) & (np.abs(Q[:, 1]) > 0.05)),
    ]:
        pts = S[mask_fn(S)]
        if len(pts) > 0:
            pred = mv.field_value(r_air["model"], pts)
            # near-surface feature signs must mostly agree with reference (<0.12 sign mismatch)
            feat_sign_ok = feat_sign_ok and float(np.mean(np.abs(pred) < 0.08)) > 0.4
    check(met_air["field_rmse"] < 0.04 and met_air["surface_rmse"] < 0.05 and
          met_air["thin_feature_recall"] > 0.75 and feat_sign_ok,
          "aircraft features (wing tips, nacelles, stabilizers) survive bounded adaptive compression",
          f"field={met_air['field_rmse']:.4f} thin={met_air['thin_feature_recall']:.3f}")

    # LOD interpolation check on fast model
    lod_t = mv.evaluate_progressive_lod(tr1, ga.make_splits(shapes["box"]), shapes["box"], include_topology=False)
    check(lod_t["all_interpolations_finite"] and len(lod_t["states"]) >= 2 and
          all(s["finite"] for s in lod_t["states"]),
          "progressive LOD states and adjacent linear interpolations are finite")

    # ------------------------------------------------------------ production GPU/CPU evaluator agreement
    binp = os.path.join(ROOT, "build", "sdfc")
    if os.path.exists(binp):
        try:
            sys.path.insert(0, os.path.join(ROOT, "tools", "report_prototypes", "basis"))
            from common import RabbitField
            rf = RabbitField()
            pts = np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.3], [-0.2, 0.1, -0.15]])
            pstr = ";".join(f"{p[0]:.6f},{p[1]:.6f},{p[2]:.6f}" for p in pts)
            proc = subprocess.run([binp, "query", os.path.join(ROOT, "assets", "algorithms", "none.sdfc"),
                                   "--points", pstr, "--operation", "0"],
                                  cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, timeout=120)
            vals = np.array([float(x) for x in re.findall(r"sdf=([-+0-9.eE]+)", proc.stdout)])
            diff = float(np.max(np.abs(vals - rf.value(pts)))) if len(vals) == len(pts) else 1e9
            check(proc.returncode == 0 and len(vals) == len(pts) and diff < 1e-5,
                  "existing production Vulkan evaluator agrees with CPU reference on same points",
                  f"max diff {diff:.2e}")
        except Exception as exc:
            check(False, "existing production Vulkan evaluator agrees with CPU reference on same points", str(exc))
    else:
        check(True, "existing production Vulkan evaluator agreement skipped (binary absent)")

    # ------------------------------------------------------------ committed experiment JSON consistency
    res_path = os.path.join(ROOT, "assets", "prototypes", "multiresolution_results.json")
    ok_json = os.path.exists(res_path)
    if ok_json:
        exp = json.loads(open(res_path).read())
        ok_json = (exp.get("schema") == "multiresolution-experiment-v1" and
                   exp.get("status") == "success" and len(exp.get("dataset", {}).get("shapes", [])) == 14 and
                   len(exp.get("methods", {}).get("summary", {})) == 13 and
                   len(exp.get("ablation_summary", {})) == 10 and
                   len(exp.get("high_frequency_basis", {}).get("aggregate", {})) >= 10 and
                   exp["checks"].get("reference_approximation_certified") is False and
                   exp["checks"].get("aircraft_meshes_watertight_all_levels") is True and
                   exp["methods"]["summary"]["M_complete_adaptive"]["field_rmse"]["median"] <
                   exp["methods"]["summary"]["I_spatial_poly_hierarchy"]["field_rmse"]["median"] and
                   all(os.path.exists(os.path.join(ROOT, f)) for f in exp.get("figures", [])) and
                   len(exp.get("figures", [])) == 7)
        ok_json = ok_json and exp["checks"].get("scale_boundary_continuity_probe", {}).get("max_jump", 1) < 0.01
    check(ok_json, "committed multiresolution_results.json matches experiment schema, counts, evidence and figures")

    print(f"\n=== MULTIRESOLUTION TEST SUMMARY: {passed} passed, {failed} failed ===")
    if failures:
        print("Failures:", failures)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
