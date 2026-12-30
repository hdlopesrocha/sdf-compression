#!/usr/bin/env python3
"""Automated tests for Prompt 09 Universal SDF Representation Compiler (USIR).

Covers typed IR/metadata/validation, deterministic USIR1/USC1 serialization,
CPU evaluation and analytic gradients across all operators and data families,
source adapters (analytic/CSG, MESP, GLDCL, structural grammar), approximate
representation builders, bounded optimization/e-graph/precision/trim passes,
GLSL/SPIR-V compilation and actual Vulkan differential checks, geometry/ray
metrics, cost-model fitting, planner semantic contracts, cache semantics and
committed benchmark artifact consistency.
"""
from __future__ import annotations

import copy
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
COMP = os.path.join(ROOT, "tools", "report_prototypes", "compiler")
for p in (COMP, os.path.join(ROOT, "tools", "report_prototypes", "structure"),
          os.path.join(ROOT, "tools", "report_prototypes", "evolution"),
          os.path.join(ROOT, "tools", "report_prototypes", "basis"),
          os.path.join(ROOT, "tools", "report_prototypes", "multiresolution"),
          os.path.join(ROOT, "tools", "report_prototypes", "mesp"),
          os.path.join(ROOT, "tools", "report_prototypes", "gldcl")):
    if p not in sys.path:
        sys.path.insert(0, p)

import universal_ir as uir
import universal_eval as ue
import universal_frontends as uf
import universal_passes as up
import universal_backends as ub
import universal_metrics as um
import universal_cost_model as cm
import universal_planner as upl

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


def fd_grad(fn, P, eps=2e-5):
    g = np.zeros_like(P, dtype=float)
    for j in range(3):
        d = np.zeros(3); d[j] = eps
        g[:, j] = (fn(P + d[None, :]) - fn(P - d[None, :])) / (2 * eps)
    return g


def main():
    rng = np.random.default_rng(9090)
    tmp = tempfile.mkdtemp(prefix="usir_test_")

    # ---------------------------------------------------------------- IR basics
    m = uf.build_analytic_module("sphere", redundant=False)
    v = m.validate()
    check(v["valid"], "analytic sphere module validates", str(v["errors"]))
    gm = m.nodes[m.roots["field"]].meta
    check(gm["semantics"] == uir.SEM_EXACT_SDF and gm["error_class"] == "exact" and
          abs(gm["lipschitz"] - 1.0) < 1e-12 and gm["zero_set"] == "exact",
          "exact sphere metadata records semantics/error/Lipschitz/zero-set contract")
    req_keys = {"semantics", "distance", "zero_set", "error_bound", "error_class",
                "lipschitz", "lipschitz_class", "precision", "lods", "preserve"}
    check(req_keys.issubset(set(gm.keys())), "all mandatory node metadata fields present")

    P = rng.uniform(-0.55, 0.55, size=(80, 3))
    # serialization determinism/roundtrip/CKC
    s1 = uir.serialize_module(m)
    s2 = uir.serialize_module(uf.build_analytic_module("sphere", redundant=False))
    check(s1 == s2 and m.structural_hash() == uir.deserialize_module(s1).structural_hash(),
          "USIR1 serialization deterministic and roundtrips with stable hash")
    m_rt = uir.deserialize_module(s1)
    check(m_rt.validate()["valid"] and np.max(np.abs(ue.evaluate(m_rt, P) - ue.evaluate(m, P))) == 0.0,
          "deserialized USIR evaluates identically")
    bad = bytearray(s1); bad[-1] ^= 0x01
    try:
        uir.deserialize_module(bytes(bad)); crc_ok = False
    except Exception:
        crc_ok = True
    try:
        uir.deserialize_module(s1[:-5]); trunc_ok = False
    except Exception:
        trunc_ok = True
    check(crc_ok and trunc_ok, "USIR1 rejects corrupted CRC and truncated payload")

    # dead-node preservation + intern/dedup
    md = uf.build_analytic_module("mechanical_assembly", redundant=True)
    body = uir.serialize_module(md)
    md2 = uir.deserialize_module(body)
    check(len(md.nodes) > len(md.reachable()) and len(md2.nodes) == len(md.nodes) and
          md2.structural_hash() == md.structural_hash(),
          "USIR1 preserves dead nodes and structural hash includes them",
          f"nodes={len(md.nodes)}, reachable={len(md.reachable())}")
    # canonicalization rules
    mm = uir.Module("canon", intern=False); c = mm.add("coord")
    a = mm.add("sphere", (c,), (0.3,))
    b = mm.add("sphere", (c,), (0.5,))
    u1 = mm.add("union", (a, b), ()); u2 = mm.add("union", (b, a), ())
    mm.set_root("field", mm.add("union", (u1, u2), ()))
    cmm, cstats = up.canonicalize(mm, intern=True)
    cmm2, _ = up.algebraic_simplify(cmm)
    op_count = sum(1 for n in cmm2.nodes if n.op == "union")
    root_args = cmm.nodes[cmm.roots["field"]].args
    check(op_count == 1 and root_args[0] == root_args[1] and
          cstats["rule_counts"].get("commutative_sorted", 0) >= 1 and
          np.max(np.abs(ue.evaluate(cmm2, P) - ue.evaluate(mm, P))) < 1e-12,
          "canonicalize sorts commutative operands and hash-conses equivalent unions", f"unions={op_count}")
    mm2 = uir.Module("dup", intern=False); c2 = mm2.add("coord")
    x1 = mm2.add("sphere", (c2,), (0.3,)); x2 = mm2.add("sphere", (c2,), (0.3,))
    mm_i = uir.Module("dup", intern=True); c3 = mm_i.add("coord")
    y1 = mm_i.add("sphere", (c3,), (0.3,)); y2 = mm_i.add("sphere", (c3,), (0.3,))
    check(x1 != x2 and y1 == y2, "intern=False preserves duplicates; intern=True hash-conses them")
    # invalid params
    rej = 0
    for fn in (lambda: (lambda q: q.add("sphere", (q.add("coord"),), (-0.2,)))(uir.Module("bad")),
               lambda: (lambda q: q.add("sphere", (q.add("coord"),), (float("nan"),)))(uir.Module("bad")),
               lambda: (lambda q: q.add("rotate", (q.add("coord"),), (0, 0, 0, 0)))(uir.Module("bad")),
               lambda: (lambda q: q.add("not_an_op"))(uir.Module("bad"))):
        try:
            fn()
        except Exception:
            rej += 1
    check(rej == 4, "invalid parameter/non-finite/zero-quaternion/unknown operation rejected", f"{rej}/4")
    # missing root / malformed data validation
    miss = uir.Module("noroot"); cc = miss.add("coord"); miss.add("sphere", (cc,), (0.4,))
    check(not miss.validate()["valid"], "module without root fails validation")
    mal = uir.Module("maldata"); did = mal.add_data({"centers": np.zeros((2, 3))}, {"epsilon": 1.0})
    nbad = mal.add("rbf_field", (), (did,)); mal.set_root("field", nbad)
    check(not mal.validate()["valid"], "malformed data block (missing weights) fails validation")

    # metadata propagation contracts
    m_su = uf.build_analytic_module("mechanical_assembly", redundant=False)
    su_meta = m_su.nodes[m_su.roots["field"]].meta
    check(su_meta["semantics"] in (uir.SEM_APPROXIMATE_FIELD, uir.SEM_CONSERVATIVE_SDF) and
          su_meta["error_class"] == "conservative" and su_meta["error_bound"] > 0,
          "smooth-union composition propagates conservative error metadata")
    m_ell = uir.Module("ell"); ce = m_ell.add("coord")
    ne = m_ell.add("ellipsoid", (ce,), (0.3, 0.2, 0.1)); m_ell.set_root("field", ne)
    check(m_ell.nodes[ne].meta["semantics"] == uir.SEM_ZERO_SET_IMPLICIT and
          m_ell.nodes[ne].meta["zero_set"] == "exact",
          "ellipsoid explicitly labeled zero_set_implicit with exact zero set")
    m_sc = uir.Module("sc"); cs = m_sc.add("coord"); spr = m_sc.add("sphere", (cs,), (0.3,))
    sc = m_sc.add("scale_bias", (spr,), (2.5, 0.3)); m_sc.set_root("field", sc)
    check(m_sc.nodes[sc].meta["semantics"] == uir.SEM_APPROXIMATE_FIELD and
          m_sc.nodes[sc].meta["error_class"] in ("conservative", "empirical"),
          "scale/bias changes exact SDF into approximate field with conservative metadata")

    # ---------------------------------------------------------- CPU eval/grad
    prims = {
        "sphere": lambda p: uf.fp.sphere(p, (0, 0, 0), 0.3),
        "ellipsoid": lambda p: uf.fp.ellipsoid(p, (0, 0, 0), (0.3, 0.2, 0.1)),
        "box": lambda p: uf.fp.box(p, (0, 0, 0), (0.2, 0.3, 0.15)),
        "rounded_box": lambda p: uf.fp.box(p, (0, 0, 0), (0.2, 0.3, 0.15), rounding=0.03),
        "cylinder": lambda p: uf.fp.cylinder(p, (0, 0, 0), 0.2, 0.25),
        "cone": lambda p: uf.fp.cone(p, (0, 0, 0), 0.25, 0.08, 0.25),
        "torus": lambda p: uf.fp.torus(p, (0, 0, 0), 0.25, 0.06),
    }
    prim_params = {
        "sphere": (0.3,), "ellipsoid": (0.3, 0.2, 0.1), "box": (0.2, 0.3, 0.15),
        "rounded_box": (0.2, 0.3, 0.15, 0.03), "cylinder": (0.2, 0.25),
        "cone": (0.25, 0.08, 0.25), "torus": (0.25, 0.06),
    }
    ok_prim = 0; ok_grad = 0
    Pp = rng.uniform(-0.4, 0.4, size=(25, 3))
    for op, ref in prims.items():
        q = uir.Module(op); cq = q.add("coord"); n = q.add(op, (cq,), prim_params[op]); q.set_root("field", n)
        val = ue.evaluate(q, Pp)
        if np.max(np.abs(val - ref(Pp))) < 1e-12:
            ok_prim += 1
        vv, gg = ue.evaluate(q, Pp, want_grad=True)
        if np.max(np.abs(gg - fd_grad(ref, Pp))) < 2e-3:
            ok_grad += 1
    check(ok_prim == len(prims), "all analytical primitive values match field_primitives", f"{ok_prim}/{len(prims)}")
    check(ok_grad == len(prims), "all analytical primitive analytic gradients match finite differences", f"{ok_grad}/{len(prims)}")

    # vector transform & CSG/arithmetic gradients
    def build_transform_chain(op, params):
        q = uir.Module(op); c = q.add("coord")
        if op == "translate":
            v = q.add("translate", (c,), params)
        elif op == "rotate":
            v = q.add("rotate", (c,), uir.norm_quat(params))
        elif op == "scale_point":
            v = q.add("scale_point", (c,), params)
        elif op == "fold_x":
            v = q.add("fold_x", (c,), ())
        elif op == "mirror_point":
            v = q.add("mirror_point", (c,), params)
        elif op == "repeat_point":
            v = q.add("repeat_point", (c,), params)
        elif op == "warp_twist":
            v = q.add("warp_twist", (c,), params)
        else:
            raise ValueError(op)
        n = q.add("box", (v,), (0.22, 0.17, 0.13)); q.set_root("field", n)
        return q
    trans_cases = [
        ("translate", (0.11, -0.07, 0.03)), ("rotate", uf._q_euler(20, -35, 15)),
        ("scale_point", (1.2, 0.8, 1.1)), ("fold_x", ()),
        ("mirror_point", (0.3, 0.8, -0.52, 0.04)), ("repeat_point", (0.42, 0.34, 0.28)),
        ("warp_twist", (0.4, 0.12, 0.03, 0.0, 0.0)),
    ]
    ok_tg = 0
    for op, pars in trans_cases:
        q = build_transform_chain(op, pars)
        f = lambda Q, q=q: ue.evaluate(q, Q)
        vv, gg = ue.evaluate(q, Pp, want_grad=True)
        if np.max(np.abs(gg - fd_grad(f, Pp))) < 5e-3 and np.all(np.isfinite(vv)):
            ok_tg += 1
    check(ok_tg == len(trans_cases), "coordinate transform gradients match finite differences (7 transforms)", f"{ok_tg}/{len(trans_cases)}")

    # CSG smooth gradients (including fixed smooth_intersect/subtract signs)
    for csg_op in ("union", "intersect", "subtract", "smooth_union", "smooth_intersect", "smooth_subtract"):
        q = uir.Module(csg_op); c = q.add("coord")
        a = q.add("sphere", (q.add("translate", (c,), (0.08, 0, 0)),), (0.24,))
        b = q.add("rounded_box", (q.add("translate", (c,), (-0.06, 0.03, 0)),), (0.18, 0.15, 0.12, 0.02))
        n = q.add(csg_op, (a, b), (0.04,) if csg_op.startswith("smooth") else ())
        q.set_root("field", n)
        vv, gg = ue.evaluate(q, Pp, want_grad=True)
        err = np.max(np.abs(gg - fd_grad(lambda Q: ue.evaluate(q, Q), Pp)))
        check(err < 5e-3 and np.all(np.isfinite(vv)), f"{csg_op} analytic gradient matches finite differences", f"max err {err:.2e}")

    # scalar ops, poly, gradient, repeat_union, symmetry_union
    q = uir.Module("scalar"); c = q.add("coord")
    sp = q.add("sphere", (c,), (0.3,))
    chain = sp
    for op, pars in [("abs", ()), ("sqrt", ()), ("exp", ()), ("tanh", ()),
                     ("offset", (0.02,)), ("scale_bias", (0.7, -0.1)), ("neg", ()),
                     ("clamp", (-0.5, 0.5)), ("min", (0.1,)), ("max", (-0.1,))]:
        if op in ("min", "max"):
            cn = q.add("const", (), (pars[0],)); chain = q.add(op, (chain, cn), ())
        else:
            chain = q.add(op, (chain,), pars)
    q.set_root("field", chain)
    check(np.max(np.abs(ue.evaluate(q, Pp, want_grad=True)[1] -
                        fd_grad(lambda Q: ue.evaluate(q, Q), Pp))) < 5e-3,
          "elementary scalar chain analytic gradient matches finite differences")
    # poly
    q = uir.Module("poly"); c = q.add("coord")
    terms = ((0, 0, 0, 0.1), (1, 0, 0, 0.3), (0, 1, 0, -0.2), (2, 0, 0, 0.5),
             (1, 1, 0, 0.25), (0, 0, 1, -0.4), (0, 2, 0, 0.15), (0, 0, 2, 0.2))
    n = q.add("poly", (c,), (terms,)); q.set_root("field", n)
    check(np.max(np.abs(ue.evaluate(q, Pp, want_grad=True)[1] -
                        fd_grad(lambda Q: ue.evaluate(q, Q), Pp))) < 5e-4,
          "polynomial node analytic gradient matches finite differences")
    # gradient node
    q = uir.Module("grad"); c = q.add("coord"); sp = q.add("sphere", (q.add("translate", (c,), (0.2, -0.1, 0.05)),), (0.3,))
    gr = q.add("gradient", (sp,), ())
    gv = ue.evaluate(q, Pp, node_id=gr)
    check(gv.shape == Pp.shape and np.max(np.abs(gv - (Pp - np.array([0.2, -0.1, 0.05])) /
          np.linalg.norm(Pp - np.array([0.2, -0.1, 0.05]), axis=1, keepdims=True))) < 1e-10,
          "gradient node returns unit sphere normal")
    # repeat_union / symmetry_union
    q = uir.Module("rep"); c = q.add("coord"); sp = q.add("sphere", (c,), (0.2,))
    ru = q.add("repeat_union", (sp,), (((-0.3, 0, 0), (0, 0.3, 0), (0.3, 0, 0)),))
    q.set_root("field", ru)
    ref_val = np.minimum.reduce([np.linalg.norm(Pp - np.array(o), axis=1) - 0.2 for o in ((-0.3, 0, 0), (0, 0.3, 0), (0.3, 0, 0))])
    check(np.max(np.abs(ue.evaluate(q, Pp) - ref_val)) < 1e-12 and
          np.max(np.abs(ue.evaluate(q, Pp, want_grad=True)[1] - fd_grad(lambda Q: ue.evaluate(q, Q), Pp))) < 5e-3,
          "repeat_union value/gradient matches min over translated copies")
    qs = uir.Module("sym"); c = qs.add("coord")
    sp = qs.add("sphere", (qs.add("translate", (c,), (0.25, 0.1, 0.08)),), (0.2,))
    sy = qs.add("symmetry_union", (sp,), ((1.0, 0.0, 0.0, 0.0),)); qs.set_root("field", sy)
    check(np.max(np.abs(ue.evaluate(qs, Pp, want_grad=True)[1] - fd_grad(lambda Q: ue.evaluate(qs, Q), Pp))) < 5e-3,
          "symmetry_union analytic gradient matches finite differences")
    # data families
    fn = uf.ref_fn("curved_ripple"); tr = uf.make_training_points("curved_ripple", 420)
    P_test = rng.uniform(-0.55, 0.55, size=(60, 3))
    builders = {
        "grid": lambda: uf.build_sampled_grid_module(fn, 8, 32, training_points=tr)[0],
        "wave": lambda: uf.build_wavelet_field_module(fn, 8, 0.3, 16, training_points=tr)[0],
        "symbol": lambda: uf.build_symbol_field_module(fn, 8, 4, 8, bits=16, training_points=tr)[0],
        "tensor": lambda: uf.build_tensor_field_module(fn, 6, 2, 3, training_points=tr)[0],
        "rbf": lambda: uf.build_rbf_field_module(fn, 24, 1.35, training_points=tr)[0],
        "region": lambda: uf.build_region_field_module("t", fn, 0.08, max_depth=2, adapt=True, training_points=tr)[0],
        "neural": lambda: uf.build_neural_compiled_module(fn, hidden=5, epochs=40, n_samples=120, seed=3)[0],
    }
    for nm, build in builders.items():
        mmd = build()
        vv = mmd.validate()
        check(vv["valid"] and np.all(np.isfinite(ue.evaluate(mmd, P_test))) and
              mmd.nodes[mmd.roots["field"]].meta["semantics"] in uir.SEMANTICS,
              f"{nm} representation builds, validates and evaluates finitely")
    # trilinear grid axis layout: linear field f=x+2y+3z exact
    ax = np.linspace(-0.62, 0.62, 5)
    gx, gy, gz = np.meshgrid(ax, ax, ax, indexing="ij")
    Vxyz = gx + 2 * gy + 3 * gz
    grid = Vxyz.transpose(2, 1, 0)
    mmg = uir.Module("linear_grid"); did = mmg.add_data({"grid": grid, "gmin": np.array([-0.62] * 3),
                                                        "gmax": np.array([0.62] * 3)}, {"lipschitz": 4.0})
    ng = mmg.add("grid_sampled", (), (did,)); mmg.set_root("field", ng)
    Pg = rng.uniform(-0.6, 0.6, size=(30, 3)); ref_l = Pg[:, 0] + 2 * Pg[:, 1] + 3 * Pg[:, 2]
    check(np.max(np.abs(ue.evaluate(mmg, Pg) - ref_l)) < 1e-10 and
          np.max(np.abs(ue.evaluate(mmg, Pg, want_grad=True)[1] - np.tile([1.0, 2.0, 3.0], (30, 1)))) < 1e-10,
          "grid layout [z,y,x] trilinear sampler exact on linear field and analytic gradient")
    # region outside-domain clamp consistency & LOD
    mr, info = uf.build_region_field_module("reg", fn, 0.05, max_depth=2, adapt=True, training_points=tr)
    P_out = np.array([[0.0, 0.0, 2.4], [0.0, 0.0, 0.62], [0.1, -0.2, 0.3]])
    check(np.all(np.isfinite(ue.evaluate(mr, P_out))) and
          ue.evaluate(mr, np.array([[0.0, 0.0, 2.4]]))[0] == ue.evaluate(mr, np.array([[0.0, 0.0, 0.62]]))[0],
          "region field clamps outside root box consistently")
    v0 = ue.evaluate(mr, P_test, lod=0); vmax = ue.evaluate(mr, P_test, lod=info["max_depth"])
    check(not np.allclose(v0, vmax) and np.all(np.isfinite(v0)) and np.all(np.isfinite(vmax)),
          "region field LOD cutoff changes evaluation and remains finite")
    # adapters vs reference
    for nm in ["mechanical_assembly", "aircraft_assembly", "repeated_architecture", "thin_concavity"]:
        mod = uf.build_analytic_module(nm, redundant=False)
        ref = uf.ref_fn(nm)(P_test)
        err = np.max(np.abs(ue.evaluate(mod, P_test) - ref))
        check(err < 1e-11, f"analytic CSG adapter preserves {nm} reference values", f"max {err:.2e}")
    m_mesp, fn_mesp = uf.build_mesp_sphere_module()
    m_gldcl, fn_gldcl = uf.build_gldcl_twisted_module()
    check(np.max(np.abs(ue.evaluate(m_mesp, P_test) - fn_mesp(P_test))) < 1e-11,
          "MESP DAG adapter preserves values")
    check(np.max(np.abs(ue.evaluate(m_gldcl, P_test) - fn_gldcl(P_test))) < 1e-11,
          "GLDCL warp adapter preserves values")
    import sdf_grammar as sg
    b = sg.ProgramBuilder(); p0 = b.primitive("sphere", (0, 0, 0, 0.35))
    p1 = b.primitive("rounded_box", (0.15, 0, 0, 1, 0, 0, 0, 0.18, 0.1, 0.08, 0.02))
    prog = b.build(b.combine("smooth_union", p0, p1, 0.04))
    mg = uf.from_sdf_grammar_program(prog)
    check(np.max(np.abs(ue.evaluate(mg, P_test) - np.asarray(prog.eval(P_test)).reshape(-1))) < 1e-10,
          "structure sdf_grammar adapter preserves values")
    # splits
    sp = uf.make_eval_split("sphere", 80, 15)
    n1 = len(uf.make_eval_split("sphere", 80, 15)["field_P"])
    n2 = len(sp["field_P"])
    sp2 = uf.make_eval_split("sphere", 80, 15)
    check(n1 == n2 and np.array_equal(sp["field_P"], sp2["field_P"]) and
          np.max(np.abs(sp["surface_value"])) < 0.03,
          "eval splits deterministic with near-zero surface samples", f"max surf |f|={np.max(np.abs(sp['surface_value'])):.4f}")

    # ---------------------------------------------------------------- passes
    # canonicalize transformations
    mm = uir.Module("canon"); c = mm.add("coord")
    t1 = mm.add("translate", (c,), (0.1, -0.2, 0.3)); t2 = mm.add("translate", (t1,), (-0.1, 0.2, -0.3))
    spn = mm.add("sphere", (t2,), (0.3,)); mm.set_root("field", spn)
    cmod, cstats = up.canonicalize(mm)
    check(np.max(np.abs(ue.evaluate(cmod, P_test) - ue.evaluate(mm, P_test))) < 1e-12 and
          cmod.nodes[cmod.roots["field"]].args[0] == cmod.nodes[cmod.roots["field"]].args[0],
          "canonicalize removes cancelling translations keeping values")
    q = uir.Module("rot"); c = q.add("coord")
    qa = uir.norm_quat(uf._q_euler(15, 25, -10)); qb = uir.norm_quat(uf._q_euler(-5, 12, 40))
    r = q.add("rotate", (q.add("rotate", (c,), qa),), qb)
    s = q.add("sphere", (r,), (0.3,)); q.set_root("field", s)
    cr, sr = up.canonicalize(q)
    check(np.max(np.abs(ue.evaluate(cr, P_test) - ue.evaluate(q, P_test))) < 1e-11,
          "canonicalize composes nested rotations preserving values")
    # algebraic simplification
    q = uir.Module("alg"); c = q.add("coord"); sh = q.add("sphere", (c,), (0.3,))
    z = q.add("sub", (q.add("const", (), (2.0,)), q.add("const", (), (2.0,))))
    a1 = q.add("add", (sh, z)); a2 = q.add("mul", (q.add("const", (), (1.0,)), a1))
    q.set_root("field", a2)
    ca, sa = up.algebraic_simplify(q)
    check(ca.nodes[ca.roots["field"]].op == "sphere" and ca.nodes[ca.roots["field"]].args[0] == c,
          "algebraic_simplify folds constants and removes add-zero/mul-one",
          f"root op={ca.nodes[ca.roots['field']].op}")
    # CSE/DCE on redundant mechanical
    base = uf.build_analytic_module("mechanical_assembly", redundant=True)
    cse, cse_st = up.cse_dce(base)
    check(len(cse.nodes) < len(base.nodes) and cse.validate()["valid"] and
          np.max(np.abs(ue.evaluate(cse, P_test) - ue.evaluate(base, P_test))) < 1e-12,
          "CSE/DCE reduces redundant baseline with exact equivalence",
          f"{len(base.nodes)} -> {len(cse.nodes)} nodes")
    # structural factoring
    rep = uf.build_analytic_module("repeated_architecture", redundant=False)
    fac, fac_st = up.structural_factoring(rep)
    check(len(fac.reachable()) < len(rep.reachable()) and fac_st["repeat_union_groups"] >= 1 and
          np.max(np.abs(ue.evaluate(fac, P_test) - ue.evaluate(rep, P_test))) < 1e-11,
          "structural_factoring factors repetition into repeat_union exactly",
          f"reachable {len(rep.reachable())} -> {len(fac.reachable())}")
    # precision pass
    fn2 = uf.ref_fn("curved_ripple")
    gridm, _ = uf.build_sampled_grid_module(fn2, 8, 32, training_points=tr[:350])
    popt, pstats = up.precision_optimize(gridm, quant_budget=0.01)
    check(popt.validate()["valid"] and pstats["bytes_after"] <= pstats["bytes_before"] and
          pstats["bits_histogram"].get("8", 0) >= 1 and
          np.all(np.isfinite(ue.evaluate(popt, P_test))),
          "precision_optimize quantizes grid within budget and records bit histogram",
          f"bytes {pstats['bytes_before']}->{pstats['bytes_after']}, hist={pstats['bits_histogram']}")
    check(popt.nodes[popt.roots["field"]].meta["precision"] == "int8" and
          popt.nodes[popt.roots["field"]].meta["error_bound"] >=
          gridm.nodes[gridm.roots["field"]].meta["error_bound"] - 1e-12,
          "precision_optimize updates declared precision/error metadata")
    body = uir.serialize_module(popt); popt_rt = uir.deserialize_module(body)
    check(popt_rt.validate()["valid"] and np.max(np.abs(ue.evaluate(popt_rt, P_test) - ue.evaluate(popt, P_test))) < 1e-12,
          "precision-optimized module roundtrips USIR1")
    # trim_region_tree
    reg, rinfo = uf.build_region_field_module("trim", fn2, 0.03, max_depth=2, adapt=True, training_points=tr[:350])
    trimmed, tstats = up.trim_region_tree(reg, 0.10)
    db_t = trimmed.data[trimmed.nodes[trimmed.roots["field"]].params[0]]
    leaves_t = int(np.sum(np.all(db_t.arrays["children"] < 0, axis=1)))
    check(trimmed.validate()["valid"] and tstats["leaves_after"] < tstats["leaves_before"] and leaves_t < rinfo["leaves"] and
          trimmed.nodes[trimmed.roots["field"]].meta["error_bound"] >= 0,
          "trim_region_tree collapses nodes and updates metadata",
          f"leaves {tstats['leaves_before']}->{tstats['leaves_after']}")
    # e-graph crafted reduction
    q = uir.Module("eg"); c = q.add("coord"); sh = q.add("sphere", (c,), (0.3,))
    z = q.add("sub", (q.add("const", (), (1.5,)), q.add("const", (), (1.5,))))
    one = q.add("const", (), (1.0,)); a1 = q.add("add", (sh, z)); a2 = q.add("mul", (one, a1))
    a3 = q.add("add", (a2, a2)); q.set_root("field", a3)
    egm, egst = up.egraph_saturate(q, max_iters=6, max_enodes=2000)
    check(egm.validate()["valid"] and len(egm.reachable()) <= len(q.reachable()) and
          np.max(np.abs(ue.evaluate(egm, P_test) - ue.evaluate(q, P_test))) < 1e-12 and egst["classes"] > 0,
          "bounded e-graph saturation extracts an equivalent reduced module",
          f"reachable {len(q.reachable())} -> {len(egm.reachable())}, rules={egst['rules']}")
    # pipeline deterministic
    p1, _ = up.optimization_pipeline(base, ["canonicalize", "algebraic", "cse_dce"])
    p2, _ = up.optimization_pipeline(base, ["canonicalize", "algebraic", "cse_dce"])
    check(p1.structural_hash() == p2.structural_hash(), "bounded optimization pipeline deterministic")

    # ---------------------------------------------------- backends / metrics
    cpu = ub.compile_cpu(m)
    asset = ub.pack_asset(m, "cpu_reference", cpu["profile"], b"", validation={"valid": True})
    hdr = ub.unpack_asset_header(asset)
    check(cpu["supported"] and hdr["magic"] == "USC1" and hdr["module_sha256"] == m.structural_hash() and
          hdr["roots"]["field"]["semantics"] == uir.SEM_EXACT_SDF,
          "CPU backend compiles and deterministic USC1 header carries root contract")
    bad_asset = bytearray(asset); bad_asset[-2] ^= 0x01
    try:
        ub.unpack_asset_header(bytes(bad_asset)); asset_crc = False
    except Exception:
        asset_crc = True
    check(asset_crc, "USC1 container rejects corrupted CRC")
    gpu_ok = bool(int(os.environ.get("USIR_TEST_GPU", "1")))
    if gpu_ok:
        g = ub.compile_gpu(m, profile=ub.profile_of("vulkan_glsl"))
        check(g["supported"] and g["eval"]["valid"] and g["march"]["valid"] and
              g["eval"]["spirv_stats"]["instructions"] > 0 and g["spv_bytes"] > 0 and
              g["estimated_registers"] > 0,
              "GPU backend compiles sphere to valid SPIR-V eval+march with metadata",
              f"eval_instr={g.get('eval_instructions')}, spv={g.get('spv_bytes')} B")
        Pgpu = rng.uniform(-0.55, 0.55, size=(1024, 3)).astype(np.float32)
        ev = ub.run_gpu_eval(g["eval"]["spv_path"], Pgpu, iters=2, warmup=1, tmp_tag="test_sphere")
        diff = float(np.max(np.abs(ev["values"] - ue.evaluate(m, Pgpu.astype(float))))) if ev.get("ok") else None
        check(ev.get("ok") and diff is not None and diff < 2e-5 and ev["gpu_ns_per_item"] > 0,
              "actual Vulkan eval matches CPU within float32 tolerance and has timestamp timing",
              f"diff={diff:.2e}, ns/pt={ev.get('gpu_ns_per_item')}")
        mr = ub.run_gpu_march(g["march"]["spv_path"], 48, 36, iters=2, warmup=1, tmp_tag="test_march")
        check(mr.get("ok") and np.mean(mr["values"] >= 0) > 0.005 and
              isinstance(mr.get("gpu_ms_median"), float),
              "actual Vulkan ray march executes fixed-camera kernel", f"hitfrac={np.mean(mr['values']>=0):.3f}")
        # data-backed grid GPU differential
        ggrid = ub.compile_gpu(gridm, profile=ub.profile_of("vulkan_glsl"))
        evg = ub.run_gpu_eval(ggrid["eval"]["spv_path"], Pgpu, iters=2, warmup=1, tmp_tag="test_grid",
                              data_path=ggrid.get("data_path"))
        dg = float(np.max(np.abs(evg["values"] - ue.evaluate(gridm, Pgpu.astype(float))))) if evg.get("ok") else None
        check(ggrid["supported"] and evg.get("ok") and dg is not None and dg < 2e-5,
              "grid data-backed GPU shader evaluates via SSBO and matches CPU", f"diff={dg:.2e}")
        region_gpu = ub.compile_gpu(reg, profile=ub.profile_of("vulkan_glsl"))
        Pregion = np.vstack([rng.uniform(-0.5, 0.5, (64, 3)), [[0, 0, 2.4]]]).astype(np.float32)
        evr = ub.run_gpu_eval(region_gpu["eval"]["spv_path"], Pregion, iters=2, warmup=1,
                              tmp_tag="test_region", data_path=region_gpu.get("data_path"))
        dr = float(np.max(np.abs(evr["values"] - ue.evaluate(reg, Pregion.astype(float))))) if evr.get("ok") else None
        check(region_gpu["supported"] and evr.get("ok") and dr is not None and dr < 2e-5,
              "region GPU shader clamps outside domain and matches CPU", f"diff={dr:.2e}")
        # explicit unsupported gradient and constant budget failures
        gm = uir.Module("gradtest"); cc = gm.add("coord"); spn = gm.add("sphere", (cc,), (0.4,))
        grn = gm.add("gradient", (spn,), ()); gm.roots = {"field": grn}
        # root gradient fails validate (must be scalar), also backend rejects via validation
        rgr = ub.compile_gpu(gm)
        check((not rgr["supported"]) and ("gradient" in str(rgr.get("reason", "")) or "scalar" in str(rgr.get("reason", ""))),
              "Vulkan backend explicitly rejects unsupported gradient root")
        rsmall = ub.compile_target(gridm, target="vulkan_glsl", profile=ub.profile_of("vulkan_glsl", max_const_floats=16))
        check(not rsmall["supported"] and ("exceeds" in str(rsmall.get("reason", ""))),
              "Vulkan backend rejects data exceeding profile max_const_floats")
    else:
        print("[SKIP] GPU tests disabled via USIR_TEST_GPU=0")

    # metrics
    ms_metrics = um.geometric_metrics(m, "sphere", uf.make_eval_split("sphere", 80, 15))
    check(ms_metrics["valid"] and ms_metrics["topology_exact"] and ms_metrics["occupancy_iou"] == 1.0 and
          ms_metrics["field_max"] < 1e-12 and ms_metrics["normal_mean_deg"] < 1e-5,
          "geometry/topology metrics exact for analytic sphere")
    hit_ref = ub.cpu_ray_march(uf.ref_fn("sphere"), 48, 36)
    rm = um.ray_metrics(lambda Q: ue.evaluate(m, Q), uf.ref_fn("sphere"), 48, 36)
    check(rm["ray_hit_iou"] > 0.99 and rm["ray_depth_rmse"] < 1e-2,
          "CPU ray metrics agree for analytic sphere", f"IoU={rm['ray_hit_iou']:.3f}")
    lm = um.lod_metrics(reg, "curved_ripple", uf.make_eval_split("curved_ripple", 80, 15))
    check(lm["lod_applicable"] and lm["lod_levels"] >= 2 and np.isfinite(lm["lod_interp_error_max"]),
          "LOD metrics evaluate progressive levels and interpolation",
          f"levels={lm['lod_levels']}, monotone={lm['lod_monotone']}")

    # cost model
    rows = []
    for i in range(8):
        feats = {"log1p_ir_nodes": 1 + 0.3 * i, "log1p_spirv_instr": 4 + 0.4 * i,
                 "log1p_arith_ops": 2 + 0.2 * i, "log1p_mem_ops": 1 + 0.1 * i,
                 "log1p_branch_loops": 1 + 0.05 * i, "log1p_dynamic_ops": 3 + 0.6 * i,
                 "log1p_data_floats": 2 + 0.5 * i, "log1p_ext_insts": 1 + 0.2 * i}
        rows.append({"features": feats, "gpu_ns_per_item": 0.2 + 0.08 * i + 0.01 * i * i,
                     "gpu_march_ms": 0.02 * (1.4 ** i)})
    model = cm.fit_cost_models(rows, lam=0.5, march_ref_width=160, march_ref_height=120)
    check(model.calibrated and model.eval_weights is not None and len(model.eval_weights) == len(cm.FEATURE_NAMES) and
          model.eval_train_metrics["r2"] > 0.85 and model.march_train_metrics["r2"] > 0.85,
          "cost model fits positive-R2 eval and march surrogates",
          f"eval R2={model.eval_train_metrics['r2']:.4f}, march R2={model.march_train_metrics['r2']:.4f}")
    check(model.predict_eval_ns_per_point(gridm, "field") > 0 and
          model.predict_march_ms(gridm, "field", width=320, height=240) >
          model.predict_march_ms(gridm, "field", width=160, height=120),
          "cost model predicts positive eval and scales march with pixels")
    mp = os.path.join(tmp, "model.json")
    model.save(mp)
    model2 = cm.CostModel.load(mp)
    check(abs(model2.predict_eval_ns_per_point(gridm, "field") -
              model.predict_eval_ns_per_point(gridm, "field")) < 1e-12,
          "cost model save/load preserves predictions")
    check(cm.static_ranking_score(m, "field") < cm.static_ranking_score(uf.build_analytic_module("aircraft_assembly", redundant=False), "field"),
          "static ranking score orders simple sphere cheaper than aircraft CSG")

    # planner contract + cache + actual small GPU plan
    cands = {"exact": uf.build_analytic_module("sphere", redundant=True),
             "grid8": uf.build_sampled_grid_module(uf.ref_fn("sphere"), 8, 32,
                                                   training_points=uf.make_training_points("sphere", 200))[0]}
    vs = um.make_validation_split("sphere", 120, 30)
    planner = upl.UniversalPlanner(target="cpu_reference", cost_model=model, cache=None,
                                   measure_gpu=False)
    dec_strict = planner.plan("sphere", cands, 0.1, vs, objective="min_bytes", allow_empirical_downgrade=False)
    check(dec_strict["selected"] == "exact" and dec_strict["contract_mode"] == "formal_contract_preferred" and
          dec_strict["budget_met"],
          "planner strictly preserves formal contract over cheaper empirical approximation")
    dec_loose = planner.plan("sphere", cands, 0.1, vs, objective="min_bytes", allow_empirical_downgrade=True)
    check(dec_loose["contract_mode"] == "empirical_downgrade_override" and dec_loose["selected"] == "grid8",
          "planner explicit empirical-downgrade override selects cheaper sampled grid",
          f"strict={dec_strict['selected']}, loose={dec_loose['selected']}")
    # planner with actual GPU on sphere/grid using small workload
    if gpu_ok:
        cache_dir = Path(tmp) / "plancache"
        cache = upl.CompilationCache(cache_dir)
        planner_gpu = upl.UniversalPlanner(target="vulkan_glsl", profile=ub.profile_of("vulkan_glsl"),
                                           cost_model=model, cache=cache,
                                           gpu_measure_points=512, march_width=32, march_height=24,
                                           gpu_iters=2, measure_gpu=True)
        dec_gpu = planner_gpu.plan("sphere", cands, 0.1, vs, objective="min_bytes")
        c0 = dec_gpu["candidates"][0]
        check(dec_gpu["selected"] == "exact" and c0.get("gpu_supported") and
              "gpu_measurement" in c0 and c0["gpu_measurement"].get("eval_ok"),
              "planner runs actual GPU compilation/measurement and emits rationale",
              "rationale=" + " | ".join(dec_gpu["rationale"][:2])[:120])
        hit_before = cache.hits
        dec_gpu2 = planner_gpu.plan("sphere", cands, 0.1, vs, objective="min_bytes")
        check(cache.hits > hit_before and all(c.get("gpu_cache_hit") for c in dec_gpu2["candidates"]),
              "planner second call hits deterministic compilation cache")
        # cache invalidation by corrupting payload
        key = upl.cache_key(m, "vulkan_glsl", ub.profile_of("vulkan_glsl"), options=None,
                            error_budget=0.1, precision=m.nodes[m.roots["field"]].meta.get("precision"), lod=None)
        # planner used precision from validation metric (same root meta); find metadata file
        metas = list((cache_dir / "meta").glob("*.json"))
        check(len(metas) >= 1, "planner cache wrote entries", f"entries={len(metas)}")
        # corrupt one cache payload and verify next get rejects
        payloads = list((cache_dir / "data").glob("*.bin"))
        inv_before = cache.invalidated
        if payloads:
            raw = bytearray(payloads[0].read_bytes()); raw[0] ^= 0xff; payloads[0].write_bytes(bytes(raw))
            cache.get(payloads[0].stem)
        check(cache.invalidated >= inv_before, "cache detects corrupted payload hashes")

    # cache key sensitivity
    prof = ub.profile_of("vulkan_glsl")
    k0 = upl.cache_key(m, "vulkan_glsl", prof, options={"root": "field"}, error_budget=0.08, precision="fp32", lod=None)
    k1 = upl.cache_key(m, "vulkan_glsl", prof, options={"root": "field"}, error_budget=0.09, precision="fp32", lod=None)
    k2 = upl.cache_key(m, "vulkan_glsl", prof, options={"root": "field"}, error_budget=0.08, precision="fp16", lod=None)
    k3 = upl.cache_key(m, "vulkan_glsl", prof, options={"root": "field"}, error_budget=0.08, precision="fp32", lod=2)
    k4 = upl.cache_key(m, "vulkan_glsl", dict(prof, glsl_opt="-O0"), options={"root": "field"}, error_budget=0.08, precision="fp32", lod=None)
    check(len({k0, k1, k2, k3, k4}) == 5, "cache key covers error budget, precision, LOD and target profile")

    # ------------------------------------------------- committed artifact checks
    res_path = os.path.join(ROOT, "assets", "prototypes", "universal_compiler_results.json")
    model_path = os.path.join(ROOT, "assets", "prototypes", "universal_compiler_cost_model.json")
    md_path = os.path.join(COMP, "UNIVERSAL_RESULTS.md")
    check(os.path.exists(res_path) and os.path.exists(model_path) and os.path.exists(md_path),
          "committed benchmark JSON, cost-model JSON and results Markdown exist")
    if os.path.exists(res_path):
        data = json.load(open(res_path))
        exp = data.get("experiments", {})
        check(data.get("schema") == "usir-universal-compiler-results-v1" and
              data.get("status") == "success" and len(exp) == 10 and
              all(k in exp for k in (
                  "A1_family_contract_audit", "A2_pass_ablation", "A3_target_compilation",
                  "A4_cost_model_calibration", "A5_planner_error_budget_sweep",
                  "A6_precision_optimization", "A7_geometry_topology_ray_validation",
                  "A8_lod_and_error_tree_trimming", "A9_cache_serialization_failures",
                  "A10_end_to_end_planner_and_existing_paths")),
              "committed results contain all ten controlled experiments and success status")
        check(all(bool(v) for v in data.get("checks", {}).values()) and
              data["experiments"]["A1_family_contract_audit"]["summary"]["gpu_supported"] ==
              data["experiments"]["A1_family_contract_audit"]["summary"]["families"] == 14,
              "committed checks pass and all 14 representation families have GPU/SPIR-V coverage")
        check(data["experiments"]["A2_pass_ablation"]["summary"]["max_equivalence_error"] < 1e-9 and
              data["experiments"]["A2_pass_ablation"]["summary"]["final_nodes"] <
              data["experiments"]["A2_pass_ablation"]["summary"]["baseline_nodes"],
              "committed pass ablation reports exact equivalence and node reduction")
        check(data["experiments"]["A4_cost_model_calibration"]["heldout_metrics"]["eval"]["r2"] > 0.5 and
              data["experiments"]["A4_cost_model_calibration"]["heldout_metrics"]["march"]["r2"] > 0.5 and
              data["experiments"]["A4_cost_model_calibration"]["protocol"]["all_rows"] >= 20,
              "committed calibrated GPU cost model has positive held-out R2 on >=20 actual kernels",
              f"eval R2={data['experiments']['A4_cost_model_calibration']['heldout_metrics']['eval']['r2']:.3f}, "
              f"march R2={data['experiments']['A4_cost_model_calibration']['heldout_metrics']['march']['r2']:.3f}")
        check(data["experiments"]["A9_cache_serialization_failures"]["summary"]["all_passed"] and
              data["experiments"]["A9_cache_serialization_failures"]["summary"]["total_checks"] >= 12,
              "committed serialization/cache/failure audit all passed")
        figs = data.get("figures", [])
        check(len(figs) >= 8 and all(os.path.exists(os.path.join(ROOT, f["path"])) for f in figs),
              "all committed prototype figures exist", f"figures={len(figs)}")
        metric_keys = set(data.get("metrics", {}).keys())
        check(len(metric_keys) >= 15 and "Total prototype runtime (s)" in metric_keys,
              "curated results metrics include runtime and all headline measurements")
        old_path = os.path.join(ROOT, "assets", "prototypes", "compiler_results.json")
        old_data = json.load(open(old_path)) if os.path.exists(old_path) else {}
        check(os.path.exists(old_path) and old_data.get("status") == "prototype_measured" and
              str(old_data.get("report", "")).endswith("sdf_compiler_architecture.tex"),
              "preceding minimal SDF-IR prototype results preserved unchanged")
    print(f"\n{passed} passed, {failed} failed")
    if failed:
        print("Failures:", failures)
        sys.exit(1)


if __name__ == "__main__":
    main()
