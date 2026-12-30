#!/usr/bin/env python3
"""Automated tests for Prompt 06 hierarchical shape intelligence / structural
compression prototype.

Covers primitive/transform/symmetry/repetition/segmentation discovery, typed
grammar validation and canonicalization, dictionary extraction/merge/prune/
instance references, program synthesis/mutations/deterministic search, compiler
passes/CSE/DCE/Derivative/compatibility/serialization, gradient propagation,
residual reconstruction/quantization, LOD simplification/interpolation,
malformed graphs/cycles/depth/transforms and committed experiment consistency.
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STRUCT = os.path.join(ROOT, "tools", "report_prototypes", "structure")
sys.path.insert(0, STRUCT)

import sdf_grammar as sg
import geometry_features as gf
import primitive_discovery as pd
import symmetry_discovery as sd
import repetition_discovery as rd
import structural_segmentation as ss
import dictionary_learning as dl
import residual_analysis as ra
import structural_evolution as se
import neural_guidance as ng
import sdf_program_compiler as spc
import structural_optimizer as so
import program_synthesis as ps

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


def central_fd(fn, P, eps=1e-6):
    g = np.zeros_like(P)
    for j in range(3):
        d = np.zeros(3); d[j] = eps
        g[:, j] = (fn(P + d) - fn(P - d)) / (2 * eps)
    return g


def main():
    rng = np.random.default_rng(6060)
    Ptest = rng.uniform(-0.55, 0.55, size=(48, 3))

    # ------------------------------------------------------------ grammar
    b = sg.ProgramBuilder()
    s = b.primitive("sphere", (0, 0, 0, 0.4))
    box = b.primitive("box", (0.1, 0, 0, 1, 0, 0, 0, 0.25, 0.2, 0.3))
    u = b.combine("smooth_union", s, box, 0.05)
    prog = b.build(u)
    check(prog.validate()["valid"] and prog.stats()["primitives"] == 2 and prog.stats()["combines"] == 1,
          "typed grammar builds valid DAG and canonical stats")

    # hash-consing/subexpression reuse
    b2 = sg.ProgramBuilder()
    a1 = b2.primitive("sphere", (0, 0, 0, 0.3))
    a2 = b2.primitive("sphere", (0, 0, 0, 0.3))
    ru = b2.combine("union", a1, a2)
    p2 = b2.build(ru)
    check(a1 == a2 and len(p2.nodes) == 2 and p2.nodes[1].children == (0, 0),
          "hash-consing shares identical subexpressions")

    # canonicalization: commutative child ordering and serialization determinism
    b4 = sg.ProgramBuilder(); x = b4.primitive("sphere", (0, 0, 0, 0.4)); y = b4.primitive("box", (0.1, 0, 0, 1, 0, 0, 0, 0.25, 0.2, 0.3))
    r_ab = b4.build(b4.combine("union", x, y))
    b5 = sg.ProgramBuilder(); x2 = b5.primitive("sphere", (0, 0, 0, 0.4)); y2 = b5.primitive("box", (0.1, 0, 0, 1, 0, 0, 0, 0.25, 0.2, 0.3))
    r_ba = b5.build(b5.combine("union", y2, x2))
    check(sg.serialize_program(r_ab) == sg.serialize_program(r_ba) and r_ab.structural_hash() == r_ba.structural_hash(),
          "canonicalization makes commutative expressions byte-identical")

    # all primitive analytic gradients vs central finite differences
    prim_params = {
        "sphere": (0.1, -0.2, 0.05, 0.4),
        "ellipsoid": (0, 0, 0, 1, 0, 0, 0, 0.5, 0.3, 0.4),
        "box": (0, 0, 0, 1, 0, 0, 0, 0.4, 0.3, 0.25),
        "rounded_box": (0, 0, 0, 1, 0, 0, 0, 0.4, 0.3, 0.25, 0.08),
        "capsule": (0, 0, 0, 1, 0, 0, 0, 0.3, 0.15),
        "cylinder": (0, 0, 0, 1, 0, 0, 0, 0.3, 0.2),
        "cone": (0, 0, 0, 1, 0, 0, 0, 0.3, 0.2, 0.08),
        "torus": (0, 0, 0, 1, 0, 0, 0, 0.35, 0.12),
        "plane": (0, 1, 0, 0.2),
    }
    max_gerr = 0.0
    for op, prm in prim_params.items():
        bb = sg.ProgramBuilder(); pp = bb.build(bb.primitive(op, prm))
        f, g = pp.eval(Ptest, gradient=True)
        gd = central_fd(pp.eval, Ptest)
        max_gerr = max(max_gerr, float(np.max(np.abs(g - gd))))
    check(max_gerr < 2e-5, "all nine primitive analytic gradients match finite differences", f"max err {max_gerr:.2e}")

    # transform propagation and residual gradient
    bt = sg.ProgramBuilder()
    node = bt.primitive("sphere", (0.05, 0.02, -0.03, 0.32))
    node = bt.transform("rotate", node, sg.quat_from_axis_angle((0.3, 1.0, 0.2), 0.7))
    node = bt.transform("scale_uniform", node, (1.25,))
    node = bt.transform("translate", node, (0.08, -0.04, 0.02))
    node = bt.transform("scale_anisotropic", node, (1.0, 0.82, 1.15))
    node = bt.residual(node, [0, 0, 0], [0.6, 0.6, 0.6], 0.08, [0.01, 0.02, -0.01, 0, 0.008, 0, 0, -0.006, 0, 0.004])
    ptrans = bt.build(node)
    f, g = ptrans.eval(Ptest, gradient=True)
    err_t = float(np.max(np.abs(g - central_fd(ptrans.eval, Ptest))))
    check(err_t < 3e-5, "transform chain, anisotropic scaling and residual gradients propagate", f"max err {err_t:.2e}")

    # serialization roundtrip and malformed/CRC rejection
    raw = sg.serialize_program(prog)
    try:
        sg.deserialize_program(raw[:-3])
        trunc_rejected = False
    except Exception:
        trunc_rejected = True
    bad = bytearray(raw); bad[-1] ^= 0xFF
    try:
        sg.deserialize_program(bytes(bad))
        crc_rejected = False
    except Exception:
        crc_rejected = True
    p_rt = sg.deserialize_program(raw)
    check(trunc_rejected and crc_rejected and np.max(np.abs(p_rt.eval(Ptest) - prog.eval(Ptest))) < 1e-5,
          "serialization roundtrip is deterministic and rejects truncated/CRC-corrupt payloads")

    # cycles / invalid references / depth / transforms
    child_def_nodes = [sg.Node("primitive", "sphere", (), (sg.ParamRef(0), sg.ParamRef(1), sg.ParamRef(2), sg.ParamRef(3)))]
    bd = sg.ProgramBuilder(); d_id = bd.add_definition("s", 4, child_def_nodes, 0)
    c1 = bd.call(d_id, [0, 0, 0, 0.2], [0, 0, 0, 1, 0, 0, 0, 1, 0])
    c2 = bd.call(d_id, [0.2, 0, 0, 0.2], [0, 0, 0, 1, 0, 0, 0, 1, 0])
    p_def = bd.build(bd.combine("union", c1, c2))
    check(p_def.validate()["definitions"] == 1 and np.allclose(p_def.eval(Ptest), p_def.flatten().eval(Ptest)),
          "bounded definition call expands consistently for evaluation")
    # cyclic definition: definition 1 refers to definition 0? forward ref inside def 0 -> reject
    bad_def = sg.Definition("bad", 0, 0, [sg.Node("call", "call", (), (), 1, (), (0, 0, 0, 1, 0, 0, 0, 1, 0))])
    cyc_rejected = False
    try:
        sg.Program([sg.Node("const", "const", (), (0.0,))], 0, [bad_def, bad_def]).validate()
    except Exception:
        cyc_rejected = True
    # excessive transform chain depth / invalid scale
    bdeep = sg.ProgramBuilder(); nd = bdeep.primitive("sphere", (0, 0, 0, 0.2))
    # > max_nodes rejected by transform chain only if >256; construct raw cyclic/out of order?
    order_rejected = False
    try:
        sg.Program([sg.Node("combine", "union", (1, 2), ()), sg.Node("const", "const", (), (0.0,)), sg.Node("const", "const", (), (1.0,))], 0, []).validate()
    except Exception:
        order_rejected = True
    invalid_scale_rejected = False
    try:
        bs = sg.ProgramBuilder(); z = bs.primitive("sphere", (0, 0, 0, 0.2)); bs.transform("scale_uniform", z, (-1.0,))
    except Exception:
        invalid_scale_rejected = True
    invalid_radius_rejected = False
    try:
        sg.canonical_primitive_params("sphere", (0, 0, 0, -1))
    except Exception:
        invalid_radius_rejected = True
    check(cyc_rejected and order_rejected and invalid_scale_rejected and invalid_radius_rejected,
          "grammar rejects cycles, non-topological children, invalid scaling and invalid radii")

    # excessive call depth
    defs = [sg.Definition("d0", 0, 0, [sg.Node("const", "const", (), (0.0,))])]
    prev = 0
    for i in range(1, 7):
        nd = sg.Node("call", "call", (), (), prev, (), (0, 0, 0, 1, 0, 0, 0, 1, 0))
        defs.append(sg.Definition(f"d{i}", 0, 0, [nd])); prev = i
    depth_rejected = False
    try:
        bl = sg.ProgramBuilder(definitions=defs)
        root = bl.call(prev, [], [0, 0, 0, 1, 0, 0, 0, 1, 0])
        bl.build(root).validate()
    except Exception:
        depth_rejected = True
    check(depth_rejected, "excessive call depth is rejected by bounded validation")

    # -------------------------------------------------------- primitive detection
    fam_ok = 0; fam_total = 0
    for op in ["sphere", "ellipsoid", "rounded_box", "capsule", "cylinder", "cone", "torus"]:
        if op == "sphere":
            prm = (0, 0, 0, 0.35)
        elif op == "ellipsoid":
            prm = (0, 0, 0, 1, 0, 0, 0, 0.4, 0.27, 0.32)
        elif op == "rounded_box":
            prm = (0, 0, 0, 1, 0, 0, 0, 0.35, 0.25, 0.3, 0.07)
        elif op == "capsule":
            prm = (0, 0, 0, 1, 0, 0, 0, 0.28, 0.13)
        elif op == "cylinder":
            prm = (0, 0, 0, 1, 0, 0, 0, 0.30, 0.18)
        elif op == "cone":
            prm = (0, 0, 0, 1, 0, 0, 0, 0.30, 0.19, 0.07)
        else:
            prm = (0, 0, 0, 1, 0, 0, 0, 0.32, 0.11)
        smp = gf._surface_sampler_primitive(op, prm)
        Ps = smp(rng, 80)
        Ns = gf.fd_gradient(lambda Q, o=op, pp=prm: sg.primitive_value_grad(o, pp, Q)[0], Ps)
        Ns /= np.maximum(np.linalg.norm(Ns, axis=1, keepdims=True), 1e-12)
        m = ps.fit_surface_primitive(Ps, Ns, refine=True, top_refine=2)
        fam_total += 1
        fam_ok += int(m is not None and m["op"] == op)
    check(fam_ok >= 6, "primitive discovery identifies six or more of seven primitive families", f"{fam_ok}/{fam_total}")

    # transform normalization (quaternion normalization and canonical primitive order)
    qn = sg.normalize_quat((2.0, 0.0, 0.0, 0.0))
    plane_c = sg.canonical_primitive_params("plane", (0, -2, 0, -0.4))
    check(abs(np.linalg.norm(qn) - 1.0) < 1e-9 and qn[0] > 0 and plane_c[1] > 0 and abs(plane_c[3] - 0.4) < 1e-6,
          "transform and plane normalization canonicalize scale/sign")

    # symmetry + repetition + segmentation live checks
    shapes = {s.name: s for s in gf.build_dataset()}
    bil = shapes["bilateral_symmetric"]
    dbil = gf.build_shape_data(bil, n_detect=192, n_train=64, n_val=64, n_test=64, n_field_u=16, n_field_near=16)
    sym_bil = sd.discover_symmetry(bil, dbil["surface_detect"], dbil["normals_detect"])
    ok_ref = any(abs(float(np.dot(r["normal"], np.array([1.0, 0, 0])))) > 0.98 and abs(r["offset"]) < 0.02
                 for r in sym_bil["reflections"])
    check(ok_ref, "symmetry discovery finds the bilateral reflection plane")

    ring = shapes["rotational_ring6"]
    dring = gf.build_shape_data(ring, n_detect=192, n_train=64, n_val=64, n_test=64, n_field_u=16, n_field_near=16)
    sym_ring = sd.discover_symmetry(ring, dring["surface_detect"], dring["normals_detect"])
    ok_rot6 = any(r.get("order") == 6 and abs(float(np.dot(r["axis"], np.array([0, 1, 0])))) > 0.98
                  for r in sym_ring["rotations"])
    check(ok_rot6, "symmetry discovery finds the 6-fold axis with its rotation angle")

    rep_ring = rd.discover_repetition(ring, dring, return_internal=True)
    grid_shape = shapes["grid_2x3_spheres"]
    dgrid = gf.build_shape_data(grid_shape, n_detect=192, n_train=64, n_val=64, n_test=64, n_field_u=16, n_field_near=16)
    rep_grid = rd.discover_repetition(grid_shape, dgrid, return_internal=True)
    var_shape = shapes["linear_varying_spheres"]
    dvar = gf.build_shape_data(var_shape, n_detect=192, n_train=64, n_val=64, n_test=64, n_field_u=16, n_field_near=16)
    rep_var = rd.discover_repetition(var_shape, dvar, return_internal=True)
    check(rep_ring["pattern"] and rep_ring["pattern"]["type"] == "circular"
          and rep_ring["pattern"]["count"] == 6
          and rep_grid["pattern"] and rep_grid["pattern"]["type"] == "grid"
          and rep_var["pattern"] and rep_var["pattern"].get("varying_scale"),
          "repetition discovery detects circular, nested grid and varying-scale patterns")

    # residual-guided approximate symmetry outlier detection
    nsa = shapes["near_symmetric_asymmetric"]
    dnsa = gf.build_shape_data(nsa, n_detect=192, n_train=64, n_val=64, n_test=64, n_field_u=16, n_field_near=16)
    sym_nsa = sd.discover_symmetry(nsa, dnsa["surface_detect"], dnsa["normals_detect"])
    approx_ok = (sym_nsa["reflections"] and sym_nsa["reflections"][0]["approximate"]
                 and sym_nsa["reflections"][0]["outlier_fraction"] > 0.01
                 and sym_nsa["reflections"][0]["asymmetric_residual_domain"] is not None)
    check(approx_ok, "approximate symmetry records asymmetric outliers and residual domain")

    mpc = shapes["multi_part_character"]
    dmpc = gf.build_shape_data(mpc, n_detect=192, n_train=64, n_val=64, n_test=64, n_field_u=16, n_field_near=16)
    seg = ss.segment_hierarchy(dmpc, max_depth=2, max_leaves=6, shape=mpc)
    check(seg["leaf_count"] >= 2 and seg["max_depth_reached"] >= 1 and seg["node_count"] >= 3,
          "structural segmentation produces a multi-leaf bounded hierarchy")

    # ---------------------------------------------------- dictionary / synthesis
    bcomp = sg.ProgramBuilder(); rootc = None
    for i in range(4):
        c = np.array([-0.4 + 0.27 * i, 0.02 * i, 0.0])
        sph = bcomp.primitive("sphere", (*c, 0.08 + 0.01 * i))
        q = sg.quat_from_axis_angle((0, 0, 1), 0.1 * i)
        bx = bcomp.primitive("box", (*c, *q, 0.07 + 0.01 * i, 0.05, 0.06))
        motif = bcomp.combine("smooth_union", sph, bx, 0.02 + 0.002 * i)
        rootc = motif if rootc is None else bcomp.combine("union", rootc, motif)
    comp_prog = bcomp.build(rootc)
    dict_res = dl.build_structural_dictionary(comp_prog, verify_points=Ptest)
    dict_prog = dict_res["program"]
    check(dict_res["bytes_saved"] > 0 and dict_res["entry_count"] >= 1
          and len(dict_prog.definitions) >= 1
          and float(np.max(np.abs(dict_prog.eval(Ptest) - comp_prog.eval(Ptest)))) < 1e-4,
          "composite dictionary extraction saves bytes with validated shared references",
          f"{dict_res['original_bytes']} -> {dict_res['dictionary_program_bytes']} B")
    check(dict_res["definition_bytes_total"] > 0 and dict_res["instance_bytes_total"] > 0
          and dict_res["average_call_definition_index"] is not None,
          "dictionary cost accounting reports definition/instance bytes and lookup locality")
    # duplicate merge + unused prune direct API
    d0 = sg.Definition("simple_sphere", 4, 0, [sg.Node("primitive", "sphere", (),
            (sg.ParamRef(0), sg.ParamRef(1), sg.ParamRef(2), sg.ParamRef(3)))])
    dummy = sg.Definition("dummy", 0, 0, [sg.Node("const", "const", (), (1.0,))])
    bp = sg.ProgramBuilder(definitions=[d0, d0, dummy])
    rootp = bp.call(0, [0.0, 0.0, 0.0, 0.3], [0, 0, 0, 1, 0, 0, 0, 1, 0])
    p_extra = bp.build(rootp)
    p_merged, merged_n = dl.merge_duplicate_definitions(p_extra)
    p_pruned, pruned_n = dl.prune_unused_definitions(p_merged)
    check(merged_n >= 1 and pruned_n >= 1 and len(p_pruned.definitions) == 1,
          "duplicate definitions merge and unused entries prune", f"merged={merged_n}, pruned={pruned_n}")

    # generation of repeated program via local component template (ring)
    rep_prog = ps.build_repetition_program(ring, dring, rep_ring, allow_composite=False)
    check(rep_prog.get("valid") and rep_prog["definition_count"] >= 1 and rep_prog["call_count"] >= 2
          and rep_prog["validation_field_rmse"] < 0.02,
          "synthesized repetition program uses bounded shared definitions and instances",
          f"{rep_prog.get('bytes')} B, field RMSE {rep_prog.get('validation_field_rmse', 9):.4f}")

    # genome mutations + deterministic search
    g0 = se.Genome((se.Term("sphere", (0.0, 0.0, 0.0, 0.38), "union"),))
    rng_a = np.random.default_rng(7); rng_b = np.random.default_rng(7)
    # use small synthetic data dict compatible with mutate_genome
    small_data = dbil
    m1 = se.mutate_genome(g0, rng_a, bil, small_data)
    m2 = se.mutate_genome(g0, rng_b, bil, small_data)
    check(m1.key() == m2.key() and len(m1.terms) >= 1,
          "bounded structural mutations are deterministic for fixed seed")
    evo1 = se.evolutionary_search(bil, dbil, seed=11, budget=12, population=5)
    evo2 = se.evolutionary_search(bil, dbil, seed=11, budget=12, population=5)
    check(evo1["best"] is not None and evo1["best"]["genome"].key() == evo2["best"]["genome"].key()
          and evo1["evaluations"] == evo2["evaluations"] and evo1["evaluations"] <= 12,
          "evolutionary search is deterministic, bounded and cache-budgeted")

    # dictionary composite template + program call validation
    check(ps.validate_structure_program(prog, Ptest, prog.eval(Ptest))["valid"],
          "program synthesis validation helper accepts a valid compiled structure")

    # compiler passes / derivative / lowering / binary roundtrip
    bpass = sg.ProgramBuilder(); s0 = bpass.primitive("sphere", (0, 0, 0, 0.35))
    t0 = bpass.transform("translate", s0, (0, 0, 0))
    u0 = bpass.combine("union", t0, s0)
    r0 = bpass.residual(u0, [0, 0, 0], [0.6, 0.6, 0.6], 0.1, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    pass_prog = bpass.build(r0)
    comp, cstats = spc.compile_program(pass_prog)
    comp_val_equal = float(np.max(np.abs(comp.eval(Ptest) - pass_prog.eval(Ptest))))
    check(cstats["nodes_after_optimization"] < cstats["nodes_before_optimization"]
          and comp_val_equal < 1e-10 and cstats["analytic_gradient_operations"] >= 1
          and cstats["type14_subset_compatible_after_lowering"],
          "compiler folds/eliminates dead transforms/CSE and propagates derivatives", f"{cstats['nodes_before_optimization']}->{cstats['nodes_after_optimization']} nodes")
    craw = spc.serialize_compiled(comp)
    comp2 = spc.deserialize_compiled(craw)
    bad_c = bytearray(craw); bad_c[-1] ^= 1
    comp_bad = False
    try:
        spc.deserialize_compiled(bytes(bad_c))
    except Exception:
        comp_bad = True
    check(float(np.max(np.abs(comp2.eval(Ptest) - comp.eval(Ptest)))) < 1e-6 and comp_bad,
          "compiled binary roundtrips and rejects CRC corruption")

    # quantization + residual correction
    qprog = dl.quantize_program_parameters(comp_prog, "fp16")
    q_rmse = float(np.sqrt(np.mean((qprog.eval(Ptest) - comp_prog.eval(Ptest)) ** 2)))
    ref_vals = comp_prog.eval(Ptest)
    fixed, coef, nbytes, _w = dl.fit_local_residual_correction(qprog, ref_vals, Ptest,
                                                              Ptest.min(axis=0), Ptest.max(axis=0))
    r_rmse = float(np.sqrt(np.mean((fixed.eval(Ptest) - ref_vals) ** 2)))
    check(math.isfinite(q_rmse) and q_rmse < 1e-2 and math.isfinite(r_rmse) and r_rmse <= q_rmse + 1e-9,
          "parameter quantization is finite and local residual correction reduces quantization error",
          f"q={q_rmse:.2e}, corrected={r_rmse:.2e}")

    # residual hierarchy reconstruction, sign correctness and smooth weights
    ell = shapes["ellipsoid"]
    dell = gf.build_shape_data(ell, n_detect=64, n_train=64, n_val=64, n_test=64, n_field_u=32, n_field_near=32)
    baseb = sg.ProgramBuilder(); base_prog = baseb.build(baseb.primitive("sphere", (0.03, -0.02, 0.02, 0.39)))
    hier = ra.fit_local_residual_hierarchy(base_prog.eval, ell.value, ell.bounds_min, ell.bounds_max,
                                           dell["field_train_P"], max_depth=2, max_nodes=25,
                                           target_rms=0.004, quant_bits=16)
    base_r = float(np.sqrt(np.mean((base_prog.eval(dell["field_val_P"]) - dell["field_val_V"]) ** 2)))
    res_r = float(np.sqrt(np.mean((base_prog.eval(dell["field_val_P"]) + hier.eval(dell["field_val_P"]) - dell["field_val_V"]) ** 2)))
    check(hier.node_count >= 1 and res_r < base_r and math.isfinite(res_r),
          "local residual hierarchy reconstructs residuals and reduces held-out error", f"{base_r:.4f} -> {res_r:.4f}")
    # sign correctness on sphere sphere center/outside
    sb = sg.ProgramBuilder(); sp = sb.build(sb.primitive("sphere", (0, 0, 0, 0.4)))
    fs = sp.eval(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.39, 0, 0]]))
    check(fs[0] < 0 < fs[1] and fs[2] < 0, "sign correctness verified at inside/outside/near-surface points")

    # topology metrics simple sphere (matching reference radius)
    topo = ps.validate_structure_program(sp, Ptest, sp.eval(Ptest))
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_structure_mod", os.path.join(STRUCT, "run_structure.py"))
    rsm = importlib.util.module_from_spec(spec); spec.loader.exec_module(rsm)
    sphere_shape = shapes["sphere"]
    sb_match = sg.ProgramBuilder(); sp_match = sb_match.build(sb_match.primitive("sphere", (0, 0, 0, 0.48)))
    tm = rsm.topology_metrics(lambda Q: sp_match.eval(Q), sphere_shape)
    check(tm["topology_components_exact"] and tm["occupancy_iou"] > 0.9 and tm["thin_recall_at_0p05"] > 0.8,
          "topology metrics confirm component preservation, occupancy IoU and thin-band recall for sphere",
          f"IoU {tm['occupancy_iou']:.3f}, thin {tm['thin_recall_at_0p05']:.3f}")

    # LOD simplification + interpolation validation
    trunc = so.truncate_hierarchy(hier, 0)
    lods = so.build_lod_levels({"items": []}, base_prog, hier, dell)
    Pv = dell["field_val_P"][:64]; Vv = dell["field_val_V"][:64]
    lvl_evals = [(lambda Q, bp=base_prog, hh=lv["hierarchy"]: bp.eval(Q) + (hh.eval(Q) if hh is not None else 0.0)) for lv in lods]
    interp = so.validate_lod_interpolation(lvl_evals, Pv, Vv)
    check(trunc.node_breakdown()["nodes"] <= hier.node_breakdown()["nodes"]
          and len(lods) >= 2 and interp["all_pairs_finite"] and all(math.isfinite(r["midpoint_field_rmse"]) for r in interp["pairs"]),
          "structural LOD truncation and linear interpolation validation are finite and bounded")

    # malformed graph through compiler binary and residual dictionary safety
    bad_comp = False
    try:
        spc.deserialize_compiled(b"SPC1" + b"\x00" * 8)
    except Exception:
        bad_comp = True
    check(bad_comp, "malformed compiled binary rejected")

    # neural guidance deterministic model + probabilities
    model, ntrain = ng.train_guidance_model(seed=7, n_per_family=1, n_aux_per_label=1, hidden=6, epochs=6)
    feat = ng.geometric_feature_vector(dbil["surface_train"], dbil["normals_train"], curvature_k=6)
    probs = model.predict_primitive_probs(feat.reshape(1, -1))[0]
    sp_p, rp_p = model.predict_aux(feat.reshape(1, -1))
    check(probs.shape[0] == len(ng.FAMILIES) and abs(float(np.sum(probs)) - 1.0) < 1e-6
          and 0.0 <= sp_p <= 1.0 and 0.0 <= rp_p <= 1.0,
          "neural guidance produces normalized primitive probabilities and bounded auxiliary likelihoods")

    # committed experiment consistency
    res_path = os.path.join(ROOT, "assets", "prototypes", "structure_results.json")
    ok_committed = False
    detail = ""
    if os.path.exists(res_path):
        data = json.load(open(res_path))
        m = data.get("metrics", {})
        figs = data.get("figures", [])
        ok_committed = (data.get("schema") == "structure-experiment-v1"
                        and m.get("dataset", {}).get("synthetic_shapes") == 26
                        and m.get("primitive_discovery", {}).get("accuracy", {}).get("correct_single_family") == 7
                        and m.get("symmetry", {}).get("accuracy", {}).get("correct") == 17
                        and m.get("repetition", {}).get("accuracy", {}).get("correct") == 6
                        and m.get("dictionary", {}).get("bytes_saved", 0) > 0
                        and all(m.get("existing_production_same_points_rabbit", {}).get(k, {}).get("available")
                                for k in ("analytical", "symbol", "neural_evolutionary"))
                        and len(figs) >= 6
                        and all(os.path.exists(os.path.join(ROOT, f)) for f in figs))
        detail = f"{len(figs)} figures, accuracy checks recorded"
    check(ok_committed, "committed structure_results.json is fresh, complete and internally consistent", detail)

    # range/negative check: monotone primitive transformation normalization sanity via reference field
    check(abs(float(np.mean(sp.eval(np.array([[0.2, 0.0, 0.0]])))) - (-0.2)) < 1e-5,
          "sphere field returns correct signed distance")

    print(f"\nStructure test summary: {passed} passed, {failed} failed")
    if failed:
        print("Failures:", failures)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
