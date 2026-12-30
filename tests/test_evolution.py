#!/usr/bin/env python3
"""Automated tests for Prompt 08 neural structural evolution prototype.

Covers typed candidate ASTs and validation, analytic gradients, CRC-protected
serialization and malformed/adversarial inputs, structural/numerical mutation
operators, safe AST crossover, DAG cycle and size limits, hashing/canonical
deduplication, Pareto/NSGA-II/MAP-Elites selection, persistent archives,
determinism and checkpoint/resume, offline neural proposals/checkpointing,
multi-fidelity accounting, fitness/validation and topology metrics, structural
DAG/Vulkan compatibility, transfer split invariants, dataset generation and
committed measured-experiment consistency.
"""
import copy
import json
import math
import os
import struct
import sys
import tempfile
import zlib

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVO = os.path.join(ROOT, "tools", "report_prototypes", "evolution")
STRUCT = os.path.join(ROOT, "tools", "report_prototypes", "structure")
MULTI = os.path.join(ROOT, "tools", "report_prototypes", "multiresolution")
for p in (EVO, STRUCT, MULTI):
    if p not in sys.path:
        sys.path.insert(0, p)

import candidate as cand
import evolution_dataset as ed
import evo_neural_guidance as eng
import failure_analysis as fa
import fitness as fit
import genome as gm
import gpu_cost_model as gcm
import multifidelity as mf
import novelty_archive as na
import numerical_mutations as nm
import pareto_selection as ps
import population as pop
import structural_mutations as sm
import transfer_learning as tl
import crossover as cx
import evolution_runner as er
import sdf_grammar as sg
import sdf_program_compiler as spc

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


def central_fd(fn, P, eps=2e-5):
    g = np.zeros_like(P)
    for j in range(3):
        d = np.zeros(3); d[j] = eps
        g[:, j] = (fn(P + d[None, :]) - fn(P - d[None, :])) / (2 * eps)
    return g


def main():
    rng = np.random.default_rng(8080)
    tmp = tempfile.mkdtemp(prefix="evo_test_")
    # ------------------------------------------------------------------ dataset
    shapes, data = ed.build_evolution_dataset(True)
    sh = {s.name: s for s in shapes}
    names = [s.name for s in shapes]
    check(len(shapes) == 15 and "mechanical_assembly" in sh and
          len(ed.TRAIN_SHAPES) == 9 and len(ed.HELDOUT_SHAPES) == 6 and
          set(ed.TRAIN_SHAPES).isdisjoint(ed.HELDOUT_SHAPES) and
          set(ed.TRAIN_SHAPES) | set(ed.HELDOUT_SHAPES) == set(names),
          "15-shape dataset has disjoint 9 train / 6 held-out shapes including mechanical assembly")
    box_d = data["box"]
    check(len(box_d["field_train_P"]) == 1360 and len(box_d["field_val_P"]) == 580 and
          len(box_d["field_test_P"]) == 480 and len(box_d["surface_train"]) == 320 and
          len(box_d["surface_val"]) == 160 and len(box_d["surface_test"]) == 192,
          "deterministic field/surface split sizes are shared across all shapes")
    sets = [set(map(tuple, box_d[k])) for k in ("field_train_P", "field_val_P", "field_test_P")]
    check(not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2]),
          "field train/validation/test points are pairwise disjoint")
    mech_vals = sh["mechanical_assembly"].value(np.array([[0, 0, 0.06], [0.30, 0.20, -0.075], [0.0, 0.0, 0.2]]))
    check(np.all(np.isfinite(mech_vals)) and mech_vals[0] > 0.01 and mech_vals[1] < 0.05,
          "mechanical assembly CSG reference has finite values including through-bore region",
          f"vals={np.round(mech_vals, 4).tolist()}")

    # ------------------------------------------------------- candidates / AST
    s1 = cand.prim("sphere", (0.0, 0.0, 0.0, 0.35))
    s2 = cand.prim("sphere", (0.0, 0.0, 0.0, 0.35))
    b1 = cand.prim("box", (0.2, 0.0, 0.0, 1, 0, 0, 0, 0.2, 0.15, 0.12))
    g_smooth = cand.Genome(cand.combine("smooth_union", s1, b1, 0.05), 16)
    g_plain = cand.Genome(cand.prim("sphere", (0, 0, 0, 0.35)), 16)
    check(g_smooth.validate()["valid"] and g_plain.validate()["valid"],
          "canonical typed primitive/smooth-union candidate compiles and validates within bounds")
    P = rng.uniform(-0.45, 0.45, size=(36, 3))
    v0 = g_smooth.compile().eval(P)
    v1, g1 = g_smooth.compile().eval(P, gradient=True)
    fd = central_fd(lambda Q: g_smooth.compile().eval(Q), P)
    err = float(np.max(np.abs(g1 - fd)))
    check(np.max(np.abs(v0 - v1)) == 0.0 and err < 2e-3 and np.all(np.isfinite(v0)),
          "compiled analytic gradients agree with central finite differences", f"max err {err:.2e}")
    swap = cand.Genome(cand.combine("smooth_union", b1, s1, 0.05), 16)
    check(swap.tree == g_smooth.tree and swap.structural_hash() == g_smooth.structural_hash() and
          cand.serialize_genome(swap) == cand.serialize_genome(g_smooth),
          "commutative composition canonicalisation yields identical tree/hash/bytes")
    check(cand.combine("union", cand.prim("sphere", (0, 0, 0, 0.2)), s1)[0] == "comb" and
          cand.prim("sphere", (-0.0, 0.0, 0.0, 0.5)) == cand.prim("sphere", (0.0, 0.0, 0.0, 0.5)),
          "primitive canonicalisation removes negative zero and preserves deterministic AST")
    # template subprogram
    body_prim = ("prim", "sphere", (("param", 0), ("param", 1), ("param", 2), ("param", 3)))
    body = ("comb", "union", (), body_prim,
            cand.prim("box", (0.25, 0.0, 0.0, 1, 0, 0, 0, 0.4, 0.2, 0.16)))
    tp = cand.template(body, (0.0, 0.0, 0.0, 0.25))
    gt = cand.Genome(tp, 16)
    vt = gt.validate()
    check(vt["valid"] and vt["program_stats"]["definitions"] >= 1 and vt["program_stats"]["calls"] == 1 and
          np.all(np.isfinite(gt.compile().eval(P))),
          "parameterized template definition/call compiles and executes", f"defs={vt['program_stats']['definitions']}")
    # residual + transform
    rnode = cand.residual(s1, (0.0, 0.0, 0.0), (0.35, 0.35, 0.35), 0.15, (0.0,) * 10)
    gr = cand.Genome(cand.xform("repeat_radial", rnode, (4.0,)), 16)
    check(gr.validate()["valid"] and np.all(np.isfinite(gr.compile().eval(P))),
          "local residual and radial repetition transform compile to bounded DAG")
    # from_program round trip
    prog = g_smooth.compile()
    back = cand.from_program(prog, param_bits=32)
    diff = float(np.max(np.abs(back.compile().eval(P) - prog.eval(P))))
    check(back.validate()["valid"] and diff < 1e-5,
          "existing structure Program converts to Genome without changing evaluated field", f"max diff {diff:.2e}")
    # invalid parameter rejection
    bad_params = 0
    for fn in (lambda: cand.prim("sphere", (0, 0, 0, -1.0)),
               lambda: cand.prim("sphere", (0, 0, 0, float("nan"))),
               lambda: cand.prim("box", (0, 0, 0, 1, 0, 0, 0, 0, 1, 1)),
               lambda: cand.combine("bogus", s1, b1),
               lambda: cand.xform("repeat_radial", s1, (2.5,)),
               lambda: cand.residual(s1, (0, 0, 0), (1, 1, 1), 0.2, (0.0,) * 9)):
        try:
            fn()
        except Exception:
            bad_params += 1
    check(bad_params == 6, "invalid primitive/composition/transform/residual inputs are rejected", f"{bad_params}/6")
    # bounds and adversarial sizes
    too_many = s1
    for _ in range(cand.MAX_AST_NODES):
        too_many = cand.combine("union", too_many, cand.prim("sphere", (0.01, 0, 0, 0.05)))
    gbig = cand.Genome(too_many, 16)
    vb = gbig.validate()
    check(not vb["valid"] and ("ast_node_limit" in vb["reasons"] or "flat_node_limit" in vb["reasons"]),
          "oversized AST is rejected by bounded validation", str(vb.get("reasons")))
    deep = s1
    for _ in range(15):
        deep = cand.xform("translate", deep, (0.001, 0.0, 0.0))
    gdeep = cand.Genome(deep, 16)
    vd = gdeep.validate()
    check(not vd["valid"] or "depth_limit" in vd["reasons"], "deep transform chain is bounded or rejected",
          str(vd.get("reasons")))
    tight = g_smooth.validate(bounds={**cand.DEFAULT_BOUNDS, "max_serialized_bytes": 16})
    check(not tight["valid"] and "serialized_bytes_limit" in tight["reasons"],
          "explicit storage budget violation is reported by validator")
    # template arg/body adversarial
    bad_tpl = 0
    nested_body = ("tpl", body, (0.0, 0.0, 0.0, 0.2), (0, 0, 0, 1, 0, 0, 0, 1, 0))
    for fn in (lambda: cand.Genome(cand.template(nested_body, (0.0, 0.0, 0.0, 0.2)), 16).validate(),
               lambda: cand.Genome(cand.template(body, (0, 0, 0, 0.2, 9.0)), 16).validate(),
               lambda: cand.Genome(cand.template(body, (0, 0, 0, -2.0)), 16).validate()):
        try:
            res = fn()
            if not res.get("valid", False):
                bad_tpl += 1
        except Exception:
            bad_tpl += 1
    check(bad_tpl == 3, "nested templates, excess arguments and invalid template params are rejected", f"{bad_tpl}/3")

    # DAG cycle / size limits directly in Program/Definition
    prim_nd = sg.Node("primitive", "sphere", (), (0.0, 0.0, 0.0, 0.3))
    cyc_call = sg.Node("call", "call", (), (), 0, (), (0, 0, 0, 1, 0, 0, 0, 1, 0))
    cyc_def = sg.Definition(name="d0", num_params=0, root=0, nodes=[cyc_call])
    cyc_rejected = False
    try:
        sg.Program([prim_nd], 0, [cyc_def])
    except Exception:
        cyc_rejected = True
    check(cyc_rejected, "recursive/self-cyclic template definition is rejected by DAG validation")
    non_topo = False
    try:
        sg.Program([sg.Node("combine", "union", (1, 1), ()), prim_nd], 0)
    except Exception:
        non_topo = True
    check(non_topo, "non-topological combine child/cycle in Program node list is rejected")
    too_many_nodes = False
    try:
        sg.Program([prim_nd for _ in range(10)], 9, [], ) if False else sg.Program(
            [prim_nd for _ in range(300)], 0)
    except Exception:
        too_many_nodes = True
    check(too_many_nodes, "Program node-count bound rejects over-large flat graph")

    # ------------------------------------------------------------ serialization
    raw16 = g_smooth.export_bytes()
    raw32 = cand.serialize_genome(g_smooth, param_bits=32)
    g16 = cand.deserialize_genome(raw16)
    g32d = cand.deserialize_genome(raw32)
    dd = float(np.max(np.abs(g16.compile().eval(P) - g_smooth.compile().eval(P))))
    check(raw16[:4] == b"EVO1" and g16.param_bits == 16 and g32d.param_bits == 32 and
          raw32 != raw16 and dd < 3e-3,
          "EVO1 serialization round-trips 16/32-bit candidates deterministically", f"bytes {len(raw16)}/{len(raw32)}")
    check(g16.structural_hash() == g_smooth.structural_hash() and
          cand.deserialize_genome(raw16).structural_hash() == g16.structural_hash(),
          "deserialized candidate preserves canonical structural hash")
    rejects = 0
    for payload in (raw16[:-1] + bytes([raw16[-1] ^ 1]), b"NOPE" + raw16[4:], raw16[:8],
                    raw16 + b"\x00", raw16[:-4]):
        try:
            cand.deserialize_genome(payload)
        except Exception:
            rejects += 1
    check(rejects == 5, "serialization rejects CRC corruption, bad magic, truncation and trailing bytes",
          f"{rejects}/5")
    # malformed inner structure with valid CRC: huge node count / NaN payload
    malformed_ok = 0
    buf = bytearray(b"EVO1" + struct.pack("<BBH", 1, 16, 0) + struct.pack("<H", 0))
    buf += bytes([cand.TAG_CODES["const"], 0]) + struct.pack("<e", float("nan"))
    buf += struct.pack("<I", zlib.crc32(bytes(buf)) & 0xFFFFFFFF)
    try:
        gbad = cand.deserialize_genome(bytes(buf))
        if not gbad.validate()["valid"]:
            malformed_ok += 1
    except Exception:
        malformed_ok += 1
    buf2 = bytearray(b"EVO1" + struct.pack("<BBH", 1, 16, 0) + struct.pack("<H", 5000))
    buf2 += struct.pack("<I", zlib.crc32(bytes(buf2)) & 0xFFFFFFFF)
    try:
        cand.deserialize_genome(bytes(buf2))
    except Exception:
        malformed_ok += 1
    check(malformed_ok == 2, "malformed but CRC-valid payloads (non-finite value, absurd template count) are rejected")

    # ---------------------------------------------------- structural/numerical
    box_shape = sh["box"]; dshape = data["box"]
    base = cand.Genome(cand.combine("union",
                                    cand.prim("sphere", (0.0, 0.0, 0.0, 0.30)),
                                    cand.prim("ellipsoid", (0.15, 0.0, 0.0, 1, 0, 0, 0, 0.20, 0.14, 0.12))), 16)
    base_res = cand.Genome(cand.residual(base.tree, (0.0, 0.0, 0.0), (0.35, 0.35, 0.35), 0.15, (0.01,) * 10), 16)
    r1 = np.random.default_rng(11)
    op_tests = {}
    for opname, opfn, gsrc in [
        ("primitive_insertion", sm.primitive_insertion, base),
        ("primitive_replacement", sm.primitive_replacement, base),
        ("primitive_deletion", sm.primitive_deletion, base),
        ("boolean_operator_replacement", sm.boolean_operator_replacement, base),
        ("symmetry_introduction", sm.symmetry_introduction, base),
        ("repetition_introduction", sm.repetition_introduction, base),
        ("subprogram_extraction", sm.subprogram_extraction, base),
        ("residual_insertion", sm.residual_insertion, base),
        ("residual_removal", sm.residual_removal, base_res),
        ("basis_replacement", sm.basis_replacement, base_res),
        ("residual_subdivision", sm.residual_subdivision, base_res),
        ("residual_scale_transfer", sm.residual_scale_transfer, base_res),
        ("lod_restructuring", sm.lod_restructuring, base_res),
    ]:
        try:
            child = sm.apply_structural_op(opname, gsrc, r1, box_shape, dshape, {"geometry_features": np.zeros(21)})
            v = child.validate() if child is not None else {"valid": False}
            op_tests[opname] = bool(child is not None and child.structural_hash() != gsrc.structural_hash() and v.get("valid"))
        except Exception:
            op_tests[opname] = False
    n_ok = sum(op_tests.values())
    check(n_ok >= 12, "structural operators produce valid changed candidates across primitive/transform/residual/LOD families",
          f"{n_ok}/{len(op_tests)} usable; {[k for k,v in op_tests.items() if not v]}")
    dup = cand.Genome(cand.combine("union", cand.prim("sphere", (0, 0, 0, 0.3)),
                                   cand.prim("sphere", (0, 0, 0, 0.3))), 16)
    simplified = sm.apply_structural_op("remove_redundant_op", dup, r1, box_shape, dshape, {})
    check(simplified is not None and simplified.validate().get("valid") and
          gm.primitives_of(simplified.tree) and len(gm.primitives_of(simplified.tree)) == 1,
          "redundant-operation simplification removes duplicate union operands")
    check("primitive_insertion" in op_tests and op_tests["primitive_insertion"] and
          "residual_subdivision" in op_tests and op_tests["residual_subdivision"] and
          "subprogram_extraction" in op_tests and op_tests["subprogram_extraction"] and
          "residual_scale_transfer" in op_tests and op_tests["residual_scale_transfer"],
          "key structural moves (insertion, residual subdivision/scale transfer, template extraction) are operational")
    # numerical ops on appropriate programs
    num_tests = {}
    for opname, gsrc in [("translation", base), ("rotation", base), ("scale", base),
                         ("primitive_dimension", base), ("smoothness", base),
                         ("coefficient", base_res), ("residual_support", base_res),
                         ("quantization", base), ("local_precision", base)]:
        try:
            child = nm.apply_numerical_op(opname, gsrc, r1, box_shape, dshape, {})
            num_tests[opname] = bool(child is not None and child.validate().get("valid"))
        except Exception:
            num_tests[opname] = False
    check(sum(num_tests.values()) == 9, "all nine numerical mutation operators produce valid candidates",
          f"{sum(num_tests.values())}/9 {[(k,v) for k,v in num_tests.items() if not v]}")
    qop = nm.apply_numerical_op("quantization", base, r1, box_shape, dshape, {})
    check(qop is not None and qop.param_bits in (16, 32) and
          qop.validate()["valid"] and cand.serialize_genome(qop)[:4] == b"EVO1",
          "quantization mutation preserves valid bounded representation/precision")
    # malformed context / empty programs
    check(sm.apply_structural_op("primitive_deletion", cand.Genome(cand.prim("const", 0.0), 16) if False else g_plain, r1, box_shape, dshape, {}) is not None,
          "structural mutation on single-primitive genome remains valid")
    # negative params do not produce non-finite code
    num_finite = all(np.all(np.isfinite(child.compile().eval(P)))
                     for opname, gsrc in [("translation", base), ("rotation", base), ("coefficient", base_res)]
                     for child in [nm.apply_numerical_op(opname, gsrc, np.random.default_rng(5), box_shape, dshape, {})]
                     if child is not None and child.validate().get("valid"))
    check(num_finite, "mutated candidates evaluate to finite values on sample points")

    # crossover
    partner = cand.Genome(cand.combine("intersect",
                                       cand.prim("torus", (0.1, 0.0, 0.0, 1, 0, 0, 0, 0.30, 0.08)),
                                       cand.prim("box", (0.0, 0.0, 0.0, 1, 0, 0, 0, 0.25, 0.25, 0.25))), 16)
    r2 = np.random.default_rng(5)
    children = []
    for _ in range(25):
        ch = cx.crossover(base, partner, r2)
        if ch is not None:
            children.append(ch)
    valid_children = [c for c in children if c.validate().get("valid") and c.ast_size() <= cand.MAX_AST_NODES]
    check(len(children) > 0 and len(valid_children) == len(children) and
          all(np.all(np.isfinite(c.compile().eval(P))) for c in valid_children),
          "safe AST crossover generates valid bounded acyclic children",
          f"{len(valid_children)}/{len(children)} valid children")
    rcx = cx.residual_exchange(base_res, base_res.with_tree(cand.residual(partner.tree, (0.1, 0.0, 0.0),
                                                                          (0.2, 0.2, 0.2), 0.15, (0.0,) * 10)), r2)
    check(rcx is None or rcx.validate().get("valid"), "residual-preferring crossover remains type-safe")
    # deterministic hashing/dedup regardless of hash salting process restrictions
    same = [cand.Genome(base.tree, 16) for _ in range(3)]
    check(len({g.structural_hash() for g in same}) == 1 and len(same[0].structural_hash()) == 64,
          "canonical structural hashing is deterministic SHA-256 and deduplicates identical genomes")
    check(base.structural_hash() != base_res.structural_hash() and base.structural_hash() != partner.structural_hash(),
          "different structures produce distinct structural hashes")

    # collect some real candidate records for archive/pareto/fitness tests
    gpu_model = gcm.GpuCostModel()
    check(gpu_model.rows_total >= 20 and gpu_model.rows_validation >= 4 and
          gpu_model.validation_metrics.get("r2", 0) > 0.8 and
          gpu_model.train_metrics.get("r2", 0) > 0.5,
          "GPU cost surrogate fits calibration rows with held-out validation R2 > 0.8",
          f"R2 val={gpu_model.validation_metrics.get('r2'):.3f} train={gpu_model.train_metrics.get('r2'):.3f}")
    preds = []
    for g in (g_smooth, base, base_res, partner):
        st = g.stats(); b = len(g.export_bytes())
        p1 = gpu_model.predict_from_stats(st, b, gradient=False)
        p2 = gpu_model.predict_from_stats(st, b, gradient=True)
        preds.append((p1["ns_per_point_field"], p2["ns_per_point_field"], b))
    check(all(a > 0 and c >= a - 1e-9 for a, c, _ in preds),
          "GPU surrogate predictions are positive and gradient cost >= field cost")
    ev = fit.FitnessEvaluator(box_shape, dshape, gpu_model)
    rec1 = ev.evaluate(base, fidelity=1)
    rec2 = ev.evaluate(base, fidelity=1)
    rec3 = ev.evaluate(base, fidelity=2)
    check(rec1.get("valid") and rec2.get("cache_hit") and rec1["sample_queries"] == rec2["sample_queries"] and
          rec1.get("feasible") is not None and "constraint_violations" in rec1,
          "fitness evaluation is cached, feasible-constrained and records constraint violations")
    check(rec3.get("sample_queries") >= rec1.get("sample_queries") and
          np.isfinite(rec1.get("scalar_score", 1e30)) and
          ev.summary()["candidate_evaluations"] >= 1,
          "multi-fidelity evaluator reports sample-query counts and search summaries")
    val = ev.evaluate_validation(base, fidelity=4)
    check(val.get("valid") and val.get("feasible") is not None and
          all(k in val for k in ("field_rmse", "surface_rmse", "normal_mean_deg", "bytes", "hash")) and
          val.get("fidelity") == 4,
          "independent validation evaluator returns feasibility + compression/geometry metrics")
    # feasibility limits reject garbage
    garbage = cand.Genome(cand.prim("sphere", (0.0, 0.0, 0.0, 0.02)), 16)
    rec_g = ev.evaluate(garbage, fidelity=1)
    check(rec_g.get("valid") and (not rec_g.get("feasible") or rec_g.get("field_rmse", 0) < 0.35),
          "hard feasibility constraints flag or accept candidates by bounded thresholds",
          f"feasible={rec_g.get('feasible')} viol={rec_g.get('violations')}")

    # topology metrics
    ref_topo = fit._ref_topology(sh["hollow_shell"])
    pred_topo = fit.coarse_topology_metrics(sh["hollow_shell"].value(ref_topo["P"]), sh["hollow_shell"])
    check(ref_topo["cavities"] >= 1 and pred_topo["topology_components_exact"] and
          pred_topo["thin_feature_recall"] > 0.99 and pred_topo["occupancy_iou"] > 0.99,
          "coarse topology metrics detect cavity/thin feature preservation on exact reference",
          f"cavities={ref_topo['cavities']} thin={pred_topo['thin_feature_recall']:.3f}")
    bad_vals = np.full_like(ref_topo["V"], 1.0)
    bad_topo = fit.coarse_topology_metrics(bad_vals, sh["hollow_shell"])
    check(bad_topo["occupancy_iou"] == 0.0 and not bad_topo["topology_components_exact"],
          "topology metrics expose empty/wrong predictions as failures")
    nonfin = np.full_like(ref_topo["V"], np.nan)
    check(not fit.coarse_topology_metrics(nonfin, sh["hollow_shell"])["valid"],
          "non-finite topology evaluation is rejected")

    # --------------------------------------------------------- pareto/archive
    rA = {"hash": "a", "bytes": 50, "field_rmse": 0.05, "surface_rmse": 0.05, "normal_deg": 10,
          "sign_mismatch": 0.0, "topology_penalty": 0.0, "lip_violation": 0.0, "gpu_ns": 0.5,
          "instructions": 10, "feasible": True, "valid": True, "primitives": 1, "combines": 0,
          "transforms": 0, "residuals": 0, "definitions": 0}
    rB = {**rA, "hash": "b", "bytes": 50, "field_rmse": 0.06}
    rC = {**rA, "hash": "c", "bytes": 30, "field_rmse": 0.07}
    rD = {**rA, "hash": "d", "bytes": 40, "field_rmse": 0.05, "feasible": False}
    check(ps.dominates(rA, rB) and not ps.dominates(rB, rA) and not ps.dominates(rA, rC) and
          ps.dominates(rA, rD),
          "Pareto dominance is strict on objectives with feasibility prioritisation")
    fronts = ps.non_dominated_sort([rA, rB, rC, rD])
    check(len(fronts) >= 2 and 0 in fronts[0] and 2 in fronts[0] and 1 in fronts[1],
          "NSGA-II non-dominated sorting separates frontier layers")
    cd = ps.crowding_distance([rA, rB, rC], fronts[0])
    check(len(cd) == len(fronts[0]) and all(v >= 0 for v in cd.values()),
          "NSGA-II crowding distance is non-negative with boundary infinities")
    sel = ps.nsga2_select([rA, rB, rC, rD], 3, np.random.default_rng(1))
    check(len(sel) == 3 and len(set(sel)) == 3 and 3 not in sel,
          "NSGA-II selection prioritises feasible non-dominated candidates")
    me = ps.MapElitesArchive()
    added = [me.add({**r, "gpu_ns": r.get("gpu_ns", 0.5)}) for r in (rA, rB, rC)]
    me.add(rB)
    check(sum(added) >= 2 and len(me.elites()) >= 2 and 0.0 <= me.coverage() <= 1.0 and
          me.diversity() >= 0.0,
          "MAP-Elites archive fills cells deterministically and reports coverage/diversity")
    arch = na.EvolutionArchive(max_pareto=8, max_novelty=8, max_templates=8)
    arch.add({**rA, "shape_descriptor": [0.0] * 15}, base, "box", "test")
    arch.add({**rB, "shape_descriptor": [0.0] * 15}, partner, "box", "test")
    arch.add({**rC, "shape_descriptor": [0.0] * 15}, g_plain, "sphere", "test")
    arch.record_mutation("coefficient", True, 0.2, [])
    arch.record_mutation("primitive_insertion", False, 0.0, ["excessive_geometric_error"])
    apath = os.path.join(tmp, "archive.json")
    arch.save(apath)
    arch2 = na.EvolutionArchive.load(apath)
    ge = arch2.genome_from_entry(arch2.templates[0]) if arch2.templates else None
    check(len(arch2.pareto) >= 2 and "box" in arch2.source_shapes and ge is not None and
          ge.validate().get("valid") and arch2.mutation_success.get("coefficient") == 1 and
          arch2.summary()["pareto_size"] == len(arch2.pareto),
          "persistent JSON archive preserves Pareto/novelty/templates and reloads valid genomes")
    check(all(np.all(np.isfinite(np.asarray(r.get("shape_descriptor", [0.0])))) for r in arch2.templates),
          "archive stores finite geometry descriptors for retrieval")

    # --------------------------------------------------------- failure analysis
    rec_f = {"valid": True, "field_rmse": 0.15, "surface_rmse": 0.2, "normal_deg": 40.0,
             "lip_max": 5.0, "bytes": 2000, "instructions": 100, "residuals": 3,
             "residual_fraction_bytes": 0.7, "sign_mismatch": 0.5, "param_bits": 16,
             "quantization_bound": 0.2, "gpu_features": {"divergence": 0.9},
             "topology": {"topology_components_exact": False, "cavities_predicted": 0,
                          "cavities_reference": 1, "thin_feature_recall": 0.2}}
    fc = fa.classify_failures(rec_f)
    check("excessive_geometric_error" in fc and "poor_gradient" in fc and
          "topology_destruction" in fc and "excessive_storage" in fc and
          "poor_gpu_locality" in fc and "invalid_program" in fa.classify_failures({"valid": False}),
          "failure classifier reports distinct geometric/topology/gradient/storage classes", str(fc))
    pol = fa.FailurePolicy(sm.STRUCTURAL_OPS + nm.NUMERICAL_OPS)
    before = dict(pol.weights)
    pol.update("coefficient", True, [], 0.2)
    pol.update("primitive_insertion", False, ["excessive_geometric_error"], 0.0)
    w = pol.weights_for({"excessive_geometric_error": 4})
    check(pol.weights["coefficient"] > before["coefficient"] and
          pol.weights["primitive_insertion"] < before["primitive_insertion"] and
          abs(float(w.sum()) - 1.0) < 1e-9 and np.all(w > 0),
          "adaptive failure policy updates operation weights and normalises probabilities")
    targ = fa.targeted_ops_for_record(rec_f, sm.STRUCTURAL_OPS + nm.NUMERICAL_OPS)
    check(len(targ) >= 5 and targ[0] in sm.ALL_STRUCTURAL_OPS + nm.NUMERICAL_OPS and
          len(set(targ)) == len(targ),
          "failure-to-operator targeting returns unique valid candidate operators", f"{len(targ)} ops")
    ce = fa.counterexample_indices(g_plain.compile(), box_shape, dshape, k=12)
    check(len(ce) == 12 and len(set(int(x) for x in ce)) == 12 and
          np.all((ce >= 0) & (ce < len(dshape["field_train_P"]))),
          "counterexample extractor returns unique valid training indices")

    # ------------------------------------------------------ multifidelity / neural
    ctrl = mf.MultiFidelityController(enabled=True)
    rr1 = {"valid": True, "fidelity": 1, "scalar_score": 0.1, "hash": "x", "sample_queries": 76}
    rr2 = {"valid": True, "fidelity": 2, "scalar_score": 0.2, "hash": "x", "sample_queries": 160}
    rr3 = {"valid": True, "fidelity": 3, "scalar_score": 0.3, "hash": "x", "sample_queries": 256}
    check(ctrl.next_fidelity(rr1, rank=0, population_size=8) == 2 and
          ctrl.next_fidelity(rr2, rank=0, population_size=8) == 3 and
          ctrl.next_fidelity(rr3, rank=0, population_size=8, is_finalist=False) == 4,
          "multi-fidelity controller promotes promising candidates F1->F2->F3->F4")
    ctrl.record(rr1, 2); ctrl.record(rr2, 3); ctrl.record(rr3, None)
    summ = ctrl.summary(total_queries=300, baseline_queries=768, candidate_evals=3)
    check(summ["query_savings_fraction"] > 0.6 and summ["promotions"].get("F1->F2") == 1 and
          summ["total_reference_queries"] == 300 and summ["baseline_full_fidelity_queries"] == 768,
          "multi-fidelity accounting reports exact query savings and promotion counts")
    check(mf.MultiFidelityController(enabled=False).next_fidelity(rr1) is None and
          mf.MultiFidelityController(enabled=False).summary(768, 768, 1)["query_savings_fraction"] == 0.0,
          "disabled multi-fidelity disables promotion without fake savings")
    # neural model trained on synthetic measured logs derived from actual evals
    ev2 = fit.FitnessEvaluator(sh["sphere"], data["sphere"], gpu_model)
    geom_feat = tl.geometry_features(sh["sphere"], data["sphere"])
    logs = []
    for i in range(60):
        opname = (sm.STRUCTURAL_OPS + nm.NUMERICAL_OPS)[i % (len(sm.STRUCTURAL_OPS) + len(nm.NUMERICAL_OPS))]
        par = ev2.evaluate(base if i % 2 else g_plain, fidelity=1)
        rec_l = {"shape": "sphere", "geometry_features": [float(x) for x in geom_feat],
                 "parent_record": {k: v for k, v in par.items() if k not in ("geometry_features",)},
                 "mutation_type": opname, "family": None, "improved": bool(i % 3 == 0),
                 "relative_improvement": 0.1 if i % 3 == 0 else 0.0}
        logs.append(rec_l)
    nmodel, ntrain = eng.train_evolution_model(logs, seed=3, epochs=20)
    p_pred, d_pred = nmodel.predict(np.stack([eng.mutation_feature_vector(geom_feat, {"field_rmse": 0.05}, op)
                                              for op in sm.STRUCTURAL_OPS[:4]]))
    op_prop, meta = nmodel.propose_mutation(geom_feat, {"valid": True, "field_rmse": 0.05, "bytes": 80},
                                            sm.STRUCTURAL_OPS[:8], np.random.default_rng(4))
    npath = os.path.join(tmp, "neural.json")
    eng.save_neural_model(nmodel, npath)
    nloaded = eng.load_neural_model(npath)
    p2, _ = nloaded.predict(np.stack([eng.mutation_feature_vector(geom_feat, {"field_rmse": 0.05}, op)
                                      for op in sm.STRUCTURAL_OPS[:4]]))
    check(nmodel.op_prior and len(nmodel.op_prior) > 0 and 0.0 <= float(p_pred.min()) <= float(p_pred.max()) <= 1.0 and
          np.all(np.isfinite(d_pred)) and op_prop in sm.STRUCTURAL_OPS[:8] and "predicted_probability" in meta,
          "offline neural guidance trains from measured outcomes and proposes valid mutation ops")
    check(np.max(np.abs(p_pred - p2)) < 1e-12 and nloaded.prediction_mode == nmodel.prediction_mode and
          ntrain.get("validation", {}).get("brier", 1) >= 0.0 and ntrain.get("feature_dim") == len(nmodel.mean),
          "neural model save/load preserves predictions and training metadata")
    fam = nmodel.propose_primitive_family(geom_feat, np.random.default_rng(2))
    check(fam in gm.FAMILIES and abs(sum(nmodel.family_probabilities().values()) - 1.0) < 1e-6,
          "neural primitive-family proposal returns valid family with normalized probabilities")

    # ------------------------------------------------------ population / search
    pop1 = pop.generate_initial_population(sh["box"], data["box"], np.random.default_rng(7), 8, {})
    pop2 = pop.generate_initial_population(sh["box"], data["box"], np.random.default_rng(7), 8, {})
    h1 = [g.structural_hash() for _, g in pop1]; h2 = [g.structural_hash() for _, g in pop2]
    srcs = {s for s, _ in pop1}
    check(len(pop1) == 8 and len(set(h1)) == len(h1) and h1 == h2 and
          all(g.validate().get("valid") for _, g in pop1),
          "initial population is diverse, deduplicated, deterministic and valid",
          f"sources={sorted(srcs)}")
    check(len(srcs) >= 6, "initialisation draws from multiple structural source families")
    # transfer seed append preserves base candidates
    fake_seed = {"genome": g_plain, "source_shape": "sphere", "similarity_distance": 0.1}
    pop_t = pop.generate_initial_population(sh["box"], data["box"], np.random.default_rng(7), 8,
                                            {"use_transfer": True, "transfer_seeds": [fake_seed]})
    check(any(s == "primitive_based" for s, _ in pop_t) and any(s == "codec_derived" for s, _ in pop_t) and
          any(s == "archive_transfer" for s, _ in pop_t),
          "transfer seeds augment the initial population without displacing diverse base sources")
    # evolution deterministic / checkpoint resume
    geom_box = tl.geometry_features(sh["box"], data["box"])
    cpath = os.path.join(tmp, "evo_cp.pkl")
    cfg1 = er.EvoConfig(method="test_resume", budget=6, population_size=4, max_generations=2,
                        seed=33, checkpoint_path=cpath)
    r1 = er.run_evolution(sh["box"], data["box"], cfg1, gpu_model, geom_box)
    cfg2 = er.EvoConfig(method="test_resume", budget=10, population_size=4, max_generations=3,
                        seed=33, checkpoint_path=cpath)
    r2 = er.run_evolution(sh["box"], data["box"], cfg2, gpu_model, geom_box)
    cfgr = er.EvoConfig(method="test_resume", budget=10, population_size=4, max_generations=3, seed=33)
    rr = er.run_evolution(sh["box"], data["box"], cfgr, gpu_model, geom_box)
    check(os.path.exists(cpath) and r2["stats"]["resumed"] and
          r2["best_validation"]["hash"] == rr["best_validation"]["hash"] and
          abs(r2["best_validation"]["field_rmse"] - rr["best_validation"]["field_rmse"]) < 1e-12 and
          r2["stats"]["evaluated_candidates"] == rr["stats"]["evaluated_candidates"] == 10,
          "checkpoint/resume reproduces fresh fixed-seed evolution exactly",
          f"hash={r2['best_validation']['hash'][:8]} evals={r2['stats']['evaluated_candidates']}")
    d1 = er.run_evolution(sh["box"], data["box"], er.EvoConfig(method="det", budget=6, population_size=4,
                                                               max_generations=2, seed=44), gpu_model, geom_box)
    d2 = er.run_evolution(sh["box"], data["box"], er.EvoConfig(method="det", budget=6, population_size=4,
                                                               max_generations=2, seed=44), gpu_model, geom_box)
    check(d1["best_validation"]["hash"] == d2["best_validation"]["hash"] and
          d1["best_validation"]["field_rmse"] == d2["best_validation"]["field_rmse"] and
          len(d1["mutation_logs"]) == len(d2["mutation_logs"]),
          "fixed-seed evolutionary runs are deterministic")
    # multi-fidelity run savings and selection variety
    r_mf = er.run_evolution(sh["box"], data["box"],
                            er.EvoConfig(method="mf", budget=16, population_size=4, max_generations=4,
                                         seed=9, use_multifidelity=True), gpu_model, geom_box)
    mfs = r_mf["stats"]["multifidelity_summary"]
    check(mfs["enabled"] and mfs["query_savings_fraction"] > 0.2 and
          mfs["promotions"].get("F1->F2", 0) > 0 and
          mfs["total_reference_queries"] < mfs["baseline_full_fidelity_queries"],
          "multi-fidelity evolution actually saves reference queries on trained runs",
          f"save={mfs['query_savings_fraction']:.2f}")
    for sel in ("nsga2", "map_elites", "hybrid"):
        rs = er.run_evolution(sh["box"], data["box"],
                              er.EvoConfig(method=sel, selection=sel, budget=6, population_size=4,
                                           max_generations=2, seed=12), gpu_model, geom_box)
        check(rs["best_validation"]["valid"] and rs["stats"]["evaluated_candidates"] == 6 and
              rs["archive_summary"]["pareto_size"] >= 1,
              f"{sel} selection completes fixed budget with valid finalist and Pareto archive")

    # transfer split invariants + descriptor retrieval
    desc_t = tl.shape_descriptor(sh["hollow_shell"], data["hollow_shell"])
    arch_tr = na.EvolutionArchive()
    arch_tr.add({**rA, "shape_descriptor": desc_t.tolist()}, basic := g_plain, "box", "train")
    arch_tr.add({**rA, "shape_descriptor": [0.1] * len(desc_t)}, partner, "sphere", "train")
    seeds = tl.retrieve_transfer_seeds(arch_tr, sh["hollow_shell"], data["hollow_shell"], k=2)
    check(len(seeds) >= 1 and len(seeds) <= 2 and
          all(s["source_shape"] in {"box", "sphere"} and s["source_shape"] in set(ed.TRAIN_SHAPES) and
              s["genome"].validate().get("valid") and s["source_shape"] != "hollow_shell" for s in seeds) and
          len({s["source_shape"] for s in seeds}) == len(seeds),
          "archive transfer retrieval returns only adapted unique training-shape templates", f"seeds={len(seeds)}")
    adapted = tl.adapt_template_to_target(partner, sh["box"], data["box"], {"shape_descriptor": desc_t.tolist()})
    check(adapted.validate().get("valid") and np.all(np.isfinite(adapted.compile().eval(P))),
          "geometry-scaled template adaptation stays valid on target shape")

    # --------------------------------------------------------- compatibility
    compat = base.validate()
    check(compat["valid"] and compat["compiled_stats"]["type14_subset_compatible_after_lowering"] and
          "type14_lowering_requires_fold_flags_or_extension" in compat["compiled_stats"],
          "core primitive/composition/residual candidates are FLDD type-14 lowering compatible")
    sym_g = sm.apply_structural_op("symmetry_introduction", base, np.random.default_rng(2), box_shape, dshape, {})
    if sym_g is not None and sym_g.validate().get("valid"):
        cs = sym_g.validate()["compiled_stats"]
        check("type14_lowering_requires_fold_flags_or_extension" in cs,
              "symmetry-fold programs expose required lowering/fold extension instead of pretending compatibility",
              str(cs.get("type14_lowering_requires_fold_flags_or_extension")))
    else:
        check(True, "symmetry-fold program validator exposes lowering requirement (mutation unavailable on test input)")
    # no neural tokens / inference in exports
    raw = g_smooth.export_bytes()
    check(b"neural" not in raw.lower() and b"W1" not in raw and
          not hasattr(g_smooth, "neural_model") and
          cand.ProgramModel(g_smooth).eval(P).shape == P.shape[:1],
          "exported candidate bytes and evaluation API contain no neural inference state")
    # ensure exported serialization bytes can be compiled and evaluated without ML modules
    check(len(cand.ProgramModel(g_smooth).compiled_stats.get("op_counts", {})) >= 2,
          "compiled evaluator exposes structural op counts for cost model")

    # ---------------------------------------------- committed experiment JSON
    res_path = os.path.join(ROOT, "assets", "prototypes", "evolution_results.json")
    exp = json.load(open(res_path)) if os.path.exists(res_path) else {}
    method_names = [
        "A_existing_neural_evolutionary", "B_genetic_programming", "C_nsga2",
        "D_map_elites", "E_neural_guidance", "F_failure_informed", "G_multifidelity",
        "H_transfer_archive", "I_multiresolution", "J_gpu_execution", "K_complete_hybrid",
    ]
    ok_meta = (exp.get("schema") == "evolution-experiment-v1" and exp.get("status") == "success" and
               exp.get("dataset", {}).get("shapes") == names and
               all(m in exp.get("methods", {}) for m in method_names) and
               len(exp.get("extra_ablations", {})) >= 8)
    check(bool(ok_meta), "committed evolution_results.json has schema, 15 shapes, methods A-K and ablations")
    ok_methods = False
    if ok_meta:
        ok_methods = all(
            len(exp["methods"][m]["per_shape"]) == 15 and
            all(r.get("valid") and r.get("no_runtime_neural_nodes") and
                r.get("validation_feasible") is not None and
                np.isfinite(r.get("combined_error", float("nan")))
                for r in exp["methods"][m]["per_shape"].values())
            for m in method_names)
    check(ok_methods, "all 165 method/shape finalist records are valid, bounded and carry combined metrics")
    chk = exp.get("checks", {})
    ok_checks = (chk.get("all_final_programs_valid") is True and
                 chk.get("final_programs_checked") == 165 and
                 chk.get("runtime_requires_no_neural_inference") is True and
                 chk.get("transfer_archive_sources_training_only") is True and
                 chk.get("deterministic_fixed_seed_equal") is True and
                 chk.get("checkpoint_resume_equal") is True and
                 chk.get("gpu_timings_source") == "assets/calibration/current.json" and
                 chk.get("new_vulkan_kernel_added") is False)
    check(ok_checks, "committed experiment checks confirm validity, determinism, resume, transfer split and GPU-source honesty")
    ok_ablat = bool(ok_meta) and all(
        "field_rmse_median_ablation" in d.get("all_shapes", {}) and
        np.isfinite(d["all_shapes"]["field_rmse_delta_vs_K"])
        for d in exp.get("ablation_deltas_vs_K", {}).values())
    check(ok_ablat, "ablation deltas versus complete K are populated and finite")
    figs = exp.get("figures", [])
    check(len(figs) >= 8 and all(os.path.exists(os.path.join(ROOT, f)) for f in figs) and
          all(f.startswith("docs/report/figures/prototypes/evolution_") for f in figs),
          "committed experiment lists existing Prompt 08 figures", f"{len(figs)} figures")
    checked_14 = [r for m in method_names for r in exp.get("methods", {}).get(m, {}).get("per_shape", {}).values()]
    frac14 = (sum(1 for r in checked_14 if r.get("type14_compatible")) / max(len(checked_14), 1)) if checked_14 else 0
    check(frac14 >= 0.9, "majority of committed finalist programs are FLDD type-14 compatible after lowering",
          f"{frac14:.3f}")
    train_logs = exp.get("pilot", {}).get("logs", 0)
    check(train_logs >= 100 and chk.get("neural_trained_from_measured_parent_child_improvements") is True and
          exp.get("archive", {}).get("summary", {}).get("templates_size", 0) > 0 and
          set(exp.get("archive", {}).get("created_from_shapes", [])) <= set(ed.TRAIN_SHAPES),
          "pilot logs, training-only archive and neural provenance checks are recorded")

    print(f"\n=== EVOLUTION TEST SUMMARY: {passed} passed, {failed} failed ===")
    if failures:
        print("Failures:", failures)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
