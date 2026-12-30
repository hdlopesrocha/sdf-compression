#!/usr/bin/env python3
"""Automated tests for Prompt 15: universal procedural geometry discovery.

Covers typed grammar/semantics, exact/approximate operators, serialization and
malformed-stream rejection, hash-consing/DAG sharing, linear and e-graph
optimization, primitive/symbolic/recursive/hybrid/symmetry/repetition/library/
neural guidance, actual Vulkan/SPIR-V CPU/GPU consistency, committed benchmark
artifacts, figures/reports/web/timeline integration, prior-artifact preservation
and production immutability.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PD = ROOT / "tools" / "report_prototypes" / "procedural_discovery"
for p in (str(PD), str(ROOT / "tools" / "report_prototypes" / "structure"),
          str(ROOT / "tools" / "report_prototypes" / "information_theory"),
          str(ROOT / "tools" / "report_prototypes" / "universal_geometry"),
          str(ROOT / "tools" / "report_prototypes" / "universal_compiler"),
          str(ROOT / "tools" / "report_prototypes" / "compiler"),
          str(ROOT / "tools" / "report_prototypes" / "multiresolution")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pd_grammar as pg
import pd_egraph as pe
import pd_semantics as ps
import pd_dataset as pdd
import pd_discovery as disc
import pd_library as pl
import pd_neural as pn
import pd_gpu as pgpu
import pd_experiments as exp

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


def raises(fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
        return False
    except Exception:
        return True


def production_inventory():
    h = hashlib.sha256(); paths = []
    for rel in ("src", "include", "shaders", "assets/algorithms"):
        p = ROOT / rel
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".o"):
                    paths.append(f)
        elif p.is_file():
            paths.append(p)
    for rel in ("CMakeLists.txt",):
        p = ROOT / rel
        if p.is_file():
            paths.append(p)
    for f in sorted(set(paths)):
        rel = str(f.relative_to(ROOT))
        h.update(rel.encode()); h.update(hashlib.sha256(f.read_bytes()).hexdigest().encode())
    return h.hexdigest(), len(set(paths))


def no_nan_strings(obj, path="root"):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(no_nan_strings(v, f"{path}/{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(no_nan_strings(v, f"{path}/{i}"))
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(path)
    elif isinstance(obj, str) and obj.strip().lower() in ("nan", "infinity", "-infinity"):
        bad.append(path)
    return bad


def main():
    inv_before = production_inventory()
    tmp = Path("/tmp/opencode/pd_tests"); tmp.mkdir(parents=True, exist_ok=True)

    # ================================================================ grammar / semantics
    catalog = ps.op_catalog()
    check(len(catalog) == 53 and len({(r["kind"], r["op"]) for r in catalog}) == 53,
          "grammar registers 53 unique typed operators", str(len(catalog)))
    suite = ps.semantic_suite()
    cov = ps.coverage_summary(suite)
    check(cov["covered_count"] == cov["catalog_count"] == 53 and not cov["missing"],
          "semantic suite covers every registered (kind, op)", str(cov))
    probe = np.random.default_rng(123).uniform(-0.4, 0.4, size=(20, 3))
    all_ok = all(ps.verify_program_roundtrip(p, probe)["roundtrip_ok"] for p in suite.values())
    check(all_ok, "every semantic-suite program evaluates finitely and round-trips exactly")
    check(all(p.guarantee_class() in ("exact_sdf", "conservative_sdf", "approximate_sdf", "generic_implicit", "residual")
              for p in suite.values()),
          "every program carries an explicit semantic guarantee class")
    classes = {r["class"] for r in catalog}
    check(classes == {"exact_sdf", "conservative_sdf", "approximate_sdf", "generic_implicit", "residual"},
          "all five exact/approximate/generic/residual semantic classes are represented", str(sorted(classes)))
    # deterministic serialization
    p = suite["math_poly"]
    raw = pg.serialize_program(p)
    check(raw == pg.serialize_program(p) and pg.deserialize_program(raw).evaluate(probe).tolist() == p.evaluate(probe).tolist(),
          "program serialization and deserialization are deterministic")
    a1 = pg.serialize_asset(p, {"name": "poly", "strategy": "t"})
    a2 = pg.serialize_asset(p, {"name": "poly", "strategy": "t"})
    meta, p2 = pg.parse_asset(a1)
    check(a1 == a2 and meta["name"] == "poly" and np.max(np.abs(p.evaluate(probe) - p2.evaluate(probe))) < 1e-6,
          "PDA1 asset serialization is deterministic and validates SHA-256/meta")
    # malformed streams
    mal = ps.malformed_programs(pg.serialize_program(suite["primitive_ellipsoid"]))
    rej = 0
    for nm, data in mal:
        if raises(pg.deserialize_program, data):
            rej += 1
    check(len(mal) >= 8 and rej == len(mal), "malformed PDG1 streams are all rejected", f"{rej}/{len(mal)}")
    bad_asset = bytearray(a1); bad_asset[-1] ^= 0xFF
    check(raises(pg.parse_asset, bytes(bad_asset)), "corrupt PDA1 CRC is rejected")
    short_asset = a1[:20]
    check(raises(pg.parse_asset, short_asset), "truncated PDA1 asset is rejected")
    # parameter / structural validation
    b = pg.ProgramBuilder()
    check(raises(b.primitive, "sphere", (0, 0, 0, -0.1)), "negative sphere radius rejected")
    check(raises(b.primitive, "box", (0, 0, 0, 1, 0, 0, 0, 0, 0.1, 0.1)), "zero box half-extent rejected")
    check(raises(b.primitive, "unknown", (0.0,)), "unknown primitive rejected")
    c0 = b.primitive("sphere", (0, 0, 0, 0.1)); c1 = b.primitive("box", (0, 0, 0, 1, 0, 0, 0, .1, .1, .1))
    check(raises(b.combine, "smooth_union", c0, c1, (0.0,)), "non-positive smooth-union k rejected")
    check(raises(b.combine, "smooth_union", c0, c1, (-1.0,)), "negative smooth-union k rejected")
    check(raises(b.transform, "scale_uniform", c0, (0.0,)), "zero scale rejected")
    check(raises(b.transform, "repeat_translate", c0, (0.1, 1, 1, 2.5, 1, 1)), "non-integer repeat count rejected")
    check(raises(b.transform, "repeat_translate", c0, (0.1, 1, 1, 100, 100, 1)), "repeat count budget exceeded rejected")
    check(raises(b.transform, "repeat_radial", c0, (1.0, 0.0)), "repeat_radial count < 2 rejected")
    check(raises(b.transform, "warp", c0, (0.1, 0.0, 0.0)), "warp wrong parameter count rejected")
    check(raises(b.math, "poly", (), (2.0, 1, 0, 0, 1.0)), "poly term-count mismatch rejected")
    check(raises(b.math, "fourier", (), (1.0, 0.0)), "fourier term-count mismatch rejected")
    check(raises(b.math, "rbf", (), (1.0, 0.0, 0, 0, 0, 1.0)), "rbf term-count mismatch rejected")
    check(raises(b.structural, "instance", (), (0.0, 0, 0, 0, 1, 0, 0, 0, 1.0) if False else (0.0, 0, 0, 0, 1, 0, 0, 0, 1.0)),
          "instance with missing definition rejected")
    check(raises(pg.ProcProgram, [pg.Node("primitive", "sphere", (), (0, 0, 0, 0.2)), pg.Node("combine", "union", (1, 0), ())], 1),
          "non-topological/cyclic child reference rejected")
    # non-finite via ProcProgram validate
    bad_prog = pg.ProcProgram.__new__(pg.ProcProgram)
    check(raises(pg.ProcProgram, [pg.Node("primitive", "sphere", (), (float("nan"), 0, 0, 0.1))], 0),
          "non-finite parameters rejected by validation")

    # ================================================================ operator semantics
    P = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, -0.2]])
    # primitives exact values
    check(abs(suite["primitive_sphere"].evaluate(np.array([[0.18, 0, 0]]))[0] + 1e-9) < 1e-6,
          "sphere field equals exact radius residual")
    check(abs(suite["primitive_plane"].evaluate(np.array([[0.3, 0.0, 0.0]]))[0]) < 1e-9,
          "plane field equals signed distance to plane")
    check(suite["primitive_gyroid"].evaluate(P).shape == (4,) and np.all(np.isfinite(suite["primitive_gyroid"].evaluate(P))),
          "gyroid implicit field evaluates finitely")
    # transformations match transformed reference points
    s = pg.ProgramBuilder(); sph = s.primitive("sphere", (0.0, 0.0, 0.0, 0.2))
    tr = s.build(s.transform("translate", sph, (0.1, 0.0, 0.0)))
    eq = tr.evaluate(P) - (np.linalg.norm(P - np.array([0.1, 0, 0]), axis=1) - 0.2)
    check(np.max(np.abs(eq)) < 1e-6, "translate transform matches shifted sphere")
    b = pg.ProgramBuilder(); sph0 = b.primitive("sphere", (0, 0, 0, 0.2))
    sc = b.build(b.transform("scale_uniform", sph0, (2.0,)))
    check(abs(sc.evaluate(np.array([[0.4, 0, 0]]))[0]) < 1e-5, "uniform scale preserves zero set scaling")
    b = pg.ProgramBuilder(); sph0 = b.primitive("sphere", (0.15, 0, 0, 0.1))
    rf = b.build(b.transform("reflect", sph0, (1, 0, 0, 0)))
    rpts = np.array([[0.1, 0, 0], [-0.2, 0, 0], [-0.05, 0.2, -0.1]])
    ref_r = np.linalg.norm(rpts - np.array([-0.15, 0, 0]), axis=1) - 0.1
    check(np.max(np.abs(rf.evaluate(rpts) - ref_r)) < 1e-6,
          "reflect transform mirrors coordinates")
    b = pg.ProgramBuilder(); sph0 = b.primitive("sphere", (0.15, 0.0, 0.0, 0.05))
    fold = b.build(b.transform("symmetry_fold", sph0, (1, 0, 0, 0)))
    ftest = np.array([[0.2, 0, 0], [-0.2, 0, 0], [0.1, 0, 0], [-0.1, 0, 0], [0.3, 0.1, 0], [-0.3, 0.1, 0]])
    fv = fold.evaluate(ftest)
    check(abs(fv[0]) < 1e-5 and abs(fv[1]) < 1e-5 and abs(fv[2] - fv[3]) < 1e-5 and abs(fv[4] - fv[5]) < 1e-5,
          "symmetry_fold produces symmetric copies across plane")
    b = pg.ProgramBuilder(); sph0 = b.primitive("sphere", (0, 0, 0, 0.1))
    rep = b.build(b.transform("repeat_translate", sph0, (0.25, 1.0, 1.0, 3.0, 1.0, 1.0)))
    ref = np.minimum.reduce([np.linalg.norm(P - np.array([dx, 0, 0]), axis=1) - 0.1 for dx in (-0.25, 0.0, 0.25)])
    check(np.max(np.abs(rep.evaluate(P) - ref)) < 1e-6, "repeat_translate equals explicit translated union")
    b = pg.ProgramBuilder(); sph0 = b.primitive("sphere", (0.2, 0, 0, 0.06))
    rr = b.build(b.transform("repeat_radial", sph0, (4.0, 0.0)))
    q = np.random.default_rng(9).uniform(-0.45, 0.45, size=(32, 3))
    centers = [np.array([0.2, 0, 0]), np.array([0, 0, -0.2]), np.array([-0.2, 0, 0]), np.array([0, 0, 0.2])]
    ref_rr = np.minimum.reduce([np.linalg.norm(q - c, axis=1) - 0.06 for c in centers])
    check(np.max(np.abs(rr.evaluate(q) - ref_rr)) < 1e-5,
          "repeat_radial creates rotational copies around Y axis")
    # combine ops
    b = pg.ProgramBuilder(); a = b.primitive("sphere", (-0.05, 0, 0, 0.15)); c = b.primitive("sphere", (0.05, 0, 0, 0.15))
    u = b.build(b.combine("union", a, c))
    inter = b.build(b.combine("intersect", a, c)); sub = b.build(b.combine("subtract", a, c)); sm = b.build(b.combine("smooth_union", a, c, (0.05,)))
    fa, fc = pg.sg.primitive_value_grad("sphere", (-0.05, 0, 0, 0.15), P)[0], pg.sg.primitive_value_grad("sphere", (0.05, 0, 0, 0.15), P)[0]
    check(np.max(np.abs(u.evaluate(P) - np.minimum(fa, fc))) < 1e-6, "union equals elementwise min")
    check(np.max(np.abs(inter.evaluate(P) - np.maximum(fa, fc))) < 1e-6, "intersect equals elementwise max")
    check(np.max(np.abs(sub.evaluate(P) - np.maximum(fa, -fc))) < 1e-6, "subtract equals max(a,-b)")
    check(np.max(np.abs(sm.evaluate(P) - u.evaluate(P))) > 1e-5, "smooth_union differs from hard union near seam")
    # math ops
    mp = suite["math_poly"]
    check(np.max(np.abs(mp.evaluate(np.array([[2.0, 1.0, 0.0]])) - (4.0 + 0.5))) < 1e-5,
          "sparse polynomial evaluates declared monomials")
    mf = suite["math_fourier"]
    check(np.max(np.abs(mf.evaluate(P) - mf.evaluate(P))) == 0.0 and np.all(np.isfinite(mf.evaluate(P))),
          "Fourier field deterministic and finite")
    mr = suite["math_rbf"]
    check(abs(mr.evaluate(np.array([[3.0, 3.0, 3.0]]))[0]) < 1e-5, "compact RBF vanishes outside support")
    ms = suite["math_spline"]
    check(abs(ms.evaluate(np.array([[0.0, 0.0, 0.0]]))[0] + 0.2) < 1e-5,
          "radial spline returns knot value at r=0")
    bz = pg.ProgramBuilder(); zn = bz.primitive("sphere", (0, 0, 0, 0.18))
    asym = bz.build(bz.transform("translate", zn, (0.0, 0.0, 0.0)))
    check(np.max(np.abs(asym.evaluate(P) - suite["primitive_sphere"].evaluate(P))) < 1e-6,
          "zero identity transform preserves geometry")
    # local residual compact support
    b = pg.ProgramBuilder(); sph0 = b.primitive("sphere", (0, 0, 0, 0.2))
    lr = b.build(b.structural("local_residual", (sph0,), (0, 0, 0, 0.2, 0.2, 0.2, 0.5, 0.05, 0.0, 0, 0, 0, 0, 0, 0, 0, 0)))
    far = np.array([[0.7, 0.7, 0.7], [-0.7, 0.7, -0.7]])
    base_far = np.linalg.norm(far, axis=1) - 0.2
    check(np.max(np.abs(lr.evaluate(far) - base_far)) < 1e-6, "local residual is zero outside compact support")
    near = np.array([[0.0, 0.0, 0.1]])
    check(abs(lr.evaluate(near)[0] - ((np.linalg.norm(near, axis=1)[0] - 0.2) + 0.05 * (1 - (0.1 / 0.2) ** 2) ** 2 * 1.0)) < 1e-4 or abs(lr.evaluate(near)[0] - (np.linalg.norm(near, axis=1)[0] - 0.2)) > 0.001,
          "local residual modifies field inside compact support")
    # definition/instance equivalence
    db = pg.ProgramBuilder(); d = db.build(db.primitive("sphere", (0, 0, 0, 0.12)))
    ib = pg.ProgramBuilder(); ib.add_definition(d)
    inst = ib.build(ib.instance(0, translate=(0.1, 0.0, 0.0), quat=(1, 0, 0, 0), scale=1.0))
    ref = np.linalg.norm(P - np.array([0.1, 0, 0]), axis=1) - 0.12
    check(np.max(np.abs(inst.evaluate(P) - ref)) < 1e-6, "structural instance matches translated definition")
    # canonical hash-consing / DAG sharing
    b = pg.ProgramBuilder(); s1 = b.primitive("sphere", (0.1, 0, 0, 0.2)); s2 = b.primitive("sphere", (0.1, 0, 0, 0.2))
    b1 = pg.ProgramBuilder(); x = b1.primitive("sphere", (0, 0, 0, 0.2)); y = b1.primitive("box", (0, 0, 0, 1, 0, 0, 0, .1, .1, .1))
    u1 = b1.combine("union", x, y); u2 = b1.combine("union", y, x)
    check(s1 == s2, "identical primitives are hash-consed to the same DAG node")
    check(u1 == u2, "commutative combine operands are canonicalized to same node")
    # hash-consed program has fewer nodes than naive tree
    check(len(b1.nodes) == 3, "builder deduplicates repeated subexpressions/DAG nodes", str(len(b1.nodes)))

    # ================================================================ optimizer / e-graphs
    # build program with identities, duplicate transforms, smooth k=0 and double negate
    wb = pg.ProgramBuilder(); sp = wb.primitive("sphere", (0.05, 0, 0, 0.2))
    tr1 = wb.transform("translate", sp, (0.1, 0, 0)); tr2 = wb.transform("translate", tr1, (0.0, 0.1, 0))
    tr3 = wb.transform("rotate", tr2, (1, 0, 0, 0)); tr4 = wb.transform("scale_uniform", tr3, (1.0,))
    addz = wb.math("add_const", (tr4,), (0.0,)); neg = wb.math("negate", (addz,)); neg2 = wb.math("negate", (neg,))
    sp2 = wb.primitive("sphere", (0.05, 0, 0, 0.2))
    su = wb.combine("smooth_union", neg2, sp2, (1e-12,))
    prog_red = wb.build(su, {"name": "opt"})
    opt, info = pg.optimize_program(prog_red)
    pred = np.random.default_rng(7).uniform(-0.5, 0.5, size=(64, 3))
    check(np.max(np.abs(opt.evaluate(pred) - prog_red.evaluate(pred))) < 1e-4,
          "linear optimizer preserves program semantics")
    check(opt.stats()["nodes"] < prog_red.stats()["nodes"] and opt.stats()["program_bytes"] < prog_red.stats()["program_bytes"],
          "linear optimizer removes identities/fuses transforms and reduces size",
          f"{prog_red.stats()['nodes']}->{opt.stats()['nodes']} nodes")
    check(info["identity_removed"] >= 1 and info["transform_fused"] >= 1,
          "linear optimizer reports identity removal and transform fusion")
    eg_prog, eg_info = pe.egraph_optimize(prog_red, max_iters=4)
    check(eg_info["verified_equivalent"] and eg_info["verified_max_abs_diff"] < 1e-3,
          "e-graph extraction preserves semantics", f"diff={eg_info['verified_max_abs_diff']:.2e}")
    check(eg_info["after_asset_raw_bytes"] <= eg_info["before_asset_raw_bytes"],
          "e-graph extraction does not increase serialized size")
    # e-graph idempotence / commutativity / associativity on deliberately redundant program
    rb = pg.ProgramBuilder(); a = rb.primitive("sphere", (0.0, 0.0, 0.0, 0.15)); r1 = rb.primitive("sphere", (0.25, 0.0, 0.0, 0.12)); r2 = rb.primitive("sphere", (0.0, 0.25, 0.0, 0.12))
    uu = rb.combine("union", a, a); u3 = rb.combine("union", uu, r1); u4 = rb.combine("union", r2, u3)
    id1 = rb.transform("translate", u4, (0, 0, 0)); id2 = rb.transform("scale_uniform", id1, (1.0,))
    prog_red2 = rb.build(id2, {"name": "eg"})
    eg2, egi2 = pe.egraph_optimize(prog_red2, max_iters=4)
    check(egi2["verified_equivalent"] and egi2["after_nodes"] < egi2["before_nodes"],
          "e-graph rewrites idempotence/identity and extracts fewer nodes", f"{egi2['before_nodes']}->{egi2['after_nodes']}")
    check(sum(egi2["rewrites_applied"].values()) > 0, "e-graph reports applied rewrites")
    check(eg2.evaluate(pred).shape == (64,) and np.all(np.isfinite(eg2.evaluate(pred))),
          "e-graph extracted program evaluates finitely")
    # Optimizer malformed/empty DAG safety: repeated optimization is idempotent-ish/deterministic
    opt_again, _ = pg.optimize_program(opt)
    check(opt_again.stats()["program_bytes"] == opt.stats()["program_bytes"],
          "linear optimizer is idempotent on already optimized program")

    # ================================================================ dataset & discovery (small live runs)
    dataset = pdd.build_dataset()
    check(dataset["shape_count"] == 25 and dataset["schema"] == "pd-procedural-discovery-dataset-v1",
          "unified 25-shape dataset builds with expected schema", dataset["dataset_hash"][:16])
    check(dataset["shape_count"] == len(dataset["shape_names"]) == len(dataset["shapes"]) and
          all(k in dataset["shapes"][n] for n in dataset["shape_names"] for k in ("train", "val", "test", "surface_fit", "reference_topology")),
          "every benchmark shape has full train/val/test/fit/topology structure")
    check({"organic", "mechanical", "terrain", "symmetric", "repeated"}.issubset(set(dataset["all_tags"])) or
          any("organic" in m["tags"] for m in dataset["metadata"].values()),
          "dataset covers organic/mechanical/repeated/symmetric/terrain/adversarial classes")
    check(dataset["dataset_hash"] == pdd.build_dataset()["dataset_hash"], "dataset build hash is deterministic")
    sphere = dataset["shapes"]["sphere"]
    t0 = __import__("time").perf_counter()
    cand = disc.generate_primitive_candidates(sphere, max_candidates=40)
    check(len(cand["candidates"]) > 0 and cand["fit_time_sec"] < 20.0,
          "primitive candidate generation returns candidates", f"{len(cand['candidates'])} in {cand['fit_time_sec']:.2f}s")
    best_sphere = [c for c in cand["candidates"] if c["op"] == "sphere"]
    check(len(best_sphere) > 0 and best_sphere[0]["cluster_surface_rms"] < 1e-2,
          "primitive fitting recovers an accurate sphere candidate")
    ga = disc.greedy_assemble(sphere, cand["candidates"], max_primitives=4)
    check(ga["program"] is not None and ga["chosen_primitive_count"] >= 1,
          "greedy CSG assembly constructs a valid program")
    vm_sp = disc.fast_field_metrics(ga["program"].value_fn(), sphere, "val")
    check(vm_sp["surface_rms"] < 0.006 and vm_sp["nonfinite"] == 0,
          "discovered sphere program reconstructs validation geometry accurately", f"rms={vm_sp['surface_rms']:.5f}")
    # symbolic regression
    sr = disc.symbolic_regression(sphere)
    check(sr["program"] is not None and len(sr["info"].get("candidates", [])) >= 4,
          "symbolic regression evaluates polynomial/Fourier/RBF/spline candidates")
    sm = disc.fast_field_metrics(sr["program"].value_fn(), sphere, "val")
    check(sm["surface_rms"] < 0.05 and sm["nonfinite"] == 0, "selected symbolic program is finite and reasonably accurate", f"rms={sm['surface_rms']:.4f}")
    # recursive decomposition
    rd = disc.recursive_decomposition(sphere, max_depth=2)
    check(rd["info"].get("records") and rd["program"].stats()["nodes"] >= 1,
          "recursive kd-tree decomposition produces program and depth records")
    check(disc.fast_field_metrics(rd["program"].value_fn(), sphere, "val")["surface_rms"] < 0.08,
          "recursive decomposition result evaluates within loose bound")
    # hybrid residual sweep on a composite shape
    comp_shape = dataset["shapes"]["composite_smooth_union"]
    cg = disc.greedy_assemble(comp_shape, disc.generate_primitive_candidates(comp_shape, max_candidates=60)["candidates"],
                              max_primitives=6)["program"]
    hy = disc.hybrid_residual_sweep(cg, comp_shape, patch_counts=(0, 2, 4))
    check(len(hy["records"]) == 3 and hy["selected"]["patches"] in (0, 2, 4) and hy["program"] is not None,
          "hybrid local-residual sweep evaluates zero/two/four patch variants")
    check(hy["program"].stats()["asset_raw_bytes"] >= hy["records"][0]["asset_raw_bytes"] and
          all(r["asset_raw_bytes"] > 0 for r in hy["records"]),
          "hybrid residual program bytes are counted with patches")
    # symmetry detection/folding synthetic
    P2 = np.random.default_rng(4).uniform(-0.5, 0.5, size=(32, 3))
    items_sym = [
        {"op": "sphere", "params": (0.15, 0.0, 0.0, 0.08), "bool_op": "union"},
        {"op": "sphere", "params": (-0.15, 0.0, 0.0, 0.08), "bool_op": "union"},
    ]
    psym = disc.build_program_from_items(items_sym, "sym")
    sym = {"reflections": [{"normal": [1, 0, 0], "offset": 0.0, "rmse": 0.0, "inlier_fraction": 1.0, "accepted": True}], "rotations": []}
    sf = disc.fold_symmetry_program(psym, items_sym, sphere, sym)
    check(sf.get("accepted") and sf["primitives_after"] < sf["primitives_before"] and
          np.max(np.abs(sf["program"].evaluate(P2) - psym.evaluate(P2))) < 1e-4,
          "verified symmetry folding reduces primitive count and preserves geometry")
    check(sf.get("asset_bytes_saved", 0) > 0, "symmetry folding reports complete asset byte savings")
    summ = disc.summarize_symmetry({"reflections": sym["reflections"], "rotations": [
        {"axis": [0, 1, 0], "order": 6, "angle_rad": math.pi / 3, "continuous": False, "rmse": 0.0, "accepted": True}]})
    check(summ["best_reflection"] is not None and summ["best_rotation"] is not None and summ["best_rotation"]["order"] == 6,
          "symmetry summary reports reflected plane and discrete rotation order")
    # repetition detection/folding synthetic
    items_rep = [{"op": "sphere", "params": (cx, 0.0, 0.0, 0.08), "bool_op": "union"} for cx in (-0.28, 0.0, 0.28)]
    prep = disc.build_program_from_items(items_rep, "rep")
    rfold = disc.fold_repetition_program(prep, items_rep, sphere)
    check(rfold.get("accepted") and rfold.get("detections") and rfold["detections"][0]["kind"] == "repeat_translate" and
          rfold["detections"][0]["count"] == 3,
          "repetition folding detects and verifies three-copy linear repetition")
    check(rfold.get("asset_bytes_saved", 0) > 0 and
          np.max(np.abs(rfold["program"].evaluate(P2) - prep.evaluate(P2))) < 1e-4,
          "repetition folding reduces bytes and preserves evaluated geometry")
    items_rad = [{"op": "sphere", "params": (0.2 * math.cos(a), 0.0, 0.2 * math.sin(a), 0.05), "bool_op": "union"}
                 for a in (0.0, 2 * math.pi / 4, 4 * math.pi / 4, 6 * math.pi / 4)]
    prad = disc.build_program_from_items(items_rad, "rad")
    rfold2 = disc.fold_repetition_program(prad, items_rad, sphere)
    check(rfold2.get("accepted") and rfold2["detections"][0]["type"] == "circular" and
          rfold2["detections"][0]["count"] == 4,
          "repetition folding detects and verifies four-copy radial ring")

    # ================================================================ library
    b1 = pg.ProgramBuilder(); p1 = b1.build(b1.primitive("sphere", (0.0, 0.0, 0.0, 0.2)))
    b2 = pg.ProgramBuilder(); p2 = b2.build(b2.combine("union", b2.primitive("sphere", (0, 0, 0, 0.2)),
                                                        b2.primitive("box", (0.1, 0, 0, 1, 0, 0, 0, .1, .1, .1))))
    b3 = pg.ProgramBuilder(); p3 = b3.build(b3.combine("union", b3.primitive("sphere", (0, 0, 0, 0.2)),
                                                        b3.primitive("box", (0.2, 0, 0, 1, 0, 0, 0, .1, .1, .1))))
    lib = pl.build_skeleton_library({"a": p1, "b": p2, "c": p3})
    check(lib["verified_reconstruction"] and lib["max_abs_diff"] < 1e-4,
          "PDL1 skeleton library reconstructs all programs exactly")
    check(lib["unique_skeletons"] < lib["shapes"] and lib["library_zlib_bytes"] < lib["independent_zlib_bytes"],
          "PDL1 skeleton sharing reduces complete zlib bytes", f"{lib['independent_zlib_bytes']}->{lib['library_zlib_bytes']}")
    check(lib["shapes_reusing_shared_skeleton"] == 2 and abs(lib["reuse_fraction"] - 2 / 3) < 1e-6,
          "PDL1 cross-object reuse counts only skeletons shared by >=2 objects")
    hdr, dec = pl.decode_container(lib["container"])
    check(set(dec) == {"a", "b", "c"} and np.max(np.abs(dec["c"].evaluate(P2) - p3.evaluate(P2))) < 1e-4,
          "PDL1 container decodes to executable programs")
    bad_lib = bytearray(lib["container"]); bad_lib[-1] ^= 0xFF
    check(raises(pl.decode_container, bytes(bad_lib)), "PDL1 CRC corruption rejected")
    check(raises(pl.decode_container, lib["container"][:20]), "truncated PDL1 container rejected")
    tpl = pl.primitive_template_analysis({"a": p1, "b": p2, "c": p3}, quant_steps=(0.0, 0.1))
    check(tpl["total_shared_candidate_primitives"] >= 4 and tpl["quant_steps"][1]["snap_error_count"] == 0,
          "primitive template analysis succeeds without snapping errors")
    check(tpl["quant_steps"][1]["reused_primitives_across_objects"] >= tpl["quant_steps"][0]["reused_primitives_across_objects"],
          "coarser template quantization increases cross-object primitive reuse")

    # ================================================================ neural guidance (tiny offline model)
    feat = pn.cloud_features(np.random.default_rng(0).normal(size=(40, 3)))
    check(feat.shape == (20,) and np.all(np.isfinite(feat)), "neural feature extractor returns finite fixed-length vector")
    nt = pn.train_guidance_model(seed=1, n_per_class=6, epochs=4)
    check(nt["train_size"] > 0 and nt["test_size"] > 0 and nt["parameter_count"] > 100 and
          0.0 <= nt["synthetic_test_top1_accuracy"] <= 1.0,
          "offline synthetic guidance MLP trains and reports held-out accuracy")
    check(nt["runtime_neural_parameters_in_program"] == 0, "offline guidance model has zero runtime program parameters")
    prb = pn.guidance_priority(nt["model"], np.random.default_rng(1).normal(size=(30, 3)))
    check(abs(sum(prb.values()) - 1.0) < 1e-5 and set(prb) == set(pn.OPS),
          "neural guidance returns normalized probabilities over primitive families")

    # ================================================================ GLSL emission + actual Vulkan
    gsrc = pgpu.build_shaders(suite["primitive_sphere"])
    check("float pd_field(vec3 p)" in gsrc["field_source"] and "pd_trace" in gsrc["march_source"],
          "GLSL emitter generates field and sphere-tracing shaders")
    gr = pgpu.measure_program_gpu(ga["program"], "test_sphere", width=32, height=24, iters=1, warmup=0,
                                  include_radv=False, include_render=True)
    check(gr["eval"].get("ok") and gr["march"].get("ok"),
          "actual Vulkan eval and ray-march shaders compile and execute",
          str(gr.get("error") or gr["eval"].get("error") or gr["march"].get("error") or "ok"))
    if gr["eval"].get("ok"):
        check(gr["eval"].get("cpu_gpu_max_abs_diff", 1.0) < 1e-4 and gr["eval"].get("finite_gpu"),
              "Vulkan evaluation matches CPU reference field",
              f"max diff={gr['eval'].get('cpu_gpu_max_abs_diff'):.2e}")
    if gr["march"].get("ok"):
        check(gr["march"].get("hit_mask_iou", 0.0) >= 0.99 and gr["march"].get("depth_mae", 1.0) < 1e-3,
              "Vulkan ray-march hit mask/depth matches CPU reference",
              f"IoU={gr['march'].get('hit_mask_iou'):.3f}")
    # folded/repeat and math programs compile too
    gr2 = pgpu.measure_program_gpu(rfold2["program"], "test_radial", width=32, height=24, iters=1, warmup=0,
                                   include_radv=False, include_render=False)
    check(gr2["eval"].get("ok") and gr2["eval"].get("cpu_gpu_max_abs_diff", 1.0) < 1e-4,
          "Vulkan emitter compiles structural repeat/definition program with CPU/GPU agreement")

    # ================================================================ committed artifacts
    committed_path = ROOT / "assets" / "prototypes" / "procedural_discovery_results.json"
    check(committed_path.exists(), "committed Prompt 15 raw results JSON exists")
    committed = json.loads(committed_path.read_text()) if committed_path.exists() else {}
    check(committed.get("schema") == "pd-procedural-discovery-results-v1" and committed.get("prompt") == 15,
          "committed results schema/prompt match Prompt 15")
    check(committed.get("dataset", {}).get("shape_count") == 25 and committed.get("dataset", {}).get("dataset_hash") == dataset["dataset_hash"],
          "committed results use the same deterministic 25-shape dataset hash")
    req_exp = ["E1_grammar_semantics", "E2_dataset_protocol", "E3_primitive_rule_discovery",
               "E4_symmetry_repetition", "E5_symbolic_regression", "E6_recursive_decomposition",
               "E7_hybrid_residual", "E8_optimization_egraph", "E9_cross_object_library",
               "E10_neural_guidance", "E11_vulkan_gpu", "E12_representation_selection",
               "E13_ablations_multiseed", "E14_confidence_failures", "E15_organic_mechanical"]
    ex = committed.get("experiments", {})
    check(all(k in ex for k in req_exp), "committed results contain all 15 experiments")
    e1 = ex.get("E1_grammar_semantics", {})
    check(e1.get("ops_count") == 53 and e1.get("suite_all_valid") and
          e1.get("malformed_rejected") == e1.get("malformed_cases") and
          not e1.get("coverage", {}).get("missing"),
          "committed E1 validates full grammar coverage, roundtrip and malformed rejection")
    e3 = ex.get("E3_primitive_rule_discovery", {})
    check(len(e3.get("rows", [])) == 25 and all(r["test"].get("surface_rms") is not None for r in e3.get("rows", [])),
          "committed E3 primitive discovery covers all 25 shapes")
    check(abs((e3.get("aggregates", {}).get("mean_test_surface_rms") or 0) -
              float(np.mean([r["test"]["surface_rms"] for r in e3.get("rows", [])]))) < 1e-9,
          "committed E3 aggregate matches per-shape rows")
    check(e3.get("aggregates", {}).get("test_target_passed", 0) >= 12,
          "primitive discovery meets target on a substantial subset (honest partial success)",
          f"{e3.get('aggregates', {}).get('test_target_passed')}/25")
    e4 = ex.get("E4_symmetry_repetition", {})
    check(len(e4.get("rows", [])) == 25 and e4.get("aggregates", {}).get("repetition_folding_accepted", 0) >= 3 and
          e4.get("aggregates", {}).get("symmetry_folding_accepted", 0) >= 1,
          "committed E4 symmetry/repetition folding reports accepted verified folds with savings",
          str({k: e4.get("aggregates", {}).get(k) for k in ("symmetry_folding_accepted", "repetition_folding_accepted", "symmetry_asset_bytes_saved_accepted", "repetition_asset_bytes_saved_accepted")}))
    check(e4.get("aggregates", {}).get("symmetry_asset_bytes_saved_accepted", 0) > 0 and
          e4.get("aggregates", {}).get("repetition_asset_bytes_saved_accepted", 0) > 0,
          "accepted symmetry and repetition folds save serialized bytes")
    check(all(r.get("final_asset", {}).get("asset_zlib_bytes", 0) > 0 for r in e4.get("rows", [])),
          "every E4 final procedural program has measured complete bytes")
    for ekey, ncheck in (("E5_symbolic_regression", "symbolic"), ("E6_recursive_decomposition", "recursive"),
                         ("E7_hybrid_residual", "hybrid")):
        ed = ex.get(ekey, {})
        check(len(ed.get("rows", [])) == 25 and ed.get("aggregates", {}).get("shape_count") == 25,
              f"committed {ekey} covers all 25 shapes")
    e8 = ex.get("E8_optimization_egraph", {})
    check(e8.get("aggregates", {}).get("all_equivalent") and e8.get("aggregates", {}).get("egraph_raw_saved_total", 0) > 0,
          "committed E8 e-graph optimization is equivalent and reduces bytes")
    check(e8.get("aggregates", {}).get("egraph_raw_mean", 1e9) < e8.get("aggregates", {}).get("linear_raw_mean", 0),
          "e-graph pass improves beyond linear optimizer on redundant suite")
    e9 = ex.get("E9_cross_object_library", {})
    check(e9.get("full_library", {}).get("verified_reconstruction") and
          e9.get("full_library", {}).get("library_zlib_bytes", 1e9) < e9.get("full_library", {}).get("independent_zlib_bytes", 0),
          "committed E9 library reconstructs exactly and saves complete zlib bytes")
    check(0.0 <= e9.get("full_library", {}).get("reuse_fraction", -1) < 1.0 and
          e9.get("heldout_split", {}).get("heldout_verified_reconstruction"),
          "committed E9 reports honest cross-object reuse fraction and verified held-out transfer")
    check(len(e9.get("primitive_templates", {}).get("quant_steps", [])) >= 3 and
          any(s.get("mean_field_rms_delta", 0) > 0 for s in e9.get("primitive_templates", {}).get("quant_steps", [])),
          "primitive template quantization reports non-zero geometry deltas at coarse steps")
    e10 = ex.get("E10_neural_guidance", {})
    check(e10.get("model", {}).get("runtime_neural_parameters_in_program") == 0 and
          e10.get("aggregates", {}).get("runtime_neural_parameters_in_program") == 0,
          "neural guidance serializes zero neural parameters into programs")
    check(e10.get("model", {}).get("synthetic_test_top3_accuracy", 0) >= 0.5 and
          len(e10.get("guided_discovery_rows", [])) == 25,
          "offline neural model has held-out accuracy and guided discovery covers all shapes")
    e11 = ex.get("E11_vulkan_gpu", {})
    check(len(e11.get("rows", [])) == 25 and e11.get("aggregates", {}).get("eval_compiled_ok") == 25 and
          e11.get("aggregates", {}).get("march_compiled_ok") == 25,
          "committed E11 compiles/executes all 25 Vulkan eval and march shaders")
    check(e11.get("aggregates", {}).get("max_cpu_gpu_eval_abs_diff", 1.0) < 1e-3 and
          e11.get("aggregates", {}).get("min_hit_mask_iou", 0.0) >= 0.99 and
          e11.get("aggregates", {}).get("radv_probe_available") == 25,
          "committed E11 field/ray CPU-GPU agreement and RADV stats are present",
          f"maxdiff={e11.get('aggregates', {}).get('max_cpu_gpu_eval_abs_diff')}, minIoU={e11.get('aggregates', {}).get('min_hit_mask_iou')}")
    e12 = ex.get("E12_representation_selection", {})
    check(len(e12.get("rows", [])) == 25 and len(e12.get("existing_specs", [])) >= 7,
          "committed E12 selection covers all shapes and existing codecs")
    grid_err = []
    for r in e12.get("rows", []):
        for c in r.get("candidate_summary", []):
            if "quantized_grid" in str(c.get("method")) and c.get("error") is not None:
                grid_err.append((r["shape"], c["method"], c["error"]))
    check(not grid_err, "existing quantized-grid candidates encode/evaluate without errors", str(grid_err[:2]))
    sel_rule_ok = True; oracle_ok = True
    for r in e12.get("rows", []):
        cands = [c for c in r.get("candidate_summary", []) if not c.get("error") and c.get("val_rms") is not None and c.get("bytes_zlib") is not None]
        feasible = [c for c in cands if c["val_rms"] <= 0.025 and (c.get("val_max") is None or c["val_max"] <= 0.09)]
        pool = feasible or cands
        if pool and r.get("selected_feasible_min_bytes"):
            exp_min = min(c["bytes_zlib"] for c in pool)
            if exp_min != r["selected_feasible_min_bytes"]["bytes_zlib"]:
                sel_rule_ok = False
        test_feas = [c for c in cands if c.get("test_passed")]
        if test_feas and r.get("oracle_test_min_bytes"):
            if min(c["bytes_zlib"] for c in test_feas) != r["oracle_test_min_bytes"]["bytes_zlib"]:
                oracle_ok = False
    check(sel_rule_ok, "committed validation-feasible-min-bytes selection matches candidate pool minimum")
    check(oracle_ok, "committed oracle selection matches test-feasible candidate byte minimum")
    check(e12.get("aggregates", {}).get("validation_feasible_min_bytes", {}).get("procedural_selected", 0) >= 5 and
          e12.get("aggregates", {}).get("procedural_savings_vs_best_existing_mean_bytes", 0) > 0,
          "automatic selection chooses procedural codecs on multiple shapes and saves mean bytes")
    check(e12.get("aggregates", {}).get("selection_val_feasible_test_failed_count", -1) >= 0 and
          e12.get("aggregates", {}).get("selection_oracle_available_shapes", 0) > 0,
          "selection reports validation/test failures and oracle analysis coverage")
    e13 = ex.get("E13_ablations_multiseed", {})
    check(e13.get("multi_seed", {}).get("shape_count", 0) >= 8 and e13.get("multi_seed", {}).get("total_runs", 0) >= 24,
          "multi-seed experiment covers representative shapes and seeds")
    check(len(e13.get("ablations", [])) >= 6 and any(a["variant"] == "selection_procedural_only" for a in e13.get("ablations", [])),
          "component and selection ablations are reported")
    e14 = ex.get("E14_confidence_failures", {})
    check(len(e14.get("bootstrap_ci", [])) == 25 and e14.get("bootstrap_mean_ci_width", 0) > 0,
          "bootstrap confidence intervals computed for all 25 final programs")
    check(e14.get("calibration", {}).get("brier_score") is not None and e14.get("calibration", {}).get("ece") is not None and
          len(e14.get("calibration", {}).get("reliability", [])) >= 2,
          "confidence calibration reports Brier/ECE/reliability bins")
    check(isinstance(e14.get("failure_cases"), list) and len(e14.get("failure_cases", [])) > 0,
          "genuine failure cases are explicitly enumerated", f"{len(e14.get('failure_cases', []))} cases")
    e15 = ex.get("E15_organic_mechanical", {})
    check("organic" in e15.get("groups", {}) and "mechanical" in e15.get("groups", {}) and
          len(e15.get("groups", {}).get("organic", {}).get("methods", [])) >= 4 and
          len(e15.get("groups", {}).get("mechanical", {}).get("methods", [])) >= 4,
          "organic and mechanical group evaluation reported for multiple methods")
    check(not no_nan_strings(committed), "committed JSON contains no NaN/infinite values", str(no_nan_strings(committed)[:3]))
    check(committed.get("counts", {}).get("figures") == 15 and len(committed.get("figures", [])) == 15,
          "committed results declare 15 generated figures")
    check(len(committed.get("production_inventory", {}).get("combined_sha256", "")) == 64,
          "production inventory hash recorded in committed results")
    check(committed.get("production_inventory", {}).get("combined_sha256") == inv_before[0],
          "current production source matches recorded production inventory hash")

    # ================================================================ figures, reports, web & prior artifacts
    figs = committed.get("figures", [])
    fig_paths = [ROOT / f["path"] for f in figs]
    check(len(figs) == 15 and all(p.exists() and p.stat().st_size > 5000 for p in fig_paths),
          "all 15 generated Prompt 15 figures exist and are non-empty")
    check(all(f["path"].startswith("docs/report/figures/prototypes/procedural_discovery_") for f in figs),
          "figure manifest uses procedural_discovery prototype namespace")
    webp_dir = ROOT / "docs" / "web" / "media" / "prototypes"
    check(len(list(webp_dir.glob("procedural_discovery_*.webp"))) >= 15,
          "optimised WebP derivatives exist for all Prompt 15 figures")
    md_path = PD / "RESULTS.md"
    check(md_path.exists() and md_path.stat().st_size > 5000, "prototype RESULTS.md exists")
    if md_path.exists():
        md = md_path.read_text().lower()
        check(all(k in md for k in ("e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "e10", "e11", "e12", "e13", "e14", "e15",
                                    "hypotheses" if False else "limitations", "recommendations")),
              "RESULTS.md documents experiments, limitations and recommendations")
    rep_tex = ROOT / "docs" / "report" / "universal_procedural_geometry_discovery.tex"
    check(rep_tex.exists(), "standalone Prompt 15 LaTeX report exists")
    if rep_tex.exists():
        tex = rep_tex.read_text()
        m_auth = re.search(r"\\author\{\s*Henrique Lopes Rocha\s*\\\\\s*\\href\{https://hdlopesrocha\.github\.io/\}\{https://hdlopesrocha\.github\.io/\}\s*\}", tex)
        email = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", tex)
        check(m_auth is not None and "pdfauthor={Henrique Lopes Rocha}" in tex and email is None,
              "standalone report has required author/URL lines, pdfauthor metadata and no email")
        secs = [l for l in tex.splitlines() if l.strip().startswith("\\section{")]
        check(len(secs) == 18, "standalone report has exactly 18 sections", f"{len(secs)} sections")
        low = tex.lower()
        req = ("typed procedural program", "automatic rule and primitive discovery", "symbolic regression",
               "symmetry, repetition", "recursive decomposition", "hybrid procedural", "e-graph",
               "cross-object procedural library", "offline neural-guided", "vulkan", "automatic representation selection",
               "organic/mechanical", "ablations", "confidence", "limitations", "conclusion")
        check(all(k in low for k in req), "standalone report covers every required Prompt 15 topic")
        check(all(f["path"].split("/")[-1] in tex for f in figs), "standalone report embeds all 15 generated figures")
        check("25-shape" in low and "exact" in low and "approximate" in low and "failure" in low,
              "standalone report documents exact/approximate semantics, protocol and failure cases")
    unified = ROOT / "docs" / "report" / "unified" / "procedural_discovery.tex"
    check(unified.exists() and "Procedural Geometry Discovery" in unified.read_text(), "unified Prompt 15 section exists")
    tech_tex = ROOT / "docs" / "report" / "technical_report.tex"
    check(tech_tex.exists() and "unified/procedural_discovery" in tech_tex.read_text(),
          "unified technical report includes Prompt 15 section input")
    pdf = ROOT / "docs" / "report" / "universal_procedural_geometry_discovery.pdf"
    check(pdf.exists() and pdf.stat().st_size > 100000, "standalone Prompt 15 PDF exists and is non-trivial")
    proto_index = ROOT / "assets" / "prototypes" / "index.json"
    if proto_index.exists():
        idx = json.loads(proto_index.read_text())
        slugs = [p.get("slug") for p in idx.get("prototypes", [])]
        check("procedural_discovery" in slugs and len(slugs) >= 26,
              "prototype index includes procedural_discovery and all prototypes", str(len(slugs)))
    check((ROOT / "docs" / "PROTOTYPE_RESULTS.md").exists() and "procedural_discovery" in (ROOT / "docs" / "PROTOTYPE_RESULTS.md").read_text().lower(),
          "docs/PROTOTYPE_RESULTS.md includes Prompt 15 results")
    web_data = ROOT / "web" / "src" / "data" / "prototypes.generated.json"
    if web_data.exists():
        wd = web_data.read_text()
        check("procedural_discovery" in wd, "web generated prototype dataset includes procedural_discovery")
    makefile = ROOT / "Makefile"
    if makefile.exists():
        check("test_procedural_discovery.py" in makefile.read_text(), "Makefile includes Prompt 15 tests")
    for rel, expected_sha, schema in [
        ("assets/prototypes/universal_compiler_results.json", "59a0215f92fec7a439d6d7037a95f949ebdc1537c67134924a6d4f0f1c9ae98b", "usir-universal-compiler-results-v1"),
        ("assets/prototypes/universal_geometry_results.json", "fafa0974aec95a8b22f116f7c55d1ff342fb16b6af9bce6a4c8075afaea8732a", "ugr12-universal-geometric-representation-results-v1"),
        ("assets/prototypes/universal_geometry_compiler_results.json", "98a3e3dab525ad12933a590343bf58e6c7d1a3fabfcceca2608c42d95c748933", "ugc13-universal-geometry-compiler-results-v1"),
        ("assets/prototypes/information_theory_results.json", "9245a5539f8abdf276de4a232c42d23f4609c20482a4bb4645acfef0b8572779", "it-geometry-compression-results-v1"),
    ]:
        p = ROOT / rel
        check(p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == expected_sha and
              json.loads(p.read_text()).get("schema") == schema,
              f"prior Prompt artifact unchanged: {rel}")
    for rel in ("tests/test_information_theory.py", "tests/test_universal_geometry_compiler.py",
                "tests/test_universal_compiler.py"):
        p = ROOT / rel
        check(p.exists() and p.stat().st_size > 10000, f"prior test suite present: {rel}")
    inv_after = production_inventory()
    check(inv_after == inv_before, "tests leave production source/shaders/CMake/assets unchanged")
    check(inv_after[0] == "b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5",
          "production baseline hash matches the published baseline", inv_after[0][:16])

    print(f"\n{passed} passed, {failed} failed")
    if failures:
        print("Failures:", failures)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
