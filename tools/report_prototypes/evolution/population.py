#!/usr/bin/env python3
"""Population initialization from diverse structural proposal sources.

Sources: primitive fits, random valid grammar programs, codec-derived
candidates, MESP/GLDCL-style compact compositions, symbol-dictionary-style
repeated/template programs, residual-derived candidates, symmetry/repetition
hypotheses, neural-generated structural proposals, multi-resolution seeded
programs and hybrid combinations.  Candidate deduplication uses structural
hashes; all children are validated before entering the population.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STRUCT = ROOT / "tools" / "report_prototypes" / "structure"
MULTI = ROOT / "tools" / "report_prototypes" / "multiresolution"
for p in (HERE, STRUCT, MULTI):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import candidate as cand
import genome as gm
import structural_mutations as sm
import numerical_mutations as nm
import primitive_discovery as pd
import sdf_grammar as sg

_STRUCTURAL_BASE_CACHE: Dict[str, Any] = {}
DEFAULT_SOURCES = [
    "primitive_based", "codec_derived", "mesp_style", "gldcl_style",
    "symbol_dictionary", "residual_derived", "symmetry_repetition",
    "neural_generated", "hybrid", "random_grammar",
]


def structural_base_ast(shape, data):
    """Reuse Prompt 07's deterministic discovered ellipsoid component union as
    an existing codec-derived symbolic initialization candidate."""
    if shape.name in _STRUCTURAL_BASE_CACHE:
        return _STRUCTURAL_BASE_CACHE[shape.name]
    try:
        import multiresolution_optimizer as mo
        base = mo.discover_structural_primitives(shape, data, max_parts=5, optimize=False)
        asts = []
        for pr in base.get("primitives", []):
            c = pr["center"]; r = pr["radii"]; q = pr.get("quat") or (0, 0, 0, 1)
            qs = (q[3], q[0], q[1], q[2]) if len(q) == 4 else (1, 0, 0, 0)
            try:
                asts.append(cand.prim("ellipsoid", (*c, *qs, *r)))
            except Exception:
                pass
        if asts:
            tree = asts[0]
            for a in asts[1:]:
                tree = cand.combine("union", tree, a, 0.0)
            _STRUCTURAL_BASE_CACHE[shape.name] = tree
            return tree
    except Exception:
        pass
    _STRUCTURAL_BASE_CACHE[shape.name] = None
    return None


def _primitive_fits(shape, data, rng):
    P = data["surface_train"]; N = data["normals_train"]
    n = min(128, len(P))
    idx = rng.choice(len(P), size=n, replace=False)
    Ps, Ns = P[idx], N[idx]
    probe_n = min(72, len(P))
    Pprobe = P[rng.choice(len(P), size=probe_n, replace=False)]
    fits = []
    for op in gm.FAMILIES:
        try:
            prm = pd.initial_fit(op, Ps, Ns)
            if prm is None:
                continue
            ast = cand.prim(op, prm)
            g = cand.Genome(ast, 16)
            if not g.validate().get("valid"):
                continue
            prog = g.compile()
            vals = prog.eval(Pprobe)
            if not np.all(np.isfinite(vals)):
                continue
            proxy = float(np.sqrt(np.mean(vals ** 2)))
            fits.append((proxy, ast, op))
        except Exception:
            continue
    fits.sort(key=lambda x: (x[0], x[2]))
    if not fits:
        ast = gm.random_primitive(rng, "sphere", scale=0.35)
        fits = [(1.0, ast, "sphere")]
    return fits


def _wrap_valid(source: str, genome: cand.Genome, out: List[Tuple[str, cand.Genome]],
                seen: set) -> bool:
    try:
        if cand.ast_node_count(genome.tree) > cand.MAX_AST_NODES:
            return False
        v = genome.validate()
        if not v.get("valid"):
            return False
        h = genome.structural_hash()
        if h in seen:
            return False
        seen.add(h); out.append((source, genome))
        return True
    except Exception:
        return False


def _source_generators(shape, data, rng, context, fits):
    geom = context.get("geometry_features")
    model = context.get("neural_model")
    best_proxy, best_ast, best_op = fits[0]
    second = fits[1] if len(fits) > 1 else fits[0]
    best_prim_g = cand.Genome(best_ast, 16)
    best_prog = best_prim_g.compile()

    def gen_primitive_based():
        yield best_prim_g
        yield cand.Genome(second[1], 16)
        try:
            bop = "smooth_union" if rng.random() < 0.6 else "union"
            yield cand.Genome(cand.combine(bop, best_ast, second[1], 0.035), 16)
        except Exception:
            pass
        try:
            yield cand.Genome(cand.xform("mirror_x", best_ast), 16)
        except Exception:
            pass

    def gen_codec_derived():
        base_ast = structural_base_ast(shape, data)
        if base_ast is not None:
            yield cand.Genome(base_ast, 16)
        yield cand.Genome(best_ast, 16)
        if base_ast is not None:
            try:
                yield cand.Genome(cand.combine("smooth_union", base_ast, best_ast, 0.02), 16)
            except Exception:
                pass
        # generic hollow/shell subtraction candidate (outer/inner centered fit)
        try:
            P = data["surface_train"]
            mu = P.mean(axis=0)
            rmax = float(np.percentile(np.linalg.norm(P - mu, axis=1), 96))
            outer = cand.prim("sphere", (*mu, max(0.05, rmax)))
            inner = cand.prim("sphere", (*mu, max(0.03, rmax * 0.70)))
            yield cand.Genome(cand.combine("subtract", outer, inner, 0.0), 16)
        except Exception:
            pass
        try:
            coef = gm.fit_global_residual(best_prog, shape, data, blend=0.12, n_points=140)
            if coef is not None:
                yield cand.Genome(cand.residual(best_ast, (0, 0, 0), (0.68, 0.68, 0.68), 0.12, coef), 16)
        except Exception:
            pass
        # quantized rounded-box codec-style candidate
        for prx, ast, op in fits:
            if op in ("rounded_box", "ellipsoid", "capsule", "box"):
                yield cand.Genome(ast, 16)
                break

    def gen_mesp_style():
        yield cand.Genome(best_ast, 32)
        try:
            yield cand.Genome(cand.combine("union", best_ast, second[1], 0.0), 32)
        except Exception:
            pass
        for prx, ast, op in fits[:4]:
            yield cand.Genome(ast, 16)

    def gen_gldcl_style():
        for prx, ast, op in fits:
            if op == "rounded_box":
                try:
                    yield cand.Genome(cand.xform("rotate", ast, (1.0, 0, 0, 0)), 32)
                    yield cand.Genome(cand.xform("scale_uniform", ast, (1.05,)), 16)
                except Exception:
                    pass
                break
        try:
            a1 = fits[0][1]
            a2 = fits[min(3, len(fits) - 1)][1]
            yield cand.Genome(cand.combine("smooth_union", a1, a2, 0.05), 16)
        except Exception:
            pass

    def gen_symbol_dictionary():
        try:
            p = cand.prim("sphere", (*np.mean(data["surface_train"], axis=0), 0.2))
            body = ("prim", "sphere", (("param", 0), ("param", 1), ("param", 2), ("param", 3)))
            args = tuple(float(v) for v in p[2])
            tpl = cand.template(body, args)
            yield cand.Genome(tpl, 16)
            yield cand.Genome(cand.combine("smooth_union", best_ast, tpl, 0.03), 16)
        except Exception:
            pass
        try:
            P = data["surface_train"]
            span = np.maximum(np.ptp(P, axis=0), 0.05)
            ax = int(np.argmax(span))
            per = np.zeros(3); per[ax] = float(span[ax] * 0.4)
            yield cand.Genome(cand.xform("repeat_translate", best_ast, per), 16)
        except Exception:
            pass
        try:
            yield cand.Genome(cand.xform("repeat_radial", best_ast, (3.0,)), 16)
        except Exception:
            pass

    def gen_residual_derived():
        base_ast = structural_base_ast(shape, data)
        if base_ast is not None:
            try:
                gb = cand.Genome(base_ast, 16)
                coef = gm.fit_global_residual(gb.compile(), shape, data, blend=0.12, n_points=180)
                if coef is not None:
                    yield cand.Genome(cand.residual(base_ast, (0, 0, 0), (0.68, 0.68, 0.68), 0.12, coef), 16)
            except Exception:
                pass
            try:
                gb = cand.Genome(base_ast, 16)
                pb = gb.compile()
                focus = gm.high_error_indices(pb, shape, data, fraction=0.25)
                P = data["field_train_P"][focus]
                c, h = gm.error_point_bounds(P, 0.85)
                coef = gm.fit_local_residual(pb, shape, data, c, h, 0.15, focus, ridge=1e-4)
                if coef is not None:
                    yield cand.Genome(cand.residual(base_ast, c, h, 0.15, coef), 16)
            except Exception:
                pass
        try:
            zero = cand.const(0.0)
            coef = gm.fit_local_residual(cand.Genome(zero).compile(), shape, data,
                                         (0, 0, 0), (0.68, 0.68, 0.68), 0.12,
                                         np.linspace(0, len(data["field_train_P"]) - 1, 140).astype(int), ridge=1e-4)
            if coef is not None:
                yield cand.Genome(cand.residual(zero, (0, 0, 0), (0.68, 0.68, 0.68), 0.12, coef), 16)
        except Exception:
            pass
        try:
            coef = gm.fit_global_residual(best_prog, shape, data, blend=0.12, n_points=160)
            if coef is not None:
                yield cand.Genome(cand.residual(best_ast, (0, 0, 0), (0.68, 0.68, 0.68), 0.12, coef), 16)
        except Exception:
            pass
        try:
            focus = gm.high_error_indices(best_prog, shape, data, fraction=0.25)
            P = data["field_train_P"][focus]
            c, h = gm.error_point_bounds(P, 0.85)
            coef = gm.fit_local_residual(best_prog, shape, data, c, h, 0.15, focus, ridge=1e-4)
            if coef is not None:
                yield cand.Genome(cand.residual(best_ast, c, h, 0.15, coef), 16)
        except Exception:
            pass

    def gen_symmetry_repetition():
        try:
            P = data["surface_train"]
            cov = np.cov(P.T)
            vals, vecs = np.linalg.eigh(cov)
            n = vecs[:, int(np.argmax(vals))]
            # canonicalise sign
            k = int(np.argmax(np.abs(n)))
            if n[k] < 0: n = -n
            yield cand.Genome(cand.xform("symmetry_fold", best_ast, (*n, 0.0)), 16)
        except Exception:
            pass
        try:
            yield cand.Genome(cand.xform("mirror_x", best_ast), 16)
        except Exception:
            pass
        try:
            yield cand.Genome(cand.xform("repeat_radial", best_ast, (4.0,)), 16)
        except Exception:
            pass
        try:
            P = data["surface_train"]
            span = np.maximum(np.ptp(P, axis=0), 0.05)
            per = np.array([float(span[0] * 0.35), 0.0, 0.0])
            yield cand.Genome(cand.xform("repeat_translate", best_ast, per), 16)
        except Exception:
            pass

    def gen_neural_generated():
        fams = []
        if model is not None and geom is not None:
            for _ in range(2):
                try:
                    fams.append(model.propose_primitive_family(geom, rng))
                except Exception:
                    pass
        if not fams:
            fams = [gm.FAMILIES[int(rng.integers(0, len(gm.FAMILIES) - 1))]]
        P = data["surface_train"]; N = data["normals_train"]
        n = min(110, len(P)); idx = rng.choice(len(P), size=n, replace=False)
        asts = []
        for fam in fams:
            p = gm.fit_primitive(fam, P[idx], N[idx], rng, fallback_center=np.mean(P, axis=0), scale=0.35)
            if p is not None:
                asts.append(p)
                yield cand.Genome(p, 16)
        if len(asts) >= 2:
            try:
                yield cand.Genome(cand.combine("smooth_union", asts[0], asts[1], 0.03), 16)
            except Exception:
                pass

    def gen_multires_derived():
        base_ast = structural_base_ast(shape, data)
        if base_ast is not None:
            try:
                gb = cand.Genome(base_ast, 16)
                pb = gb.compile()
                coef = gm.fit_global_residual(pb, shape, data, blend=0.12, n_points=170)
                if coef is not None:
                    yield cand.Genome(cand.residual(base_ast, (0, 0, 0), (0.68, 0.68, 0.68), 0.12, coef), 16)
                focus = gm.high_error_indices(pb, shape, data, fraction=0.28)
                P = data["field_train_P"][focus]
                c, h = gm.error_point_bounds(P, 0.85)
                h = np.clip(h, 0.10, 0.68)
                coef2 = gm.fit_local_residual(pb, shape, data, c, h, 0.15, focus, ridge=1e-4)
                if coef2 is not None:
                    yield cand.Genome(cand.residual(base_ast, c, h, 0.15, coef2), 16)
            except Exception:
                pass
        try:
            coef = gm.fit_global_residual(best_prog, shape, data, blend=0.12, n_points=160)
            if coef is not None:
                yield cand.Genome(cand.residual(best_ast, (0, 0, 0), (0.68, 0.68, 0.68), 0.12, coef), 16)
        except Exception:
            pass
        try:
            focus = gm.high_error_indices(best_prog, shape, data, fraction=0.30)
            P = data["field_train_P"][focus]
            c, h = gm.error_point_bounds(P, 0.85)
            h = np.clip(h, 0.10, 0.68)
            coef = gm.fit_local_residual(best_prog, shape, data, c, h, 0.15, focus, ridge=1e-4)
            if coef is not None:
                yield cand.Genome(cand.residual(best_ast, c, h, 0.15, coef), 16)
                # second localized residual on residual error
                g1 = cand.Genome(cand.residual(best_ast, c, h, 0.15, coef), 16)
                p1 = g1.compile()
                focus2 = gm.high_error_indices(p1, shape, data, fraction=0.22)
                c2, h2 = gm.error_point_bounds(data["field_train_P"][focus2], 0.8)
                coef2 = gm.fit_local_residual(p1, shape, data, c2, np.clip(h2, 0.08, 0.68), 0.16, focus2, ridge=1e-4)
                if coef2 is not None:
                    yield cand.Genome(cand.combine("add", g1.tree,
                                                   cand.residual(cand.const(0.0), c2, np.clip(h2, 0.08, 0.68), 0.16, coef2), 0.0), 16)
        except Exception:
            pass

    def gen_hybrid():
        try:
            yield cand.Genome(cand.combine("smooth_union", best_ast, second[1], 0.04), 16)
        except Exception:
            pass
        try:
            yield cand.Genome(cand.combine("union", best_ast, fits[min(2, len(fits) - 1)][1], 0.0), 16)
        except Exception:
            pass
        try:
            coef = gm.fit_global_residual(best_prog, shape, data, blend=0.10, n_points=120)
            if coef is not None:
                yield cand.Genome(cand.residual(best_ast, (0, 0, 0), (0.68, 0.68, 0.68), 0.10, coef), 16)
        except Exception:
            pass

    def gen_random_grammar():
        for _ in range(8):
            try:
                yield cand.Genome(gm.sample_random_program(rng, max_prims=3, allow_transforms=True,
                                                           allow_residual=rng.random() < 0.35), 16)
            except Exception:
                continue

    return {
        "primitive_based": gen_primitive_based,
        "codec_derived": gen_codec_derived,
        "mesp_style": gen_mesp_style,
        "gldcl_style": gen_gldcl_style,
        "symbol_dictionary": gen_symbol_dictionary,
        "residual_derived": gen_residual_derived,
        "symmetry_repetition": gen_symmetry_repetition,
        "neural_generated": gen_neural_generated,
        "multires_derived": gen_multires_derived,
        "hybrid": gen_hybrid,
        "random_grammar": gen_random_grammar,
    }


def generate_initial_population(shape, data, rng: np.random.Generator, population_size: int,
                                context: Optional[Dict[str, Any]] = None) -> List[Tuple[str, cand.Genome]]:
    context = context or {}
    fits = _primitive_fits(shape, data, rng)
    gens = _source_generators(shape, data, rng, context, fits)
    transfer_candidates: List[cand.Genome] = []
    if context.get("use_transfer"):
        for seed in context.get("transfer_seeds") or []:
            g = seed.get("genome") if isinstance(seed, dict) else seed
            if g is not None:
                transfer_candidates.append(g)
    out: List[Tuple[str, cand.Genome]] = []
    seen = set()
    order = []
    if context.get("use_multires"):
        order.append("multires_derived")
    order += DEFAULT_SOURCES
    iterators = {name: gens[name]() for name in order}
    active = list(order)
    while len(out) < population_size and active:
        progressed = False
        for name in list(active):
            if len(out) >= population_size:
                break
            try:
                genome = next(iterators[name])
                if _wrap_valid(name, genome, out, seen):
                    progressed = True
            except StopIteration:
                active.remove(name)
            except Exception:
                active.remove(name)
        if not progressed and not active:
            break
    attempts = 0
    while len(out) < population_size and attempts < 64:
        attempts += 1
        try:
            g = cand.Genome(gm.sample_random_program(rng, max_prims=2, allow_transforms=True), 16)
            _wrap_valid("random_grammar", g, out, seen)
        except Exception:
            continue
    out = out[:population_size]
    # Transfer seeds are appended as additional initial candidates using the
    # same evaluation budget (fewer offspring), preserving all base seeds and
    # the RNG stream for the non-transfer sources.
    for g in transfer_candidates:
        if len(out) >= population_size + 3:
            break
        _wrap_valid("archive_transfer", g, out, seen)
    return out

def initial_population_diversity(population: Sequence[Tuple[str, cand.Genome]]) -> Dict[str, Any]:
    sources: Dict[str, int] = {}
    for s, _ in population:
        sources[s] = sources.get(s, 0) + 1
    descs = []
    hashes = set()
    for _, g in population:
        st = g.stats()
        hashes.add(g.structural_hash())
        descs.append([
            float(st.get("primitives", 0)), float(st.get("combines", 0)),
            float(st.get("transforms", 0)), float(st.get("residuals", 0)),
            float(st.get("definitions", 0)), float(st.get("flat_nodes", 0)),
        ])
    if len(descs) >= 2:
        arr = np.asarray(descs, dtype=np.float64)
        dists = []
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                dists.append(float(np.linalg.norm(arr[i] - arr[j]) / math.sqrt(arr.shape[1])))
        sd = float(np.mean(dists))
    else:
        sd = 0.0
    return {
        "population_size": len(population),
        "unique_structures": len(hashes),
        "unique_ratio": len(hashes) / max(len(population), 1),
        "source_counts": dict(sorted(sources.items())),
        "structural_diversity": sd,
    }
