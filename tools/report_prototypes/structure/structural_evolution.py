#!/usr/bin/env python3
"""Bounded evolutionary structural program search (Prompt 06 prototype).

Genome: ordered list of typed primitive terms combined by boolean/smooth
operators with optional symmetry-fold/radial-repeat transform.  Supports
deterministic bounded mutations, structural-hash evaluation caching, Pareto
archiving over bytes/error/normal/evaluation cost and independent validation
selection.  The same engine is used with and without neural-guided primitive
proposals for the search-guidance comparison.
"""
from __future__ import annotations

import hashlib
import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sdf_grammar as sg
import primitive_discovery as pd


@dataclass(frozen=True)
class Term:
    op: str
    params: Tuple[float, ...]
    bop: str = "union"
    k: float = 0.0
    fold_op: Optional[str] = None
    fold_params: Tuple[float, ...] = ()

    def key(self) -> str:
        vals = ",".join(f"{float(v):.6g}" for v in self.params)
        fvals = ",".join(f"{float(v):.6g}" for v in self.fold_params)
        return f"{self.bop}:{self.op}:[{vals}]:k={self.k:.5g}:{self.fold_op}:{fvals}"


@dataclass(frozen=True)
class Genome:
    terms: Tuple[Term, ...]

    def key(self) -> str:
        return "|".join(t.key() for t in self.terms)

    def hash(self) -> str:
        return hashlib.sha256(self.key().encode()).hexdigest()

    def to_program(self) -> sg.Program:
        if not self.terms:
            raise ValueError("empty genome")
        b = sg.ProgramBuilder()
        root = None
        for term in self.terms:
            nid = b.primitive(term.op, term.params)
            if term.fold_op == "symmetry_fold":
                nid = b.transform("symmetry_fold", nid, term.fold_params)
            elif term.fold_op == "repeat_radial":
                nid = b.transform("repeat_radial", nid, term.fold_params)
            if root is None:
                root = nid
            else:
                bop = term.bop
                if bop in sg.COMBINE_K_PARAM:
                    root = b.combine(bop, root, nid, max(term.k, 1e-4))
                else:
                    root = b.combine(bop, root, nid)
        return b.build(root)


def evaluate_candidate(genome: Genome, shape: Any, data: Dict[str, Any],
                       split: str = "train",
                       field_limit: int = 160, surface_limit: int = 128) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        prog = genome.to_program()
    except Exception as e:
        return {"valid": False, "objective": 1e6, "error": str(e)}
    P = data[f"field_{split}_P"][:field_limit]
    V = data[f"field_{split}_V"][:field_limit]
    S = data[f"surface_{split}"][:surface_limit]
    SN = data[f"normals_{split}"][:surface_limit]
    fv = prog.eval(P)
    fs = prog.eval(S)
    if not (np.all(np.isfinite(fv)) and np.all(np.isfinite(fs))):
        return {"valid": False, "objective": 1e6}
    field_rmse = float(np.sqrt(np.mean((fv - V) ** 2)))
    surf_rmse = float(np.sqrt(np.mean(fs ** 2)))
    try:
        _, g = prog.eval(S, gradient=True)
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        cos = np.sum((g / np.maximum(gn, 1e-12)) * SN, axis=1)
        normal_deg = float(np.degrees(np.mean(np.arccos(np.clip(cos, -1, 1)))))
    except Exception:
        normal_deg = 90.0
    try:
        raw = len(sg.serialize_program(prog))
    except Exception:
        raw = 10_000
    stats = prog.stats()
    # training objective: geometry + MDL term (byte weight tuned for unit scale)
    objective = field_rmse + 0.75 * surf_rmse + 0.01 * (normal_deg / 90.0) + 5e-5 * raw + 0.0015 * len(genome.terms)
    return {
        "valid": True, "program": prog, "bytes": int(raw),
        "field_rmse": field_rmse, "surface_rmse": surf_rmse,
        "normal_mean_deg": normal_deg, "objective": float(objective),
        "primitives": int(stats["primitives"]), "combine_ops": int(stats["combines"]),
        "instructions": int(stats["flat_nodes"]),
        "eval_sec": time.perf_counter() - t0,
    }


def _sample_family(rng: np.random.Generator, neural_model: Any, features: Optional[np.ndarray],
                   fallback: str = "sphere") -> str:
    if neural_model is None or features is None:
        return fallback
    try:
        probs = neural_model.predict_primitive_probs(features.reshape(1, -1))[0]
        # bounded temperature/diversification: sample with probabilities
        p = np.maximum(probs, 1e-4)
        p = p / np.sum(p)
        return str(rng.choice(pd.PRIMITIVE_FAMILIES, p=p))
    except Exception:
        return fallback


def _fit_family_on_points(shape: Any, P: np.ndarray, N: np.ndarray, op: str) -> Optional[Tuple[float, ...]]:
    if len(P) < 10:
        return None
    return pd.initial_fit(op, P, N)


def _random_fold(rng: np.random.Generator, symmetry: Optional[Dict[str, Any]]) -> Tuple[Optional[str], Tuple[float, ...]]:
    if symmetry is not None and np.random.default_rng(int(rng.integers(0, 1 << 30))) is not None:
        pass
    if symmetry and symmetry.get("reflections") and rng.random() < 0.65:
        r = symmetry["reflections"][int(rng.integers(0, min(4, len(symmetry["reflections"]))))]
        return "symmetry_fold", (float(r["normal"][0]), float(r["normal"][1]), float(r["normal"][2]), float(r["offset"]))
    if symmetry and symmetry.get("rotations"):
        dis = [r for r in symmetry["rotations"] if r.get("order")]
        if dis:
            r = dis[int(rng.integers(0, min(3, len(dis))))]
            if r["order"] and rng.random() < 0.5:
                return "repeat_radial", (float(r["order"]),)
    return None, ()


def mutate_genome(genome: Genome, rng: np.random.Generator, shape: Any, data: Dict[str, Any],
                  symmetry: Optional[Dict[str, Any]] = None,
                  neural_model: Any = None, features: Optional[np.ndarray] = None) -> Genome:
    terms = list(genome.terms)
    P_all = data["surface_train"]; N_all = data["normals_train"]
    if not terms:
        op = _sample_family(rng, neural_model, features, str(pd.PRIMITIVE_FAMILIES[int(rng.integers(0, len(pd.PRIMITIVE_FAMILIES)))]))
        params = _fit_family_on_points(shape, P_all, N_all, op)
        return Genome((Term(op, tuple(params), "union"),)) if params else Genome((Term("sphere", (0, 0, 0, 0.3), "union"),))
    kind = int(rng.integers(0, 8))
    if kind == 0 and len(terms) < 4:  # add primitive fitted to high-error subset
        prog = genome.to_program()
        err = np.abs(prog.eval(P_all))
        focus = err >= float(np.percentile(err, 65)) if len(err) > 20 else np.ones(len(err), dtype=bool)
        idx = np.nonzero(focus)[0]
        if len(idx) < 12:
            idx = np.arange(len(P_all))
        op = _sample_family(rng, neural_model, features, str(pd.PRIMITIVE_FAMILIES[int(rng.integers(0, 9))]))
        params = _fit_family_on_points(shape, P_all[idx], N_all[idx], op)
        if params is not None:
            bop = ["union", "union", "union", "subtract", "intersect"][int(rng.integers(0, 5))]
            k = float(rng.uniform(0.01, 0.08))
            terms.append(Term(op, params, bop, k))
    elif kind == 1 and len(terms) > 1:  # remove term
        terms.pop(int(rng.integers(0, len(terms))))
    elif kind == 2:  # change boolean operator
        j = int(rng.integers(0, len(terms)))
        bop = ["union", "intersect", "subtract", "smooth_union"][int(rng.integers(0, 4))]
        if j == 0:
            bop = "union"
        terms[j] = replace(terms[j], bop=bop, k=float(rng.uniform(0.01, 0.08)))
    elif kind == 3:  # jitter primitive parameters
        j = int(rng.integers(0, len(terms)))
        t = terms[j]
        p = list(t.params)
        scales = pd._param_scales(t.op)
        for i in range(len(p)):
            if rng.random() < 0.6:
                delta = rng.normal(0, 0.35) * scales[i]
                try:
                    cand = pd._perturb(t.op, p, i, delta)
                    if cand is not None:
                        p = list(cand)
                except Exception:
                    pass
        try:
            cp = sg.canonical_primitive_params(t.op, p)
            terms[j] = replace(t, params=tuple(cp))
        except Exception:
            pass
    elif kind == 4:  # change primitive family on same point subset
        j = int(rng.integers(0, len(terms)))
        t = terms[j]
        idx = rng.choice(len(P_all), size=min(96, len(P_all)), replace=False)
        op = _sample_family(rng, neural_model, features,
                            str(pd.PRIMITIVE_FAMILIES[int(rng.integers(0, 9))]))
        params = _fit_family_on_points(shape, P_all[idx], N_all[idx], op)
        if params is not None:
            terms[j] = replace(t, op=op, params=tuple(params))
    elif kind == 5:  # add/change symmetry or repetition fold on a term
        j = int(rng.integers(0, len(terms)))
        fold_op, fold_p = _random_fold(rng, symmetry)
        terms[j] = replace(terms[j], fold_op=fold_op, fold_params=fold_p)
    elif kind == 6:  # split/duplicate? bounded subtree extraction: wrap another term
        if len(terms) < 4:
            j = int(rng.integers(0, len(terms)))
            clone = terms[j]
            terms.append(replace(clone, bop="union"))
    else:  # simplify: remove fold or toggle smooth/hard
        j = int(rng.integers(0, len(terms)))
        t = terms[j]
        if t.fold_op is not None:
            terms[j] = replace(t, fold_op=None, fold_params=())
        else:
            bop = "union" if t.bop != "union" else "smooth_union"
            terms[j] = replace(t, bop=bop, k=float(rng.uniform(0.01, 0.05)))
    return Genome(tuple(terms))


def pareto_update(archive: List[Dict[str, Any]], cand: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not cand.get("valid"):
        return archive
    def dominates(a, b):
        # minimize bytes,field_rmse,surface_rmse
        return (a["bytes"] <= b["bytes"] and a["field_rmse"] <= b["field_rmse"]
                and a["surface_rmse"] <= b["surface_rmse"]
                and (a["bytes"] < b["bytes"] or a["field_rmse"] < b["field_rmse"] or a["surface_rmse"] < b["surface_rmse"]))
    for a in archive:
        if dominates(a, cand):
            return archive
    new_arch = [a for a in archive if not dominates(cand, a)]
    new_arch.append(cand)
    # keep bounded archive
    new_arch.sort(key=lambda x: x["objective"])
    return new_arch[:16]


def evolutionary_search(shape: Any, data: Dict[str, Any], seed: int = 20261230,
                        budget: int = 48, population: int = 8,
                        symmetry: Optional[Dict[str, Any]] = None,
                        neural_model: Any = None,
                        features: Optional[np.ndarray] = None,
                        guidance_label: str = "deterministic") -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    P_all = data["surface_train"]; N_all = data["normals_train"]
    # initial family fits (one primitive per family on a common subset)
    sub_idx = rng.choice(len(P_all), size=min(96, len(P_all)), replace=False)
    init_fits = []
    for op in pd.PRIMITIVE_FAMILIES:
        params = pd.initial_fit(op, P_all[sub_idx], N_all[sub_idx])
        if params is None:
            continue
        try:
            f = sg.primitive_value_grad(op, params, P_all[sub_idx])[0]
            rms = float(np.sqrt(np.mean(f * f)))
        except Exception:
            rms = 1e9
        init_fits.append((rms, op, params))
    init_fits.sort(key=lambda x: x[0])
    seed_terms = []
    for rms, op, params in init_fits[:min(4, len(init_fits))]:
        seed_terms.append(Genome((Term(op, tuple(params), "union"),)))
    if len(init_fits) >= 2:
        seed_terms.append(Genome((
            Term(init_fits[0][1], tuple(init_fits[0][2]), "union"),
            Term(init_fits[1][1], tuple(init_fits[1][2]), "union", k=0.03),
        )))
    if not seed_terms:
        seed_terms = [Genome((Term("sphere", (0, 0, 0, 0.3), "union"),))]
    cache: Dict[str, Dict[str, Any]] = {}
    archive: List[Dict[str, Any]] = []
    history = []

    def evaluate(g: Genome) -> Dict[str, Any]:
        key = g.key()
        if key in cache:
            out = cache[key]
            out["cache_hits"] = cache[key].get("cache_hits", 0) + 1
            return out
        res = evaluate_candidate(g, shape, data, split="train")
        res["genome"] = g
        res["cache_hits"] = 0
        cache[key] = res
        return res

    population_list: List[Tuple[float, Genome, Dict[str, Any]]] = []
    for g in seed_terms[:population]:
        if len(cache) >= budget:
            break
        res = evaluate(g)
        population_list.append((res.get("objective", 1e6), g, res))
        archive = pareto_update(archive, res)
    best_train = min([r for _, _, r in population_list if r.get("valid")], key=lambda x: x["objective"], default=None)
    generation = 0
    while len(cache) < budget and population_list:
        generation += 1
        population_list.sort(key=lambda x: x[0])
        elites = [g for _, g, _ in population_list[:max(2, population // 3)]]
        children = []
        attempts = 0
        while len(cache) < budget and attempts < population * 3:
            attempts += 1
            parent = elites[int(rng.integers(0, len(elites)))]
            child = mutate_genome(parent, rng, shape, data, symmetry=symmetry,
                                  neural_model=neural_model, features=features)
            if child.key() in cache:
                continue
            res = evaluate(child)
            children.append((res.get("objective", 1e6), child, res))
            archive = pareto_update(archive, res)
            if res.get("valid") and (best_train is None or res["objective"] < best_train["objective"]):
                best_train = res
        population_list = (population_list[:max(2, population // 3)] + children)[:population]
        history.append({"generation": generation, "evaluations": len(cache),
                        "best_objective": best_train["objective"] if best_train else None})
    # Select final candidate on independent validation split
    finalists = [a for a in archive if a.get("valid")]
    finalist_genomes = {a["genome"].key(): a["genome"] for a in finalists}
    # include best training genomes as finalists too
    for _, g, r in population_list:
        if r.get("valid"):
            finalist_genomes[g.key()] = g
    best_final = None
    for key, g in list(finalist_genomes.items())[:24]:
        vr = evaluate_candidate(g, shape, data, split="val")
        if not vr.get("valid"):
            continue
        vr["genome"] = g
        vr["validation_objective"] = vr["objective"]
        if best_final is None or vr["objective"] < best_final["objective"]:
            best_final = vr
    if best_final is None and best_train is not None:
        best_final = {"program": best_train["program"], "genome": best_train["genome"],
                      "bytes": best_train["bytes"], "field_rmse": best_train["field_rmse"],
                      "surface_rmse": best_train["surface_rmse"], "normal_mean_deg": best_train["normal_mean_deg"],
                      "objective": best_train["objective"]}
    # validation objective used for selection
    if best_final is not None:
        vr = evaluate_candidate(best_final["genome"], shape, data, split="val")
        best_final.update({"validation_field_rmse": vr.get("field_rmse"),
                           "validation_surface_rmse": vr.get("surface_rmse"),
                           "validation_normal_deg": vr.get("normal_mean_deg"),
                           "validation_objective": vr.get("objective")})
    return {
        "best": best_final,
        "evaluations": len(cache),
        "cache_hits_total": int(sum(r.get("cache_hits", 0) for r in cache.values())),
        "generations": generation,
        "history": history,
        "pareto_archive": [{"bytes": a["bytes"], "field_rmse": a["field_rmse"],
                            "surface_rmse": a["surface_rmse"], "objective": a["objective"]}
                           for a in archive],
        "runtime_sec": time.perf_counter() - t0,
        "guidance": guidance_label,
        "seed": seed,
        "budget": budget,
    }
