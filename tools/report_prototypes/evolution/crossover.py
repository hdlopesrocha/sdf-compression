#!/usr/bin/env python3
"""Safe DAG/AST crossover for evolved executable SDF genomes."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STRUCT = ROOT / "tools" / "report_prototypes" / "structure"
for p in (HERE, STRUCT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import candidate as cand
import genome as gm


def _donor_nodes(genome: cand.Genome, rng, prefer_kinds=None):
    all_nodes = list(gm.iter_nodes(genome.tree))
    # exclude root (path empty) to avoid trivial full replacement
    cands = [(p, n) for p, n in all_nodes if p and n[0] != "param"]
    if prefer_kinds:
        pref = [(p, n) for p, n in cands if n[0] in prefer_kinds]
        if pref:
            return pref
    return cands


def crossover(parent_a: cand.Genome, parent_b: cand.Genome, rng: np.random.Generator,
              prefer: Optional[str] = None, max_attempts: int = 8) -> Optional[cand.Genome]:
    prefer_kinds = None
    if prefer == "residual":
        prefer_kinds = {"resid"}
    elif prefer == "primitive":
        prefer_kinds = {"prim"}
    elif prefer == "dictionary":
        prefer_kinds = {"tpl"}
    for _ in range(max_attempts):
        ca = _donor_nodes(parent_a, rng, prefer_kinds)
        cb = _donor_nodes(parent_b, rng, prefer_kinds)
        if not ca or not cb:
            continue
        pa, na = ca[int(rng.integers(0, len(ca)))]
        pb, nb = cb[int(rng.integers(0, len(cb)))]
        child_tree = gm.replace_at(parent_a.tree, pa, nb)
        if cand.ast_node_count(child_tree) > cand.MAX_AST_NODES:
            continue
        try:
            child = cand.Genome(child_tree, param_bits=parent_a.param_bits if rng.random() < 0.5 else parent_b.param_bits)
            v = child.validate()
            if v.get("valid"):
                return child
        except Exception:
            continue
    return None


def residual_exchange(parent_a: cand.Genome, parent_b: cand.Genome, rng, **kw):
    return crossover(parent_a, parent_b, rng, prefer="residual", **kw)
