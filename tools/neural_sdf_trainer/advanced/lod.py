"""LOD-aware evaluation and per-LOD cost/size diagnostics for training."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _lod_model_bytes(model: Any, cutoff_depth: int) -> Dict[str, int]:
    """Estimate standalone active-hierarchy bytes for a LOD cutoff."""
    active_nodes = [nd for nd in model.nodes if int(nd.depth) <= int(cutoff_depth)]
    n_nodes = max(1, len(active_nodes))
    instr = sum(int(getattr(nd, "instr_count", 0)) for nd in active_nodes)
    if instr == 0:
        # Fall back to tree stats for models whose instruction counts were not compiled yet.
        for nd in active_nodes:
            if getattr(nd, "tree", None) is not None and int(getattr(nd, "kind", 0)) != 1:
                try:
                    instr += int(nd.tree.stats(True)["instructions"])
                except Exception:
                    pass
    dict_instr = 0
    for ent in getattr(model, "dicts", []):
        tr = ent.get("tree")
        if tr is not None:
            try:
                dict_instr += int(tr.stats(False)["instructions"])
            except Exception:
                pass
    D = len(getattr(model, "dicts", []))
    # Descriptor + instruction + dictionary header bytes; parameter pool is shared with
    # the active root/dictionary and approximated conservatively by instruction counts.
    desc_bytes = n_nodes * 12 * 4
    instr_bytes = (instr + dict_instr) * 16
    dict_bytes = D * 8 * 4
    pool_bytes = max(0, instr) * 16 if int(getattr(model, "quant_bits", 16)) == 16 else max(0, instr) * 24
    total = 64 + desc_bytes + instr_bytes + dict_bytes + pool_bytes
    return {"nodes": int(n_nodes), "active_instructions": int(instr + dict_instr),
            "bytes": int(total)}


def evaluate_lods(model: Any, dataset: Dict[str, Any], max_lods: int,
                  weights: Optional[Sequence[float]] = None,
                  compute_normal: bool = False, normal_samples: int = 48) -> Dict[str, Any]:
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    root_half = float(dataset.get("root_half", getattr(model, "root_half", 0.62)))
    surf_mask = prox <= max(0.03, 0.06 * root_half)
    if np.count_nonzero(surf_mask) < 8:
        surf_mask = np.ones(len(ref), dtype=bool)
    K = max(1, min(int(max_lods), int(getattr(model, "max_lods", 1)),
                   max(1, int(getattr(model, "max_depth", 0)) + 1)))
    if weights is not None and len(weights) > 0:
        w = np.asarray(list(weights)[:K] + [1.0] * max(0, K - len(weights)), dtype=np.float64)[:K]
    else:
        w = np.ones(K, dtype=np.float64)
    w = np.maximum(w, 0.0)
    if np.sum(w) <= 1e-12:
        w = np.ones(K, dtype=np.float64)
    w = w / np.sum(w)
    lods: List[Dict[str, Any]] = []
    preds: List[np.ndarray] = []
    for l in range(K):
        cutoff = int(model.lod_depth[l]) if l < len(model.lod_depth) else int(getattr(model, "max_depth", 0))
        pred = np.asarray(model.evaluate(pos, lod=l, terms=2), dtype=np.float64)
        preds.append(pred)
        err = pred - ref
        rms = float(np.sqrt(np.mean(err * err))) if len(err) else 0.0
        mx = float(np.max(np.abs(err))) if len(err) else 0.0
        serr = err[surf_mask]
        srms = float(np.sqrt(np.mean(serr * serr))) if len(serr) else rms
        smax = float(np.max(np.abs(serr))) if len(serr) else mx
        normal_deg = 0.0
        if compute_normal and len(pos) > 0:
            idx = np.where(surf_mask)[0]
            if len(idx) > normal_samples:
                idx = idx[np.linspace(0, len(idx) - 1, normal_samples).astype(int)]
            pp = pos[idx]
            h = 2e-3
            stubs = []
            for ax in range(3):
                dp = np.zeros(3); dp[ax] = h
                stubs.append(pp + dp); stubs.append(pp - dp)
            bv = np.asarray(model.evaluate(np.concatenate(stubs, axis=0), lod=l, terms=2), dtype=np.float64)
            nn = len(pp)
            g = np.stack([(bv[(2 * ax) * nn:(2 * ax + 1) * nn] - bv[(2 * ax + 1) * nn:(2 * ax + 2) * nn]) / (2 * h)
                          for ax in range(3)], axis=1)
            gl = np.linalg.norm(g, axis=1, keepdims=True)
            gn = g / np.maximum(gl, 1e-8)
            nr = np.asarray(dataset.get("normal", np.zeros_like(pos))[idx], dtype=np.float64)
            nl = np.linalg.norm(nr, axis=1, keepdims=True)
            nr = nr / np.maximum(nl, 1e-8)
            dots = np.clip(np.abs(np.sum(gn * nr, axis=1)), 0.0, 1.0)
            normal_deg = float(np.mean(np.degrees(np.arccos(dots))))
        b = _lod_model_bytes(model, cutoff)
        lods.append({"lod": l, "depth_cutoff": cutoff, "sdf_rms": rms, "sdf_max": mx,
                     "surface_rms": srms, "surface_max": smax, "normal_mean_deg": normal_deg,
                     "nodes": b["nodes"], "active_instructions": b["active_instructions"],
                     "serialized_bytes": b["bytes"]})
    # Transition consistency: difference between consecutive cutoff fields.
    trans = []
    for l in range(1, K):
        d = preds[l] - preds[l - 1]
        trans.append(float(np.sqrt(np.mean(d * d))) if len(d) else 0.0)
    weighted_error = float(sum(w[l] * lods[l]["sdf_rms"] for l in range(K)))
    weighted_surface = float(sum(w[l] * lods[l]["surface_rms"] for l in range(K)))
    return {"lods": lods, "weights": [float(x) for x in w],
            "weighted_error": weighted_error, "weighted_surface_error": weighted_surface,
            "transition_rms": float(np.mean(trans)) if trans else 0.0,
            "transition_consistency": trans,
            "bytes_per_lod": [int(x["serialized_bytes"]) for x in lods],
            "max_lod_bytes": int(max((x["serialized_bytes"] for x in lods), default=0)),
            "lods_count": K}
