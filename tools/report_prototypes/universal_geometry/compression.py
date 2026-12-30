#!/usr/bin/env python3
"""Shared patch template dictionary, adaptive quantization and joint
representation/compression candidate utilities (complete serialized bytes)."""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from base import pack_payload, zlib_size
from parametric import BezierPatchModel


def _kmeans_controls(X: np.ndarray, K: int, seed: int = 20261231, iters: int = 12) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    n = len(X); K = max(1, min(K, n))
    rng = np.random.default_rng(seed)
    C = [X[int(rng.integers(0, n))]]
    d2 = np.sum((X - C[0]) ** 2, axis=1)
    for _ in range(1, K):
        s = float(np.sum(d2))
        idx = int(rng.choice(n, p=d2 / s)) if s > 1e-12 else int(rng.integers(0, n))
        C.append(X[idx]); d2 = np.minimum(d2, np.sum((X - X[idx]) ** 2, axis=1))
    C = np.stack(C, axis=0)
    for _ in range(iters):
        d = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        lab = np.argmin(d, axis=1)
        new = C.copy()
        for j in range(K):
            m = lab == j
            if np.any(m):
                new[j] = X[m].mean(axis=0)
        if np.allclose(new, C):
            break
        C = new
    return C


class PatchTemplateDictionary:
    def __init__(self, templates: np.ndarray, degree: int = 3):
        self.templates = np.asarray(templates, dtype=np.float32)  # K, nctrl*3
        self.degree = int(degree)
        self.nctrl = (degree + 1) ** 2
        self.meta = {"kind": "shared_centered_patch_control_templates", "K": int(len(self.templates)),
                     "degree": int(degree), "nctrl": int(self.nctrl)}
        # standalone dictionary serialized size (float32 templates + metadata)
        self.raw = pack_payload(dict(self.meta), {"templates": self.templates}, {"templates": "<f4"})
        self.raw_bytes = len(self.raw)
        self.zlib_bytes = zlib_size(self.raw)

    @classmethod
    def build(cls, models: Dict[str, BezierPatchModel], K: int = 4, degree: int = 3) -> "PatchTemplateDictionary":
        vectors = []
        for name in sorted(models):
            m = models[name]
            if m._degree != degree:
                continue
            C = m.ar["controls"]  # P, nctrl, 3
            for p in range(len(C)):
                centered = C[p] - C[p].mean(axis=0, keepdims=True)
                vectors.append(centered.reshape(-1))
        if not vectors:
            raise ValueError("no degree-matching patches for shared dictionary")
        X = np.stack(vectors, axis=0)
        T = _kmeans_controls(X, K)
        return cls(T.astype(np.float32), degree=degree)


def encode_patch_model_with_dictionary(model: BezierPatchModel, dictionary: PatchTemplateDictionary,
                                      qbits: int = 8) -> Dict[str, Any]:
    """Encode a degree-matching BezierPatchModel using shared templates + int8 residual."""
    deg = model._degree
    if deg != dictionary.degree:
        raise ValueError("patch degree does not match dictionary")
    nctrl = (deg + 1) ** 2
    C = model.ar["controls"].astype(np.float64)  # P,nctrl,3
    K = len(dictionary.templates)
    T = dictionary.templates.astype(np.float64).reshape(K, nctrl, 3)
    ids = []
    centers = []
    scales = []
    residuals = []
    recon = np.zeros_like(C)
    for i in range(len(C)):
        cen = C[i].mean(axis=0)
        centered = C[i] - cen[None, :]
        # choose nearest template by residual after optimal scale? simple nearest SSE
        d = np.sum((T - centered[None, :, :]) ** 2, axis=(1, 2))
        k = int(np.argmin(d))
        res = centered - T[k]
        sc = float(np.max(np.abs(res))) / 127.0 if np.max(np.abs(res)) > 1e-12 else 1.0
        q = np.clip(np.round(res / sc), -127, 127).astype(np.int8)
        ids.append(k); centers.append(cen); scales.append(sc); residuals.append(q.reshape(-1))
        recon[i] = cen[None, :] + T[k] + q.astype(np.float64) * sc
    ids_arr = np.asarray(ids, dtype=np.int32)
    cen_arr = np.asarray(centers, dtype=np.float32)
    sc_arr = np.asarray(scales, dtype=np.float32)
    res_arr = np.stack(residuals).astype(np.int8)
    meta = {
        "family": "parametric_patches_dictionary_encoded", "shape": model.shape_name,
        "degree": deg, "patches": int(len(C)), "dictionary_K": int(K),
        "dictionary_bytes_zlib": int(dictionary.zlib_bytes), "quant_bits": int(qbits),
        "encoding": "template id + fp32 patch center + fp32 scale + int8 residual control grid",
        "seam_stats": model.seam_metrics(),
    }
    arrays = {"template_ids": ids_arr, "centers": cen_arr, "scales": sc_arr, "residuals": res_arr,
              "templates": dictionary.templates.astype(np.float32)}
    raw = pack_payload(meta, arrays, {"template_ids": "<i4", "centers": "<f4", "scales": "<f4",
                                      "residuals": "<i1", "templates": "<f4"})
    zb = zlib_size(raw)
    # payload excluding the shared template block (dictionary stored once for dataset)
    arrays_shared = {k: v for k, v in arrays.items() if k != "templates"}
    raw_shared = pack_payload({**meta, "templates_external": True}, arrays_shared,
                              {"template_ids": "<i4", "centers": "<f4", "scales": "<f4", "residuals": "<i1"})
    zb_shared = zlib_size(raw_shared)
    # decoded model for actual metric evaluation
    decoded = copy.deepcopy(model)
    decoded.ar["controls"] = recon.astype(np.float64)
    decoded.meta = dict(model.meta)
    decoded.meta["dictionary_encoding"] = True
    decoded.meta["dictionary_K"] = int(K)
    decoded.meta["quant_bits"] = int(qbits)
    decoded._grid = None
    decoded._seam_stats = decoded._compute_seam_stats()
    return {"encoded_raw": raw, "encoded_zlib": zb, "raw_bytes": len(raw), "zlib_bytes": zb,
            "shared_raw_bytes": len(raw_shared), "shared_zlib_bytes": zb_shared,
            "header_bytes": len(raw) - sum(int(np.asarray(v).nbytes) for v in arrays.values()),
            "dictionary_zlib_bytes": int(dictionary.zlib_bytes),
            "decoded_model": decoded, "patch_control_max_abs_error": float(np.max(np.abs(recon - C))) if len(C) else 0.0,
            "mean_abs_error": float(np.mean(np.abs(recon - C))) if len(C) else 0.0,
            "meta": meta, "sha256": __import__("hashlib").sha256(raw).hexdigest()}


def pareto_indices(points: Sequence[Tuple[float, ...]]) -> List[int]:
    """Return non-dominated minimization indices for numeric tuples."""
    pts = [tuple(float(x) for x in p) for p in points]
    out = []
    for i, a in enumerate(pts):
        dominated = False
        for j, b in enumerate(pts):
            if i == j:
                continue
            if all(b[k] <= a[k] + 1e-12 for k in range(len(a))) and any(b[k] < a[k] - 1e-12 for k in range(len(a))):
                dominated = True; break
        if not dominated:
            out.append(i)
    return out
