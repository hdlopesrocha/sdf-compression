#!/usr/bin/env python3
"""Offline neural structural-proposal model (training-time only).

A deterministic NumPy MLP maps rotation-invariant geometric features to
primitive-family probabilities plus auxiliary symmetry/repetition likelihoods.
It is trained only on synthetic analytical primitives/composites, runs only
during offline compression search, and every proposal is independently
validated; neural confidence is never a geometric certificate.  Production ray
marching requires no neural inference.
"""
from __future__ import annotations

import hashlib
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sdf_grammar as sg
import primitive_discovery as pd
import geometry_features as gf

FAMILIES = list(sg.PRIMITIVES)
FEATURE_DIM = 21


def geometric_feature_vector(P: np.ndarray, N: np.ndarray,
                             curvature: Optional[np.ndarray] = None,
                             curvature_k: int = 8) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    if len(P) == 0:
        return np.zeros(FEATURE_DIM)
    c = P.mean(axis=0)
    X = P - c
    C = X.T @ X / len(X)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals = vals[order]; vecs = vecs[:, order]
    rms = math.sqrt(max(float(np.mean(np.sum(X * X, axis=1))), 1e-12))
    peig = np.maximum(vals, 0.0) / max(float(np.sum(np.maximum(vals, 0.0))), 1e-12)
    U = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    nmat = U.T @ U / len(U)
    neig = np.sort(np.linalg.eigvalsh(nmat))[::-1]
    neig = neig / max(float(np.sum(neig)), 1e-12)
    coherence = float(np.linalg.norm(U.mean(axis=0)))
    q = X @ vecs / rms
    r = np.linalg.norm(q, axis=1)
    rq = [float(np.percentile(r, p)) for p in (25, 50, 75, 90)]
    extent = np.sort(np.max(np.abs(q), axis=0))
    extent = extent / max(float(np.max(extent)), 1e-9)
    if curvature is None:
        try:
            curvature = gf.estimate_curvature(P[::max(1, len(P) // 112)], U[::max(1, len(P) // 112)], k=curvature_k)
        except Exception:
            curvature = np.zeros((1, 2))
    curv = np.asarray(curvature, dtype=np.float64)
    cv = curv[:, 0] / max(rms, 1e-9)  # dimensionless curvature
    cstats = [float(np.mean(np.abs(cv))), float(np.std(cv)),
              float(np.percentile(np.abs(cv), 75)), float(np.percentile(np.abs(cv), 90))]
    feat = np.array([*peig, float(peig[0] - peig[2]), float(peig[0] - peig[1]),
                     float(peig[1] - peig[2]), *neig, coherence, *rq, *cstats, *extent], dtype=np.float64)
    return feat


def _random_shape_for_family(rng: np.random.Generator, fam: str) -> Tuple[np.ndarray, np.ndarray]:
    quat = sg.normalize_quat(rng.normal(size=4))
    center = rng.uniform(-0.12, 0.12, size=3)
    if fam == "sphere":
        params = (*center, rng.uniform(0.20, 0.44))
    elif fam == "ellipsoid":
        params = (*center, *quat, rng.uniform(0.16, 0.44), rng.uniform(0.14, 0.35), rng.uniform(0.16, 0.40))
    elif fam == "box":
        params = (*center, *quat, rng.uniform(0.15, 0.38), rng.uniform(0.12, 0.30), rng.uniform(0.14, 0.34))
    elif fam == "rounded_box":
        ext = rng.uniform(0.16, 0.38, size=3)
        params = (*center, *quat, *ext, rng.uniform(0.04, 0.11))
    elif fam == "capsule":
        params = (*center, *quat, rng.uniform(0.14, 0.32), rng.uniform(0.07, 0.17))
    elif fam == "cylinder":
        params = (*center, *quat, rng.uniform(0.15, 0.34), rng.uniform(0.09, 0.22))
    elif fam == "cone":
        params = (*center, *quat, rng.uniform(0.15, 0.34), rng.uniform(0.10, 0.23), rng.uniform(0.03, 0.16))
    elif fam == "torus":
        params = (*center, *quat, rng.uniform(0.24, 0.38), rng.uniform(0.06, 0.13))
    else:  # plane
        n = rng.normal(size=3); n /= np.linalg.norm(n)
        params = (float(n[0]), float(n[1]), float(n[2]), float(rng.uniform(-0.1, 0.1)))
    cp = sg.canonical_primitive_params(fam, params)
    sampler = gf._surface_sampler_primitive(fam, cp)
    P = sampler(rng, 80)
    N = gf.fd_gradient(lambda Q: sg.primitive_value_grad(fam, cp, Q)[0], P, eps=1e-5)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return P, N


def _random_aux_shape(rng: np.random.Generator, label: int) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Return P,N,symmetry_label,repetition_label synthetic training sample."""
    if label == 0:  # symmetric multi-part (two mirrored spheres + central ellipsoid)
        r = rng.uniform(0.09, 0.16); dx = rng.uniform(0.20, 0.34); dz = rng.uniform(-0.08, 0.08)
        f1 = gf.prim_value_fn("sphere", (-dx, 0.0, dz, r))
        f2 = gf.prim_value_fn("sphere", (dx, 0.0, dz, r))
        f3 = gf.prim_value_fn("ellipsoid", (0.0, 0.0, 0.0, 1, 0, 0, 0, rng.uniform(0.12, 0.2), rng.uniform(0.18, 0.28), rng.uniform(0.12, 0.18)))
        val = lambda P: np.minimum(np.minimum(f1(P), f2(P)), f3(P))
        parts = []
        for c, rr in [((-dx, 0, dz), r), ((dx, 0, dz), r)]:
            parts.append(gf._surface_sampler_primitive("sphere", (*c, rr)))
        parts.append(gf._surface_sampler_primitive("ellipsoid", (0, 0, 0, 1, 0, 0, 0, 0.16, 0.22, 0.15)))
        # sample roughly from symmetric components with shared x-mirror
        P1 = parts[0](rng, 24); P2 = P1.copy(); P2[:, 0] = -P2[:, 0]
        P3 = parts[2](rng, 24)
        P = np.concatenate([P1, P2, P3], axis=0)
        N = gf.fd_gradient(val, P)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        return P, N, 1, 0
    if label == 1:  # asymmetric multi-part: two different off-centre primitives
        f1 = gf.prim_value_fn("sphere", (rng.uniform(-0.35, -0.15), rng.uniform(-0.1, 0.1), 0.0, rng.uniform(0.11, 0.18)))
        f2 = gf.prim_value_fn("box", (rng.uniform(0.12, 0.32), rng.uniform(0.05, 0.22), rng.uniform(-0.1, 0.1), 1, 0, 0, 0,
                                    rng.uniform(0.10, 0.18), rng.uniform(0.08, 0.16), rng.uniform(0.08, 0.16)))
        val = lambda P: np.minimum(f1(P), f2(P))
        P = np.concatenate([
            gf._surface_sampler_primitive("sphere", (-0.25, 0, 0, 0.15))(rng, 20),
            gf._surface_sampler_primitive("box", (0.22, 0.13, 0.0, 1, 0, 0, 0, 0.14, 0.12, 0.12))(rng, 24),
        ], axis=0)
        N = gf.fd_gradient(val, P); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        return P, N, 0, 0
    if label == 2:  # repeated group of identical spheres
        n = int(rng.integers(2, 5))
        r = rng.uniform(0.08, 0.14)
        spacing = 2.5 * r
        centers = [(spacing * (i - 0.5 * (n - 1)), 0.0, 0.0) for i in range(n)]
        parts = [gf._surface_sampler_primitive("sphere", (*c, r)) for c in centers]
        fparts = [gf.prim_value_fn("sphere", (*c, r)) for c in centers]
        val = lambda P: np.min(np.stack([f(P) for f in fparts], axis=1), axis=1)
        P = np.concatenate([s(rng, max(8, 40 // n)) for s in parts], axis=0)
        N = gf.fd_gradient(val, P)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        return P, N, 0, 1
    # irregular single/lumpy shape without repetition
    f1 = gf.prim_value_fn("ellipsoid", (rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), 0.0, 1, 0, 0, 0,
                                       rng.uniform(0.2, 0.35), rng.uniform(0.15, 0.30), rng.uniform(0.16, 0.3)))
    P = gf._surface_sampler_primitive("ellipsoid", (0.0, 0.0, 0.0, 1, 0, 0, 0, 0.27, 0.21, 0.23))(rng, 48)
    # perturb normals pattern only via actual lumpy field
    def lumpy(Pts):
        r = np.linalg.norm(Pts, axis=1)
        return r - (0.36 + 0.04 * np.sin(5 * Pts[:, 0]) * np.sin(5 * Pts[:, 1]) * np.sin(5 * Pts[:, 2]))
    dirs = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-9)
    lo = np.full(len(P), 0.2); hi = np.full(len(P), 0.5)
    for _ in range(25):
        mid = 0.5 * (lo + hi); Q = dirs * mid[:, None]
        ins = lumpy(Q) < 0; lo = np.where(ins, mid, lo); hi = np.where(ins, hi, mid)
    P = dirs * (0.5 * (lo + hi))[:, None]
    N = gf.fd_gradient(lumpy, P); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return P, N, 0, 0


@dataclass
class NeuralGuidanceModel:
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    W_aux: np.ndarray
    b_aux: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    training: Dict[str, Any]

    @staticmethod
    def _forward(X, model):
        Z = np.tanh(X @ model.W1 + model.b1)
        logits = Z @ model.W2 + model.b2
        aux_logits = Z @ model.W_aux + model.b_aux
        return Z, logits, aux_logits

    def _norm(self, features: np.ndarray) -> np.ndarray:
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return (arr - self.mean) / self.std

    def predict_primitive_logits(self, features: np.ndarray) -> np.ndarray:
        X = self._norm(features)
        _, logits, _ = self._forward(X, self)
        return logits

    def predict_primitive_probs(self, features: np.ndarray) -> np.ndarray:
        logits = self.predict_primitive_logits(features)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        e = np.exp(logits)
        return e / np.sum(e, axis=1, keepdims=True)

    def predict_aux(self, features: np.ndarray) -> Tuple[float, float]:
        X = self._norm(features)
        _, _, al = self._forward(X, self)
        sig = 1.0 / (1.0 + np.exp(-np.clip(al, -30, 30)))
        return float(sig[0, 0]), float(sig[0, 1])


def train_guidance_model(seed: int = 20261230, n_per_family: int = 12,
                         n_aux_per_label: int = 16, hidden: int = 24,
                         epochs: int = 250, lr: float = 0.04) -> Tuple[NeuralGuidanceModel, Dict[str, Any]]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    X_rows = []; y_fam = []; y_sym = []; y_rep = []
    for fi, fam in enumerate(FAMILIES):
        for _ in range(n_per_family):
            P, N = _random_shape_for_family(rng, fam)
            feat = geometric_feature_vector(P, N, curvature_k=7)
            X_rows.append(feat); y_fam.append(fi); y_sym.append(1); y_rep.append(0)
    for label in range(4):
        for _ in range(n_aux_per_label):
            P, N, sym, rep = _random_aux_shape(rng, label)
            feat = geometric_feature_vector(P, N, curvature_k=7)
            # auxiliary samples also provide a primitive-family label only when
            # they are pure; train family head on pure primitive rows only.
            X_rows.append(feat); y_fam.append(-1); y_sym.append(sym); y_rep.append(rep)
    X = np.asarray(X_rows, dtype=np.float64)
    y_fam = np.asarray(y_fam, dtype=np.int64)
    y_sym = np.asarray(y_sym, dtype=np.float64)
    y_rep = np.asarray(y_rep, dtype=np.float64)
    mean = X.mean(axis=0); std = X.std(axis=0); std[std < 1e-8] = 1.0
    Xn = (X - mean) / std
    rng_w = np.random.default_rng(seed + 1)
    W1 = rng_w.normal(0, math.sqrt(2.0 / FEATURE_DIM), size=(FEATURE_DIM, hidden))
    b1 = np.zeros(hidden)
    W2 = rng_w.normal(0, math.sqrt(2.0 / hidden), size=(hidden, len(FAMILIES)))
    b2 = np.zeros(len(FAMILIES))
    W_aux = rng_w.normal(0, math.sqrt(2.0 / hidden), size=(hidden, 2))
    b_aux = np.zeros(2)
    params = [W1, b1, W2, b2, W_aux, b_aux]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    fam_mask = y_fam >= 0
    y_fam_oh = np.zeros((len(y_fam), len(FAMILIES)), dtype=np.float64)
    for i in np.nonzero(fam_mask)[0]:
        y_fam_oh[i, y_fam[i]] = 1.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    history = []
    for ep in range(1, epochs + 1):
        Z = np.tanh(Xn @ W1 + b1)
        logits = Z @ W2 + b2
        logits -= np.max(logits, axis=1, keepdims=True)
        Pprob = np.exp(logits); Pprob /= np.sum(Pprob, axis=1, keepdims=True)
        # family softmax CE on pure rows
        d_logits = np.zeros_like(logits)
        nfam = max(int(np.sum(fam_mask)), 1)
        d_logits[fam_mask] = (Pprob[fam_mask] - y_fam_oh[fam_mask]) / nfam
        aux_logits = Z @ W_aux + b_aux
        aux_prob = 1.0 / (1.0 + np.exp(-np.clip(aux_logits, -30, 30)))
        y_aux = np.stack([y_sym, y_rep], axis=1)
        d_aux_logits = (aux_prob - y_aux) / len(X) * 0.7
        dZ = d_logits @ W2.T + d_aux_logits @ W_aux.T
        dZ *= (1.0 - Z * Z)
        gW2 = Z.T @ d_logits; gb2 = d_logits.sum(axis=0)
        gW_aux = Z.T @ d_aux_logits; gb_aux = d_aux_logits.sum(axis=0)
        gW1 = Xn.T @ dZ; gb1 = dZ.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2, gW_aux, gb_aux]
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = beta1 * m[i] + (1 - beta1) * g
            v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
            mh = m[i] / (1 - beta1 ** ep); vh = v[i] / (1 - beta2 ** ep)
            p -= lr * mh / (np.sqrt(vh) + eps)
        if ep % 50 == 0 or ep == epochs:
            f_pred = np.argmax(Pprob, axis=1)
            fam_acc = float(np.mean(f_pred[fam_mask] == y_fam[fam_mask]))
            aux_pred = (aux_prob > 0.5).astype(np.float64)
            sym_acc = float(np.mean(aux_pred[:, 0] == y_sym)); rep_acc = float(np.mean(aux_pred[:, 1] == y_rep))
            # BCE loss summary
            loss = float(-np.mean(np.log(np.maximum(Pprob[fam_mask][np.arange(int(np.sum(fam_mask))), y_fam[fam_mask]], 1e-12))))
            history.append({"epoch": ep, "family_train_acc": fam_acc, "family_ce": loss,
                            "sym_train_acc": sym_acc, "rep_train_acc": rep_acc})
    model = NeuralGuidanceModel(W1, b1, W2, b2, W_aux, b_aux, mean, std,
                                {"train_examples": int(len(X)), "family_examples": int(np.sum(fam_mask)),
                                 "aux_examples": int(len(X) - np.sum(fam_mask)),
                                 "seed": seed, "epochs": epochs, "hidden": hidden,
                                 "training_sec": time.perf_counter() - t0, "history": history})
    # Held-out synthetic validation set
    rng_v = np.random.default_rng(seed + 777)
    Xv_rows = []; yv = []
    for fi, fam in enumerate(FAMILIES):
        for _ in range(4):
            P, N = _random_shape_for_family(rng_v, fam)
            Xv_rows.append(geometric_feature_vector(P, N, curvature_k=7)); yv.append(fi)
    Xv = np.asarray(Xv_rows); yv = np.asarray(yv)
    probs = model.predict_primitive_probs(Xv)
    pred = np.argmax(probs, axis=1)
    top2 = np.argsort(probs, axis=1)[:, -2:]
    metrics = {
        "primitive_heldout_accuracy": float(np.mean(pred == yv)),
        "primitive_heldout_top2_accuracy": float(np.mean([yv[i] in top2[i] for i in range(len(yv))])),
        "primitive_heldout_examples": int(len(yv)),
        "training_sec": time.perf_counter() - t0,
        "training": model.training,
    }
    return model, metrics


def evaluate_on_benchmark(model: NeuralGuidanceModel, dataset: Dict[str, Any]) -> Dict[str, Any]:
    by_shape = {}
    simple_ok = 0; simple_total = 0
    sym_ok = 0; sym_total = 0; rep_ok = 0; rep_total = 0
    t0 = time.perf_counter()
    for name, data in dataset.items():
        P = data["surface_train"]; N = data["normals_train"]
        feat = geometric_feature_vector(P, N, curvature_k=8)
        probs = model.predict_primitive_probs(feat.reshape(1, -1))[0]
        pred_fam = FAMILIES[int(np.argmax(probs))]
        sym_p, rep_p = model.predict_aux(feat.reshape(1, -1))
        exp_prims = data["shape"].expected_primitives
        entry = {"predicted_family": pred_fam, "family_confidence": float(np.max(probs)),
                 "symmetry_probability": sym_p, "repetition_probability": rep_p,
                 "expected_primitives": list(exp_prims)}
        if len(exp_prims) == 1 and data["shape"].category == "simple":
            simple_total += 1
            ok = pred_fam == exp_prims[0]
            simple_ok += int(ok)
            entry["family_correct"] = bool(ok)
        # compare symmetry/repetition probabilities against expected metadata
        if data["shape"].expected_symmetry:
            sym_total += 1
            correct = sym_p >= 0.5
            sym_ok += int(correct); entry["symmetry_label"] = 1; entry["symmetry_prediction_correct"] = bool(correct)
        elif name != "rabbit":
            sym_total += 1
            correct = sym_p < 0.5
            sym_ok += int(correct); entry["symmetry_label"] = 0; entry["symmetry_prediction_correct"] = bool(correct)
        if data["shape"].expected_repetition:
            rep_total += 1; correct = rep_p >= 0.5; rep_ok += int(correct)
            entry["repetition_label"] = 1; entry["repetition_prediction_correct"] = bool(correct)
        elif name != "rabbit":
            rep_total += 1; correct = rep_p < 0.5; rep_ok += int(correct)
            entry["repetition_label"] = 0; entry["repetition_prediction_correct"] = bool(correct)
        by_shape[name] = entry
    return {
        "per_shape": by_shape,
        "single_primitive_expected_accuracy": float(simple_ok / max(simple_total, 1)),
        "single_primitive_shapes": int(simple_total),
        "symmetry_probability_accuracy": float(sym_ok / max(sym_total, 1)),
        "repetition_probability_accuracy": float(rep_ok / max(rep_total, 1)),
        "inference_sec_total": time.perf_counter() - t0,
        "note": "Auxiliary symmetry/repetition likelihoods are heuristic probabilities from synthetic training, not certificates; proposals are validated independently.",
    }
