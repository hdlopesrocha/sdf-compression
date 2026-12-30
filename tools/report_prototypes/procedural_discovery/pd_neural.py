#!/usr/bin/env python3
"""Offline neural guidance for procedural discovery (Prompt 15).

A small NumPy MLP is trained offline on synthetic analytic primitive surface
clouds to predict which primitive family best explains a local surface patch.
Guidance is used only to order/restrict candidate primitive fitting during
offline discovery.  No neural weights or neural inference are serialized into
the discovered procedural program or used at render/evaluation time.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(HERE), str(ROOT / "tools" / "report_prototypes" / "structure")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sdf_grammar as sg
import pd_discovery as disc

OPS = ["sphere", "ellipsoid", "box", "rounded_box", "capsule", "cylinder", "cone", "torus"]
OP_TO_IDX = {op: i for i, op in enumerate(OPS)}


def cloud_features(P: np.ndarray, N: Optional[np.ndarray] = None) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    if len(P) < 4:
        return np.zeros(20, dtype=np.float64)
    if N is None:
        N = disc._unit_fd(lambda Q: np.zeros(len(Q)), P) if False else None
    c = P.mean(axis=0)
    X = P - c
    cov = X.T @ X / max(len(P), 1)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 0.0)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    ext = np.ptp(P, axis=0)
    ext_sorted = np.sort(ext)[::-1]
    s = max(float(np.sum(ext)), 1e-6)
    r = np.linalg.norm(X, axis=1)
    feats = [
        ext[0] / s, ext[1] / s, ext[2] / s,
        ext_sorted[0] / s, ext_sorted[1] / s, ext_sorted[2] / s,
        float(np.sqrt(vals[0]) / s), float(np.sqrt(vals[1]) / s), float(np.sqrt(vals[2]) / s),
        float(vals[1] / max(vals[0], 1e-12)), float(vals[2] / max(vals[0], 1e-12)),
        float(np.mean(r) / s), float(np.std(r) / s),
        float(np.percentile(r, 90) - np.percentile(r, 10)) / s,
        float(np.percentile(ext, 90) / max(np.percentile(ext, 10), 1e-6)),
        0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    arr = np.asarray(feats, dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _sample_primitive_surface(op: str, params: Sequence[float], rng: np.random.Generator,
                              n: int = 72) -> Optional[np.ndarray]:
    lo = np.array([-0.55, -0.55, -0.55]); hi = np.array([0.55, 0.55, 0.55])
    if op == "sphere":
        c = np.asarray(params[:3]); r = float(params[3])
        dirs = rng.normal(size=(n, 3)); dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        return c[None, :] + r * dirs
    if op == "torus":
        c = np.asarray(params[:3]); Rmaj = float(params[7]); r = float(params[8])
        R = sg.quat_to_matrix(params[3:7])
        u = rng.uniform(0, 2 * math.pi, n); v = rng.uniform(0, 2 * math.pi, n)
        rad = Rmaj + r * np.cos(v)
        loc = np.stack([rad * np.cos(u), r * np.sin(v), rad * np.sin(u)], axis=1)
        return c[None, :] + loc @ R.T
    # generic Newton projection from random points near the primitive center
    cp = sg.canonical_primitive_params(op, params)
    center = np.asarray(cp[:3], dtype=np.float64)
    P = center[None, :] + rng.normal(scale=0.28, size=(n * 3, 3))
    P = np.clip(P, lo, hi)
    for _ in range(10):
        f, g = sg.primitive_value_grad(op, cp, P)
        gn2 = np.maximum(np.sum(g * g, axis=1), 1e-8)
        step = np.clip(f / gn2, -0.15, 0.15)
        P = np.clip(P - step[:, None] * g, lo, hi)
    f, _ = sg.primitive_value_grad(op, cp, P)
    good = np.abs(f) < 0.02
    P = P[good]
    if len(P) < max(12, n // 3):
        return None
    if len(P) > n:
        idx = rng.choice(len(P), size=n, replace=False)
        P = P[idx]
    return P


def _random_params(op: str, rng: np.random.Generator) -> Tuple[float, ...]:
    c = rng.uniform(-0.22, 0.22, size=3)
    q = sg.normalize_quat(rng.normal(size=4))
    if op == "sphere":
        return tuple(c.tolist()) + (float(rng.uniform(0.07, 0.25)),)
    if op == "ellipsoid":
        rs = np.sort(rng.uniform(0.06, 0.26, size=3))[::-1]
        return tuple(c.tolist()) + tuple(q) + tuple(rs.tolist())
    if op == "box":
        h = rng.uniform(0.07, 0.24, size=3)
        return tuple(c.tolist()) + tuple(q) + tuple(h.tolist())
    if op == "rounded_box":
        h = rng.uniform(0.09, 0.24, size=3)
        rr = float(rng.uniform(0.008, 0.6 * min(h)))
        return tuple(c.tolist()) + tuple(q) + tuple(h.tolist()) + (rr,)
    if op == "capsule":
        return tuple(c.tolist()) + tuple(q) + (float(rng.uniform(0.06, 0.28)), float(rng.uniform(0.025, 0.10)))
    if op == "cylinder":
        return tuple(c.tolist()) + tuple(q) + (float(rng.uniform(0.07, 0.25)), float(rng.uniform(0.04, 0.18)))
    if op == "cone":
        return tuple(c.tolist()) + tuple(q) + (float(rng.uniform(0.08, 0.24)), float(rng.uniform(0.03, 0.17)), float(rng.uniform(0.03, 0.17)))
    if op == "torus":
        return tuple(c.tolist()) + tuple(q) + (float(rng.uniform(0.13, 0.26)), float(rng.uniform(0.025, 0.075)))
    raise ValueError(op)


def generate_synthetic_dataset(seed: int = 20261230, n_per_class: int = 90) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    X, y, meta = [], [], []
    attempts = 0
    per_class = {op: 0 for op in OPS}
    while any(v < n_per_class for v in per_class.values()) and attempts < n_per_class * len(OPS) * 12:
        attempts += 1
        op = OPS[attempts % len(OPS)]
        if per_class[op] >= n_per_class:
            continue
        params = _random_params(op, rng)
        try:
            P = _sample_primitive_surface(op, params, rng, n=64)
        except Exception:
            P = None
        if P is None or len(P) < 24:
            continue
        feat = cloud_features(P)
        if not np.all(np.isfinite(feat)):
            continue
        X.append(feat); y.append(OP_TO_IDX[op]); meta.append({"op": op, "points": int(len(P))})
        per_class[op] += 1
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    perm = rng.permutation(len(y))
    n_train = int(0.75 * len(y))
    tr, te = perm[:n_train], perm[n_train:]
    return {"X_train": X[tr], "y_train": y[tr], "X_test": X[te], "y_test": y[te],
            "per_class": per_class, "attempts": attempts, "ops": list(OPS),
            "train_size": len(tr), "test_size": len(te)}


class MLPClassifier:
    def __init__(self, n_in: int, n_hidden: int = 32, n_out: int = 8, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(scale=math.sqrt(2.0 / n_in), size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(scale=math.sqrt(2.0 / n_hidden), size=(n_hidden, n_out))
        self.b2 = np.zeros(n_out)
        self.mean = np.zeros(n_in); self.std = np.ones(n_in)
        self.n_in = n_in; self.n_hidden = n_hidden; self.n_out = n_out

    def _norm(self, X):
        return (X - self.mean[None, :]) / self.std[None, :]

    def forward(self, X):
        Xn = self._norm(X)
        z1 = Xn @ self.W1 + self.b1
        h = np.maximum(z1, 0.0)
        logits = h @ self.W2 + self.b2
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)
        return h, probs

    def predict_proba(self, X):
        if len(X) == 0:
            return np.zeros((0, self.n_out))
        _, p = self.forward(np.asarray(X, dtype=np.float64))
        return p

    def fit(self, X, y, epochs: int = 90, batch: int = 32, lr: float = 0.02,
            weight_decay: float = 1e-4, seed: int = 0):
        X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
        self.mean = X.mean(axis=0); self.std = X.std(axis=0); self.std[self.std < 1e-6] = 1.0
        Xn = self._norm(X)
        n = len(y)
        rng = np.random.default_rng(seed)
        mW1 = np.zeros_like(self.W1); vW1 = np.zeros_like(self.W1)
        mb1 = np.zeros_like(self.b1); vb1 = np.zeros_like(self.b1)
        mW2 = np.zeros_like(self.W2); vW2 = np.zeros_like(self.W2)
        mb2 = np.zeros_like(self.b2); vb2 = np.zeros_like(self.b2)
        t = 0; beta1 = 0.9; beta2 = 0.999; eps = 1e-8
        history = []
        for ep in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch):
                idx = perm[start:start + batch]
                xb = Xn[idx]; yb = y[idx]; bs = len(idx)
                z1 = xb @ self.W1 + self.b1
                h = np.maximum(z1, 0.0)
                logits = h @ self.W2 + self.b2
                logits -= logits.max(axis=1, keepdims=True)
                exp = np.exp(logits); probs = exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)
                dlog = probs.copy(); dlog[np.arange(bs), yb] -= 1.0; dlog /= bs
                gW2 = h.T @ dlog + weight_decay * self.W2; gb2 = dlog.sum(axis=0)
                dh = (dlog @ self.W2.T) * (z1 > 0.0)
                gW1 = xb.T @ dh + weight_decay * self.W1; gb1 = dh.sum(axis=0)
                t += 1
                for param, grad, m, v in ((self.W1, gW1, mW1, vW1), (self.b1, gb1, mb1, vb1),
                                           (self.W2, gW2, mW2, vW2), (self.b2, gb2, mb2, vb2)):
                    m *= beta1; m += (1 - beta1) * grad
                    v *= beta2; v += (1 - beta2) * (grad * grad)
                    mhat = m / (1 - beta1 ** t); vhat = v / (1 - beta2 ** t)
                    param -= lr * mhat / (np.sqrt(vhat) + eps)
            if ep % 10 == 0 or ep == epochs - 1:
                p = self.predict_proba(X)
                acc = float(np.mean(np.argmax(p, axis=1) == y))
                loss = float(-np.mean(np.log(np.maximum(p[np.arange(n), y], 1e-12))))
                history.append({"epoch": ep, "train_accuracy": acc, "train_loss": loss})
        return history

    def parameter_count(self) -> int:
        return int(self.W1.size + self.b1.size + self.W2.size + self.b2.size)

    def param_bytes_fp32(self) -> int:
        return int(self.parameter_count() * 4)


def train_guidance_model(seed: int = 20261230, n_per_class: int = 90,
                         epochs: int = 90) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ds = generate_synthetic_dataset(seed=seed, n_per_class=n_per_class)
    model = MLPClassifier(ds["X_train"].shape[1], n_hidden=32, n_out=len(OPS), seed=seed + 1)
    history = model.fit(ds["X_train"], ds["y_train"], epochs=epochs, batch=32, lr=0.02, seed=seed + 2)
    probs = model.predict_proba(ds["X_test"])
    y_test = ds["y_test"]
    pred = np.argmax(probs, axis=1)
    top1 = float(np.mean(pred == y_test))
    top3 = float(np.mean([y_test[i] in np.argsort(probs[i])[-3:] for i in range(len(y_test))]))
    cm = np.zeros((len(OPS), len(OPS)), dtype=int)
    for i in range(len(y_test)):
        cm[y_test[i], pred[i]] += 1
    return {
        "model": model, "ops": list(OPS), "train_size": int(ds["train_size"]),
        "test_size": int(ds["test_size"]), "per_class": ds["per_class"],
        "synthetic_attempts": ds["attempts"], "history": history,
        "synthetic_test_top1_accuracy": top1, "synthetic_test_top3_accuracy": top3,
        "confusion_matrix": cm.tolist(),
        "parameter_count": model.parameter_count(),
        "parameter_bytes_fp32": model.param_bytes_fp32(),
        "train_time_sec": time.perf_counter() - t0,
        "runtime_neural_parameters_in_program": 0,
        "seed": seed, "n_per_class": n_per_class, "epochs": epochs,
    }


def evaluate_benchmark_guidance(dataset: Dict[str, Any], model: MLPClassifier) -> Dict[str, Any]:
    rows = []
    hits1 = []; hits3 = []
    for name in dataset["shape_names"]:
        sp = dataset["shapes"][name]
        meta = dataset["metadata"][name]
        P = np.concatenate([sp["train"]["surface_P"], sp["surface_fit"]["P"]], axis=0)
        feat = cloud_features(P)
        probs = model.predict_proba(feat[None, :])[0]
        order = list(np.argsort(probs)[::-1])
        top_ops = [OPS[int(i)] for i in order]
        expected = list(meta.get("expected_primitives", []) or [])
        hit1 = None; hit3 = None
        if expected:
            hit1 = bool(all(e in top_ops[:1] for e in expected)) or bool(any(e == top_ops[0] for e in expected))
            hit3 = bool(any(e in top_ops[:3] for e in expected)) or bool(all(e in top_ops for e in expected))
            hits1.append(1.0 if hit3 else 0.0)
            hits3.append(1.0 if hit3 else 0.0)
        rows.append({
            "shape": name, "expected_primitives": expected,
            "top_ops": top_ops[:5], "top_probs": [float(probs[i]) for i in order[:5]],
            "hit_top1": hit1, "hit_top3": hit3,
        })
    labeled = [r for r in rows if r["expected_primitives"]]
    top1_cov = float(np.mean([r["hit_top1"] for r in labeled])) if labeled else None
    top3_cov = float(np.mean([r["hit_top3"] for r in labeled])) if labeled else None
    return {"rows": rows, "labeled_shapes": len(labeled),
            "labeled_top1_coverage": top1_cov, "labeled_top3_coverage": top3_cov}


def guidance_priority(model: MLPClassifier, P: np.ndarray) -> Dict[str, float]:
    probs = model.predict_proba(cloud_features(P)[None, :])[0]
    return {op: float(probs[i]) for i, op in enumerate(OPS)}
