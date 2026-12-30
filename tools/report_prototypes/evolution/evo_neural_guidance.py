#!/usr/bin/env python3
"""Offline neural mutation guidance trained from actual evolutionary results.

A lightweight deterministic NumPy MLP learns from measured parent->child
fitness changes produced by pilot evolution runs: it predicts mutation success
probability and relative improvement from geometry descriptors, parent program
features and mutation context.  It is used only during offline compression
search; no neural model or inference is included in exported SDF programs.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STRUCT = ROOT / "tools" / "report_prototypes" / "structure"
for p in (HERE, STRUCT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import structural_mutations as sm
import numerical_mutations as nm

GEOM_FEATURE_DIM = 21
PROGRAM_FEATURE_DIM = 15
MUTATION_TYPES = sm.ALL_STRUCTURAL_OPS + nm.NUMERICAL_OPS
FAMILIES = ["sphere", "ellipsoid", "box", "rounded_box", "capsule",
            "cylinder", "cone", "torus", "plane"]


def mutation_feature_vector(geom_vec: Sequence[float], rec: Optional[Dict[str, Any]],
                            mutation_type: str, ops: Sequence[str] = MUTATION_TYPES,
                            family: Optional[str] = None) -> np.ndarray:
    g = list(geom_vec) if geom_vec is not None else [0.0] * GEOM_FEATURE_DIM
    if len(g) < GEOM_FEATURE_DIM:
        g = g + [0.0] * (GEOM_FEATURE_DIM - len(g))
    g = g[:GEOM_FEATURE_DIM]
    r = rec or {}
    field = float(r.get("field_rmse", 0.2))
    progf = [
        float(r.get("primitives", 1)), float(r.get("combines", 0)),
        float(r.get("transforms", 0)), float(r.get("residuals", 0)),
        float(r.get("definitions", 0)), float(r.get("calls", 0)),
        float(r.get("flat_nodes", 1)), float(r.get("instructions", 1)),
        float(r.get("bytes", 100)) / 1000.0, field,
        float(r.get("surface_rmse", field * 0.8)),
        float(r.get("normal_deg", 30.0)) / 90.0,
        float(r.get("gpu_ns", 0.2)), float(r.get("residual_fraction_bytes", 0.0)),
        1.0 if r.get("feasible", True) else 0.0,
    ]
    onehot = [1.0 if op == mutation_type else 0.0 for op in ops]
    fam = [1.0 if f == family else 0.0 for f in FAMILIES]
    return np.asarray(g + progf + onehot + fam, dtype=np.float64)


@dataclass
class EvolutionNeuralModel:
    mean: np.ndarray
    std: np.ndarray
    W1: np.ndarray
    b1: np.ndarray
    Wp: np.ndarray
    bp: np.ndarray
    Wd: np.ndarray
    bd: np.ndarray
    ops: List[str]
    training: Dict[str, Any]
    family_success: Dict[str, float]
    op_prior: Dict[str, float] = None
    prediction_mode: str = "mlp"

    def __post_init__(self):
        if self.op_prior is None:
            self.op_prior = {}
        if self.prediction_mode not in ("mlp", "prior", "blend"):
            self.prediction_mode = "mlp"

    def _norm(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return (X - self.mean[None, :]) / self.std[None, :]

    def _mlp_raw(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Xn = self._norm(X)
        Z = np.tanh(Xn @ self.W1 + self.b1)
        logit_p = Z @ self.Wp + self.bp
        p = 1.0 / (1.0 + np.exp(-np.clip(logit_p, -30, 30)))
        d = np.tanh(Z @ self.Wd + self.bd)
        return p[:, 0], d[:, 0], logit_p[:, 0]

    def _prior_array(self, X: np.ndarray) -> np.ndarray:
        # recover mutation one-hot block from feature vector (after geom+program dims)
        start = GEOM_FEATURE_DIM + PROGRAM_FEATURE_DIM
        ops = self.ops
        prior = np.full(len(X), 0.25, dtype=np.float64)
        for i in range(len(X)):
            seg = X[i, start:start + len(ops)]
            if len(seg) and np.max(seg) > 0.5:
                op = ops[int(np.argmax(seg))]
                prior[i] = float(self.op_prior.get(op, 0.25))
        return prior

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        p_mlp, d, logit_p = self._mlp_raw(X)
        prior = np.clip(self._prior_array(X), 0.01, 0.99)
        logit_prior = np.log(prior / (1.0 - prior))
        if self.prediction_mode == "prior":
            p = prior
        elif self.prediction_mode == "blend":
            p = 1.0 / (1.0 + np.exp(-np.clip(0.45 * logit_p + 0.55 * logit_prior, -30, 30)))
        else:
            p = p_mlp
        return p, d

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.predict(X)[0]

    def propose_mutation(self, geom_vec: Sequence[float], rec: Optional[Dict[str, Any]],
                         available_ops: Sequence[str], rng: np.random.Generator,
                         exploration: float = 0.22) -> Tuple[str, Dict[str, Any]]:
        rows = [mutation_feature_vector(geom_vec, rec, op, self.ops) for op in available_ops]
        X = np.stack(rows)
        p, d = self.predict(X)
        # expected utility score combines improvement probability and expected gain
        score = np.log(np.clip(p, 1e-4, 1.0)) + 0.7 * np.maximum(d, -0.2)
        score = score - max(score.max(), 0.0)
        logits = score / 0.35
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        # epsilon exploration ensures deterministic alternatives always remain possible
        if rng.random() < exploration:
            idx = int(rng.integers(0, len(available_ops)))
        else:
            idx = int(rng.choice(len(available_ops), p=probs))
        op = available_ops[idx]
        return op, {"predicted_probability": float(p[idx]), "predicted_delta": float(d[idx]),
                    "confidence": float(abs(p[idx] - 0.5) * 2.0), "sampled_probability": float(probs[idx])}

    def propose_primitive_family(self, geom_vec: Sequence[float], rng: np.random.Generator,
                                 avoid: Optional[str] = None) -> str:
        fams = [f for f in FAMILIES if f != avoid and f != "plane"]
        scores = np.asarray([self.family_success.get(f, 0.0) for f in fams], dtype=np.float64)
        # softmax over empirical improvement weights + uniform floor
        logits = scores / max(float(np.std(scores)) + 1e-6, 1e-6)
        logits = np.clip(logits, -4.0, 4.0) * 0.8
        prob = np.exp(logits - logits.max()); prob /= prob.sum()
        # blend 20% uniform for exploration
        prob = 0.8 * prob + 0.2 / len(fams)
        return str(fams[int(rng.choice(len(fams), p=prob))])

    def family_probabilities(self) -> Dict[str, float]:
        vals = np.asarray([self.family_success.get(f, 0.0) for f in FAMILIES])
        logits = (vals - vals.max()) / max(float(np.std(vals)), 1e-6) * 0.8
        p = np.exp(np.clip(logits, -4, 4)); p /= p.sum()
        return {f: float(p[i]) for i, f in enumerate(FAMILIES)}


def train_evolution_model(logs: Sequence[Dict[str, Any]], ops: Sequence[str] = MUTATION_TYPES,
                          seed: int = 20261230, hidden: int = 18, epochs: int = 180,
                          lr: float = 0.03, val_fraction: float = 0.25) -> Tuple[EvolutionNeuralModel, Dict[str, Any]]:
    """Train neural mutation guidance from measured parent/child changes."""
    t0 = time.perf_counter()
    if not logs:
        raise ValueError("no pilot logs")
    X_rows, y_imp, y_delta, shapes = [], [], [], []
    for rec in logs:
        X_rows.append(mutation_feature_vector(rec["geometry_features"], rec.get("parent_record"),
                                              rec["mutation_type"], ops, rec.get("family")))
        y_imp.append(1.0 if rec.get("improved", False) else 0.0)
        y_delta.append(float(np.clip(rec.get("relative_improvement", 0.0), -1.0, 1.0)))
        shapes.append(rec.get("shape", ""))
    X = np.asarray(X_rows, dtype=np.float64)
    yi = np.asarray(y_imp, dtype=np.float64)
    yd = np.asarray(y_delta, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(X)
    # split by deterministic hash/shape grouping to test generalization
    uniq = sorted(set(shapes))
    val_shapes = set(uniq[:: max(2, len(uniq) // 4)]) if len(uniq) > 1 else set()
    val_mask = np.asarray([s in val_shapes for s in shapes], dtype=bool)
    if int(val_mask.sum()) < max(2, n // 6):
        idx = rng.permutation(n); nv = max(2, int(n * val_fraction))
        val_mask = np.zeros(n, dtype=bool); val_mask[idx[:nv]] = True
    train_mask = ~val_mask
    mean = X[train_mask].mean(axis=0); std = X[train_mask].std(axis=0); std[std < 1e-8] = 1.0
    Xn = (X - mean[None, :]) / std[None, :]
    d = X.shape[1]
    W1 = rng.normal(0, math.sqrt(2.0 / d), size=(d, hidden)); b1 = np.zeros(hidden)
    Wp = rng.normal(0, math.sqrt(2.0 / hidden), size=(hidden, 1)); bp = np.zeros(1)
    Wd = rng.normal(0, math.sqrt(2.0 / hidden), size=(hidden, 1)); bd = np.zeros(1)
    params = [W1, b1, Wp, bp, Wd, bd]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    pos_weight = float(max(1.0, (1.0 - yi[train_mask].mean()) / max(yi[train_mask].mean(), 1e-3)))
    ntr = max(int(train_mask.sum()), 1)
    history = []
    for ep in range(1, epochs + 1):
        Z = np.tanh(Xn @ W1 + b1)
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ Wp + bp, -30, 30)))
        dpa = np.tanh(Z @ Wd + bd)
        # weighted BCE + regression loss on train only
        pv = np.clip(p[:, 0], 1e-7, 1 - 1e-7)
        w = np.where(yi > 0.5, pos_weight, 1.0) * train_mask
        dl_p = (pv - yi) * w / max(w.sum(), 1.0)
        dl_d = (dpa[:, 0] - yd) * train_mask / ntr * 0.7
        dZ = (dl_p[:, None] * Wp.T + dl_d[:, None] * Wd.T) * (1.0 - Z * Z)
        gW1 = Xn.T @ dZ; gb1 = dZ.sum(axis=0)
        gWp = Z.T @ dl_p[:, None]; gbp = np.array([dl_p.sum()])
        gWd = Z.T @ dl_d[:, None]; gbd = np.array([dl_d.sum()])
        grads = [gW1, gb1, gWp, gbp, gWd, gbd]
        for i, (prm, gr) in enumerate(zip(params, grads)):
            m[i] = beta1 * m[i] + (1 - beta1) * gr
            v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
            mh = m[i] / (1 - beta1 ** ep); vh = v[i] / (1 - beta2 ** ep)
            prm -= lr * mh / (np.sqrt(vh) + eps)
        if ep % 45 == 0 or ep == epochs:
            p_all = 1.0 / (1.0 + np.exp(-np.clip(np.tanh(Xn @ W1 + b1) @ Wp + bp, -30, 30)))[:, 0]
            da = np.tanh(np.tanh(Xn @ W1 + b1) @ Wd + bd)[:, 0]
            history.append({
                "epoch": ep,
                "train_brier": float(np.mean((p_all[train_mask] - yi[train_mask]) ** 2)),
                "val_brier": float(np.mean((p_all[val_mask] - yi[val_mask]) ** 2)) if val_mask.any() else None,
                "train_accuracy": float(np.mean((p_all[train_mask] > 0.5) == (yi[train_mask] > 0.5))),
                "val_accuracy": float(np.mean((p_all[val_mask] > 0.5) == (yi[val_mask] > 0.5))) if val_mask.any() else None,
            })
    # family success statistics from actual measured improvements
    fam_score: Dict[str, float] = {}
    fam_n: Dict[str, int] = {}
    for rec in logs:
        fam = rec.get("family")
        if fam:
            fam_n[fam] = fam_n.get(fam, 0) + 1
            fam_score[fam] = fam_score.get(fam, 0.0) + (float(rec.get("relative_improvement", 0.0)) if rec.get("improved", False) else 0.0)
    fam_mean = {f: fam_score.get(f, 0.0) / max(fam_n.get(f, 1), 1) for f in FAMILIES}
    op_counts: Dict[str, int] = {}
    op_improved: Dict[str, int] = {}
    op_gain: Dict[str, float] = {}
    for rec in logs:
        op = rec.get("mutation_type")
        if not op:
            continue
        op_counts[op] = op_counts.get(op, 0) + 1
        if rec.get("improved", False):
            op_improved[op] = op_improved.get(op, 0) + 1
            op_gain[op] = op_gain.get(op, 0.0) + max(float(rec.get("relative_improvement", 0.0)), 0.0)
    op_prior = {}
    for op in ops:
        n = op_counts.get(op, 0); k = op_improved.get(op, 0)
        op_prior[op] = float((k + 0.35) / (n + 1.4))
    model = EvolutionNeuralModel(mean, std, W1, b1, Wp, bp, Wd, bd, list(ops), {}, fam_mean,
                                 op_prior=op_prior, prediction_mode="mlp")
    # choose among MLP / empirical bandit prior / blend using held-out validation
    def eval_mode(mode):
        model.prediction_mode = mode
        p_m, d_m = model.predict(X)
        if np.any(val_mask):
            yv = yi[val_mask]; pv = p_m[val_mask]
            acc = float(np.mean((pv > 0.5) == (yv > 0.5)))
            brier = float(np.mean((pv - yv) ** 2))
            return (brier, -acc, mode)
        return (float(np.mean((p_m - yi) ** 2)), 0.0, mode)
    mode_rank = [eval_mode(m) for m in ("mlp", "prior", "blend")]
    mode_rank.sort(key=lambda x: x[0])
    chosen_mode = mode_rank[0][2]
    model.prediction_mode = chosen_mode
    p_pred, d_pred = model.predict(X)
    train_m = train_mask; val_m = val_mask
    def metrics(mask):
        if not np.any(mask):
            return {"rows": 0}
        yt = yi[mask] > 0.5; pp = p_pred[mask] > 0.5
        prev = float(np.mean(yt))
        acc = float(np.mean(pp == yt))
        brier = float(np.mean((p_pred[mask] - yi[mask]) ** 2))
        # expected improvement sign/correlation
        try:
            corr = float(np.corrcoef(d_pred[mask], yd[mask])[0, 1]) if np.std(d_pred[mask]) > 1e-9 else 0.0
        except Exception:
            corr = 0.0
        mae = float(np.mean(np.abs(d_pred[mask] - yd[mask])))
        return {"rows": int(mask.sum()), "positive_rate": prev,
                "majority_baseline_accuracy": float(max(prev, 1.0 - prev)),
                "accuracy": acc, "brier": brier, "delta_correlation": corr,
                "delta_mae": mae}
    training = {
        "examples": int(n), "train_rows": int(train_m.sum()), "val_rows": int(val_m.sum()),
        "train": metrics(train_m), "validation": metrics(val_m),
        "training_sec": float(time.perf_counter() - t0), "epochs": int(epochs),
        "hidden_units": int(hidden), "feature_dim": int(d),
        "positive_weight": pos_weight, "history": history,
        "val_shapes": sorted(val_shapes),
        "prediction_mode_selected": chosen_mode,
        "mode_validation_ranking": [{"mode": m, "brier": b, "neg_acc": a} for b, a, m in mode_rank],
        "op_counts": op_counts, "op_improved": op_improved, "op_prior": op_prior,
        "family_success_counts": fam_n,
        "family_mean_improvement": fam_mean,
        "note": "Trained on measured parent->child changes from training-shape pilot evolutions; heuristic probabilities are not certificates; runtime programs contain no neural inference.",
    }
    model.training = training
    # calibration of confidence on validation rows
    if np.any(val_m):
        conf = np.abs(p_pred[val_m] - 0.5) * 2.0
        acc = (p_pred[val_m] > 0.5) == (yi[val_m] > 0.5)
        hi = conf >= 0.5
        training["confidence_calibration"] = {
            "high_confidence_fraction": float(np.mean(hi)),
            "high_confidence_accuracy": float(np.mean(acc[hi])) if np.any(hi) else None,
            "low_confidence_accuracy": float(np.mean(acc[~hi])) if np.any(~hi) else None,
        }
    return model, training


def save_neural_model(model: EvolutionNeuralModel, path: Path | str) -> None:
    import json
    payload = {
        "schema": "evolution-neural-guidance-v1",
        "ops": model.ops,
        "training": model.training,
        "family_success": model.family_success,
        "op_prior": model.op_prior,
        "prediction_mode": model.prediction_mode,
        "arrays": {k: getattr(model, k).tolist() for k in
                   ("mean", "std", "W1", "b1", "Wp", "bp", "Wd", "bd")},
    }
    Path(path).write_text(json.dumps(payload, indent=2))


def load_neural_model(path: Path | str) -> EvolutionNeuralModel:
    import json
    d = json.loads(Path(path).read_text())
    arr = {k: np.asarray(v, dtype=np.float64) for k, v in d["arrays"].items()}
    return EvolutionNeuralModel(arr["mean"], arr["std"], arr["W1"], arr["b1"],
                                arr["Wp"], arr["bp"], arr["Wd"], arr["bd"],
                                d["ops"], d.get("training", {}), d.get("family_success", {}),
                                op_prior=d.get("op_prior", {}), prediction_mode=d.get("prediction_mode", "mlp"))
