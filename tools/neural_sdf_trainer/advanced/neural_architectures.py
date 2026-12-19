"""Optional training-time neural architectures: SIREN, multi-resolution hash MLP, ensemble.

All models are pure NumPy and deterministic.  They provide a common state_dict and
input-gradient interface compatible with the existing NeuralSDFField wrapper.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..neural import featurize


def _siren_activation(z: np.ndarray) -> np.ndarray:
    return np.sin(z)


def _siren_activation_deriv(z: np.ndarray) -> np.ndarray:
    return np.cos(z)


class _DenseMixin:
    """Shared Adam/forward/loss logic for tanh and sine dense backbones."""
    activation: str = "tanh"
    analytic_input_grad: bool = True
    aux_normal_head: bool = True

    def _forward_acts(self, X: np.ndarray) -> List[np.ndarray]:
        acts = [X]
        h = X
        for i in range(len(self.W)):
            z = h @ self.W[i] + self.b[i]
            omega = float(self.omegas[i]) if hasattr(self, "omegas") else 1.0
            if i < len(self.W) - 1:
                h = math.sin(omega * z) if self.activation == "sin" else np.sin(z) if self.activation == "snake" else np.tanh(z)
            else:
                h = z
            acts.append(h if i < len(self.W) - 1 else z)
        return acts

    def _activation_deriv(self, layer: int, pre: Optional[np.ndarray], post: np.ndarray) -> np.ndarray:
        if self.activation == "sin":
            omega = float(self.omegas[layer]) if hasattr(self, "omegas") else 1.0
            if pre is not None:
                return omega * np.cos(omega * pre)
            return omega * np.cos(np.arcsin(np.clip(post, -1.0, 1.0)))
        return 1.0 - np.tanh(pre) ** 2 if pre is not None else 1.0 - post * post

    def _forward(self, X: np.ndarray) -> List[np.ndarray]:
        # Match NumpyMLP's act convention: acts[0]=input, acts[i+1]=post-activation for hidden
        # layers and pre-activation (linear output) for the last layer.
        acts = [X]
        h = X
        for i in range(len(self.W)):
            z = h @ self.W[i] + self.b[i]
            if i < len(self.W) - 1:
                omega = float(self.omegas[i]) if hasattr(self, "omegas") else 1.0
                h = np.sin(omega * z) if self.activation == "sin" else np.tanh(z)
                acts.append(h)
            else:
                acts.append(z)
        return acts

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._forward(np.asarray(X, dtype=np.float64))[-1]

    def predict_and_grad_input(self, X: np.ndarray, output_index: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        acts = self._forward(X)
        out = acts[-1]
        grads = np.zeros_like(X)
        if out.shape[1] <= output_index:
            return out, grads
        delta = np.zeros_like(out)
        delta[:, output_index] = 1.0
        for i in range(len(self.W) - 1, -1, -1):
            if i < len(self.W) - 1:
                pre = acts[i] @ self.W[i] + self.b[i] if self.activation == "sin" else None
                if self.activation == "sin":
                    omega = float(self.omegas[i]) if hasattr(self, "omegas") else 1.0
                    delta = delta * omega * np.cos(omega * pre)
                else:
                    delta = delta * (1.0 - acts[i + 1] ** 2)
            contrib = delta @ self.W[i].T
            if i == 0:
                grads = contrib
            else:
                delta = contrib
        return out, grads

    def _backprop(self, acts: List[np.ndarray], dOut: np.ndarray, l2: float = 0.0):
        grads = []
        d = dOut
        for i in range(len(self.W) - 1, -1, -1):
            if i < len(self.W) - 1:
                if self.activation == "sin":
                    omega = float(self.omegas[i]) if hasattr(self, "omegas") else 1.0
                    # Reconstruct pre-activation from post activation only approximately; store
                    # pre-activations in acts for speed via _forward_cache below.
                    d = d * omega * np.cos(acts[i + 1] * 0.0 + self._last_pre[i])
                else:
                    d = d * (1.0 - acts[i + 1] ** 2)
            gW = acts[i].T @ d + l2 * self.W[i]
            gb = np.sum(d, axis=0)
            grads.append((gW, gb))
            if i > 0:
                d = d @ self.W[i].T
        grads.reverse()
        return grads

    def _forward_cache(self, X: np.ndarray):
        acts = [X]
        pres = []
        h = X
        for i in range(len(self.W)):
            z = h @ self.W[i] + self.b[i]
            pres.append(z)
            if i < len(self.W) - 1:
                omega = float(self.omegas[i]) if hasattr(self, "omegas") else 1.0
                h = np.sin(omega * z) if self.activation == "sin" else np.tanh(z)
                acts.append(h)
            else:
                acts.append(z)
        self._last_pre = pres
        return acts

    def _backprop_cached(self, acts: List[np.ndarray], dOut: np.ndarray, l2: float = 0.0):
        grads = []
        d = dOut
        for i in range(len(self.W) - 1, -1, -1):
            if i < len(self.W) - 1:
                pre = self._last_pre[i]
                if self.activation == "sin":
                    omega = float(self.omegas[i]) if hasattr(self, "omegas") else 1.0
                    d = d * omega * np.cos(omega * pre)
                else:
                    d = d * (1.0 - np.tanh(pre) ** 2)
            gW = acts[i].T @ d + l2 * self.W[i]
            gb = np.sum(d, axis=0)
            grads.append((gW, gb))
            if i > 0:
                d = d @ self.W[i].T
        grads.reverse()
        return grads


class NumpySIREN(_DenseMixin):
    """Sinusoidal representation network (SIREN) with deterministic initialization."""

    def __init__(self, input_dim: int, hidden: int = 32, output_dim: int = 4,
                 layers: int = 2, first_omega: float = 20.0, hidden_omega: float = 1.0,
                 seed: int = 42):
        self.dims = [int(input_dim)] + [int(hidden)] * max(1, int(layers)) + [int(output_dim)]
        self.activation = "sin"
        self.first_omega = float(first_omega)
        self.hidden_omega = float(hidden_omega)
        self.omegas = [self.first_omega] + [self.hidden_omega] * (len(self.dims) - 2)
        rng = np.random.default_rng(int(seed))
        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        for i in range(len(self.dims) - 1):
            fan_in, fan_out = self.dims[i], self.dims[i + 1]
            if i == 0:
                bound = 1.0 / max(1, fan_in)
            else:
                bound = math.sqrt(6.0 / fan_in) / max(self.omegas[i] if i < len(self.omegas) else 1.0, 1e-6)
            self.W.append(rng.uniform(-bound, bound, (fan_in, fan_out)).astype(np.float64))
            self.b.append(np.zeros(fan_out, dtype=np.float64))
        self.mW = [np.zeros_like(w) for w in self.W]; self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]; self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def state_dict(self):
        return {"kind": "siren", "dims": list(self.dims), "first_omega": self.first_omega,
                "hidden_omega": self.hidden_omega, "W": [w.copy() for w in self.W],
                "b": [b.copy() for b in self.b], "t": self.t,
                "mW": [m.copy() for m in self.mW], "vW": [v.copy() for v in self.vW],
                "mb": [m.copy() for m in self.mb], "vb": [v.copy() for v in self.vb]}

    @classmethod
    def from_state_dict(cls, sd):
        obj = cls(sd["dims"][0], sd["dims"][1], sd["dims"][-1], len(sd["dims"]) - 2,
                  float(sd.get("first_omega", 20.0)), float(sd.get("hidden_omega", 1.0)), 0)
        obj.W = [np.asarray(w, dtype=np.float64).copy() for w in sd["W"]]
        obj.b = [np.asarray(b, dtype=np.float64).copy() for b in sd["b"]]
        obj.t = int(sd.get("t", 0))
        for name in ("mW", "vW", "mb", "vb"):
            if name in sd:
                setattr(obj, name, [np.asarray(a, dtype=np.float64).copy() for a in sd[name]])
        return obj


class HashMLP(_DenseMixin):
    """Multi-resolution deterministic hash-grid encoder followed by a tanh MLP."""

    def __init__(self, levels: int = 4, features: int = 4, table_size: int = 256,
                 base_resolution: int = 4, growth: float = 2.0, hidden: int = 32,
                 output_dim: int = 4, layers: int = 2, seed: int = 42):
        self.levels = max(1, int(levels))
        self.features = max(1, int(features))
        self.table_size = max(8, int(table_size))
        self.base_resolution = max(2, int(base_resolution))
        self.growth = float(growth)
        self.input_dim = self.levels * self.features + 4
        self.hidden = int(hidden); self.output_dim = int(output_dim); self.layers = max(1, int(layers))
        self.activation = "tanh"
        self.analytic_input_grad = False
        self.aux_normal_head = True
        self.seed = int(seed)
        self.resolutions = [max(2, int(round(self.base_resolution * (self.growth ** l)))) for l in range(self.levels)]
        rng = np.random.default_rng(int(seed))
        self.tables = [rng.normal(0.0, 0.15, (self.table_size, self.features)).astype(np.float64)
                       for _ in range(self.levels)]
        self.dims = [self.input_dim] + [self.hidden] * self.layers + [self.output_dim]
        self.W = []; self.b = []
        for i in range(len(self.dims) - 1):
            fan_in, fan_out = self.dims[i], self.dims[i + 1]
            scale = math.sqrt(2.0 / (fan_in + fan_out))
            self.W.append(rng.normal(0.0, scale, (fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))
        self.mW = [np.zeros_like(w) for w in self.W]; self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]; self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0
        primes = np.array([73856093, 19349663, 83492791, 49979687], dtype=np.int64)
        self._primes = primes

    def encode_points(self, points: np.ndarray, root_half: float = 0.62) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64)
        single = p.ndim == 1
        pp = p.reshape(1, 3) if single else p
        u = np.clip(pp / max(float(root_half), 1e-6), -1.0, 1.0)
        g = (u + 1.0) * 0.5  # [0,1]^3
        N = len(g)
        feats = []
        for l, res in enumerate(self.resolutions):
            x = g * (res - 1)
            i0 = np.floor(x).astype(np.int64)
            f = x - i0
            i1 = np.minimum(i0 + 1, res - 1)
            acc = np.zeros((N, self.features), dtype=np.float64)
            for dx in (0, 1):
                ix = i0[:, 0] if dx == 0 else i1[:, 0]
                wx = (1.0 - f[:, 0]) if dx == 0 else f[:, 0]
                for dy in (0, 1):
                    iy = i0[:, 1] if dy == 0 else i1[:, 1]
                    wy = (1.0 - f[:, 1]) if dy == 0 else f[:, 1]
                    for dz in (0, 1):
                        iz = i0[:, 2] if dz == 0 else i1[:, 2]
                        wz = (1.0 - f[:, 2]) if dz == 0 else f[:, 2]
                        h = ((ix * self._primes[0]) ^ (iy * self._primes[1]) ^
                             (iz * self._primes[2]) ^ ((l + 1) * self._primes[3])) % self.table_size
                        acc += (wx * wy * wz)[:, None] * self.tables[l][h]
            feats.append(acc)
        base = np.concatenate([u, np.sqrt(u[:, 0] ** 2 + u[:, 1] ** 2 + u[:, 2] ** 2)[:, None]], axis=1)
        out = np.concatenate(feats + [base], axis=1)
        return out[0] if single else out

    def predict_points(self, points: np.ndarray, root_half: float = 0.62) -> np.ndarray:
        return self.predict(self.encode_points(points, root_half))

    def predict_and_grad_points(self, points: np.ndarray, root_half: float = 0.62,
                                eps: float = 1e-3) -> Tuple[np.ndarray, np.ndarray]:
        p = np.asarray(points, dtype=np.float64)
        single = p.ndim == 1
        pp = p.reshape(1, 3) if single else p
        val = self.predict_points(pp, root_half)[:, 0] * float(root_half)
        grad = np.zeros_like(pp)
        for ax in range(3):
            dp = np.zeros(3); dp[ax] = eps
            vp = self.predict_points(pp + dp, root_half)[:, 0] * float(root_half)
            vm = self.predict_points(pp - dp, root_half)[:, 0] * float(root_half)
            grad[:, ax] = (vp - vm) / (2.0 * eps)
        if single:
            return float(val[0]), grad[0]
        return val, grad

    def state_dict(self):
        return {"kind": "hash-mlp", "levels": self.levels, "features": self.features,
                "table_size": self.table_size, "base_resolution": self.base_resolution,
                "growth": self.growth, "hidden": self.hidden, "output_dim": self.output_dim,
                "layers": self.layers, "seed": self.seed, "tables": [t.copy() for t in self.tables],
                "dims": list(self.dims), "W": [w.copy() for w in self.W], "b": [b.copy() for b in self.b],
                "t": self.t, "mW": [m.copy() for m in self.mW], "vW": [v.copy() for v in self.vW],
                "mb": [m.copy() for m in self.mb], "vb": [v.copy() for v in self.vb]}

    @classmethod
    def from_state_dict(cls, sd):
        obj = cls(levels=sd.get("levels", 4), features=sd.get("features", 4),
                  table_size=sd.get("table_size", 256), base_resolution=sd.get("base_resolution", 4),
                  growth=sd.get("growth", 2.0), hidden=sd.get("hidden", 32),
                  output_dim=sd.get("output_dim", 4), layers=sd.get("layers", 2),
                  seed=sd.get("seed", 42))
        obj.tables = [np.asarray(t, dtype=np.float64).copy() for t in sd["tables"]]
        obj.W = [np.asarray(w, dtype=np.float64).copy() for w in sd["W"]]
        obj.b = [np.asarray(b, dtype=np.float64).copy() for b in sd["b"]]
        obj.t = int(sd.get("t", 0))
        for name in ("mW", "vW", "mb", "vb"):
            if name in sd:
                setattr(obj, name, [np.asarray(a, dtype=np.float64).copy() for a in sd[name]])
        return obj


class NeuralEnsemble:
    """Ensemble of independently initialized dense models with disagreement uncertainty."""

    def __init__(self, members: Sequence[Any], root_half: float = 0.62):
        self.members = list(members)
        if not self.members:
            raise ValueError("ensemble requires at least one member")
        self.root_half = float(root_half)
        self.dims = list(self.members[0].dims)
        self.output_dim = self.dims[-1]
        self.kind = "ensemble"
        self.analytic_input_grad = False
        if hasattr(self.members[0], "encode_points"):
            self.input_dim = self.members[0].input_dim
        else:
            self.input_dim = self.dims[0]

    def _encode(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        preds = [m.predict(X) for m in self.members]
        return np.mean(np.stack(preds, axis=0), axis=0)

    def predict_and_grad_input(self, X: np.ndarray, output_index: int = 0):
        outs = []
        grads = []
        for m in self.members:
            o, g = m.predict_and_grad_input(X, output_index)
            outs.append(o); grads.append(g)
        return np.mean(np.stack(outs, axis=0), axis=0), np.mean(np.stack(grads, axis=0), axis=0)

    def predict_std(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        preds = np.stack([m.predict(X)[:, 0] for m in self.members], axis=0)
        return np.std(preds, axis=0, ddof=0)

    def uncertainty(self, points: np.ndarray, root_half: Optional[float] = None) -> np.ndarray:
        rh = self.root_half if root_half is None else float(root_half)
        p = np.asarray(points, dtype=np.float64)
        single = p.ndim == 1
        pp = p.reshape(1, 3) if single else p
        if hasattr(self.members[0], "encode_points"):
            Xs = [m.encode_points(pp, rh) for m in self.members]
            vals = np.stack([m.predict(X)[:, 0] * rh for m, X in zip(self.members, Xs)], axis=0)
        else:
            X = featurize(pp, rh)
            vals = np.stack([m.predict(X)[:, 0] * rh for m in self.members], axis=0)
        std = np.std(vals, axis=0, ddof=0)
        return float(std[0]) if single else std

    def state_dict(self):
        return {"kind": "ensemble", "members": [m.state_dict() for m in self.members],
                "root_half": self.root_half}

    @classmethod
    def from_state_dict(cls, sd):
        members = []
        for ms in sd["members"]:
            kind = ms.get("kind", "mlp")
            if kind == "siren":
                members.append(NumpySIREN.from_state_dict(ms))
            elif kind == "hash-mlp":
                members.append(HashMLP.from_state_dict(ms))
            else:
                from ..neural import NumpyMLP
                members.append(NumpyMLP.from_state_dict(ms))
        return cls(members, root_half=float(sd.get("root_half", 0.62)))


def _adam_step(net: Any, grads: List[Tuple[np.ndarray, np.ndarray]], lr: float,
               beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
    net.t += 1
    bc1 = 1.0 - beta1 ** net.t; bc2 = 1.0 - beta2 ** net.t
    for i, (gW, gb) in enumerate(grads):
        net.mW[i] = beta1 * net.mW[i] + (1 - beta1) * gW
        net.vW[i] = beta2 * net.vW[i] + (1 - beta2) * (gW * gW)
        net.mb[i] = beta1 * net.mb[i] + (1 - beta1) * gb
        net.vb[i] = beta2 * net.vb[i] + (1 - beta2) * (gb * gb)
        net.W[i] -= lr * (net.mW[i] / bc1) / (np.sqrt(net.vW[i] / bc2) + eps)
        net.b[i] -= lr * (net.mb[i] / bc1) / (np.sqrt(net.vb[i] / bc2) + eps)


def train_dense_geometry_net(net: Any, X: np.ndarray, Y: np.ndarray, sample_weights: np.ndarray,
                             normal_weights: np.ndarray, loss_weights: Dict[str, float],
                             epochs: int = 40, lr: float = 0.008, l2: float = 1e-5,
                             validation: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
                             patience: int = 0, rng: Optional[np.random.Generator] = None,
                             surface_weights: Optional[np.ndarray] = None,
                             sign_weights: Optional[np.ndarray] = None,
                             sign_margin: float = 0.01) -> Dict[str, Any]:
    """Train [SDF,normal3,...] dense network with explicit loss components and early stopping.

    Includes a balanced solid SDF loss, an explicit near-surface SDF loss, a normal/eikonal
    surrogate on the auxiliary head, and a sign-classification hinge loss on interior/exterior
    volume samples so the predicted field remains a solid signed-distance volume, not just a
    zero-level shell.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    N = len(X)
    w_sdf = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
    w_sdf = np.maximum(w_sdf, 1e-9)
    w_sdf_sum = max(float(np.sum(w_sdf)), 1e-9)
    w_norm = np.asarray(normal_weights, dtype=np.float64).reshape(-1)
    w_norm = np.maximum(w_norm, 1e-9)
    w_norm_sum = max(float(np.sum(w_norm)), 1e-9)
    if surface_weights is None:
        near_mask = np.exp(-(np.abs(Y[:, 0]) / 0.10) ** 2)
        w_surface = w_sdf * near_mask
    else:
        w_surface = np.maximum(np.asarray(surface_weights, dtype=np.float64).reshape(-1), 0.0)
    w_surface_sum = max(float(np.sum(w_surface)), 1e-9)
    if sign_weights is None:
        w_sign = w_sdf * (np.abs(Y[:, 0]) > sign_margin)
    else:
        w_sign = np.maximum(np.asarray(sign_weights, dtype=np.float64).reshape(-1), 0.0)
    sign_active = w_sign > 1e-12
    w_sign_sum = max(float(np.sum(w_sign)), 1e-9)
    sign_target = np.sign(Y[:, 0])
    sign_target = np.where(sign_target == 0.0, 1.0, sign_target)
    lw = {"sdf": 1.0, "normal": 0.35, "eikonal": 0.08, "curvature": 0.0,
          "sign": 0.30, "surface": 0.60}
    if loss_weights:
        lw.update({k: float(v) for k, v in loss_weights.items() if k in lw})
    y_n = Y[:, 1:4] if Y.shape[1] >= 4 else np.zeros((N, 3))
    n_norm = np.linalg.norm(y_n, axis=1, keepdims=True)
    y_n_unit = y_n / np.maximum(n_norm, 1e-8)
    rng = rng or np.random.default_rng(1234)
    history: List[Dict[str, float]] = []
    best_state = None; best_val = float("inf"); bad_epochs = 0
    eps = 1e-8
    for ep in range(int(epochs)):
        acts = net._forward_cache(X)
        out = acts[-1]
        pred_sdf = out[:, 0]
        err_sdf = pred_sdf - Y[:, 0]
        loss_sdf = float(np.sum(w_sdf * err_sdf * err_sdf) / w_sdf_sum)
        loss_surface = float(np.sum(w_surface * err_sdf * err_sdf) / w_surface_sum)
        loss_sign = 0.0
        d_sdf = (2.0 * lw["sdf"] * w_sdf * err_sdf / w_sdf_sum +
                 2.0 * lw["surface"] * w_surface * err_sdf / w_surface_sum).reshape(-1, 1)
        if np.any(sign_active):
            # Enforce solid sign with a margin: inside target<0 requires pred <= -margin,
            # exterior target>0 requires pred >= +margin.  This prevents gap/cavity creation.
            margins = np.minimum(np.abs(Y[:, 0]) * 0.5, float(sign_margin))
            violation = np.maximum(0.0, margins - sign_target * pred_sdf)
            loss_sign = float(np.sum(w_sign * violation * violation) / w_sign_sum)
            d_sign = (-2.0 * lw["sign"] * w_sign * violation * sign_target / w_sign_sum)
            d_sdf[:, 0] += d_sign
        loss_normal = 0.0; loss_eik = 0.0
        d_norm = np.zeros((N, 3), dtype=np.float64)
        if out.shape[1] >= 4:
            pn = out[:, 1:4]
            pnorm = np.sqrt(np.sum(pn * pn, axis=1) + eps)
            unit = pn / pnorm[:, None]
            dots = np.sum(unit * y_n_unit, axis=1)
            loss_normal = float(np.sum(w_norm * (1.0 - np.clip(dots, -1.0, 1.0))) / w_norm_sum)
            d_unit = -(y_n_unit - unit * dots[:, None]) / pnorm[:, None]
            d_norm += (lw["normal"] * w_norm / w_norm_sum)[:, None] * d_unit
            loss_eik = float(np.sum(w_norm * (pnorm - 1.0) ** 2) / w_norm_sum)
            d_norm += ((lw["eikonal"] * w_norm * 2.0 * (pnorm - 1.0) / w_norm_sum)[:, None] * unit)
        dOut = np.zeros_like(out)
        dOut[:, 0] = d_sdf[:, 0]
        if out.shape[1] >= 4:
            dOut[:, 1:4] = d_norm
        grads = net._backprop_cached(acts, dOut, l2=l2)
        max_g = max(float(np.max(np.abs(g[0]))) for g in grads) if grads else 0.0
        if max_g > 10.0:
            scale = 10.0 / max_g
            grads = [(gw * scale, gb * scale) for gw, gb in grads]
        _adam_step(net, grads, lr)
        total = (lw["sdf"] * loss_sdf + lw["surface"] * loss_surface +
                 lw["sign"] * loss_sign + lw["normal"] * loss_normal + lw["eikonal"] * loss_eik)
        rec = {"epoch": ep, "total": float(total),
               "sdf": float(lw["sdf"] * loss_sdf),
               "surface": float(lw["surface"] * loss_surface),
               "normal": float(lw["normal"] * loss_normal),
               "eikonal": float(lw["eikonal"] * loss_eik),
               "sign": float(lw["sign"] * loss_sign), "curvature": 0.0}
        if validation is not None:
            Xv, Yv, wv, nv = validation
            val_pred = net._forward(Xv)[-1]
            ve = val_pred[:, 0] - Yv[:, 0]
            rec["validation_total"] = float(np.mean(wv * ve * ve))
            if ep % max(1, epochs // 10) == 0 or ep == epochs - 1:
                if rec["validation_total"] < best_val:
                    best_val = rec["validation_total"]
                    best_state = {k: ([w.copy() for w in v] if isinstance(v, list) else
                                      (v.copy() if isinstance(v, np.ndarray) else v))
                                  for k, v in net.state_dict().items()}
                    bad_epochs = 0
                else:
                    bad_epochs += 1
        history.append(rec)
        if patience and ep > 2 and bad_epochs >= int(patience):
            break
    if validation is not None and best_state is not None:
        for k, v in best_state.items():
            if k in ("W", "b", "mW", "vW", "mb", "vb"):
                setattr(net, k, [np.asarray(a, dtype=np.float64).copy() for a in v])
            elif k == "t":
                net.t = int(v)
    return {"history": history, "loss_weights": lw,
            "initial_loss": float(history[0]["total"]) if history else None,
            "final_loss": float(history[-1]["total"]) if history else None,
            "loss_history": [h["total"] for h in history],
            "validation_loss": best_val if validation is not None and math.isfinite(best_val) else None,
            "loss_components_final": history[-1] if history else {}}


def _build_neural_components(architecture: str, input_dim: int, output_dim: int, hidden: int,
                             epochs: int, seed: int, cfg: Any) -> List[Any]:
    if architecture == "siren":
        return [NumpySIREN(input_dim, hidden=int(getattr(cfg, "_siren_hidden", hidden)),
                           output_dim=output_dim,
                           layers=int(getattr(cfg, "_siren_layers", 2)),
                           first_omega=float(getattr(cfg, "_siren_first_omega", 20.0)),
                           hidden_omega=float(getattr(cfg, "_siren_hidden_omega", 1.0)),
                           seed=seed)]
    if architecture == "ensemble":
        n = max(1, int(getattr(cfg, "_ensemble_size", 3)))
        sub = str(getattr(cfg, "_ensemble_member", "mlp"))
        members = []
        for k in range(n):
            if sub == "siren":
                members.append(NumpySIREN(input_dim, hidden, output_dim, 2,
                                         float(getattr(cfg, "_siren_first_omega", 20.0)),
                                         float(getattr(cfg, "_siren_hidden_omega", 1.0)), seed + 1009 * k))
            else:
                from ..neural import NumpyMLP
                members.append(NumpyMLP(input_dim, hidden, output_dim, seed + 1009 * k, depth=2))
        return members
    from ..neural import NumpyMLP
    return [NumpyMLP(input_dim, hidden, output_dim, seed, depth=2)]


class _MLPGeometryAdapter(_DenseMixin):
    """Adapter exposing NumpyMLP through the shared dense geometry-loss trainer."""

    def __init__(self, base: Any):
        self.W = base.W
        self.b = base.b
        self.dims = base.dims
        self.activation = "tanh"
        self.analytic_input_grad = True
        self.aux_normal_head = True
        self.mW = base.mW
        self.vW = base.vW
        self.mb = base.mb
        self.vb = base.vb
        self.t = base.t
        self._last_pre: List[np.ndarray] = []

    def sync_to(self, base: Any) -> None:
        base.W = self.W
        base.b = self.b
        base.mW = self.mW
        base.vW = self.vW
        base.mb = self.mb
        base.vb = self.vb
        base.t = self.t


def _balanced_training_weights(dataset: dict, root_half: float) -> Dict[str, np.ndarray]:
    """Build solid+surface-consistent regression, surface and sign weights.

    The dataset generator already assigns explicit solid-volume and surface mass shares;
    training must preserve them instead of multiplying by another near-surface Gaussian
    (which previously reduced the solid-volume share to only a few percent).
    """
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    weights = np.asarray(dataset.get("weight", np.ones(len(ref))), dtype=np.float64)
    w = np.clip(weights / max(float(np.mean(weights)), 1e-6), 0.05, 12.0)
    near = np.exp(-(np.abs(ref) / max(float(root_half) * 0.14, 1e-3)) ** 2)
    normal_w = w * (0.15 + 0.85 * near)
    surface_w = w * near
    sign_margin_world = max(0.004, 0.015 * float(root_half))
    sign_w = w * (np.abs(ref) > sign_margin_world)
    return {"sdf": w, "normal": normal_w, "surface": surface_w, "sign": sign_w,
            "sign_margin": float(sign_margin_world / max(float(root_half), 1e-6))}


def _train_numpy_mlp_geometry(model: Any, X: np.ndarray, Y: np.ndarray, w: np.ndarray,
                              nwk: np.ndarray, loss_weights: Optional[Dict[str, float]],
                              epochs: int, lr: float, validation=None, patience: int = 0,
                              surface_weights=None, sign_weights=None,
                              sign_margin: float = 0.015) -> Dict[str, Any]:
    adapter = _MLPGeometryAdapter(model)
    info_fit = train_dense_geometry_net(
        adapter, X, Y, w, nwk, loss_weights or {}, epochs=epochs, lr=lr,
        validation=validation, patience=patience,
        surface_weights=surface_weights, sign_weights=sign_weights,
        sign_margin=sign_margin)
    adapter.sync_to(model)
    return info_fit


def train_advanced_neural_field(dataset: dict, root_half: float = 0.62, epochs: int = 40,
                                seed: int = 42, hidden: int = 32, lr: float = 0.008,
                                architecture: str = "mlp", loss_weights: Optional[Dict[str, float]] = None,
                                validation_dataset: Optional[dict] = None, early_stopping_patience: int = 0,
                                siren_config: Optional[Dict[str, Any]] = None,
                                hash_config: Optional[Dict[str, Any]] = None,
                                ensemble_size: int = 3) -> Tuple[Any, Dict[str, Any]]:
    """Train SIREN, hash-MLP, ensemble or MLP field and return (model, metadata).

    Every architecture shares a solid-volume + surface loss: balanced signed-distance
    regression, a separate near-surface loss, a sign-margin hinge on interior/exterior
    samples, normal alignment and an eikonal surrogate.
    """
    from ..neural import NeuralSDFField, NumpyMLP
    points = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    normals = np.asarray(dataset["normal"], dtype=np.float64)
    wd = _balanced_training_weights(dataset, root_half)
    w = wd["sdf"]
    normal_weights = wd["normal"]
    surface_weights = wd["surface"]
    sign_weights = wd["sign"]
    sign_margin = wd["sign_margin"]
    Y = np.concatenate([(ref / max(root_half, 1e-6)).reshape(-1, 1), normals.reshape(-1, 3)], axis=1)
    cfg = type("NeuralCfg", (), {})()
    cfg._siren_hidden = int((siren_config or {}).get("hidden", hidden))
    cfg._siren_layers = int((siren_config or {}).get("layers", 2))
    cfg._siren_first_omega = float((siren_config or {}).get("first_omega", 20.0))
    cfg._siren_hidden_omega = float((siren_config or {}).get("hidden_omega", 1.0))
    cfg._ensemble_size = int(ensemble_size)
    cfg._ensemble_member = str((siren_config or {}).get("ensemble_member", "mlp"))
    hc = hash_config or {}

    def _validation_arrays(encode_fn):
        if validation_dataset is None:
            return None
        vp = np.asarray(validation_dataset["pos"], dtype=np.float64)
        vr = np.asarray(validation_dataset["ref"], dtype=np.float64)
        vn = np.asarray(validation_dataset["normal"], dtype=np.float64)
        vw = np.asarray(validation_dataset.get("weight", np.ones(len(vr))), dtype=np.float64)
        vw = np.clip(vw / max(float(np.mean(vw)), 1e-6), 0.05, 12.0)
        return (encode_fn(vp),
                np.concatenate([(vr / max(root_half, 1e-6)).reshape(-1, 1), vn.reshape(-1, 3)], axis=1),
                vw, vw)

    if architecture == "hash-mlp":
        model = HashMLP(levels=hc.get("levels", 4), features=hc.get("features", 4),
                        table_size=hc.get("table_size", 256),
                        base_resolution=hc.get("base_resolution", 4),
                        growth=hc.get("growth", 2.0), hidden=hc.get("hidden", hidden),
                        output_dim=4, layers=hc.get("layers", 2), seed=seed)
        X = model.encode_points(points, root_half)
        val = _validation_arrays(lambda pp: model.encode_points(pp, root_half))
        info_fit = train_dense_geometry_net(model, X, Y, w, normal_weights, loss_weights or {},
                                            epochs=epochs, lr=lr, validation=val,
                                            patience=early_stopping_patience,
                                            surface_weights=surface_weights,
                                            sign_weights=sign_weights,
                                            sign_margin=sign_margin)
        info = {"backend": "numpy-cpu", "device": "cpu", "architecture": architecture,
                "epochs": int(epochs), "hidden": int(hc.get("hidden", hidden)),
                "input_dim": int(model.input_dim), "output_dim": 4,
                "training_samples": int(len(points)), "seed": int(seed),
                "hash_config": {"levels": model.levels, "features": model.features,
                                "table_size": model.table_size, "base_resolution": model.base_resolution,
                                "growth": model.growth},
                "solid_weight_fraction": float(np.sum(w * (np.abs(ref) > 0.06)) / max(np.sum(w), 1e-9)),
                "sign_weight_fraction": float(np.sum(sign_weights) / max(np.sum(w), 1e-9)),
                **info_fit}
        return NeuralSDFField(model, root_half), info
    # SIREN / MLP / Ensemble share featurized inputs.
    X = featurize(points, root_half)
    val = _validation_arrays(lambda pp: featurize(pp, root_half))
    if architecture == "siren":
        model = NumpySIREN(X.shape[1], hidden=cfg._siren_hidden, output_dim=4,
                           layers=cfg._siren_layers, first_omega=cfg._siren_first_omega,
                           hidden_omega=cfg._siren_hidden_omega, seed=seed)
        info_fit = train_dense_geometry_net(model, X, Y, w, normal_weights, loss_weights or {},
                                            epochs=epochs, lr=lr, validation=val,
                                            patience=early_stopping_patience,
                                            surface_weights=surface_weights,
                                            sign_weights=sign_weights,
                                            sign_margin=sign_margin)
        info = {"backend": "numpy-cpu", "device": "cpu", "architecture": "siren",
                "epochs": int(epochs), "hidden": cfg._siren_hidden, "layers": cfg._siren_layers,
                "first_omega": cfg._siren_first_omega, "hidden_omega": cfg._siren_hidden_omega,
                "input_dim": int(X.shape[1]), "output_dim": 4,
                "training_samples": int(len(points)), "seed": int(seed),
                "solid_weight_fraction": float(np.sum(w * (np.abs(ref) > 0.06)) / max(np.sum(w), 1e-9)),
                "sign_weight_fraction": float(np.sum(sign_weights) / max(np.sum(w), 1e-9)),
                **info_fit}
        return NeuralSDFField(model, root_half), info
    if architecture == "ensemble":
        n_members = max(1, int(ensemble_size))
        sub = cfg._ensemble_member
        members = []
        histories = []
        rng = np.random.default_rng(int(seed) + 17)
        for k in range(n_members):
            if sub == "siren":
                member = NumpySIREN(X.shape[1], hidden=cfg._siren_hidden, output_dim=4,
                                    layers=cfg._siren_layers, first_omega=cfg._siren_first_omega,
                                    hidden_omega=cfg._siren_hidden_omega, seed=seed + 1009 * k)
            else:
                member = NumpyMLP(X.shape[1], hidden, 4, seed=seed + 1009 * k, depth=2)
            # Bootstrap sample indices and mild target noise per ensemble member.
            idx = rng.integers(0, len(X), size=len(X))
            Xk = X[idx]; Yk = Y[idx] + rng.normal(0.0, 0.008, Y.shape)
            wk = w[idx]; nwk = normal_weights[idx]
            swk = surface_weights[idx]; sgk = sign_weights[idx]
            if isinstance(member, NumpySIREN):
                hk = train_dense_geometry_net(member, Xk, Yk, wk, nwk, loss_weights or {},
                                              epochs=epochs, lr=lr,
                                              surface_weights=swk, sign_weights=sgk,
                                              sign_margin=sign_margin)
                histories.append(hk["history"])
            else:
                hk = _train_numpy_mlp_geometry(member, Xk, Yk, wk, nwk, loss_weights or {},
                                               epochs=epochs, lr=lr,
                                               surface_weights=swk, sign_weights=sgk,
                                               sign_margin=sign_margin)
                histories.append(hk["history"])
            members.append(member)
        ens = NeuralEnsemble(members, root_half)
        # Expose encoding wrapper on ensemble itself for NeuralSDFField.
        ens.encode_points = lambda pts, rh=root_half: featurize(pts, rh)
        ens.analytic_input_grad = True

        def ens_predict(X_: np.ndarray) -> np.ndarray:
            preds = [m.predict(X_) for m in members]
            return np.mean(np.stack(preds, axis=0), axis=0)
        # Provide member-mean gradient wrt featurized X.
        def ens_predict_and_grad_input(X_: np.ndarray, output_index: int = 0):
            outs = []; grads = []
            for m in members:
                if hasattr(m, "predict_and_grad_input"):
                    if isinstance(m, NumpySIREN):
                        o, g = m.predict_and_grad_input(X_, output_index)
                    else:
                        o = m.predict(X_)
                        g = _mlp_input_grad_scalar(m, X_)
                else:
                    o = m.predict(X_)
                    g = _mlp_input_grad_scalar(m, X_)
                outs.append(o); grads.append(g)
            return np.mean(np.stack(outs, axis=0), axis=0), np.mean(np.stack(grads, axis=0), axis=0)
        ens.predict = ens_predict
        ens.predict_and_grad_input = ens_predict_and_grad_input
        ann = [h[-1]["total"] if h else 0.0 for h in histories]
        info = {"backend": "numpy-cpu", "device": "cpu", "architecture": "ensemble",
                "epochs": int(epochs), "hidden": int(hidden), "ensemble_size": n_members,
                "member_architecture": sub, "input_dim": int(X.shape[1]), "output_dim": 4,
                "training_samples": int(len(points)), "seed": int(seed),
                "solid_weight_fraction": float(np.sum(w * (np.abs(ref) > 0.06)) / max(np.sum(w), 1e-9)),
                "sign_weight_fraction": float(np.sum(sign_weights) / max(np.sum(w), 1e-9)),
                "initial_loss": float(np.mean([h[0]["total"] for h in histories if h])),
                "final_loss": float(np.mean(ann)),
                "loss_components_final": histories[0][-1] if histories and histories[0] else {},
                "loss_history": [float(np.mean([h[i]["total"] for h in histories if i < len(h)]))
                                 for i in range(min(len(h) for h in histories))] if histories else [],
                "member_histories": histories}
        ens.kind = "ensemble"
        ens.member_kind = sub
        return NeuralSDFField(ens, root_half), info
    # Plain MLP always uses the solid+surface geometry loss (never surface-only squares).
    model = NumpyMLP(X.shape[1], hidden, 4, seed, depth=2)
    info_fit = _train_numpy_mlp_geometry(model, X, Y, w, normal_weights, loss_weights or {},
                                         epochs=epochs, lr=lr, validation=val,
                                         patience=early_stopping_patience,
                                         surface_weights=surface_weights,
                                         sign_weights=sign_weights,
                                         sign_margin=sign_margin)
    info = {"backend": "numpy-cpu", "device": "cpu", "architecture": "mlp",
            "epochs": int(epochs), "hidden": int(hidden), "input_dim": int(X.shape[1]),
            "output_dim": 4, "training_samples": int(len(points)), "seed": int(seed),
            "solid_weight_fraction": float(np.sum(w * (np.abs(ref) > 0.06)) / max(np.sum(w), 1e-9)),
            "sign_weight_fraction": float(np.sum(sign_weights) / max(np.sum(w), 1e-9)),
            **info_fit}
    return NeuralSDFField(model, root_half), info

def _mlp_input_grad_scalar(mlp: Any, X: np.ndarray) -> np.ndarray:
    """Gradient of the first output of a NumpyMLP-like network wrt its input features."""
    X = np.asarray(X, dtype=np.float64)
    acts = [X]
    h = X
    for i in range(len(mlp.W)):
        h = h @ mlp.W[i] + mlp.b[i]
        if i < len(mlp.W) - 1:
            h = np.tanh(h)
        acts.append(h)
    out_dim = acts[-1].shape[1]
    delta = np.zeros_like(acts[-1]); delta[:, 0] = 1.0
    for i in range(len(mlp.W) - 1, -1, -1):
        if i < len(mlp.W) - 1:
            delta = delta * (1.0 - acts[i + 1] ** 2)
        contrib = delta @ mlp.W[i].T
        if i == 0:
            return contrib
        delta = contrib
    return np.zeros_like(X)


def reconstruct_architecture(state: Dict[str, Any], root_half: float = 0.62):
    """Reconstruct a saved architecture object from its state dictionary."""
    kind = state.get("kind", "mlp")
    if kind == "siren":
        return NumpySIREN.from_state_dict(state)
    if kind == "hash-mlp":
        return HashMLP.from_state_dict(state)
    if kind == "ensemble":
        return NeuralEnsemble.from_state_dict(state)
    from ..neural import NumpyMLP
    return NumpyMLP.from_state_dict(state)


# Compatibility re-export for callers expecting the optimizer module name here.
__all__ = [
    "NumpySIREN", "HashMLP", "NeuralEnsemble", "train_advanced_neural_field",
    "reconstruct_architecture",
]
