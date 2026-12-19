"""Coordinate-conditioned neural proposal model with pure-NumPy CPU backend and optional PyTorch CUDA backend."""
from __future__ import annotations
import math
import numpy as np

from .model import primitive_sdf_local, PRIM_NAMES


def featurize(points: np.ndarray, root_half: float = 0.62) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    u = p / max(root_half, 1e-6)
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
    feats = [
        x, y, z, x * x, y * y, z * z, x * y, x * z, y * z,
        np.sin(math.pi * x), np.cos(math.pi * x),
        np.sin(math.pi * y), np.cos(math.pi * y),
        np.sin(math.pi * z), np.cos(math.pi * z), r,
    ]
    return np.stack(feats, axis=1)


class NumpyMLP:
    """Small tanh MLP with Adam, analytic input gradients and deterministic initialization."""
    def __init__(self, input_dim: int, hidden: int, output_dim: int = 1, seed: int = 42, depth: int = 2):
        rng = np.random.default_rng(seed)
        dims = [input_dim] + [hidden] * depth + [output_dim]
        self.dims = dims
        self.W = []
        self.b = []
        self.mW = []; self.vW = []; self.mb = []; self.vb = []
        self.t = 0
        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            scale = math.sqrt(2.0 / (fan_in + fan_out))
            self.W.append(rng.normal(0.0, scale, (fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))
            self.mW.append(np.zeros_like(self.W[-1])); self.vW.append(np.zeros_like(self.W[-1]))
            self.mb.append(np.zeros_like(self.b[-1])); self.vb.append(np.zeros_like(self.b[-1]))

    def _forward(self, X):
        acts = [X]
        h = X
        for i in range(len(self.W)):
            h = h @ self.W[i] + self.b[i]
            if i < len(self.W) - 1:
                h = np.tanh(h)
            acts.append(h)
        return acts

    def predict(self, X):
        return self._forward(X)[-1]

    def predict_and_grad_input(self, X):
        """Return output (N,O) and d output / d input (N,O,D) for a single hidden chain."""
        X = np.asarray(X, dtype=np.float64)
        acts = self._forward(X)
        out = acts[-1]
        # For scalar output, reverse-mode gradient wrt input.
        grads = np.zeros((X.shape[0], X.shape[1]), dtype=np.float64)
        if out.shape[1] == 1:
            delta = np.ones_like(out)
            for i in range(len(self.W) - 1, -1, -1):
                if i < len(self.W) - 1:
                    delta = delta * (1.0 - acts[i + 1] ** 2)
                contrib = delta @ self.W[i].T
                if i == 0:
                    grads = contrib
                else:
                    delta = contrib
        return out, grads

    def fit(self, X, Y, weights=None, epochs=60, lr=0.01, eikonal_weight=0.0, normal_targets=None,
            normal_weights=None, l2=1e-5, callback=None, rng=None):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim == 1: Y = Y.reshape(-1, 1)
        if weights is None:
            weights = np.ones_like(Y)
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim == 1: weights = weights.reshape(-1, 1)
        if weights.shape[1] == 1 and Y.shape[1] > 1:
            weights = np.broadcast_to(weights, Y.shape).copy()
        rng = rng or np.random.default_rng(1234)
        eps = 1e-8
        beta1, beta2 = 0.9, 0.999
        history = []
        for ep in range(int(epochs)):
            acts = self._forward(X)
            out = acts[-1]
            err = out - Y
            loss = float(np.mean(weights * err * err))
            dOut = 2.0 * weights * err / max(len(X), 1)
            O = out.shape[1]
            deltas = [None] * len(self.W)
            d = dOut
            for i in range(len(self.W) - 1, -1, -1):
                if i < len(self.W) - 1:
                    d = d * (1.0 - acts[i + 1] ** 2)
                gradsW = acts[i].T @ d + l2 * self.W[i]
                gradsb = np.sum(d, axis=0)
                deltas[i] = (gradsW, gradsb)
                if i > 0:
                    d = d @ self.W[i].T
            # Adam update.
            self.t += 1
            bc1 = 1.0 - beta1 ** self.t; bc2 = 1.0 - beta2 ** self.t
            for i in range(len(self.W)):
                gW, gb = deltas[i]
                self.mW[i] = beta1 * self.mW[i] + (1 - beta1) * gW
                self.vW[i] = beta2 * self.vW[i] + (1 - beta2) * (gW * gW)
                self.mb[i] = beta1 * self.mb[i] + (1 - beta1) * gb
                self.vb[i] = beta2 * self.vb[i] + (1 - beta2) * (gb * gb)
                self.W[i] -= lr * (self.mW[i] / bc1) / (np.sqrt(self.vW[i] / bc2) + eps)
                self.b[i] -= lr * (self.mb[i] / bc1) / (np.sqrt(self.vb[i] / bc2) + eps)
            history.append(loss)
            if callback is not None:
                callback(ep, loss)
        return history

    def state_dict(self):
        return {"dims": self.dims, "W": [w.copy() for w in self.W], "b": [b.copy() for b in self.b], "t": self.t}

    @staticmethod
    def from_state_dict(sd):
        mlp = NumpyMLP(sd["dims"][0], sd["dims"][1], sd["dims"][-1], 0, depth=len(sd["dims"]) - 2)
        mlp.W = [np.asarray(w, dtype=np.float64).copy() for w in sd["W"]]
        mlp.b = [np.asarray(b, dtype=np.float64).copy() for b in sd["b"]]
        mlp.t = int(sd.get("t", 0))
        mlp.mW = [np.zeros_like(w) for w in mlp.W]; mlp.vW = [np.zeros_like(w) for w in mlp.W]
        mlp.mb = [np.zeros_like(b) for b in mlp.b]; mlp.vb = [np.zeros_like(b) for b in mlp.b]
        return mlp


class NeuralSDFField:
    """Wraps the coordinate MLP, handling normalized SDF and world-space gradients."""
    def __init__(self, mlp: NumpyMLP, root_half: float = 0.62):
        self.mlp = mlp
        self.root_half = float(root_half)

    def sdf(self, points):
        p = np.asarray(points, dtype=np.float64)
        single = p.ndim == 1
        pp = p.reshape(1, 3) if single else p
        X = featurize(pp, self.root_half)
        val = self.mlp.predict(X)[:, 0] * self.root_half
        return float(val[0]) if single else val

    def sdf_and_gradient(self, points):
        p = np.asarray(points, dtype=np.float64)
        single = p.ndim == 1
        pp = p.reshape(1, 3) if single else p
        if self.mlp.dims[-1] >= 4:
            X = featurize(pp, self.root_half)
            out = self.mlp.predict(X)
            sdf = out[:, 0] * self.root_half
            grad = out[:, 1:4]
            if single: return float(sdf[0]), grad[0]
            return sdf, grad
        u = pp / max(self.root_half, 1e-6)
        x, y, z = u[:, 0], u[:, 1], u[:, 2]
        r = np.sqrt(x * x + y * y + z * z)
        # Feature Jacobian wrt u (N,16,3)
        D = len(u)
        J = np.zeros((D, 16, 3))
        J[:, 0, 0] = 1.0; J[:, 1, 1] = 1.0; J[:, 2, 2] = 1.0
        J[:, 3, 0] = 2 * x; J[:, 4, 1] = 2 * y; J[:, 5, 2] = 2 * z
        J[:, 6, 0] = y; J[:, 6, 1] = x
        J[:, 7, 0] = z; J[:, 7, 2] = x
        J[:, 8, 1] = z; J[:, 8, 2] = y
        J[:, 9, 0] = math.pi * np.cos(math.pi * x); J[:, 10, 0] = -math.pi * np.sin(math.pi * x)
        J[:, 11, 1] = math.pi * np.cos(math.pi * y); J[:, 12, 1] = -math.pi * np.sin(math.pi * y)
        J[:, 13, 2] = math.pi * np.cos(math.pi * z); J[:, 14, 2] = -math.pi * np.sin(math.pi * z)
        inv_r = 1.0 / np.maximum(r, 1e-8)
        J[:, 15, 0] = x * inv_r; J[:, 15, 1] = y * inv_r; J[:, 15, 2] = z * inv_r
        X = featurize(pp, self.root_half)
        # d sdf_world / dp = d(mlp_output)/du (root_half cancels)
        out, gX = self.mlp.predict_and_grad_input(X)
        grad = np.einsum("nd,ndc->nc", gX, J)
        sdf = out[:, 0] * self.root_half
        if single:
            return float(sdf[0]), grad[0]
        return sdf, grad

    def project_to_surface(self, points, steps: int = 8, clamp_half: float | None = None, damping: float = 0.7):
        p = np.asarray(points, dtype=np.float64).copy()
        half = clamp_half if clamp_half is not None else self.root_half
        for _ in range(steps):
            sdf, g = self.sdf_and_gradient(p)
            g2 = np.sum(g * g, axis=1, keepdims=True) + 1e-6
            # move toward zero level set along predicted gradient; normalized SDF scale.
            p = p - damping * (sdf[:, None] / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-4)) * (g / np.sqrt(g2))
            p = np.clip(p, -half, half)
        return p, self.sdf(p)


def train_neural_field(dataset: dict, root_half: float = 0.62, epochs: int = 60, seed: int = 42,
                       device: str = "auto", hidden: int = 32, lr: float = 0.008) -> tuple[NeuralSDFField, dict]:
    points = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    normals = np.asarray(dataset["normal"], dtype=np.float64)
    weights = np.asarray(dataset["weight"], dtype=np.float64)
    # Keep weights comparable and emphasize near-surface.
    w = np.clip(weights / max(np.mean(weights), 1e-6), 0.1, 6.0)
    w = w * (0.5 + 2.0 * np.exp(-(np.abs(ref) / max(root_half * 0.2, 1e-3)) ** 2))
    X = featurize(points, root_half)
    Y_sdf = ref / max(root_half, 1e-6)
    # Auxiliary gradient/normal head targets (outward SDF gradient approximated by closest-triangle normal).
    near_w = np.exp(-(np.abs(ref) / max(root_half * 0.16, 1e-3)) ** 2)
    Y = np.concatenate([Y_sdf.reshape(-1, 1), normals.reshape(-1, 3)], axis=1)
    W_all = np.concatenate([w.reshape(-1, 1), (w * (0.08 + 0.75 * near_w)).reshape(-1, 1) * np.ones((1, 3))], axis=1)
    output_dim = 4
    info = {"backend": "numpy-cpu", "device": "cpu", "epochs": int(epochs), "hidden": int(hidden), "input_dim": int(X.shape[1]),
            "output_dim": output_dim, "training_samples": int(len(points)), "seed": int(seed)}
    use_torch = False
    if device in ("auto", "cuda") and device != "cpu":
        try:
            import torch  # type: ignore
            if device == "auto" and not torch.cuda.is_available():
                use_torch = False
            else:
                use_torch = True
        except Exception:
            use_torch = False
    if use_torch:
        try:
            import torch  # type: ignore
            dev = torch.device("cuda" if (device != "cpu" and torch.cuda.is_available()) else "cpu")
            torch.manual_seed(int(seed))
            model = torch.nn.Sequential(
                torch.nn.Linear(X.shape[1], hidden), torch.nn.Tanh(),
                torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
                torch.nn.Linear(hidden, output_dim),
            ).to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            Xt = torch.tensor(X, dtype=torch.float32, device=dev)
            Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
            Wt = torch.tensor(W_all, dtype=torch.float32, device=dev)
            hist = []
            for ep in range(int(epochs)):
                opt.zero_grad()
                pred = model(Xt)
                loss = torch.mean(Wt * (pred - Yt) ** 2)
                loss.backward()
                opt.step()
                hist.append(float(loss.detach().cpu().item()))
            # Convert weights into NumpyMLP-compatible state for deterministic export/projection.
            mlp = NumpyMLP(X.shape[1], hidden, output_dim, seed, depth=2)
            mlp.W = [layer.weight.detach().cpu().numpy().T.astype(np.float64) for layer in model if isinstance(layer, torch.nn.Linear)]
            mlp.b = [layer.bias.detach().cpu().numpy().astype(np.float64) for layer in model if isinstance(layer, torch.nn.Linear)]
            info.update({"backend": "torch", "device": str(dev), "loss_history": hist[-20:]})
            return NeuralSDFField(mlp, root_half), info
        except Exception as exc:
            info["torch_error"] = str(exc)
    mlp = NumpyMLP(X.shape[1], hidden, output_dim, seed=seed, depth=2)
    hist = mlp.fit(X, Y, weights=W_all, epochs=epochs, lr=lr, eikonal_weight=0.0, normal_targets=normals)
    info.update({"backend": "numpy-cpu", "device": "cpu", "loss_history": [float(x) for x in hist[-20:]],
                 "initial_loss": float(hist[0]), "final_loss": float(hist[-1]),
                 "loss_improvement": float(hist[0] - hist[-1])})
    return NeuralSDFField(mlp, root_half), info


class PrimitiveTypeClassifier:
    """Tiny synthetic-patch classifier over the nine analytical primitive families."""
    def __init__(self, input_dim=27, hidden=32, seed=7):
        self.mlp = NumpyMLP(input_dim, hidden, 9, seed=seed, depth=1)
        self.trained = False

    def _patch_features(self, eval_fn, centers, half=0.22):
        # 3x3x3 probes around each center; normalized SDF values.
        offs = np.array([[(ix - 1) * half, (iy - 1) * half, (iz - 1) * half]
                         for iz in range(3) for iy in range(3) for ix in range(3)], dtype=np.float64)
        feats = []
        for c in centers:
            vals = eval_fn(np.asarray(c, dtype=np.float64)[None, :] + offs)
            vals = vals / max(half, 1e-6)
            feats.append(vals)
        return np.asarray(feats, dtype=np.float64)

    def train(self, seed=7, per_class=80, epochs=25):
        rng = np.random.default_rng(seed)
        Xs = []; ys = []
        offs = np.array([[(ix - 1) * 0.22, (iy - 1) * 0.22, (iz - 1) * 0.22]
                         for iz in range(3) for iy in range(3) for ix in range(3)], dtype=np.float64)
        for typ in range(9):
            for len_i in range(per_class):
                shape = np.zeros(8)
                if typ == 0:
                    shape[0] = rng.uniform(0.12, 0.36)
                elif typ == 1:
                    shape[0:3] = rng.uniform(0.10, 0.34, 3)
                elif typ == 2:
                    shape[0:3] = rng.uniform(0.10, 0.32, 3)
                elif typ == 3:
                    shape[0:3] = rng.uniform(0.12, 0.34, 3); shape[3] = rng.uniform(0.02, 0.08) * float(np.min(shape[0:3]))
                elif typ == 4:
                    shape[0] = rng.uniform(0.08, 0.26); shape[1] = rng.uniform(0.06, 0.18)
                elif typ == 5:
                    shape[0] = rng.uniform(0.08, 0.24); shape[1] = rng.uniform(0.06, 0.20)
                elif typ == 6:
                    shape[0] = rng.uniform(0.08, 0.24); shape[1] = rng.uniform(0.04, 0.18); shape[2] = rng.uniform(0.03, 0.16)
                elif typ == 7:
                    shape[0] = rng.uniform(0.14, 0.30); shape[1] = rng.uniform(0.03, 0.09)
                else:
                    shape[0] = rng.uniform(-0.05, 0.05)
                vals = primitive_sdf_local(typ, shape, offs)
                norms = np.linalg.norm(offs, axis=1)
                vals = np.where(norms > 1e-9, vals, vals)
                Xs.append(vals / 0.22); ys.append(typ)
        X = np.asarray(Xs, dtype=np.float64); y = np.asarray(ys, dtype=np.int64)
        # One-hot softmax cross-entropy training via simple subset of MLP fit? Implement direct Adam on 1 hidden layer.
        rng2 = np.random.default_rng(seed + 1)
        perm = rng2.permutation(len(X))
        X = X[perm]; y = y[perm]
        W0, b0, W1, b1 = self.mlp.W[0], self.mlp.b[0], self.mlp.W[1], self.mlp.b[1]
        mW0 = np.zeros_like(W0); vW0 = np.zeros_like(W0); mb0 = np.zeros_like(b0); vb0 = np.zeros_like(b0)
        mW1 = np.zeros_like(W1); vW1 = np.zeros_like(W1); mb1 = np.zeros_like(b1); vb1 = np.zeros_like(b1)
        beta1, beta2 = 0.9, 0.999; eps = 1e-8
        for ep in range(int(epochs)):
            h = np.tanh(X @ W0 + b0)
            logits = h @ W1 + b1
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.exp(logits); probs = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
            dlog = probs.copy(); dlog[np.arange(len(X)), y] -= 1.0; dlog /= len(X)
            gW1 = h.T @ dlog; gb1 = dlog.sum(axis=0)
            dh = (dlog @ W1.T) * (1.0 - h * h)
            gW0 = X.T @ dh; gb0 = dh.sum(axis=0)
            t = ep + 1; bc1 = 1 - beta1 ** t; bc2 = 1 - beta2 ** t
            # Adam helper manual
            def adam_param(param, grad, m, v):
                m[:] = beta1 * m + (1 - beta1) * grad
                v[:] = beta2 * v + (1 - beta2) * (grad * grad)
                param -= 0.05 * (m / bc1) / (np.sqrt(v / bc2) + eps)
            adam_param(W0, gW0, mW0, vW0); adam_param(b0, gb0, mb0, vb0)
            adam_param(W1, gW1, mW1, vW1); adam_param(b1, gb1, mb1, vb1)
        self.mlp.W[0], self.mlp.b[0], self.mlp.W[1], self.mlp.b[1] = W0, b0, W1, b1
        self.trained = True
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if not self.trained:
            return np.full((len(features), 9), 1.0 / 9.0)
        logits = self.mlp.predict(features)
        logits = logits - logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        return ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)

    def predict(self, features: np.ndarray):
        probs = self.predict_proba(features)
        return np.argmax(probs, axis=1), np.max(probs, axis=1)
