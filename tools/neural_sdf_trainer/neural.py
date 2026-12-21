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

    def lipschitz_penalty(self, X, points, root_half=0.62, lip_weights=None, eik_weights=None,
                          cap=1.0, lip_weight=1.0, eik_weight=0.0):
        """Return (loss, parameter gradients) for the analytic SDF input-gradient penalty.

        Penalizes ||grad_p SDF|| above ``cap`` (1-Lipschitz condition) and, on
        eikonal-weighted samples, ||grad_p SDF|| away from 1. Requires a
        two-hidden-layer tanh MLP. This mirrors the optimization block in fit().
        """
        if len(self.W) != 3:
            raise ValueError("lipschitz penalty supports two hidden layers")
        X = np.asarray(X, dtype=np.float64)
        P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        N = len(X); rh = max(float(root_half), 1e-6)
        Jfeat = _feature_jacobian_unscaled(P / rh)
        lw = np.ones(N, dtype=np.float64) if lip_weights is None else np.maximum(np.asarray(lip_weights, dtype=np.float64).reshape(-1), 0.0)
        ew = lw if eik_weights is None else np.maximum(np.asarray(eik_weights, dtype=np.float64).reshape(-1), 0.0)
        W0, b0, W1, b1, W2, b2 = self.W[0], self.b[0], self.W[1], self.b[1], self.W[2], self.b[2]
        a1 = np.tanh(X @ W0 + b0)
        a2 = np.tanh(a1 @ W1 + b1)
        t1 = 1.0 - a1 * a1; t2 = 1.0 - a2 * a2
        v = W2[:, 0]
        d2 = t2 * v[None, :]
        s1 = d2 @ W1.T
        d1 = s1 * t1
        gX = d1 @ W0.T
        G = np.einsum('nf,nfd->nd', gX, Jfeat) / rh
        gn = np.sqrt(np.sum(G * G, axis=1) + 1e-12)
        loss = 0.0; dL_dnorm = np.zeros(N, dtype=np.float64)
        if float(lip_weight) > 0.0:
            excess = np.maximum(gn - float(cap), 0.0)
            loss += float(lip_weight) * float(np.mean(lw * excess * excess))
            dL_dnorm += (2.0 * float(lip_weight) / N) * lw * excess
        if float(eik_weight) > 0.0:
            ed = gn - 1.0
            loss += float(eik_weight) * float(np.mean(ew * ed * ed))
            dL_dnorm += (2.0 * float(eik_weight) / N) * ew * ed
        gW0 = np.zeros_like(W0); gb0 = np.zeros_like(b0)
        gW1 = np.zeros_like(W1); gb1 = np.zeros_like(b1)
        gW2 = np.zeros_like(W2); gb2 = np.zeros_like(b2)
        if np.any(dL_dnorm != 0.0):
            dG = dL_dnorm[:, None] * G / gn[:, None]
            Gx = np.einsum('nd,nfd->nf', dG, Jfeat) / rh
            g_d1 = Gx @ W0
            g_s1 = g_d1 * t1
            g_t1 = g_d1 * s1
            g_z1 = (g_t1 * (-2.0 * a1)) * t1
            g_d2 = g_s1 @ W1
            g_t2 = g_d2 * v[None, :]
            g_z2 = (g_t2 * (-2.0 * a2)) * t2
            g_z1 += (g_z2 @ W1.T) * t1
            gW0 = Gx.T @ d1 + X.T @ g_z1
            gb0 = np.sum(g_z1, axis=0)
            gW1 = g_s1.T @ d2 + a1.T @ g_z2
            gb1 = np.sum(g_z2, axis=0)
            gW2 = np.zeros_like(W2); gW2[:, 0] = np.sum(g_d2 * t2, axis=0)
            gb2 = np.zeros_like(b2)
        return float(loss), [(gW0, gb0), (gW1, gb1), (gW2, gb2)]

    def fit(self, X, Y, weights=None, epochs=60, lr=0.01, eikonal_weight=0.0, normal_targets=None,
            normal_weights=None, l2=1e-5, callback=None, rng=None, normal_loss_weight=0.0,
            points=None, root_half=0.62, lipschitz_weight=0.0, lipschitz_eikonal_weight=0.0,
            lipschitz_cap=1.0, normal_unit_weight=0.0):
        """Train the MLP with weighted SDF MSE and optional normal / Lipschitz supervision.

        When ``normal_targets`` is supplied the network must have four outputs:
        output 0 predicts the normalized SDF and outputs 1..3 predict the unit
        surface normal.  The objective becomes

            weighted SDF MSE + normal_loss_weight * weighted normal MSE

        so the same per-LOD neural students can jointly minimize both the SDF
        error and the normal-vector error relative to the original reference SDF.
        With ``normal_targets=None`` the original scalar behavior is preserved.

        When ``lipschitz_weight > 0`` or ``lipschitz_eikonal_weight > 0`` (and
        ``points`` is supplied) an analytic input-gradient penalty is added:
        the world-space SDF gradient norm is regularized with a hinge above
        ``lipschitz_cap`` (1-Lipschitz / SDF correctness) and toward 1 on the
        normal-valid surface/near-surface band (eikonal condition).  Gradients
        of this penalty are back-propagated exactly through the two-hidden-layer
        tanh MLP; the gradient is verified against finite differences in the
        trainer tests.
        """
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim == 1: Y = Y.reshape(-1, 1)
        O = int(self.dims[-1])
        use_normal = normal_targets is not None and float(normal_loss_weight) > 0.0
        if use_normal:
            if O < 4:
                raise ValueError("normal_loss_weight requires an MLP with output_dim >= 4")
            Y_sdf = Y[:, :1]
            Y_norm = np.asarray(normal_targets, dtype=np.float64).reshape(-1, 3)
            if len(Y_norm) != len(X):
                raise ValueError("normal_targets must have one row per input")
            nrm = np.linalg.norm(Y_norm, axis=1, keepdims=True)
            Y_norm = Y_norm / np.maximum(nrm, 1e-8)
            if normal_weights is None:
                nw = np.ones(len(X), dtype=np.float64)
            else:
                nw = np.asarray(normal_weights, dtype=np.float64).reshape(-1)
                if len(nw) != len(X):
                    raise ValueError("normal_weights must have one value per input")
            if weights is None:
                ws = np.ones((len(X), 1), dtype=np.float64)
            else:
                ws = np.asarray(weights, dtype=np.float64)
                if ws.ndim == 1: ws = ws.reshape(-1, 1)
                if ws.shape[1] != 1 and ws.shape[1] > Y_sdf.shape[1]:
                    ws = ws[:, :Y_sdf.shape[1]]
            ws = np.broadcast_to(ws, (len(X), 1)).astype(np.float64, copy=True)
            lip_weights = ws[:, 0].copy()
        else:
            if weights is None:
                weights = np.ones_like(Y)
            weights = np.asarray(weights, dtype=np.float64)
            if weights.ndim == 1: weights = weights.reshape(-1, 1)
            if weights.shape[1] == 1 and Y.shape[1] > 1:
                weights = np.broadcast_to(weights, Y.shape).copy()
            ws = None; nw = None; Y_sdf = None; Y_norm = None
            lip_weights = weights[:, 0].astype(np.float64, copy=True)
        rng = rng or np.random.default_rng(1234)
        eps = 1e-8
        beta1, beta2 = 0.9, 0.999
        history = []
        N = max(len(X), 1)
        use_lip = (float(lipschitz_weight) > 0.0 or float(lipschitz_eikonal_weight) > 0.0)
        if use_lip:
            if points is None:
                raise ValueError("lipschitz regularization requires training points")
            if len(self.W) != 3:
                raise ValueError("lipschitz regularization currently supports two hidden layers")
            P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
            if len(P) != len(X):
                raise ValueError("points must have one row per input")
            rh = max(float(root_half), 1e-6)
            Jfeat = _feature_jacobian_unscaled(P / rh)
            lip_w = np.maximum(np.asarray(lip_weights, dtype=np.float64).reshape(-1), 0.0)
            if normal_weights is not None:
                eik_w = np.maximum(np.asarray(normal_weights, dtype=np.float64).reshape(-1), 0.0)
            else:
                eik_w = lip_w.copy()
        else:
            P = None; Jfeat = None; lip_w = None; eik_w = None; rh = max(float(root_half), 1e-6)
        for ep in range(int(epochs)):
            acts = self._forward(X)
            out = acts[-1]
            if use_normal:
                err = out[:, :1] - Y_sdf
                loss_sdf = float(np.mean(ws * err * err))
                nerr = out[:, 1:4] - Y_norm
                loss_norm = float(np.mean(nw * np.sum(nerr * nerr, axis=1)))
                loss = loss_sdf + float(normal_loss_weight) * loss_norm
                dOut = np.zeros_like(out)
                dOut[:, :1] = 2.0 * ws * err / N
                dOut[:, 1:4] = (2.0 * float(normal_loss_weight) / N) * nw[:, None] * nerr
                if float(normal_unit_weight) > 0.0:
                    pn = out[:, 1:4]
                    pnrm = np.sqrt(np.sum(pn * pn, axis=1) + 1e-12)
                    udiff = pnrm - 1.0
                    loss_unit = float(np.mean(nw * udiff * udiff))
                    loss += float(normal_unit_weight) * loss_unit
                    dOut[:, 1:4] += (2.0 * float(normal_unit_weight) / N) * nw[:, None] * udiff[:, None] * pn / pnrm[:, None]
            else:
                err = out - Y
                loss = float(np.mean(weights * err * err))
                dOut = 2.0 * weights * err / N
            deltas = [None] * len(self.W)
            d = dOut
            for i in range(len(self.W) - 1, -1, -1):
                if i < len(self.W) - 1:
                    d = d * (1.0 - acts[i + 1] ** 2)
                gradsW = acts[i].T @ d + l2 * self.W[i]
                gradsb = np.sum(d, axis=0)
                deltas[i] = [gradsW, gradsb]
                if i > 0:
                    d = d @ self.W[i].T
            if use_lip:
                loss_lip, pgrads = self.lipschitz_penalty(
                    X, P, root_half=rh, lip_weights=lip_w, eik_weights=eik_w,
                    cap=float(lipschitz_cap), lip_weight=float(lipschitz_weight),
                    eik_weight=float(lipschitz_eikonal_weight))
                loss += loss_lip
                for li in range(3):
                    deltas[li][0] = deltas[li][0] + pgrads[li][0]
                    deltas[li][1] = deltas[li][1] + pgrads[li][1]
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
        return {"kind": "mlp", "dims": list(self.dims),
                "W": [w.copy() for w in self.W], "b": [b.copy() for b in self.b], "t": self.t,
                "mW": [m.copy() for m in self.mW], "vW": [v.copy() for v in self.vW],
                "mb": [m.copy() for m in self.mb], "vb": [v.copy() for v in self.vb]}

    @staticmethod
    def from_state_dict(sd):
        mlp = NumpyMLP(sd["dims"][0], sd["dims"][1], sd["dims"][-1], 0, depth=len(sd["dims"]) - 2)
        mlp.W = [np.asarray(w, dtype=np.float64).copy() for w in sd["W"]]
        mlp.b = [np.asarray(b, dtype=np.float64).copy() for b in sd["b"]]
        mlp.t = int(sd.get("t", 0))
        mlp.mW = [np.zeros_like(w) for w in mlp.W]; mlp.vW = [np.zeros_like(w) for w in mlp.W]
        mlp.mb = [np.zeros_like(b) for b in mlp.b]; mlp.vb = [np.zeros_like(b) for b in mlp.b]
        if "mW" in sd and len(sd["mW"]) == len(mlp.W):
            mlp.mW = [np.asarray(m, dtype=np.float64).copy() for m in sd["mW"]]
            mlp.vW = [np.asarray(v, dtype=np.float64).copy() for v in sd.get("vW", mlp.vW)]
            mlp.mb = [np.asarray(m, dtype=np.float64).copy() for m in sd.get("mb", mlp.mb)]
            mlp.vb = [np.asarray(v, dtype=np.float64).copy() for v in sd.get("vb", mlp.vb)]
        return mlp



def _mlp_loss_and_grads_single(mlp, X, acts, Y, weights, points, root_half,
                               normal_targets=None, normal_weights=None,
                               normal_loss_weight: float = 0.0, normal_unit_weight: float = 0.0,
                               lipschitz_weight: float = 0.0, lipschitz_eikonal_weight: float = 0.0,
                               lipschitz_cap: float = 1.0, l2: float = 1e-5,
                               extra_dOut_sdf=None):
    """Loss and parameter gradients for one MLP head, optionally with an external SDF-output gradient.

    This mirrors the exact loss/backprop machinery of :meth:`NumpyMLP.fit` and is used by the
    coupled adjacent-LOD interpolation objective, where each head receives an extra gradient on
    its scalar SDF output from the blended adjacent-head predictions.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1: Y = Y.reshape(-1, 1)
    out = acts[-1]
    N = max(len(X), 1)
    O = int(mlp.dims[-1])
    use_normal = normal_targets is not None and float(normal_loss_weight) > 0.0
    ws_in = np.asarray(weights, dtype=np.float64).reshape(-1)
    if ws_in.shape[0] == 1 and len(X) != 1:
        ws_in = np.full(len(X), float(ws_in[0]), dtype=np.float64)
    if use_normal:
        if O < 4:
            raise ValueError("normal_loss_weight requires an MLP with output_dim >= 4")
        Y_sdf = Y[:, :1]
        Y_norm = np.asarray(normal_targets, dtype=np.float64).reshape(-1, 3)
        nrm = np.linalg.norm(Y_norm, axis=1, keepdims=True)
        Y_norm = Y_norm / np.maximum(nrm, 1e-8)
        nw = np.ones(len(X), dtype=np.float64) if normal_weights is None else np.asarray(normal_weights, dtype=np.float64).reshape(-1)
        ws = ws_in.reshape(-1, 1)
        err = out[:, :1] - Y_sdf
        loss = float(np.mean(ws * err * err))
        nerr = out[:, 1:4] - Y_norm
        loss_norm = float(np.mean(nw * np.sum(nerr * nerr, axis=1)))
        loss = loss + float(normal_loss_weight) * loss_norm
        dOut = np.zeros_like(out)
        dOut[:, :1] = 2.0 * ws * err / N
        dOut[:, 1:4] = (2.0 * float(normal_loss_weight) / N) * nw[:, None] * nerr
        if float(normal_unit_weight) > 0.0:
            pn = out[:, 1:4]
            pnrm = np.sqrt(np.sum(pn * pn, axis=1) + 1e-12)
            udiff = pnrm - 1.0
            loss += float(normal_unit_weight) * float(np.mean(nw * udiff * udiff))
            dOut[:, 1:4] += (2.0 * float(normal_unit_weight) / N) * nw[:, None] * udiff[:, None] * pn / pnrm[:, None]
        lip_weights = ws[:, 0]
    else:
        ws = ws_in.reshape(-1, 1)
        if Y.shape[1] == 1 and O > 1:
            Y_use = Y[:, :1]
            err = out[:, :1] - Y_use
            dOut = np.zeros_like(out)
            dOut[:, :1] = 2.0 * ws * err / N
            loss = float(np.mean(ws * err * err))
        else:
            if ws.shape[1] == 1 and Y.shape[1] > 1:
                ws = np.broadcast_to(ws, Y.shape).copy()
            err = out - Y
            loss = float(np.mean(ws * err * err))
            dOut = 2.0 * ws * err / N
        lip_weights = ws[:, 0]
    if extra_dOut_sdf is not None:
        ex = np.asarray(extra_dOut_sdf, dtype=np.float64).reshape(-1)
        if len(ex) != len(X):
            raise ValueError("extra_dOut_sdf must have one value per input")
        dOut[:, 0] += ex
    deltas = [None] * len(mlp.W)
    d = dOut
    for i in range(len(mlp.W) - 1, -1, -1):
        if i < len(mlp.W) - 1:
            d = d * (1.0 - acts[i + 1] ** 2)
        gradsW = acts[i].T @ d + l2 * mlp.W[i]
        gradsb = np.sum(d, axis=0)
        deltas[i] = [gradsW, gradsb]
        if i > 0:
            d = d @ mlp.W[i].T
    use_lip = (float(lipschitz_weight) > 0.0 or float(lipschitz_eikonal_weight) > 0.0)
    if use_lip and points is not None:
        P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        rh = max(float(root_half), 1e-6)
        eik_w = np.maximum(np.asarray(normal_weights, dtype=np.float64).reshape(-1), 0.0) if normal_weights is not None else np.maximum(lip_weights, 0.0)
        loss_lip, pgrads = mlp.lipschitz_penalty(
            X, P, root_half=rh, lip_weights=np.maximum(lip_weights, 0.0), eik_weights=eik_w,
            cap=float(lipschitz_cap), lip_weight=float(lipschitz_weight),
            eik_weight=float(lipschitz_eikonal_weight))
        loss += loss_lip
        for li in range(len(deltas)):
            deltas[li][0] = deltas[li][0] + pgrads[li][0]
            deltas[li][1] = deltas[li][1] + pgrads[li][1]
    return loss, [(dg[0], dg[1]) for dg in deltas]


def coupled_interp_loss_and_grads(heads, X, Y, head_weights, points, root_half,
                                  normal_targets=None, normal_weights=None,
                                  normal_loss_weight: float = 0.0, normal_unit_weight: float = 0.0,
                                  lipschitz_weight: float = 0.0, lipschitz_eikonal_weight: float = 0.0,
                                  lipschitz_cap: float = 1.0, interp_weight: float = 0.0,
                                  interp_alphas=None, l2: float = 1e-5):
    """Joint per-head distillation loss plus adjacent-LOD interpolation blend loss.

    In addition to each head's own weighted SDF/normal/Lipschitz objective, every adjacent
    pair of LOD heads ``(l, l+1)`` is evaluated at fractional interpolation parameters
    ``alpha``::

        pred = (1 - alpha) * head_l(X)[:, 0] + alpha * head_{l+1}(X)[:, 0]

    and penalized against the original reference SDF.  Gradients flow analytically into both
    heads' scalar SDF outputs.  Returns ``(total_loss, grads_per_head)`` where each entry of
    ``grads_per_head`` is a list of ``(gradW, gradb)`` matching the head's parameter layers.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1: Y = Y.reshape(-1, 1)
    N = max(len(X), 1)
    n_heads = len(heads)
    if n_heads == 0:
        raise ValueError("coupled_interp_loss_and_grads requires at least one head")
    if len(head_weights) != n_heads:
        raise ValueError("head_weights must have one weight vector per head")
    acts_all = []
    outs_scalar = []
    for h in heads:
        acts = h._forward(X)
        acts_all.append(acts)
        outs_scalar.append(acts[-1][:, 0])
    # Adjacent-LOD blend loss and analytical output gradients.
    alphas = [0.25, 0.5, 0.75] if interp_alphas is None else [float(a) for a in interp_alphas]
    extra = [np.zeros(len(X), dtype=np.float64) for _ in range(n_heads)]
    loss_interp = 0.0
    if float(interp_weight) > 0.0 and n_heads > 1 and len(alphas) > 0:
        y_sdf = Y[:, 0]
        ws_heads = [np.asarray(w, dtype=np.float64).reshape(-1) for w in head_weights]
        n_pairs = n_heads - 1
        scale = float(interp_weight) / float(max(1, n_pairs * len(alphas)))
        for l in range(n_pairs):
            wl = ws_heads[l]; wr = ws_heads[l + 1]
            for a in alphas:
                pred = (1.0 - a) * outs_scalar[l] + a * outs_scalar[l + 1]
                err = pred - y_sdf
                wb = (1.0 - a) * wl + a * wr
                loss_interp += scale * float(np.mean(wb * err * err))
                dpred = (2.0 * scale / N) * wb * err
                extra[l] += (1.0 - a) * dpred
                extra[l + 1] += a * dpred
    losses = []
    grads = []
    for i, h in enumerate(heads):
        lh, gh = _mlp_loss_and_grads_single(
            h, X, acts_all[i], Y, head_weights[i], points, root_half,
            normal_targets=normal_targets, normal_weights=normal_weights,
            normal_loss_weight=normal_loss_weight, normal_unit_weight=normal_unit_weight,
            lipschitz_weight=lipschitz_weight, lipschitz_eikonal_weight=lipschitz_eikonal_weight,
            lipschitz_cap=lipschitz_cap, l2=l2, extra_dOut_sdf=extra[i])
        losses.append(lh)
        grads.append(gh)
    return float(sum(losses) + loss_interp), grads


def fit_coupled_interp_heads(heads, X, Y, head_weights, points, root_half,
                             normal_targets=None, normal_weights=None,
                             normal_loss_weight: float = 0.0, normal_unit_weight: float = 0.0,
                             lipschitz_weight: float = 0.0, lipschitz_eikonal_weight: float = 0.0,
                             lipschitz_cap: float = 1.0, interp_weight: float = 0.0,
                             interp_alphas=None, epochs: int = 0, lr: float = 0.01,
                             l2: float = 1e-5, rng=None):
    """Fine-tune all per-LOD heads jointly with the adjacent-LOD interpolation objective.

    Each head keeps its own Adam moments and parameter tensors; the per-head gradients include
    the exact blend-loss contribution computed by :func:`coupled_interp_loss_and_grads`.
    Returns the per-epoch total loss history.
    """
    X = np.asarray(X, dtype=np.float64)
    history = []
    eps = 1e-8
    beta1, beta2 = 0.9, 0.999
    for ep in range(int(epochs)):
        loss, grads = coupled_interp_loss_and_grads(
            heads, X, Y, head_weights, points, root_half,
            normal_targets=normal_targets, normal_weights=normal_weights,
            normal_loss_weight=normal_loss_weight, normal_unit_weight=normal_unit_weight,
            lipschitz_weight=lipschitz_weight, lipschitz_eikonal_weight=lipschitz_eikonal_weight,
            lipschitz_cap=lipschitz_cap, interp_weight=interp_weight,
            interp_alphas=interp_alphas, l2=l2)
        for h, gh in zip(heads, grads):
            h.t += 1
            bc1 = 1.0 - beta1 ** h.t
            bc2 = 1.0 - beta2 ** h.t
            for i in range(len(h.W)):
                gW, gb = gh[i]
                h.mW[i] = beta1 * h.mW[i] + (1 - beta1) * gW
                h.vW[i] = beta2 * h.vW[i] + (1 - beta2) * (gW * gW)
                h.mb[i] = beta1 * h.mb[i] + (1 - beta1) * gb
                h.vb[i] = beta2 * h.vb[i] + (1 - beta2) * (gb * gb)
                h.W[i] -= lr * (h.mW[i] / bc1) / (np.sqrt(h.vW[i] / bc2) + eps)
                h.b[i] -= lr * (h.mb[i] / bc1) / (np.sqrt(h.vb[i] / bc2) + eps)
        history.append(float(loss))
    return history

def _feature_jacobian_unscaled(u: np.ndarray) -> np.ndarray:
    """Jacobian d featurize / d u where u = p / root_half (shape N,16,3)."""
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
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
    return J


class NeuralSDFField:
    """Wraps the coordinate neural architecture, handling normalized SDF and gradients."""
    def __init__(self, mlp, root_half: float = 0.62):
        self.mlp = mlp
        self.root_half = float(root_half)

    def encode(self, pp: np.ndarray) -> np.ndarray:
        if hasattr(self.mlp, "encode_points"):
            return self.mlp.encode_points(pp, self.root_half)
        return featurize(pp, self.root_half)

    def sdf(self, points):
        p = np.asarray(points, dtype=np.float64)
        single = p.ndim == 1
        pp = p.reshape(1, 3) if single else p
        X = self.encode(pp)
        val = self.mlp.predict(X)[:, 0] * self.root_half
        return float(val[0]) if single else val

    def uncertainty(self, points):
        if hasattr(self.mlp, "uncertainty"):
            return self.mlp.uncertainty(points, self.root_half)
        p = np.asarray(points, dtype=np.float64)
        return np.zeros(len(p.reshape(1, 3)) if p.ndim == 1 else len(p), dtype=np.float64)

    def sdf_and_gradient(self, points):
        p = np.asarray(points, dtype=np.float64)
        single = p.ndim == 1
        pp = p.reshape(1, 3) if single else p
        # Architectures with their own raw-point gradient interface (hash grids etc.).
        if hasattr(self.mlp, "predict_and_grad_points"):
            sdf, grad = self.mlp.predict_and_grad_points(pp, self.root_half)
            if single:
                return float(np.asarray(sdf).reshape(-1)[0]), np.asarray(grad).reshape(3)
            return np.asarray(sdf), np.asarray(grad)
        # Advanced featurized nets explicitly flag analytic input gradients of the SDF output.
        if bool(getattr(self.mlp, "analytic_input_grad", False)):
            X = self.encode(pp)
            out, gX = self.mlp.predict_and_grad_input(X, 0)
            u = pp / max(self.root_half, 1e-6)
            J = _feature_jacobian_unscaled(u)
            grad = np.einsum("nd,ndc->nc", gX, J)
            sdf = out[:, 0] * self.root_half
            if single:
                return float(sdf[0]), grad[0]
            return sdf, grad
        # Legacy NumpyMLP trained with an auxiliary normal head: preserve exact baseline behavior.
        if getattr(self.mlp, "dims", [0, 0, 0])[-1] >= 4:
            X = self.encode(pp)
            out = self.mlp.predict(X)
            sdf = out[:, 0] * self.root_half
            grad = out[:, 1:4]
            if single: return float(sdf[0]), grad[0]
            return sdf, grad
        X = self.encode(pp)
        out, gX = self.mlp.predict_and_grad_input(X)
        u = pp / max(self.root_half, 1e-6)
        J = _feature_jacobian_unscaled(u)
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
                       device: str = "auto", hidden: int = 32, lr: float = 0.008,
                       architecture: str = "mlp", loss_weights=None,
                       validation_dataset=None, early_stopping_patience: int = 0,
                       siren_config=None, hash_config=None, ensemble_size: int = 3) -> tuple[NeuralSDFField, dict]:
    """Train a coordinate neural SDF field on the balanced solid+surface dataset.

    All architectures share the geometry loss in ``advanced.neural_architectures``:
    a balanced signed-distance regression term over the full solid interior/exterior
    volume, a separate near-surface term, a sign-margin hinge that prevents interior
    holes or phantom exterior solids, normal alignment and an eikonal surrogate.
    """
    from .advanced.neural_architectures import train_advanced_neural_field, _balanced_training_weights
    # Optional accelerated PyTorch path for the reference MLP on CUDA; every path shares the
    # balanced solid-volume + surface + sign-margin loss (never surface-only emphasis).
    if architecture == "mlp" and str(device).lower() in ("auto", "cuda"):
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                points = np.asarray(dataset["pos"], dtype=np.float64)
                ref = np.asarray(dataset["ref"], dtype=np.float64)
                normals = np.asarray(dataset["normal"], dtype=np.float64)
                wd = _balanced_training_weights(dataset, root_half)
                X = featurize(points, root_half)
                Y = np.concatenate([(ref / max(root_half, 1e-6)).reshape(-1, 1), normals.reshape(-1, 3)], axis=1)
                lw = {"sdf": 1.0, "normal": 0.35, "eikonal": 0.08, "curvature": 0.0,
                      "sign": 0.35, "surface": 0.55}
                if loss_weights:
                    lw.update({k: float(v) for k, v in loss_weights.items() if k in lw})
                dev = torch.device("cuda")
                torch.manual_seed(int(seed))
                tmodel = torch.nn.Sequential(
                    torch.nn.Linear(X.shape[1], hidden), torch.nn.Tanh(),
                    torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
                    torch.nn.Linear(hidden, 4)).to(dev)
                opt = torch.optim.Adam(tmodel.parameters(), lr=lr)
                Xt = torch.tensor(X, dtype=torch.float32, device=dev)
                Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
                ws = torch.tensor(wd["sdf"], dtype=torch.float32, device=dev)
                wn = torch.tensor(wd["normal"], dtype=torch.float32, device=dev)
                wsurf = torch.tensor(wd["surface"], dtype=torch.float32, device=dev)
                wsign = torch.tensor(wd["sign"], dtype=torch.float32, device=dev)
                sign_margin = float(wd["sign_margin"])
                target_n = Yt[:, 1:4] / torch.clamp(torch.linalg.norm(Yt[:, 1:4], dim=1, keepdim=True), min=1e-8)
                sign_t = torch.where(Yt[:, 0] < 0, -torch.ones_like(Yt[:, 0]), torch.ones_like(Yt[:, 0]))
                hist = []
                for ep in range(int(epochs)):
                    opt.zero_grad()
                    out = tmodel(Xt)
                    err = out[:, 0] - Yt[:, 0]
                    l_sdf = (ws * err * err).sum() / torch.clamp(ws.sum(), min=1e-9)
                    l_surf = (wsurf * err * err).sum() / torch.clamp(wsurf.sum(), min=1e-9)
                    margins = torch.clamp(torch.abs(Yt[:, 0]) * 0.5, max=sign_margin)
                    viol = torch.clamp(margins - sign_t * out[:, 0], min=0.0)
                    l_sign = (wsign * viol * viol).sum() / torch.clamp(wsign.sum(), min=1e-9)
                    pn = out[:, 1:4]
                    unit = pn / torch.clamp(torch.linalg.norm(pn, dim=1, keepdim=True), min=1e-8)
                    dots = torch.sum(unit * target_n, dim=1)
                    l_norm = (wn * (1.0 - torch.clamp(dots, -1.0, 1.0))).sum() / torch.clamp(wn.sum(), min=1e-9)
                    l_eik = (((torch.linalg.norm(pn, dim=1) - 1.0) ** 2) * wn).sum() / torch.clamp(wn.sum(), min=1e-9)
                    loss = (lw["sdf"] * l_sdf + lw["surface"] * l_surf + lw["sign"] * l_sign +
                            lw["normal"] * l_norm + lw["eikonal"] * l_eik)
                    loss.backward(); opt.step()
                    hist.append(float(loss.detach().cpu().item()))
                mlp = NumpyMLP(X.shape[1], hidden, 4, seed, depth=2)
                lin_layers = [layer for layer in tmodel if isinstance(layer, torch.nn.Linear)]
                mlp.W = [layer.weight.detach().cpu().numpy().T.astype(np.float64) for layer in lin_layers]
                mlp.b = [layer.bias.detach().cpu().numpy().astype(np.float64) for layer in lin_layers]
                # Preserve Adam moments in the exported NumPy state where available.
                opt_state = opt.state
                for li, layer in enumerate(lin_layers):
                    stt = opt_state.get(layer.weight)
                    if stt and "exp_avg" in stt:
                        mlp.mW[li] = stt["exp_avg"].detach().cpu().numpy().T.astype(np.float64)
                        mlp.vW[li] = stt["exp_avg_sq"].detach().cpu().numpy().T.astype(np.float64)
                    stb = opt_state.get(layer.bias)
                    if stb and "exp_avg" in stb:
                        mlp.mb[li] = stb["exp_avg"].detach().cpu().numpy().astype(np.float64)
                        mlp.vb[li] = stb["exp_avg_sq"].detach().cpu().numpy().astype(np.float64)
                mlp.t = int(epochs)
                info = {"backend": "torch", "device": str(dev), "architecture": "mlp",
                        "epochs": int(epochs), "hidden": int(hidden), "input_dim": int(X.shape[1]),
                        "output_dim": 4, "training_samples": int(len(points)), "seed": int(seed),
                        "solid_weight_fraction": float(np.sum(wd["sdf"] * (np.abs(ref) > 0.06)) / max(float(np.sum(wd["sdf"])), 1e-9)),
                        "sign_weight_fraction": float(np.sum(wd["sign"]) / max(float(np.sum(wd["sdf"])), 1e-9)),
                        "initial_loss": float(hist[0]) if hist else None,
                        "final_loss": float(hist[-1]) if hist else None,
                        "loss_history": [float(x) for x in hist],
                        "loss_weights": lw,
                        "loss_components_final": {"total": float(hist[-1]) if hist else 0.0}}
                return NeuralSDFField(mlp, root_half), info
        except Exception:
            pass
    return train_advanced_neural_field(
        dataset, root_half=root_half, epochs=epochs, seed=seed, hidden=hidden, lr=lr,
        architecture=architecture, loss_weights=loss_weights,
        validation_dataset=validation_dataset, early_stopping_patience=early_stopping_patience,
        siren_config=siren_config, hash_config=hash_config, ensemble_size=ensemble_size)


class PrimitiveTypeClassifier:
    """Synthetic-patch classifier over the nine analytical primitive families.

    Training examples include random rotations, translations, anisotropic scales,
    probe offsets and value noise; real geometric patches can be appended through
    ``add_examples``.
    """
    def __init__(self, input_dim=27, hidden=32, seed=7):
        self.mlp = NumpyMLP(input_dim, hidden, 9, seed=seed, depth=1)
        self.trained = False
        self.augmentation_counts = {}

    def _patch_features(self, eval_fn, centers, half=0.22):
        # 3x3x3 probes around each center; normalized SDF values.
        offs = np.array([[(ix - 1) * half, (iy - 1) * half, (iz - 1) * half]
                         for iz in range(3) for iy in range(3) for ix in range(3)], dtype=np.float64)
        feats = []
        for c in centers:
            vals = eval_fn(np.asarray(c, dtype=np.float64)[None, :] + offs)
            vals = np.asarray(vals, dtype=np.float64) / max(half, 1e-6)
            feats.append(vals.ravel())
        return np.asarray(feats, dtype=np.float64)

    def _feature_from_point_fn(self, field, points, half=0.22):
        """Compute 27-D patch features from a NeuralSDFField-like object or callable."""
        offs = np.array([[(ix - 1) * half, (iy - 1) * half, (iz - 1) * half]
                         for iz in range(3) for iy in range(3) for ix in range(3)], dtype=np.float64)
        fn = field.sdf if hasattr(field, "sdf") else field
        feats = []
        for c in np.asarray(points, dtype=np.float64).reshape(-1, 3):
            vals = np.asarray(fn(c[None, :] + offs), dtype=np.float64) / max(half, 1e-6)
            feats.append(vals.ravel())
        return np.asarray(feats, dtype=np.float64)

    def train(self, seed=7, per_class=80, epochs=25, n_augment=2, noise_std=0.03,
              real_examples=None):
        rng = np.random.default_rng(seed)
        Xs = []; ys = []
        half = 0.22
        offs = np.array([[(ix - 1) * half, (iy - 1) * half, (iz - 1) * half]
                         for iz in range(3) for iy in range(3) for ix in range(3)], dtype=np.float64)
        # Random rotation/translation/scale/noise augmentation per example.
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
                for aug in range(1 + max(0, int(n_augment))):
                    if aug == 0:
                        vals = primitive_sdf_local(typ, shape, offs)
                        scale_norm = half
                    else:
                        # Random rotation (axis-angle matrix), translation, anisotropic scale.
                        axis = rng.normal(0, 1, 3); axis /= max(np.linalg.norm(axis), 1e-9)
                        ang = rng.uniform(-math.pi, math.pi)
                        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                        R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)
                        shift = rng.uniform(-0.14, 0.14, 3)
                        sc = rng.uniform(0.65, 1.5)
                        aniso = rng.uniform(0.8, 1.25, 3)
                        world = (offs * aniso[None, :]) @ R.T + shift[None, :]
                        local = world / sc
                        vals = primitive_sdf_local(typ, shape * sc, local)
                        if noise_std > 0:
                            vals = vals + rng.normal(0.0, noise_std * half, size=vals.shape)
                        # Normalize by the patch scale in world units; clamp to finite range.
                        scale_norm = half * max(float(np.min(aniso)), 0.5) * max(sc, 0.5)
                    vals = np.asarray(vals, dtype=np.float64)
                    vals = np.where(np.isfinite(vals), vals, 1e3)
                    Xs.append(vals / max(scale_norm, 1e-6)); ys.append(typ)
        if real_examples:
            for feat, label in real_examples:
                Xs.append(np.asarray(feat, dtype=np.float64).ravel())
                ys.append(int(label))
        X = np.asarray(Xs, dtype=np.float64); y = np.asarray(ys, dtype=np.int64)
        # Record augmentation counts for diagnostics.
        self.augmentation_counts = {"per_class": int(per_class), "n_augment": int(n_augment),
                                    "synthetic_examples": int(len(X) - len(real_examples or [])),
                                    "real_examples": int(len(real_examples or []))}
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
        features = np.asarray(features, dtype=np.float64)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if not self.trained:
            return np.full((len(features), 9), 1.0 / 9.0)
        logits = self.mlp.predict(features)
        logits = logits - logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        return ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)

    def predict(self, features: np.ndarray):
        probs = self.predict_proba(features)
        return np.argmax(probs, axis=1), np.max(probs, axis=1)

    def predict_topk(self, features: np.ndarray, k: int = 3):
        probs = self.predict_proba(features)
        k = max(1, min(int(k), probs.shape[1]))
        order = np.argsort(probs, axis=1)[:, ::-1][:, :k]
        top_probs = np.take_along_axis(probs, order, axis=1)
        return order, top_probs

    def add_examples(self, features: np.ndarray, labels: np.ndarray) -> None:
        # Store incremental examples for future retraining (not needed for frozen classifier).
        if not hasattr(self, "_extra_examples"):
            self._extra_examples = []
        for f, y in zip(np.asarray(features, dtype=np.float64), np.asarray(labels, dtype=np.int64)):
            self._extra_examples.append((f.ravel(), int(y)))
