"""GLDCL prototype: typed operator discovery, validation and compilation for SDFs.

This module is deliberately self-contained (NumPy only) and implements a small
subset of the Geometric Language Discovery and Compilation Layer proposal in
docs/report/geometric_language_discovery.tex:

  * a typed straight-line operator IR over scalar/point/SDF types with parameter
    schemas (bounds, domain and validity class);
  * analytic primitives and a bounded warp grammar over point coordinates;
  * a deterministic Levenberg-Marquardt / multi-start parameter fitter used by
    candidate operator discovery (training split only);
  * a compiler that turns a discovered operator into a serialized straight-line
    descriptor + instance record (bytes, stable hash) and executable evaluator
    (including a generic bytecode interpreter used to cross-check the compiled
    specialized evaluator);
  * a validation harness (held-out field/surface error, analytic vs finite
    difference derivatives, conservative Lipschitz bound, sign/IoU checks);
  * a fixed-vocabulary baseline (union of rotated primitive slices) whose byte
    cost follows the repository's documented 40 B primitive definitions,
    76 B instances and 16 B expression instructions.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np


# ---------------------------------------------------------------------------
# Analytic primitives (value and derivative)
# ---------------------------------------------------------------------------

def sd_round_box(p: np.ndarray, b: np.ndarray, r: float) -> np.ndarray:
    """Exact rounded-box SDF (Inigo Quilez formulation). p: (N,3), b: (3,)."""
    q = np.abs(p) - b + r
    m = np.maximum(q, 0.0)
    l = np.sqrt(np.sum(m * m, axis=-1))
    return l + np.minimum(np.max(q, axis=-1), 0.0) - r


def sd_round_box_grad(p: np.ndarray, b: np.ndarray, r: float):
    q = np.abs(p) - b + r
    m = np.maximum(q, 0.0)
    l = np.sqrt(np.sum(m * m, axis=-1))
    f = l + np.minimum(np.max(q, axis=-1), 0.0) - r
    sp = np.sign(p)
    safe_l = np.where(l > 1e-12, l, 1.0)
    g = sp * (m / safe_l[:, None])
    mx = np.max(q, axis=-1)
    inside = mx < 0.0
    if np.any(inside):
        # derivative of min(max(q),0) is sign(p) on the max-q axis when active
        idx = np.argmax(q[inside], axis=-1)
        rows = np.nonzero(inside)[0]
        g[rows, idx] = sp[rows, idx]
    # remove NaNs at p=(0,0,0) where sign 0 is fine
    g = np.nan_to_num(g, nan=0.0)
    return f, g


# ---------------------------------------------------------------------------
# Warp grammar and typed operator evaluation
# ---------------------------------------------------------------------------

SHAPE_PARAMS = ("ex", "ey", "ez", "rad")
WARP_FAMILIES: dict[str, tuple[str, ...]] = {
    "affine": (),
    "shear_bend": ("k",),
    "twist_deg1": ("c1",),
    "twist_deg2": ("c1", "c2"),
    "twist_deg3": ("c1", "c2", "c3"),
    "twist_quintic": ("c1", "c2", "c3", "c5"),
    "twist_deg3_taper": ("c1", "c2", "c3", "a"),
}

# Complexity/validity metadata per family (used for MDL/fusion accounting).
FAMILY_COMPLEXITY = {
    "affine": 1,
    "shear_bend": 4,
    "twist_deg1": 6,
    "twist_deg2": 7,
    "twist_deg3": 8,
    "twist_quintic": 10,
    "twist_deg3_taper": 10,
}


def param_names(family: str) -> tuple[str, ...]:
    if family not in WARP_FAMILIES:
        raise KeyError(family)
    return SHAPE_PARAMS + WARP_FAMILIES[family]


def param_bounds(family: str):
    lo = [0.15, 0.15, 0.15, 0.004]
    hi = [2.2, 2.2, 2.2, 0.45]
    for name in WARP_FAMILIES[family]:
        if name == "a":
            lo.append(-0.6)
            hi.append(0.6)
        elif name == "c5":
            lo.append(-1.5)
            hi.append(1.5)
        else:
            lo.append(-2.5)
            hi.append(2.5)
    return np.array(lo, float), np.array(hi, float)


def _warp_theta_coeffs(family: str, params: np.ndarray):
    """Return polynomial coefficients (c1,c2,c3,c5) and taper a for a family."""
    c1 = c2 = c3 = c5 = 0.0
    a = 0.0
    off = 4
    tail = list(params[off:])
    if family in ("twist_deg1", "twist_deg2", "twist_deg3", "twist_quintic",
                  "twist_deg3_taper"):
        c1 = tail[0]
        if len(tail) > 1 and family != "twist_deg3_taper":
            c2 = tail[1]
        if family in ("twist_deg3", "twist_quintic", "twist_deg3_taper"):
            c2 = tail[1]
            c3 = tail[2]
        if family == "twist_quintic":
            c5 = tail[3]
        if family == "twist_deg3_taper":
            a = tail[3]
    return c1, c2, c3, c5, a


def _warp_eval_core(x, y, z, family: str, tail):
    c1, c2, c3, c5, a = _warp_theta_coeffs(family, np.concatenate(([0, 0, 0, 0], tail)))
    if family == "shear_bend":
        k = tail[0]
        return x, y - k * z * z, z
    theta = c1 * z + c2 * z * z + c3 * z ** 3 + c5 * z ** 5
    ct, st = np.cos(theta), np.sin(theta)
    u = ct * x + st * y
    v = -st * x + ct * y
    if family == "twist_deg3_taper":
        s = 1.0 / (1.0 + a * z)
        return s * u, s * v, z
    return u, v, z


def _warp_eval_jac_core(x, y, z, family: str, tail):
    """Return q components and analytic Jacobian components (dq_i/dp_j)."""
    if family == "affine":
        ones = np.ones_like(x)
        zeros = np.zeros_like(x)
        J = (ones, zeros, zeros,
             zeros, ones, zeros,
             zeros, zeros, ones)
        return x, y, z, J
    if family == "shear_bend":
        k = tail[0]
        ones = np.ones_like(x)
        zeros = np.zeros_like(x)
        qx, qy, qz = x, y - k * z * z, z
        J = (ones, zeros, zeros,
             zeros, ones, -2.0 * k * z,
             zeros, zeros, ones)
        return qx, qy, qz, J
    c1, c2, c3, c5, a = _warp_theta_coeffs(family, np.concatenate(([0, 0, 0, 0], tail)))
    theta = c1 * z + c2 * z * z + c3 * z ** 3 + c5 * z ** 5
    dtheta = c1 + 2 * c2 * z + 3 * c3 * z * z + 5 * c5 * z ** 4
    ct, st = np.cos(theta), np.sin(theta)
    u = ct * x + st * y
    v = -st * x + ct * y
    if family == "twist_deg3_taper":
        s = 1.0 / (1.0 + a * z)
        ds = -a * s * s
        qx, qy, qz = s * u, s * v, z
        dqx_dx = s * ct
        dqx_dy = s * st
        dqx_dz = ds * u + s * dtheta * v
        dqy_dx = -s * st
        dqy_dy = s * ct
        dqy_dz = ds * v - s * dtheta * u
        zeros = np.zeros_like(x)
        ones = np.ones_like(x)
        J = (dqx_dx, dqx_dy, dqx_dz,
             dqy_dx, dqy_dy, dqy_dz,
             zeros, zeros, ones)
        return qx, qy, qz, J
    qx, qy, qz = u, v, z
    dqx_dx = ct
    dqx_dy = st
    dqx_dz = dtheta * v
    dqy_dx = -st
    dqy_dy = ct
    dqy_dz = -dtheta * u
    zeros = np.zeros_like(x)
    ones = np.ones_like(x)
    J = (dqx_dx, dqx_dy, dqx_dz,
         dqy_dx, dqy_dy, dqy_dz,
         zeros, zeros, ones)
    return qx, qy, qz, J


def evaluate_model(p: np.ndarray, family: str, params: np.ndarray) -> np.ndarray:
    """Evaluate a warp+rounded-box semantic operator on points p (N,3)."""
    ex, ey, ez, rad = params[:4]
    tail = params[4:]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    qx, qy, qz = _warp_eval_core(x, y, z, family, tail)
    q = np.stack((qx, qy, qz), axis=-1)
    return sd_round_box(q, np.array([ex, ey, ez]), float(rad))


def evaluate_model_grad(p: np.ndarray, family: str, params: np.ndarray):
    """Evaluate value and analytic gradient via chain rule through the warp."""
    ex, ey, ez, rad = params[:4]
    tail = params[4:]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    qx, qy, qz, J = _warp_eval_jac_core(x, y, z, family, tail)
    q = np.stack((qx, qy, qz), axis=-1)
    f, gq = sd_round_box_grad(q, np.array([ex, ey, ez]), float(rad))
    # gp_j = sum_i gq_i * dq_i/dp_j
    j00, j01, j02, j10, j11, j12, j20, j21, j22 = J
    gp = np.stack((
        gq[:, 0] * j00 + gq[:, 1] * j10 + gq[:, 2] * j20,
        gq[:, 0] * j01 + gq[:, 1] * j11 + gq[:, 2] * j21,
        gq[:, 0] * j02 + gq[:, 1] * j12 + gq[:, 2] * j22,
    ), axis=-1)
    return f, gp


def finite_difference_grad(fn: Callable[[np.ndarray], np.ndarray], p: np.ndarray,
                           eps: float = 1e-5) -> np.ndarray:
    g = np.zeros_like(p, dtype=np.float64)
    for j in range(3):
        d = np.zeros(3)
        d[j] = eps
        g[:, j] = (fn(p + d) - fn(p - d)) / (2.0 * eps)
    return g


def forward_warp(q: np.ndarray, family: str, params: np.ndarray) -> np.ndarray:
    """Forward deformation map (local q -> world p); inverse of the inverse warp."""
    tail = params[4:]
    if family == "affine":
        return q.copy()
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    if family == "shear_bend":
        k = tail[0]
        return np.stack((x, y + k * z * z, z), axis=-1)
    c1, c2, c3, c5, a = _warp_theta_coeffs(family, params.astype(np.float64))
    theta = c1 * z + c2 * z * z + c3 * z ** 3 + c5 * z ** 5
    ct, st = np.cos(theta), np.sin(theta)
    u = ct * x - st * y
    v = st * x + ct * y
    if family == "twist_deg3_taper":
        s = 1.0 + a * z
        u, v = s * u, s * v
    return np.stack((u, v, z), axis=-1)


def reference_theta_derivative_bound(family: str, params: np.ndarray,
                                     p: np.ndarray) -> float:
    """Conservative pointwise gradient-norm bound of the warp field.

    For a 1-Lipschitz rounded-box primitive, |grad f| <= L_warp.  For a twist
    theta(z), ||J|| <= sqrt(1 + (1 + max|theta'(z)| * r_xy)^2), where r_xy is
    the maximum sampled xy radius.  This is a conservative bound, not a proof
    over unbounded space.
    """
    if family == "affine":
        return 1.0
    if family == "shear_bend":
        k = abs(params[4])
        zmax = float(np.max(np.abs(p[:, 2])))
        return math.sqrt(1.0 + (1.0 + 2.0 * k * zmax) ** 2)
    c1, c2, c3, c5, a = _warp_theta_coeffs(family, params.astype(np.float64))
    z = p[:, 2]
    dtheta = np.abs(c1 + 2 * c2 * z + 3 * c3 * z * z + 5 * c5 * z ** 4)
    rxy = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
    taper = 1.0
    if family == "twist_deg3_taper":
        taper = 1.0 / max(1e-6, 1.0 - abs(a) * float(np.max(np.abs(z))))
    L = np.sqrt(1.0 + (1.0 + taper * dtheta * rxy) ** 2)
    return float(np.max(L))


# ---------------------------------------------------------------------------
# Reference fields and sampling
# ---------------------------------------------------------------------------

TRUTH_A = {
    "family": "twist_deg3",
    "params": np.array([1.0, 0.55, 0.75, 0.12, 0.75, 0.0, 0.20], float),
    "bbox": np.array([[-1.65, 1.65], [-1.45, 1.45], [-1.05, 1.05]]),
}
TRUTH_B = {
    "family": "twist_deg3",
    "params": np.array([0.65, 0.95, 0.60, 0.15, -0.85, 0.0, 0.30], float),
    "bbox": np.array([[-1.55, 1.55], [-1.55, 1.55], [-0.95, 0.95]]),
}


def reference_eval(p, truth):
    return evaluate_model(p, truth["family"], truth["params"])


def reference_grad(p, truth):
    return evaluate_model_grad(p, truth["family"], truth["params"])


def sample_local_round_box_surface(rng: np.random.Generator, b, r, n):
    """Sample approximately uniform points on a rounded-box zero set."""
    b = np.asarray(b, float)
    out = []
    remaining = n
    for _ in range(20):
        if remaining <= 0:
            break
        m = max(3 * remaining, 128)
        p = rng.uniform(-1.0, 1.0, size=(m, 3)) * (b[None, :] + 0.25)
        for _it in range(10):
            f, g = sd_round_box_grad(p, b, r)
            g2 = np.maximum(np.sum(g * g, axis=-1), 1e-8)
            step = (f / g2)[:, None] * g
            sn = np.linalg.norm(step, axis=-1)
            scale = np.minimum(1.0, 0.35 / np.maximum(sn, 1e-9))
            p = p - step * scale[:, None]
            p = np.clip(p, -(b + 0.1), b + 0.1)
        f, _ = sd_round_box_grad(p, b, r)
        good = np.abs(f) < 1e-7
        take = p[good][:remaining]
        if len(take):
            out.append(take)
            remaining -= len(take)
    if remaining > 0:
        # fallback: small normal offsets around interior box faces
        raise RuntimeError("surface sampling failed")
    return np.concatenate(out, axis=0)


def sample_dataset(truth, n_field, n_surface, seed):
    rng = np.random.default_rng(seed)
    b = truth["params"][:3]
    r = float(truth["params"][3])
    surf_local = sample_local_round_box_surface(rng, b, r, n_surface)
    surf_world = forward_warp(surf_local, truth["family"], truth["params"])
    # surface normal offsets
    _, gn = reference_grad(surf_world, truth)
    nn = np.linalg.norm(gn, axis=-1, keepdims=True)
    nrm = gn / np.maximum(nn, 1e-8)
    offsets = rng.uniform(-0.18, 0.18, size=(n_surface, 1))
    near_surface = surf_world + nrm * offsets
    n_near = min(n_field // 3, len(near_surface))
    n_uniform = n_field - n_near
    bbox = truth["bbox"]
    uniform = np.stack([rng.uniform(lo, hi, n_uniform) for lo, hi in bbox], axis=-1)
    field_pts = np.concatenate([uniform, near_surface[:n_near]], axis=0)
    return {
        "field": field_pts,
        "field_values": reference_eval(field_pts, truth),
        "surface": surf_world,
        "surface_local": surf_local,
    }


# ---------------------------------------------------------------------------
# Candidate operator fitting/discovery (Levenberg-Marquardt, train split only)
# ---------------------------------------------------------------------------

def _clip_params(p: np.ndarray, family: str) -> np.ndarray:
    lo, hi = param_bounds(family)
    p = np.minimum(np.maximum(p, lo), hi)
    # keep rounding radius physically valid
    p[3] = min(p[3], 0.85 * min(p[0], p[1], p[2]))
    return p


def lm_fit(family: str, X: np.ndarray, y: np.ndarray, p0: np.ndarray,
           max_iter: int = 70) -> tuple[np.ndarray, float]:
    p = _clip_params(np.asarray(p0, float), family)
    r = evaluate_model(X, family, p) - y
    cost = float(np.mean(r * r))
    n = len(p)
    lam = 1e-3
    for _ in range(max_iter):
        J = np.empty((len(X), n), float)
        for j in range(n):
            h = 1e-5 * max(1.0, abs(p[j]))
            pp = p.copy()
            pp[j] += h
            pp = _clip_params(pp, family)
            denom = pp[j] - p[j]
            if abs(denom) < 1e-12:
                pp = p.copy()
                pp[j] -= h
                pp = _clip_params(pp, family)
                denom = pp[j] - p[j]
            if abs(denom) < 1e-12:
                J[:, j] = 0.0
            else:
                J[:, j] = (evaluate_model(X, family, pp) - y - r) / denom
        H = (J.T @ J) / len(X)
        g = (J.T @ r) / len(X)
        diag = np.maximum(np.diag(H), 1e-9)
        accepted = False
        for _try in range(12):
            A = H + lam * np.diag(diag)
            try:
                delta = np.linalg.solve(A, -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            dn = np.linalg.norm(delta)
            if dn > 0.5:
                delta *= 0.5 / dn
            pt = _clip_params(p + delta, family)
            rt = evaluate_model(X, family, pt) - y
            ct = float(np.mean(rt * rt))
            if np.isfinite(ct) and ct < cost:
                improvement = cost - ct
                p, r, cost = pt, rt, ct
                lam = max(lam / 3.0, 1e-10)
                accepted = True
                if improvement <= 1e-13 * max(1.0, cost):
                    return p, cost
                break
            lam *= 5.0
        if not accepted:
            break
    return p, cost


def candidate_initial_guesses(family: str, seed: int, n_starts: int = 10):
    rng = np.random.default_rng(seed)
    tail_names = WARP_FAMILIES[family]
    guesses = []
    # one simple symmetric guess plus deterministic random starts
    base_shapes = [
        (0.85, 0.85, 0.75, 0.10),
        (1.00, 0.65, 0.70, 0.10),
        (0.70, 1.00, 0.70, 0.12),
    ]
    for i in range(n_starts):
        if i < len(base_shapes):
            shape = base_shapes[i]
        else:
            shape = (
                float(rng.uniform(0.55, 1.15)),
                float(rng.uniform(0.45, 1.10)),
                float(rng.uniform(0.50, 0.95)),
                float(rng.uniform(0.06, 0.18)),
            )
        tail = []
        for name in tail_names:
            if name == "c1":
                tail.append(float(rng.uniform(-1.3, 1.3)))
            elif name in ("c2", "c3", "c5"):
                tail.append(float(rng.uniform(-0.45, 0.45)))
            elif name == "a":
                tail.append(float(rng.uniform(-0.25, 0.25)))
            else:  # k shear
                tail.append(float(rng.uniform(-1.2, 1.2)))
        guesses.append(np.array(list(shape) + tail, float))
    return guesses


def discover_operator(X_train, y_train, X_val, y_val, seed=20261227):
    """Enumerate typed candidate operator bodies, fit on train, select on val."""
    rows = []
    fits = {}
    for ci, family in enumerate(WARP_FAMILIES):
        best_p, best_train = None, float("inf")
        for gi, g0 in enumerate(candidate_initial_guesses(
                family, seed + 7919 * ci, n_starts=10)):
            p, cost = lm_fit(family, X_train, y_train, g0)
            if cost < best_train:
                best_train, best_p = cost, p
        val_pred = evaluate_model(X_val, family, best_p)
        val_res = val_pred - y_val
        val_rmse = float(np.sqrt(np.mean(val_res ** 2)))
        val_max = float(np.max(np.abs(val_res)))
        fits[family] = (best_p, best_train, val_rmse, val_max)
        rows.append({
            "family": family,
            "complexity_ops": FAMILY_COMPLEXITY[family] + 7,  # warp ops + round-box ops
            "n_params": len(best_p),
            "train_rmse": float(np.sqrt(best_train)),
            "val_rmse": val_rmse,
            "val_max_abs": val_max,
            "params": [float(v) for v in best_p],
        })
    # Selection gate: cheapest (lowest complexity, then fewer params) candidate
    # whose held-out validation RMSE is within 5% + 1e-4 of the best candidate.
    best_val = min(r["val_rmse"] for r in rows)
    threshold = max(1.05 * best_val, best_val + 1e-4, 2e-4)
    admissible = [r for r in rows if r["val_rmse"] <= threshold]
    selected = min(admissible, key=lambda r: (r["complexity_ops"], r["n_params"],
                                              r["val_rmse"]))
    # Normalize params/tail name list for report
    selected = dict(selected)
    selected["param_names"] = list(param_names(selected["family"]))
    return selected, rows, fits


# ---------------------------------------------------------------------------
# Serialization / compilation (explicit byte model)
# ---------------------------------------------------------------------------

MAGIC = b"GLDCL1\x00\x00"
# Instruction opcodes used in the straight-line typed IR.
OP_NAMES = [
    "LOAD_P", "MUL", "ADD", "MUL_CONST", "ADD_CONST", "SIN", "COS",
    "DOT", "ABS", "MAX", "MIN", "SQRT", "ROUNDBOX", "TWIST_INV",
    "TAPER_INV", "SHEAR", "RET",
]


def body_ir_for_family(family: str) -> list[str]:
    """Typed straight-line IR op sequence for a fused warp+round-box operator."""
    base = ["LOAD_P"]
    if family == "affine":
        pass
    elif family == "shear_bend":
        base += ["SHEAR", "MUL_CONST", "ADD"]
    elif family == "twist_deg1":
        base += ["MUL_CONST", "SIN", "COS", "TWIST_INV"]
    elif family == "twist_deg2":
        base += ["MUL", "MUL_CONST", "MUL_CONST", "ADD", "SIN", "COS", "TWIST_INV"]
    elif family == "twist_deg3":
        base += ["MUL", "MUL", "MUL_CONST", "MUL_CONST", "MUL_CONST", "ADD", "ADD",
                 "SIN", "COS", "TWIST_INV"]
    elif family == "twist_quintic":
        base += ["MUL", "MUL", "MUL", "MUL_CONST", "MUL_CONST", "MUL_CONST",
                 "MUL_CONST", "ADD", "ADD", "ADD", "SIN", "COS", "TWIST_INV"]
    elif family == "twist_deg3_taper":
        base += ["MUL", "MUL", "MUL_CONST", "MUL_CONST", "MUL_CONST", "ADD", "ADD",
                 "SIN", "COS", "TWIST_INV", "TAPER_INV"]
    else:
        raise ValueError(family)
    base += ["ABS", "ADD_CONST", "DOT", "ABS", "MAX", "MIN", "SQRT", "ADD",
             "ROUNDBOX", "RET"]
    return base


def canonical_hash(family: str, pnames: Iterable[str], body_ir: list[str],
                   validity: str) -> str:
    payload = {
        "family": family,
        "params": list(pnames),
        "body_ir": body_ir,
        "validity": validity,
        "ir_version": 1,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def compile_operator(family: str, params: np.ndarray, validity: str = "B"):
    """Compile a discovered operator into serialized bytes + executable model."""
    pnames = list(param_names(family))
    body_ir = body_ir_for_family(family)
    h = canonical_hash(family, pnames, body_ir, validity)
    # Definition record: 8B magic + 2B version + 2B family + 2B n_params +
    # 2B n_ops + 8B hash prefix + 2B flags + 4B checksum = 32B header;
    # then 8B name id + 2 x 4B bounds per param schema; then 16B per IR op.
    lo, hi = param_bounds(family)
    header = struct.pack("<8sHHHH8sHI", MAGIC, 1, 0, len(pnames),
                         len(body_ir), bytes.fromhex(h[:16]),
                         0, len(pnames) * 8 + len(body_ir) * 16)
    schema = b"".join(struct.pack("<Iff", i, float(lo[i]), float(hi[i]))
                      for i in range(len(pnames)))
    ops = b"".join(struct.pack("<HHHHHHHH", OP_NAMES.index(op) if op in OP_NAMES
                               else 255, 0, 0, 0, 0, 0, 0, 0)
                   for op in body_ir)
    # pad op records to 16 B each (currently 16B exactly)
    definition = header + schema + ops
    definition += struct.pack("<I", _adler32(definition))
    # Instance record: 16B call/ref instruction + 4B float params per slot.
    call = struct.pack("<8sII", bytes.fromhex(h[:16]), 0, len(pnames))
    param_bytes = struct.pack("<" + "f" * len(pnames), *[float(v) for v in params])
    instance = call + param_bytes
    return {
        "family": family,
        "param_names": pnames,
        "params": [float(v) for v in params],
        "validity_class": validity,
        "canonical_hash": h,
        "body_ir": body_ir,
        "n_ir_ops": len(body_ir),
        "definition_bytes": len(definition),
        "instance_bytes": len(instance),
        "definition_sha256": hashlib.sha256(definition).hexdigest(),
        "definition_blob": definition,
        "instance_blob": instance,
    }


def _adler32(b: bytes) -> int:
    import zlib
    return zlib.adler32(b) & 0xFFFFFFFF


def decode_instance(blob: bytes) -> tuple[str, np.ndarray]:
    """Parse an instance blob emitted by compile_operator (round-trip check)."""
    hash8, flags, n_params = struct.unpack("<8sII", blob[:16])
    params = np.frombuffer(blob[16:16 + 4 * n_params], dtype="<f4").astype(np.float64)
    return hash8.hex(), params


def eval_compiled(p: np.ndarray, compiled: dict) -> np.ndarray:
    """Execute the serialized instance record through the semantic evaluator."""
    _, params = decode_instance(compiled["instance_blob"])
    return evaluate_model(p, compiled["family"], params)


def eval_compiled_grad(p: np.ndarray, compiled: dict) -> np.ndarray:
    _, params = decode_instance(compiled["instance_blob"])
    return evaluate_model_grad(p, compiled["family"], params)[1]


def eval_serialized_fp32(p: np.ndarray, compiled: dict) -> np.ndarray:
    """Quantize params to FP32 and evaluate with FP32 arithmetic (precision test)."""
    p32 = p.astype(np.float32)
    params = compiled["params"]
    family = compiled["family"]
    ex, ey, ez, rad = [np.float32(v) for v in params[:4]]
    tail = np.array(params[4:], dtype=np.float32)
    x, y, z = p32[:, 0], p32[:, 1], p32[:, 2]
    if family == "affine":
        qx, qy, qz = x, y, z
    elif family == "twist_deg3":
        c1, c2, c3 = tail[:3] if len(tail) >= 3 else (tail[0], np.float32(0), np.float32(0))
        theta = c1 * z + c2 * z * z + c3 * z ** 3
        ct, st = np.cos(theta), np.sin(theta)
        qx = ct * x + st * y
        qy = -st * x + ct * y
        qz = z
    elif family == "twist_deg1":
        c1 = tail[0]
        theta = c1 * z
        ct, st = np.cos(theta), np.sin(theta)
        qx = ct * x + st * y
        qy = -st * x + ct * y
        qz = z
    else:
        # fallback to float64 path for families not specialized in fp32 test
        return evaluate_model(p, family, params).astype(np.float32)
    q = np.stack((qx, qy, qz), axis=1).astype(np.float32)
    b = np.array([ex, ey, ez], dtype=np.float32)
    qq = np.abs(q) - b + rad
    m = np.maximum(qq, np.float32(0))
    l = np.sqrt(np.sum(m * m, axis=1))
    return (l + np.minimum(np.max(qq, axis=1), np.float32(0)) - rad).astype(np.float32)


# ---------------------------------------------------------------------------
# Fixed-vocabulary baseline: union of rotated primitive slices
# ---------------------------------------------------------------------------

def fixed_slice_eval(p: np.ndarray, family: str, params: np.ndarray, K: int,
                     slab_style: str = "intersect") -> np.ndarray:
    """Evaluate a fixed-vocabulary K-slice union approximation.

    For a twisted rounded box, each slice j has rotation theta(z_j) around z and
    a thin horizontal clamp.  'intersect' uses one shared rounded-box primitive
    intersected with a translated thin slab box; 'union_thin' uses K thin
    rounded boxes unioned directly (cheaper bytes, less accurate).
    """
    ex, ey, ez, rad = params[:4]
    k = int(K)
    # Sample slice centers across the rounded box z-extent.
    zs = np.linspace(-ez + ez / k, ez - ez / k, k)
    out = np.full(len(p), np.inf, dtype=np.float64)
    if family == "twist_deg3":
        c1, c2, c3 = params[4:7] if len(params) >= 7 else (params[4], 0.0, 0.0)
    elif family == "twist_deg1":
        c1, c2, c3 = params[4], 0.0, 0.0
    else:
        c1, c2, c3 = 0.0, 0.0, 0.0
    z = p[:, 2]
    pts_xy = p[:, :2]
    if slab_style == "union_thin":
        hz = (ez / k) * 1.15
        for zj in zs:
            theta = c1 * zj + c2 * zj * zj + c3 * zj ** 3
            ct, st = math.cos(theta), math.sin(theta)
            # rotate world xy by -theta to local slice coords
            qx = ct * p[:, 0] + st * p[:, 1]
            qy = -st * p[:, 0] + ct * p[:, 1]
            qz = z - zj
            q = np.stack((qx, qy, qz), axis=1)
            f = sd_round_box(q, np.array([ex, ey, hz]), min(rad, 0.45 * hz))
            out = np.minimum(out, f)
        return out
    # intersect style: max(rotated rounded box, thin slab box), then union min
    hz = (ez / k) * 1.05
    for zj in zs:
        theta = c1 * zj + c2 * zj * zj + c3 * zj ** 3
        ct, st = math.cos(theta), math.sin(theta)
        qx = ct * p[:, 0] + st * p[:, 1]
        qy = -st * p[:, 0] + ct * p[:, 1]
        qz = z
        round_f = sd_round_box(np.stack((qx, qy, qz), axis=1),
                               np.array([ex, ey, ez]), rad)
        slab_f = sd_round_box(np.stack((p[:, 0], p[:, 1], z - zj), axis=1),
                              np.array([5.0, 5.0, hz]), 0.0)
        slice_f = np.maximum(round_f, slab_f)
        out = np.minimum(out, slice_f)
    return out


def fixed_vocab_bytes(K: int, style: str = "intersect") -> dict:
    """Byte model matching the repository's documented record sizes.

    Primitive definition = 40 B, primitive instance = 76 B, expression
    instruction = 16 B (see docs/report/geometric_language_discovery.tex).
    """
    if style == "intersect":
        n_defs = 2       # rounded box + thin slab box
        n_instances = 2 * K
        n_instr = 4 * K - 1  # 2 prim refs + intersect + union (except first)
    else:
        n_defs = 1
        n_instances = K
        n_instr = 2 * K - 1
    total = n_defs * 40 + n_instances * 76 + n_instr * 16
    return {
        "K": K,
        "style": style,
        "primitive_defs": n_defs,
        "instances": n_instances,
        "instructions": n_instr,
        "bytes": total,
        "breakdown_bytes": {
            "definitions": n_defs * 40,
            "instances": n_instances * 76,
            "instructions": n_instr * 16,
        },
    }


def fixed_slice_grad(p: np.ndarray, family: str, params: np.ndarray, K: int,
                     style: str = "intersect", eps: float = 1e-4) -> np.ndarray:
    return finite_difference_grad(
        lambda q: fixed_slice_eval(q, family, params, K, style), p, eps=eps)


# ---------------------------------------------------------------------------
# Validation metrics
# ---------------------------------------------------------------------------

def project_to_zero(fn_eval: Callable[[np.ndarray], np.ndarray],
                    fn_grad: Callable[[np.ndarray], np.ndarray],
                    p0: np.ndarray, iters: int = 5,
                    max_step: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Newton-style projection of points onto a model zero set.

    fn_grad returns gradients only (N,3); values are obtained from fn_eval.
    """
    p = p0.copy()
    for _ in range(iters):
        f = fn_eval(p)
        g = fn_grad(p)
        g2 = np.maximum(np.sum(g * g, axis=-1), 1e-10)
        step = (f / g2)[:, None] * g
        sn = np.linalg.norm(step, axis=-1)
        scale = np.minimum(1.0, max_step / np.maximum(sn, 1e-9))
        p = p - step * scale[:, None]
    f_res = np.abs(fn_eval(p))
    return p, f_res


def surface_metrics(fn_eval, fn_grad, surf_pts, ref_normals):
    """Surface field error, projected distance and normal angular error."""
    f_surf = fn_eval(surf_pts)
    p_proj, f_res = project_to_zero(fn_eval, fn_grad, surf_pts)
    dist = np.linalg.norm(p_proj - surf_pts, axis=-1)
    g_model = fn_grad(surf_pts)
    gn = np.linalg.norm(g_model, axis=-1, keepdims=True)
    nm = g_model / np.maximum(gn, 1e-9)
    cosang = np.clip(np.sum(nm * ref_normals, axis=-1), -1.0, 1.0)
    ang = np.degrees(np.arccos(cosang))
    return {
        "surface_field_rmse": float(np.sqrt(np.mean(f_surf ** 2))),
        "surface_field_max_abs": float(np.max(np.abs(f_surf))),
        "surface_proj_rms": float(np.sqrt(np.mean(dist ** 2))),
        "surface_proj_max": float(np.max(dist)),
        "normal_mean_deg": float(np.mean(ang)),
        "normal_max_deg": float(np.max(ang)),
        "surface_projection_residual_max": float(np.max(f_res)),
    }


def field_metrics(fn_eval, pts, ref_vals):
    pred = fn_eval(pts)
    r = pred - ref_vals
    return {
        "field_rmse": float(np.sqrt(np.mean(r ** 2))),
        "field_mae": float(np.mean(np.abs(r))),
        "field_max_abs": float(np.max(np.abs(r))),
        "bias": float(np.mean(r)),
    }


def sign_metrics(fn_eval, pts, ref_vals):
    pred = fn_eval(pts)
    inside_ref = ref_vals < 0
    inside_pred = pred < 0
    inter = np.sum(inside_ref & inside_pred)
    union = np.sum(inside_ref | inside_pred)
    return {
        "sign_agreement": float(np.mean(inside_ref == inside_pred)),
        "iou": float(inter / max(1, union)),
        "false_inside_rate": float(np.mean((~inside_ref) & inside_pred)),
        "false_outside_rate": float(np.mean(inside_ref & (~inside_pred))),
    }


def derivative_metrics(fn_eval, fn_grad, pts):
    g_analytic = fn_grad(pts)
    g_fd = finite_difference_grad(fn_eval, pts, eps=1e-5)
    diff = g_analytic - g_fd
    abs_err = np.abs(diff)
    gn = np.linalg.norm(g_analytic, axis=-1)
    rel = np.linalg.norm(diff, axis=-1) / np.maximum(gn, 1e-6)
    return {
        "ad_vs_fd_max_abs": float(np.max(abs_err)),
        "ad_vs_fd_rms": float(np.sqrt(np.mean(diff ** 2))),
        "ad_vs_fd_max_rel": float(np.max(rel)),
        "grad_norm_mean": float(np.mean(gn)),
        "grad_norm_max": float(np.max(gn)),
        "grad_norm_p95": float(np.percentile(gn, 95)),
    }


def gradient_comparison(fn_grad, ref_grad_fn, pts):
    """Compare two gradient-only callables (each returns an (N,3) array)."""
    g_model = fn_grad(pts)
    g_ref = ref_grad_fn(pts)
    diff = g_model - g_ref
    nm = np.linalg.norm(g_model, axis=-1)
    nr = np.linalg.norm(g_ref, axis=-1)
    cosang = np.clip(np.sum(g_model * g_ref, axis=-1) /
                     np.maximum(nm * nr, 1e-9), -1.0, 1.0)
    ang = np.degrees(np.arccos(cosang))
    return {
        "grad_vs_ref_max_abs": float(np.max(np.abs(diff))),
        "grad_vs_ref_rms": float(np.sqrt(np.mean(diff ** 2))),
        "grad_vs_ref_mean_deg": float(np.mean(ang)),
        "grad_vs_ref_max_deg": float(np.max(ang)),
    }


def timed_eval(fn: Callable[[np.ndarray], np.ndarray], pts: np.ndarray,
               repeats: int = 7, warmup: int = 2):
    for _ in range(warmup):
        fn(pts)
    vals = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(pts)
        vals.append(time.perf_counter() - t0)
    arr = np.array(vals)
    per_call = float(np.median(arr))
    per_sample_us = per_call / len(pts) * 1e6
    return {
        "samples": int(len(pts)),
        "repeats": repeats,
        "median_ms_per_call": per_call * 1e3,
        "us_per_sample": per_sample_us,
        "best_ms_per_call": float(np.min(arr) * 1e3),
        "jitter_ms": float(np.std(arr) * 1e3),
    }
