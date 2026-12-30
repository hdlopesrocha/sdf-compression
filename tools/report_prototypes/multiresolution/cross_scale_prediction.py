#!/usr/bin/env python3
"""Cross-scale polynomial prediction (value, gradient, curvature transport).

A parent polynomial defined in parent-local normalised coordinates is
transported exactly (within its polynomial space) into a child cell's local
coordinates by evaluating on a deterministic child probe lattice and refitting
the child basis.  Only the child residual relative to this prediction is
stored by predictive hierarchies.  Transport is valid for aligned or nested
boxes with arbitrary per-axis anisotropic scaling; oriented bases are handled
by first transforming world points into the parent frame.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

import multiscale_basis as mb

PROBE_GRID = {
    "constant": 2,
    "linear": 2,
    "quadratic": 3,
    "cubic": 4,
    "hermite": 4,
    "chebyshev": 4,
    "bernstein": 4,
    "wendland": 4,
}


def _probe_lattice(dim: int):
    xs = np.linspace(-1.0, 1.0, dim)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)


def transport_parent_coeffs(parent_coeffs: np.ndarray, parent_basis: str,
                           parent_center: np.ndarray, parent_half: np.ndarray,
                           child_center: np.ndarray, child_half: np.ndarray,
                           child_basis: str) -> np.ndarray:
    """Return parent polynomial expressed in child-local coordinates."""
    dim = PROBE_GRID.get(child_basis, 4)
    Uc = _probe_lattice(dim)
    P = mb.local_to_world(Uc, child_center, child_half)
    Up = mb.world_to_local(P, parent_center, parent_half)
    y = mb.eval_basis(parent_basis, Up, parent_coeffs)
    if child_basis == "constant":
        return np.array([float(np.mean(y))], dtype=np.float64)
    return mb.fit_basis(child_basis, Uc, y, ridge=1e-12)


def transport_polynomial_gradient_hessian(parent_coeffs: np.ndarray, parent_basis: str,
                                          parent_half: np.ndarray, child_center: np.ndarray,
                                          child_half: np.ndarray, parent_center: np.ndarray) -> Dict:
    """Return parent value/gradient/Hessian at child centre for diagnostics."""
    u = mb.world_to_local(child_center[None, :], parent_center, parent_half)
    y = float(mb.eval_basis(parent_basis, u, parent_coeffs)[0])
    gu = mb.eval_basis_grad_u(parent_basis, u, parent_coeffs)[0] / parent_half
    # finite-difference Hessian of polynomial (cheap, exact to fp precision)
    eps = 1e-5
    H = np.zeros((3, 3))
    U = np.repeat(u, 6, axis=0)
    for j in range(3):
        Up = u[0].copy(); Up[j] += eps
        Um = u[0].copy(); Um[j] -= eps
        gp = mb.eval_basis_grad_u(parent_basis, Up[None, :], parent_coeffs)[0] / parent_half
        gm = mb.eval_basis_grad_u(parent_basis, Um[None, :], parent_coeffs)[0] / parent_half
        H[:, j] = (gp - gm) / (2 * eps)
    H = 0.5 * (H + H.T)
    return {
        "center": np.asarray(child_center, dtype=np.float64).tolist(),
        "value": y,
        "gradient": gu.tolist(),
        "hessian": H.tolist(),
        "parent_scale": np.asarray(child_half / parent_half, dtype=np.float64).tolist(),
    }


def sparsify_coeffs(coeffs: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    coeffs = np.asarray(coeffs, dtype=np.float64)
    mask = np.abs(coeffs) > float(threshold)
    return coeffs * mask, mask


def residual_norm(coeffs: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(coeffs, dtype=np.float64)))


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    c = rng.normal(size=mb.basis_dim("quadratic"))
    pc = np.array([0.1, -0.2, 0.05]); ph = np.array([0.5, 0.4, 0.3])
    cc = pc + np.array([0.15, -0.05, 0.1]); ch = ph * 0.35
    pred = transport_parent_coeffs(c, "quadratic", pc, ph, cc, ch, "quadratic")
    U = rng.uniform(-1, 1, size=(30, 3))
    P = mb.local_to_world(U, cc, ch)
    exact = mb.eval_basis("quadratic", mb.world_to_local(P, pc, ph), c)
    got = mb.eval_basis("quadratic", U, pred)
    print("transport max error", np.max(np.abs(exact - got)))
