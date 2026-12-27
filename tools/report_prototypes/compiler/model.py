"""Representative analytical/hybrid SDF model for the compiler prototype.

The model is a rabbit-like analytical/hybrid field expressed with the same
primitive and operator vocabulary as the repository's analytical primitives
and hybrid residual layers: ellipsoids (body, head), capsules (ears, legs),
spheres (eye sockets, muzzle, tail), smooth/hard CSG, inverse transforms,
an x-mirror fold, a local cubic polynomial residual, and a gradient node.

It is *calibrated to the normalized bounding box of `rabbit.obj`* and is not a
fitted reconstruction of the bunny mesh.  The source mesh is parsed only to
report its bounds/statistics and to define the normalized evaluation domain
[-0.5, 0.5]^3.
"""
from __future__ import annotations

import math
import os
from typing import Dict, Tuple

from sdf_ir import Graph

ZERO = (0.0, 0.0, 0.0)

DOMAIN_MIN = (-0.5, -0.5, -0.5)
DOMAIN_MAX = (0.5, 0.5, 0.5)

# Rabbit-like analytical/hybrid parameters in the normalized domain.
BODY_CENTER = (0.0, -0.10, 0.0)
BODY_RADII = (0.265, 0.24, 0.225)
BODY_ROT = 0.14  # rotate_y radians
HEAD_CENTER = (0.0, 0.16, 0.02)
HEAD_RADII = (0.185, 0.155, 0.165)
EYE_REL = (0.072, 0.050, 0.145)
EYE_R = 0.022
MUZZLE_REL = (0.0, -0.070, 0.165)
MUZZLE_R = 0.055
EAR_A = (0.105, 0.270, -0.020)
EAR_B = (0.130, 0.430, -0.050)
EAR_R = 0.048
FRONT_LEG_A = (0.130, -0.260, 0.080)
FRONT_LEG_B = (0.140, -0.430, 0.100)
FRONT_LEG_R = 0.058
HIND_LEG_A = (0.140, -0.270, -0.100)
HIND_LEG_B = (0.150, -0.420, -0.140)
HIND_LEG_R = 0.065
TAIL_CENTER = (0.0, -0.15, -0.24)
TAIL_R = 0.09
POLY_CENTER = (0.0, -0.05, 0.0)
POLY_TERMS = (
    (2, 0, 0, 0.004),
    (2, 0, 0, 0.002),   # duplicate monomial intentionally fused by canonicalization
    (0, 2, 0, -0.008),
    (0, 0, 2, 0.012),
    (2, 1, 0, 0.015),
    (0, 1, 2, -0.012),
    (0, 0, 3, 0.010),
    (1, 1, 1, 0.000),   # zero term intentionally dropped
)


def parse_obj_stats(path: str) -> Dict:
    nv = nf = 0
    mn = [float("inf")] * 3
    mx = [float("-inf")] * 3
    sx = [0.0] * 3
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    vals = [float(parts[1]), float(parts[2]), float(parts[3])]
                    nv += 1
                    for i in range(3):
                        mn[i] = min(mn[i], vals[i])
                        mx[i] = max(mx[i], vals[i])
                        sx[i] += vals[i]
            elif line.startswith("f "):
                nf += 1
    center = [sx[i] / max(nv, 1) for i in range(3)]
    bbox_center = [(mn[i] + mx[i]) * 0.5 for i in range(3)]
    extents = [mx[i] - mn[i] for i in range(3)]
    return {
        "vertices": nv,
        "faces": nf,
        "bboxMin": [round(x, 6) for x in mn],
        "bboxMax": [round(x, 6) for x in mx],
        "bboxExtents": [round(x, 6) for x in extents],
        "centroid": [round(x, 6) for x in center],
        "bboxCenter": [round(x, 6) for x in bbox_center],
    }


def _t(p):
    return tuple(float(x) for x in p)


def build_rabbit_like_model(intern: bool = False) -> Tuple[Graph, Dict]:
    """Construct the baseline (typically unshared) rabbit-like analytical/hybrid IR."""
    g = Graph(intern=intern)

    def const(v: float) -> int:
        return g.add("const", (), (float(v),))

    def translate(p: int, offset) -> int:
        return g.add("translate", (p,), _t(offset))

    def sphere(p: int, center, r: float) -> int:
        return g.add("sphere", (p,), (_t(center), float(r)))

    def ellipsoid(p: int, center, radii) -> int:
        return g.add("ellipsoid", (p,), (_t(center), _t(radii)))

    def capsule(p: int, a, b, r: float) -> int:
        return g.add("capsule", (p,), (_t(a), _t(b), float(r)))

    # Base coordinate and symmetry fold (the baseline deliberately constructs
    # three equivalent fold nodes for different body segments; CSE merges them).
    p = g.add("coord")
    p_fold = g.add("fold_x", (p,))
    p_fold_b = g.add("fold_x", (p,))
    p_fold_c = g.add("fold_x", (p,))

    # Body: inverse translate to body center, inverse rotate_y, ellipsoid.
    body_local = translate(p_fold, BODY_CENTER)
    body_local = g.add("rotate_y", (body_local,), (float(BODY_ROT),))
    body = ellipsoid(body_local, ZERO, BODY_RADII)

    # Head ellipsoid and duplicated head-local coordinate chains (CSE fodder).
    p_head = translate(p_fold, HEAD_CENTER)
    head = ellipsoid(p_head, ZERO, HEAD_RADII)
    p_head_eye = translate(p_fold, HEAD_CENTER)
    p_head_muzz = translate(p_fold, HEAD_CENTER)
    p_eye = translate(p_head_eye, EYE_REL)
    eye_socket = sphere(p_eye, ZERO, EYE_R)
    p_muzzle = translate(p_head_muzz, MUZZLE_REL)
    muzzle = sphere(p_muzzle, ZERO, MUZZLE_R)
    # Smooth subtract eye socket from head, then smooth union muzzle.
    head_carved = g.add("smooth_subtract", (head, eye_socket), (0.02,))
    head_muzzle = g.add("smooth_union", (head_carved, muzzle), (0.04,))

    # Ears and legs are one-sided capsules on the folded coordinate.
    ear = capsule(p_fold_b, EAR_A, EAR_B, EAR_R)
    front_leg = capsule(p_fold_b, FRONT_LEG_A, FRONT_LEG_B, FRONT_LEG_R)
    hind_leg = capsule(p_fold_b, HIND_LEG_A, HIND_LEG_B, HIND_LEG_R)
    legs = g.add("smooth_union", (front_leg, hind_leg), (0.05,))

    # Tail sphere via translated coordinate.
    p_tail = translate(p_fold_c, TAIL_CENTER)
    tail = sphere(p_tail, ZERO, TAIL_R)

    # Smooth CSG assembly; one k=0 smooth seam is lowered to hard union.
    ear_head = g.add("smooth_union", (head_muzzle, ear), (0.0,))
    base = g.add("smooth_union", (body, ear_head), (0.06,))
    base = g.add("smooth_union", (base, tail), (0.05,))
    base = g.add("smooth_union", (base, legs), (0.05,))
    # Redundant idempotent hard union (union(base, base) -> base).
    base = g.add("union", (base, base))

    # Hybrid local cubic polynomial residual with redundant weight arithmetic.
    poly = g.add("poly", (p_fold_b,), (POLY_CENTER, POLY_TERMS))
    w = g.add("mul", (g.add("add", (const(0.5), const(0.5))),
                      g.add("add", (const(0.003), const(0.002)))))
    delta = g.add("mul", (w, poly))
    resid = g.add("residual", (base, delta), ("add",))
    # Redundant algebraic wrapper: (resid * 1) + 0.
    root = g.add("add", (g.add("mul", (resid, const(1.0))), const(0.0)))

    # Dead/unreferenced debug branch (removed by DCE).
    p_dead = translate(p, (0.35, 0.35, 0.35))
    dead1 = sphere(p_dead, ZERO, 0.06)
    dead2 = ellipsoid(p_dead, ZERO, (0.09, 0.07, 0.05))
    dead_u = g.add("smooth_union", (dead1, dead2), (0.03,))
    dead_extra = g.add("union", (dead_u, dead_u))

    # Derivative node exposing the compiled gradient/normal contract.
    grad = g.add("gradient", (root,))
    g.roots = {"field": root, "gradient": grad}
    meta = {
        "description": "rabbit-like analytical/hybrid SDF (ellipsoids, capsules, spheres, smooth/hard CSG, fold_x/rotate_y/translate transforms, cubic residual)",
        "domain": {"min": list(DOMAIN_MIN), "max": list(DOMAIN_MAX)},
        "components": ["body ellipsoid (rotated)", "head ellipsoid", "eye-socket sphere (carved)",
                       "muzzle sphere", "mirrored ear capsule", "mirrored front/hind leg capsules",
                       "tail sphere", "cubic polynomial residual", "unreferenced dead branch",
                       "gradient node"],
        "deadBranchNode": dead_extra,
        "residualTerms": len(POLY_TERMS),
        "note": "model calibrated to normalized rabbit.obj bounds; not a mesh-fitted reconstruction",
    }
    return g, meta


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", "..", ".."))
    rabbit = os.path.join(root, "rabbit.obj")
    print(parse_obj_stats(rabbit) if os.path.exists(rabbit) else "rabbit.obj not found")
    gr, info = build_rabbit_like_model(intern=False)
    print(gr.validate())
