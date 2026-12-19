"""Controlled synthetic OBJ generators for advanced trainer benchmarks."""
from __future__ import annotations

import math
import os
from typing import Dict, List, Tuple

import numpy as np


def _fix_outward(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    tri = verts[tris]
    vol = float(np.sum(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))))
    if vol < 0:
        tris = tris[:, [0, 2, 1]].copy()
    return tris


def write_obj(path: str, verts: np.ndarray, tris: np.ndarray) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f}\n")
        for a, b, c in tris:
            f.write(f"f {int(a)+1} {int(b)+1} {int(c)+1}\n")
    return path


def _combine_shells(shells: List[Tuple[np.ndarray, np.ndarray]]):
    verts = []; tris = []; off = 0
    for v, t in shells:
        t = _fix_outward(v, t)
        verts.append(v); tris.append(t + off); off += len(v)
    return np.concatenate(verts, axis=0), np.concatenate(tris, axis=0)


def uv_sphere(radii=(0.5, 0.5, 0.5), center=(0.0, 0.0, 0.0), n_theta=14, n_phi=20,
              exponent: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """UV sphere / superellipsoid shell (exponent < 1 gives rounded-box-like shapes)."""
    verts = []
    center = np.asarray(center, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    def sgnpow(x, p):
        return np.sign(x) * (np.abs(x) ** p)
    for i in range(n_theta + 1):
        theta = math.pi * i / n_theta
        for j in range(n_phi):
            phi = 2 * math.pi * j / n_phi
            x = sgnpow(math.sin(theta), exponent) * sgnpow(math.cos(phi), exponent)
            y = sgnpow(math.cos(theta), exponent)
            z = sgnpow(math.sin(theta), exponent) * sgnpow(math.sin(phi), exponent)
            verts.append(center + radii * np.array([x, y, z]))
    verts = np.asarray(verts, dtype=np.float64)
    tris = []
    for i in range(n_theta):
        for j in range(n_phi):
            a = i * n_phi + j
            b = i * n_phi + (j + 1) % n_phi
            c = (i + 1) * n_phi + j
            d = (i + 1) * n_phi + (j + 1) % n_phi
            if i > 0:
                tris.append((a, c, b))
            if i < n_theta - 1:
                tris.append((b, c, d))
    tris = np.asarray(tris, dtype=np.int64)
    # Remove degenerate pole triangles and duplicate pole vertices merging not required.
    valid = (np.linalg.norm(np.cross(verts[tris[:, 1]] - verts[tris[:, 0]],
                                     verts[tris[:, 2]] - verts[tris[:, 0]]), axis=1) > 1e-12)
    tris = tris[valid]
    return verts, _fix_outward(verts, tris)


def box_mesh(half=(0.45, 0.45, 0.45), center=(0.0, 0.0, 0.0)):
    hx, hy, hz = half
    cx, cy, cz = center
    verts = np.array([[cx + sx * hx, cy + sy * hy, cz + sz * hz]
                      for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    # index bits: sx + 2*sy + 4*sz? use explicit faces
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = []
    for a, b, c, d in quads:
        tris.append((a, b, c)); tris.append((a, c, d))
    tris = np.asarray(tris, dtype=np.int64)
    return verts, _fix_outward(verts, tris)


def torus_mesh(R=0.40, r=0.16, center=(0.0, 0.0, 0.0), n_major=24, n_minor=12):
    verts = []
    for i in range(n_major):
        u = 2 * math.pi * i / n_major
        for j in range(n_minor):
            v = 2 * math.pi * j / n_minor
            x = (R + r * math.cos(v)) * math.cos(u)
            y = r * math.sin(v)
            z = (R + r * math.cos(v)) * math.sin(u)
            verts.append(np.asarray(center) + np.array([x, y, z]))
    tris = []
    for i in range(n_major):
        for j in range(n_minor):
            a = i * n_minor + j
            b = ((i + 1) % n_major) * n_minor + j
            c = i * n_minor + (j + 1) % n_minor
            d = ((i + 1) % n_major) * n_minor + (j + 1) % n_minor
            tris.append((a, b, c)); tris.append((b, d, c))
    verts = np.asarray(verts); tris = np.asarray(tris, dtype=np.int64)
    return verts, _fix_outward(verts, tris)


def capsule_mesh(radius=0.22, cyl_half=0.28, center=(0.0, 0.0, 0.0), n_theta=14, n_phi=16):
    """Closed capsule made from two hemispheres and a cylindrical band."""
    verts = []
    # build as surface of revolution around Y using profile radius(y), y in [-L, L]
    # parameterize by polar angle: top hemisphere theta [0,pi/2], cylinder, bottom hemisphere.
    rows = []
    for i in range(n_theta // 2 + 1):
        theta = (math.pi / 2) * i / (n_theta // 2)
        y = cyl_half + radius * math.cos(theta)
        rad = radius * math.sin(theta)
        rows.append((y, max(0.0, rad)))
    for i in range(n_theta // 2 + 1):
        theta = (math.pi / 2) * i / (n_theta // 2)
        y = -cyl_half - radius * math.sin(theta)
        rad = radius * math.cos(theta)
        rows.append((y, max(0.0, rad)))
    for y, rad in rows:
        for j in range(n_phi):
            phi = 2 * math.pi * j / n_phi
            verts.append(np.asarray(center) + np.array([rad * math.cos(phi), y, rad * math.sin(phi)]))
    tris = []
    nr = len(rows)
    for i in range(nr - 1):
        for j in range(n_phi):
            a = i * n_phi + j; b = i * n_phi + (j + 1) % n_phi
            c = (i + 1) * n_phi + j; d = (i + 1) * n_phi + (j + 1) % n_phi
            if np.linalg.norm(np.cross(np.asarray(verts[b]) - np.asarray(verts[a]), np.asarray(verts[c]) - np.asarray(verts[a]))) > 1e-12:
                tris.append((a, b, c))
            if np.linalg.norm(np.cross(np.asarray(verts[d]) - np.asarray(verts[b]), np.asarray(verts[c]) - np.asarray(verts[b]))) > 1e-12:
                tris.append((b, d, c))
    verts = np.asarray(verts, dtype=np.float64); tris = np.asarray(tris, dtype=np.int64)
    return verts, _fix_outward(verts, tris)


def cylinder_mesh(radius=0.30, half=0.35, center=(0.0, 0.0, 0.0), n=24):
    verts = []
    # top/bottom cap centers and rims
    for sign in (-1, 1):
        y = sign * half
        verts.append(np.asarray(center) + np.array([0.0, y, 0.0]))
        for j in range(n):
            phi = 2 * math.pi * j / n
            verts.append(np.asarray(center) + np.array([radius * math.cos(phi), y, radius * math.sin(phi)]))
    tris = []
    top_c = 0; bot_c = n + 1
    for j in range(n):
        j2 = (j + 1) % n
        # top cap (y=+half) vertices topc + 1 + j
        # bottom cap
        tris.append((top_c, top_c + 1 + j2, top_c + 1 + j))
        tris.append((bot_c, bot_c + 1 + j, bot_c + 1 + j2))
        # side quads
        a = top_c + 1 + j; b = top_c + 1 + j2
        c = bot_c + 1 + j; d = bot_c + 1 + j2
        tris.append((a, c, b)); tris.append((b, c, d))
    verts = np.asarray(verts); tris = np.asarray(tris, dtype=np.int64)
    return verts, _fix_outward(verts, tris)


def waisted_mesh(n_theta=20, n_phi=24):
    """Two-lobed solid with a narrow waist connection (narrow passage proxy)."""
    verts = []
    for i in range(n_theta + 1):
        theta = math.pi * i / n_theta
        y = 0.55 * math.cos(theta)
        # radius small at waist y~0, large at lobes
        rad = 0.12 + 0.32 * math.sin(theta) ** 2
        for j in range(n_phi):
            phi = 2 * math.pi * j / n_phi
            verts.append([rad * math.sin(theta) * math.cos(phi), y, rad * math.sin(theta) * math.sin(phi)])
    tris = []
    for i in range(n_theta):
        for j in range(n_phi):
            a = i * n_phi + j; b = i * n_phi + (j + 1) % n_phi
            c = (i + 1) * n_phi + j; d = (i + 1) * n_phi + (j + 1) % n_phi
            if i > 0: tris.append((a, c, b))
            if i < n_theta - 1: tris.append((b, c, d))
    verts = np.asarray(verts); tris = np.asarray(tris, dtype=np.int64)
    valid = (np.linalg.norm(np.cross(verts[tris[:, 1]] - verts[tris[:, 0]],
                                     verts[tris[:, 2]] - verts[tris[:, 0]]), axis=1) > 1e-12)
    tris = tris[valid]
    return verts, _fix_outward(verts, tris)


def concave_star_mesh(n_theta=18, n_phi=28, spikes=5):
    """High-curvature spiky/star surface for curvature sampling tests."""
    verts = []
    for i in range(n_theta + 1):
        theta = math.pi * i / n_theta
        for j in range(n_phi):
            phi = 2 * math.pi * j / n_phi
            bump = 0.75 + 0.20 * math.sin(spikes * phi) * math.sin(3 * theta) ** 2
            x = bump * math.sin(theta) * math.cos(phi)
            y = bump * math.cos(theta)
            z = bump * math.sin(theta) * math.sin(phi)
            verts.append([0.45 * x, 0.45 * y, 0.45 * z])
    tris = []
    for i in range(n_theta):
        for j in range(n_phi):
            a = i * n_phi + j; b = i * n_phi + (j + 1) % n_phi
            c = (i + 1) * n_phi + j; d = (i + 1) * n_phi + (j + 1) % n_phi
            if i > 0: tris.append((a, c, b))
            if i < n_theta - 1: tris.append((b, c, d))
    verts = np.asarray(verts); tris = np.asarray(tris, dtype=np.int64)
    valid = (np.linalg.norm(np.cross(verts[tris[:, 1]] - verts[tris[:, 0]],
                                     verts[tris[:, 2]] - verts[tris[:, 0]]), axis=1) > 1e-12)
    tris = tris[valid]
    return verts, _fix_outward(verts, tris)


def make_synthetic_shapes(out_dir: str) -> Dict[str, str]:
    """Generate all controlled benchmark shapes as OBJ files under out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    paths: Dict[str, str] = {}
    def save(name, verts, tris):
        paths[name] = write_obj(os.path.join(out_dir, name + ".obj"), verts, tris)
    save("sphere", *uv_sphere())
    save("ellipsoid", *uv_sphere(radii=(0.55, 0.30, 0.22)))
    save("box", *box_mesh())
    save("rounded_box", *uv_sphere(radii=(0.45, 0.45, 0.45), exponent=0.45))
    save("capsule", *capsule_mesh())
    save("cylinder", *cylinder_mesh())
    save("torus", *torus_mesh())
    # Multiple intersecting/adjacent primitives: connected by overlapping shells
    # (the reference mesh remains well-defined; shell parity is measured by the trainer).
    v1, t1 = uv_sphere(radii=(0.32, 0.32, 0.32), center=(-0.22, 0.0, 0.0))
    v2, t2 = box_mesh(half=(0.36, 0.26, 0.26), center=(0.22, 0.0, 0.0))
    save("intersecting_primitives", *_combine_shells([(v1, t1), (v2, t2)]))
    # Repeated structures: three equal spaced ellipsoids.
    shells = []
    for dx in (-0.55, 0.0, 0.55):
        shells.append(uv_sphere(radii=(0.20, 0.32, 0.20), center=(dx, 0.0, 0.0), n_theta=10, n_phi=14))
    save("repeated_structures", *_combine_shells(shells))
    # Symmetric two-lobe geometry (fully mirror symmetric in X and Y).
    v1, t1 = uv_sphere(radii=(0.24, 0.42, 0.24), center=(0.26, 0.0, 0.0), n_theta=12, n_phi=16)
    v2, t2 = uv_sphere(radii=(0.24, 0.42, 0.24), center=(-0.26, 0.0, 0.0), n_theta=12, n_phi=16)
    save("symmetric_geometry", *_combine_shells([(v1, t1), (v2, t2)]))
    # Thin shell: outer sphere minus inner sphere (closed shell volume).
    vo, to = uv_sphere(radii=(0.55, 0.55, 0.55), n_theta=14, n_phi=20)
    vi, ti = uv_sphere(radii=(0.49, 0.49, 0.49), n_theta=14, n_phi=20)
    save("thin_shell", *_combine_shells([(vo, to), (vi, ti)]))
    save("narrow_passage", *waisted_mesh())
    # Cavity: thick outer shell with internal enclosed void.
    vo, to = uv_sphere(radii=(0.58, 0.58, 0.58), n_theta=14, n_phi=20)
    vi, ti = uv_sphere(radii=(0.32, 0.32, 0.32), n_theta=12, n_phi=16)
    save("cavity", *_combine_shells([(vo, to), (vi, ti)]))
    # Disconnected components: two separated spheres.
    v1, t1 = uv_sphere(radii=(0.26, 0.26, 0.26), center=(-0.36, 0.0, 0.0), n_theta=10, n_phi=14)
    v2, t2 = uv_sphere(radii=(0.26, 0.26, 0.26), center=(0.36, 0.0, 0.0), n_theta=10, n_phi=14)
    save("disconnected_components", *_combine_shells([(v1, t1), (v2, t2)]))
    save("high_curvature", *concave_star_mesh())
    return paths
