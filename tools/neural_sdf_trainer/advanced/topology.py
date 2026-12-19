"""Voxelized empirical topology diagnostics (components, cavities, Euler proxy)."""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


def _components(mask: np.ndarray, connectivity: int = 6) -> Tuple[int, np.ndarray]:
    """Connected components on a 3-D boolean mask; returns (count, labels)."""
    X, Y, Z = mask.shape
    labels = np.zeros(mask.shape, dtype=np.int32)
    if connectivity == 6:
        offsets = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    else:
        offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                   if (dx, dy, dz) != (0, 0, 0)]
    count = 0
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                if not mask[x, y, z] or labels[x, y, z] != 0:
                    continue
                count += 1
                q = deque([(x, y, z)])
                labels[x, y, z] = count
                while q:
                    cx, cy, cz = q.popleft()
                    for dx, dy, dz in offsets:
                        nx, ny, nz = cx + dx, cy + dy, cz + dz
                        if 0 <= nx < X and 0 <= ny < Y and 0 <= nz < Z:
                            if mask[nx, ny, nz] and labels[nx, ny, nz] == 0:
                                labels[nx, ny, nz] = count
                                q.append((nx, ny, nz))
    return count, labels


def _surface_euler(occ: np.ndarray) -> int:
    """Euler characteristic proxy of the boundary of occupied voxels (V-E+F)."""
    X, Y, Z = occ.shape
    faces = []
    # Axis-aligned exposed faces of occupied voxels.
    for x, y, z in zip(*np.nonzero(occ)):
        x = int(x); y = int(y); z = int(z)
        # -x, +x
        if x == 0 or not occ[x - 1, y, z]:
            faces.append(((x, y, z), (x, y + 1, z), (x, y + 1, z + 1), (x, y, z + 1)))
        if x == X - 1 or not occ[x + 1, y, z]:
            faces.append(((x + 1, y, z), (x + 1, y + 1, z), (x + 1, y + 1, z + 1), (x + 1, y, z + 1)))
        if y == 0 or not occ[x, y - 1, z]:
            faces.append(((x, y, z), (x + 1, y, z), (x + 1, y, z + 1), (x, y, z + 1)))
        if y == Y - 1 or not occ[x, y + 1, z]:
            faces.append(((x, y + 1, z), (x + 1, y + 1, z), (x + 1, y + 1, z + 1), (x, y + 1, z + 1)))
        if z == 0 or not occ[x, y, z - 1]:
            faces.append(((x, y, z), (x + 1, y, z), (x + 1, y + 1, z), (x, y + 1, z)))
        if z == Z - 1 or not occ[x, y, z + 1]:
            faces.append(((x, y, z + 1), (x + 1, y, z + 1), (x + 1, y + 1, z + 1), (x, y + 1, z + 1)))
    verts = set()
    edges = set()
    for f in faces:
        for v in f:
            verts.add(v)
        for a, b in zip(f, f[1:] + f[:1]):
            edges.add((a, b) if a < b else (b, a))
    return int(len(verts) - len(edges) + len(faces))


def occupancy_grid(model: Any, root_half: float = 0.62, res: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate model occupancy (SDF <= 0) on a regular grid; returns (occupancy, coordinates)."""
    res = max(4, int(res))
    h = float(root_half) * 0.98
    lin = np.linspace(-h, h, res)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    try:
        vals = np.asarray(model.evaluate(pts, terms=2), dtype=np.float64).reshape(res, res, res)
        occ = np.isfinite(vals) & (vals <= 0.0)
    except Exception:
        occ = np.zeros((res, res, res), dtype=bool)
    return occ, np.stack([gx, gy, gz], axis=-1)


def topology_from_occupancy(occ: np.ndarray) -> Dict[str, Any]:
    occ = np.asarray(occ, dtype=bool)
    comps, labels = _components(occ, connectivity=6)
    # Cavities: empty connected components fully enclosed (not touching grid boundary).
    empty = ~occ
    padded = np.pad(empty, 1, mode="constant", constant_values=True)
    # Background is the empty component touching the padded border.
    bg_count, bg_labels = _components(padded, connectivity=6)
    bg_label = int(bg_labels[0, 0, 0])
    cavities = 0
    for lab in range(1, bg_count + 1):
        if lab == bg_label:
            continue
        cavities += 1
    euler = _surface_euler(occ)
    return {"components": int(comps), "cavities": int(cavities),
            "euler_characteristic": int(euler), "occupied_voxels": int(np.count_nonzero(occ))}


def reference_occupancy_grid(bvh: Any, root_half: float = 0.62, res: int = 12) -> np.ndarray:
    """Exact-reference occupancy grid for comparative diagnostics (use sparingly)."""
    res = max(4, int(res))
    h = float(root_half) * 0.98
    lin = np.linspace(-h, h, res)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    vals, _ = bvh.signed_distance(pts, parallel=True)
    return (np.asarray(vals, dtype=np.float64).reshape(res, res, res) <= 0.0)


def topology_diagnostics(model: Any, dataset: Optional[dict] = None,
                         root_half: float = 0.62, grid_res: int = 12,
                         reference_occupancy: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Empirical topology diagnostics; explicitly not a formal topological certificate."""
    occ, _ = occupancy_grid(model, root_half, grid_res)
    topo = topology_from_occupancy(occ)
    out: Dict[str, Any] = {
        **topo,
        "grid_res": int(grid_res),
        "empirical": True,
        "certified": False,
        "occupancy_iou": 1.0,
        "sign_agreement": 1.0,
        "sign_flips": 0,
        "thin_feature_sign_error": 0.0,
        "component_delta": 0,
        "topology_discrepancy": 0.0,
    }
    if reference_occupancy is not None:
        ref_occ = np.asarray(reference_occupancy, dtype=bool)
        if ref_occ.shape == occ.shape:
            tp = int(np.count_nonzero(occ & ref_occ))
            fp = int(np.count_nonzero(occ & ~ref_occ))
            fn = int(np.count_nonzero(~occ & ref_occ))
            iou = tp / max(1, tp + fp + fn)
            ref_topo = topology_from_occupancy(ref_occ)
            out["occupancy_iou"] = float(iou)
            out["reference_components"] = int(ref_topo["components"])
            out["reference_cavities"] = int(ref_topo["cavities"])
            out["reference_euler"] = int(ref_topo["euler_characteristic"])
            out["component_delta"] = int(abs(topo["components"] - ref_topo["components"]))
            out["cavity_delta"] = int(abs(topo["cavities"] - ref_topo["cavities"]))
    if dataset is not None:
        pos = np.asarray(dataset["pos"], dtype=np.float64)
        ref = np.asarray(dataset["ref"], dtype=np.float64)
        try:
            pred = np.asarray(model.evaluate(pos, terms=2), dtype=np.float64)
        except Exception:
            pred = np.zeros_like(ref)
        pred_occ = pred <= 0.0
        ref_occ = ref <= 0.0
        agree = float(np.mean(pred_occ == ref_occ)) if len(ref) else 1.0
        tp = int(np.count_nonzero(pred_occ & ref_occ))
        fp = int(np.count_nonzero(pred_occ & ~ref_occ))
        fn = int(np.count_nonzero(~pred_occ & ref_occ))
        iou = tp / max(1, tp + fp + fn)
        out["sign_agreement"] = agree
        out["sign_flips"] = int(np.count_nonzero(pred_occ != ref_occ))
        if reference_occupancy is None:
            out["occupancy_iou"] = float(iou)
        strat = np.asarray(dataset.get("strategy", np.zeros(len(ref))), dtype=np.int64)
        thin_mask = strat == 4
        if np.any(thin_mask):
            out["thin_feature_sign_error"] = float(np.mean(pred_occ[thin_mask] != ref_occ[thin_mask]))
        # Component mismatch contributes when a reference grid is available; otherwise
        # only sign agreement/thin-feature errors enter the discrepancy.
        comp_term = 0.0
        if "reference_components" in out:
            comp_term = min(1.0, out["component_delta"] / max(1, out["reference_components"]))
        out["topology_discrepancy"] = float(0.55 * (1.0 - out["occupancy_iou"]) +
                                            0.25 * comp_term +
                                            0.20 * out["thin_feature_sign_error"])
    return out
