"""Self-Refining Hierarchical Program (SRHP) prototype codec and metrics.

Model
-----
F(x) = FoundationCatmullRom(x) + Trilinear(active sparse residual blocks)(x)

* Foundation: compact 16^3 FP16 coarse grid (sampled from the reference grid with
  trilinear interpolation), serialized with a small header.
* Deterministic predictor/generator: separable Catmull-Rom tricubic interpolation of
  the foundation on the 128^3 target lattice.  It is parameter-free and adds zero
  payload bytes; only deterministic arithmetic.
* Refinement pages: target lattice partitioned into 4^3-sample blocks.  For each
  block the encoder stores a per-block FP16 scale and 64 INT8 residual samples
  relative to the predictor.  Blocks are selected at encode time by a staged budget
  (raster, residual-energy, or surface-energy priority), and the serialized page
  payload explicitly contains the active block indices, scales and INT8 samples.
* On-demand generation: given query points, only the blocks containing the eight
  trilinear corners of the query are materialized (predictor evaluated on the block
  nodes + residual page dequantized) into a sparse cache.  The resulting field is
  the exact trilinear interpolation of the reconstructed lattice.
* RDG (implicit): Foundation -> deterministic predictor -> block residual pages ->
  trilinear query evaluation.  Every page depends only on the foundation and its own
  quantized page, so pages are independent and schedulable in any order; activation
  is driven by deterministic priority order + budget.

No state outside the payload/plan is needed at decode time; results are reproducible.
"""
from __future__ import annotations

import hashlib
import struct
import time
import zlib
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

FOUNDATION_MAGIC = b"SRF0"
PAGE_MAGIC = b"SRP1"


# ---------------------------------------------------------------------------
# Basic interpolation helpers on the reference lattice (z, y, x order)
# ---------------------------------------------------------------------------
def world_to_index(points: np.ndarray, grid_min: np.ndarray, grid_max: np.ndarray,
                   dim: int) -> np.ndarray:
    rel = (points.astype(np.float32) - grid_min) / np.maximum(grid_max - grid_min, 1e-6)
    rel = np.clip(rel, 0.0, 1.0)
    return rel * float(dim - 1)


def interp_lattice(grid: np.ndarray, ix, iy, iz):
    """Trilinear lookup on grid[z,y,x] at fractional lattice coordinates."""
    n = grid.shape[0]
    x = np.clip(ix, 0, n - 1)
    y = np.clip(iy, 0, n - 1)
    z = np.clip(iz, 0, n - 1)
    x0 = np.clip(np.floor(x).astype(np.int32), 0, n - 2)
    y0 = np.clip(np.floor(y).astype(np.int32), 0, n - 2)
    z0 = np.clip(np.floor(z).astype(np.int32), 0, n - 2)
    tx = (x - x0).astype(np.float32)
    ty = (y - y0).astype(np.float32)
    tz = (z - z0).astype(np.float32)
    c000 = grid[z0, y0, x0]
    c100 = grid[z0, y0, x0 + 1]
    c010 = grid[z0, y0 + 1, x0]
    c110 = grid[z0, y0 + 1, x0 + 1]
    c001 = grid[z0 + 1, y0, x0]
    c101 = grid[z0 + 1, y0, x0 + 1]
    c011 = grid[z0 + 1, y0 + 1, x0]
    c111 = grid[z0 + 1, y0 + 1, x0 + 1]
    c00 = c000 + (c100 - c000) * tx
    c10 = c010 + (c110 - c010) * tx
    c01 = c001 + (c101 - c001) * tx
    c11 = c011 + (c111 - c011) * tx
    c0 = c00 + (c10 - c00) * ty
    c1 = c01 + (c11 - c01) * ty
    return c0 + (c1 - c0) * tz


# ---------------------------------------------------------------------------
# Foundation
# ---------------------------------------------------------------------------
def sample_foundation_from_reference(ref_grid: np.ndarray, foundation_dim: int = 16):
    dim = ref_grid.shape[0]
    coords = np.linspace(0.0, dim - 1, foundation_dim, dtype=np.float32)
    Z, Y, X = np.meshgrid(coords, coords, coords, indexing="ij")
    coarse = interp_lattice(ref_grid, X, Y, Z).astype(np.float32)
    coarse_half = coarse.astype(np.float16)
    return coarse_half, coarse


def cubic_weight_matrix(foundation_dim: int, target_dim: int) -> np.ndarray:
    """Catmull-Rom weights (target_dim x foundation_dim), clamped at borders."""
    u = np.arange(target_dim, dtype=np.float64) / float(target_dim - 1) * float(foundation_dim - 1)
    W = np.zeros((target_dim, foundation_dim), dtype=np.float32)
    for k, c in enumerate(u):
        i = int(np.floor(c))
        f = c - i
        w0 = -0.5 * f**3 + f**2 - 0.5 * f
        w1 = 1.5 * f**3 - 2.5 * f**2 + 1.0
        w2 = -1.5 * f**3 + 2.0 * f**2 + 0.5 * f
        w3 = 0.5 * f**3 - 0.5 * f**2
        for off, w in zip((-1, 0, 1, 2), (w0, w1, w2, w3)):
            j = min(max(i + off, 0), foundation_dim - 1)
            W[k, j] += np.float32(w)
    return W


def predict_grid_cubic(foundation_half: np.ndarray, W: np.ndarray) -> np.ndarray:
    f0 = foundation_half.astype(np.float32)
    return np.einsum("ai,bj,ck,ijk->abc", W, W, W, f0, optimize=True)


def predict_grid_linear(foundation_half: np.ndarray, target_dim: int) -> np.ndarray:
    f0 = foundation_half.astype(np.float32)
    n0 = f0.shape[0]
    coords = np.linspace(0.0, n0 - 1, target_dim, dtype=np.float32)
    # separable linear interpolation via matrix (rows sum to 1)
    W = np.zeros((target_dim, n0), dtype=np.float32)
    for k, c in enumerate(coords):
        i0 = min(max(int(np.floor(c)), 0), n0 - 2)
        f = c - i0
        W[k, i0] = 1 - f
        W[k, i0 + 1] = f
    return np.einsum("ai,bj,ck,ijk->abc", W, W, W, f0, optimize=True)


def serialize_foundation(foundation_half: np.ndarray, dim: int,
                         grid_min: np.ndarray, grid_max: np.ndarray) -> Dict[str, object]:
    n0 = foundation_half.shape[0]
    header = (
        FOUNDATION_MAGIC
        + struct.pack("<III", 1, n0, dim)
        + grid_min.astype("<f4").tobytes()
        + grid_max.astype("<f4").tobytes()
        + struct.pack("<II", int(foundation_half.dtype == np.float16), n0 ** 3)
    )
    body = foundation_half.astype("<f2").tobytes()
    raw = header + body
    comp = zlib.compress(raw, 6)
    return {
        "raw": raw,
        "zlib": comp,
        "raw_bytes": len(raw),
        "zlib_bytes": len(comp),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def deserialize_foundation(raw: bytes):
    if raw[:4] != FOUNDATION_MAGIC:
        raise ValueError("bad foundation magic")
    version, n0, dim = struct.unpack_from("<III", raw, 4)
    off = 4 + 12
    grid_min = np.frombuffer(raw, dtype="<f4", count=3, offset=off).astype(np.float32)
    off += 12
    grid_max = np.frombuffer(raw, dtype="<f4", count=3, offset=off).astype(np.float32)
    off += 12
    is_half, count = struct.unpack_from("<II", raw, off)
    off += 8
    if is_half:
        half = np.frombuffer(raw, dtype="<f2", count=count, offset=off).reshape(n0, n0, n0).copy()
    else:
        half = np.frombuffer(raw, dtype="<f4", count=count, offset=off).reshape(n0, n0, n0).astype(np.float16)
    return half, dim, grid_min, grid_max


# ---------------------------------------------------------------------------
# Block residual pages
# ---------------------------------------------------------------------------
@dataclass
class ResidualPages:
    block: int
    nb: int
    q: np.ndarray            # int8, shape (nb^3, B^3) or int16
    scales: np.ndarray       # float32, shape (nb^3,)
    residual_shape: Tuple[int, int, int, int]  # (nb, nb, nb, B, B, B) view
    qbits: int

    def block_pages_flat(self):
        return self.q, self.scales


def quantize_residual_blocks(residual: np.ndarray, block: int = 4, qbits: int = 8):
    dim = residual.shape[0]
    nb = dim // block
    assert nb * block == dim
    res_blk = (residual.reshape(nb, block, nb, block, nb, block)
               .transpose(0, 2, 4, 1, 3, 5)
               .reshape(nb, nb, nb, block, block, block))
    flat = res_blk.reshape(nb ** 3, block ** 3)
    maxabs = np.max(np.abs(flat), axis=1)
    qmax = float(2 ** (qbits - 1) - 1)
    # Per-block scales: FP16 is sufficient for 8-bit residuals; 16-bit residuals need
    # FP32 scales because their step (~1e-6) would be a low-precision FP16 subnormal.
    scale_dtype = np.float16 if qbits == 8 else np.float32
    scales = (maxabs / qmax).astype(scale_dtype).astype(np.float32)
    q_dtype = np.int8 if qbits == 8 else np.int16
    q = np.zeros_like(flat, dtype=q_dtype)
    nz = scales > 0
    if np.any(nz):
        scaled = flat[nz] / scales[nz][:, None]
        q[nz] = np.clip(np.round(scaled), -qmax, qmax).astype(q_dtype)
    return {
        "block": block,
        "nb": nb,
        "q": q,
        "scales": scales,
        "qbits": qbits,
        "res_blk": res_blk,
        "recon_blk": q.astype(np.float32) * scales[:, None],
        "energy_l2": np.mean(flat.astype(np.float32) ** 2, axis=1),
        "energy_l1": np.mean(np.abs(flat), axis=1),
        "maxabs": maxabs,
    }


def serialize_pages(active_mask: np.ndarray, q: np.ndarray, scales: np.ndarray,
                    block: int, dim: int, qbits: int = 8) -> Dict[str, object]:
    """Serialize a stage payload containing only active pages.

    Layout (little endian):
      magic 'SRP1' | u32 B | u32 nb | u32 active_count | u16 qbits |
      u16 block_indices[active_count] |
      f16 scales[active_count] |
      int8/int16 residual[active_count, B^3]
    """
    active_ids = np.flatnonzero(active_mask.ravel()).astype(np.uint16)
    nb = int(round(q.shape[0] ** (1.0 / 3.0)))
    header = PAGE_MAGIC + struct.pack("<IIII", block, nb, len(active_ids), qbits)
    # active_ids use u16 because nb^3 <= 65535 for B=4 at dim=128 (32768).
    idx_bytes = active_ids.astype("<u2").tobytes()
    scale_dtype = "<f2" if qbits == 8 else "<f4"
    scale_bytes = scales[active_ids.astype(np.int64)].astype(scale_dtype).tobytes()
    q_dtype = "<i1" if qbits == 8 else "<i2"
    q_bytes = q[active_ids.astype(np.int64)].astype(q_dtype).tobytes()
    raw = header + idx_bytes + scale_bytes + q_bytes
    comp = zlib.compress(raw, 6)
    return {
        "raw": raw,
        "zlib": comp,
        "raw_bytes": len(raw),
        "zlib_bytes": len(comp),
        "active_count": int(len(active_ids)),
        "active_ids": active_ids.astype(np.int32),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def page_bytes_per_block(block: int, qbits: int = 8) -> int:
    # including its share of u16 index + scale (f16 for 8-bit, f32 for 16-bit) + q samples
    return 2 + (2 if qbits == 8 else 4) + block ** 3 * (1 if qbits == 8 else 2)


# ---------------------------------------------------------------------------
# Surface metrics and proxies
# ---------------------------------------------------------------------------
class SurfaceEvaluator:
    def __init__(self, ref_grid: np.ndarray, grid_min: np.ndarray, grid_max: np.ndarray,
                 positions: np.ndarray, normals: np.ndarray):
        self.ref_grid = ref_grid.astype(np.float32)
        self.grid_min = grid_min.astype(np.float32)
        self.grid_max = grid_max.astype(np.float32)
        self.dim = ref_grid.shape[0]
        self.positions = positions.astype(np.float32)
        self.normals = normals.astype(np.float32)
        idx = world_to_index(self.positions, self.grid_min, self.grid_max, self.dim)
        self.ix, self.iy, self.iz = idx[:, 0], idx[:, 1], idx[:, 2]
        self.ref_surface_field = interp_lattice(self.ref_grid, self.ix, self.iy, self.iz)
        gz, gy, gx = np.gradient(self.ref_grid)
        self.ref_gx = interp_lattice(gx, self.ix, self.iy, self.iz)
        self.ref_gy = interp_lattice(gy, self.ix, self.iy, self.iz)
        self.ref_gz = interp_lattice(gz, self.ix, self.iy, self.iz)
        nref = np.stack([self.ref_gx, self.ref_gy, self.ref_gz], axis=1)
        self.ref_grid_normals = nref / np.maximum(np.linalg.norm(nref, axis=1, keepdims=True), 1e-12)
        # baseline angle between reference-grid gradient normals and provided REFSURF normals
        dot = np.sum(self.ref_grid_normals * self.normals, axis=1)
        cos = np.clip(np.abs(dot), 0, 1)
        self.ref_grid_vs_mesh_normal_deg = float(np.degrees(np.mean(np.arccos(cos))))
        self.near_surface_mask = np.abs(self.ref_grid) < 0.05
        self.occ_ref = self.ref_grid < 0.0

    def evaluate(self, field_grid: np.ndarray, compute_normals: bool = True) -> Dict[str, float]:
        field_grid = field_grid.astype(np.float32)
        err = field_grid - self.ref_grid
        rms = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        maxabs = float(np.max(np.abs(err)))
        near_rms = float(np.sqrt(np.mean(err[self.near_surface_mask] ** 2)))
        p99 = float(np.percentile(np.abs(err), 99))

        fs = interp_lattice(field_grid, self.ix, self.iy, self.iz)
        es = fs - self.ref_surface_field
        out = {
            "field_rms": rms,
            "field_mae": mae,
            "field_max": maxabs,
            "field_p99": p99,
            "field_rms_near_surface": near_rms,
            "surface_rms": float(np.sqrt(np.mean(es ** 2))),
            "surface_mae": float(np.mean(np.abs(es))),
            "surface_max": float(np.max(np.abs(es))),
            "surface_abs_mean_reconstructed": float(np.mean(np.abs(fs))),
        }
        occ = field_grid < 0.0
        inter = np.logical_and(occ, self.occ_ref)
        union = np.logical_or(occ, self.occ_ref)
        out["iou"] = float(inter.sum() / max(1, union.sum()))
        out["sign_mismatch_fraction"] = float(np.mean(occ != self.occ_ref))
        out["reconstructed_volume_fraction"] = float(np.mean(occ))
        if compute_normals:
            gz, gy, gx = np.gradient(field_grid)
            gxs = interp_lattice(gx, self.ix, self.iy, self.iz)
            gys = interp_lattice(gy, self.ix, self.iy, self.iz)
            gzs = interp_lattice(gz, self.ix, self.iy, self.iz)
            # vs reference-grid gradient normal (isolates reconstruction error; exact ref = 0)
            n1 = np.stack([gxs, gys, gzs], axis=1)
            n1 = n1 / np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-12)
            dot_ref = np.sum(n1 * self.ref_grid_normals, axis=1)
            ang_ref = np.degrees(np.arccos(np.clip(np.abs(dot_ref), 0.0, 1.0)))
            out["normal_mean_deg_vs_refgrid"] = float(np.mean(ang_ref))
            out["normal_p95_deg_vs_refgrid"] = float(np.percentile(ang_ref, 95))
            # vs provided REFSURF mesh normals (context; reference grid itself is ~4.5 deg)
            dot_mesh = np.sum(n1 * self.normals, axis=1)
            ang_mesh = np.degrees(np.arccos(np.clip(np.abs(dot_mesh), 0.0, 1.0)))
            out["normal_mean_deg_vs_refnormals"] = float(np.mean(ang_mesh))
        return out


# ---------------------------------------------------------------------------
# On-demand block cache / generator
# ---------------------------------------------------------------------------
class OnDemandCache:
    """Lazily generate reconstructed blocks from foundation + quantized pages."""

    def __init__(self, foundation_half: np.ndarray, W: np.ndarray, coarse_dim: int,
                 q: np.ndarray, scales: np.ndarray, block: int, dim: int,
                 grid_min: np.ndarray, grid_max: np.ndarray):
        self.foundation = foundation_half.astype(np.float32)
        self.W = W
        self.coarse_dim = coarse_dim
        self.q = q
        self.scales = scales
        self.block = block
        self.dim = dim
        self.nb = dim // block
        self.grid_min = grid_min
        self.grid_max = grid_max
        self.cache: Dict[int, np.ndarray] = {}
        self.blocks_generated = 0
        self.block_nodes_generated = 0
        self.page_decodes = 0

    def reset_counts(self):
        self.blocks_generated = 0
        self.block_nodes_generated = 0
        self.page_decodes = 0

    def clear(self):
        self.cache.clear()
        self.reset_counts()

    def _generate_block(self, bid: int) -> np.ndarray:
        nb = self.nb
        bz = bid // (nb * nb)
        rem = bid - bz * nb * nb
        by = rem // nb
        bx = rem - by * nb
        B = self.block
        z0, y0, x0 = bz * B, by * B, bx * B
        Wz = self.W[z0:z0 + B]
        Wy = self.W[y0:y0 + B]
        Wx = self.W[x0:x0 + B]
        # einsum contraction over foundation (z,y,x) for this block's lattice nodes
        t = np.tensordot(Wz, self.foundation, axes=([1], [0]))      # (Bz, N0, N0)
        t = np.tensordot(Wy, t, axes=([1], [1]))                    # (By, Bz, N0)
        t = np.tensordot(Wx, t, axes=([1], [2]))                    # (Bx, By, Bz)
        pred_block = np.transpose(t, (2, 1, 0))                     # (Bz, By, Bx)
        scale = self.scales[bid]
        if scale > 0.0:
            res_block = self.q[bid].astype(np.float32).reshape(B, B, B) * scale
            self.page_decodes += 1
        else:
            res_block = 0.0
        return (pred_block + res_block).astype(np.float32)

    def ensure_blocks(self, block_ids: Iterable[int]):
        new_blocks = 0
        for bid in block_ids:
            bid = int(bid)
            if bid not in self.cache:
                self.cache[bid] = self._generate_block(bid)
                self.blocks_generated += 1
                self.block_nodes_generated += self.block ** 3
                new_blocks += 1
        return new_blocks

    def query(self, points: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
        """Evaluate field at world-space points via trilinear interpolation.

        Materializes exactly the blocks containing the 8 corners of each query point.
        """
        idx = world_to_index(points, self.grid_min, self.grid_max, self.dim)
        ix, iy, iz = idx[:, 0], idx[:, 1], idx[:, 2]
        n = len(points)
        x = np.clip(ix, 0, self.dim - 1)
        y = np.clip(iy, 0, self.dim - 1)
        z = np.clip(iz, 0, self.dim - 1)
        x0 = np.clip(np.floor(x).astype(np.int32), 0, self.dim - 2)
        y0 = np.clip(np.floor(y).astype(np.int32), 0, self.dim - 2)
        z0 = np.clip(np.floor(z).astype(np.int32), 0, self.dim - 2)
        tx = (x - x0).astype(np.float32)
        ty = (y - y0).astype(np.float32)
        tz = (z - z0).astype(np.float32)

        B = self.block
        nb = self.nb
        # Build 8 corner coordinates and collect all touched blocks first.
        corners = np.empty((n, 8), dtype=np.float32)
        all_bids = []
        # Order: (dz,dy,dx) = 000,100,010,110,001,101,011,111 in x,y,z flips
        offsets = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
                   (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
        weights = [
            (1 - tx) * (1 - ty) * (1 - tz), tx * (1 - ty) * (1 - tz),
            (1 - tx) * ty * (1 - tz), tx * ty * (1 - tz),
            (1 - tx) * (1 - ty) * tz, tx * (1 - ty) * tz,
            (1 - tx) * ty * tz, tx * ty * tz,
        ]
        cx = [np.clip(x0 + o[0], 0, self.dim - 1) for o in offsets]
        cy = [np.clip(y0 + o[1], 0, self.dim - 1) for o in offsets]
        cz = [np.clip(z0 + o[2], 0, self.dim - 1) for o in offsets]
        corner_bids = []
        for k in range(8):
            bx = cx[k] // B
            by = cy[k] // B
            bz = cz[k] // B
            bid = (bz * nb + by) * nb + bx
            all_bids.append(bid)
            corner_bids.append(bid)
        unique_bids = np.unique(np.concatenate(all_bids))
        self.ensure_blocks(unique_bids.tolist())
        # Gather corner values from cache (map unique block ids to blocks per corner)
        for k in range(8):
            bid = corner_bids[k]
            lx = cx[k] % B
            ly = cy[k] % B
            lz = cz[k] % B
            ids_unique, inv = np.unique(bid, return_inverse=True)
            arr = np.stack([self.cache[int(b)] for b in ids_unique], axis=0)  # (U,B,B,B)
            corners[:, k] = arr[inv, lz, ly, lx]
        field = np.zeros(n, dtype=np.float32)
        for k in range(8):
            field += corners[:, k] * weights[k].astype(np.float32)
        stats = {
            "query_points": int(n),
            "corner_reads": int(8 * n),
            "blocks_generated_this_query": int(len(unique_bids)),
            "blocks_cached_total": int(len(self.cache)),
            "block_nodes_generated_total": int(self.block_nodes_generated),
            "page_decodes_total": int(self.page_decodes),
        }
        return field, stats


def reconstruct_grid_from_pages(predictor_grid: np.ndarray, res_flat: np.ndarray,
                                active_mask: Optional[np.ndarray], block: int) -> np.ndarray:
    """Assemble full reconstructed lattice from predictor + active residual pages."""
    dim = predictor_grid.shape[0]
    nb = dim // block
    if active_mask is None:
        recon_blk = res_flat.reshape(nb, nb, nb, block, block, block)
    else:
        rb = res_flat.reshape(nb ** 3, block ** 3).copy()
        rb[~active_mask.ravel()] = 0.0
        recon_blk = rb.reshape(nb, nb, nb, block, block, block)
    res_grid = (recon_blk.transpose(0, 3, 1, 4, 2, 5)
                .reshape(dim, dim, dim))
    return predictor_grid + res_grid


# ---------------------------------------------------------------------------
# Deterministic priorities
# ---------------------------------------------------------------------------
def block_surface_mask(ref_grid: np.ndarray, block: int, band: float = 0.02) -> np.ndarray:
    dim = ref_grid.shape[0]
    nb = dim // block
    mask = (np.abs(ref_grid) < band).reshape(nb, block, nb, block, nb, block)
    return mask.transpose(0, 2, 4, 1, 3, 5).reshape(nb ** 3, block ** 3).any(axis=1)


def priority_order(nb: int, energy: np.ndarray, surface_mask: np.ndarray, strategy: str) -> np.ndarray:
    n = nb ** 3
    if strategy == "raster":
        return np.arange(n, dtype=np.int64)
    if strategy == "energy":
        return np.argsort(-energy, kind="stable")
    if strategy == "surface_energy":
        # surface-relevant blocks first (by energy), then all remaining by energy
        first = np.argsort(-energy - (surface_mask.astype(np.float64) * 1e6), kind="stable")
        return first
    raise ValueError(f"unknown priority strategy: {strategy}")


def stage_payload_and_metrics(predictor_grid: np.ndarray, evaluator: SurfaceEvaluator,
                              quant: Dict, order: np.ndarray, k: int,
                              foundation_ser: Dict, block: int, dim: int,
                              base_energy_bytes: int = 0,
                              compute_normals: bool = True):
    n = quant["nb"] ** 3
    active_mask = np.zeros(n, dtype=bool)
    if k > 0:
        active_mask[order[:k]] = True
    recon_grid = reconstruct_grid_from_pages(
        predictor_grid, quant["recon_blk"], active_mask, block)
    metrics = evaluator.evaluate(recon_grid, compute_normals=compute_normals)
    payload = serialize_pages(active_mask, quant["q"], quant["scales"], block, dim, quant["qbits"])
    detail_raw = payload["raw_bytes"]
    detail_zlib = payload["zlib_bytes"]
    metrics.update({
        "k_blocks": int(k),
        "active_block_fraction": float(k / n),
        "detail_raw_bytes": int(detail_raw),
        "detail_zlib_bytes": int(detail_zlib),
        "foundation_raw_bytes": int(foundation_ser["raw_bytes"]),
        "foundation_zlib_bytes": int(foundation_ser["zlib_bytes"]),
        "payload_raw_bytes": int(foundation_ser["raw_bytes"] + detail_raw),
        "payload_zlib_bytes": int(foundation_ser["zlib_bytes"] + detail_zlib),
        "total_payload_bytes": int(foundation_ser["zlib_bytes"] + detail_zlib + base_energy_bytes),
        "foundation_payload_bytes": int(foundation_ser["zlib_bytes"]),
        "detail_payload_bytes": int(detail_zlib + base_energy_bytes),
        "resident_encoded_bytes": int(foundation_ser["raw_bytes"] + k * page_bytes_per_block(block, quant["qbits"])),
        "stage_sha256": payload["sha256"],
    })
    return recon_grid, metrics, payload
