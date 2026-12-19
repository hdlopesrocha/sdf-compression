"""OBJ loading, normalization, triangle acceleration and reference SDF sampling."""
from __future__ import annotations
import json
import os
import struct
import atexit
import multiprocessing
from dataclasses import dataclass
from typing import Tuple
import numpy as np

# Persistent fork-based worker pool for exact closest-point queries on large batches.
_PARALLEL_BVH = None
_PARALLEL_POOL = None
_PARALLEL_WORKERS = 0


def _parallel_worker(task):
    start, chunk, directions = task
    bvh = _PARALLEL_BVH
    return bvh._signed_distance_serial(chunk, directions, start)


def _shutdown_parallel_pool():
    global _PARALLEL_POOL, _PARALLEL_BVH, _PARALLEL_WORKERS
    if _PARALLEL_POOL is not None:
        try:
            _PARALLEL_POOL.terminate()
            _PARALLEL_POOL.join()
        except Exception:
            pass
    _PARALLEL_POOL = None; _PARALLEL_BVH = None; _PARALLEL_WORKERS = 0


atexit.register(_shutdown_parallel_pool)


def _ensure_parallel_pool(bvh):
    global _PARALLEL_BVH, _PARALLEL_POOL, _PARALLEL_WORKERS
    if _PARALLEL_BVH is bvh and _PARALLEL_POOL is not None:
        return _PARALLEL_POOL
    _shutdown_parallel_pool()
    workers = min(16, max(1, os.cpu_count() or 1))
    if workers <= 1:
        return None
    try:
        ctx = multiprocessing.get_context("fork")
    except Exception:
        return None
    _PARALLEL_BVH = bvh
    _PARALLEL_POOL = ctx.Pool(processes=workers)
    _PARALLEL_WORKERS = workers
    return _PARALLEL_POOL


@dataclass
class MeshData:
    vertices: np.ndarray          # (V,3) normalized, centered
    triangles: np.ndarray         # (T,3,3)
    normals: np.ndarray           # (T,3) face normals outward
    original_bounds: Tuple[np.ndarray, np.ndarray]
    normalized_bounds: Tuple[np.ndarray, np.ndarray]
    original_center: np.ndarray
    normalization_scale: float
    boundary_edges: int = 0
    capped_triangles: int = 0
    source_path: str = ""


def _parse_obj(path: str):
    verts = []
    faces = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s[0] == "#":
                continue
            parts = s.split()
            if parts[0] == "v" and len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif parts[0] == "f" and len(parts) >= 4:
                idx = []
                for tok in parts[1:]:
                    v = int(tok.split("/")[0])
                    if v < 0:
                        v = len(verts) + v
                    else:
                        v -= 1
                    idx.append(v)
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))
    if not verts or not faces:
        raise ValueError(f"OBJ contains no geometry: {path}")
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _cap_open_holes(vertices: np.ndarray, tris: np.ndarray):
    """Close simple boundary loops with centroid fans; returns (vertices, tris, boundary, capped)."""
    edge_count = {}
    directed = {}
    T = len(tris)
    for ti in range(T):
        a, b, c = map(int, tris[ti])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_count[key] = edge_count.get(key, 0) + 1
            directed.setdefault(u, []).append(v)
    boundary = 0
    bdir = {}
    for ti in range(T):
        a, b, c = map(int, tris[ti])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            if edge_count[key] == 1:
                boundary += 1
                bdir.setdefault(u, []).append(v)
    if boundary == 0:
        return vertices, tris, 0, 0
    verts = [v for v in vertices]
    new_tris = [t for t in tris]
    used = set()
    capped = 0
    starts = list(bdir.keys())
    for start in starts:
        for first_next in list(bdir.get(start, [])):
            if (start, first_next) in used:
                continue
            loop = []
            cur, nxt = start, first_next
            guard = 0
            ok = False
            while guard < 100000:
                guard += 1
                if (cur, nxt) in used:
                    break
                used.add((cur, nxt))
                loop.append(cur)
                if nxt == start:
                    ok = True
                    break
                choices = [x for x in bdir.get(nxt, []) if (nxt, x) not in used]
                if not choices:
                    break
                cur, nxt = nxt, choices[0]
            if not ok or len(loop) < 3:
                continue
            center = np.mean(np.asarray([verts[i] for i in loop], dtype=np.float64), axis=0)
            ci = len(verts)
            verts.append(center)
            for k in range(len(loop)):
                a = loop[k]
                b = loop[(k + 1) % len(loop)]
                new_tris.append((b, a, ci))
                capped += 1
    return np.asarray(verts, dtype=np.float64), np.asarray(new_tris, dtype=np.int64), boundary, capped


def load_obj(path: str, target_max_extent: float = 1.0, cap_holes: bool = True) -> MeshData:
    verts, tris = _parse_obj(path)
    if len(tris) == 0:
        raise ValueError("mesh has no triangles")
    # Fix winding to outward using signed volume.
    tri_pts = verts[tris]
    vol = 0.0
    for t in tri_pts:
        vol += float(np.dot(t[0], np.cross(t[1], t[2])))
    if vol < 0.0:
        tris = tris[:, [0, 2, 1]].copy()
    boundary = 0
    capped = 0
    if cap_holes:
        verts, tris, boundary, capped = _cap_open_holes(verts, tris)
    bmin, bmax = verts.min(axis=0), verts.max(axis=0)
    center = (bmin + bmax) * 0.5
    ext = float(np.max(bmax - bmin))
    scale = float(target_max_extent / max(ext, 1e-9))
    norm_v = (verts - center) * scale
    tri_pts = norm_v[tris]
    normals = np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0])
    ln = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(ln, 1e-12)
    nbmin, nbmax = norm_v.min(axis=0), norm_v.max(axis=0)
    return MeshData(norm_v.astype(np.float64), tri_pts.astype(np.float64), normals.astype(np.float64),
                    (bmin, bmax), (nbmin, nbmax), center, scale, boundary, capped, path)


class TriangleBVH:
    """Axis-aligned triangle BVH with exact closest point, ray-parity signed distance."""
    def __init__(self, mesh: MeshData):
        self.mesh = mesh
        self.tris = mesh.triangles
        self.normals = mesh.normals
        self.T = len(self.tris)
        self.tri_min = self.tris.min(axis=1)
        self.tri_max = self.tris.max(axis=1)
        self.tri_centroid = (self.tri_min + self.tri_max) * 0.5
        self.area = 0.5 * np.linalg.norm(np.cross(self.tris[:, 1] - self.tris[:, 0], self.tris[:, 2] - self.tris[:, 0]), axis=1)
        self._build()
        self.area_cdf = np.cumsum(self.area)
        if self.area_cdf[-1] <= 0:
            self.area_cdf = np.arange(1, self.T + 1, dtype=np.float64)

    def _build(self):
        order = np.arange(self.T, dtype=np.int64)
        nodes = []  # (bmin,bmax,left,right,start,count)
        idx_arr = np.zeros(self.T, dtype=np.int64)

        def build(lo, hi):
            nid = len(nodes)
            nodes.append(None)
            bmin = self.tri_min[order[lo:hi]].min(axis=0)
            bmax = self.tri_max[order[lo:hi]].max(axis=0)
            cnt = hi - lo
            if cnt <= 4:
                st = lo
                idx_arr[lo:hi] = order[lo:hi]
                nodes[nid] = (bmin, bmax, -1, -1, st, cnt)
                return nid
            cmin = self.tri_centroid[order[lo:hi]].min(axis=0)
            cmax = self.tri_centroid[order[lo:hi]].max(axis=0)
            axis = int(np.argmax(cmax - cmin))
            vals = self.tri_centroid[order[lo:hi], axis]
            mid = lo + cnt // 2
            part = np.argpartition(vals, cnt // 2)
            order[lo:hi] = order[lo:hi][part]
            left = build(lo, mid)
            right = build(mid, hi)
            nodes[nid] = (bmin, bmax, left, right, 0, 0)
            return nid
        build(0, self.T)
        self.node_bmin = np.asarray([n[0] for n in nodes])
        self.node_bmax = np.asarray([n[1] for n in nodes])
        self.node_left = np.asarray([n[2] for n in nodes], dtype=np.int32)
        self.node_right = np.asarray([n[3] for n in nodes], dtype=np.int32)
        self.node_start = np.asarray([n[4] for n in nodes], dtype=np.int32)
        self.node_count = np.asarray([n[5] for n in nodes], dtype=np.int32)
        self.leaf_tris = idx_arr

    @staticmethod
    def _closest_point_triangles(p, tri):
        # Vectorized closest point on triangle (Ericson) for one point and K triangles.
        ab = tri[:, 1] - tri[:, 0]
        ac = tri[:, 2] - tri[:, 0]
        ap = p[None, :] - tri[:, 0]
        d1 = np.sum(ab * ap, axis=1)
        d2 = np.sum(ac * ap, axis=1)
        bp = p[None, :] - tri[:, 1]
        d3 = np.sum(ab * bp, axis=1)
        d4 = np.sum(ac * bp, axis=1)
        cp = p[None, :] - tri[:, 2]
        d5 = np.sum(ab * cp, axis=1)
        d6 = np.sum(ac * cp, axis=1)
        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4
        denom = va + vb + vc
        inv = 1.0 / np.where(np.abs(denom) < 1e-20, 1e-20, denom)
        v = vb * inv
        w = vc * inv
        u = 1.0 - v - w
        # Region masks
        m0 = (d1 <= 0) & (d2 <= 0)
        m1 = (d3 >= 0) & (d4 <= d3) & ~m0
        m2 = (d6 >= 0) & (d5 <= d6) & ~m0 & ~m1
        m3 = (vc <= 0) & (d1 >= 0) & (d3 <= 0) & ~m0 & ~m1 & ~m2
        m4 = (vb <= 0) & (d2 >= 0) & (d6 <= 0) & ~m0 & ~m1 & ~m2 & ~m3
        m5 = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0) & ~m0 & ~m1 & ~m2 & ~m3 & ~m4
        bary = np.stack([u, v, w], axis=1)
        denom3 = (d4 - d3) + (d5 - d6)
        t3 = np.where(np.abs(denom3) < 1e-20, 0.0, (d4 - d3) / np.where(np.abs(denom3) < 1e-20, 1.0, denom3))
        t4 = np.where(np.abs(d2 - d6) < 1e-20, 0.0, d2 / np.where(np.abs(d2 - d6) < 1e-20, 1.0, (d2 - d6)))
        t5 = np.where(np.abs(d4 - d3) < 1e-20, 0.0, (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-20, 1.0, (d4 - d3) + (d5 - d6)))
        bary[m0] = (1.0, 0.0, 0.0)
        bary[m1] = (0.0, 1.0, 0.0)
        bary[m2] = (0.0, 0.0, 1.0)
        bary[m3, 0] = 1.0 - t3[m3]; bary[m3, 1] = t3[m3]; bary[m3, 2] = 0.0
        bary[m4, 0] = 1.0 - t4[m4]; bary[m4, 1] = 0.0; bary[m4, 2] = t4[m4]
        bary[m5, 0] = 0.0; bary[m5, 1] = 1.0 - t5[m5]; bary[m5, 2] = t5[m5]
        bary = np.clip(bary, 0.0, 1.0)
        bary /= np.maximum(bary.sum(axis=1, keepdims=True), 1e-20)
        closest = tri[:, 0] * bary[:, 0:1] + tri[:, 1] * bary[:, 1:2] + tri[:, 2] * bary[:, 2:3]
        d2v = np.sum((closest - p[None, :]) ** 2, axis=1)
        return d2v, closest

    def closest_point(self, p: np.ndarray):
        """Exact closest point on triangle mesh for one point using BVH branch-and-bound."""
        best_d2 = float("inf")
        best_tri = -1
        best_pt = np.zeros(3)
        stack = [0]
        while stack:
            ni = stack.pop()
            bmin = self.node_bmin[ni]; bmax = self.node_bmax[ni]
            delta = np.maximum(np.maximum(bmin - p, p - bmax), 0.0)
            if float(np.dot(delta, delta)) >= best_d2:
                continue
            if self.node_left[ni] < 0:
                st = int(self.node_start[ni]); cnt = int(self.node_count[ni])
                tids = self.leaf_tris[st:st + cnt]
                if cnt:
                    d2v, cpts = self._closest_point_triangles(p, self.tris[tids])
                    j = int(np.argmin(d2v))
                    if float(d2v[j]) < best_d2:
                        best_d2 = float(d2v[j]); best_tri = int(tids[j]); best_pt = cpts[j]
            else:
                l = int(self.node_left[ni]); r = int(self.node_right[ni])
                # Visit closer child first helps pruning.
                dl = self.node_bmin[l] - p; dl2 = self.node_bmax[l] - p
                dd = np.maximum(np.maximum(self.node_bmin[l] - p, p - self.node_bmax[l]), 0.0)
                dl2v = float(np.dot(dd, dd))
                dd = np.maximum(np.maximum(self.node_bmin[r] - p, p - self.node_bmax[r]), 0.0)
                dr2v = float(np.dot(dd, dd))
                if dl2v < dr2v:
                    stack.append(r); stack.append(l)
                else:
                    stack.append(l); stack.append(r)
        return float(np.sqrt(best_d2)), best_pt, best_tri

    def _ray_intersects_aabb(self, o, d, bmin, bmax, tmax=1e30):
        inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
        t0 = (bmin - o) * inv; t1 = (bmax - o) * inv
        tmin = np.minimum(t0, t1); tmaxv = np.maximum(t0, t1)
        lo = max(float(tmin.max()), 0.0); hi = min(float(tmaxv.min()), tmax)
        return lo <= hi, lo, hi

    def _ray_inside(self, p: np.ndarray, direction: np.ndarray) -> bool:
        # Count ray-triangle crossings with Möller-Trumbore via BVH.
        o = p
        d = direction / np.linalg.norm(direction)
        hits = 0
        stack = [0]
        while stack:
            ni = stack.pop()
            ok, t0, t1 = self._ray_intersects_aabb(o, d, self.node_bmin[ni], self.node_bmax[ni], 1e30)
            if not ok:
                continue
            if self.node_left[ni] < 0:
                st = int(self.node_start[ni]); cnt = int(self.node_count[ni])
                tids = self.leaf_tris[st:st + cnt]
                tri = self.tris[tids]
                e1 = tri[:, 1] - tri[:, 0]; e2 = tri[:, 2] - tri[:, 0]
                h = np.cross(d, e2)
                a = np.sum(e1 * h, axis=1)
                valid = np.abs(a) > 1e-12
                f = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
                s = o[None, :] - tri[:, 0]
                u = f * np.sum(s * h, axis=1)
                q = np.cross(s, e1)
                v = f * np.sum(d[None, :] * q, axis=1)
                t = f * np.sum(e2 * q, axis=1)
                inside = valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
                hits += int(np.count_nonzero(inside))
            else:
                stack.append(int(self.node_left[ni])); stack.append(int(self.node_right[ni]))
        return (hits % 2) == 1

    def _signed_distance_serial(self, points: np.ndarray, directions=None, index_offset: int = 0):
        """Exact closest distance plus 3-ray majority parity sign and confidence (serial core)."""
        pts = np.asarray(points, dtype=np.float64)
        N = len(pts)
        dist = np.zeros(N); closest = np.zeros((N, 3)); normals = np.zeros((N, 3)); tri_ids = np.full(N, -1, dtype=np.int64)
        inside = np.zeros(N, dtype=np.int8); confidence = np.zeros(N)
        if directions is None:
            directions = np.asarray([[0.57735, 0.5921, 0.5621], [-0.7891, 0.3312, 0.5161], [0.2341, -0.8123, 0.5335]], dtype=np.float64)
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        for li in range(N):
            i = index_offset + li
            p = pts[li]
            d, cp, ti = self.closest_point(p)
            dist[li] = d; closest[li] = cp; tri_ids[li] = ti
            if ti >= 0:
                normals[li] = self.normals[ti]
            if d < 1e-8:
                # Surface sample: determine local side by triangle normal.
                if ti >= 0 and np.dot(p - cp, normals[li]) < 0:
                    inside[li] = 1
                confidence[li] = 1.0
                continue
            votes = 0
            for dirv in directions:
                jitter = dirv + np.random.default_rng(i * 131 + int(abs(dirv[0]) * 1e6)).normal(0, 1e-4, 3)
                votes += 1 if self._ray_inside(p, jitter) else 0
            inside[li] = 1 if votes >= 2 else 0
            confidence[li] = max(votes, 3 - votes) / 3.0
        signed = np.where(inside != 0, -dist, dist)
        return signed, {
            "distance": dist, "closest": closest, "normals": normals, "tri_ids": tri_ids,
            "inside": inside, "confidence": confidence,
        }

    def signed_distance(self, points: np.ndarray, directions=None, parallel: bool = True):
        """Exact closest distance plus 3-ray majority parity sign and confidence.

        Large batches are evaluated independently across forked worker processes; results are
        bit-identical to the serial query path because each point query is deterministic.
        """
        pts = np.asarray(points, dtype=np.float64)
        N = len(pts)
        workers = min(16, max(1, os.cpu_count() or 1))
        if parallel and N >= 96 and workers > 1 and os.name == "posix":
            pool = _ensure_parallel_pool(self)
            if pool is not None:
                # Chunk by contiguous ranges so per-point deterministic jitter indices match serial.
                chunks = min(workers * 2, N)
                size = int(np.ceil(N / chunks))
                tasks = []
                for st in range(0, N, size):
                    tasks.append((st, pts[st:st + size].copy(), directions))
                results = pool.map(_parallel_worker, tasks)
                signed = np.concatenate([r[0] for r in results], axis=0)
                keys = ("distance", "closest", "normals", "tri_ids", "inside", "confidence")
                merged = {k: np.concatenate([r[1][k] for r in results], axis=0) for k in keys}
                return signed, merged
        return self._signed_distance_serial(pts, directions, 0)

    def sample_surface(self, n: int, rng: np.random.Generator):
        n = int(n)
        if n <= 0:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,), dtype=np.int64)
        cdf = self.area_cdf / self.area_cdf[-1]
        u = rng.random(n)
        tids = np.searchsorted(cdf, u, side="right")
        tids = np.clip(tids, 0, self.T - 1)
        r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
        w0 = 1.0 - r1; w1 = r1 * (1.0 - r2); w2 = r1 * r2
        tri = self.tris[tids]
        pts = tri[:, 0] * w0[:, None] + tri[:, 1] * w1[:, None] + tri[:, 2] * w2[:, None]
        return pts, self.normals[tids], tids


def generate_dataset(mesh: MeshData, bvh: TriangleBVH, samples: int = 1200, seed: int = 42,
                     root_half: float = 0.62, near_band: float = 0.085,
                     include_surface: bool = True) -> dict:
    """Deterministic multi-strategy dataset with exact signed-distance queries."""
    rng = np.random.default_rng(int(seed))
    samples = max(64, int(samples))
    n_uniform = int(samples * 0.16)
    n_surface = int(samples * 0.24) if include_surface else 0
    n_near = int(samples * 0.36)
    n_high = int(samples * 0.14)
    n_thin = samples - n_uniform - n_surface - n_near - n_high
    pts_list, strat_list, curv_list = [], [], []
    # Uniform volumetric (weighted toward near surface by rejection sampling in a shell).
    u = rng.uniform(-root_half, root_half, (n_uniform, 3))
    pts_list.append(u); strat_list.append(np.full(len(u), 0, dtype=np.int8)); curv_list.append(np.zeros(len(u)))
    # Surface points.
    if n_surface > 0:
        sp, sn, st = bvh.sample_surface(n_surface, rng)
        pts_list.append(sp); strat_list.append(np.full(len(sp), 1, dtype=np.int8)); curv_list.append(np.zeros(len(sp)))
    # Near-surface samples along face normals.
    sp, sn, st = bvh.sample_surface(n_near, rng)
    offs = rng.uniform(-near_band, near_band, (n_near, 1)) * rng.choice([-1.0, 1.0], (n_near, 1), p=[0.5, 0.5])
    np_pts = sp + sn * offs
    pts_list.append(np_pts); strat_list.append(np.full(len(np_pts), 2, dtype=np.int8)); curv_list.append(np.zeros(len(np_pts)))
    # High-curvature proxy: triangles with strongest normal variation to neighboring vertices.
    # Compute vertex normals and a triangle curvature score from spread of triangle corner normals.
    tri = mesh.triangles
    vn = np.zeros((len(mesh.vertices), 3))
    faces_idx = None
    try:
        # Reconstruct vertex indices approximately via nearest vertices for curvature only.
        # Use triangle area-normal magnitude as fallback feature when indices are unavailable.
        face_area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        # Curvature proxy from longest/shortest edge ratio (thin/sliver sensitivity).
        e0 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
        e1 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
        e2 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)
        perim = e0 + e1 + e2
        maxe = np.maximum(e0, np.maximum(e1, e2))
        curvature_tri = maxe / np.maximum(perim, 1e-9)
    except Exception:
        curvature_tri = np.ones(len(tri))
    cdf = np.cumsum(curvature_tri)
    cdf /= max(cdf[-1], 1e-12)
    tids = np.clip(np.searchsorted(cdf, rng.random(n_high), side="right"), 0, len(tri) - 1)
    r1 = np.sqrt(rng.random(n_high)); r2 = rng.random(n_high)
    w0 = 1.0 - r1; w1 = r1 * (1.0 - r2); w2 = r1 * r2
    hp = tri[tids, 0] * w0[:, None] + tri[tids, 1] * w1[:, None] + tri[tids, 2] * w2[:, None]
    hp = hp + mesh.normals[tids] * rng.uniform(-near_band * 0.4, near_band * 0.4, (n_high, 1))
    pts_list.append(hp); strat_list.append(np.full(len(hp), 3, dtype=np.int8)); curv_list.append(curvature_tri[tids])
    # Thin-feature strategy: near-surface points offset in both directions along normal with small offsets.
    if n_thin > 0:
        sp, sn, st = bvh.sample_surface(n_thin, rng)
        offs = rng.uniform(-near_band * 0.55, near_band * 0.55, (n_thin, 1))
        thin = sp + sn * offs
        pts_list.append(thin); strat_list.append(np.full(len(thin), 4, dtype=np.int8)); curv_list.append(np.ones(len(thin)))
    pts = np.concatenate(pts_list, axis=0)
    strat = np.concatenate(strat_list, axis=0)
    curv = np.concatenate(curv_list, axis=0)
    N = len(pts)
    signed, info = bvh.signed_distance(pts)
    # Reference normals: face normal of closest triangle; orient away from inside.
    normals = info["normals"].copy()  # outward SDF gradient direction (not flipped for inside samples)
    # classification: -1 inside, +1 outside, 0 surface
    cls = np.where(signed < -1e-7, -1, np.where(signed > 1e-7, 1, 0)).astype(np.int8)
    proximity = np.abs(signed)
    # Importance weights: emphasize near-surface and surface, lightly everywhere else.
    importance = 0.35 + 1.8 * np.exp(-(np.abs(signed) / max(near_band, 1e-3)) ** 2) + 0.25 * (strat == 2) + 0.2 * (strat == 4)
    importance = importance.astype(np.float32)
    region = np.floor((pts + root_half) / (2.0 * root_half) * 4.0).astype(np.int32)
    region = np.clip(region, 0, 3)
    region_id = region[:, 0] + 4 * (region[:, 1] + 4 * region[:, 2])
    return {
        "pos": pts.astype(np.float32), "ref": signed.astype(np.float32),
        "normal": normals.astype(np.float32), "proximity": proximity.astype(np.float32),
        "inside": info["inside"].astype(np.int8), "classification": cls,
        "region": region_id.astype(np.int32), "curvature": curv.astype(np.float32),
        "weight": importance, "strategy": strat, "confidence": info["confidence"].astype(np.float32),
        "root_half": np.float32(root_half), "sample_count": np.int32(N),
        "method": np.array("exact-triangle-closest+3ray-majority-parity"),
        "seed": np.int32(seed),
    }


def save_dataset(ds: dict, path: str, meta: dict | None = None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = dict(ds)
    data["metadata_json"] = np.array(json.dumps(meta or {}, indent=2))
    np.savez_compressed(path, **data)


def load_dataset(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.files}
    if "metadata_json" in out:
        try:
            out["metadata"] = json.loads(str(out["metadata_json"].item()))
        except Exception:
            out["metadata"] = {}
    return out
