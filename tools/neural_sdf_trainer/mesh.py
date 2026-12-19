"""OBJ loading, normalization, triangle acceleration and reference SDF sampling."""
from __future__ import annotations
import hashlib
import json
import os
import struct
import atexit
import multiprocessing
from dataclasses import dataclass
from typing import Optional, Tuple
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
    faces: Optional[np.ndarray] = None
    mesh_hash: str = ""
    vertex_normals: Optional[np.ndarray] = None
    triangle_curvature: Optional[np.ndarray] = None


def mesh_content_hash(path: str = "", vertices: Optional[np.ndarray] = None,
                      faces: Optional[np.ndarray] = None) -> str:
    """SHA-256 identity of mesh content (file bytes if available, else geometry arrays)."""
    h = hashlib.sha256()
    if path and os.path.isfile(path):
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    if vertices is not None:
        h.update(np.ascontiguousarray(vertices, dtype=np.float64).tobytes())
    if faces is not None:
        h.update(np.ascontiguousarray(faces, dtype=np.int64).tobytes())
    return h.hexdigest()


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
    mesh_hash = mesh_content_hash(path, norm_v, tris)
    md = MeshData(norm_v.astype(np.float64), tri_pts.astype(np.float64), normals.astype(np.float64),
                  (bmin, bmax), (nbmin, nbmax), center, scale, boundary, capped, path,
                  faces=np.asarray(tris, dtype=np.int64), mesh_hash=mesh_hash)
    md.vertex_normals, md.triangle_curvature = _compute_mesh_curvature(md)
    return md


def _compute_mesh_curvature(mesh: MeshData):
    """Area-weighted vertex normals and dihedral-angle triangle curvature estimate.

    Curvature is based on actual face-normal variation across shared mesh edges,
    not triangle sliver/edge ratios.  A fallback welds coincident vertex positions
    when face indices are unavailable.
    """
    tri = np.asarray(mesh.triangles, dtype=np.float64)
    T = len(tri)
    if T == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
    faces = getattr(mesh, "faces", None)
    if faces is None or len(faces) != T:
        # Map triangle corners (T,3,3) to welded ids using rounded coordinates.
        flat = tri.reshape(-1, 3)
        _, flat_inv = np.unique(np.round(flat, 7), axis=0, return_inverse=True)
        faces = flat_inv.reshape(T, 3)
    faces = np.asarray(faces, dtype=np.int64)
    n_verts = int(faces.max()) + 1 if faces.size else 0
    vnorm = np.zeros((max(n_verts, len(mesh.vertices)), 3), dtype=np.float64)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    fn = mesh.normals
    for k in range(3):
        idx = faces[:, k]
        valid = idx < len(vnorm)
        np.add.at(vnorm, idx[valid], (fn * area[:, None])[valid])
    ln = np.linalg.norm(vnorm, axis=1, keepdims=True)
    vnorm = vnorm / np.maximum(ln, 1e-12)
    # Build edge -> face incidence.
    edge_map = {}
    for fi in range(T):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_map.setdefault(key, []).append(fi)
    dihedral_sum = np.zeros(T, dtype=np.float64)
    dihedral_cnt = np.zeros(T, dtype=np.float64)
    for flist in edge_map.values():
        if len(flist) < 2:
            continue
        # Pairwise dihedral angles between incident faces (bounded for non-manifold edges).
        for i in range(len(flist)):
            for j in range(i + 1, len(flist)):
                f1, f2 = flist[i], flist[j]
                ang = float(np.arccos(np.clip(np.dot(fn[f1], fn[f2]), -1.0, 1.0)))
                dihedral_sum[f1] += ang; dihedral_cnt[f1] += 1.0
                dihedral_sum[f2] += ang; dihedral_cnt[f2] += 1.0
    curvature = dihedral_sum / np.maximum(dihedral_cnt, 1.0)
    return vnorm, curvature.astype(np.float64)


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

    def ray_hits(self, origin: np.ndarray, direction: np.ndarray, tmax: float = 1e30,
                 tmin: float = 1e-6) -> np.ndarray:
        """Return sorted positive ray/triangle hit distances along a unit direction."""
        o = np.asarray(origin, dtype=np.float64)
        d = np.asarray(direction, dtype=np.float64)
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        hits = []
        stack = [0]
        while stack:
            ni = stack.pop()
            ok, _, _ = self._ray_intersects_aabb(o, d, self.node_bmin[ni], self.node_bmax[ni], tmax)
            if not ok:
                continue
            if self.node_left[ni] < 0:
                st = int(self.node_start[ni]); cnt = int(self.node_count[ni])
                if cnt <= 0:
                    continue
                tids = self.leaf_tris[st:st + cnt]
                tri = self.tris[tids]
                e1 = tri[:, 1] - tri[:, 0]; e2 = tri[:, 2] - tri[:, 0]
                h = np.cross(np.broadcast_to(d, e1.shape), e2)
                a = np.sum(e1 * h, axis=1)
                valid = np.abs(a) > 1e-12
                f = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
                s = o[None, :] - tri[:, 0]
                u = f * np.sum(s * h, axis=1)
                q = np.cross(s, e1)
                v = f * np.sum(d[None, :] * q, axis=1)
                t = f * np.sum(e2 * q, axis=1)
                inside = valid & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9) & (t > tmin) & (t < tmax)
                if np.any(inside):
                    hits.extend(float(x) for x in t[inside])
            else:
                stack.append(int(self.node_left[ni])); stack.append(int(self.node_right[ni]))
        hits.sort()
        return np.asarray(hits, dtype=np.float64)

    def surface_thickness(self, points: np.ndarray, normals: np.ndarray,
                          max_dist: float = 0.25, eps: float = 2e-4) -> np.ndarray:
        """Estimate local wall/gap thickness by bounded inward/outward ray intersections.

        Starting just inside the surface (to avoid self-intersection) we shoot along
        -normal and +normal. The minimum opposite-surface hit distance is returned;
        no hit within max_dist is represented by max_dist (not certified thickness).
        """
        pts = np.asarray(points, dtype=np.float64)
        nrm = np.asarray(normals, dtype=np.float64)
        out = np.full(len(pts), float(max_dist), dtype=np.float64)
        for i in range(len(pts)):
            n = nrm[i]
            ln = float(np.linalg.norm(n))
            if ln < 1e-9:
                continue
            n = n / ln
            p = pts[i]
            best = float(max_dist)
            for sign in (-1.0, 1.0):
                # sign=-1: shoot inward from slightly inside; sign=+1: outward from slightly above.
                start = p + n * (sign * eps)
                direction = -n * sign
                hits = self.ray_hits(start, direction, tmax=max_dist, tmin=eps * 0.5)
                if len(hits) > 0:
                    # Skip hits coincident with the originating surface.
                    meaningful = hits[hits > eps * 1.5]
                    if len(meaningful) > 0:
                        best = min(best, float(meaningful[0]))
            if best < max_dist:
                out[i] = best
        return out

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


def _sample_balanced_volume(bvh: TriangleBVH, n: int, root_half: float,
                            rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic balanced interior/exterior volumetric samples.

    Uniform random points in the bounding cube are overwhelmingly exterior for a bunny-like
    solid.  Oversample and select equal interior/exterior counts so signed-distance and
    sign supervision represent solid volume, not just the visible exterior/surface.
    """
    n = max(2, int(n))
    n_in = n // 2
    n_out = n - n_in
    direction = np.asarray([0.57735, 0.5921, 0.5621], dtype=np.float64)
    # Iteratively draw uniform candidates until both interior and exterior quotas can be
    # met.  A single fixed oversample can miss thin shells/cavities where the interior
    # occupies only a few percent of the bounding cube.
    max_candidates = max(n * 12, n + 96)
    chunks_pos: list[np.ndarray] = []
    chunks_inside: list[np.ndarray] = []
    total_inside = 0
    total_outside = 0
    drawn = 0
    while (total_inside < n_in or total_outside < n_out) and drawn < max_candidates:
        batch_n = min(max(n * 2, 32), max_candidates - drawn)
        batch = rng.uniform(-root_half, root_half, (batch_n, 3))
        flags = np.asarray([bvh._ray_inside(p, direction) for p in batch], dtype=bool)
        chunks_pos.append(batch)
        chunks_inside.append(flags)
        total_inside += int(np.count_nonzero(flags))
        total_outside += int(np.count_nonzero(~flags))
        drawn += batch_n
    cand = np.concatenate(chunks_pos, axis=0)
    inside = np.concatenate(chunks_inside, axis=0)
    ins = rng.permutation(np.where(inside)[0])
    outs = rng.permutation(np.where(~inside)[0])
    take_in = min(n_in, len(ins))
    take_out = min(n_out, len(outs))
    # If one class is scarce after the cap, top up from the other class deterministically.
    if take_in + take_out < n:
        extra = n - (take_in + take_out)
        if take_in < len(ins):
            take_in += min(extra, len(ins) - take_in)
            extra = n - (take_in + take_out)
        if extra > 0 and take_out < len(outs):
            take_out += min(extra, len(outs) - take_out)
    sel = np.concatenate([ins[:take_in], outs[:take_out]], axis=0)
    sel = sel[:n]
    return cand[sel], inside[sel]


def _balance_dataset_weights(strat: np.ndarray, prox: np.ndarray, near_band: float,
                             include_surface: bool = True) -> np.ndarray:
    """Assign importance weights with explicit solid-volume and surface shares.

    Volume/interior strata receive ~35% of total weight mass even though interior points are
    a small fraction of a bounding volume; surface/near/curvature/thin strata share the rest.
    """
    N = len(strat)
    w = np.ones(N, dtype=np.float64)
    near_boost = np.exp(-(np.maximum(prox, 0.0) / max(near_band, 1e-4)) ** 2)
    w *= 1.0 + 0.45 * near_boost
    w += 0.15 * (strat == 1) + 0.10 * (strat == 2) + 0.15 * (strat == 3) + 0.15 * (strat == 4) + 0.15 * (strat == 5)
    groups = [("volume", (strat == 0) | (strat == 5), 0.35),
              ("surface", strat == 1, 0.15),
              ("near", strat == 2, 0.25),
              ("curvature", strat == 3, 0.10),
              ("thin", strat == 4, 0.15)]
    present = [(name, mask, share) for name, mask, share in groups if np.any(mask)]
    share_sum = sum(share for _, _, share in present)
    if share_sum <= 0:
        return w.astype(np.float32)
    for _, mask, share in present:
        target_mass = float(N) * share / share_sum
        cur = float(np.sum(w[mask]))
        if cur > 1e-9:
            w[mask] *= target_mass / cur
    return w.astype(np.float32)


def generate_dataset(mesh: MeshData, bvh: TriangleBVH, samples: int = 1200, seed: int = 42,
                     root_half: float = 0.62, near_band: float = 0.085,
                     include_surface: bool = True, sampling_version: int = 3,
                     thin_threshold: float = 0.075) -> dict:
    """Deterministic solid+surface-aware multi-strategy dataset.

    Strategy IDs: 0 exterior/solid volume, 1 area-weighted surface, 2 near-surface band,
    3 genuine dihedral-curvature weighted, 4 ray-BVH-detected thin structures,
    5 interior/cavity solid volume.  Balanced interior/exterior volume sampling and weighted
    strata ensure models fit solid signed distance volumes and surfaces, not only the zero set.
    Thin thickness is an empirical sampled estimate from bounded ray intersections.
    """
    rng = np.random.default_rng(int(seed))
    samples = max(64, int(samples))
    n_surface = int(round(samples * 0.18)) if include_surface else 0
    n_near = int(round(samples * 0.28))
    n_high = int(round(samples * 0.12))
    n_thin = max(1, int(round(samples * 0.12)))
    n_volume = max(4, samples - n_surface - n_near - n_high - n_thin)
    pts_list, strat_list, curv_list, thick_list = [], [], [], []
    # Solid volume sampling: equal interior and exterior samples selected from oversampled
    # uniform candidates, explicitly covering the inside/cavity and far outside volumes.
    vol_pts, vol_inside = _sample_balanced_volume(bvh, n_volume, root_half, rng)
    pts_list.append(vol_pts)
    strat_list.append(np.where(vol_inside, 5, 0).astype(np.int8))
    curv_list.append(np.zeros(len(vol_pts)))
    thick_list.append(np.full(len(vol_pts), np.inf))
    # Surface points.
    if n_surface > 0:
        sp, sn, st = bvh.sample_surface(n_surface, rng)
        pts_list.append(sp); strat_list.append(np.full(len(sp), 1, dtype=np.int8))
        curv_list.append((mesh.triangle_curvature[st] if getattr(mesh, "triangle_curvature", None) is not None
                          and len(mesh.triangle_curvature) > 0 else np.zeros(len(sp))))
        thick_list.append(np.full(len(sp), np.inf))
    # Near-surface samples along face normals.
    sp, sn, st = bvh.sample_surface(n_near, rng)
    offs = rng.uniform(-near_band, near_band, (n_near, 1)) * rng.choice([-1.0, 1.0], (n_near, 1), p=[0.5, 0.5])
    np_pts = sp + sn * offs
    pts_list.append(np_pts); strat_list.append(np.full(len(np_pts), 2, dtype=np.int8))
    curv_list.append((mesh.triangle_curvature[st] if getattr(mesh, "triangle_curvature", None) is not None
                      and len(mesh.triangle_curvature) > 0 else np.zeros(len(np_pts))))
    thick_list.append(np.full(len(np_pts), np.inf))
    # Genuine high-curvature selection from dihedral-angle estimator.
    tri = mesh.triangles
    curvature_tri = getattr(mesh, "triangle_curvature", None)
    if curvature_tri is None or len(curvature_tri) != len(tri):
        _, curvature_tri = _compute_mesh_curvature(mesh)
    curvature_tri = np.asarray(curvature_tri, dtype=np.float64)
    weights_curv = curvature_tri + 0.02 * float(np.mean(curvature_tri) + 1e-6)
    cdf = np.cumsum(weights_curv)
    cdf /= max(cdf[-1], 1e-12)
    tids = np.clip(np.searchsorted(cdf, rng.random(n_high), side="right"), 0, len(tri) - 1)
    r1 = np.sqrt(rng.random(n_high)); r2 = rng.random(n_high)
    w0 = 1.0 - r1; w1 = r1 * (1.0 - r2); w2 = r1 * r2
    hp = tri[tids, 0] * w0[:, None] + tri[tids, 1] * w1[:, None] + tri[tids, 2] * w2[:, None]
    hp = hp + mesh.normals[tids] * rng.uniform(-near_band * 0.4, near_band * 0.4, (n_high, 1))
    pts_list.append(hp); strat_list.append(np.full(len(hp), 3, dtype=np.int8))
    curv_list.append(curvature_tri[tids]); thick_list.append(np.full(len(hp), np.inf))
    # True thin-feature selection: estimate wall/gap thickness with bounded exact ray hits.
    thin_thickness = np.full(n_thin, np.inf)
    if n_thin > 0:
        if int(sampling_version) >= 2:
            n_candidates = max(n_thin * 4, 16)
            cand_p, cand_n, cand_t = bvh.sample_surface(n_candidates, rng)
            cand_thick = bvh.surface_thickness(cand_p, cand_n, max_dist=max(near_band * 2.5, thin_threshold * 2.0))
            selected = np.argsort(cand_thick)[:n_thin]
            sp = cand_p[selected]; sn = cand_n[selected]; st = cand_t[selected]
            thin_thickness = cand_thick[selected]
            local_cap = np.minimum(near_band * 0.5, np.maximum(thin_thickness, 0.0) * 0.35)
            local_cap = np.where(np.isfinite(local_cap), local_cap, near_band * 0.4)
            offsets = rng.uniform(-1.0, 1.0, n_thin) * local_cap
            thin = sp + sn * offsets[:, None]
            thin_curv = curvature_tri[st]
        else:
            sp, sn, st = bvh.sample_surface(n_thin, rng)
            offsets = rng.uniform(-near_band * 0.55, near_band * 0.55, n_thin)
            thin = sp + sn * offsets[:, None]
            thin_curv = np.ones(n_thin)
        pts_list.append(thin); strat_list.append(np.full(len(thin), 4, dtype=np.int8))
        curv_list.append(thin_curv)
        thick_list.append(thin_thickness)
    pts = np.concatenate(pts_list, axis=0)
    N = len(pts)
    strat = np.concatenate(strat_list, axis=0)
    curv = np.asarray(np.concatenate(curv_list, axis=0), dtype=np.float64)
    thick = np.asarray(np.concatenate(thick_list, axis=0), dtype=np.float64)
    # Exact reference signed distances and normals.
    signed, info = bvh.signed_distance(pts)
    # Keep volume labels consistent with exact signed distance after exact parity query.
    volume_sel = (strat == 0) | (strat == 5)
    strat[volume_sel] = np.where(signed[volume_sel] < 0.0, 5, 0).astype(np.int8)
    # Reference normals: face normal of closest triangle.
    normals = info["normals"].copy()
    cls = np.where(signed < -1e-7, -1, np.where(signed > 1e-7, 1, 0)).astype(np.int8)
    proximity = np.abs(signed)
    importance = _balance_dataset_weights(strat, proximity, near_band, include_surface)
    region = np.floor((pts + root_half) / (2.0 * root_half) * 4.0).astype(np.int32)
    region = np.clip(region, 0, 3)
    region_id = region[:, 0] + 4 * (region[:, 1] + 4 * region[:, 2])
    thick_clean = np.where(np.isfinite(thick), thick, np.maximum(near_band * 2.5, 0.0))
    return {
        "pos": pts.astype(np.float32), "ref": signed.astype(np.float32),
        "normal": normals.astype(np.float32), "proximity": proximity.astype(np.float32),
        "inside": info["inside"].astype(np.int8), "classification": cls,
        "region": region_id.astype(np.int32), "curvature": curv.astype(np.float32),
        "thickness": thick_clean.astype(np.float32),
        "weight": importance, "strategy": strat, "confidence": info["confidence"].astype(np.float32),
        "root_half": np.float32(root_half), "sample_count": np.int32(N),
        "solid_weight_fraction": np.float32(float(np.sum(importance[(strat == 0) | (strat == 5)]) / max(float(np.sum(importance)), 1e-9))),
        "method": np.array("exact-triangle-closest+3ray-majority-parity+balanced-solid-surface+dihedral-curvature+bvh-thickness"),
        "sampling_version": np.int32(sampling_version),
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
