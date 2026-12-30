#!/usr/bin/env python3
"""Adaptive isotropic/anisotropic cell trees, oriented local bases, Morton pages
and deterministic binary serialization for multi-resolution SDF prototypes.

A spatial partition (octree or binary anisotropic kd-tree) addresses cells.
Leaf/subtree polynomials can be stored as full local models or as residuals
relative to transported parent predictions.  Cell bases may additionally be
oriented by a per-cell PCA frame while spatial addressing remains exact and
axis-aligned.  Serialized bytes, coefficient counts, traversal depth and
Morton-ordered page accesses are measured directly from these structures.
"""
from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import multiscale_basis as mb
import cross_scale_prediction as csp

BASIS_NAMES = ["constant", "quadratic", "cubic", "hermite", "chebyshev", "bernstein", "wendland", "linear"]
BASIS_TO_ID = {n: i for i, n in enumerate(BASIS_NAMES)}
ID_TO_BASIS = {i: n for i, n in enumerate(BASIS_NAMES)}
HEADER_SIZE = 52
NODE_RECORD_SIZE = 16
PAGE_DIR_ENTRY = 8
PAGE_CAPACITY = 64


def morton_code_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, bits: int = 10) -> np.ndarray:
    """Bit-interleave quantized non-negative coordinates into Morton codes."""
    def part1by2(v):
        v = v.astype(np.uint64) & np.uint64((1 << bits) - 1)
        v = (v | (v << np.uint64(16))) & np.uint64(0x030000FF)
        v = (v | (v << np.uint64(8))) & np.uint64(0x0300F00F)
        v = (v | (v << np.uint64(4))) & np.uint64(0x030C30C3)
        v = (v | (v << np.uint64(2))) & np.uint64(0x09249249)
        return v
    return (part1by2(x) << np.uint64(2)) | (part1by2(y) << np.uint64(1)) | part1by2(z)


@dataclass
class TreeNode:
    center: np.ndarray
    half: np.ndarray
    level: int
    is_leaf: bool = True
    basis: str = "quadratic"
    coeffs: Optional[np.ndarray] = None          # stored residual or full coeffs (decoded)
    effective: Optional[np.ndarray] = None       # cumulative poly in this node's local coords
    rotation: Optional[np.ndarray] = None        # 3x3 columns local->world (oriented basis)
    half_rot: Optional[np.ndarray] = None
    split_axis: int = -1
    split_value: float = 0.0
    children: List[int] = field(default_factory=list)
    dict_id: int = -1
    dict_scale: float = 1.0
    mask: int = 0
    stored_nonzero: int = 0
    quant: str = "fp16"
    scale: float = 0.0
    stored_bytes_override: Optional[int] = None
    cert_bound: float = 0.0
    lod_effective: Optional[np.ndarray] = None

    @property
    def dim(self) -> int:
        return mb.basis_dim(self.basis)

    @property
    def frame_half(self) -> np.ndarray:
        return self.half_rot if self.rotation is not None else self.half


class TreeModel:
    def __init__(self, domain_min: np.ndarray, domain_max: np.ndarray,
                 predictive: bool = False, partition: str = "kd",
                 base_primitives: Optional[List[dict]] = None,
                 dictionary: Optional[List[np.ndarray]] = None):
        self.domain_min = np.asarray(domain_min, dtype=np.float64)
        self.domain_max = np.asarray(domain_max, dtype=np.float64)
        self.root_center = 0.5 * (self.domain_min + self.domain_max)
        self.root_half = 0.5 * (self.domain_max - self.domain_min)
        self.nodes: List[TreeNode] = []
        self.predictive = bool(predictive)
        self.partition = partition
        self.dictionary: List[np.ndarray] = list(dictionary or [])
        self.dictionary_bases: List[str] = ["quadratic"] * len(self.dictionary)
        self.base_primitives: List[dict] = list(base_primitives or [])
        self.pages: List[int] = []
        self.page_count = 0
        self._page_of_node: Dict[int, int] = {}
        self.blend_margin = 0.22  # overlapping smooth partition-of-unity margin

    # ------------------------------------------------------------------ construction
    def add_root(self, basis: str = "quadratic", coeffs: Optional[np.ndarray] = None,
                 rotation: Optional[np.ndarray] = None, half_rot: Optional[np.ndarray] = None) -> int:
        nd = TreeNode(self.root_center.copy(), self.root_half.copy(), 0, True, basis,
                      None if coeffs is None else np.asarray(coeffs, dtype=np.float64),
                      rotation=rotation, half_rot=half_rot)
        if nd.coeffs is not None:
            nd.effective = nd.coeffs.copy()
        self.nodes.append(nd)
        return 0

    def _node_record(self):
        return {
            "center": None, "half": None, "level": 0, "is_leaf": True,
            "basis": "quadratic", "coeffs": None, "effective": None,
            "rotation": None, "half_rot": None, "split_axis": -1,
            "split_value": 0.0, "children": [], "dict_id": -1,
            "dict_scale": 1.0, "mask": 0, "stored_nonzero": 0,
            "quant": "fp16", "scale": 0.0,
        }

    def _add_node(self, **kw) -> int:
        nd = TreeNode(**kw)
        self.nodes.append(nd)
        return len(self.nodes) - 1

    def split_kd(self, node_idx: int, axis: int, child_basis: Optional[Tuple[str, str]] = None) -> Tuple[int, int]:
        nd = self.nodes[node_idx]
        if not nd.is_leaf:
            raise ValueError("node already split")
        c = nd.center.copy(); h = nd.half.copy()
        nd.is_leaf = False
        nd.split_axis = int(axis)
        nd.split_value = float(c[axis])
        nd.children = []
        children = []
        for side in (-1, 1):
            cc = c.copy(); ch = h.copy()
            ch[axis] = h[axis] * 0.5
            cc[axis] = c[axis] + side * ch[axis]
            b = child_basis[side == 1] if child_basis is not None else nd.basis
            ci = self._add_node(center=cc, half=ch, level=nd.level + 1, is_leaf=True,
                                basis=b, coeffs=None, effective=None)
            nd.children.append(ci)
            children.append(ci)
        return tuple(children)

    def split_octree(self, node_idx: int, child_basis: str = "quadratic") -> List[int]:
        nd = self.nodes[node_idx]
        if not nd.is_leaf:
            raise ValueError("node already split")
        nd.is_leaf = False
        nd.split_axis = -1
        nd.children = []
        children = []
        for octant in range(8):
            cc = nd.center.copy()
            ch = nd.half * 0.5
            for ax in range(3):
                bit = (octant >> ax) & 1
                cc[ax] = nd.center[ax] + (-0.25 if bit == 0 else 0.25) * nd.half[ax] * 2.0
            ci = self._add_node(center=cc, half=ch, level=nd.level + 1, is_leaf=True,
                                basis=child_basis, coeffs=None, effective=None)
            nd.children.append(ci)
            children.append(ci)
        return children

    # ------------------------------------------------------------------ frames / evaluation
    def node_to_world(self, nd: TreeNode, U: np.ndarray) -> np.ndarray:
        U = np.asarray(U, dtype=np.float64).reshape(-1, 3)
        if nd.rotation is not None:
            hr = nd.half_rot if nd.half_rot is not None else nd.half
            return nd.center[None, :] + (U * hr[None, :]) @ nd.rotation.T
        return nd.center[None, :] + U * nd.half[None, :]

    def world_to_node(self, nd: TreeNode, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        q = P - nd.center[None, :]
        if nd.rotation is not None:
            hr = nd.half_rot if nd.half_rot is not None else nd.half
            local = q @ nd.rotation
            return local / hr[None, :]
        return q / nd.half[None, :]

    def _eval_node_poly(self, nd: TreeNode, P: np.ndarray, gradient: bool = False):
        U = self.world_to_node(nd, P)
        coef = nd.effective if nd.effective is not None else (nd.lod_effective if nd.lod_effective is not None else nd.coeffs)
        if coef is None:
            if gradient:
                return np.zeros(len(P)), np.zeros((len(P), 3))
            return np.zeros(len(P))
        val = mb.eval_basis(nd.basis, U, coef)
        if not gradient:
            return val
        gu = mb.eval_basis_grad_u(nd.basis, U, coef)
        hr = nd.half_rot if (nd.rotation is not None and nd.half_rot is not None) else nd.half
        gw = gu / hr[None, :]
        if nd.rotation is not None:
            gw = gw @ nd.rotation.T
        return val, gw

    def _find_nodes(self, P: np.ndarray, max_depth: Optional[int] = None):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        n = len(P)
        cur = np.zeros(n, dtype=np.int64)
        if n == 0:
            return cur, np.zeros(0, dtype=np.int64)
        visited = np.ones(n, dtype=np.int64)
        active = np.arange(n)
        # iterative descent over levels
        while len(active) > 0:
            next_active = []
            # group points by current node id
            order = np.argsort(cur[active], kind="stable")
            sorted_active = active[order]
            sorted_nodes = cur[sorted_active]
            uniq, starts = np.unique(sorted_nodes, return_index=True)
            ends = np.concatenate([starts[1:], [len(sorted_nodes)]])
            for u, s, e in zip(uniq, starts, ends):
                nd = self.nodes[int(u)]
                if nd.is_leaf or (max_depth is not None and nd.level >= max_depth):
                    continue
                idxs = sorted_active[s:e]
                pts = P[idxs]
                if len(nd.children) == 2:
                    ax = nd.split_axis
                    go_right = pts[:, ax] >= nd.split_value
                    child_ids = np.where(go_right, nd.children[1], nd.children[0])
                elif len(nd.children) == 8:
                    octant = ((pts[:, 0] >= nd.center[0]).astype(int)
                              | ((pts[:, 1] >= nd.center[1]).astype(int) << 1)
                              | ((pts[:, 2] >= nd.center[2]).astype(int) << 2))
                    child_ids = np.asarray(nd.children, dtype=np.int64)[octant]
                else:
                    continue
                cur[idxs] = child_ids
                visited[idxs] += 1
                next_active.append(idxs)
            if not next_active:
                break
            active = np.concatenate(next_active)
        return cur, visited

    def _active_nodes(self, max_depth: Optional[int] = None) -> List[int]:
        out = []
        for i, nd in enumerate(self.nodes):
            if max_depth is not None and nd.level > max_depth:
                continue
            if nd.is_leaf or (max_depth is not None and nd.level == max_depth):
                out.append(i)
        return out

    @staticmethod
    def _blend_weight_and_grad(q: np.ndarray, margin: float):
        """Smooth partition-of-unity weight over local normalised box coords.

        q has shape (N,3).  Weight is 1 inside the leaf box (|q_j|<=1), decays
        with C1 cubic smoothstep to 0 over [1, 1+margin], and is the product
        over axes.  Returns (weight, dweight/dx_local_q) where derivative is wrt
        q (chain to x by /half outside).
        """
        aq = np.abs(q)
        t = np.clip((1.0 + margin - aq) / max(margin, 1e-12), 0.0, 1.0)
        phi = np.where(aq <= 1.0, 1.0, t * t * (3.0 - 2.0 * t))
        # dphi/dq: smoothstep derivative wrt s times ds/dq
        s = np.clip((1.0 + margin - aq) / max(margin, 1e-12), 0.0, 1.0)
        dphi_dabs = np.where(aq <= 1.0, 0.0, np.where(aq < 1.0 + margin, -6.0 * s * (1.0 - s) / max(margin, 1e-12), 0.0))
        dphi_dq = dphi_dabs * np.sign(q)
        w = phi[:, 0] * phi[:, 1] * phi[:, 2]
        dw = np.zeros_like(q)
        dw[:, 0] = dphi_dq[:, 0] * phi[:, 1] * phi[:, 2]
        dw[:, 1] = phi[:, 0] * dphi_dq[:, 1] * phi[:, 2]
        dw[:, 2] = phi[:, 0] * phi[:, 1] * dphi_dq[:, 2]
        return w, dw

    def _eval_residual_blended(self, P: np.ndarray, gradient: bool = False,
                               max_depth: Optional[int] = None) -> Any:
        from typing import List as _List
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        n = len(P)
        if n == 0:
            if gradient:
                return np.zeros(0), np.zeros((0, 3))
            return np.zeros(0)
        active = self._active_nodes(max_depth)
        assigned, _ = self._find_nodes(P, max_depth=max_depth)
        num_v = np.zeros(n, dtype=np.float64)
        den = np.zeros(n, dtype=np.float64)
        num_g = np.zeros((n, 3), dtype=np.float64) if gradient else None
        den_g = np.zeros((n, 3), dtype=np.float64) if gradient else None
        margin = float(self.blend_margin)
        any_mask = np.zeros(n, dtype=bool)
        for nid in active:
            nd = self.nodes[int(nid)]
            q = (P - nd.center[None, :]) / np.maximum(nd.half[None, :], 1e-12)
            mask = np.all(np.abs(q) <= 1.0 + margin, axis=1)
            if not np.any(mask):
                continue
            qm = q[mask]
            w, dw_dq = self._blend_weight_and_grad(qm, margin)
            if gradient:
                val_i, grad_i = self._eval_node_poly(nd, P[mask], gradient=True)
            else:
                val_i = self._eval_node_poly(nd, P[mask], gradient=False)
            num_v[mask] += w * val_i
            den[mask] += w
            any_mask[mask] = True
            if gradient:
                # dweight/dx = dw_dq / half
                dw_dx = dw_dq / np.maximum(nd.half[None, :], 1e-12)
                num_g[mask] += w[:, None] * grad_i + val_i[:, None] * dw_dx
                den_g[mask] += dw_dx
        # fallback for any numerical gap: use assigned node directly with weight 1
        missing = ~any_mask | (np.abs(den) < 1e-15)
        if np.any(missing):
            for nid in np.unique(assigned[missing]):
                mm = missing & (assigned == nid)
                nd = self.nodes[int(nid)]
                if gradient:
                    val_i, grad_i = self._eval_node_poly(nd, P[mm], gradient=True)
                    num_g[mm] += grad_i
                else:
                    val_i = self._eval_node_poly(nd, P[mm], gradient=False)
                num_v[mm] += val_i
                den[mm] += 1.0
        if gradient:
            val = num_v / den
            # quotient rule gradient; den_g is derivative of denominator
            grad = (num_g - val[:, None] * den_g) / den[:, None]
            return val, grad
        return num_v / den

    def eval_residual(self, P: np.ndarray, gradient: bool = False,
                      max_depth: Optional[int] = None) -> Any:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        if len(P) == 0:
            if gradient:
                return np.zeros(0), np.zeros((0, 3))
            return np.zeros(0)
        if getattr(self, "blend_margin", 0.0) > 0.0:
            return self._eval_residual_blended(P, gradient=gradient, max_depth=max_depth)
        node_ids, _ = self._find_nodes(P, max_depth=max_depth)
        val = np.zeros(len(P), dtype=np.float64)
        grad = np.zeros((len(P), 3), dtype=np.float64) if gradient else None
        uniq = np.unique(node_ids)
        for nid in uniq:
            mask = node_ids == nid
            nd = self.nodes[int(nid)]
            if gradient:
                v, g = self._eval_node_poly(nd, P[mask], gradient=True)
                val[mask] = v
                grad[mask] = g
            else:
                val[mask] = self._eval_node_poly(nd, P[mask], gradient=False)
        if gradient:
            return val, grad
        return val

    def eval_base(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        if not self.base_primitives:
            return np.zeros(len(P), dtype=np.float64)
        return eval_base_primitives(P, self.base_primitives)

    def eval(self, P: np.ndarray, gradient: bool = False, max_depth: Optional[int] = None,
             stats: bool = False) -> Any:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        base_val = self.eval_base(P) if self.base_primitives else None
        if gradient:
            res_v, res_g = self.eval_residual(P, gradient=True, max_depth=max_depth)
            if self.base_primitives:
                val = res_v + self.eval_base(P)
                # base gradient by bounded central differences (ellipsoid-union)
                eps = 2e-4
                bg = np.zeros_like(P)
                for j in range(3):
                    d = np.zeros(3); d[j] = eps
                    bg[:, j] = (self.eval_base(P + d[None, :]) - self.eval_base(P - d[None, :])) / (2 * eps)
                res_g = res_g + bg
            else:
                val = res_v
        else:
            val = self.eval_residual(P, gradient=False, max_depth=max_depth)
            if base_val is not None:
                val = val + base_val
        if stats:
            st = self.eval_stats(P, max_depth=max_depth)
            if gradient:
                return val, res_g, st
            return val, st
        if gradient:
            return val, res_g
        return val

    def eval_field(self, P: np.ndarray) -> np.ndarray:
        return self.eval(P, gradient=False)

    def eval_field_grad(self, P: np.ndarray):
        return self.eval(P, gradient=True)

    def eval_stats(self, P: np.ndarray, max_depth: Optional[int] = None) -> Dict[str, Any]:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        n = len(P)
        if n == 0:
            return {"nodes_visited": 0.0, "traversal_depth": 0.0, "residual_evals": 0.0,
                    "coeff_accesses": 0.0, "page_touches": 0.0, "fallbacks": 0.0}
        node_ids, visited = self._find_nodes(P, max_depth=max_depth)
        self.assign_pages()
        depth = np.zeros(n)
        reval = np.zeros(n)
        caccess = np.zeros(n)
        ptouch = np.zeros(n)
        for i in range(n):
            cur = 0
            path_nodes = []
            while True:
                path_nodes.append(cur)
                nd = self.nodes[cur]
                if nd.is_leaf or (max_depth is not None and nd.level >= max_depth):
                    break
                # descend using already-found leaf/node target and point coords
                if len(nd.children) == 2:
                    go_right = P[i, nd.split_axis] >= nd.split_value
                    cur = nd.children[1] if go_right else nd.children[0]
                else:
                    octant = (int(P[i, 0] >= nd.center[0])
                              | (int(P[i, 1] >= nd.center[1]) << 1)
                              | (int(P[i, 2] >= nd.center[2]) << 2))
                    cur = nd.children[octant]
            depth[i] = len(path_nodes)
            reval[i] = sum(self.nodes[k].effective is not None or self.nodes[k].coeffs is not None for k in path_nodes)
            caccess[i] = sum((self.nodes[k].stored_nonzero if self.nodes[k].stored_nonzero > 0
                              else self.nodes[k].dim) for k in path_nodes)
            ptouch[i] = len({self._page_of_node.get(k, k // PAGE_CAPACITY) for k in path_nodes})
        return {
            "nodes_visited": float(np.mean(visited)),
            "traversal_depth": float(np.mean(depth)),
            "traversal_depth_max": int(np.max(depth)),
            "residual_evals": float(np.mean(reval)),
            "coeff_accesses": float(np.mean(caccess)),
            "page_touches": float(np.mean(ptouch)),
            "fallbacks": 0.0,
            "points": int(n),
        }

    # ------------------------------------------------------------------ prediction / quantization
    def parent_pred_for_node(self, child_idx: int) -> np.ndarray:
        nd = self.nodes[child_idx]
        parent_idx = None
        for i, p in enumerate(self.nodes):
            if child_idx in p.children:
                parent_idx = i
                break
        if parent_idx is None:
            return np.zeros(nd.dim)
        p = self.nodes[parent_idx]
        if getattr(self, "prediction_mode", "full") == "value":
            val = float(self._eval_node_poly(p, nd.center[None, :], gradient=False)[0])
            out = np.zeros(nd.dim, dtype=np.float64)
            if nd.basis == "quadratic":
                out[0] = val
            else:
                # generic constant projection via local fit
                dim = csp.PROBE_GRID.get(nd.basis, 4)
                xs = np.linspace(-1.0, 1.0, dim)
                X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
                U = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
                out = mb.fit_basis(nd.basis, U, np.full(len(U), val), ridge=1e-12)
            return out
        return transport_node_coeffs(self, parent_idx, child_idx, p.effective, nd.basis)

    def recompute_effective(self):
        # nodes are created preorder: parent before child
        for i, nd in enumerate(self.nodes):
            if nd.dict_id >= 0 and self.dictionary:
                base_coeff = self.dictionary[nd.dict_id] * nd.dict_scale
                nd.coeffs = base_coeff.astype(np.float64)
            if nd.coeffs is None:
                nd.effective = None
                continue
            if not self.predictive or i == 0:
                nd.effective = nd.coeffs.copy()
            else:
                pred = self.parent_pred_for_node(i)
                if len(pred) != len(nd.coeffs):
                    # project prediction to node basis via transport already same dim
                    pred = np.resize(pred, len(nd.coeffs))
                nd.effective = pred + nd.coeffs

    def quantize_node(self, node_idx: int, mode: str = "fp16", sparse_threshold: float = 0.0) -> None:
        self.quantize_node_obj(self.nodes[node_idx], mode=mode, sparse_threshold=sparse_threshold)

    def quantize_node_obj(self, nd: TreeNode, mode: str = "fp16", sparse_threshold: float = 0.0) -> None:
        if nd.coeffs is None:
            nd.cert_bound = 0.0
            return
        original = np.asarray(nd.coeffs, dtype=np.float64).copy()
        c = original.copy()
        mask = 0
        if sparse_threshold > 0.0:
            nz = np.abs(c) > sparse_threshold
            if len(c) > 0 and not nz[0]:
                nz[0] = abs(c[0]) > 0.0
            mask = int(sum((1 << j) for j in range(len(c)) if nz[j]))
            c = np.where(nz, c, 0.0)
        if mode == "int16":
            dec, scale = mb.quantize_int16(c)
            nd.scale = float(scale)
        elif mode == "int8":
            dec, scale = mb.quantize_int8(c)
            nd.scale = float(scale)
        else:
            dec = mb.quantize_fp16(c)
            nd.scale = 0.0
        # Conservative bound on stored-vs-unquantized polynomial coefficient
        # difference for |u_i|<=1 (each monomial/Chebyshev/Bernstein basis term
        # bounded by 1).  Does NOT bound reference-fit error.
        bound = float(np.sum(np.abs(dec - original)))
        if mode == "int16" and nd.scale > 0:
            bound += float(len(dec) * nd.scale / 32767.0)
        elif mode == "int8" and nd.scale > 0:
            bound += float(len(dec) * nd.scale / 254.0)
        nd.cert_bound = bound
        nd.coeffs = dec
        nd.mask = mask
        nd.stored_nonzero = int(np.count_nonzero(dec))
        nd.quant = mode

    def apply_leaf_dictionary(self, max_entries: int = 8, tol: float = 0.15) -> Dict[str, Any]:
        """Greedy exact-scale template dictionary for leaf residuals (any basis)."""
        groups: Dict[str, List[int]] = {}
        for i, n in enumerate(self.nodes):
            if n.is_leaf and n.coeffs is not None and n.quant != "int8" and n.basis in ("linear", "quadratic", "cubic", "hermite", "chebyshev"):
                groups.setdefault(n.basis, []).append(i)
        original_total = sum(len(self.nodes[i].coeffs) * 2 for ids in groups.values() for i in ids)
        stats = {"entries": 0, "replaced_leaves": 0, "original_coeff_bytes": int(original_total),
                 "new_coeff_bytes": int(original_total), "bytes_saved": 0, "per_basis": {}}
        if not groups:
            return stats
        dict_arrays: List[np.ndarray] = []
        dict_bases: List[str] = []
        total_after = 0
        for basis, ids in groups.items():
            dim = mb.basis_dim(basis)
            # include all leaves (including any int8? only non-int8 by group filter)
            templates: List[np.ndarray] = []
            local_entries = 0
            assignments: Dict[int, tuple] = {}
            for i in ids:
                c = self.nodes[i].coeffs
                norm = float(np.linalg.norm(c))
                if norm < 1e-9:
                    total_after += dim * 2
                    continue
                best = None
                for ti, tmpl in enumerate(templates):
                    denom = float(np.dot(tmpl, tmpl))
                    if denom < 1e-12:
                        continue
                    scale = float(np.dot(c, tmpl) / denom)
                    err = float(np.linalg.norm(c - scale * tmpl) / max(norm, 1e-12))
                    if err < tol and (best is None or err < best[1]):
                        best = (ti, err, scale)
                if best is None and local_entries < max_entries:
                    templates.append(c.copy())
                    local_entries += 1
                elif best is not None:
                    ti, err, scale = best
                    if abs(scale) >= 1e-6:
                        assignments[i] = (ti, scale)
            # tentative bytes for this basis: dense for unreplaced + refs + templates
            n_replaced = len(assignments)
            entry_bytes = sum(1 + dim * 2 for _ in templates)
            after = (len(ids) - n_replaced) * dim * 2 + n_replaced * 2 + entry_bytes
            before = len(ids) * dim * 2
            if n_replaced == 0 or after >= before:
                total_after += before
                continue
            base_id = len(dict_arrays)
            dict_arrays.extend([mb.quantize_fp16(t).astype(np.float64) for t in templates])
            dict_bases.extend([basis] * len(templates))
            for i in ids:
                if i in assignments:
                    ti, scale = assignments[i]
                    self.nodes[i].dict_id = base_id + ti
                    self.nodes[i].dict_scale = float(scale)
                    self.nodes[i].scale = float(scale)
                    self.nodes[i].mask = 0
                    self.nodes[i].stored_nonzero = 2
            total_after += after
            stats["per_basis"][basis] = {
                "leaves": len(ids), "replaced": int(n_replaced),
                "entries": len(templates), "bytes_before": int(before), "bytes_after": int(after),
            }
        if not dict_arrays:
            self.dictionary = []
            self.dictionary_bases = []
            return stats
        self.dictionary = dict_arrays
        self.dictionary_bases = dict_bases
        stats["entries"] = len(dict_arrays)
        stats["replaced_leaves"] = int(sum(1 for n in self.nodes if n.is_leaf and n.dict_id >= 0))
        stats["new_coeff_bytes"] = int(total_after)
        stats["bytes_saved"] = int(original_total - total_after)
        self.recompute_effective()
        return stats

    def estimate_node_bytes(self, node: TreeNode) -> int:
        b = NODE_RECORD_SIZE
        if node.rotation is not None:
            b += 48  # 9 float32 rotation + 3 float32 rotated half extents
        if node.coeffs is not None:
            if node.is_leaf and node.dict_id >= 0:
                b += 2  # dictionary id in body
            else:
                if node.mask:
                    b += 4  # uint32 mask in coefficient pool
                    arr = np.asarray(node.coeffs)
                    keep = [(int(node.mask) >> j) & 1 for j in range(len(arr))]
                    b += int(sum(keep)) * (1 if node.quant == "int8" else 2)
                else:
                    b += len(node.coeffs) * (1 if node.quant == "int8" else 2)
        return b

    def stored_bytes(self, max_depth: Optional[int] = None, include_base: bool = True,
                     include_dictionary: bool = True) -> int:
        total = HEADER_SIZE + 6 + 4  # header + base/dict length prefixes + CRC
        if include_base and self.base_primitives:
            total += len(pack_base_primitives(self.base_primitives))
        if include_dictionary and self.dictionary:
            for b, arr in zip(self.dictionary_bases, self.dictionary):
                total += 1 + 2 * len(arr)
        n_pages = max(1, (len(self.nodes) + PAGE_CAPACITY - 1) // PAGE_CAPACITY)
        total += n_pages * PAGE_DIR_ENTRY
        for nd in self.nodes:
            if max_depth is not None and nd.level > max_depth:
                continue
            total += self.estimate_node_bytes(nd)
        return int(total)

    def node_counts(self, max_depth: Optional[int] = None) -> Dict[str, int]:
        nodes = [n for n in self.nodes if max_depth is None or n.level <= max_depth]
        return {
            "nodes": len(nodes),
            "leaves": sum(1 for n in nodes if n.is_leaf),
            "internal": sum(1 for n in nodes if not n.is_leaf),
            "max_depth": max((n.level for n in nodes), default=0),
            "coefficients": sum(len(n.coeffs) for n in nodes if n.coeffs is not None),
            "nonzero_coefficients": sum(int(np.count_nonzero(n.coeffs)) for n in nodes if n.coeffs is not None),
            "dictionary_entries": len(self.dictionary),
        }

    # ------------------------------------------------------------------ Morton pages
    def assign_pages(self, bits: int = 10) -> Dict[str, Any]:
        if not self.nodes:
            self.pages = []
            self.page_count = 0
            self._page_of_node = {}
            return {"pages": 0, "capacity": PAGE_CAPACITY}
        centers = np.stack([n.center for n in self.nodes])
        t = (centers - self.domain_min[None, :]) / np.maximum(self.domain_max - self.domain_min, 1e-12)
        q = np.clip((t * ((1 << bits) - 1)).round().astype(np.int64), 0, (1 << bits) - 1)
        codes = morton_code_3d(q[:, 0], q[:, 1], q[:, 2], bits=bits)
        order = np.argsort(codes, kind="stable")
        page_of = np.zeros(len(self.nodes), dtype=np.int64)
        pages_sorted = []
        for rank, ni in enumerate(order):
            pid = rank // PAGE_CAPACITY
            page_of[ni] = pid
            pages_sorted.append(int(pid))
        # reorder node list by Morton order? keep original indices; page id maps
        self.page_count = int(page_of.max()) + 1
        self.pages = pages_sorted
        self._page_of_node = {int(i): int(page_of[i]) for i in range(len(self.nodes))}
        return {
            "pages": self.page_count,
            "capacity": PAGE_CAPACITY,
            "morton_order_nodes": int(len(self.nodes)),
            "page_directory_bytes": self.page_count * PAGE_DIR_ENTRY,
        }


# ---------------------------------------------------------------------------
# Frame-aware coefficient transport and oriented basis helpers
# ---------------------------------------------------------------------------

def transport_node_coeffs(tree: TreeModel, parent_idx: int, child_idx: int,
                          parent_effective: Optional[np.ndarray], child_basis: Optional[str] = None) -> np.ndarray:
    p = tree.nodes[parent_idx]
    c = tree.nodes[child_idx]
    pb = p.basis
    cb = child_basis or c.basis
    pe = parent_effective if parent_effective is not None else p.effective
    if pe is None:
        return np.zeros(mb.basis_dim(cb))
    dim = csp.PROBE_GRID.get(cb, 4)
    xs = np.linspace(-1.0, 1.0, dim)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    Uc = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    Pw = tree.node_to_world(c, Uc)
    Up = tree.world_to_node(p, Pw)
    y = mb.eval_basis(pb, Up, pe)
    if cb == "constant":
        return np.array([float(np.mean(y))])
    return mb.fit_basis(cb, Uc, y, ridge=1e-12)


def oriented_frame_from_points(P_local_box: np.ndarray, center: np.ndarray, half: np.ndarray):
    """Deterministic PCA orientation for a local basis inside an AABB cell."""
    if len(P_local_box) < 6:
        return None, None
    X = P_local_box - center[None, :]
    cov = (X.T @ X) / max(len(X), 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    R = vecs[:, order]
    # deterministic sign: largest absolute component of each column positive
    for j in range(3):
        k = int(np.argmax(np.abs(R[:, j])))
        if R[k, j] < 0:
            R[:, j] = -R[:, j]
    proj = X @ R
    hr = np.maximum(np.max(np.abs(proj), axis=0) * 1.02, 0.04 * half.max())
    return R, hr


def node_world_box(node: TreeNode):
    return node.center - node.half, node.center + node.half


# ---------------------------------------------------------------------------
# Structural base primitives (ellipsoid unions) + serialization helpers
# ---------------------------------------------------------------------------

def eval_base_primitives(P: np.ndarray, prims: Sequence[dict]) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    if not prims:
        return np.zeros(len(P), dtype=np.float64)
    f = None
    for pr in prims:
        c = np.asarray(pr["center"], dtype=np.float64)
        r = np.asarray(pr["radii"], dtype=np.float64)
        q = P - c[None, :]
        if pr.get("quat") is not None:
            R = quat_to_matrix_local(pr["quat"])
            q = q @ R
        k0 = np.sqrt(np.sum((q / r[None, :]) ** 2, axis=1))
        k1 = np.sqrt(np.sum((q / (r[None, :] ** 2)) ** 2, axis=1))
        g = k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)
        f = g if f is None else np.minimum(f, g)
    return f


def quat_to_matrix_local(q):
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-15:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def pack_base_primitives(prims: Sequence[dict]) -> bytes:
    if not prims:
        return b""
    out = bytearray()
    out += struct.pack("<H", len(prims))
    for pr in prims:
        c = pr["center"]; r = pr["radii"]; q = pr.get("quat") or (0.0, 0.0, 0.0, 1.0)
        out += struct.pack("<10f", float(c[0]), float(c[1]), float(c[2]),
                           float(r[0]), float(r[1]), float(r[2]),
                           float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return bytes(out)


def unpack_base_primitives(buf: bytes, off: int = 0):
    if not buf:
        return [], off
    n = struct.unpack_from("<H", buf, off)[0]
    off += 2
    prims = []
    for _ in range(n):
        vals = struct.unpack_from("<10f", buf, off)
        off += 40
        prims.append({"center": np.array(vals[:3]), "radii": np.array(vals[3:6]),
                      "quat": tuple(vals[6:10])})
    return prims, off


# ---------------------------------------------------------------------------
# Serialization for tree models (deterministic binary with CRC32)
# ---------------------------------------------------------------------------

def pack_tree(tree: TreeModel, include_base: bool = True) -> bytes:
    flags = 0
    if tree.predictive:
        flags |= 1
    if tree.dictionary:
        flags |= 2
    if include_base and tree.base_primitives:
        flags |= 4
    kind = 0 if tree.partition == "octree" else 1
    body = bytearray()
    base_bytes = pack_base_primitives(tree.base_primitives) if include_base and tree.base_primitives else b""
    dict_bytes = bytearray()
    for di, tmpl in enumerate(tree.dictionary):
        bname = tree.dictionary_bases[di] if di < len(tree.dictionary_bases) else "quadratic"
        dict_bytes += struct.pack("<B", BASIS_TO_ID.get(bname, 1))
        q = np.clip(np.asarray(tmpl, dtype=np.float16), -60000, 60000)
        dict_bytes += q.astype("<f2").tobytes()
    node_count = len(tree.nodes)
    header = struct.pack(
        "<4sBBHIIII6fI",
        b"MRF1", 1, flags, kind, node_count, len(tree.dictionary), 0, 0,
        float(tree.domain_min[0]), float(tree.domain_min[1]), float(tree.domain_min[2]),
        float(tree.domain_max[0]), float(tree.domain_max[1]), float(tree.domain_max[2]), 0,
    )
    body += struct.pack("<HH", len(base_bytes), 0) + base_bytes
    body += struct.pack("<H", len(dict_bytes)) + bytes(dict_bytes)
    n_pages = max(1, (len(tree.nodes) + PAGE_CAPACITY - 1) // PAGE_CAPACITY)
    for pid in range(n_pages):
        body += struct.pack("<II", pid * PAGE_CAPACITY, min(PAGE_CAPACITY, len(tree.nodes) - pid * PAGE_CAPACITY))
    for nd in tree.nodes:
        if not nd.is_leaf:
            left = nd.children[0] if nd.children else 0
            right = nd.children[1] if len(nd.children) == 2 else len(nd.children)
        else:
            left = 0
            right = nd.dict_id if nd.dict_id >= 0 else 0
        rec_flags = 1 if nd.is_leaf else 0
        if nd.dict_id >= 0 and nd.is_leaf:
            rec_flags |= 2
        if nd.mask:
            rec_flags |= 4
        if nd.quant == "int16":
            rec_flags |= 8
        elif nd.quant == "int8":
            rec_flags |= 64
        if nd.rotation is not None:
            rec_flags |= 16
        if nd.coeffs is not None:
            rec_flags |= 32
        scale_field = float(nd.scale if nd.quant in ("int16", "int8") else (nd.dict_scale if nd.dict_id >= 0 else 0.0))
        rec = struct.pack(
            "<BBBBHHIf",
            rec_flags, BASIS_TO_ID.get(nd.basis, 1), int(nd.split_axis) & 0xFF,
            int(nd.level) & 0xFF, int(left) & 0xFFFF, int(right) & 0xFFFF,
            int(nd.dict_id if (nd.is_leaf and nd.dict_id >= 0) else 0) & 0xFFFF,
            scale_field,
        )
        body += rec
        if nd.rotation is not None:
            body += np.asarray(nd.rotation, dtype="<f4").tobytes()
            body += np.asarray(nd.half_rot, dtype="<f4").tobytes()
        if nd.coeffs is not None:
            if nd.is_leaf and nd.dict_id >= 0:
                body += struct.pack("<H", int(nd.dict_id))
            else:
                if nd.mask:
                    body += struct.pack("<I", int(nd.mask))
                    arr = np.asarray(nd.coeffs, dtype=np.float64)
                    keep = np.array([(int(nd.mask) >> j) & 1 for j in range(len(arr))], dtype=bool)
                    arr = arr[keep]
                else:
                    arr = np.asarray(nd.coeffs, dtype=np.float64)
                if nd.quant == "int16" and nd.scale > 0:
                    q = np.clip(np.round(arr / nd.scale * 32767.0), -32768, 32767).astype("<i2")
                    body += q.tobytes()
                elif nd.quant == "int8" and nd.scale > 0:
                    q = np.clip(np.round(arr / nd.scale * 127.0), -128, 127).astype(np.int8)
                    body += q.tobytes()
                else:
                    body += arr.astype("<f2").tobytes()
    payload = header + bytes(body)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return payload + struct.pack("<I", crc)


def unpack_tree(payload: bytes) -> TreeModel:
    if len(payload) < HEADER_SIZE + 4:
        raise ValueError("payload too short")
    magic, ver, flags, kind, node_count, dict_count, _, _, x0, y0, z0, x1, y1, z1, _ = struct.unpack_from(
        "<4sBBHIIII6fI", payload, 0)
    if magic != b"MRF1" or ver != 1:
        raise ValueError("bad magic/version")
    stored_crc = struct.unpack_from("<I", payload, len(payload) - 4)[0]
    if zlib.crc32(payload[:-4]) & 0xFFFFFFFF != stored_crc:
        raise ValueError("CRC32 mismatch")
    off = HEADER_SIZE
    base_len, _ = struct.unpack_from("<HH", payload, off); off += 4
    base_bytes = payload[off:off + base_len]; off += base_len
    base_prims, _ = unpack_base_primitives(base_bytes) if base_len else ([], 0)
    dict_len = struct.unpack_from("<H", payload, off)[0]; off += 2
    dict_end = off + dict_len
    dictionary = []
    dictionary_bases = []
    while off < dict_end:
        bid = struct.unpack_from("<B", payload, off)[0]; off += 1
        bname = ID_TO_BASIS.get(bid, "quadratic")
        dim = mb.basis_dim(bname)
        vals = np.frombuffer(payload, dtype="<f2", count=dim, offset=off).astype(np.float64)
        off += 2 * dim
        dictionary.append(vals)
        dictionary_bases.append(bname)
    if off != dict_end:
        raise ValueError("malformed dictionary section")
    n_pages = max(1, (int(node_count) + PAGE_CAPACITY - 1) // PAGE_CAPACITY)
    off += n_pages * PAGE_DIR_ENTRY
    tree = TreeModel((x0, y0, z0), (x1, y1, z1), predictive=bool(flags & 1),
                     partition="octree" if kind == 0 else "kd",
                     base_primitives=base_prims, dictionary=dictionary)
    tree.dictionary_bases = dictionary_bases
    ptrs = []
    for i in range(node_count):
        rec_flags, bid, axis, level, left, right, aux, scale = struct.unpack_from("<BBBBHHIf", payload, off)
        off += NODE_RECORD_SIZE
        basis = ID_TO_BASIS.get(bid, "quadratic")
        dim = mb.basis_dim(basis)
        rotation = None; half_rot = None
        if rec_flags & 16:
            rotation = np.frombuffer(payload, dtype="<f4", count=9, offset=off).reshape(3, 3).astype(np.float64)
            off += 36
            half_rot = np.frombuffer(payload, dtype="<f4", count=3, offset=off).astype(np.float64)
            off += 12
        coeffs = None
        dict_id = -1
        mask = 0
        quant = "int8" if (rec_flags & 64) else ("int16" if (rec_flags & 8) else "fp16")
        if rec_flags & 2:
            dict_id = int(aux)
        if rec_flags & 32:
            if rec_flags & 2:
                did = struct.unpack_from("<H", payload, off)[0]; off += 2
                dict_id = int(did)
                if dict_id >= len(dictionary):
                    raise ValueError("dictionary index out of range")
                coeffs = dictionary[dict_id] * float(scale)
            elif rec_flags & 4:
                mask = int(struct.unpack_from("<I", payload, off)[0]); off += 4
                vals = []
                for j in range(dim):
                    if (mask >> j) & 1:
                        if rec_flags & 64:
                            vals.append(float(np.frombuffer(payload, dtype=np.int8, count=1, offset=off)[0]) / 127.0 * (scale if scale > 0 else 1.0)); off += 1
                        elif rec_flags & 8:
                            vals.append(struct.unpack_from("<h", payload, off)[0] / 32767.0 * (scale if scale > 0 else 1.0)); off += 2
                        else:
                            vals.append(float(np.frombuffer(payload, dtype="<f2", count=1, offset=off)[0])); off += 2
                    else:
                        vals.append(0.0)
                coeffs = np.asarray(vals, dtype=np.float64)
            elif rec_flags & 64:
                q = np.frombuffer(payload, dtype=np.int8, count=dim, offset=off).astype(np.float64)
                off += dim
                coeffs = q / 127.0 * (scale if scale > 0 else 1.0)
            elif rec_flags & 8:
                q = np.frombuffer(payload, dtype="<i2", count=dim, offset=off).astype(np.float64)
                off += 2 * dim
                coeffs = q / 32767.0 * (scale if scale > 0 else 1.0)
            else:
                coeffs = np.frombuffer(payload, dtype="<f2", count=dim, offset=off).astype(np.float64)
                off += 2 * dim
        nd = TreeNode(
            center=np.zeros(3), half=np.ones(3), level=level,
            is_leaf=bool(rec_flags & 1), basis=basis, coeffs=coeffs,
            rotation=rotation, half_rot=half_rot,
            split_axis=-1 if axis == 255 else int(axis),
            dict_id=dict_id, dict_scale=float(scale), mask=mask,
            stored_nonzero=int(np.count_nonzero(coeffs)) if coeffs is not None else 0,
            quant=quant, scale=float(scale),
        )
        tree.nodes.append(nd)
        ptrs.append((rec_flags, axis, left, right, aux))
    if off != len(payload) - 4:
        raise ValueError("trailing/truncated payload bytes")
    def assign_bounds(idx, center, half, level):
        nd = tree.nodes[idx]
        nd.center = np.asarray(center, dtype=np.float64).copy()
        nd.half = np.asarray(half, dtype=np.float64).copy()
        nd.level = level
        rec_flags, axis, left, right, aux = ptrs[idx]
        if rec_flags & 1:
            if not tree.predictive or idx == 0:
                nd.effective = nd.coeffs.copy() if nd.coeffs is not None else None
            else:
                nd.effective = None
            return
        if kind == 1:
            ax = int(axis)
            nd.split_axis = ax
            nd.split_value = float(center[ax])
            nd.children = [int(left), int(right)]
            for ci, side in zip(nd.children, (-1, 1)):
                cc = np.asarray(center).copy(); ch = np.asarray(half).copy()
                ch[ax] *= 0.5
                cc[ax] = center[ax] + side * ch[ax]
                assign_bounds(ci, cc, ch, level + 1)
        else:
            nd.children = [int(left) + j for j in range(8)]
            for octant, ci in enumerate(nd.children):
                cc = np.asarray(center).copy(); ch = np.asarray(half) * 0.5
                for ax in range(3):
                    bit = (octant >> ax) & 1
                    cc[ax] = center[ax] + (-0.25 if bit == 0 else 0.25) * half[ax] * 2.0
                assign_bounds(ci, cc, ch, level + 1)
    assign_bounds(0, tree.root_center, tree.root_half, 0)
    tree.recompute_effective()
    return tree

if __name__ == "__main__":
    # quick smoke test of Morton and tree creation
    t = TreeModel([-0.68] * 3, [0.68] * 3, predictive=True, partition="kd")
    t.add_root("quadratic", np.zeros(10))
    t.split_kd(0, 0)
    t.assign_pages()
    print("morton smoke pages", t.page_count)
