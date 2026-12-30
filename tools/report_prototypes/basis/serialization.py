#!/usr/bin/env python3
"""Asset construction, traversal, deterministic binary serialization and
quantization accounting for the Mathematical Basis Benchmark Laboratory.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from common import (
    U_GRID5, Partition, PartitionNode, QUANT_MODES, QUANT_MODE_ID, QUANT_ID_MODE,
    decode_quantized, encode_quantized, json_safe,
)
from models import (
    ChebyshevModel, BernsteinModel, ConstantModel, HermiteSharedModel,
    HermiteTricubicModel, LegendreModel, LinearModel, LocalModel, MODEL_CLASSES,
    METHOD_ID_NUM, METHOD_NUM_ID, METHOD_ORDER, QuadraticModel, TensorTrainModel,
    WendlandRBFModel, corner32_from_values, fit_model, make_empty_model,
)

ASSET_MAGIC = b"BSLB"
ASSET_VERSION = 1


@dataclass
class SerializedAssetStats:
    total_bytes: int
    metadata_bytes: int
    coefficient_payload_bytes: int
    shared_dictionary_bytes: int
    node_count: int
    model_count: int
    coefficient_count: int
    nonzero_count: int
    dictionary_scalar_count: int


class Asset:
    """A flat-leaf or hierarchical additive local-model asset."""

    def __init__(self, nodes: List[PartitionNode], models: Dict[int, LocalModel],
                 method: str, role: str, quant_mode: str = "fp32",
                 shared_pool: Optional[np.ndarray] = None,
                 pool_indices: Optional[np.ndarray] = None,
                 dictionary: Optional[bytes] = None):
        self.method = method
        self.role = role
        self.quant_mode = quant_mode
        self.nodes_list = nodes
        n = len(nodes)
        self.n = n
        self.parent = np.array([nd.parent for nd in nodes], dtype=np.int32)
        self.depth = np.array([nd.depth for nd in nodes], dtype=np.int32)
        self.is_leaf = np.array([nd.is_leaf for nd in nodes], dtype=bool)
        self.center = np.array([nd.center for nd in nodes], dtype=np.float64)
        self.half = np.array([nd.half for nd in nodes], dtype=np.float64)
        self.models: Dict[int, LocalModel] = dict(models)
        self.shared_pool = None if shared_pool is None else np.asarray(shared_pool, dtype=np.float64).copy()
        self.pool_indices = None if pool_indices is None else np.asarray(pool_indices, dtype=np.int32).copy()
        self.dictionary = dictionary
        # children_by_octant[node][code]
        self.children_oct = np.full((n, 8), -1, dtype=np.int32)
        for i in range(n):
            p = self.parent[i]
            if p >= 0:
                rel = self.center[i] - self.center[p]
                code = int(rel[0] >= 0) | (int(rel[1] >= 0) << 1) | (int(rel[2] >= 0) << 2)
                self.children_oct[p, code] = i

    def evaluate(self, points: np.ndarray, cutoff_depth: Optional[int] = None,
                 need_gradient: bool = False, return_leaf: bool = False):
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("points must have shape (N,3)")
        if not np.all(np.isfinite(pts)):
            raise ValueError("points contain non-finite values")
        N = pts.shape[0]
        values = np.zeros(N, dtype=np.float64)
        grads = np.zeros((N, 3), dtype=np.float64) if need_gradient else None
        leaf_ids = np.full(N, -1, dtype=np.int32) if return_leaf else None

        if self.role == "hierarchical" and cutoff_depth is not None and cutoff_depth < 0:
            if return_leaf:
                return values, grads, leaf_ids
            return (values, grads) if need_gradient else values

        def rec(nid: int, inds: np.ndarray):
            if inds.size == 0:
                return
            node = self.nodes_list[nid]
            model = self.models.get(nid)
            if model is not None:
                u = (pts[inds] - node.center[None, :]) / max(node.half, 1e-30)
                if need_gradient:
                    values[inds] += model.value(u)
                    grads[inds] += model.gradient(u) / max(node.half, 1e-30)
                else:
                    values[inds] += model.value(u)
            stop = bool(self.is_leaf[nid])
            if self.role == "hierarchical" and cutoff_depth is not None and int(self.depth[nid]) >= int(cutoff_depth):
                stop = True
            if stop:
                if return_leaf:
                    leaf_ids[inds] = nid
                return
            rel = pts[inds] - node.center[None, :]
            codes = ((rel[:, 0] >= 0.0).astype(np.int32)
                     | ((rel[:, 1] >= 0.0).astype(np.int32) << 1)
                     | ((rel[:, 2] >= 0.0).astype(np.int32) << 2))
            assigned = np.zeros(inds.size, dtype=bool)
            for code in range(8):
                child = int(self.children_oct[nid, code])
                if child < 0:
                    continue
                m = codes == code
                if np.any(m):
                    assigned |= m
                    rec(child, inds[m])
            if not np.all(assigned):
                # fallback: numerical boundary point assigned to last valid leaf below
                rem = inds[~assigned]
                # walk to a deterministic descendant leaf
                cur = nid
                while not self.is_leaf[cur]:
                    cand = [int(self.children_oct[cur, c]) for c in range(8) if self.children_oct[cur, c] >= 0]
                    if not cand:
                        break
                    cur = cand[0]
                if return_leaf:
                    leaf_ids[rem] = cur
                if self.roles_flat_or_hier_leaf_model_exists(cur):
                    pass

        rec(0, np.arange(N, dtype=np.int64))
        if return_leaf:
            return values, grads, leaf_ids
        return (values, grads) if need_gradient else values

    def roles_flat_or_hier_leaf_model_exists(self, nid: int) -> bool:
        return nid in self.models


def _lattice_values(field, node: PartitionNode) -> np.ndarray:
    world = node.center[None, :] + node.half * U_GRID5
    return field.value(world).astype(np.float64)


def _evaluate_inherited(partition: Partition, models: Dict[int, LocalModel],
                        node: PartitionNode, world: np.ndarray) -> np.ndarray:
    """Evaluate already-fitted ancestor models at world points."""
    out = np.zeros(world.shape[0], dtype=np.float64)
    if node.parent < 0:
        return out
    path = []
    cur = node.parent
    while cur >= 0:
        path.append(cur)
        cur = partition.nodes[cur].parent
    for aid in reversed(path):
        m = models.get(aid)
        if m is None:
            continue
        an = partition.nodes[aid]
        u = (world - an.center[None, :]) / max(an.half, 1e-30)
        out += m.value(u)
    return out


def _key_coord(c: np.ndarray) -> Tuple[int, int, int]:
    scale = 1_000_000_000
    return (int(round(c[0] * scale)), int(round(c[1] * scale)), int(round(c[2] * scale)))


def _build_hermite_shared_models(partition: Partition, models: Dict[int, LocalModel],
                                 nodes_to_fit: List[int], targets: Dict[int, np.ndarray],
                                 share_keys: Dict[int, Tuple]) -> Tuple[Dict[int, HermiteSharedModel], np.ndarray, np.ndarray]:
    """Fit Hermite shared-vertex models for a batch of cells with the same residual context.

    targets[nid] is the 125 residual values for node nid.  share_keys[nid] is a
    tuple identifying the residual field context; for flat it is None (absolute
    field), for hierarchical it is the parent node id.
    Returns models for nodes_to_fit, pool array (V,4), cell_indices (len(nodes_to_fit),8).
    """
    original_corner = {}
    corner_vertices = {}
    for nid in nodes_to_fit:
        vals = targets[nid]
        cd = corner32_from_values(vals)
        vals8 = cd[:8]
        grads8 = cd[8:].reshape(8, 3)
        node = partition.nodes[nid]
        corner_coords = node.center[None, :] + CORNER_SIGNS_FOR_ASSET * node.half
        context = share_keys.get(nid, None)
        keys = []
        for ci in range(8):
            key = (context, _key_coord(corner_coords[ci]))
            keys.append(key)
        original_corner[nid] = (vals8, grads8, keys)
    # collect unique keys in deterministic insertion order
    key_to_idx: Dict[Tuple, int] = {}
    key_list: List[Tuple] = []
    sums: List[np.ndarray] = []
    counts: List[int] = []
    for nid in nodes_to_fit:
        vals8, grads8, keys = original_corner[nid]
        for ci, key in enumerate(keys):
            if key not in key_to_idx:
                key_to_idx[key] = len(key_list)
                key_list.append(key)
                sums.append(np.zeros(4, dtype=np.float64))
                counts.append(0)
            idx = key_to_idx[key]
            sums[idx] += np.array([vals8[ci], grads8[ci, 0], grads8[ci, 1], grads8[ci, 2]])
            counts[idx] += 1
    pool = np.stack([sums[i] / float(counts[i]) for i in range(len(key_list))], axis=0)
    out_models: Dict[int, HermiteSharedModel] = {}
    cell_indices = np.zeros((len(nodes_to_fit), 8), dtype=np.int32)
    for row, nid in enumerate(nodes_to_fit):
        vals8, grads8, keys = original_corner[nid]
        idxs = [key_to_idx[k] for k in keys]
        cell_indices[row] = idxs
        cd = np.zeros(32, dtype=np.float64)
        for ci, vi in enumerate(idxs):
            rec = pool[vi]
            cd[ci] = rec[0]
            cd[8 + 3 * ci:8 + 3 * ci + 3] = rec[1:4]
        out_models[nid] = HermiteSharedModel.from_corner_data(cd)
    return out_models, pool, cell_indices


CORNER_SIGNS_FOR_ASSET = np.array(
    [(-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
     (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1)], dtype=np.float64)


def build_flat_asset(partition: Partition, field, method: str,
                     target: float = 0.0015) -> Asset:
    if method == "parent_quadratic":
        fit_method = "quadratic"
    else:
        fit_method = method
    leaves = partition.leaves()
    targets = {nid: _lattice_values(field, partition.nodes[nid]) for nid in leaves}
    models: Dict[int, LocalModel] = {}
    shared_pool = None
    pool_indices = None
    if fit_method == "hermite_shared":
        # all leaves share the absolute residual field context
        batch_models, shared_pool, leaf_pool_indices = _build_hermite_shared_models(
            partition, models, leaves, targets, {nid: None for nid in leaves})
        pool_indices = np.zeros((len(partition.nodes), 8), dtype=np.int32)
        for row, nid in enumerate(leaves):
            pool_indices[nid] = leaf_pool_indices[row]
        models.update(batch_models)
    else:
        for nid in leaves:
            models[nid] = fit_model(fit_method, U_GRID5, targets[nid], target=target)
    return Asset(partition.nodes, models, method, "flat", quant_mode="fp64",
                 shared_pool=shared_pool, pool_indices=pool_indices)


def build_hierarchical_asset(partition: Partition, field, method: str,
                             target: float = 0.0015) -> Asset:
    fit_method = "quadratic" if method == "parent_quadratic" else method
    # nodes are in topological order (parent id < child id)
    models: Dict[int, LocalModel] = {}
    shared_pool_all: List[np.ndarray] = []
    pool_indices_map: Dict[int, np.ndarray] = {}
    if fit_method == "hermite_shared":
        max_d = max(n.depth for n in partition.nodes)
        for depth in range(max_d + 1):
            level_nodes = [n.id for n in partition.nodes if n.depth == depth]
            if not level_nodes:
                continue
            targets = {}
            share_keys = {}
            for nid in level_nodes:
                node = partition.nodes[nid]
                world = node.center[None, :] + node.half * U_GRID5
                ref = field.value(world).astype(np.float64)
                inh = _evaluate_inherited(partition, models, node, world)
                targets[nid] = ref - inh
                share_keys[nid] = node.parent
            batch_models, pool, cidx = _build_hermite_shared_models(
                partition, models, level_nodes, targets, share_keys)
            # append this level's pool into a global pool; remap indices
            base = sum(p.shape[0] for p in shared_pool_all) if shared_pool_all else 0
            shared_pool_all.append(pool)
            for row, nid in enumerate(level_nodes):
                pool_indices_map[nid] = cidx[row] + base
                models[nid] = batch_models[nid]
        shared_pool = np.concatenate(shared_pool_all, axis=0) if shared_pool_all else np.zeros((0, 4))
        # build per-node cell index map aligned to node ids (only models exist all nodes for hier)
        pool_indices = np.zeros((len(partition.nodes), 8), dtype=np.int32)
        for nid, idxs in pool_indices_map.items():
            pool_indices[nid] = idxs
    else:
        for node in partition.nodes:
            world = node.center[None, :] + node.half * U_GRID5
            ref = field.value(world).astype(np.float64)
            inh = _evaluate_inherited(partition, models, node, world)
            residual = ref - inh
            models[node.id] = fit_model(fit_method, U_GRID5, residual, target=target)
        shared_pool = None
        pool_indices = None
    return Asset(partition.nodes, models, method, "hierarchical", quant_mode="fp64",
                 shared_pool=shared_pool, pool_indices=pool_indices)


# ---------------------------------------------------------------------------
# Serialization / deserialization
# ---------------------------------------------------------------------------
def _encode_standard_model(model: LocalModel, quant_mode: str, sparse_rel: float = 0.01):
    meta = model.meta_bytes()
    arrs = model.param_arrays()
    flat = np.concatenate([np.asarray(a, dtype=np.float64).reshape(-1) for a in arrs])
    q = encode_quantized(flat, quant_mode, sparse_rel=sparse_rel)
    return meta, q, arrs


def _split_flat_model(method: str, meta: bytes, flat_decoded: np.ndarray) -> LocalModel:
    m = make_empty_model(method, meta)
    shapes = m.param_shapes()
    out = []
    off = 0
    for sh in shapes:
        n = int(np.prod(sh))
        out.append(flat_decoded[off:off + n].reshape(sh))
        off += n
    if off != flat_decoded.size:
        raise ValueError("decoded parameter count does not match model shapes")
    m.set_param_arrays(out)
    return m


def export_asset(asset: Asset, quant_mode: str, sparse_rel: float = 0.01) -> Tuple[bytes, SerializedAssetStats, Dict[int, Tuple[float, float]]]:
    if quant_mode not in QUANT_MODES:
        raise ValueError(f"unknown quantization mode {quant_mode}")
    nodes = asset.nodes_list
    N = len(nodes)
    method = asset.method
    role_code = 0 if asset.role == "flat" else 1
    method_num = METHOD_ID_NUM[method]
    quant_id = QUANT_MODE_ID[quant_mode]
    model_ids = sorted(asset.models.keys())
    model_count = len(model_ids)
    quant_bounds: Dict[int, Tuple[float, float]] = {}
    coeff_payload_bytes = 0
    metadata_bytes = 0
    dictionary_bytes = 0
    dictionary_scalars = 0
    coefficient_count = 0
    nonzero_count = 0

    # Shared block
    shared_blob = b""
    pool_error = None
    if method == "hermite_shared" and asset.shared_pool is not None:
        pool = asset.shared_pool.reshape(-1, 4)
        pool_count = pool.shape[0]
        q = encode_quantized(pool.reshape(-1), quant_mode, sparse_rel=sparse_rel)
        pool_error = q["error_bound"].reshape(pool_count, 4)
        shared_blob = struct.pack("<I", pool_count) + q["bytes"]
        coeff_payload_bytes += len(q["bytes"])
        metadata_bytes += 4  # pool count
        coefficient_count += int(4 * pool_count)
        nonzero_count += int(np.sum(q["decoded"] != 0.0))
        dictionary_scalars += 0
    elif method == "wendland_rbf":
        centers = WendlandRBFModel.CENTERS.astype("<f8")
        shared_blob = struct.pack("<B", 1) + centers.tobytes()
        dictionary_bytes += len(shared_blob)
        dictionary_scalars += int(centers.size)

    payload_records = []
    for nid in model_ids:
        m = asset.models[nid]
        if method == "hermite_shared":
            # payload is 8 uint16 pool indices; metadata has no structural meta
            idx = asset.pool_indices[nid].astype(np.uint16)
            payload = idx.tobytes()
            meta = b""
            coefficient_count_cell = 0
            # quantization bounds from pool error and node half
            if pool_error is not None:
                err32 = np.zeros(32, dtype=np.float64)
                for ci, vi in enumerate(asset.pool_indices[nid]):
                    err32[ci] = pool_error[vi, 0]
                    err32[8 + 3 * ci:8 + 3 * ci + 3] = pool_error[vi, 1:4]
                vb, gb = m.quantization_grad_value_bounds([err32], float(asset.half[nid]))
                quant_bounds[nid] = (vb, gb)
            elif not asset.role or True:
                quant_bounds[nid] = (0.0, 0.0)
            rec_header = struct.pack("<IBH", int(nid), len(meta), len(payload))
            metadata_bytes += len(rec_header) + len(meta) + len(payload)
            payload_records.append(rec_header + meta + payload)
            continue
        meta, q, arrs = _encode_standard_model(m, quant_mode, sparse_rel=sparse_rel)
        payload = q["bytes"]
        coeff_payload_bytes += len(payload)
        coefficient_count += int(m.stored_param_count)
        nonzero_count += int(np.sum(q["decoded"] != 0.0))
        # split error bound by parameter shapes for conservative quantization bound
        errs = []
        off = 0
        for sh in m.param_shapes():
            cnt = int(np.prod(sh))
            errs.append(q["error_bound"][off:off + cnt].reshape(sh))
            off += cnt
        vb, gb = m.quantization_grad_value_bounds(errs, float(asset.half[nid]))
        quant_bounds[nid] = (float(vb), float(gb))
        rec_header = struct.pack("<IBH", int(nid), len(meta), len(payload))
        if len(payload) > 65535:
            raise ValueError("model payload too large for uint16 length")
        metadata_bytes += len(rec_header) + len(meta)
        payload_records.append(rec_header + meta + payload)

    node_records = bytearray()
    for nd in nodes:
        node_records += struct.pack("<iBBHffff", int(nd.parent), int(nd.depth),
                                    1 if nd.is_leaf else 0, 0,
                                    float(nd.center[0]), float(nd.center[1]),
                                    float(nd.center[2]), float(nd.half))
    header = struct.pack("<4sHHBBHIII", ASSET_MAGIC, ASSET_VERSION, method_num,
                         quant_id, role_code, 0, N, len(shared_blob), model_count)
    metadata_bytes += len(header) + len(node_records)
    blob = header + bytes(node_records) + shared_blob + b"".join(payload_records)
    # metadata includes coefficient scale/mask overhead embedded inside payload bytes;
    # we conservatively count all non-raw-quantized extra bytes as metadata in stats by
    # subtracting only raw quantized coefficient bytes computed conceptually.  For
    # transparency report exact actual total and payload-vs-other decomposition.
    total = len(blob)
    meta_total = total - coeff_payload_bytes
    stats = SerializedAssetStats(
        total_bytes=total, metadata_bytes=int(meta_total),
        coefficient_payload_bytes=int(coeff_payload_bytes),
        shared_dictionary_bytes=int(dictionary_bytes),
        node_count=N, model_count=model_count,
        coefficient_count=int(coefficient_count), nonzero_count=int(nonzero_count),
        dictionary_scalar_count=int(dictionary_scalars),
    )
    return blob, stats, quant_bounds


def import_asset(blob: bytes) -> Asset:
    if len(blob) < struct.calcsize("<4sHHBBHIII"):
        raise ValueError("truncated asset header")
    off = 0
    hdr = struct.unpack_from("<4sHHBBHIII", blob, off)
    off += struct.calcsize("<4sHHBBHIII")
    magic, version, method_num, quant_id, role_code, flags, N, shared_len, model_count = hdr
    if magic != ASSET_MAGIC:
        raise ValueError("bad asset magic")
    if version != ASSET_VERSION:
        raise ValueError("unsupported asset version")
    if method_num not in METHOD_NUM_ID:
        raise ValueError("unknown method id")
    if quant_id not in QUANT_ID_MODE:
        raise ValueError("unknown quantization mode")
    method = METHOD_NUM_ID[method_num]
    quant_mode = QUANT_ID_MODE[quant_id]
    role = "flat" if role_code == 0 else "hierarchical"
    nodes: List[PartitionNode] = []
    node_struct = struct.Struct("<iBBHffff")
    for i in range(N):
        if off + node_struct.size > len(blob):
            raise ValueError("truncated node record")
        parent, depth, is_leaf, _, cx, cy, cz, half = node_struct.unpack_from(blob, off)
        off += node_struct.size
        if half <= 0.0 or not all(math.isfinite(v) for v in (cx, cy, cz, half)):
            raise ValueError("invalid node geometry")
        if parent >= i or parent < -1:
            raise ValueError("invalid node parent")
        nd = PartitionNode(i, parent, int(depth), np.array([cx, cy, cz], dtype=np.float64), float(half))
        nd.is_leaf = bool(is_leaf)
        nodes.append(nd)
    # rebuild children lists
    for nd in nodes:
        if nd.parent >= 0:
            nodes[nd.parent].children.append(nd.id)
        else:
            nodes[nd.parent].is_leaf = False if False else nodes[nd.parent].is_leaf
    for i in range(N):
        if nodes[i].children:
            nodes[i].is_leaf = False
    if off + shared_len > len(blob):
        raise ValueError("truncated shared block")
    shared_blob = blob[off:off + shared_len]
    off += shared_len
    shared_pool = None
    pool_indices = np.zeros((N, 8), dtype=np.int32)
    dictionary = None
    pool_count = 0
    if method == "hermite_shared":
        if len(shared_blob) < 4:
            raise ValueError("truncated Hermite pool")
        pool_count = struct.unpack_from("<I", shared_blob, 0)[0]
        raw_pool = decode_quantized(shared_blob[4:], 4 * pool_count, quant_mode)
        shared_pool = raw_pool.reshape(pool_count, 4)
    elif method == "wendland_rbf":
        if len(shared_blob) < 1:
            raise ValueError("truncated RBF dictionary")
        tid = shared_blob[0]
        if tid != 1 or len(shared_blob) != 1 + 27 * 8:
            raise ValueError("invalid RBF dictionary")
        dictionary = shared_blob
    elif shared_len != 0:
        raise ValueError("unexpected shared block for this method")
    models: Dict[int, LocalModel] = {}
    for _ in range(model_count):
        if off + 7 > len(blob):
            raise ValueError("truncated model header")
        nid, meta_len, payload_len = struct.unpack_from("<IBH", blob, off)
        off += 7
        if nid < 0 or nid >= N:
            raise ValueError("invalid model node id")
        if off + meta_len + payload_len > len(blob):
            raise ValueError("truncated model payload")
        meta = blob[off:off + meta_len]
        off += meta_len
        payload = blob[off:off + payload_len]
        off += payload_len
        if method == "hermite_shared":
            if meta_len != 0 or payload_len != 16:
                raise ValueError("invalid Hermite shared model payload")
            idx = np.frombuffer(payload, dtype="<u2", count=8).astype(np.int32)
            if np.any(idx >= pool_count):
                raise ValueError("Hermite corner index out of range")
            if shared_pool is None:
                raise ValueError("missing Hermite shared pool")
            pool_indices[nid] = idx
            cd = np.zeros(32, dtype=np.float64)
            for ci, vi in enumerate(idx):
                rec = shared_pool[vi]
                cd[ci] = rec[0]
                cd[8 + 3 * ci:8 + 3 * ci + 3] = rec[1:4]
            models[nid] = HermiteSharedModel.from_corner_data(cd)
        else:
            m_empty = make_empty_model(method, meta)
            flat = decode_quantized(payload, m_empty.stored_param_count, quant_mode)
            models[nid] = _split_flat_model(method, meta, flat)
    if off != len(blob):
        raise ValueError("trailing bytes in asset blob")
    return Asset(nodes, models, method, role, quant_mode,
                 shared_pool=shared_pool, pool_indices=pool_indices, dictionary=dictionary)


def export_fitted_asset(asset: Asset, quant_mode: str, sparse_rel: float = 0.01):
    """Convenience wrapper used by tests/experiments."""
    blob, stats, quant_bounds = export_asset(asset, quant_mode, sparse_rel=sparse_rel)
    imp = import_asset(blob)
    return blob, imp, stats, quant_bounds
