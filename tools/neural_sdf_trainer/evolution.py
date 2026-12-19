"""NSGA-II evolutionary structural optimization, neural proposals, adaptive refinement and Pareto/LOD export."""
from __future__ import annotations
import copy
import json
import math
import os
import pickle
import shutil
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from .model import (
    SDFModel, ExprTree, NodeRecord, PrimitiveNode, DictRefNode, LocalPolyDictNode, PolyNode, OperatorNode,
    PRIM_NAMES, PRIM_IDS, OP_UNION, OP_INTERSECT, OP_SUBTRACT, OP_SMOOTH_UNION,
    OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT, OP_ADD, OP_DICT,
    NODE_FLAG_LEAF, NODE_FLAG_HAS_RESIDUAL, NODE_FLAG_NEAR_SURF,
    FOLD_MIRROR_X, FOLD_MIRROR_Y, FOLD_MIRROR_Z, FOLD_REPEAT_X, FOLD_REPEAT_Y, FOLD_REPEAT_Z,
    quat_from_matrix, quat_matrix, _quat_normalize, primitive_sdf_local, poly_eval_np, smin_poly, smax_poly,
)
from .neural import NumpyMLP, NeuralSDFField, PrimitiveTypeClassifier, train_neural_field
from .mesh import MeshData, TriangleBVH, generate_dataset, save_dataset, load_dataset


@dataclass
class TrainConfig:
    input_path: str = "rabbit.obj"
    output_dir: str = "models/rabbit_evolved"
    population: int = 12
    generations: int = 6
    seed: int = 42
    samples: int = 900
    validation_samples: int = 160
    epochs: int = 45
    hidden: int = 32
    device: str = "auto"
    max_depth: int = 4
    max_nodes: int = 320
    max_lods: int = 5
    max_tree_depth: int = 8
    max_primitives: int = 64
    max_dictionary: int = 64
    max_instructions: int = 512
    mutation_rate: float = 0.75
    crossover_rate: float = 0.65
    elitism: int = 2
    param_steps: int = 8
    error_target: float = 0.006
    time_limit: float = 45.0
    root_half: float = 0.62
    quant_bits: int = 16
    use_neural: bool = True
    use_dictionary: bool = True
    enable_dictionary_mutations: bool = True
    enable_refinement: bool = True
    adaptive_probe_budget: int = 10000
    refinement_per_generation: int = 0
    pareto_selection: str = "balanced"
    checkpoint_path: Optional[str] = None
    resume_checkpoint: Optional[str] = None
    compute_ablation: bool = True
    verbose: bool = True
    log_callback: Optional[Callable[[str], None]] = None
    status_callback: Optional[Callable[[dict], None]] = None
    pause_event: Any = None
    stop_event: Any = None
    status_dict: Any = None


@dataclass
class Individual:
    tree: ExprTree
    dicts: List[dict] = field(default_factory=list)
    nodes: List[NodeRecord] = field(default_factory=list)
    uid: int = 0
    generation: int = 0
    parents: Tuple[int, int] = (-1, -1)
    mutations: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    objectives_raw: np.ndarray = field(default_factory=lambda: np.zeros(9))
    objectives: np.ndarray = field(default_factory=lambda: np.zeros(9))
    rank: int = 0
    crowding: float = 0.0
    scalar_fitness: float = 1e9

    def root_node(self, root_half: float) -> NodeRecord:
        if self.nodes:
            self.nodes[0].tree = self.tree
            self.nodes[0].center = np.zeros(3)
            self.nodes[0].half = root_half
            self.nodes[0].parent = -1
            return self.nodes[0]
        nd = NodeRecord(center=np.zeros(3), half=root_half, parent=-1, first_child=-1, depth=0,
                        flags=NODE_FLAG_LEAF, kind=0, tree=self.tree, explanation=40, near_surface=True)
        self.nodes = [nd]
        return nd

    def to_model(self, cfg: TrainConfig) -> SDFModel:
        self.root_node(cfg.root_half)
        # Keep node error fields in sync with current tree for root, and ensure parent/child links.
        m = SDFModel()
        m.nodes = self.nodes
        m.dicts = self.dicts
        m.max_lods = max(1, min(int(cfg.max_lods), max(1, self.max_model_depth() + 1)))
        m.lod_depth = lod_depth_vector(m.max_lods, self.max_model_depth())
        m.blend_delta = 0.04
        m.quant_bits = int(cfg.quant_bits)
        m.root_half = float(cfg.root_half)
        m.root_min = np.array([-cfg.root_half] * 3, dtype=np.float64)
        m.root_max = np.array([cfg.root_half] * 3, dtype=np.float64)
        self.nodes[0].tree = self.tree
        return m

    def max_model_depth(self) -> int:
        return max((n.depth for n in self.nodes), default=0)

    def copy(self) -> "Individual":
        ind = Individual(tree=self.tree.copy(), dicts=[])
        for e in self.dicts:
            de = dict(e)
            de["tree"] = e["tree"].copy() if e.get("tree") is not None else None
            ind.dicts.append(de)
        ind.nodes = []
        for n in self.nodes:
            c = copy.copy(n)
            c.center = n.center.copy()
            c.tree = n.tree.copy() if n.tree is not None else None
            c.error_bounds = list(n.error_bounds); c.rms_bounds = list(n.rms_bounds)
            ind.nodes.append(c)
        ind.uid = self.uid; ind.generation = self.generation
        ind.parents = self.parents; ind.mutations = list(self.mutations)
        ind.metrics = copy.deepcopy(self.metrics)
        ind.objectives_raw = self.objectives_raw.copy(); ind.objectives = self.objectives.copy()
        ind.rank = self.rank; ind.crowding = self.crowding; ind.scalar_fitness = self.scalar_fitness
        return ind


def lod_depth_vector(max_lods: int, actual_depth: int) -> List[int]:
    max_lods = max(1, int(max_lods)); actual_depth = max(0, int(actual_depth))
    if max_lods > actual_depth + 1: max_lods = actual_depth + 1
    if max_lods <= 1: return [0]
    out = [0] * max_lods
    for l in range(1, max_lods):
        if l == max_lods - 1:
            d = actual_depth
        else:
            d = int(round(l * actual_depth / max(1, max_lods - 1)))
            max_allowed = actual_depth - (max_lods - 1 - l)
            d = max(out[l - 1] + 1, min(d, max(1, max_allowed)))
        out[l] = min(d, actual_depth)
    return out


# ---------------------------------------------------------------------------
# Primitive / expression utilities
# ---------------------------------------------------------------------------
def random_primitive(rng: np.random.Generator, center=None, scale_hint: float = 0.25, allow_all_types: bool = True) -> PrimitiveNode:
    typ = int(rng.integers(0, 9 if allow_all_types else 4))
    c = np.zeros(3) if center is None else np.asarray(center, dtype=np.float64) + rng.normal(0, 0.05, 3)
    s = scale_hint * float(rng.uniform(0.45, 1.45))
    shape = np.zeros(8)
    if typ == 0:
        shape[0] = s * float(rng.uniform(0.35, 0.8))
    elif typ == 1:
        shape[0:3] = s * rng.uniform(0.35, 0.8, 3)
    elif typ == 2:
        shape[0:3] = s * rng.uniform(0.3, 0.75, 3)
    elif typ == 3:
        shape[0:3] = s * rng.uniform(0.35, 0.8, 3); shape[3] = float(rng.uniform(0.05, 0.25)) * float(np.min(shape[0:3]))
    elif typ == 4:
        shape[0] = s * float(rng.uniform(0.25, 0.7)); shape[1] = s * float(rng.uniform(0.2, 0.5))
    elif typ == 5:
        shape[0] = s * float(rng.uniform(0.25, 0.7)); shape[1] = s * float(rng.uniform(0.2, 0.6))
    elif typ == 6:
        shape[0] = s * float(rng.uniform(0.25, 0.7)); shape[1] = s * float(rng.uniform(0.18, 0.5)); shape[2] = s * float(rng.uniform(0.1, 0.45))
    elif typ == 7:
        shape[0] = s * float(rng.uniform(0.35, 0.75)); shape[1] = s * float(rng.uniform(0.08, 0.25))
    else:
        shape[0] = float(rng.uniform(-0.1, 0.1))
    axis = rng.normal(0, 1, 3); axis /= max(np.linalg.norm(axis), 1e-9)
    ang = float(rng.uniform(-math.pi, math.pi)) if typ not in (0, 3) else 0.0
    half = ang * 0.5; sn = math.sin(half)
    quat = np.array([axis[0] * sn, axis[1] * sn, axis[2] * sn, math.cos(half)])
    return PrimitiveNode(typ, c, _quat_normalize(quat), np.ones(3), shape, 1.0, 0.0, 0, np.zeros(4))


def tree_depth(node) -> int:
    if isinstance(node, OperatorNode):
        return 1 + max(tree_depth(node.left), tree_depth(node.right))
    return 1


def iter_nodes(node, path=()):
    yield node, path
    if isinstance(node, OperatorNode):
        yield from iter_nodes(node.left, path + ("L",))
        yield from iter_nodes(node.right, path + ("R",))


def count_leaves(node):
    if isinstance(node, OperatorNode):
        return count_leaves(node.left) + count_leaves(node.right)
    return 1


def get_path(root, path):
    n = root
    for d in path:
        n = n.left if d == "L" else n.right
    return n


def replace_path(root, path, new_node):
    if not path:
        return new_node
    d = path[0]
    if d == "L":
        return OperatorNode(root.op, replace_path(root.left, path[1:], new_node), root.right, root.k)
    return OperatorNode(root.op, root.left, replace_path(root.right, path[1:], new_node), root.k)


def all_leaf_paths(root):
    out = []
    for n, p in iter_nodes(root):
        if not isinstance(n, OperatorNode):
            out.append((n, p))
    return out


def all_operator_paths(root):
    out = []
    for n, p in iter_nodes(root):
        if isinstance(n, OperatorNode):
            out.append((n, p))
    return out


def mirror_node(node, axis: int):
    """Mirror an expression across world axis plane (axis 0/1/2); supports negative signed scale."""
    if isinstance(node, OperatorNode):
        return OperatorNode(node.op, mirror_node(node.left, axis), mirror_node(node.right, axis), node.k)
    if isinstance(node, PolyNode):
        c = node.coeffs.copy()
        if axis == 0:
            c[1] *= -1; c[5] *= -1; c[6] *= -1
        elif axis == 1:
            c[2] *= -1; c[5] *= -1; c[8] *= -1
        else:
            c[3] *= -1; c[6] *= -1; c[8] *= -1
        return PolyNode(c)
    if isinstance(node, (PrimitiveNode, DictRefNode)):
        n = node.copy()
        n.center = n.center.copy(); n.center[axis] *= -1.0
        # reflect world->local linear part: R_inv @ M_axis = R_inv * diag(...).
        # Any orthogonal det -1 matrix can be written R' * D with D=diag(1,1,-1); apply here.
        R = quat_matrix(n.quat)  # world -> local rotation matrix
        # We use rotate_points(v,q)=R*v; so R is world->local rotation.
        M = np.eye(3); M[axis, axis] = -1.0
        O = R @ M
        D = np.diag([1.0, 1.0, -1.0])
        Rp = O @ D
        n.quat = quat_from_matrix(Rp)
        n.scale = n.scale.copy()
        n.scale[2] *= -1.0  # D flips local z axis of scale after decomposition
        # Check: for identity R, M flips axis; if axis!=2, O=M, Rp=M*D; scale[2] negated.
        # Better decomposition depends on axis; use direct representation by flipping local coordinate axis:
        # Simpler and exact: use a negative scale on the world-axis? For arbitrary rotation the above decomposition
        # is exact for R=identity; for non-identity it still represents an orthogonal*diag(signed uniform) mirror
        # if scale is isotropic. For nonuniform, recompute local axes exactly:
        # Build desired linear map A = diag(1/s) R M. We want R_new * diag(1/s_new). Since our primitive shape is
        # defined in local axes, choose R_new = R @ M @ D and s_new = s * diag(D); this is exact algebra:
        # R_new * diag(1/s_new) = R M D diag(D/s) = R M diag(1/s) ? Wait diag(D/s) = D diag(1/s) because D diagonal;
        # D * D = I, so R M D * D * diag(1/s) = R M diag(1/s). Yes exact.
        # Recompute accordingly from original R and scale:
        R_new = R @ M @ D
        n.quat = quat_from_matrix(R_new)
        n.scale = np.abs(node.scale) * np.array([1.0, 1.0, -1.0])
        # Center maps as c' = M c; already set. This is exact for all scales/rotations.
        n.fold_params = n.fold_params.copy()
        return n
    return node.copy()


def mirror_expr(tree: ExprTree, axis: int) -> ExprTree:
    return ExprTree(mirror_node(tree.root, axis))


# ---------------------------------------------------------------------------
# Neural-guided proposals
# ---------------------------------------------------------------------------
def _kmeans(points: np.ndarray, k: int, rng: np.random.Generator, iterations: int = 8):
    n = len(points)
    if n == 0: return np.zeros((0,), dtype=int)
    k = max(1, min(k, n))
    centers = [points[int(rng.integers(0, n))]]
    for _ in range(1, k):
        d2 = np.min(((points[:, None, :] - np.asarray(centers)[None, :, :]) ** 2).sum(axis=2), axis=1)
        if np.sum(d2) <= 1e-12:
            centers.append(points[int(rng.integers(0, n))])
        else:
            idx = int(rng.choice(n, p=d2 / np.sum(d2)))
            centers.append(points[idx])
    C = np.asarray(centers, dtype=np.float64)
    labels = np.zeros(n, dtype=int)
    for _ in range(iterations):
        d2 = ((points[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(d2, axis=1)
        for j in range(k):
            m = labels == j
            if np.any(m): C[j] = points[m].mean(axis=0)
    return labels, C


def _cluster_to_primitive(points: np.ndarray, typ: int, seed: int = 0) -> PrimitiveNode:
    center = points.mean(axis=0)
    q = points - center
    # PCA for oriented extents.
    if len(q) >= 3:
        cov = q.T @ q / max(len(q), 1)
        try:
            vals, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals)[::-1]
            vals = vals[order]; vecs = vecs[:, order]
            if np.linalg.det(vecs) < 0: vecs[:, 2] *= -1
        except Exception:
            vals = np.array([0.1, 0.1, 0.1]); vecs = np.eye(3)
        ext = np.sqrt(np.maximum(vals, 1e-6)) * 1.45 + 0.025
        # quaternion maps world->local: R_inv = vecs^T. quat_from_matrix expects rotation world->local.
        quat = quat_from_matrix(vecs.T)
    else:
        ext = np.array([0.08, 0.08, 0.08]); quat = np.array([0, 0, 0, 1.0])
    shape = np.zeros(8)
    ext = np.maximum(ext, 0.015)
    if typ == 0:
        shape[0] = float(np.mean(ext))
    elif typ in (1, 2, 3):
        shape[0:3] = ext
        if typ == 3: shape[3] = float(min(0.03, 0.25 * np.min(ext)))
    elif typ in (4, 5, 6):
        shape[0] = float(max(ext[1] * 0.7, 0.02))
        shape[1] = float(max(ext[0] * 0.65, 0.015))
        if typ == 6:
            shape[2] = float(max(ext[0] * 0.55, 0.012))
    elif typ == 7:
        shape[0] = float(max(ext[0] * 0.65, 0.03))
        shape[1] = float(max(min(ext[1], ext[2]) * 0.35, 0.01))
    else:
        # plane: use normal from smallest PCA axis if available
        n = vecs[:, 2] if 'vecs' in locals() else np.array([0, 1, 0])
        # rotate so local Y aligns with normal? shape plane y-p0; use quat mapping world->local where local Y = normal
        y = n / max(np.linalg.norm(n), 1e-8)
        up = np.array([1.0, 0.0, 0.0]) if abs(y[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        x = np.cross(y, up); x /= max(np.linalg.norm(x), 1e-8); z = np.cross(x, y)
        quat = quat_from_matrix(np.stack([x, y, z], axis=0))
        shape[0] = float(np.dot(center, y))
        center = center  # plane offset in local y; center kept for transform; shape[0]=0 with local point y=0 at center
        quat = quat_from_matrix(np.stack([x, y, z], axis=0))
    return PrimitiveNode(typ, center, _quat_normalize(quat), np.ones(3), shape, 1.0, 0.0, 0, np.zeros(4))


def build_neural_proposals(field: NeuralSDFField, rng: np.random.Generator, count: int = 4,
                           root_half: float = 0.62) -> List[ExprTree]:
    proposals = []
    if field is None:
        return proposals
    for k in range(1, min(count + 1, 5)):
        seeds = rng.uniform(-root_half * 0.8, root_half * 0.8, (64 + 24 * k, 3))
        proj, val = field.project_to_surface(seeds, steps=7, clamp_half=root_half * 0.95)
        # Keep points with low predicted residual after projection.
        keep = np.abs(val) < max(0.10, root_half * 0.15)
        if np.count_nonzero(keep) < max(16, 4 * k):
            keep = np.ones(len(proj), dtype=bool)
        pts = proj[keep]
        labels, centers = _kmeans(pts, k, rng)
        leaves = []
        for j in range(k):
            m = labels == j
            cluster_pts = pts[m] if np.any(m) else pts
            typ = int(rng.choice([0, 1, 2, 3, 4, 5, 6, 7]))
            if j == 0: typ = 1
            leaves.append(_cluster_to_primitive(cluster_pts, typ, seed=k * 10 + j))
        root = leaves[0]
        for leaf in leaves[1:]:
            root = OperatorNode(OP_SMOOTH_UNION if k > 1 else OP_UNION, root, leaf, 0.06)
        proposals.append(ExprTree(root))
    return proposals


def build_random_proposals(rng: np.random.Generator, samples: np.ndarray, count: int = 2) -> List[ExprTree]:
    out = []
    for _ in range(max(1, count)):
        if len(samples) and rng.random() < 0.7:
            c = samples[int(rng.integers(0, len(samples)))] + rng.normal(0, 0.15, 3)
        else:
            c = rng.uniform(-0.45, 0.45, 3)
        p1 = random_primitive(rng, c, rng.uniform(0.18, 0.38))
        if rng.random() < 0.4:
            c2 = rng.uniform(-0.45, 0.45, 3)
            p2 = random_primitive(rng, c2, rng.uniform(0.12, 0.30))
            out.append(ExprTree(OperatorNode(OP_SMOOTH_UNION, p1, p2, float(rng.uniform(0.02, 0.12)))))
        else:
            out.append(ExprTree(p1))
    return out


# ---------------------------------------------------------------------------
# Evaluation, normalization and NSGA-II
# ---------------------------------------------------------------------------
class ReferenceEvaluator:
    """Cached exact reference SDF callback for adaptive refinement probes."""
    def __init__(self, bvh: Optional[TriangleBVH], budget: int = 2000):
        self.bvh = bvh
        self.budget = int(budget)
        self.used = 0
        self.cache: Dict[Tuple[int, int, int], float] = {}
        self.failed = 0

    def remaining(self) -> int:
        return max(0, int(self.budget) - int(self.used))

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        if pts.ndim == 1: pts = pts.reshape(1, 3)
        out = np.full(len(pts), float("nan"), dtype=np.float64)
        query_pts = []
        keys = []
        for i, p in enumerate(pts):
            key = (int(round(p[0] * 100000)), int(round(p[1] * 100000)), int(round(p[2] * 100000)))
            if key in self.cache:
                out[i] = self.cache[key]
            else:
                keys.append((i, key)); query_pts.append(p)
        if query_pts:
            room = self.remaining()
            if self.bvh is None or room <= 0:
                self.failed += 1
                return out
            take = min(len(query_pts), room)
            if take < len(query_pts):
                self.failed += 1
            eval_pts = np.asarray(query_pts[:take])
            sd, _ = self.bvh.signed_distance(eval_pts)
            self.used += take
            for (i, key), v in zip(keys[:take], sd):
                self.cache[key] = float(v); out[i] = float(v)
        return out


def evaluate_metrics(model: SDFModel, dataset: dict, terms: int = 2, compute_normal: bool = False,
                     lod: int = -1) -> dict:
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    weight = np.asarray(dataset["weight"], dtype=np.float64)
    pred = model.evaluate(pos, lod=lod, terms=terms)
    finite = np.isfinite(pred)
    if not np.all(finite):
        pred = np.where(finite, pred, 1e3)
    err = pred - ref
    wsum = max(float(np.sum(weight)), 1e-9)
    sdf_rms = float(np.sqrt(np.sum(weight * err * err) / wsum))
    sdf_max = float(np.max(np.abs(err)))
    # Surface error: use surface/near-surface samples (proximity small) if available.
    prox = np.asarray(dataset.get("proximity", np.abs(ref)), dtype=np.float64)
    surf_mask = prox <= max(0.03, 0.06 * float(dataset.get("root_half", 0.62)))
    if np.count_nonzero(surf_mask) < 8:
        surf_mask = np.ones(len(ref), dtype=bool)
    s_err = err[surf_mask]
    surface_rms = float(np.sqrt(np.mean(s_err * s_err))) if len(s_err) else sdf_rms
    surface_max = float(np.max(np.abs(s_err))) if len(s_err) else sdf_max
    normal_deg = 0.0
    if compute_normal:
        normals = np.asarray(dataset.get("normal", np.zeros_like(pos)), dtype=np.float64)
        idx = np.where(surf_mask)[0]
        if len(idx) > 96:
            idx = idx[np.linspace(0, len(idx) - 1, 96).astype(int)]
        if len(idx) > 0:
            pp = pos[idx]; h = 2e-3
            g = np.zeros_like(pp)
            for ax in range(3):
                dp = np.zeros(3); dp[ax] = h
                g[:, ax] = (model.evaluate(pp + dp, lod=lod, terms=terms) - model.evaluate(pp - dp, lod=lod, terms=terms)) / (2 * h)
            gl = np.linalg.norm(g, axis=1, keepdims=True)
            gn = g / np.maximum(gl, 1e-8)
            nref = normals[idx]
            nref_l = np.linalg.norm(nref, axis=1, keepdims=True)
            nref = nref / np.maximum(nref_l, 1e-8)
            dots = np.clip(np.sum(gn * nref, axis=1), -1.0, 1.0)
            # flip sign if reference normal orientation differs? SDF gradient should align; use abs for robust normal error
            ang = np.degrees(np.arccos(np.clip(np.abs(dots), 0.0, 1.0)))
            normal_deg = float(np.mean(ang))
    return {"sdf_rms": sdf_rms, "sdf_max": sdf_max, "surface_rms": surface_rms, "surface_max": surface_max,
            "normal_mean_deg": normal_deg, "samples": int(len(pos))}


def model_stats(model: SDFModel) -> dict:
    prim = 0; dref = 0; instr = 0; params = 0
    def add_tree(tr: ExprTree, allow_dict=True):
        nonlocal prim, dref, instr, params
        st_ = tr.stats(allow_dict)
        prim += st_["primitives"]; dref += st_["dict_refs"]; instr += st_["instructions"]
        def walk(n):
            nonlocal params
            if isinstance(n, PrimitiveNode): params += 24; return
            if isinstance(n, DictRefNode): params += 16; return
            if isinstance(n, LocalPolyDictNode): return
            if isinstance(n, PolyNode): params += 10; return
            if isinstance(n, OperatorNode): walk(n.left); walk(n.right)
        walk(tr.root)
    dict_instr = 0; dict_params = 0
    for ent in model.dicts:
        tr = ent.get("tree")
        if tr is not None:
            st_ = tr.stats(False)
            dict_instr += st_["instructions"]
            prim += st_["primitives"]  # dictionary definitions count in primitive budget
            def walkp(n):
                nonlocal dict_params
                if isinstance(n, PrimitiveNode): dict_params += 24
                elif isinstance(n, DictRefNode): dict_params += 16
                elif isinstance(n, LocalPolyDictNode): pass
                elif isinstance(n, PolyNode): dict_params += 10
                elif isinstance(n, OperatorNode): walkp(n.left); walkp(n.right)
            walkp(tr.root)
    for ni, nd in enumerate(model.nodes):
        if nd.kind == 1 or nd.tree is None: continue
        if ni == 0: add_tree(nd.tree, True)
        else:
            # local corrections
            st_ = nd.tree.stats(True)
            prim += st_["primitives"]; dref += st_["dict_refs"]; instr += st_["instructions"]
            def walkn(n):
                nonlocal params
                if isinstance(n, PrimitiveNode): params += 24
                elif isinstance(n, DictRefNode): params += 16
                elif isinstance(n, LocalPolyDictNode): pass
                elif isinstance(n, PolyNode): params += 10
                elif isinstance(n, OperatorNode): walkn(n.left); walkn(n.right)
            walkn(nd.tree.root)
    D = len(model.dicts)
    total_instr = instr + dict_instr
    # Estimate FLDD bytes matching runtime layout header + descriptors + instructions + dict table + pool.
    param_bytes = params * (2 if int(model.quant_bits) != 32 else 4)
    est_fldd = 16 * 4 + len(model.nodes) * 12 * 4 + total_instr * 16 + D * 8 * 4 + ((dict_params + params) * (2 if int(model.quant_bits) != 32 else 4))
    est_octree = len(model.nodes) * 52 + len(model.nodes) * max(1, model.max_lods) * 6
    # Runtime evaluation cost is per-query active path, not the sum over all stored nodes.
    leaf_path_instr = []; leaf_path_prim = []; leaf_path_dref = []
    for i, nd in enumerate(model.nodes):
        if nd.first_child >= 0:
            continue
        pi = 0; pr = 0; dr = 0
        path = model._ancestor_path(i)
        for k in path:
            an = model.nodes[k]
            if an.kind == 1 or an.tree is None:
                continue
            st = an.tree.stats(True)
            pi += st["instructions"]; pr += st["primitives"]; dr += st["dict_refs"]
        leaf_path_instr.append(pi); leaf_path_prim.append(pr); leaf_path_dref.append(dr)
    if not leaf_path_instr:
        leaf_path_instr = [0]; leaf_path_prim = [0]; leaf_path_dref = [0]
    avg_path_instr = float(np.mean(leaf_path_instr)); avg_path_prim = float(np.mean(leaf_path_prim)); avg_path_dref = float(np.mean(leaf_path_dref))
    max_path_instr = float(np.max(leaf_path_instr))
    expr_complexity = float(avg_path_instr + avg_path_prim * 1.4 + avg_path_dref * 0.8 + dict_instr * 0.08)
    gpu_cost = float(avg_path_prim * 1.25 + avg_path_instr * 0.55 + D * 0.05 + avg_path_dref * 0.75)
    # Lipschitz quality estimated as max node lip; lower is better.
    lip = float(max((nd.lip for nd in model.nodes), default=1.0))
    return {"primitives": int(prim), "dictionary_entries": int(D), "dictionary_refs": int(dref),
            "instructions": int(total_instr), "complexity": expr_complexity,
            "active_path_instructions_avg": avg_path_instr, "active_path_instructions_max": max_path_instr,
            "serialized_bytes": int(est_fldd), "memory_bytes": int(est_fldd + est_octree),
            "dictionary_bytes": int(D * 8 * 4 + dict_instr * 16 + dict_params * (2 if int(model.quant_bits) != 32 else 4)),
            "gpu_eval_cost": gpu_cost, "lip": lip, "nodes": len(model.nodes),
            "leaves": sum(1 for n in model.nodes if n.first_child < 0),
            "subdivided": sum(1 for n in model.nodes if n.first_child >= 0),
            "residual_nodes": sum(1 for n in model.nodes if n.kind == 2)}


OBJECTIVE_KEYS = ["sdf_rms", "surface_max", "normal_mean_deg", "primitives", "complexity",
                  "dictionary_bytes", "serialized_bytes", "gpu_eval_cost", "memory_bytes"]


def compute_objectives(metrics: dict, stats: dict, cfg: TrainConfig) -> Tuple[np.ndarray, np.ndarray]:
    err_scale = max(float(cfg.error_target), 1e-5)
    grid_bytes = max(1.0, (128 ** 3 * 4) * 0.05)
    raw = np.array([
        metrics["sdf_rms"],
        metrics["surface_max"],
        metrics["normal_mean_deg"] / 45.0,
        float(stats["primitives"]) / max(1.0, float(cfg.max_primitives)),
        stats["complexity"] / max(1.0, float(cfg.max_instructions)),
        float(stats["dictionary_bytes"]) / max(1024.0, float(stats["serialized_bytes"])),
        float(stats["serialized_bytes"]) / max(1024.0, float(grid_bytes)),
        stats["gpu_eval_cost"] / max(1.0, float(cfg.max_primitives) * 4.0),
        float(stats["memory_bytes"]) / max(1024.0, float(grid_bytes * 1.5)),
    ], dtype=np.float64)
    # Fixed-scale + log compression for accuracy/size; all objectives minimized and similarly scaled.
    norm = np.array([
        math.log1p(metrics["sdf_rms"] / err_scale),
        math.log1p(metrics["surface_max"] / err_scale),
        metrics["normal_mean_deg"] / 45.0,
        float(stats["primitives"]) / max(1.0, float(cfg.max_primitives)),
        stats["complexity"] / max(1.0, float(cfg.max_instructions)),
        float(stats["dictionary_bytes"]) / max(1.0, float(grid_bytes)),
        math.log1p(float(stats["serialized_bytes"]) / 16384.0),
        stats["gpu_eval_cost"] / max(1.0, float(cfg.max_primitives) * 4.0),
        math.log1p(float(stats["memory_bytes"]) / 16384.0),
    ], dtype=np.float64)
    return raw, norm


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a <= b)) and bool(np.any(a < b))


def non_dominated_sort(pop: List[Individual]):
    n = len(pop)
    S = [[] for _ in range(n)]
    counts = [0] * n
    fronts = [[]]
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(pop[i].objectives, pop[j].objectives):
                S[i].append(j); counts[j] += 1
            elif dominates(pop[j].objectives, pop[i].objectives):
                S[j].append(i); counts[i] += 1
        if counts[i] == 0:
            pop[i].rank = 0; fronts[0].append(i)
    k = 0
    while fronts[k]:
        nxt = []
        for i in fronts[k]:
            for j in S[i]:
                counts[j] -= 1
                if counts[j] == 0:
                    pop[j].rank = k + 1; nxt.append(j)
        k += 1
        fronts.append(nxt)
    fronts.pop()
    return fronts


def crowding_distance(pop: List[Individual], front: List[int]):
    if not front: return
    m = len(pop[0].objectives)
    for i in front: pop[i].crowding = 0.0
    for obj in range(m):
        ordered = sorted(front, key=lambda idx: pop[idx].objectives[obj])
        lo = pop[ordered[0]].objectives[obj]; hi = pop[ordered[-1]].objectives[obj]
        pop[ordered[0]].crowding = 1e9; pop[ordered[-1]].crowding = 1e9
        if hi - lo <= 1e-12: continue
        for pos in range(1, len(ordered) - 1):
            pop[ordered[pos]].crowding += (pop[ordered[pos + 1]].objectives[obj] - pop[ordered[pos - 1]].objectives[obj]) / (hi - lo)


def assign_ranks(pop: List[Individual]):
    fronts = non_dominated_sort(pop)
    for front in fronts: crowding_distance(pop, front)
    for i, ind in enumerate(pop):
        ind.scalar_fitness = float(ind.rank) - min(ind.crowding, 1e6) * 1e-6
    return fronts


def weighted_fitness(ind: Individual, cfg: TrainConfig, weights: Optional[dict] = None) -> float:
    w = weights or {"accuracy": 2.5, "size": 0.45, "eval": 0.25, "memory": 0.15, "complexity": 0.3}
    o = ind.objectives
    # indices: 0 sdf_rms,1 surface_max,2 normal,3 primitives,4 complexity,5 dict,6 size,7 eval,8 memory
    acc = 0.65 * o[0] + 0.35 * o[1] + 0.02 * o[2]
    size = o[6] + 0.2 * o[5]
    comp = 0.6 * o[4] + 0.4 * o[3]
    ev = o[7]
    mem = o[8]
    return float(w["accuracy"] * acc + w["size"] * size + w["complexity"] * comp + w["eval"] * ev + w["memory"] * mem)


# ---------------------------------------------------------------------------
# Structural mutations, crossover, dictionary and simplification
# ---------------------------------------------------------------------------
def _dict_usage(tree: ExprTree):
    counts = {}
    for n, _ in iter_nodes(tree.root):
        if isinstance(n, (DictRefNode, LocalPolyDictNode)):
            counts[n.dict_index] = counts.get(n.dict_index, 0) + 1
    return counts


def prune_dictionary(ind: Individual):
    if not ind.dicts:
        return
    used = _dict_usage(ind.tree)
    keep = []
    remap = {}
    for old_idx, ent in enumerate(ind.dicts):
        u = used.get(old_idx, 0)
        if u > 0:
            remap[old_idx] = len(keep)
            ent = dict(ent); ent["usage"] = int(u); ent["id"] = len(keep)
            keep.append(ent)
    if len(keep) == len(ind.dicts):
        for ent in keep: ent["usage"] = int(used.get(ent.get("id", 0), 0))
        # update usage using map by current order
        for new_idx, ent in enumerate(ind.dicts): ent["usage"] = int(used.get(new_idx, 0))
        return
    def remap_tree(n):
        if isinstance(n, OperatorNode):
            return OperatorNode(n.op, remap_tree(n.left), remap_tree(n.right), n.k)
        if isinstance(n, (DictRefNode, LocalPolyDictNode)):
            nn = n.copy(); nn.dict_index = remap.get(n.dict_index, 0); return nn
        return n.copy()
    ind.tree = ExprTree(remap_tree(ind.tree.root))
    ind.dicts = keep
    ind.dicts = keep
    # ensure usage set for kept entries
    new_used = _dict_usage(ind.tree)
    for i, ent in enumerate(ind.dicts): ent["usage"] = int(new_used.get(i, 0))


def merge_duplicate_dicts(ind: Individual):
    if len(ind.dicts) < 2:
        return
    remap = {}
    kept = []
    for i, ent in enumerate(ind.dicts):
        found = -1
        for j, kent in enumerate(kept):
            ti = ent.get("tree"); tj = kent.get("tree")
            if ti is None or tj is None: continue
            if json.dumps(ti.to_dict(), sort_keys=True) == json.dumps(tj.to_dict(), sort_keys=True):
                found = j; break
        if found >= 0:
            remap[i] = found
        else:
            remap[i] = len(kept); kept.append(ent)
    if len(kept) == len(ind.dicts):
        return
    def patch(n):
        if isinstance(n, OperatorNode): return OperatorNode(n.op, patch(n.left), patch(n.right), n.k)
        if isinstance(n, (DictRefNode, LocalPolyDictNode)):
            nn = n.copy(); nn.dict_index = remap.get(n.dict_index, 0); return nn
        return n.copy()
    ind.tree = ExprTree(patch(ind.tree.root))
    ind.dicts = kept
    prune_dictionary(ind)


def _extract_primitive_to_dict(node: PrimitiveNode, dicts: List[dict], cfg: TrainConfig) -> Optional[DictRefNode]:
    if len(dicts) >= cfg.max_dictionary: return None
    # Look for existing template with same type/shape.
    for i, ent in enumerate(dicts):
        tr = ent.get("tree")
        if tr is not None and isinstance(tr.root, PrimitiveNode):
            r = tr.root
            if r.type == node.type and np.allclose(r.shape, node.shape, atol=1e-4) and np.allclose(r.scale, 1.0, atol=1e-4) and np.allclose(r.center, 0.0, atol=1e-4):
                ent["usage"] = int(ent.get("usage", 0)) + 1
                return DictRefNode(i, node.center.copy(), node.quat.copy(), node.scale.copy(), node.amp, node.bias,
                                   node.fold_flags, node.fold_params.copy())
    # Create primitive template at origin with identity transform, preserving shape parameters.
    tmpl = PrimitiveNode(node.type, np.zeros(3), np.array([0, 0, 0, 1.0]), np.ones(3), node.shape.copy(), 1.0, 0.0, 0, np.zeros(4))
    entry = {"id": len(dicts), "kind": 0, "flags": 0, "version": 1, "tree": ExprTree(tmpl),
             "radius": float(max(np.max(np.abs(node.shape[0:3])), 0.1)), "error": 0.0,
             "lip": 1.8, "usage": 1, "complexity": 1, "shape_key": node.shape.tolist(), "type": int(node.type)}
    dicts.append(entry)
    return DictRefNode(len(dicts) - 1, node.center.copy(), node.quat.copy(), node.scale.copy(), node.amp, node.bias,
                       node.fold_flags, node.fold_params.copy())


def introduce_dictionary_entry(ind: Individual, rng: np.random.Generator, cfg: TrainConfig):
    if not cfg.enable_dictionary_mutations or len(ind.dicts) >= cfg.max_dictionary:
        return False
    # Prefer a primitive leaf; else extract subtree as kind=1 template.
    leaves = all_leaf_paths(ind.tree.root)
    prims = [(n, p) for n, p in leaves if isinstance(n, PrimitiveNode)]
    if prims and rng.random() < 0.8:
        node, path = prims[int(rng.integers(0, len(prims)))]
        ref = _extract_primitive_to_dict(node, ind.dicts, cfg)
        if ref is None: return False
        ind.tree.root = replace_path(ind.tree.root, path, ref)
        return True
    return False


def reuse_dictionary_entry(ind: Individual, rng: np.random.Generator, cfg: TrainConfig):
    if not ind.dicts:
        return False
    di = int(rng.integers(0, len(ind.dicts)))
    ent = ind.dicts[di]
    tr = ent.get("tree")
    if tr is None: return False
    # Find a reference or primitive usage to anchor location/orientation.
    anchor = None
    for n, _ in iter_nodes(ind.tree.root):
        if isinstance(n, DictRefNode) and n.dict_index == di:
            anchor = n; break
    if anchor is None:
        for n, _ in iter_nodes(ind.tree.root):
            if isinstance(n, PrimitiveNode):
                anchor = n; break
    if anchor is not None:
        c = np.asarray(anchor.center, dtype=np.float64).copy()
        q = np.asarray(anchor.quat, dtype=np.float64).copy()
        s = np.asarray(anchor.scale, dtype=np.float64).copy()
    else:
        c = rng.uniform(-0.3, 0.3, 3); q = np.array([0, 0, 0, 1.0]); s = np.ones(3)
    mode = rng.random()
    if mode < 0.35:
        # mirror copy across a random axis through origin
        axis = int(rng.integers(0, 3))
        c[axis] *= -1.0
        M = np.eye(3); M[axis, axis] = -1.0
        D = np.diag([1.0, 1.0, -1.0])
        R = quat_matrix(q)
        R_new = R @ M @ D
        q = quat_from_matrix(R_new)
        s = s * np.array([1.0, 1.0, -1.0])
    elif mode < 0.7:
        # repeated translated copy along a random axis
        axis = int(rng.integers(0, 3))
        c[axis] += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.12, 0.4))
    else:
        # scaled/rotated copy
        ang = float(rng.uniform(-math.pi, math.pi)); ax = rng.normal(0, 1, 3); ax /= max(np.linalg.norm(ax), 1e-9)
        half = ang * 0.5; sn = math.sin(half)
        dq = np.array([ax[0] * sn, ax[1] * sn, ax[2] * sn, math.cos(half)])
        x1, y1, z1, w1 = q; x2, y2, z2, w2 = dq
        qn = np.array([w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2,
                       w1*z2 + x1*y2 - y1*x2 + z1*w2, w1*w2 - x1*x2 - y1*y2 - z1*z2])
        q = _quat_normalize(qn)
        s = s * float(rng.uniform(0.75, 1.25))
        c += rng.normal(0, 0.06, 3)
    ref = DictRefNode(di, c, q, s, float(anchor.amp) if anchor is not None else 1.0,
                      float(anchor.bias) if anchor is not None else 0.0, int(anchor.fold_flags) if anchor is not None else 0,
                      np.asarray(anchor.fold_params, dtype=np.float64).copy() if anchor is not None else np.zeros(4))
    ind.tree.root = OperatorNode(OP_SMOOTH_UNION if rng.random() < 0.5 else OP_UNION, ind.tree.root, ref,
                                 float(rng.uniform(0.01, 0.06)))
    ent["usage"] = int(ent.get("usage", 0)) + 1
    return True


def random_leaf_or_dict_ref_node(rng: np.random.Generator, ind: Individual, cfg: TrainConfig) -> Any:
    # Mutation target may be primitive, dict ref, or poly.
    leaves = all_leaf_paths(ind.tree.root)
    if not leaves:
        return None
    node, path = leaves[int(rng.integers(0, len(leaves)))]
    return node, path


def mutation_parameter(ind: Individual, rng: np.random.Generator, scale: float = 1.0):
    leaves = all_leaf_paths(ind.tree.root)
    if not leaves: return False
    node, path = leaves[int(rng.integers(0, len(leaves)))]
    new = node.copy()
    if isinstance(new, (PrimitiveNode, DictRefNode)):
        new.center = new.center + rng.normal(0, 0.035 * scale, 3)
        # small rotation
        ang = float(rng.normal(0, 0.18 * scale))
        ax = rng.normal(0, 1, 3); ax /= max(np.linalg.norm(ax), 1e-9)
        half = ang * 0.5; sn = math.sin(half)
        dq = np.array([ax[0] * sn, ax[1] * sn, ax[2] * sn, math.cos(half)])
        x1, y1, z1, w1 = new.quat; x2, y2, z2, w2 = dq
        qn = np.array([w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2,
                       w1*z2 + x1*y2 - y1*x2 + z1*w2, w1*w2 - x1*x2 - y1*y2 - z1*z2])
        new.quat = _quat_normalize(qn)
        new.scale = new.scale * float(math.exp(float(rng.normal(0, 0.16 * scale))))
        new.scale = np.clip(new.scale, -4.0, 4.0)
        # keep away from zero
        new.scale = np.where(np.abs(new.scale) < 0.05, np.sign(new.scale + 1e-9) * 0.05, new.scale)
        if isinstance(new, PrimitiveNode):
            new.type = int(new.type)
            if rng.random() < 0.4:
                # perturb shape parameters
                nsh = [1, 2, 3, 2, 2, 3, 2, 1][new.type]
                new.shape[:nsh] = np.maximum(np.abs(new.shape[:nsh]) * np.exp(rng.normal(0, 0.10 * scale, nsh)), 0.008)
                if new.type == 8: new.shape[0] = float(rng.normal(0, 0.05))
            if rng.random() < 0.10:
                new.type = int(rng.integers(0, 9))
                new.shape[:] = 0.0
                if new.type == 0: new.shape[0] = 0.15
                elif new.type in (1, 2, 3): new.shape[0:3] = 0.12
                elif new.type in (4, 5): new.shape[0:2] = [0.12, 0.08]
                elif new.type == 6: new.shape[0:3] = [0.12, 0.08, 0.06]
                elif new.type == 7: new.shape[0:2] = [0.16, 0.04]
        new.amp = float(new.amp * math.exp(float(rng.normal(0, 0.08 * scale))))
        new.bias = float(new.bias + float(rng.normal(0, 0.004 * scale)))
    elif isinstance(new, PolyNode):
        new.coeffs = new.coeffs * (1.0 + rng.normal(0, 0.15 * scale, 10))
    ind.tree.root = replace_path(ind.tree.root, path, new)
    return True


def mutation_change_type(ind: Individual, rng: np.random.Generator):
    leaves = all_leaf_paths(ind.tree.root)
    prims = [(n, p) for n, p in leaves if isinstance(n, PrimitiveNode)]
    if not prims: return False
    node, path = prims[int(rng.integers(0, len(prims)))]
    new = node.copy()
    new.type = int(rng.integers(0, 9))
    new.shape[:] = 0.0
    b = max(float(np.max(np.abs(new.scale))) * 0.25, 0.06)
    if new.type == 0: new.shape[0] = b
    elif new.type in (1, 2, 3): new.shape[0:3] = b
    elif new.type in (4, 5): new.shape[0:2] = [b, b * 0.6]
    elif new.type == 6: new.shape[0:3] = [b, b * 0.55, b * 0.4]
    elif new.type == 7: new.shape[0:2] = [b, b * 0.25]
    else: new.shape[0] = 0.0
    ind.tree.root = replace_path(ind.tree.root, path, new)
    return True


def mutation_operator(ind: Individual, rng: np.random.Generator):
    ops = all_operator_paths(ind.tree.root)
    if not ops: return False
    node, path = ops[int(rng.integers(0, len(ops)))]
    if node.op == OP_ADD:
        # keep residual Add stable usually
        return False
    newop = int(rng.choice([OP_UNION, OP_INTERSECT, OP_SUBTRACT, OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT]))
    k = float(rng.uniform(0.01, 0.15)) if newop in (OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT) else 0.0
    if rng.random() < 0.35:
        k *= 0.5
    ind.tree.root = replace_path(ind.tree.root, path, OperatorNode(newop, node.left.copy(), node.right.copy(), k))
    return True


def mutation_add_primitive(ind: Individual, rng: np.random.Generator, samples: np.ndarray, cfg: TrainConfig):
    if count_leaves(ind.tree.root) >= cfg.max_primitives:
        return False
    if len(samples) and rng.random() < 0.8:
        c = samples[int(rng.integers(0, len(samples)))] + rng.normal(0, 0.05, 3)
    else:
        c = rng.uniform(-cfg.root_half * 0.7, cfg.root_half * 0.7, 3)
    prim = random_primitive(rng, c, rng.uniform(0.10, 0.32))
    op = int(rng.choice([OP_UNION, OP_SMOOTH_UNION, OP_SMOOTH_UNION, OP_SUBTRACT, OP_INTERSECT]))
    k = float(rng.uniform(0.01, 0.10)) if op in (OP_SMOOTH_UNION, OP_SMOOTH_INTERSECT, OP_SMOOTH_SUBTRACT) else 0.0
    ind.tree.root = OperatorNode(op, ind.tree.root, prim, k)
    return True


def mutation_remove_primitive(ind: Individual, rng: np.random.Generator):
    ops = all_operator_paths(ind.tree.root)
    if not ops:
        return False
    # Prefer an operator whose both children are leaves; else prune smallest subtree.
    candidates = []
    for node, path in ops:
        if node.op == OP_ADD: continue
        if not isinstance(node.left, OperatorNode) or not isinstance(node.right, OperatorNode):
            candidates.append((node, path))
    if not candidates:
        candidates = [(n, p) for n, p in ops if n.op != OP_ADD]
    if not candidates:
        return False
    node, path = candidates[int(rng.integers(0, len(candidates)))]
    if isinstance(node.left, OperatorNode) and not isinstance(node.right, OperatorNode):
        repl = node.left.copy()
    elif isinstance(node.right, OperatorNode) and not isinstance(node.left, OperatorNode):
        repl = node.right.copy()
    elif isinstance(node.left, OperatorNode):
        repl = node.left.copy()
    elif isinstance(node.right, OperatorNode):
        repl = node.right.copy()
    else:
        repl = node.left.copy() if rng.random() < 0.5 else node.right.copy()
    ind.tree.root = replace_path(ind.tree.root, path, repl)
    return True


def mutation_split_primitive(ind: Individual, rng: np.random.Generator, cfg: TrainConfig):
    if count_leaves(ind.tree.root) + 1 > cfg.max_primitives:
        return False
    leaves = all_leaf_paths(ind.tree.root)
    prims = [(n, p) for n, p in leaves if isinstance(n, PrimitiveNode)]
    if not prims: return False
    node, path = prims[int(rng.integers(0, len(prims)))]
    a = node.copy(); b = node.copy()
    b.center = b.center + rng.normal(0, 0.08, 3)
    b.scale = b.scale * 0.78
    if isinstance(b, PrimitiveNode):
        b.shape[:max(1, min(3, [1, 3, 3, 4, 2, 2, 3, 2, 1][b.type]))] *= 0.78
    a.scale = a.scale * 0.88
    if a.type != 8 and isinstance(a, PrimitiveNode):
        a.shape[:max(1, min(3, [1, 3, 3, 4, 2, 2, 3, 2, 1][a.type]))] *= 0.88
    op = OP_SMOOTH_UNION if rng.random() < 0.6 else OP_UNION
    k = float(rng.uniform(0.04, 0.16))
    ind.tree.root = replace_path(ind.tree.root, path, OperatorNode(op, a, b, k))
    return True


def mutation_duplicate_subtree(ind: Individual, rng: np.random.Generator, cfg: TrainConfig):
    nodes_list = [(n, p) for n, p in iter_nodes(ind.tree.root) if not isinstance(n, OperatorNode)]
    if not nodes_list: return False
    node, path = nodes_list[int(rng.integers(0, len(nodes_list)))]
    dup = node.copy()
    if isinstance(dup, (PrimitiveNode, DictRefNode)):
        dup.center = dup.center + rng.normal(0, 0.12, 3)
        dup.scale = dup.scale * float(rng.uniform(0.7, 1.15))
    ind.tree.root = OperatorNode(OP_SMOOTH_UNION if rng.random() < 0.5 else OP_UNION,
                                 ind.tree.root, dup, float(rng.uniform(0.02, 0.1)))
    return True


def mutation_symmetry(ind: Individual, rng: np.random.Generator, cfg: TrainConfig):
    axis = int(rng.integers(0, 3))
    mirrored = mirror_expr(ind.tree, axis)
    st_ = mirrored.stats(True)
    if st_["primitives"] * 2 > cfg.max_primitives or st_["instructions"] * 2 + 1 > cfg.max_instructions:
        return False
    k = float(rng.uniform(0.02, 0.12))
    ind.tree.root = OperatorNode(OP_SMOOTH_UNION, ind.tree.root, mirrored.root, k)
    return True


def mutation_repetition(ind: Individual, rng: np.random.Generator):
    leaves = all_leaf_paths(ind.tree.root)
    if not leaves: return False
    node, path = leaves[int(rng.integers(0, len(leaves)))]
    if not isinstance(node, (PrimitiveNode, DictRefNode)):
        return False
    new = node.copy()
    axis = int(rng.integers(0, 3))
    bit = [FOLD_REPEAT_X, FOLD_REPEAT_Y, FOLD_REPEAT_Z][axis]
    new.fold_flags = int(new.fold_flags) | bit
    new.fold_params = np.asarray(new.fold_params, dtype=np.float64).copy()
    new.fold_params[axis] = float(max(0.12, rng.uniform(0.18, 0.42)))
    if rng.random() < 0.3:
        new.fold_flags |= FOLD_MIRROR_X
    ind.tree.root = replace_path(ind.tree.root, path, new)
    return True


def crossover(parent_a: Individual, parent_b: Individual, rng: np.random.Generator, cfg: TrainConfig) -> Individual:
    child = parent_a.copy()
    # Spatial corrections are fitted for a specific root expression; structural crossover invalidates them.
    child.nodes = []
    if rng.random() > cfg.crossover_rate:
        return child
    # Append B dictionaries into child's dict pool (remap indexes).
    dict_offset = len(child.dicts)
    merged_ok = dict_offset + len(parent_b.dicts) <= cfg.max_dictionary
    if merged_ok:
        for e in parent_b.dicts:
            de = dict(e); de["id"] = len(child.dicts)
            de["tree"] = e["tree"].copy() if e.get("tree") is not None else None
            de["usage"] = 0
            child.dicts.append(de)
    def remap_b(n):
        if isinstance(n, OperatorNode): return OperatorNode(n.op, remap_b(n.left), remap_b(n.right), n.k)
        if isinstance(n, DictRefNode):
            nn = n.copy()
            if merged_ok: nn.dict_index = n.dict_index + dict_offset
            return nn
        return n.copy()
    entries_a = [(n, p) for n, p in iter_nodes(child.tree.root)]
    entries_b = [(n, p) for n, p in iter_nodes(parent_b.tree.root)]
    if not entries_a or not entries_b:
        return child
    # Prefer swapping a subtree B into compatible place A.
    node_b, _ = entries_b[int(rng.integers(0, len(entries_b)))]
    node_b_copy = remap_b(node_b)
    if tree_depth(node_b_copy) > cfg.max_tree_depth:
        return child
    node_a, path_a = entries_a[int(rng.integers(0, len(entries_a)))]
    # Replace A subtree with B subtree; sometimes combine via operator instead.
    new_root = replace_path(child.tree.root, path_a, node_b_copy)
    test = ExprTree(new_root)
    st_ = test.stats(True)
    if not st_["valid"] or st_["instructions"] > cfg.max_instructions or st_["primitives"] > cfg.max_primitives or tree_depth(new_root) > cfg.max_tree_depth:
        return child
    child.tree = test
    prune_dictionary(child)
    return child


def validate_individual(ind: Individual, cfg: TrainConfig) -> bool:
    try:
        st_ = ind.tree.stats(True)
        if not st_["valid"] or st_["instructions"] > cfg.max_instructions or st_["primitives"] > cfg.max_primitives:
            return False
        if tree_depth(ind.tree.root) > cfg.max_tree_depth:
            return False
        if len(ind.dicts) > cfg.max_dictionary:
            return False
        for i, ent in enumerate(ind.dicts):
            tr = ent.get("tree")
            if tr is None: return False
            kind = int(ent.get("kind", 0))
            st2 = tr.stats(False)
            if not st2["valid"] or st2["instructions"] > 32: return False
            if kind == 0 and not isinstance(tr.root, PrimitiveNode): return False
            if kind == 2 and not isinstance(tr.root, PolyNode): return False
            if kind in (0, 2) and st2["instructions"] != 1: return False
        # Validate refs indices
        for n, _ in iter_nodes(ind.tree.root):
            if isinstance(n, (DictRefNode, LocalPolyDictNode)) and (n.dict_index < 0 or n.dict_index >= len(ind.dicts)):
                return False
        return True
    except Exception:
        return False


def mutate_individual(ind: Individual, rng: np.random.Generator, samples: np.ndarray, cfg: TrainConfig, strength: float = 1.0):
    changed = False
    before = ind.tree.copy(); before_dicts = len(ind.dicts)
    ops = [
        ("parameter", lambda: mutation_parameter(ind, rng, strength)),
        ("parameter", lambda: mutation_parameter(ind, rng, strength)),
        ("change_type", lambda: mutation_change_type(ind, rng)),
        ("operator", lambda: mutation_operator(ind, rng)),
        ("add_primitive", lambda: mutation_add_primitive(ind, rng, samples, cfg)),
        ("remove_primitive", lambda: mutation_remove_primitive(ind, rng)),
        ("split_primitive", lambda: mutation_split_primitive(ind, rng, cfg)),
        ("duplicate_subtree", lambda: mutation_duplicate_subtree(ind, rng, cfg)),
        ("symmetry", lambda: mutation_symmetry(ind, rng, cfg)),
        ("repetition", lambda: mutation_repetition(ind, rng)),
    ]
    if cfg.enable_dictionary_mutations:
        ops.append(("dict_extract", lambda: introduce_dictionary_entry(ind, rng, cfg)))
        ops.append(("dict_extract", lambda: introduce_dictionary_entry(ind, rng, cfg)))
        ops.append(("dict_reuse", lambda: reuse_dictionary_entry(ind, rng, cfg)))
        ops.append(("dict_reuse", lambda: reuse_dictionary_entry(ind, rng, cfg)))
    for _ in range(int(rng.integers(1, 3))):
        name, fn = ops[int(rng.integers(0, len(ops)))]
        snapshot = ind.tree.copy(); snap_dicts = copy.deepcopy(ind.dicts)
        snap_nodes = None
        try:
            ok = fn()
        except Exception:
            ok = False
        if ok and validate_individual(ind, cfg):
            ind.mutations.append(name)
            changed = True
        else:
            ind.tree = snapshot; ind.dicts = snap_dicts
    if changed:
        # Structural/parameter changes invalidate residuals fitted for the previous tree.
        ind.nodes = []
    prune_dictionary(ind)


# ---------------------------------------------------------------------------
# Adaptive error-driven spatial refinement
# ---------------------------------------------------------------------------
def _poly_basis(points: np.ndarray, center: np.ndarray, half: float):
    u = (points - center) / max(half, 1e-8)
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    return np.stack([np.ones_like(x), x, y, z, x*x, x*y, x*z, y*y, y*z, z*z], axis=1), u


def _poly_corner_max(c: np.ndarray) -> float:
    mx = 0.0
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            for z in (-1.0, 1.0):
                v = (c[0] + c[1]*x + c[2]*y + c[3]*z + c[4]*x*x + c[5]*x*y + c[6]*x*z
                     + c[7]*y*y + c[8]*y*z + c[9]*z*z)
                mx = max(mx, abs(v))
    return mx


def fit_node_correction(points: np.ndarray, targets: np.ndarray, center: np.ndarray, half: float,
                        terms: int = 2, ridge: float = 1e-4):
    if len(points) < 6:
        return np.zeros(10), float(np.max(np.abs(targets))) if len(targets) else 1e9, float(np.sqrt(np.mean(targets**2))) if len(targets) else 1e9
    B, u = _poly_basis(points, center, half)
    y = targets / max(half, 1e-8)
    tscale = max(float(np.max(np.abs(targets))), 1e-4)
    allowed_delta = max(tscale * 3.0, half * 0.5, 0.02)
    def solve_n(cols: int, lam: float):
        Bc = B[:, :cols]
        A = Bc.T @ Bc + lam * max(1.0, float(len(points))) * np.eye(cols)
        b = Bc.T @ y
        try: c0 = np.linalg.solve(A, b)
        except Exception: c0 = np.linalg.lstsq(Bc, y, rcond=None)[0]
        out = np.zeros(10, dtype=np.float64)
        out[:cols] = c0
        return out
    cols = 10 if terms >= 2 else (4 if terms >= 1 else 1)
    c = solve_n(cols, ridge)
    # Reject unstable extrapolating quadratics: check cell-corner magnitude and fall back to linear/constant.
    if _poly_corner_max(c) * half > allowed_delta:
        c = solve_n(min(cols, 4), max(ridge, 1e-3))
        if _poly_corner_max(c) * half > allowed_delta:
            c = solve_n(1, 1e-2)
            c[1:] = 0.0
    # Quantize to 16-bit half and limit any residual outlier.
    c_q = np.asarray([float(np.float16(np.clip(v, -65504, 65504))) for v in c], dtype=np.float64)
    if _poly_corner_max(c_q) * half > allowed_delta * 1.5:
        c_q = c_q * (allowed_delta * 1.5 / max(_poly_corner_max(c_q) * half, 1e-9))
    pred = half * (B @ c_q)
    err = pred - targets
    # If correction makes the training error worse than a zero correction, fall back to zero.
    zero_err = float(np.max(np.abs(targets))) if len(targets) else 0.0
    if float(np.max(np.abs(err))) > zero_err * 1.05 + 1e-5:
        c_q = np.zeros(10, dtype=np.float64)
        pred = np.zeros_like(targets)
        err = pred - targets
    return c_q, float(np.max(np.abs(err))), float(np.sqrt(np.mean(err * err)))


def _node_absolute_field(ind: Individual, node_idx: int, pts: np.ndarray, terms: int = 2):
    nodes = ind.nodes
    path = []
    cur = node_idx
    while cur >= 0 and len(path) < 16:
        path.append(cur); cur = nodes[cur].parent
    val = np.zeros(len(pts)); have = np.zeros(len(pts), dtype=bool)
    for ni in reversed(path):
        nd = nodes[ni]
        if nd.kind == 1 or nd.tree is None: continue
        v = nd.tree.eval(pts, ind.dicts, nd.center, nd.half, terms)
        if nd.kind == 0:
            val = v.copy(); have[:] = True
        else:
            val = np.where(have, val + v, v); have[:] = True
    return val


def _local_probe_design(center: np.ndarray, half: float) -> np.ndarray:
    """15-point quadratic design (center, 8 corners, 6 face centres) inside a child cell."""
    s = float(half) * 0.72
    offs = [np.zeros(3)]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                offs.append(np.array([sx * s, sy * s, sz * s]))
    for ax in range(3):
        for sg in (-1.0, 1.0):
            o = np.zeros(3); o[ax] = sg * s
            offs.append(o)
    return np.asarray(center, dtype=np.float64)[None, :] + np.asarray(offs, dtype=np.float64)


def refine_individual_spatial(ind: Individual, dataset: dict, cfg: TrainConfig, ref_eval: Optional[ReferenceEvaluator] = None,
                              rng: Optional[np.random.Generator] = None, max_new_nodes: int = 8,
                              target_error: Optional[float] = None, force_min_depth: int = 0):
    """Adaptive error-driven octree refinement with local quadratic corrections.

    Each split adds 8 octants. Corrections are fit relative to the parent's absolute field using
    a deterministic local probe design evaluated with the exact reference evaluator (when available)
    plus any dataset samples inside the child cell. Probes are cached and bounded by the evaluator's
    adaptive probe budget.
    """
    if not cfg.enable_refinement or cfg.max_depth <= 0 or cfg.max_nodes <= len(ind.nodes):
        return 0
    if len(ind.nodes) == 0:
        ind.root_node(cfg.root_half)
    rng = rng or np.random.default_rng(cfg.seed)
    target = float(target_error if target_error is not None else cfg.error_target)
    pos = np.asarray(dataset["pos"], dtype=np.float64)
    ref = np.asarray(dataset["ref"], dtype=np.float64)
    # Dense exact zero-level surface samples are cheap to draw directly from the mesh triangles
    # (SDF = 0 on the surface) and prevent localized errors between volumetric probes from being
    # missed. They also act as exact surface-projection constraints during local polynomial fitting.
    dense_pos = None
    if ref_eval is not None and getattr(ref_eval, "bvh", None) is not None:
        try:
            n_dense = int(min(24000, max(4000, int(cfg.samples) * 12)))
            srng = np.random.default_rng(int(cfg.seed) + 5551)
            sp, _, _ = ref_eval.bvh.sample_surface(n_dense, srng)
            dense_pos = np.asarray(sp, dtype=np.float64)
            pos = np.concatenate([pos, dense_pos], axis=0)
            ref = np.concatenate([ref, np.zeros(len(dense_pos), dtype=np.float64)], axis=0)
        except Exception:
            dense_pos = None
    # Initialize root empirical statistics.
    root_pred = ind.tree.eval(pos, ind.dicts, np.zeros(3), cfg.root_half, 2)
    ind.nodes[0].empirical_error = float(np.max(np.abs(root_pred - ref)))
    ind.nodes[0].rms_error = float(np.sqrt(np.mean((root_pred - ref) ** 2)))
    ind.nodes[0].near_surface = bool(np.any(np.abs(ref) < cfg.root_half * 0.18))
    added = 0
    max_new_nodes = max(8, int(max_new_nodes))
    while added + 8 <= max_new_nodes and len(ind.nodes) + 8 <= cfg.max_nodes:
        best_idx = -1; best_err = target; best_priority = -1.0; cell_mask = None
        for ni, nd in enumerate(ind.nodes):
            if nd.first_child >= 0 or nd.depth >= cfg.max_depth:
                continue
            half = max(nd.half, 1e-8)
            mask = np.all(np.abs(pos - nd.center) <= half * 1.0001, axis=1)
            n_pts = int(np.count_nonzero(mask))
            data_err = 0.0
            if n_pts >= 4:
                pred = _node_absolute_field(ind, ni, pos[mask], 2)
                data_err = float(np.max(np.abs(pred - ref[mask])))
            stored_err = float(nd.empirical_error) if nd.empirical_error > 0 else 0.0
            err = max(data_err, stored_err)
            if err <= target:
                continue
            # Prioritize near-surface cells and cells with larger absolute error; far field still
            # refines when its residual exceeds the target.
            near = bool(np.any(np.abs(ref[mask]) < cfg.root_half * 0.16)) if n_pts > 0 else bool(nd.near_surface)
            priority = err * (1.35 if near else 1.0) * (1.0 + 0.04 * math.log1p(n_pts))
            if priority > best_priority:
                best_priority = priority; best_idx = ni; best_err = err; cell_mask = mask
        if best_idx < 0:
            break
        if ref_eval is not None and ref_eval.remaining() <= 0:
            break
        pi = best_idx
        parent = ind.nodes[pi]
        if parent.depth >= cfg.max_depth:
            break
        parent.first_child = len(ind.nodes)
        parent.flags &= ~NODE_FLAG_LEAF
        parent.explanation = 44
        parent.depth_limited = False
        child_specs = []
        designs = []
        ch_half = parent.half * 0.5
        for octv in range(8):
            sgn = np.array([1.0 if (octv & 1) else -1.0, 1.0 if (octv & 2) else -1.0, 1.0 if (octv & 4) else -1.0])
            ch_center = parent.center + sgn * parent.half * 0.5
            cmask = np.all(np.abs(pos - ch_center) <= ch_half * 1.0001, axis=1)
            child_specs.append((ch_center, cmask))
            if ref_eval is not None and ch_half > 1e-4:
                designs.append(_local_probe_design(ch_center, ch_half))
        probe_vals = None
        if designs:
            all_probes = np.concatenate(designs, axis=0)
            probe_vals = ref_eval(all_probes)
        for octv, (ch_center, cmask) in enumerate(child_specs):
            pts = pos[cmask].copy(); tgt_ref = ref[cmask].copy()
            probe_count = 0
            if probe_vals is not None and ch_half > 1e-4:
                sl = slice(octv * 15, (octv + 1) * 15)
                pp = designs[octv] if octv < len(designs) else np.zeros((0, 3))
                rv = probe_vals[sl] if len(probe_vals) >= (octv + 1) * 15 else np.array([])
                if len(rv) == 15:
                    good = np.isfinite(rv)
                    probe_count = int(np.count_nonzero(good))
                    if probe_count > 0:
                        pts = np.concatenate([pts, pp[good]], axis=0)
                        tgt_ref = np.concatenate([tgt_ref, rv[good]], axis=0)
            near_surface = bool(np.any(np.abs(tgt_ref) < max(ch_half * 0.65, 0.015))) if len(tgt_ref) else bool(parent.near_surface)
            if len(pts) >= 10:
                parent_field = _node_absolute_field(ind, pi, pts, 2)
                delta = tgt_ref - parent_field
                coeffs, _, _ = fit_node_correction(pts, delta, ch_center, ch_half, terms=2, ridge=1e-3)
                tree = ExprTree(PolyNode(coeffs))
                fd_vals = ch_half * poly_eval_np(coeffs, (pts - ch_center) / max(ch_half, 1e-8), 2)
                e_after = np.abs((parent_field + fd_vals) - tgt_ref)
                maxe = float(np.max(e_after)); rmse = float(np.sqrt(np.mean(e_after ** 2)))
            else:
                coeffs = np.zeros(10); tree = ExprTree(PolyNode(coeffs))
                # With no local samples the child inherits parent error rather than pretending accuracy.
                maxe = float(parent.empirical_error); rmse = float(parent.rms_error)
            ch = NodeRecord(center=ch_center, half=ch_half, parent=pi, first_child=-1, depth=parent.depth + 1,
                            flags=NODE_FLAG_LEAF | NODE_FLAG_HAS_RESIDUAL, kind=2, tree=tree,
                            empirical_error=maxe, rms_error=rmse,
                            certified_bound=max(maxe * 1.35 + 8e-5, maxe * 1.05),
                            lip=float(parent.lip + 1.5), eval_cost=float(1.5 + parent.eval_cost * 0.2),
                            primitive_count=0, dict_ref_count=0, explanation=43, near_surface=near_surface)
            if probe_count > 0:
                ch.decision_code = 1
                ch.candidate_count = min(255, int(ind.metrics.get("candidate_count", 0)))
                ch.pareto_count = min(255, int(ind.metrics.get("pareto_count", 0)))
            ind.nodes.append(ch)
        added += 8
    for nd in ind.nodes:
        if nd.first_child >= 0:
            nd.flags &= ~NODE_FLAG_LEAF; nd.explanation = 44
    return added


# ---------------------------------------------------------------------------
# Evolutionary training engine
# ---------------------------------------------------------------------------
def _log(cfg: TrainConfig, msg: str):
    if cfg.verbose:
        print(msg, flush=True)
    if cfg.log_callback:
        cfg.log_callback(msg)


def _prepare_individual(ind: Individual, dataset: dict, cfg: TrainConfig) -> Individual:
    model = ind.to_model(cfg)
    metrics = evaluate_metrics(model, dataset, terms=2, compute_normal=False)
    stats = model_stats(model)
    raw, norm = compute_objectives(metrics, stats, cfg)
    ind.metrics = {**metrics, **stats, "model_paths": []}
    ind.objectives_raw = raw; ind.objectives = norm
    ind.scalar_fitness = weighted_fitness(ind, cfg)
    return ind


def _finalize_lods_and_bounds(model: SDFModel):
    actual_depth = model.max_depth
    max_lods = max(1, min(int(model.max_lods), actual_depth + 1))
    model.max_lods = max_lods
    model.lod_depth = lod_depth_vector(max_lods, actual_depth)
    # Compute leaf maxAvailableLod and internal aggregation.
    N = len(model.nodes)
    max_avail = [max_lods - 1] * N
    for i in range(N - 1, -1, -1):
        nd = model.nodes[i]
        if nd.first_child < 0:
            mv = max_lods - 1
            for l in range(max_lods):
                cutoff = model.lod_depth[l] if l < len(model.lod_depth) else actual_depth
                if cutoff >= nd.depth:
                    mv = l; break
            max_avail[i] = mv
        else:
            mv = 0
            for k in range(8):
                ci = nd.first_child + k
                if ci < N: mv = max(mv, max_avail[ci])
            max_avail[i] = mv
    for i, nd in enumerate(model.nodes):
        nd.max_available_lod = max_avail[i]
        nd.error_bounds = []; nd.rms_bounds = []
    model._ensure_bounds()
    # Rebuild error bounds using cumulative ancestor approximation.
    for i, nd in enumerate(model.nodes):
        path = model._ancestor_path(i)
        eb = []; rb = []
        for l in range(max_lods):
            cutoff = model.lod_depth[l]
            active = 0
            for k in reversed(path):
                if model.nodes[k].depth <= cutoff: active = k
                else: break
            an = model.nodes[active]
            b = max(max(an.empirical_error, an.rms_error) * 1.35 + 8e-5, an.rms_error * 1.2 + 5e-5, 1e-4)
            eb.append(float(b)); rb.append(float(max(an.rms_error, 1e-4)))
        nd.error_bounds = eb; nd.rms_bounds = rb


def select_pareto_solutions(pop: List[Individual], cfg: TrainConfig) -> dict:
    """Return named selectable solutions from the population/Pareto archive."""
    if not pop: return {}
    out = {}
    def key_acc(ind): return ind.metrics.get("sdf_rms", 1e9) + 0.35 * ind.metrics.get("surface_max", 0.0) + 0.005 * ind.metrics.get("normal_mean_deg", 0.0)
    def key_size(ind): return ind.metrics.get("serialized_bytes", 1e18)
    def key_mem(ind): return ind.metrics.get("memory_bytes", 1e18)
    def key_cost(ind): return ind.metrics.get("gpu_eval_cost", 1e18)
    best_acc = min(pop, key=key_acc)
    best_size = min(pop, key=lambda i: (i.metrics.get("serialized_bytes", 1e18) + 1e5 * i.metrics.get("sdf_rms", 0)))
    best_cost = min(pop, key=lambda i: (i.metrics.get("gpu_eval_cost", 1e18) + 100.0 * i.metrics.get("sdf_rms", 0)))
    best_mem = min(pop, key=key_mem)
    balanced = min(pop, key=lambda i: weighted_fitness(i, cfg))
    out["maximum_accuracy"] = best_acc
    out["balanced"] = balanced
    out["maximum_compression"] = best_size
    out["minimum_gpu_cost"] = best_cost
    out["minimum_memory"] = best_mem
    # Custom budget: smallest among those meeting error target, else most accurate.
    budget_candidates = [i for i in pop if i.metrics.get("sdf_rms", 1e9) <= cfg.error_target]
    out["custom_budget"] = min(budget_candidates, key=key_size) if budget_candidates else best_acc
    return out


def save_individual_artifacts(ind: Individual, out_dir: str, name: str, cfg: TrainConfig,
                              selected_metrics: Optional[dict] = None) -> Tuple[str, str]:
    model = ind.to_model(cfg)
    _finalize_lods_and_bounds(model)
    meta = dict(model.metadata)
    meta.update({
        "selection": (selected_metrics or {}).get("selected_from", name) if name == "model" else name,
        "candidate_count": int(ind.metrics.get("candidate_count", 0)),
        "pareto_count": int(ind.metrics.get("pareto_count", 0)),
        "generations_completed": int(ind.metrics.get("generations_completed", ind.generation)),
        "population_size": int(ind.metrics.get("population_size", cfg.population)),
        "training_time_sec": float(ind.metrics.get("training_time_sec", 0.0)),
        "neural_guidance_delta": float(ind.metrics.get("neural_guidance_delta", 0.0)),
        "error_map_max": float(ind.metrics.get("error_map_max", 0.0)),
        "metrics": {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in ind.metrics.items()
                    if isinstance(v, (int, float, str, bool, np.floating, np.integer))},
        "pareto_objectives": [float(x) for x in ind.objectives_raw],
        "objective_names": OBJECTIVE_KEYS,
        "coordinate_system": "normalized-y-up",
        "quant_bits": int(cfg.quant_bits),
        "reference_method": "exact-triangle-closest+3ray-majority-parity",
        "limitations": "Analytical primitive/operator expression tree with local quadratic refinements; non-distance-preserving operators use empirical/conservative bounds; no runtime neural inference.",
    })
    if selected_metrics:
        meta.update(selected_metrics)
    model.metadata = meta
    os.makedirs(out_dir, exist_ok=True)
    nevs = os.path.join(out_dir, f"{name}.nevs" if name != "model" else "model.nevs")
    jsonp = os.path.join(out_dir, f"{name}.json" if name != "model" else "model.json")
    model.write_nevs(nevs)
    model.write_json(jsonp, meta)
    return nevs, jsonp


def train(cfg: TrainConfig):
    tStart = time.time()
    rng = np.random.default_rng(int(cfg.seed))
    mesh = None; bvh = None; dataset = None; val_dataset = None
    os.makedirs(cfg.output_dir, exist_ok=True)
    dataset_path = os.path.join(cfg.output_dir, "dataset.npz")
    # Dataset cache is only valid if metadata/sample count/seed match; we keep deterministic regeneration if mismatch.
    if os.path.exists(dataset_path):
        try:
            ds_cached = load_dataset(dataset_path)
            meta_c = ds_cached.get("metadata", {})
            if (int(meta_c.get("samples", -1)) == int(cfg.samples) and int(meta_c.get("seed", -1)) == int(cfg.seed)
                and abs(float(meta_c.get("root_half", -1)) - float(cfg.root_half)) < 1e-6
                and meta_c.get("source", "") == os.path.basename(cfg.input_path)):
                dataset = ds_cached
        except Exception:
            dataset = None
    if dataset is None:
        _log(cfg, f"[neural_sdf_trainer] loading mesh {cfg.input_path}")
        mesh = __import__("neural_sdf_trainer.mesh", fromlist=["load_obj"]).load_obj(cfg.input_path)
        bvh = __import__("neural_sdf_trainer.mesh", fromlist=["TriangleBVH"]).TriangleBVH(mesh)
        _log(cfg, f"[neural_sdf_trainer] generating {cfg.samples} reference samples (exact triangle distance + parity)")
        dataset = generate_dataset(mesh, bvh, samples=cfg.samples, seed=cfg.seed, root_half=cfg.root_half)
        save_dataset(dataset, dataset_path, {"source": os.path.basename(cfg.input_path), "samples": int(cfg.samples),
                                             "seed": int(cfg.seed), "root_half": float(cfg.root_half),
                                             "method": "exact-triangle-closest+3ray-majority-parity",
                                             "normalization": {"center": mesh.original_center.tolist(), "scale": mesh.scale if hasattr(mesh,'scale') else mesh.normalization_scale,
                                                               "bounds": [mesh.normalized_bounds[0].tolist(), mesh.normalized_bounds[1].tolist()]}})
    if mesh is None:
        mesh = __import__("neural_sdf_trainer.mesh", fromlist=["load_obj"]).load_obj(cfg.input_path)
    if bvh is None:
        bvh = __import__("neural_sdf_trainer.mesh", fromlist=["TriangleBVH"]).TriangleBVH(mesh)
    if val_dataset is None:
        val_n = max(32, int(cfg.validation_samples))
        _log(cfg, f"[neural_sdf_trainer] generating {val_n} validation samples")
        val_dataset = generate_dataset(mesh, bvh, samples=val_n, seed=int(cfg.seed) + 9173, root_half=cfg.root_half)
    # Optional resume.
    start_gen = 0; pop: List[Individual] = []; history = []; neural_field = None; neural_info = {}
    neural_guidance_delta = 0.0; error_map_max = 0.0; candidate_counter = 0
    if cfg.resume_checkpoint and os.path.exists(cfg.resume_checkpoint):
        with open(cfg.resume_checkpoint, "rb") as f:
            ck = pickle.load(f)
        start_gen = int(ck.get("generation", 0))
        history = ck.get("history", [])
        neural_guidance_delta = float(ck.get("neural_guidance_delta", 0.0))
        cfg.seed = int(ck.get("seed", cfg.seed))
        rng = np.random.default_rng(int(ck.get("rng_state", cfg.seed)))
        pop = ck.get("population", [])
        neural_info = ck.get("neural_info", {})
        if ck.get("neural_state") is not None:
            from .neural import NeuralSDFField
            mlp = NumpyMLP.from_state_dict(ck["neural_state"])
            neural_field = NeuralSDFField(mlp, cfg.root_half)
        _log(cfg, f"[neural_sdf_trainer] resumed checkpoint generation {start_gen} population {len(pop)}")
    # Train neural field.
    if cfg.use_neural and neural_field is None:
        _log(cfg, f"[neural_sdf_trainer] training neural proposal field (epochs={cfg.epochs}, device={cfg.device})")
        neural_field, neural_info = train_neural_field(dataset, root_half=cfg.root_half, epochs=cfg.epochs,
                                                       seed=cfg.seed, device=cfg.device, hidden=cfg.hidden)
        _log(cfg, f"[neural_sdf_trainer] neural backend={neural_info.get('backend')} final_loss={neural_info.get('final_loss', 0):.5f}")
    # Build initial population.
    if not pop:
        _log(cfg, "[neural_sdf_trainer] building initial population")
        train_pos = np.asarray(dataset["pos"], dtype=np.float64)
        surface_mask = np.asarray(dataset.get("proximity", np.zeros(len(train_pos)))) < cfg.root_half * 0.15
        surf_samples = train_pos[surface_mask] if np.any(surface_mask) else train_pos
        neural_trees = build_neural_proposals(neural_field, rng, count=max(2, cfg.population // 4), root_half=cfg.root_half) if neural_field is not None else []
        random_trees = build_random_proposals(rng, surf_samples, count=max(1, cfg.population // 3))
        # Evaluate neural vs random baseline populations for measurable guidance ablation.
        if cfg.compute_ablation and neural_field is not None:
            try:
                neural_models = []
                for tr in neural_trees:
                    ind = Individual(tree=tr.copy(), nodes=[], generation=0)
                    _prepare_individual(ind, dataset, cfg)
                    neural_models.append(ind)
                rand_models = []
                for tr in random_trees:
                    ind = Individual(tree=tr.copy(), nodes=[], generation=0)
                    _prepare_individual(ind, dataset, cfg)
                    rand_models.append(ind)
                if neural_models and rand_models:
                    n_best = min(float(m.objectives[0] + 0.5 * m.objectives[1]) for m in neural_models)
                    r_best = min(float(m.objectives[0] + 0.5 * m.objectives[1]) for m in rand_models)
                    neural_guidance_delta = float(r_best - n_best)
                    neural_info["ablation_random_best"] = r_best
                    neural_info["ablation_neural_best"] = n_best
                    neural_info["ablation_delta"] = neural_guidance_delta
            except Exception as exc:
                neural_info["ablation_error"] = str(exc)
        pool_trees = list(neural_trees) + list(random_trees)
        # Add mutated variants up to population size.
        while len(pool_trees) < cfg.population:
            if pool_trees and rng.random() < 0.75:
                base = pool_trees[int(rng.integers(0, len(pool_trees)))].copy()
                ind_tmp = Individual(tree=base)
                mutate_individual(ind_tmp, rng, surf_samples, cfg, 1.0)
                if validate_individual(ind_tmp, cfg):
                    pool_trees.append(ind_tmp.tree.copy())
                else:
                    pool_trees.append(build_random_proposals(rng, surf_samples, 1)[0])
            else:
                pool_trees.append(build_random_proposals(rng, surf_samples, 1)[0])
        for ti, tr in enumerate(pool_trees[:cfg.population]):
            ind = Individual(tree=tr, dicts=[], nodes=[], uid=ti, generation=start_gen)
            # Small structural polish mutations for diversity.
            if ti >= 2 and rng.random() < 0.4:
                mutate_individual(ind, rng, surf_samples, cfg, 0.7)
            _prepare_individual(ind, dataset, cfg)
            pop.append(ind)
        _log(cfg, f"[neural_sdf_trainer] initial population best sdf_rms={min(p.metrics['sdf_rms'] for p in pop):.5f}, neural_guidance_delta={neural_guidance_delta:.5f}")
    # Main generational loop.
    for gen in range(start_gen + 1, int(cfg.generations) + 1):
        # Pause / resume / stop controls (used by the visualization dashboard and external callers).
        if cfg.pause_event is not None:
            import time as _time
            while cfg.pause_event.is_set():
                if cfg.stop_event is not None and cfg.stop_event.is_set():
                    break
                if cfg.status_dict is not None:
                    cfg.status_dict["paused"] = True
                _time.sleep(0.05)
            if cfg.status_dict is not None:
                cfg.status_dict["paused"] = False
        if cfg.stop_event is not None and cfg.stop_event.is_set():
            _log(cfg, f"[neural_sdf_trainer] stop requested before generation {gen}")
            break
        if time.time() - tStart > cfg.time_limit:
            _log(cfg, f"[neural_sdf_trainer] time limit reached before generation {gen}")
            break
        # Evaluate current population.
        n_before = len(dataset["pos"])
        for ind in pop:
            ind.generation = gen - 1
            _prepare_individual(ind, dataset, cfg)
            candidate_counter += 1
            ind.metrics["candidate_count"] = candidate_counter
            ind.metrics["population_size"] = cfg.population
            ind.metrics["generations_completed"] = gen - 1
            ind.metrics["training_time_sec"] = time.time() - tStart
            ind.metrics["neural_guidance_delta"] = neural_guidance_delta
            ind.metrics["error_map_max"] = max((nd.empirical_error for nd in ind.nodes), default=0.0)
        fronts = assign_ranks(pop)
        best = min(pop, key=lambda i: weighted_fitness(i, cfg))
        avg_fit = float(np.mean([i.scalar_fitness for i in pop]))
        history.append({"generation": gen - 1, "best_sdf_rms": float(best.metrics["sdf_rms"]),
                        "best_surface_rms": float(best.metrics["surface_rms"]),
                        "best_surface_max": float(best.metrics["surface_max"]),
                        "best_fitness": float(best.scalar_fitness), "avg_fitness": avg_fit,
                        "primitives": int(best.metrics["primitives"]), "nodes": int(best.metrics["nodes"]),
                        "dictionary": int(best.metrics["dictionary_entries"]), "serialized_bytes": int(best.metrics["serialized_bytes"])})
        _log(cfg, f"[neural_sdf_trainer] gen {gen - 1}: best rms={best.metrics['sdf_rms']:.5f} surf_max={best.metrics['surface_max']:.5f} "
                  f"prims={best.metrics['primitives']} nodes={best.metrics['nodes']} dict={best.metrics['dictionary_entries']} bytes={best.metrics['serialized_bytes']}")
        if cfg.status_callback:
            cfg.status_callback({"generation": gen - 1, "best": history[-1], "population": len(pop),
                                 "history": history, "pareto_count": len(fronts[0]) if fronts else 0})
        if cfg.status_dict is not None:
            cfg.status_dict.update({"generation": gen - 1, "best": history[-1], "population": len(pop),
                                    "history": history, "pareto_count": len(fronts[0]) if fronts else 0,
                                    "phase": "evolving"})
        # Create next generation.
        pop.sort(key=lambda i: (i.rank, -i.crowding, i.scalar_fitness))
        next_pop = [ind.copy() for ind in pop[:max(0, min(cfg.elitism, len(pop)))]]
        train_pos = np.asarray(dataset["pos"], dtype=np.float64)
        surf_mask = np.asarray(dataset.get("proximity", np.zeros(len(train_pos)))) < cfg.root_half * 0.12
        surf_samples = train_pos[surf_mask] if np.any(surf_mask) else train_pos
        while len(next_pop) < cfg.population:
            # binary tournament selection
            def select_parent():
                a = pop[int(rng.integers(0, len(pop)))]; b = pop[int(rng.integers(0, len(pop)))]
                if a.rank != b.rank: return a if a.rank < b.rank else b
                return a if a.crowding >= b.crowding else b
            pa = select_parent(); pb = select_parent()
            child = crossover(pa, pb, rng, cfg)
            child.generation = gen - 1; child.parents = (pa.uid, pb.uid); child.mutations = []
            if rng.random() < cfg.mutation_rate:
                mutate_individual(child, rng, surf_samples, cfg, 1.0)
            # Optional in-generation spatial refinement. Off by default so the full adaptive probe
            # budget is reserved for the final error-driven refinement of the best candidates.
            if cfg.enable_refinement and cfg.refinement_per_generation > 0:
                try:
                    gen_budget = max(32, int(cfg.adaptive_probe_budget) // max(1, int(cfg.refinement_per_generation) * max(1, cfg.population)))
                    gen_eval = ReferenceEvaluator(bvh, budget=gen_budget)
                    refine_individual_spatial(child, dataset, cfg, gen_eval, rng, max_new_nodes=8)
                except Exception:
                    pass
            # Simplify/prune dictionary and optional small redundant leaves.
            if cfg.enable_dictionary_mutations:
                merge_duplicate_dicts(child); prune_dictionary(child)
            child.uid = len(pop) + len(next_pop) + gen * 1000
            next_pop.append(child)
        pop = next_pop[:cfg.population]
    # Final evaluation and adaptive refinement of the best candidates.
    _log(cfg, "[neural_sdf_trainer] final adaptive refinement and validation")
    train_pos = np.asarray(dataset["pos"], dtype=np.float64)
    for ind in pop:
        _prepare_individual(ind, dataset, cfg)
    # Refine the strongest accuracy candidate with the full exact-reference probe budget.
    # Residuals are always fitted to the current root so structural and adaptive stages stay coherent.
    acc_sorted = sorted(pop, key=lambda i: (i.metrics.get("sdf_rms", 1e9) + 0.35 * i.metrics.get("surface_max", 1e9),
                                           i.metrics.get("serialized_bytes", 1e9)))
    refine_targets = [acc_sorted[0]] if acc_sorted else []
    if cfg.enable_refinement and cfg.adaptive_probe_budget > 0 and refine_targets:
        per_budget = max(64, int(cfg.adaptive_probe_budget) // len(refine_targets))
        for ti, ind in enumerate(refine_targets):
            ev = ReferenceEvaluator(bvh, budget=per_budget)
            try:
                added = refine_individual_spatial(ind, dataset, cfg, ev, rng,
                                                  max_new_nodes=max(8, cfg.max_nodes - len(ind.nodes)),
                                                  target_error=cfg.error_target, force_min_depth=0)
                _log(cfg, f"[neural_sdf_trainer] refined candidate {ti}: +{added} nodes, probes {ev.used}/{ev.budget}, error-map max {max((nd.empirical_error for nd in ind.nodes), default=0.0):.5f}")
            except Exception as exc:
                _log(cfg, f"[neural_sdf_trainer] refinement skipped: {exc}")
            _prepare_individual(ind, dataset, cfg)
    pop.sort(key=lambda i: weighted_fitness(i, cfg))
    fronts = assign_ranks(pop)
    # Validate selected candidates on independent validation dataset and compute normal error.
    selected = select_pareto_solutions(pop, cfg)
    validation_cache = {}
    for name, ind in selected.items():
        cache_key = id(ind)
        if cache_key not in validation_cache:
            try:
                vm = evaluate_metrics(ind.to_model(cfg), val_dataset, terms=2, compute_normal=True)
                validation_cache[cache_key] = vm
                ind.metrics["validation"] = vm
                ind.metrics["validation_sdf_rms"] = vm["sdf_rms"]
                ind.metrics["validation_surface_max"] = vm["surface_max"]
                ind.metrics["validation_normal_deg"] = vm["normal_mean_deg"]
            except Exception as exc:
                validation_cache[cache_key] = {"error": str(exc)}
                ind.metrics["validation_error"] = str(exc)
        else:
            ind.metrics["validation"] = validation_cache[cache_key]
            vm = validation_cache[cache_key]
            if "error" not in vm:
                ind.metrics["validation_sdf_rms"] = vm.get("sdf_rms", 0.0)
                ind.metrics["validation_surface_max"] = vm.get("surface_max", 0.0)
                ind.metrics["validation_normal_deg"] = vm.get("normal_mean_deg", 0.0)
    # Final metadata for each.
    training_time = time.time() - tStart
    for ind in pop:
        ind.metrics["candidate_count"] = candidate_counter
        ind.metrics["pareto_count"] = len(fronts[0]) if fronts else 1
        ind.metrics["population_size"] = cfg.population
        ind.metrics["generations_completed"] = len(history)
        ind.metrics["training_time_sec"] = training_time
        ind.metrics["neural_guidance_delta"] = neural_guidance_delta
        ind.metrics["error_map_max"] = max((nd.empirical_error for nd in ind.nodes), default=0.0)
    # Export selected model files and pareto variants.
    selected_name = cfg.pareto_selection if cfg.pareto_selection in selected else "balanced"
    model_dir = cfg.output_dir
    pareto_dir = os.path.join(model_dir, "pareto")
    os.makedirs(pareto_dir, exist_ok=True)
    exported_files = {}
    pareto_meta = []
    canonical_json_by_ind = {}
    for name, ind in selected.items():
        # Build metadata summary for every Pareto solution; write files for unique individuals.
        meta_summary = {
            "name": name,
            "uid": int(ind.uid),
            "generation": int(ind.generation),
            "sdf_rms": float(ind.metrics.get("sdf_rms", 0.0)),
            "surface_rms": float(ind.metrics.get("surface_rms", 0.0)),
            "surface_max": float(ind.metrics.get("surface_max", 0.0)),
            "normal_mean_deg": float(ind.metrics.get("normal_mean_deg", 0.0)),
            "primitives": int(ind.metrics.get("primitives", 0)),
            "instructions": int(ind.metrics.get("instructions", 0)),
            "dictionary_entries": int(ind.metrics.get("dictionary_entries", 0)),
            "nodes": int(ind.metrics.get("nodes", 0)),
            "serialized_bytes": int(ind.metrics.get("serialized_bytes", 0)),
            "memory_bytes": int(ind.metrics.get("memory_bytes", 0)),
            "gpu_eval_cost": float(ind.metrics.get("gpu_eval_cost", 0.0)),
            "validation": ind.metrics.get("validation", {}),
            "objectives_raw": [float(x) for x in ind.objectives_raw],
            "objective_names": OBJECTIVE_KEYS,
        }
        pareto_meta.append(meta_summary)
        key = id(ind)
        canonical = canonical_json_by_ind.get(key)
        if canonical is None:
            nevs, jsonp = save_individual_artifacts(ind, pareto_dir, name, cfg, {"pareto_name": name})
            canonical_json_by_ind[key] = (name, jsonp)
        else:
            # Copy the canonical NEVS for each alias and keep JSON compact (points to the binary).
            nevs = os.path.join(pareto_dir, name + ".nevs")
            shutil.copy2(os.path.join(pareto_dir, canonical[0] + ".nevs"), nevs)
            jsonp = os.path.join(pareto_dir, name + ".json")
            with open(jsonp, "w", encoding="utf-8") as f:
                json.dump({"name": name, "alias_of": canonical[0], "model_nevs": os.path.basename(nevs),
                           "frontier_entry": meta_summary}, f, indent=1)
        exported_files[name] = {"nevs": nevs, "json": jsonp}
    main_ind = selected[selected_name]
    main_meta = dict(main_ind.metrics)
    main_meta["selection"] = selected_name
    main_nevs, main_json = save_individual_artifacts(main_ind, model_dir, "model", cfg, {"selected_from": selected_name})
    # Also save selected solution under its name in model_dir if different from model.nevs.
    if selected_name != "balanced":
        save_individual_artifacts(main_ind, model_dir, selected_name, cfg, {"selected_from": selected_name})
    # LOD variants (selected model per-LOD JSON summary; every variant is evaluable through model LOD cutoffs).
    lods_dir = os.path.join(model_dir, "lods")
    os.makedirs(lods_dir, exist_ok=True)
    main_model = main_ind.to_model(cfg)
    _finalize_lods_and_bounds(main_model)
    lod_metrics = []
    for l in range(main_model.max_lods):
        lm = evaluate_metrics(main_model, val_dataset, terms=2, compute_normal=False, lod=l)
        rms = float(lm["sdf_rms"]); mx = float(lm["sdf_max"])
        lod_metrics.append({"lod": l, "depth_cutoff": int(main_model.lod_depth[l]), "sdf_rms": rms,
                            "sdf_max": mx, "surface_rms": float(lm["surface_rms"]),
                            "surface_max": float(lm["surface_max"])})
        variant = main_model.copy()
        variant.lod_depth = [int(main_model.lod_depth[l])] * 1
        variant.max_lods = 1
        variant.metadata = {"lod": l, "depth_cutoff": int(main_model.lod_depth[l]), "sdf_rms": rms, "sdf_max": mx,
                            "selection": selected_name}
        with open(os.path.join(lods_dir, f"lod{l}.json"), "w", encoding="utf-8") as f:
            json.dump({"lod": lod_metrics[-1], "model_nevs": f"lod{l}.nevs",
                       "model_summary": {"nodes": len(variant.nodes), "depth": variant.max_depth,
                                         "max_lods": 1, "lod_depth": list(variant.lod_depth),
                                         "selection": selected_name}}, f, indent=1)
        variant.write_nevs(os.path.join(lods_dir, f"lod{l}.nevs"))
    # Main metadata summary JSON (human JSON for model includes full model; also write summary/metadata).
    summary = {
        "project": "neural_evolutionary_sdf", "version": "1.0",
        "selection": selected_name, "candidates": candidate_counter,
        "pareto_count": len(fronts[0]) if fronts else 1,
        "generations_completed": len(history), "population_size": cfg.population,
        "training_time_sec": training_time, "seed": cfg.seed,
        "neural_guidance_delta": neural_guidance_delta, "ablation": neural_info,
        "error_map_max": max((nd.empirical_error for nd in main_ind.nodes), default=0.0),
        "neural_backend": neural_info.get("backend", "disabled"),
        "neural_loss_history": neural_info.get("loss_history", []),
        "dataset": {"samples": int(len(dataset["pos"])), "validation_samples": int(len(val_dataset["pos"])),
                    "method": "exact-triangle-closest+3ray-majority-parity", "root_half": cfg.root_half,
                    "reference_source": cfg.input_path, "open_boundary_edges": mesh.boundary_edges,
                    "capped_triangles": mesh.capped_triangles,
                    "boundary_policy": "centroid-fan boundary loop capping when open; parity confidence recorded"},
        "pareto_solutions": pareto_meta,
        "selected_metrics": {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                             for k, v in main_ind.metrics.items() if isinstance(v, (int, float, str, bool, np.floating, np.integer))},
        "lod_metrics": lod_metrics,
        "history": history,
        "files": {"model_nevs": main_nevs, "model_json": main_json,
                  "pareto": exported_files, "lods": lods_dir,
                  "checkpoint": cfg.checkpoint_path or os.path.join(model_dir, "checkpoint.pkl")},
    }
    with open(os.path.join(model_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    # Checkpoint.
    ckpt_path = cfg.checkpoint_path or os.path.join(model_dir, "checkpoint.pkl")
    try:
        ck = {"generation": len(history), "seed": cfg.seed, "history": history,
              "population": pop, "neural_guidance_delta": neural_guidance_delta,
              "neural_info": neural_info, "neural_state": neural_field.mlp.state_dict() if neural_field is not None else None}
        os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
        with open(ckpt_path, "wb") as f:
            pickle.dump(ck, f)
    except Exception as exc:
        _log(cfg, f"[neural_sdf_trainer] checkpoint save failed: {exc}")
    _log(cfg, f"[neural_sdf_trainer] training done in {training_time:.2f}s: best sdf_rms={main_ind.metrics.get('sdf_rms', 0):.5f} "
              f"surface_max={main_ind.metrics.get('surface_max', 0):.5f} nodes={main_ind.metrics.get('nodes', 0)} "
              f"bytes={main_ind.metrics.get('serialized_bytes', 0)} pareto={summary['pareto_count']} -> {main_nevs}")
    return {"summary": summary, "selected": selected, "main_individual": main_ind, "main_model": main_model,
            "history": history, "history_pareto": pareto_meta, "dataset": dataset, "validation": val_dataset,
            "neural_info": neural_info, "neural_guidance_delta": neural_guidance_delta,
            "exported_files": exported_files, "files": {"model_nevs": main_nevs, "model_json": main_json}}
