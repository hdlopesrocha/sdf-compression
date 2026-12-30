#!/usr/bin/env python3
"""Typed geometry-representation operation contracts, executable models,
serialization and deterministic compilation for Prompt 16.

Every operation exposes input/output types, mathematical semantics, accuracy
class, memory/complexity/GPU characteristics, serialization requirements and
compatibility constraints.  A candidate algorithm is a typed DAG whose root
compiles to an executable implicit field model, complete serialized byte
stream and decodable container.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(HERE), str(ROOT / "tools" / "report_prototypes" / "procedural_discovery"),
           str(ROOT / "tools" / "report_prototypes" / "structure"),
           str(ROOT / "tools" / "report_prototypes" / "information_theory"),
           str(ROOT / "tools" / "report_prototypes" / "universal_geometry"),
           str(ROOT / "tools" / "report_prototypes" / "universal_compiler"),
           str(ROOT / "tools" / "report_prototypes" / "compiler"),
           str(ROOT / "tools" / "report_prototypes" / "multiresolution")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ge_dataset
import pd_dataset as pdd
import pd_discovery as pdisc
import pd_grammar as pgram
import sdf_grammar as sg
import primitive_discovery as prior_pd
import symmetry_discovery as prior_sym
import metrics_eval as me
import it_codecs as itc
import model_wrappers as mw
import entropy as ent

HALF = 0.62
MAGIC_MODEL = b"GEM1"
MAGIC_CONTAINER = b"GEA1"
VERSION = 1

# ---------------------------------------------------------------------------
# Typed operation contracts
# ---------------------------------------------------------------------------
OP_CONTRACTS: Dict[str, Dict[str, Any]] = {}


def _reg(name: str, *, kind: str, inputs: Tuple[str, ...], output: str,
         param_spec: Dict[str, List[Any]], semantics: str, accuracy: str,
         memory_formula: str, complexity: str, cpu: str, gpu: str,
         serialization: str, compatibility: str, complexity_weight: float,
         requires_feature: str = "", provides_features: Tuple[str, ...] = ()) -> None:
    if not inputs:
        input_specs: List[Tuple[str, ...]] = []
    elif name == "blend_hybrid":
        allowed = tuple(inputs)
        input_specs = [allowed, allowed]
    elif len(inputs) == 1:
        input_specs = [(inputs[0],)]
    else:
        input_specs = [tuple(inputs)]
    OP_CONTRACTS[name] = {
        "name": name, "kind": kind, "inputs": [list(x) for x in input_specs], "output": output,
        "input_requirements": ("inputs: " + (", ".join("/".join(x) for x in input_specs))) if input_specs else "reference training samples/grid samples only",
        "output_representation": output,
        "param_spec": param_spec,
        "mathematical_semantics": semantics,
        "accuracy_guarantees": accuracy,
        "memory_formula": memory_formula,
        "computational_complexity": complexity,
        "cpu_execution_characteristics": cpu,
        "gpu_execution_characteristics": gpu,
        "serialization_requirements": serialization,
        "compatibility_constraints": compatibility,
        "complexity_weight": float(complexity_weight),
        "requires_feature": requires_feature,
        "provides_features": list(provides_features),
    }


# Sources
_reg("source_grid", kind="source", inputs=(), output="grid",
     param_spec={"N": [16, 24]},
     semantics="sample reference field on an N^3 Cartesian grid and evaluate trilinear interpolation",
     accuracy="grid-resolution limited approximate implicit field; bounded interpolation error",
     memory_formula="O(N^3) float64 working grid + O(N^3) serialized float32/packed",
     complexity="O(1) field query; O(N^3) build",
     cpu="vectorized trilinear lookup; cache-friendly",
     gpu="3D texture-like trilinear fetch; fp32 storage worst case",
     serialization="N^3 grid values as fp32 (further quantization/coding optional)",
     compatibility="grid-compatible; does not claim exact Euclidean distance",
     complexity_weight=2.0, provides_features=("grid", "trilinear"))
_reg("source_poly", kind="source", inputs=(), output="param",
     param_spec={"degree": [3, 4], "terms": [8, 16, 24]},
     semantics="sparse polynomial implicit field fitted by orthogonal matching pursuit",
     accuracy="generic implicit zero-set approximation; no distance-field guarantee",
     memory_formula="O(terms) float parameters",
     complexity="O(terms) query arithmetic; fit O(N*terms^2)",
     cpu="cheap polynomial evaluation",
     gpu="inline arithmetic; small constant register footprint",
     serialization="exponents metadata + float/int-quantized coefficients",
     compatibility="parameter-vector type; supports coefficient quantization; not an exact SDF",
     complexity_weight=1.2, provides_features=("param", "spectral", "implicit"))
_reg("source_fourier", kind="source", inputs=(), output="param",
     param_spec={"terms": [12, 24], "maxfreq": [2]},
     semantics="sparse Fourier cosine/sine series implicit field",
     accuracy="smooth global spectral approximation; no distance guarantee",
     memory_formula="O(terms) spectral coefficients + integer frequencies",
     complexity="O(terms) trig query arithmetic",
     cpu="vectorized cosine sums; slower than polynomial",
     gpu="inline trig calls; moderate instruction count",
     serialization="frequency/phase metadata + coefficient payload",
     compatibility="parameter-vector type; coefficient quantization allowed",
     complexity_weight=1.5, provides_features=("param", "spectral", "implicit"))
_reg("source_rbf", kind="source", inputs=(), output="param",
     param_spec={"centers": [8, 16, 32], "support": [0.9]},
     semantics="compact Wendland C2 radial basis function field with bias",
     accuracy="localized smooth implicit approximation",
     memory_formula="O(centers) centers/weights",
     complexity="O(centers) kernel query; fit O(N*centers^2)",
     cpu="distance loop per query point",
     gpu="center/weight array loop; register pressure grows with centers",
     serialization="bias, centers, support, weights in parameter vector",
     compatibility="parameter-vector type; coefficient quantization allowed",
     complexity_weight=1.8, provides_features=("param", "radial", "implicit"))
_reg("source_local_taylor", kind="source", inputs=(), output="param",
     param_spec={"cells": [2, 3], "degree": [2, 3]},
     semantics="spatially partitioned local polynomial/Taylor field per cell",
     accuracy="piecewise local polynomial implicit field; discontinuities possible at cell seams",
     memory_formula="O(cells^3 * monomials) coefficients",
     complexity="O(monomials) query after cell lookup",
     cpu="cell index + local polynomial evaluation",
     gpu="branchy cell lookup; larger constant data than global spectral",
     serialization="cell/degree/exponent metadata + quantized coefficients",
     compatibility="parameter-vector type; coefficient quantization allowed; seam discontinuities noted",
     complexity_weight=2.0, provides_features=("param", "local", "implicit"))
_reg("source_primitive", kind="source", inputs=(), output="procedural",
     param_spec={"refine": [0, 1]},
     semantics="fit best analytic SDF primitive (sphere/box/capsule/... ) via PCA/analytic initial fits and bounded refinement",
     accuracy="exact zero-set only when shape belongs to primitive family; otherwise approximate",
     memory_formula="O(1) primitive parameters",
     complexity="O(1) analytic query",
     cpu="fast analytic primitive evaluation",
     gpu="inline analytic primitive",
     serialization="PDA1 typed primitive program asset",
     compatibility="procedural model; not grid-quantizable directly but can feed residual/grid_resample/blend",
     complexity_weight=1.6, provides_features=("procedural", "analytic", "primitive"))
_reg("source_structural", kind="source", inputs=(), output="procedural",
     param_spec={"budget": [2, 4], "fold": [False, True]},
     semantics="multi-primitive greedy CSG structural grammar with optional verified repetition folding",
     accuracy="primitive-program approximate/exact depending on fitted items",
     memory_formula="O(primitives * params) typed program DAG",
     complexity="O(primitives) query; discovery search time higher",
     cpu="typed primitive program evaluation",
     gpu="inline emitted program nodes; branch/loop count depends on structure",
     serialization="PDA1 typed structural/procedural asset",
     compatibility="procedural model; can be resampled/residual-corrected/encoded",
     complexity_weight=2.8, provides_features=("procedural", "structural", "grammar"))

# Transforms
_reg("quantize_params", kind="transform", inputs=("param",), output="param",
     param_spec={"bits": [4, 6, 8, 12, 16, 32]},
     semantics="uniform affine quantization of the numeric parameter vector with exact integer decode",
     accuracy="bounded parameter perturbation; no topology/distance guarantee",
     memory_formula="O(N) packed ints + 2 scale floats",
     complexity="O(N) codec; unchanged query complexity",
     cpu="fast bit unpack during decode",
     gpu="parameters decoded offline; inline constants or packed buffer",
     serialization="min/max scales + bit-packed parameter integers",
     compatibility="requires parameter-vector model (poly/fourier/rbf/local Taylor); may be revisited",
     complexity_weight=0.7, requires_feature="param", provides_features=("quantized",))
_reg("grid_resample", kind="transform", inputs=("field", "grid", "param", "procedural"), output="grid",
     param_spec={"N": [16, 24]},
     semantics="resample the input field onto an N^3 uniform grid and switch to trilinear representation",
     accuracy="introduces grid interpolation error; zero-set/sign changes possible",
     memory_formula="O(N^3) float32 decoded grid + decoding buffer",
     complexity="O(1) query after resampling",
     cpu="trilinear lookup",
     gpu="trilinear grid fetch",
     serialization="complete N^3 fp32 grid (further quantize/code optional)",
     compatibility="any executable field input; replaces upstream representation payload",
     complexity_weight=1.0, provides_features=("grid", "trilinear"))
_reg("quantize_grid", kind="transform", inputs=("grid",), output="grid",
     param_spec={"bits": [4, 6, 8, 12], "block": [2, 4]},
     semantics="per-block min/max affine quantization of decoded grid values and bit packing",
     accuracy="bounded per-block max absolute quantization error; grid interpolation error remains",
     memory_formula="O(N^3 * bits/8) + block scales",
     complexity="O(N^3) decode; O(1) query",
     cpu="bit-unpack once; trilinear query",
     gpu="requires packed decode or offline unpacked upload",
     serialization="per-block min/max fp32 + bit-packed integer grid",
     compatibility="requires grid-typed input; block must divide N; cannot apply to general fields without grid_resample",
     complexity_weight=0.8, requires_feature="grid", provides_features=("quantized", "grid"))
_reg("adaptive_quantize_grid", kind="transform", inputs=("grid",), output="grid",
     param_spec={"min_bits": [4, 6], "max_bits": [8, 12], "block": [4]},
     semantics="assign low/high bit depth per block from block dynamic range and pack variable bit streams",
     accuracy="block-dependent quantization bound; larger errors in high-variance blocks",
     memory_formula="O(N^3 * mean_bits/8) + block scales + packed bit-depth map",
     complexity="O(N^3) decode; O(1) query",
     cpu="variable-bit decode per block; trilinear query",
     gpu="variable decoding complicates shader; offline unpack or specialized path",
     serialization="packed 4-bit depth map + block scales + variable-bit codes",
     compatibility="requires grid input; min_bits <= max_bits; block divides N",
     complexity_weight=1.1, requires_feature="grid", provides_features=("quantized", "grid", "adaptive"))
_reg("gpu_pack", kind="transform", inputs=("grid",), output="grid",
     param_spec={"format": ["fp32", "fp16", "int8", "int4"]},
     semantics="pack grid values into GPU-friendly fp32/fp16 or 4x4 block-scaled int8/int4 storage",
     accuracy="exact for fp32/fp16-range; affine block quantization error for int8/int4",
     memory_formula="O(N^3*bytes_per_value) + block scales",
     complexity="O(N^3) pack/unpack; O(1) query",
     cpu="packed int decode or float lookup",
     gpu="fp32 fastest; fp16 bandwidth saving; int4 decode instructions/register pressure slowest",
     serialization="packed GPU buffer layout with format metadata and block scales",
     compatibility="requires grid input; affects GPU execution path and quantized field values",
     complexity_weight=0.9, requires_feature="grid", provides_features=("quantized", "grid", "gpu_layout"))
_reg("residual_grid", kind="transform", inputs=("field", "grid", "param", "procedural"), output="field",
     param_spec={"N": [8, 12, 16], "bits": [4, 6, 8], "block": [2, 4]},
     semantics="fit a quantized N^3 residual grid to reference-minus-base residual and add trilinear correction",
     accuracy="reduces approximation error; sign/topology can still change; residual magnitude approximate",
     memory_formula="O(N^3*bits/8) residual + base model + N^3 decode buffer",
     complexity="O(N^3) fit/decode; O(1) extra query",
     cpu="base field + trilinear residual addition",
     gpu="two-path evaluation: base field plus residual grid fetch",
     serialization="nested base encoding + per-block packed residual grid",
     compatibility="any field input; residual is a corrective approximate field, not an exact SDF guarantee",
     complexity_weight=1.0, provides_features=("field", "residual"))
_reg("residual_sparse", kind="transform", inputs=("field", "grid", "param", "procedural"), output="field",
     param_spec={"N": [8, 12, 16], "bits": [4, 8], "threshold": [0.004, 0.01, 0.025]},
     semantics="fit quantized residual grid, threshold small-magnitude cells and store sparse index/value pairs",
     accuracy="thresholded residual truncation error; data-dependent",
     memory_formula="O(nnz*(index+value)) + base model",
     complexity="O(N^3) fit; O(nnz) decode; O(1) query",
     cpu="dense residual reconstruction then trilinear lookup",
     gpu="sparse residual requires gather/densify; poor for dense residuals",
     serialization="nested base encoding + uint32 sparse indices + packed quantized values",
     compatibility="any field input; threshold trades size against residual fidelity",
     complexity_weight=1.2, provides_features=("field", "residual", "sparse"))
_reg("hierarchical_detail", kind="transform", inputs=("field", "grid", "param", "procedural"), output="field",
     param_spec={"coarse": [8, 12], "fine": [16, 24], "bits": [6, 8]},
     semantics="fit coarse then fine multiscale residual grids and add decoded level corrections",
     accuracy="two-level multiscale residual approximation; frequency/hierarchy error accumulation possible",
     memory_formula="O(coarse^3 + fine^3 packed) + base model",
     complexity="O(coarse^3+fine^3) fit/decode; O(1) multi-grid query",
     cpu="sum of two trilinear lookups + base query",
     gpu="two residual grid fetches; higher register/texture pressure",
     serialization="nested base encoding + coarse and fine packed residual grids",
     compatibility="any field input; coarse<=fine; residual level hierarchy",
     complexity_weight=1.4, provides_features=("field", "residual", "hierarchical"))
_reg("local_residual_poly", kind="transform", inputs=("field", "grid", "param", "procedural"), output="field",
     param_spec={"cells": [2, 3], "degree": [2], "bits": [6, 8]},
     semantics="fit piecewise local polynomial residual on a cells^3 partition of training points",
     accuracy="piecewise polynomial residual; possible cell-seam discontinuities, no global SDF bound",
     memory_formula="O(cells^3 * monomials) quantized coefficients + base model",
     complexity="O(cells^3*monomials) fit; O(monomials) extra query",
     cpu="cell lookup + polynomial residual",
     gpu="cell indexing branch + small polynomial; discontinuities complicate derivatives",
     serialization="nested base encoding + cell/degree/exponents metadata + bit-packed coefficients",
     compatibility="any field input; discontinuity at cell boundaries; local residual semantics",
     complexity_weight=1.6, provides_features=("field", "residual", "local", "polynomial"))
_reg("dictionary_codec", kind="transform", inputs=("grid",), output="field",
     param_spec={"bits": [6, 8], "block": [2, 4], "entropy": ["zlib", "huffman", "none"]},
     semantics="quantize grid blocks, build a shared unique-block dictionary and encode dictionary indices/scales",
     accuracy="block quantization error; dictionary shares repeated block patterns losslessly",
     memory_formula="O(unique_blocks*block^3*bits/8 + n_blocks indices + scales)",
     complexity="O(N^3) dictionary build/rebuild; O(1) query after decode",
     cpu="decode dictionary and block indices then trilinear query",
     gpu="needs offline decode or indirection; not ideal direct shader access",
     serialization="block dictionary patterns + per-block min/max scales + entropy-coded index stream",
     compatibility="requires grid input; block divides N; dictionary operations need grid structures",
     complexity_weight=1.3, requires_feature="grid", provides_features=("field", "dictionary", "quantized"))
_reg("entropy_codec", kind="transform", inputs=("field", "grid", "param", "procedural"), output="field",
     param_spec={"method": ["zlib", "huffman", "arithmetic"]},
     semantics="losslessly compress nested model serialization stream with zlib/Huffman/static arithmetic coding",
     accuracy="preserves decoded field exactly (lossless over payload bytes)",
     memory_formula="O(compressed_payload + decode buffers)",
     complexity="O(payload_bytes) decode; query complexity unchanged",
     cpu="stream decompress/decode overhead once; field query unchanged",
     gpu="storage-layer codec; GPU evaluates decoded field buffer",
     serialization="method tag + compressed nested model byte stream",
     compatibility="any field model; serialization-only layer; no type change in mathematical semantics",
     complexity_weight=0.5, provides_features=("field", "entropy"))
_reg("blend_hybrid", kind="composition", inputs=("field", "grid", "param", "procedural"), output="field",
     param_spec={"mode": ["weighted", "sum", "min", "max"], "weight": [0.25, 0.5, 0.75]},
     semantics="combine two independently fitted field models by weighted average/sum/min/max",
     accuracy="combination of component approximations; no guarantee that either component semantics survives",
     memory_formula="sum of both input models' memories",
     complexity="both component queries + one blend operation",
     cpu="two field evaluations plus arithmetic",
     gpu="both component paths execute; doubles cost unless components are simple",
     serialization="two nested encoded models + blend mode/weight metadata",
     compatibility="typed composition requires two Field-compatible inputs; tested empirically",
     complexity_weight=2.0, provides_features=("field", "hybrid", "composition"))

SOURCE_OPS = [k for k, v in OP_CONTRACTS.items() if v["kind"] == "source"]
TRANSFORM_OPS = [k for k, v in OP_CONTRACTS.items() if v["kind"] == "transform"]
COMPOSITION_OPS = [k for k, v in OP_CONTRACTS.items() if v["kind"] == "composition"]

TYPE_TAGS = ("grid", "param", "procedural", "field")


def is_type_compatible(inputs: Sequence[str], contract: Dict[str, Any]) -> bool:
    specs = contract.get("inputs", [])
    if len(specs) != len(inputs):
        return False
    for allowed, got in zip(specs, inputs):
        if got not in allowed:
            return False
    return True


# ---------------------------------------------------------------------------
# Bit packing / quantization helpers
# ---------------------------------------------------------------------------
def _pack_bits(q: np.ndarray, bits: int) -> bytes:
    q = np.asarray(q, dtype=np.uint32).reshape(-1)
    if bits <= 0:
        return b""
    if bits == 8:
        return q.astype(np.uint8).tobytes()
    if bits == 16:
        return q.astype("<u2").tobytes()
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint32)
    bitmat = ((q[:, None] >> shifts[None, :]) & 1).astype(np.uint8).reshape(-1)
    return np.packbits(bitmat).tobytes()


def _unpack_bits(data: bytes, count: int, bits: int) -> np.ndarray:
    if count == 0 or bits <= 0:
        return np.zeros(count, dtype=np.uint32)
    if bits == 8:
        return np.frombuffer(data[:count], dtype=np.uint8).astype(np.uint32)
    if bits == 16:
        return np.frombuffer(data[:2 * count], dtype="<u2").astype(np.uint32)
    arr = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[:count * bits].reshape(count, bits)
    weights = (1 << np.arange(bits - 1, -1, -1, dtype=np.uint32))
    return (arr.astype(np.uint32) * weights[None, :]).sum(axis=1).astype(np.uint32)


def _quantize_vector(values: np.ndarray, bits: int) -> Tuple[np.ndarray, bytes, Dict[str, Any]]:
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    if bits >= 32:
        dec = vals.astype(np.float32).astype(np.float64)
        return dec, dec.astype("<f4").tobytes(), {"bits": 32}
    levels = (1 << bits) - 1
    vmin = float(np.min(vals)); vmax = float(np.max(vals))
    if vmax - vmin < 1e-12:
        vmax = vmin + 1e-12
    q = np.clip(np.round((vals - vmin) / (vmax - vmin) * levels), 0, levels).astype(np.uint32)
    dec = vmin + q.astype(np.float64) / levels * (vmax - vmin)
    payload = _pack_bits(q, bits)
    return dec, payload, {"bits": int(bits), "min": vmin, "max": vmax, "levels": int(levels)}


def _dequantize_vector(payload: bytes, count: int, info: Dict[str, Any]) -> np.ndarray:
    bits = int(info.get("bits", 32))
    if bits >= 32:
        return np.frombuffer(payload[:count * 4], dtype="<f4").astype(np.float64)
    q = _unpack_bits(payload, count, bits)
    levels = int(info.get("levels", (1 << bits) - 1))
    return float(info["min"]) + q.astype(np.float64) / levels * (float(info["max"]) - float(info["min"]))


def trilinear(grid: np.ndarray, P: np.ndarray) -> np.ndarray:
    grid = np.asarray(grid, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    n = grid.shape[0]
    u = (np.clip(P, -HALF, HALF) + HALF) / (2.0 * HALF) * (n - 1)
    i0 = np.floor(u).astype(np.int64)
    t = u - i0
    i0 = np.clip(i0, 0, n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
    x1, y1, z1 = i1[:, 0], i1[:, 1], i1[:, 2]
    tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
    c00 = grid[x0, y0, z0] * (1 - tx) + grid[x1, y0, z0] * tx
    c10 = grid[x0, y1, z0] * (1 - tx) + grid[x1, y1, z0] * tx
    c01 = grid[x0, y0, z1] * (1 - tx) + grid[x1, y0, z1] * tx
    c11 = grid[x0, y1, z1] * (1 - tx) + grid[x1, y1, z1] * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    return c0 * (1 - tz) + c1 * tz


def _grid_coords(n: int) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-HALF, HALF, n)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    return xs, pts


# ---------------------------------------------------------------------------
# Model encoding helpers
# ---------------------------------------------------------------------------
def _record(meta: Dict[str, Any], parts: Sequence[bytes]) -> bytes:
    m = dict(meta)
    m["_parts"] = [len(p) for p in parts]
    mj = json.dumps(m, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return struct.pack("<H", len(mj)) + mj + b"".join(parts)


def _parse_record(raw: bytes) -> Tuple[Dict[str, Any], List[bytes]]:
    raw = bytes(raw)
    if len(raw) < 2:
        raise ValueError("truncated model record")
    mlen, = struct.unpack_from("<H", raw, 0)
    if 2 + mlen > len(raw):
        raise ValueError("truncated model metadata")
    meta = json.loads(raw[2:2 + mlen].decode("utf-8"))
    off = 2 + mlen
    parts = []
    for n in meta.get("_parts", []):
        if n < 0 or off + n > len(raw):
            raise ValueError("truncated model payload")
        parts.append(raw[off:off + n]); off += n
    if off != len(raw):
        raise ValueError("trailing model payload bytes")
    return meta, parts


def _encode_grid_payload(grid: np.ndarray, layout: Dict[str, Any]) -> bytes:
    grid = np.asarray(grid, dtype=np.float64)
    n = grid.shape[0]
    enc = layout.get("encoding", "fp32")
    if enc == "fp32":
        return grid.astype("<f4").tobytes()
    if enc == "fp16":
        return grid.astype("<f2").tobytes()
    if enc == "bits":
        bits = int(layout["bits"]); block = int(layout["block"])
        nb = n // block
        mins = np.zeros((nb, nb, nb), dtype=np.float64)
        maxs = np.zeros((nb, nb, nb), dtype=np.float64)
        q = np.zeros_like(grid, dtype=np.uint32)
        levels = (1 << bits) - 1
        for bi in range(nb):
            for bj in range(nb):
                for bk in range(nb):
                    sub = grid[bi*block:(bi+1)*block, bj*block:(bj+1)*block, bk*block:(bk+1)*block]
                    mn = float(np.min(sub)); mx = float(np.max(sub))
                    if mx - mn < 1e-12: mx = mn + 1e-12
                    qs = np.clip(np.round((sub - mn) / (mx - mn) * levels), 0, levels).astype(np.uint32)
                    q[bi*block:(bi+1)*block, bj*block:(bj+1)*block, bk*block:(bk+1)*block] = qs
                    mins[bi, bj, bk] = mn; maxs[bi, bj, bk] = mx
        return mins.astype("<f4").tobytes() + maxs.astype("<f4").tobytes() + _pack_bits(q.reshape(-1), bits)
    if enc == "adaptive":
        min_bits = int(layout["min_bits"]); max_bits = int(layout["max_bits"]); block = int(layout["block"])
        nb = n // block
        # compute ranges then choose bits per block
        ranges = np.zeros((nb, nb, nb)); mins = np.zeros((nb, nb, nb)); maxs = np.zeros((nb, nb, nb))
        for bi in range(nb):
            for bj in range(nb):
                for bk in range(nb):
                    sub = grid[bi*block:(bi+1)*block, bj*block:(bj+1)*block, bk*block:(bk+1)*block]
                    mins[bi, bj, bk] = float(np.min(sub)); maxs[bi, bj, bk] = float(np.max(sub))
                    ranges[bi, bj, bk] = maxs[bi, bj, bk] - mins[bi, bj, bk]
        med = float(np.median(ranges)) if ranges.size else 0.0
        bits_map = np.where(ranges <= med, min_bits, max_bits).astype(np.uint8)
        # pack bit-depth map nibbles (supports bits<=15)
        flat_bm = bits_map.reshape(-1)
        bm_bytes = bytearray()
        for i in range(0, len(flat_bm), 2):
            lo = int(flat_bm[i]) & 15
            hi = int(flat_bm[i+1]) & 15 if i + 1 < len(flat_bm) else 0
            bm_bytes.append(lo | (hi << 4))
        streams = []
        levels_cache = {}
        for bi in range(nb):
            for bj in range(nb):
                for bk in range(nb):
                    b = int(bits_map[bi, bj, bk])
                    levels = (1 << b) - 1
                    mn = float(mins[bi, bj, bk]); mx = float(maxs[bi, bj, bk])
                    if mx - mn < 1e-12: mx = mn + 1e-12
                    sub = grid[bi*block:(bi+1)*block, bj*block:(bj+1)*block, bk*block:(bk+1)*block]
                    qs = np.clip(np.round((sub - mn) / (mx - mn) * levels), 0, levels).astype(np.uint32)
                    streams.append(_pack_bits(qs.reshape(-1), b))
        return bytes(bm_bytes) + mins.astype("<f4").tobytes() + maxs.astype("<f4").tobytes() + b"".join(streams)
    raise ValueError(f"unknown grid encoding {enc}")


def _decode_grid_payload(n: int, layout: Dict[str, Any], payload: bytes) -> np.ndarray:
    enc = layout.get("encoding", "fp32")
    if enc == "fp32":
        return np.frombuffer(payload[:n*n*n*4], dtype="<f4").astype(np.float64).reshape(n, n, n)
    if enc == "fp16":
        return np.frombuffer(payload[:n*n*n*2], dtype="<f2").astype(np.float64).reshape(n, n, n)
    if enc == "bits":
        bits = int(layout["bits"]); block = int(layout["block"]); nb = n // block
        off = 0
        sz = nb * nb * nb * 4
        mins = np.frombuffer(payload[off:off+sz], dtype="<f4").astype(np.float64).reshape(nb, nb, nb); off += sz
        maxs = np.frombuffer(payload[off:off+sz], dtype="<f4").astype(np.float64).reshape(nb, nb, nb); off += sz
        count = n * n * n
        q = _unpack_bits(payload[off:], count, bits).reshape(n, n, n)
        out = np.zeros((n, n, n), dtype=np.float64)
        levels = (1 << bits) - 1
        for bi in range(nb):
            for bj in range(nb):
                for bk in range(nb):
                    sub_q = q[bi*block:(bi+1)*block, bj*block:(bj+1)*block, bk*block:(bk+1)*block]
                    out[bi*block:(bi+1)*block, bj*block:(bj+1)*block, bk*block:(bk+1)*block] = (
                        mins[bi, bj, bk] + sub_q.astype(np.float64) / levels * (maxs[bi, bj, bk] - mins[bi, bj, bk]))
        return out
    if enc == "adaptive":
        min_bits = int(layout["min_bits"]); max_bits = int(layout["max_bits"]); block = int(layout["block"])
        nb = n // block
        bm_len = (nb*nb*nb + 1) // 2
        bm = np.zeros(nb*nb*nb, dtype=np.uint8)
        for i in range(nb*nb*nb):
            byte = payload[i // 2]
            bm[i] = (byte & 15) if i % 2 == 0 else ((byte >> 4) & 15)
        off = bm_len
        sz = nb * nb * nb * 4
        mins = np.frombuffer(payload[off:off+sz], dtype="<f4").astype(np.float64).reshape(nb, nb, nb); off += sz
        maxs = np.frombuffer(payload[off:off+sz], dtype="<f4").astype(np.float64).reshape(nb, nb, nb); off += sz
        bm3 = bm.reshape(nb, nb, nb)
        out = np.zeros((n, n, n), dtype=np.float64)
        for bi in range(nb):
            for bj in range(nb):
                for bk in range(nb):
                    b = int(bm3[bi, bj, bk]); levels = (1 << b) - 1
                    nvals = block * block * block
                    nbytes = (nvals * b + 7) // 8
                    qs = _unpack_bits(payload[off:off+nbytes], nvals, b).reshape(block, block, block).astype(np.float64)
                    off += nbytes
                    mn = float(mins[bi, bj, bk]); mx = float(maxs[bi, bj, bk])
                    out[bi*block:(bi+1)*block, bj*block:(bj+1)*block, bk*block:(bk+1)*block] = mn + qs / levels * (mx - mn)
        if off > len(payload):
            raise ValueError("truncated adaptive grid payload")
        return out
    raise ValueError(f"unknown grid layout {enc}")


def _make_grid_layout(values: np.ndarray, layout: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any], bytes]:
    vals = np.asarray(values, dtype=np.float64)
    layout = dict(layout)
    if layout.get("encoding", "fp32") == "fp32":
        dec = vals.astype(np.float32).astype(np.float64)
        return dec, layout, _encode_grid_payload(dec, layout)
    if layout.get("encoding") == "fp16":
        dec = vals.astype(np.float16).astype(np.float64)
        return dec, layout, _encode_grid_payload(dec, layout)
    # bits or adaptive: encode then decode to guarantee exact model/payload match
    payload = _encode_grid_payload(vals, layout)
    dec = _decode_grid_payload(vals.shape[0], layout, payload)
    return dec, layout, payload


# ---------------------------------------------------------------------------
# Model classes
# ---------------------------------------------------------------------------
class BaseModel:
    op_name: str = "model"
    type_tag: str = "field"
    family: str = "generic"

    def field(self, P: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def encode_raw(self) -> bytes:
        raise NotImplementedError

    def structure_key(self) -> str:
        return self.op_name

    def field_key(self) -> str:
        return self.structure_key()

    def memory_bytes(self) -> int:
        return 0

    def complexity(self) -> float:
        return float(OP_CONTRACTS.get(self.op_name, {}).get("complexity_weight", 1.0))

    def gpu_features(self) -> Dict[str, Any]:
        return {"family": self.family, "op": self.op_name}

    def lineage_ops(self) -> List[str]:
        return [self.op_name]


class GridModel(BaseModel):
    type_tag = "grid"
    family = "grid"

    def __init__(self, N: int, grid: np.ndarray, layout: Dict[str, Any], payload: bytes,
                 op_name: str = "source_grid", params: Optional[Dict[str, Any]] = None):
        self.N = int(N)
        self.grid = np.asarray(grid, dtype=np.float64)
        self.layout = dict(layout)
        self._payload = bytes(payload)
        self.op_name = op_name
        self.params = dict(params or {})

    def field(self, P: np.ndarray) -> np.ndarray:
        return trilinear(self.grid, P)

    def encode_raw(self) -> bytes:
        meta = {"op": self.op_name, "N": self.N, "layout": self.layout, "params": self.params}
        return _record(meta, [self._payload])

    def structure_key(self) -> str:
        lay = json.dumps(self.layout, sort_keys=True, separators=(",", ":"))
        return f"grid:{self.N}:{lay}:{self.op_name}:{json.dumps(self.params, sort_keys=True)}:up={getattr(self,'_upstream_key','')}"

    def memory_bytes(self) -> int:
        return int(self.grid.size * 8 + self.grid.size * 4)

    def complexity(self) -> float:
        return float(OP_CONTRACTS.get(self.op_name, {}).get("complexity_weight", 1.0)) + math.log2(max(self.N, 2)) * 0.15

    def gpu_features(self) -> Dict[str, Any]:
        enc = self.layout.get("encoding", "fp32")
        fmt = self.params.get("format") if self.op_name == "gpu_pack" else ("fp32" if enc == "fp32" else "fp16" if enc == "fp16" else f"{self.layout.get('bits','8')}b")
        return {"family": "grid", "op": self.op_name, "grid_n": self.N,
                "format": fmt or enc, "encoding": enc, "bytes_per_value": 4 if enc == "fp32" else 2 if enc == "fp16" else max(1, int(self.layout.get("bits", 8)) / 8)}


class VectorModel(BaseModel):
    type_tag = "param"

    def __init__(self, kind: str, kind_meta: Dict[str, Any], values: np.ndarray, bits: int,
                 quant_info: Dict[str, Any], payload: bytes, op_name: str, params: Optional[Dict[str, Any]] = None,
                 value_count: Optional[int] = None):
        self.kind = kind
        self.kind_meta = dict(kind_meta)
        self.values = np.asarray(values, dtype=np.float64)
        self.bits = int(bits)
        self.quant_info = dict(quant_info)
        self._payload = bytes(payload)
        self.family = kind
        self.op_name = op_name
        self.params = dict(params or {})
        self.value_count = int(value_count) if value_count is not None else int(self.values.size)

    def field(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        if self.kind == "poly":
            exps = self.kind_meta["exps"]
            vals = self.values
            out = np.zeros(len(P), dtype=np.float64)
            for (ex, ey, ez), c in zip(exps, vals):
                out += float(c) * (P[:, 0] ** ex) * (P[:, 1] ** ey) * (P[:, 2] ** ez)
            return out
        if self.kind == "fourier":
            terms = self.kind_meta["terms"]
            vals = self.values
            out = np.full(len(P), float(vals[0]), dtype=np.float64)
            for i, (kx, ky, kz, ph) in enumerate(terms):
                out += float(vals[1 + i]) * np.cos(math.pi * (kx * P[:, 0] + ky * P[:, 1] + kz * P[:, 2]) + ph)
            return out
        if self.kind == "rbf":
            n = int(self.kind_meta["n"]); support = float(self.kind_meta["support"])
            vals = self.values
            bias = float(vals[0])
            centers = vals[1:1 + 3 * n].reshape(n, 3)
            weights = vals[1 + 3 * n:1 + 4 * n]
            # chunked distance evaluation
            out = np.full(len(P), bias, dtype=np.float64)
            for j in range(n):
                r = np.linalg.norm(P - centers[j][None, :], axis=1) / max(support, 1e-6)
                q = np.maximum(1.0 - r, 0.0)
                out += weights[j] * (q ** 4) * (4.0 * np.minimum(r, 1.0) + 1.0)
            return out
        if self.kind == "local_taylor":
            cells = int(self.kind_meta["cells"]); exps = self.kind_meta["exps"]
            vals = self.values.reshape(cells * cells * cells, len(exps))
            nc = np.floor((np.clip(P, -HALF, HALF) + HALF) / (2 * HALF) * cells).astype(int)
            nc = np.clip(nc, 0, cells - 1)
            out = np.zeros(len(P), dtype=np.float64)
            for ci in range(cells):
                for cj in range(cells):
                    for ck in range(cells):
                        mask = (nc[:, 0] == ci) & (nc[:, 1] == cj) & (nc[:, 2] == ck)
                        if not np.any(mask):
                            continue
                        cell_id = (ci * cells + cj) * cells + ck
                        center = np.array([-HALF + (ci + 0.5) * 2 * HALF / cells,
                                           -HALF + (cj + 0.5) * 2 * HALF / cells,
                                           -HALF + (ck + 0.5) * 2 * HALF / cells])
                        half = HALF / cells
                        u = (P[mask] - center[None, :]) / max(half, 1e-9)
                        v = np.zeros(np.sum(mask), dtype=np.float64)
                        for (ex, ey, ez), c in zip(exps, vals[cell_id]):
                            v += float(c) * (u[:, 0] ** ex) * (u[:, 1] ** ey) * (u[:, 2] ** ez)
                        out[mask] = v
            return out
        raise ValueError(f"unknown vector kind {self.kind}")

    def encode_raw(self) -> bytes:
        meta = {"op": self.op_name, "kind": self.kind, "kind_meta": self.kind_meta,
                "bits": self.bits, "quant_info": self.quant_info, "params": self.params,
                "value_count": int(self.value_count)}
        return _record(meta, [self._payload])

    def structure_key(self) -> str:
        km = json.dumps(self.kind_meta, sort_keys=True, separators=(",", ":"))
        return f"vec:{self.kind}:{km}:{self.bits}:{self.op_name}:{json.dumps(self.params, sort_keys=True)}:up={getattr(self,'_upstream_key','')}"

    def memory_bytes(self) -> int:
        return int(self.values.size * 8)

    def complexity(self) -> float:
        base = float(OP_CONTRACTS.get(self.op_name, {}).get("complexity_weight", 1.0))
        n = self.values.size
        if self.kind == "rbf":
            n = int(self.kind_meta.get("n", 1))
        return base + 0.12 * math.log2(max(n, 1) + 1)

    def gpu_features(self) -> Dict[str, Any]:
        n = self.values.size if self.kind != "rbf" else int(self.kind_meta.get("n", 1))
        return {"family": self.kind, "op": self.op_name, "param_count": int(n), "bits": self.bits}


class ProceduralModel(BaseModel):
    type_tag = "procedural"
    family = "procedural"

    def __init__(self, prog: pgram.ProcProgram, op_name: str, params: Dict[str, Any], payload: Optional[bytes] = None):
        self.prog = prog
        self.op_name = op_name
        self.params = dict(params)
        self._payload = bytes(payload if payload is not None else pgram.serialize_program(prog))
        self._fn = prog.value_fn()

    def field(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(self._fn(np.asarray(P, dtype=np.float64).reshape(-1, 3)), dtype=np.float64)

    def encode_raw(self) -> bytes:
        meta = {"op": self.op_name, "params": self.params}
        return _record(meta, [self._payload])

    def structure_key(self) -> str:
        h = hashlib.sha256(self._payload).hexdigest()[:16]
        return f"proc:{self.op_name}:{json.dumps(self.params, sort_keys=True)}:{h}"

    def memory_bytes(self) -> int:
        return int(len(self._payload) + len(self.prog.nodes) * 128)

    def complexity(self) -> float:
        return float(OP_CONTRACTS.get(self.op_name, {}).get("complexity_weight", 2.0)) + 0.25 * len(self.prog.nodes)

    def gpu_features(self) -> Dict[str, Any]:
        return {"family": "procedural", "op": self.op_name, "nodes": len(self.prog.nodes),
                "definitions": len(self.prog.definitions)}


class ResidualGridModel(BaseModel):
    op_name = "residual_grid"
    type_tag = "field"
    family = "hybrid_residual_grid"

    def __init__(self, child: BaseModel, residual: GridModel, params: Dict[str, Any]):
        self.child = child; self.residual = residual; self.params = dict(params)

    def field(self, P: np.ndarray) -> np.ndarray:
        return self.child.field(P) + self.residual.field(P)

    def encode_raw(self) -> bytes:
        meta = {"op": self.op_name, "params": self.params}
        return _record(meta, [self.child.encode_raw(), self.residual.encode_raw()])

    def structure_key(self) -> str:
        return f"resgrid:{self.child.structure_key()}:{self.residual.structure_key()}:{json.dumps(self.params, sort_keys=True)}"

    def field_key(self) -> str:
        return f"resgrid_field:{self.child.field_key()}:{self.residual.field_key()}"

    def memory_bytes(self) -> int:
        return self.child.memory_bytes() + self.residual.memory_bytes()

    def complexity(self) -> float:
        return self.child.complexity() + self.residual.complexity() + 0.3 * float(OP_CONTRACTS[self.op_name]["complexity_weight"])

    def gpu_features(self) -> Dict[str, Any]:
        f = self.child.gpu_features(); f["residual_grid"] = self.residual.N; f["op"] = self.op_name
        return f

    def lineage_ops(self) -> List[str]:
        return self.child.lineage_ops() + [self.op_name]


class ResidualSparseModel(BaseModel):
    op_name = "residual_sparse"
    type_tag = "field"
    family = "hybrid_sparse_residual"

    def __init__(self, child: BaseModel, N: int, bits: int, threshold: float,
                 indices: np.ndarray, values: np.ndarray, minv: float, maxv: float,
                 dense_grid: np.ndarray, payload: bytes, params: Dict[str, Any]):
        self.child = child; self.N = int(N); self.bits = int(bits); self.threshold = float(threshold)
        self.indices = np.asarray(indices, dtype=np.uint32); self.values = np.asarray(values, dtype=np.float64)
        self.minv = float(minv); self.maxv = float(maxv); self.dense_grid = np.asarray(dense_grid, dtype=np.float64)
        self._payload = bytes(payload); self.params = dict(params)

    def field(self, P: np.ndarray) -> np.ndarray:
        return self.child.field(P) + trilinear(self.dense_grid, P)

    def encode_raw(self) -> bytes:
        meta = {"op": self.op_name, "params": self.params, "N": self.N, "bits": self.bits,
                "threshold": self.threshold, "nnz": int(len(self.indices)),
                "min": self.minv, "max": self.maxv}
        return _record(meta, [self.child.encode_raw(), self._payload])

    def structure_key(self) -> str:
        return f"ressparse:{self.child.structure_key()}:{self.N}:{self.bits}:{self.threshold}"

    def field_key(self) -> str:
        return f"ressparse|{self.child.field_key()}|{self.N}|{self.bits}|{self.threshold}"

    def memory_bytes(self) -> int:
        return self.child.memory_bytes() + int(self.dense_grid.size * 8 + len(self.indices) * 10)

    def complexity(self) -> float:
        return self.child.complexity() + 1.4

    def gpu_features(self) -> Dict[str, Any]:
        f = self.child.gpu_features(); f.update({"op": self.op_name, "residual_grid": self.N,
                                                  "nnz": int(len(self.indices)), "sparse": True})
        return f

    def lineage_ops(self) -> List[str]:
        return self.child.lineage_ops() + [self.op_name]


class HierarchicalDetailModel(BaseModel):
    op_name = "hierarchical_detail"
    type_tag = "field"
    family = "hybrid_hierarchical"

    def __init__(self, child: BaseModel, levels: List[GridModel], params: Dict[str, Any]):
        self.child = child; self.levels = list(levels); self.params = dict(params)

    def field(self, P: np.ndarray) -> np.ndarray:
        out = self.child.field(P)
        for lv in self.levels:
            out = out + lv.field(P)
        return out

    def encode_raw(self) -> bytes:
        meta = {"op": self.op_name, "params": self.params}
        parts = [self.child.encode_raw()] + [lv.encode_raw() for lv in self.levels]
        return _record(meta, parts)

    def structure_key(self) -> str:
        lv = ",".join(str(lv.N) + ":" + lv.layout.get("encoding", "") + str(lv.layout.get("bits", "")) for lv in self.levels)
        return f"hier:{self.child.structure_key()}:{lv}:{json.dumps(self.params, sort_keys=True)}"

    def field_key(self) -> str:
        return f"hier|{self.child.field_key()}|" + "|".join(lv.field_key() for lv in self.levels)

    def memory_bytes(self) -> int:
        return self.child.memory_bytes() + sum(lv.memory_bytes() for lv in self.levels)

    def complexity(self) -> float:
        return self.child.complexity() + sum(lv.complexity() for lv in self.levels) + 0.8

    def gpu_features(self) -> Dict[str, Any]:
        f = self.child.gpu_features(); f["op"] = self.op_name
        f["hierarchical_levels"] = [lv.N for lv in self.levels]
        return f

    def lineage_ops(self) -> List[str]:
        return self.child.lineage_ops() + [self.op_name]


class LocalResidualPolyModel(BaseModel):
    op_name = "local_residual_poly"
    type_tag = "field"
    family = "hybrid_local_poly"

    def __init__(self, child: BaseModel, cells: int, degree: int, exps: List[Tuple[int, int, int]],
                 values: np.ndarray, bits: int, quant_info: Dict[str, Any], payload: bytes,
                 params: Dict[str, Any]):
        self.child = child; self.cells = int(cells); self.degree = int(degree)
        self.exps = exps; self.values = np.asarray(values, dtype=np.float64)
        self.bits = int(bits); self.quant_info = dict(quant_info); self._payload = bytes(payload)
        self.params = dict(params)

    def _local_field(self, P: np.ndarray) -> np.ndarray:
        cells = self.cells; exps = self.exps
        vals = self.values.reshape(cells * cells * cells, len(exps))
        nc = np.floor((np.clip(P, -HALF, HALF) + HALF) / (2 * HALF) * cells).astype(int)
        nc = np.clip(nc, 0, cells - 1)
        out = np.zeros(len(P), dtype=np.float64)
        for ci in range(cells):
            for cj in range(cells):
                for ck in range(cells):
                    mask = (nc[:, 0] == ci) & (nc[:, 1] == cj) & (nc[:, 2] == ck)
                    if not np.any(mask):
                        continue
                    cell_id = (ci * cells + cj) * cells + ck
                    center = np.array([-HALF + (ci + 0.5) * 2 * HALF / cells,
                                       -HALF + (cj + 0.5) * 2 * HALF / cells,
                                       -HALF + (ck + 0.5) * 2 * HALF / cells])
                    half = HALF / cells
                    u = (P[mask] - center[None, :]) / max(half, 1e-9)
                    v = np.zeros(np.sum(mask), dtype=np.float64)
                    for (ex, ey, ez), c in zip(exps, vals[cell_id]):
                        v += float(c) * (u[:, 0] ** ex) * (u[:, 1] ** ey) * (u[:, 2] ** ez)
                    out[mask] = v
        return out

    def field(self, P: np.ndarray) -> np.ndarray:
        return self.child.field(P) + self._local_field(P)

    def encode_raw(self) -> bytes:
        meta = {"op": self.op_name, "params": self.params, "cells": self.cells, "degree": self.degree,
                "exps": [list(e) for e in self.exps], "bits": self.bits, "quant_info": self.quant_info}
        return _record(meta, [self.child.encode_raw(), self._payload])

    def structure_key(self) -> str:
        return f"localres:{self.child.structure_key()}:{self.cells}:{self.degree}:{self.bits}"

    def field_key(self) -> str:
        return f"localres|{self.child.field_key()}|{self.cells}|{self.degree}|{self.bits}"

    def memory_bytes(self) -> int:
        return self.child.memory_bytes() + int(self.values.size * 8)

    def complexity(self) -> float:
        return self.child.complexity() + 1.6

    def gpu_features(self) -> Dict[str, Any]:
        f = self.child.gpu_features(); f.update({"op": self.op_name, "cells": self.cells, "degree": self.degree})
        return f

    def lineage_ops(self) -> List[str]:
        return self.child.lineage_ops() + [self.op_name]


class DictionaryModel(BaseModel):
    op_name = "dictionary_codec"
    type_tag = "field"
    family = "dictionary_grid"

    def __init__(self, N: int, bits: int, block: int, entropy: str, grid: np.ndarray,
                 parts: List[bytes], params: Dict[str, Any], ndict: int = 0, nblocks: int = 0):
        self.N = int(N); self.bits = int(bits); self.block = int(block); self.entropy = entropy
        self.grid = np.asarray(grid, dtype=np.float64); self._parts = list(parts); self.params = dict(params)
        self.ndict = int(ndict); self.nblocks = int(nblocks)

    def field(self, P: np.ndarray) -> np.ndarray:
        return trilinear(self.grid, P)

    def encode_raw(self) -> bytes:
        meta = {"op": self.op_name, "params": self.params, "N": self.N, "bits": self.bits,
                "block": self.block, "entropy": self.entropy,
                "ndict": self.ndict, "nblocks": self.nblocks}
        return _record(meta, self._parts)

    def structure_key(self) -> str:
        return f"dict:{self.N}:{self.bits}:{self.block}:{self.entropy}:up={getattr(self,'_upstream_key','')}"
        # NB: dictionary patterns are shape-specific; container bytes still measured.

    def memory_bytes(self) -> int:
        return int(self.grid.size * 8 + self.grid.size * 4)

    def complexity(self) -> float:
        return 1.3 + math.log2(max(self.N, 2)) * 0.15

    def gpu_features(self) -> Dict[str, Any]:
        return {"family": "grid_dictionary", "op": self.op_name, "grid_n": self.N,
                "format": f"dict{self.bits}b", "encoding": "bits", "bytes_per_value": self.bits / 8}


class EntropyModel(BaseModel):
    op_name = "entropy_codec"
    type_tag = "field"
    family = "entropy_coded"

    def __init__(self, child: BaseModel, method: str, compressed: Optional[bytes] = None,
                 compressed_payload: Optional[bytes] = None):
        self.child = child; self.method = method
        self._compressed_payload = compressed_payload
        self._compressed = compressed

    def field(self, P: np.ndarray) -> np.ndarray:
        return self.child.field(P)

    def encode_raw(self) -> bytes:
        data = self._compressed if self._compressed is not None else _compress_bytes(self.child.encode_raw(), self.method)
        meta = {"op": self.op_name, "method": self.method}
        return _record(meta, [data])

    def structure_key(self) -> str:
        return f"entropy:{self.method}:{self.child.structure_key()}"

    def field_key(self) -> str:
        return self.child.field_key()

    def memory_bytes(self) -> int:
        return self.child.memory_bytes()

    def complexity(self) -> float:
        return self.child.complexity() + 0.3

    def gpu_features(self) -> Dict[str, Any]:
        f = self.child.gpu_features(); f["op"] = self.op_name; f["entropy"] = self.method
        return f

    def lineage_ops(self) -> List[str]:
        return self.child.lineage_ops() + [self.op_name]


class BlendModel(BaseModel):
    op_name = "blend_hybrid"
    type_tag = "field"
    family = "hybrid_blend"

    def __init__(self, a: BaseModel, b: BaseModel, mode: str, weight: float, params: Dict[str, Any]):
        self.a = a; self.b = b; self.mode = mode; self.weight = float(weight); self.params = dict(params)

    def field(self, P: np.ndarray) -> np.ndarray:
        fa = self.a.field(P); fb = self.b.field(P)
        if self.mode == "weighted":
            return self.weight * fa + (1.0 - self.weight) * fb
        if self.mode == "sum":
            return fa + fb
        if self.mode == "min":
            return np.minimum(fa, fb)
        return np.maximum(fa, fb)

    def encode_raw(self) -> bytes:
        meta = {"op": self.op_name, "params": self.params, "mode": self.mode, "weight": self.weight}
        return _record(meta, [self.a.encode_raw(), self.b.encode_raw()])

    def structure_key(self) -> str:
        return f"blend:{self.mode}:{self.weight}:{self.a.structure_key()}:{self.b.structure_key()}"

    def memory_bytes(self) -> int:
        return self.a.memory_bytes() + self.b.memory_bytes()

    def complexity(self) -> float:
        return self.a.complexity() + self.b.complexity() + 2.0

    def gpu_features(self) -> Dict[str, Any]:
        return {"family": "blend", "op": self.op_name, "mode": self.mode, "components": [self.a.gpu_features(), self.b.gpu_features()]}

    def lineage_ops(self) -> List[str]:
        return sorted(set(self.a.lineage_ops() + self.b.lineage_ops() + [self.op_name]))


# ---------------------------------------------------------------------------
# Compression/decode helpers
# ---------------------------------------------------------------------------
def _compress_bytes(data: bytes, method: str) -> bytes:
    if method == "zlib":
        return zlib.compress(data, 6)
    if method == "huffman":
        if not data:
            return b""
        return ent.huffman_encode(list(data))["data"]
    if method == "arithmetic":
        if not data:
            return b""
        return ent.arithmetic_encode(list(data))["data"]
    if method == "none":
        return data
    raise ValueError(f"unknown entropy method {method}")


def _decompress_bytes(data: bytes, method: str) -> bytes:
    if method == "zlib":
        return zlib.decompress(data)
    if method == "huffman":
        if not data:
            return b""
        return bytes(ent.huffman_decode(data))
    if method == "arithmetic":
        if not data:
            return b""
        return bytes(ent.arithmetic_decode(data))
    if method == "none":
        return data
    raise ValueError(f"unknown entropy method {method}")


def decode_model(raw: bytes) -> BaseModel:
    meta, parts = _parse_record(raw)
    op = meta.get("op")
    if op in ("source_grid", "grid_resample", "quantize_grid", "gpu_pack", "adaptive_quantize_grid", "residual_grid_data", "hierarchical_level"):
        N = int(meta["N"]); layout = dict(meta["layout"]); payload = parts[0]
        grid = _decode_grid_payload(N, layout, payload)
        return GridModel(N, grid, layout, payload, op_name=op, params=meta.get("params", {}))
    if op in ("source_poly", "source_fourier", "source_rbf", "source_local_taylor", "quantize_params"):
        kind = meta["kind"]; bits = int(meta.get("bits", 32))
        info = dict(meta.get("quant_info", {"bits": bits}))
        if "value_count" in meta:
            count = int(meta["value_count"])
        elif bits >= 32:
            count = len(parts[0]) // 4
        else:
            count = (len(parts[0]) * 8) // bits
        vals = _dequantize_vector(parts[0], count, info)
        return VectorModel(kind, meta["kind_meta"], vals, bits, info, parts[0], op_name=op,
                           params=meta.get("params", {}), value_count=count)
    if op in ("source_primitive", "source_structural"):
        prog = pgram.deserialize_program(parts[0])
        return ProceduralModel(prog, op, meta.get("params", {}), payload=parts[0])
    if op == "residual_grid":
        child = decode_model(parts[0]); residual = decode_model(parts[1])
        return ResidualGridModel(child, residual, meta.get("params", {}))
    if op == "residual_sparse":
        child = decode_model(parts[0]); N = int(meta["N"]); bits = int(meta["bits"])
        nnz = int(meta["nnz"]); minv = float(meta["min"]); maxv = float(meta["max"])
        payload = parts[1]
        isz = nnz * 4
        idx = np.frombuffer(payload[:isz], dtype="<u4").astype(np.uint32) if nnz else np.zeros(0, dtype=np.uint32)
        qvals = _dequantize_vector(payload[isz:], nnz, {"bits": bits, "min": minv, "max": maxv, "levels": (1 << bits) - 1})
        dense = np.zeros(N * N * N, dtype=np.float64)
        if nnz:
            dense[idx] = qvals
        dense = dense.reshape(N, N, N)
        return ResidualSparseModel(child, N, bits, float(meta["threshold"]), idx, qvals, minv, maxv,
                                   dense, payload, meta.get("params", {}))
    if op == "hierarchical_detail":
        child = decode_model(parts[0])
        levels = [decode_model(p) for p in parts[1:]]
        return HierarchicalDetailModel(child, levels, meta.get("params", {}))
    if op == "local_residual_poly":
        child = decode_model(parts[0])
        cells = int(meta["cells"]); degree = int(meta["degree"]); exps = [tuple(e) for e in meta["exps"]]
        bits = int(meta["bits"]); info = dict(meta.get("quant_info", {"bits": bits}))
        count = cells * cells * cells * len(exps)
        vals = _dequantize_vector(parts[1], count, info)
        return LocalResidualPolyModel(child, cells, degree, exps, vals, bits, info, parts[1], meta.get("params", {}))
    if op == "dictionary_codec":
        N = int(meta["N"]); bits = int(meta["bits"]); block = int(meta["block"]); entropy = meta["entropy"]
        ndict = int(meta["ndict"]); nblocks = int(meta["nblocks"])
        parts_data = parts
        dict_bytes = parts_data[0]; scales = parts_data[1]; idx_comp = parts_data[2]
        levels = (1 << bits) - 1
        nvals_block = block ** 3
        ndict_q = _unpack_bits(dict_bytes, ndict * nvals_block, bits).reshape(ndict, nvals_block)
        nb3 = nblocks
        sz = nb3 * 4
        mins = np.frombuffer(scales[:sz], dtype="<f4").astype(np.float64)
        maxs = np.frombuffer(scales[sz:2*sz], dtype="<f4").astype(np.float64)
        idx_raw = _decompress_bytes(idx_comp, entropy) if entropy != "none" else idx_comp
        # indices stored uint16 if ndict<65536 else uint32
        idx = np.frombuffer(idx_raw, dtype="<u2" if ndict <= 65536 else "<u4").astype(np.int64)
        nb = N // block
        grid = np.zeros((N, N, N), dtype=np.float64)
        if nblocks == nb ** 3:
            bidx = 0
            for bi in range(nb):
                for bj in range(nb):
                    for bk in range(nb):
                        di = int(idx[bidx])
                        q = ndict_q[di].astype(np.float64)
                        mn = mins[bidx]; mx = maxs[bidx]
                        grid[bi*block:(bi+1)*block, bj*block:(bj+1)*block, bk*block:(bk+1)*block] = (
                            mn + q.reshape(block, block, block) / levels * (mx - mn))
                        bidx += 1
        return DictionaryModel(N, bits, block, entropy, grid, parts, meta.get("params", {}),
                               ndict=ndict, nblocks=nblocks)
    if op == "entropy_codec":
        child_raw = _decompress_bytes(parts[0], meta["method"])
        child = decode_model(child_raw)
        return EntropyModel(child, meta["method"], compressed=parts[0])
    if op == "blend_hybrid":
        return BlendModel(decode_model(parts[0]), decode_model(parts[1]), meta["mode"],
                          float(meta["weight"]), meta.get("params", {}))
    raise ValueError(f"unknown model op {op}")


def serialize_container(model: BaseModel, shape_name: str, algorithm_id: str = "candidate") -> Dict[str, Any]:
    payload = model.encode_raw()
    sha = hashlib.sha256(payload).hexdigest()
    header = {"format": "GEA1", "v": VERSION, "shape": str(shape_name),
              "algorithm": str(algorithm_id), "root_op": model.op_name, "sha256": sha}
    hb = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    body = MAGIC_CONTAINER + struct.pack("<II", VERSION, len(hb)) + hb + payload
    raw = body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
    z = zlib.compress(raw, 6)
    return {"raw": raw, "raw_bytes": len(raw), "zlib_bytes": len(z),
            "header_bytes": 4 + 8 + len(hb), "payload_bytes": len(payload),
            "model_header_bytes": len(payload) - sum(len(p) for p in _parse_record(payload)[1]),
            "sha256": sha, "header": header}


def decode_container(raw: bytes) -> Tuple[Dict[str, Any], BaseModel]:
    raw = bytes(raw)
    if len(raw) < 20 or raw[:4] != MAGIC_CONTAINER:
        raise ValueError("bad GEA1 magic or truncated")
    ver, hlen = struct.unpack_from("<II", raw, 4)
    if ver != VERSION:
        raise ValueError("unsupported GEA1 version")
    if 12 + hlen + 4 > len(raw):
        raise ValueError("bad GEA1 header length")
    body = raw[:-4]
    crc, = struct.unpack_from("<I", raw, len(raw) - 4)
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
        raise ValueError("GEA1 CRC mismatch")
    header = json.loads(raw[12:12 + hlen].decode("utf-8"))
    payload = raw[12 + hlen:-4]
    if hashlib.sha256(payload).hexdigest() != header.get("sha256"):
        raise ValueError("GEA1 payload SHA mismatch")
    model = decode_model(payload)
    return header, model


# ---------------------------------------------------------------------------
# Fitting sources / operations with deterministic cache
# ---------------------------------------------------------------------------
def _eval_fit_points(split: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sp = split
    P = np.concatenate([np.asarray(sp["train"]["P"], dtype=np.float64),
                        np.asarray(sp["train"]["surface_P"], dtype=np.float64),
                        np.asarray(sp["surface_fit"]["P"], dtype=np.float64)], axis=0)
    V = np.concatenate([np.asarray(sp["train"]["V"], dtype=np.float64),
                        np.zeros(len(sp["train"]["surface_P"])),
                        np.asarray(split["_fn"](np.asarray(sp["surface_fit"]["P"], dtype=np.float64)), dtype=np.float64)])
    W = np.concatenate([
        0.55 + 2.3 * np.exp(-(np.asarray(sp["train"]["V"], dtype=np.float64) / 0.085) ** 2),
        np.full(len(sp["train"]["surface_P"]), 1.6),
        np.full(len(sp["surface_fit"]["P"]), 1.2),
    ])
    # de-duplicate very close points by deterministic stride cap
    if len(P) > 720:
        idx = np.linspace(0, len(P) - 1, 720).astype(int)
        P, V, W = P[idx], V[idx], W[idx]
    return P, V, W


def _monomials(degree: int) -> List[Tuple[int, int, int]]:
    exps = []
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            for c in range(degree + 1 - a - b):
                exps.append((a, b, c))
    return exps


def _omp_ridge(X: np.ndarray, y: np.ndarray, max_terms: int, weights: Optional[np.ndarray],
               ridge: float = 1e-5) -> Tuple[List[int], np.ndarray]:
    n, m = X.shape
    if weights is not None:
        sw = np.sqrt(weights)[:, None]
        Xw = X * sw; yw = y * np.sqrt(weights)
    else:
        Xw, yw = X, y
    selected = []
    residual = yw.copy()
    for _ in range(min(max_terms, m)):
        norms = np.maximum(np.linalg.norm(Xw, axis=0), 1e-12)
        corr = np.abs(Xw.T @ residual) / norms
        if selected:
            corr[selected] = -1.0
        j = int(np.argmax(corr))
        if corr[j] < 1e-12:
            break
        selected.append(j)
        Xs = Xw[:, selected]
        A = Xs.T @ Xs + ridge * np.eye(len(selected))
        cs = np.linalg.solve(A, Xs.T @ yw) if np.linalg.cond(A) < 1e12 else np.linalg.lstsq(Xs, yw, rcond=None)[0]
        residual = yw - Xs @ cs
    coef = np.zeros(m)
    if selected:
        Xs = Xw[:, selected]
        A = Xs.T @ Xs + ridge * np.eye(len(selected))
        cs = np.linalg.solve(A, Xs.T @ yw) if np.linalg.cond(A) < 1e12 else np.linalg.lstsq(Xs, yw, rcond=None)[0]
        coef[selected] = cs
    return selected, coef


class GEContext:
    """Deterministic cache and model compiler per dataset."""

    def __init__(self, dataset: Dict[str, Any]):
        self.dataset = dataset
        self.split = dataset["shapes"]
        self.cache: Dict[str, Any] = {}
        self.fit_points_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.grid_ref_cache: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}
        self.node_times: Dict[str, float] = {}
        self.fit_count: Dict[str, int] = {}
        self.cache_hits = 0
        self.gpu_anchor: Dict[str, float] = {}

    def get_split(self, shape: str) -> Dict[str, Any]:
        return self.split[shape]

    def get_fit_points(self, shape: str):
        if shape not in self.fit_points_cache:
            self.fit_points_cache[shape] = _eval_fit_points(self.split[shape])
        return self.fit_points_cache[shape]

    def get_ref_grid(self, shape: str, N: int):
        key = (shape, N)
        if key not in self.grid_ref_cache:
            xs, pts = _grid_coords(N)
            vals = np.asarray(self.split[shape]["_fn"](pts), dtype=np.float64).reshape(N, N, N)
            self.grid_ref_cache[key] = (pts, vals)
        return self.grid_ref_cache[key]

    def _fit_source(self, shape: str, op: str, params: Dict[str, Any]) -> BaseModel:
        split = self.split[shape]
        if op == "source_grid":
            N = int(params["N"])
            _, vals = self.get_ref_grid(shape, N)
            layout = {"encoding": "fp32"}
            dec, layout, payload = _make_grid_layout(vals, layout)
            return GridModel(N, dec, layout, payload, op_name=op, params=params)
        if op == "source_poly":
            degree = int(params["degree"]); terms = int(params["terms"])
            P, V, W = self.get_fit_points(shape)
            exps = _monomials(degree)
            X = np.stack([(P[:, 0] ** e[0]) * (P[:, 1] ** e[1]) * (P[:, 2] ** e[2]) for e in exps], axis=1)
            sel, coef = _omp_ridge(X, V, max_terms=min(terms, len(exps)), weights=W, ridge=1e-5)
            terms_sel = [(exps[j], float(coef[j])) for j in sel if abs(coef[j]) > 1e-9]
            if not terms_sel:
                terms_sel = [(exps[0], 0.0)]
            exps_sel = [e for e, _ in terms_sel]
            raw_vals = np.array([c for _, c in terms_sel], dtype=np.float64)
            dec, payload, info = _quantize_vector(raw_vals, 32)
            meta = {"exps": exps_sel}
            return VectorModel("poly", meta, dec, 32, info, payload, op_name=op, params=params)
        if op == "source_fourier":
            terms = int(params["terms"]); maxfreq = int(params.get("maxfreq", 2))
            P, V, W = self.get_fit_points(shape)
            freqs = []
            for kx in range(-maxfreq, maxfreq + 1):
                for ky in range(-maxfreq, maxfreq + 1):
                    for kz in range(-maxfreq, maxfreq + 1):
                        if kx == ky == kz == 0:
                            continue
                        if abs(kx) + abs(ky) + abs(kz) > maxfreq + 1:
                            continue
                        if (kx, ky, kz) < (0, 0, 0) or (kx == 0 and ky < 0) or (kx == 0 and ky == 0 and kz < 0):
                            continue
                        freqs.append((kx, ky, kz))
            meta_terms = []
            cols = []
            for kx, ky, kz in freqs:
                arg = math.pi * (kx * P[:, 0] + ky * P[:, 1] + kz * P[:, 2])
                cols.append(np.cos(arg)); meta_terms.append((kx, ky, kz, 0.0))
                cols.append(np.sin(arg)); meta_terms.append((kx, ky, kz, math.pi / 2))
            X = np.stack(cols, axis=1)
            sel, coef = _omp_ridge(X, V, max_terms=min(terms, len(meta_terms)), weights=W, ridge=1e-4)
            bias = float(np.average(V, weights=W))
            chosen = [(meta_terms[j], float(coef[j])) for j in sel if abs(coef[j]) > 1e-8]
            raw_vals = np.array([bias] + [c for _, c in chosen], dtype=np.float64)
            terms_sel = [t for t, _ in chosen]
            dec, payload, info = _quantize_vector(raw_vals, 32)
            meta = {"terms": [list(t) for t in terms_sel]}
            return VectorModel("fourier", meta, dec, 32, info, payload, op_name=op, params=params)
        if op == "source_rbf":
            n = int(params["centers"]); support = float(params.get("support", 0.9))
            P, V, W = self.get_fit_points(shape)
            pool = P if len(P) <= 256 else P[np.linspace(0, len(P) - 1, 256).astype(int)]
            centers = [pool[0]]
            d2 = np.sum((pool - centers[0]) ** 2, axis=1)
            for _ in range(1, min(n, len(pool))):
                j = int(np.argmax(d2)); centers.append(pool[j])
                d2 = np.minimum(d2, np.sum((pool - pool[j]) ** 2, axis=1))
            C = np.asarray(centers, dtype=np.float64)
            def kmat(X):
                d = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2) / max(support, 1e-6)
                q = np.maximum(1.0 - d, 0.0)
                return (q ** 4) * (4.0 * np.minimum(d, 1.0) + 1.0)
            Phi = kmat(P)
            A = np.column_stack([np.ones(len(P)), Phi])
            sw = np.sqrt(W)[:, None]
            Aw = A * sw; yw = V * np.sqrt(W)
            G = Aw.T @ Aw + 1e-4 * np.eye(A.shape[1])
            sol = np.linalg.solve(G, Aw.T @ yw) if np.linalg.cond(G) < 1e12 else np.linalg.lstsq(Aw, yw, rcond=None)[0]
            bias = float(sol[0]); weights = sol[1:]
            vals = np.concatenate([[bias], C.reshape(-1), weights])
            dec, payload, info = _quantize_vector(vals, 32)
            meta = {"n": int(len(C)), "support": support}
            return VectorModel("rbf", meta, dec, 32, info, payload, op_name=op, params=params)
        if op == "source_local_taylor":
            cells = int(params["cells"]); degree = int(params["degree"])
            exps = _monomials(degree)
            P, V, W = self.get_fit_points(shape)
            nc = np.clip(np.floor((np.clip(P, -HALF, HALF) + HALF) / (2 * HALF) * cells).astype(int), 0, cells - 1)
            vals = np.zeros((cells * cells * cells, len(exps)), dtype=np.float64)
            for ci in range(cells):
                for cj in range(cells):
                    for ck in range(cells):
                        mask = (nc[:, 0] == ci) & (nc[:, 1] == cj) & (nc[:, 2] == ck)
                        cell_id = (ci * cells + cj) * cells + ck
                        if np.sum(mask) < 4:
                            continue
                        center = np.array([-HALF + (ci + 0.5) * 2 * HALF / cells,
                                           -HALF + (cj + 0.5) * 2 * HALF / cells,
                                           -HALF + (ck + 0.5) * 2 * HALF / cells])
                        half = HALF / cells
                        U = (P[mask] - center[None, :]) / max(half, 1e-9)
                        X = np.stack([(U[:, 0] ** e[0]) * (U[:, 1] ** e[1]) * (U[:, 2] ** e[2]) for e in exps], axis=1)
                        w = W[mask]
                        sw = np.sqrt(w)[:, None]
                        Xw = X * sw; yw = V[mask] * np.sqrt(w)
                        G = Xw.T @ Xw + 1e-3 * np.eye(X.shape[1])
                        sol = np.linalg.solve(G, Xw.T @ yw) if np.linalg.cond(G) < 1e12 else np.linalg.lstsq(Xw, yw, rcond=None)[0]
                        vals[cell_id] = sol
            flat = vals.reshape(-1)
            dec, payload, info = _quantize_vector(flat, 32)
            meta = {"cells": cells, "degree": degree, "exps": exps}
            return VectorModel("local_taylor", meta, dec, 32, info, payload, op_name=op, params=params)
        if op == "source_primitive":
            Pfit, Vfit, Wfit = self.get_fit_points(shape)
            P_surf = np.concatenate([self.split[shape]["surface_fit"]["P"], self.split[shape]["train"]["surface_P"]], axis=0)
            N_surf = np.concatenate([self.split[shape]["surface_fit"]["N"], self.split[shape]["train"]["surface_normal"]], axis=0)
            adapter = pdisc.ShapeAdapter(shape, self.split[shape])
            best = None
            for op_p in prior_pd.PRIMITIVE_FAMILIES:
                try:
                    p0 = prior_pd.initial_fit(op_p, P_surf, N_surf)
                except Exception:
                    p0 = None
                if p0 is None:
                    continue
                f = sg.primitive_value_grad(op_p, p0, Pfit)[0].reshape(-1)
                if not np.all(np.isfinite(f)):
                    continue
                mse = float(np.mean(Wfit * (f - Vfit) ** 2))
                if best is None or mse < best[0]:
                    best = (mse, op_p, p0)
            if best is None:
                b = pgram.ProgramBuilder(); prog = b.build(b.const(0.0), {"name": shape, "strategy": "primitive_fallback"})
            else:
                _, op_p, p0 = best
                if int(params.get("refine", 1)):
                    try:
                        obj = prior_pd.make_fit_objective(adapter, P_surf[:80], N_surf[:80], max_surf=64, max_probe=24)
                        p1, _ = prior_pd.refine_primitive(obj, op_p, p0, passes=1, max_evals=32)
                    except Exception:
                        p1 = p0
                else:
                    p1 = p0
                b = pgram.ProgramBuilder(); node = b.primitive(op_p, tuple(float(x) for x in p1))
                prog = b.build(node, {"name": shape, "strategy": "source_primitive"})
            return ProceduralModel(prog, op, params)
        if op == "source_structural":
            budget = int(params.get("budget", 2)); fold = bool(params.get("fold", True))
            res = pdisc.discover_primitives_strategy(
                self.split[shape], seed=17, include_symmetry=False, include_repetition=fold,
                max_candidates=28, max_primitives=budget)
            return ProceduralModel(res["program"], op, params)
        raise ValueError(f"unknown source {op}")

    def _make_operation(self, shape: str, op: str, params: Dict[str, Any], inputs: List[BaseModel]) -> BaseModel:
        split = self.split[shape]
        if op == "quantize_params":
            child = inputs[0]
            bits = int(params["bits"])
            raw_vals = child.values
            dec, payload, info = _quantize_vector(raw_vals, bits)
            return VectorModel(child.kind, dict(child.kind_meta), dec, bits, info, payload,
                               op_name=op, params=params, value_count=int(dec.size))
        if op == "grid_resample":
            child = inputs[0]; N = int(params["N"])
            pts, _ = self.get_ref_grid(shape, N)
            vals = child.field(pts).reshape(N, N, N)
            layout = {"encoding": "fp32"}
            dec, layout, payload = _make_grid_layout(vals, layout)
            return GridModel(N, dec, layout, payload, op_name=op, params=params)
        if op == "quantize_grid":
            child = inputs[0]
            assert isinstance(child, GridModel), "quantize_grid requires GridModel"
            bits = int(params["bits"]); block = int(params["block"])
            if block <= 0 or child.N % block != 0:
                raise ValueError("block must divide grid N")
            layout = {"encoding": "bits", "bits": bits, "block": block}
            dec, layout, payload = _make_grid_layout(child.grid, layout)
            return GridModel(child.N, dec, layout, payload, op_name=op, params=params)
        if op == "adaptive_quantize_grid":
            child = inputs[0]
            assert isinstance(child, GridModel)
            min_bits = int(params["min_bits"]); max_bits = int(params["max_bits"]); block = int(params["block"])
            if min_bits > max_bits or child.N % block != 0:
                raise ValueError("invalid adaptive quantization")
            layout = {"encoding": "adaptive", "min_bits": min_bits, "max_bits": max_bits, "block": block}
            dec, layout, payload = _make_grid_layout(child.grid, layout)
            return GridModel(child.N, dec, layout, payload, op_name=op, params=params)
        if op == "gpu_pack":
            child = inputs[0]
            assert isinstance(child, GridModel)
            fmt = str(params["format"])
            if fmt == "fp32":
                layout = {"encoding": "fp32"}
            elif fmt == "fp16":
                layout = {"encoding": "fp16"}
            elif fmt == "int8":
                layout = {"encoding": "bits", "bits": 8, "block": 4}
            elif fmt == "int4":
                layout = {"encoding": "bits", "bits": 4, "block": 4}
            else:
                raise ValueError(fmt)
            dec, layout, payload = _make_grid_layout(child.grid, layout)
            return GridModel(child.N, dec, layout, payload, op_name=op, params=params)
        if op == "residual_grid":
            child = inputs[0]; N = int(params["N"]); bits = int(params["bits"]); block = int(params["block"])
            pts, ref = self.get_ref_grid(shape, N)
            res = ref - child.field(pts).reshape(N, N, N)
            layout = {"encoding": "bits", "bits": bits, "block": block}
            dec, layout, payload = _make_grid_layout(res, layout)
            res_model = GridModel(N, dec, layout, payload, op_name="residual_grid_data", params={"N": N, "bits": bits, "block": block})
            return ResidualGridModel(child, res_model, params)
        if op == "residual_sparse":
            child = inputs[0]; N = int(params["N"]); bits = int(params["bits"]); threshold = float(params["threshold"])
            pts, ref = self.get_ref_grid(shape, N)
            res = (ref - child.field(pts).reshape(N, N, N)).reshape(-1)
            minv = float(np.min(res)); maxv = float(np.max(res))
            levels = (1 << bits) - 1
            if maxv - minv < 1e-12:
                maxv = minv + 1e-12
            q = np.clip(np.round((res - minv) / (maxv - minv) * levels), 0, levels).astype(np.uint32)
            vals = minv + q.astype(np.float64) / levels * (maxv - minv)
            keep = np.abs(vals) >= threshold
            idx = np.nonzero(keep)[0].astype(np.uint32)
            qkeep = q[keep]
            qpacked = _pack_bits(qkeep, bits)
            payload = idx.astype("<u4").tobytes() + qpacked
            dense = np.zeros(N * N * N, dtype=np.float64)
            dense[idx] = vals[keep]
            dense = dense.reshape(N, N, N)
            return ResidualSparseModel(child, N, bits, threshold, idx, vals[keep], minv, maxv, dense, payload, params)
        if op == "hierarchical_detail":
            child = inputs[0]; coarse = int(params["coarse"]); fine = int(params["fine"]); bits = int(params["bits"])
            levels = []
            acc_models = [child]
            current = child.field
            for Nlev in [coarse, fine]:
                pts, ref = self.get_ref_grid(shape, Nlev)
                pred = current(pts).reshape(Nlev, Nlev, Nlev)
                res = ref - pred
                layout = {"encoding": "bits", "bits": bits, "block": 4 if Nlev % 4 == 0 else 2}
                dec, layout, payload = _make_grid_layout(res, layout)
                lv = GridModel(Nlev, dec, layout, payload, op_name="hierarchical_level", params={"N": Nlev, "bits": bits})
                levels.append(lv)
                prev_lv = levels
                base_field = child.field
                def current(P, base_field=base_field, prev_lv=tuple(prev_lv)):
                    out = base_field(P)
                    for qlv in prev_lv:
                        out = out + qlv.field(P)
                    return out
            return HierarchicalDetailModel(child, levels, params)
        if op == "local_residual_poly":
            child = inputs[0]; cells = int(params["cells"]); degree = int(params["degree"]); bits = int(params["bits"])
            exps = _monomials(degree)
            P, V, W = self.get_fit_points(shape)
            residual = V - child.field(P)
            nc = np.clip(np.floor((np.clip(P, -HALF, HALF) + HALF) / (2 * HALF) * cells).astype(int), 0, cells - 1)
            coeffs = np.zeros((cells * cells * cells, len(exps)), dtype=np.float64)
            for ci in range(cells):
                for cj in range(cells):
                    for ck in range(cells):
                        mask = (nc[:, 0] == ci) & (nc[:, 1] == cj) & (nc[:, 2] == ck)
                        cell_id = (ci * cells + cj) * cells + ck
                        if np.sum(mask) < 4:
                            continue
                        center = np.array([-HALF + (ci + 0.5) * 2 * HALF / cells,
                                           -HALF + (cj + 0.5) * 2 * HALF / cells,
                                           -HALF + (ck + 0.5) * 2 * HALF / cells])
                        half = HALF / cells
                        U = (P[mask] - center[None, :]) / max(half, 1e-9)
                        X = np.stack([(U[:, 0] ** e[0]) * (U[:, 1] ** e[1]) * (U[:, 2] ** e[2]) for e in exps], axis=1)
                        w = W[mask]; sw = np.sqrt(w)[:, None]
                        Xw = X * sw; yw = residual[mask] * np.sqrt(w)
                        G = Xw.T @ Xw + 1e-3 * np.eye(X.shape[1])
                        sol = np.linalg.solve(G, Xw.T @ yw) if np.linalg.cond(G) < 1e12 else np.linalg.lstsq(Xw, yw, rcond=None)[0]
                        coeffs[cell_id] = sol
            flat = coeffs.reshape(-1)
            dec, payload, info = _quantize_vector(flat, bits)
            return LocalResidualPolyModel(child, cells, degree, exps, dec, bits, info, payload, params)
        if op == "dictionary_codec":
            child = inputs[0]
            assert isinstance(child, GridModel)
            N = child.N; bits = int(params["bits"]); block = int(params["block"]); entropy = str(params["entropy"])
            if N % block != 0:
                raise ValueError("block must divide N")
            grid = child.grid
            nb = N // block
            levels = (1 << bits) - 1
            dict_map: Dict[bytes, int] = {}
            dict_arrays: List[np.ndarray] = []
            indices = np.zeros(nb * nb * nb, dtype=np.uint32)
            mins = np.zeros(nb * nb * nb, dtype=np.float32)
            maxs = np.zeros(nb * nb * nb, dtype=np.float32)
            out = np.zeros_like(grid)
            bidx = 0
            for bi in range(nb):
                for bj in range(nb):
                    for bk in range(nb):
                        sub = grid[bi*block:(bi+1)*block, bj*block:(bj+1)*block, bk*block:(bk+1)*block]
                        mn = float(np.min(sub)); mx = float(np.max(sub))
                        if mx - mn < 1e-12: mx = mn + 1e-12
                        qs = np.clip(np.round((sub - mn) / (mx - mn) * levels), 0, levels).astype(np.uint32)
                        key = _pack_bits(qs.reshape(-1), bits)
                        if key not in dict_map:
                            dict_map[key] = len(dict_arrays)
                            dict_arrays.append(qs.reshape(-1).copy())
                        di = dict_map[key]
                        indices[bidx] = di
                        mins[bidx] = mn; maxs[bidx] = mx
                        out[bi*block:(bi+1)*block, bj*block:(bj+1)*block, bk*block:(bk+1)*block] = (
                            mn + qs.astype(np.float64) / levels * (mx - mn))
                        bidx += 1
            ndict = len(dict_arrays)
            dict_q = np.concatenate(dict_arrays).astype(np.uint32) if ndict else np.zeros(0, dtype=np.uint32)
            dict_bytes = _pack_bits(dict_q, bits)
            scales = mins.astype("<f4").tobytes() + maxs.astype("<f4").tobytes()
            # use uint16 indices to keep stream compact for ndict<65536
            dtype = "<u2" if ndict <= 65536 else "<u4"
            idx_raw = indices.astype(dtype).tobytes()
            idx_comp = _compress_bytes(idx_raw, entropy)
            parts = [dict_bytes, scales, idx_comp]
            return DictionaryModel(N, bits, block, entropy, out, parts, params,
                                   ndict=ndict, nblocks=nb * nb * nb)
        if op == "entropy_codec":
            child = inputs[0]; method = str(params["method"])
            raw_child = child.encode_raw()
            comp = _compress_bytes(raw_child, method)
            return EntropyModel(child, method, compressed=comp, compressed_payload=comp)
        if op == "blend_hybrid":
            a, b = inputs[0], inputs[1]
            return BlendModel(a, b, str(params["mode"]), float(params["weight"]), params)
        raise ValueError(f"unknown operation {op}")

    def compile_node(self, shape: str, op: str, params: Dict[str, Any], inputs: List[BaseModel],
                     input_keys: Tuple[str, ...]) -> BaseModel:
        contract = OP_CONTRACTS[op]
        input_tags = [m.type_tag for m in inputs]
        if not is_type_compatible(input_tags, contract):
            raise TypeError(f"type mismatch for {op}: inputs {input_tags}, requires {contract['inputs']}")
        pkey = json.dumps(params, sort_keys=True, separators=(",", ":"))
        key = f"{shape}|{op}|{pkey}|{'|'.join(input_keys)}"
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        t0 = time.perf_counter()
        if contract["kind"] == "source":
            model = self._fit_source(shape, op, params)
        else:
            model = self._make_operation(shape, op, params, inputs)
        model._upstream_key = "|".join(input_keys)
        self.node_times[op] = self.node_times.get(op, 0.0) + time.perf_counter() - t0
        self.fit_count[op] = self.fit_count.get(op, 0) + 1
        self.cache[key] = model
        return model


# ---------------------------------------------------------------------------
# Fast evaluation and serialization timing
# ---------------------------------------------------------------------------
def fast_metrics(model: BaseModel, split: Dict[str, Any], part: str = "val", sample: int = 64) -> Dict[str, Any]:
    sp = split[part]
    P_s = np.asarray(sp["surface_P"], dtype=np.float64)
    P_f = np.asarray(sp["P"], dtype=np.float64)
    V_f = np.asarray(sp["V"], dtype=np.float64)
    if len(P_s) > sample:
        idx = np.linspace(0, len(P_s) - 1, sample).astype(int); P_s = P_s[idx]
    if len(P_f) > sample:
        idx = np.linspace(0, len(P_f) - 1, sample).astype(int); P_f = P_f[idx]; V_f = V_f[idx]
    fs = np.asarray(model.field(P_s), dtype=np.float64).reshape(-1)
    ff = np.asarray(model.field(P_f), dtype=np.float64).reshape(-1)
    finite_s = bool(np.all(np.isfinite(fs))); finite_f = bool(np.all(np.isfinite(ff)))
    fs_c = np.where(np.isfinite(fs), fs, 1e3)
    ff_c = np.where(np.isfinite(ff), ff, 1e3)
    eps = 1.5e-4
    G = np.zeros_like(P_s)
    for a in range(3):
        d = np.zeros(3); d[a] = eps
        G[:, a] = (np.asarray(model.field(P_s + d), dtype=np.float64).reshape(-1) -
                   np.asarray(model.field(P_s - d), dtype=np.float64).reshape(-1)) / (2 * eps)
    G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=-1e3)
    gn = np.maximum(np.linalg.norm(G, axis=1), 0.05)
    res = np.abs(fs_c) / gn
    confident = np.abs(V_f) >= 0.02
    sign_mis = float(np.mean((ff_c[confident] < 0) != (V_f[confident] < 0))) if np.any(confident) else 0.0
    return {
        "surface_rms": float(np.sqrt(np.mean(res * res))),
        "surface_max": float(np.max(res)),
        "surface_mean": float(np.mean(res)),
        "surface_p95": float(np.percentile(res, 95)),
        "field_rmse": float(np.sqrt(np.mean((ff_c - V_f) ** 2))),
        "field_max": float(np.max(np.abs(ff_c - V_f))),
        "sign_mismatch": sign_mis,
        "nonfinite": int((not finite_s) or (not finite_f)),
        "sample_surface": int(len(P_s)), "sample_field": int(len(P_f)),
    }


def measure_decode(model: BaseModel, shape_name: str, algorithm_id: str = "candidate",
                   repeats: int = 1) -> Dict[str, Any]:
    ser = serialize_container(model, shape_name, algorithm_id)
    raw = ser["raw"]
    times = []
    dec_model = None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        hdr, dec_model = decode_container(raw)
        times.append(time.perf_counter() - t0)
    # verify deterministic decode field on small probe
    P = np.random.default_rng(77).uniform(-0.5, 0.5, size=(16, 3))
    f0 = model.field(P); f1 = dec_model.field(P)
    md = float(np.max(np.abs(f0 - f1))) if np.all(np.isfinite(f1)) else float("inf")
    return {**{k: v for k, v in ser.items() if k != "raw"}, "decode_sec_median": float(np.median(times)),
            "decode_max_abs_diff": md, "decoded": dec_model}


if __name__ == "__main__":
    d = ge_dataset.build_dataset()
    ctx = GEContext(d)
    sp = ctx.get_split("sphere")
    for op, params in [("source_grid", {"N": 16}), ("source_poly", {"degree": 3, "terms": 12}),
                       ("source_fourier", {"terms": 12, "maxfreq": 2}), ("source_rbf", {"centers": 16, "support": 0.9}),
                       ("source_local_taylor", {"cells": 2, "degree": 2}), ("source_primitive", {"refine": 1})]:
        t0 = time.perf_counter(); m = ctx._fit_source("sphere", op, params); dt = time.perf_counter() - t0
        ev = fast_metrics(m, sp, "val")
        dser = measure_decode(m, "sphere", "test")
        print(op, f"{dt:.3f}s", "rms", round(ev["surface_rms"], 4), "bytes", dser["raw_bytes"], "z", dser["zlib_bytes"], "dec", round(dser["decode_sec_median"]*1000, 2), "diff", dser["decode_max_abs_diff"])
    for child_op, params, ops in [
        ("source_poly", {"degree": 3, "terms": 12}, [("quantize_params", {"bits": 8})]),
        ("source_grid", {"N": 24}, [("quantize_grid", {"bits": 8, "block": 4}), ("residual_grid", {"N": 12, "bits": 8, "block": 4}), ("entropy_codec", {"method": "zlib"})]),
        ("source_grid", {"N": 24}, [("quantize_grid", {"bits": 8, "block": 4}), ("dictionary_codec", {"bits": 8, "block": 4, "entropy": "zlib"})]),
        ("source_grid", {"N": 24}, [("gpu_pack", {"format": "int8"}), ("entropy_codec", {"method": "huffman"})]),
        ("source_primitive", {"refine": 1}, [("residual_grid", {"N": 12, "bits": 8, "block": 4})]),
        ("source_grid", {"N": 24}, [("adaptive_quantize_grid", {"min_bits": 4, "max_bits": 8, "block": 4})]),
        ("source_rbf", {"centers": 16, "support": 0.9}, [("residual_sparse", {"N": 12, "bits": 8, "threshold": 0.01}), ("hierarchical_detail", {"coarse": 8, "fine": 16, "bits": 6})]),
    ]:
        t0 = time.perf_counter()
        m = ctx._fit_source("sphere", child_op, params)
        tags = {"source_grid": "grid", "source_poly": "param", "source_rbf": "param", "source_primitive": "procedural"}[child_op]
        key = m.structure_key()
        for o2, p2 in ops:
            m = ctx.compile_node("sphere", o2, p2, [m], (key,))
            key = m.structure_key()
        dt = time.perf_counter() - t0
        ev = fast_metrics(m, sp, "val")
        dr = measure_decode(m, "sphere", "chain")
        print("CHAIN", [o for o, _ in ops], f"{dt:.2f}s", "rms", round(ev["surface_rms"], 4), "bytes", dr["raw_bytes"], "z", dr["zlib_bytes"], "diff", dr["decode_max_abs_diff"])
