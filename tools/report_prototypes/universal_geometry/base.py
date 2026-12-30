#!/usr/bin/env python3
"""Common representation protocol, deterministic serialization and quantization."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
import time
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DOMAIN_HALF = 0.62
PACK_MAGIC = b"UGR1"
TARGET_SURFACE_RMS = 0.025
TARGET_SURFACE_MAX = 0.09


def zlib_size(raw: bytes) -> int:
    return len(zlib.compress(raw, 6))


def pack_payload(meta: Dict[str, Any], arrays: Dict[str, np.ndarray],
                 dtypes: Optional[Dict[str, str]] = None) -> bytes:
    """Deterministic self-describing binary payload: header JSON + raw arrays.

    All serialized size measurements include this header/metadata, so bytes
    are complete on-disk sizes rather than parameter counts.
    """
    dtypes = dtypes or {}
    entries = []
    blobs = []
    offset = 0
    for name in sorted(arrays):
        a = np.asarray(arrays[name])
        dt = dtypes.get(name)
        if dt is None:
            if a.dtype.kind in ("i", "u", "b"):
                dt = "<i4" if a.dtype.itemsize > 1 else "|u1"
            else:
                dt = "<f4"
        q = np.ascontiguousarray(a.astype(np.dtype(dt), copy=False))
        blob = q.tobytes()
        entries.append({"name": name, "dtype": dt, "shape": list(q.shape),
                        "offset": offset, "bytes": len(blob)})
        blobs.append(blob)
        offset += len(blob)
    header_obj = {"meta": meta, "arrays": entries, "payload_bytes": offset}
    header = json.dumps(header_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    raw = PACK_MAGIC + struct.pack("<I", len(header)) + header + b"".join(blobs)
    return raw


def unpack_payload(raw: bytes) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    if not raw.startswith(PACK_MAGIC):
        raise ValueError("bad UGR1 magic")
    hlen = struct.unpack_from("<I", raw, len(PACK_MAGIC))[0]
    hstart = len(PACK_MAGIC) + 4
    header = json.loads(raw[hstart:hstart + hlen].decode("utf-8"))
    base = hstart + hlen
    arrays = {}
    for ent in header["arrays"]:
        start = base + ent["offset"]
        blob = raw[start:start + ent["bytes"]]
        arrays[ent["name"]] = np.frombuffer(blob, dtype=np.dtype(ent["dtype"])).reshape(ent["shape"]).copy()
    return header["meta"], arrays


class BaseModel:
    family = "base"
    variant = "base"
    capabilities: Dict[str, Any] = {
        "field_query": False, "surface_query": False, "gradient": False,
        "bounds": False, "exact_sdf": False, "topology": False,
        "semantics": "unspecified",
    }
    float_keys: Tuple[str, ...] = ()

    def __init__(self, shape_name: str, config: Dict[str, Any]):
        self.shape_name = str(shape_name)
        self.config = copy.deepcopy(config)
        self.ar: Dict[str, np.ndarray] = {}
        self.meta: Dict[str, Any] = {}
        self.precision = "fp32"
        self.quant_scales: Dict[str, float] = {}
        self.fit_time_sec = 0.0
        self.notes: List[str] = []

    def field(self, P: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def gradient(self, P: np.ndarray, eps: float = 1.0e-4) -> np.ndarray:
        if not self.capabilities.get("field_query", False):
            raise NotImplementedError("representation has no field query")
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        g = np.zeros_like(P)
        for a in range(3):
            d = np.zeros(3); d[a] = eps
            g[:, a] = (self.field(P + d) - self.field(P - d)) / (2.0 * eps)
        return g

    def parameter_count(self) -> int:
        n = 0
        for k, a in self.ar.items():
            a = np.asarray(a)
            if a.dtype.kind in ("f", "i", "u"):
                n += int(a.size)
        return n

    def with_precision(self, mode: str = "fp32") -> "BaseModel":
        if mode not in ("fp32", "fp16", "int16"):
            raise ValueError(f"unknown precision {mode}")
        m = copy.deepcopy(self)
        m.precision = mode
        m.quant_scales = {}
        for k, a in list(m.ar.items()):
            a = np.asarray(a)
            if a.dtype.kind != "f":
                continue
            if mode == "fp32":
                m.ar[k] = a.astype(np.float64)
            elif mode == "fp16":
                m.ar[k] = a.astype(np.float16).astype(np.float64)
                m.ar[k] = np.nan_to_num(m.ar[k], nan=0.0, posinf=0.0, neginf=0.0)
            else:
                mx = float(np.max(np.abs(a))) if a.size else 0.0
                scale = mx / 32767.0 if mx > 1e-12 else 1.0
                q = np.clip(np.round(a / scale), -32767, 32767) * scale
                m.ar[k] = q.astype(np.float64)
                m.quant_scales[k] = scale
        return m

    def payload(self) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, str]]:
        meta = {
            "family": self.family, "variant": self.variant, "shape": self.shape_name,
            "config": self.config, "precision": self.precision,
            "quant_scales": self.quant_scales, "meta": self.meta,
            "capabilities": self.capabilities, "notes": self.notes,
        }
        arrays: Dict[str, np.ndarray] = {}
        dtypes: Dict[str, str] = {}
        for k, a in self.ar.items():
            arr = np.asarray(a)
            if arr.dtype.kind in ("i", "u", "b"):
                arrays[k] = arr
                dtypes[k] = "<i4" if arr.dtype.itemsize > 1 else "|u1"
            else:
                if self.precision == "fp16":
                    arrays[k] = arr.astype(np.float16)
                    dtypes[k] = "<f2"
                elif self.precision == "int16":
                    scale = self.quant_scales.get(k, 1.0)
                    q = np.round(arr / max(scale, 1e-12)).clip(-32767, 32767)
                    arrays[k] = q.astype(np.int16)
                    dtypes[k] = "<i2"
                else:
                    arrays[k] = arr.astype(np.float32)
                    dtypes[k] = "<f4"
        return meta, arrays, dtypes

    def serialize(self) -> Dict[str, Any]:
        meta, arrays, dtypes = self.payload()
        raw = pack_payload(meta, arrays, dtypes)
        zb = zlib.compress(raw, 6)
        return {
            "raw": raw, "zlib": zb, "raw_bytes": len(raw), "zlib_bytes": len(zb),
            "header_bytes": len(pack_payload(meta, {}, {})),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "parameter_count": self.parameter_count(),
            "precision": self.precision,
        }

    def ops_estimate(self) -> Dict[str, Any]:
        return {"formula": "not_specified", "estimated_flops_per_eval": None}

    def bounds(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Fitted/query domain bounding box for models that claim bounds."""
        if not self.capabilities.get("bounds", False):
            return None
        if "controls" in self.ar and np.asarray(self.ar["controls"]).size:
            c = np.asarray(self.ar["controls"], dtype=np.float64).reshape(-1, 3)
            return c.min(axis=0), c.max(axis=0)
        if "lo" in self.ar and "hi" in self.ar and len(self.ar["lo"]):
            lo = np.asarray(self.ar["lo"], dtype=np.float64).reshape(-1, 3)
            hi = np.asarray(self.ar["hi"], dtype=np.float64).reshape(-1, 3)
            return lo.min(axis=0), hi.max(axis=0)
        if "centers" in self.ar and "half" in self.ar and len(self.ar["centers"]):
            c = np.asarray(self.ar["centers"], dtype=np.float64).reshape(-1, 3)
            h = np.asarray(self.ar["half"], dtype=np.float64).reshape(3)
            return c.min(axis=0) - h, c.max(axis=0) + h
        box = np.array([-DOMAIN_HALF, -DOMAIN_HALF, -DOMAIN_HALF], dtype=np.float64)
        return box, -box


def fd_gradient(fn, P: np.ndarray, eps: float = 1.0e-4) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    g = np.zeros_like(P)
    for a in range(3):
        d = np.zeros(3); d[a] = eps
        g[:, a] = (fn(P + d) - fn(P - d)) / (2.0 * eps)
    return g


def normalize_rows(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), eps)


def safe_nanmean(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if x.size else float("nan")


def safe_nanmax(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.max(x)) if x.size else float("nan")
