#!/usr/bin/env python3
"""Wrappers for existing repository representation adapters (read-only use)
and composite model+residual descriptions for MDL experiments."""
from __future__ import annotations

import copy
import time
import zlib
from typing import Any, Callable, Dict, Optional

import numpy as np

import it_codecs as itc
import compiler as ugc_cp
import representations as ugc_rp


def fit_existing_adapter(split: Dict[str, Any], shape: str, family: str, cfg: Dict[str, Any]):
    t0 = time.perf_counter()
    adapter = ugc_cp.fit_representation_from_split(split, shape, family, dict(cfg))
    return adapter, time.perf_counter() - t0


def wrap_existing_codec(shape: str, adapter: Any, cfg: Dict[str, Any], variant: str = "") -> Dict[str, Any]:
    codec, stats = itc.wrap_existing_adapter(shape, adapter, cfg, variant=variant or None)
    # measure decode time as container parse + deserialize adapter payload
    t0 = time.perf_counter()
    try:
        h, payload = itc.parse_container(codec.raw_container)
        header_ctx = {"family": adapter.family, "shape_name": shape,
                      "config": dict(getattr(adapter, "config", {})),
                      "model_meta": dict(getattr(adapter, "meta", {}))}
        rt = ugc_rp.deserialize_representation(adapter.family, payload, header_ctx)
        decode_sec = time.perf_counter() - t0
        ok = rt is not None
    except Exception:
        decode_sec = None
        ok = False
    return {
        "codec": codec, "serialized": stats, "decode_sec": decode_sec, "decode_ok": ok,
        "parameter_count": int(getattr(adapter, "parameter_count", lambda: 0)()),
        "family": adapter.family, "variant": variant or getattr(adapter, "variant", "adapter"),
    }


class CompositeResidualCodec:
    """Base model field plus a quantized trilinear residual grid."""
    def __init__(self, shape: str, base_codec: Any, residual_grid: np.ndarray,
                 residual_codec: Any, residual_spec: Dict[str, Any], raw_container: bytes,
                 decode_sec: float = 0.0):
        self.shape_name = shape
        self.base = base_codec
        self.residual_grid = residual_grid
        self.residual_codec = residual_codec
        self.residual_spec = residual_spec
        self.raw_container = raw_container
        self.family = "mdl_composite"
        self.variant = getattr(base_codec, "variant", "base") + "+residual"
        self.config = {"base": getattr(base_codec, "family", ""), "residual": residual_spec}
        self.decode_sec = decode_sec
        self._stats = itc.container_stats(raw_container)

    def field(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        return (np.asarray(self.base.field(P), dtype=np.float64).reshape(-1) +
                itc.trilinear_eval(self.residual_grid, P))

    def serialize(self) -> Dict[str, Any]:
        out = dict(self._stats)
        return out


def build_composite_residual(shape: str, base_codec: Any, ref_fn: Callable,
                             residual_n: int = 8, residual_bits: int = 6) -> Dict[str, Any]:
    """Fit and serialize a class-two-part description: base codec + residual grid."""
    t0 = time.perf_counter()
    xs = itc.grid_coords(residual_n)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    ref_vals = np.asarray(ref_fn(pts), dtype=np.float64).reshape(residual_n, residual_n, residual_n)
    base_vals = np.asarray(base_codec.field(pts), dtype=np.float64).reshape(residual_n, residual_n, residual_n)
    residual_grid = ref_vals - base_vals
    rblock = 4 if residual_n % 4 == 0 else 2
    bm = np.full((residual_n // rblock, residual_n // rblock, residual_n // rblock), int(residual_bits), dtype=np.int64)
    renc = itc.wrap_bitpacked_codec(shape, residual_n, bm, values=residual_grid, block=rblock,
                                    family="residual_bitpacked")
    res_codec, res_stats, _ = renc
    # combined complete container wraps both serialized containers as payload
    payload = (len(base_codec.raw_container).to_bytes(4, "little") + base_codec.raw_container +
               len(res_codec.raw_container).to_bytes(4, "little") + res_codec.raw_container)
    raw = itc.make_container(shape, "mdl_composite",
                             f"{base_codec.family}+residual{residual_n}_b{residual_bits}",
                             {"base_family": base_codec.family, "residual_n": residual_n,
                              "residual_bits": residual_bits},
                             payload)
    # decode both to time actual reconstruction
    td = time.perf_counter()
    h, p = itc.parse_container(raw)
    off = 0
    lb = int.from_bytes(p[off:off + 4], "little"); off += 4
    braw = p[off:off + lb]; off += lb
    lr = int.from_bytes(p[off:off + 4], "little"); off += 4
    rraw = p[off:off + lr]
    itc.parse_container(braw)
    itc.parse_container(rraw)
    rdec = itc.parse_and_decode_grid_container(rraw)
    decode_sec = time.perf_counter() - td
    comp = CompositeResidualCodec(shape, base_codec, rdec.grid, res_codec,
                                  {"N": residual_n, "bits": residual_bits, "block": 2},
                                  raw, decode_sec=decode_sec)
    return {"codec": comp, "serialized": comp.serialize(),
            "base_serialized": base_codec.serialize(), "residual_serialized": res_stats,
            "encode_sec": time.perf_counter() - t0, "parameter_count": residual_n ** 3}
