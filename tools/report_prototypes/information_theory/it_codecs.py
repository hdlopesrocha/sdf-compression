#!/usr/bin/env python3
"""Information-aware geometry codecs and deterministic ITG1 container.

Implements:
  * trilinear grid field codec with per-block quantization metadata;
  * raw float32, zlib, canonical Huffman, static arithmetic, context-Huffman,
    spatial-predictive residual, hierarchical multi-resolution residual and
    repeated-block dictionary codings;
  * adaptive/bit-allocated quantization with per-block bit-depth maps;
  * deterministic ITG1 container (magic/version/header JSON/payload/CRC32)
    with separate raw and zlib-6 complete byte accounting;
  * read-only wrapping of existing repository representation adapters.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import time
import zlib
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from entropy import (
    shannon_entropy, conditional_entropy, huffman_encode, huffman_decode,
    arithmetic_encode, arithmetic_decode, context_huffman_encode,
    context_huffman_decode_streams, _uvarint, _read_uvarint, BitWriter, BitReader,
)

DOMAIN_HALF = 0.62
MAGIC = b"ITG1"
VERSION = 1


# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------
def make_container(shape: str, family: str, variant: str, config: Dict[str, Any],
                   payload: bytes, extra_header: Optional[Dict[str, Any]] = None) -> bytes:
    header = {
        "format": "ITG1", "version": VERSION, "shape": str(shape),
        "family": str(family), "variant": str(variant),
        "config": config, "payload_bytes": len(payload),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
    }
    if extra_header:
        header.update(extra_header)
    hb = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    body = MAGIC + struct.pack("<I", len(hb)) + hb + payload
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def parse_container(raw: bytes) -> Tuple[Dict[str, Any], bytes]:
    raw = bytes(raw)
    if len(raw) < 12 or raw[:4] != MAGIC:
        raise ValueError("bad ITG1 magic or truncated header")
    hlen = struct.unpack_from("<I", raw, 4)[0]
    if hlen <= 0 or 8 + hlen + 4 > len(raw):
        raise ValueError("invalid ITG1 header length")
    body = raw[:-4]
    expected = struct.unpack_from("<I", raw, len(raw) - 4)[0]
    if expected != (zlib.crc32(body) & 0xFFFFFFFF):
        raise ValueError("ITG1 CRC32 mismatch")
    header = json.loads(raw[8:8 + hlen].decode("utf-8"))
    payload = raw[8 + hlen:-4]
    if len(payload) != int(header.get("payload_bytes", -1)):
        raise ValueError("ITG1 payload length mismatch")
    if hashlib.sha256(payload).hexdigest() != header.get("payload_sha256"):
        raise ValueError("ITG1 payload SHA-256 mismatch")
    return header, payload


def container_stats(raw: bytes) -> Dict[str, Any]:
    header, payload = parse_container(raw)
    hb_len = len(raw) - len(payload) - 12
    z = zlib.compress(raw, 6)
    return {
        "raw_bytes": len(raw), "zlib_bytes": len(z),
        "header_bytes": int(hb_len), "payload_bytes": len(payload),
        "raw_bits": len(raw) * 8, "zlib_bits": len(z) * 8,
        "container_sha256": hashlib.sha256(raw).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Trilinear grid fields
# ---------------------------------------------------------------------------
def grid_coords(n: int, half: float = DOMAIN_HALF) -> np.ndarray:
    return np.linspace(-half, half, int(n))


def sample_grid(fn: Callable[[np.ndarray], np.ndarray], n: int, half: float = DOMAIN_HALF) -> np.ndarray:
    xs = grid_coords(n, half)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    vals = np.asarray(fn(pts), dtype=np.float64).reshape(n, n, n)
    if not np.all(np.isfinite(vals)):
        raise ValueError("non-finite reference field on grid")
    return vals


def trilinear_eval(grid: np.ndarray, P: np.ndarray, half: float = DOMAIN_HALF) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    if len(P) == 0:
        return np.zeros(0, dtype=np.float64)
    n = grid.shape[0]
    u = (np.clip(P, -half, half) + half) / (2.0 * half) * (n - 1)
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


def grid_gradient_fn(grid: np.ndarray, half: float = DOMAIN_HALF, eps: float = 1e-4):
    def grad(P):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        G = np.zeros_like(P)
        for a in range(3):
            d = np.zeros(3); d[a] = eps
            G[:, a] = (trilinear_eval(grid, P + d, half) - trilinear_eval(grid, P - d, half)) / (2.0 * eps)
        return G
    return grad


# ---------------------------------------------------------------------------
# Block quantization
# ---------------------------------------------------------------------------
def _valid_block_size(n: int) -> int:
    for b in (4, 2, 1):
        if n % b == 0:
            return b
    return 1


def quantize_blocks(values: np.ndarray, bits_map: np.ndarray, block: int) -> Dict[str, Any]:
    """Per-block min/max affine quantization of a grid.

    values: (N,N,N); bits_map: (N/block)^3 integer bit depths.
    Returns q grid (uint16), mins, maxs, bits_map, and exact dequantized grid.
    """
    n = values.shape[0]
    if n % block:
        raise ValueError("block must divide grid resolution")
    nb = n // block
    bm = np.broadcast_to(np.asarray(bits_map, dtype=np.int64), (nb, nb, nb)).copy()
    q = np.zeros(values.shape, dtype=np.uint16)
    decoded = np.zeros_like(values, dtype=np.float64)
    mins = np.zeros((nb, nb, nb), dtype=np.float64)
    maxs = np.zeros((nb, nb, nb), dtype=np.float64)
    for bi in range(nb):
        for bj in range(nb):
            for bk in range(nb):
                b = int(bm[bi, bj, bk])
                if b < 1 or b > 16:
                    raise ValueError(f"invalid block bits {b}")
                sub = values[bi * block:(bi + 1) * block,
                             bj * block:(bj + 1) * block,
                             bk * block:(bk + 1) * block]
                mn = float(np.min(sub)); mx = float(np.max(sub))
                if mx - mn < 1e-12:
                    mx = mn + 1e-12
                levels = (1 << b) - 1
                qs = np.clip(np.round((sub - mn) / (mx - mn) * levels), 0, levels).astype(np.uint16)
                q[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block, bk * block:(bk + 1) * block] = qs
                dec = mn + qs.astype(np.float64) / levels * (mx - mn)
                decoded[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block, bk * block:(bk + 1) * block] = dec
                mins[bi, bj, bk] = mn; maxs[bi, bj, bk] = mx
    return {"q": q, "mins": mins, "maxs": maxs, "bits_map": bm, "block": int(block),
            "N": int(n), "decoded": decoded}


def dequantize_blocks(q: np.ndarray, mins: np.ndarray, maxs: np.ndarray,
                      bits_map: np.ndarray, block: int) -> np.ndarray:
    n = q.shape[0]; nb = n // block
    out = np.zeros(q.shape, dtype=np.float64)
    for bi in range(nb):
        for bj in range(nb):
            for bk in range(nb):
                b = int(bits_map[bi, bj, bk]); levels = (1 << b) - 1
                sub = q[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block,
                        bk * block:(bk + 1) * block].astype(np.float64)
                out[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block,
                    bk * block:(bk + 1) * block] = mins[bi, bj, bk] + sub / levels * (maxs[bi, bj, bk] - mins[bi, bj, bk])
    return out


def quantize_uniform(values: np.ndarray, bits: int) -> Dict[str, Any]:
    """Uniform global affine quantization of a grid (for entropy/predictor tests)."""
    bits = int(bits)
    if bits < 1 or bits > 16:
        raise ValueError(f"invalid bits {bits}")
    mn = float(np.min(values)); mx = float(np.max(values))
    if mx - mn < 1e-12:
        mx = mn + 1e-12
    levels = (1 << bits) - 1
    q = np.clip(np.round((values - mn) / (mx - mn) * levels), 0, levels).astype(np.uint16)
    decoded = mn + q.astype(np.float64) / levels * (mx - mn)
    n = values.shape[0]
    return {"q": q, "min": mn, "max": mx, "bits": bits, "levels": levels,
            "scale": (mx - mn) / levels, "decoded": decoded, "N": int(n)}


def quantize_global_adaptive(values: np.ndarray, bits_map: np.ndarray, block: int) -> Dict[str, Any]:
    """Global affine scale with per-block discrete bit depths (adaptive precision)."""
    n = values.shape[0]
    if n % block:
        raise ValueError("block must divide N")
    nb = n // block
    bm = np.asarray(bits_map, dtype=np.int64)
    if bm.shape != (nb, nb, nb):
        raise ValueError("bits_map shape mismatch")
    mn = float(np.min(values)); mx = float(np.max(values))
    if mx - mn < 1e-12:
        mx = mn + 1e-12
    q = np.zeros(values.shape, dtype=np.uint16)
    decoded = np.zeros_like(values, dtype=np.float64)
    for bi in range(nb):
        for bj in range(nb):
            for bk in range(nb):
                b = int(bm[bi, bj, bk]); levels = (1 << b) - 1
                sub = values[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block,
                             bk * block:(bk + 1) * block]
                qs = np.clip(np.round((sub - mn) / (mx - mn) * levels), 0, levels).astype(np.uint16)
                q[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block,
                  bk * block:(bk + 1) * block] = qs
                decoded[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block,
                        bk * block:(bk + 1) * block] = mn + qs.astype(np.float64) / levels * (mx - mn)
    return {"q": q, "min": mn, "max": mx, "bits_map": bm, "block": int(block),
            "N": int(n), "decoded": decoded}


def _meta_bytes(mins: np.ndarray, maxs: np.ndarray, bits_map: np.ndarray, block: int, n: int,
                scale_mode: str = "block", global_min: float = 0.0, global_max: float = 1.0,
                global_bits: int = 8) -> bytes:
    bm = np.asarray(bits_map, dtype=np.uint8)
    if scale_mode == "global":
        raw = b"G" + struct.pack("<IIIf", n, block, int(global_bits), global_min) + struct.pack("<f", global_max)
    elif scale_mode == "global_adaptive":
        raw = (b"A" + struct.pack("<IIIf", n, block, bm.shape[0], global_min) + struct.pack("<f", global_max) + bm.tobytes())
    else:
        raw = (b"B" + struct.pack("<III", n, block, bm.shape[0]) +
               mins.astype("<f4").tobytes() + maxs.astype("<f4").tobytes() + bm.tobytes())
    return zlib.compress(raw, 6)


def _read_meta(buf: bytes, off: int) -> Tuple[Dict[str, Any], int]:
    ln, = struct.unpack_from("<I", buf, off); off += 4
    raw = zlib.decompress(buf[off:off + ln]); off += ln
    mode = chr(raw[0])
    if mode == "G":
        n, block, gb = struct.unpack_from("<III", raw, 1)
        gmin, gmax = struct.unpack_from("<ff", raw, 13)
        nb = n // block
        bm = np.full((nb, nb, nb), gb, dtype=np.int64)
        mins = np.full((nb, nb, nb), float(gmin), dtype=np.float64)
        maxs = np.full((nb, nb, nb), float(gmax), dtype=np.float64)
        return {"N": int(n), "block": int(block), "mins": mins, "maxs": maxs,
                "bits_map": bm, "scale_mode": "global",
                "global_min": float(gmin), "global_max": float(gmax), "global_bits": int(gb)}, off
    if mode == "A":
        n, block, nb = struct.unpack_from("<III", raw, 1)
        gmin, gmax = struct.unpack_from("<ff", raw, 13)
        nb3 = nb ** 3
        bm = np.frombuffer(raw[21:21 + nb3], dtype=np.uint8).astype(np.int64).reshape(nb, nb, nb)
        mins = np.full((nb, nb, nb), float(gmin), dtype=np.float64)
        maxs = np.full((nb, nb, nb), float(gmax), dtype=np.float64)
        return {"N": int(n), "block": int(block), "mins": mins, "maxs": maxs,
                "bits_map": bm, "scale_mode": "global_adaptive",
                "global_min": float(gmin), "global_max": float(gmax)}, off
    n, block, nb = struct.unpack_from("<III", raw, 1); pos = 13
    nb3 = nb ** 3
    mins = np.frombuffer(raw[pos:pos + 4 * nb3], dtype="<f4").astype(np.float64).reshape(nb, nb, nb); pos += 4 * nb3
    maxs = np.frombuffer(raw[pos:pos + 4 * nb3], dtype="<f4").astype(np.float64).reshape(nb, nb, nb); pos += 4 * nb3
    bm = np.frombuffer(raw[pos:pos + nb3], dtype=np.uint8).astype(np.int64).reshape(nb, nb, nb)
    return {"N": int(n), "block": int(block), "mins": mins, "maxs": maxs,
            "bits_map": bm, "scale_mode": "block"}, off


def _dequantize_for_meta(q: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    if meta.get("scale_mode") in ("global", "global_adaptive"):
        block = int(meta["block"]); n = int(meta["N"]); nb = n // block
        bm = np.asarray(meta["bits_map"], dtype=np.int64)
        gmin = float(meta["global_min"]); gmax = float(meta["global_max"])
        out = np.zeros(q.shape, dtype=np.float64)
        if meta["scale_mode"] == "global":
            levels = (1 << int(meta.get("global_bits", int(bm.reshape(-1)[0])))) - 1
            return gmin + q.astype(np.float64) / levels * (gmax - gmin)
        for bi in range(nb):
            for bj in range(nb):
                for bk in range(nb):
                    levels = (1 << int(bm[bi, bj, bk])) - 1
                    sub = q[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block,
                            bk * block:(bk + 1) * block].astype(np.float64)
                    out[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block,
                        bk * block:(bk + 1) * block] = gmin + sub / levels * (gmax - gmin)
        return out
    return dequantize_blocks(q, meta["mins"], meta["maxs"], meta["bits_map"], meta["block"])


# ---------------------------------------------------------------------------
# Block-local spatial predictors on q
# ---------------------------------------------------------------------------
def _block_view(q: np.ndarray, block: int):
    n = q.shape[0]; nb = n // block
    return q.reshape(nb, block, nb, block, nb, block)


def predictor_transform(q: np.ndarray, block: int, predictor: str) -> Tuple[np.ndarray, int]:
    """Causal full-grid predictor transform of quantized values (lossless)."""
    n = q.shape[0]
    qi = q.astype(np.int32)
    if predictor == "none":
        res = qi.copy()
    elif predictor == "delta_x":
        res = qi.copy(); res[1:, :, :] -= qi[:-1, :, :]
    elif predictor == "delta_y":
        res = qi.copy(); res[:, 1:, :] -= qi[:, :-1, :]
    elif predictor == "delta_z":
        res = qi.copy(); res[:, :, 1:] -= qi[:, :, :-1]
    elif predictor == "delta_linear":
        flat = qi.reshape(-1)
        res = flat.copy(); res[1:] = flat[1:] - flat[:-1]
        res = res.reshape(n, n, n)
    else:
        raise ValueError(f"unknown predictor {predictor}")
    return res.reshape(n, n, n), int(np.max(np.abs(res))) if res.size else 0


def predictor_inverse(res: np.ndarray, block: int, predictor: str) -> np.ndarray:
    n = res.shape[0]
    ri = res.astype(np.int32)
    if predictor == "none":
        out = ri
    elif predictor == "delta_x":
        out = np.cumsum(ri, axis=0, dtype=np.int32)
    elif predictor == "delta_y":
        out = np.cumsum(ri, axis=1, dtype=np.int32)
    elif predictor == "delta_z":
        out = np.cumsum(ri, axis=2, dtype=np.int32)
    elif predictor == "delta_linear":
        out = np.cumsum(ri.reshape(-1), dtype=np.int32).reshape(n, n, n)
    else:
        raise ValueError(predictor)
    return out.reshape(n, n, n).astype(np.uint16)


def _zigzag(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    return np.where(x >= 0, 2 * x, -2 * x - 1).astype(np.int64)


def _unzigzag(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.int64)
    return np.where((z & 1) == 0, z // 2, -(z // 2) - 1)


# ---------------------------------------------------------------------------
# Entropy coding of q symbols
# ---------------------------------------------------------------------------
def _encode_symbol_stream(symbols: List[int], entropy: str, contexts: Optional[List[int]] = None) -> Dict[str, Any]:
    if entropy == "zlib":
        # store zigzag symbols as compact uint16 stream (or uint32 if needed)
        mx = max(symbols) if symbols else 0
        arr = np.asarray(symbols, dtype=np.uint32 if mx > 65535 else np.uint16)
        raw = arr.tobytes()
        z = zlib.compress(raw, 6)
        return {"data": z, "kind": "zlib", "symbol_stream_raw_bytes": len(raw),
                "bitstream_bytes": len(z), "table_bytes": 0}
    if entropy == "huffman":
        enc = huffman_encode(symbols)
        return {"data": enc["data"], "kind": "huffman", "bitstream_bytes": enc["bitstream_bytes"],
                "table_bytes": enc["table_bytes"], "entropy_bits": enc["entropy_bits"]}
    if entropy == "arithmetic":
        enc = arithmetic_encode(symbols)
        return {"data": enc["data"], "kind": "arithmetic", "bitstream_bytes": enc["bitstream_bytes"],
                "table_bytes": enc["table_bytes"], "entropy_bits": enc.get("entropy_bits")}
    if entropy == "context_huffman":
        if contexts is None:
            raise ValueError("contexts required for context_huffman")
        enc = context_huffman_encode(symbols, contexts)
        return {"data": enc["data"], "kind": "context_huffman", "bitstream_bytes": enc["bitstream_bytes"],
                "table_bytes": enc["table_bytes"], "n_contexts": enc["n_contexts"]}
    raise ValueError(f"unknown entropy coder {entropy}")


def _decode_symbol_stream(blob: bytes, kind: str, n_symbols: int,
                          contexts: Optional[List[int]] = None) -> List[int]:
    if kind == "zlib":
        return np.frombuffer(zlib.decompress(blob), dtype=np.uint16).astype(np.int64).tolist() if n_symbols else []
    if kind == "huffman":
        return huffman_decode(blob)
    if kind == "arithmetic":
        return arithmetic_decode(blob)
    if kind == "context_huffman":
        if contexts is None:
            raise ValueError("contexts required")
        groups = context_huffman_decode_streams(blob)
        # contexts are known here (self-contained payload context stream);
        # pop in order from context-specific lists
        pos = {k: 0 for k in groups}
        out = []
        for c in contexts:
            i = pos.get(c, 0)
            lst = groups.get(c, [])
            if i >= len(lst):
                raise ValueError("context stream exhausted")
            out.append(lst[i]); pos[c] = i + 1
        return out
    raise ValueError(kind)


def _context_sequence_for_q(q: np.ndarray, block: int, levels: np.ndarray) -> List[int]:
    """Contexts derived causally from previously decoded q within each block.

    Because q is lossless under the residual transform, the encoder can derive
    the exact same context sequence the decoder will compute from previously
    reconstructed q symbols. Context = 4-bin magnitude bucket of previous q
    in block raster order (z fastest, then y, then x).
    """
    n = q.shape[0]; nb = n // block
    qb = q.reshape(nb, block, nb, block, nb, block)
    seq = np.transpose(qb, (0, 2, 4, 1, 3, 5)).reshape(nb * nb * nb, block ** 3)
    lev = np.repeat(levels.reshape(-1), block ** 3)
    ctx = np.zeros_like(seq, dtype=np.int64)
    for t in range(seq.shape[1]):
        if t == 0:
            prev = np.zeros(seq.shape[0], dtype=np.int64)
        else:
            prev = seq[:, t - 1].astype(np.int64)
        l = np.maximum(lev.astype(np.int64), 1)
        ctx[:, t] = np.minimum(3, (prev * 4) // (l + 1))
    return ctx.reshape(-1).tolist()


# ---------------------------------------------------------------------------
# Grid codec: encode/decode complete payload
# ---------------------------------------------------------------------------
def _levels_map(bits_map: np.ndarray) -> np.ndarray:
    return (1 << np.asarray(bits_map, dtype=np.int64)) - 1


def encode_quantized_codec(values: np.ndarray, *, bits: Optional[int] = None,
                           bits_map: Optional[np.ndarray] = None, block: Optional[int] = None,
                           predictor: str = "none", entropy: str = "huffman",
                           context_coding: bool = False,
                           sparse_residual_threshold: int = 0,
                           scale_mode: str = "global",
                           name: str = "grid") -> Dict[str, Any]:
    """Encode a grid field and return payload + metadata + decoded grid."""
    t0 = time.perf_counter()
    n = values.shape[0]
    if block is None:
        block = _valid_block_size(n)
    nb = n // block
    if scale_mode == "global_adaptive":
        if bits_map is None:
            raise ValueError("bits_map required for global_adaptive scale mode")
        quant = quantize_global_adaptive(values, bits_map, block)
        bm = np.asarray(bits_map, dtype=np.int64)
        gmin = float(quant["min"]); gmax = float(quant["max"]); gbits = 0
    elif scale_mode == "global":
        if bits is None:
            raise ValueError("bits required for global scale mode")
        quant = quantize_uniform(values, int(bits))
        bm = np.full((nb, nb, nb), int(bits), dtype=np.int64)
        gmin = float(quant["min"]); gmax = float(quant["max"]); gbits = int(bits)
    else:
        if bits_map is None:
            if bits is None:
                raise ValueError("bits or bits_map required")
            bm = np.full((nb, nb, nb), int(bits), dtype=np.int64)
        else:
            bm = np.asarray(bits_map, dtype=np.int64)
        quant = quantize_blocks(values, bm, block)
        gmin = 0.0; gmax = 1.0; gbits = 0
    q = quant["q"]
    res, max_abs = predictor_transform(q, block, predictor)
    zig = _zigzag(res)
    levels = _levels_map(bm)
    # Optional sparse residual: zero small residuals and store nonzero list+mask;
    # here sparse applies to residual values by setting |res| <= thr to zero.
    sparse_meta = None
    if sparse_residual_threshold and sparse_residual_threshold > 0:
        mask = np.abs(res) > int(sparse_residual_threshold)
        # keep residual magnitudes for nonzero; map mask to zero residual
        res_sparse = np.where(mask, res, 0)
        zig = _zigzag(res_sparse)
        mask_pack = np.packbits(mask.reshape(-1).astype(np.uint8)).tobytes()
        nz = zig.reshape(-1)[mask.reshape(-1)]
        sparse_meta = {"threshold": int(sparse_residual_threshold), "mask_bytes": mask_pack,
                       "nonzero_count": int(np.sum(mask)), "total_count": int(mask.size)}
        symbols = nz.astype(np.int64).tolist()
    else:
        symbols = zig.reshape(-1).astype(np.int64).tolist()
    contexts = None
    if entropy == "context_huffman":
        contexts = []
        prev = 0
        for sym in symbols:
            contexts.append(min(3, int(prev).bit_length() // 2))
            prev = sym
    enc = _encode_symbol_stream(symbols, entropy, contexts=contexts)
    if scale_mode in ("global", "global_adaptive"):
        mins_dummy = np.zeros((nb, nb, nb)); maxs_dummy = np.ones((nb, nb, nb))
        meta = _meta_bytes(mins_dummy, maxs_dummy, bm, block, n, scale_mode, gmin, gmax, gbits)
    else:
        meta = _meta_bytes(quant["mins"], quant["maxs"], bm, block, n, "block")
    payload = bytearray()
    nctx_val = int(max(contexts) + 1) if contexts else 0
    payload += struct.pack("<IIII", n, block, nb, nctx_val)
    payload += struct.pack("<I", len(meta)) + meta
    # predictor/entropy flags + sparse info + stream
    flags = {"predictor": predictor, "entropy": entropy,
             "sparse": sparse_meta is not None,
             "context_coding": bool(context_coding)}
    fb = json.dumps(flags, sort_keys=True, separators=(",", ":")).encode()
    payload += struct.pack("<I", len(fb)) + fb
    if sparse_meta is not None:
        mb = sparse_meta["mask_bytes"]
        payload += struct.pack("<III", sparse_meta["threshold"], len(mb), sparse_meta["nonzero_count"])
        payload += mb
    payload += struct.pack("<II", len(enc["data"]), len(symbols))
    payload += enc["data"]
    payload_bytes = bytes(payload)
    wbits = _estimator_bits(q, bm, predictors=predictor)
    return {
        "payload": payload_bytes, "name": name, "n": n, "block": block, "bits_map": bm,
        "min_bits": int(np.min(bm)), "max_bits": int(np.max(bm)), "mean_bits": float(np.mean(bm)),
        "predictor": predictor, "entropy": entropy, "context_coding": bool(context_coding),
        "sparse_threshold": int(sparse_residual_threshold),
        "codes": {"symbol_stream_bytes": len(enc["data"]),
                  "bitstream_bytes": enc.get("bitstream_bytes"), "table_bytes": enc.get("table_bytes"),
                  "symbol_stream_raw_bytes": enc.get("symbol_stream_raw_bytes")},
        "quantized_entropy_bits": wbits,
        "quantized_mean_abs": float(np.mean(res)),
        "decoded": quant["decoded"], "encode_sec": time.perf_counter() - t0,
        "n_symbols": len(symbols), "scale_mode": scale_mode,
    }


def decode_quantized_codec(payload: bytes) -> Dict[str, Any]:
    t0 = time.perf_counter()
    off = 0
    n, block, nb, nctx = struct.unpack_from("<IIII", payload, off); off += 16
    meta, off = _read_meta(payload, off)
    flen, = struct.unpack_from("<I", payload, off); off += 4
    flags = json.loads(payload[off:off + flen].decode()); off += flen
    sparse_meta = None
    if flags.get("sparse"):
        thr, mlen, nz = struct.unpack_from("<III", payload, off); off += 12
        sparse_meta = {"threshold": thr, "mask_bytes": payload[off:off + mlen], "nz": nz}
        off += mlen
    dlen, nsym = struct.unpack_from("<II", payload, off); off += 8
    blob = payload[off:off + dlen]
    # contexts for context_huffman are computed sequentially from prev x q;
    # decode streams and walk positions in grid raster order.
    kind = flags["entropy"]
    if kind == "context_huffman":
        groups = context_huffman_decode_streams(blob)
        pos = {k: 0 for k in groups}
        syms = []; prev = 0
        for _ in range(nsym):
            ctx = min(3, int(prev).bit_length() // 2)
            cur = pos.get(ctx, 0); lst = groups.get(ctx, [])
            if cur >= len(lst):
                raise ValueError("context_huffman decode exhausted")
            sym = lst[cur]; pos[ctx] = cur + 1
            syms.append(sym); prev = sym
        res = _unzigzag(np.asarray(syms, dtype=np.int64)).reshape(n, n, n).astype(np.int32)
        q = predictor_inverse(res, block, flags["predictor"])
    else:
        symbols = _decode_symbol_stream(blob, kind, nsym)
        if sparse_meta is not None:
            mask_bits = np.unpackbits(np.frombuffer(sparse_meta["mask_bytes"], dtype=np.uint8))[:n * n * n].astype(bool)
            res_flat = np.zeros(n * n * n, dtype=np.int64)
            res_flat[mask_bits] = _unzigzag(np.asarray(symbols, dtype=np.int64))
            res = res_flat.reshape(n, n, n).astype(np.int32)
        else:
            res = _unzigzag(np.asarray(symbols, dtype=np.int64)).reshape(n, n, n).astype(np.int32)
        q = predictor_inverse(res, block, flags["predictor"])
    # clip q per block (zigzag predictions could exceed levels only if corrupt)
    qmax = np.repeat(np.repeat(np.repeat((1 << meta["bits_map"]) - 1, block, axis=0), block, axis=1), block, axis=2)
    q = np.minimum(q.astype(np.int64), qmax).astype(np.uint16)
    decoded = _dequantize_for_meta(q, meta)
    return {"decoded": decoded, "q": q, "meta": meta, "flags": flags,
            "decode_sec": time.perf_counter() - t0, "n_symbols": nsym}


def encode_bitpacked_adaptive(values: np.ndarray, bits_map: np.ndarray, *, block: int = 4,
                              name: str = "adaptive") -> Dict[str, Any]:
    """Global-scale per-block bit-depth quantization with exact bit packing."""
    t0 = time.perf_counter()
    n = values.shape[0]
    quant = quantize_global_adaptive(values, bits_map, block)
    q = quant["q"]; bm = np.asarray(bits_map, dtype=np.int64)
    nb = n // block
    bw = BitWriter()
    # pack each block's coefficients using its own bit depth (little-endian
    # value bits, deterministic grid scan order)
    for bi in range(nb):
        for bj in range(nb):
            for bk in range(nb):
                b = int(bm[bi, bj, bk])
                sub = q[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block,
                        bk * block:(bk + 1) * block].reshape(-1)
                for v in sub:
                    bw.write_bits(int(v), b)
    bits = bw.finish()
    dummy_min = np.zeros((nb, nb, nb)); dummy_max = np.ones((nb, nb, nb))
    meta = _meta_bytes(dummy_min, dummy_max, bm, block, n, "global_adaptive",
                       quant["min"], quant["max"], 0)
    payload = struct.pack("<III", n, block, len(meta)) + meta + struct.pack("<I", len(bits)) + bits
    # exact decode for verification and timing
    dec = decode_bitpacked_adaptive(payload)
    max_diff = float(np.max(np.abs(dec["decoded"] - quant["decoded"])))
    if max_diff > 1e-5:
        raise RuntimeError(f"bitpacked adaptive roundtrip mismatch {max_diff}")
    return {"payload": payload, "decoded": quant["decoded"], "bits_map": bm,
            "packed_bytes": len(bits), "metadata_bytes": len(meta),
            "mean_bits": float(np.mean(bm)), "quantized_mean_abs": float(np.mean(q)),
            "encode_sec": time.perf_counter() - t0, "name": name,
            "quant_error_rms": float(np.sqrt(np.mean((values - quant["decoded"]) ** 2))),
            "quant_error_max": float(np.max(np.abs(values - quant["decoded"])))}


def decode_bitpacked_adaptive(payload: bytes) -> Dict[str, Any]:
    t0 = time.perf_counter()
    off = 0
    n, block, mlen = struct.unpack_from("<III", payload, off); off += 12
    meta, off2 = _read_meta(struct.pack("<I", mlen) + payload[off:off + mlen], 0)
    off += mlen
    blen, = struct.unpack_from("<I", payload, off); off += 4
    bits = payload[off:off + blen]
    br = BitReader(bits)
    nb = n // block
    bm = np.asarray(meta["bits_map"], dtype=np.int64)
    q = np.zeros((n, n, n), dtype=np.uint16)
    for bi in range(nb):
        for bj in range(nb):
            for bk in range(nb):
                b = int(bm[bi, bj, bk])
                arr = np.zeros(block ** 3, dtype=np.uint16)
                for t in range(block ** 3):
                    arr[t] = br.read_bits(b)
                q[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block,
                  bk * block:(bk + 1) * block] = arr.reshape(block, block, block)
    decoded = _dequantize_for_meta(q, meta)
    return {"decoded": decoded, "q": q, "meta": meta, "decode_sec": time.perf_counter() - t0}


def wrap_bitpacked_codec(shape: str, N: int, bits_map: np.ndarray, *,
                         fn: Optional[Callable] = None, values: Optional[np.ndarray] = None,
                         block: int = 4, family: str = "adaptive_bitpacked") -> Tuple["GridFieldCodec", Dict[str, Any], Dict[str, Any]]:
    t0 = time.perf_counter()
    if values is None:
        values = sample_grid(fn, N)
    enc = encode_bitpacked_adaptive(values, bits_map, block=block)
    raw = make_container(shape, family, f"N{N}_meanb{float(np.mean(bits_map)):.2f}",
                         {"N": N, "block": block, "scale_mode": "global_adaptive",
                          "mean_bits": float(np.mean(bits_map)),
                          "min_bits": int(np.min(bits_map)), "max_bits": int(np.max(bits_map))},
                         enc["payload"])
    td = time.perf_counter(); dec = decode_bitpacked_adaptive(parse_container(raw)[1]); decode_sec = time.perf_counter() - td
    codec = GridFieldCodec(shape, dec["decoded"], raw,
                           {"N": N, "block": block, "scale_mode": "global_adaptive",
                            "mean_bits": float(np.mean(bits_map))},
                           family=family, variant=f"N{N}_meanb{float(np.mean(bits_map)):.2f}",
                           encode_sec=time.perf_counter() - t0, decode_sec=decode_sec,
                           extra={"packed_bytes": enc["packed_bytes"],
                                  "metadata_bytes": enc["metadata_bytes"],
                                  "bits_map_mean": float(np.mean(bits_map)),
                                  "bits_map_min": int(np.min(bits_map)),
                                  "bits_map_max": int(np.max(bits_map)),
                                  "quant_error_rms": enc["quant_error_rms"],
                                  "quant_error_max": enc["quant_error_max"]})
    return codec, codec.serialize(), enc


def _estimator_bits(q: np.ndarray, bits_map: np.ndarray, predictors: str = "none") -> Dict[str, Any]:
    """Shannon/order-1 estimate of quantized-field information content."""
    arr = np.asarray(q).reshape(-1)
    h0 = shannon_entropy(arr)
    # block-local delta_x entropy estimate
    block = _valid_block_size(q.shape[0])
    res, _ = predictor_transform(q, block, predictors)
    sym = _zigzag(res).reshape(-1)
    hres = shannon_entropy(sym)
    # order-1 on residual symbols (limited alphabet context)
    return {"h0_bits_per_symbol": h0["entropy_bits_per_symbol"],
            "h0_total_bits": h0["entropy_bits"],
            "residual_h0_bits_per_symbol": hres["entropy_bits_per_symbol"],
            "residual_h0_total_bits": hres["entropy_bits"],
            "symbols": int(arr.size),
            "alphabet_size": h0["alphabet_size"]}


# ---------------------------------------------------------------------------
# Hierarchical multiresolution codec
# ---------------------------------------------------------------------------
def encode_hierarchical(fn: Callable[[np.ndarray], np.ndarray], levels: Sequence[int], *,
                        bits: int = 8, block: Optional[int] = None,
                        predictor: str = "none", entropy: str = "huffman",
                        block_size_map: Optional[Dict[int, int]] = None) -> Dict[str, Any]:
    """Multi-level coarse-to-fine residual grid codec."""
    t0 = time.perf_counter()
    levels = [int(x) for x in levels]
    payload_parts = []
    grids_info = []
    prev_decoded = None
    prev_n = None
    for li, n in enumerate(levels):
        vals = sample_grid(fn, n)
        if prev_decoded is not None:
            xs = grid_coords(n)
            X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
            coords = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
            pred = trilinear_eval(prev_decoded, coords).reshape(n, n, n)
            target = vals - pred
        else:
            target = vals
        b = int((block_size_map or {}).get(n, block if block is not None else _valid_block_size(n)))
        enc = encode_quantized_codec(target, bits=bits, block=b, predictor=predictor,
                                     entropy=entropy, scale_mode="global", name=f"level{li}_N{n}")
        payload_parts.append(enc["payload"])
        grids_info.append({"level": li, "N": n, "block": b, "payload_bytes": len(enc["payload"]),
                           "codes": enc["codes"], "mean_abs_residual": enc["quantized_mean_abs"]})
        if prev_decoded is None:
            recon = enc["decoded"]
        else:
            recon = pred + enc["decoded"]
        prev_decoded = recon
        prev_n = n
    # container payload format: header JSON + concatenated level payloads
    header = {"levels": grids_info, "predictor": predictor, "entropy": entropy, "bits": bits}
    hb = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    payload = struct.pack("<I", len(hb)) + hb + b"".join(payload_parts)
    return {"payload": payload, "levels": grids_info, "decoded": prev_decoded, "finest_N": prev_n,
            "encode_sec": time.perf_counter() - t0, "header": header}


def decode_hierarchical(payload: bytes) -> Dict[str, Any]:
    t0 = time.perf_counter()
    hlen, = struct.unpack_from("<I", payload, 0); off = 4
    header = json.loads(payload[off:off + hlen].decode()); off += hlen
    decoded = None
    levels = header["levels"]
    for li, info in enumerate(levels):
        n = int(info["N"])
        # payloads are self-delimiting? decode_quantized_codec expects exact
        # payload; we stored only concatenated payloads with metadata lengths,
        # so parse length by reconstructing header fields: our encode payload
        # begins with 16 bytes + meta(len+comp) + flags + sparse? + stream.
        # We stored per-level payload length in info.payload_bytes.
        plen = int(info["payload_bytes"])
        sub = payload[off:off + plen]; off += plen
        dec = decode_quantized_codec(sub)
        grid_vals = dec["decoded"]
        if decoded is not None:
            xs = grid_coords(n)
            X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
            coords = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
            pred = trilinear_eval(decoded, coords).reshape(n, n, n)
            decoded = pred + grid_vals
        else:
            decoded = grid_vals
    return {"decoded": decoded, "levels": levels, "decode_sec": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# Repeated block dictionary structural coder
# ---------------------------------------------------------------------------
def encode_block_dictionary(q_obj: Dict[str, Any], entropy: str = "huffman") -> Dict[str, Any]:
    """Encode quantized block patterns with a shared dictionary + index map."""
    t0 = time.perf_counter()
    q = q_obj["q"]; block = q_obj["block"]; n = q_obj["N"]
    nb = n // block
    qb = q.reshape(nb, block, nb, block, nb, block)
    blocks = [qb[bi, :, bj, :, bk, :].reshape(-1).astype(np.uint16) for bi in range(nb) for bj in range(nb) for bk in range(nb)]
    # canonicalize each block bytes as key; preserve first occurrence order
    key_to_idx: Dict[bytes, int] = {}
    dictionary: List[bytes] = []
    indices: List[int] = []
    for blk in blocks:
        key = blk.astype("<u2").tobytes()
        if key not in key_to_idx:
            key_to_idx[key] = len(dictionary); dictionary.append(key)
        indices.append(key_to_idx[key])
    dict_raw = b"".join(dictionary)
    dict_z = zlib.compress(dict_raw, 6)
    idx_enc = huffman_encode(indices) if entropy == "huffman" else arithmetic_encode(indices)
    if q_obj.get("scale_mode") == "global":
        mins_d = np.zeros((nb, nb, nb)); maxs_d = np.ones((nb, nb, nb))
        meta = _meta_bytes(mins_d, maxs_d, q_obj["bits_map"], block, n, "global", q_obj["min"], q_obj["max"], q_obj["bits"])
    else:
        meta = _meta_bytes(q_obj["mins"], q_obj["maxs"], q_obj["bits_map"], block, n, "block")
    payload = bytearray()
    payload += struct.pack("<IIIII", n, block, nb, len(dictionary), len(indices))
    payload += struct.pack("<II", len(meta), len(dict_z)) + meta + dict_z
    payload += struct.pack("<II", len(indices) * 0 + 0, 0)  # reserved
    payload += struct.pack("<I", len(idx_enc["data"])) + idx_enc["data"]
    bm_bytes = q_obj["bits_map"].astype(np.uint8).tobytes()
    payload += struct.pack("<I", len(bm_bytes)) + bm_bytes
    payload_bytes = bytes(payload)
    reuse = 1.0 - (len(dictionary) / max(len(blocks), 1))
    return {"payload": payload_bytes, "dictionary_size": len(dictionary), "block_count": len(blocks),
            "reuse_fraction": reuse, "dictionary_zlib_bytes": len(dict_z),
            "index_table_bytes": idx_enc.get("table_bytes", 0),
            "index_bitstream_bytes": idx_enc.get("bitstream_bytes", len(idx_enc["data"])),
            "entropy": entropy, "encode_sec": time.perf_counter() - t0,
            "codes": {"block_pattern_bytes": len(dict_z), "index_bytes": len(idx_enc["data"]),
                      "metadata_bytes": len(meta)}}


def decode_block_dictionary(payload: bytes) -> Dict[str, Any]:
    t0 = time.perf_counter()
    off = 0
    n, block, nb, ndict, nblocks = struct.unpack_from("<IIIII", payload, off); off += 20
    mlen, dlen = struct.unpack_from("<II", payload, off); off += 8
    meta = _read_meta(payload[:4 + mlen] if False else struct.pack("<I", mlen) + payload[off:off + mlen], 0)[0]
    off += mlen
    dict_raw = zlib.decompress(payload[off:off + dlen]); off += dlen
    reserved_len, reserved = struct.unpack_from("<II", payload, off); off += 8
    ilen, = struct.unpack_from("<I", payload, off); off += 4
    # entropy kind inferred from flags not stored; dictionary codec uses huffman
    # by default. We store an index coder flag byte in reserved; fallback huffman.
    # To keep encoding unambiguous, reserved holds entropy id (0=huffman,1=arith).
    kind = "arithmetic" if reserved == 1 else "huffman"
    indices = _decode_symbol_stream(payload[off:off + ilen], kind, nblocks)
    off += ilen
    map_len, = struct.unpack_from("<I", payload, off); off += 4
    bm = np.frombuffer(payload[off:off + map_len], dtype=np.uint8).astype(np.int64).reshape(nb, nb, nb)
    block_elems = block ** 3
    dictionary = [np.frombuffer(dict_raw[i * block_elems * 2:(i + 1) * block_elems * 2], dtype="<u2").astype(np.uint16)
                  for i in range(ndict)]
    q = np.zeros((n, n, n), dtype=np.uint16)
    idx = 0
    for bi in range(nb):
        for bj in range(nb):
            for bk in range(nb):
                blk = dictionary[indices[idx]].reshape(block, block, block)
                q[bi * block:(bi + 1) * block, bj * block:(bj + 1) * block, bk * block:(bk + 1) * block] = blk
                idx += 1
    meta2 = dict(meta); meta2["bits_map"] = bm
    decoded = _dequantize_for_meta(q, meta2)
    return {"decoded": decoded, "q": q, "meta": meta2, "decode_sec": time.perf_counter() - t0,
            "n_dictionary": ndict}


# Fix encode_block_dictionary to store coder id in reserved field.
_orig_encode_block_dictionary = encode_block_dictionary
def encode_block_dictionary(q_obj: Dict[str, Any], entropy: str = "huffman") -> Dict[str, Any]:
    res = _orig_encode_block_dictionary(q_obj, entropy=entropy)
    # patch reserved field (offset after n,block,nb,ndict,nindices, mlen,dlen + meta+dict)
    # easier: rebuild by decoding? We need deterministic stored kind. Let's
    # encode kind in the reserved field at known offset.
    payload = bytearray(res["payload"])
    # locate reserved: payload structure header 20 + 8 + mlen + dict_len + 8
    mlen, dlen = struct.unpack_from("<II", payload, 20)
    roff = 20 + 8 + mlen + dlen
    struct.pack_into("<II", payload, roff, 0, 1 if entropy == "arithmetic" else 0)
    res["payload"] = bytes(payload)
    return res


# ---------------------------------------------------------------------------
# ITG1 field wrapper for metrics/evaluation
# ---------------------------------------------------------------------------
class GridFieldCodec:
    def __init__(self, shape: str, grid: np.ndarray, raw_container: bytes,
                 config: Dict[str, Any], *, family: str = "grid_codec",
                 variant: str = "quantized_grid", encode_sec: float = 0.0,
                 decode_sec: float = 0.0, extra: Optional[Dict[str, Any]] = None,
                 half: float = DOMAIN_HALF):
        self.shape_name = str(shape)
        self.grid = np.asarray(grid, dtype=np.float64)
        self.n = int(self.grid.shape[0])
        self.raw_container = bytes(raw_container)
        self.config = dict(config)
        self.family = family
        self.variant = variant
        self.encode_sec = float(encode_sec)
        self.decode_sec = float(decode_sec)
        self.half = float(half)
        self.extra = dict(extra or {})

    def field(self, P: np.ndarray) -> np.ndarray:
        return trilinear_eval(self.grid, P, self.half)

    def serialize(self) -> Dict[str, Any]:
        st = container_stats(self.raw_container)
        out = {"raw_bytes": st["raw_bytes"], "zlib_bytes": st["zlib_bytes"],
               "header_bytes": st["header_bytes"], "payload_bytes": st["payload_bytes"],
               "container_sha256": st["container_sha256"], "raw_container": self.raw_container}
        out.update(st)
        out.update(self.extra)
        return out


# ---------------------------------------------------------------------------
# Existing adapter wrapper + complete ITG1 container
# ---------------------------------------------------------------------------
class ExistingFieldCodec:
    """Read-only wrapper around an existing representation adapter/model."""
    def __init__(self, shape: str, adapter: Any, container_raw: bytes,
                 config: Dict[str, Any], *, variant: Optional[str] = None,
                 decode_sec: float = 0.0, encode_sec: float = 0.0):
        self.shape_name = str(shape)
        self.adapter = adapter
        self.raw_container = bytes(container_raw)
        self.config = dict(config)
        self.family = str(getattr(adapter, "family", "existing"))
        self.variant = variant or f"{self.family}_{getattr(adapter, 'variant', 'base')}"
        self.encode_sec = float(encode_sec)
        self.decode_sec = float(decode_sec)

    def field(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(self.adapter.evaluate_implicit(np.asarray(P, dtype=np.float64).reshape(-1, 3)).values, dtype=np.float64).reshape(-1)

    def serialize(self) -> Dict[str, Any]:
        st = container_stats(self.raw_container)
        out = {"raw_bytes": st["raw_bytes"], "zlib_bytes": st["zlib_bytes"],
               "header_bytes": st["header_bytes"], "payload_bytes": st["payload_bytes"],
               "container_sha256": st["container_sha256"], "raw_container": self.raw_container}
        out.update(st)
        return out


def wrap_existing_adapter(shape: str, adapter: Any, config: Optional[Dict[str, Any]] = None,
                          variant: Optional[str] = None) -> Tuple[ExistingFieldCodec, Dict[str, Any]]:
    t0 = time.perf_counter()
    payload = adapter.serialize_payload()
    raw = make_container(shape, adapter.family, variant or getattr(adapter, "variant", "adapter"),
                         dict(config or {}), payload,
                         extra_header={"adapter": "existing_read_only_prototype"})
    enc_sec = time.perf_counter() - t0
    # decode: wrapper uses adapter directly; measure container parse time
    td = time.perf_counter(); parse_container(raw); dec_sec = time.perf_counter() - td
    codec = ExistingFieldCodec(shape, adapter, raw, dict(config or {}), variant=variant,
                               decode_sec=dec_sec, encode_sec=enc_sec)
    return codec, codec.serialize()


def wrap_grid_codec(shape: str, N: int, bits: Optional[int], *, block: Optional[int] = None,
                    predictor: str = "none", entropy: str = "huffman",
                    fn: Optional[Callable] = None, values: Optional[np.ndarray] = None,
                    bits_map: Optional[np.ndarray] = None, scale_mode: str = "global",
                    sparse_residual_threshold: int = 0,
                    name: str = "grid"):
    """Encode/decode a quantized grid and return GridFieldCodec + stats."""
    if values is None:
        if fn is None:
            raise ValueError("fn or values required")
        values = sample_grid(fn, N)
    enc = encode_quantized_codec(values, bits=bits, bits_map=bits_map, block=block,
                                 predictor=predictor, entropy=entropy, scale_mode=scale_mode,
                                 sparse_residual_threshold=sparse_residual_threshold, name=name)
    raw = make_container(shape, "grid_codec",
                         f"N{N}_b{enc['min_bits']}-{enc['max_bits']}_{predictor}_{entropy}",
                         {"N": N, "block": enc["block"], "predictor": predictor,
                          "entropy": entropy, "min_bits": enc["min_bits"],
                          "max_bits": enc["max_bits"],
                          "mean_bits": enc["mean_bits"]},
                         enc["payload"])
    # verify roundtrip decode timing
    td = time.perf_counter(); dec = decode_quantized_codec(parse_container(raw)[1]); decode_sec = time.perf_counter() - td
    max_diff = float(np.max(np.abs(dec["decoded"] - enc["decoded"])))
    tol = 10.0 if sparse_residual_threshold and sparse_residual_threshold > 0 else 1e-5
    if max_diff > tol:
        raise RuntimeError(f"grid codec roundtrip mismatch {max_diff}")
    extra = {
        "quantized_entropy_bits": enc["quantized_entropy_bits"],
        "codes": enc["codes"], "encode_sec": enc["encode_sec"],
        "encoded_symbols": enc["n_symbols"],
    }
    codec = GridFieldCodec(shape, dec["decoded"], raw,
                           {"N": N, "block": enc["block"], "bits": bits,
                            "min_bits": enc["min_bits"], "max_bits": enc["max_bits"],
                            "mean_bits": enc["mean_bits"], "predictor": predictor,
                            "entropy": entropy},
                           variant=f"N{N}_b{enc['min_bits']}-{enc['max_bits']}_{predictor}_{entropy}",
                           encode_sec=enc["encode_sec"], decode_sec=decode_sec, extra=extra)
    return codec, codec.serialize(), enc


def wrap_hierarchical_codec(shape: str, fn: Callable, levels: Sequence[int], *,
                            bits: int = 8, predictor: str = "none",
                            entropy: str = "huffman") -> Tuple[GridFieldCodec, Dict[str, Any], Dict[str, Any]]:
    enc = encode_hierarchical(fn, levels, bits=bits, predictor=predictor, entropy=entropy)
    raw = make_container(shape, "hierarchical_grid",
                         f"levels{'-'.join(map(str, levels))}_b{bits}_{predictor}_{entropy}",
                         {"levels": list(levels), "bits": bits, "predictor": predictor, "entropy": entropy},
                         enc["payload"])
    td = time.perf_counter(); dec = decode_hierarchical(parse_container(raw)[1]); decode_sec = time.perf_counter() - td
    max_diff = float(np.max(np.abs(dec["decoded"] - enc["decoded"])))
    if max_diff > 1e-5:
        raise RuntimeError(f"hierarchical codec roundtrip mismatch {max_diff}")
    codec = GridFieldCodec(shape, dec["decoded"], raw,
                           {"levels": list(levels), "bits": bits, "predictor": predictor, "entropy": entropy},
                           family="hierarchical_grid", variant=f"levels{'-'.join(map(str, levels))}_b{bits}_{predictor}_{entropy}",
                           encode_sec=enc["encode_sec"], decode_sec=decode_sec,
                           extra={"level_info": enc["levels"]})
    return codec, codec.serialize(), enc


def wrap_dictionary_codec(shape: str, fn: Callable, N: int = 24, bits: int = 8,
                          block: int = 4, entropy: str = "huffman") -> Tuple[GridFieldCodec, Dict[str, Any], Dict[str, Any]]:
    t0 = time.perf_counter()
    values = sample_grid(fn, N)
    nb = N // block
    bm = np.full((nb, nb, nb), bits, dtype=np.int64)
    quant = quantize_uniform(values, bits)
    quant.update({"block": block, "N": N, "bits_map": bm, "scale_mode": "global"})
    raw = make_container(shape, "block_dictionary",
                         f"N{N}_b{bits}_blk{block}_{entropy}",
                         {"N": N, "bits": bits, "block": block, "entropy": entropy},
                         enc["payload"])
    td = time.perf_counter(); dec = decode_block_dictionary(parse_container(raw)[1]); decode_sec = time.perf_counter() - td
    max_diff = float(np.max(np.abs(dec["decoded"] - quant["decoded"])))
    if max_diff > 1e-5:
        raise RuntimeError(f"dictionary codec roundtrip mismatch {max_diff}")
    codec = GridFieldCodec(shape, dec["decoded"], raw,
                           {"N": N, "bits": bits, "block": block, "entropy": entropy},
                           family="block_dictionary", variant=f"N{N}_b{bits}_blk{block}_{entropy}",
                           encode_sec=time.perf_counter() - t0, decode_sec=decode_sec,
                           extra={"dictionary_size": enc["dictionary_size"],
                                  "block_count": enc["block_count"],
                                  "reuse_fraction": enc["reuse_fraction"],
                                  "dictionary_codes": enc["codes"]})
    return codec, codec.serialize(), enc


def wrap_dictionary_codec(shape: str, fn: Callable, N: int = 24, bits: int = 8,
                          block: int = 4, entropy: str = "huffman") -> Tuple[GridFieldCodec, Dict[str, Any], Dict[str, Any]]:
    # avoid duplicate definition confusion: implemented above; keep canonical
    return _wrap_dictionary_impl(shape, fn, N, bits, block, entropy)


def _wrap_dictionary_impl(shape, fn, N, bits, block, entropy):
    t0 = time.perf_counter()
    values = sample_grid(fn, N)
    nb = N // block
    bm = np.full((nb, nb, nb), bits, dtype=np.int64)
    quant = quantize_uniform(values, bits)
    quant.update({"block": block, "N": N, "bits_map": bm, "scale_mode": "global"})
    enc = _orig_encode_block_dictionary(quant, entropy=entropy)
    payload = bytearray(enc["payload"])
    mlen, dlen = struct.unpack_from("<II", payload, 20)
    roff = 20 + 8 + mlen + dlen
    struct.pack_into("<II", payload, roff, 0, 1 if entropy == "arithmetic" else 0)
    enc["payload"] = bytes(payload)
    raw = make_container(shape, "block_dictionary",
                         f"N{N}_b{bits}_blk{block}_{entropy}",
                         {"N": N, "bits": bits, "block": block, "entropy": entropy},
                         enc["payload"])
    td = time.perf_counter(); dec = decode_block_dictionary(parse_container(raw)[1]); decode_sec = time.perf_counter() - td
    max_diff = float(np.max(np.abs(dec["decoded"] - quant["decoded"])))
    if max_diff > 1e-5:
        raise RuntimeError(f"dictionary codec roundtrip mismatch {max_diff}")
    codec = GridFieldCodec(shape, dec["decoded"], raw,
                           {"N": N, "bits": bits, "block": block, "entropy": entropy},
                           family="block_dictionary", variant=f"N{N}_b{bits}_blk{block}_{entropy}",
                           encode_sec=time.perf_counter() - t0, decode_sec=decode_sec,
                           extra={"dictionary_size": enc["dictionary_size"],
                                  "block_count": enc["block_count"],
                                  "reuse_fraction": enc["reuse_fraction"],
                                  "dictionary_codes": enc["codes"]})
    return codec, codec.serialize(), enc


def wrap_simple_existing_grid_baseline(shape: str, fn: Callable, N: int) -> Tuple[GridFieldCodec, Dict[str, Any], Dict[str, Any]]:
    """Unquantized float32 grid field baseline in the same ITG1 container."""
    t0 = time.perf_counter()
    values = sample_grid(fn, N)
    payload = values.astype("<f4").tobytes()
    raw = make_container(shape, "float32_grid", f"N{N}_fp32",
                         {"N": N, "dtype": "float32", "precision": "fp32"}, payload)
    td = time.perf_counter()
    h, p = parse_container(raw)
    dec = np.frombuffer(p, dtype="<f4").astype(np.float64).reshape(N, N, N)
    decode_sec = time.perf_counter() - td
    codec = GridFieldCodec(shape, dec, raw, {"N": N, "dtype": "float32", "precision": "fp32"},
                           family="float32_grid", variant=f"N{N}_fp32",
                           encode_sec=time.perf_counter() - t0, decode_sec=decode_sec)
    return codec, codec.serialize(), {"values": values}


def parse_and_decode_grid_container(raw: bytes) -> Any:
    """Decode any supported ITG1 container back to a field callable for tests."""
    h, payload = parse_container(raw)
    fam = h.get("family")
    if fam == "grid_codec":
        dec = decode_quantized_codec(payload)["decoded"]
        return GridFieldCodec(h.get("shape", "shape"), dec, raw, h.get("config", {}))
    if fam == "hierarchical_grid":
        dec = decode_hierarchical(payload)["decoded"]
        return GridFieldCodec(h.get("shape", "shape"), dec, raw, h.get("config", {}))
    if fam == "block_dictionary":
        dec = decode_block_dictionary(payload)["decoded"]
        return GridFieldCodec(h.get("shape", "shape"), dec, raw, h.get("config", {}))
    if fam == "float32_grid":
        n = int(h["config"]["N"])
        dec = np.frombuffer(payload, dtype="<f4").astype(np.float64).reshape(n, n, n)
        return GridFieldCodec(h.get("shape", "shape"), dec, raw, h.get("config", {}))
    if fam in ("adaptive_bitpacked", "residual_bitpacked"):
        dec = decode_bitpacked_adaptive(payload)["decoded"]
        return GridFieldCodec(h.get("shape", "shape"), dec, raw, h.get("config", {}))
    raise ValueError(f"unsupported decode family {fam}")


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).resolve().parents[2] / ".." / "report_prototypes" / "universal_geometry")) if False else None
