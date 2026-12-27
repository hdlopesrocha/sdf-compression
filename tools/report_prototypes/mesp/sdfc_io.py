"""Minimal reader for committed .sdfc assets (none dense FP32 and uniform16 FP16 grids).

Reads the public documented SDFC section framing (docs/FORMAT.md) and decodes the
FLDD evaluator type 1/2 dense grid payload and the RSFC reference surface samples.
Only used by the standalone MESP prototype; no repository asset is modified.
"""
from __future__ import annotations

import struct
import zlib
from typing import Dict

import numpy as np

TAG_INFO = 0x494E464F
TAG_REF_SURF = 0x52534643
TAG_FIELD = 0x464C4444
TAG_END = 0x454E4421


def load_sdfc(path: str) -> Dict:
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < 20 or buf[:4] != b"SDFC":
        raise ValueError("not an SDFC file")
    version, flags, crc, nsec = struct.unpack_from("<IIII", buf, 4)
    calc_crc = zlib.crc32(buf[20:]) & 0xFFFFFFFF
    if calc_crc != crc:
        raise ValueError("SDFC CRC mismatch")
    sections = {}
    off = 20
    for _ in range(nsec):
        tag, sver, ln = struct.unpack_from("<IIQ", buf, off)
        off += 16
        payload = buf[off:off + ln]
        if len(payload) != ln:
            raise ValueError("truncated section")
        off += ln
        sections[tag] = (sver, payload)
        if tag == TAG_END:
            break
    # INFO: format version, bounds, original center/scale, root bounds, maxLods, maxDepth, ...
    info_sver, info = sections[TAG_INFO]
    q = 0
    fmt_ver = struct.unpack_from("<I", info, q)[0]; q += 4
    original_b = struct.unpack_from("<6f", info, q); q += 24
    normalized_b = struct.unpack_from("<6f", info, q); q += 24
    orig_center = struct.unpack_from("<3f", info, q); q += 12
    norm_scale = struct.unpack_from("<f", info, q)[0]; q += 4
    root_min = struct.unpack_from("<3f", info, q); q += 12
    root_max = struct.unpack_from("<3f", info, q); q += 12
    root_half = struct.unpack_from("<f", info, q)[0]; q += 4
    # RSFC reference surface samples
    surf_pos = np.zeros((0, 3), dtype=np.float64)
    surf_norm = np.zeros((0, 3), dtype=np.float64)
    if TAG_REF_SURF in sections:
        rs = sections[TAG_REF_SURF][1]
        n, = struct.unpack_from("<I", rs, 0)
        arr = np.frombuffer(rs, dtype="<f4", count=n * 8, offset=4).reshape(n, 8).astype(np.float64)
        surf_pos = arr[:, :3]
        surf_norm = arr[:, 4:7]
    # FLDD field payload
    if TAG_FIELD not in sections:
        raise ValueError("asset has no FLDD section")
    fld = sections[TAG_FIELD][1]
    q = 0
    alg, etype, dim = struct.unpack_from("<IIi", fld, q); q += 12
    gmin = struct.unpack_from("<3f", fld, q); q += 12
    gmax = struct.unpack_from("<3f", fld, q); q += 12
    band = struct.unpack_from("<f", fld, q)[0]; q += 4
    band_block, band_bricks, wavelet_levels = struct.unpack_from("<iii", fld, q); q += 12
    wavelet_thresh = struct.unpack_from("<f", fld, q)[0]; q += 4
    kept_bricks, kept_detail = struct.unpack_from("<QQ", fld, q); q += 16
    stored_bytes, runtime_bytes = struct.unpack_from("<QQ", fld, q); q += 16
    zlib_mode, gpu_word_count, header_words = struct.unpack_from("<III", fld, q); q += 12
    header = struct.unpack_from("<16I", fld, q); q += 64
    payload = fld[q:]
    if zlib_mode:
        raise ValueError("compressed FLDD payload not supported by prototype loader")
    nvals = dim ** 3
    if etype == 1:
        grid = np.frombuffer(payload, dtype="<f4", count=nvals).astype(np.float64)
    elif etype == 2:
        grid = np.frombuffer(payload, dtype="<f2", count=nvals).astype(np.float64)
    else:
        raise ValueError(f"unsupported evaluator type {etype}")
    grid = grid.reshape(dim, dim, dim)  # [z, y, x], x fastest
    return {
        "path": path,
        "file_bytes": len(buf),
        "version": version,
        "format_version": fmt_ver,
        "evaluator_type": etype,
        "algorithm_id": alg,
        "grid_dim": dim,
        "grid": grid,
        "grid_min": np.asarray(gmin, dtype=np.float64),
        "grid_max": np.asarray(gmax, dtype=np.float64),
        "root_min": np.asarray(root_min, dtype=np.float64),
        "root_max": np.asarray(root_max, dtype=np.float64),
        "root_half": float(root_half),
        "stored_field_bytes": int(stored_bytes),
        "runtime_field_bytes": int(runtime_bytes),
        "surface_pos": surf_pos,
        "surface_norm": surf_norm,
        "header": header,
    }


def sample_grid_trilinear(asset: Dict, P: np.ndarray) -> np.ndarray:
    grid = asset["grid"]
    dim = asset["grid_dim"]
    mn = asset["grid_min"]
    mx = asset["grid_max"]
    P = np.asarray(P, dtype=np.float64)
    rel = (P - mn) / (mx - mn)
    rel = np.clip(rel, 0.0, 1.0)
    fc = rel * (dim - 1)
    i0 = np.floor(fc).astype(np.int64)
    i0 = np.clip(i0, 0, dim - 2)
    f = fc - i0
    x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
    tx, ty, tz = f[:, 0], f[:, 1], f[:, 2]

    def at(dx, dy, dz):
        return grid[z0 + dz, y0 + dy, x0 + dx]

    c00 = at(0, 0, 0) * (1 - tx) + at(1, 0, 0) * tx
    c10 = at(0, 1, 0) * (1 - tx) + at(1, 1, 0) * tx
    c01 = at(0, 0, 1) * (1 - tx) + at(1, 0, 1) * tx
    c11 = at(0, 1, 1) * (1 - tx) + at(1, 1, 1) * tx
    return (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz
