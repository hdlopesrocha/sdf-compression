"""SDFC v1.6 reader and runtime-payload reconstruction for the CPSR prototype.

Only reads the existing master files; writes nothing into source/report/web paths.
Parser layout mirrors src/compression/Serialization.cpp and Algorithms.hpp.
"""
from __future__ import annotations

import hashlib
import math
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from common import (
    BitReader,
    bitsf,
    bytes_from_u32_words,
    decode_half_array,
    decode_half_bits_scalar,
    encode_half_bits_array,
    encode_half_bits_scalar,
    f32,
    f32bits,
    u32_words_from_bytes,
    unpack_quant_words,
)

TAGS = {
    0x494E464F: "INFO", 0x45585052: "EXPR", 0x4F435452: "OCTR",
    0x424E4453: "BNDS", 0x4D455441: "META", 0x56414C49: "VALD",
    0x52534643: "RSFC", 0x52475244: "RGRD", 0x464C4444: "FLD",
    0x43444543: "CDEC", 0x454E4421: "END",
}

ALGORITHM_NAMES = {
    0: "hybrid", 1: "analytical", 2: "none", 3: "uniform16", 4: "narrowband",
    5: "wavelet", 6: "deflate16", 7: "recursive", 8: "self_optimizing",
    9: "symbol", 10: "predictive", 11: "block_transform", 12: "gpu_texture",
    13: "lifting_wavelet", 14: "tensor_train", 15: "adaptive",
    16: "neural_evolutionary", 17: "neural_lod_mimic",
    18: "neural_lod_mimic_normal", 19: "neural_lod_mimic_lipschitz",
    20: "neural_lod_mimic_lipschitz_interp", 21: "neural_evolutionary_lod_mimic",
    22: "neural_evolutionary_mixed_lod_mimic",
    23: "neural_evolutionary_skeleton_lod_mimic",
}

EVALUATOR_TYPE = {
    0: 0, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 2, 7: 5, 8: 6, 9: 7,
    10: 8, 11: 9, 12: 10, 13: 11, 14: 12, 15: 13,
    16: 14, 17: 14, 18: 14, 19: 14, 20: 14, 21: 14, 22: 14, 23: 14,
}


@dataclass
class OctreeNode:
    index: int
    packed: int
    ix: int
    iy: int
    iz: int
    depth: int
    raw_flags: int
    flags: int  # runtime flags after packGpuNodes OR leaf/residual bits
    parent: int
    firstChild: int
    residualIndex: int
    maxAvailableLod: int
    primitiveCount: int
    explanation: int
    center: Tuple[float, float, float]
    half: float


@dataclass
class FieldData:
    algorithm: int
    evaluator: int
    grid_dim: int
    grid_min: Tuple[float, float, float]
    grid_max: Tuple[float, float, float]
    band_width: float
    band_block: int
    band_bricks_axis: int
    wavelet_levels: int
    wavelet_threshold: float
    kept_bricks: int
    kept_detail_cells: int
    stored_field_bytes: int
    runtime_field_bytes: int
    zlib_mode: bool
    words: List[int]  # disk words for new codecs, runtime words for legacy codecs


@dataclass
class Asset:
    path: str
    file_bytes: bytes
    sha256: str
    size_bytes: int
    version: int
    sections: Dict[str, bytes]
    info_raw: bytes
    root_min: Tuple[float, float, float]
    root_max: Tuple[float, float, float]
    root_half: float
    max_lods: int
    max_depth: int
    lod_depth: List[int]
    symmetry: Dict[str, Any]
    has_reference_samples: bool
    has_reference_grid: bool
    expr_defs: List[Tuple[int, Tuple[float, ...]]]
    expr_insts: List[Dict[str, Any]]
    expr_ops: List[Tuple[int, int, float]]
    nodes: List[OctreeNode]
    residuals: List[List[float]]
    half_residuals: bool
    error_bounds: List[float]
    rms_errors: List[float]
    rms_raw_half: np.ndarray
    field: Optional[FieldData]
    codec_name: str
    algorithm_id: int
    surface_samples: List[Tuple[float, float, float]]
    meta_algorithm_id: Optional[int] = None

    @property
    def evaluator(self) -> int:
        return self.field.evaluator if self.field is not None else 0

    @property
    def runtime_lods(self) -> int:
        return max(self.max_lods, 1)

    @property
    def algorithm_name(self) -> str:
        return ALGORITHM_NAMES.get(self.algorithm_id, self.codec_name or f"alg{self.algorithm_id}")


def _parse_info(b: bytes) -> Dict[str, Any]:
    off = 0
    fmt_ver = struct.unpack_from("<I", b, off)[0]
    off += 4
    off += 12 * 4  # originalBounds bmin/bmax + normalized bmin/bmax
    off += 12 + 4  # originalCenter + normalizationScale
    root_min = struct.unpack_from("<3f", b, off); off += 12
    root_max = struct.unpack_from("<3f", b, off); off += 12
    root_half = struct.unpack_from("<f", b, off)[0]; off += 4
    max_lods, max_depth = struct.unpack_from("<ii", b, off); off += 8
    lod_depth = list(struct.unpack_from("<8i", b, off)); off += 32
    # symmetry block
    sym_enabled, sym_rot, sym_refl, sym_trans, sym_rep = struct.unpack_from("<5I", b, off); off += 20
    mirror_normal = struct.unpack_from("<3f", b, off); off += 12
    mirror_offset = struct.unpack_from("<f", b, off)[0]; off += 4
    rotation_axis = struct.unpack_from("<3f", b, off); off += 12
    rotation_count = struct.unpack_from("<I", b, off)[0]; off += 4
    period = struct.unpack_from("<3f", b, off); off += 12
    sym_err, sym_thresh = struct.unpack_from("<2f", b, off); off += 8
    rep_trans, rep_radial, rep_grid, rep_comp = struct.unpack_from("<4I", b, off); off += 16
    repeated_count = struct.unpack_from("<I", b, off)[0]; off += 4
    rep_error = struct.unpack_from("<f", b, off)[0]; off += 4
    fold_applied = struct.unpack_from("<I", b, off)[0]; off += 4
    # spectral / flags
    spectral_off = off
    off += 3 * 4 + 4 + 10 * 4 + 5 * 4 + 4 * 4
    transition_safe, has_ref_samples, has_ref_grid = struct.unpack_from("<3I", b, off); off += 12
    ref_dim = struct.unpack_from("<i", b, off)[0]; off += 4
    # refGridMin/Max (3f each)
    return {
        "format_version": fmt_ver,
        "root_min": tuple(root_min),
        "root_max": tuple(root_max),
        "root_half": root_half,
        "max_lods": max_lods,
        "max_depth": max_depth,
        "lod_depth": lod_depth,
        "symmetry": {
            "enabled": bool(sym_enabled), "reflection": bool(sym_refl),
            "foldApplied": bool(fold_applied), "mirrorNormal": tuple(mirror_normal),
            "mirrorOffset": mirror_offset, "rotational": bool(sym_rot),
            "rotationCount": rotation_count, "translationPeriodic": bool(sym_trans),
            "period": tuple(period),
        },
        "transition_safe": bool(transition_safe),
        "has_ref_samples": bool(has_ref_samples),
        "has_ref_grid": bool(has_ref_grid),
    }


def _parse_expr(b: bytes):
    off = 0
    nd = struct.unpack_from("<I", b, off)[0]; off += 4
    defs = []
    for _ in range(nd):
        t = struct.unpack_from("<I", b, off)[0]; off += 4
        p = struct.unpack_from("<8f", b, off); off += 32
        defs.append((t, tuple(p)))
    ni = struct.unpack_from("<I", b, off)[0]; off += 4
    insts = []
    for _ in range(ni):
        pd, ff = struct.unpack_from("<II", b, off); off += 8
        rot = struct.unpack_from("<9f", b, off); off += 36
        tr = struct.unpack_from("<3f", b, off); off += 12
        ds = struct.unpack_from("<f", b, off)[0]; off += 4
        fp = struct.unpack_from("<4f", b, off); off += 16
        insts.append({"primDef": pd, "foldFlags": ff, "invRot": rot, "invTrans": tr,
                      "distScale": ds, "foldParams": fp})
    no = struct.unpack_from("<I", b, off)[0]; off += 4
    ops = []
    for _ in range(no):
        op, arg, k = struct.unpack_from("<IIf", b, off); off += 12
        ops.append((op, arg, k))
    return defs, insts, ops


def _reconstruct_node_rh(root_min, root_max, packed_u32: int, depth: int):
    ix = packed_u32 & 1023
    iy = (packed_u32 >> 10) & 1023
    iz = (packed_u32 >> 20) & 1023
    root_side = f32(max(f32(root_max[0] - root_min[0]), 1e-6))
    cell = f32(root_side / float(1 << min(max(depth, 0), 9)))
    half = f32(cell * 0.5)
    cx = f32(f32(root_min[0]) + f32((ix + 0.5) * cell))
    cy = f32(f32(root_min[1]) + f32((iy + 0.5) * cell))
    cz = f32(f32(root_min[2]) + f32((iz + 0.5) * cell))
    return (cx, cy, cz), half, (ix, iy, iz)


def _parse_octree(b: bytes, root_min, root_max):
    off = 0
    nn, nr, nl = struct.unpack_from("<III", b, off); off += 12
    lod_depth = list(struct.unpack_from("<8i", b, off)); off += 32
    nodes: List[OctreeNode] = []
    for i in range(nn):
        packed, depth, flags = struct.unpack_from("<IiI", b, off); off += 12
        parent, first, resid, max_lod, prim_count, expl = struct.unpack_from("<iiiiii", b, off); off += 24
        off += 16  # 8 half stats
        center, half, (ix, iy, iz) = _reconstruct_node_rh(root_min, root_max, packed, depth)
        gflags = flags | (1 if first < 0 else 0) | (2 if resid >= 0 else 0)
        nodes.append(OctreeNode(i, packed, ix, iy, iz, depth, flags, gflags,
                                parent, first, resid, max_lod, prim_count, expl,
                                center, half))
    half_flag = struct.unpack_from("<I", b, off)[0]; off += 4
    residuals = []
    for _ in range(nr):
        if half_flag:
            raw = struct.unpack_from("<8H", b, off); off += 16
            vals = [decode_half_bits_scalar(h) for h in raw]
        else:
            vals = list(struct.unpack_from("<8f", b, off)); off += 32
        residuals.append(vals)
    return nodes, residuals, bool(half_flag), lod_depth


def _parse_bounds(b: bytes):
    ne, nrms = struct.unpack_from("<II", b, 0)
    off = 8
    err = list(struct.unpack_from("<%df" % ne, b, off)); off += 4 * ne
    rms_half = struct.unpack_from("<I", b, off)[0]; off += 4
    if rms_half:
        raw = np.frombuffer(b, dtype="<u2", count=nrms, offset=off).copy()
        rms = decode_half_array(raw).astype(float).tolist()
    else:
        raw = np.zeros(nrms, dtype=np.uint16)
        rms = list(struct.unpack_from("<%df" % nrms, b, off))
    return err, rms, raw


def _parse_field(b: bytes) -> FieldData:
    off = 0
    alg, et, dim = struct.unpack_from("<IIi", b, off); off += 12
    mn = struct.unpack_from("<3f", b, off); off += 12
    mx = struct.unpack_from("<3f", b, off); off += 12
    band_width = struct.unpack_from("<f", b, off)[0]; off += 4
    band_block, band_axis = struct.unpack_from("<ii", b, off); off += 8
    wave_levels = struct.unpack_from("<i", b, off)[0]; off += 4
    wave_thresh = struct.unpack_from("<f", b, off)[0]; off += 4
    kept_bricks, kept_cells, stored, runtime = struct.unpack_from("<QQQQ", b, off); off += 32
    zlib_mode, word_count, hdr_count = struct.unpack_from("<III", b, off); off += 12
    hdr = list(struct.unpack_from("<%dI" % min(hdr_count, 16), b, off)); off += hdr_count * 4
    words = list(hdr)
    if zlib_mode:
        payload_words, blob_size = struct.unpack_from("<II", b, off); off += 8
        raw = zlib.decompress(b[off:off + blob_size])
        words += u32_words_from_bytes(raw)
    else:
        words += list(struct.unpack_from("<%dI" % max(0, word_count - hdr_count), b, off))
    return FieldData(alg, et, dim, tuple(mn), tuple(mx), band_width, band_block, band_axis,
                     wave_levels, wave_thresh, kept_bricks, kept_cells, stored, runtime,
                     bool(zlib_mode), words)


def _parse_cdec_name(b: bytes) -> Tuple[str, int]:
    off = 0
    def rdstr():
        nonlocal off
        n = struct.unpack_from("<I", b, off)[0]; off += 4
        s = b[off:off + n].decode("utf-8", "replace"); off += n
        return s
    _ver = rdstr()
    et = struct.unpack_from("<i", b, off)[0]; off += 4
    name = rdstr()
    return name, et


def parse_surface_samples(b: bytes) -> List[Tuple[float, float, float]]:
    n = struct.unpack_from("<I", b, 0)[0]
    out = []
    for i in range(n):
        pos = struct.unpack_from("<3f", b, 4 + i * 32)
        out.append(tuple(pos))
    return out


def load_asset(path: str) -> Asset:
    data = open(path, "rb").read()
    if data[:4] != b"SDFC":
        raise ValueError("not SDFC")
    version, flags, crc, nsec = struct.unpack_from("<IIII", data, 4)
    pos = 20
    sections: Dict[str, bytes] = {}
    for _ in range(nsec):
        tag, sver, ln = struct.unpack_from("<IIQ", data, pos); pos += 16
        sections[TAGS.get(tag, hex(tag))] = data[pos:pos + ln]
        pos += ln
    info = _parse_info(sections["INFO"])
    defs, insts, ops = _parse_expr(sections["EXPR"])
    nodes, residuals, half_res, oct_lod = _parse_octree(
        sections["OCTR"], info["root_min"], info["root_max"])
    err, rms, rms_raw = _parse_bounds(sections["BNDS"])
    fld = _parse_field(sections["FLD"]) if "FLD" in sections else None
    if fld is not None:
        alg_id = fld.algorithm
        if fld.evaluator in (8, 9, 10, 11, 12, 13, 14) and "CDEC" in sections:
            cname, cet = _parse_cdec_name(sections["CDEC"])
        else:
            cname, cet = ALGORITHM_NAMES.get(alg_id, ""), fld.evaluator
    else:
        alg_id = 0 if not defs else 0
        cname = ""
        # Analytical has no FLD; infer evaluator 0.
        if "CDEC" in sections:
            cname, cet = _parse_cdec_name(sections["CDEC"])
            for k, v in ALGORITHM_NAMES.items():
                if v == cname:
                    alg_id = k
                    break
        else:
            cname, cet = "analytical", 0
    surface_samples = parse_surface_samples(sections["RSFC"]) if "RSFC" in sections else []
    asset = Asset(
        path=path, file_bytes=data, sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data), version=version, sections=sections,
        info_raw=sections["INFO"], root_min=info["root_min"], root_max=info["root_max"],
        root_half=info["root_half"], max_lods=info["max_lods"], max_depth=info["max_depth"],
        lod_depth=info["lod_depth"], symmetry=info["symmetry"],
        has_reference_samples=info["has_ref_samples"], has_reference_grid=info["has_ref_grid"],
        expr_defs=defs, expr_insts=insts, expr_ops=ops,
        nodes=nodes, residuals=residuals, half_residuals=half_res,
        error_bounds=err, rms_errors=rms, rms_raw_half=rms_raw,
        field=fld, codec_name=cname, algorithm_id=alg_id,
        surface_samples=surface_samples,
    )
    return asset


# ---------------------------------------------------------------------------
# Adaptive runtime preparation (mirrors AdaptiveBuilder.cpp prepareAdaptiveRuntime)
# ---------------------------------------------------------------------------
def _f32_addmul(a: float, b: float) -> float:
    return f32(a + b)


def _predictive_predict_f32(grid: List[float], B: int, x: int, y: int, z: int,
                            predictor: int, wxB: int, wyB: int, wzB: int, anchor: float) -> float:
    def at(xx, yy, zz):
        return grid[xx + B * (yy + B * zz)]
    hx, hy, hz = x > 0, y > 0, z > 0
    def causal():
        if hx: return at(x - 1, y, z)
        if hy: return at(x, y - 1, z)
        if hz: return at(x, y, z - 1)
        return anchor
    if predictor == 0:
        return causal()
    if predictor == 1:
        wx = f32(wxB / 64.0)
        wy = f32(wyB / 64.0)
        wz = f32(wzB / 64.0)
        sumW = 0.0
        sumV = 0.0
        if hx:
            sumW = f32(sumW + abs(wx)); sumV = f32(sumV + f32(wx * at(x - 1, y, z)))
        if hy:
            sumW = f32(sumW + abs(wy)); sumV = f32(sumV + f32(wy * at(x, y - 1, z)))
        if hz:
            sumW = f32(sumW + abs(wz)); sumV = f32(sumV + f32(wz * at(x, y, z - 1)))
        if sumW < 1e-4:
            return causal()
        return f32(sumV / sumW)
    if predictor == 2:
        if hx and hy:
            return f32(f32(at(x - 1, y, z) + at(x, y - 1, z)) - at(x - 1, y - 1, z))
        if hx and hz:
            return f32(f32(at(x - 1, y, z) + at(x, y, z - 1)) - at(x - 1, y, z - 1))
        if hy and hz:
            return f32(f32(at(x, y - 1, z) + at(x, y, z - 1)) - at(x, y - 1, z - 1))
        return causal()
    s = 0.0
    cnt = 0
    if x >= 2:
        s = f32(s + f32(f32(2.0 * at(x - 1, y, z)) - at(x - 2, y, z))); cnt += 1
    if y >= 2:
        s = f32(s + f32(f32(2.0 * at(x, y - 1, z)) - at(x, y - 2, z))); cnt += 1
    if z >= 2:
        s = f32(s + f32(f32(2.0 * at(x, y, z - 1)) - at(x, y, z - 2))); cnt += 1
    if cnt == 0:
        return causal()
    return f32(s / float(cnt))


def _decode_adaptive_predictive(words: Sequence[int], word_offset: int, word_count: int,
                                anchor_bits: int, step_bits: int, bias_bits: int,
                                predictor: int, weights: int) -> List[float]:
    data = bytes_from_u32_words(words[word_offset:word_offset + word_count])
    br = BitReader(data, 0)
    q = []
    for _ in range(64):
        u = br.read_bits(8)
        if u & 0x80:
            u -= 256
        q.append(u)
    anchor_f = bitsf(anchor_bits)
    step_f = bitsf(step_bits)
    bias_f = bitsf(bias_bits)
    wx = (weights & 0xFF) - (256 if (weights & 0x80) else 0)
    wy = ((weights >> 8) & 0xFF) - (256 if ((weights >> 8) & 0x80) else 0)
    wz = ((weights >> 16) & 0xFF) - (256 if ((weights >> 16) & 0x80) else 0)
    grid = [0.0] * 64
    for z in range(4):
        for y in range(4):
            for x in range(4):
                idx = x + 4 * (y + 4 * z)
                pred = _predictive_predict_f32(grid, 4, x, y, z, predictor, wx, wy, wz, anchor_f)
                grid[idx] = f32(f32(pred + bias_f) + f32(float(q[idx]) * step_f))
    return grid


def _adaptive_disk_abs(asset: Asset, rel_off: int) -> int:
    w = asset.field.words
    disk_pool_base = w[9]
    return disk_pool_base + rel_off


def prepare_adaptive_runtime(asset: Asset) -> List[int]:
    """Rebuild the exact runtime gpuWords prepared by prepareAdaptiveRuntime for
    the codecs present in the compressed assets (1,2,3,5). Raises on others."""
    dw = asset.field.words
    if dw[0] != 13:
        raise ValueError("not adaptive")
    desc_base, dict_base, N = dw[1], dw[2], dw[3]
    dict_count = dw[8]
    disk_pool_base = dw[9]
    qbits = dw[5]
    disk_pool_words = dw[11]
    pool_base = dict_base + dict_count * 32
    runtime = [0] * pool_base
    for i in range(16):
        runtime[i] = dw[i]
    runtime[1] = 16
    runtime[2] = dict_base
    runtime[3] = N
    runtime[8] = dict_count
    runtime[9] = pool_base
    for i in range(dict_count * 32):
        runtime[dict_base + i] = dw[dict_base + i]
    rpool: List[int] = []
    for i in range(N):
        base = 16 + i * 16
        d0 = dw[base:base + 16]
        codec = d0[0] & 0xFF
        rel_off, pwords = d0[1], d0[2]
        disk_abs = disk_pool_base + rel_off
        rp: List[int] = []
        if codec == 0:
            pass
        elif codec in (1, 2):
            step = bitsf(d0[4])
            if qbits >= 32:
                coeff = [bitsf(dw[disk_abs + k]) for k in range(10)]
            else:
                q = unpack_quant_words(dw, disk_abs, pwords, 10, qbits)
                coeff = [f32(float(q[k]) * step) for k in range(10)]
            rp = [f32bits(c) for c in coeff]
        elif codec == 3:
            grid = _decode_adaptive_predictive(
                dw, disk_abs, pwords, d0[3], d0[4], d0[5],
                d0[12] & 0xFF, d0[14])
            for k in range(32):
                h0 = encode_half_bits_scalar(grid[2 * k])
                h1 = encode_half_bits_scalar(grid[2 * k + 1])
                rp.append(h0 | (h1 << 16))
        elif codec == 5:
            if pwords != 8:
                raise ValueError("adaptive BC4 payload must be 8 words")
            rp = list(dw[disk_abs:disk_abs + 8])
        else:
            raise NotImplementedError(f"adaptive local codec {codec} not implemented in prototype")
        if rp:
            abs_off = pool_base + len(rpool)
            rpool.extend(rp)
        else:
            abs_off = 0
        wb = 16 + i * 16
        for k in range(16):
            runtime[wb + k] = d0[k]
        runtime[wb + 1] = abs_off
        runtime[wb + 2] = len(rp)
    runtime.extend(rpool)
    runtime[11] = len(rpool)
    runtime[15] = 0x80000000
    return runtime


def original_runtime_payload_bytes(asset: Asset) -> int:
    """Bytes uploaded for gAlg by GpuRuntime::loadAsset (runtime.compat)."""
    f = asset.field
    if f is None:
        return 16 * 4
    w = f.words
    et = f.evaluator
    if et in (1, 2, 3, 4, 5, 6, 7, 10, 14):
        return len(w) * 4
    if et == 8:
        dim = w[1]; lods = max(1, w[4])
        samples = dim ** 3; half_words = (samples + 1) // 2
        return (16 + lods * half_words) * 4
    if et in (9, 11):
        dim = w[1]
        flags = w[15]
        if et == 9:
            lods = max(1, (flags >> 4) & 0xF)
        else:
            lods = max(1, (flags >> 4) & 0xF)
        samples = dim ** 3; half_words = (samples + 1) // 2
        return (16 + lods * half_words) * 4
    if et == 12:
        dim = w[1]; lods = max(1, w[4]); flags = w[15]
        if flags & 1:
            samples = dim ** 3; half_words = (samples + 1) // 2
            return (16 + lods * half_words) * 4
        # direct runtime: descriptors + FP32 cores
        desc_words = 12 * ((w[3]) ** 3)
        total = 16 + desc_words
        B = w[2]
        db = 16
        for bi in range(w[3] ** 3):
            d = w[db + bi * 12: db + bi * 12 + 12]
            r1 = d[0] & 0xFF; r2 = (d[0] >> 8) & 0xFF
            total += B * r1 + r1 * B * r2 + r2 * B
        return total * 4
    if et == 13:
        rt = prepare_adaptive_runtime(asset)
        return len(rt) * 4
    raise NotImplementedError(f"runtime payload estimation for evaluator {et}")


def original_runtime_upload_breakdown(asset: Asset) -> Dict[str, int]:
    n_nodes = max(len(asset.nodes), 1)
    n_res = max(len(asset.residuals), 1)
    ndefs = max(len(asset.expr_defs), 1)
    ninsts = max(len(asset.expr_insts), 1)
    nops = max(len(asset.expr_ops), 1)
    lods = asset.runtime_lods
    err = (len(asset.nodes) if asset.nodes else 0) * lods * 4
    alg = original_runtime_payload_bytes(asset)
    parts = {
        "alg": alg,
        "defs": ndefs * 40,
        "insts": ninsts * 76,
        "ops": nops * 16,
        "nodes": n_nodes * 48,
        "residuals": n_res * 32,
        "error_bounds": err,
        "lod_state": n_nodes * 16,
        "activation": n_nodes * 4,
    }
    return parts
