"""Offline CPSR compiler: lowers SDFC assets into page-local CPSR bundles."""
from __future__ import annotations

import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from asset import Asset, OctreeNode, parse_surface_samples
from common import (
    bitsf,
    bytes_from_u32_words,
    decode_half_bits_scalar,
    encode_half_bits_scalar,
    f32,
    f32bits,
)
from cpsr_format import (
    DIR_ENTRY_BYTES, FAM_HIER, FAM_SAMPLED, FMT_BC4_PAGE, FMT_DENSE_FP16,
    FMT_DENSE_FP32, FMT_MISC, FMT_NARROW_PAGE, FMT_NARROW_PROXY,
    FMT_PROGRAM_PAGE, FMT_TRANSFORM_PAGE, FMT_TREE_PAGE, FMT_TT_PAGE,
    FMT_WAVELET_LEVEL, HEADER_BYTES, K_ADAPTIVE, K_BC4, K_DENSE, K_NEURAL,
    K_NARROWBAND, K_RECURSIVE, K_TENSOR_TRAIN, K_TRANSFORM, K_WAVELET,
    PAGE_ALIGN, REF_NONE, align_up, pack_hot_node, ref_pack,
    serialize_bundle,
)
from orig_eval import extract_disk_pool, prepare_gpu_expr, sparse_transform_spec_from_header


def _bbox_from_nodes(nodes: Sequence[OctreeNode]) -> Tuple[float, ...]:
    if not nodes:
        return (0, 0, 0, 0, 0, 0)
    mn = [1e30, 1e30, 1e30]; mx = [-1e30, -1e30, -1e30]
    for n in nodes:
        for i in range(3):
            mn[i] = min(mn[i], n.center[i] - n.half)
            mx[i] = max(mx[i], n.center[i] + n.half)
    return (mn[0], mn[1], mn[2], mx[0], mx[1], mx[2])


def _morton3_8(ix: int, iy: int, iz: int) -> int:
    code = 0
    for b in range(8):
        code |= ((ix >> b) & 1) << (3 * b + 0)
        code |= ((iy >> b) & 1) << (3 * b + 1)
        code |= ((iz >> b) & 1) << (3 * b + 2)
    return code


def _base_header(asset: Asset, family: int, kernel: int) -> Dict[str, Any]:
    f = asset.field
    grid_dim = f.grid_dim if f is not None else 0
    gmin = f.grid_min if f is not None else (0.0, 0.0, 0.0)
    gmax = f.grid_max if f is not None else (0.0, 0.0, 0.0)
    return {
        "family": family, "kernel": kernel,
        "alg_id": asset.algorithm_id, "eval_type": asset.evaluator,
        "master_hash": asset.sha256, "source_size": asset.size_bytes,
        "root_min": asset.root_min, "root_max": asset.root_max, "root_half": asset.root_half,
        "grid_dim": grid_dim, "grid_min": gmin, "grid_max": gmax,
        "lod_count": asset.runtime_lods, "max_lods": max(asset.max_lods, 1),
        "max_depth": asset.max_depth, "lod_depth": asset.lod_depth,
        "blend_delta": 0.0, "quant_bits": 0,
        "param_u32": [0] * 8, "param_f32": [0.0] * 4,
        "batch_count": 1, "transfer_count": 1,
        "expr_defs": 0, "expr_insts": 0, "expr_ops": 0,
    }


def _compile_expr_program(asset: Asset) -> Optional[Dict[str, Any]]:
    defs, insts, ops = prepare_gpu_expr(asset)
    if not ops:
        return None
    defs_bytes = bytearray()
    for t, p in defs:
        if t not in range(9):
            raise NotImplementedError("unsupported primitive type in expression")
        if abs(p[7]) > 0:
            raise NotImplementedError("nonzero unused primitive p[7] not in 32 B prepared record")
        defs_bytes += struct.pack("<I7f", int(t), *[f32(x) for x in p[:7]])
    insts_bytes = bytearray()
    for it in insts:
        invM = it["invM"]
        insts_bytes += struct.pack("<I12f f 4f",
                                   (int(it["primDef"]) & 0xFFFF) | ((int(it["foldFlags"]) & 0xFFFF) << 16),
                                   *[f32(x) for x in invM], f32(it["distScale"]),
                                   *[f32(x) for x in it["foldParams"]])
    ops_bytes = bytearray()
    chain_flag = 1 if (len(ops) == 2 * sum(1 for o in ops if o[0] == 0) - 1) else 0
    for idx, (op, arg, k) in enumerate(ops):
        if op not in range(7) or arg > 0xFFFF:
            raise ValueError("expression op/arg out of range")
        padbit = chain_flag if idx == 0 else 0
        w0 = (int(op) & 0xF) | ((int(arg) & 0xFFFF) << 4) | ((padbit & 0xF) << 20)
        ops_bytes += struct.pack("<II", w0, f32bits(k))
    payload = bytes(defs_bytes) + bytes(insts_bytes) + bytes(ops_bytes)
    page = {
        "page_id": None,  # assigned by caller
        "format": FMT_PROGRAM_PAGE,
        "logical_data": payload,
        "node_offset": 0, "desc_offset": 0, "payload_offset": 0,
        "node_count": 0, "desc_count": 0, "desc_stride_words": 0,
        "payload_words": len(payload) // 4, "extra0": len(defs), "extra1": len(insts),
        "bbox": (0, 0, 0, 0, 0, 0),
        "descriptor_bytes": len(defs_bytes) + len(insts_bytes),
        "instruction_bytes": len(ops_bytes),
        "instruction_total": len(ops),
        "payload_bytes": 0,
        "node_bytes": 0, "error_bytes": 0, "error_count": 0,
    }
    return page


# ---------------------------------------------------------------------------
# Sampled-field lowering
# ---------------------------------------------------------------------------
def _compile_dense(asset: Asset, header: Dict[str, Any]):
    f = asset.field
    et = f.evaluator
    dim = f.grid_dim
    T = 16
    if dim % T != 0:
        raise NotImplementedError("dense CPSR tiling requires dim divisible by 16")
    nt = dim // T
    w = f.words
    pages = []
    if et == 1:
        arr = np.array(w[16:16 + dim ** 3], dtype=np.uint32).reshape((dim, dim, dim))
        fmt = FMT_DENSE_FP32
        sample_bytes = 4
    elif et == 2:
        need_words = (dim ** 3 + 1) // 2
        rw = np.array(w[16:16 + need_words], dtype=np.uint32)
        lo = (rw & 0xFFFF).astype(np.uint16)
        hi = ((rw >> 16) & 0xFFFF).astype(np.uint16)
        half = np.empty(need_words * 2, dtype=np.uint16)
        half[0::2] = lo; half[1::2] = hi
        arr = half[:dim ** 3].reshape((dim, dim, dim))
        fmt = FMT_DENSE_FP16
        sample_bytes = 2
    else:
        raise ValueError("wrong evaluator for dense compiler")
    if T < 1:
        raise ValueError
    for tz in range(nt):
        for ty in range(nt):
            for tx in range(nt):
                sub = arr[tz * T:(tz + 1) * T, ty * T:(ty + 1) * T, tx * T:(tx + 1) * T]
                # flatten x-fastest (C order of [z,y,x]) already
                data = sub.astype("<u4" if sample_bytes == 4 else "<u2").tobytes()
                if sample_bytes == 4:
                    data = sub.astype("<u4").tobytes()
                pid = tx + nt * (ty + nt * tz)
                gmin = f.grid_min; gmax = f.grid_max
                denom = dim - 1
                bmin = [gmin[i] + (([tx, ty, tz][i] * T) / denom) * (gmax[i] - gmin[i]) for i in range(3)]
                bmax = [gmin[i] + (([tx, ty, tz][i] * T + T - 1) / denom) * (gmax[i] - gmin[i]) for i in range(3)]
                pages.append({
                    "page_id": pid, "format": fmt, "logical_data": data,
                    "node_offset": 0, "desc_offset": 0, "payload_offset": 0,
                    "node_count": 0, "desc_count": 0, "desc_stride_words": 0,
                    "payload_words": len(data) // 4, "extra0": 0, "extra1": 0,
                    "bbox": tuple(bmin + bmax),
                    "payload_bytes": len(data), "node_bytes": 0, "descriptor_bytes": 0,
                    "instruction_bytes": 0, "instruction_total": 0,
                    "error_bytes": 0, "error_count": 0,
                })
    header["param_u32"][0] = T
    header["param_u32"][1] = dim
    header["param_u32"][2] = et
    header["quant_bits"] = 32 if et == 1 else 16
    return pages


def _compile_narrowband(asset: Asset, header: Dict[str, Any]):
    f = asset.field
    w = f.words
    dim = w[1]; B = w[2]; axis = w[3]
    total_bricks = axis ** 3
    BPN = 128
    n_pages = (total_bricks + BPN - 1) // BPN
    lookup_base = 16
    sign_base = lookup_base + total_bricks
    # Proxy page id after brick pages
    proxy_page_id = n_pages
    pages = []
    for pidx in range(n_pages):
        start = pidx * BPN
        end = min(total_bricks, start + BPN)
        count = end - start
        lookup = [0] * BPN
        signs = [0] * 4
        data_words = []
        for local, b in enumerate(range(start, end)):
            code = w[lookup_base + b]
            if code != 0:
                orig_off = code - 1
                brick = w[orig_off:orig_off + 365]
                local_off = 64 + 4 + len(data_words)
                lookup[local] = local_off + 1
                data_words.extend(brick)
            else:
                sb = w[sign_base + (b >> 5)]
                if (sb >> (b & 31)) & 1:
                    signs[local >> 5] |= 1 << (local & 31)
        words = []
        for k in range(0, BPN, 2):
            words.append((lookup[k] & 0xFFFF) | ((lookup[k + 1] & 0xFFFF) << 16))
        words.extend(signs)
        words.extend(data_words)
        data = np.array(words, dtype="<u4").tobytes()
        # spatial bbox from brick index range
        gmin = f.grid_min; gmax = f.grid_max
        bcoords = []
        for b in range(start, end):
            bx = b % axis; by = (b // axis) % axis; bz = b // (axis * axis)
            bcoords.append((bx, by, bz))
        if bcoords:
            bmin = [gmin[0] + min(c[0] for c in bcoords) / axis * (gmax[0] - gmin[0]),
                    gmin[1] + min(c[1] for c in bcoords) / axis * (gmax[1] - gmin[1]),
                    gmin[2] + min(c[2] for c in bcoords) / axis * (gmax[2] - gmin[2])]
            bmax = [gmin[0] + (max(c[0] for c in bcoords) + 1) / axis * (gmax[0] - gmin[0]),
                    gmin[1] + (max(c[1] for c in bcoords) + 1) / axis * (gmax[1] - gmin[1]),
                    gmin[2] + (max(c[2] for c in bcoords) + 1) / axis * (gmax[2] - gmin[2])]
        else:
            bmin = list(gmin); bmax = list(gmax)
        pages.append({
            "page_id": pidx, "format": FMT_NARROW_PAGE, "logical_data": data,
            "node_offset": 0, "desc_offset": 0, "payload_offset": 0,
            "node_count": 0, "desc_count": 0, "desc_stride_words": 0,
            "payload_words": len(words), "extra0": start, "extra1": count,
            "bbox": tuple(bmin + bmax),
            "payload_bytes": len(data), "node_bytes": 0, "descriptor_bytes": 0,
            "instruction_bytes": 0, "instruction_total": 0,
            "error_bytes": 0, "error_count": 0,
        })
    coarse_dim = w[12]
    coarse_base = w[15]
    if coarse_dim > 1:
        coarse_words = (coarse_dim ** 3 + 1) // 2
        cw = w[coarse_base:coarse_base + coarse_words]
        cdata = np.array(cw, dtype="<u4").tobytes()
        pages.append({
            "page_id": proxy_page_id, "format": FMT_NARROW_PROXY, "logical_data": cdata,
            "node_offset": 0, "desc_offset": 0, "payload_offset": 0,
            "node_count": 0, "desc_count": 0, "desc_stride_words": 0,
            "payload_words": len(cw), "extra0": coarse_dim, "extra1": 0,
            "bbox": tuple(list(f.grid_min) + list(f.grid_max)),
            "payload_bytes": len(cdata), "node_bytes": 0, "descriptor_bytes": 0,
            "instruction_bytes": 0, "instruction_total": 0,
            "error_bytes": 0, "error_count": 0,
        })
    header["param_u32"][0] = B
    header["param_u32"][1] = axis
    header["param_u32"][2] = dim
    header["param_u32"][3] = total_bricks
    header["param_u32"][4] = BPN
    header["param_u32"][5] = coarse_dim
    header["param_u32"][6] = proxy_page_id
    header["param_u32"][7] = n_pages
    header["param_f32"][0] = f.band_width
    header["quant_bits"] = 16
    return pages


def _compile_wavelet(asset: Asset, header: Dict[str, Any]):
    f = asset.field
    w = f.words
    dim = w[1]; max_level = w[4]; root_bits = w[5]
    pages = []
    for l in range(1, max_level + 1):
        tb = 16 + (l - 1) * 4
        bit_off = w[tb]; pref_off = w[tb + 1]; coeff_byte_base = w[tb + 2]
        scale_bits = w[tb + 3]
        cells = (1 << (l - 1)) ** 3
        bw_count = (cells + 31) // 32
        bit_words = w[bit_off:bit_off + bw_count]
        pref_words = w[pref_off:pref_off + bw_count]
        if l < max_level:
            end_word = w[16 + l * 4]
        else:
            end_word = len(w) - 2
        coeff_words = w[coeff_byte_base // 4:end_word]
        page_words = [l, cells, bw_count, bw_count, len(coeff_words) * 4, scale_bits, 0, 0]
        page_words += bit_words + pref_words + coeff_words
        data = np.array(page_words, dtype="<u4").tobytes()
        pages.append({
            "page_id": l, "format": FMT_WAVELET_LEVEL, "logical_data": data,
            "node_offset": 0, "desc_offset": 0, "payload_offset": 0,
            "node_count": 0, "desc_count": 0, "desc_stride_words": 0,
            "payload_words": len(page_words), "extra0": l, "extra1": 0,
            "bbox": tuple(list(f.grid_min) + list(f.grid_max)),
            "payload_bytes": len(data), "node_bytes": 0, "descriptor_bytes": 0,
            "instruction_bytes": 0, "instruction_total": 0,
            "error_bytes": 0, "error_count": 0,
        })
    header["param_u32"][0] = max_level
    header["param_u32"][1] = root_bits
    header["param_u32"][2] = dim
    header["param_u32"][3] = f.wavelet_levels
    header["quant_bits"] = 8
    return pages


def _compile_block_transform(asset: Asset, header: Dict[str, Any]):
    f = asset.field
    w = f.words
    dim = w[1]; B = w[2]; axis = w[3]; qb = w[5]
    flags = w[15]; desc_base = w[12]; desc_words = w[14]
    spec = sparse_transform_spec_from_header(9, flags, w[4])
    if spec["mode"] != 0:
        raise NotImplementedError("only DCT block_transform asset is lowered in this prototype")
    pool, _ = extract_disk_pool(w)
    N = B ** 3
    weight_words = pool[:N]
    weight_page_id = 64  # block tile pages are 0..63 for 16^3/4^3
    pages = []
    TBLK = 4
    blocks_axis = axis
    if blocks_axis % TBLK != 0:
        raise NotImplementedError("block grid axis not divisible by tile 4")
    tiles_axis = blocks_axis // TBLK
    pid_next = 0
    for tz in range(tiles_axis):
        for ty in range(tiles_axis):
            for tx in range(tiles_axis):
                desc_bytes = bytearray()
                payload_words: List[int] = []
                for lbz in range(TBLK):
                    for lby in range(TBLK):
                        for lbx in range(TBLK):
                            bx = tx * TBLK + lbx; by = ty * TBLK + lby; bz = tz * TBLK + lbz
                            bi = bx + axis * (by + axis * bz)
                            base = desc_base + bi * desc_words
                            p = w[base:base + 12]
                            if any(x != 0 for x in p[7:12]):
                                raise NotImplementedError("nonzero unused transform descriptor words")
                            K = p[0]
                            if K < 1 or K > N:
                                raise ValueError("bad transform K")
                            idx_off_orig = p[2]; coeff_off_orig = p[3]
                            K_w1 = p[1]
                            idx_words = (K + 1) // 2
                            coeff_words = (K * qb + 31) // 32
                            idx_stream = pool[idx_off_orig:idx_off_orig + idx_words]
                            coeff_stream = pool[coeff_off_orig:coeff_off_orig + coeff_words]
                            local_idx_off = len(payload_words)
                            payload_words.extend(idx_stream)
                            local_coeff_off = len(payload_words)
                            payload_words.extend(coeff_stream)
                            desc_bytes += struct.pack(
                                "<8I", K, K_w1, local_idx_off, local_coeff_off,
                                p[4], p[5], p[6], 0)
                payload_offset = align_up(len(desc_bytes), 16)
                data = bytearray(payload_offset + 4 * len(payload_words))
                data[:len(desc_bytes)] = desc_bytes
                if payload_words:
                    data[payload_offset:payload_offset + 4 * len(payload_words)] = np.array(payload_words, dtype="<u4").tobytes()
                gmin = f.grid_min; gmax = f.grid_max
                bmin = [gmin[i] + ([tx, ty, tz][i] * TBLK * B) / (dim - 1) * (gmax[i] - gmin[i]) for i in range(3)]
                bmax = [gmin[i] + (([tx, ty, tz][i] * TBLK + TBLK) * B) / (dim - 1) * (gmax[i] - gmin[i]) for i in range(3)]
                pages.append({
                    "page_id": pid_next, "format": FMT_TRANSFORM_PAGE, "logical_data": bytes(data),
                    "node_offset": 0, "desc_offset": 0, "payload_offset": payload_offset,
                    "node_count": 0, "desc_count": TBLK ** 3,
                    "desc_stride_words": 8, "payload_words": len(payload_words),
                    "extra0": TBLK, "extra1": 0,
                    "bbox": tuple(bmin + bmax),
                    "node_bytes": 0, "descriptor_bytes": len(desc_bytes),
                    "payload_bytes": 4 * len(payload_words),
                    "instruction_bytes": 0, "instruction_total": 0,
                    "error_bytes": 0, "error_count": 0,
                })
                pid_next += 1
    # weight table page
    wdata = np.array(weight_words, dtype="<u4").tobytes()
    pages.append({
        "page_id": weight_page_id, "format": FMT_MISC, "logical_data": wdata,
        "node_offset": 0, "desc_offset": 0, "payload_offset": 0,
        "node_count": 0, "desc_count": 0, "desc_stride_words": 0,
        "payload_words": len(weight_words), "extra0": 0, "extra1": 0,
        "bbox": (0, 0, 0, 0, 0, 0),
        "node_bytes": 0, "descriptor_bytes": 0, "payload_bytes": len(wdata),
        "instruction_bytes": 0, "instruction_total": 0,
        "error_bytes": 0, "error_count": 0,
    })
    header["param_u32"][0] = B
    header["param_u32"][1] = axis
    header["param_u32"][2] = qb
    header["param_u32"][3] = spec["layers"]
    header["param_u32"][4] = spec["mode"]
    header["param_u32"][5] = weight_page_id
    header["param_u32"][6] = TBLK
    header["param_u32"][7] = tiles_axis
    header["quant_bits"] = qb
    return pages


def _compile_tensor_train(asset: Asset, header: Dict[str, Any]):
    f = asset.field
    w = f.words
    dim = w[1]; B = w[2]; axis = w[3]; num_lods = w[4]; qb = w[5]
    flags = w[15]; desc_base = w[12]; desc_words = w[14]
    pool, _ = extract_disk_pool(w)
    cache_mode = (flags & 1) != 0
    TBLK = 4
    if axis % TBLK != 0:
        raise NotImplementedError("TT block grid axis not divisible by tile 4")
    tiles_axis = axis // TBLK
    pages = []
    pid_next = 0
    for tz in range(tiles_axis):
        for ty in range(tiles_axis):
            for tx in range(tiles_axis):
                desc_bytes = bytearray()
                payload_words: List[int] = []
                for lbz in range(TBLK):
                    for lby in range(TBLK):
                        for lbx in range(TBLK):
                            bx = tx * TBLK + lbx; by = ty * TBLK + lby; bz = tz * TBLK + lbz
                            bi = bx + axis * (by + axis * bz)
                            base = desc_base + bi * desc_words
                            d = w[base:base + 12]
                            if any(x != 0 for x in d[5:12]):
                                raise NotImplementedError("nonzero unused TT descriptor words")
                            r1 = d[0] & 0xFF; r2 = (d[0] >> 8) & 0xFF
                            core_off_orig = d[1]
                            nvals = B * r1 + r1 * B * r2 + r2 * B
                            core_words = (nvals * qb + 31) // 32
                            core = pool[core_off_orig:core_off_orig + core_words]
                            local_core = len(payload_words)
                            payload_words.extend(core)
                            desc_bytes += struct.pack(
                                "<8I", (r1 & 0xFF) | ((r2 & 0xFF) << 8), local_core,
                                d[2], d[3], d[4], 0, 0, 0)
                payload_offset = align_up(len(desc_bytes), 16)
                data = bytearray(payload_offset + 4 * len(payload_words))
                data[:len(desc_bytes)] = desc_bytes
                if payload_words:
                    data[payload_offset:payload_offset + 4 * len(payload_words)] = np.array(payload_words, dtype="<u4").tobytes()
                gmin = f.grid_min; gmax = f.grid_max
                bmin = [gmin[i] + ([tx, ty, tz][i] * TBLK * B) / (dim - 1) * (gmax[i] - gmin[i]) for i in range(3)]
                bmax = [gmin[i] + (([tx, ty, tz][i] * TBLK + TBLK) * B) / (dim - 1) * (gmax[i] - gmin[i]) for i in range(3)]
                pages.append({
                    "page_id": pid_next, "format": FMT_TT_PAGE, "logical_data": bytes(data),
                    "node_offset": 0, "desc_offset": 0, "payload_offset": payload_offset,
                    "node_count": 0, "desc_count": TBLK ** 3,
                    "desc_stride_words": 8, "payload_words": len(payload_words),
                    "extra0": TBLK, "extra1": 0,
                    "bbox": tuple(bmin + bmax),
                    "node_bytes": 0, "descriptor_bytes": len(desc_bytes),
                    "payload_bytes": 4 * len(payload_words),
                    "instruction_bytes": 0, "instruction_total": 0,
                    "error_bytes": 0, "error_count": 0,
                })
                pid_next += 1
    header["param_u32"][0] = B
    header["param_u32"][1] = axis
    header["param_u32"][2] = qb
    header["param_u32"][3] = num_lods
    header["param_u32"][4] = 1 if cache_mode else 0
    header["param_u32"][5] = TBLK
    header["param_u32"][6] = tiles_axis
    header["param_u32"][7] = 0
    header["quant_bits"] = qb
    return pages


def _compile_bc4(asset: Asset, header: Dict[str, Any]):
    f = asset.field
    w = f.words
    dim = w[1]; fmt_mode = w[2] & 3; axis = w[3]
    blocks_per_slice = axis * axis
    pages = []
    for z in range(dim):
        start_word = 16 + z * blocks_per_slice * 2
        words = w[start_word:start_word + blocks_per_slice * 2]
        data = np.array(words, dtype="<u4").tobytes()
        gmin = f.grid_min; gmax = f.grid_max
        bmin = [gmin[0], gmin[1], gmin[2] + z / max(dim - 1, 1) * (gmax[2] - gmin[2])]
        bmax = [gmax[0], gmax[1], gmin[2] + z / max(dim - 1, 1) * (gmax[2] - gmin[2])]
        pages.append({
            "page_id": z, "format": FMT_BC4_PAGE, "logical_data": data,
            "node_offset": 0, "desc_offset": 0, "payload_offset": 0,
            "node_count": 0, "desc_count": 0, "desc_stride_words": 0,
            "payload_words": len(words), "extra0": z, "extra1": 0,
            "bbox": tuple(bmin + bmax),
            "payload_bytes": len(data), "node_bytes": 0, "descriptor_bytes": 0,
            "instruction_bytes": 0, "instruction_total": 0,
            "error_bytes": 0, "error_count": 0,
        })
    header["param_u32"][0] = fmt_mode
    header["param_u32"][1] = dim
    header["param_u32"][2] = axis
    header["param_f32"][0] = bitsf(w[12])
    header["param_f32"][1] = bitsf(w[13])
    header["quant_bits"] = 8
    return pages


# ---------------------------------------------------------------------------
# Hierarchical tree lowering
# ---------------------------------------------------------------------------
def _plan_tree_pages(asset: Asset, cap: int = 512):
    N = len(asset.nodes)
    if N == 0:
        return []
    chunk_set = set()
    chunks = []
    root_chunk = [0]
    chunks.append(root_chunk); chunk_set.add(0)
    for i, n in enumerate(asset.nodes):
        if n.firstChild >= 0:
            ch = list(range(n.firstChild, n.firstChild + 8))
            for c in ch:
                if c < 0 or c >= N:
                    raise ValueError("child out of bounds")
            chunks.append(ch)
            chunk_set.update(ch)
    for i in range(N):
        if i not in chunk_set:
            chunks.append([i])
    # Spatial Morton key from chunk average center normalized to root bounds.
    rmin = asset.root_min; rmax = asset.root_max
    def chunk_key(ch):
        cx = sum(asset.nodes[i].center[0] for i in ch) / len(ch)
        cy = sum(asset.nodes[i].center[1] for i in ch) / len(ch)
        cz = sum(asset.nodes[i].center[2] for i in ch) / len(ch)
        q = []
        for v, lo, hi in ((cx, rmin[0], rmax[0]), (cy, rmin[1], rmax[1]), (cz, rmin[2], rmax[2])):
            t = 0.0 if hi - lo < 1e-9 else (v - lo) / (hi - lo)
            q.append(int(max(0, min(255, round(t * 255)))))
        return (_morton3_8(*q), ch[0])
    chunks.sort(key=chunk_key)
    pages_nodes: List[List[int]] = []
    cur: List[int] = []
    for ch in chunks:
        if len(cur) + len(ch) > cap and cur:
            pages_nodes.append(cur)
            cur = []
        cur.extend(ch)
        if len(cur) == cap:
            pages_nodes.append(cur)
            cur = []
    if cur:
        pages_nodes.append(cur)
    # Map original index -> (page_id, local_idx)
    loc = {}
    for pid, nodes in enumerate(pages_nodes):
        for li, oi in enumerate(nodes):
            loc[oi] = (pid, li)
    # Validate child chunk contiguity inside page
    for i, n in enumerate(asset.nodes):
        if n.firstChild >= 0:
            p0, l0 = loc[n.firstChild]
            for o in range(8):
                p, l = loc[n.firstChild + o]
                if p != p0 or l != l0 + o:
                    raise AssertionError("child chunk not contiguous in page")
    return pages_nodes, loc


def _pack_tree_page_common(asset: Asset, header: Dict[str, Any], pages_nodes, loc,
                           kernel: int, desc_stride_words: int, cold_stride_words: int,
                           make_desc_and_payload_fn):
    """make_desc_and_payload_fn(orig_idx_list_in_desc_order, orig_idx->local_idx)
    returns list of (orig_idx, desc_bytes, node_type_label). Payload word list is built by callback via context.
    We implement a specialized closure below per codec instead.
    """
    raise NotImplementedError


def _compile_recursive_tree(asset: Asset, header: Dict[str, Any]):
    w = asset.field.words
    desc_base = w[1]
    qbits = w[5]
    pages_nodes, loc = _plan_tree_pages(asset)
    # Program page first? assign IDs after tree pages
    tree_page_count = len(pages_nodes)
    program_page = _compile_expr_program(asset)
    program_page_id = tree_page_count if program_page is not None else 0xFFFFFFFF
    if program_page is not None:
        program_page["page_id"] = program_page_id
    lod_count = asset.max_lods
    pages = []
    stats_program = None
    for pid, orig_nodes in enumerate(pages_nodes):
        nloc = len(orig_nodes)
        local_index = {oi: li for li, oi in enumerate(orig_nodes)}
        # Descriptor order clusters by model type.
        desc_order = sorted(orig_nodes, key=lambda oi: ((w[desc_base + oi * 8] & 0xFF), local_index[oi]))
        desc_of_local = {}
        desc_bytes = bytearray()
        payload_words: List[int] = []
        payload_bytes_raw = 0  # coeff bytes
        for desc_i, oi in enumerate(desc_order):
            base = desc_base + oi * 8
            w0 = w[base]
            model_type = w0 & 0xFF
            flags = (w0 >> 8) & 0xF
            coeff_off_orig = w[base + 1]
            count = w[base + 2]
            step_bits = w[base + 3]
            lip_bits = w[base + 4]
            mask = w[base + 5]
            cert_bits = w[base + 6]
            emp_bits = w[base + 7]
            if model_type > 0xF or flags > 0xF or count > 0xFF:
                raise ValueError("recursive desc out of pack range")
            if count > 0:
                per = 1 if qbits == 32 else (2 if qbits == 16 else 4)
                need = (count + per - 1) // per
                coeff_words = w[coeff_off_orig:coeff_off_orig + need]
                local_off = len(payload_words)
                payload_words.extend(coeff_words)
                payload_bytes_raw += 4 * len(coeff_words)
            else:
                local_off = 0
            if local_off > 0xFFFF:
                raise ValueError("recursive coeff offset exceeds 16-bit page-local range")
            dw0 = (model_type & 0xF) | ((flags & 0xF) << 4) | ((count & 0xFF) << 8) | ((local_off & 0xFFFF) << 16)
            desc_bytes += struct.pack("<6I", dw0, step_bits, lip_bits, mask, cert_bits, emp_bits)
            desc_of_local[local_index[oi]] = desc_i
        # Cold sidecar in node local order
        cold = bytearray()
        for oi in orig_nodes:
            nd = asset.nodes[oi]
            cold += struct.pack("<2i", nd.primitiveCount, nd.residualIndex)
        # Error section in node local order
        err_f32 = bytearray()
        err_rms = bytearray()
        for oi in orig_nodes:
            for l in range(lod_count):
                idx = oi * lod_count + l
                eb = asset.error_bounds[idx] if idx < len(asset.error_bounds) else 0.0
                err_f32 += struct.pack("<f", eb)
                h = int(asset.rms_raw_half[idx]) if idx < len(asset.rms_raw_half) else 0
                err_rms += struct.pack("<H", h)
        # Nodes hot records
        node_bytes = bytearray()
        for li, oi in enumerate(orig_nodes):
            nd = asset.nodes[oi]
            child_ref = REF_NONE
            if nd.firstChild >= 0:
                cp, cl = loc[nd.firstChild]
                child_ref = ref_pack(cp, cl)
            parent_ref = REF_NONE
            if nd.parent >= 0:
                pp, pl = loc[nd.parent]
                parent_ref = ref_pack(pp, pl)
            payload_ref = ref_pack(pid, desc_of_local[li])
            node_type = w[desc_base + oi * 8] & 0xFF
            node_bytes += pack_hot_node(nd.ix, nd.iy, nd.iz, nd.depth, nd.maxAvailableLod,
                                        nd.flags, nd.explanation, child_ref, parent_ref,
                                        payload_ref, node_type)
        # Assemble page data
        nodes_off = 0
        desc_off = len(node_bytes)  # multiple of 16
        payload_off = align_up(desc_off + len(desc_bytes), 16)
        payload_data = np.array(payload_words, dtype="<u4").tobytes() if payload_words else b""
        err_off = align_up(payload_off + len(payload_data), 4)
        err_data = bytes(err_f32) + bytes(err_rms)
        logical = bytearray(err_off + len(err_data))
        logical[nodes_off:nodes_off + len(node_bytes)] = node_bytes
        logical[desc_off:desc_off + len(desc_bytes)] = desc_bytes
        if payload_data:
            logical[payload_off:payload_off + len(payload_data)] = payload_data
        logical[err_off:err_off + len(err_data)] = err_data
        pages.append({
            "page_id": pid, "format": FMT_TREE_PAGE, "logical_data": bytes(logical),
            "node_offset": nodes_off, "desc_offset": desc_off, "payload_offset": payload_off,
            "err_offset": err_off, "cold_offset": 0,
            "node_count": nloc, "desc_count": nloc, "desc_stride_words": 6,
            "payload_words": len(payload_words), "extra0": 0, "extra1": 2,
            "bbox": _bbox_from_nodes([asset.nodes[oi] for oi in orig_nodes]),
            "cold_bytes": bytes(cold),
            "node_bytes": len(node_bytes), "descriptor_bytes": len(desc_bytes),
            "payload_bytes": 4 * len(payload_words),
            "instruction_bytes": 0, "instruction_total": 0,
            "error_bytes": len(err_data), "error_count": nloc * lod_count,
        })
    if program_page is not None:
        pages.append(program_page)
    header["family"] = FAM_HIER
    header["kernel"] = K_RECURSIVE
    header["quant_bits"] = qbits
    header["param_u32"][0] = 6
    header["param_u32"][1] = qbits
    header["param_u32"][2] = w[7]
    header["param_u32"][3] = program_page_id
    header["param_u32"][4] = 2  # cold stride words
    header["param_f32"][0] = bitsf(w[4])
    header["blend_delta"] = bitsf(w[4])
    header["expr_defs"] = len(asset.expr_defs)
    header["expr_insts"] = len(asset.expr_insts)
    header["expr_ops"] = len(asset.expr_ops)
    return pages


def _compile_adaptive_tree(asset: Asset, header: Dict[str, Any]):
    w = asset.field.words
    dw = w
    N = dw[3]; qbits = dw[5]; dict_count = dw[8]
    if dict_count != 0:
        raise NotImplementedError("adaptive dictionary pages not implemented (asset dict_count must be 0)")
    disk_pool_base = dw[9]
    pages_nodes, loc = _plan_tree_pages(asset)
    tree_page_count = len(pages_nodes)
    program_page = _compile_expr_program(asset)
    program_page_id = tree_page_count if program_page is not None else 0xFFFFFFFF
    if program_page is not None:
        program_page["page_id"] = program_page_id
    lod_count = asset.max_lods
    pages = []
    for pid, orig_nodes in enumerate(pages_nodes):
        nloc = len(orig_nodes)
        local_index = {oi: li for li, oi in enumerate(orig_nodes)}
        desc_order = sorted(orig_nodes, key=lambda oi: ((dw[16 + oi * 16] & 0xFF), local_index[oi]))
        desc_of_local = {}
        desc_bytes = bytearray()
        payload_words: List[int] = []
        for desc_i, oi in enumerate(desc_order):
            base = 16 + oi * 16
            d0 = dw[base:base + 16]
            codec = d0[0] & 0xFF
            rel_off = d0[1]; pwords = d0[2]
            if pwords > 0xFF or pwords < 0:
                raise ValueError("adaptive pWords out of 8-bit pack range")
            disk_abs = disk_pool_base + rel_off
            local_payload = list(dw[disk_abs:disk_abs + pwords])
            local_off = len(payload_words)
            if local_off > 0xFFFFFF:
                raise ValueError("adaptive local payload offset exceeds 24-bit range")
            payload_words.extend(local_payload)
            dw1 = (local_off & 0xFFFFFF) | ((pwords & 0xFF) << 24)
            desc_bytes += struct.pack("<10I", d0[0], dw1, d0[3], d0[4], d0[5],
                                      d0[12], d0[13], d0[14], d0[15], d0[6])
            desc_of_local[local_index[oi]] = desc_i
        cold = bytearray()
        for oi in orig_nodes:
            nd = asset.nodes[oi]
            base = 16 + oi * 16
            d0 = dw[base:base + 16]
            cold += struct.pack("<7I", nd.primitiveCount & 0xFFFFFFFF, nd.residualIndex & 0xFFFFFFFF,
                                d0[7], d0[8], d0[9], d0[10], d0[11])
        err_f32 = bytearray(); err_rms = bytearray()
        for oi in orig_nodes:
            for l in range(lod_count):
                idx = oi * lod_count + l
                eb = asset.error_bounds[idx] if idx < len(asset.error_bounds) else 0.0
                err_f32 += struct.pack("<f", eb)
                h = int(asset.rms_raw_half[idx]) if idx < len(asset.rms_raw_half) else 0
                err_rms += struct.pack("<H", h)
        node_bytes = bytearray()
        for li, oi in enumerate(orig_nodes):
            nd = asset.nodes[oi]
            child_ref = REF_NONE
            if nd.firstChild >= 0:
                cp, cl = loc[nd.firstChild]; child_ref = ref_pack(cp, cl)
            parent_ref = REF_NONE
            if nd.parent >= 0:
                pp, pl = loc[nd.parent]; parent_ref = ref_pack(pp, pl)
            payload_ref = ref_pack(pid, desc_of_local[li])
            node_type = dw[16 + oi * 16] & 0xFF
            node_bytes += pack_hot_node(nd.ix, nd.iy, nd.iz, nd.depth, nd.maxAvailableLod,
                                        nd.flags, nd.explanation, child_ref, parent_ref,
                                        payload_ref, node_type)
        nodes_off = 0
        desc_off = len(node_bytes)
        payload_off = align_up(desc_off + len(desc_bytes), 16)
        payload_data = np.array(payload_words, dtype="<u4").tobytes() if payload_words else b""
        err_off = align_up(payload_off + len(payload_data), 4)
        err_data = bytes(err_f32) + bytes(err_rms)
        logical = bytearray(err_off + len(err_data))
        logical[0:len(node_bytes)] = node_bytes
        logical[desc_off:desc_off + len(desc_bytes)] = desc_bytes
        if payload_data:
            logical[payload_off:payload_off + len(payload_data)] = payload_data
        logical[err_off:err_off + len(err_data)] = err_data
        pages.append({
            "page_id": pid, "format": FMT_TREE_PAGE, "logical_data": bytes(logical),
            "node_offset": nodes_off, "desc_offset": desc_off, "payload_offset": payload_off,
            "err_offset": err_off, "cold_offset": 0,
            "node_count": nloc, "desc_count": nloc, "desc_stride_words": 10,
            "payload_words": len(payload_words), "extra0": 0, "extra1": 7,
            "bbox": _bbox_from_nodes([asset.nodes[oi] for oi in orig_nodes]),
            "cold_bytes": bytes(cold),
            "node_bytes": len(node_bytes), "descriptor_bytes": len(desc_bytes),
            "payload_bytes": 4 * len(payload_words),
            "instruction_bytes": 0, "instruction_total": 0,
            "error_bytes": len(err_data), "error_count": nloc * lod_count,
        })
    if program_page is not None:
        pages.append(program_page)
    header["family"] = FAM_HIER
    header["kernel"] = K_ADAPTIVE
    header["quant_bits"] = qbits
    header["param_u32"][0] = 10
    header["param_u32"][1] = qbits
    header["param_u32"][2] = dw[7]
    header["param_u32"][3] = program_page_id
    header["param_u32"][4] = dict_count
    header["param_u32"][5] = 7
    header["param_f32"][0] = bitsf(dw[4])
    header["blend_delta"] = bitsf(dw[4])
    header["expr_defs"] = len(asset.expr_defs)
    header["expr_insts"] = len(asset.expr_insts)
    header["expr_ops"] = len(asset.expr_ops)
    return pages


def _compile_neural_tree(asset: Asset, header: Dict[str, Any]):
    w = asset.field.words
    desc_base = w[1]; instr_base = w[2]; N = w[3]; dict_base = w[4]
    qbits = w[5]; root = w[6]; max_depth = w[7]; D = w[8]; I = w[9]
    max_lods = w[10]; pool_base = w[11]; pool_words = w[12]
    if D != 0:
        raise NotImplementedError("neural dictionary lowering not implemented (asset D must be 0)")
    if (instr_base - desc_base) != 12 * N:
        raise ValueError("unexpected neural instruction base")
    param_slots = pool_words * 2 if qbits == 16 else pool_words
    def orig_slot_bits(slot: int) -> int:
        if qbits == 32:
            return w[pool_base + slot] & 0xFFFFFFFF
        word = w[pool_base + (slot >> 1)]
        return (word >> 16) & 0xFFFF if (slot & 1) else word & 0xFFFF
    pages_nodes, loc = _plan_tree_pages(asset)
    lod_count = asset.max_lods
    pages = []
    for pid, orig_nodes in enumerate(pages_nodes):
        nloc = len(orig_nodes)
        local_index = {oi: li for li, oi in enumerate(orig_nodes)}
        desc_order = sorted(orig_nodes, key=lambda oi: ((w[desc_base + oi * 12] & 0xFF), local_index[oi]))
        desc_of_local = {}
        desc_bytes = bytearray()
        instr_records: List[Tuple[int, int]] = []
        instr_dedup: Dict[Tuple[int, int], int] = {}
        param_slots_page: List[int] = []
        param_map: Dict[int, int] = {}
        def map_range(orig_off: int, length: int) -> int:
            first = None
            for s in range(orig_off, orig_off + length):
                if s < 0 or s >= param_slots:
                    raise ValueError("neural param slot out of range")
                if s not in param_map:
                    param_map[s] = len(param_slots_page)
                    param_slots_page.append(orig_slot_bits(s))
                if first is None:
                    first = param_map[s]
            return 0 if first is None else first
        for desc_i, oi in enumerate(desc_order):
            base = desc_base + oi * 12
            d = w[base:base + 12]
            w0 = d[0]
            kind = w0 & 0xFF; flags = (w0 >> 8) & 0xFF
            orig_start = d[1]; orig_count = d[2]
            lip_bits = d[3]; emp_bits = d[4]; cert_bits = d[5]
            eval_bits = d[6]; prim_count = d[7]; dict_count = d[8]
            meta = d[9]; storage_bits = d[10]
            orig_w11 = d[11]
            if orig_w11 != 0:
                raise NotImplementedError("nonzero unused neural descriptor word 11")
            if prim_count > 0xFFFF or dict_count > 0xFFFF:
                raise ValueError("neural prim/dict counts exceed 16-bit packing")
            local_start = 0; local_count = 0
            if kind != 1 and orig_count > 0:
                if orig_start < instr_base or (orig_start - instr_base) % 4 != 0:
                    raise ValueError("bad neural instruction start")
                start_idx = (orig_start - instr_base) // 4
                key = (start_idx, orig_count)
                if key in instr_dedup:
                    local_start = instr_dedup[key]
                    local_count = orig_count
                else:
                    local_start = len(instr_records)
                    for j in range(orig_count):
                        ii = start_idx + j
                        if ii < 0 or ii >= I:
                            raise ValueError("neural instruction index out of range")
                        ib = instr_base + ii * 4
                        op = w[ib] & 0xFF
                        a = w[ib + 1]; b = w[ib + 2]; c = w[ib + 3]
                        if op == 0:
                            if b > 0xF or c > 0xFF:
                                raise ValueError("neural primitive instr field out of pack range")
                            p_off = map_range(a, 24)
                            w0p = op | ((b & 0xF) << 4) | ((c & 0xFF) << 8)
                            w1p = p_off
                        elif op == 9:
                            if a < 0 or a + b > param_slots:
                                raise ValueError("neural polynomial param range out of bounds")
                            p_off = map_range(a, b)
                            w0p = op | ((b & 0xFF) << 4)
                            w1p = p_off
                        elif 2 <= op <= 8:
                            w0p = op
                            w1p = a  # exact float bits k
                        elif op == 1:
                            raise NotImplementedError("neural dictionary-reference instruction not implemented")
                        elif op == 10:
                            raise NotImplementedError("neural polynomial-template opcode not implemented")
                        else:
                            raise NotImplementedError(f"unknown neural opcode {op}")
                        instr_records.append((w0p, w1p))
                    local_count = orig_count
                    instr_dedup[key] = local_start
            elif kind != 1 and orig_count == 0:
                local_start = 0; local_count = 0
            desc_bytes += struct.pack(
                "<10I", w0, local_start, local_count, lip_bits, emp_bits,
                cert_bits, eval_bits, (prim_count & 0xFFFF) | ((dict_count & 0xFFFF) << 16),
                meta, storage_bits)
            desc_of_local[local_index[oi]] = desc_i
        # Finalize neural page payload: instructions (2 words each) + param pool words.
        payload_words: List[int] = []
        for a, b in instr_records:
            payload_words.append(a); payload_words.append(b)
        param_words: List[int] = []
        if qbits == 16:
            for k in range(0, len(param_slots_page), 2):
                lo = param_slots_page[k] & 0xFFFF
                hi = (param_slots_page[k + 1] & 0xFFFF) if k + 1 < len(param_slots_page) else 0
                param_words.append(lo | (hi << 16))
        else:
            param_words = [v & 0xFFFFFFFF for v in param_slots_page]
        payload_words.extend(param_words)
        instr_word_prefix = len(instr_records) * 2
        # cold sidecar
        cold = bytearray()
        for oi in orig_nodes:
            nd = asset.nodes[oi]
            cold += struct.pack("<2i", nd.primitiveCount, nd.residualIndex)
        err_f32 = bytearray(); err_rms = bytearray()
        for oi in orig_nodes:
            for l in range(lod_count):
                idx = oi * lod_count + l
                eb = asset.error_bounds[idx] if idx < len(asset.error_bounds) else 0.0
                err_f32 += struct.pack("<f", eb)
                h = int(asset.rms_raw_half[idx]) if idx < len(asset.rms_raw_half) else 0
                err_rms += struct.pack("<H", h)
        node_bytes = bytearray()
        for li, oi in enumerate(orig_nodes):
            nd = asset.nodes[oi]
            child_ref = REF_NONE
            if nd.firstChild >= 0:
                cp, cl = loc[nd.firstChild]; child_ref = ref_pack(cp, cl)
            parent_ref = REF_NONE
            if nd.parent >= 0:
                pp, pl = loc[nd.parent]; parent_ref = ref_pack(pp, pl)
            payload_ref = ref_pack(pid, desc_of_local[li])
            node_type = w[desc_base + oi * 12] & 0xFF
            node_bytes += pack_hot_node(nd.ix, nd.iy, nd.iz, nd.depth, nd.maxAvailableLod,
                                        nd.flags, nd.explanation, child_ref, parent_ref,
                                        payload_ref, node_type)
        nodes_off = 0
        desc_off = len(node_bytes)
        payload_off = align_up(desc_off + len(desc_bytes), 16)
        payload_data = np.array(payload_words, dtype="<u4").tobytes() if payload_words else b""
        err_off = align_up(payload_off + len(payload_data), 4)
        err_data = bytes(err_f32) + bytes(err_rms)
        logical = bytearray(err_off + len(err_data))
        logical[0:len(node_bytes)] = node_bytes
        logical[desc_off:desc_off + len(desc_bytes)] = desc_bytes
        if payload_data:
            logical[payload_off:payload_off + len(payload_data)] = payload_data
        logical[err_off:err_off + len(err_data)] = err_data
        pages.append({
            "page_id": pid, "format": FMT_TREE_PAGE, "logical_data": bytes(logical),
            "node_offset": nodes_off, "desc_offset": desc_off, "payload_offset": payload_off,
            "err_offset": err_off, "cold_offset": 0,
            "node_count": nloc, "desc_count": nloc, "desc_stride_words": 10,
            "payload_words": len(payload_words),
            "extra0": len(instr_records), "extra1": 2,
            "bbox": _bbox_from_nodes([asset.nodes[oi] for oi in orig_nodes]),
            "cold_bytes": bytes(cold),
            "node_bytes": len(node_bytes), "descriptor_bytes": len(desc_bytes),
            "payload_bytes": len(param_words) * 4,
            "instruction_bytes": len(instr_records) * 8,
            "instruction_total": len(instr_records),
            "error_bytes": len(err_data), "error_count": nloc * lod_count,
        })
    header["family"] = FAM_HIER
    header["kernel"] = K_NEURAL
    header["quant_bits"] = qbits
    header["param_u32"][0] = 10
    header["param_u32"][1] = qbits
    header["param_u32"][2] = max_depth
    header["param_u32"][3] = root
    header["param_u32"][4] = D
    header["param_u32"][5] = w[15]
    header["param_u32"][6] = 2
    header["param_u32"][7] = I
    header["param_f32"][0] = bitsf(w[14])
    header["blend_delta"] = bitsf(w[14])
    header["expr_defs"] = 0; header["expr_insts"] = 0; header["expr_ops"] = 0
    return pages


def compile_asset(asset: Asset) -> Tuple[bytes, Dict[str, Any]]:
    et = asset.evaluator
    if et in (1, 2):
        header = _base_header(asset, FAM_SAMPLED, K_DENSE)
        pages = _compile_dense(asset, header)
    elif et == 3:
        header = _base_header(asset, FAM_SAMPLED, K_NARROWBAND)
        pages = _compile_narrowband(asset, header)
    elif et == 4:
        header = _base_header(asset, FAM_SAMPLED, K_WAVELET)
        pages = _compile_wavelet(asset, header)
    elif et == 9:
        header = _base_header(asset, FAM_SAMPLED, K_TRANSFORM)
        pages = _compile_block_transform(asset, header)
    elif et == 10:
        header = _base_header(asset, FAM_SAMPLED, K_BC4)
        pages = _compile_bc4(asset, header)
    elif et == 12:
        header = _base_header(asset, FAM_SAMPLED, K_TENSOR_TRAIN)
        pages = _compile_tensor_train(asset, header)
    elif et == 5:
        header = _base_header(asset, FAM_HIER, K_RECURSIVE)
        pages = _compile_recursive_tree(asset, header)
    elif et == 13:
        header = _base_header(asset, FAM_HIER, K_ADAPTIVE)
        pages = _compile_adaptive_tree(asset, header)
    elif et == 14:
        header = _base_header(asset, FAM_HIER, K_NEURAL)
        pages = _compile_neural_tree(asset, header)
    else:
        raise NotImplementedError(f"compiler does not support evaluator type {et}")
    bundle, stats = serialize_bundle(header, pages)
    return bundle, stats
