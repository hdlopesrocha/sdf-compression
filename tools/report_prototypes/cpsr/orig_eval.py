"""CPU reference decoders/evaluators matching the existing runtime semantics.

These functions mirror the shaders and BlockCodecs/AdaptiveBuilder decoding paths.
They are used only to validate that the CPSR lowered pages reconstruct equivalent
metadata and field values; they are not a GPU performance benchmark.
"""
from __future__ import annotations

import cmath
import math
import struct
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from asset import Asset, OctreeNode, prepare_adaptive_runtime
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
    unpack_quant_bytes,
    unpack_quant_words,
)


# ---------------------------------------------------------------------------
# Generic math helpers (shader formulas)
# ---------------------------------------------------------------------------
def clamp(x: float, a: float, b: float) -> float:
    return a if x < a else (b if x > b else x)


def mix(a: float, b: float, t: float) -> float:
    return a * (1.0 - t) + b * t


def smin_poly(a: float, b: float, k: float) -> float:
    if k <= 1e-6:
        return min(a, b)
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * k * 0.25


def smax_poly(a: float, b: float, k: float) -> float:
    return -smin_poly(-a, -b, k)


def combine_expr_k(op: int, a: float, b: float, k: float) -> float:
    if op == 1: return min(a, b)
    if op == 2: return max(a, b)
    if op == 3: return max(a, -b)
    if op == 4: return smin_poly(a, b, k)
    if op == 5: return smax_poly(a, -b, k)
    if op == 6: return smax_poly(a, b, k)
    return 1e9


def _vsub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _vadd(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _vmul(a, b): return (a[0] * b[0], a[1] * b[1], a[2] * b[2])
def _vdiv(a, b): return (a[0] / b[0], a[1] / b[1], a[2] / b[2])
def _vscale(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _vlen(a): return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
def _vdot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _vcross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def _vmax(a, b): return tuple(max(a[i], b[i]) for i in range(3))
def _vabs(a): return tuple(abs(x) for x in a)


def apply_instance_folds(q, fold_flags: int, fold_params: Sequence[float]):
    x, y, z = q
    f = fold_flags
    if f & 7:
        if f & 1: x = abs(x)
        if f & 2: y = abs(y)
        if f & 4: z = abs(z)
    if f & (8 | 16 | 32):
        if (f & 8) and fold_params[0] > 1e-6:
            x -= fold_params[0] * round(x / fold_params[0])
        if (f & 16) and fold_params[1] > 1e-6:
            y -= fold_params[1] * round(y / fold_params[1])
        if (f & 32) and fold_params[2] > 1e-6:
            z -= fold_params[2] * round(z / fold_params[2])
    if f & 64:
        n = fold_params[3]
        if n > 1.5:
            sector = 6.28318530718 / n
            ang = math.atan2(z, x)
            folded = math.fmod(ang + 0.5 * sector, sector) - 0.5 * sector
            # GLSL mod(x,y) uses floor, not C fmod.
            folded = (ang + 0.5 * sector) - sector * math.floor((ang + 0.5 * sector) / sector) - 0.5 * sector
            r = math.hypot(x, z)
            x = r * math.cos(folded)
            z = r * math.sin(folded)
    return (x, y, z)


def primitive_sdf(prim_type: int, p: Sequence[float], q) -> float:
    x, y, z = q
    if prim_type == 0:
        return math.sqrt(x * x + y * y + z * z) - p[0]
    if prim_type == 1:
        r = (max(p[0], 1e-5), max(p[1], 1e-5), max(p[2], 1e-5))
        if p[4] > 0.0:
            invR = (p[4], p[5], p[6])
        else:
            invR = (1.0 / r[0], 1.0 / r[1], 1.0 / r[2])
        qr = (x * invR[0], y * invR[1], z * invR[2])
        k0 = _vlen(qr)
        k1 = _vlen(_vmul(qr, invR))
        if k1 < 1e-8:
            return -min(r)
        return k0 * (k0 - 1.0) / k1
    if prim_type == 2:
        d = (abs(x) - p[0], abs(y) - p[1], abs(z) - p[2])
        mx = _vmax(d, (0.0, 0.0, 0.0))
        return _vlen(mx) + min(max(d[0], max(d[1], d[2])), 0.0)
    if prim_type == 3:
        rr = min(p[3], min(p[0], min(p[1], p[2])) * 0.999)
        b = (p[0] - rr, p[1] - rr, p[2] - rr)
        d = (abs(x) - b[0], abs(y) - b[1], abs(z) - b[2])
        mx = _vmax(d, (0.0, 0.0, 0.0))
        return _vlen(mx) + min(max(d[0], max(d[1], d[2])), 0.0) - rr
    if prim_type == 4:
        h, r = p[0], p[1]
        yy = y - clamp(y, -h, h)
        return math.sqrt(x * x + yy * yy + z * z) - r
    if prim_type == 5:
        h, r = p[0], p[1]
        dx = math.hypot(x, z) - r
        dy = abs(y) - h
        return min(max(dx, dy), 0.0) + math.hypot(max(dx, 0.0), max(dy, 0.0))
    if prim_type == 6:
        h, r1, r2 = p[0], p[1], p[2]
        q = (math.hypot(x, z), y)
        k1 = (r2, h)
        k2 = (r2 - r1, 2.0 * h)
        ca = (q[0] - min(q[0], r1 if q[1] < 0.0 else r2), abs(q[1]) - h)
        dot_k2 = k2[0] * k2[0] + k2[1] * k2[1]
        t = clamp(((k1[0] - q[0]) * k2[0] + (k1[1] - q[1]) * k2[1]) / max(dot_k2, 1e-8), 0.0, 1.0)
        cb = (q[0] - k1[0] + k2[0] * t, q[1] - k1[1] + k2[1] * t)
        s = -1.0 if (cb[0] < 0.0 and ca[1] < 0.0) else 1.0
        return s * math.sqrt(min(_vdot(ca, ca), _vdot(cb, cb)))
    if prim_type == 7:
        R, r = p[0], p[1]
        return math.hypot(math.hypot(x, z) - R, y) - r
    if prim_type == 8:
        return y - p[0]
    return 1e9


def eval_prim_instance(defs, inst: Dict[str, Any], p) -> float:
    prim_type, dp = defs[inst["primDef"]]
    invM = inst["invM"]  # row-major 3x4: [r0c0..r0c3, r1c0.., r2c0..]
    lx = invM[0] * p[0] + invM[1] * p[1] + invM[2] * p[2] + invM[3]
    ly = invM[4] * p[0] + invM[5] * p[1] + invM[6] * p[2] + invM[7]
    lz = invM[8] * p[0] + invM[9] * p[1] + invM[10] * p[2] + invM[11]
    l = apply_instance_folds((lx, ly, lz), inst["foldFlags"], inst["foldParams"])
    return primitive_sdf(prim_type, dp, l) * inst["distScale"]


class ExprEvaluator:
    """Postfix left-deep chain evaluator over original or prepared buffers."""
    def __init__(self, defs, insts, ops):
        self.defs = defs
        self.insts = insts
        self.ops = ops  # (op, arg, k)

    def eval(self, p) -> float:
        if not self.ops:
            return 1e9
        acc = 1e9
        rhs = 1e9
        has_acc = False
        for op, arg, k in self.ops:
            if op == 0:
                idx = arg
                d = eval_prim_instance(self.defs, self.insts[idx], p)
                if not has_acc:
                    acc = d
                    has_acc = True
                else:
                    rhs = d
            else:
                acc = combine_expr_k(op, acc, rhs, k)
        return acc if has_acc else 1e9


def prepare_gpu_expr(asset: Asset):
    """Replicates CompressedAsset::packExpressionBuffers / toGpuPrimDef/Instance."""
    defs = []
    for t, p in asset.expr_defs:
        pp = list(p)
        if t == 1:
            for k in range(3):
                pp[4 + k] = f32(1.0 / max(pp[k], 1e-5))
        defs.append((t, tuple(pp)))
    insts = []
    for it in asset.expr_insts:
        insts.append({
            "primDef": it["primDef"], "foldFlags": it["foldFlags"],
            "invM": list(it["invRot"]) + list(it["invTrans"]),
            "distScale": it["distScale"], "foldParams": list(it["foldParams"]),
        })
    ops = list(asset.expr_ops)
    return defs, insts, ops


def parse_asset_expr(asset: Asset) -> ExprEvaluator:
    defs, insts, ops = prepare_gpu_expr(asset)
    return ExprEvaluator(defs, insts, ops)


# ---------------------------------------------------------------------------
# Shared field sampling helpers
# ---------------------------------------------------------------------------
def trilinear_from_sampler(p, dim: int, mn, mx, sample_fn) -> float:
    denom = (max(mx[0] - mn[0], 1e-6), max(mx[1] - mn[1], 1e-6), max(mx[2] - mn[2], 1e-6))
    rel = tuple(clamp((p[i] - mn[i]) / denom[i], 0.0, 1.0) for i in range(3))
    fc = tuple(rel[i] * float(dim - 1) for i in range(3))
    i0 = tuple(int(clamp(math.floor(fc[i]), 0, dim - 2)) for i in range(3))
    f = tuple(clamp(fc[i] - i0[i], 0.0, 1.0) for i in range(3))
    i1 = (i0[0] + 1, i0[1] + 1, i0[2] + 1)
    c000 = sample_fn(i0[0], i0[1], i0[2])
    c100 = sample_fn(i1[0], i0[1], i0[2])
    c010 = sample_fn(i0[0], i1[1], i0[2])
    c110 = sample_fn(i1[0], i1[1], i0[2])
    c001 = sample_fn(i0[0], i0[1], i1[2])
    c101 = sample_fn(i1[0], i0[1], i1[2])
    c011 = sample_fn(i0[0], i1[1], i1[2])
    c111 = sample_fn(i1[0], i1[1], i1[2])
    c00 = mix(c000, c100, f[0])
    c10 = mix(c010, c110, f[0])
    c01 = mix(c001, c101, f[0])
    c11 = mix(c011, c111, f[0])
    return mix(mix(c00, c10, f[1]), mix(c01, c11, f[1]), f[2])


def signed_byte(b: int) -> int:
    return b - 256 if b >= 128 else b


def eval_wavelet_from_levels(p, cutoff: int, dim: int, max_level: int, root_value: float,
                             levels: Sequence[Dict[str, Any]]) -> float:
    """levels[l-1] dict: bitwords, prefwords, coeff_words (or bytes), scale"""
    cutoff = int(clamp(cutoff, 0, max_level))
    denom = (max(gr_x - gm_x, 1e-6), max(gr_y - gm_y, 1e-6), max(gr_z - gm_z, 1e-6))
    # caller binds domain via closure-free args? Use attributes on levels[0]? handled below wrapper.
    raise RuntimeError("use eval_wavelet_alg with domain")


def eval_wavelet_alg(p, cutoff: int, dim: int, mn, mx, max_level: int, root_value: float,
                     levels: Sequence[Dict[str, Any]]) -> float:
    cutoff = int(clamp(cutoff, 0, max_level))
    denom = (max(mx[0] - mn[0], 1e-6), max(mx[1] - mn[1], 1e-6), max(mx[2] - mn[2], 1e-6))
    rel = tuple(clamp((p[i] - mn[i]) / denom[i], 0.0, 1.0) for i in range(3))
    fc = tuple(rel[i] * float(dim - 1) for i in range(3))
    i0 = tuple(int(clamp(math.floor(fc[i]), 0, dim - 2)) for i in range(3))
    f = tuple(clamp(fc[i] - i0[i], 0.0, 1.0) for i in range(3))
    i1 = (i0[0] + 1, i0[1] + 1, i0[2] + 1)

    def level_value(l: int, vox) -> float:
        lv = levels[l - 1]
        parent_shift = max_level - (l - 1)
        n = 1 << (l - 1)
        px = vox[0] >> parent_shift
        py = vox[1] >> parent_shift
        pz = vox[2] >> parent_shift
        pid = px + n * (py + n * pz)
        wi = pid >> 5
        bit_in = pid & 31
        bitword = lv["bits"][wi]
        if not ((bitword >> bit_in) & 1):
            return 0.0
        lower = 0 if bit_in == 0 else ((1 << bit_in) - 1)
        rank = lv["prefix"][wi] + ((bitword & lower).bit_count())
        byte_base = rank * 7
        cb = lv["coeff_bytes"]
        c = [0.0] * 8
        for m in range(1, 8):
            c[m] = float(signed_byte(cb[byte_base + m - 1]))
        child_shift = max_level - l
        child_mask = ((vox[0] >> child_shift) & 1) | (((vox[1] >> child_shift) & 1) << 1) | (((vox[2] >> child_shift) & 1) << 2)
        total = 0.0
        for m in range(1, 8):
            parity = (m & child_mask).bit_count() & 1
            total += -c[m] if parity else c[m]
        return total * lv["scale"] / 127.0

    shared = root_value
    ce = [0.0] * 8
    for l in range(1, cutoff + 1):
        child_shift = max_level - l
        same = ((i0[0] >> child_shift) == (i1[0] >> child_shift) and
                (i0[1] >> child_shift) == (i1[1] >> child_shift) and
                (i0[2] >> child_shift) == (i1[2] >> child_shift))
        if same:
            shared += level_value(l, i0)
        else:
            for k in range(8):
                vox = (i0[0] + (k & 1), i0[1] + ((k >> 1) & 1), i0[2] + ((k >> 2) & 1))
                ce[k] += level_value(l, vox)
    c00 = mix(ce[0], ce[1], f[0])
    c10 = mix(ce[2], ce[3], f[0])
    c01 = mix(ce[4], ce[5], f[0])
    c11 = mix(ce[6], ce[7], f[0])
    return shared + mix(mix(c00, c10, f[1]), mix(c01, c11, f[1]), f[2])


def eval_narrowband_from_accessor(p, dim, mn, mx, band: float, B: int, bricks_axis: int,
                                  lookup_fn, sign_fn, brick_half_fn, coarse_half_fn,
                                  coarse_dim: int) -> float:
    denom = (max(mx[0] - mn[0], 1e-6), max(mx[1] - mn[1], 1e-6), max(mx[2] - mn[2], 1e-6))
    rel = tuple(clamp((p[i] - mn[i]) / denom[i], 0.0, 1.0) for i in range(3))
    fc = tuple(rel[i] * float(dim - 1) for i in range(3))
    i0 = tuple(int(clamp(math.floor(fc[i]), 0, dim - 2)) for i in range(3))
    f = tuple(clamp(fc[i] - i0[i], 0.0, 1.0) for i in range(3))
    brick = (int(clamp(i0[0] // B, 0, bricks_axis - 1)),
             int(clamp(i0[1] // B, 0, bricks_axis - 1)),
             int(clamp(i0[2] // B, 0, bricks_axis - 1)))
    brick_idx = brick[0] + bricks_axis * (brick[1] + bricks_axis * brick[2])
    code = lookup_fn(brick_idx)
    if code == 0:
        inside = sign_fn(brick_idx)
        if coarse_dim > 1:
            fcC = tuple(rel[i] * float(coarse_dim - 1) for i in range(3))
            co = tuple(int(clamp(math.floor(fcC[i]), 0, coarse_dim - 2)) for i in range(3))
            cf = tuple(clamp(fcC[i] - co[i], 0.0, 1.0) for i in range(3))
            c1 = (co[0] + 1, co[1] + 1, co[2] + 1)
            def ch(x, y, z):
                return coarse_half_fn(x + coarse_dim * (y + coarse_dim * z))
            c00 = mix(ch(co[0], co[1], co[2]), ch(c1[0], co[1], co[2]), cf[0])
            c10 = mix(ch(co[0], c1[1], co[2]), ch(c1[0], c1[1], co[2]), cf[0])
            c01 = mix(ch(co[0], co[1], c1[2]), ch(c1[0], co[1], c1[2]), cf[0])
            c11 = mix(ch(co[0], c1[1], c1[2]), ch(c1[0], c1[1], c1[2]), cf[0])
            cv = mix(mix(c00, c10, cf[1]), mix(c01, c11, cf[1]), cf[2])
            mag = max(abs(cv) * 0.95, band)
            return -mag if inside else mag
        return -band if inside else band
    bstart = tuple(brick[i] * B for i in range(3))
    local = tuple(clamp((i0[i] - bstart[i]) + f[i], 0.0, float(B)) for i in range(3))
    l0 = tuple(int(clamp(math.floor(local[i]), 0, B)) for i in range(3))
    lf = tuple(clamp(local[i] - l0[i], 0.0, 1.0) for i in range(3))
    l1 = tuple(min(l0[i] + 1, B) for i in range(3))
    L = B + 1
    def bh(x, y, z):
        return brick_half_fn(brick_idx, code - 1, x + L * (y + L * z))
    v000 = bh(l0[0], l0[1], l0[2]); v100 = bh(l1[0], l0[1], l0[2])
    v010 = bh(l0[0], l1[1], l0[2]); v110 = bh(l1[0], l1[1], l0[2])
    v001 = bh(l0[0], l0[1], l1[2]); v101 = bh(l1[0], l0[1], l1[2])
    v011 = bh(l0[0], l1[1], l1[2]); v111 = bh(l1[0], l1[1], l1[2])
    c00 = mix(v000, v100, lf[0]); c10 = mix(v010, v110, lf[0])
    c01 = mix(v001, v101, lf[0]); c11 = mix(v011, v111, lf[0])
    return mix(mix(c00, c10, lf[1]), mix(c01, c11, lf[1]), lf[2])


def bc4_palette(r0_byte: int, r1_byte: int, format_mode: int) -> List[float]:
    snorm = (format_mode & 3) == 1
    if snorm:
        s0 = r0_byte - 256 if r0_byte >= 128 else r0_byte
        s1 = r1_byte - 256 if r1_byte >= 128 else r1_byte
        f0 = clamp(float(s0) / 127.0, -1.0, 1.0)
        f1 = clamp(float(s1) / 127.0, -1.0, 1.0)
        eight = s0 > s1
    else:
        f0 = float(r0_byte & 0xFF) / 255.0
        f1 = float(r1_byte & 0xFF) / 255.0
        eight = (r0_byte & 0xFF) > (r1_byte & 0xFF)
    pal = [0.0] * 8
    pal[0] = f0; pal[1] = f1
    if eight:
        for i in range(1, 7):
            t = float(i) / 7.0
            pal[1 + i] = mix(f0, f1, t)
    else:
        for i in range(1, 5):
            t = float(i) / 5.0
            pal[1 + i] = mix(f0, f1, t)
        pal[6] = -1.0 if snorm else 0.0
        pal[7] = 1.0
    return pal


def bc4_texel(word0: int, word1: int, format_mode: int, texel: int) -> float:
    b0 = word0 & 0xFF
    b1 = (word0 >> 8) & 0xFF
    pal = bc4_palette(b0, b1, format_mode)
    lo = ((word0 >> 16) & 0xFFFF) | ((word1 & 0xFFFF) << 16)
    hi = (word1 >> 16) & 0xFFFF
    bit_pos = 3 * texel
    if bit_pos < 30:
        code = (lo >> bit_pos) & 7
    elif bit_pos < 32:
        code = ((lo >> bit_pos) | (hi << (32 - bit_pos))) & 7
    else:
        code = (hi >> (bit_pos - 32)) & 7
    return pal[code]


# ---------------------------------------------------------------------------
# Sparse transform decoder (block_transform type 9; DCT here)
# ---------------------------------------------------------------------------
def extract_disk_pool(words: Sequence[int]) -> Tuple[List[int], int]:
    flags = words[15]
    if flags & 0x100:
        base = words[13]
        pool_words = words[base]
        blob_bytes = words[base + 1]
        raw = bytes_from_u32_words(words[base + 2: base + 2 + (blob_bytes + 3) // 4])[:blob_bytes]
        import zlib
        dec = zlib.decompress(raw, bufsize=pool_words * 4)
        return list(struct.unpack("<%dI" % pool_words, dec)), base
    base = words[13]
    return list(words[base:]), base


_DCT_MAT_CACHE: Dict[int, np.ndarray] = {}


def dct_matrix(B: int) -> np.ndarray:
    if B in _DCT_MAT_CACHE:
        return _DCT_MAT_CACHE[B]
    M = np.zeros((B, B), dtype=np.float32)
    for k in range(B):
        alpha = math.sqrt(1.0 / B) if k == 0 else math.sqrt(2.0 / B)
        for i in range(B):
            M[k, i] = np.float32(alpha * math.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * B)))
    _DCT_MAT_CACHE[B] = M
    return M


def transform3d_inverse_dct(coeff: np.ndarray, B: int) -> np.ndarray:
    """Orthonormal DCT-II inverse along x,y,z (axis order x,y,z as in C++)."""
    Minv = dct_matrix(B).T  # float32
    a = coeff.reshape((B, B, B)).astype(np.float64)
    # x
    a = np.einsum("ki,jik?->", "ki,jik->jik", Minv.astype(np.float64), a) if False else np.einsum("ki,jil->jkl", Minv.astype(np.float64), a)
    # The above einsum changes axes; use tensordot style explicitly for clarity.
    return a.astype(np.float32)


def _apply_axis(a: np.ndarray, M: np.ndarray, axis: int) -> np.ndarray:
    # C++ layout idx(x,y,z)=x+B*(y+B*z): array shape (B,B,B) indexed [z,y,x]
    # Transform along x:
    M64 = M.astype(np.float64)
    if axis == 0:  # x, last array axis
        a64 = a.astype(np.float64)
        out = np.tensordot(a64, M64.T, axes=([2], [0]))
        return out.astype(np.float32)
    if axis == 1:  # y, middle
        a64 = a.astype(np.float64)
        out = np.einsum("kij,lk->ilj", a64, M64.T) if False else np.tensordot(a64, M64.T, axes=([1], [0]))
        # move new axis back to middle? tensordot puts result axes in leftover order (z,x)+new -> shape (z,x,B)
        out = np.moveaxis(out, 2, 1)
        return out.astype(np.float32)
    a64 = a.astype(np.float64)
    out = np.tensordot(M64.T, a64, axes=([0], [0]))  # shape (B, y, x)
    return out.astype(np.float32)


def dct3d_inverse_array(coeff_blocks: np.ndarray, B: int) -> np.ndarray:
    """coeff_blocks shape (nb, B, B, B) layout [z,y,x]; returns float32 blocks."""
    Minv = dct_matrix(B).T  # rows output index i? Minv[i,k]=M[k,i]
    M64 = Minv.astype(np.float64)
    a = coeff_blocks.astype(np.float64)
    # x (axis 3)
    a = np.tensordot(a, M64.T, axes=([3], [0]))  # shape (n,z,y,k)
    # Our contraction indexes: a[...,x] * Minv[x?]. Let's do directly with einsum.
    # Recompute cleanly using shapes:
    a = coeff_blocks.astype(np.float64)  # (n,z,y,x)
    # out...i = sum_k Minv[i,k] * in...k = sum_k Minv[i,k]*in[k]; Minv[i,k]=M[k,i]
    a = np.einsum("nzyx,ix->nzyi", a, M64, optimize=True).astype(np.float32)
    a = np.einsum("nzyx,iy->nzix", a.astype(np.float64), M64, optimize=True).astype(np.float32)
    a = np.einsum("nzyx,iz->niyx", a.astype(np.float64), M64, optimize=True).astype(np.float32)
    return a


def sparse_transform_spec_from_header(et: int, flags: int, w4: int):
    layers = max(1, (flags >> 4) & 0xF)
    if et == 9:
        ttype = flags & 0xF
        return {"mode": ttype, "layers": layers, "wavelet": 0, "periodic": False, "maxLevels": 0}
    wid = (flags >> 12) & 0x7
    return {"mode": 2, "layers": layers, "wavelet": wid, "periodic": bool((flags >> 11) & 1), "maxLevels": w4}


def decode_sparse_transform_block(desc: Dict[str, int], pool_bytes: bytes, pool_byte_base: int,
                                  weight_table: np.ndarray, B: int, layer: int,
                                  layers: int, quant_bits: int, spec: Dict[str, Any]) -> np.ndarray:
    """Returns half-quantized voxel values for a block/layer as float32 array [z,y,x]."""
    N = B * B * B
    K = desc["K"]
    cum = desc["cum"]
    c0, c1, c2 = cum
    if desc.get("cum_all_ffff", False):
        if layers <= 1:
            c0 = c1 = c2 = K
        elif layers == 2:
            c0 = max(1, K // 3); c1 = c2 = K
        else:
            c0 = max(1, K // 4); c1 = max(2, (3 * K) // 4); c2 = K
    active = int(clamp([c0, c1, c2][layer], 1, K))
    idx_off = desc["idx_off"]
    coeff_off = desc["coeff_off"]
    step = desc["step"]
    sel = []
    idx_bytes = pool_bytes[idx_off * 4: (idx_off * 4) + ((K + 1) // 2) * 4]
    for j in range(K):
        wd = struct.unpack_from("<I", idx_bytes, (j >> 1) * 4)[0]
        ci = (wd >> 16) if (j & 1) else (wd & 0xFFFF)
        sel.append(ci)
    coeff_bits_start = coeff_off * 32
    qvals = unpack_quant_bytes(pool_bytes, coeff_bits_start, active, quant_bits)
    coeff = np.zeros((B, B, B), dtype=np.float32)
    for j in range(active):
        ci = sel[j]
        # layout idx(x,y,z)=x+B*(y+B*z) -> array [z][y][x]
        x = ci % B; y = (ci // B) % B; z = ci // (B * B)
        coeff[z, y, x] = np.float32(float(qvals[j]) * float(step) * float(weight_table[ci]))
    if spec["mode"] == 0:
        vals = dct3d_inverse_array(coeff[None, :, :, :], B)[0]
    else:
        raise NotImplementedError("only DCT transform implemented in prototype (block_transform asset)")
    # Runtime cache stores FP16 values.
    half = encode_half_bits_array(vals.reshape(-1)).reshape(vals.shape)
    return decode_half_array(half).astype(np.float32)


# ---------------------------------------------------------------------------
# Tensor-train block decoder
# ---------------------------------------------------------------------------
def unpack_tt_core_arrays(pool_bytes: bytes, core_off: int, B: int, r1: int, r2: int,
                          qbits: int, quant_bits: int, scale: float):
    n1 = B * r1; n2 = r1 * B * r2; n3 = r2 * B
    nvals = n1 + n2 + n3
    vals = unpack_quant_bytes(pool_bytes, core_off * 32, nvals, quant_bits)
    if quant_bits >= 32:
        # raw float bits stored as int32
        pass
    if quant_bits >= 32:
        g1 = np.array([bitsf(v & 0xFFFFFFFF) for v in vals[:n1]], dtype=np.float32)
        g2 = np.array([bitsf(v & 0xFFFFFFFF) for v in vals[n1:n1 + n2]], dtype=np.float32)
        g3 = np.array([bitsf(v & 0xFFFFFFFF) for v in vals[n1 + n2:]], dtype=np.float32)
    else:
        g1 = (np.array(vals[:n1], dtype=np.float32) * np.float32(scale)).astype(np.float32)
        g2 = (np.array(vals[n1:n1 + n2], dtype=np.float32) * np.float32(scale)).astype(np.float32)
        g3 = (np.array(vals[n1 + n2:], dtype=np.float32) * np.float32(scale)).astype(np.float32)
    return g1.reshape(B, r1), g2.reshape(r1, B, r2), g3.reshape(r2, B)


def tt_block_values(g1, g2, g3, B, r1, r2, ar1, ar2) -> np.ndarray:
    """Reconstruct [z,y,x] values of TT block active ranks, matching C++ double sum."""
    # layout T(i,j,k) = sum_a,b g1[i,a] g2[a,j,b] g3[b,k], i=x,j=y,k=z
    gg1 = g1[:, :ar1].astype(np.float64)
    gg2 = g2[:ar1, :, :ar2].astype(np.float64)
    gg3 = g3[:ar2, :].astype(np.float64)
    # T[i,j,k] -> x,y,z then transpose to z,y,x
    T = np.einsum("ia,ajb,bk->ijk", gg1, gg2, gg3, optimize=True).astype(np.float32)
    return np.transpose(T, (2, 1, 0))


# ---------------------------------------------------------------------------
# Original data sources for hierarchical evaluators
# ---------------------------------------------------------------------------
class OrigRecursiveSource:
    def __init__(self, asset: Asset):
        self.asset = asset
        self.w = asset.field.words
        self.nodes = asset.nodes
        self.expr = parse_asset_expr(asset)
        self.desc_base = self.w[1]
        self.quant_bits = self.w[5]
        self._blend_delta = bitsf(self.w[4])
        self.coeff_cache: Dict[int, List[float]] = {}

    def blend_delta(self):
        return self._blend_delta

    def root_index(self):
        return 0

    def node(self, idx: int):
        n = self.nodes[idx]
        return n

    def desc(self, idx: int):
        b = self.desc_base + idx * 8
        w0 = self.w[b]
        return {
            "type": w0 & 0xFF, "flags": (w0 >> 8) & 0xF,
            "off": self.w[b + 1], "count": self.w[b + 2],
            "step": bitsf(self.w[b + 3]), "lip": bitsf(self.w[b + 4]),
            "mask": self.w[b + 5], "cert": bitsf(self.w[b + 6]), "emp": bitsf(self.w[b + 7]),
        }

    def coeffs(self, idx: int) -> List[float]:
        if idx in self.coeff_cache:
            return self.coeff_cache[idx]
        d = self.desc(idx)
        cnt = d["count"]; bits = self.quant_bits; step = d["step"]
        if cnt <= 0:
            out = []
        else:
            words = self.w
            off = d["off"]
            out = []
            if bits == 32:
                out = [bitsf(words[off + k]) for k in range(cnt)]
            elif bits == 16:
                for k in range(cnt):
                    u = (words[off + (k >> 1)] >> (16 if (k & 1) else 0)) & 0xFFFF
                    if u >= 32768: u -= 65536
                    out.append(float(u) * step)
            else:
                for k in range(cnt):
                    u = (words[off + (k >> 2)] >> ((k & 3) * 8)) & 0xFF
                    if u >= 128: u -= 256
                    out.append(float(u) * step)
        self.coeff_cache[idx] = out
        return out

    def expr_value(self, p):
        return self.expr.eval(p)

    def parent(self, idx: int) -> int:
        return self.nodes[idx].parent


def rec_model_value(src, node_idx: int, p, terms: int, reduced: bool):
    d = src.desc(node_idx)
    typ = d["type"]; count = d["count"]
    if typ == 4:
        return src.expr_value(p) if hasattr(src, "expr_value") else src.expr_value(p), d["lip"]
    if count <= 0:
        return 0.0, d["lip"]
    cs = src.coeffs(node_idx)
    if typ == 0:
        return cs[0], d["lip"]
    n = src.node(node_idx)
    center = n.center; half = max(n.half, 1e-8)
    u = ((p[0] - center[0]) / half, (p[1] - center[1]) / half, (p[2] - center[2]) / half)
    if typ == 1:
        v = cs[0]
        if terms > 0:
            v += cs[1] * u[0] + cs[2] * u[1] + cs[3] * u[2]
        return v, d["lip"]
    if typ == 2:
        c0, c1, c2, c3 = cs[0], cs[1], cs[2], cs[3]
        lin = c0 + c1 * u[0] + c2 * u[1] + c3 * u[2]
        if terms <= 0:
            return c0, d["lip"]
        if terms == 1:
            return lin, d["lip"]
        c4, c5, c6, c7, c8, c9 = cs[4], cs[5], cs[6], cs[7], cs[8], cs[9]
        return (lin + c4 * u[0] * u[0] + c5 * u[0] * u[1] + c6 * u[0] * u[2]
                + c7 * u[1] * u[1] + c8 * u[1] * u[2] + c9 * u[2] * u[2]), d["lip"]
    # spectral
    theta = 1.57079632679
    cx = math.cos(theta * (u[0] + 1.0))
    cy = math.cos(theta * (u[1] + 1.0))
    cz = math.cos(theta * (u[2] + 1.0))
    bx = [1.0, cx, 2.0 * cx * cx - 1.0]
    by = [1.0, cy, 2.0 * cy * cy - 1.0]
    bz = [1.0, cz, 2.0 * cz * cz - 1.0]
    val = 0.0
    ci = 0
    mask = d["mask"]
    for mode in range(27):
        if (mask & 1) == 0:
            mask >>= 1
            continue
        mask >>= 1
        if ci >= count:
            break
        i = mode % 3; j = (mode // 3) % 3; k = (mode // 9) % 3
        freq = i + j + k
        if terms <= 0 and freq > 0:
            ci += 1; continue
        if terms == 1 and freq > 1:
            ci += 1; continue
        val += cs[ci] * bx[i] * by[j] * bz[k]
        ci += 1
    return val, d["lip"]


def rec_axis_weight_plus(u: float, delta: float) -> float:
    t = clamp((u + delta) / (2.0 * delta), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def eval_recursive_field(src, p, cutoff_depth: int, terms: int = 2, reduced: bool = False) -> float:
    kStack = 16
    stack = []  # tuples node, w, parent, parentErr
    have_cur = True
    cur_node = src.root_index() if hasattr(src, "root_index") else 0
    cur_w = 1.0; cur_parent = 0.0; cur_parent_err = 0.0
    result = 0.0
    max_visited = 160
    delta = max(abs(src.blend_delta()), 1e-4)
    visited = 0
    while have_cur or stack:
        if not have_cur:
            cur_node, cur_w, cur_parent, cur_parent_err = stack.pop()
            have_cur = True
        if visited >= max_visited:
            break
        n = src.node(cur_node)
        visited += 1
        depth = n.depth
        act = 1.0 if depth <= cutoff_depth else 0.0
        if act > 0.002:
            mval, _lip = rec_model_value(src, cur_node, p, terms, reduced)
        else:
            mval = 0.0
        node_total = cur_parent + act * mval
        d = src.desc(cur_node)
        mflags = d["flags"]
        node_emp = d["emp"]
        eff_err = node_emp if act > 0.002 else cur_parent_err
        if n.firstChild < 0:
            if act > 0.002:
                if (mflags & 3) == 1:
                    node_total = max(node_total, 1e-5)
                elif (mflags & 3) == 2:
                    node_total = min(node_total, -1e-5)
            result += cur_w * node_total
            have_cur = False
            continue
        center = n.center; half = max(n.half, 1e-8)
        u = ((p[0] - center[0]) / half, (p[1] - center[1]) / half, (p[2] - center[2]) / half)
        wpx = rec_axis_weight_plus(u[0], delta)
        wpy = rec_axis_weight_plus(u[1], delta)
        wpz = rec_axis_weight_plus(u[2], delta)
        bx = abs(u[0]) < delta; by = abs(u[1]) < delta; bz = abs(u[2]) < delta
        split = bx or by or bz
        if not split:
            oct_ = (1 if u[0] >= 0.0 else 0) | (2 if u[1] >= 0.0 else 0) | (4 if u[2] >= 0.0 else 0)
            child = n.firstChild + oct_
            cn = src.node(child)
            cact = 1.0 if cn.depth <= cutoff_depth else 0.0
            if cact <= 0.002:
                result += cur_w * node_total
                have_cur = False
            else:
                cur_node = child
                cur_parent = node_total
                cur_parent_err = eff_err
            continue
        nx = 2 if bx else 1; ny = 2 if by else 1; nz = 2 if bz else 1
        sx_base = 0 if (bx or u[0] < 0.0) else 1
        sy_base = 0 if (by or u[1] < 0.0) else 1
        sz_base = 0 if (bz or u[2] < 0.0) else 1
        for iz in range(nz):
            sz = iz if bz else sz_base
            wz = (wpz if sz != 0 else 1.0 - wpz) if bz else 1.0
            if wz <= 0.0: continue
            for iy in range(ny):
                sy = iy if by else sy_base
                wy = (wpy if sy != 0 else 1.0 - wpy) if by else 1.0
                if wy <= 0.0: continue
                for ix in range(nx):
                    sx = ix if bx else sx_base
                    wx = (wpx if sx != 0 else 1.0 - wpx) if bx else 1.0
                    if wx <= 0.0: continue
                    oct_ = sx | (sy << 1) | (sz << 2)
                    child_w = cur_w * wx * wy * wz
                    if child_w < 1e-4:
                        result += child_w * node_total
                        continue
                    child = n.firstChild + oct_
                    cn = src.node(child)
                    cact = 1.0 if cn.depth <= cutoff_depth else 0.0
                    if cact <= 0.002:
                        result += child_w * node_total
                        continue
                    if len(stack) < kStack:
                        stack.append((child, child_w, node_total, eff_err))
                    else:
                        result += child_w * node_total
        have_cur = False
    return result


class OrigAdaptiveSource:
    def __init__(self, asset: Asset):
        self.asset = asset
        self.w = prepare_adaptive_runtime(asset)
        self.nodes = asset.nodes
        self.expr = parse_asset_expr(asset)
        self.desc_base = 16
        self.quant_bits = self.w[5]
        self.pool_base = self.w[9]
        self._model_cache: Dict[int, Any] = {}

    def node(self, idx: int):
        return self.nodes[idx]

    def desc_words(self, idx: int):
        b = 16 + idx * 16
        return self.w[b:b + 16]

    def desc(self, idx: int):
        d = self.desc_words(idx)
        return {
            "codec": d[0] & 0xFF, "decision": (d[0] >> 8) & 0xF,
            "boundType": (d[0] >> 12) & 1, "flags": (d[0] >> 16) & 0xFFFF,
            "pOff": d[1], "pWords": d[2], "w3": d[3], "pA": bitsf(d[4]), "pB": bitsf(d[5]),
            "lip": bitsf(d[6]), "cert": bitsf(d[7]), "emp": bitsf(d[8]),
            "evalCost": bitsf(d[9]), "storage": bitsf(d[10]), "rms": bitsf(d[11]),
            "w12": d[12], "w13": d[13], "w14": d[14], "w15": d[15],
            "coeffCount": d[13] & 0xFFFF,
        }

    def model_raw(self, idx: int, p, terms: int, reduced: bool):
        d = self.desc(idx)
        codec = d["codec"]
        flags = d["flags"]
        local_lip = max(d["lip"], 0.0)
        is_rel = codec == 2 and (flags & 16) != 0
        n = self.nodes[idx]
        center = n.center; half = max(n.half, 1e-8)
        u = ((p[0] - center[0]) / half, (p[1] - center[1]) / half, (p[2] - center[2]) / half)
        poff = d["pOff"]
        if codec == 0:
            val = self.expr.eval(p) if self.asset.expr_ops else 0.0
        elif codec == 1:
            ev = self.expr.eval(p) if self.asset.expr_ops else 0.0
            cs = [bitsf(self.w[poff + k]) for k in range(10)]
            val = ev + half * self._poly(cs, u, terms)
        elif codec == 2:
            cs = [bitsf(self.w[poff + k]) for k in range(10)]
            val = half * self._poly(cs, u, terms)
        elif codec == 3:
            val = half * self._trilinear_half(poff, u)
        elif codec == 5:
            val = half * self._bc4_eval(poff, d["pA"], d["pB"], u)
        else:
            raise NotImplementedError(f"adaptive local codec {codec} not implemented")
        return val, local_lip, is_rel

    @staticmethod
    def _poly(cs, u, terms):
        lim = 10
        if terms <= 0: lim = 1
        elif terms == 1: lim = 4
        # adaptivePolyEval in shader does not multiply by half; caller multiplies val? In shader
        # hybrid/recursive returns half_ * polyEval. We'll handle caller: multiply all non-expression.
        val = 0.0
        x, y, z = u
        if lim > 0: val += cs[0]
        if lim > 1: val += cs[1] * x
        if lim > 2: val += cs[2] * y
        if lim > 3: val += cs[3] * z
        if lim > 4: val += cs[4] * x * x
        if lim > 5: val += cs[5] * x * y
        if lim > 6: val += cs[6] * x * z
        if lim > 7: val += cs[7] * y * y
        if lim > 8: val += cs[8] * y * z
        if lim > 9: val += cs[9] * z * z
        return val

    def _half(self, word_off: int, index: int) -> float:
        word = self.w[word_off + (index >> 1)]
        h = (word >> 16) & 0xFFFF if (index & 1) else word & 0xFFFF
        return decode_half_bits_scalar(h)

    def _trilinear_half(self, poff: int, u):
        g = [clamp((u[i] + 1.0) * 1.5, 0.0, 3.0) for i in range(3)]
        i0 = [min(int(math.floor(g[i])), 2) for i in range(3)]
        f = [clamp(g[i] - i0[i], 0.0, 1.0) for i in range(3)]
        i1 = [i0[i] + 1 for i in range(3)]
        def at(x, y, z): return self._half(poff, x + 4 * (y + 4 * z))
        c000 = at(i0[0], i0[1], i0[2]); c100 = at(i1[0], i0[1], i0[2])
        c010 = at(i0[0], i1[1], i0[2]); c110 = at(i1[0], i1[1], i0[2])
        c001 = at(i0[0], i0[1], i1[2]); c101 = at(i1[0], i0[1], i1[2])
        c011 = at(i0[0], i1[1], i1[2]); c111 = at(i1[0], i1[1], i1[2])
        c00 = mix(c000, c100, f[0]); c10 = mix(c010, c110, f[0])
        c01 = mix(c001, c101, f[0]); c11 = mix(c011, c111, f[0])
        return mix(mix(c00, c10, f[1]), mix(c01, c11, f[1]), f[2])

    def _bc4_eval(self, poff: int, offset: float, rng: float, u):
        g = [clamp((u[i] + 1.0) * 1.5, 0.0, 3.0) for i in range(3)]
        i0 = [min(int(math.floor(g[i])), 2) for i in range(3)]
        f = [clamp(g[i] - i0[i], 0.0, 1.0) for i in range(3)]
        i1 = [i0[i] + 1 for i in range(3)]
        def sample(c):
            x = int(clamp(c[0], 0, 3)); y = int(clamp(c[1], 0, 3)); z = int(clamp(c[2], 0, 3))
            w0 = self.w[poff + z * 2]; w1 = self.w[poff + z * 2 + 1]
            return offset + rng * bc4_texel(w0, w1, 0, x + 4 * y)
        vals = {}
        for k in range(8):
            c = (i1[0] if (k & 1) else i0[0], i1[1] if (k & 2) else i0[1], i1[2] if (k & 4) else i0[2])
            vals[k] = sample(c)
        c00 = mix(vals[0], vals[1], f[0]); c10 = mix(vals[2], vals[3], f[0])
        c01 = mix(vals[4], vals[5], f[0]); c11 = mix(vals[6], vals[7], f[0])
        return mix(mix(c00, c10, f[1]), mix(c01, c11, f[1]), f[2])

    def node_absolute(self, idx: int, p, terms: int, reduced: bool):
        path = []
        cur = idx
        for _ in range(10):
            if cur < 0: break
            path.append(cur)
            cur = self.nodes[cur].parent
        baseK = -1
        for k in range(len(path)):
            dw = self.desc_words(path[k])
            codec = dw[0] & 0xFF; flags = (dw[0] >> 16) & 0xFFFF
            if not (codec == 2 and (flags & 16) != 0):
                baseK = k; break
        startK = baseK if baseK >= 0 else len(path) - 1
        val = 0.0; max_lip = 0.0
        for k in range(startK, -1, -1):
            mv, lip, rel = self.model_raw(path[k], p, terms, reduced)
            if k == startK:
                if rel: val += mv
                else: val = mv
            else:
                val += mv
            max_lip = max(max_lip, lip)
        return val, max(max_lip, 0.0)

    def blend_delta(self):
        return bitsf(self.w[4])

    def root_index(self):
        return 0

    def max_depth(self):
        return self.w[7]


def eval_adaptive_field(src, p, cutoff_depth: int, terms: int = 2, reduced: bool = False) -> float:
    kStack = 16
    stack = [(src.root_index() if hasattr(src, "root_index") else 0, 1.0, 0.0)]
    delta = max(abs(src.blend_delta()), 1e-4)
    result = 0.0
    max_visited = 192
    visited = 0
    max_depth = src.max_depth()
    while stack:
        cur_node, w, force = stack.pop()
        if visited >= max_visited: break
        if w < 1e-4: continue
        visited += 1
        n = src.node(cur_node)
        depth = n.depth
        if depth > cutoff_depth:
            continue
        has_children = n.firstChild >= 0 and depth < max_depth
        eval_node = False
        node_w = w
        if has_children:
            center = n.center; half = max(n.half, 1e-8)
            u = ((p[0] - center[0]) / half, (p[1] - center[1]) / half, (p[2] - center[2]) / half)
            bx = abs(u[0]) < delta; by = abs(u[1]) < delta; bz = abs(u[2]) < delta
            if not (bx or by or bz):
                oct_ = (1 if u[0] >= 0.0 else 0) | (2 if u[1] >= 0.0 else 0) | (4 if u[2] >= 0.0 else 0)
                child = n.firstChild + oct_
                cn = src.node(child)
                ca = 1.0 if cn.depth <= cutoff_depth else 0.0
                if force > 0.5:
                    if ca > 0.002 and len(stack) < kStack:
                        stack.append((child, w, 1.0)); continue
                    eval_node = True; node_w = w
                elif ca >= 0.998:
                    if len(stack) < kStack:
                        stack.append((child, w, 0.0)); continue
                    eval_node = True; node_w = w
                elif ca > 0.002:
                    if len(stack) < kStack:
                        stack.append((child, w * ca, 1.0))
                    node_w = w * (1.0 - ca)
                    eval_node = node_w > 0.0005
                else:
                    eval_node = True; node_w = w
            else:
                wpx = rec_axis_weight_plus(u[0], delta)
                wpy = rec_axis_weight_plus(u[1], delta)
                wpz = rec_axis_weight_plus(u[2], delta)
                wx0 = (1.0 - wpx) if bx else (1.0 if u[0] < 0.0 else 0.0)
                wx1 = wpx if bx else (1.0 if u[0] >= 0.0 else 0.0)
                wy0 = (1.0 - wpy) if by else (1.0 if u[1] < 0.0 else 0.0)
                wy1 = wpy if by else (1.0 if u[1] >= 0.0 else 0.0)
                wz0 = (1.0 - wpz) if bz else (1.0 if u[2] < 0.0 else 0.0)
                wz1 = wpz if bz else (1.0 if u[2] >= 0.0 else 0.0)
                node_frac = 0.0
                for oct_ in range(8):
                    wc = (wx1 if (oct_ & 1) else wx0) * (wy1 if (oct_ & 2) else wy0) * (wz1 if (oct_ & 4) else wz0)
                    if wc < 1e-4: continue
                    child = n.firstChild + oct_
                    cn = src.node(child)
                    ca = 1.0 if cn.depth <= cutoff_depth else 0.0
                    if force > 0.5:
                        if ca > 0.002 and len(stack) < kStack:
                            stack.append((child, w * wc, 1.0))
                        else:
                            node_frac += wc
                    elif ca <= 0.002:
                        node_frac += wc
                    elif ca >= 0.998:
                        if len(stack) < kStack: stack.append((child, w * wc, 0.0))
                        else: node_frac += wc
                    else:
                        node_frac += wc * (1.0 - ca)
                        if len(stack) < kStack: stack.append((child, w * wc * ca, 1.0))
                        else: node_frac += wc * ca
                node_w = w * node_frac
                eval_node = node_w > 0.0005
        else:
            eval_node = True
        if not eval_node: continue
        val, _lip = src.node_absolute(cur_node, p, terms, reduced)
        flags = src.desc(cur_node)["flags"]
        if (flags & 3) == 1: val = max(val, 1e-5)
        elif (flags & 3) == 2: val = min(val, -1e-5)
        result += node_w * val
    return result


# ---------------------------------------------------------------------------
# Neural type-14 source
# ---------------------------------------------------------------------------
def neural_rotate(v, q):
    l = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if l < 1e-5:
        return v
    qx, qy, qz, qw = q[0] / l, q[1] / l, q[2] / l, q[3] / l
    t = (2.0 * (qy * v[2] - qz * v[1]), 2.0 * (qz * v[0] - qx * v[2]), 2.0 * (qx * v[1] - qy * v[0]))
    return (v[0] + qw * t[0] + (qy * t[2] - qz * t[1]),
            v[1] + qw * t[1] + (qz * t[0] - qx * t[2]),
            v[2] + qw * t[2] + (qx * t[1] - qy * t[0]))


def neural_safe_scale(s):
    out = []
    for v in s:
        if abs(v) < 1e-5:
            out.append(-1e-5 if v < 0 else 1e-5)
        else:
            out.append(v)
    return tuple(out)


def neural_poly_value(read_param, param_off: int, count: int, u, terms: int) -> float:
    lim = count
    if terms <= 0: lim = 1
    elif terms == 1: lim = min(count, 4)
    lim = int(clamp(lim, 1, min(count, 10)))
    c = [read_param(param_off + i) if i < lim else 0.0 for i in range(10)]
    x, y, z = u
    return (c[0] + c[1] * x + c[2] * y + c[3] * z + c[4] * x * x + c5(c) * x * y
            + c[6] * x * z + c[7] * y * y + c[8] * y * z + c[9] * z * z)


def c5(c):
    return c[5]


def neural_shape_sdf(prim_type: int, read_param, shape_off: int, q, conservative: bool) -> float:
    if prim_type == 1 and conservative:
        r = (max(read_param(shape_off + 0), 1e-5), max(read_param(shape_off + 1), 1e-5),
             max(read_param(shape_off + 2), 1e-5))
        return (math.sqrt((q[0] / r[0]) ** 2 + (q[1] / r[1]) ** 2 + (q[2] / r[2]) ** 2) - 1.0) * min(r)
    p = [read_param(shape_off + i) for i in range(8)]
    return primitive_sdf(prim_type, p, q)


def neural_residual_window(read_param, blend_delta: float, u) -> float:
    delta = max(abs(blend_delta), 1e-4)
    edge = max(0.55, 1.0 - 2.0 * delta)
    inner = max(edge - 0.30, 0.0)
    inv = 1.0 / max(edge - inner, 1e-3)
    def axis(v):
        s = clamp((edge - abs(v)) * inv, 0.0, 1.0)
        return s * s * (3.0 - 2.0 * s)
    return axis(u[0]) * axis(u[1]) * axis(u[2])


def neural_axis_weight_plus(u: float, delta: float, linear: bool) -> float:
    t = clamp((u + delta) / (2.0 * delta), 0.0, 1.0)
    if linear:
        return t
    return t * t * (3.0 - 2.0 * t)


class OrigNeuralSource:
    def __init__(self, asset: Asset):
        self.asset = asset
        self.w = asset.field.words
        self.nodes = asset.nodes
        self.desc_base = self.w[1]
        self.instr_base = self.w[2]
        self.node_count = self.w[3]
        self.dict_base = self.w[4]
        self.quant_bits = self.w[5]
        self.root_idx = self.w[6]
        self.max_depth = self.w[7]
        self.dict_count = self.w[8]
        self.instr_count = self.w[9]
        self.max_lods = self.w[10]
        self.pool_base = self.w[11]
        self.pool_words = self.w[12]
        self.blend_delta = bitsf(self.w[14])
        self.header15 = self.w[15]

    def node(self, idx: int):
        return self.nodes[idx]

    def desc(self, idx: int):
        b = self.desc_base + idx * 12
        w0 = self.w[b]
        return {
            "kind": w0 & 0xFF, "flags": (w0 >> 8) & 0xFF,
            "instrStart": self.w[b + 1], "instrCount": self.w[b + 2],
            "lip": bitsf(self.w[b + 3]), "emp": bitsf(self.w[b + 4]),
            "cert": bitsf(self.w[b + 5]), "evalCost": bitsf(self.w[b + 6]),
            "primCount": self.w[b + 7], "dictRefCount": self.w[b + 8],
            "meta": self.w[b + 9], "storage": bitsf(self.w[b + 10]),
        }

    def read_param(self, idx: int) -> float:
        if self.quant_bits == 32:
            return bitsf(self.w[self.pool_base + idx])
        word = self.w[self.pool_base + (idx >> 1)]
        h = (word >> 16) & 0xFFFF if (idx & 1) else word & 0xFFFF
        return decode_half_bits_scalar(h)

    def eval_instructions(self, start: int, count: int, p, center, half, terms: int, reduced: bool) -> float:
        count = int(clamp(count, 0, 96))
        u = ((p[0] - center[0]) / max(half, 1e-8),
             (p[1] - center[1]) / max(half, 1e-8),
             (p[2] - center[2]) / max(half, 1e-8))
        stack = []
        for ii in range(count):
            ib = start + ii * 4
            w0 = self.w[ib]
            op = w0 & 0xFF
            val = 0.0
            push = False
            if op == 0:
                param_off = self.w[ib + 1]
                prim_type = self.w[ib + 2]
                fold_flags = self.w[ib + 3]
                centerp = (self.read_param(param_off + 0), self.read_param(param_off + 1), self.read_param(param_off + 2))
                q = (self.read_param(param_off + 3), self.read_param(param_off + 4),
                     self.read_param(param_off + 5), self.read_param(param_off + 6))
                scale = neural_safe_scale((self.read_param(param_off + 7), self.read_param(param_off + 8),
                                           self.read_param(param_off + 9)))
                amp = self.read_param(param_off + 10)
                bias = self.read_param(param_off + 11)
                foldp = (self.read_param(param_off + 20), self.read_param(param_off + 21),
                         self.read_param(param_off + 22), self.read_param(param_off + 23))
                loc = neural_rotate((p[0] - centerp[0], p[1] - centerp[1], p[2] - centerp[2]), q)
                loc = (loc[0] / scale[0], loc[1] / scale[1], loc[2] / scale[2])
                loc = apply_instance_folds(loc, fold_flags, foldp)
                d = neural_shape_sdf(prim_type, self.read_param, param_off + 12, loc, (fold_flags & 128) != 0)
                sf = min(abs(scale[0]), min(abs(scale[1]), abs(scale[2])))
                val = amp * (sf * d) + bias
                push = True
            elif op == 1:
                param_off = self.w[ib + 1]; dict_idx = self.w[ib + 2]; fold_flags = self.w[ib + 3]
                centerp = (self.read_param(param_off + 0), self.read_param(param_off + 1), self.read_param(param_off + 2))
                q = (self.read_param(param_off + 3), self.read_param(param_off + 4),
                     self.read_param(param_off + 5), self.read_param(param_off + 6))
                scale = neural_safe_scale((self.read_param(param_off + 7), self.read_param(param_off + 8),
                                           self.read_param(param_off + 9)))
                amp = self.read_param(param_off + 10); bias = self.read_param(param_off + 11)
                foldp = (self.read_param(param_off + 12), self.read_param(param_off + 13),
                         self.read_param(param_off + 14), self.read_param(param_off + 15))
                loc = neural_rotate((p[0] - centerp[0], p[1] - centerp[1], p[2] - centerp[2]), q)
                loc = (loc[0] / scale[0], loc[1] / scale[1], loc[2] / scale[2])
                loc = apply_instance_folds(loc, fold_flags, foldp)
                # Dictionary unsupported if D==0; not reached for this asset.
                if dict_idx < 0 or dict_idx >= self.dict_count:
                    val = 1e9
                else:
                    entry = self.w[self.dict_base] + dict_idx * 8
                    istart = self.w[entry + 1]
                    if (self.w[istart] & 0xFF) != 0:
                        val = 1e9
                    else:
                        prim_type = self.w[istart + 2]
                        shape_off = self.w[istart + 1] + 12
                        d = neural_shape_sdf(prim_type, self.read_param, shape_off, loc, False)
                        sf = min(abs(scale[0]), min(abs(scale[1]), abs(scale[2])))
                        val = amp * (sf * d) + bias
                push = True
            elif op == 9:
                off = self.w[ib + 1]; cc = self.w[ib + 2]
                val = half * neural_poly_value(self.read_param, off, cc, u, terms)
                push = True
            elif 2 <= op <= 8:
                if len(stack) < 2:
                    break
                b = stack.pop(); a = stack.pop()
                k = bitsf(self.w[ib + 1])
                if op == 2: val = combine_expr_k(1, a, b, k)
                elif op == 3: val = combine_expr_k(2, a, b, k)
                elif op == 4: val = combine_expr_k(3, a, b, k)
                elif op == 5: val = combine_expr_k(4, a, b, k)
                elif op == 6: val = combine_expr_k(6, a, b, k)
                elif op == 7: val = combine_expr_k(5, a, b, k)
                else: val = a + b
                push = True
            if push and len(stack) < 16:
                stack.append(val)
        d = stack[-1] if stack else 1e9
        if reduced:
            d = decode_half_bits_scalar(encode_half_bits_scalar(d))
        return d

    def model_value(self, node_idx: int, p, terms: int, reduced: bool):
        corr = 0.0
        lip = 1.0
        cur = node_idx
        base_val = 1e9
        have_base = False
        for _ in range(16):
            if cur < 0: break
            d = self.desc(cur)
            if d["instrCount"] > 0 and d["kind"] != 1:
                n = self.nodes[cur]
                mv = self.eval_instructions(d["instrStart"], d["instrCount"], p,
                                            n.center, max(n.half, 1e-8), terms, reduced)
                if d["kind"] == 0:
                    base_val = mv; have_base = True; break
                elif d["kind"] == 2:
                    if (d["flags"] & 128) != 0:
                        u = ((p[0] - n.center[0]) / max(n.half, 1e-8),
                             (p[1] - n.center[1]) / max(n.half, 1e-8),
                             (p[2] - n.center[2]) / max(n.half, 1e-8))
                        mv *= neural_residual_window(self.read_param, self.blend_delta, u)
                    corr += mv
            if cur == self.root_idx: break
            cur = self.nodes[cur].parent
        lip = max(lip, 1.0)
        return (base_val + corr) if have_base else (corr + 1e9), lip


def eval_neural_field(src, p, cutoff_depth: int, terms: int = 2, reduced: bool = False) -> float:
    kStack = 16
    stack = [(src.root_idx, 1.0, 0.0)]
    delta = max(abs(src.blend_delta), 1e-4)
    result = 0.0
    visited = 0
    max_visited = 160
    max_depth = src.max_depth
    linear_axis = (src.header15 & 4) != 0
    while stack:
        cur_node, w, force = stack.pop()
        if visited >= max_visited: break
        if w < 1e-4: continue
        visited += 1
        n = src.node(cur_node)
        depth = n.depth
        if depth > cutoff_depth:
            continue
        has_children = n.firstChild >= 0 and depth < max_depth
        eval_node = False
        node_w = w
        if has_children:
            center = n.center; half = max(n.half, 1e-8)
            u = ((p[0] - center[0]) / half, (p[1] - center[1]) / half, (p[2] - center[2]) / half)
            bx = abs(u[0]) < delta; by = abs(u[1]) < delta; bz = abs(u[2]) < delta
            if not (bx or by or bz):
                oct_ = (1 if u[0] >= 0.0 else 0) | (2 if u[1] >= 0.0 else 0) | (4 if u[2] >= 0.0 else 0)
                child = n.firstChild + oct_
                cn = src.node(child)
                ca = 1.0 if cn.depth <= cutoff_depth else 0.0
                if force > 0.5:
                    if ca > 0.002 and len(stack) < kStack:
                        stack.append((child, w, 1.0)); continue
                    eval_node = True; node_w = w
                elif ca >= 0.998:
                    if len(stack) < kStack:
                        stack.append((child, w, 0.0)); continue
                    eval_node = True; node_w = w
                elif ca > 0.002:
                    if len(stack) < kStack: stack.append((child, w * ca, 1.0))
                    node_w = w * (1.0 - ca)
                    eval_node = node_w > 0.0005
                else:
                    eval_node = True; node_w = w
            else:
                wpx = neural_axis_weight_plus(u[0], delta, linear_axis)
                wpy = neural_axis_weight_plus(u[1], delta, linear_axis)
                wpz = neural_axis_weight_plus(u[2], delta, linear_axis)
                wx0 = (1.0 - wpx) if bx else (1.0 if u[0] < 0.0 else 0.0)
                wx1 = wpx if bx else (1.0 if u[0] >= 0.0 else 0.0)
                wy0 = (1.0 - wpy) if by else (1.0 if u[1] < 0.0 else 0.0)
                wy1 = wpy if by else (1.0 if u[1] >= 0.0 else 0.0)
                wz0 = (1.0 - wpz) if bz else (1.0 if u[2] < 0.0 else 0.0)
                wz1 = wpz if bz else (1.0 if u[2] >= 0.0 else 0.0)
                node_frac = 0.0
                for oct_ in range(8):
                    wc = (wx1 if (oct_ & 1) else wx0) * (wy1 if (oct_ & 2) else wy0) * (wz1 if (oct_ & 4) else wz0)
                    if wc < 1e-4: continue
                    child = n.firstChild + oct_
                    cn = src.node(child)
                    ca = 1.0 if cn.depth <= cutoff_depth else 0.0
                    if force > 0.5:
                        if ca > 0.002 and len(stack) < kStack: stack.append((child, w * wc, 1.0))
                        else: node_frac += wc
                    elif ca <= 0.002:
                        node_frac += wc
                    elif ca >= 0.998:
                        if len(stack) < kStack: stack.append((child, w * wc, 0.0))
                        else: node_frac += wc
                    else:
                        node_frac += wc * (1.0 - ca)
                        if len(stack) < kStack: stack.append((child, w * wc * ca, 1.0))
                        else: node_frac += wc * ca
                node_w = w * node_frac
                eval_node = node_w > 0.0005
        else:
            eval_node = True
        if not eval_node:
            continue
        val, _lip = src.model_value(cur_node, p, terms, reduced)
        flags = src.desc(cur_node)["flags"]
        if flags & 32: val = max(val, 1e-5)
        elif flags & 64: val = min(val, -1e-5)
        result += node_w * val
    return result


# ---------------------------------------------------------------------------
# Original field evaluator dispatch
# ---------------------------------------------------------------------------
class OrigFieldEvaluator:
    def __init__(self, asset: Asset):
        self.asset = asset
        self.et = asset.evaluator
        self.w = asset.field.words if asset.field is not None else []
        self.cached_rec_src = None
        self.cached_adaptive_src = None
        self.cached_neural_src = None
        self._caches: Dict[Any, Any] = {}
        if self.et == 1:
            raw = np.frombuffer(bytes_from_u32_words(self.w[16:16 + asset.field.grid_dim ** 3]),
                                dtype="<u4")
            self.dense_grid = raw.view(np.float32).reshape((asset.field.grid_dim, asset.field.grid_dim, asset.field.grid_dim))
        elif self.et == 2:
            dim = asset.field.grid_dim
            need_words = (dim ** 3 + 1) // 2
            raw_words = np.array(self.w[16:16 + need_words], dtype="<u4")
            lo = (raw_words & 0xFFFF).astype(np.uint16)
            hi = ((raw_words >> 16) & 0xFFFF).astype(np.uint16)
            half = np.empty(need_words * 2, dtype=np.uint16)
            half[0::2] = lo; half[1::2] = hi
            vals = decode_half_array(half[:dim ** 3])
            self.dense_grid = vals.reshape((dim, dim, dim))
        elif self.et == 3:
            w = self.w
            self.band_dim = w[1]; self.band_B = w[2]; self.band_axis = w[3]
            self.band_width = bitsf(w[14])
            self.band_lookup_base = 16
            total = self.band_axis ** 3
            self.band_sign_base = 16 + total
            self.band_data_base = self.band_sign_base + (total + 31) // 32
            self.band_coarse_dim = w[12]
            self.band_coarse_base = w[15]
            self.band_mn = asset.field.grid_min
            self.band_mx = asset.field.grid_max
        elif self.et == 4:
            w = self.w
            self.wave_dim = w[1]; self.wave_max_level = w[4]
            self.wave_root = bitsf(w[5])
            self.wave_mn = asset.field.grid_min
            self.wave_mx = asset.field.grid_max
            levels = []
            for l in range(1, self.wave_max_level + 1):
                tb = 16 + (l - 1) * 4
                bit_off = w[tb]; pref_off = w[tb + 1]; coeff_byte_base = w[tb + 2]
                scale = bitsf(w[tb + 3])
                cells = (1 << (l - 1)) ** 3
                bitwords = list(w[bit_off: bit_off + (cells + 31) // 32])
                prefwords = list(w[pref_off: pref_off + (cells + 31) // 32])
                # coeff bytes length = kept cells * 7; find next level bit offset or end
                if l < self.wave_max_level:
                    next_bit_off = w[16 + l * 4]
                    end_word = next_bit_off
                else:
                    end_word = len(w) - 2
                coeff_words = w[coeff_byte_base // 4: end_word]
                cb = bytes_from_u32_words(coeff_words)
                levels.append({"bits": bitwords, "prefix": prefwords, "coeff_bytes": cb, "scale": scale})
            self.wave_levels = levels
        elif self.et == 9:
            w = self.w
            self.tr_dim = w[1]; self.tr_B = w[2]; self.tr_axis = w[3]; self.tr_qb = w[5]
            self.tr_flags = w[15]; self.tr_desc_base = w[12]; self.tr_desc_words = w[14]
            self.tr_mn = asset.field.grid_min; self.tr_mx = asset.field.grid_max
            pool, pool_base_word = extract_disk_pool(w)
            self.tr_pool_words = pool
            self.tr_pool_bytes = bytes_from_u32_words(pool)
            self.tr_pool_start_word = w[13] if (self.tr_flags & 0x100) == 0 else 0
            N = self.tr_B ** 3
            self.tr_weight_table = np.array([bitsf(pool[i]) for i in range(N)], dtype=np.float32)
            self.tr_spec = sparse_transform_spec_from_header(9, self.tr_flags, w[4])
            self.tr_layers = self.tr_spec["layers"]
            self._tr_block_cache: Dict[Tuple[int, int], np.ndarray] = {}
        elif self.et == 10:
            w = self.w
            self.bc4_dim = w[1]; self.bc4_fmt = w[2] & 3; self.bc4_axis = w[3]
            self.bc4_offset = bitsf(w[12]); self.bc4_scale = bitsf(w[13])
            self.bc4_mn = asset.field.grid_min; self.bc4_mx = asset.field.grid_max
        elif self.et == 12:
            w = self.w
            self.tt_dim = w[1]; self.tt_B = w[2]; self.tt_axis = w[3]; self.tt_lods = w[4]; self.tt_qb = w[5]
            self.tt_flags = w[15]; self.tt_desc_base = w[12]; self.tt_desc_words = w[14]
            self.tt_mn = asset.field.grid_min; self.tt_mx = asset.field.grid_max
            pool, _ = extract_disk_pool(w)
            self.tt_pool_words = pool
            self.tt_pool_bytes = bytes_from_u32_words(pool)
            self.tt_cache_mode = (self.tt_flags & 1) != 0
            self._tt_block_cache: Dict[Tuple[int, int], np.ndarray] = {}
        elif self.et == 5:
            self.rec_src = OrigRecursiveSource(asset)
        elif self.et == 13:
            self.ad_src = OrigAdaptiveSource(asset)
        elif self.et == 14:
            self.neu_src = OrigNeuralSource(asset)

    # -- dense/narrow/wavelet/BC4 --
    def _dense_field(self, p):
        dim = self.asset.field.grid_dim
        mn = self.asset.field.grid_min; mx = self.asset.field.grid_max
        grid = self.dense_grid
        return trilinear_from_sampler(p, dim, mn, mx, lambda x, y, z: float(grid[z, y, x]))

    def _narrow_field(self, p):
        w = self.w
        def half_at_word(word_idx, half_idx):
            word = w[word_idx]
            h = (word >> 16) & 0xFFFF if half_idx else word & 0xFFFF
            return decode_half_bits_scalar(h)
        def lookup(brick_idx):
            return w[self.band_lookup_base + brick_idx]
        def sign(brick_idx):
            return ((w[self.band_sign_base + (brick_idx >> 5)] >> (brick_idx & 31)) & 1) != 0
        def bh(_brick_idx, code_minus1, corner):
            base = code_minus1
            return half_at_word(base + (corner >> 1), corner & 1)
        def ch(index):
            base = self.band_coarse_base
            return half_at_word(base + (index >> 1), index & 1)
        return eval_narrowband_from_accessor(
            p, self.band_dim, self.band_mn, self.band_mx, self.band_width, self.band_B,
            self.band_axis, lookup, sign, bh, ch, self.band_coarse_dim)

    def _wavelet_field(self, p, cutoff):
        return eval_wavelet_alg(p, cutoff, self.wave_dim, self.wave_mn, self.wave_mx,
                                self.wave_max_level, self.wave_root, self.wave_levels)

    def _bc4_voxel(self, x, y, z):
        bx = x >> 2; by = y >> 2; lx = x & 3; ly = y & 3
        z = min(z, self.bc4_dim - 1)
        block_idx = (z * self.bc4_axis + by) * self.bc4_axis + bx
        base = 16 + block_idx * 2
        tex = bc4_texel(self.w[base], self.w[base + 1], self.bc4_fmt, lx + 4 * ly)
        return self.bc4_offset + self.bc4_scale * tex

    def _bc4_field(self, p):
        return trilinear_from_sampler(p, self.bc4_dim, self.bc4_mn, self.bc4_mx, self._bc4_voxel)

    # -- transform --
    def _tr_desc(self, bi: int) -> Dict[str, Any]:
        base = self.tr_desc_base + bi * self.tr_desc_words
        d = self.w[base:base + 12]
        K = d[0]
        if d[1] == 0xFFFFFFFF:
            cum = (0, 0, 0); allf = True
        else:
            cum = (d[1] & 0x3FF, (d[1] >> 10) & 0x3FF, (d[1] >> 20) & 0x3FF,); allf = False
        return {"K": K, "cum": cum, "cum_all_ffff": allf, "idx_off": d[2], "coeff_off": d[3],
                "step": bitsf(d[4]), "maxErr": bitsf(d[5]), "rms": bitsf(d[6])}

    def _tr_voxel(self, x, y, z, layer):
        B = self.tr_B
        bx = x // B; by = y // B; bz = z // B
        lx = x - bx * B; ly = y - by * B; lz = z - bz * B
        bi = bx + self.tr_axis * (by + self.tr_axis * bz)
        vals = self._tr_block_layer(bi, layer)
        return float(vals[lz, ly, lx])

    def _tr_block_layer(self, bi: int, layer: int) -> np.ndarray:
        key = (bi, layer)
        if key in self._tr_block_cache:
            return self._tr_block_cache[key]
        desc = self._tr_desc(bi)
        pool_off = 0
        vals = decode_sparse_transform_block(
            desc, self.tr_pool_bytes, 0, self.tr_weight_table, self.tr_B, layer,
            self.tr_layers, self.tr_qb, self.tr_spec)
        self._tr_block_cache[key] = vals
        return vals

    def _transform_field(self, p, lod):
        return trilinear_from_sampler(p, self.tr_dim, self.tr_mn, self.tr_mx,
                                      lambda x, y, z: self._tr_voxel(x, y, z, lod))

    # -- tensor train --
    def _tt_desc(self, bi: int) -> Dict[str, Any]:
        base = self.tt_desc_base + bi * self.tt_desc_words
        d = self.w[base:base + 12]
        return {"r1": d[0] & 0xFF, "r2": (d[0] >> 8) & 0xFF, "core_off": d[1],
                "scale": bitsf(d[2]), "maxErr": bitsf(d[3]), "rms": bitsf(d[4])}

    def _tt_layer_vals(self, bi: int, lod: int) -> np.ndarray:
        key = (bi, lod)
        if key in self._tt_block_cache:
            return self._tt_block_cache[key]
        B = self.tt_B
        d = self._tt_desc(bi)
        g1, g2, g3 = unpack_tt_core_arrays(self.tt_pool_bytes, d["core_off"], B, d["r1"], d["r2"],
                                           self.tt_qb, self.tt_qb, d["scale"])
        def ar(rmax):
            if self.tt_lods <= 1: return rmax
            l = int(clamp(lod, 0, self.tt_lods - 1))
            return int(clamp((rmax * (l + 1) + self.tt_lods - 1) // self.tt_lods, 1, rmax))
        ar1 = ar(d["r1"]); ar2 = ar(d["r2"])
        vals = tt_block_values(g1, g2, g3, B, d["r1"], d["r2"], ar1, ar2)
        if self.tt_cache_mode:
            h = encode_half_bits_array(vals.reshape(-1)).reshape(vals.shape)
            vals = decode_half_array(h).astype(np.float32)
        self._tt_block_cache[key] = vals
        return vals

    def _tt_voxel(self, x, y, z, lod):
        B = self.tt_B
        bx = x // B; by = y // B; bz = z // B
        lx = x - bx * B; ly = y - by * B; lz = z - bz * B
        bi = bx + self.tt_axis * (by + self.tt_axis * bz)
        vals = self._tt_layer_vals(bi, lod)
        return float(vals[lz, ly, lx])

    def _tt_field(self, p, lod):
        return trilinear_from_sampler(p, self.tt_dim, self.tt_mn, self.tt_mx,
                                      lambda x, y, z: self._tt_voxel(x, y, z, lod))

    # -- dispatch --
    def eval_at(self, p, lod: int = 0) -> float:
        et = self.et
        if et == 1 or et == 2:
            return self._dense_field(p)
        if et == 3:
            return self._narrow_field(p)
        if et == 4:
            cutoff = self.asset.lod_depth[lod] if lod < len(self.asset.lod_depth) else self.asset.lod_depth[-1]
            return self._wavelet_field(p, cutoff)
        if et == 9:
            return self._transform_field(p, lod)
        if et == 10:
            return self._bc4_field(p)
        if et == 12:
            return self._tt_field(p, lod)
        if et == 5:
            cutoff = self.asset.lod_depth[lod] if lod < len(self.asset.lod_depth) else self.asset.lod_depth[-1]
            return eval_recursive_field(self.rec_src, p, cutoff, 2, False)
        if et == 13:
            cutoff = self.asset.lod_depth[lod] if lod < len(self.asset.lod_depth) else self.asset.lod_depth[-1]
            return eval_adaptive_field(self.ad_src, p, cutoff, 2, False)
        if et == 14:
            cutoff = self.asset.lod_depth[lod] if lod < len(self.asset.lod_depth) else self.asset.lod_depth[-1]
            return eval_neural_field(self.neu_src, p, cutoff, 2, False)
        raise NotImplementedError(f"field eval for evaluator type {et} not implemented")
