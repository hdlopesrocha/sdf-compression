"""Shared bit/half/struct helpers for the CPSR offline compiler prototype.

The half conversion routines intentionally mirror src/compression/Serialization.cpp
(encodeHalfBits/decodeHalfBits), including round-half-up mantissa rounding, so that
metadata and FP16 values can be compared bit-for-bit with the reference implementation.
"""
from __future__ import annotations

import math
import struct
from typing import Iterable, List, Sequence

import numpy as np

F32 = struct.Struct("<f")
U32 = struct.Struct("<I")
I32 = struct.Struct("<i")
U16 = struct.Struct("<H")


def f32(x: float) -> float:
    return F32.unpack(F32.pack(float(x)))[0]


def f32bits(x: float) -> int:
    return U32.unpack(F32.pack(float(x)))[0]


def bitsf(u: int) -> float:
    return F32.unpack(U32.pack(int(u) & 0xFFFFFFFF))[0]


def encode_half_bits_scalar(f: float) -> int:
    u = f32bits(f)
    sign = (u >> 16) & 0x8000
    exp = ((u >> 23) & 0xFF) - 127 + 15
    mant = u & 0x7FFFFF
    if exp <= 0:
        if exp < -10:
            return sign
        mant |= 0x800000
        shift = 14 - exp
        m = mant >> shift
        if (mant >> (shift - 1)) & 1:
            m += 1
        return sign | (m & 0xFFFF)
    elif exp >= 31:
        return sign | 0x7C00 | (0x200 if mant else 0)
    else:
        m = mant + 0x1000
        if m & 0x800000:
            m = 0
            exp += 1
        if exp >= 31:
            return sign | 0x7C00
        return sign | ((exp & 0x1F) << 10) | ((m >> 13) & 0x3FF)


def decode_half_bits_scalar(h: int) -> float:
    h &= 0xFFFF
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        if mant == 0:
            out = sign
        else:
            exp = 127 - 15 + 1
            while (mant & 0x400) == 0:
                mant <<= 1
                exp -= 1
            mant &= 0x3FF
            out = sign | (exp << 23) | (mant << 13)
    elif exp == 31:
        out = sign | 0x7F800000 | (mant << 13)
    else:
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13)
    return bitsf(out)


# 65536-entry lookup for fast, bit-exact half decoding.
_HALF_DECODE_LUT = np.array([decode_half_bits_scalar(i) for i in range(65536)], dtype=np.float32)


def decode_half_array(raw_u16: np.ndarray) -> np.ndarray:
    return _HALF_DECODE_LUT[np.asarray(raw_u16, dtype=np.uint16)]


def encode_half_bits_array(vals: np.ndarray) -> np.ndarray:
    """Vectorized bit-exact equivalent of encode_half_bits_scalar."""
    x = np.asarray(vals, dtype=np.float32).view(np.uint32)
    sign = ((x >> 16) & 0x8000).astype(np.uint32)
    exp = ((x >> 23) & 0xFF).astype(np.int32) - 127 + 15
    mant = (x & 0x7FFFFF).astype(np.uint32)

    # Normal path.
    m = mant + 0x1000
    carry = (m & 0x800000) != 0
    m_norm = np.where(carry, 0, m)
    exp_norm = exp + carry.astype(np.int32)
    normal_out = sign | ((exp_norm.astype(np.uint32) & 0x1F) << 10) | ((m_norm >> 13) & 0x3FF)
    normal_out = np.where(exp_norm >= 31, sign | 0x7C00, normal_out)
    normal_out = np.where(exp_norm <= 0, 0, normal_out)

    # Subnormal path (exp <= 0).
    exp_safe = np.clip(exp, -100, 0)
    shift = (14 - exp_safe).astype(np.uint32)
    mant_sub = (mant | 0x800000).astype(np.uint32)
    m_sub = mant_sub >> shift
    round_bit = (mant_sub >> (shift - 1)) & 1
    m_sub = m_sub + round_bit
    sub_out = sign | (m_sub & 0xFFFF)
    sub_out = np.where(exp < -10, sign, sub_out)

    out = np.where(exp <= 0, sub_out, normal_out)
    # Overflow / Inf / NaN path.
    ovf = exp >= 31
    inf_out = sign | 0x7C00 | np.where(mant != 0, 0x200, 0)
    out = np.where(ovf, inf_out, out)
    return out.astype(np.uint16)


def u32_words_from_bytes(b: bytes) -> List[int]:
    return list(struct.unpack("<%dI" % (len(b) // 4), b[: len(b) // 4 * 4]))


def bytes_from_u32_words(words: Sequence[int]) -> bytes:
    return np.asarray(words, dtype="<u4").tobytes()


class BitReader:
    """Little-endian bit reader matching BlockCodecs.cpp BitReader (LSB-first)."""

    def __init__(self, data: bytes, bit_pos: int = 0):
        self.data = data
        self.bit_pos = bit_pos
        self.ok = True

    def read_bits(self, bits: int) -> int:
        v = 0
        for i in range(bits):
            bi = self.bit_pos >> 3
            if bi >= len(self.data):
                self.ok = False
                return v
            if (self.data[bi] >> (self.bit_pos & 7)) & 1:
                v |= 1 << i
            self.bit_pos += 1
        return v

    def align_byte(self) -> None:
        if self.bit_pos & 7:
            self.bit_pos = (self.bit_pos + 7) & ~7

    def var_u32(self) -> int:
        self.align_byte()
        v = 0
        shift = 0
        while True:
            bi = self.bit_pos >> 3
            if bi >= len(self.data):
                self.ok = False
                return 0
            b = self.data[bi]
            self.bit_pos += 8
            v |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
            if shift > 28:
                self.ok = False
                return 0
        return v


def unpack_quant_words(words: Sequence[int], word_offset: int, word_count: int, count: int, qbits: int,
                       base_bytes: bytes | None = None) -> List[int]:
    """Signed bit unpack matching unpackQuantWords in AdaptiveBuilder.cpp."""
    if word_count <= 0:
        return [0] * count
    if base_bytes is not None:
        data = base_bytes
        start_bit = word_offset * 32
    else:
        data = bytes_from_u32_words(words[word_offset:word_offset + word_count])
        start_bit = 0
    br = BitReader(data, start_bit)
    out = []
    mask = (1 << qbits) - 1 if qbits < 32 else 0xFFFFFFFF
    for _ in range(count):
        u = br.read_bits(qbits)
        if qbits < 32 and (u & (1 << (qbits - 1))):
            u -= (1 << qbits)
        out.append(u)
    return out


def unpack_quant_bytes(word_bytes: bytes, bit_offset: int, count: int, bits: int) -> List[int]:
    br = BitReader(word_bytes, bit_offset)
    out = []
    for _ in range(count):
        u = br.read_bits(bits)
        if bits < 32 and (u & (1 << (bits - 1))):
            u -= (1 << bits)
        out.append(u)
    return out


def fmt_bytes(n: float) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n:.0f} B"
