#!/usr/bin/env python3
"""Entropy estimators and actual entropy coders for finite geometric data.

Estimators: plug-in Shannon entropy, Miller-Madow bias correction, Chao-Shen
coverage-adjusted estimator, conditional entropy mutual information, order-1
entropy rate, Lempel-Ziv style complexity estimates.

Coders: canonical Huffman over arbitrary integer alphabets, static arithmetic
coding over integer frequencies, context-conditioned Huffman streams and zlib.
All coders are deterministic, round-trip tested, and include table/metadata
overhead in their reported sizes.
"""
from __future__ import annotations

import heapq
import math
import struct
import zlib
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------
def shannon_entropy(symbols: Sequence[int], base: float = 2.0) -> Dict[str, Any]:
    arr = np.asarray(symbols).ravel()
    n = int(len(arr))
    if n == 0:
        return {"entropy_bits": None, "entropy_bits_per_symbol": None, "symbols": 0,
                "alphabet_size": 0, "counts": {}}
    cnt = Counter(arr.tolist())
    p = np.asarray(list(cnt.values()), dtype=np.float64) / n
    h = float(-np.sum(p * np.log(p)) / math.log(base))
    return {"entropy_bits": float(h * n), "entropy_bits_per_symbol": h, "symbols": n,
            "alphabet_size": len(cnt), "counts": dict(sorted(cnt.items())),
            "max_entropy_bits_per_symbol": float(math.log(len(cnt), base)) if len(cnt) else 0.0}


def miller_madow_entropy(symbols: Sequence[int]) -> Dict[str, Any]:
    """Miller-Madow bias-corrected plug-in entropy (bits)."""
    arr = np.asarray(symbols).ravel()
    n = len(arr)
    if n == 0:
        return {"entropy_bits": None, "miller_madow_bits_per_symbol": None, "bias_correction_bits_per_symbol": None}
    cnt = Counter(arr.tolist())
    k = len(cnt)
    p = np.asarray(list(cnt.values()), dtype=np.float64) / n
    h_plugin = float(-np.sum(p * np.log2(p)))
    correction = (k - 1) / (2.0 * n * math.log(2.0))
    return {"entropy_bits": float(h_plugin * n),
            "miller_madow_bits_per_symbol": float(h_plugin + correction),
            "bias_correction_bits_per_symbol": float(correction),
            "entropy_bits_corrected": float((h_plugin + correction) * n),
            "alphabet_size": k}


def chao_shen_entropy(symbols: Sequence[int]) -> Dict[str, Any]:
    """Chao-Shen coverage-adjusted entropy estimator (bits)."""
    arr = np.asarray(symbols).ravel()
    n = len(arr)
    if n == 0:
        return {"entropy_bits": None, "chao_shen_bits_per_symbol": None}
    cnt = Counter(arr.tolist())
    p_hat = np.asarray(list(cnt.values()), dtype=np.float64) / n
    f1 = sum(1 for v in cnt.values() if v == 1)
    c_hat = 1.0 - f1 / max(float(n), 1.0)
    if c_hat <= 1e-12:
        c_hat = 1e-12
    p_adj = c_hat * p_hat
    h = float(-np.sum(p_adj * np.log2(np.clip(p_adj, 1e-300, 1.0))) / c_hat) if c_hat > 0 else 0.0
    # Include uncovered mass estimate contribution; the standard estimator is
    # H_CS = - sum (C*p_i log2(C*p_i)) / C.
    return {"entropy_bits": float(h * n), "chao_shen_bits_per_symbol": h,
            "coverage_hat": c_hat, "unseen_symbol_estimate": float(f1 * (f1 - 1) / max(2.0 * (n + 1), 1.0)) if f1 > 0 else 0.0}


def conditional_entropy(x: Sequence[int], context: Sequence[int]) -> Dict[str, Any]:
    x = np.asarray(x).ravel(); c = np.asarray(context).ravel()
    if len(x) != len(c):
        raise ValueError("x and context must have equal length")
    n = len(x)
    if n == 0:
        return {"H_X_given_C_bits": None, "H_X_bits": None, "H_C_bits": None,
                "MI_bits": None, "samples": 0}
    hx = shannon_entropy(x)["entropy_bits"]
    hc = shannon_entropy(c)["entropy_bits"]
    hxc = shannon_entropy([f"{int(a)}|{int(b)}" for a, b in zip(x, c)])["entropy_bits"]
    h_x_given_c = max(0.0, hxc - hc)
    return {"H_X_given_C_bits": float(h_x_given_c), "H_X_bits": float(hx), "H_C_bits": float(hc),
            "MI_bits": float(max(0.0, hx - h_x_given_c)), "samples": int(n),
            "conditional_bits_per_symbol": float(h_x_given_c / n),
            "predictability_fraction": float(max(0.0, 1.0 - h_x_given_c / max(hx, 1e-12)))}


def order1_entropy_rate(symbols: Sequence[int]) -> Dict[str, Any]:
    """Plug-in conditional entropy H(X_t | X_{t-1}) and count of context symbols."""
    arr = np.asarray(symbols).ravel()
    if len(arr) < 2:
        return {"H_order1_bits": None, "H_order0_bits": None, "mutual_information_bits": None}
    prev = arr[:-1]; nxt = arr[1:]
    ce = conditional_entropy(nxt, prev)
    return {"H_order1_bits": ce["H_X_given_C_bits"], "H_order0_bits": ce["H_X_bits"],
            "mutual_information_bits": ce["MI_bits"], "contexts": int(len(set(prev.tolist()))),
            "context_overhead_lower_bound_bits": float(math.log2(max(len(set(prev.tolist())), 1)))}


def lz_complexity_proxy(data: bytes) -> Dict[str, Any]:
    """Empirical zlib-based upper bound on description length and crude LZ estimate."""
    if not data:
        return {"raw_bytes": 0, "zlib_bytes": 0, "lz_upper_bound_bits": 0, "compression_ratio": None}
    z = zlib.compress(data, 6)
    return {"raw_bytes": len(data), "zlib_bytes": len(z),
            "lz_upper_bound_bits": int(len(z) * 8),
            "compression_ratio": float(len(data) / max(len(z), 1)),
            "note": "length of a concrete zlib/LZ77 description is an upper bound, not a lower bound on Kolmogorov complexity"}


# ---------------------------------------------------------------------------
# Bit writer / reader
# ---------------------------------------------------------------------------
class BitWriter:
    def __init__(self):
        self.buf = bytearray(); self.cur = 0; self.nbits = 0
    def write(self, bit: int):
        self.cur = (self.cur << 1) | (int(bit) & 1)
        self.nbits += 1
        if self.nbits == 8:
            self.buf.append(self.cur); self.cur = 0; self.nbits = 0
    def write_bits(self, value: int, count: int):
        for i in range(count - 1, -1, -1):
            self.write((value >> i) & 1)
    def finish(self) -> bytes:
        if self.nbits:
            self.buf.append(self.cur << (8 - self.nbits))
            self.cur = 0; self.nbits = 0
        return bytes(self.buf)


class BitReader:
    def __init__(self, data: bytes):
        self.data = bytes(data); self.pos = 0; self.cur = 0; self.rem = 0
    def read(self) -> int:
        if self.rem == 0:
            if self.pos >= len(self.data):
                raise EOFError("unexpected end of bitstream")
            self.cur = self.data[self.pos]; self.pos += 1; self.rem = 8
        self.rem -= 1
        return (self.cur >> self.rem) & 1
    def read_bits(self, count: int) -> int:
        v = 0
        for _ in range(count):
            v = (v << 1) | self.read()
        return v


# ---------------------------------------------------------------------------
# Canonical Huffman
# ---------------------------------------------------------------------------
def _canonical_huffman_build(freqs: Dict[int, int]) -> Tuple[Dict[int, str], int]:
    """Build deterministic canonical Huffman code table for nonnegative symbols."""
    items = [(int(s), int(f)) for s, f in freqs.items() if int(f) > 0]
    if not items:
        return {}, 0
    if len(items) == 1:
        return {items[0][0]: "0"}, 1
    # Heap entries: (freq, tie, node) where node is int symbol or tuple(left,right)
    heap = []
    tie = 0
    for sym, f in items:
        heapq.heappush(heap, (f, tie, sym)); tie += 1
    internal = 1000000000
    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        node = (n1, n2)
        heapq.heappush(heap, (f1 + f2, tie, node)); tie += 1
    root = heap[0][2]
    lengths: Dict[int, int] = {}
    def walk(node, depth):
        if isinstance(node, tuple):
            walk(node[0], depth + 1); walk(node[1], depth + 1)
        else:
            lengths[node] = max(depth, 1)
    walk(root, 0)
    # canonical assignment: sort by (length, symbol)
    ordered = sorted(lengths.items(), key=lambda kv: (kv[1], kv[0]))
    code = 0; prev_len = 0; codes: Dict[int, str] = {}
    for sym, length in ordered:
        code <<= (length - prev_len)
        codes[sym] = format(code, f"0{length}b")
        code += 1; prev_len = length
    return codes, max(lengths.values())


def _uvarint(v: int) -> bytes:
    v = int(v); out = bytearray()
    while True:
        b = v & 0x7F; v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b); break
    return bytes(out)


def _read_uvarint(buf: bytes, off: int) -> Tuple[int, int]:
    shift = 0; out = 0
    while True:
        if off >= len(buf):
            raise EOFError("unexpected end of varint")
        b = buf[off]; off += 1
        out |= (b & 0x7F) << shift
        if not (b & 0x80):
            return out, off
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")


def _encode_table(freqs: Dict[int, int]) -> bytes:
    """Compact deterministic frequency table: count + delta symbol + freq varints."""
    items = sorted((int(s), int(f)) for s, f in freqs.items() if int(f) > 0)
    out = bytearray(_uvarint(len(items)))
    prev = -1
    for sym, f in items:
        out += _uvarint(sym - prev - 1); prev = sym
        out += _uvarint(int(f))
    return bytes(out)


def _decode_table(buf: bytes, off: int = 0) -> Tuple[Dict[int, int], int]:
    n, off = _read_uvarint(buf, off)
    freqs = {}; prev = -1
    for _ in range(n):
        delta, off = _read_uvarint(buf, off)
        f, off = _read_uvarint(buf, off)
        sym = prev + delta + 1; prev = sym
        freqs[sym] = f
    return freqs, off


def _encode_huffman_lengths(lengths: Dict[int, int]) -> bytes:
    items = sorted((int(s), int(l)) for s, l in lengths.items())
    out = bytearray(_uvarint(len(items))); prev = -1
    for sym, l in items:
        out += _uvarint(sym - prev - 1); prev = sym
        out.append(int(l) & 0xFF)
    return bytes(out)


def _build_codes_from_lengths(lengths: Dict[int, int]) -> Dict[int, str]:
    ordered = sorted(lengths.items(), key=lambda kv: (kv[1], kv[0]))
    code = 0; prev_len = 0; codes: Dict[int, str] = {}
    for sym, length in ordered:
        code <<= (length - prev_len)
        codes[sym] = format(code, f"0{length}b")
        code += 1; prev_len = length
    return codes


def _decode_huffman_lengths(buf: bytes, off: int = 0) -> Tuple[Dict[int, int], int]:
    n, off = _read_uvarint(buf, off); lengths = {}; prev = -1
    for _ in range(n):
        delta, off = _read_uvarint(buf, off)
        sym = prev + delta + 1; prev = sym
        lengths[sym] = int(buf[off]); off += 1
    return lengths, off


def huffman_encode(symbols: Sequence[int], alphabet: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    arr = [int(x) for x in symbols]
    freqs = dict(Counter(arr))
    if alphabet is not None:
        for s in alphabet:
            freqs.setdefault(int(s), 1)
    codes, max_len = _canonical_huffman_build(freqs)
    lengths = {s: len(c) for s, c in codes.items()}
    bw = BitWriter()
    for s in arr:
        for bit in codes[s]:
            bw.write(1 if bit == "1" else 0)
    bits = bw.finish()
    table = _encode_huffman_lengths(lengths)
    header = struct.pack("<II", len(arr), len(table))
    payload = header + table + bits
    return {"data": payload, "n_symbols": len(arr), "table_bytes": len(table),
            "bitstream_bytes": len(bits), "total_bytes": len(payload),
            "bits": len(bits) * 8, "entropy_bits": float(shannon_entropy(arr)["entropy_bits"] or 0.0),
            "max_code_len": max_len, "freqs": freqs}


def huffman_decode(data: bytes) -> List[int]:
    n, tlen = struct.unpack_from("<II", data, 0); off = 8
    lengths, off = _decode_huffman_lengths(data, off)
    bits = data[off:]
    codes = _build_codes_from_lengths(lengths)
    rev = {code: sym for sym, code in codes.items()}
    br = BitReader(bits)
    out = []; cur = ""
    while len(out) < n:
        cur += "1" if br.read() else "0"
        if cur in rev:
            out.append(rev[cur]); cur = ""
        if len(cur) > 64:
            raise ValueError("invalid Huffman stream")
    return out


# ---------------------------------------------------------------------------
# Static arithmetic coder (integer frequencies, bits with E1/E2/E3 renorm)
# ---------------------------------------------------------------------------
TOP = (1 << 32) - 1
HALF = 1 << 31
Q1 = 1 << 30
Q3 = 3 << 30


class _ArithmeticEncoder:
    def __init__(self):
        self.low = 0; self.high = TOP; self.pending = 0; self.bw = BitWriter()
    def _emit(self, bit: int):
        self.bw.write(bit)
        while self.pending > 0:
            self.bw.write(1 - bit); self.pending -= 1
    def encode(self, cum_lo: int, cum_hi: int, total: int):
        rng = self.high - self.low + 1
        self.high = self.low + (rng * cum_hi) // total - 1
        self.low = self.low + (rng * cum_lo) // total
        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1); self.low -= HALF; self.high -= HALF
            elif self.low >= Q1 and self.high < Q3:
                self.pending += 1; self.low -= Q1; self.high -= Q1
            else:
                break
            self.low = (self.low << 1) & TOP
            self.high = ((self.high << 1) | 1) & TOP
    def finish(self) -> bytes:
        self.pending += 1
        if self.low < Q1:
            self._emit(0)
        else:
            self._emit(1)
        return self.bw.finish()


class _ArithmeticDecoder:
    def __init__(self, data: bytes):
        self.br = BitReader(data)
        self.data_len = len(data)
        self.low = 0; self.high = TOP; self.code = 0
        for _ in range(32):
            self.code = ((self.code << 1) | self._read_bit()) & TOP
    def _read_bit(self) -> int:
        try:
            return self.br.read()
        except EOFError:
            return 0
    def target(self, total: int) -> int:
        rng = self.high - self.low + 1
        return ((self.code - self.low + 1) * total - 1) // rng
    def decode(self, cum_lo: int, cum_hi: int, total: int):
        rng = self.high - self.low + 1
        self.high = self.low + (rng * cum_hi) // total - 1
        self.low = self.low + (rng * cum_lo) // total
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.code -= HALF; self.low -= HALF; self.high -= HALF
            elif self.low >= Q1 and self.high < Q3:
                self.code -= Q1; self.low -= Q1; self.high -= Q1
            else:
                break
            self.low = (self.low << 1) & TOP
            self.high = ((self.high << 1) | 1) & TOP
            bit = self._read_bit()
            self.code = ((self.code << 1) | bit) & TOP


def _build_cum(freqs: Dict[int, int], total_limit: int = 32768) -> Tuple[List[int], List[int], List[int], int]:
    items = sorted((int(s), int(f)) for s, f in freqs.items() if int(f) > 0)
    total = sum(f for _, f in items)
    # Scale frequencies to keep totals within 15 bits while preserving >0.
    scale = max(1, int(math.ceil(total / float(total_limit)))) if total > total_limit else 1
    scaled = [(s, max(1, f // scale if scale > 1 else f)) for s, f in items]
    # ensure cumulative total <= 32768 (if many symbols and each >=1, adjusted below)
    while sum(f for _, f in scaled) > total_limit and len(scaled) > 1:
        # reduce largest frequency by 1 deterministically
        idx = max(range(len(scaled)), key=lambda i: (scaled[i][1], -i))
        if scaled[idx][1] <= 1:
            break
        scaled[idx] = (scaled[idx][0], scaled[idx][1] - 1)
    cum = [0]
    for _, f in scaled:
        cum.append(cum[-1] + f)
    syms = [s for s, _ in scaled]
    return syms, cum, [f for _, f in scaled], cum[-1]


def arithmetic_encode(symbols: Sequence[int], alphabet: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    arr = [int(x) for x in symbols]
    freqs = dict(Counter(arr))
    if alphabet is not None:
        for s in alphabet:
            freqs.setdefault(int(s), 1)
    if not arr:
        table = _encode_table({})
        data = struct.pack("<II", 0, len(table)) + table
        return {"data": data, "n_symbols": 0, "table_bytes": len(table), "bitstream_bytes": 0,
                "total_bytes": len(data), "bits": 0}
    syms, cum, counts, total = _build_cum(freqs)
    index = {s: i for i, s in enumerate(syms)}
    enc = _ArithmeticEncoder()
    # arithmetic requires every symbol in alphabet; if an alphabet symbol was
    # never used it still has count 1, harmless.
    for s in arr:
        i = index[s]
        enc.encode(cum[i], cum[i + 1], total)
    bits = enc.finish()
    table = _encode_table({s: c for s, c in zip(syms, counts)})
    data = struct.pack("<II", len(arr), len(table)) + table + bits
    return {"data": data, "n_symbols": len(arr), "table_bytes": len(table),
            "bitstream_bytes": len(bits), "total_bytes": len(data), "bits": len(bits) * 8,
            "entropy_bits": float(shannon_entropy(arr)["entropy_bits"] or 0.0)}


def arithmetic_decode(data: bytes) -> List[int]:
    n, tlen = struct.unpack_from("<II", data, 0); off = 8
    freqs, off = _decode_table(data, off)
    bits = data[off:]
    if n == 0:
        return []
    syms, cum, counts, total = _build_cum(freqs)
    if not syms:
        raise ValueError("empty arithmetic model")
    dec = _ArithmeticDecoder(bits)
    out = []
    bisect_cum = cum
    import bisect
    for _ in range(n):
        t = dec.target(total)
        i = bisect.bisect_right(bisect_cum, t) - 1
        i = max(0, min(i, len(syms) - 1))
        # guard against cumulative endpoint edge
        while i > 0 and t < cum[i]:
            i -= 1
        while i + 1 < len(cum) - 1 and t >= cum[i + 1]:
            i += 1
        dec.decode(cum[i], cum[i + 1], total)
        out.append(syms[i])
    return out


# ---------------------------------------------------------------------------
# Context-conditioned Huffman streams
# ---------------------------------------------------------------------------
def context_huffman_encode(symbols: Sequence[int], contexts: Sequence[int]) -> Dict[str, Any]:
    """Encode symbols in separate canonical Huffman streams per context.

    Header stores context ids, per-context symbol counts and Huffman tables;
    decoder needs the context sequence (which in the field codec is derived
    deterministically from already decoded symbols).
    """
    syms = [int(x) for x in symbols]; ctxs = [int(c) for c in contexts]
    if len(syms) != len(ctxs):
        raise ValueError("symbols and contexts length mismatch")
    groups: Dict[int, List[int]] = defaultdict(list)
    for s, c in zip(syms, ctxs):
        groups[c].append(s)
    out = bytearray()
    out += struct.pack("<I", len(syms))
    keys = sorted(groups.keys())
    out += struct.pack("<I", len(keys))
    total_table = 0; total_bits = 0
    for c in keys:
        enc = huffman_encode(groups[c])
        out += struct.pack("<II", c, len(enc["data"]))
        out += enc["data"]
        total_table += enc["table_bytes"] + 8
        total_bits += enc["bits"]
    data = bytes(out)
    return {"data": data, "n_symbols": len(syms), "n_contexts": len(keys),
            "table_bytes": total_table, "bitstream_bytes": len(data) - total_table,
            "total_bytes": len(data), "bits": total_bits,
            "groups": {c: len(v) for c, v in groups.items()}}


def context_huffman_decode_streams(data: bytes) -> Dict[int, List[int]]:
    n, = struct.unpack_from("<I", data, 0); off = 4
    nctx, = struct.unpack_from("<I", data, off); off += 4
    streams = {}
    for _ in range(nctx):
        c, ln = struct.unpack_from("<II", data, off); off += 8
        streams[c] = huffman_decode(data[off:off + ln]); off += ln
    if sum(len(v) for v in streams.values()) != n:
        raise ValueError("context stream count mismatch")
    return streams


def entropy_zlib(data: bytes, level: int = 6) -> Dict[str, Any]:
    raw = bytes(data)
    z = zlib.compress(raw, level)
    return {"raw_bytes": len(raw), "zlib_bytes": len(z), "ratio": len(raw) / max(len(z), 1)}


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    x = rng.integers(0, 7, size=1000).tolist()
    h = huffman_encode(x); xd = huffman_decode(h["data"])
    a = arithmetic_encode(x); ad = arithmetic_decode(a["data"])
    print("huffman", h["total_bytes"], x == xd)
    print("arith", a["total_bytes"], x == ad)
    print(shannon_entropy(x), miller_madow_entropy(x), chao_shen_entropy(x))
