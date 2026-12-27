"""CPSR bundle container format, hot-node bit packing and page directory I/O."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HEADER_BYTES = 512
DIR_ENTRY_BYTES = 80
PAGE_ALIGN = 256
PAGE_SIZE_ALIGN = 16

MAGIC = b"CPSR0001"

# Kernels
K_DENSE = 1
K_NARROWBAND = 2
K_WAVELET = 3
K_TRANSFORM = 4
K_TENSOR_TRAIN = 5
K_BC4 = 6
K_RECURSIVE = 7
K_ADAPTIVE = 8
K_NEURAL = 9

FAM_SAMPLED = 1
FAM_HIER = 2

FMT_DENSE_FP32 = 1
FMT_DENSE_FP16 = 2
FMT_NARROW_PAGE = 3
FMT_NARROW_PROXY = 4
FMT_WAVELET_LEVEL = 5
FMT_TRANSFORM_PAGE = 6
FMT_TT_PAGE = 7
FMT_BC4_PAGE = 8
FMT_TREE_PAGE = 9
FMT_PROGRAM_PAGE = 10
FMT_MISC = 11

HEADER_STRUCT_FMT = (
    "<8sIIIIIBBHii32sQQII"
    "3f3ffi3f3fIIi8ifI"
    "8I4f"
    "IIIIIIII"
    "QQQQQQQ"
    "III"
)
HEADER_STRUCT = struct.Struct(HEADER_STRUCT_FMT)
assert HEADER_STRUCT.size <= HEADER_BYTES, HEADER_STRUCT.size

DIR_STRUCT = struct.Struct("<12IHH4I6e")
assert DIR_STRUCT.size == DIR_ENTRY_BYTES


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def ref_pack(page_id: int, local_idx: int) -> int:
    if not (0 <= page_id < 4096 and 0 <= local_idx < 4096):
        raise ValueError(f"ref out of range page={page_id} local={local_idx}")
    return (page_id << 12) | local_idx


REF_NONE = 0xFFFFFF


def ref_unpack(ref: int) -> Tuple[int, int]:
    if ref == REF_NONE:
        return (-1, -1)
    return ((ref >> 12) & 0xFFF, ref & 0xFFF)


def pack_hot_node(ix: int, iy: int, iz: int, depth: int, max_lod: int, flags: int,
                  explanation: int, child_ref: int, parent_ref: int, payload_ref: int,
                  node_type: int) -> bytes:
    if not (0 <= ix < 1024 and 0 <= iy < 1024 and 0 <= iz < 1024):
        raise ValueError("coords out of 10-bit range")
    if not (0 <= depth < 16 and 0 <= max_lod < 8 and 0 <= flags < 64 and
            0 <= explanation < 64 and 0 <= node_type < 128):
        raise ValueError("hot node field out of packed range")
    v = (ix | (iy << 10) | (iz << 20))
    v |= depth << 30
    v |= max_lod << 34
    v |= flags << 37
    v |= explanation << 43
    v |= (child_ref & 0xFFFFFF) << 49
    v |= (parent_ref & 0xFFFFFF) << 73
    v |= (payload_ref & 0xFFFFFF) << 97
    v |= (node_type & 0x7F) << 121
    return struct.pack("<4I", v & 0xFFFFFFFF, (v >> 32) & 0xFFFFFFFF,
                       (v >> 64) & 0xFFFFFFFF, (v >> 96) & 0xFFFFFFFF)


def unpack_hot_node(b: bytes) -> Dict[str, int]:
    w0, w1, w2, w3 = struct.unpack("<4I", b)
    v = w0 | (w1 << 32) | (w2 << 64) | (w3 << 96)
    packed = v & ((1 << 30) - 1)
    return {
        "ix": packed & 1023, "iy": (packed >> 10) & 1023, "iz": (packed >> 20) & 1023,
        "depth": (v >> 30) & 0xF, "max_lod": (v >> 34) & 0x7,
        "flags": (v >> 37) & 0x3F, "explanation": (v >> 43) & 0x3F,
        "child_ref": (v >> 49) & 0xFFFFFF, "parent_ref": (v >> 73) & 0xFFFFFF,
        "payload_ref": (v >> 97) & 0xFFFFFF, "node_type": (v >> 121) & 0x7F,
    }


def pack_header(h: Dict[str, Any]) -> bytes:
    lod = list(h.get("lod_depth", [0] * 8))
    lod += [0] * (8 - len(lod))
    params = list(h.get("param_u32", [0] * 8)) + [0] * 8
    pf = list(h.get("param_f32", [0.0] * 4)) + [0.0] * 4
    root_min = list(h["root_min"]); root_max = list(h["root_max"])
    grid_min = list(h["grid_min"]); grid_max = list(h["grid_max"])
    b = HEADER_STRUCT.pack(
        MAGIC, 1, HEADER_BYTES, PAGE_ALIGN, DIR_ENTRY_BYTES, h["page_count"],
        h["family"], h["kernel"], h.get("flags", 0), h["alg_id"], h["eval_type"],
        bytes.fromhex(h["master_hash"]) if isinstance(h["master_hash"], str) else h["master_hash"],
        h["source_size"], h.get("total_bytes", 0), h.get("dir_offset", HEADER_BYTES),
        h.get("dir_bytes", 0),
        *root_min[:3], *root_max[:3], h["root_half"], h["grid_dim"],
        *grid_min[:3], *grid_max[:3], h["lod_count"], h["max_lods"], h["max_depth"],
        *lod[:8], h.get("blend_delta", 0.0), h.get("quant_bits", 0),
        *params[:8], *pf[:4],
        h.get("node_count", 0), h.get("descriptor_count", 0), h.get("instruction_count", 0),
        h.get("payload_words", 0), h.get("error_bound_count", 0), h.get("cold_words", 0),
        h.get("batch_count", 1), h.get("transfer_count", 1),
        h.get("node_bytes", 0), h.get("descriptor_bytes", 0), h.get("instruction_bytes", 0),
        h.get("payload_bytes", 0), h.get("error_bound_bytes", 0), h.get("cold_bytes", 0),
        h.get("padding_bytes", 0), h.get("expr_defs", 0), h.get("expr_insts", 0), h.get("expr_ops", 0),
    )
    if len(b) > HEADER_BYTES:
        raise ValueError("header too large")
    return b + b"\x00" * (HEADER_BYTES - len(b))


def unpack_header(b: bytes) -> Dict[str, Any]:
    vals = HEADER_STRUCT.unpack_from(b, 0)
    it = iter(vals)
    d = {}
    d["magic"] = next(it)
    d["version"] = next(it)
    d["header_bytes"] = next(it)
    d["page_align"] = next(it)
    d["dir_entry_bytes"] = next(it)
    d["page_count"] = next(it)
    d["family"] = next(it)
    d["kernel"] = next(it)
    d["flags"] = next(it)
    d["alg_id"] = next(it)
    d["eval_type"] = next(it)
    d["master_hash"] = next(it).hex()
    d["source_size"] = next(it)
    d["total_bytes"] = next(it)
    d["dir_offset"] = next(it)
    d["dir_bytes"] = next(it)
    d["root_min"] = tuple(next(it) for _ in range(3))
    d["root_max"] = tuple(next(it) for _ in range(3))
    d["root_half"] = next(it)
    d["grid_dim"] = next(it)
    d["grid_min"] = tuple(next(it) for _ in range(3))
    d["grid_max"] = tuple(next(it) for _ in range(3))
    d["lod_count"] = next(it)
    d["max_lods"] = next(it)
    d["max_depth"] = next(it)
    d["lod_depth"] = [next(it) for _ in range(8)]
    d["blend_delta"] = next(it)
    d["quant_bits"] = next(it)
    d["param_u32"] = [next(it) for _ in range(8)]
    d["param_f32"] = [next(it) for _ in range(4)]
    d["node_count"] = next(it)
    d["descriptor_count"] = next(it)
    d["instruction_count"] = next(it)
    d["payload_words"] = next(it)
    d["error_bound_count"] = next(it)
    d["cold_words"] = next(it)
    d["batch_count"] = next(it)
    d["transfer_count"] = next(it)
    d["node_bytes"] = next(it)
    d["descriptor_bytes"] = next(it)
    d["instruction_bytes"] = next(it)
    d["payload_bytes"] = next(it)
    d["error_bound_bytes"] = next(it)
    d["cold_bytes"] = next(it)
    d["padding_bytes"] = next(it)
    d["expr_defs"] = next(it)
    d["expr_insts"] = next(it)
    d["expr_ops"] = next(it)
    return d


def pack_dir_entry(e: Dict[str, Any]) -> bytes:
    bbox = list(e.get("bbox", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
    bbox = bbox[:6] + [0.0] * max(0, 6 - len(bbox))
    return DIR_STRUCT.pack(
        e["page_id"], e["format_flags"], e["file_offset"], e["logical_size"],
        e["padded_size"], e["node_offset"], e["desc_offset"], e["payload_offset"],
        e["cold_offset"], e["err_offset"], e["node_count"], e["desc_count"],
        e["desc_stride_words"], e.get("flags2", 0), e["payload_words"], e["cold_words"],
        e.get("extra0", 0), e.get("extra1", 0), *bbox[:6])


def unpack_dir_entry(b: bytes) -> Dict[str, Any]:
    v = DIR_STRUCT.unpack_from(b, 0)
    keys = ["page_id", "format_flags", "file_offset", "logical_size", "padded_size",
            "node_offset", "desc_offset", "payload_offset", "cold_offset", "err_offset",
            "node_count", "desc_count", "desc_stride_words", "flags2", "payload_words",
            "cold_words", "extra0", "extra1"]
    d = {k: v[i] for i, k in enumerate(keys)}
    d["bbox"] = tuple(float(x) for x in v[18:24])
    d["format"] = d["format_flags"] & 0xFFFF
    d["page_flags"] = (d["format_flags"] >> 16) & 0xFFFF
    return d


@dataclass
class CpsrPage:
    entry: Dict[str, Any]
    data: bytes

    @property
    def page_id(self) -> int:
        return self.entry["page_id"]

    @property
    def format(self) -> int:
        return self.entry["format"]

    def words(self, offset: int = 0, count: Optional[int] = None) -> List[int]:
        if count is None:
            import struct as _s
            n = (len(self.data) - offset) // 4
            return list(_s.unpack_from("<%dI" % n, self.data, offset))
        import struct as _s
        return list(_s.unpack_from("<%dI" % count, self.data, offset))

    def payload_slice(self) -> bytes:
        e = self.entry
        off = e["payload_offset"]
        n = e["payload_words"] * 4
        return self.data[off:off + n]

    def payload_words(self) -> List[int]:
        import struct as _s
        e = self.entry
        off = e["payload_offset"]
        n = e["payload_words"]
        return list(_s.unpack_from("<%dI" % n, self.data, off))


@dataclass
class CpsrBundle:
    raw: bytes
    header: Dict[str, Any]
    directory: List[Dict[str, Any]]
    pages: Dict[int, CpsrPage]
    cold: bytes

    def page(self, page_id: int) -> CpsrPage:
        return self.pages[page_id]

    def pages_of_format(self, fmt: int) -> List[CpsrPage]:
        return [p for p in (self.pages[e["page_id"]] for e in self.directory) if p.format == fmt]


def serialize_bundle(header: Dict[str, Any], page_specs: List[Dict[str, Any]],
                     cold_chunks: Optional[Dict[int, bytes]] = None) -> Tuple[bytes, Dict[str, Any]]:
    """Serialize pages into a CPSR bundle.

    page_specs entries provide: page_id, format, logical_data (bytes), section offsets/counts,
    payload_words, desc_stride_words, extra0/extra1, bbox, optional cold_bytes.
    """
    dir_offset = HEADER_BYTES
    page_specs = sorted(page_specs, key=lambda p: p["page_id"])
    n_pages = len(page_specs)
    dir_bytes = n_pages * DIR_ENTRY_BYTES
    pages_start = align_up(dir_offset + dir_bytes, PAGE_ALIGN)

    cold_blob = bytearray()
    offsets = []
    cur = pages_start
    for p in page_specs:
        data = p["logical_data"]
        padded = align_up(len(data), PAGE_ALIGN)
        offsets.append((cur, len(data), padded))
        cur += padded
    # Cold sidecar: each page's cold slice aligned to 4 bytes.
    cold_offsets = {}
    for p in page_specs:
        cb = p.get("cold_bytes", b"")
        if cb:
            while len(cold_blob) % 4:
                cold_blob.append(0)
            cold_offsets[p["page_id"]] = len(cold_blob)
            cold_blob.extend(cb)
    while len(cold_blob) % 4:
        cold_blob.append(0)
    cold_logical_bytes = len(cold_blob)
    cold_offset = align_up(cur, PAGE_ALIGN)
    total_bytes = align_up(cold_offset + cold_logical_bytes, PAGE_ALIGN)

    entries = []
    body = bytearray(total_bytes)
    for p, (fo, logical, padded) in zip(page_specs, offsets):
        e = {
            "page_id": p["page_id"],
            "format_flags": (p["format"] & 0xFFFF) | ((p.get("page_flags", 0) & 0xFFFF) << 16),
            "file_offset": fo, "logical_size": logical, "padded_size": padded,
            "node_offset": p.get("node_offset", 0),
            "desc_offset": p.get("desc_offset", 0),
            "payload_offset": p.get("payload_offset", 0),
            "cold_offset": cold_offsets.get(p["page_id"], 0),
            "err_offset": p.get("err_offset", 0),
            "node_count": p.get("node_count", 0),
            "desc_count": p.get("desc_count", 0),
            "desc_stride_words": p.get("desc_stride_words", 0),
            "flags2": p.get("flags2", 0),
            "payload_words": p.get("payload_words", 0),
            "cold_words": len(p.get("cold_bytes", b"")) // 4,
            "extra0": p.get("extra0", 0),
            "extra1": p.get("extra1", 0),
            "bbox": p.get("bbox", (0, 0, 0, 0, 0, 0)),
        }
        entries.append(e)
        body[fo:fo + logical] = p["logical_data"]

    dir_bytes_out = b"".join(pack_dir_entry(e) for e in entries)
    body[dir_offset:dir_offset + dir_bytes] = dir_bytes_out
    if cold_blob:
        body[cold_offset:cold_offset + len(cold_blob)] = cold_blob

    # Section accounting from specs supplied by compiler.
    node_bytes = sum(s.get("node_bytes", 0) for s in page_specs)
    desc_bytes = sum(s.get("descriptor_bytes", 0) for s in page_specs)
    instr_bytes = sum(s.get("instruction_bytes", 0) for s in page_specs)
    payload_bytes = sum(s.get("payload_bytes", 0) for s in page_specs)
    err_bytes = sum(s.get("error_bytes", 0) for s in page_specs)
    cold_bytes_total = cold_logical_bytes
    raw_content = node_bytes + desc_bytes + instr_bytes + payload_bytes + err_bytes + cold_bytes_total
    padding_bytes = total_bytes - HEADER_BYTES - dir_bytes - raw_content

    h = dict(header)
    h["page_count"] = n_pages
    h["dir_offset"] = dir_offset
    h["dir_bytes"] = dir_bytes
    h["total_bytes"] = total_bytes
    h["cold_bytes"] = cold_bytes_total
    h["node_bytes"] = node_bytes
    h["descriptor_bytes"] = desc_bytes
    h["instruction_bytes"] = instr_bytes
    h["payload_bytes"] = payload_bytes
    h["error_bound_bytes"] = err_bytes
    h["padding_bytes"] = padding_bytes
    h["payload_words"] = sum(s.get("payload_words", 0) for s in page_specs)
    h["node_count"] = sum(s.get("node_count", 0) for s in page_specs)
    h["descriptor_count"] = sum(s.get("desc_count", 0) for s in page_specs)
    h["instruction_count"] = sum(s.get("instruction_total", 0) for s in page_specs)
    h["error_bound_count"] = sum(s.get("error_count", 0) for s in page_specs)
    h["cold_words"] = cold_bytes_total // 4
    hdr_bytes = pack_header(h)
    body[:HEADER_BYTES] = hdr_bytes

    stats = {
        "total_bytes": total_bytes,
        "header_bytes": HEADER_BYTES,
        "directory_bytes": dir_bytes,
        "page_count": n_pages,
        "node_bytes": node_bytes,
        "descriptor_bytes": desc_bytes,
        "instruction_bytes": instr_bytes,
        "payload_bytes": payload_bytes,
        "error_bound_bytes": err_bytes,
        "cold_bytes": cold_bytes_total,
        "padding_bytes": padding_bytes,
        "node_count": h["node_count"],
        "descriptor_count": h["descriptor_count"],
        "instruction_count": h["instruction_count"],
        "payload_words": h["payload_words"],
        "cold_words": h["cold_words"],
        "error_bound_count": h["error_bound_count"],
    }
    return bytes(body), stats


def unpack_bundle(raw: bytes) -> CpsrBundle:
    h = unpack_header(raw)
    if h["magic"] != MAGIC:
        raise ValueError("bad CPSR magic")
    if h["header_bytes"] != HEADER_BYTES:
        raise ValueError("unexpected header bytes")
    dir_offset = h["dir_offset"]
    dir_bytes = h["dir_bytes"]
    entries = []
    for i in range(h["page_count"]):
        e = unpack_dir_entry(raw[dir_offset + i * DIR_ENTRY_BYTES:
                                 dir_offset + (i + 1) * DIR_ENTRY_BYTES])
        entries.append(e)
    pages = {}
    for e in entries:
        fo = e["file_offset"]
        if fo % PAGE_ALIGN != 0:
            raise ValueError("page not aligned")
        logical = e["logical_size"]
        pages[e["page_id"]] = CpsrPage(e, raw[fo:fo + logical])
    if entries:
        pages_end = max(e["file_offset"] + e["padded_size"] for e in entries)
    else:
        pages_end = align_up(dir_offset + dir_bytes, PAGE_ALIGN)
    cold_start = align_up(pages_end, PAGE_ALIGN)
    cold_len = h["cold_bytes"]
    cold = raw[cold_start:cold_start + cold_len] if cold_len else b""
    return CpsrBundle(raw, h, entries, pages, cold)
