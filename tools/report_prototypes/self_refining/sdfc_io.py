"""Minimal, dependency-light SDFC reader used by the SRHP prototype.

Only what the prototype needs is decoded:
  * dense FP32 / FP16 field payload (evaluator type 1 / 2) from the FLDD section,
  * REFSURF reference surface samples (position + normal),
  * committed comparison.json baselines (for clearly-labelled external context).

The binary layout matches src/compression/Serialization.cpp (format 1.6).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

TAG_FIELD = 0x464C4444       # 'FLDD'
TAG_REFSURF = 0x52534643     # 'RSFC'


def _read_sections(path: Path):
    data = path.read_bytes()
    if data[:4] != b"SDFC":
        raise ValueError(f"{path}: not an SDFC file")
    format_version = struct.unpack_from("<I", data, 4)[0]
    section_count = struct.unpack_from("<I", data, 16)[0]
    sections = {}
    p = 20
    for _ in range(section_count):
        tag, ver, length = struct.unpack_from("<IIQ", data, p)
        payload = data[p + 16:p + 16 + length]
        sections[tag] = (ver, payload)
        p += 16 + length
    return data, format_version, sections


def read_dense_field(path: str | Path):
    """Decode evaluator type 1 (FP32) or 2 (FP16) dense field from FLDD."""
    path = Path(path)
    _, format_version, sections = _read_sections(path)
    if TAG_FIELD not in sections:
        raise ValueError(f"{path}: missing FLDD section")
    _, payload = sections[TAG_FIELD]
    alg, evaluator_type, grid_dim = struct.unpack_from("<IIi", payload, 0)
    grid_min = np.array(struct.unpack_from("<3f", payload, 12), dtype=np.float32)
    grid_max = np.array(struct.unpack_from("<3f", payload, 24), dtype=np.float32)
    # Header fields before the 16-word algorithm header: 100 bytes.
    alg_header_words = struct.unpack_from("<I", payload, 96)[0]
    assert alg_header_words == 16, f"unexpected algorithm header words: {alg_header_words}"
    data_offset = 100 + 4 * alg_header_words
    n = grid_dim ** 3
    if evaluator_type == 1:
        grid = np.frombuffer(payload, dtype="<f4", count=n, offset=data_offset).reshape(
            grid_dim, grid_dim, grid_dim).copy()
        storage = "fp32"
    elif evaluator_type == 2:
        grid = np.frombuffer(payload, dtype="<f2", count=n, offset=data_offset).reshape(
            grid_dim, grid_dim, grid_dim).astype(np.float32)
        storage = "fp16"
    else:
        raise ValueError(f"{path}: unsupported evaluator type {evaluator_type}")
    return {
        "grid": grid,
        "dim": grid_dim,
        "grid_min": grid_min,
        "grid_max": grid_max,
        "evaluator_type": evaluator_type,
        "storage": storage,
        "algorithm": alg,
        "format_version": format_version,
        "file_bytes": path.stat().st_size,
        "field_payload_bytes": len(payload),
    }


def read_refsurf(path: str | Path):
    """Decode REFSURF samples: count, then per sample pos(3),pad,normal(3),pad."""
    path = Path(path)
    _, _, sections = _read_sections(path)
    if TAG_REFSURF not in sections:
        return None
    _, payload = sections[TAG_REFSURF]
    count = struct.unpack_from("<I", payload, 0)[0]
    arr = np.frombuffer(payload, dtype="<f4", count=count * 8, offset=4).reshape(count, 8)
    return {
        "positions": arr[:, :3].astype(np.float32).copy(),
        "normals": arr[:, 4:7].astype(np.float32).copy(),
        "count": count,
    }


# Fields copied from the committed comparison artifact for contextual comparison only.
EXTERNAL_FIELDS = [
    "name", "coreBytes", "fileBytes", "storedFieldBytes", "runtimeFieldBytes",
    "gpuAssetBuffersBytes", "surfaceMean", "surfaceRms", "surfaceMax", "sdfRms",
    "sdfMax", "normalMeanDeg", "gradDev", "iou", "finestRayMs", "autoRayMs",
]


def load_external_baselines(path: str | Path):
    path = Path(path)
    raw = json.loads(path.read_text())
    rows = []
    for a in raw["algorithms"]:
        row = {k: a.get(k) for k in EXTERNAL_FIELDS}
        rows.append(row)
    return {
        "source": str(path.as_posix()),
        "gpu": raw.get("gpu"),
        "source_mesh": raw.get("source"),
        "algorithm_count": len(rows),
        "fields": EXTERNAL_FIELDS,
        "algorithms": rows,
        "disclaimer": (
            "External committed GPU benchmark values from assets/algorithms/comparison.json; "
            "their validation pipeline, renderer and metric definitions differ from this CPU "
            "NumPy prototype and are included for context only, not as numerically identical "
            "measurements."
        ),
    }
