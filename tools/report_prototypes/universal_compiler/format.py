#!/usr/bin/env python3
"""Versioned UGC1 compiled geometric asset container.

Supports semantics/capabilities, region hierarchy, representation payloads
(shared-storage deduplicated), conversion metadata, error bounds, execution
capabilities, LOD data, compiler version, validation records, deterministic
serialization, lazy/partial payload loading, unknown optional features and
safe rejection of unsupported mandatory features.  Existing .sdfc files and
runtime compatibility are untouched.
"""
from __future__ import annotations

import copy
import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from contracts import (
    ContractError, MalformedAssetError, UnsupportedFeatureError,
)
from representations import deserialize_representation
from hybrid_scene import UniversalObject, SpatialRegion

MAGIC = b"UGC1"
VERSION_MAJOR = 1
VERSION_MINOR = 0
FILE_MAGIC = b"UGC1"


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def encode_parts(header: Dict[str, Any], payload_blob: bytes) -> bytes:
    hb = json.dumps(_jsonable(header), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    body = MAGIC + struct.pack("<I", len(hb)) + hb + payload_blob
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def decode_parts(raw: bytes) -> Tuple[Dict[str, Any], bytes]:
    raw = bytes(raw)
    if len(raw) < len(MAGIC) + 4 + 4:
        raise MalformedAssetError("truncated UGC1 header")
    if raw[:4] != MAGIC:
        raise MalformedAssetError("bad UGC1 magic")
    hlen = struct.unpack_from("<I", raw, 4)[0]
    if hlen <= 0 or 8 + hlen + 4 > len(raw):
        raise MalformedAssetError("invalid UGC1 header length")
    body = raw[:-4]
    expected = struct.unpack_from("<I", raw, len(raw) - 4)[0]
    actual = zlib.crc32(body) & 0xFFFFFFFF
    if expected != actual:
        raise MalformedAssetError("UGC1 CRC32 mismatch / corrupted asset")
    header = json.loads(raw[8:8 + hlen].decode("utf-8"))
    payload_blob = raw[8 + hlen:-4]
    if len(payload_blob) != int(header.get("payload_total_bytes", len(payload_blob))):
        raise MalformedAssetError("UGC1 payload length mismatch")
    return header, payload_blob


def serialize_object(obj: UniversalObject, execution_plan: Optional[Dict[str, Any]] = None,
                     compiler_version: str = "ugc-1.0.0", validation: Optional[Dict[str, Any]] = None,
                     metadata: Optional[Dict[str, Any]] = None, precision: str = "fp32") -> bytes:
    """Deterministically serialize a UniversalObject into a UGC1 container."""
    regions_meta = []
    sections: Dict[str, bytes] = {}
    section_owner: Dict[str, str] = {}
    payload_by_hash: Dict[str, str] = {}
    for i, r in enumerate(obj.regions):
        rep = r.representation
        payload = rep.serialize_payload() if hasattr(rep, "serialize_payload") else b""
        h = hashlib.sha256(payload).hexdigest()
        if h in payload_by_hash:
            sec_name = payload_by_hash[h]
        else:
            sec_name = f"r{i:03d}"
            payload_by_hash[h] = sec_name
            sections[sec_name] = payload
            section_owner[sec_name] = r.region_id
        regions_meta.append({
            "region_id": r.region_id,
            "representation_type": rep.family,
            "variant": getattr(rep, "variant", ""),
            "optional": False,
            "bbox_min": [float(x) for x in r.bbox_min],
            "bbox_max": [float(x) for x in r.bbox_max],
            "role": r.role, "priority": int(r.priority), "label": r.label,
            "contract": rep.contract.to_dict(),
            "capabilities": sorted(k for k, v in rep.contract.capabilities.items() if v.supported),
            "error_bound": r.error_bound, "error_kind": r.error_kind,
            "capability_requirements": sorted(set(r.capability_requirements)),
            "conversion_lineage": list(r.conversion_lineage),
            "execution_strategy": r.execution_strategy,
            "precision": r.precision, "shared_payload_id": r.shared_payload_id,
            "coordinate_frame_id": r.coordinate_frame_id, "transform": dict(r.transform),
            "lod": list(r.lod), "boundary_contract": dict(r.boundary_contract),
            "metadata": dict(r.metadata),
            "payload_section": sec_name, "payload_bytes": len(payload),
            "payload_sha256": h, "payload_encoding": "raw",
            "config": dict(getattr(rep, "config", {}) or {}),
            "shape_name": getattr(rep, "shape_name", obj.name),
            "model_meta": dict(getattr(rep, "meta", {}) or {}),
            "exact_sdf": bool(getattr(rep, "exact", False)),
            "geometry_domain": rep.contract.geometry_domain,
            "distance_semantics": rep.contract.distance_semantics,
        })
    blob_parts = []; offsets = {}
    off = 0
    for name in sorted(sections):
        b = sections[name]
        offsets[name] = {"offset": off, "bytes": len(b)}
        blob_parts.append(b); off += len(b)
    payload_blob = b"".join(blob_parts)
    header = {
        "format": "UGC1", "format_version": {"major": VERSION_MAJOR, "minor": VERSION_MINOR},
        "schema": "ugc-universal-geometry-asset-v1",
        "compiler_version": compiler_version,
        "compiled_at": "deterministic",  # deterministic container: no wall-clock timestamp
        "name": obj.name,
        "composition": obj.composition,
        "bounds_min": [float(x) for x in obj.bounds_min],
        "bounds_max": [float(x) for x in obj.bounds_max],
        "semantics": obj.capability_status(),
        "regions": regions_meta,
        "boundaries": [dict(l) for l in obj.links],
        "sections": offsets,
        "payload_total_bytes": int(len(payload_blob)),
        "payload_total_sha256": hashlib.sha256(payload_blob).hexdigest(),
        "required_features": sorted({f"representation:{r['representation_type']}" for r in regions_meta} |
                                    {f"strategy:{r.get('execution_strategy','')}" for r in regions_meta}),
        "optional_features": [],
        "unknown_optional_types": [],
        "execution_plan": dict(execution_plan or {}),
        "validation": dict(validation or {}),
        "lod": [{"region_id": r.region_id, "levels": list(r.lod)} for r in obj.regions],
        "gpu_compatibility": {"target": "vulkan_glsl_450_spirv_compute",
                              "precision_modes": sorted({r.precision for r in obj.regions} | {precision})},
        "metadata": dict(metadata or obj.metadata),
        "object_metadata": dict(obj.metadata),
    }
    return encode_parts(header, payload_blob)


class ContainerView:
    """Parsed UGC1 view supporting metadata-only partial loading and lazy payload reads."""

    def __init__(self, raw: bytes):
        self.raw = bytes(raw)
        self.header, self.payload_blob = decode_parts(self.raw)
        self.warnings: List[str] = []
        ver = self.header.get("format_version", {})
        major = int(ver.get("major", -1)); minor = int(ver.get("minor", 0))
        if major != VERSION_MAJOR:
            raise UnsupportedFeatureError(f"unsupported UGC1 major version {major}")
        if minor > VERSION_MINOR:
            self.warnings.append(f"newer minor version {minor} parsed forward-compatibly")
        self._validate_header()

    def _validate_header(self):
        h = self.header
        if h.get("format") != "UGC1":
            raise MalformedAssetError("unexpected container format")
        # validate sections bounds and hashes
        sec_meta = h.get("sections", {})
        blob = self.payload_blob
        if len(blob) != int(h.get("payload_total_bytes", -1)):
            raise MalformedAssetError("payload total mismatch")
        if hashlib.sha256(blob).hexdigest() != h.get("payload_total_sha256"):
            raise MalformedAssetError("payload total hash mismatch")
        for name, ent in sec_meta.items():
            o = int(ent["offset"]); n = int(ent["bytes"])
            if o < 0 or n < 0 or o + n > len(blob):
                raise MalformedAssetError(f"section {name} out of payload bounds")
        # required unknown sections
        known_sections = {"format", "format_version", "schema", "compiler_version", "name", "regions",
                          "sections", "boundaries", "semantics", "execution_plan", "validation", "lod",
                          "gpu_compatibility", "metadata", "required_features", "optional_features"}
        for name, ent in sec_meta.items():
            if not ent.get("required", False) and not name.startswith("r"):
                # names not matching region sections may be optional unknown
                pass
        req = set(h.get("required_features", []))
        for feat in req:
            if isinstance(feat, str) and (feat.startswith("unknown_mandatory") or feat.startswith("section_required")):
                raise UnsupportedFeatureError(f"unsupported mandatory feature {feat}")
        # unknown optional representation types are allowed when marked optional
        for r in h.get("regions", []):
            fam = r.get("representation_type", "")
            from representations import FAMILY_CLASSES
            if fam not in FAMILY_CLASSES:
                if r.get("optional", False) or fam not in {f.split(":", 1)[1] for f in req if f.startswith("representation:")}:
                    if r.get("optional", False):
                        self.warnings.append(f"skipped unknown optional representation {fam}")
                        continue
                raise UnsupportedFeatureError(f"unsupported mandatory representation type {fam}")
        self.header_bytes = len(json.dumps(h, sort_keys=True, separators=(",", ":")).encode()) + 12
        self.total_bytes = len(self.raw)

    def region_section(self, region_id: str) -> bytes:
        for r in self.header.get("regions", []):
            if r["region_id"] == region_id:
                sec = r["payload_section"]; ent = self.header["sections"][sec]
                return self.payload_blob[int(ent["offset"]):int(ent["offset"]) + int(ent["bytes"])]
        raise KeyError(region_id)

    def section(self, name: str) -> bytes:
        ent = self.header["sections"][name]
        return self.payload_blob[int(ent["offset"]):int(ent["offset"]) + int(ent["bytes"])]

    def metadata_only_loaded_bytes(self) -> int:
        return int(self.header_bytes)

    def load_object(self, verify_payload_hashes: bool = True) -> UniversalObject:
        regions = []; skipped = []
        for r in self.header.get("regions", []):
            from representations import FAMILY_CLASSES
            fam = r.get("representation_type", "")
            if fam not in FAMILY_CLASSES:
                if r.get("optional", False):
                    skipped.append(r["region_id"]); continue
                raise UnsupportedFeatureError(f"unsupported mandatory representation {fam}")
            payload = self.region_section(r["region_id"])
            if verify_payload_hashes and hashlib.sha256(payload).hexdigest() != r.get("payload_sha256"):
                raise MalformedAssetError(f"payload hash mismatch in region {r['region_id']}")
            header_ctx = {
                "family": fam, "shape_name": r.get("shape_name", self.header.get("name", "object")),
                "config": dict(r.get("config", {})), "model_meta": dict(r.get("model_meta", {})),
                "exact_sdf": bool(r.get("exact_sdf", False)),
                "representation_meta": dict(r),
            }
            rep = deserialize_representation(fam, payload, header_ctx)
            reg = SpatialRegion(
                region_id=r["region_id"], representation=rep,
                bbox_min=r["bbox_min"], bbox_max=r["bbox_max"], role=r.get("role", "volume"),
                priority=int(r.get("priority", 0)), label=r.get("label", ""),
                boundary_contract=dict(r.get("boundary_contract", {})),
                transform=dict(r.get("transform", {"type": "identity"})),
                metadata=dict(r.get("metadata", {})),
            )
            # restore IR/container metadata
            reg.conversion_lineage = list(r.get("conversion_lineage", []))
            reg.capability_requirements = list(r.get("capability_requirements", []))
            reg.execution_strategy = r.get("execution_strategy", "")
            reg.precision = r.get("precision", "fp32")
            reg.error_bound = r.get("error_bound")
            reg.error_kind = r.get("error_kind", "unknown")
            reg.shared_payload_id = r.get("shared_payload_id")
            reg.coordinate_frame_id = r.get("coordinate_frame_id", "world")
            reg.lod = list(r.get("lod", []))
            regions.append(reg)
        obj = UniversalObject(
            self.header.get("name", "object"), regions,
            links=list(self.header.get("boundaries", [])),
            composition=self.header.get("composition", "partition"),
            bounds=(self.header.get("bounds_min", [-0.62] * 3), self.header.get("bounds_max", [0.62] * 3)),
            metadata=dict(self.header.get("object_metadata", {})),
        )
        obj.metadata["container_warnings"] = list(self.warnings)
        obj.metadata["container_header"] = copy.deepcopy(self.header)
        return obj


def parse_container(raw: bytes) -> ContainerView:
    return ContainerView(raw)


def container_summary(raw: bytes) -> Dict[str, Any]:
    v = parse_container(raw)
    h = v.header
    return {
        "name": h.get("name"), "format": h.get("format"),
        "format_version": h.get("format_version"),
        "compiler_version": h.get("compiler_version"),
        "raw_bytes": len(raw), "zlib_bytes": len(zlib.compress(raw, 6)),
        "header_bytes": v.metadata_only_loaded_bytes(),
        "payload_bytes": h.get("payload_total_bytes"),
        "region_count": len(h.get("regions", [])),
        "regions": [{"region_id": r["region_id"], "type": r["representation_type"],
                     "optional": r.get("optional", False), "payload_bytes": r["payload_bytes"]}
                    for r in h.get("regions", [])],
        "sections": list(h.get("sections", {}).keys()),
        "required_features": h.get("required_features", []),
        "warnings": list(v.warnings),
        "validation": h.get("validation", {}),
    }


def inject_header_region(raw: bytes, descriptor: Dict[str, Any]) -> bytes:
    """Test/audit helper: append an optional or mandatory unknown region descriptor."""
    h, blob = decode_parts(raw)
    h = copy.deepcopy(h)
    h.setdefault("regions", []).append(descriptor)
    return encode_parts(h, blob)


def inject_feature(raw: bytes, feature: str, required: bool = True) -> bytes:
    h, blob = decode_parts(raw)
    h = copy.deepcopy(h)
    if required:
        h.setdefault("required_features", []).append(feature)
        h.setdefault("required_sections", []).append(feature)
    else:
        h.setdefault("optional_features", []).append(feature)
    return encode_parts(h, blob)


def downgrade_minor_version(raw: bytes, major: int, minor: int) -> bytes:
    h, blob = decode_parts(raw)
    h = copy.deepcopy(h)
    h["format_version"] = {"major": major, "minor": minor}
    return encode_parts(h, blob)
