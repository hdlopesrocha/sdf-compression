#!/usr/bin/env python3
"""Hybrid representation prototype: global implicit base plus local adaptive
Taylor/Hermite residual field, with complete serialized size accounting.
"""
from __future__ import annotations

import copy
import hashlib
import struct
import time
import zlib
from typing import Any, Dict, Optional, Tuple

import numpy as np

from base import BaseModel, DOMAIN_HALF, unpack_payload
from implicit_models import CompactRBFModel, SpectralFourierModel, PolynomialImplicitModel
from local_models import LocalHermiteModel

HYBRID_MAGIC = b"UGRH"


class HybridModel(BaseModel):
    family = "hybrid"
    variant = "global_base_plus_local_residual"
    capabilities = {
        "field_query": True, "surface_query": False, "gradient": True,
        "bounds": True, "exact_sdf": False, "topology": True,
        "semantics": "global smooth implicit base field + piecewise local Taylor/Hermite residual; approximate combined field, not a certified distance bound",
    }

    @classmethod
    def fit(cls, shape_name: str, split: Dict[str, Any], base_kind: str = "rbf",
            base_config: Optional[Dict[str, Any]] = None, residual_depth: int = 1,
            residual_degree: int = 3) -> "HybridModel":
        t0 = time.perf_counter()
        base_config = dict(base_config or {})
        m = cls(shape_name, {"base_kind": base_kind, "base_config": base_config,
                             "residual_depth": int(residual_depth),
                             "residual_degree": int(residual_degree)})
        if base_kind == "rbf":
            base = CompactRBFModel.fit(shape_name, split,
                                       n_centers=int(base_config.get("n_centers", 32)),
                                       support=float(base_config.get("support", 1.0)))
        elif base_kind == "spectral":
            base = SpectralFourierModel.fit(shape_name, split,
                                            max_freq=int(base_config.get("max_freq", 1)))
        elif base_kind == "polynomial":
            base = PolynomialImplicitModel.fit(shape_name, split,
                                               degree=int(base_config.get("degree", 4)))
        else:
            raise ValueError(f"unknown hybrid base {base_kind}")
        fn = split["_fn"]
        def res_fn(P):
            P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
            return np.asarray(fn(P), dtype=np.float64) - base.field(P)
        split_res = dict(split)
        split_res["_fn"] = res_fn
        residual = LocalHermiteModel.fit(shape_name, split_res, depth=int(residual_depth),
                                         degree=int(residual_degree))
        m.base = base; m.residual = residual
        m.meta = {"base_family": base.family, "base_variant": base.variant,
                  "base_config": base.config, "residual_family": residual.family,
                  "residual_config": residual.config,
                  "base_parameter_count": base.parameter_count(),
                  "residual_parameter_count": residual.parameter_count(),
                  "serialization": "UGRH container: base UGR1 payload + residual UGR1 payload + header; zlib over complete container"}
        m.fit_time_sec = time.perf_counter() - t0
        return m

    def field(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        return self.base.field(P) + self.residual.field(P)

    def gradient(self, P: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        from base import fd_gradient
        return fd_gradient(self.field, P, eps=eps)

    def parameter_count(self) -> int:
        return int(self.base.parameter_count() + self.residual.parameter_count())

    def ops_estimate(self) -> Dict[str, Any]:
        b = self.base.ops_estimate(); r = self.residual.ops_estimate()
        fb = b.get("estimated_flops_per_eval") or 0
        fr = r.get("estimated_flops_per_eval") or 0
        return {"formula": "base field evaluation + residual local polynomial evaluation",
                "estimated_flops_per_eval": fb + fr,
                "base_flops": fb, "residual_flops": fr}

    def _container(self) -> Tuple[bytes, bytes]:
        bmeta, barrays, bdtypes = self.base.payload()
        rmeta, rarrays, rdtypes = self.residual.payload()
        from base import pack_payload
        braw = pack_payload(bmeta, barrays, bdtypes)
        rraw = pack_payload(rmeta, rarrays, rdtypes)
        header = {"hybrid_meta": self.meta, "base_bytes": len(braw), "residual_bytes": len(rraw),
                  "container": "UGRH-v1"}
        import json
        hb = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
        raw = HYBRID_MAGIC + struct.pack("<I", len(hb)) + hb + braw + rraw
        return raw, zlib.compress(raw, 6)

    def serialize(self) -> Dict[str, Any]:
        raw, zb = self._container()
        from base import pack_payload
        _, barrays, _ = self.base.payload()
        return {"raw": raw, "zlib": zb, "raw_bytes": len(raw), "zlib_bytes": len(zb),
                "header_bytes": len(raw) - len(self.base.serialize()["raw"]) - len(self.residual.serialize()["raw"]),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "parameter_count": self.parameter_count(), "precision": f"base:{self.base.precision}/residual:{self.residual.precision}"}

    def with_precision(self, mode: str = "fp32") -> "HybridModel":
        m = copy.deepcopy(self)
        m.base = self.base.with_precision(mode)
        m.residual = self.residual.with_precision(mode)
        m.precision = mode
        return m

    @classmethod
    def from_bytes(cls, raw: bytes) -> "HybridModel":
        import json
        if not raw.startswith(HYBRID_MAGIC):
            raise ValueError("bad UGRH magic")
        off = len(HYBRID_MAGIC)
        hlen = struct.unpack_from("<I", raw, off)[0]; off += 4
        header = json.loads(raw[off:off + hlen].decode("utf-8"))
        off += hlen
        nb = int(header["base_bytes"]); nr = int(header["residual_bytes"])
        braw = raw[off:off + nb]; rraw = raw[off + nb:off + nb + nr]
        if len(braw) != nb or len(rraw) != nr:
            raise ValueError("truncated UGRH payload")
        from base import unpack_payload
        bmeta, _ = unpack_payload(braw)
        f = bmeta["family"]
        if f == "compact_rbf":
            base = CompactRBFModel.from_bytes(braw)
        elif f == "fourier_spectral":
            base = SpectralFourierModel.from_bytes(braw)
        elif f == "polynomial_implicit":
            base = PolynomialImplicitModel.from_bytes(braw)
        else:
            raise ValueError(f"unsupported hybrid base family {f}")
        m = cls(base.shape_name, {"base_kind": f, "base_config": base.config})
        m.base = base
        m.residual = LocalHermiteModel.from_bytes(rraw)
        m.meta = header.get("hybrid_meta", {})
        m.precision = f"base:{base.precision}/residual:{m.residual.precision}"
        m.fit_time_sec = 0.0
        return m
