#!/usr/bin/env python3
"""Typed representation contracts and result structures for the universal
geometry compiler / interoperability prototype.

No generic evaluate() silently equates unrelated quantities: every public
query has a typed result whose quantity/semantics/guarantee/error fields are
explicit, and unsupported capabilities raise CapabilityError.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


class ContractError(Exception):
    pass


class CapabilityError(ContractError):
    def __init__(self, family: str, capability: str, message: str = ""):
        self.family = family
        self.capability = capability
        super().__init__(message or f"representation {family!r} does not support capability {capability!r}")


class UnsupportedFeatureError(ContractError):
    pass


class MalformedAssetError(ContractError):
    pass


CAPABILITIES: Tuple[str, ...] = (
    "field_eval", "signed_distance_eval", "implicit_function_eval",
    "gradient_eval", "normal_eval", "surface_query", "surface_intersection",
    "ray_intersection", "ray_interval", "bounding_volume",
    "inside_outside", "curvature_eval", "error_estimate", "local_refinement",
    "lod_generation", "serialization",
)

# Semantics distinguish representations mathematically.
DISTANCE_EXACT_SDF = "exact_signed_distance"
DISTANCE_APPROX_SDF = "approximate_signed_distance"
DISTANCE_IMPLICIT = "implicit_zero_set"
DISTANCE_STRUCTURAL = "structural_csg_field"
DISTANCE_OCCUPANCY = "sparse_occupancy_field"
DISTANCE_SURFACE = "parametric_surface_only"
DISTANCE_MESH = "triangle_surface_only"
DISTANCE_HYBRID = "hybrid_residual_field"

GUARANTEE_EXACT = "exact"
GUARANTEE_CONSERVATIVE = "conservative"
GUARANTEE_EMPIRICAL = "empirical"
GUARANTEE_APPROXIMATE = "approximate"
GUARANTEE_SURFACE_ONLY = "surface_only"
GUARANTEE_UNKNOWN = "unknown"


@dataclass(frozen=True)
class CapabilitySpec:
    supported: bool
    quantity: str
    guarantee: str
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RepresentationContract:
    representation_id: str
    family: str
    version: str = "1.0"
    geometry_domain: str = "volume"  # volume / surface / occupancy / mixed
    distance_semantics: str = DISTANCE_IMPLICIT
    capabilities: Dict[str, CapabilitySpec] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)
    boundary_requirements: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def supports(self, cap: str) -> bool:
        c = self.capabilities.get(cap)
        return bool(c is not None and c.supported)

    def require(self, cap: str) -> CapabilitySpec:
        c = self.capabilities.get(cap)
        if c is None or not c.supported:
            raise CapabilityError(self.family, cap)
        return c

    def guarantee_of(self, cap: str) -> Optional[str]:
        c = self.capabilities.get(cap)
        return c.guarantee if c is not None and c.supported else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "representation_id": self.representation_id,
            "family": self.family,
            "version": self.version,
            "geometry_domain": self.geometry_domain,
            "distance_semantics": self.distance_semantics,
            "capabilities": {k: v.to_dict() for k, v in sorted(self.capabilities.items())},
            "assumptions": list(self.assumptions),
            "boundary_requirements": dict(self.boundary_requirements),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RepresentationContract":
        caps = {k: CapabilitySpec(**v) for k, v in (d.get("capabilities") or {}).items()}
        return cls(representation_id=str(d["representation_id"]), family=str(d["family"]),
                   version=str(d.get("version", "1.0")),
                   geometry_domain=str(d.get("geometry_domain", "volume")),
                   distance_semantics=str(d.get("distance_semantics", DISTANCE_IMPLICIT)),
                   capabilities=caps, assumptions=list(d.get("assumptions", [])),
                   boundary_requirements=dict(d.get("boundary_requirements", {})),
                   notes=str(d.get("notes", "")))


def cap(supported: bool, quantity: str, guarantee: str, notes: str = "") -> CapabilitySpec:
    return CapabilitySpec(bool(supported), quantity, guarantee, notes)


@dataclass
class ResultBase:
    quantity: str
    semantics: str
    guarantee: str
    error_kind: str = "unknown"
    error_estimate: Any = None
    representation_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                out[k] = v.tolist()
            elif isinstance(v, (np.integer, np.floating, np.bool_)):
                out[k] = v.item()
            elif isinstance(v, tuple):
                out[k] = list(v)
            else:
                out[k] = v
        return out

    def _check_quantity(self, allowed: Sequence[str]) -> None:
        if self.quantity not in allowed:
            raise ContractError(f"invalid quantity {self.quantity!r}; expected {tuple(allowed)}")


@dataclass
class ExactSDFResult(ResultBase):
    values: np.ndarray = field(default_factory=lambda: np.zeros(0))
    conservative_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def __post_init__(self):
        self._check_quantity(("exact_signed_distance",))
        if self.guarantee != GUARANTEE_EXACT:
            raise ContractError("ExactSDFResult requires exact guarantee")


@dataclass
class ApproxSDFResult(ResultBase):
    values: np.ndarray = field(default_factory=lambda: np.zeros(0))
    error_bound: Optional[Any] = None

    def __post_init__(self):
        self._check_quantity(("approximate_signed_distance",))
        if self.guarantee == GUARANTEE_EXACT:
            raise ContractError("ApproxSDFResult cannot claim exact guarantee")


@dataclass
class ImplicitFieldResult(ResultBase):
    values: np.ndarray = field(default_factory=lambda: np.zeros(0))
    field_scale: Optional[float] = None

    def __post_init__(self):
        self._check_quantity(("implicit_field_value",))


@dataclass
class SurfaceParameterResult(ResultBase):
    positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    patch_ids: Optional[np.ndarray] = None
    uv: Optional[np.ndarray] = None
    residual: Optional[np.ndarray] = None
    curvatures: Optional[np.ndarray] = None

    def __post_init__(self):
        self._check_quantity(("surface_parameter_point",))


@dataclass
class RayIntervalResult(ResultBase):
    hit: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    t: np.ndarray = field(default_factory=lambda: np.full(0, -1.0))
    interval: Optional[Tuple[np.ndarray, np.ndarray]] = None
    positions: Optional[np.ndarray] = None
    normals: Optional[np.ndarray] = None
    residual: Optional[np.ndarray] = None
    method: str = ""
    iterations: Optional[np.ndarray] = None
    hit_region_ids: Optional[np.ndarray] = None

    def __post_init__(self):
        self._check_quantity(("ray_intersection", "ray_interval"))


@dataclass
class ConservativeBoundResult(ResultBase):
    lower: Optional[np.ndarray] = None
    upper: Optional[np.ndarray] = None
    valid: Optional[np.ndarray] = None

    def __post_init__(self):
        self._check_quantity(("conservative_field_bound", "distance_bound"))


@dataclass
class UnknownErrorResult(ResultBase):
    message: str = ""
    available: bool = False

    def __post_init__(self):
        self._check_quantity(("error_estimate",))


def as_arrays(x: Any, shape_tail: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if shape_tail is not None and a.shape[-len(shape_tail):] != shape_tail:
        raise ValueError(f"expected trailing shape {shape_tail}, got {a.shape}")
    return a


def finite_or_raise(a: np.ndarray, name: str = "result") -> np.ndarray:
    if not np.all(np.isfinite(a)):
        raise ContractError(f"non-finite values in {name}")
    return a


def classify_error_estimate(error_estimate: Any) -> Tuple[str, Any]:
    """Classify an optional error object without inventing unknown bounds."""
    if error_estimate is None:
        return "unknown", None
    if isinstance(error_estimate, dict):
        kind = str(error_estimate.get("kind", "unknown"))
        return kind, error_estimate
    if isinstance(error_estimate, (int, float)):
        if math.isfinite(float(error_estimate)) and float(error_estimate) >= 0:
            return "empirical_scalar", float(error_estimate)
    if isinstance(error_estimate, np.ndarray):
        a = np.asarray(error_estimate, dtype=np.float64)
        if np.all(np.isfinite(a)) and np.all(a >= 0):
            return "empirical_vector", a
    return "unknown", None
