#!/usr/bin/env python3
"""Isolated, reproducible experiment engine, resource budgets, append-only
archive, checkpointing/cancellation/resume and path-safety for Prompt 11.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTO = ROOT / "assets" / "prototypes"
ARCHIVE_PATH = PROTO / "autonomous_research_archive.json"
SCHEMA_PATH = PROTO / "autonomous_research_experiment_schema.json"
ENGINE_VERSION = "asri-experiment-engine-v1"
EXPERIMENT_SCHEMA_VERSION = "asri-experiment-spec-v1"
ARCHIVE_SCHEMA = "asri-experiment-archive-v1"

EXPERIMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{1,95}$")
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")


class ExperimentError(RuntimeError):
    pass


class MalformedExperimentError(ExperimentError):
    pass


class ResourceBudgetExceeded(ExperimentError):
    def __init__(self, reason: str, resource: str):
        super().__init__(f"resource budget exceeded: {resource} ({reason})")
        self.reason = reason
        self.resource = resource


class ExperimentCancelled(ExperimentError):
    pass


class ArchiveConflictError(ExperimentError):
    pass


class IsolationError(ExperimentError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    np = sys.modules.get("numpy")
    if np is not None and isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, float):
        return o if math.isfinite(o) else str(o)
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    if hasattr(o, "item"):
        try:
            return _jsonable(o.item())
        except Exception:
            pass
    return str(o)


def canonical_json(obj: Any) -> str:
    return json.dumps(_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


def read_memory_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                return float(parts[1]) / 1024.0
    except Exception:
        pass
    try:
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


class PathGuard:
    """Confine all experiment writes to an explicit workspace root."""
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, rel: str, allow_nested: bool = True) -> Path:
        if not isinstance(rel, str) or not rel or "\x00" in rel:
            raise IsolationError("invalid relative path")
        p = Path(rel)
        if p.is_absolute():
            raise IsolationError(f"absolute path not allowed: {rel}")
        if any(part in ("..", ".", "") for part in p.parts):
            raise IsolationError(f"path traversal component not allowed: {rel}")
        if not allow_nested and len(p.parts) != 1:
            raise IsolationError(f"nested path not allowed: {rel}")
        target = (self.root / p).resolve()
        try:
            target.relative_to(self.root)
        except ValueError:
            raise IsolationError(f"path escapes workspace root: {rel}")
        return target

    def write_bytes(self, rel: str, data: bytes) -> Path:
        p = self.resolve(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)
        return p

    def write_text(self, rel: str, text: str) -> Path:
        return self.write_bytes(rel, text.encode("utf-8"))

    def write_json(self, rel: str, obj: Any) -> Path:
        return self.write_text(rel, json.dumps(_jsonable(obj), indent=2) + "\n")

    def read_text(self, rel: str) -> str:
        return self.resolve(rel).read_text()


def safe_experiment_id(s: str) -> str:
    if not isinstance(s, str) or not EXPERIMENT_ID_RE.match(s) or ".." in s:
        raise MalformedExperimentError(f"invalid experiment id {s!r}")
    return s


def describe_environment() -> Dict[str, Any]:
    cpu = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    def cmd_version(cmd, args):
        try:
            r = subprocess.run([cmd, *args], capture_output=True, text=True, timeout=10)
            out = (r.stdout or r.stderr).strip().splitlines()
            return out[0][:160] if out else "unknown"
        except Exception:
            return "unavailable"
    commit = "unavailable"
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            commit = r.stdout.strip()
    except Exception:
        pass
    return {
        "utc": utc_now(), "source_commit": commit,
        "cpu_model": cpu, "cpu_count": os.cpu_count(),
        "platform": platform.platform(), "python": sys.version.split()[0],
        "numpy": getattr(sys.modules.get("numpy"), "__version__", "unknown"),
        "g++": cmd_version("g++", ["--version"]),
        "glslc": cmd_version("glslc", ["--version"]),
        "spirv_val": cmd_version("spirv-val", ["--version"]),
        "git": cmd_version("git", ["--version"]),
    }


@dataclass
class ResourceBudget:
    max_wall_seconds: float = 300.0
    max_cpu_seconds: float = 300.0
    max_memory_mb: float = 4096.0
    max_candidate_evaluations: int = 1000
    max_dataset_points: int = 4000
    max_population: int = 64
    max_generations: int = 32
    max_search_depth: int = 8
    max_gpu_compiles: int = 12
    max_serialized_bytes: int = 2_000_000
    max_concurrent_experiments: int = 1
    checkpoint_every: int = 1

    def __post_init__(self):
        if self.max_wall_seconds <= 0 or self.max_cpu_seconds <= 0:
            raise MalformedExperimentError("wall/cpu budgets must be positive")
        if self.max_memory_mb <= 0 or self.max_candidate_evaluations <= 0:
            raise MalformedExperimentError("memory/evaluation budgets must be positive")
        if max(self.max_population, self.max_generations, self.max_search_depth) <= 0:
            raise MalformedExperimentError("population/generation/depth limits must be positive")
        if self.max_concurrent_experiments != 1:
            # sequential engine enforces single active experiment; reject uncontrolled concurrency
            raise MalformedExperimentError("only max_concurrent_experiments=1 is supported by this sequential isolated runner")
        if self.max_serialized_bytes <= 0 or self.max_dataset_points <= 0 or self.max_gpu_compiles < 0:
            raise MalformedExperimentError("invalid resource limits")

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ResourceBudget":
        allowed = set(cls.__dataclass_fields__.keys())
        return cls(**{k: d[k] for k in allowed if k in d})


class CancelToken:
    def __init__(self):
        self._cancelled = False
        self.reason = ""
        self._callback: Optional[Callable[[], bool]] = None

    def cancel(self, reason: str = "user_requested"):
        self._cancelled = True
        self.reason = reason

    @property
    def cancelled(self) -> bool:
        if self._cancelled:
            return True
        if self._callback is not None:
            try:
                if self._callback():
                    self._cancelled = True
                    self.reason = self.reason or "callback_requested"
                    return True
            except Exception:
                pass
        return False

    def check(self):
        if self.cancelled:
            raise ExperimentCancelled(self.reason or "cancelled")


class ResourceMonitor:
    """Sequential resource accounting/guard. Counts logical evals and GPU compiles."""
    def __init__(self, budget: ResourceBudget):
        self.budget = budget
        self.t0 = time.perf_counter()
        self.cpu0 = time.process_time()
        self.elapsed_offset = 0.0
        self.cpu_offset = 0.0
        self.candidate_evaluations = 0
        self.unique_physical_evaluations = 0
        self.gpu_compiles = 0
        self.peak_memory_mb = read_memory_mb()
        self.logical_compute_sec = 0.0
        self.serialized_bytes_max = 0
        self.steps = 0

    def elapsed(self) -> float:
        return self.elapsed_offset + (time.perf_counter() - self.t0)

    def cpu_elapsed(self) -> float:
        return self.cpu_offset + (time.process_time() - self.cpu0)

    def memory_mb(self) -> float:
        m = read_memory_mb()
        self.peak_memory_mb = max(self.peak_memory_mb, m)
        return m

    def snapshot(self) -> Dict[str, Any]:
        return {
            "wall_seconds": round(self.elapsed(), 4),
            "cpu_seconds": round(self.cpu_elapsed(), 4),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "candidate_evaluations": int(self.candidate_evaluations),
            "unique_physical_evaluations": int(self.unique_physical_evaluations),
            "gpu_compiles": int(self.gpu_compiles),
            "logical_compute_seconds": round(self.logical_compute_sec, 4),
            "max_serialized_bytes_seen": int(self.serialized_bytes_max),
            "steps": int(self.steps),
        }

    def restore(self, snap: Dict[str, Any]):
        self.elapsed_offset = float(snap.get("wall_seconds", 0.0))
        self.cpu_offset = float(snap.get("cpu_seconds", 0.0))
        self.candidate_evaluations = int(snap.get("candidate_evaluations", 0))
        self.unique_physical_evaluations = int(snap.get("unique_physical_evaluations", 0))
        self.gpu_compiles = int(snap.get("gpu_compiles", 0))
        self.logical_compute_sec = float(snap.get("logical_compute_seconds", 0.0))
        self.serialized_bytes_max = int(snap.get("max_serialized_bytes_seen", 0))
        self.peak_memory_mb = max(self.peak_memory_mb, float(snap.get("peak_memory_mb", 0.0)))
        self.steps = int(snap.get("steps", 0))

    def check(self, upcoming_eval: bool = False, upcoming_gpu: bool = False):
        if self.elapsed() > self.budget.max_wall_seconds:
            raise ResourceBudgetExceeded("wall clock limit reached", "wall_seconds")
        if self.cpu_elapsed() > self.budget.max_cpu_seconds:
            raise ResourceBudgetExceeded("CPU time limit reached", "cpu_seconds")
        if self.memory_mb() > self.budget.max_memory_mb:
            raise ResourceBudgetExceeded("memory limit reached", "memory_mb")
        if upcoming_eval and self.candidate_evaluations >= self.budget.max_candidate_evaluations:
            raise ResourceBudgetExceeded("candidate evaluation budget reached", "candidate_evaluations")
        if upcoming_gpu and self.gpu_compiles >= self.budget.max_gpu_compiles:
            raise ResourceBudgetExceeded("GPU compile budget reached", "gpu_compiles")

    def record_eval(self, compute_sec: float, unique_physical: bool, serialized_bytes: int = 0):
        self.candidate_evaluations += 1
        if unique_physical:
            self.unique_physical_evaluations += 1
        self.logical_compute_sec += float(compute_sec)
        self.serialized_bytes_max = max(self.serialized_bytes_max, int(serialized_bytes))
        self.steps += 1
        self.check()

    def record_gpu_compile(self):
        self.gpu_compiles += 1
        self.check(upcoming_gpu=False)


class Archive:
    """Append-only JSON experiment archive with content integrity checks.

    Existing experiment records are never overwritten.  If a record with the
    same base id exists with different content, a new revision id is appended
    and the previous record remains untouched.
    """
    def __init__(self, path: Path = ARCHIVE_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                obj = json.loads(self.path.read_text())
            except Exception as exc:
                raise ArchiveConflictError(f"corrupt archive JSON: {exc}")
            if obj.get("schema") != ARCHIVE_SCHEMA or not isinstance(obj.get("experiments"), list):
                raise ArchiveConflictError("unexpected archive schema")
            self.data = obj
        else:
            self.data = {"schema": ARCHIVE_SCHEMA, "version": 1, "created_utc": utc_now(),
                         "updated_utc": utc_now(), "experiments": []}

    def records(self) -> List[Dict[str, Any]]:
        return self.data["experiments"]

    def ids(self) -> List[str]:
        return [r.get("experiment_id", "") for r in self.records()]

    def get(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        for r in self.records():
            if r.get("experiment_id") == experiment_id:
                return r
        return None

    def _finalize_record(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        out = copy.deepcopy(rec)
        out.pop("integrity_hash", None)
        out.setdefault("schema", "asri-experiment-record-v1")
        out["integrity_hash"] = sha256_json(out)
        return out

    def verify_record(self, rec: Dict[str, Any]) -> bool:
        if not isinstance(rec, dict) or "integrity_hash" not in rec:
            return False
        tmp = {k: v for k, v in rec.items() if k != "integrity_hash"}
        return sha256_json(tmp) == rec["integrity_hash"]

    def store(self, record: Dict[str, Any], allow_revision: bool = True) -> Tuple[str, bool]:
        """Return (experiment_id, duplicate_existing). Never overwrites."""
        if not isinstance(record, dict):
            raise ArchiveConflictError("record must be object")
        base = safe_experiment_id(str(record.get("base_id") or record.get("experiment_id", "")))
        rec = self._finalize_record({**record, "experiment_id": base})
        existing_same = {r.get("experiment_id"): r for r in self.records()}
        if base not in existing_same:
            self._append(rec)
            return base, False
        if existing_same[base].get("integrity_hash") == rec["integrity_hash"]:
            return base, True
        if not allow_revision:
            raise ArchiveConflictError(f"experiment {base} already exists with different content")
        n = 2
        while True:
            rid = f"{base}-r{n}"
            if rid not in existing_same:
                rec2 = self._finalize_record({**rec, "experiment_id": rid, "base_id": base,
                                              "revision_of": base, "revision": n})
                self._append(rec2)
                return rid, False
            n += 1

    def _append(self, rec: Dict[str, Any]):
        self.data["experiments"].append(rec)
        self.data["updated_utc"] = utc_now()
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(_jsonable(self.data), indent=2) + "\n")
        os.replace(tmp, self.path)

    def verify_all(self) -> Dict[str, Any]:
        bad = [r.get("experiment_id") for r in self.records() if not self.verify_record(r)]
        return {"ok": len(bad) == 0, "records": len(self.records()), "bad_ids": bad,
                "archive_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest() if self.path.exists() else None}


class CheckpointStore:
    def __init__(self, guard: PathGuard, prefix: str = "checkpoints"):
        self.guard = guard
        self.prefix = prefix

    def _rel(self, experiment_id: str) -> str:
        safe_experiment_id(experiment_id)
        return f"{self.prefix}/{experiment_id}.checkpoint.json"

    def save(self, experiment_id: str, state: Dict[str, Any]) -> Path:
        return self.guard.write_json(self._rel(experiment_id), state)

    def load(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        p = self.guard.resolve(self._rel(experiment_id))
        if not p.exists():
            return None
        obj = json.loads(p.read_text())
        return obj

    def exists(self, experiment_id: str) -> bool:
        return self.guard.resolve(self._rel(experiment_id)).exists()

    def clear(self, experiment_id: str):
        p = self.guard.resolve(self._rel(experiment_id))
        if p.exists():
            p.unlink()


EXPERIMENT_SPEC_SCHEMA: Dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://hdlopesrocha.github.io/sdf-compression/autonomous_research_experiment_schema.json",
    "title": "Autonomous SDF research experiment specification",
    "type": "object",
    "required": ["schema", "experiment_id", "hypothesis", "algorithm_config", "dataset_id", "baseline",
                 "error_budget", "hardware_target", "compiler_settings", "benchmark_parameters",
                 "metrics", "expected_outcome", "failure_criteria", "seed", "resource_budget"],
    "properties": {
        "schema": {"const": EXPERIMENT_SCHEMA_VERSION},
        "experiment_id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9_.-]{1,95}$"},
        "hypothesis": {"type": "object", "required": ["id", "statement", "falsification"]},
        "algorithm_config": {"type": "object"},
        "dataset_id": {"type": "string", "minLength": 1},
        "baseline": {"type": "string", "minLength": 1},
        "error_budget": {"type": "number", "exclusiveMinimum": 0},
        "hardware_target": {"type": "string", "minLength": 1},
        "compiler_settings": {"type": "object"},
        "benchmark_parameters": {"type": "object"},
        "metrics": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "expected_outcome": {"type": "string", "minLength": 1},
        "failure_criteria": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "seed": {"type": "integer"},
        "resource_budget": {"type": "object"},
    },
}


def validate_experiment_spec(spec: Any) -> Dict[str, Any]:
    errors: List[str] = []
    if not isinstance(spec, dict):
        return {"valid": False, "errors": ["experiment spec must be object"]}
    required = EXPERIMENT_SPEC_SCHEMA["required"]
    for k in required:
        if k not in spec:
            errors.append(f"missing required field {k}")
    if spec.get("schema") != EXPERIMENT_SCHEMA_VERSION:
        errors.append(f"schema must be {EXPERIMENT_SCHEMA_VERSION}")
    try:
        safe_experiment_id(spec.get("experiment_id", ""))
    except Exception as exc:
        errors.append(str(exc))
    hyp = spec.get("hypothesis")
    if not isinstance(hyp, dict) or not all(isinstance(hyp.get(k), str) and hyp.get(k).strip()
                                             for k in ("id", "statement", "falsification")):
        errors.append("hypothesis must have nonempty id/statement/falsification")
    if not isinstance(spec.get("algorithm_config"), dict):
        errors.append("algorithm_config must be object")
    for k in ("dataset_id", "baseline", "hardware_target", "expected_outcome"):
        if not isinstance(spec.get(k), str) or not spec.get(k, "").strip():
            errors.append(f"{k} must be nonempty string")
    eb = spec.get("error_budget")
    if not isinstance(eb, (int, float)) or isinstance(eb, bool) or not math.isfinite(float(eb)) or float(eb) <= 0:
        errors.append("error_budget must be positive finite number")
    for k in ("compiler_settings", "benchmark_parameters"):
        if not isinstance(spec.get(k), dict):
            errors.append(f"{k} must be object")
    if not isinstance(spec.get("metrics"), list) or not spec.get("metrics") or not all(isinstance(x, str) for x in spec.get("metrics", [])):
        errors.append("metrics must be nonempty string list")
    if not isinstance(spec.get("failure_criteria"), list) or not spec.get("failure_criteria"):
        errors.append("failure_criteria must be nonempty list")
    if not isinstance(spec.get("seed"), int) or isinstance(spec.get("seed"), bool):
        errors.append("seed must be integer")
    if not isinstance(spec.get("resource_budget"), dict):
        errors.append("resource_budget must be object")
    else:
        try:
            ResourceBudget.from_dict(spec["resource_budget"])
        except Exception as exc:
            errors.append(f"invalid resource_budget: {exc}")
    # finite/JSON-safe check
    try:
        json.dumps(_jsonable(spec), allow_nan=False)
    except Exception as exc:
        errors.append(f"spec not finite JSON: {exc}")
    return {"valid": len(errors) == 0, "errors": errors}


def make_experiment_spec(experiment_id: str, hypothesis: Dict[str, Any], algorithm_config: Dict[str, Any],
                         dataset_id: str, baseline: str, error_budget: float, metrics: Sequence[str],
                         expected_outcome: str, failure_criteria: Sequence[str], seed: int,
                         resource_budget: ResourceBudget, hardware_target: str = "CPU reference (search) + Vulkan finalist validation",
                         compiler_settings: Optional[Dict[str, Any]] = None,
                         benchmark_parameters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "schema": EXPERIMENT_SCHEMA_VERSION, "experiment_id": experiment_id,
        "hypothesis": dict(hypothesis), "algorithm_config": algorithm_config,
        "dataset_id": dataset_id, "baseline": baseline, "error_budget": float(error_budget),
        "hardware_target": hardware_target,
        "compiler_settings": compiler_settings or {"target": "vulkan_glsl", "glslc": "-O", "spirv_val": True},
        "benchmark_parameters": benchmark_parameters or {"shapes": "12-shape training/held-out protocol", "deterministic_seed": int(seed)},
        "metrics": list(metrics), "expected_outcome": expected_outcome,
        "failure_criteria": list(failure_criteria), "seed": int(seed),
        "resource_budget": resource_budget.to_dict(),
    }


def write_schema_file(path: Path = SCHEMA_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_spec = make_experiment_spec(
        "schema-sample", {"id": "H0", "statement": "sample hypothesis", "falsification": "sample falsification"},
        {"base": {"op": "grid", "params": {"dim": 12, "bits": 16}}, "residual": None, "passes": []},
        "asri-schema-sample", "manual selection", 0.08,
        ["field_max", "asset_bytes_zlib", "cpu_eval_us_per_point", "occupancy_iou"], "sample expected outcome",
        ["excessive_geometric_error"], 20261230, ResourceBudget())
    path.write_text(json.dumps({"json_schema": EXPERIMENT_SPEC_SCHEMA, "sample": sample_spec,
                                "engine_version": ENGINE_VERSION,
                                "required_record_fields": [
                                    "experiment_id", "source_commit", "algorithm_versions", "config",
                                    "dataset_ids", "dataset_hashes", "hardware", "compiler",
                                    "environment", "random_seed", "raw_measurements",
                                    "artifacts", "validation", "status"]}, indent=2) + "\n")
    return path


if __name__ == "__main__":
    write_schema_file()
    print("wrote", SCHEMA_PATH)
