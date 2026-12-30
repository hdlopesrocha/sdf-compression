#!/usr/bin/env python3
"""Persistent evolutionary archive, novelty storage and checkpointing."""
from __future__ import annotations

import base64
import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pareto_selection import dominates, diversity_metrics, objective_vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
import sys
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import candidate as cand


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


class EvolutionArchive:
    def __init__(self, max_pareto: int = 32, max_novelty: int = 48, max_templates: int = 24):
        self.max_pareto = max_pareto
        self.max_novelty = max_novelty
        self.max_templates = max_templates
        self.pareto: List[Dict[str, Any]] = []
        self.novelty: List[Dict[str, Any]] = []
        self.templates: List[Dict[str, Any]] = []
        self.mutation_success: Dict[str, int] = {}
        self.mutation_failure: Dict[str, int] = {}
        self.failure_history: List[Dict[str, Any]] = []
        self.generation_history: List[Dict[str, Any]] = []
        self.source_shapes: List[str] = []
        self.created_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._hashes = set()

    @staticmethod
    def _descriptor(rec: Dict[str, Any]) -> List[float]:
        return [float(rec.get("primitives", 0)), float(rec.get("combines", 0)),
                float(rec.get("transforms", 0)), float(rec.get("residuals", 0)),
                float(rec.get("definitions", 0)), np.log1p(float(rec.get("bytes", 0)))]

    def _record_store(self, rec: Dict[str, Any], genome: Optional[cand.Genome] = None,
                      shape_name: Optional[str] = None, source: str = "search") -> Dict[str, Any]:
        out = {k: v for k, v in rec.items() if k not in ("program", "compiled")}
        out["shape"] = shape_name or rec.get("shape")
        out["source"] = source
        out["descriptor"] = self._descriptor(rec)
        if genome is not None:
            raw = cand.serialize_genome(genome)
            out["genome_b64"] = base64.b64encode(raw).decode("ascii")
            out["param_bits"] = genome.param_bits
            out["hash"] = genome.structural_hash()
        return out

    def add(self, rec: Dict[str, Any], genome: Optional[cand.Genome] = None,
            shape_name: Optional[str] = None, source: str = "search") -> Dict[str, Any]:
        if not rec.get("valid"):
            return {"added_pareto": False, "added_novelty": False}
        stored = self._record_store(rec, genome, shape_name, source)
        h = stored.get("hash") or str(rec.get("hash", ""))
        added_p = False
        if not any((r.get("hash") == h) for r in self.pareto):
            if any((r.get("feasible", True) and not stored.get("feasible", True)) for r in self.pareto):
                pass
            if not any(dominates(r, stored) for r in self.pareto):
                self.pareto = [r for r in self.pareto if not dominates(stored, r)]
                self.pareto.append(stored)
                self.pareto.sort(key=lambda r: (not bool(r.get("feasible", True)),
                                                float(r.get("field_rmse", 1e9)),
                                                float(r.get("bytes", 1e9)),
                                                str(r.get("hash", ""))))
                self.pareto = self.pareto[: self.max_pareto]
                added_p = True
        # structural novelty archive by descriptor distance
        desc = np.asarray(stored["descriptor"], dtype=np.float64)
        min_d = min((float(np.linalg.norm(desc - np.asarray(x["descriptor"], dtype=np.float64))) for x in self.novelty), default=1e9)
        stored["novelty_distance"] = min_d
        if not any(x.get("hash") == h for x in self.novelty):
            if len(self.novelty) < self.max_novelty or min_d > 0.25:
                self.novelty.append(stored)
                self.novelty.sort(key=lambda r: (-float(r.get("novelty_distance", 0.0)), str(r.get("hash", ""))))
                self.novelty = self.novelty[: self.max_novelty]
        # reusable template library (top feasible unique genomes)
        if genome is not None and stored.get("feasible", True):
            if not any(x.get("hash") == h for x in self.templates):
                if len(self.templates) < self.max_templates or float(stored.get("field_rmse", 1e9)) < max(float(t.get("field_rmse", 1e9)) for t in self.templates):
                    self.templates.append(stored)
                    self.templates.sort(key=lambda r: (float(r.get("field_rmse", 1e9)), float(r.get("bytes", 1e9)), str(r.get("hash", ""))))
                    self.templates = self.templates[: self.max_templates]
        if shape_name and shape_name not in self.source_shapes:
            self.source_shapes.append(shape_name)
        self._hashes.add(h)
        return {"added_pareto": added_p, "added_novelty": bool(any(x.get("hash") == h for x in self.novelty))}

    def record_mutation(self, mutation_type: str, improved: bool, delta: float,
                        failure_classes: Optional[List[str]] = None) -> None:
        if improved:
            self.mutation_success[mutation_type] = self.mutation_success.get(mutation_type, 0) + 1
        else:
            self.mutation_failure[mutation_type] = self.mutation_failure.get(mutation_type, 0) + 1
        if failure_classes:
            self.failure_history.append({"mutation": mutation_type, "delta": float(delta),
                                         "classes": list(failure_classes)})
            self.failure_history = self.failure_history[-500:]

    def add_generation(self, entry: Dict[str, Any]) -> None:
        self.generation_history.append(entry)
        self.generation_history = self.generation_history[-1000:]

    def summary(self) -> Dict[str, Any]:
        return {
            "pareto_size": len(self.pareto),
            "novelty_size": len(self.novelty),
            "templates_size": len(self.templates),
            "source_shapes": list(self.source_shapes),
            "mutation_success": dict(sorted(self.mutation_success.items())),
            "mutation_failure": dict(sorted(self.mutation_failure.items())),
            "generation_history_entries": len(self.generation_history),
            "pareto": [{
                "hash": r.get("hash"), "shape": r.get("shape"), "source": r.get("source"),
                "bytes": r.get("bytes"), "field_rmse": r.get("field_rmse"),
                "surface_rmse": r.get("surface_rmse"), "normal_deg": r.get("normal_deg"),
                "gpu_ns": r.get("gpu_ns"), "feasible": r.get("feasible", True),
                "primitives": r.get("primitives"), "residuals": r.get("residuals"),
                "combines": r.get("combines"), "transforms": r.get("transforms"),
                "instructions": r.get("instructions"),
            } for r in self.pareto],
        }

    def save(self, path: Path | str) -> None:
        path = Path(path)
        payload = {
            "schema": "evolution-archive-v1",
            "created_utc": self.created_utc,
            "source_shapes": self.source_shapes,
            "pareto": self.pareto,
            "novelty": self.novelty,
            "templates": self.templates,
            "mutation_success": self.mutation_success,
            "mutation_failure": self.mutation_failure,
            "failure_history": self.failure_history[-100:],
            "generation_history": self.generation_history[-100:],
        }
        path.write_text(json.dumps(_jsonable(payload), indent=2))

    @classmethod
    def load(cls, path: Path | str) -> "EvolutionArchive":
        data = json.loads(Path(path).read_text())
        a = cls()
        a.created_utc = data.get("created_utc", a.created_utc)
        a.source_shapes = list(data.get("source_shapes", []))
        a.pareto = data.get("pareto", [])
        a.novelty = data.get("novelty", [])
        a.templates = data.get("templates", [])
        a.mutation_success = data.get("mutation_success", {})
        a.mutation_failure = data.get("mutation_failure", {})
        a.failure_history = data.get("failure_history", [])
        a.generation_history = data.get("generation_history", [])
        a._hashes = {r.get("hash") for r in a.pareto + a.novelty + a.templates if r.get("hash")}
        return a

    def genome_from_entry(self, entry: Dict[str, Any]) -> Optional[cand.Genome]:
        raw = entry.get("genome_b64")
        if not raw:
            return None
        try:
            return cand.deserialize_genome(base64.b64decode(raw))
        except Exception:
            return None


def save_checkpoint(path: Path | str, state: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(state, f, protocol=4)


def load_checkpoint(path: Path | str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        return pickle.load(f)
