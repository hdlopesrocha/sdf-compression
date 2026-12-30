#!/usr/bin/env python3
"""Prompt 15 benchmark driver: universal procedural geometry discovery.

Runs the complete experiment suite in-session and writes raw results JSON to
assets/prototypes/procedural_discovery_results.json.  Then run figures.py,
generate_report.py to refresh the Markdown/DOCX?? (no: Markdown/LaTeX) reports.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pd_experiments as ex


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "assets" / "prototypes" / "procedural_discovery_results.json"))
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--skip-gpu", action="store_true")
    ap.add_argument("--skip-multiseed", action="store_true")
    ap.add_argument("--skip-neural-guided", action="store_true")
    ap.add_argument("--shapes", nargs="*", default=None)
    args = ap.parse_args()
    t0 = time.perf_counter()
    results = ex.run_experiments(seed=args.seed, log=lambda s: print(s, flush=True),
                                 shape_subset=args.shapes,
                                 skip_gpu=args.skip_gpu,
                                 skip_multiseed=args.skip_multiseed,
                                 skip_neural_guided=args.skip_neural_guided)
    results = ex.sanitize(results)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes) in {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
