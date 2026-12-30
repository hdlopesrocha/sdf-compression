#!/usr/bin/env python3
"""Prompt 16 benchmark driver: universal geometry evolution & self-improving
representation ecosystem.  Executes all experiments in-session and writes raw
results JSON to assets/prototypes/geometry_evolution_results.json."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ge_experiments as ex


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "assets" / "prototypes" / "geometry_evolution_results.json"))
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    res = ex.run_experiments(seed=args.seed, log=lambda s: print(s, flush=True), quick=args.quick)
    res = ex.sanitize(res)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes) in {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
