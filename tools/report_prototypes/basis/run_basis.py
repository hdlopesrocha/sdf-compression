#!/usr/bin/env python3
"""Command-line entry point for the Mathematical Basis Benchmark Laboratory.

Full deterministic run (writes assets/prototypes/basis_results.json and figures):
    python3 tools/report_prototypes/basis/run_basis.py

Quick smoke run (does not write the final JSON/figures unless --write):
    python3 tools/report_prototypes/basis/run_basis.py --quick
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from experiment import run_experiment


def main() -> int:
    ap = argparse.ArgumentParser(description="Mathematical Basis Benchmark Laboratory")
    ap.add_argument("--quick", action="store_true", help="small smoke run (not the full benchmark)")
    ap.add_argument("--write", action="store_true", help="write JSON/figures even in quick mode")
    ap.add_argument("--geometries", default="", help="comma-separated geometry subset for development")
    ap.add_argument("--methods", default="", help="comma-separated method subset for development")
    args = ap.parse_args()
    geoms = [s.strip() for s in args.geometries.split(",") if s.strip()] or None
    methods = [s.strip() for s in args.methods.split(",") if s.strip()] or None
    write = (not args.quick) or args.write
    res = run_experiment(quick=args.quick, write_outputs=write,
                         geometry_subset=geoms, method_subset=methods)
    print(f"[basis] done in {res.get('runtime_seconds', 0):.1f}s; "
          f"geometries={list(res['geometries'].keys())}; quick={args.quick}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
