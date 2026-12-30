#!/usr/bin/env python3
"""Prompt 08 neural structural evolution reproducible experiment entry point."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from evolution_benchmark import run_experiment

if __name__ == "__main__":
    run_experiment()
