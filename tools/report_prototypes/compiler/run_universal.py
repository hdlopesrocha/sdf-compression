#!/usr/bin/env python3
"""Prompt 09 Universal SDF Representation Compiler reproducible benchmark entry point."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from universal_benchmark import run_all

if __name__ == "__main__":
    run_all()
