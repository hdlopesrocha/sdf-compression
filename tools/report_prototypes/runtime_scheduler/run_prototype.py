#!/usr/bin/env python3
"""Prompt 10 runtime-scheduler reproducible entry point."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from run_runtime_scheduler import main
if __name__ == "__main__":
    main()
