#!/usr/bin/env python3
"""Convenience entry point for the Prompt 11 autonomous research benchmark."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (HERE, ROOT / "tools" / "report_prototypes" / "compiler",
          ROOT / "tools" / "report_prototypes" / "multiresolution",
          ROOT / "tools" / "report_prototypes" / "runtime_scheduler"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_autonomous_research import main

if __name__ == "__main__":
    main()
