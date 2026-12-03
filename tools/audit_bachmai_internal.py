#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bachmai_internal.audit import audit

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/bachmai_haced_internal_v4")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    (Path(a.output) / "audit").mkdir(exist_ok=True)
    audit(a.output, a.partial, a.limit)
