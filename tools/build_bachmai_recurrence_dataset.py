#!/usr/bin/env python3
"""Prepare source snapshots and build two recurrence datasets without splits.

The builder never contacts an LLM. Use enrich_bachmai_dataset.py for missing
tasks; its resumable, bounded-thinking runner is shared with the analysis tool.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bachmai_recurrence.pipeline import build, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser(
        "prepare", help="Read JSON, apply rules, preserve modalities and emit LLM tasks"
    )
    prep.add_argument("--source-root", type=Path, default=ROOT / "data/raw/BachMai")
    prep.add_argument("--work-dir", type=Path, required=True)
    prep.add_argument(
        "--max-files-per-source",
        type=int,
        help="Bounded smoke only; omit for a full preparation",
    )
    export = sub.add_parser(
        "build", help="Validate cache and publish datasets atomically; no model calls"
    )
    export.add_argument("--work-dir", type=Path, required=True)
    export.add_argument("--output-dir", type=Path, required=True)
    export.add_argument("--llm-cache", type=Path)
    export.add_argument(
        "--mode", choices=("selective-llm", "rules-only"), default="selective-llm"
    )
    args = parser.parse_args()
    if (
        args.command == "prepare"
        and args.max_files_per_source is not None
        and args.max_files_per_source < 1
    ):
        parser.error("--max-files-per-source must be positive; omit for full data")
    try:
        if args.command == "prepare":
            prepare(
                args.source_root,
                args.work_dir,
                max_files_per_source=args.max_files_per_source,
            )
        else:
            build(
                args.work_dir, args.output_dir, llm_cache=args.llm_cache, mode=args.mode
            )
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
