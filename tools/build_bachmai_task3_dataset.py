#!/usr/bin/env python3
"""Create the full post-discharge landmark dataset for Bach Mai Task 3."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bachmai_task3.audit import audit_release
from src.bachmai_task3.build import DATASET, DEFAULT_OUTPUT, PREPARED, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATASET)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verified-coverage", type=Path)
    parser.add_argument("--episode-adjudications", type=Path)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Verify an existing --output against its manifest and source",
    )
    args = parser.parse_args()
    if args.audit_only:
        audit_release(args.output)
        return
    build(
        args.source,
        args.prepared,
        args.output,
        args.verified_coverage,
        args.episode_adjudications,
    )


if __name__ == "__main__":
    main()
