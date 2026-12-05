#!/usr/bin/env python3
"""Run the Bach Mai Task 3 masked multi-horizon benchmark."""

import argparse
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/bachmai_task3_experiment.yaml")
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.output:
        cfg["output"] = str(args.output)
    elif args.smoke:
        cfg["output"] += "_smoke"
    if args.workers:
        cfg["workers"] = args.workers
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(cfg["threads"])
    from src.bachmai_task3.experiment import run
    from src.bachmai_task3.experiment_report import report

    if args.report_only and args.models:
        parser.error("--report-only needs a complete experiment suite")
    if not args.report_only:
        run(cfg, models=args.models, smoke=args.smoke)
    if not args.models:
        report(cfg["output"], allow_smoke=args.smoke)


if __name__ == "__main__":
    main()
