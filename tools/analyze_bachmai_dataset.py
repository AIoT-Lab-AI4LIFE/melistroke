#!/usr/bin/env python3
"""Create the JSON-first Bach Mai descriptive-analysis results.

Run from the repository root in the mimiciv conda environment::

    python tools/analyze_bachmai_dataset.py

Open results/bachmai_dataset_paper/report.html for English tables/figures, or
read insights_vi.txt for the Vietnamese interpretation. All source files are
read-only. The restricted/ directory contains local patient-level working data
and the clinical review sample; paper artifacts are aggregate tables/figures.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT=Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0,str(REPO_ROOT))

from src.bachmai_analysis.pipeline import run_analysis


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root",type=Path,default=REPO_ROOT/"data/raw/BachMai")
    parser.add_argument("--output-dir",type=Path,default=REPO_ROOT/"results/bachmai_dataset_paper")
    parser.add_argument("--seed",type=int,default=20261019)
    parser.add_argument("--bootstrap",type=int,default=1000,help="Replicates for exploratory median-difference intervals (at least 200)")
    args=parser.parse_args()
    if args.bootstrap<200:parser.error("--bootstrap must be at least 200")
    summary=run_analysis(args.source_root,args.output_dir,seed=args.seed,bootstrap=args.bootstrap)
    print(f"Report: {args.output_dir.resolve()/'report.html'}")
    print(f"Vietnamese interpretation: {args.output_dir.resolve()/'insights_vi.txt'}")
    return summary


if __name__=="__main__":
    main()
