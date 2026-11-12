#!/usr/bin/env python3
"""Create the JSON-first Bach Mai descriptive-analysis results.

Run from the repository root in the mimiciv conda environment::

    python tools/analyze_bachmai_dataset.py

Open results/bachmai_dataset_paper_rules/report.html for English tables/figures, or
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

from src.bachmai_analysis.v2.pipeline import run as run_analysis


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root",type=Path,default=REPO_ROOT/"data/raw/BachMai")
    parser.add_argument("--output-dir",type=Path,default=REPO_ROOT/"results/bachmai_dataset_paper_rules")
    parser.add_argument("--seed",type=int,default=20261019)
    parser.add_argument("--bootstrap",type=int,default=500,help="Replicates for exploratory median-difference intervals (at least 200)")
    parser.add_argument("--llm-cache",type=Path,help="Import matching selective local-LLM cache; never calls a model during analysis")
    parser.add_argument("--baseline-dir",type=Path,help="Required with --llm-cache; must differ from output directory")
    parser.add_argument("--skip-paper-images",action="store_true",help="Skip table PNG/PDF/LaTeX previews; retain HTML/CSV and clinical figures")
    parser.add_argument("--allow-partial-llm",action="store_true",help="Explicitly allow an exploratory report from incomplete extraction; by default all selective tasks must complete")
    args=parser.parse_args()
    if args.bootstrap<200:parser.error("--bootstrap must be at least 200")
    summary=run_analysis(args.source_root,args.output_dir,seed=args.seed,bootstrap=args.bootstrap,
                         llm_cache=args.llm_cache,baseline=args.baseline_dir,render_paper=not args.skip_paper_images,allow_partial_llm=args.allow_partial_llm)
    print(f"Report: {args.output_dir.resolve()/'report.html'}")
    print(f"Vietnamese interpretation: {args.output_dir.resolve()/'insights_vi.txt'}")
    return summary


if __name__=="__main__":
    main()
