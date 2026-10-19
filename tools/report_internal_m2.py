#!/usr/bin/env python3
"""Paired M2 report: ranking, calibration, confusion, and recurrence/history groups."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.report_internal_m1 import compare


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", default="results/haced/stroke_internal_admission_v3")
    p.add_argument("--cohort", default="data/internal_stroke_admission_v3/patients_multihorizon.jsonl")
    p.add_argument("--output-dir", default="results/haced/stroke_internal_admission_v3/m2_comparison")
    p.add_argument("--include-simple", action="store_true")
    args = p.parse_args()
    runs = {"REF": "HACED_Internal_Admission_PhoBERT_Scratch_5Fold",
            "M1_STRUCT": "HACED_Internal_Admission_PhoBERT_M1_TIME_STRUCT_5Fold",
            **{f"M2_{s}": f"HACED_Internal_Admission_PhoBERT_M2_{s}_5Fold"
               for s in (["STABLE", "FUSION", "PAIR", "SIMPLE"] if args.include_simple
                         else ["STABLE", "FUSION", "PAIR"])}}
    compare(args.results_root, args.cohort, args.output_dir, runs=runs, title="M2 comparison")
