#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.sequence.mimiciv_stroke_v2 import (
    BuildConfig,
    build_stroke_v2_dataset,
    parse_horizons,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build stroke_prediction_standard_v2_1 from raw MIMIC-IV hosp tables "
            "and MIMIC-IV-Note discharge/radiology notes."
        )
    )
    parser.add_argument(
        "--mimiciv-hosp-root",
        default="data/raw/physionet.org/files/mimiciv/3.1/hosp",
        help="Path to MIMIC-IV hosp directory containing admissions.csv.gz, diagnoses_icd.csv.gz, etc.",
    )
    parser.add_argument(
        "--mimiciv-note-root",
        default="data/raw/physionet.org/files/mimic-iv-note/2.2/note",
        help="Path to MIMIC-IV-Note note directory containing discharge.csv.gz and radiology.csv.gz.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/stroke_prediction_standard_v2_1",
        help="Output dataset directory. Existing files with the same names are overwritten.",
    )
    parser.add_argument("--horizons", default="7,30,90,180,365")
    parser.add_argument("--min-history-visits", type=int, default=1)
    parser.add_argument("--max-history-visits", type=int, default=50)
    parser.add_argument("--max-patients", type=int, default=None, help="Optional smoke-test patient cap.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional smoke-test sample cap.")
    parser.add_argument("--max-note-chars-per-source", type=int, default=2000)
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument(
        "--censoring-policy",
        choices=["observed_only", "assume_negative"],
        default="observed_only",
        help=(
            "observed_only masks negative labels when follow-up is shorter than the horizon; "
            "assume_negative treats all non-events as observed negatives."
        ),
    )
    parser.add_argument("--skip-notes", action="store_true")
    parser.add_argument("--skip-labs", action="store_true")
    parser.add_argument("--skip-omr", action="store_true")
    parser.add_argument("--include-prescriptions", action="store_true")
    parser.add_argument(
        "--exclude-i64",
        action="store_true",
        help="Exclude ICD-10 I64 unspecified stroke from target labels.",
    )
    parser.add_argument(
        "--allow-overlapping-history-visits",
        action="store_true",
        help=(
            "Debug/reproduction option: allow history admissions whose dischtime is missing or not strictly "
            "before index_time. The v2.1 paper-clean default keeps this disabled."
        ),
    )
    parser.add_argument(
        "--keep-labs-after-discharge",
        action="store_true",
        help=(
            "Debug/reproduction option: keep lab rows charted after the source admission dischtime. "
            "The v2.1 paper-clean default filters them out."
        ),
    )
    args = parser.parse_args()

    cfg = BuildConfig(
        mimiciv_hosp_root=Path(args.mimiciv_hosp_root),
        mimiciv_note_root=Path(args.mimiciv_note_root),
        output_dir=Path(args.output_dir),
        horizons=parse_horizons(args.horizons),
        min_history_visits=int(args.min_history_visits),
        max_history_visits=int(args.max_history_visits),
        max_patients=args.max_patients,
        max_samples=args.max_samples,
        max_note_chars_per_source=args.max_note_chars_per_source,
        chunksize=int(args.chunksize),
        seed=int(args.seed),
        train_ratio=float(args.train_ratio),
        val_ratio=float(args.val_ratio),
        censoring_policy=args.censoring_policy,
        include_notes=not args.skip_notes,
        include_labs=not args.skip_labs,
        include_omr=not args.skip_omr,
        include_prescriptions=bool(args.include_prescriptions),
        include_i64=not args.exclude_i64,
        require_history_discharge_before_index=not args.allow_overlapping_history_visits,
        filter_labs_after_discharge=not args.keep_labs_after_discharge,
    )
    result = build_stroke_v2_dataset(cfg)
    print(json.dumps({
        "schema_version": result["manifest"]["schema_version"],
        "output_dir": str(cfg.output_dir),
        "candidate_samples_considered": result["audit"].get("candidate_samples_considered"),
        "samples_skipped_insufficient_available_history": result["audit"].get(
            "samples_skipped_insufficient_available_history"
        ),
        "samples_written": result["audit"]["samples_written"],
        "eligible_subjects": result["audit"]["eligible_subjects"],
        "horizons": result["manifest"]["task"]["horizons_days"],
        "leakage": result["audit"]["leakage"],
    }, indent=2))


if __name__ == "__main__":
    main()

