#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.sequence.mimiciv_event_v2 import (  # noqa: E402
    EventBuildConfig,
    build_mimiciv_event_dataset,
    get_task_spec,
)
from src.sequence.mimiciv_stroke_v2 import parse_horizons  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build AMI/AKI multi-horizon sequence prediction cohorts from raw MIMIC-IV hosp "
            "tables and MIMIC-IV-Note discharge/radiology notes."
        )
    )
    parser.add_argument(
        "--task",
        choices=["ami", "aki"],
        required=True,
        help="Target prediction task.",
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
        default=None,
        help="Output dataset directory. Defaults to data/{task}_prediction_standard_v2_1.",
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
        "--allow-overlapping-history-visits",
        action="store_true",
        help=(
            "Debug/reproduction option: allow history admissions whose dischtime is missing or not strictly "
            "before index_time. The paper-clean default keeps this disabled."
        ),
    )
    parser.add_argument(
        "--keep-labs-after-discharge",
        action="store_true",
        help=(
            "Debug/reproduction option: keep lab rows charted after the source admission dischtime. "
            "The paper-clean default filters them out."
        ),
    )
    args = parser.parse_args()

    spec = get_task_spec(args.task)
    output_dir = Path(args.output_dir) if args.output_dir else Path(f"data/{spec.label_prefix}_prediction_standard_v2_1")
    cfg = EventBuildConfig(
        task=spec.name,
        mimiciv_hosp_root=Path(args.mimiciv_hosp_root),
        mimiciv_note_root=Path(args.mimiciv_note_root),
        output_dir=output_dir,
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
        require_history_discharge_before_index=not args.allow_overlapping_history_visits,
        filter_labs_after_discharge=not args.keep_labs_after_discharge,
    )
    result = build_mimiciv_event_dataset(cfg)
    print(
        json.dumps(
            {
                "schema_version": result["manifest"]["schema_version"],
                "task": spec.name,
                "target": spec.target_name,
                "output_dir": str(output_dir),
                "candidate_samples_considered": result["audit"].get("candidate_samples_considered"),
                "samples_skipped_insufficient_available_history": result["audit"].get(
                    "samples_skipped_insufficient_available_history"
                ),
                "samples_written": result["audit"]["samples_written"],
                "eligible_subjects": result["audit"]["eligible_subjects"],
                "horizons": result["manifest"]["task"]["horizons_days"],
                "label_keys": result["manifest"]["task"]["label_keys"],
                "leakage": result["audit"]["leakage"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
