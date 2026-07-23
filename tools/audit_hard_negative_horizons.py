#!/usr/bin/env python3
"""Audit task-by-horizon hard-negative counts in observed negative pools."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


HORIZONS = (7, 30, 90, 180, 365)


def audit(path: Path, task: str) -> list[dict[str, object]]:
    counts = {
        h: {"observed": 0, "positive": 0, "negative": 0, "hard_negative": 0}
        for h in HORIZONS
    }
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            labels = record["labels"]
            masks = record["label_masks"]
            is_hard_negative = bool(
                (record.get("hard_negative_tags") or {}).get("hard_negative_candidate", False)
            )
            for horizon in HORIZONS:
                key = f"{task}_{horizon}d"
                if int(masks[key]) != 1:
                    continue
                counts[horizon]["observed"] += 1
                if int(labels[key]) == 1:
                    counts[horizon]["positive"] += 1
                else:
                    counts[horizon]["negative"] += 1
                    if is_hard_negative:
                        counts[horizon]["hard_negative"] += 1

    rows = []
    for horizon in HORIZONS:
        item = counts[horizon]
        negative = int(item["negative"])
        hard_negative = int(item["hard_negative"])
        rows.append(
            {
                "task": task,
                "horizon": f"{horizon}d",
                "observed_positives": int(item["positive"]),
                "observed_negatives": negative,
                "hard_negatives": hard_negative,
                "hn_over_observed_negatives_pct": (
                    100.0 * hard_negative / negative if negative else 0.0
                ),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Directory containing <task>_prediction_standard_v2_1 folders.",
    )
    parser.add_argument("--tasks", nargs="+", default=["stroke", "ami", "aki"])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    rows = []
    for task in args.tasks:
        patients = args.data_root / f"{task}_prediction_standard_v2_1" / "patients_multihorizon.jsonl"
        if not patients.exists():
            raise FileNotFoundError(patients)
        rows.extend(audit(patients, task))

    fields = [
        "task",
        "horizon",
        "observed_positives",
        "observed_negatives",
        "hard_negatives",
        "hn_over_observed_negatives_pct",
    ]
    output = args.output
    if output is None:
        writer = csv.DictWriter(__import__("sys").stdout, fieldnames=fields)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = csv.DictWriter(output.open("w", newline=""), fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
