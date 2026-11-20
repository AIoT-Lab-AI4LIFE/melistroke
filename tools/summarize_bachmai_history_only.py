#!/usr/bin/env python3
"""Aggregate history-only out-of-fold scores by history length and delivery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml
from run_bachmai_diagnosis import metrics

from src.bachmai_recurrence.io import read_jsonl


def summarize(root, config):
    root = Path(root)
    paths = [root / "no_index_gap", root / "history_only_sequences"]
    for p in paths:
        if json.loads((p / "validation.json").read_text())["status"] != "passed":
            raise ValueError("Both history-only audits must pass")
    cfg = yaml.safe_load(Path(config).read_text())
    data = Path(cfg["dataset"])
    encounter_source = {
        r["encounter_id"]: r["batches"]
        for r in read_jsonl(data / "audit/restricted/source_metadata.jsonl")
    }
    sample_source = {
        r["sample_id"]: encounter_source[r["target_encounter_id"]]
        for r in read_jsonl(data / "tasks/history_to_current_recurrence/samples.jsonl")
    }
    frames = [pd.read_csv(p / "restricted/oof_predictions.csv") for p in paths]
    oof = pd.concat(frames, ignore_index=True)
    oof["source_batches"] = oof.sample_id.map(sample_source)
    if oof.source_batches.isna().any():
        raise ValueError("Missing source audit category")
    oof["history_group"] = oof.history_length.map(
        lambda x: "one_visit" if x == 1 else "multiple_visits"
    )
    out = root / "history_only_analysis"
    out.mkdir(exist_ok=True)
    for dimension in ("history_group", "source_batches"):
        records = []
        for (name, group), frame in oof.groupby(["model", dimension], sort=False):
            if frame.label.nunique() == 2:
                records.append(
                    {
                        "model": name,
                        dimension: group,
                        **metrics(
                            frame.label.to_numpy(),
                            frame.score.to_numpy(),
                            frame.prediction.to_numpy(),
                        ),
                    }
                )
        pd.DataFrame(records).to_csv(out / f"{dimension}_metrics.csv", index=False)
    print("History-only subgroup summaries:", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/bachmai_history_prediction_v1")
    p.add_argument("--config", default="configs/bachmai_history_prediction.yaml")
    a = p.parse_args()
    summarize(a.output, a.config)
