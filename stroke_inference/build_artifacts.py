"""Recreate the exact fold-1 lab normalisation artifact without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.haced.benchmark import _lab_numeric_value


def build(config_path: Path, output_path: Path, root: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data = config["data"]
    names = list(data["lab_names"])
    name_to_idx = {name: i for i, name in enumerate(names)}
    split = json.loads((root / config["cv"]["split_path"]).read_text(encoding="utf-8"))
    train_patients = set(map(int, split["patients"]["train"]))
    sums = np.zeros(len(names), dtype=np.float64)
    sq_sums = np.zeros(len(names), dtype=np.float64)
    counts = np.zeros(len(names), dtype=np.int64)
    rows = 0
    with (root / data["patients_jsonl"]).open("rb") as handle:
        for line in handle:
            rec = json.loads(line)
            if int(rec["patient_id"]) not in train_patients:
                continue
            if data.get("drop_all_zero_mask", True) and not any(
                int(rec.get("label_masks", {}).get(key, 1)) for key in data["label_keys"]
            ):
                continue
            visits = rec.get("input_visits", [])
            if not visits:
                continue
            rows += 1
            max_visits = int(data["max_visits"])
            visits = visits[-max_visits:] if data["visit_truncation"] == "tail" else visits[:max_visits]
            for visit in visits:
                for lab in visit.get("labs", visit.get("lab_values", [])):
                    idx = name_to_idx.get(str(lab.get("name", "")).strip())
                    if idx is None:
                        continue
                    value = _lab_numeric_value(lab, "value")
                    if value is None:
                        continue
                    sums[idx] += value
                    sq_sums[idx] += value * value
                    counts[idx] += 1
    mean = np.zeros(len(names), dtype=np.float32)
    std = np.ones(len(names), dtype=np.float32)
    valid = counts > 0
    mean[valid] = (sums[valid] / counts[valid]).astype(np.float32)
    var = np.maximum((sq_sums[valid] / counts[valid]) - np.square(mean[valid].astype(np.float64)), 0.0)
    std[valid] = np.sqrt(var).astype(np.float32)
    std[std < 1e-6] = 1.0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({
        "source": "MIMIC-IV stroke v2.1, fixed split fold 1 train only",
        "train_samples": rows,
        "lab_names": names,
        "value_key": "value",
        "mean": mean.tolist(),
        "std": std.tolist(),
        "counts": counts.tolist(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", type=Path, default=Path("configs/haced_stroke.yaml"))
    parser.add_argument("--output", type=Path, default=Path("stroke_inference/artifacts/lab_stats.json"))
    args = parser.parse_args()
    build(args.root / args.config, args.root / args.output, args.root)
