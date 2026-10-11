"""Reproduce the selected HACED fold's lab normalization from its train patients."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

import numpy as np

from run_haced import apply_cv_profile, deep_merge
from src.haced.benchmark import load_haced_bundle, resolve_lab_stats, select_records_view
from src.haced.cv import iter_grouped_cv_splits


def build(
    config_path: Path,
    output_path: Path,
    root: Path,
    *,
    experiment: str = "scratch_phobert",
    fold_id: int = 1,
) -> dict:
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if experiment not in base.get("experiments", {}):
        raise ValueError(f"Unknown experiment: {experiment}")
    config = deep_merge(base, base["experiments"][experiment])
    apply_cv_profile(config, "five_fold")
    if config["data"].get("lab_stats_json"):
        raise ValueError("Expected train-fold lab statistics, not a configured source artifact")
    bundle = load_haced_bundle(config)
    if bundle.y_masks is None:
        raise ValueError("Expected multi-horizon label masks")
    folds = iter_grouped_cv_splits(
        y=bundle.y_raw.astype(np.float32),
        groups=bundle.groups,
        n_folds=int(config["cv"]["n_folds"]),
        val_ratio=float(config["cv"]["val_ratio"]),
        random_state=int(config["cv"]["random_state"]),
        strategy=str(config["cv"]["strategy"]),
        split_path=config["cv"].get("split_path"),
        masks=bundle.y_masks.astype(np.float32),
    )
    fold = next((item for item in folds if item.fold_id == fold_id), None)
    if fold is None:
        raise ValueError(f"Fold {fold_id} does not exist")
    train_records = select_records_view(bundle.records, fold.train_idx)
    mean, std, counts = resolve_lab_stats(
        config, train_records, bundle.lab_names, value_key=bundle.lab_value_key,
    )
    payload = {
        "source": "internal_stroke_admission_v3",
        "experiment": experiment,
        "cv_profile": "five_fold",
        "fold_id": fold_id,
        "train_samples": len(fold.train_idx),
        "lab_names": bundle.lab_names,
        "value_key": bundle.lab_value_key,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "counts": counts.tolist(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", type=Path, default=Path("configs/haced_stroke_internal_admission.yaml"))
    parser.add_argument("--output", type=Path, default=Path("stroke_inference/artifacts/lab_stats_phobert_fold_1.json"))
    parser.add_argument("--experiment", default="scratch_phobert")
    parser.add_argument("--fold", type=int, default=1)
    args = parser.parse_args()
    root = args.root.resolve()
    build(root / args.config, root / args.output, root, experiment=args.experiment, fold_id=args.fold)
