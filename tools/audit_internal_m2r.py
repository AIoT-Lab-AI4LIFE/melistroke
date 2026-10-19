#!/usr/bin/env python3
"""Audit derived event-time supervision without rebuilding/changing the cohort."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.haced.benchmark import load_haced_bundle
from src.haced.clinical_features import file_sha, save_json, validate_history
from src.haced.event_time import fit_event_time_contract, interval_supervision
from tools.evaluate_multihorizon_checkpoint import _load_config, _find_haced_fold


def audit(config_path, output_dir):
    cfg, _ = _load_config(config_path, "m2r_event_time", None, None, "five_fold")
    b = load_haced_bundle(cfg)
    horizons = cfg["task"]["horizons_days"]
    for i, record in enumerate(b.records):
        validate_history(record, record["input_visits"])
        interval_supervision(record, b.y_raw[i], b.y_masks[i], horizons)
    folds = []
    for i in range(1, 6):
        f, _ = _find_haced_fold(cfg, b.y_raw, b.groups, i, b.y_masks)
        groups = [set(b.groups[idx]) for idx in (f.train_idx, f.val_idx, f.test_idx)]
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            raise ValueError("Patient leakage.")
        train = SimpleNamespace(records=[b.records[int(j)] for j in f.train_idx],
            labels=b.y_raw[f.train_idx], label_masks=b.y_masks[f.train_idx], max_visits=b.max_visits)
        contract = fit_event_time_contract(train, horizons)
        folds.append({"fold": i, "train": len(f.train_idx), "val": len(f.val_idx), "test": len(f.test_idx), **contract})
        print(f"Fold {i}: TRAIN observed={contract['observed']}; positive={contract['positive']}", flush=True)
    result = {"cohort_sha256": file_sha(cfg["data"]["patients_jsonl"]),
        "fold_manifest_sha256": file_sha(cfg["cv"]["fold_manifest_path"]),
        "samples": len(b.records), "patients": len(set(b.groups)), "folds": folds,
        "cohort_or_labels_modified": False, "fit_partition": "train",
        "caution": "Very few delayed 0-7d positives. Last in-system contact is not proof of outside-hospital event ascertainment."}
    save_json(Path(output_dir) / "audit.json", result)
    print(f"Audit complete: {output_dir}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/haced_stroke_internal_admission.yaml")
    p.add_argument("--output-dir", default="results/haced/stroke_internal_admission_v3/m2r_preflight")
    args = p.parse_args()
    audit(args.config, args.output_dir)
