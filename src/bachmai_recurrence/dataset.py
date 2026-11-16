"""Model-independent loading through the task's input allowlist, not raw labels."""

from __future__ import annotations

import json
from pathlib import Path

from .io import digest, read_jsonl
from .pipeline import DIAGNOSIS, HISTORY


def _clinical_payload(value):
    if isinstance(value, dict):
        return {
            k: _clinical_payload(v)
            for k, v in value.items()
            if k
            not in {
                "record_id",
                "evidence_ids",
                "source_fields",
                "record_origin",
                "availability_basis",
            }
        }
    if isinstance(value, list):
        return [_clinical_payload(v) for v in value]
    return value


def iter_samples(dataset_dir, task, *, verify=True):
    """Yield inputs and supervision separately; no fitted preprocessing or splits.

    Linkage IDs are returned as metadata, never merged into the modalities.
    ``verify`` checks all exported artifacts before the first sample is emitted.
    """
    if task not in (DIAGNOSIS, HISTORY):
        raise ValueError("Unknown recurrence task")
    root = Path(dataset_dir)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Dataset was not published successfully")
    if verify:
        for name, expected in manifest["artifact_sha256"].items():
            if digest(root / name) != expected:
                raise ValueError("Dataset checksum mismatch: " + name)
    view = "diagnosis_assessment" if task == DIAGNOSIS else "history_completed"
    features = {
        r["encounter_id"]: r
        for r in read_jsonl(root / "feature_views" / (view + ".jsonl.gz"))
    }
    labels = {r["label_id"]: r for r in read_jsonl(root / "encounter_labels.jsonl")}
    for sample in read_jsonl(root / "tasks" / task / "samples.jsonl"):
        if sample["input_view"] != view or not sample["input_encounter_ids"]:
            raise ValueError("Invalid input view or empty sequence")
        if (
            task == HISTORY
            and sample["target_encounter_id"] in sample["input_encounter_ids"]
        ):
            raise ValueError("Target encounter leaked into history")
        label = labels[sample["label_id"]]
        if (
            type(sample["label"]) is not int
            or sample["label"] not in (0, 1)
            or sample["label"] != label["label"]
        ):
            raise ValueError("Sample supervision differs from shared labels")
        sequence = []
        for eid in sample["input_encounter_ids"]:
            record = features[eid]
            if record["patient_id"] != sample["patient_id"]:
                raise ValueError("Cross-patient input")
            sequence.append(_clinical_payload(record["modalities"]))
        yield {
            "inputs": {
                "encounters": sequence,
                "days_before_index": sample.get(
                    "days_from_history_discharge_to_index", [0.0]
                ),
            },
            "label": sample["label"],
            "metadata": {
                k: sample[k]
                for k in (
                    "sample_id",
                    "patient_id",
                    "cv_group_id",
                    "target_encounter_id",
                    "index_time",
                )
            },
        }
