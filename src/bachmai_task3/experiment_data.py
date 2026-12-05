"""Read the audited landmark release through its predictor and label allowlists."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.bachmai_internal.data import project_visit
from src.bachmai_recurrence.io import digest, instant, read_jsonl

from .build import FEATURE_PATH, POLICY, unique_by
from .cohort import COHORTS, PLANNED_MODEL_HORIZONS, PROFILES


def load_release(cfg):
    root = Path(cfg["dataset"])
    manifest_path = root / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "complete" or manifest["scope"] != "full":
        raise ValueError("A complete Task 3 release is required")
    for name, checksum in manifest["artifact_sha256"].items():
        if digest(root / name) != checksum:
            raise ValueError(f"Task 3 checksum mismatch: {name}")
    cohort, profile = cfg["cohort"], cfg["label_profile"]
    horizons = cfg["horizons_days"]
    if (
        cohort not in COHORTS
        or profile not in PROFILES
        or tuple(horizons) != PLANNED_MODEL_HORIZONS
        or horizons != manifest["planned_head_days"]
    ):
        raise ValueError("Unregistered Task 3 cohort, profile or model horizons")
    samples = list(read_jsonl(root / "cohorts" / f"{cohort}.jsonl"))
    outcomes = unique_by(read_jsonl(root / "restricted/outcomes.jsonl"), "sample_id")
    views = unique_by(read_jsonl(root / FEATURE_PATH), "encounter_id")
    ids = sorted({e for s in samples for e in s["input_encounter_ids"]})
    index_of = {e: i for i, e in enumerate(ids)}
    upstream = Path(manifest["source_release"])
    source_manifest = upstream / "dataset_manifest.json"
    if digest(source_manifest) != manifest["source_manifest_sha256"]:
        raise ValueError("Upstream release identity changed")
    canonical_path = upstream / "encounters.jsonl.gz"
    if (
        digest(canonical_path)
        != json.loads(source_manifest.read_text())["artifact_sha256"][
            "encounters.jsonl.gz"
        ]
    ):
        raise ValueError("Upstream encounter chronology changed")
    canon = {
        r["encounter_id"]: r
        for r in read_jsonl(canonical_path)
        if r["encounter_id"] in index_of
    }
    visits = [project_visit(views[e]["modalities"]) for e in ids]

    shape = (len(samples), len(horizons))
    y = np.zeros(shape, np.float32)
    mask = np.zeros(shape, bool)
    candidate = np.zeros(shape, bool)
    context = {}
    row_of = {s["sample_id"]: i for i, s in enumerate(samples)}
    for r in read_jsonl(root / "restricted/ranking_candidates.jsonl"):
        if r["cohort"] != cohort or r["label_profile"] != profile:
            continue
        i, h = row_of[r["sample_id"]], horizons.index(r["horizon_days"])
        yrow = outcomes[r["sample_id"]]["horizons"][str(r["horizon_days"])][profile]
        if (
            candidate[i, h]
            or not yrow["mask"]
            or yrow["label"] != r["label"]
            or r["patient_id"] != samples[i]["patient_id"]
            or r["hardness"] != "unscored_training_candidate"
        ):
            raise ValueError("Invalid Task 3 ranking metadata")
        candidate[i, h] = True
        ctx = r["context"]
        context[i] = (
            ctx["documented_stroke_context"],
            ctx["index_stroke_supported"],
            ctx["history_length_band"],
        )

    sequences, times, innovations = [], [], []
    reported_groups = []
    for i, s in enumerate(samples):
        sid = s["sample_id"]
        pid = s["patient_id"]
        eids = s["input_encounter_ids"]
        end = instant(s["index_time"])
        o = outcomes[sid]
        if (
            o["cohort"] != cohort
            or o["patient_id"] != pid
            or s["cv_group_id"] != pid
            or s["input_view"] != FEATURE_PATH
            or s["feature_policy"] != POLICY
            or not eids
            or s["index_encounter_id"] != eids[-1]
            or len(set(eids)) != len(eids)
        ):
            raise ValueError("Invalid Task 3 sample linkage")
        chronology = [canon[e]["encounter"] for e in eids]
        starts = [instant(r["start_time"]) for r in chronology]
        ends = [instant(r["end_time"]) for r in chronology]
        if (
            any(
                views[e]["patient_id"] != pid or canon[e]["patient_id"] != pid
                for e in eids
            )
            or any(
                a is None or b is None or a > b
                for a, b in zip(starts, ends, strict=True)
            )
            or ends != sorted(ends)
            or ends[-1] != end
            or any(e >= starts[-1] for e in ends[:-1])
        ):
            raise ValueError("Task 3 predictor chronology or patient leakage")
        recency = [(end - t).total_seconds() / 86400 for t in ends]
        if recency != s["input_days_before_index"]:
            raise ValueError("Task 3 recency disagrees with released times")
        sequences.append([index_of[e] for e in eids])
        times.append([recency[0] - r for r in recency])
        innovations.append(
            [False] + [a < b for a, b in zip(ends[:-1], starts[1:], strict=True)]
        )
        reported_groups.append(pid)
        for h, days in enumerate(horizons):
            state = o["horizons"][str(days)][profile]
            value = state["label"]
            if state["mask"] != int(value is not None) or value not in {None, 0, 1}:
                raise ValueError("Invalid Task 3 horizon mask")
            if value is not None:
                if state["event_encounter_id"] in eids:
                    raise ValueError("Future endpoint appears in predictor history")
                y[i, h], mask[i, h] = value, True

    if len(set(reported_groups)) != len(samples) or len(row_of) != len(samples):
        raise ValueError(
            "Task 3 requires one sample per patient in the selected cohort"
        )
    return {
        "visits": visits,
        "visit_ids": ids,
        "sequences": sequences,
        "times": times,
        "innovation_masks": innovations,
        "y": y,
        "mask": mask,
        "groups": np.asarray(reported_groups),
        "sample_ids": np.asarray([s["sample_id"] for s in samples]),
        "context": context,
        "candidate": candidate,
        "manifest_sha256": digest(manifest_path),
    }


def split_rows(y, mask, groups, n_splits, seed):
    """Stratify the joint observed-label/missingness pattern by patient."""
    strata = ((np.where(mask, y, 2).astype(int)) * (3 ** np.arange(y.shape[1]))).sum(1)
    splits = list(
        StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
            np.zeros(len(y)),
            strata,
            groups,
        )
    )
    for train, test in splits:
        if set(groups[train]) & set(groups[test]):
            raise ValueError("A patient crossed partitions")
        for part in (train, test):
            for h in range(y.shape[1]):
                if np.unique(y[part[mask[part, h]], h]).size != 2:
                    raise ValueError(
                        "Both labels are required in each partition and horizon"
                    )
    if not np.array_equal(
        np.sort(np.concatenate([test for _, test in splits])), np.arange(len(y))
    ):
        raise ValueError("Invalid grouped partition coverage")
    return splits


def index_only(data):
    return {
        **data,
        "sequences": [s[-1:] for s in data["sequences"]],
        "times": [[0.0] for _ in data["sequences"]],
        "innovation_masks": [[False] for _ in data["sequences"]],
    }
