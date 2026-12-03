#!/usr/bin/env python3
"""Recalibrate a completed run without retraining or changing fitted weights."""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import torch

from src.bachmai_internal.data import save_json
from src.bachmai_internal.experiment import atomic_joblib
from src.bachmai_internal.training import calibrate
from src.bachmai_recurrence.io import digest


def prove_only_calibration_changed(original, current):
    a, b = ast.parse(original), ast.parse(current)
    old = next(
        x for x in a.body if isinstance(x, ast.FunctionDef) and x.name == "calibrate"
    )
    for i, node in enumerate(b.body):
        if isinstance(node, ast.FunctionDef) and node.name == "calibrate":
            b.body[i] = copy.deepcopy(old)
    if ast.dump(a) != ast.dump(b):
        raise ValueError("A training operation outside calibration changed")


def fitted_payload(saved):
    h = hashlib.sha256()

    def array(value):
        a = np.ascontiguousarray(value)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())

    state = saved["state"]
    if isinstance(state, dict):
        for name, value in sorted(state.items()):
            h.update(name.encode())
            if not torch.is_tensor(value):
                raise ValueError("Unexpected state dictionary value")
            array(value.detach().cpu().numpy())
    else:
        h.update(joblib.hash(state).encode())
    for name in ["logit", "gate", "available"]:
        array(saved[name])
    h.update(json.dumps(saved["preprocessor"], sort_keys=True).encode())
    return h.hexdigest()


def migrate(source, destination):
    source, destination = Path(source), Path(destination)
    old = json.loads((source / "run_identity.json").read_text())
    new = json.loads((destination / "run_identity.json").read_text())
    status = json.loads((source / "status.json").read_text())
    if status["status"] != "complete" or status.get("failures"):
        raise ValueError("Source training did not finish successfully")
    if set(old["sources"]) != set(new["sources"]):
        raise ValueError("Source set changed")
    changed = {p for p in old["sources"] if old["sources"][p] != new["sources"][p]}
    if changed != {"src/bachmai_internal/training.py"}:
        raise ValueError("Only calibration is eligible for this migration")
    for key in ["dataset_manifest", "packages", "python"]:
        if old[key] != new[key]:
            raise ValueError(f"Protocol changed: {key}")
    if {k: v for k, v in old["config"].items() if k != "output"} != {
        k: v for k, v in new["config"].items() if k != "output"
    }:
        raise ValueError("Experimental design changed")
    original = source / "code_snapshot/src/bachmai_internal/training.py"
    if digest(original) != old["sources"]["src/bachmai_internal/training.py"]:
        raise ValueError("Exact original training source is unavailable")
    prove_only_calibration_changed(
        original.read_text(), Path("src/bachmai_internal/training.py").read_text()
    )
    data = joblib.load(destination / "restricted/worker_inputs.joblib")["data"]
    stages = 0
    jobs = []
    corrections = []
    for path in sorted((source / "restricted/jobs").glob("*.joblib")):
        obj = joblib.load(path)
        if obj["run_id"] != old["run_id"]:
            raise ValueError("Source checkpoint identity mismatch")
        for stage in sorted(
            (source / "restricted/stages" / path.stem).glob("*.joblib")
        ):
            result = joblib.load(stage)
            if result["run_id"] != old["run_id"]:
                raise ValueError("Source stage identity mismatch")
            before = fitted_payload(result)
            result["calibration_source_run_id"] = old["run_id"]
            result["calibration_source_checkpoint_sha256"] = digest(stage)
            result["run_id"] = new["run_id"]
            target = destination / stage.relative_to(source)
            atomic_joblib(target, result)
            if fitted_payload(joblib.load(target)) != before:
                raise ValueError("A fitted state or raw prediction changed")
            stages += 1
        selected = max(obj["trials"], key=lambda x: x["inner_average_precision"])
        revised = calibrate(selected["inner_logits"], data["y"][obj["train"]])
        if any(abs(revised[k] - obj["calibration"][k]) > 1e-12 for k in revised):
            corrections.append(
                {
                    "model": obj["model"],
                    "mode": obj["mode"],
                    "fold": obj["fold"],
                    "original": obj["calibration"],
                    "corrected": revised,
                }
            )
        obj["calibration"] = revised
        obj["calibration_source_run_id"] = old["run_id"]
        obj["calibration_source_checkpoint_sha256"] = digest(path)
        obj["run_id"] = new["run_id"]
        fingerprints = [fitted_payload(r) for r in obj["final"]]
        for result in obj["final"]:
            result["calibration_source_run_id"] = old["run_id"]
            result["run_id"] = new["run_id"]
        target = destination / path.relative_to(source)
        atomic_joblib(target, obj)
        if [fitted_payload(r) for r in joblib.load(target)["final"]] != fingerprints:
            raise ValueError("A final model changed")
        jobs.append({"checkpoint": path.name, "source_sha256": digest(path)})
        print(
            "Verified fitted payloads and recalibrated",
            len(jobs),
            "/",
            status["jobs_total"],
            flush=True,
        )
    if len(jobs) != status["jobs_total"]:
        raise ValueError("Not all completed jobs were retained")
    shutil.copy2(
        source / "verified_padding_migration.json",
        destination / "verified_padding_migration.json",
    )
    save_json(
        destination / "verified_calibration_migration.json",
        {
            "status": "passed",
            "original_run_id": old["run_id"],
            "new_run_id": new["run_id"],
            "allowed_change": "Nonnegative calibration boundary resets intercept to training prevalence; all fitting functions unchanged",
            "ast_training_operations_unchanged": True,
            "fitted_payloads_identical": True,
            "stage_payloads_verified": stages,
            "model_fold_jobs": len(jobs),
            "calibration_corrections": corrections,
            "source_jobs": jobs,
            "independent_full_replay_required": True,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="results/bachmai_haced_internal_v3")
    p.add_argument("--destination", default="results/bachmai_haced_internal_v4")
    a = p.parse_args()
    migrate(a.source, a.destination)
