#!/usr/bin/env python3
"""Verified reuse when the ONLY training change is GT-BEHRT padding removal."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import torch

from src.bachmai_internal.data import save_json
from src.bachmai_internal.experiment import atomic_joblib, signature
from src.bachmai_internal.models import build_model
from src.bachmai_internal.training import baseline_features, infer, prepare
from src.bachmai_recurrence.io import digest


def prove_only_gt_forward_changed(old, new):
    a = ast.parse(old)
    b = ast.parse(new)
    olddefs = {
        x.name: x for x in a.body if isinstance(x, (ast.ClassDef, ast.FunctionDef))
    }
    newdefs = {
        x.name: x for x in b.body if isinstance(x, (ast.ClassDef, ast.FunctionDef))
    }
    assert set(newdefs) - set(olddefs) == {"packed_graph_forward"}
    for name, node in olddefs.items():
        current = copy.deepcopy(newdefs[name])
        if name == "SequenceAdapter":

            def forward(node):
                return next(
                    x
                    for x in node.body
                    if isinstance(x, ast.FunctionDef) and x.name == "forward"
                )

            def branch(node):
                return next(
                    x
                    for x in ast.walk(node)
                    if isinstance(x, ast.If)
                    and isinstance(x.test, ast.Compare)
                    and any(
                        isinstance(c, ast.Constant) and c.value == "gt_behrt"
                        for c in x.test.comparators
                    )
                )

            oldbranch = branch(forward(node))
            newbranch = branch(forward(current))
            assert len(newbranch.body) == len(oldbranch.body)
            assert "packed_graph_forward" in ast.unparse(newbranch.body[0])
            newbranch.body[0] = copy.deepcopy(oldbranch.body[0])
        assert ast.dump(node) == ast.dump(current), f"Unapproved model change: {name}"


def migrate(source, destination):
    source = Path(source)
    destination = Path(destination)
    old = json.loads((source / "run_identity.json").read_text())
    new = json.loads((destination / "run_identity.json").read_text())
    a = {k: v for k, v in old["config"].items() if k != "output"}
    b = {k: v for k, v in new["config"].items() if k != "output"}
    if a != b or old["dataset_manifest"] != new["dataset_manifest"]:
        raise ValueError("Design or source changed")
    changed = {p for p in old["sources"] if old["sources"][p] != new["sources"].get(p)}
    if changed != {"src/bachmai_internal/models.py"}:
        raise ValueError("Changes exceed the approved padding-only migration")
    previous = source / "code_snapshot/src/bachmai_internal/models.py"
    if digest(previous) != old["sources"]["src/bachmai_internal/models.py"]:
        raise ValueError("Missing exact original model source")
    prove_only_gt_forward_changed(
        previous.read_text(), Path("src/bachmai_internal/models.py").read_text()
    )
    packet = joblib.load(destination / "restricted/worker_inputs.joblib")
    data = packet["data"]
    cache = packet["cache"]
    meta = packet["meta"]
    cfg = new["config"]
    torch.set_num_threads(cfg["threads"])
    device = "cuda" if torch.cuda.is_available() and cfg["device"] == "cuda" else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_memory_fraction"])
    completed = []
    replays = 0
    for path in sorted((source / "restricted/jobs").glob("*.joblib")):
        obj = joblib.load(path)
        name = obj["model"]
        mode = obj["mode"]
        fold = obj["fold"]
        if name == "gt_behrt":
            raise ValueError("Changed GT-BEHRT must be freshly trained")
        directory = source / "restricted/stages" / f"{mode}__{name}__fold{fold}"
        for stage in sorted(directory.glob("*.joblib")):
            result = joblib.load(stage)
            if result["run_id"] != old["run_id"]:
                raise ValueError("Original stage identity mismatch")
            train = np.asarray(result["preprocessor"]["train_samples"])
            index = {s: i for i, s in enumerate(data["sample_ids"])}
            test = np.array([index[s] for s in result["test_ids"]])
            f = prepare(data, cache, meta, train, cfg, name)
            if signature(f) != result["preprocessor"]:
                raise ValueError("Preprocessing changed")
            if name.endswith("_lr"):
                score = result["state"].decision_function(
                    baseline_features(f, mode, name)[test]
                )
            else:
                model = build_model(name, f, cfg, result["param"]["hidden"]).to(device)
                model.load_state_dict(result["state"], strict=True)
                score, gate, availability = infer(model, f, test, mode, cfg, device)
                del model
                if not np.allclose(
                    gate, result["gate"], atol=2e-5, rtol=1e-4, equal_nan=True
                ) or not np.array_equal(availability, result["available"]):
                    raise ValueError("Mechanism output changed")
            if not np.allclose(score, result["logit"], rtol=1e-4, atol=2e-5):
                raise ValueError("Prediction changed; stage cannot be reused")
            replays += 1
            result["original_run_id"] = old["run_id"]
            result["original_checkpoint_sha256"] = digest(stage)
            result["run_id"] = new["run_id"]
            dest = destination / stage.relative_to(source)
            atomic_joblib(dest, result)
        obj["original_run_id"] = old["run_id"]
        obj["original_checkpoint_sha256"] = digest(path)
        obj["run_id"] = new["run_id"]
        for result in obj["final"]:
            result["original_run_id"] = old["run_id"]
            result["run_id"] = new["run_id"]
        atomic_joblib(destination / path.relative_to(source), obj)
        completed.append(
            {"model": name, "mode": mode, "fold": fold, "original_sha256": digest(path)}
        )
        print(
            "Verified and reused",
            len(completed),
            name,
            mode,
            fold + 1,
            "stage replays",
            replays,
            flush=True,
        )
    save_json(
        destination / "verified_padding_migration.json",
        {
            "status": "passed",
            "original_run_id": old["run_id"],
            "new_run_id": new["run_id"],
            "allowed_change": "GT-BEHRT removes masked graph/node padding and adds activation recomputation; legacy source classes unchanged",
            "ast_other_paths_identical": True,
            "all_reused_stage_predictions_replayed": True,
            "stage_replays": replays,
            "model_fold_jobs": completed,
            "gt_behrt_reused": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="results/bachmai_haced_internal_v2")
    p.add_argument("--destination", default="results/bachmai_haced_internal_v3")
    a = p.parse_args()
    migrate(a.source, a.destination)
