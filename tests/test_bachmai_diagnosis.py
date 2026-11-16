import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tools.run_bachmai_diagnosis import (
    checked_splits,
    extract_input,
    metrics,
    model_spec,
    patient_bootstrap,
)


def test_patient_group_split_never_crosses_train_test():
    groups = np.repeat(np.arange(30), 2)
    y = np.tile([0, 1], 30)
    splits = checked_splits(y, groups, 5, 123)
    assert all(not (set(groups[a]) & set(groups[b])) for a, b in splits)
    assert sorted(np.concatenate([b for _, b in splits]).tolist()) == list(
        range(len(y))
    )


def test_extraction_filters_supervision_identity_and_deduplicates():
    encounter = {
        "clinical_notes": {"records": [{"text": "Weakness"}, {"text": "Weakness"}]},
        "clinical_history": {"records": [{"text": "Old stroke"}]},
        "demographics": {
            "age_at_encounter_years": 60,
            "recorded_sex": "female",
            "as_of_time": "2026-01-01",
        },
    }
    sample = {
        "inputs": {"encounters": [encounter]},
        "label": 1,
        "metadata": {"patient_id": "secret"},
    }
    feature = extract_input(sample)
    assert feature == {"text": "Old stroke\nWeakness", "age": 60.0, "sex": "female"}


def test_model_pipeline_accepts_unknown_age_and_sex():
    cfg = {
        "seed": 1,
        "max_word_features": 100,
        "max_char_features": 100,
        "models": {"word_char_demographics_lr": {"C": [1.0]}},
    }
    x = pd.DataFrame(
        {
            "text": ["đau đầu", "yếu tay", "đau đầu", "yếu tay"],
            "age": [np.nan, 70, 60, 50],
            "sex": ["unknown", "male", "female", "male"],
        }
    )
    pipeline, _ = model_spec("word_char_demographics_lr", cfg)
    pipeline.fit(x, np.array([0, 1, 0, 1]))
    assert pipeline.predict_proba(x).shape == (4, 2)


def test_metrics_match_known_confusion():
    m = metrics(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.8, 0.7, 0.9]), np.array([0, 1, 0, 1])
    )
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    assert m["recall"] == 0.5 and m["specificity"] == 0.5


def test_patient_bootstrap_is_reproducible_and_valid():
    y = np.tile([0, 1], 30)
    score = np.linspace(0, 1, len(y))
    groups = np.repeat(np.arange(30), 2)
    a = patient_bootstrap(y, score, groups, 50, 1)
    assert a == patient_bootstrap(y, score, groups, 50, 1)
    assert 0 <= a["auroc_ci_low"] <= a["auroc_ci_high"] <= 1


def test_output_lock_rejects_second_process_without_changing_status(tmp_path):
    out = tmp_path / "locked"
    out.mkdir()
    status = out / "status.json"
    status.write_text('{"status":"complete"}')
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p = subprocess.run(
            [
                sys.executable,
                "tools/run_bachmai_diagnosis.py",
                "--smoke",
                "--output",
                str(out),
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=30,
        )
    assert p.returncode == 2
    assert json.loads(status.read_text())["status"] == "complete"


def test_interrupt_and_resume_real_smoke(tmp_path):
    if not Path("data/clean/bachmai_recurrence/v2_2_3/dataset_manifest.json").exists():
        pytest.skip("Full local dataset unavailable")
    cfg = yaml.safe_load(Path("configs/bachmai_current_diagnosis.yaml").read_text())
    cfg["models"] = {"demographics_lr": cfg["models"]["demographics_lr"]}
    cfg["bootstrap_iterations"] = 20
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "run"
    cmd = [
        sys.executable,
        "tools/run_bachmai_diagnosis.py",
        "--config",
        str(config),
        "--smoke",
        "--output",
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        until = time.monotonic() + 40
        while (
            not (out / "status.json").exists()
            and proc.poll() is None
            and time.monotonic() < until
        ):
            time.sleep(0.1)
        assert (out / "status.json").exists(), "Experiment did not start"
        proc.send_signal(signal.SIGINT)
        assert proc.wait(timeout=30) == 128 + signal.SIGINT
        assert json.loads((out / "status.json").read_text())["status"] == "interrupted"
        assert os.stat(out / "restricted").st_mode & 0o777 == 0o700
        resumed = subprocess.run(
            cmd, capture_output=True, check=False, text=True, timeout=90
        )
        assert resumed.returncode == 0, resumed.stderr
        assert json.loads((out / "status.json").read_text())["status"] == "complete"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_resume_reuses_completed_fold_after_sigterm(tmp_path):
    if not Path("data/clean/bachmai_recurrence/v2_2_3/dataset_manifest.json").exists():
        pytest.skip("Full local dataset unavailable")
    cfg = yaml.safe_load(Path("configs/bachmai_current_diagnosis.yaml").read_text())
    cfg["models"] = {"word_char_svm": cfg["models"]["word_char_svm"]}
    cfg["bootstrap_iterations"] = 20
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "run"
    cmd = [
        sys.executable,
        "tools/run_bachmai_diagnosis.py",
        "--config",
        str(config),
        "--smoke",
        "--output",
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        until = time.monotonic() + 60
        status_path = out / "status.json"
        while time.monotonic() < until and proc.poll() is None:
            if (
                status_path.exists()
                and json.loads(status_path.read_text()).get("completed_folds") == 1
            ):
                break
            time.sleep(0.02)
        assert (
            proc.poll() is None
            and json.loads(status_path.read_text())["completed_folds"] == 1
        )
        checkpoint = out / "restricted/folds/word_char_svm_fold0.joblib"
        before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == 128 + signal.SIGTERM
        assert json.loads(status_path.read_text())["status"] == "interrupted"
        resumed = subprocess.run(
            cmd, capture_output=True, check=False, text=True, timeout=120
        )
        assert resumed.returncode == 0, resumed.stderr
        assert "Reusing word_char_svm fold 1" in resumed.stdout
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == before
        assert json.loads(status_path.read_text())["status"] == "complete"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
