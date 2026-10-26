"""Stronger-readout regression tests; clinical datasets are never modified."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from tools.test_internal_head_probe import partition
from tools.run_internal_head_probe import load_npz, run_fold, save_cache, summarize
from tools.run_internal_head_regularization import (
    check_reference_calibration, file_sha, load_reference_head, main,
    partition_diagnostics, preflight_reference, resolve_settings, smoke_subset,
)
from src.haced.head_probe import FrozenLinearHead

KEYS = ["stroke_7d", "stroke_30d", "stroke_90d"]


def config(tmp_path):
    base = {"run_name": "original", "source_experiment": "m1_time_struct",
            "checkpoint_template": str(tmp_path/"m1/models/fold_{fold}.pth"), "folds": [1, 2, 3, 4, 5],
            "c_grid": [.01, .1], "max_iter": 2000, "tolerance": 1e-6,
            "selection": "validation_macro_AUPRC", "class_weight": None}
    extension = {"run_name": "strong", "reference_run": str(tmp_path/"original"),
                 "folds": [1, 2, 3, 4, 5], "c_grid": [.0001, .001, .01, .1]}
    return {"head_probe": base, "head_probe_regularization": extension}


def parts_for_fold(fold):
    start = fold*1000
    return {"train": partition(40, 5+fold, start), "val": partition(25, 6+fold, start+100),
            "test": partition(25, 7+fold, start+200)}


def build_reference(tmp_path, folds=(1,)):
    raw = config(tmp_path); reference = tmp_path/"original"; reference.mkdir()
    for fold in folds:
        parts = parts_for_fold(fold); signature = {"version": "fixture", "fold": fold}
        run_fold(parts, KEYS, raw["head_probe"], fold, reference, signature, [])
        for name, part in parts.items():
            save_cache(reference/f"representation_cache/fold_{fold}/{name}.npz", {"part": name}, part)
    (reference/"status.json").write_text(json.dumps({"complete_5fold": True, "smoke": False, "completed_folds": [1, 2, 3, 4, 5]}))
    (reference/"run_manifest.json").write_text(json.dumps({"settings": raw["head_probe"], "smoke": False}))
    return raw, reference


def test_settings_extend_only_regularization_and_leave_original_untouched(tmp_path):
    raw = config(tmp_path); before = deepcopy(raw)
    settings, reference = resolve_settings(raw)
    assert raw == before and settings["c_grid"] == [.0001, .001, .01, .1]
    assert settings["source_experiment"] == raw["head_probe"]["source_experiment"]
    assert reference == tmp_path/"original"


@pytest.mark.parametrize("grid", [[.001], [.01, .1], [.001, .01, .1, 1], [0, .01, .1], [np.nan, .01, .1]])
def test_invalid_or_uncontrolled_grid_rejected(tmp_path, grid):
    raw = config(tmp_path); raw["head_probe_regularization"]["c_grid"] = grid
    with pytest.raises(ValueError):
        resolve_settings(raw)


def test_cannot_change_backbone_or_selection_as_part_of_followup(tmp_path):
    raw = config(tmp_path); raw["head_probe_regularization"]["source_experiment"] = "other"
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_settings(raw)
    raw = config(tmp_path); raw["head_probe_regularization"]["selection"] = "test_AP"
    with pytest.raises(ValueError, match="validation_macro"):
        resolve_settings(raw)


def test_reference_replay_and_corrupted_state_rejected(tmp_path):
    raw, reference = build_reference(tmp_path)
    parts = parts_for_fold(1); signature = {"version": "fixture", "fold": 1}
    head, receipt = load_reference_head(reference, 1, signature, parts, KEYS)
    assert head.C == receipt["selected_C"]
    with pytest.raises(ValueError, match="provenance"):
        load_reference_head(reference, 1, {"version": "changed"}, parts, KEYS)
    path = reference/"models/linear_head_fold_1.npz"; path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="provenance"):
        load_reference_head(reference, 1, signature, parts, KEYS)


def test_reference_requires_full_run_and_all_caches(tmp_path):
    raw, reference = build_reference(tmp_path)
    with pytest.raises(FileNotFoundError, match="read-only cache"):
        preflight_reference(reference, raw["head_probe"])
    status = reference/"status.json"; status.write_text(json.dumps({"complete_5fold": False, "smoke": True}))
    with pytest.raises(ValueError, match="non-smoke"):
        preflight_reference(reference, raw["head_probe"])


def test_three_way_summary_diagnostics_and_original_calibration_replay(tmp_path):
    raw, reference = build_reference(tmp_path)
    settings, _ = resolve_settings(raw); parts = parts_for_fold(1); signature = {"version": "fixture", "fold": 1}
    original, receipt = load_reference_head(reference, 1, signature, parts, KEYS)
    output = tmp_path/"new"; output.mkdir()
    rows = run_fold(parts, KEYS, settings, 1, output, signature, [], reference_head=original, reference_receipt=receipt)
    assert len(rows) == 45
    assert set(rows.model) == {"SOURCE_M1", "LINEAR_PROBE", "ORIGINAL_PROBE"}
    check_reference_calibration(reference, output, 1)
    summarize(output, [1], True, include_original=True)
    budget = pd.read_csv(output/"budget_summary.csv")
    assert set(budget.model) == set(rows.model)
    assert budget[budget.fraction.eq(.2)].alerts.eq(5).all()
    assert not (output/"final_summary.json").exists()
    head = FrozenLinearHead.from_arrays(load_npz(output/"models/linear_head_fold_1.npz"))
    diagnostics = partition_diagnostics(parts, KEYS, head, original, 1)
    assert len(diagnostics) == 27
    assert set(diagnostics.partition) == {"train", "val", "test"}
    altered = json.loads((output/"original_probe_calibration/calibrator_fold_1.json").read_text())
    altered["validation_thresholds"]["RAW_VAL_F1/stroke_7d"] += .01
    (output/"original_probe_calibration/calibrator_fold_1.json").write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="replay changed"):
        check_reference_calibration(reference, output, 1)


def test_stronger_regularization_never_lowers_best_validation_AP(tmp_path):
    raw, reference = build_reference(tmp_path)
    settings, _ = resolve_settings(raw); output = tmp_path/"new"; output.mkdir()
    rows = run_fold(parts_for_fold(1), KEYS, settings, 1, output, {}, [])
    old = json.loads((reference/"models/linear_head_fold_1.json").read_text())
    new = json.loads((output/"models/linear_head_fold_1.json").read_text())
    best = lambda receipt: max(r["validation_macro_AUPRC"] for r in receipt["search"])
    assert best(new) >= best(old)-1e-8
    assert len(rows) == 30


def test_smoke_subset_is_label_independent_and_does_not_modify_full_cache():
    parts = parts_for_fold(1); before = deepcopy(parts)
    a = smoke_subset(parts, 8, 1)
    for part in parts.values():
        part["labels"] = 1-part["labels"]
    b = smoke_subset(parts, 8, 1)
    for name in a:
        np.testing.assert_array_equal(a[name]["idx"], b[name]["idx"])
        np.testing.assert_array_equal(a[name]["features"], b[name]["features"])
        assert len(a[name]["idx"]) == 8 and len(parts[name]["idx"]) == len(before[name]["idx"])


@pytest.mark.parametrize("smoke", [True, False])
def test_cli_five_folds_readonly_cache_and_correct_oof(tmp_path, monkeypatch, smoke):
    import tools.run_internal_head_regularization as runner
    import tools.evaluate_multihorizon_checkpoint as evaluator
    raw, reference = build_reference(tmp_path, range(1, 6))
    config_path = tmp_path/"config.yaml"; config_path.write_text(yaml.safe_dump(raw))
    hashes = {p.relative_to(reference): file_sha(p) for p in reference.rglob("*") if p.is_file()}
    def cached_extract(cfg, settings, fold, output, smoke_samples, logger, *, require_cache):
        assert output == reference and smoke_samples == 0 and require_cache is True
        return parts_for_fold(fold), KEYS, {"version": "fixture", "fold": fold}, []
    monkeypatch.setattr(runner, "extract_fold", cached_extract)
    monkeypatch.setattr(evaluator, "_load_config", lambda *a: ({"paths": {"root_output_dir": str(tmp_path)}}, "source"))
    argv = ["run_internal_head_regularization.py", "--config", str(config_path)]
    if smoke:
        argv += ["--smoke", "--smoke-samples", "12"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    output = tmp_path/("strong_smoke" if smoke else "strong")
    status = json.loads((output/"status.json").read_text())
    assert status["complete_5fold"] is (not smoke) and status["cache_recomputed"] is False
    assert status["completed_folds"] == [1, 2, 3, 4, 5]
    assert not (output/"representation_cache").exists()
    assert (output/"final_summary.json").exists() is (not smoke)
    if not smoke:
        oof = pd.read_csv(output/"oof_predictions.csv")
        assert len(oof) == 125 and oof.idx.is_unique
        expected = pd.read_csv(output/"calibration_diagnostic/exports/test/preds_fold_1.csv")
        actual = oof[oof.fold.eq(1)]
        np.testing.assert_allclose(actual.prob_stroke_7d, expected.prob_stroke_7d)
    assert hashes == {p.relative_to(reference): file_sha(p) for p in reference.rglob("*") if p.is_file()}
    main()  # Repeat is safe and deterministic; no --resume flag needed.
    receipt = json.loads((output/"models/linear_head_fold_1.json").read_text())
    assert receipt["test_used_for_selection"] is False


def test_real_config_retains_original_grid_and_same_source():
    raw = yaml.safe_load(Path("configs/haced_stroke_internal_admission.yaml").read_text())
    settings, reference = resolve_settings(raw)
    assert raw["head_probe"]["c_grid"] == [.001, .01, .1, 1.]
    assert settings["source_experiment"] == "m1_time_struct"
    assert settings["c_grid"] == [.000001, .00001, .0001, .001, .01, .1, 1.]
    assert reference.name == "HACED_Internal_Admission_PhoBERT_M2H_LinearProbe_5Fold"
