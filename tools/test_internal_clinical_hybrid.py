"""Clinical hybrid tests. Synthetic values are fixtures, never patient records."""
from copy import deepcopy
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from src.haced.clinical_timeline import (
    build_timeline, concept_fact, extract_visit, feature_names, score_fact,
)
from src.haced.clinical_hybrid import (
    ClinicalBooster, select_booster, train_priors, validate_settings,
)
from tools.test_haced_m1 import record
from tools.test_internal_head_probe import partition
from tools.run_internal_clinical_hybrid import (
    attach_clinical, completion_files, prepare_timeline, resolve_settings,
    run_fold, validate_completed,
)
from tools.run_internal_head_probe import file_sha, save_json

KEYS = ["stroke_7d", "stroke_30d", "stroke_90d"]


def visit(text):
    v = record()["input_visits"][0]
    v["notes_vi"] = {"discharge": text, "radiology": "NIHSS: 42"}
    return v


@pytest.mark.parametrize("name,text,want", [
    ("nihss", "[partExam] NIHSS: 7 điểm", 7),
    ("nihss", "[partExam] NIHSS 0/42", 0),
    ("gcs", "[fullExam] Glasgow 15đ", 15),
    ("gcs", "[partExam] GCS=12/15", 12),
    ("nihss", "[partExam] NIHSS=7\nNIHSS:7", 7),
])
def test_scores_exact_source_quotes(name, text, want):
    value, receipts = score_fact(visit(text), name)
    assert value == want
    for item in receipts:
        assert text[item["start"]:item["end"]] == item["quote"]
        assert item["section"] in {"fullexam", "partexam"}


@pytest.mark.parametrize("text", [
    "[ptPathologicalHistory] NIHSS 7", "[partExam] NIHSS: không đánh giá",
    "[partExam] NIHSS 7-8", "[partExam] NIHSS 7 → 4", "[partExam] NIHSS 7/15",
    "[partExam] NIHSS 43", "[partExam] NIHSS -1", "[partExam] NIHSS 7,5",
    "[partExam] NIHSS 7; NIHSS 8", "[partExam] NIHSS cũ: 7",
])
def test_invalid_ambiguous_historical_and_conflicting_scores_are_missing(text):
    value, _ = score_fact(visit(text), "nihss")
    assert np.isnan(value)


@pytest.mark.parametrize("text,name,want", [
    ("[ptPathologicalHistory] Tăng huyết áp", "hypertension", 1),
    ("[ptPathologicalHistory] THA", "hypertension", 1),
    ("[ptPathologicalHistory] Không có tăng huyết áp", "hypertension", -1),
    ("[partExam] Không thất ngôn", "aphasia", -1),
    ("[partExam] Không đau đầu nói ngọng", "dysarthria", 1),
    ("[partExam] Liệt nửa người trái. Không thất ngôn", "motor_deficit", 1),
    ("[partExam] Chưa ổn định", "exam_stable", -1),
    ("[partExam] Ổn định", "exam_stable", 1),
    ("[partExam] Không thay đổi", "exam_stable", 1),
])
def test_assertions_respect_negation_and_do_not_mix_distinct_deficits(text, name, want):
    value, receipts = concept_fact(visit(text), name)
    assert value == want and receipts


@pytest.mark.parametrize("text,name", [
    ("[ptPathologicalHistory] Theo dõi đái tháo đường", "diabetes"),
    ("[ptPathologicalHistory] Đái tháo đường?", "diabetes"),
    ("[ptPathologicalHistoryFamily] Mẹ mắc đái tháo đường", "diabetes"),
    ("[ptPathologicalHistory] Mẹ bị đái tháo đường", "diabetes"),
    ("[partExam] Thả lỏng cơ", "hypertension"),
    ("[ptPathologicalHistory] Không tăng huyết áp, đái tháo đường", "diabetes"),
    ("[ptPathologicalHistory] Không tăng huyết áp và đái tháo đường", "diabetes"),
    ("[partExam] Tăng huyết áp. Không có tăng huyết áp", "hypertension"),
    ("[ptPathologicalHistory] Liệt nửa người năm trước", "motor_deficit"),
    ("[partExam] Di chứng sau gãy chân", "stroke_sequelae"),
])
def test_uncertainty_family_shared_negation_and_conflicts_not_positive(text, name):
    value, _ = concept_fact(visit(text), name)
    assert np.isnan(value)


def test_icd_evidence_conflicts_with_text_but_absent_codes_not_absent_disease():
    v = visit("[ptPathologicalHistory] Không có rung nhĩ")
    v["diagnoses_icd"] = [{"code": "10:I48"}]
    value, evidence = concept_fact(v, "atrial_fibrillation")
    assert np.isnan(value) and all(e.get("conflict") for e in evidence)
    assert np.isnan(concept_fact(visit("[fullExam] Tỉnh"), "diabetes")[0])


def test_outcome_index_and_english_notes_cannot_affect_features():
    r = record(); r["input_visits"][0] = visit("[partExam] NIHSS 7. Không thất ngôn")
    a = build_timeline(r)
    changed = deepcopy(r)
    changed.update(labels={"stroke_7d": 1}, label_masks={"stroke_7d": 0}, hard_negative_tags=["NEG"],
                   event={"reason": "NIHSS 42"}, index_visit={"notes_vi": {"discharge": "NIHSS 42"}})
    v = changed["input_visits"][0]
    v.update(notes={"discharge": "NIHSS 42"}, acute_stroke_admission_reason="NIHSS 42",
             acute_stroke_admission_evidence={"subtype": "NIHSS 42"})
    np.testing.assert_array_equal(a, build_timeline(changed))
    changed["index_time"] = "2026-03-03 18:00:00"
    b = build_timeline(changed)
    assert a[feature_names().index("last_discharge_age_days")] != b[feature_names().index("last_discharge_age_days")]


def test_single_visit_delta_is_missing_and_real_delta_keeps_availability_age():
    r = record(); r["input_visits"][0] = visit("[partExam] NIHSS 7")
    names = feature_names(); a = build_timeline(r)
    assert np.isnan(a[names.index("nihss_delta")])
    second = deepcopy(r["input_visits"][0]); second.update(visit_id=2, admit_time="2026-01-02 14:00:00",
        discharge_time="2026-01-02 18:00:00", notes_vi={"discharge": "[partExam] NIHSS 5"})
    r["input_visits"].append(second)
    b = build_timeline(r)
    assert b[names.index("nihss_delta")] == -2
    assert b[names.index("nihss_age_days")] == 1.
    second["notes_vi"]["discharge"] = "[partExam] NIHSS 4; NIHSS 8"
    assert np.isnan(build_timeline(r)[names.index("nihss_last")])
    second["notes_vi"]["discharge"] = "[partExam] NIHSS không đánh giá được"
    assert np.isnan(build_timeline(r)[names.index("nihss_last")])


def test_invalid_history_and_index_visit_fail_closed():
    r = record(); r["index_visit_id"] = 1
    with pytest.raises(ValueError, match="Index encounter"):
        build_timeline(r)
    r.pop("index_visit_id"); r["index_time"] = "2026-01-02"
    with pytest.raises(ValueError, match="history"):
        build_timeline(r)


def booster_settings():
    return dict(depths=[2], reg_lambdas=[10.], learning_rate=.1, max_rounds=12, eval_every=4,
                lambda_grid=[0., .5, 1.], min_delta=0., min_child_weight=1., threads=1, seed=42)


def parts():
    out = {"train": partition(70, 5, 0), "val": partition(40, 6, 100), "test": partition(40, 7, 200)}
    for name, p in out.items():
        p["clinical"] = np.full((len(p["idx"]), len(feature_names())), np.nan, np.float32)
        p["clinical"][:, 0:2] = p["features"][:, 0, :2]
    return out


def test_selection_only_train_val_missing_masks_and_model_roundtrip(tmp_path):
    p = parts(); p["train"]["masks"][::2, 1] = 0
    zt, zv = np.zeros_like(p["train"]["labels"]), np.zeros_like(p["val"]["labels"])
    a = select_booster(p["train"], p["val"], zt, zv, feature_names(), booster_settings())
    changed = deepcopy(p); changed["train"]["labels"][::2, 1] = 1-changed["train"]["labels"][::2, 1]
    b = select_booster(changed["train"], changed["val"], zt, zv, feature_names(), booster_settings())
    np.testing.assert_array_equal(a.decision_function(p["val"]["clinical"], zv), b.decision_function(p["val"]["clinical"], zv))
    a.save(tmp_path/"model"); restored = ClinicalBooster.load(tmp_path/"model")
    np.testing.assert_array_equal(a.decision_function(p["test"]["clinical"], np.zeros_like(p["test"]["labels"])),
        restored.decision_function(p["test"]["clinical"], np.zeros_like(p["test"]["labels"])))
    assert "test" not in inspect.signature(select_booster).parameters
    assert a.selection["test_used_for_selection"] is False


def test_zero_candidate_exact_base_and_single_class_horizon(tmp_path):
    p = parts(); p["train"]["masks"][:, 2] = 0
    settings = booster_settings(); settings["min_delta"] = 1.
    zt, zv = p["train"]["source_logits"], p["val"]["source_logits"]
    model = select_booster(p["train"], p["val"], zt, zv, feature_names(), settings)
    assert model.multiplier == 0. and model.supported.tolist() == [True, True, False]
    np.testing.assert_array_equal(model.decision_function(p["val"]["clinical"], zv), zv)
    model.save(tmp_path); restored = ClinicalBooster.load(tmp_path)
    np.testing.assert_array_equal(restored.decision_function(p["val"]["clinical"], zv), zv)


def test_tree_correction_uses_logits_not_probabilities_and_has_no_hidden_intercept():
    p = parts(); settings = booster_settings()
    model = select_booster(p["train"], p["val"], np.zeros_like(p["train"]["labels"]),
                           np.zeros_like(p["val"]["labels"]), feature_names(), settings)
    x = p["val"]["clinical"]; base = np.full_like(p["val"]["labels"], 2.)
    np.testing.assert_allclose(model.decision_function(x, base)-model.decision_function(x, base*0), 2., atol=1e-12)
    assert model.rounds > 0


def test_bad_booster_and_clinical_identity_rejected():
    settings = booster_settings(); settings["lambda_grid"] = [.5]
    with pytest.raises(ValueError, match="include zero"):
        validate_settings(settings)
    p = parts(); clinical = {k: p["train"][k].copy() for k in ("idx", "sample_id", "patient_id", "clinical")}
    clinical["sample_id"][0] = "WRONG"
    with pytest.raises(AssertionError):
        attach_clinical({"train": p["train"]}, clinical)


def test_fold_outputs_calibration_masks_completion_and_test_labels_do_not_select(tmp_path):
    p = parts(); base = {name: v["source_logits"] for name, v in p.items()}
    run_fold(p, base, KEYS, booster_settings(), 1, tmp_path/"a")
    changed = deepcopy(p); changed["test"]["labels"] = 1-changed["test"]["labels"]
    run_fold(changed, base, KEYS, booster_settings(), 1, tmp_path/"b")
    for name in ("HYBRID", "CLINICAL_ONLY"):
        a = ClinicalBooster.load(tmp_path/f"a/models/fold_1/{name}")
        b = ClinicalBooster.load(tmp_path/f"b/models/fold_1/{name}")
        assert a.selection == b.selection
    chosen = pd.read_csv(tmp_path/"a/results/selection_fold_1.csv")
    assert set(chosen.model) == {"HYBRID", "CLINICAL_ONLY"}
    before = train_priors(p["train"])
    assert np.isfinite(before).all()
    output = tmp_path/"a"
    save_json(output/"results/completion_fold_1.json", {"files": completion_files(output, 1)})
    assert validate_completed(output, 1)
    (output/"models/fold_1/HYBRID/model.json").write_text("corrupt")
    with pytest.raises(ValueError, match="corrupted"):
        validate_completed(output, 1)


def test_feature_cache_is_deduplicated_private_readonly_and_checksum_checked(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import src.haced.benchmark as benchmark
    r = record(); r["sample_id"] = "s0"
    r["input_visits"][0] = visit("[partExam] NIHSS 7")
    other = deepcopy(r); other["sample_id"] = "s1"; other["index_time"] = "2026-01-05"
    monkeypatch.setattr(benchmark, "load_haced_bundle", lambda c: SimpleNamespace(records=[r, other], max_visits=50))
    cohort = tmp_path/"cohort.jsonl"; cohort.write_text("fixture")
    cfg = {"data": {"patients_jsonl": str(cohort), "max_visits": 50, "visit_truncation": "tail", "drop_all_zero_mask": True}}
    arrays, receipt = prepare_timeline(cfg, tmp_path/"cache")
    assert arrays["clinical"].shape == (2, len(feature_names()))
    audit = tmp_path/"cache/extraction_evidence_private.jsonl"
    assert len(audit.read_text().splitlines()) == 1 and audit.stat().st_mode & 0o777 == 0o600
    _, replay = prepare_timeline(cfg, tmp_path/"cache"); assert receipt == replay
    path = tmp_path/"cache/features.npz"; path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        prepare_timeline(cfg, tmp_path/"cache")


def test_real_config_scratch_has_no_supervised_initialization_and_same_folds():
    from tools.evaluate_multihorizon_checkpoint import _load_config
    raw = yaml.safe_load(Path("configs/haced_stroke_internal_admission.yaml").read_text())
    settings = resolve_settings(raw, "scratch")
    cfg, name = _load_config("configs/haced_stroke_internal_admission.yaml", settings["source_experiment"], None, None, "five_fold")
    assert cfg["training"]["init_checkpoint"] is None and not cfg["training"]["transfer_adapter"]["enabled"]
    assert cfg["data"]["note_text_key"] == "notes_vi" and cfg["model"]["note_encoder_name"] == "vinai/phobert-base-v2"
    assert cfg["cv"]["n_folds"] == 5 and cfg["cv"]["fold_manifest_path"] == raw["experiments"]["m1_time_struct"]["cv"]["fold_manifest_path"]
    raw["experiments"][settings["source_experiment"]]["training"]["init_checkpoint"] = "old.pth"
    with pytest.raises(ValueError, match="non-transfer"):
        resolve_settings(raw, "scratch")


@pytest.mark.parametrize("setup", ["warm_start", "scratch"])
def test_five_fold_cli_resume_and_reference_immutability(tmp_path, monkeypatch, setup):
    import tools.run_internal_clinical_hybrid as runner
    import tools.evaluate_multihorizon_checkpoint as evaluator
    from tools.test_internal_head_regularization import build_reference, parts_for_fold
    raw, reference = build_reference(tmp_path, range(1, 6))
    source = tmp_path/"fresh_source"; source.mkdir()
    for fold in range(1, 6):
        (source/"models").mkdir(exist_ok=True)
        (source/"models"/f"haced_fold_{fold}_best.pth").write_bytes(b"fixture")
        save_json(source/"results"/f"m1_contract_fold_{fold}.json", {"config": {"training": {"init_checkpoint": None}}})
    pd.DataFrame({"fold": range(1, 6)}).to_csv(source/"final_summary_folds.csv", index=False)
    raw["experiments"] = {"scratch_base": {"execution": "train_from_scratch", "training": {"init_checkpoint": None}}}
    raw["clinical_hybrid"] = {"folds": [1, 2, 3, 4, 5], "clinical_cache": str(tmp_path/"clinical"),
        "booster": booster_settings(), "setups": {
            "warm_start": {"run_name": "hybrid_warm", "source_experiment": "m1_time_struct", "reference_run": str(reference)},
            "scratch": {"run_name": "hybrid_scratch", "source_experiment": "scratch_base"}}}
    cfg = {"paths": {"root_output_dir": str(tmp_path)}, "data": {"note_text_key": "notes_vi", "m1_features": "time_struct"}}
    monkeypatch.setattr(evaluator, "_load_config", lambda *a: (cfg, "fresh_source"))
    all_parts = {f: parts_for_fold(f) for f in range(1, 6)}
    count = max(int(p["idx"].max()) for ps in all_parts.values() for p in ps.values())+1
    clinical = {"clinical": np.full((count, len(feature_names())), np.nan, np.float32), "idx": np.arange(count),
                "sample_id": np.full(count, "", dtype="U40"), "patient_id": np.full(count, "", dtype="U40")}
    for ps in all_parts.values():
        for part in ps.values():
            idx = part["idx"]
            for name in ("sample_id", "patient_id"):
                clinical[name][idx] = part[name]
            clinical["clinical"][idx, :2] = part["features"][:, 0, :2]
    monkeypatch.setattr(runner, "prepare_timeline", lambda *a: (clinical, {"fixture": True}))
    def extract(cfg, settings, fold, output, smoke_samples, logger, *, require_cache, require_source_replay):
        assert require_cache is (setup == "warm_start")
        assert require_source_replay is (setup == "warm_start")
        return all_parts[fold], KEYS, {"version": "fixture", "fold": fold}, []
    monkeypatch.setattr(runner, "extract_fold", extract)
    path = tmp_path/"config.yaml"; path.write_text(yaml.safe_dump(raw))
    hashes = {str(p): file_sha(p) for p in reference.rglob("*") if p.is_file()}
    monkeypatch.setattr(sys, "argv", ["runner", "--config", str(path), "--setup", setup])
    runner.main()
    output = tmp_path/f"hybrid_{'warm' if setup == 'warm_start' else 'scratch'}"
    status = json.loads((output/"status.json").read_text())
    assert status["complete_5fold"] is True and status["state"] == "complete"
    oof = pd.read_csv(output/"oof_predictions.csv")
    assert len(oof) == 125 and oof.idx.is_unique
    assert set(pd.read_csv(output/"comparison_metrics_by_fold.csv").model) == {"HYBRID", "M2H_BASE", "CLINICAL_ONLY"}
    before = file_sha(output/"models/fold_1/HYBRID/model.json")
    runner.main()
    assert file_sha(output/"models/fold_1/HYBRID/model.json") == before
    assert hashes == {str(p): file_sha(p) for p in reference.rglob("*") if p.is_file()}
