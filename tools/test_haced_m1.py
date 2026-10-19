from __future__ import annotations

from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from src.haced.benchmark import HACEDDataset, build_haced_model
from src.haced.clinical_features import (
    build_features, check_contract, dataset_kwargs, feature_names, fit_vital_stats,
    split_digest, validate_history, vital_value,
)
from src.haced.cv import iter_grouped_cv_splits
from tools.evaluate_multihorizon_checkpoint import _load_config


def record():
    visit = {"visit_id": 1, "admit_time": "2026-01-01 12:00:00",
             "discharge_time": "2026-01-02 12:00:00", "acute_stroke_admission": True,
             "demographics": {"age": 60., "sex": "F"},
             "vitals": {"bloodPressureMax": 120., "bloodPressureMin": 80., "pulse": 70., "virBmi": 23.},
             "diagnoses_icd": [], "labs": [{"name": "glucose", "value": 100.}],
             "notes_vi": {"discharge": "Tiền sử tăng huyết áp"},
             "notes": {"discharge": "ENGLISH_SENTINEL"}}
    return {"patient_id": 1, "index_time": "2026-01-03 18:00:00", "input_visits": [visit]}


def dataset(records=None, mode="off", stats=None):
    records = records or [record()]
    stats = stats or fit_vital_stats(records, 4)
    return HACEDDataset(records, np.zeros((len(records), 3)), np.arange(len(records)), [], True,
                        ["glucose"], {}, 4, False, label_masks=np.ones((len(records), 3)),
                        lab_mean=np.array([100.]), lab_std=np.array([10.]),
                        m1_features=mode, m1_stats=stats, use_notes=True,
                        note_text_key="notes_vi", note_mode="visit")


def model(dim=0):
    from src.haced.model import HACEDModel
    return HACEDModel(1, 1, 8, 3, embed_dim=8, hidden_dim=8, dropout=0., use_notes=False,
                      horizon_days=[7, 30, 90], transformer_heads=2, max_visits=4,
                      use_historical_stream=False, m1_feature_dim=dim)


def batch(sample):
    return {k: v.unsqueeze(0) for k, v in sample.items() if torch.is_tensor(v)}


def test_old_dataset_clock_unchanged_and_m1_fractional_index_clock():
    legacy = dataset()[0]
    assert "m1_features" not in legacy
    assert legacy["time_intervals"].sum() == 0
    current = dataset(mode="time")[0]
    assert current["time_intervals"][0, 0] == 2.25
    assert current["demo"][0].item() == pytest.approx((60 + 2.25 / 365.25) / 100)
    assert not current["m1_features"][1:].any()


def test_index_shift_changes_clock_not_content_or_notes():
    a = record(); b = deepcopy(a); b["index_time"] = "2026-04-03 18:00:00"
    ds = dataset([a, b], "time")
    assert not torch.equal(ds[0]["m1_features"], ds[1]["m1_features"])
    for key in ("icd_seq", "lab_seq", "lab_mask", "visit_mask", "target_like_features"):
        assert torch.equal(ds[0][key], ds[1][key])
    assert ds[0]["visit_note_texts"] == ds[1]["visit_note_texts"]
    assert "ENGLISH_SENTINEL" not in str(ds[0]["visit_note_texts"])


@pytest.mark.parametrize("field,value", [("index_time", None), ("index_time", "2026-01-02"),
                                        ("index_time", "bad")])
def test_invalid_or_future_history_fails_closed(field, value):
    r = record(); r[field] = value
    with pytest.raises(ValueError):
        dataset([r], "time")[0]


def test_missing_discharge_or_reverse_stay_fails():
    for value in (None, "2025-01-01"):
        r = record(); r["input_visits"][0]["discharge_time"] = value
        with pytest.raises(ValueError):
            validate_history(r, r["input_visits"])


def test_overlapping_historical_encounters_keep_signed_gap():
    r = record(); second = deepcopy(r["input_visits"][0])
    second.update(visit_id=2, admit_time="2026-01-02 06:00:00", discharge_time="2026-01-02 18:00:00")
    r["input_visits"].append(second)
    names = feature_names("time", ["glucose"])
    data, _ = build_features(r, r["input_visits"], "time", {}, ["glucose"], [1.])
    assert data[1, names.index("previous_discharge_gap_signed_log_days")] < 0


def test_train_stats_unique_encounters_and_no_outer_records():
    a = record(); b = deepcopy(a)
    stats = fit_vital_stats([a, b], 4)
    assert stats["counts"] == [1, 1, 1, 1]
    outer = deepcopy(a); outer["patient_id"] = 999
    outer["input_visits"][0]["vitals"]["bloodPressureMax"] = 250
    assert stats["mean"][0] == 120
    assert fit_vital_stats([a, outer], 4)["mean"][0] == 185
    empty = fit_vital_stats([], 4)
    assert empty["mean"] == [0.] * 4 and empty["std"] == [1.] * 4


def test_carried_values_have_availability_age_and_observed_delta_masks():
    r = record(); v2 = deepcopy(r["input_visits"][0]); v2.update(
        visit_id=2, admit_time="2026-01-02 14:00:00", discharge_time="2026-01-02 18:00:00",
        acute_stroke_admission=False, vitals={}, labs=[])
    r["input_visits"].append(v2)
    names = feature_names("time_struct", ["glucose"])
    arr, _ = build_features(r, r["input_visits"], "time_struct", fit_vital_stats([r], 4), ["glucose"], [10.])
    ix = names.index
    assert arr[1, ix("vital_bloodPressureMax_observed")] == 0
    assert arr[1, ix("vital_bloodPressureMax_available")] == 1
    assert arr[1, ix("vital_bloodPressureMax_has_delta")] == 0
    assert arr[1, ix("lab_glucose_has_delta")] == 0
    assert arr[1, ix("vital_bloodPressureMax_age_log_days")] == arr[0, ix("vital_bloodPressureMax_age_log_days")]
    v2["vitals"] = {"bloodPressureMax": 140., "bloodPressureMin": 85.}
    v2["labs"] = [{"name": "glucose", "value": 130.}]
    stats = fit_vital_stats([r], 4)
    arr, _ = build_features(r, r["input_visits"], "time_struct", stats, ["glucose"], [10.])
    assert arr[1, ix("vital_bloodPressureMax_has_delta")] == 1
    assert arr[1, ix("lab_glucose_has_delta")] == 1
    assert arr[1, ix("lab_glucose_delta_z")] == 3


@pytest.mark.parametrize("value", [0, -5, float("nan"), float("inf"), "abc", True, 400])
def test_invalid_vitals_are_missing(value):
    v = record()["input_visits"][0]; v["vitals"]["bloodPressureMax"] = value
    assert vital_value(v, "bloodPressureMax") is None


def test_invalid_bp_pair_not_silently_swapped():
    v = record()["input_visits"][0]; v["vitals"]["bloodPressureMin"] = 140
    assert vital_value(v, "bloodPressureMax") is None
    assert vital_value(v, "bloodPressureMin") is None


def test_legacy_shared_weights_rng_and_new_projection_gradient():
    torch.manual_seed(12); old = model(); old_rng = torch.get_rng_state().clone()
    torch.manual_seed(12); current = model(7); new_rng = torch.get_rng_state().clone()
    assert torch.equal(old_rng, new_rng)
    for key, value in old.state_dict().items():
        assert torch.equal(value, current.state_dict()[key]), key
    sample = batch(dataset(mode="time")[0])
    result = current(sample)
    assert result["logits"].shape == (1, 3)
    result["logits"].sum().backward()
    assert torch.isfinite(current.m1_projection.weight.grad).all()
    assert current.m1_projection.weight.grad.abs().sum() > 0
    without = deepcopy(sample); without.pop("m1_features")
    with pytest.raises(ValueError, match="requires matching"):
        current(without)


def test_outcome_fields_do_not_enter_prediction():
    ds = dataset(mode="time_struct"); sample = batch(ds[0])
    net = model(len(ds.m1_feature_names)).eval()
    changed = deepcopy(sample)
    changed["targets"].fill_(1); changed["target_masks"].fill_(0)
    changed["hard_negative"].fill_(1)
    with torch.no_grad():
        assert torch.equal(net(sample)["probabilities"], net(changed)["probabilities"])


def test_strict_serialization_roundtrip(tmp_path):
    ds = dataset(mode="time_struct"); net = model(len(ds.m1_feature_names)).eval()
    sample = batch(ds[0]); path = tmp_path / "model.pth"
    torch.save({"model": net.state_dict(), "stats": ds.m1_stats}, path)
    saved = torch.load(path, weights_only=False)
    restored = model(len(ds.m1_feature_names)).eval()
    restored.load_state_dict(saved["model"], strict=True)
    assert saved["stats"] == ds.m1_stats
    with torch.no_grad():
        assert torch.equal(net(sample)["probabilities"], restored(sample)["probabilities"])


def test_configs_inherit_original_phobert_and_model_dimensions():
    for name, dimension in (("scratch_phobert", 0), ("m1_time", 7), ("m1_time_struct", 91)):
        cfg, run = _load_config("configs/haced_stroke_internal_admission.yaml", name, None, None, "five_fold")
        assert cfg["data"]["note_text_key"] == "notes_vi"
        assert cfg["model"]["note_encoder_name"] == "vinai/phobert-base-v2"
        assert cfg["training"]["note_encoder_learning_rate"] == .00001
        assert cfg["training"]["max_note_chunks"] == 6
        cfg["model"].update(use_notes=False, hidden_dim=8, icd_embed_dim=8, transformer_heads=2)
        net = build_haced_model(cfg, 2, 15, 8)
        assert net.m1_feature_dim == dimension


def test_frozen_folds_validate_hash_and_patient_isolation(tmp_path):
    y = np.array([[i % 2, i % 2] for i in range(100)], dtype=float)
    groups = np.arange(100); masks = np.ones_like(y)
    folds = list(iter_grouped_cv_splits(y, groups, 5, .2, 42, "stratified_grouped", masks=masks))
    payload = {"split_digest": split_digest(y, groups, masks), "folds": [
        {"fold_id": f.fold_id, **{f"{p}_idx": getattr(f, f"{p}_idx").tolist() for p in ("train", "val", "test")}}
        for f in folds]}
    path = tmp_path / "folds.json"; path.write_text(json.dumps(payload))
    recovered = list(iter_grouped_cv_splits(y, groups, 5, .2, 42, masks=masks, fold_manifest_path=str(path)))
    assert all(np.array_equal(a.test_idx, b.test_idx) for a, b in zip(folds, recovered))
    altered = masks.copy(); altered[0, 0] = 0
    with pytest.raises(ValueError, match="Frozen CV manifest disagrees"):
        list(iter_grouped_cv_splits(y, groups, 5, .2, 42, masks=altered, fold_manifest_path=str(path)))


def test_disabled_features_no_stats_fitting_and_malformed_stats_rejected():
    assert dataset_kwargs({"data": {}}, []) == {}
    with pytest.raises(ValueError):
        dataset(mode="time_struct", stats={"version": "bad"})


def test_resume_runtime_flag_not_an_input_contract_change():
    cfg = {"data": {}, "model": {}, "training": {"max_note_tokens": 256}}
    saved = {"config": cfg, "mode": "time", "feature_names": ["x"]}
    expected = deepcopy(saved); expected["config"]["training"]["resume_path"] = "auto"
    check_contract(saved, expected)
    expected["feature_names"] = ["y"]
    with pytest.raises(ValueError):
        check_contract(saved, expected)


def test_five_fold_runner_writes_masked_oof_and_versioned_contract(tmp_path, monkeypatch):
    """Exercise the full runner cheaply, not a clinical performance experiment."""
    import yaml
    from transformers import RobertaConfig, RobertaModel
    import run_haced
    from tools.test_haced_vietnamese_notes import TinyTokenizer
    tiny = RobertaConfig(vocab_size=64, hidden_size=16, num_hidden_layers=2,
                         num_attention_heads=2, intermediate_size=32, max_position_embeddings=130)
    monkeypatch.setattr("transformers.AutoModel.from_pretrained", lambda *a, **k: RobertaModel(tiny))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: TinyTokenizer())
    cfg = yaml.safe_load(open("configs/haced_stroke_internal_admission.yaml"))
    exp = cfg["experiments"]["m1_time_struct"]
    exp["model"].update(hidden_dim=8, icd_embed_dim=8, transformer_heads=2)
    exp["training"] = {**exp["training"], "num_workers": 0, "persistent_workers": False,
                       "max_note_tokens": 64, "max_note_chunks": 1}
    cfg["paths"]["root_output_dir"] = str(tmp_path)
    cfg["data"]["max_visits"] = 3
    path = tmp_path / "config.yaml"; path.write_text(yaml.safe_dump(cfg))
    run_haced.main(str(path), experiment="m1_time_struct", cv_profile="five_fold", max_samples=96, epochs=1)
    folder = tmp_path / "HACED_Internal_Admission_PhoBERT_M1_TIME_STRUCT_5Fold_smoke"
    import pandas as pd
    oof = pd.read_csv(folder / "oof_predictions.csv")
    assert len(oof) == 96 and not oof["idx"].duplicated().any()
    assert all(f"mask_stroke_{h}d" in oof for h in (7, 30, 90, 180, 365))
    for fold in range(1, 6):
        saved = torch.load(folder / "models" / f"haced_fold_{fold}_best.pth", weights_only=False)
        assert saved["m1_contract"]["mode"] == "time_struct"
        assert len(saved["m1_contract"]["feature_names"]) == 91


def test_comparison_report_requires_paired_cohort_predictions(tmp_path):
    import pandas as pd
    from tools.report_internal_m1 import compare, RUNS, HORIZONS
    from src.haced.clinical_features import file_sha
    rows = []
    for i in range(10):
        r = record(); r["patient_id"] = i; r["sample_id"] = f"sample_{i}"
        rows.append(r)
    cohort = tmp_path / "cohort.jsonl"
    cohort.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    for name, run in RUNS.items():
        folder = tmp_path / run; (folder / "predictions").mkdir(parents=True)
        (folder / "results").mkdir()
        for fold in range(1, 6):
            data = [{"idx": i, "sample_id": f"sample_{i}", "patient_id": i,
                     **{f"{p}_{h}": v for h in HORIZONS
                        for p,v in (("y_true", i % 2), ("mask", 1), ("prob", .9 if i % 2 else .1))}}
                    for i in (2 * (fold - 1), 2 * fold - 1)]
            pd.DataFrame(data).to_csv(folder / "predictions" / f"preds_fold_{fold}.csv", index=False)
            (folder / "results" / f"m1_contract_fold_{fold}.json").write_text(json.dumps({"cohort_sha256": file_sha(cohort)}))
    compare(tmp_path, cohort, tmp_path / "report")
    summary = pd.read_csv(tmp_path / "report/comparison_by_group.csv")
    assert summary.loc[summary.group.eq("all"), "AUC_mean"].eq(1.).all()
    changed = tmp_path / RUNS["TIME"] / "predictions/preds_fold_1.csv"
    f = pd.read_csv(changed); f.loc[0, "y_true_stroke_7d"] = 1
    f.to_csv(changed, index=False)
    with pytest.raises(AssertionError):
        compare(tmp_path, cohort, tmp_path / "bad_report")
