"""Checkpoint-level regression checks against held-out fold-1 predictions."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

from stroke_inference.api import create_app
from stroke_inference.internal_features import target_like_features
from stroke_inference.schemas import PredictionRequest
from stroke_inference.service import Predictor, Settings
from stroke_inference.tests.test_api import FakeStorage


ROOT = Path(__file__).resolve().parents[2]
COHORT = ROOT / "data/internal_stroke_admission_v3/patients_multihorizon.jsonl"
RESULTS = ROOT / "results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_Scratch_5Fold"
CHECKPOINT = RESULTS / "models/haced_fold_1_best.pth"
OOF = RESULTS / "predictions/preds_fold_1.csv"


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    if not all(path.exists() for path in (CHECKPOINT, COHORT, OOF)):
        pytest.skip("Local PhoBERT fold-1 checkpoint/cohort/OOF assets are not available")
    torch.set_num_threads(4)
    settings = replace(
        Settings.from_env(),
        config_path=ROOT / "configs/haced_stroke_internal_admission.yaml",
        experiment="scratch_phobert",
        checkpoint_path=CHECKPOINT,
        vocab_path=ROOT / "data/internal_stroke_admission_v3/icd_vocab_hybrid.json",
        lab_stats_path=ROOT / "stroke_inference/artifacts/lab_stats_phobert_fold_1.json",
        device="cpu",
        threshold=0.5,
    )
    return Predictor(settings)


def test_vietnamese_feature_flags_reproduce_built_cohort():
    if not COHORT.exists():
        pytest.skip("Local internal cohort is not available")
    checked = 0
    with COHORT.open(encoding="utf-8") as source:
        for line in source:
            for visit in json.loads(line)["input_visits"]:
                assert target_like_features(visit) == visit["target_like_features"]
                checked += 1
    assert checked > 100


def test_phobert_fold_1_reproduces_held_out_predictions(predictor: Predictor):
    assert predictor.checkpoint_compatibility == {"renamed": [], "ignored": [], "missing": [], "adapted": []}
    assert predictor.horizon_keys == ["stroke_7d", "stroke_30d", "stroke_90d"]
    predictions = pd.read_csv(OOF).set_index("sample_id")
    selected = []
    with COHORT.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if record["sample_id"] not in predictions.index:
                continue
            visits = record["input_visits"]
            if not any((visit.get("notes_vi") or {}).values() for visit in visits):
                continue
            if (len(selected) == 0 and len(visits) == 1) or (len(selected) == 1 and len(visits) >= 2):
                selected.append(record)
            if len(selected) == 2:
                break
    assert len(selected) == 2
    for record in selected:
        request = PredictionRequest.model_validate(record)
        result = predictor.predict(request)
        expected = predictions.loc[record["sample_id"]]
        for horizon in result.horizons:
            assert horizon.probability == pytest.approx(float(expected[f"prob_{horizon.label}"]), abs=2e-5)
            assert horizon.predicted == (horizon.probability >= 0.5)


def test_phobert_explanation_handles_chunked_notes(predictor: Predictor):
    with COHORT.open(encoding="utf-8") as source:
        record = next(json.loads(line) for line in source if '"notes_vi"' in line)
    request = PredictionRequest.model_validate(record)
    explanation = predictor.explain(request)
    assert explanation["horizon_labels"] == predictor.horizon_keys
    assert len(explanation["baseline_probabilities"]) == 3
    assert all(len(item["delta_probability"]) == 3 for item in explanation["group_effects"])
    assert isinstance(explanation["note_attention_chunks"], list)


def test_real_checkpoint_api_schema_and_prediction(predictor: Predictor):
    payload = json.loads((ROOT / "stroke_inference/examples/predict.json").read_text(encoding="utf-8"))
    with TestClient(create_app(settings=predictor.settings, predictor=predictor, storage=FakeStorage())) as client:
        schema = client.get("/v1/schema").json()
        assert schema["label_keys"] == predictor.horizon_keys
        assert schema["labs"][0]["unit"] == "mg/dL"
        response = client.post("/v1/assessments", json=payload)
        assert response.status_code == 201
        assessment = response.json()
        assert [item["label"] for item in assessment["prediction"]["horizons"]] == predictor.horizon_keys
        assert assessment["prediction"]["threshold"] == 0.5
        assert client.get("/v1/assessments/" + assessment["assessment_id"]).status_code == 200


def test_legacy_english_note_field_is_rejected():
    payload = json.loads((ROOT / "stroke_inference/examples/predict.json").read_text(encoding="utf-8"))
    payload["input_visits"][0]["notes"] = payload["input_visits"][0].pop("notes_vi")
    with pytest.raises(ValidationError, match="notes_vi"):
        PredictionRequest.model_validate(payload)


def test_wrong_lab_unit_is_rejected_before_inference(predictor: Predictor):
    payload = json.loads((ROOT / "stroke_inference/examples/predict_multivisit.json").read_text(encoding="utf-8"))
    payload["input_visits"][1]["labs"][3]["unit"] = "K/uL"
    with pytest.raises(ValueError, match="10\\^9/L"):
        predictor.predict(PredictionRequest.model_validate(payload))


def test_out_of_distribution_race_code_is_rejected(predictor: Predictor):
    payload = json.loads((ROOT / "stroke_inference/examples/predict.json").read_text(encoding="utf-8"))
    payload["input_visits"][0]["demographics"]["race"] = "WHITE"
    with pytest.raises(ValueError, match="race=OTHER"):
        predictor.predict(PredictionRequest.model_validate(payload))
