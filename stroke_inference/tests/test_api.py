import json
import csv
import io
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook
from pydantic import ValidationError

from stroke_inference.api import create_app
from stroke_inference.files import parse_upload
from stroke_inference.metadata import LAB_LABELS_VI
from stroke_inference.schemas import HorizonPrediction, PredictionRequest, PredictionResponse


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LABELS = ["stroke_7d", "stroke_30d", "stroke_90d", "stroke_180d", "stroke_365d"]
DAYS = [7, 30, 90, 180, 365]


class FakePredictor:
    horizon_keys = LABELS
    horizons_days = DAYS
    lab_names = ["glucose", "creatinine"]
    max_visits = 50

    def manifest(self):
        return {"checkpoint_sha256": "fake"}

    def predict(self, request):
        return PredictionResponse(
            patient_id=str(request.patient_id),
            index_time=request.index_time,
            history_visits_used=len(request.input_visits),
            threshold=0.5,
            horizons=[HorizonPrediction(
                label=label, horizon_days=day,
                end_time=request.index_time + timedelta(days=day),
                probability=0.1, predicted=False,
            ) for label, day in zip(LABELS, DAYS)],
        )


class FakeStorage:
    def __init__(self):
        self.assessments = {}
        self.jobs = {}

    def initialize(self):
        pass

    def healthy(self):
        return True

    def register_model(self, manifest):
        return str(uuid4())

    def list_reference_ranges(self):
        return []

    def save_assessment(self, **kwargs):
        assessment_id = str(uuid4())
        self.assessments[assessment_id] = {
            **kwargs["result"], "assessment_id": assessment_id,
            "source": kwargs["source"], "source_filename": kwargs.get("source_filename"),
            "model": {"checkpoint_name": "fake.pth"},
            "explanation": {"status": "not_requested"},
        }
        return assessment_id

    def get_assessment(self, assessment_id):
        return self.assessments.get(assessment_id)

    def create_job(self, kind, payload):
        job_id = str(uuid4())
        self.jobs[job_id] = {"id": job_id, "kind": kind, "status": "queued", "result_json": None}
        return job_id

    def get_job(self, job_id):
        return self.jobs.get(job_id)


def test_file_formats_share_prediction_shape():
    json_request = PredictionRequest.model_validate(json.loads((EXAMPLES / "predict.json").read_text()))
    csv_request = PredictionRequest.model_validate(parse_upload("visits.csv", (EXAMPLES / "visits.csv").read_bytes())[0])
    assert json_request.patient_id == csv_request.patient_id
    assert json_request.index_time == csv_request.index_time
    assert json_request.input_visits[0].diagnoses_icd == csv_request.input_visits[0].diagnoses_icd
    assert json_request.input_visits[0].labs[0].value == csv_request.input_visits[0].labs[0].value
    jsonl = (json.dumps(json.loads((EXAMPLES / "predict.json").read_text())) + "\n").encode()
    assert PredictionRequest.model_validate(parse_upload("visits.jsonl", jsonl)[0]).index_time == json_request.index_time
    csv_rows = list(csv.reader(io.StringIO((EXAMPLES / "visits.csv").read_text())))
    workbook = Workbook()
    for row in csv_rows:
        workbook.active.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    xlsx_request = PredictionRequest.model_validate(parse_upload("visits.xlsx", buffer.getvalue())[0])
    assert xlsx_request.input_visits[0].diagnoses_icd == json_request.input_visits[0].diagnoses_icd


def test_reject_future_history():
    payload = json.loads((EXAMPLES / "predict.json").read_text())
    payload["input_visits"][0]["discharge_time"] = payload["index_time"]
    with pytest.raises(ValidationError, match="trước index_time"):
        PredictionRequest.model_validate(payload)


def test_json_and_upload_endpoints():
    with TestClient(create_app(predictor=FakePredictor(), storage=FakeStorage())) as client:
        payload = json.loads((EXAMPLES / "predict.json").read_text())
        direct = client.post("/v1/predict", json=payload)
        assert direct.status_code == 200
        assert [h["label"] for h in direct.json()["horizons"]] == LABELS
        schema = client.get("/v1/schema").json()
        assert schema["lab_names"] == ["glucose", "creatinine"]
        assert schema["labs"][0] == {"name": "glucose", "label_vi": "Đường huyết (glucose)", "unit": "mg/dL"}
        assert schema["horizons"][0] == {
            "label": "stroke_7d", "horizon_days": 7, "label_vi": "Nguy cơ đột quỵ trong 7 ngày"
        }
        assert [column["name"] for column in schema["csv_xlsx_fields"]] == schema["csv_xlsx_columns"]
        assert all(column["label_vi"] for column in schema["csv_xlsx_fields"])
        assert schema["csv_xlsx_fields"][1]["required"] is True
        upload = client.post("/v1/predict/file", files={"file": ("visits.csv", (EXAMPLES / "visits.csv").read_bytes(), "text/csv")})
        assert upload.status_code == 200
        assert upload.json()["count"] == 1
        assert upload.json()["predictions"][0]["horizons"] == direct.json()["horizons"]


def test_file_validation_reports_error():
    with TestClient(create_app(predictor=FakePredictor(), storage=FakeStorage())) as client:
        response = client.post("/v1/predict/file", files={"file": ("visits.txt", b"bad", "text/plain")})
        assert response.status_code == 422


def test_assessment_api_returns_and_retrieves_full_insights():
    with TestClient(create_app(predictor=FakePredictor(), storage=FakeStorage())) as client:
        payload = json.loads((EXAMPLES / "predict_multivisit.json").read_text())
        response = client.post("/v1/assessments", json=payload)
        assert response.status_code == 201
        body = response.json()
        assert len(body["prediction"]["horizons"]) == 5
        assert len(body["comparators"]) == 3
        assert len(body["trends"]) >= 1
        assert client.get("/v1/assessments/" + body["assessment_id"]).json() == body


def test_upload_new_api_returns_durable_job_id():
    with TestClient(create_app(predictor=FakePredictor(), storage=FakeStorage())) as client:
        response = client.post("/v1/assessments/file", files={
            "file": ("visits.csv", (EXAMPLES / "visits.csv").read_bytes(), "text/csv")
        })
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        assert client.get("/v1/jobs/" + job_id).json()["status"] == "queued"


def test_all_checkpoint_labs_have_vietnamese_labels():
    stats = json.loads((EXAMPLES.parent / "artifacts" / "lab_stats_phobert_fold_1.json").read_text())
    assert set(stats["lab_names"]) == set(LAB_LABELS_VI)
