from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from stroke_inference.files import parse_upload
from stroke_inference.schemas import PredictionRequest


def test_csv_rows_group_into_one_timeseries_assessment():
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=[
        "patient_id", "index_time", "visit_id", "admit_time", "discharge_time",
        "age", "sex", "diagnoses_icd", "labs", "clinical_context",
    ])
    writer.writeheader()
    for index, glucose in enumerate((140, 125), start=1):
        writer.writerow({
            "patient_id": "demo-string-id",
            "index_time": "2180-07-01T12:00:00",
            "visit_id": f"visit-{index}",
            "admit_time": f"2180-0{index}-01T08:00:00",
            "discharge_time": f"2180-0{index}-03T10:00:00",
            "age": "67", "sex": "F",
            "diagnoses_icd": json.dumps(["10:I10"]),
            "labs": json.dumps([{"name": "glucose", "value": glucose, "unit": "mg/dL"}]),
            "clinical_context": json.dumps({"prior_stroke": False, "atrial_fibrillation": index == 2}),
        })
    records = parse_upload("visits.csv", buffer.getvalue().encode("utf-8"))
    assert len(records) == 1
    request = PredictionRequest.model_validate(records[0])
    assert len(request.input_visits) == 2
    assert request.input_visits[1].clinical_context.atrial_fibrillation is True


def test_vietnamese_mock_json_csv_xlsx_share_model_inputs():
    examples = Path(__file__).resolve().parents[1] / "examples"
    requests = [
        PredictionRequest.model_validate(parse_upload(name, (examples / name).read_bytes())[0])
        for name in ("mock_8_visits.json", "mock_8_visits.csv", "mock_8_visits.xlsx")
    ]
    assert all(len(request.input_visits) == 8 for request in requests)
    for request in requests[1:]:
        for first, other in zip(requests[0].input_visits, request.input_visits, strict=True):
            assert first.notes_vi == other.notes_vi
            assert first.diagnoses_icd == other.diagnoses_icd
            assert first.labs == other.labs
