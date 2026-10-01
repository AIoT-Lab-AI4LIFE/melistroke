"""Generate equivalent JSON, CSV and XLSX upload examples with eight synthetic visits.

Run from the repository root with a Python environment containing the inference
module dependencies: python stroke_inference/examples/generate_mock_8_visits.py
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

from openpyxl import Workbook

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stroke_inference.metadata import CSV_XLSX_COLUMNS  # noqa: E402


HERE = Path(__file__).resolve().parent
REFERENCE_SOURCE = "Dữ liệu minh họa cho giao diện; không dùng làm ngưỡng lâm sàng"

# These values are synthetic and vary by visit so trend charts have useful data.
# The lower/upper values are UI examples, not validated reference intervals.
LABS = {
    "glucose": ("mg/dL", 70, 100, [118, 126, 130, 135, 128, 122, 116, 110]),
    "hba1c": ("%", 4.8, 5.9, [6.4, 6.5, 6.8, 7.0, 6.9, 6.7, 6.5, 6.3]),
    "creatinine": ("mg/dL", 0.4, 1.1, [0.88, 0.90, 0.95, 1.02, 1.05, 1.01, 0.98, 0.94]),
    "blood_urea_nitrogen": ("mg/dL", 6, 20, [15, 16, 18, 20, 19, 18, 17, 16]),
    "total_cholesterol": ("mg/dL", 0, 199, [210, 207, 201, 198, 192, 187, 182, 178]),
    "ldl_c": ("mg/dL", 0, 129, [137, 133, 128, 123, 117, 112, 107, 102]),
    "hdl_c": ("mg/dL", 40, 100, [43, 43, 44, 45, 46, 47, 48, 49]),
    "triglycerides": ("mg/dL", 0, 149, [178, 174, 170, 166, 160, 154, 149, 145]),
    "pt": ("s", 9.4, 12.5, [11.2, 11.4, 11.5, 11.6, 11.8, 11.9, 12.0, 12.1]),
    "inr": ("ratio", 0.9, 1.1, [1.00, 1.01, 1.02, 1.02, 1.03, 1.04, 1.04, 1.05]),
    "aptt": ("s", 25, 36.5, [30.1, 30.3, 30.4, 30.5, 30.7, 30.9, 31.0, 31.1]),
    "hemoglobin": ("g/dL", 11.2, 15.7, [12.8, 12.9, 12.7, 12.8, 12.9, 13.0, 13.1, 13.2]),
    "platelet_count": ("K/uL", 150, 400, [246, 252, 248, 255, 261, 258, 264, 267]),
    "white_blood_cells": ("K/uL", 4, 10, [7.6, 7.8, 8.1, 8.0, 7.7, 7.5, 7.3, 7.2]),
    "c_reactive_protein": ("mg/L", 0, 5, [3.2, 3.4, 3.8, 3.6, 3.1, 2.7, 2.2, 1.8]),
}

VISIT_DATES = [
    (date(2178, 1, 10), date(2178, 1, 12), 64),
    (date(2178, 5, 2), date(2178, 5, 4), 64),
    (date(2178, 9, 15), date(2178, 9, 17), 64),
    (date(2179, 1, 21), date(2179, 1, 23), 65),
    (date(2179, 5, 10), date(2179, 5, 12), 65),
    (date(2179, 10, 4), date(2179, 10, 6), 65),
    (date(2180, 3, 14), date(2180, 3, 16), 66),
    (date(2180, 10, 18), date(2180, 10, 20), 66),
]


def at(day: date, hour: int, minute: int = 0) -> str:
    return datetime.combine(day, time(hour, minute)).isoformat()


def make_visit(number: int, admit_day: date, discharge_day: date, age: int) -> dict:
    index = number - 1
    observation_day = admit_day + timedelta(days=1)
    has_af = number >= 4
    systolic = [148, 146, 144, 142, 138, 136, 134, 132][index]
    diastolic = [88, 86, 85, 84, 82, 81, 80, 78][index]
    bmi = [28.4, 28.2, 28.1, 27.9, 27.7, 27.5, 27.3, 27.1][index]
    diagnoses = ["10:I10", "10:E119", "10:E785"]
    if has_af:
        diagnoses.append("10:I48")

    discharge_note = (
        f"Synthetic visit {number}: hypertension and type 2 diabetes follow-up. "
        + ("Atrial fibrillation documented. " if has_af else "No atrial fibrillation documented at this visit. ")
        + "Neurological examination without focal deficit. Discharged in stable condition."
    )
    radiology_note = "Synthetic imaging note: no acute intracranial abnormality."
    progress_note = (
        f"Synthetic progress note: blood pressure {systolic}/{diastolic} mmHg; "
        "chronic risk factors reviewed."
    )
    return {
        "visit_id": f"mock-visit-{number:03d}",
        "admit_time": at(admit_day, 8),
        "discharge_time": at(discharge_day, 11),
        "demographics": {"age": age, "sex": "F", "race": "WHITE"},
        "diagnoses_icd": [{"code": code} for code in diagnoses],
        "labs": [
            {
                "name": name,
                "value": values[index],
                "unit": unit,
                "first_charttime": at(observation_day, 7, 20),
                "last_charttime": at(observation_day, 7, 40),
                "reference_low": lower,
                "reference_high": upper,
                "reference_source": REFERENCE_SOURCE,
            }
            for name, (unit, lower, upper, values) in LABS.items()
        ],
        "notes": {
            "discharge": discharge_note,
            "radiology": radiology_note,
            "progress": progress_note,
        },
        "note_meta": {
            "discharge": {"last_available_time": at(discharge_day, 10)},
            "radiology": {"last_available_time": at(observation_day, 9)},
            "progress": {"last_available_time": at(observation_day, 10)},
        },
        "visit_context": {
            "source": "synthetic_mimiciv_style_demo",
            "encounter_type": "inpatient",
            "service": "internal_medicine",
        },
        "medications": [
            {"drug": "lisinopril", "dose": "10 mg", "route": "oral", "start_time": at(admit_day, 12)},
            {"drug": "metformin", "dose": "500 mg", "route": "oral", "start_time": at(admit_day, 12)},
            {"drug": "atorvastatin", "dose": "20 mg", "route": "oral", "start_time": at(admit_day, 12)},
        ],
        "omr": [
            {"name": "blood_pressure", "value": f"{systolic}/{diastolic}", "charttime": at(observation_day, 8)},
            {"name": "bmi", "value": bmi, "charttime": at(observation_day, 8)},
            {"name": "egfr", "value": [77, 76, 73, 69, 68, 70, 72, 74][index], "unit": "mL/min/1.73m2", "charttime": at(observation_day, 8)},
        ],
        "clinical_context": {
            "recorded_at": at(observation_day, 10),
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "bmi": bmi,
            "smoking_status": "former_or_never",
            "atrial_fibrillation": has_af,
            "heart_failure": False,
            "hypertension": True,
            "diabetes": True,
            "prior_stroke": False,
            "prior_tia": False,
            "vascular_disease": False,
            "cardiovascular_disease": False,
            "hypertension_treatment": True,
            "lvh": False,
        },
    }


def row_for_visit(patient_id: str, index_time: str, visit: dict) -> dict[str, str]:
    json_columns = {
        "diagnoses_icd", "labs", "notes", "note_meta", "visit_context",
        "medications", "omr", "clinical_context",
    }
    row = {
        "patient_id": patient_id,
        "index_time": index_time,
        "visit_id": visit["visit_id"],
        "admit_time": visit["admit_time"],
        "discharge_time": visit["discharge_time"],
        "age": str(visit["demographics"]["age"]),
        "sex": visit["demographics"]["sex"],
        "race": visit["demographics"]["race"],
        "notes_discharge": visit["notes"]["discharge"],
        "notes_radiology": visit["notes"]["radiology"],
    }
    row.update({key: json.dumps(visit[key], ensure_ascii=False) for key in json_columns})
    return row


def main() -> None:
    payload = {
        "patient_id": "demo-meli-8-visits-001",
        "index_time": "2180-12-01T09:00:00",
        "input_visits": [make_visit(i, *visit_dates) for i, visit_dates in enumerate(VISIT_DATES, start=1)],
    }
    columns = [name for name, _ in CSV_XLSX_COLUMNS]
    rows = [row_for_visit(payload["patient_id"], payload["index_time"], visit) for visit in payload["input_visits"]]

    (HERE / "mock_8_visits.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (HERE / "mock_8_visits.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Visits"
    sheet.append(columns)
    for row in rows:
        sheet.append([row[column] for column in columns])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for column in sheet.columns:
        sheet.column_dimensions[column[0].column_letter].width = 22 if column[0].value not in {"labs", "notes"} else 42
    workbook.save(HERE / "mock_8_visits.xlsx")

    print(f"Created three files with {len(rows)} visits and {len(LABS)} labs per visit in {HERE}")


if __name__ == "__main__":
    main()
