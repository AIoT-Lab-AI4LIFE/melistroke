"""Vietnamese display text for the stable inference contract."""

from __future__ import annotations


LAB_LABELS_VI = {
    "glucose": "Đường huyết (glucose)",
    "hba1c": "Hemoglobin glycat hóa (HbA1c)",
    "creatinine": "Creatinin",
    "blood_urea_nitrogen": "Nitơ urê máu (BUN)",
    "total_cholesterol": "Cholesterol toàn phần",
    "ldl_c": "Cholesterol LDL",
    "hdl_c": "Cholesterol HDL",
    "triglycerides": "Triglycerid",
    "pt": "Thời gian prothrombin (PT)",
    "inr": "Chỉ số INR",
    "aptt": "Thời gian thromboplastin từng phần hoạt hóa (aPTT)",
    "hemoglobin": "Hemoglobin (huyết sắc tố)",
    "platelet_count": "Số lượng tiểu cầu",
    "white_blood_cells": "Số lượng bạch cầu",
    "c_reactive_protein": "Protein phản ứng C (CRP)",
}

LAB_CANONICAL_UNITS = {
    "glucose": "mg/dL", "hba1c": "%", "creatinine": "mg/dL",
    "blood_urea_nitrogen": "mg/dL", "total_cholesterol": "mg/dL",
    "ldl_c": "mg/dL", "hdl_c": "mg/dL", "triglycerides": "mg/dL",
    "pt": "sec", "inr": "ratio", "aptt": "sec", "hemoglobin": "g/dL",
    "platelet_count": "10^9/L", "white_blood_cells": "10^9/L",
    "c_reactive_protein": "mg/L",
}


FIELD_LABELS_VI = {
    "patient_id": "Mã người bệnh",
    "index_time": "Thời điểm dự đoán",
    "input_visits": "Lịch sử lần khám",
    "visit_id": "Mã lần khám",
    "admit_time": "Thời điểm nhập viện",
    "discharge_time": "Thời điểm ra viện",
    "demographics": "Thông tin nhân khẩu học",
    "age": "Tuổi",
    "sex": "Giới tính",
    "race": "Nhóm chủng tộc",
    "diagnoses_icd": "Chẩn đoán ICD",
    "labs": "Xét nghiệm",
    "notes_vi": "Ghi chú lâm sàng tiếng Việt gốc",
    "notes_vi_discharge": "Ghi chú ra viện tiếng Việt gốc",
    "notes_vi_radiology": "Báo cáo chẩn đoán hình ảnh tiếng Việt gốc",
    "probability": "Xác suất",
    "predicted": "Dự đoán theo ngưỡng",
    "end_time": "Kết thúc khoảng dự đoán",
    "clinical_context": "Thông tin lâm sàng bổ sung cho thang điểm đối chiếu",
    "systolic_bp": "Huyết áp tâm thu (mmHg)",
    "diastolic_bp": "Huyết áp tâm trương (mmHg)",
    "bmi": "Chỉ số khối cơ thể (BMI)",
    "smoking_status": "Tình trạng hút thuốc",
    "atrial_fibrillation": "Rung nhĩ",
    "heart_failure": "Suy tim",
    "hypertension": "Tăng huyết áp",
    "diabetes": "Đái tháo đường",
    "prior_stroke": "Tiền sử đột quỵ",
    "prior_tia": "Tiền sử TIA",
    "vascular_disease": "Bệnh mạch máu",
    "cardiovascular_disease": "Bệnh tim mạch",
    "hypertension_treatment": "Đang điều trị tăng huyết áp",
    "lvh": "Phì đại thất trái",
    "reference_low": "Cận dưới tham chiếu",
    "reference_high": "Cận trên tham chiếu",
    "reference_source": "Nguồn khoảng tham chiếu",
    "unit": "Đơn vị xét nghiệm",
    "first_charttime": "Thời điểm đo đầu tiên",
    "last_charttime": "Thời điểm đo cuối cùng",
    "recorded_at": "Thời điểm ghi nhận",
    "name": "Tên xét nghiệm",
    "value": "Giá trị xét nghiệm",
    "medications": "Thuốc",
    "omr": "Chỉ số đo và quan sát",
    "visit_context": "Ngữ cảnh đợt khám",
    "note_meta": "Thông tin thời gian của ghi chú",
}


CSV_XLSX_COLUMNS = (
    ("patient_id", True),
    ("index_time", True),
    ("visit_id", False),
    ("admit_time", True),
    ("discharge_time", True),
    ("age", True),
    ("sex", True),
    ("race", False),
    ("diagnoses_icd", False),
    ("labs", False),
    ("notes_vi_discharge", False),
    ("notes_vi_radiology", False),
    ("notes_vi", False),
    ("note_meta", False),
    ("visit_context", False),
    ("medications", False),
    ("omr", False),
    ("clinical_context", False),
)


FORM_FIELDS = [
    {"name": "patient_id", "scope": "assessment", "type": "string", "required": True},
    {"name": "index_time", "scope": "assessment", "type": "datetime", "required": True},
    {"name": "visit_id", "scope": "visit", "type": "string", "required": False},
    {"name": "admit_time", "scope": "visit", "type": "datetime", "required": True},
    {"name": "discharge_time", "scope": "visit", "type": "datetime", "required": True},
    {"name": "age", "scope": "visit.demographics", "type": "number", "required": True},
    {"name": "sex", "scope": "visit.demographics", "type": "select", "required": True,
     "options": [{"value": "M", "label_vi": "Nam"}, {"value": "F", "label_vi": "Nữ"}, {"value": "UNKNOWN", "label_vi": "Chưa rõ"}]},
    {"name": "race", "scope": "visit.demographics", "type": "select", "required": False,
     "options": [{"value": "OTHER", "label_vi": "OTHER (mã hóa của cohort nội bộ)"}]},
    {"name": "diagnoses_icd", "scope": "visit", "type": "icd_list", "required": False},
    {"name": "labs", "scope": "visit", "type": "lab_list", "required": False},
    {"name": "name", "scope": "visit.labs[]", "type": "select", "required": True},
    {"name": "value", "scope": "visit.labs[]", "type": "number", "required": True},
    {"name": "unit", "scope": "visit.labs[]", "type": "string", "required": False},
    {"name": "first_charttime", "scope": "visit.labs[]", "type": "datetime", "required": False},
    {"name": "last_charttime", "scope": "visit.labs[]", "type": "datetime", "required": False},
    {"name": "reference_low", "scope": "visit.labs[]", "type": "number", "required": False},
    {"name": "reference_high", "scope": "visit.labs[]", "type": "number", "required": False},
    {"name": "reference_source", "scope": "visit.labs[]", "type": "string", "required": False},
    {"name": "notes_vi_discharge", "scope": "visit", "type": "textarea", "required": False},
    {"name": "notes_vi_radiology", "scope": "visit", "type": "textarea", "required": False},
    {"name": "note_meta", "scope": "visit", "type": "json", "required": False},
    {"name": "visit_context", "scope": "visit", "type": "json", "required": False},
    {"name": "medications", "scope": "visit", "type": "json_array", "required": False},
    {"name": "omr", "scope": "visit", "type": "json_array", "required": False},
    {"name": "recorded_at", "scope": "visit.clinical_context", "type": "datetime", "required": False},
    {"name": "systolic_bp", "scope": "visit.clinical_context", "type": "number", "required": False, "unit": "mmHg"},
    {"name": "diastolic_bp", "scope": "visit.clinical_context", "type": "number", "required": False, "unit": "mmHg"},
    {"name": "bmi", "scope": "visit.clinical_context", "type": "number", "required": False},
    {"name": "smoking_status", "scope": "visit.clinical_context", "type": "select", "required": False,
     "options": [{"value": "unknown", "label_vi": "Chưa rõ"}, {"value": "current", "label_vi": "Đang hút"}, {"value": "former_or_never", "label_vi": "Không hút hiện tại"}]},
    *[
        {"name": name, "scope": "visit.clinical_context", "type": "boolean_unknown", "required": False}
        for name in (
            "atrial_fibrillation", "heart_failure", "hypertension", "diabetes", "prior_stroke",
            "prior_tia", "vascular_disease", "cardiovascular_disease", "hypertension_treatment", "lvh",
        )
    ],
]


def schema_metadata(lab_names: list[str], horizon_keys: list[str], horizon_days: list[int]) -> dict:
    """Return metadata keyed by the same field names used in requests/results."""
    return {
        "labs": [
            {"name": name, "label_vi": LAB_LABELS_VI.get(name, name), "unit": LAB_CANONICAL_UNITS.get(name)}
            for name in lab_names
        ],
        "horizons": [
            {
                "label": key,
                "horizon_days": days,
                "label_vi": f"Nguy cơ đột quỵ trong {days} ngày",
            }
            for key, days in zip(horizon_keys, horizon_days, strict=True)
        ],
        "csv_xlsx_fields": [
            {"name": name, "label_vi": FIELD_LABELS_VI[name], "required": required}
            for name, required in CSV_XLSX_COLUMNS
        ],
        "field_labels_vi": FIELD_LABELS_VI,
        "form_fields": [
            {
                **field,
                "label_vi": FIELD_LABELS_VI[field["name"]],
                **({"options": [
                    {"value": name, "label_vi": LAB_LABELS_VI.get(name, name)} for name in lab_names
                ]} if field["scope"] == "visit.labs[]" and field["name"] == "name" else {}),
            }
            for field in FORM_FIELDS
        ],
    }
