"""Adapt v2 report evidence to the registry. Values remain proposals."""

import re

from db import uid
from dictionary import DISP, FORMS
from domain import expand, safe

NOTE_FIELDS = {
    "ptPathologicalHistory": "Tiền sử cá nhân",
    "ptPathologicalHistoryFamily": "Tiền sử gia đình",
    "pathologicalProcess": "Diễn biến bệnh",
    "clinicalSigns": "Dấu hiệu lâm sàng",
    "partExam": "Khám bộ phận",
    "fullExam": "Khám toàn thân",
    "subclinicalResult": "Tóm tắt cận lâm sàng",
    "clinicalNote": "Tóm tắt bệnh án",
    "treatmentDirection": "Hướng điều trị",
    "note": "Ghi chú",
}
VITALS = {
    "systolic_bp": ("Huyết áp tâm thu", "mmHg", "bloodPressureMax"),
    "diastolic_bp": ("Huyết áp tâm trương", "mmHg", "bloodPressureMin"),
    "pulse": ("Mạch", "lần/phút", "pulse"),
    "spo2": ("SpO₂", "%", "spo2"),
    "temperature": ("Nhiệt độ", "°C", "temperature"),
    "height_cm": ("Chiều cao", "cm", "height"),
    "weight_kg": ("Cân nặng", "kg", "weight"),
    "bmi_recorded": ("BMI ghi nhận", "kg/m²", "virBmi"),
}
LABS = dict(
    glucose="mmol/L",
    creatinine="µmol/L",
    hba1c="%",
    ldl="mmol/L",
    hdl="mmol/L",
    triglycerides="mmol/L",
    hemoglobin="g/L",
    platelets="10⁹/L",
    wbc="10⁹/L",
)
RISK = {
    "hypertension": "Tăng huyết áp",
    "diabetes": "Đái tháo đường",
    "dyslipidemia": "Rối loạn lipid máu",
    "atrial_fibrillation": "Rung nhĩ",
    "atrial_flutter": "Cuồng nhĩ",
    "coronary_disease": "Bệnh mạch vành",
    "heart_failure": "Suy tim",
}
MAP = {
    "Male": "Nam",
    "Female": "Nữ",
    "Inpatient": "Nội trú",
    "Outpatient": "Ngoại trú",
    "Day treatment": "Điều trị ngày",
    "Unknown encounter type": "Chưa rõ",
    "Documented": "Có",
    "Reported absent": "Không",
    "Conflicting": "Mâu thuẫn",
    "Unknown": "Chưa rõ",
    "Ischemic stroke": "Nhồi máu não",
    "Subarachnoid hemorrhage": "Xuất huyết dưới nhện",
    "Intracerebral hemorrhage": "Xuất huyết não",
    "Stroke sequelae": "Di chứng",
    "Mixed stroke codes": "Nhiều mã",
    "Unspecified stroke": "Chưa phân loại",
    "Transient ischemic attack": "TIA",
    "Other / missing diagnosis": "Chưa rõ",
    "First-ever (explicit documentation)": "Tiên phát có căn cứ",
    "Recurrent (rule-supported)": "Tái phát riêng biệt",
    "Undetermined": "Chưa rõ",
    "Not applicable": "Không áp dụng",
    "Use documented": "Có sử dụng",
    "Former use documented": "Đã bỏ",
    "Non-use reported": "Không sử dụng",
    "Planned / recommended": "Dự kiến",
    "Not performed explicitly": "Không thực hiện",
    "Mention; delivery unclear": "Có đề cập",
    "Performed / prescribed documented": "Đã thực hiện",
    **dict(
        zip(
            [
                "Transferred to another hospital",
                "Discharged",
                "Discharged with follow-up appointment",
                "Discharged with prescription",
                "Discharge at patient request",
                "Requested discharge with poor prognosis",
                "Recorded in-hospital death",
                "Left without permission",
                "Other / unknown",
            ],
            DISP.split("|"),
        )
    ),
}
ACUTE = {
    "Acute stroke supported": "Có",
    "Past stroke / follow-up": "Không",
    "Current nonstroke diagnosis": "Không",
    "Stroke-coded; timing unclear": "Chưa rõ",
    "Suspected / conflicting": "Nghi ngờ",
    "Insufficient information": "Chưa rõ",
}
SENSITIVE = {
    "patientCode",
    "treatmentCode",
    "inCode",
    "outCode",
    "endCode",
    "patientDob",
    "patientName",
    "patientAddress",
    "address",
    "htAddress",
    "communeName",
    "communeCode",
    "phone",
    "cccdNumber",
    "heinCardNumber",
    "patientRelativeMobile",
    "patientRelativePhone",
    "patientMotherName",
    "patientFatherName",
    "patientRelativeName",
    "patientWorkPlaceName",
}
ALLOWED = (
    set(NOTE_FIELDS)
    | set(v[2] for v in VITALS.values())
    | set(
        """patientGenderName provinceCode provinceName ethnicCode ethnicName careerCode careerName nationalCode nationalName treatmentTypeName inTime outTime inDepartmentName outDepartmentName hospitalizationReason hospitalizeReasonName hospitalizeReasonCode transferInIcdName transferInMediOrgName inIcdCode inIcdName inIcdSubCode inIcdText icdCode icdName icdSubCode icdText treatmentEndTypeName treatmentResultName breathRate virBodySurfaceArea hospitalizeDepartmentId branchName parentOrganizationName""".split()
    )
)


def redact(raw):
    return {
        k: safe(v) if k in ALLOWED and not isinstance(v, (list, dict)) else "[đã ẩn]"
        for k, v in raw.items()
    }


def build(r, base, versions):
    eid = r["encounter_id"]
    versions = sorted(versions, key=lambda t: ["BN3", "BN1", "BN2", "BN4"].index(t[0]))
    vals = {}
    for _, o in versions:
        for key, v in o.items():
            if key in ALLOWED and v not in (None, "", "-", "[đã ẩn]"):
                vals.setdefault(key, []).append(v)
    raw = {k: v[0] for k, v in vals.items()}
    llm = set(r.get("llm_fields_applied", "").split(";")) - {""}
    rows = []

    def get(k):
        return r.get(k) or None

    def conflict(msg):
        return [["conflict", msg]]

    def check(msg):
        return [["clarify", msg]]

    def flag(a, msg):
        return check(msg) if a else []

    def num(key):
        return float(r[key]) if get(key) else None

    def static(v):
        return {"v": v, "fixed": True, "src": "Danh mục"}

    def f(k="", paths="", v=None, flags=None, src=None):
        if v is None and k:
            v = MAP.get(get(k), get(k))
        if not k and v is None:
            v = raw.get(paths)
        p = paths.split()
        alerts = list(flags or [])
        if v == "Mâu thuẫn":
            alerts += conflict("Bằng chứng khẳng định và phủ định")
        if any(
            len(set(map(str, vals.get(x, [])))) > 1 for x in p if x not in NOTE_FIELDS
        ):
            alerts += conflict("Các bản JSON có giá trị khác nhau")
        if k and k + ":" in (r.get("llm_conflicts") or ""):
            alerts += check("Đề xuất chưa vượt qua kiểm tra bằng chứng")
        s = (
            "LLM"
            if k in llm
            else src or ("Quy tắc" if k else "JSON")
            if v is not None
            else "Thiếu"
        )
        result = {"v": v, "src": s}
        if k:
            result["var"] = k
        if p:
            result["paths"] = p
        if alerts:
            result["flags"] = alerts
        if k in llm:
            result["base"] = base.get(k)
        return result

    def add(kind, tag, title, **fields):
        spec = FORMS[kind]
        fields = {
            k: v
            for k, v in fields.items()
            if v.get("v") is not None or v.get("flags") or spec["fields"][k]["core"]
        }
        rows.append(
            dict(
                id=uid(eid, kind, tag),
                kind=kind,
                title=title,
                fields=fields,
                seq=len(rows),
            )
        )

    ageflags = (
        conflict("Tuổi không thống nhất giữa năm sinh và bệnh án")
        if get("age_conflict") == "True"
        else flag(not get("age"), "Cần tra tuổi khi vào viện")
    )
    add(
        "encounter_demographics",
        "",
        "Nhân khẩu học",
        recorded_sex=f(
            "sex",
            "patientGenderName",
            flags=conflict("Giới không đồng nhất")
            if get("sex_conflict") == "True"
            else [],
        ),
        age_at_encounter_years=f(
            "age", "patientDob clinicalNote", num("age"), ageflags
        ),
        age_precision=f(
            v="Theo năm sinh"
            if get("age_basis") == "Deidentified birth year"
            else "Theo văn bản"
            if get("age")
            else "Chưa rõ",
            src="Quy tắc",
        ),
        ethnicity_code=f(paths="ethnicCode"),
        residence_province_code=f(paths="provinceCode"),
        occupation_code=f(paths="careerCode"),
    )
    add(
        "visit_details",
        "",
        "Thông tin lượt",
        encounter_type=f("encounter_kind", "treatmentTypeName"),
        admit_time=f("admit_time", "inTime"),
        discharge_time=f(
            "discharge_time",
            "outTime",
            flags=conflict("Ra viện trước nhập viện")
            if get("negative_length_of_stay") == "True"
            else [],
        ),
        department_code=f(paths="inDepartmentName"),
        out_department=f(paths="outDepartmentName"),
        chief_complaint=f(paths="hospitalizationReason"),
    )
    acute = get("acute_status")
    rel = get("recurrence_group")
    add(
        "stroke_assessments",
        "",
        "Nhận định tại lượt",
        acute_stroke_status=f(
            "acute_status",
            "icdCode icdName",
            ACUTE.get(acute, "Chưa rõ"),
            flag(
                acute in ["Stroke-coded; timing unclear", "Suspected / conflicting"],
                "Chưa rõ thời điểm đột quỵ",
            ),
        ),
        stroke_subtype=f("stroke_type", "icdCode icdSubCode", src="ICD"),
        prior_stroke_status=f("prior_stroke_status", "ptPathologicalHistory"),
        previous_stroke_date=f("previous_stroke_date", "ptPathologicalHistory"),
        relationship_to_previous_episode=f(
            "recurrence_group",
            "",
            flags=flag(rel and rel != "Not applicable", "Đối chiếu tiền sử và đợt mới"),
            src="Tổng hợp",
        ),
        event_phase=f(
            v="Chưa rõ" if acute == "Acute stroke supported" else None, src="Quy tắc"
        ),
        symptom_onset_time=f(
            "onset_date",
            "pathologicalProcess",
            flags=conflict("Các mốc khởi phát khác nhau")
            if get("onset_date_conflict") == "True"
            else [],
        ),
    )
    for k, stage, title in [
        ("inIcd", "Vào viện", "Vào viện"),
        ("icd", "Ra viện", "Ra viện"),
    ]:
        if raw.get(k + "Code") or raw.get(k + "Name"):
            add(
                "diagnoses",
                k,
                title,
                code=f(paths=k + "Code"),
                display=f(paths=k + "Name"),
                stage=static(stage),
                rank=static("Chính"),
            )
        for code in sorted(
            set(re.findall(r"\b[A-Z]\d\d(?:\.\w+)?", str(raw.get(k + "SubCode", ""))))
        ):
            add(
                "diagnoses",
                k + code,
                title + " · kèm " + code,
                code=f(paths=k + "SubCode", v=code),
                stage=static(stage),
                rank=static("Kèm theo"),
            )
    for k, name in RISK.items():
        alerts = flag(
            k.startswith("atrial")
            and (
                "I48" in str(raw.get("icdSubCode"))
                or get("status_atrial_fibrillation") == "Documented"
            ),
            "Phân biệt rung nhĩ, cuồng nhĩ và thời điểm phát hiện",
        )
        add(
            "condition_assessments",
            k,
            name,
            condition_code=static(name),
            subject=static("Bản thân"),
            assertion_status=f(
                "status_" + k, "icdSubCode ptPathologicalHistory", flags=alerts
            ),
            diagnosis_timing=f(
                v="Chưa rõ" if get("status_" + k) == "Documented" else None,
                src="Quy tắc",
            ),
        )
    for k, name in {
        "smoking": "Hút thuốc",
        "alcohol": "Rượu bia",
        "domain_depression": "Trầm cảm",
        "domain_anxiety": "Lo âu",
        "domain_fatigue": "Mệt mỏi",
    }.items():
        if k.startswith("domain") and get(k) == "Unknown":
            continue
        add(
            "lifestyle_assessments",
            k,
            name,
            assessment_name=static(name),
            status_or_response=f(k, "ptPathologicalHistory"),
        )
    for k, (name, unit, path) in VITALS.items():
        bad = (
            path in (get("invalid_vital_fields") or "")
            or (k.endswith("_bp") and get("bp_order_conflict") == "True")
            or k == "bmi_recorded"
            and get("bmi_disagreement") == "True"
        )
        if get(k) or bad:
            add(
                "vital_measurements",
                k,
                name,
                name=static(name),
                unit=static(unit),
                value=f(
                    k,
                    path,
                    num(k),
                    conflict("Kiểm tra giá trị hoặc đơn vị") if bad else [],
                ),
                observation_group_id=static("BP") if k.endswith("_bp") else f(),
            )
    for test, inst in [("nihss", "NIHSS"), ("mrs", "mRS"), ("gcs", "GCS")]:
        for tp, when in [
            ("admission", "Vào viện"),
            ("premorbid", "Trước bệnh"),
            ("discharge", "Ra viện"),
            ("recorded", "Chưa rõ"),
        ]:
            k = test + "_" + tp
            if get(k) or get(k + "_conflict") == "True":
                add(
                    "neurological_assessments",
                    k,
                    inst,
                    instrument=static(inst),
                    total_score=f(
                        k,
                        "",
                        num(k),
                        conflict("Nhiều điểm khác nhau")
                        if get(k + "_conflict") == "True"
                        else [],
                    ),
                    timepoint=f(k, v=when, src="Quy tắc"),
                )
    for k, name in {
        "weakness": "Yếu / liệt",
        "speech": "Rối loạn ngôn ngữ",
        "dysphagia": "Rối loạn nuốt",
        "consciousness": "Rối loạn ý thức",
    }.items():
        add(
            "symptom_assessments",
            k,
            name,
            symptom_code=static(name),
            assertion_status=f("symptom_" + k, "partExam"),
        )
    for k, unit in LABS.items():
        if get("lab_" + k):
            add(
                "lab_results",
                k,
                k.upper() + " · tóm tắt",
                analyte_name=static(k.upper()),
                unit=static(unit),
                value_numeric=f("lab_" + k, "subclinicalResult", num("lab_" + k)),
                result_status=static("Trung vị các giá trị trích từ văn bản"),
            )
    for k in ("ct", "mri"):
        if get(k + "_report_mentioned") == "True":
            add(
                "imaging_studies",
                k,
                k.upper() + " · có đề cập",
                modality=f(k + "_report_mentioned", "subclinicalResult", k.upper()),
            )
    sub = str(raw.get("subclinicalResult", "")).lower()
    for pat, name in [
        (r"điện (?:tâm đồ|tim)|\becg\b", "ECG"),
        ("holter", "Holter"),
        ("siêu âm (?:doppler )?tim", "Siêu âm tim"),
    ]:
        if re.search(pat, sub):
            add(
                "cardiac_investigations",
                name,
                name + " · có đề cập",
                exam_type=f(paths="subclinicalResult", v=name, src="Quy tắc"),
                performed_status=f(
                    v="Có đề cập",
                    flags=check("Xác minh đã thực hiện và kết quả"),
                    src="Quy tắc",
                ),
            )
    for k, name in {
        "anticoagulant": "Chống đông",
        "antiplatelet": "Kháng kết tập tiểu cầu",
        "statin": "Statin",
    }.items():
        if get(k) not in ("Unknown", None):
            add(
                "medications",
                k,
                name,
                active_ingredient=static(name),
                status=f(
                    k,
                    v={
                        "Performed / prescribed documented": "Đã kê hoặc dùng",
                        "Planned / recommended": "Khuyến nghị",
                        "Not performed explicitly": "Không dùng",
                        "Conflicting": "Mâu thuẫn",
                    }.get(get(k), "Chưa rõ"),
                ),
            )
    for k in ["ivt", "evt", "rehabilitation"]:
        if (
            get(k) not in ("Unknown", None)
            or k != "rehabilitation"
            and get("stroke_type") == "Ischemic stroke"
        ):
            name = "Phục hồi chức năng" if k == "rehabilitation" else k.upper()
            add(
                "procedures" if k == "rehabilitation" else "reperfusion_assessments",
                k,
                name,
                procedure_name=static(name),
                status=f(k),
            )
    for k, name in NOTE_FIELDS.items():
        if raw.get(k):
            add("clinical_notes", k, name, note_type=static(name), text=f(paths=k))
    add(
        "encounter_outcomes",
        "",
        "Kết thúc điều trị",
        disposition=f(
            "disposition",
            "treatmentEndTypeName treatmentResultName",
            flags=conflict("Kết quả ra viện chưa thống nhất")
            if get("death_field_disagreement") == "True"
            else [],
        ),
        treatment_result=f(paths="treatmentResultName"),
    )
    add(
        "transfers",
        "in",
        "Chuyển đến",
        direction=static("Đến"),
        status=f(
            "transfer_in_documented",
            "transferInMediOrgName",
            "Có" if get("transfer_in_documented") == "True" else "Chưa rõ",
        ),
        from_facility_id=f(paths="transferInMediOrgName"),
    )
    if get("disposition") == "Transferred to another hospital":
        add(
            "transfers",
            "out",
            "Chuyển đi",
            direction=static("Đi"),
            status=f("disposition", "treatmentEndTypeName", "Có"),
        )
    return expand(rows, {})
