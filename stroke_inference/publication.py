"""Publish immutable AI outputs alongside a separately attributed clinician review."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from uuid import uuid4

from .fhir_adapter import CONCEPT_SYSTEM


def build_input_snapshot(assessment: dict, input_data: dict, context: dict | None):
    return {"assessment_id": assessment["assessment_id"], "adapter_version": (context or {}).get("adapter_version"), "input": input_data, "model": assessment["model"], "used_version_refs": (context or {}).get("used_version_refs", [])}


def build_publication(assessment: dict, input_data: dict, context: dict | None, patient_ref: str, review: dict | None = None):
    def fhir_time(value):
        result = datetime.fromisoformat(value)
        if result.tzinfo is None:
            result = result.replace(tzinfo=ZoneInfo(os.environ.get("STROKE_INPUT_TIMEZONE", "Asia/Ho_Chi_Minh")))
        return result.isoformat()

    assessment = {**assessment, "index_time": fhir_time(assessment["index_time"]), "prediction": {**assessment["prediction"], "horizons": [{**h, "end_time": fhir_time(h["end_time"])} for h in assessment["prediction"]["horizons"]]}}
    publication_id = str(uuid4())
    entries = []
    profile_base = os.environ.get("MELIDATA_PROFILE_BASE_URL", "https://fhir.meliq.ai/StructureDefinition").rstrip("/")

    def add(resource, *, conditional=None):
        uri = "urn:uuid:" + str(uuid4())
        request = {"method": "POST", "url": resource["resourceType"]}
        if conditional:
            from urllib.parse import quote
            request["ifNoneExist"] = "identifier=" + quote(conditional, safe="")
        entries.append({"fullUrl": uri, "resource": resource, "request": request})
        return uri

    model = assessment["model"]
    release = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()
    device = add({"resourceType": "Device", "status": "active", "identifier": [{"system": "https://meliq.ai/id/model-release", "value": release}], "deviceName": [{"name": "HACED stroke", "type": "model-name"}], "version": [{"type": {"text": key}, "value": str(value)} for key, value in model.items() if key.endswith("sha256")]}, conditional="https://meliq.ai/id/model-release|" + release)
    snapshot = build_input_snapshot(assessment, input_data, context)
    raw = json.dumps(snapshot, ensure_ascii=False, allow_nan=False).encode()
    attachment = {"contentType": "application/json", "title": "Immutable AI input snapshot", "language": "vi"}
    if len(raw) <= 180000:
        attachment["data"] = base64.b64encode(raw).decode()
    else:
        public_base = os.environ.get("STROKE_PUBLIC_BASE_URL", "").rstrip("/")
        if not public_base:
            raise ValueError("Snapshot lớn: cần cấu hình STROKE_PUBLIC_BASE_URL hoặc nhập dữ liệu hồ sơ theo phạm vi nhỏ hơn")
        attachment["url"] = public_base + "/v1/assessments/" + assessment["assessment_id"] + "/input-snapshot"
    document = add({"resourceType": "DocumentReference", "meta": {"profile": [profile_base + "/meli-clinical-document"]}, "status": "current", "type": {"coding": [{"system": CONCEPT_SYSTEM, "code": "ai-input-snapshot"}]}, "subject": {"reference": patient_ref}, "date": assessment["created_at"], "content": [{"attachment": attachment}]})
    basis = [{"reference": r} for r in (context or {}).get("used_version_refs", [])] + [{"reference": document}]
    model_scores = {}
    for horizon in assessment["prediction"]["horizons"]:
        score_ref = add({"resourceType": "Observation", "meta": {"profile": [profile_base + "/meli-assessment-score"]}, "status": "final", "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "survey"}]}], "code": {"coding": [{"system": CONCEPT_SYSTEM, "code": horizon["label"] + "-model-score"}], "text": "Điểm mô hình chưa hiệu chuẩn"}, "subject": {"reference": patient_ref}, "effectiveDateTime": assessment["index_time"], "issued": assessment["created_at"], "method": {"text": "HACED uncalibrated model score"}, "device": {"reference": device}, "derivedFrom": [{"reference": document}], "valueQuantity": {"value": horizon["probability"], "unit": "1", "system": "http://unitsofmeasure.org", "code": "1"}, "component": [{"code": {"text": "Prediction horizon in days"}, "valueQuantity": {"value": horizon["horizon_days"], "unit": "days", "system": "http://unitsofmeasure.org", "code": "d"}}, {"code": {"text": "Technical threshold"}, "valueQuantity": {"value": assessment["prediction"]["threshold"], "unit": "1"}}]})
        basis.append({"reference": score_ref})
        model_scores[horizon["label"]] = score_ref
    if review:
        review_payload = {"assessment_id": assessment["assessment_id"], "ai_prediction": assessment["prediction"], "review": review}
        review_document = add({
            "resourceType": "DocumentReference", "meta": {"profile": [profile_base + "/meli-clinical-document"]},
            "status": "current", "type": {"coding": [{"system": CONCEPT_SYSTEM, "code": "ai-clinician-review"}]},
            "subject": {"reference": patient_ref}, "date": review["reviewed_at"],
            "description": "Nhận định người duyệt và kết quả AI gốc",
            "content": [{"attachment": {"contentType": "application/json", "language": "vi",
                "title": "Clinician review of AI evaluation", "data": base64.b64encode(json.dumps(review_payload, ensure_ascii=False, allow_nan=False).encode()).decode()}}],
        })
        basis.append({"reference": review_document})
        for horizon in review["horizons"]:
            reviewed_score = add({
                "resourceType": "Observation", "meta": {"profile": [profile_base + "/meli-assessment-score"]},
                "status": "final", "code": {"coding": [{"system": CONCEPT_SYSTEM, "code": horizon["label"] + "-reviewed-score"}], "text": "Điểm đánh giá sau duyệt"},
                "subject": {"reference": patient_ref}, "effectiveDateTime": assessment["index_time"], "issued": review["reviewed_at"],
                "method": {"text": "Clinician review of HACED suggestion; not a calibrated probability"},
                "derivedFrom": [{"reference": model_scores[horizon["label"]]}, {"reference": review_document}],
                "valueQuantity": {"value": horizon["score"], "unit": "1", "system": "http://unitsofmeasure.org", "code": "1"},
                "note": [{"text": review["note"] or "Người duyệt giữ nguyên điểm AI."}],
            })
            basis.append({"reference": reviewed_score})
    risk = {
        "resourceType": "RiskAssessment", "identifier": [{"system": "https://meliq.ai/id/melidx/publication", "value": publication_id}],
        "status": "final", "code": {"coding": [{"system": CONCEPT_SYSTEM, "code": "stroke-risk"}]},
        "subject": {"reference": patient_ref}, "occurrenceDateTime": review["reviewed_at"] if review else assessment["created_at"],
        "method": {"text": "Clinician-reviewed HACED–PhoBERT evaluation" if review else "HACED–PhoBERT; uncalibrated scores"}, "basis": basis,
        "prediction": [{"outcome": {"coding": [{"system": CONCEPT_SYSTEM, "code": "stroke-event"}]},
            "whenPeriod": {"start": assessment["index_time"], "end": h["end_time"]},
            "rationale": "Điểm số được lưu trong Observation; chưa có xác suất cá nhân đã hiệu chuẩn."} for h in assessment["prediction"]["horizons"]],
    }
    if review:
        for prediction, horizon in zip(risk["prediction"], review["horizons"]):
            prediction["rationale"] = f"Điểm sau duyệt: {horizon['score']}; điểm AI gốc: {horizon['ai_score']}. " + (review["note"] or "Người duyệt giữ nguyên điểm AI.")
        risk["note"] = [{"text": review["note"] or "Người duyệt giữ nguyên điểm AI."}]
    else:
        risk["performer"] = {"reference": device}
    add(risk)
    for comparator in assessment.get("comparators", []):
        if comparator.get("status") != "scored" or comparator.get("value") is None:
            continue
        add({"resourceType": "Observation", "meta": {"profile": [profile_base + "/meli-assessment-score"]}, "status": "final", "code": {"coding": [{"system": CONCEPT_SYSTEM, "code": comparator["id"]}], "text": comparator["label_vi"]}, "subject": {"reference": patient_ref}, "effectiveDateTime": assessment["index_time"], "method": {"text": comparator["id"]}, "valueQuantity": {"value": comparator["value"], "unit": comparator["unit"]}, "derivedFrom": [{"reference": document}], "note": [{"text": "; ".join(comparator.get("assumptions", []))}]})
    return {"publication_id": publication_id, "patient_ref": patient_ref, "bundle": {"resourceType": "Bundle", "type": "transaction", "entry": entries}}
