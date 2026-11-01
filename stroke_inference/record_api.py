from __future__ import annotations

import re
import hashlib
import json
from datetime import datetime
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .fhir_adapter import ADAPTER_VERSION, context_to_request
from .publication import build_input_snapshot, build_publication
from .melidata_client import MelidataError
from .db import IdempotencyConflict
from .review import ClinicianReview, normalize_review


class FromRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    patient_ref: str = Field(pattern=r"^Patient/[A-Za-z0-9.-]{1,64}$")
    index_time: datetime
    time_policy: Literal["source_as_of", "system_as_of"] = "source_as_of"
    expected_context_digest: str | None = None

    @field_validator("index_time")
    @classmethod
    def timezone_required(cls, value):
        if value.tzinfo is None:
            raise ValueError("index_time phải có timezone")
        return value


class PublishEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    accepted: Literal[True]
    patient_ref: str | None = Field(default=None, pattern=r"^Patient/[A-Za-z0-9.-]{1,64}$")
    review: ClinicianReview | None = None


def install_record_routes(app):
    router = APIRouter(tags=["Melidata stroke"])

    def session(request):
        client = getattr(request.state, "melidata", None)
        if client is None:
            raise HTTPException(503, "Chưa cấu hình MELIDATA_BASE_URL")
        return client

    def prepare(request, body):
        remote = session(request)
        context = remote.context(body.patient_ref, body.index_time.isoformat(), body.time_policy)
        catalog = remote.catalog()
        context["source_context_digest"] = context["context_digest"]
        context["context_digest"] = hashlib.sha256(json.dumps({"source": context["source_context_digest"], "catalog": catalog, "adapter": ADAPTER_VERSION}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if body.expected_context_digest and context["context_digest"] != body.expected_context_digest:
            raise HTTPException(409, "Hồ sơ đã thay đổi, cần tải dữ liệu mới trước khi dự đoán")
        payload, warnings, used = context_to_request(context, catalog, max_visits=app.state.predictor.max_visits)
        context.update(warnings=warnings, used_version_refs=used, adapter_version=ADAPTER_VERSION, mapping_catalog=catalog)
        return context, payload

    @router.get("/v1/melidata/status")
    def status():
        return {"enabled": app.state.melidata.enabled}

    @router.get("/v1/melidata/patients")
    def patients(request: Request, name: str | None = None, identifier: str | None = None, count: int = 20):
        return session(request).patients(name=name, identifier=identifier, _count=count)

    @router.post("/v1/stroke/context")
    def context(request: Request, body: FromRecord):
        try:
            ctx, payload = prepare(request, body)
            return {"context_digest": ctx["context_digest"], "time_policy": ctx["time_policy"], "warnings": ctx["warnings"], "input": payload.model_dump(mode="json")}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.post("/v1/stroke/predict-from-record", status_code=201)
    def predict_from_record(request: Request, body: FromRecord, idempotency_key: str | None = Header(default=None)):
        store = app.state.storage
        if idempotency_key and not re.fullmatch(r"[A-Za-z0-9._:-]{1,160}", idempotency_key):
            raise HTTPException(422, "Idempotency-Key không hợp lệ")
        actor = request.state.melidata_access["subject"]
        key = f"record:{actor}:{idempotency_key}" if idempotency_key else None
        intent = body.model_dump(mode="json")
        if key:
            previous = store.find_assessment_by_key(key)
            if previous:
                old_context = store.get_assessment_context(previous["assessment_id"])
                if old_context.get("request_intent") != intent:
                    raise HTTPException(409, "Idempotency-Key đã dùng cho yêu cầu khác")
                return previous
        try:
            ctx, payload = prepare(request, body)
            ctx["request_intent"] = intent
            return app.state.assessments.assess(payload, source="melidata", patient_ref=body.patient_ref, context=ctx, requested_by=actor, idempotency_key=key)
        except IdempotencyConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.get("/v1/assessments/{assessment_id}/input-snapshot")
    def snapshot(request: Request, assessment_id: UUID):
        session(request)
        result = app.state.storage.get_assessment_input(str(assessment_id))
        if result is None:
            raise HTTPException(404, "Assessment không tồn tại")
        return build_input_snapshot(app.state.storage.get_assessment(str(assessment_id)), result, app.state.storage.get_assessment_context(str(assessment_id)))

    @router.post("/v1/assessments/{assessment_id}/publish")
    def publish(request: Request, assessment_id: UUID, body: PublishEvaluation):
        remote = session(request)
        store = app.state.storage
        assessment = store.get_assessment(str(assessment_id))
        if assessment is None:
            raise HTTPException(404, "Assessment không tồn tại")
        patient_ref = assessment.get("patient_ref") or body.patient_ref
        if not patient_ref or (body.patient_ref and body.patient_ref != patient_ref):
            raise HTTPException(422, "Cần chọn đúng hồ sơ Patient trước khi lưu")
        patient = remote.read(patient_ref)
        if not assessment.get("patient_ref") and str(assessment["patient_id"]) not in {patient["id"], *[i.get("value") for i in patient.get("identifier", [])]}:
            raise HTTPException(422, "Mã bệnh nhân nhập tay không khớp định danh hồ sơ được chọn")
        try:
            actor = request.state.melidata_access["subject"]
            review = normalize_review(assessment, body.review, actor)
            payload = build_publication(assessment, store.get_assessment_input(str(assessment_id)), store.get_assessment_context(str(assessment_id)), patient_ref, review=review)
            publication = store.prepare_publication(str(assessment_id), patient_ref, actor, payload, review=review)
        except IdempotencyConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if publication["status"] != "published":
            try:
                result = remote.publish(publication["payload_json"])
            except MelidataError as exc:
                store.finish_publication(publication["id"], None, exc.code)
                raise
            store.finish_publication(publication["id"], result)
        return store.get_assessment(str(assessment_id))

    app.include_router(router)
