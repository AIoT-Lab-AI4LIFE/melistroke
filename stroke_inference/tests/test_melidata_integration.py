"""Opt-in HTTP + two real PostgreSQL databases; never uses a production tenant."""
import os
import base64
import copy
import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from melidata.tools.seed_stroke_demo import build_demo, INDEX_TIME
from stroke_inference.api import create_app
from stroke_inference.db import IdempotencyConflict, Storage
from stroke_inference.metadata import LAB_CANONICAL_UNITS
from stroke_inference.melidata_client import MelidataClient, MelidataError, MelidataSettings
from stroke_inference.tests.test_api import FakePredictor


class IntegrationPredictor(FakePredictor):
    lab_names = list(LAB_CANONICAL_UNITS)

    def manifest(self):
        return {
            "checkpoint_sha256": "test-checkpoint", "checkpoint_name": "test-only.pth",
            "config_sha256": "test-config", "vocab_sha256": "test-vocab",
            "lab_stats_sha256": "test-stats", "metadata": {"calibration": "uncalibrated"},
        }


@pytest.fixture()
def connected():
    base = os.environ.get("MELIDATA_TEST_BASE_URL")
    database = os.environ.get("STROKE_TEST_DATABASE_URL")
    if not base or not database:
        pytest.skip("Set MELIDATA_TEST_BASE_URL and STROKE_TEST_DATABASE_URL for disposable integration services")
    admin = MelidataClient(MelidataSettings(base_url=base)).for_request()
    if admin.access().get("grant_type") != "development":
        pytest.skip("Integration fixture requires an explicitly disposable development Melidata")
    tenant = "test-stroke-" + uuid4().hex[:12]
    other_tenant = tenant + "-other"
    for value in (tenant, other_tenant):
        admin.request("PUT", f"/internal/tenants/{value}", {"active": True, "version": 1})
    remote = MelidataClient(MelidataSettings(base_url=base, tenant_id=tenant)).for_request()
    try:
        remote.request("POST", "/api/v1/sources", {"source_key": "demo-stroke", "kind": "import", "name": "Synthetic integration test", "allowed_clients": ["stroke-inference"], "mapping_version": "demo-v1"})
        catalog = remote.catalog()
        labs = [c for c in catalog["concepts"] if c["kind"] == "lab"]
        staged = remote.request("POST", "/api/v1/sources/demo-stroke/events", build_demo(labs))
        remote.request("POST", f'/api/v1/imports/{staged["id"]}/commit', {})
        patient = remote.patients(identifier="MELI-DEMO-008")["entry"][0]["resource"]
        storage = Storage(database, tenant)
        with TestClient(create_app(predictor=IntegrationPredictor(), storage=storage, melidata=remote)) as api:
            yield api, remote, storage, f'Patient/{patient["id"]}', other_tenant
    finally:
        for value in (tenant, other_tenant):
            admin.request("PUT", f"/internal/tenants/{value}", {"active": False, "version": 2})


def test_shared_record_prediction_and_recoverable_publication(connected, monkeypatch):
    api, remote, storage, patient, other = connected
    body = {"patient_ref": patient, "index_time": INDEX_TIME, "time_policy": "source_as_of"}
    preview = api.post("/v1/stroke/context", json=body)
    assert preview.status_code == 200, preview.text
    assert len(preview.json()["input"]["input_visits"]) == 8
    assert api.post("/v1/stroke/context", json={**body, "index_time": "2024-01-15T09:00:00"}).status_code == 422
    assert api.post("/v1/stroke/predict-from-record", json={**body, "expected_context_digest": "stale"}).status_code == 409
    body["expected_context_digest"] = preview.json()["context_digest"]
    response = api.post("/v1/stroke/predict-from-record", json=body, headers={"Idempotency-Key": "same-request"})
    assert response.status_code == 201, response.text
    assessment = response.json()
    assessment_id = assessment["assessment_id"]
    assert assessment["patient_ref"] == patient
    assert assessment["publication"]["status"] == "unpublished"
    retry = api.post("/v1/stroke/predict-from-record", json=body, headers={"Idempotency-Key": "same-request"})
    assert retry.json()["assessment_id"] == assessment_id
    # Exercises the transaction-level check even when a concurrent caller bypasses the HTTP precheck.
    with pytest.raises(IdempotencyConflict):
        storage.save_assessment(patient_id=assessment["patient_id"], index_time_iso=assessment["index_time"], model_version_id=api.app.state.assessments.model_version_id, source="melidata", input_data=storage.get_assessment_input(assessment_id), result={}, patient_ref=patient, context={"request_intent": {**body, "time_policy": "system_as_of"}}, requested_by="local-user", idempotency_key="record:local-user:same-request")
    assert api.post("/v1/stroke/predict-from-record", json={**body, "time_policy": "system_as_of"}, headers={"Idempotency-Key": "same-request"}).status_code == 409
    assert api.get(f"/v1/assessments/{assessment_id}", headers={"x-tenant-id": other}).status_code == 404
    assert storage.for_tenant(other).get_assessment(assessment_id) is None
    assert api.get(f"/v1/assessments/{assessment_id}/input-snapshot").status_code == 200
    assert remote.request("GET", f"/fhir/r4/RiskAssessment?patient={patient}")["total"] == 0
    endpoint = f"/v1/assessments/{assessment_id}/publish"
    assert api.post(endpoint, json={"accepted": False}).status_code == 422
    assert api.post(endpoint, json={"accepted": True, "probabilityDecimal": 100}).status_code == 422
    original = MelidataClient.publish
    lost_response = [True]

    def remote_committed_then_connection_lost(self, payload):
        result = original(self, payload)
        if lost_response[0]:
            lost_response[0] = False
            raise MelidataError(502, "simulated-lost-response", "Synthetic transport failure")
        return result

    monkeypatch.setattr(MelidataClient, "publish", remote_committed_then_connection_lost)
    failed = api.post(endpoint, json={"accepted": True})
    assert failed.status_code == 502, failed.text
    saved = api.post(endpoint, json={"accepted": True})
    assert saved.status_code == 200, saved.text
    assert saved.json()["publication"]["status"] == "published"
    risks = remote.request("GET", f"/fhir/r4/RiskAssessment?patient={patient}")
    assert risks["total"] == 1
    risk = risks["entry"][0]["resource"]
    assert all("probabilityDecimal" not in p for p in risk["prediction"])
    assert "/_history/" in risk["performer"]["reference"]
    assert all("/_history/" in value["reference"] for value in risk["basis"])
    provenances = remote.request("GET", "/fhir/r4/Provenance")
    assert provenances["total"] == 1
    assert all("/_history/" in t["reference"] for t in provenances["entry"][0]["resource"]["target"])
    assert api.post(endpoint, json={"accepted": True}).json()["publication"]["status"] == "published"


def test_clinician_edits_are_durable_and_retries_cannot_change_the_approved_result(connected, monkeypatch):
    api, remote, storage, patient, _ = connected
    response = api.post("/v1/stroke/predict-from-record", json={"patient_ref": patient, "index_time": INDEX_TIME})
    assert response.status_code == 201, response.text
    original = response.json()
    endpoint = f'/v1/assessments/{original["assessment_id"]}/publish'
    review = {"horizons": [{"label": h["label"], "score": h["probability"]} for h in original["prediction"]["horizons"]], "note": "Nhận định giả lập: điều chỉnh theo hồ sơ."}
    review["horizons"][0]["score"] = 0.82
    assert api.post(endpoint, json={"accepted": True, "review": {**review, "note": " "}}).status_code == 422
    assert api.post(endpoint, json={"accepted": True, "review": {**review, "horizons": review["horizons"][:-1]}}).status_code == 422
    publish = MelidataClient.publish
    lost_response = [True]

    def committed_then_lost(self, payload):
        receipt = publish(self, payload)
        if lost_response[0]:
            lost_response[0] = False
            raise MelidataError(502, "simulated-lost-response", "Synthetic transport failure")
        return receipt

    monkeypatch.setattr(MelidataClient, "publish", committed_then_lost)
    assert api.post(endpoint, json={"accepted": True, "review": review}).status_code == 502
    stored = storage.get_assessment(original["assessment_id"])
    assert stored["review"]["horizons"][0]["score"] == 0.82
    assert stored["review"]["reviewed_by"] == "local-user"
    assert stored["prediction"] == original["prediction"]
    changed = copy.deepcopy(review)
    changed["horizons"][0]["score"] = 0.22
    assert api.post(endpoint, json={"accepted": True, "review": changed}).status_code == 409
    saved = api.post(endpoint, json={"accepted": True, "review": review})
    assert saved.status_code == 200, saved.text
    assert saved.json()["publication"]["status"] == "published"
    assert saved.json()["review"] == stored["review"]
    assert remote.request("GET", f"/fhir/r4/RiskAssessment?patient={patient}")["total"] == 1
    label = original["prediction"]["horizons"][0]["label"]
    observations = remote.request("GET", f"/fhir/r4/Observation?patient={patient}&code={label}-model-score,{label}-reviewed-score&_count=100")["entry"]
    scores = {c["code"]: e["resource"] for e in observations for c in e["resource"]["code"].get("coding", [])}
    assert scores[label + "-model-score"]["valueQuantity"]["value"] == 0.1
    assert scores[label + "-reviewed-score"]["valueQuantity"]["value"] == 0.82
    documents = remote.request("GET", f"/fhir/r4/DocumentReference?patient={patient}&_count=100")["entry"]
    document = next(e["resource"] for e in documents if any(c.get("code") == "ai-clinician-review" for c in e["resource"].get("type", {}).get("coding", [])))
    content = json.loads(base64.b64decode(document["content"][0]["attachment"]["data"]))
    assert content["review"] == stored["review"]
