import copy
from threading import Thread
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from melidata.tools.seed_stroke_demo import build_demo, INDEX_TIME
from stroke_inference.fhir_adapter import context_to_request, CONCEPT_SYSTEM
from stroke_inference.metadata import LAB_CANONICAL_UNITS
from stroke_inference.melidata_client import MelidataClient, MelidataError, MelidataSettings


def example_context():
    event = build_demo([{"code": name, "unit": unit} for name, unit in LAB_CANONICAL_UNITS.items()])
    entries = event["bundle"]["entry"]
    refs = {e["fullUrl"]: f'{e["resource"]["resourceType"]}/test-{i}' for i, e in enumerate(entries)}

    def resolve(value):
        if isinstance(value, list):
            return [resolve(v) for v in value]
        if isinstance(value, dict):
            return {k: refs.get(v, v) if k == "reference" else resolve(v) for k, v in value.items()}
        return value

    result = []
    for e in entries:
        resource = resolve(e["resource"])
        resource["id"] = refs[e["fullUrl"]].split("/")[1]
        result.append({"resource": resource, "version_ref": refs[e["fullUrl"]] + "/_history/1", "source_key": "demo", "available_at_origin": event["available_at_origin"]})
    return {"query_complete": True, "entries": result, "index_time": INDEX_TIME, "warnings": []}


def test_fhir_adapter_preserves_eight_visits_vietnamese_notes_and_explicit_false():
    request, warnings, used = context_to_request(example_context(), {})
    assert len(request.input_visits) == 8
    assert all(len(v.labs) == 15 and v.notes_vi["discharge"] for v in request.input_visits)
    assert request.input_visits[-1].clinical_context.prior_stroke is False
    assert request.input_visits[-1].clinical_context.atrial_fibrillation is True
    assert request.input_visits[-1].demographics.race == "OTHER"
    assert not warnings
    assert used and all("/_history/" in r for r in used)


def test_adapter_aggregates_lab_but_excludes_wrong_units_and_future_encounters():
    context = example_context()
    entry = next(e for e in context["entries"] if e["resource"].get("code", {}).get("coding", [{}])[0].get("code") == "glucose")
    duplicate = copy.deepcopy(entry)
    duplicate["version_ref"] = "Observation/repeat/_history/1"
    duplicate["resource"]["id"] = "repeat"
    duplicate["resource"]["valueQuantity"]["value"] = 160
    context["entries"].append(duplicate)
    request, _, used = context_to_request(context, {})
    assert next(l.value for l in request.input_visits[0].labs if l.name == "glucose") == 150
    assert duplicate["version_ref"] in used
    duplicate["resource"]["valueQuantity"]["unit"] = "mmol/L"
    request, warnings, used = context_to_request(context, {})
    assert next(l.value for l in request.input_visits[0].labs if l.name == "glucose") == 140
    assert duplicate["version_ref"] not in used
    assert any(w["code"] == "lab-unit-or-value-unsupported" for w in warnings)
    context["index_time"] = "2021-01-11T09:00:00+07:00"
    with pytest.raises(ValueError, match="kết thúc"):
        context_to_request(context, {})


def test_adapter_requires_birthdate_and_never_assumes_missing_flags_are_false():
    context = example_context()
    context["entries"][0]["resource"]["birthDate"] = "1960"
    with pytest.raises(ValueError, match="ngày sinh"):
        context_to_request(context, {})
    context = example_context()
    context["entries"] = [e for e in context["entries"] if not any(c.get("system") == CONCEPT_SYSTEM and c.get("code") == "prior_stroke" for c in e["resource"].get("code", {}).get("coding", []))]
    request, _, _ = context_to_request(context, {})
    assert all(v.clinical_context.prior_stroke is None for v in request.input_visits)


def test_http_client_never_redirects_authorization():
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            hits.append(self.path)
            self.send_response(302)
            self.send_header("Location", "/capture-token")
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = MelidataClient(MelidataSettings(base_url=f"http://127.0.0.1:{server.server_port}")).for_request("Bearer opaque-token")
        with pytest.raises(MelidataError):
            client.request("GET", "/api/v1/access")
        assert hits == ["/api/v1/access"]
    finally:
        server.shutdown(); server.server_close(); thread.join()


def test_client_rejects_reference_injection_and_unsafe_tenant():
    client = MelidataClient(MelidataSettings(base_url="http://example.test"))
    with pytest.raises(MelidataError):
        client.read("Patient/../../admin")
    with pytest.raises(MelidataError):
        client.for_request(tenant_id="tenant\r\nx-injected: yes")


def test_stored_insights_require_all_source_read_permissions():
    with pytest.raises(MelidataError):
        MelidataClient.require_clinical_read({"scopes": ["user/Patient.read", "record.context.read"]})
    MelidataClient.require_clinical_read({"scopes": ["system/*.read", "record.context.read"]})
