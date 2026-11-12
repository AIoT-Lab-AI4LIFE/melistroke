"""Validate the evaluator, without contacting an LLM or using clinical gold labels."""
import json

from tools.evaluate_bachmai_qwen import (
    ROOT, Extraction, aggregate, prepare_case, quote_checks, system_prompt,
)


def test_real_input_keeps_summary_and_secondary_diagnoses_but_omits_identifiers():
    case = {"source_file": "data/raw/BachMai/BN4/mimic-by-code-deid/000005640281.json"}
    record = prepare_case(case)
    fields = record["encounters"][0]["fields"]
    assert "đột quỵ não cũ" in fields["clinicalNote"]
    assert "I69" in fields["icdSubCode"]
    assert not {"patientCode", "patientDob", "patientAddress", "phone"} & fields.keys()


def test_quote_must_be_exact_and_in_the_claimed_field_and_encounter():
    record = {"encounters": [{"encounter_id": "E1", "fields": {"clinicalNote": "Đột quỵ não cũ.\nTăng huyết áp."}}]}
    evidence = [
        {"encounter_id": "E1", "field": "clinicalNote", "quote": "Đột quỵ não cũ.", "supports": ["prior_stroke"]},
        {"encounter_id": "E1", "field": "icdText", "quote": "Đột quỵ não cũ.", "supports": ["prior_stroke"]},
        {"encounter_id": "E2", "field": "clinicalNote", "quote": "Đột quỵ não cũ.", "supports": ["prior_stroke"]},
        {"encounter_id": "E1", "field": "clinicalNote", "quote": "Đột quỵ ... Tăng huyết áp.", "supports": ["prior_stroke"]},
    ]
    checked = quote_checks({"evidence": evidence}, record)
    assert [r["exact_match"] for r in checked] == [True, False, False, False]


def test_whitespace_match_is_reported_separately_not_repaired():
    record = {"encounters": [{"encounter_id": "E1", "fields": {"clinicalNote": "Đột quỵ\n não cũ"}}]}
    prediction = {"evidence": [{"encounter_id": "E1", "field": "clinicalNote", "quote": "Đột quỵ não cũ", "supports": ["prior_stroke"]}]}
    checked = quote_checks(prediction, record)
    assert not checked[0]["exact_match"]
    assert checked[0]["whitespace_normalized_match"]
    assert prediction["evidence"][0]["quote"] == "Đột quỵ não cũ"


def test_invalid_output_stays_in_accuracy_denominator():
    rows = [{"mode": "thinking", "kind": "synthetic_single", "expected": {"prior_stroke": "documented"},
             "schema_valid": False, "finish_reason": "length", "elapsed_seconds": 2}]
    stats = aggregate(rows)["thinking"]
    assert stats["n_requests"] == stats["truncated"] == 1
    assert stats["schema_valid"] == 0
    assert stats["by_kind"]["synthetic_single"]["by_field"]["prior_stroke"] == {"correct": 0, "n": 1}


def test_fixture_references_are_valid_and_v2_explains_all_statuses():
    cases = json.loads((ROOT / "tests/fixtures/bachmai_qwen_pilot.json").read_text())
    assert len({c["id"] for c in cases}) == len(cases) == 35
    for case in cases:
        if case["kind"].startswith("synthetic"):
            Extraction.model_validate({**case["expected"], "evidence": []})
    prompt = system_prompt("v2")
    assert "explicitly_denied: explicit stroke-specific denial" in prompt
    assert '"$defs"' in prompt
