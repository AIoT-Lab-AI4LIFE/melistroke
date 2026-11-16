"""Clinical counterexamples, chronology, cache gates and real CLI boundaries."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.bachmai_analysis.cleaning import reconcile
from src.bachmai_analysis.v2.enrichment import Response, cache_key, cache_lock, settings
from src.bachmai_analysis.v2.rules import extract
from src.bachmai_analysis.v2.sources import SOURCES, load, sha
from src.bachmai_recurrence.clinical import abstract
from src.bachmai_recurrence.dataset import iter_samples
from src.bachmai_recurrence.features import assessment_view, project
from src.bachmai_recurrence.io import (
    atomic_directory,
    digest,
    instant,
    time_value,
    write_json,
)
from src.bachmai_recurrence.labels import assign_episodes, label_encounter
from src.bachmai_recurrence.pipeline import (
    DIAGNOSIS,
    HISTORY,
    build,
    completed_results,
    load_prepared,
    make_samples,
    prepare,
    validate_dataset,
)

ROOT = Path(__file__).resolve().parents[1]


def raw(**kw):
    r = {
        "patientCode": "p1",
        "treatmentCode": "t1",
        "patientDob": "01/01/1960",
        "patientGenderName": "Nam",
        "inTime": "2026/03/01 12:00:00",
        "outTime": "2026/03/05 12:00:00",
        "treatmentTypeName": "Điều trị nội trú",
        "icdCode": "I63.9",
        "icdName": "Nhồi máu não cấp",
        "hospitalizationReason": "Yếu nửa người",
        "pathologicalProcess": "Sáng nay đột ngột yếu nửa người trái.",
        "ptPathologicalHistory": "Đột quỵ não cũ năm 2020.",
        "partExam": "Bệnh nhân tỉnh, yếu tay trái, huyết áp 140/90 mmHg.",
        "treatmentEndTypeName": "Ra viện",
        "treatmentResultName": "Đỡ",
    }
    r.update(kw)
    return r


def nonstroke(**kw):
    return raw(
        **{
            "icdCode": "H81.1",
            "icdName": "Chóng mặt tư thế kịch phát lành tính",
            "pathologicalProcess": "Sáng nay chóng mặt khi thay đổi tư thế, buồn nôn.",
            "hospitalizationReason": "Chóng mặt",
            **kw,
        }
    )


def derived(r):
    item = {
        "record": r,
        "source": {
            "batch": "BN1",
            "path": "BN1/source.json",
            "position": 0,
            "original": False,
            "raw_hash": sha(r),
        },
    }
    canonical = reconcile([item])[0][0]
    canonical["_source_records"] = [item]
    row, segments, evidence = abstract(canonical)
    encounter, full = project(canonical, row, segments, evidence)
    return {
        "canonical": encounter,
        "full_features": full,
        "rule_row": row,
        "final_row": row,
        "segments": segments,
        "evidence": evidence,
    }


def get_label(r):
    item = derived(r)
    return label_encounter(item["rule_row"], item["segments"], item["evidence"])


def fixture_sources(root):
    # Four deliveries; p1 has one completed historical record and one acute
    # target. A target with clear first-ever documentation has no observed past.
    data = [
        nonstroke(
            treatmentCode="past",
            inTime="2025/01/01 09:00:00",
            outTime="2025/01/02 10:00:00",
        ),
        raw(treatmentCode="recurrent"),
        raw(
            treatmentCode="first",
            patientCode="p2",
            ptPathologicalHistory="Không có tiền sử đột quỵ",
        ),
        nonstroke(treatmentCode="negative", patientCode="p3"),
        raw(
            treatmentCode="uncertain",
            patientCode="p4",
            icdName="Nhồi máu não",
            ptPathologicalHistory="",
            hospitalizationReason="Đánh giá sức khỏe",
            pathologicalProcess="Bệnh nhân đến khám để đánh giá sức khỏe và kiểm tra tình trạng hiện tại sau điều trị trước đó.",
            partExam="Bệnh nhân tỉnh, tiếp xúc tốt.",
        ),
    ]
    for i, (batch, folder) in enumerate(SOURCES):
        p = root / batch / folder
        p.mkdir(parents=True)
        objects = [data[0], data[1]] if i == 0 else [data[i + 1]]
        (p / "one.json").write_text(json.dumps(objects, ensure_ascii=False))
    return root


def cache_all_unknown(tasks, folder):
    folder.mkdir(exist_ok=True)
    config = settings()
    for task in tasks:
        claims = [
            {"variable": v, "value": "Unknown", "evidence_ids": []}
            for v in task["requested_variables"]
        ]
        response = {"claims": claims}
        Response.model_validate(response)
        key = cache_key(task, config)
        write_json(
            folder / (key + ".json"),
            {
                "task_id": task["task_id"],
                "status": "complete",
                "finish_reason": "stop",
                "output_repaired": False,
                "input_sha256": task["input_sha256"],
                "cache_key": key,
                "settings": config,
                "content": json.dumps(response),
                "validated_claims": [
                    {"claim": c, "valid": True, "reason": "Unknown retained"}
                    for c in claims
                ],
            },
        )


@pytest.mark.parametrize(
    "history,expected",
    [
        ("Đột quỵ não cũ năm 2020", 1),
        ("Không có tiền sử đột quỵ", 0),
        ("Khỏe mạnh", None),
        ("", None),
        ("Mẹ bị đột quỵ năm 2019", None),
    ],
)
def test_acute_labels_require_personal_history(history, expected):
    assert get_label(raw(ptPathologicalHistory=history))["label"] == expected


def test_old_imaging_does_not_establish_recurrence():
    assert (
        get_label(
            raw(
                ptPathologicalHistory="",
                subclinicalResult="Ổ nhồi máu não cũ phát hiện tình cờ",
            )
        )["label"]
        is None
    )


def test_source_confirmation_does_not_create_positive_or_negative():
    label = get_label(raw(ptPathologicalHistory=""))
    assert (
        label["label"] is None and label["source_confirmation_used_as_label"] is False
    )


def test_nonstroke_with_old_stroke_is_negative():
    label = get_label(
        nonstroke(icdSubCode="I10;I69", clinicalNote="Tiền sử: đột quỵ não cũ mRS 0.")
    )
    assert label["label"] == 0 and label["negative_subtype"] == "nonstroke_encounter"


def test_nonstroke_code_with_suspected_current_stroke_is_not_negative():
    assert (
        get_label(
            nonstroke(
                pathologicalProcess="Bệnh nhân yếu tay, theo dõi nhồi máu não, chờ MRI."
            )
        )["label"]
        is None
    )


def test_nonstroke_code_without_clinical_context_is_not_negative():
    label = get_label(nonstroke(pathologicalProcess="", clinicalNote="", partExam=""))
    assert label["label"] is None


def test_secondary_acute_stroke_code_does_not_become_negative():
    label = get_label(nonstroke(icdSubCode="I63.9", ptPathologicalHistory=""))
    assert label["label"] is None


def test_stable_followup_is_negative_not_recurrent():
    label = get_label(
        raw(
            icdName="Nhồi máu não",
            pathologicalProcess="Tái khám sau nhồi máu não, yếu tay như cũ, không có triệu chứng mới.",
        )
    )
    assert label["label"] == 0 and label["negative_subtype"] == "stable_followup"


def test_sequela_code_alone_is_not_enough_to_label_negative():
    assert (
        get_label(
            raw(
                icdCode="I69.3",
                icdName="Di chứng nhồi máu não",
                pathologicalProcess="",
                partExam="",
            )
        )["label"]
        is None
    )


def test_prevention_does_not_create_recurrence():
    label = get_label(
        raw(ptPathologicalHistory="", clinicalNote="Dự phòng đột quỵ tái phát.")
    )
    assert label["label"] is None


def test_prior_history_conflict_is_unresolved():
    assert get_label(raw(clinicalNote="Nhồi máu não lần đầu."))["label"] is None


def test_label_related_llm_disagreement_is_withheld():
    r = derived(raw())
    r["rule_row"]["llm_conflicts"] = "acute_status: rule/LLM disagreement"
    assert label_encounter(r["rule_row"], r["segments"], r["evidence"])["label"] is None


def test_no_current_final_diagnosis_or_label_phrase_in_assessment():
    r = derived(
        raw(
            clinicalNote="Nhồi máu não tái phát. Ra viện NIHSS 12.",
            pathologicalProcess="Sáng nay yếu tay, chẩn đoán nhồi máu não tái phát.",
        )
    )
    view = assessment_view(r["full_features"])
    text = json.dumps(view, ensure_ascii=False)
    assert "Ra viện NIHSS" not in text and "chẩn đoán nhồi máu não tái phát" not in text
    assert not view["modalities"]["diagnoses"]["records"]
    assert "Đột quỵ não cũ" in text


def test_untimed_labs_and_vitals_not_fabricated_as_initial_measurements():
    r = derived(
        raw(
            subclinicalResult="Glucose 7 mmol/L. CT sọ não: nhồi máu não.",
            bloodPressureMax=140,
        )
    )
    full = r["full_features"]
    lab = full["modalities"]["laboratory_results"]
    assert (
        lab["capture_status"] == "partial"
        and lab["records"][0]["numeric_series_available"] is False
    )
    assert "value" not in lab["records"][0]
    assert not assessment_view(full)["modalities"]["vital_signs_and_anthropometrics"][
        "records"
    ]
    assert (
        full["modalities"]["vital_signs_and_anthropometrics"]["records"][0][
            "available_time"
        ]
        is None
    )


@pytest.mark.parametrize(
    "value,precision",
    [
        ("2026/03/01", "day"),
        ("2026/03/01 12:00:00", "second"),
        ("2026-03-01T12:00:00+07:00", "second"),
        ("-", "unknown"),
        ("nonsense", "unknown"),
    ],
)
def test_time_precision(value, precision):
    t = time_value(value)
    assert t["precision"] == precision
    if precision in ("day", "unknown"):
        assert instant(t["value"]) is None
    else:
        assert instant(t["value"]).utcoffset().total_seconds() == 7 * 3600


def records_and_labels(*raws):
    records = [derived(r) for r in raws]
    labels = {
        r["rule_row"]["encounter_id"]: label_encounter(
            r["rule_row"], r["segments"], r["evidence"]
        )
        for r in records
    }
    assign_episodes(records, labels)
    return records, labels


def test_task_two_uses_only_completed_history_and_same_label():
    records, labels = records_and_labels(
        nonstroke(
            treatmentCode="past",
            inTime="2025/01/01 09:00:00",
            outTime="2025/01/02 10:00:00",
        ),
        nonstroke(
            treatmentCode="overlap",
            inTime="2026/02/28 09:00:00",
            outTime="2026/03/02 10:00:00",
        ),
        raw(treatmentCode="target"),
        nonstroke(
            treatmentCode="future",
            inTime="2026/04/01 09:00:00",
            outTime="2026/04/02 10:00:00",
        ),
    )
    samples, view, _ = make_samples(records, labels)
    target = records[2]["rule_row"]["encounter_id"]
    hist = next(s for s in samples[HISTORY] if s["target_encounter_id"] == target)
    diag = next(s for s in samples[DIAGNOSIS] if s["target_encounter_id"] == target)
    assert hist["input_encounter_ids"] == [records[0]["rule_row"]["encounter_id"]]
    assert hist["label"] == diag["label"] == 1
    assert validate_dataset(records, labels, samples, view)["passed"]


def test_no_observed_history_does_not_invent_task_two_input():
    records, labels = records_and_labels(raw())
    samples, _, _ = make_samples(records, labels)
    assert len(samples[DIAGNOSIS]) == 1 and samples[HISTORY] == []


def test_unlabelled_prior_visit_is_usable_history():
    records, labels = records_and_labels(
        raw(
            treatmentCode="past",
            ptPathologicalHistory="",
            inTime="2025/01/01 09:00:00",
            outTime="2025/01/02 10:00:00",
        ),
        raw(
            treatmentCode="target",
            pathologicalProcess="Sáng nay đột ngột nói khó và yếu chân.",
        ),
    )
    assert labels[records[0]["rule_row"]["encounter_id"]]["label"] is None
    assert len(make_samples(records, labels)[0][HISTORY]) == 1


@pytest.mark.parametrize(
    "past_end", ["2026/03/01 12:00:00", "2026/03/02 12:00:00", "-", "2026/02/28"]
)
def test_history_boundary_missing_and_date_only_are_excluded(past_end):
    records, labels = records_and_labels(
        nonstroke(treatmentCode="past", inTime="2026/02/27 10:00:00", outTime=past_end),
        raw(treatmentCode="target"),
    )
    assert make_samples(records, labels)[0][HISTORY] == []


def test_invalid_negative_stay_is_not_history():
    records, labels = records_and_labels(
        nonstroke(
            treatmentCode="past",
            inTime="2026/02/27 10:00:00",
            outTime="2026/02/26 10:00:00",
        ),
        raw(treatmentCode="target"),
    )
    assert records[0]["canonical"]["encounter"]["end_time"] is None
    assert make_samples(records, labels)[0][HISTORY] == []


@pytest.mark.parametrize(
    "same_onset,overlap,copied",
    [(True, False, False), (False, True, False), (False, False, True)],
)
def test_same_event_or_copied_onset_not_independent_positive(
    same_onset, overlap, copied
):
    a = raw(
        treatmentCode="a",
        pathologicalProcess="Khởi phát ngày 28/02/2026 đột ngột yếu nửa người trái.",
    )
    b = raw(
        treatmentCode="b",
        inTime="2026/03/03 12:00:00" if overlap else "2026/03/10 12:00:00",
        outTime="2026/03/15 12:00:00",
        pathologicalProcess="Sáng nay đột ngột yếu chân phải.",
    )
    if same_onset:
        b["pathologicalProcess"] = "Khởi phát ngày 28/02/2026 đột ngột nói khó."
    if copied:
        b["pathologicalProcess"] = a["pathologicalProcess"]
    records, labels = records_and_labels(a, b)
    assert labels[records[0]["rule_row"]["encounter_id"]]["label"] == 1
    assert labels[records[1]["rule_row"]["encounter_id"]]["label"] is None


def test_a_short_gap_alone_does_not_remove_a_distinct_event():
    _records, labels = records_and_labels(
        raw(
            treatmentCode="a",
            pathologicalProcess="Khởi phát ngày 28/02/2026 đột ngột yếu tay.",
        ),
        raw(
            treatmentCode="b",
            inTime="2026/03/06 12:00:00",
            outTime="2026/03/08 12:00:00",
            pathologicalProcess="Khởi phát ngày 06/03/2026 đột ngột nói khó.",
        ),
    )
    assert all(l["label"] == 1 for l in labels.values())


def test_future_demographics_not_backfilled_into_previous_snapshot(tmp_path):
    fixture_sources(tmp_path)
    path = tmp_path / SOURCES[0][0] / SOURCES[0][1] / "one.json"
    old = nonstroke(
        treatmentCode="old", inTime="2025/01/01 09:00:00", outTime="2025/01/02 09:00:00"
    )
    future = nonstroke(
        treatmentCode="future", patientDob="01/01/1980", patientGenderName="Nữ"
    )
    path.write_text(json.dumps([old, future]))
    records = load(tmp_path, retain_source_records=True)[0]
    r = next(r for r in records if r["treatmentCode"] == "old")
    assert r["sex_conflict"] is True
    row, segments, evidence = extract(r)
    _, view = project(r, row, segments, evidence)
    demo = view["modalities"]["demographics"]
    assert demo["recorded_sex"] == "male" and demo["age_at_encounter_years"] == 65


def test_source_cap_is_applied_before_opening_json(tmp_path):
    fixture_sources(tmp_path)
    p = tmp_path / SOURCES[0][0] / SOURCES[0][1]
    (p / "zzz.json").write_text("malformed, must not be opened by smoke")
    _records, _, manifest, *_ = load(tmp_path, max_files_per_source=1)
    assert len(manifest) == 4
    with pytest.raises(ValueError):
        load(tmp_path)


def test_missing_identifiers_audited_not_guessed(tmp_path):
    fixture_sources(tmp_path)
    p = tmp_path / SOURCES[0][0] / SOURCES[0][1] / "bad.json"
    p.write_text(json.dumps(raw(patientCode="")))
    _, _, _, _, _, invalid = load(tmp_path)
    assert len(invalid) == 1


def test_duplicate_and_conflicting_identity_quarantined(tmp_path):
    fixture_sources(tmp_path)
    p = tmp_path / SOURCES[1][0] / SOURCES[1][1] / "copy.json"
    p.write_text(json.dumps(raw(treatmentCode="recurrent", patientCode="different")))
    records = load(tmp_path)[0]
    assert (
        next(r for r in records if r["treatmentCode"] == "recurrent")["quarantined"]
        is True
    )


def test_rules_build_and_model_independent_loader(tmp_path):
    source = fixture_sources(tmp_path / "raw")
    work, out = tmp_path / "work", tmp_path / "clean"
    prep = prepare(source, work, max_files_per_source=1)
    assert (
        prep["scope"] == "smoke" and prep["encounters"] == 5 and prep["llm_tasks"] > 0
    )
    summary = build(work, out, mode="rules-only")
    assert summary["tasks"][DIAGNOSIS]["positive_samples"] == 1
    assert summary["tasks"][HISTORY]["samples"] == 1
    assert json.loads((out / "audit/validation.json").read_text())["passed"]
    sample = next(iter_samples(out, HISTORY))
    assert sample["label"] == 1 and len(sample["inputs"]["encounters"]) == 1
    assert "label" not in json.dumps(sample["inputs"])
    assert "target_encounter_id" not in json.dumps(sample["inputs"])
    assert sample["metadata"]["cv_group_id"] == sample["metadata"]["patient_id"]
    manifest = json.loads((out / "dataset_manifest.json").read_text())
    assert (
        manifest["preassigned_splits"] is False and manifest["horizon_labels"] is False
    )
    before = digest(out / "dataset_manifest.json")
    with pytest.raises(ValueError, match="already exists"):
        build(work, out, mode="rules-only")
    assert before == digest(out / "dataset_manifest.json")


def test_incomplete_llm_cache_does_not_publish_dataset(tmp_path):
    source = fixture_sources(tmp_path / "raw")
    prepare(source, tmp_path / "work")
    with pytest.raises(ValueError, match="cache incomplete"):
        build(tmp_path / "work", tmp_path / "clean", llm_cache=tmp_path / "empty_cache")
    assert not (tmp_path / "clean").exists()


def test_valid_llm_cache_reused_without_model_call(tmp_path):
    prepare(fixture_sources(tmp_path / "raw"), tmp_path / "work")
    _, _, tasks = load_prepared(tmp_path / "work")
    cache_all_unknown(tasks, tmp_path / "cache")
    summary = build(tmp_path / "work", tmp_path / "clean", llm_cache=tmp_path / "cache")
    assert summary["llm"]["complete"] == len(tasks) and summary["network_calls"] == 0


def test_build_refuses_cache_being_written(tmp_path):
    prepare(fixture_sources(tmp_path / "raw"), tmp_path / "work")
    _, _, tasks = load_prepared(tmp_path / "work")
    cache_all_unknown(tasks, tmp_path / "cache")
    with (
        cache_lock(tmp_path / "cache"),
        pytest.raises(ValueError, match="Another inference job"),
    ):
        build(tmp_path / "work", tmp_path / "clean", llm_cache=tmp_path / "cache")
    assert not (tmp_path / "clean").exists()


@pytest.mark.parametrize(
    "failure",
    [
        "corrupt",
        "missing_claim",
        "duplicate_claim",
        "different_claim",
        "missing_content",
        "duplicate_complete",
        "truncated",
        "repaired",
    ],
)
def test_invalid_cache_is_rejected(tmp_path, failure):
    prepare(fixture_sources(tmp_path / "raw"), tmp_path / "work")
    _, _, tasks = load_prepared(tmp_path / "work")
    folder = tmp_path / "cache"
    cache_all_unknown(tasks, folder)
    path = next(folder.glob("*.json"))
    r = json.loads(path.read_text())
    if failure == "corrupt":
        path.write_text("{")
    elif failure == "missing_content":
        r.pop("content")
        write_json(path, r)
    elif failure == "different_claim":
        r["validated_claims"][0]["claim"]["value"] = "Documented"
        write_json(path, r)
    elif failure == "duplicate_complete":
        (folder / "duplicate.json").write_bytes(path.read_bytes())
    elif failure in ("truncated", "repaired"):
        if failure == "truncated":
            r["finish_reason"] = "length"
        else:
            r["output_repaired"] = True
        write_json(path, r)
    else:
        content = json.loads(r["content"])
        content["claims"] = [] if failure == "missing_claim" else content["claims"] * 2
        r["content"] = json.dumps(content)
        write_json(path, r)
    with pytest.raises(ValueError):
        completed_results(folder, tasks)


def test_tampered_preparation_is_rejected(tmp_path):
    prepare(fixture_sources(tmp_path / "raw"), tmp_path / "work")
    with (tmp_path / "work/llm_tasks.jsonl").open("a") as f:
        f.write("{}\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_prepared(tmp_path / "work")


def test_tampered_dataset_is_rejected_by_loader(tmp_path):
    prepare(fixture_sources(tmp_path / "raw"), tmp_path / "work")
    build(tmp_path / "work", tmp_path / "clean", mode="rules-only")
    (tmp_path / "clean/tasks" / HISTORY / "samples.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        list(iter_samples(tmp_path / "clean", HISTORY))


def test_atomic_output_cleanup_and_nested_writers(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(RuntimeError), atomic_directory(out) as stage:
        (stage / "partial").write_text("partial")
        with pytest.raises(ValueError, match="Another process"), atomic_directory(out):
            pass
        raise RuntimeError("injected failure")
    assert not out.exists() and not list(tmp_path.glob(".out.building-*"))


def test_builder_refuses_raw_directory_output(tmp_path):
    source = fixture_sources(tmp_path / "raw")
    with pytest.raises(ValueError, match="protected"):
        prepare(source, source / "output")
    prepare(source, tmp_path / "work")
    with pytest.raises(ValueError, match="protected"):
        build(tmp_path / "work", source / "output", mode="rules-only")


def test_cli_bad_arguments_nonzero_without_creating_output(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/build_bachmai_recurrence_dataset.py"),
            "prepare",
            "--work-dir",
            str(tmp_path / "work"),
            "--max-files-per-source",
            "0",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2 and not (tmp_path / "work").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "future_history",
        "target_in_history",
        "wrong_label",
        "wrong_patient",
        "fixed_fold",
        "label_feature",
        "quarantined",
    ],
)
def test_validation_rejects_leakage_and_supervision_faults(fault):
    records, labels = records_and_labels(
        nonstroke(
            treatmentCode="past",
            inTime="2025/01/01 09:00:00",
            outTime="2025/01/02 10:00:00",
        ),
        raw(treatmentCode="target"),
    )
    samples, views, _ = make_samples(records, labels)
    sample = samples[HISTORY][0]
    if fault == "future_history":
        records[0]["canonical"]["encounter"]["end_time"] = "2027-01-01T09:00:00+07:00"
    elif fault == "target_in_history":
        sample["input_encounter_ids"].append(sample["target_encounter_id"])
    elif fault == "wrong_label":
        sample["label"] = 0
    elif fault == "wrong_patient":
        sample["patient_id"] = "another-patient"
    elif fault == "fixed_fold":
        sample["fold_id"] = 1
    elif fault == "label_feature":
        records[0]["full_features"]["modalities"]["demographics"][
            "recurrence_group"
        ] = "recurrent"
    else:
        records[0]["rule_row"]["quarantined"] = True
    with pytest.raises(ValueError, match="validation failed"):
        validate_dataset(records, labels, samples, views)


def test_code_version_change_requires_new_preparation(tmp_path, monkeypatch):
    prepare(fixture_sources(tmp_path / "raw"), tmp_path / "work")
    monkeypatch.setattr(
        "src.bachmai_recurrence.pipeline.code_fingerprint",
        lambda: {"changed": "version"},
    )
    with pytest.raises(ValueError, match="code changed"):
        load_prepared(tmp_path / "work")


def test_no_original_json_or_excel_is_read(tmp_path):
    source = fixture_sources(tmp_path / "raw")
    forbidden = source / "BN3/benh-an-dot-3-by-code"
    forbidden.mkdir()
    (forbidden / "original.json").write_text("invalid JSON")
    (source / "report.xlsx").write_text("not a real workbook")
    assert prepare(source, tmp_path / "work")["encounters"] == 5


def test_full_scope_flag_does_not_depend_on_number_of_actual_files(tmp_path):
    result = prepare(fixture_sources(tmp_path / "raw"), tmp_path / "work")
    assert result["scope"] == "full" and result["max_files_per_source"] is None


def test_model_loader_removes_provenance_identifiers(tmp_path):
    prepare(fixture_sources(tmp_path / "raw"), tmp_path / "work")
    build(tmp_path / "work", tmp_path / "clean", mode="rules-only")
    inputs = json.dumps(next(iter_samples(tmp_path / "clean", HISTORY))["inputs"])
    assert (
        "record_id" not in inputs
        and "evidence_ids" not in inputs
        and "source_fields" not in inputs
    )


def test_time_offsets_have_one_sortable_normal_form():
    a = time_value("2026-03-01T01:00:00Z")
    b = time_value("2026-03-01T08:00:00+07:00")
    assert a["value"] == b["value"]
