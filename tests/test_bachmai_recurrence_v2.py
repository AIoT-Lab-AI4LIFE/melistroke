"""Regression cases for semantic errors found during the full v1 audit."""

from copy import deepcopy

import pytest

from src.bachmai_analysis.cleaning import reconcile
from src.bachmai_analysis.v2.sources import CLINICAL_FIELDS, sha
from src.bachmai_recurrence.clinical import abstract, mask_dates, merge_proposals
from src.bachmai_recurrence.features import assessment_view, history_view, project
from src.bachmai_recurrence.labels import label_encounter


def record(**values):
    r = {
        "patientCode": "p",
        "treatmentCode": "t",
        "patientDob": "01/01/1960",
        "patientGenderName": "Nam",
        "inTime": "2026/03/11 12:00:00",
        "outTime": "2026/03/15 12:00:00",
        "icdCode": "I63.9",
        "icdName": "Nhồi máu não cấp",
        "pathologicalProcess": "Sáng nay đột ngột yếu nửa người phải.",
        "hospitalizationReason": "Yếu nửa người",
        "partExam": "Bệnh nhân tỉnh, yếu nửa người phải.",
        "treatmentTypeName": "Điều trị nội trú",
    }
    r.update(values)
    return r


def derive(*versions):
    items = [
        {
            "record": r,
            "source": {
                "batch": "BN1",
                "path": f"BN1/{i}.json",
                "position": 0,
                "original": False,
                "raw_hash": sha(r),
            },
        }
        for i, r in enumerate(versions)
    ]
    r = reconcile(items)[0][0]
    r["_source_records"] = items
    r["_versions"] = [
        {
            "fields": {
                k: x["record"][k] for k in CLINICAL_FIELDS if x["record"].get(k)
            },
            "source": x["source"],
        }
        for x in items
    ]
    row, ss, ev = abstract(r)
    return r, row, ss, ev


@pytest.mark.parametrize(
    "narrative",
    [
        "Lần gần nhất bệnh nhân còn bình thường là 10h ngày 11/03/2026. 11h bệnh nhân yếu tay, chụp MRI nhồi máu não.",
        "Theo thông tin người nhà, sáng nay bệnh nhân xuất hiện yếu tay, chụp MRI nhồi máu não.",
        "Bệnh diễn biến sáng nay đột ngột yếu tay do nhồi máu não.",
        "Vào viện vì nói khó, phát hiện nhồi máu não.",
    ],
)
def test_history_header_does_not_capture_current_event(narrative):
    _, row, ss, ev = derive(record(clinicalNote="Tiền sử: Tăng huyết áp\n" + narrative))
    assert row["prior_stroke_status"] == "Unknown"
    assert label_encounter(row, ss, ev)["label"] is None


def test_mixed_valve_history_and_current_infarction():
    _, row, _ss, _ev = derive(
        record(
            clinicalNote="Tiền sử: Thay van tim năm 2017 dùng thuốc đều vào viện vì nói khó, chụp MRI nhồi máu não."
        )
    )
    assert row["prior_stroke_status"] == "Unknown"


def test_conflicting_surgery_dates_do_not_establish_prior_stroke():
    a = record(
        ptPathologicalHistory="Mổ xuất huyết não 12/06/1952",
        icdCode="I61",
        icdName="Xuất huyết não cấp",
    )
    b = record(
        ptPathologicalHistory="Mổ xuất huyết não 12/03/2026",
        icdCode="I61",
        icdName="Xuất huyết não cấp",
    )
    _, row, ss, ev = derive(a, b)
    assert any(s["date_conflict"] for s in ss)
    assert row["prior_stroke_status"] == "Unknown"
    assert label_encounter(row, ss, ev)["label"] is None


def test_retrospective_procedure_is_not_a_prior_stroke():
    _, row, _ss, _ev = derive(
        record(ptPathologicalHistory="Mổ xuất huyết não 10/03/2026")
    )
    assert row["prior_stroke_status"] == "Unknown"


@pytest.mark.parametrize(
    "history",
    [
        "Đột quỵ não cũ",
        "Tiền sử: Đột quỵ não",
        "Nhồi máu não 2 lần",
        "Đột quỵ não cách 3 năm",
    ],
)
def test_genuine_personal_history_survives(history):
    _, row, ss, ev = derive(record(ptPathologicalHistory=history))
    assert row["prior_stroke_status"] == "Documented"
    assert label_encounter(row, ss, ev)["label"] == 1


def test_family_history_is_not_personal():
    _, row, _ss, _ev = derive(
        record(
            ptPathologicalHistoryFamily="Mẹ bị đột quỵ não cũ",
            clinicalNote="Tiền sử: Tăng huyết áp",
        )
    )
    assert row["prior_stroke_status"] == "Unknown"


def test_rehabilitation_contact_not_a_new_recurrence():
    _, row, ss, ev = derive(
        record(
            inDepartmentName="Nội trú - Viện Phục hồi chức năng",
            ptPathologicalHistory="Đột quỵ não cũ",
            pathologicalProcess="Đột quỵ não từ tháng 1 đã điều trị một đợt, hiện tại còn liệt nửa người phải vào viện PHCN tiếp.",
            clinicalNote="Khởi phát tháng 1 đột ngột liệt, chụp MRI nhồi máu não cấp. Hiện tại vào tập tiếp.",
        )
    )
    assert row["event_phase"] == "recovery_or_continuation"
    assert label_encounter(row, ss, ev)["label"] is None


def test_routine_followup_retains_negative_label():
    _, row, ss, ev = derive(
        record(
            hospitalizationReason="Tái khám",
            pathologicalProcess="Nhồi máu não đã điều trị ra viện, nay tái khám.",
            icdName="Nhồi máu não",
        )
    )
    assert row["event_phase"] == "stable_followup"
    assert label_encounter(row, ss, ev)["label"] == 0


def test_new_symptoms_at_followup_not_automatically_negative():
    _, row, ss, ev = derive(
        record(
            hospitalizationReason="Tái khám",
            pathologicalProcess="Sáng nay đột ngột yếu tay, nói khó.",
        )
    )
    assert label_encounter(row, ss, ev)["label"] is None


def test_whole_summary_cannot_enter_assessment_via_clinical_signs():
    text = (
        "Bệnh nhân vào viện vì yếu tay. Sau 7 ngày điều trị, chụp CT rồi cho ra viện."
    )
    r, row, ss, ev = derive(record(clinicalSigns=text, clinicalNote=text))
    _, full = project(r, row, ss, ev)
    view = assessment_view(full)
    assert not any(
        "clinicalSigns" in x["source_fields"]
        for x in view["modalities"]["clinical_notes"]["records"]
    )


def test_treatment_tail_removed_but_initial_symptoms_retained():
    r, row, ss, ev = derive(
        record(
            pathologicalProcess="Sáng nay đột ngột yếu tay. Sau 7 ngày điều trị bệnh nhân ra viện."
        )
    )
    _, full = project(r, row, ss, ev)
    notes = assessment_view(full)["modalities"]["clinical_notes"]["records"]
    text = "\n".join(x["text"] for x in notes)
    assert (
        "đột ngột yếu tay" in text
        and "Sau 7 ngày" not in text
        and "ra viện" not in text
    )


def test_dates_redacted_only_in_predictor_views():
    r, row, ss, ev = derive(
        record(pathologicalProcess="Sáng nay yếu tay, vào viện ngày 11/03/2026.")
    )
    canonical, full = project(r, row, ss, ev)
    history = history_view(full)
    assert "11/03/2026" in str(canonical)
    assert "11/03/2026" not in str(history)
    assert "11/03/2026" not in str(assessment_view(full))
    assert mask_dates("năm 2020, 11/03/2026") == "[YEAR_UNVERIFIED], [DATE_UNVERIFIED]"


def test_legacy_resolved_rule_cannot_override_safe_unknown():
    _, row, ss, _ev = derive(
        record(
            clinicalNote="Tiền sử: Tăng huyết áp\nLần gần nhất bình thường 10h, nhồi máu não sáng nay."
        )
    )
    old = deepcopy(row)
    old["prior_stroke_status"] = "Documented"
    old["llm_fields_applied"] = ""
    final = merge_proposals(row, old, ss)
    assert final["prior_stroke_status"] == "Unknown"


@pytest.mark.parametrize(
    "history",
    [
        "Nhồi máu não",
        "chảy máu não, não thất",
        "Nhồi máu tiểu não",
        "Nhồi máu não 2/2026",
    ],
)
def test_history_field_name_alone_does_not_establish_prior_event(history):
    _, row, _ss, _ev = derive(record(ptPathologicalHistory=history))
    assert row["prior_stroke_status"] == "Unknown"


@pytest.mark.parametrize(
    "start",
    [
        "Khoảng 05h sáng",
        "Bệnh nhân ngủ dậy lúc 05h00",
        "Khoảng 1h30 ngày",
        "Cách vào viện hai ngày",
    ],
)
def test_numeric_narrative_prefix_cannot_inherit_history(start):
    _, row, _ss, _ev = derive(
        record(
            clinicalNote="Tiền sử: Tăng huyết áp\n"
            + start
            + " bệnh nhân yếu tay vào viện chụp MRI nhồi máu não."
        )
    )
    assert row["prior_stroke_status"] == "Unknown"


def test_old_silent_imaging_inside_clinical_note_not_prior_clinical_stroke():
    _, row, _ss, _ev = derive(
        record(
            clinicalNote="Chụp MRI sọ não: Hình ảnh ổ nhồi máu não cũ phát hiện tình cờ."
        )
    )
    assert row["prior_stroke_status"] == "Unknown"


@pytest.mark.parametrize(
    "text",
    [
        "11/03/2026",
        "11.03.2026",
        "11-03-2026",
        "2026-03-11",
        "2026/03/11",
        "3/2026",
        "năm 2026",
        "nam 2026",
    ],
)
def test_all_exported_calendar_date_spellings_redacted(text):
    assert "2026" not in mask_dates(text)


def test_routine_reason_does_not_hide_new_symptoms_in_current_narrative():
    _, row, ss, ev = derive(
        record(
            hospitalizationReason="Tái khám",
            pathologicalProcess="Kiểm tra sức khỏe định kỳ.",
            clinicalNote="Sáng nay đột ngột yếu tay và nói khó.",
        )
    )
    assert label_encounter(row, ss, ev)["label"] is None


def test_incidental_old_lesion_without_imaging_header_not_prior_clinical_event():
    _, row, _ss, _ev = derive(
        record(clinicalNote="Có các ổ nhồi máu não cũ phát hiện tình cờ.")
    )
    assert row["prior_stroke_status"] == "Unknown"


def test_discharge_score_cannot_enter_via_an_initial_named_field():
    r, row, ss, ev = derive(record(clinicalSigns="Tình trạng ra viện: mRS 3 điểm."))
    _, full = project(r, row, ss, ev)
    assert all(
        x["name"] != "mrs_discharge"
        for x in assessment_view(full)["modalities"]["neurological_assessments"][
            "records"
        ]
    )


def test_current_treatment_not_a_diagnostic_assessment_feature():
    r, row, ss, ev = derive(
        record(clinicalSigns="Đã được tiêu sợi huyết bằng alteplase.")
    )
    _, full = project(r, row, ss, ev)
    assert not assessment_view(full)["modalities"]["procedures_and_interventions"][
        "records"
    ]


def test_llm_prior_proposal_without_independent_support_is_withheld():
    _, row, ss, _ev = derive(record())
    old = deepcopy(row)
    old["prior_stroke_status"] = "Documented"
    old["llm_fields_applied"] = "prior_stroke_status"
    final = merge_proposals(row, old, ss)
    assert final["prior_stroke_status"] == "Unknown"
    assert final["semantic_llm_withheld"] == "prior_stroke_status"


@pytest.mark.parametrize("prefix", ["TD ", "T/D: ", "Theo dõi "])
def test_suspected_recurrence_not_confirmed(prefix):
    _, row, ss, ev = derive(
        record(
            icdName=prefix + "Đột quỵ não tái phát",
            pathologicalProcess="Chóng mặt hai ngày nay.",
            hospitalizationReason="Chóng mặt",
            partExam="Không yếu liệt.",
        )
    )
    assert not row["explicit_recurrent"]
    assert row["prior_stroke_status"] == "Unknown"
    assert label_encounter(row, ss, ev)["label"] is None


@pytest.mark.parametrize(
    "negative",
    ["không yếu liệt tay chân", "không có yếu liệt", "không liệt, không nói khó"],
)
def test_compound_focal_negation_cannot_establish_acute_event(negative):
    _, row, ss, ev = derive(
        record(
            icdName="Nhồi máu cầu não lệch phải",
            ptPathologicalHistory="Chảy máu não cũ",
            pathologicalProcess="Hai ngày nay chóng mặt, " + negative + ".",
            hospitalizationReason="Chóng mặt",
            partExam=negative,
        )
    )
    assert row["acute_status"] != "Acute stroke supported"
    assert label_encounter(row, ss, ev)["label"] is None


def test_acute_wording_in_history_cannot_date_current_event():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Nhồi máu não cấp nhân bèo trái",
            icdName="Nhồi máu não cũ",
            hospitalizationReason="Nhìn mờ mắt trái",
            pathologicalProcess="Nhìn mờ mắt trái.",
            partExam="Không liệt.",
        )
    )
    assert row["acute_status"] != "Acute stroke supported"
    assert not row["current_acute_evidence_ids"]
    assert label_encounter(row, ss, ev)["label"] is None


def test_conflicting_final_names_not_resolved_by_unchanged_code():
    _, row, ss, ev = derive(
        record(
            icdName="Nhồi máu cầu não lệch phải", ptPathologicalHistory="Không đột quỵ"
        ),
        record(icdName="Bệnh giang mai", ptPathologicalHistory="Không đột quỵ"),
    )
    label = label_encounter(row, ss, ev)
    assert label["label"] is None
    assert label["reason"] == "conflicting_final_primary_diagnosis_text"


def test_llm_cannot_promote_history_only_acute_wording():
    _, row, ss, _ev = derive(
        record(
            ptPathologicalHistory="Nhồi máu não cấp",
            icdName="Nhồi máu não cũ",
            pathologicalProcess="Chóng mặt.",
            hospitalizationReason="Chóng mặt",
            partExam="Không yếu liệt.",
        )
    )
    proposal = deepcopy(row)
    proposal.update(
        acute_status="Acute stroke supported", llm_fields_applied="acute_status"
    )
    final = merge_proposals(row, proposal, ss)
    assert final["acute_status"] != "Acute stroke supported"
    assert final["semantic_llm_withheld"] == "acute_status"


@pytest.mark.parametrize(
    "statement, variable, label",
    [
        ("Nhồi máu não lần đầu.", "explicit_first", 0),
        ("Nhồi máu não cấp tái phát.", "explicit_recurrent", 1),
    ],
)
def test_explicit_target_status_keeps_its_own_verbatim_evidence(
    statement, variable, label
):
    _, row, ss, ev = derive(record(ptPathologicalHistory="", clinicalNote=statement))
    assert label_encounter(row, ss, ev)["label"] == label
    assert any(e["variable"] == variable and e["quote"] == statement for e in ev)


@pytest.mark.parametrize("separator", [" - ", "/", " kèm "])
def test_old_myocardial_infarction_cannot_make_current_cerebral_infarction_prior(
    separator,
):
    _, row, ss, ev = derive(
        record(
            clinicalNote="Sáng nay yếu tay, chẩn đoán Nhồi máu não bán cầu trái"
            + separator
            + "Nhồi máu cơ tim cũ."
        )
    )
    assert row["prior_stroke_status"] == "Unknown"
    assert label_encounter(row, ss, ev)["label"] is None


def test_current_outside_hospital_treatment_not_independent_prior_stroke():
    _, row, ss, ev = derive(
        record(
            pathologicalProcess="Bệnh nhân điều trị nhồi máu não tại bệnh viện tuyến dưới, nay giảm ý thức chuyển viện.",
            clinicalNote="Bệnh nhân có tiền sử Nhồi máu não thùy đỉnh phải. Sáng nay yếu tay.",
        )
    )
    assert row["prior_stroke_status"] == "Unknown"
    assert label_encounter(row, ss, ev)["label"] is None


def test_real_old_stroke_retained_during_ongoing_current_stroke_treatment():
    _, row, ss, ev = derive(
        record(
            pathologicalProcess="Bệnh nhân điều trị nhồi máu não tại bệnh viện tuyến dưới, nay chuyển viện.",
            ptPathologicalHistory="Đột quỵ não cũ cách 2 năm.",
        )
    )
    assert row["prior_stroke_status"] == "Documented"
    assert label_encounter(row, ss, ev)["label"] == 1


@pytest.mark.parametrize(
    "findings",
    [
        {"icdName": "Nhồi máu não cũ", "inIcdName": "Nhồi máu não cấp"},
        {
            "subclinicalResult": "Hình ảnh nhồi máu bán cấp muộn, không thấy ổ nhồi máu mới so với phim trước."
        },
        {"subclinicalResult": "Hình ảnh nhồi máu bán cấp muộn vùng cầu não."},
    ],
)
def test_old_or_unchanged_or_subacute_only_lesions_do_not_confirm_new_recurrence(
    findings,
):
    _, row, ss, ev = derive(record(ptPathologicalHistory="Đột quỵ não cũ", **findings))
    assert label_encounter(row, ss, ev)["label"] is None
    assert row["current_event_timing_conflicts"]


def test_unenhanced_imaging_header_does_not_negate_new_lesion():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Đột quỵ não cũ",
            subclinicalResult="MRI sọ não không tiêm chất tương phản: Hình ảnh nhồi máu não cấp nhân bèo trái.",
        )
    )
    assert label_encounter(row, ss, ev)["label"] == 1
    assert not row["current_event_timing_conflicts"]


def test_old_and_new_lesions_can_coexist_without_old_only_veto():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Đột quỵ não cũ",
            subclinicalResult="Hình ảnh ổ nhồi máu não cấp nhân bèo trái và ổ nhồi máu não cũ bên phải.",
        )
    )
    assert label_encounter(row, ss, ev)["label"] == 1


def test_difficult_to_assess_weakness_is_not_affirmed_deficit():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Đột quỵ não cũ",
            icdName="Nhồi máu não",
            pathologicalProcess="Sáng nay bệnh nhân lên cơn co giật.",
            hospitalizationReason="Co giật",
            partExam="Khó đánh giá yếu liệt nửa người.",
        )
    )
    assert label_encounter(row, ss, ev)["label"] is None


def test_followup_with_new_cognitive_complaint_is_not_assumed_negative():
    _, row, ss, ev = derive(
        record(
            hospitalizationReason="Tái khám",
            icdName="Nhồi máu não",
            pathologicalProcess="Tái khám, đợt này bệnh nhân cảm giác chậm hơn.",
            partExam="Bệnh nhân tỉnh, tiếp xúc tốt.",
        )
    )
    assert label_encounter(row, ss, ev)["label"] is None
    assert row["event_phase"] == "new_or_worsening_symptoms_at_followup_requires_review"


def test_negated_worsening_does_not_reject_stable_followup():
    _, row, ss, ev = derive(
        record(
            hospitalizationReason="Tái khám",
            icdName="Nhồi máu não",
            pathologicalProcess="Tái khám. Yếu nửa người như cũ, không nặng lên.",
        )
    )
    assert label_encounter(row, ss, ev)["label"] == 0


def test_uncertain_final_stroke_with_prior_history_cannot_be_positive():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Đột quỵ não cũ",
            icdName="Theo dõi nhồi máu não chưa loại trừ u não",
        )
    )
    assert label_encounter(row, ss, ev)["label"] is None
    assert (
        "final_current_stroke_diagnosis_not_affirmed"
        in row["current_event_timing_conflicts"]
    )


def test_unspecified_stroke_subtype_is_not_uncertainty_about_stroke_occurrence():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Đột quỵ não cũ",
            icdCode="I64",
            icdName="Đột quị, không xác định do xuất huyết hay nhồi máu (Tai biến mạch máu não)",
        )
    )
    assert label_encounter(row, ss, ev)["label"] == 1
    assert not row["current_event_timing_conflicts"]


def test_sequela_only_final_text_not_a_current_event_despite_new_symptoms():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Đột quỵ não cũ",
            icdName="Di chứng nhồi máu não",
        )
    )
    assert label_encounter(row, ss, ev)["label"] is None


def test_recent_completed_rehabilitation_with_headache_not_new_recurrence():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Nhồi máu não cách 2 tháng.",
            hospitalizationReason="Đau đầu, yếu nửa người trái",
            pathologicalProcess="Bệnh nhân vừa điều trị một đợt từ 26/01 - 05/02 tại bệnh viện chỉnh hình và phục hồi chức năng. Ngày nay đau đầu sau đi tàu xe.",
            clinicalNote="Cách ngày vào viện 20 ngày bệnh nhân đột ngột liệt nửa người.",
        )
    )
    assert row["event_phase"] == "recovery_or_continuation"
    assert label_encounter(row, ss, ev)["label"] is None


def test_active_rehabilitation_with_cognitive_change_requires_review():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Đột quỵ não cũ 5 lần",
            hospitalizationReason="Ý thức chậm hơn",
            pathologicalProcess="Đang điều trị phục hồi chức năng đến ngày qua gia đình thấy bệnh nhân ý thức chậm hơn.",
        )
    )
    assert label_encounter(row, ss, ev)["label"] is None


def test_acute_transfer_for_continued_treatment_retains_independent_old_stroke():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Đột quỵ não cũ cách 4 năm",
            pathologicalProcess="Hai ngày nay bệnh nhân đột ngột yếu nửa người. Điều trị tuyến dưới rồi chuyển Bạch Mai tiếp tục điều trị.",
            subclinicalResult="MRI sọ não: Nhồi máu não cấp cầu não.",
        )
    )
    assert label_encounter(row, ss, ev)["label"] == 1


def test_trauma_onset_cannot_be_combined_with_existing_exam_paresis():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Đột quỵ não cũ",
            icdName="Nhồi máu não cạnh não thất",
            hospitalizationReason="Chấn thương vùng đầu",
            pathologicalProcess="Cách nhập viện 6 giờ bệnh nhân ngã đập đầu. Khám hiện tại bệnh nhân tỉnh, nói khó, yếu nửa người trái.",
            partExam="Nói khó, yếu nửa người trái.",
        )
    )
    assert not row["current_acute_evidence_ids"]
    assert label_encounter(row, ss, ev)["label"] is None


def test_unrelated_dizziness_onset_and_exam_weakness_not_new_focal_event():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Đột quỵ não cũ",
            icdName="Nhồi máu não",
            hospitalizationReason="Chóng mặt",
            pathologicalProcess="Sáng nay bệnh nhân chóng mặt khi thay đổi tư thế.",
            partExam="Yếu nửa người trái.",
        )
    )
    assert label_encounter(row, ss, ev)["label"] is None


def test_same_narrative_new_focal_onset_supports_current_stroke():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Đột quỵ não cũ",
            icdName="Nhồi máu não",
            pathologicalProcess="Cách vào viện một ngày bệnh nhân đột ngột xuất hiện thất ngôn.",
        )
    )
    assert label_encounter(row, ss, ev)["label"] == 1


def test_negated_appearance_does_not_become_new_focal_symptom():
    _, row, ss, ev = derive(
        record(
            ptPathologicalHistory="Đột quỵ não cũ",
            icdName="Nhồi máu não",
            pathologicalProcess="Sáng nay chóng mặt, không xuất hiện yếu tay.",
            partExam="Bệnh nhân tỉnh, không liệt.",
        )
    )
    assert label_encounter(row, ss, ev)["label"] is None
