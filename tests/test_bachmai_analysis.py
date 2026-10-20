"""Clinical extraction safety, reconciliation, denominators, and full-run checks."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.bachmai_analysis.cleaning import (
    SOURCE_SPEC, birth_year, clean_text, code_list, normalize_sex, parse_date,
    pseudonym, reconcile,
)
from src.bachmai_analysis.clinical import (
    derive_encounter, disposition, exam_score, extract_labs, history_condition,
    no_disease_reported, prior_stroke, stroke_type, treatment_documentation,
)
from src.bachmai_analysis.pipeline import run_analysis, select_cohorts
from src.bachmai_analysis.statistics import (
    Measure, categorical_test, descriptive_table, difference_ci, fdr_bh,
    summarize, wilson,
)


def raw(tid="t1", pid="p1", **updates):
    r={"treatmentCode":tid,"patientCode":pid,"patientDob":"01/01/1960",
       "patientGenderName":"Nam","inTime":"2026/03/01 12:00:00",
       "outTime":"2026/03/04 12:00:00","icdCode":"I63.8","inIcdCode":"I63",
       "treatmentTypeName":"Điều trị nội trú","ptPathologicalHistory":"THA",
       "hospitalizationReason":"Yếu nửa người","pathologicalProcess":"Khởi phát đột ngột yếu nửa người trái",
       "treatmentEndTypeName":"Ra viện","treatmentResultName":"Đỡ",
       "fullExam":"NIHSS: 4; GCS 15; mRS 2","subclinicalResult":"Glucose [Máu]: 7,2 mmol/L; HGB: 140 g/L",
       "weight":60,"height":160,"virBmi":23.4375,"bloodPressureMax":140,"bloodPressureMin":80}
    r.update(updates)
    return r


def item(r,batch="BN1",position=0,original=False):
    return {"record":r,"source":{"batch":batch,"path":f"{batch}/{r.get('treatmentCode','missing')}.json",
            "position":position,"original":original,
            "raw_hash":hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()}}


def canonical(*items):
    return reconcile(list(items))[0][0]


@pytest.mark.parametrize("value,expected",[("Nam","Male"),("M","Male"),("Nữ","Female"),("F","Female"),(None,"Unknown")])
def test_normalize_sex(value,expected):
    assert normalize_sex(value)==expected


def test_identifiers_and_dates_do_not_lose_leading_zeroes():
    assert clean_text(" 000001 ")=="000001"
    assert pseudonym("patient","000001")!=pseudonym("patient","1")
    assert birth_year("29/02/1960")==1960
    assert birth_year("31/02/1960") is None
    assert parse_date("2026/03/01 12:00:00").hour==12
    assert code_list("I63.8; I10; I63.8")==["I10","I63.8"]


def test_list_versions_and_cross_batch_duplicates_count_once():
    a=raw();b=raw(patientGenderName="M",fullExam="NIHSS: 4; GCS 15; mRS 2; no additional deficit")
    records=[item(a),item(a,position=1),item(b,"BN2")]
    rows,conflicts,lineage,invalid=reconcile(records)
    assert len(rows)==1 and rows[0]["source_record_count"]==3
    assert rows[0]["exact_record_versions"]==2
    assert rows[0]["sex"]=="Male" and not rows[0]["quarantined"]
    assert rows[0]["batches"]=="BN1;BN2"
    assert rows[0]["fullExam"]==b["fullExam"]
    assert "patientGenderName" not in set(conflicts.field)
    assert len(lineage)==3 and not invalid
    reversed_rows,_,_,_=reconcile(list(reversed(records)))
    assert rows==reversed_rows


def test_original_birth_year_resolves_across_encounters_without_using_exact_dob():
    a=raw(tid="one",patientDob="01/01/1940")
    b=raw(tid="two",patientDob="17/10/1960")
    rows,_,_,_=reconcile([item(a,"BN2"),item(b,"BN3",original=True)])
    assert all(r["birth_year_resolved"]==1960 for r in rows)
    assert all(r["birth_year_status"]=="Original JSON supported" for r in rows)
    assert all(r["birth_year_conflict"] for r in rows)
    assert derive_encounter(rows[0])["age_original_supported"]==66


def test_unresolvable_birth_year_is_unknown_not_arbitrary_majority():
    r=canonical(item(raw(patientDob="01/01/1950"),"BN1"),item(raw(patientDob="01/01/1980"),"BN2"))
    assert r["birth_year_resolved"] is None
    assert math.isnan(derive_encounter(r)["recorded_age"])


@pytest.mark.parametrize("field,value",[("patientCode","different"),("icdCode","I61"),("inTime","2026/03/02 12:00:00"),("treatmentTypeName","Điều trị ngoại trú")])
def test_material_encounter_conflicts_are_quarantined(field,value):
    r=canonical(item(raw()),item(raw(**{field:value}),"BN2"))
    assert r["quarantined"] and field in r["material_conflict_fields"]


def test_missing_identifiers_are_audited():
    rows,_,_,invalid=reconcile([item(raw(patientCode=""))])
    assert not rows and len(invalid)==1


@pytest.mark.parametrize("text,state",[
    ("", "Unknown"),("Không có tiền sử tăng huyết áp", "Absent"),
    ("THA điều trị không thường xuyên", "Present"),("Theo dõi tăng huyết áp", "Unknown"),
    ("Tăng huyết áp; Không có tăng huyết áp", "Conflicting"),
    ("Bố bị tăng huyết áp", "Unknown"),("Khỏe mạnh", "Absent"),
])
def test_history_negation_uncertainty_and_family_history(text,state):
    assert history_condition(text,r"\btang huyet ap\b|\btha\b")[0]==state


def test_prediabetes_is_not_diabetes():
    assert history_condition("Tiền đái tháo đường",r"\bdai thao duong\b")[0]=="Unknown"
    assert history_condition("THA, tiền ĐTĐ",r"\bdtd\b")[0]=="Unknown"


def test_negative_history_does_not_erase_a_current_encounter_diagnosis():
    r=derive_encounter(canonical(item(raw(ptPathologicalHistory="Khỏe mạnh",icdSubCode="I10; E11.9"))))
    assert r["history_hypertension"]=="Absent" and r["coded_hypertension"]
    assert r["status_hypertension"]=="Documented"
    assert r["history_code_disagreement_hypertension"]


def test_stroke_history_does_not_equate_recent_or_undated_stroke_with_prior_event():
    date=parse_date("2026/03/01 12:00:00")
    assert prior_stroke("Nhồi máu não", "",date)[0]=="Unknown / timing unclear"
    assert prior_stroke("Nhồi máu não cách 2 tuần", "",date)[0]=="Unknown / timing unclear"
    assert prior_stroke("Nhồi máu não cũ năm 2021", "",date)[0]=="Prior stroke documented"
    group,basis,explicit=prior_stroke("Khỏe mạnh", "",date)
    assert group=="No prior stroke reported" and not explicit
    assert prior_stroke("Không có tiền sử đột quỵ", "",date)[2]
    assert prior_stroke("Nhồi máu não cách 2 tuần, phẫu thuật cũ năm 2021", "",date)[0]=="Unknown / timing unclear"


def test_reported_healthy_comparator_is_not_used_for_comorbidity_inference():
    from src.bachmai_analysis.statistics import comparisons
    cc,_,_,_=reconcile([item(raw(tid="old",pid="old",ptPathologicalHistory="Nhồi máu não cũ; THA")),
                         item(raw(tid="healthy",pid="healthy",ptPathologicalHistory="Khỏe mạnh"))])
    df=pd.DataFrame([derive_encounter(r) for r in cc])
    result=comparisons(df,bootstrap=200)
    hist=result.loc[result.contrast=="Stroke-specific history sensitivity"]
    assert (hist.n_0==0).all() and hist.p_value.isna().all() and hist.effect.isna().all()
    assert "Reported stroke history" not in set(result.contrast)


def test_discharge_followup_appointment_does_not_make_admission_a_followup():
    r=derive_encounter(canonical(item(raw(clinicalNote="Đỡ, hẹn tái khám sau 1 tháng"))))
    assert not r["followup_wording"]
    assert r["acute_support_wording"]
    r=derive_encounter(canonical(item(raw(hospitalizationReason="Tái khám"))))
    assert r["followup_wording"]


def test_stroke_type_uses_discharge_code_boundaries():
    assert stroke_type("I63.8")=="Ischemic stroke"
    assert stroke_type("G45")=="Transient ischemic attack"
    assert stroke_type("I69.3")=="Stroke sequelae"
    assert stroke_type("I63; I61")=="Mixed stroke codes"
    assert stroke_type("XI63")=="Other / missing diagnosis"


def test_outcomes_do_not_impute_death_from_transfer_or_poor_prognosis():
    assert disposition("Chuyển viện","Nặng hơn")[0]=="Transferred to another hospital"
    assert disposition("Xin ra viện","Tiên lượng nặng xin về")[0]=="Requested discharge with poor prognosis"
    assert disposition("Tử vong","Đỡ")==("Recorded in-hospital death",True)


def test_vital_ranges_negative_los_and_bmi_are_audited():
    r=derive_encounter(canonical(item(raw(bloodPressureMax=0,bloodPressureMin=250,virBmi=35,
                                         outTime="2026/02/28 12:00:00"))))
    assert math.isnan(r["systolic_bp"]) and math.isnan(r["diastolic_bp"])
    assert r["negative_length_of_stay"] and math.isnan(r["length_of_stay_days"])
    assert r["bmi_disagreement"] and r["bmi"]==pytest.approx(23.4375)


@pytest.mark.parametrize("source,expected,converted",[(.98,98,True),(98,98,False),(1.,100,True)])
def test_oxygen_saturation_export_fractions_are_scaled_before_validation(source,expected,converted):
    r=derive_encounter(canonical(item(raw(spo2=source))))
    assert r['spo2']==expected and r['spo2_fraction_converted']==converted
    assert 'spo2' not in r['invalid_vital_fields']


def test_low_spo2_and_field_swaps_are_flagged_without_guessing_a_repair():
    r=derive_encounter(canonical(item(raw(spo2=.01,height=60,weight=160,virBmi=444))))
    assert math.isnan(r['spo2']) and 'spo2' in r['invalid_vital_fields']
    assert r['height_weight_swap_candidate'] and math.isnan(r['bmi'])
    assert r['weight_kg']==160


def test_examination_scores_are_bounded_and_conflicts_are_not_averaged():
    assert exam_score(["NIHSS: 0"],"nihss",0,42)[0]==0
    assert math.isnan(exam_score(["NIHSS 10; NIHSS 12"],"nihss",0,42)[0])
    assert exam_score(["NIHSS 45"],"nihss",0,42)[2]==1
    assert math.isnan(exam_score(["Tiền sử nhồi máu não cũ mRS 3"],"mrs",0,6)[0])


def test_labs_require_units_convert_correctly_and_exclude_csf_and_indices():
    text=("Glucose [dịch não tủy]: 7 mmol/L; Glucose [Máu]: 90 mg/dL; "
          "Creatinin 1 mg/dL; LDL - C: 38,67 mg/dL; HGB (Hemoglobin): 140 g/L; "
          "MCHC: 330 g/L; HbA1c: 6.5 %; PLT: 200 G/L")
    r=extract_labs(text)
    assert r["lab_glucose"]==pytest.approx(90/18.018,abs=1e-5)
    assert r["lab_creatinine"]==pytest.approx(88.4)
    assert r["lab_ldl"]==pytest.approx(1)
    assert r["lab_hemoglobin"]==140 and r["lab_platelets"]==200
    assert math.isnan(extract_labs("Glucose: 7.2")["lab_glucose"])
    assert extract_labs("Glucose [Máu]: 7.2 mmol")["lab_glucose_short_unit_assumptions"]==1


def test_identical_lab_mentions_do_not_artificially_weight_the_median():
    r=extract_labs("Glucose: 5 mmol/L; Glucose: 5 mmol/L; Glucose: 9 mmol/L")
    assert r["lab_glucose"]==7 and r["lab_glucose_distinct_values"]==2


def test_actual_export_lab_separators_are_supported_without_unit_guessing():
    r=extract_labs("Glucose (*) 5.3 mmol/L; Creatinin [Máu] : 71 - umol; HbA1c: 6.1 %")
    assert r["lab_glucose"]==5.3 and r["lab_creatinine"]==71
    assert r["lab_creatinine_short_unit_assumptions"]==1


def test_summary_mrs_is_not_promoted_to_an_admission_or_discharge_score():
    r=derive_encounter(canonical(item(raw(fullExam="NIHSS 3",clinicalNote="Hiện mRS: 2 điểm"))))
    assert r["summary_mrs"]==2 and math.isnan(r["exam_mrs"])
    assert "admission_mrs" not in r and "discharge_mrs" not in r


def test_treatment_mention_is_not_a_completed_procedure():
    pattern=r"tieu soi huyet"
    assert treatment_documentation("Không có chỉ định tiêu sợi huyết",pattern)=="Explicit non-treatment / contraindication"
    assert treatment_documentation("Dự kiến tiêu sợi huyết",pattern)=="Unclear treatment mention"
    assert treatment_documentation("Đã được tiêu sợi huyết",pattern)=="Performed-treatment wording"


def test_documentation_denominator_keeps_unknown_patients_visible():
    frame=pd.DataFrame({"status_hypertension":["Documented","Unknown","Reported absent","Conflicting"]})
    r=summarize(frame,Measure("status_hypertension","Hypertension","documentation","Documented"))
    assert r["positive_n"]==1 and r["denominator_n"]==4 and r["percent"]==25
    assert r["unknown_n"]==2 and r["available_n"]==2
    assert wilson(0,10)[0]==0 and wilson(10,10)[1]==1
    assert all(math.isnan(v) for v in wilson(0,0))


def test_effect_intervals_and_multiple_testing():
    effect,low,high=difference_ci(20,100,10,100)
    assert effect==pytest.approx(.1) and low<effect<high
    assert categorical_test(0,100,0,100)==(1.,"Constant outcome")
    assert np.allclose(fdr_bh([.01,.04,.03]),[.03,.04,.04])
    assert np.isnan(fdr_bh([.01,np.nan])[1])


def test_index_patient_selection_does_not_count_followup_tia_or_later_visit():
    candidates=[
        item(raw(tid="first",pid="same"),"BN1"),
        item(raw(tid="second",pid="same",inTime="2026/04/01 12:00:00",outTime="2026/04/04 12:00:00"),"BN2"),
        item(raw(tid="followup",pid="follow",hospitalizationReason="Tái khám"),"BN2"),
        item(raw(tid="tia",pid="tia",icdCode="G45"),"BN2"),
        item(raw(tid="unknown",pid="unknown",treatmentTypeName=None),"BN2"),
    ]
    cc,_,_,_=reconcile(candidates)
    frame=pd.DataFrame([derive_encounter(r) for r in cc])
    eligible,patients,strict,flow=select_cohorts(frame)
    assert len(eligible)==2 and len(patients)==1 and len(strict)==1
    assert patients.iloc[0].encounter_id==pseudonym("encounter","first")
    assert flow.iloc[-1].unit=="patients"


def test_output_path_cannot_overwrite_raw(tmp_path):
    with pytest.raises(ValueError,match="separate"):
        run_analysis(tmp_path,tmp_path/"bad")


def test_complete_pipeline_is_reproducible_and_does_not_touch_raw(tmp_path):
    root=tmp_path/"raw"
    for batch,folder,original in SOURCE_SPEC:
        d=root/batch/folder;d.mkdir(parents=True)
        r=raw(tid=batch,pid=batch,patientGenderName="Nữ" if batch in ["BN2","BN4"] else "Nam",
              ptPathologicalHistory="Nhồi máu não cũ; THA" if batch=="BN1" else "Khỏe mạnh")
        (d/f"{batch}.json").write_text(json.dumps(r,ensure_ascii=False))
    bn3=root/"BN3/benh-an-dot-3-by-code/BN3.json"
    duplicate=root/"BN1/raw-by-code-deid/duplicate.json"
    duplicate.write_bytes(bn3.read_bytes())
    shadow=root/"BN3/benh-an-dot-3-by-code-deid";shadow.mkdir()
    rr=json.loads(bn3.read_text());rr['patientDob']='12/05/1960'
    (shadow/'BN3.json').write_text(json.dumps(rr,ensure_ascii=False))
    before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*.json')}
    out=tmp_path/"results"
    result=run_analysis(root,out,bootstrap=200)
    assert result["raw_record_objects"]==5 and result["unique_treatment_codes"]==4
    assert result["index_patients"]==4 and result["figures_n"]==14
    assert result["validation_passed"]
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in before.items())
    assert json.loads((out/'validation.json').read_text())["passed"]
    assert '<html lang="en">' in (out/'report.html').read_text()
    for name in ['figure_01_cohort_flow','figure_14_exploratory_group_differences']:
        for ext in ['png','pdf','svg']:assert (out/'figures'/f'{name}.{ext}').stat().st_size>100
    clean=pd.read_csv(out/'restricted/index_patients.csv.gz')
    assert clean.patient_id.nunique()==4 and 'patientCode' not in clean
    assert '01/01/1960' not in (out/'report.html').read_text()
