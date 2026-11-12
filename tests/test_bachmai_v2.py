"""Clinical abstraction counterexamples, provenance, event units and LLM gates."""
from __future__ import annotations

import hashlib
import json
import math
import asyncio
import httpx

import pandas as pd
import pytest

from src.bachmai_analysis.cleaning import reconcile
from src.bachmai_analysis.v2.sources import SOURCES,load
from src.bachmai_analysis.v2.rules import extract,GROUPS
from src.bachmai_analysis.v2.timeline import cohorts,longitudinal,recurrence_estimates
from src.bachmai_analysis.v2.tables import summarize,co_documentation,pct
from src.bachmai_analysis.v2.enrichment import task_for,validate_claim,apply_result,settings,cache_key,read_cache
from src.bachmai_analysis.v2.pipeline import run


def raw(**kw):
    r={"patientCode":"p1","treatmentCode":"t1","patientDob":"01/01/1960","patientGenderName":"Nam",
       "inTime":"2026/03/01 12:00:00","outTime":"2026/03/05 12:00:00","treatmentTypeName":"Điều trị nội trú",
       "icdCode":"I63.9","icdName":"Nhồi máu não cấp","hospitalizationReason":"Yếu nửa người",
       "pathologicalProcess":"Sáng nay đột ngột yếu nửa người trái.","treatmentEndTypeName":"Ra viện","treatmentResultName":"Đỡ"}
    r.update(kw);return r


def item(r,batch="BN1"):
    return {"record":r,"source":{"batch":batch,"path":batch+"/"+r["treatmentCode"]+".json","position":0,"original":False,
                                  "raw_hash":hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()}}


def derive(r):return extract(reconcile([item(r)])[0][0])


def test_only_deidentified_sources_are_opened(tmp_path):
    for batch,folder in SOURCES:
        p=tmp_path/batch/folder;p.mkdir(parents=True);(p/"one.json").write_text(json.dumps(raw(treatmentCode=batch,patientCode=batch)))
    original=tmp_path/"BN3/benh-an-dot-3-by-code";original.mkdir();(original/"do_not_read.json").write_text("invalid json")
    records,_,manifest,_,_,_=load(tmp_path)
    assert len(records)==4 and all("deid" in m["relative_path"] for m in manifest)


def test_shorter_source_narrative_is_preserved_for_evidence(tmp_path):
    for batch,folder in SOURCES:
        p=tmp_path/batch/folder;p.mkdir(parents=True)
        record=raw(treatmentCode="same",clinicalNote="Tiền sử: đột quỵ não cũ." if batch=="BN1" else "Theo lời người nhà, sáng nay bệnh nhân đột ngột yếu tay chân, nhập viện điều trị nhồi máu não cấp.")
        (p/"one.json").write_text(json.dumps(record))
    records,*_=load(tmp_path);row,ss,ev=extract(records[0])
    assert row["prior_stroke_status"]=="Documented"
    assert any("Tiền sử" in s["text"] for s in ss)


def test_active_bn4_example_is_old_stroke_not_current_recurrence():
    row,_,_=derive(raw(icdCode="H81.1",icdName="Chóng mặt tư thế kịch phát lành tính",icdSubCode="I10;I69",
        pathologicalProcess="Sáng nay chóng mặt khi thay đổi tư thế, MRI tổn thương cũ.",
        ptPathologicalHistory="Tăng huyết áp",clinicalNote="Tiền sử: đột quỵ não cũ mRS 0. Đợt này chóng mặt tư thế.",
        subclinicalResult="Ổ tổn thương cũ thùy chẩm phải."))
    assert row["prior_stroke_status"]=="Documented" and row["acute_status"]=="Current nonstroke diagnosis"
    assert row["recurrence_group"]=="Not applicable" and row["mrs_premorbid"]==0 and math.isnan(row["mrs_discharge"])


@pytest.mark.parametrize("history,expected",[("Khỏe mạnh",GROUPS[2]),("",GROUPS[2]),("Không có tiền sử đột quỵ",GROUPS[0]),("Đột quỵ não cũ",GROUPS[1])])
def test_recurrence_groups_do_not_turn_silence_into_first_ever(history,expected):
    row,_,_=derive(raw(ptPathologicalHistory=history))
    assert row["recurrence_group"]==expected


def test_secondary_prevention_does_not_establish_a_prior_stroke():
    row,_,_=derive(raw(clinicalNote="Nhồi máu não cấp. Dự phòng đột quỵ tái phát."))
    assert row["prior_stroke_status"]=="Unknown" and not row["explicit_recurrent"]


def test_risk_or_prevention_wording_does_not_establish_depression():
    row,_,_=derive(raw(clinicalNote="Được tư vấn dự phòng trầm cảm sau đột quỵ."))
    assert row["domain_depression"]=="Unknown"


def test_suspected_recurrence_does_not_establish_actual_recurrence():
    row,_,_=derive(raw(icdCode="R29.8",icdName="Yếu tay",pathologicalProcess="Theo dõi nhồi máu não tái phát, chờ MRI",clinicalNote="Nghi đột quỵ tái phát."))
    assert not row["explicit_recurrent"] and row["recurrence_group"]=="Not applicable"


def test_old_imaging_and_family_stroke_are_not_personal_clinical_history():
    row,_,_=derive(raw(ptPathologicalHistoryFamily="Mẹ đột quỵ não năm 2020",subclinicalResult="Ổ nhồi máu não cũ phát hiện tình cờ."))
    assert row["prior_stroke_status"]=="Unknown"


def test_coma_is_not_mistaken_for_mother_after_accent_normalization():
    row,_,_=derive(raw(icdCode="I61",icdName="Xuất huyết não",pathologicalProcess="Sáng nay đột ngột hôn mê do xuất huyết não cấp."))
    assert row["acute_status"]=="Acute stroke supported"


def test_hemorrhagic_stroke_can_present_with_sudden_headache_without_paresis():
    row,_,_=derive(raw(icdCode='I60',icdName='Xuất huyết dưới nhện',pathologicalProcess='Sáng nay đột ngột đau đầu dữ dội, không liệt tay chân.'))
    assert row['acute_status']=='Acute stroke supported'


def test_former_tobacco_use_after_the_habit_mention_is_not_current_use():
    row,_,_=derive(raw(ptPathologicalHistory="Hút thuốc lá 20 bao năm, đã bỏ 5 năm."))
    assert row["smoking"]=="Former use documented"


def test_current_acute_diagnosis_misfiled_as_history_is_not_previous_stroke():
    row,_,_=derive(raw(ptPathologicalHistory="Nhồi máu não cấp cầu não trái",clinicalNote="Chưa phát hiện tiền sử đột quỵ trước đây."))
    assert row["prior_stroke_status"]=="Reported absent"


@pytest.mark.parametrize('organ',['cơ tim','thận','ruột','phổi'])
def test_non_cerebral_infarction_is_not_a_prior_stroke(organ):
    row,_,_=derive(raw(ptPathologicalHistory=f'Nhồi máu {organ} cũ năm 2019.'))
    assert row['prior_stroke_status']=='Unknown' and row['recurrence_group']==GROUPS[2]


def test_brainstem_infarction_is_not_excluded_as_renal_infarction_after_folding():
    row,_,_=derive(raw(ptPathologicalHistory='Nhồi máu thân não cũ năm 2020.'))
    assert row['prior_stroke_status']=='Documented' and row['recurrence_group']==GROUPS[1]


def test_first_myocardial_infarction_does_not_establish_first_ever_stroke():
    row,_,_=derive(raw(clinicalNote='Nhồi máu cơ tim cấp lần đầu.'))
    assert not row['explicit_first'] and not row['explicit_recurrent']


def test_stroke_center_first_visit_is_not_first_ever_stroke():
    row,_,_=derive(raw(icdName='Nhồi máu não',pathologicalProcess='Bệnh nhân đến Trung tâm Đột quỵ lần đầu để kiểm tra sức khỏe.'))
    assert not row['explicit_first']


def test_emergency_department_wording_is_not_acute_stroke_evidence():
    row,_,_=derive(raw(icdName='Nhồi máu não',pathologicalProcess='Bệnh nhân vào Trung tâm Đột quỵ cấp cứu để kiểm tra.'))
    assert row['acute_status']=='Stroke-coded; timing unclear'


def test_recurrent_seizure_after_a_comma_is_not_recurrent_stroke():
    row,_,_=derive(raw(clinicalNote='Đột quỵ, động kinh tái phát.'))
    assert not row['explicit_recurrent']


def test_old_stroke_center_attendance_is_not_stroke_history():
    row,_,_=derive(raw(ptPathologicalHistory='Đã khám tại Trung tâm Đột quỵ năm 2020.'))
    assert row['prior_stroke_status']=='Unknown'


def test_sequela_code_does_not_by_itself_make_an_acute_stroke_recurrent():
    row,_,_=derive(raw(icdSubCode="I69.3"))
    assert row["stroke_sequela_code"] and row["prior_stroke_status"]=="Unknown" and row["recurrence_group"]==GROUPS[2]


def test_same_year_stroke_date_in_history_field_can_be_the_current_episode():
    row,_,_=derive(raw(ptPathologicalHistory="Nhồi máu cầu não (01/03/2026) mRS 1",pathologicalProcess="Khởi phát ngày 28/02/2026 xuất hiện yếu tay"))
    assert row["prior_stroke_status"]=="Unknown"


def test_stable_deficit_at_admission_is_not_a_new_acute_episode():
    row,_,_=derive(raw(icdName="Nhồi máu não",pathologicalProcess="Tái khám sau nhồi máu não, yếu nửa người như cũ, không có triệu chứng mới."))
    assert row["acute_status"]=="Past stroke / follow-up" and row["recurrence_group"]=="Not applicable"


def test_negative_stay_does_not_provide_a_false_discharge_origin():
    row,_,_=derive(raw(outTime="2026/02/28 12:00:00"))
    assert row["discharge_time"] is None and math.isnan(row["length_of_stay_days"])


def test_history_and_first_ever_conflict_is_not_resolved_arbitrarily():
    row,_,_=derive(raw(ptPathologicalHistory="Nhồi máu não cũ",clinicalNote="Nhồi máu não lần đầu."))
    assert row["prior_stroke_status"]=="Conflicting" and row["recurrence_group"]==GROUPS[2]


def test_timed_and_untimed_scores_remain_separate():
    row,_,_=derive(raw(clinicalNote="Trước đột quỵ mRS 0. Lúc vào viện NIHSS 8. Khi ra viện mRS 3.",partExam="GCS 15"))
    assert row["mrs_premorbid"]==0 and row["nihss_admission"]==8 and row["mrs_discharge"]==3
    assert row["gcs_recorded"]==15 and math.isnan(row["gcs_admission"])


def test_contradictory_scores_are_not_averaged():
    row,_,_=derive(raw(partExam="NIHSS 4",fullExam="NIHSS 6"))
    assert row["nihss_recorded_conflict"] and math.isnan(row["nihss_recorded"])


def test_fractional_or_ranged_ordinal_scores_are_not_silently_rounded():
    row,_,_=derive(raw(partExam='NIHSS 4.5; mRS 2–3; GCS 14-15'))
    assert math.isnan(row['nihss_recorded']) and math.isnan(row['mrs_recorded']) and math.isnan(row['gcs_recorded'])


def test_transfer_for_thrombectomy_is_not_completed_delivery():
    row,_,_=derive(raw(clinicalNote='Chuyển Trung tâm Đột quỵ can thiệp lấy huyết khối.'))
    assert row['evt']=='Mention; delivery unclear'


def test_planned_care_not_administered_and_evt_not_ivt():
    row,_,_=derive(raw(clinicalNote="Không tiêu sợi huyết do quá cửa sổ. Đã can thiệp lấy huyết khối cơ học. Đề nghị phục hồi chức năng."))
    assert row["ivt"]=="Not performed explicitly" and row["evt"]=="Performed / prescribed documented"
    assert row["rehabilitation"]=="Planned / recommended"


def test_previous_date_precision_and_relative_year_not_exact_date():
    a,_,_=derive(raw(ptPathologicalHistory="Đột quỵ não cũ tháng 4/2025"))
    b,_,_=derive(raw(ptPathologicalHistory="Đột quỵ não cũ cách 1 năm"))
    assert a["previous_stroke_date"]=="2025-04" and a["previous_stroke_date_precision"]=="month"
    assert b["previous_stroke_date"] is None


def test_dates_before_birth_and_age_conflicts_are_withheld():
    row,_,_=derive(raw(ptPathologicalHistory="Đột quỵ não cũ năm 1930",clinicalNote="Bệnh nhân nam 20 tuổi"))
    assert row["previous_stroke_date"] is None and row["age_conflict"] and math.isnan(row["age"])


def test_treatment_denominator_is_ischemic_subgroup():
    f=pd.DataFrame({"stroke_type":["Ischemic stroke","Intracerebral hemorrhage"],"ivt":["Performed / prescribed documented","Unknown"]})
    s=summarize(f,"ivt","IVT","treatment")
    assert s["denominator_n"]==s["positive_n"]==1


def test_legacy_phenotypes_are_not_exported_as_competing_research_labels():
    row,_,_=derive(raw(icdCode="I10",icdName="Tăng huyết áp"))
    assert row['coded_hypertension'] and 'acute_support_wording' not in row
    assert 'prior_stroke_group' not in row and 'age_original_supported' not in row


def test_repeat_encounters_alone_do_not_establish_recurrence():
    rows=[derive(raw())[0],derive(raw(treatmentCode="t2",inTime="2026/04/01 12:00:00",outTime="2026/04/03 12:00:00"))[0]]
    frame,_,index,_,_=cohorts(pd.DataFrame(rows));long,contacts,episodes=longitudinal(frame,index)
    assert len(index)==1 and long.iloc[0].subsequent_distinct_stroke_n==0
    assert long.iloc[0].subsequent_uncertain_stroke_contacts_n==1 and len(contacts)==1


def test_bn4_stroke_code_can_establish_ever_stroke_without_acute_timing():
    r=raw(icdName="Nhồi máu não",pathologicalProcess="")
    c=reconcile([item(r,batch="BN4")])[0][0]
    row,_,_=extract(c);_,ever,index,history_only,_=cohorts(pd.DataFrame([row]))
    assert row["acute_status"]=="Stroke-coded; timing unclear"
    assert len(ever)==len(history_only)==1 and len(index)==0


def test_matching_onset_is_continuation_even_with_recurrence_wording():
    first=derive(raw(pathologicalProcess="Đột ngột yếu tay ngày 28/02/2026"))[0]
    second=derive(raw(treatmentCode="t2",inTime="2026/03/06 12:00:00",outTime="2026/03/10 12:00:00",pathologicalProcess="Đột ngột yếu tay ngày 28/02/2026",clinicalNote="Nhồi máu não tái phát, chuyển điều trị tiếp."))[0]
    frame,_,index,_,_=cohorts(pd.DataFrame([first,second]));long,contacts,_=longitudinal(frame,index)
    assert long.iloc[0].subsequent_distinct_stroke_n==0 and len(contacts)==0


def test_explicit_distinct_early_recurrence_has_no_28_day_cutoff():
    first=derive(raw(pathologicalProcess="Đột ngột yếu tay ngày 01/03/2026"))[0]
    second=derive(raw(treatmentCode="t2",inTime="2026/03/04 12:00:00",outTime="2026/03/10 12:00:00",pathologicalProcess="Đột ngột yếu tay ngày 04/03/2026",clinicalNote="Nhồi máu não tái phát, đợt mới."))[0]
    frame,_,index,_,_=cohorts(pd.DataFrame([first,second]));long,_,_=longitudinal(frame,index)
    assert long.iloc[0].subsequent_distinct_stroke_n==1 and long.iloc[0].days_to_first_observed_recurrent_stroke==3


def test_llm_does_not_receive_absent_information_or_untimed_scores_without_cues():
    row,ss,_=derive(raw(partExam="NIHSS 4",ptPathologicalHistory="Khỏe mạnh"))
    assert task_for(row,ss) is None


def ambiguous_task():
    row,ss,_=derive(raw(icdName="Nhồi máu não",pathologicalProcess="Bệnh nhân đã điều trị tại nơi khác, chuyển tới theo dõi yếu nửa người, chưa rõ mốc khởi phát và diễn biến trong hồ sơ.",clinicalNote="Đợt nhồi máu não chưa xác định rõ diễn biến và thời gian trong bản tóm tắt."))
    return row,task_for(row,ss)


def test_llm_cannot_invent_or_misattribute_source_ids():
    row,task=ambiguous_task();assert task is not None
    claim={"variable":"acute_status","value":"Acute stroke supported","evidence_ids":["fabricated"]}
    assert not validate_claim(claim,task)[0]


def test_llm_cannot_override_a_resolved_rule_value():
    row,task=ambiguous_task();row["acute_status"]="Current nonstroke diagnosis"
    eid=next(s["evidence_id"] for s in task["payload"]["evidence"] if "nhồi máu" in s["text"].lower())
    claim={"variable":"acute_status","value":"Acute stroke supported","evidence_ids":[eid]}
    updated,_=apply_result(row,task,{"validated_claims":[{"claim":claim,"valid":True}]})
    assert updated["acute_status"]=="Current nonstroke diagnosis" and "disagreement" in updated["llm_conflicts"]


def test_stale_llm_cache_is_not_imported(tmp_path):
    _,task=ambiguous_task();config=settings();key=cache_key(task,config)
    bad={"task_id":task["task_id"],"settings":config,"cache_key":key,"input_sha256":"stale","status":"complete"}
    (tmp_path/"one.json").write_text(json.dumps(bad))
    found,errors=read_cache(tmp_path,[task]);assert not found and errors


def test_llm_does_not_promote_suspected_diabetes_to_a_diagnosis():
    row,ss,_=derive(raw(clinicalNote="Theo dõi đái tháo đường, chờ xét nghiệm."))
    task=task_for(row,ss);assert task is not None
    eid=next(s['evidence_id'] for s in ss if 'đái tháo đường' in s['text'])
    assert not validate_claim({'variable':'status_diabetes','value':'Documented','evidence_ids':[eid]},task)[0]


def test_model_schema_rejects_noncanonical_status_instead_of_repairing_it():
    from src.bachmai_analysis.v2.enrichment import Claim
    from pydantic import ValidationError
    with pytest.raises(ValidationError):Claim(variable='evt',value='Performed',evidence_ids=['source'])
    assert Claim(variable='evt',value='Performed / prescribed documented',evidence_ids=['source']).value=='Performed / prescribed documented'


def test_a_valid_id_to_an_unrelated_paragraph_does_not_support_treatment():
    row,ss,_=derive(raw(clinicalNote='Lấy huyết khối.'))
    task=task_for(row,ss);assert task is not None
    eid=next(s['evidence_id'] for s in ss if s['field']=='icdName')
    ok,_=validate_claim({'variable':'evt','value':'Performed / prescribed documented','evidence_ids':[eid]},task)
    assert not ok


def test_repeated_llm_status_is_not_counted_as_an_enrichment_change():
    row,task=ambiguous_task()
    eid=next(s['evidence_id'] for s in task['payload']['evidence'] if s['field']=='icdName')
    claim={'variable':'acute_status','value':row['acute_status'],'evidence_ids':[eid]}
    updated,_=apply_result(row,task,{'validated_claims':[{'claim':claim,'valid':True}]})
    assert updated['llm_fields_applied']=='' and updated['evidence_method']=='rule'


def test_llm_addition_recomputes_derived_condition_counts():
    row,ss,_=derive(raw(clinicalNote="Tăng huyết áp."))
    row['status_hypertension']='Unknown';row['documented_hypertension']=False;row['documented_condition_count']=0
    task=task_for(row,ss)
    eid=next(s['evidence_id'] for s in ss if s['text']=='Tăng huyết áp.')
    claim={'variable':'status_hypertension','value':'Documented','evidence_ids':[eid]}
    updated,_=apply_result(row,task,{'validated_claims':[{'claim':claim,'valid':True}]})
    assert updated['documented_hypertension'] and updated['documented_condition_count']==1


def test_unknown_bounds_and_missing_denominators():
    frame=pd.DataFrame({"recurrence_group":[GROUPS[0],GROUPS[1],GROUPS[2],GROUPS[2]]})
    est=recurrence_estimates(frame)
    assert est["recurrent_fraction_classified"]==.5 and est["unknown_status_lower_bound"]==.25 and est["unknown_status_upper_bound"]==.75
    r=summarize(pd.DataFrame({"status_diabetes":["Documented","Unknown","Reported absent","Conflicting"]}),"status_diabetes","DM","condition")
    assert r["positive_n"]==1 and r["denominator_n"]==4 and r["unknown_n"]==2


def test_small_nonzero_percent_is_not_displayed_as_zero_and_pairs_are_documentation():
    assert pct(100/5000)=='0.02' and pct(0)=='0.0'
    from src.bachmai_analysis.clinical import CONDITIONS
    f=pd.DataFrame({"status_"+k:['Documented','Unknown'] for k in CONDITIONS})
    pairs=co_documentation(f)
    assert pairs['Both documented n'].eq(1).all() and pairs['Cohort N'].eq(2).all()
    assert pairs['Incomplete component documentation n'].eq(1).all()


def test_full_rules_pipeline_preserves_raw_and_never_constructs_http_client(tmp_path,monkeypatch):
    source=tmp_path/"raw"
    for i,(batch,folder) in enumerate(SOURCES):
        d=source/batch/folder;d.mkdir(parents=True)
        (d/"one.json").write_text(json.dumps(raw(patientCode=batch,treatmentCode=batch,
            patientGenderName="Nữ" if i%2 else "Nam",ptPathologicalHistory="Đột quỵ não cũ" if i==0 else "Khỏe mạnh")))
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*.json')}
    def no_http(*a,**kw):raise AssertionError("Rules baseline must not contact HTTP")
    monkeypatch.setattr(httpx,"AsyncClient",no_http)
    out=tmp_path/"report";summary=run(source,out,bootstrap=200,render_paper=False)
    assert summary["index_patients"]==4 and summary["paper_tables_n"]==5 and summary["llm_actual_calls_in_analysis"]==0
    assert json.loads((out/"validation.json").read_text())["passed"]
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==v for p,v in hashes.items())
    assert (out/"how_to_run.html").exists() and len(list((out/"figures").glob('*.pdf')))==4
    assert "Original JSON supported" not in (out/"report.html").read_text()


def test_output_and_baseline_are_protected_from_overwrite(tmp_path):
    with pytest.raises(ValueError,match="separate"):run(tmp_path,tmp_path/"bad")
    with pytest.raises(ValueError,match="overwrite"):run(tmp_path/"raw",tmp_path/"base",llm_cache=tmp_path/"cache",baseline=tmp_path/"base")


def test_failed_llm_outputs_are_cached_and_not_silently_retried(tmp_path,monkeypatch):
    from src.bachmai_analysis.v2 import enrichment
    _,task=ambiguous_task();assert task is not None
    calls=[];actual_client=httpx.AsyncClient
    def handle(request):
        if request.url.path=="/health":return httpx.Response(200,text="")
        calls.append(request)
        return httpx.Response(200,json={"choices":[{"finish_reason":"length","message":{"content":""}}],"usage":{"completion_tokens":5}})
    monkeypatch.setattr(enrichment.httpx,"AsyncClient",lambda **kw:actual_client(transport=httpx.MockTransport(handle),**kw))
    first=asyncio.run(enrichment.run_tasks([task],tmp_path,api_key="test-only-not-real"))
    second=asyncio.run(enrichment.run_tasks([task],tmp_path,api_key="test-only-not-real"))
    assert len(calls)==1 and first[0]["status"]==second[0]["status"]=="failed"
    assert not first[0]["output_repaired"]


def test_failed_only_recovery_excludes_completed_tasks_and_preserves_attempts(tmp_path):
    from copy import deepcopy
    from src.bachmai_analysis.v2.enrichment import select_failed_tasks
    _,task=ambiguous_task();other=deepcopy(task);other['task_id']='other'
    pending=deepcopy(task);pending['task_id']='pending'
    def save(t,config,status):
        key=cache_key(t,config)
        # Separate fixture filenames permit different synthetic tasks with equal payloads.
        path=tmp_path/(t['task_id']+'_'+str(config['max_tokens'])+'.json')
        path.write_text(json.dumps({'task_id':t['task_id'],'settings':config,'cache_key':key,
                                    'input_sha256':t['input_sha256'],'status':status}))
    save(task,settings(),'failed');save(other,settings(),'complete')
    before={p.name:p.read_bytes() for p in tmp_path.iterdir()}
    assert select_failed_tasks([task,other,pending],tmp_path)==[task]
    save(task,settings(max_tokens=24576),'complete')
    assert select_failed_tasks([task,other,pending],tmp_path)==[]
    found,errors=read_cache(tmp_path,[task,other,pending])
    assert not errors and len(found)==2
    assert all((tmp_path/name).read_bytes()==data for name,data in before.items())


def test_failed_only_recovery_rejects_stale_failed_task(tmp_path):
    from src.bachmai_analysis.v2.enrichment import select_failed_tasks
    _,task=ambiguous_task();config=settings()
    (tmp_path/'failed.json').write_text(json.dumps({'task_id':task['task_id'],'settings':config,
        'cache_key':cache_key(task,config),'input_sha256':'stale','status':'failed'}))
    with pytest.raises(ValueError,match='differs'):select_failed_tasks([task],tmp_path)


def test_cli_reuses_successful_tasks_with_changed_settings_without_http(tmp_path,monkeypatch,capsys):
    import sys
    from tools import enrich_bachmai_dataset as cli
    _,task=ambiguous_task();config=settings()
    tasks=tmp_path/'tasks.jsonl';tasks.write_text(json.dumps(task)+'\n')
    cache=tmp_path/'cache';cache.mkdir()
    (cache/'result.json').write_text(json.dumps({'task_id':task['task_id'],'settings':config,
        'cache_key':cache_key(task,config),'input_sha256':task['input_sha256'],'status':'complete'}))
    monkeypatch.setattr(sys,'argv',['enrich_bachmai_dataset.py','--tasks',str(tasks),
        '--cache-dir',str(cache),'--retry-failed','--max-tokens','24576'])
    def no_http(*args,**kwargs):raise AssertionError('Completed tasks must not contact serving')
    monkeypatch.setattr(httpx,'AsyncClient',no_http)
    cli.main()
    assert 'complete cached results; no serving request' in capsys.readouterr().out


def test_cli_status_counts_tasks_across_recovery_settings_without_http(tmp_path,monkeypatch,capsys):
    import sys
    from tools import enrich_bachmai_dataset as cli
    _,task=ambiguous_task();tasks=tmp_path/'tasks.jsonl';tasks.write_text(json.dumps(task)+'\n')
    cache=tmp_path/'cache';cache.mkdir()
    for status,config in [('failed',settings()),('complete',settings(max_tokens=24576))]:
        (cache/(status+'.json')).write_text(json.dumps({'task_id':task['task_id'],'settings':config,
            'cache_key':cache_key(task,config),'input_sha256':task['input_sha256'],'status':status}))
    def no_http(*args,**kwargs):raise AssertionError('Status must not contact serving')
    monkeypatch.setattr(httpx,'AsyncClient',no_http)
    monkeypatch.setattr(sys,'argv',['enrich_bachmai_dataset.py','--tasks',str(tasks),'--cache-dir',str(cache),'--status'])
    cli.main();result=json.loads(capsys.readouterr().out)
    assert result['complete']==1 and result['failed']==result['pending']==0


def test_context_fit_reserves_json_tokens_without_dropping_evidence():
    from types import SimpleNamespace
    from src.bachmai_analysis.v2.enrichment import prepare_request
    _,task=ambiguous_task()
    class Tokenizer:
        def encode(self,text):return SimpleNamespace(ids=list(range(200)))
    config=settings(thinking_token_budget=8192)
    effective,body,estimated=prepare_request(task,config,Tokenizer(),max_context=5000)
    assert effective['max_tokens']+estimated+128==5000
    assert effective['thinking_token_budget']<=effective['max_tokens']-1024
    assert json.loads(body['messages'][1]['content'])==task['payload']
    assert body['thinking_token_budget']==effective['thinking_token_budget']
    assert config['max_tokens']==12288


def test_cache_writer_lock_is_exclusive_and_released(tmp_path):
    from src.bachmai_analysis.v2.enrichment import cache_lock
    with cache_lock(tmp_path):
        with pytest.raises(ValueError,match='Another inference job'):
            with cache_lock(tmp_path):pass
    with cache_lock(tmp_path):pass


def test_bounded_recovery_regenerates_json_and_preserves_failed_attempt(tmp_path,monkeypatch):
    from src.bachmai_analysis.v2 import enrichment
    _,task=ambiguous_task();calls=[];actual=httpx.AsyncClient
    eid=task['payload']['evidence'][0]['evidence_id']
    def handle(request):
        if request.url.path=='/health':return httpx.Response(200)
        body=json.loads(request.content);calls.append(body)
        if body['chat_template_kwargs']['enable_thinking']:
            assert body['thinking_token_budget']==8192
            return httpx.Response(200,json={'choices':[{'finish_reason':'length','message':{'content':''}}]})
        return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'claims':[{'variable':'acute_status','value':'Unknown','evidence_ids':[]}]})}}]})
    monkeypatch.setattr(enrichment.httpx,'AsyncClient',lambda **kw:actual(transport=httpx.MockTransport(handle),**kw))
    report=asyncio.run(enrichment.run_resilient_tasks([task],tmp_path,api_key='test-only'))
    assert len(calls)==2 and report['complete']==1 and report['failed']==0
    assert report['synthetic_results']==report['repairs']==0
    assert json.loads(calls[0]['messages'][1]['content'])==json.loads(calls[1]['messages'][1]['content'])==task['payload']
    results=[json.loads(p.read_text()) for p in tmp_path.glob('*.json') if p.name not in ('progress.json','run_manifest.json')]
    assert sorted(r['status'] for r in results)==['complete','failed']
    assert all(not r['output_repaired'] for r in results)
    previous={p.name:p.read_bytes() for p in tmp_path.glob('*.json') if p.name not in ('progress.json','run_manifest.json')}
    again=asyncio.run(enrichment.run_resilient_tasks([task],tmp_path,api_key='test-only',config=settings(max_tokens=24576)))
    assert again['complete']==1 and len(calls)==2
    assert all((tmp_path/name).read_bytes()==data for name,data in previous.items())


def test_transient_http_errors_retry_and_authentication_errors_do_not(tmp_path,monkeypatch):
    from src.bachmai_analysis.v2 import enrichment
    _,task=ambiguous_task();actual=httpx.AsyncClient;calls=[]
    async def no_wait(delay):pass
    monkeypatch.setattr(enrichment.asyncio,'sleep',no_wait)
    def handle(request):
        if request.url.path=='/health':return httpx.Response(200)
        calls.append(request)
        if len(calls)==1:return httpx.Response(503)
        return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':'{"claims":[]}'}}]})
    monkeypatch.setattr(enrichment.httpx,'AsyncClient',lambda **kw:actual(transport=httpx.MockTransport(handle),**kw))
    result=asyncio.run(enrichment.run_tasks([task],tmp_path/'transient',api_key='test-only'))[0]
    assert result['status']=='complete' and len(calls)==2
    assert [r['http_status'] for r in result['transport_attempts']]==[503,200]
    def denied(request):
        if request.url.path=='/health':return httpx.Response(200)
        calls.append(request);return httpx.Response(401)
    monkeypatch.setattr(enrichment.httpx,'AsyncClient',lambda **kw:actual(transport=httpx.MockTransport(denied),**kw))
    report=asyncio.run(enrichment.run_resilient_tasks([task],tmp_path/'denied',api_key='test-only'))
    assert report['failed']==1 and len(calls)==3


def test_explicit_same_configuration_retry_archives_prior_failure(tmp_path,monkeypatch):
    from src.bachmai_analysis.v2 import enrichment
    _,task=ambiguous_task();config=settings();key=cache_key(task,config)
    previous=json.dumps({'task_id':task['task_id'],'input_sha256':task['input_sha256'],'settings':config,
                         'cache_key':key,'status':'failed','error':'Incomplete output; not repaired'})
    (tmp_path/(key+'.json')).write_text(previous)
    actual=httpx.AsyncClient
    def handle(request):
        if request.url.path=='/health':return httpx.Response(200)
        return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':'{"claims":[]}'}}]})
    monkeypatch.setattr(enrichment.httpx,'AsyncClient',lambda **kw:actual(transport=httpx.MockTransport(handle),**kw))
    result=asyncio.run(enrichment.run_tasks([task],tmp_path,api_key='test-only',config=config,retry_failed=True))[0]
    assert result['status']=='complete'
    archived=list((tmp_path/'attempt_history').glob('*.json'))
    assert len(archived)==1 and archived[0].read_text()==previous


def test_report_requires_all_selective_tasks_unless_partial_is_explicit(tmp_path,monkeypatch):
    source=tmp_path/'raw'
    for i,(batch,folder) in enumerate(SOURCES):
        d=source/batch/folder;d.mkdir(parents=True)
        record=raw(patientCode=batch,treatmentCode=batch)
        if i==0:
            record.update(icdName='Nhồi máu não',pathologicalProcess='Bệnh nhân đã điều trị tại nơi khác, chuyển tới theo dõi yếu nửa người, chưa rõ mốc khởi phát và diễn biến trong hồ sơ.',clinicalNote='Đợt nhồi máu não chưa xác định rõ diễn biến và thời gian trong bản tóm tắt.')
        (d/'one.json').write_text(json.dumps(record))
    def no_http(*args,**kwargs):raise AssertionError('Report generation must not call a model')
    monkeypatch.setattr(httpx,'AsyncClient',no_http)
    base=tmp_path/'base';run(source,base,bootstrap=200,render_paper=False)
    with pytest.raises(ValueError,match='Selective extraction incomplete'):
        run(source,tmp_path/'blocked',llm_cache=tmp_path/'cache',baseline=base,bootstrap=200,render_paper=False)
    assert not (tmp_path/'blocked/report.html').exists()
    summary=run(source,tmp_path/'partial',llm_cache=tmp_path/'cache',baseline=base,bootstrap=200,render_paper=False,allow_partial_llm=True)
    assert summary['llm_tasks']>0 and summary['llm_complete_tasks']==0
    assert 'Rules + selective LLM (partial)' in (tmp_path/'partial/report.html').read_text()


def test_strict_contract_has_variable_specific_values_and_required_coverage():
    from src.bachmai_analysis.v2.enrichment import prepare_request
    _,task=ambiguous_task()
    config=settings(thinking_token_budget=8192,completion_contract='all_requested_v1')
    _,body,_=prepare_request(task,config)
    schema=body['response_format']['json_schema']['schema']
    assert schema['properties']['claims']['minItems']==len(task['requested_variables'])
    assert schema['properties']['claims']['maxItems']==len(task['requested_variables'])
    variants=schema['$defs']['Claim']['anyOf']
    acute=next(v for v in variants if v['properties']['variable']['const']=='acute_status')
    assert 'Unknown' in acute['properties']['value']['enum']
    assert '42' not in acute['properties']['value']['enum']


def test_strict_empty_response_is_failed_then_regenerated_without_json_repair(tmp_path,monkeypatch):
    from src.bachmai_analysis.v2 import enrichment
    _,task=ambiguous_task();actual=httpx.AsyncClient;calls=[]
    def handle(request):
        if request.url.path=='/health':return httpx.Response(200)
        body=json.loads(request.content);calls.append(body)
        content='{"claims":[]}' if body['chat_template_kwargs']['enable_thinking'] else json.dumps({'claims':[{'variable':v,'value':'Unknown','evidence_ids':[]} for v in task['requested_variables']]})
        return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':content}}]})
    monkeypatch.setattr(enrichment.httpx,'AsyncClient',lambda **kw:actual(transport=httpx.MockTransport(handle),**kw))
    report=asyncio.run(enrichment.run_resilient_tasks([task],tmp_path,api_key='test-only'))
    assert report['complete']==1 and report['failed']==0 and len(calls)==2
    attempts=[json.loads(p.read_text()) for p in tmp_path.glob('*.json') if p.name not in ('progress.json','run_manifest.json')]
    failed=next(r for r in attempts if r['status']=='failed')
    assert failed['validation_error']=='Missing or duplicate requested variable response'
    assert failed['content']=='{"claims":[]}' and not failed['output_repaired']


def test_legacy_missing_variable_reply_is_archived_without_editing_model_content(tmp_path):
    from src.bachmai_analysis.v2.enrichment import audit_completion_coverage
    _,task=ambiguous_task();config=settings();key=cache_key(task,config);path=tmp_path/(key+'.json')
    result={'task_id':task['task_id'],'cache_key':key,'input_sha256':task['input_sha256'],
            'settings':config,'status':'complete','content':'{"claims":[]}','validated_claims':[]}
    path.write_text(json.dumps(result));original=path.read_bytes()
    issues=audit_completion_coverage(tmp_path,[task]);assert len(issues)==1 and path.read_bytes()==original
    audit_completion_coverage(tmp_path,[task],mark_incomplete=True)
    updated=json.loads(path.read_text());assert updated['status']=='failed' and updated['content']==result['content']
    assert next((tmp_path/'attempt_history').glob('*.json')).read_bytes()==original


@pytest.mark.parametrize('field,section,text,expected',[
    ('icdName','final_diagnosis','Nhồi máu não, mRS 2 điểm',False),
    ('clinicalNote','discharge','Khi ra viện mRS 2 điểm.',True),
    ('clinicalNote','current','mRS 2 điểm, dự kiến phục hồi chức năng.',False),
])
def test_llm_discharge_mrs_needs_explicit_score_timing(field,section,text,expected):
    task={'requested_variables':['mrs_discharge'],'payload':{'evidence':[{'evidence_id':'source','field':field,'section':section,'text':text}]}}
    valid,_=validate_claim({'variable':'mrs_discharge','value':'2','evidence_ids':['source']},task)
    assert valid==expected
