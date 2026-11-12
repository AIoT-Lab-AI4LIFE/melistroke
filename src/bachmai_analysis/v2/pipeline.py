"""Full rules-only analysis and separately cached selective enrichment reports."""
from __future__ import annotations

from collections import Counter
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..pipeline import write_json,json_safe
from ..clinical import CONDITIONS
from . import VERSION
from .sources import load,sha
from .rules import extract,GROUPS
from .enrichment import task_for,read_cache,apply_result,VARIABLES,audit_completion_coverage
from .timeline import cohorts,longitudinal,recurrence_estimates
from .tables import build,compare
from .report import TITLES,CAPTIONS,METHODS,paper_table,table_html,profile_panels,figures,render,insights,narratives


def write_jsonl(path,objects):
    opener=gzip.open if str(path).endswith(".gz") else open
    with opener(path,"wt",encoding="utf-8") as handle:
        for obj in objects:handle.write(json.dumps(json_safe(obj),ensure_ascii=False,allow_nan=False)+"\n")


def source_sampling(encounters):
    rows=[]
    for batch in ("BN1","BN2","BN3","BN4"):
        sub=encounters.loc[encounters.batches.str.split(";").map(lambda x:batch in x)]
        frequency=sub.groupby("patient_id").encounter_id.nunique()
        rows.append({"batch":batch,"patients":len(frequency),"patients_with_2plus_encounters":int(frequency.ge(2).sum()),
                     "minimum_encounters_per_patient":int(frequency.min()) if len(frequency) else 0,
                     "maximum_encounters_per_patient":int(frequency.max()) if len(frequency) else 0})
    return pd.DataFrame(rows)


def run(source_root,output,*,seed=20261104,bootstrap=500,llm_cache=None,baseline=None,render_paper=True,allow_partial_llm=False):
    started=time.monotonic();source_root=Path(source_root).resolve();output=Path(output).resolve()
    if source_root==output or source_root in output.parents or output in source_root.parents:
        raise ValueError("Output must be separate from raw sources")
    if llm_cache and baseline is None:raise ValueError("Enrichment requires --baseline-dir for paired comparison")
    if llm_cache and Path(baseline).resolve()==output:raise ValueError("Enrichment must not overwrite the rules-only baseline")
    if llm_cache:
        base_meta=json.loads((Path(baseline)/"run_manifest.json").read_text())
        if base_meta.get("analysis_mode")!="rules_only":raise ValueError("The comparison baseline must be a rules-only run")
        for name in ("sources.py","rules.py","timeline.py"):
            current=hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
            if base_meta["code_sha256"].get(name)!=current:raise ValueError("Extraction/cohort code differs from baseline; regenerate the rules-only report before paired enrichment comparison")
    if llm_cache and (output/"run_manifest.json").exists():
        if json.loads((output/"run_manifest.json").read_text()).get("analysis_mode")=="rules_only":raise ValueError("Refusing to overwrite a rules-only report")
    for folder in ("tables","figures","audit","restricted"):(output/folder).mkdir(parents=True,exist_ok=True)
    print("[1/7] Reading deidentified JSON only and reconciling source versions",flush=True)
    canonical,inventory,manifest,conflicts,lineage,invalid=load(source_root)
    write_json(output/"audit/source_manifest.json",manifest);inventory.to_csv(output/"audit/source_inventory.csv",index=False)
    conflicts.to_csv(output/"audit/source_conflicts.csv",index=False);lineage.to_csv(output/"restricted/source_linkage.csv",index=False)
    write_json(output/"audit/quarantined_identifiers.json",invalid)
    rows=[];all_evidence=[];task_list=[];segment_records=[]
    print("[2/7] Applying clinical rules to all preserved personal clinical fields",flush=True)
    for i,record in enumerate(canonical):
        row,segments,evidence=extract(record);rows.append(row);all_evidence.extend(evidence)
        task=task_for(row,segments)
        if task:task_list.append(task)
        segment_records.append({"patient_id":row["patient_id"],"encounter_id":row["encounter_id"],"segments":segments})
        if (i+1)%3000==0:print(f"  Extracted {i+1:,}/{len(canonical):,} encounters",flush=True)
    write_jsonl(output/"restricted/llm_tasks.jsonl",task_list)
    write_jsonl(output/"restricted/segments.jsonl.gz",segment_records)
    rule_frame=pd.DataFrame(rows)
    cached={};cache_errors=[]
    if llm_cache:
        cached,cache_errors=read_cache(llm_cache,task_list);tasks_by_enc={t["payload"]["encounter_id"]:t for t in task_list}
        if cache_errors:raise ValueError("LLM cache contains unreadable or mismatched results; inspect before report generation")
        coverage_issues=audit_completion_coverage(llm_cache,task_list)
        if coverage_issues and not allow_partial_llm:raise ValueError("LLM replies omit requested variables; run extraction to regenerate incomplete responses before report generation")
        if len(cached)!=len(task_list) and not allow_partial_llm:
            raise ValueError(f"Selective extraction incomplete: {len(cached):,}/{len(task_list):,} tasks complete. Finish extraction before creating the report; --allow-partial-llm is an explicit exploratory override.")
        for i,row in enumerate(rows):
            t=tasks_by_enc.get(row["encounter_id"])
            if t and t["task_id"] in cached:
                rows[i],ev=apply_result(row,t,cached[t["task_id"]]);all_evidence.extend(ev)
        write_json(output/"audit/cache_errors.json",cache_errors)
    print("[3/7] Constructing patient cohorts and observed longitudinal endpoints",flush=True)
    encounters,all_stroke,index,history_only,broad=cohorts(pd.DataFrame(rows))
    source_sampling(encounters).to_csv(output/"audit/source_sampling.csv",index=False)
    if not len(index):raise ValueError("No supported acute inpatient index patients; inspect extraction evidence")
    long,contacts,episodes=longitudinal(encounters,index)
    est=recurrence_estimates(index)
    flow=pd.DataFrame([
        {"Stage":"Deidentified JSON objects (overlapping deliveries)","N":sum(inventory.objects),"Unit":"objects"},
        {"Stage":"Reconciled treatment records","N":len(encounters),"Unit":"encounters"},
        {"Stage":"Patients represented across all records","N":encounters.patient_id.nunique(),"Unit":"patients"},
        {"Stage":"Ever-stroke cohort (source confirmation + chart evidence)","N":len(all_stroke),"Unit":"patients"},
        {"Stage":"Supported acute inpatient index cohort","N":len(index),"Unit":"patients"},
        {"Stage":"Ever-stroke patients without a captured supported acute admission","N":len(history_only),"Unit":"patients"},
    ])
    frames={"clean_encounters":encounters,"index_patients":index,"ever_stroke_patients":all_stroke,"history_only_patients":history_only,
            "broad_stroke_coded_index":broad,"longitudinal_patients":long,"next_inpatient_contacts":contacts,"observed_episode_candidates":episodes}
    for name,frame in frames.items():frame.to_csv(output/"restricted"/(name+".csv.gz"),index=False,compression={"method":"gzip","mtime":0})
    write_jsonl(output/"restricted/evidence.jsonl.gz",all_evidence)
    review=encounters.loc[encounters.review_reasons.ne(""),["patient_id","encounter_id","primary_source","acute_status","recurrence_group","review_reasons","llm_fields_applied","llm_conflicts"]]
    review.to_csv(output/"restricted/clinical_review_queue.csv",index=False)
    samples=[]
    for column in ("acute_status","recurrence_group","primary_source"):
        for label,group in encounters.groupby(column,dropna=False):
            part=group.sample(min(8,len(group)),random_state=seed).copy();part["review_stratum"]=column+": "+str(label);samples.append(part)
    sample=pd.concat(samples).drop_duplicates("encounter_id")[["patient_id","encounter_id","primary_source","acute_status","recurrence_group","review_stratum"]]
    for column in ("reviewer_acute_status","reviewer_recurrence_status","reviewer_comments"):sample[column]=""
    sample.to_csv(output/"restricted/clinical_review_sample.csv",index=False)
    print("[4/7] Building five clinical tables, missingness and prespecified contrasts",flush=True)
    tables,numeric=build(index,all_stroke,history_only,broad,long,contacts)
    comparisons=compare(index,seed=seed,bootstrap=bootstrap)
    tables["supplement_6_exploratory_comparisons"]=comparisons
    tables["supplement_7_acute_status_by_delivery"]=encounters.groupby(["primary_source","acute_status"]).size().reset_index(name="Encounters")
    numeric.to_csv(output/"tables/numeric_summary_long.csv",index=False)
    flow.to_csv(output/"tables/cohort_flow.csv",index=False)
    summary={"analysis_version":VERSION,"analysis_mode":"selective_llm" if llm_cache else "rules_only",
             "raw_objects":int(inventory.objects.sum()),"json_files":len(manifest),"encounters":len(encounters),"patients_all":int(encounters.patient_id.nunique()),
             "ever_stroke_patients":len(all_stroke),"index_patients":len(index),"history_only_patients":len(history_only),"broad_index_patients":len(broad),
             "cross_batch_overlapping_encounters":int(encounters.batches.str.contains(";").sum()),"quarantined_encounters":int(encounters.quarantined.sum()),
             "acute_status_counts":encounters.acute_status.value_counts().to_dict(),"index_recurrence":est,
             "age_available":int(index.age.notna().sum()),"age_conflicts":int(index.age_conflict.sum()),
             "index_sex":index.sex.value_counts().to_dict(),"index_stroke_types":index.stroke_type.value_counts().to_dict(),
             "index_conditions":{k:int(index["status_"+k].eq("Documented").sum()) for k in CONDITIONS},
             "median_los_days":float(index.length_of_stay_days.median()) if index.length_of_stay_days.notna().any() else None,
             "inpatient_deaths":int(index.recorded_death.sum()),"next_inpatient_contacts":int(long.next_inpatient_contact_days.notna().sum()),
             "strict_subsequent_stroke_patients":int(long.subsequent_distinct_stroke_n.gt(0).sum()),
             "unresolved_subsequent_stroke_patients":int(long.subsequent_uncertain_stroke_contacts_n.gt(0).sum()),
             "historical_exact_date_pairs":int(long.previous_to_index_onset_days.notna().sum()),
             "llm_tasks":len(task_list),"llm_requested_fields":dict(Counter(k for t in task_list for k in t["requested_variables"])),
             "llm_complete_tasks":len(cached),"llm_encounters_changed":int(encounters.llm_fields_applied.ne("").sum()),
             "llm_actual_calls_in_analysis":0,"physician_validation_completed":False,"clinical_review_sample_n":len(sample),
             "paper_tables_n":5,"raw_sources":"deidentified JSON only","excel_used":False}
    summary["key_insights_en"]=narratives(index,long,comparisons)
    paired=None
    if baseline:
        base=Path(baseline).resolve();base_manifest=json.loads((base/"run_manifest.json").read_text())
        if base_manifest["source_fingerprint"]!=sha(manifest):raise ValueError("Baseline source checksum set differs; paired comparison would be invalid")
        old=pd.read_csv(base/"restricted/clean_encounters.csv.gz").set_index("encounter_id")
        comparison_columns=list(dict.fromkeys(["recurrence_group",*VARIABLES]))
        changed=[]
        for key in comparison_columns:
            new=encounters.set_index("encounter_id")[key].reindex(old.index);before=old[key]
            different=~(new.fillna("<MISSING>").astype(str).eq(before.fillna("<MISSING>").astype(str)))
            changed.append({"Variable":key,"Changed encounter values":int(different.sum()),"Compared encounters":len(old)})
        paired=pd.DataFrame(changed);paired.to_csv(output/"tables/rules_vs_enriched_changes.csv",index=False)
        old_index=pd.read_csv(base/"restricted/index_patients.csv.gz",low_memory=False).set_index("patient_id")
        new_index=index.set_index("patient_id");common=old_index.index.intersection(new_index.index)
        membership={"rules_index_patients":len(old_index),"enriched_index_patients":len(new_index),
                    "common_index_patients":len(common),
                    "newly_included_index_patients":len(new_index.index.difference(old_index.index)),
                    "no_longer_included_index_patients":len(old_index.index.difference(new_index.index)),
                    "changed_index_encounter_among_common":int(old_index.loc[common,"encounter_id"].ne(new_index.loc[common,"encounter_id"]).sum())}
        summary["rules_vs_enriched_index_cohort"]=membership
        pd.DataFrame([{"Measure":key.replace("_"," "),"N":value} for key,value in membership.items()]).to_csv(output/"tables/rules_vs_enriched_index_cohort.csv",index=False)
    write_json(output/"summary.json",summary)
    print("[5/7] Exporting English clinical tables, figures, methods and report",flush=True)
    for name,data in tables.items():
        data.to_csv(output/"tables"/(name+".csv"),index=False)
        (output/"tables"/(name+".html")).write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>'+name+'</title>'+table_html(data)+'</html>')
        if name in TITLES and render_paper:
            if name=="table_4_risk_profiles_by_sex_and_age":
                for axis,panel in profile_panels(data):paper_table(panel,output/"tables",name+"_by_"+axis.lower(),CAPTIONS[name])
            else:paper_table(data,output/"tables",name,CAPTIONS[name])
    catalog=figures(index,long,flow,output);write_json(output/"figure_catalog.json",catalog)
    mode="Rules-only baseline" if not llm_cache else "Rules + selective LLM (partial)" if len(cached)<len(task_list) else "Rules + selective LLM"
    render(output,summary,tables,catalog,comparisons,mode,paired)
    (output/"insights_vi.txt").write_text(insights(summary,index,long))
    write_json(output/"analysis_protocol.json",{"version":VERSION,"methods":[{"topic":a,"description":b} for a,b in METHODS],
                                               "source_fingerprint":sha(manifest),"seed":seed,"bootstrap_replicates":bootstrap,"llm_calls":0,
                                               "llm_imported_cache":str(Path(llm_cache).resolve()) if llm_cache else None})
    dictionary=[]
    for column in encounters:
        if column.startswith(("history_","exam_","summary_","age_original")):continue  # legacy helper internals are not research measures
        dictionary.append({"variable":column,"description":column.replace("_"," "),"type":str(encounters[column].dtype),
                           "missing_rule":"Unknown/conflicting/NaN remain unavailable; never automatically absent",
                           "timing":"Explicitly timed" if column in ("nihss_admission","gcs_admission","mrs_premorbid","mrs_discharge") else "See methods and evidence registry"})
    pd.DataFrame(dictionary).to_csv(output/"tables/data_dictionary.csv",index=False)
    print("[6/7] Checking denominators, clinical invariants and unchanged source checksums",flush=True)
    checks={"deidentified_sources_only":all("deid" in m["relative_path"] for m in manifest),
            "source_checksums_unchanged":all(hashlib.sha256((source_root/m["relative_path"]).read_bytes()).hexdigest()==m["sha256"] for m in manifest),
            "one_index_per_patient":not index.patient_id.duplicated().any(),"unique_encounter_ids":not encounters.encounter_id.duplicated().any(),
            "acute_supported_index":bool(index.acute_status.eq("Acute stroke supported").all()),"inpatient_index":bool(index.encounter_kind.eq("Inpatient").all()),
            "no_quarantined_index":not index.quarantined.any(),"recurrence_partition":sum(est[k] for k in ("first_ever_n","recurrent_n","undetermined_n"))==len(index),
            "missingness_accounting":bool(((numeric.available_n+numeric.unknown_n)==numeric.group_n).all()),
            "nonnegative_los":bool(index.length_of_stay_days.dropna().ge(0).all()),
            "no_direct_identifier_columns":not bool(set(encounters)&{"patientCode","treatmentCode","patientDob","phone","patientAddress"}),
            "source_conflicted_age_not_used":bool(encounters.loc[encounters.age_conflict,"age"].isna().all()),
            "all_figures_present":all((output/f[k]).exists() for f in catalog for k in ("png","pdf","svg")),
            "five_core_tables":all(k in tables for k in TITLES),
            "baseline_uses_no_llm_cache":bool(llm_cache) or not encounters.llm_fields_applied.ne("").any()}
    evidence_lookup={(r["encounter_id"],s["evidence_id"]):s["text"] for r in segment_records for s in r["segments"]}
    checks["all_narrative_evidence_resolves_verbatim"]=all(e.get("evidence_id","").startswith("code_") or evidence_lookup.get((e["encounter_id"],e["evidence_id"]))==e["quote"] for e in all_evidence)
    write_json(output/"validation.json",{"passed":all(checks.values()),"checks":checks})
    if not all(checks.values()):raise AssertionError({k:v for k,v in checks.items() if not v})
    manifest_out={"analysis_version":VERSION,"analysis_mode":summary["analysis_mode"],"generated_at_utc":datetime.now(timezone.utc).isoformat(),
                  "source_fingerprint":sha(manifest),"source_manifest":"audit/source_manifest.json","runtime_seconds":round(time.monotonic()-started,2),
                  "seed":seed,"bootstrap":bootstrap,"code_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))},
                  "clinical_validation":"Pending physician review; software invariants do not certify clinical correctness"}
    write_json(output/"run_manifest.json",manifest_out)
    print(f"[7/7] Complete: {len(index):,} index patients, {len(task_list):,} selective LLM tasks; no LLM requests made",flush=True)
    return summary
