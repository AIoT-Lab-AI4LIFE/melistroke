"""End-to-end JSON-only analysis; all source files are read-only."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import __version__
from .cleaning import SOURCE_SPEC, audit_shadow_copy, load_sources, reconcile
from .clinical import CONDITIONS, LABS, PRIOR_GROUPS, derive_encounter
from .reporting import STROKE_TYPES, METHODS, export_table, make_figures, make_report, vietnamese_insights
from .statistics import BASELINE, CLINICAL, OUTCOMES, comparisons, descriptive_table


def json_safe(value):
    if isinstance(value, dict):
        return {str(k):json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value,(np.integer,np.bool_)):
        return value.item()
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value,(pd.Timestamp,datetime)):
        return value.isoformat()
    return value


def write_json(path, payload):
    path.write_text(json.dumps(json_safe(payload),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def select_cohorts(frame):
    """Sequential encounter exclusions, then one index per exact patient code."""
    steps = []
    current = frame.copy()
    def stage(label, mask):
        nonlocal current
        before=len(current)
        current=current.loc[mask(current)].copy()
        steps.append({"stage":label,"n":len(current),"unit":"encounters","excluded_from_previous":before-len(current)})
    stage("Reconciled encounters without material conflicts",lambda d:~d.quarantined)
    stage("Primary discharge stroke code: I60 / I61 / I63 / I64",lambda d:d.stroke_type.isin(STROKE_TYPES))
    stage("Explicit inpatient treatment type",lambda d:d.encounter_kind=="Inpatient")
    stage("Valid admission timestamp",lambda d:d.admit_time.notna())
    stage("No explicit routine follow-up at admission",lambda d:~d.followup_wording)
    eligible=current.sort_values(["admit_time","encounter_id"],kind="stable")
    patients=eligible.drop_duplicates("patient_id",keep="first").reset_index(drop=True)
    strict=eligible.loc[eligible.acute_support_wording].drop_duplicates("patient_id",keep="first").reset_index(drop=True)
    steps.append({"stage":"Primary cohort: earliest eligible encounter per patient","n":len(patients),"unit":"patients","excluded_from_previous":len(eligible)-len(patients)})
    return eligible,patients,strict,pd.DataFrame(steps)


def source_overlap(records):
    batches=sorted({x["source"]["batch"] for x in records})
    pts={b:{str(x["record"].get("patientCode")) for x in records if x["source"]["batch"]==b} for b in batches}
    enc={b:{str(x["record"].get("treatmentCode")) for x in records if x["source"]["batch"]==b} for b in batches}
    return pd.DataFrame([{"batch_1":a,"batch_2":b,"shared_treatment_codes":len(enc[a]&enc[b]),"shared_patient_codes":len(pts[a]&pts[b])} for a in batches for b in batches])


def completeness(frame):
    rows=[]
    measures={m.key:m.label for m in BASELINE+CLINICAL+OUTCOMES if m.kind=="continuous"}
    measures.update({"history_text_present":"Personal history field populated","process_text_present":"Current process field populated","lab_text_present":"Investigation field populated"})
    for group,sub in [("All patients",frame)]+[(g,frame.loc[frame.primary_source==g]) for g in sorted(frame.primary_source.unique())]:
        for key,label in measures.items():
            s=sub[key]
            available=int(s.sum()) if key.endswith("_present") else int(s.notna().sum())
            rows.append({"source":group,"variable":key,"label":label,"patients_n":len(sub),"available_n":available,"unknown_n":len(sub)-available,"missing_percent":(len(sub)-available)/len(sub)*100 if len(sub) else np.nan})
        for k,(label,_,_) in CONDITIONS.items():
            unknown=int(sub[f"status_{k}"].isin(["Unknown","Conflicting"]).sum())
            rows.append({"source":group,"variable":f"status_{k}","label":f"{label}: usable documentation state","patients_n":len(sub),"available_n":len(sub)-unknown,"unknown_n":unknown,"missing_percent":unknown/len(sub)*100 if len(sub) else np.nan})
    return pd.DataFrame(rows)


def review_artifacts(frame, canonical, out, seed):
    flags=[]
    for _,r in frame.iterrows():
        reasons=[]
        for key,reason in [
            ("quarantined","Material structured conflict"),
            ("birth_year_conflict","Inconsistent birth years"),
            ("sex_conflict","Conflicting sex values"),
            ("negative_length_of_stay","Discharge precedes admission"),
            ("acute_followup_conflict","Acute and routine-follow-up wording"),
            ("death_field_disagreement","Death-field disagreement"),
            ("bmi_disagreement","BMI disagreement greater than 1 kg/m2"),
            ("bp_order_conflict","Diastolic BP at least systolic BP"),
            ("possible_same_time_duplicate","Same patient and timestamps, different treatment codes"),
            ("height_weight_swap_candidate","Possible height/weight field swap; not automatically corrected"),
        ]:
            if r.get(key,False):reasons.append(reason)
        if r.prior_stroke_group=="Conflicting history":reasons.append("Conflicting stroke history")
        if r.invalid_vital_fields:reasons.append("Implausible recorded vital sign")
        if reasons:
            flags.append({"patient_id":r.patient_id,"encounter_id":r.encounter_id,"primary_source":r.primary_source,"review_reasons":"; ".join(reasons)})
    queue=pd.DataFrame(flags,columns=["patient_id","encounter_id","primary_source","review_reasons"])
    queue.to_csv(out/"restricted/manual_review_queue.csv",index=False)
    # A reproducible review sample covers history, acute evidence, source and
    # every flagged reason; it is not a completed clinical validation sample.
    sample_parts=[]
    for key in ["prior_stroke_group","acute_support_wording","primary_source"]:
        for name,group in frame.groupby(key,dropna=False):
            s=group.sample(n=min(12,len(group)),random_state=seed)
            sample_parts.append(pd.DataFrame({"encounter_id":s.encounter_id,"review_stratum":f"{key}: {name}"}))
    if len(queue):
        for reason,group in queue.groupby("review_reasons"):
            s=group.sample(n=min(5,len(group)),random_state=seed)
            sample_parts.append(pd.DataFrame({"encounter_id":s.encounter_id,"review_stratum":reason}))
    sample=pd.concat(sample_parts,ignore_index=True).groupby("encounter_id",sort=True).review_stratum.agg(lambda s:"; ".join(sorted(set(s)))).reset_index()
    cols=["patient_id","encounter_id","primary_source","stroke_type","encounter_kind","prior_stroke_group","prior_stroke_basis","acute_support_wording","birth_year_status","conflict_fields"]
    sample=sample.merge(frame[cols],on="encounter_id",validate="one_to_one")
    # Clinical narratives stay in the local restricted review artifact. Dedicated
    # identity fields are omitted; free text can still contain identifying detail.
    lookup={r["encounter_id"]:r for r in canonical}
    for source,key in [("ptPathologicalHistory","history_to_review"),("pathologicalProcess","process_to_review"),("hospitalizationReason","admission_reason_to_review")]:
        sample[key]=[lookup[uid].get(source) for uid in sample.encounter_id]
    sample["reviewer_prior_stroke_group"]=""
    sample["reviewer_current_acute_stroke"]=""
    sample["reviewer_comment"]=""
    sample.to_csv(out/"restricted/clinical_review_sample.csv",index=False)
    return queue,len(sample)


def data_dictionary(frame):
    descriptions={m.key:m.label for m in BASELINE+CLINICAL+OUTCOMES}
    rows=[]
    for column in frame:
        meaning=descriptions.get(column,column.replace("_"," "))
        timing=("Index investigation field; measurement time unverified" if column.startswith("lab_") else
                "Examination field; measurement time unverified" if column.startswith("exam_") else
                "Personal history field" if column.startswith("history_") else
                "Encounter documentation; pre-stroke timing not established" if column.startswith(("status_","documented_","coded_")) else
                "Encounter administrative timestamp" if column in ["admit_time","discharge_time","length_of_stay_days"] else
                "See generated methods")
        rows.append({"variable":column,"description":meaning,"dtype":str(frame[column].dtype),"timing_or_scope":timing,"missing_rule":"Unknown and NaN are unavailable; not automatically absent"})
    return pd.DataFrame(rows)


def run_analysis(source_root: Path, output_root: Path, *, seed=20261019, bootstrap=1000):
    started=time.monotonic()
    source_root,output_root=source_root.resolve(),output_root.resolve()
    # Explicit protection against writing analysis artifacts into the raw tree.
    if output_root==source_root or source_root in output_root.parents or output_root in source_root.parents:
        raise ValueError("Output directory must be separate from and must not contain the raw source tree")
    output_root.mkdir(parents=True,exist_ok=True)
    (output_root/"restricted").mkdir(exist_ok=True)
    (output_root/"audit").mkdir(exist_ok=True)
    print("[1/7] Reading four JSON sources and recording checksums",flush=True)
    records,inventory,source_manifest,errors=load_sources(source_root)
    write_json(output_root/"audit/source_file_manifest.json",source_manifest)
    write_json(output_root/"audit/input_errors.json",errors)
    if errors:
        raise ValueError(f"Malformed input files: {len(errors)}; see audit/input_errors.json")
    shadow=audit_shadow_copy(source_root)
    write_json(output_root/"audit/bn3_paired_copy_audit.json",shadow)
    print("[2/7] Reconciling encounters, identifiers and demographic provenance",flush=True)
    canonical,conflicts,lineage,invalid=reconcile(records)
    write_json(output_root/"audit/quarantined_identifier_records.json",invalid)
    conflicts.to_csv(output_root/"audit/field_conflicts.csv",index=False)
    lineage.to_csv(output_root/"restricted/source_record_linkage.csv",index=False)
    overlap=source_overlap(records)
    print("[3/7] Deriving documented clinical variables and working cohorts",flush=True)
    encounters=pd.DataFrame([derive_encounter(r) for r in canonical])
    for key in ["admit_time","discharge_time"]:encounters[key]=pd.to_datetime(encounters[key])
    valid=encounters.admit_time.notna()&encounters.discharge_time.notna()
    encounters["possible_same_time_duplicate"]=False
    encounters.loc[valid,"possible_same_time_duplicate"]=encounters.loc[valid].duplicated(["patient_id","admit_time","discharge_time"],keep=False)
    eligible,patients,strict,flow=select_cohorts(encounters)
    if not len(patients):raise ValueError("No eligible index patients; inspect source schema and cohort rules")
    flow=pd.concat([pd.DataFrame([
        {"stage":"Selected source JSON objects","n":len(records),"unit":"record objects","excluded_from_previous":0},
        {"stage":"Unique reconciled treatment codes","n":len(encounters),"unit":"encounters","excluded_from_previous":len(records)-len(encounters)},
    ]),flow],ignore_index=True)
    encounters["is_primary_index"]=encounters.encounter_id.isin(patients.encounter_id)
    encounters["is_acute_supported_index"]=encounters.encounter_id.isin(strict.encounter_id)
    encounters.to_csv(output_root/"restricted/clean_encounters.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    patients.to_csv(output_root/"restricted/index_patients.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    strict.to_csv(output_root/"restricted/acute_supported_index_patients.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    review_queue,review_n=review_artifacts(encounters,canonical,output_root,seed)
    quality=[]
    for scope,sub in [("All encounters",encounters),("Primary index patients",patients)]:
        for key in ["birth_year_conflict","sex_conflict","negative_length_of_stay","acute_followup_conflict","death_field_disagreement","bmi_disagreement","bp_order_conflict","possible_same_time_duplicate","height_weight_swap_candidate","spo2_fraction_converted"]:
            quality.append({"scope":scope,"issue":key.replace("_"," "),"flagged_n":int(sub[key].sum()),"total_n":len(sub)})
        quality.append({"scope":scope,"issue":"At least one implausible vital-sign field","flagged_n":int(sub.invalid_vital_fields.ne("").sum()),"total_n":len(sub)})
        quality.append({"scope":scope,"issue":"At least one zero-valued vital-sign field set unavailable","flagged_n":int(sub.zero_valued_vital_fields.ne("").sum()),"total_n":len(sub)})
    print("[4/7] Summarising denominators and exploratory contrasts",flush=True)
    tests=comparisons(patients,seed=seed,bootstrap=bootstrap)
    t1long,t1=descriptive_table(patients,BASELINE,"sex",["Male","Female","Unknown"])
    t2long,t2=descriptive_table(patients,CLINICAL,"stroke_type",STROKE_TYPES)
    t3long,t3=descriptive_table(patients,OUTCOMES,"stroke_type",STROKE_TYPES)
    historylong,history_table=descriptive_table(patients,BASELINE,"prior_stroke_group",PRIOR_GROUPS)
    age_subset=patients.loc[patients.age_original_supported>=18]
    agelong,age_table=descriptive_table(age_subset,BASELINE,"verified_age_group",["18-49","50-64","65-79","80+"])
    sensitivity_rows=[]
    for label,sub in [("Primary stroke-coded inpatient cohort",patients),("Acute-wording sensitivity cohort",strict),("Original-supported adult age subset",age_subset),
                      ("Stroke-specific negative history comparator",patients.loc[patients.prior_stroke_explicit_negative])]:
        sensitivity_rows.append({"cohort":label,"patients_n":len(sub),"female_n":int((sub.sex=="Female").sum()),
                                 "original_supported_age_n":int(sub.age_original_supported.notna().sum()),
                                 "prior_stroke_documented_n":int((sub.prior_stroke_group=="Prior stroke documented").sum()),
                                 "recorded_in_hospital_deaths_n":int(sub.recorded_death.sum()),
                                 "median_length_of_stay_days":sub.length_of_stay_days.median()})
    sensitivity=pd.DataFrame(sensitivity_rows)
    diag=encounters.groupby(["primary_source","stroke_type","encounter_kind"],dropna=False).size().reset_index(name="treatment_codes_n")
    transitions=encounters.groupby(["admission_icd_prefix","discharge_icd_prefix"],dropna=False).size().reset_index(name="treatment_codes_n").sort_values("treatment_codes_n",ascending=False)
    conflict_summary=(conflicts.groupby("field").size().reset_index(name="treatment_codes_with_conflict") if len(conflicts) else pd.DataFrame(columns=["field","treatment_codes_with_conflict"]))
    per_source_patients=[]
    for b,_,_ in SOURCE_SPEC:
        sub=encounters.loc[encounters.batches.str.split(";").map(lambda x:b in x)]
        freq=sub.groupby("patient_id").encounter_id.nunique()
        per_source_patients.append({"batch":b,"patients_n":len(freq),"patients_with_2plus_codes":int((freq>=2).sum()),"minimum_codes_per_patient":int(freq.min()) if len(freq) else 0,"maximum_codes_per_patient":int(freq.max()) if len(freq) else 0})
    tables={
        "table_1_demographics_and_condition_documentation":(t1,"Sex-stratified working cohort. Continuous values are median [Q1, Q3]. Documentation uses n/all patients (%); female sex uses known sex. Unknown n is shown for all patients, with group-specific missingness in the numeric long table."),
        "table_2_clinical_measurements_and_care_documentation":(t2,"Scores and measurements have unverified timing. Labs summarize distinct reported values, not admission values. Imaging and treatment entries describe source wording; actual delivery, location and eligibility are not adjudicated."),
        "table_3_recorded_hospital_outcomes":(t3,"Length of stay is median [Q1, Q3]. Outcomes describe the index hospital only; transfer and poor-prognosis requested discharge do not establish subsequent survival."),
        "supplement_source_inventory":(inventory,"Selected JSON sources; the BN3 original/deidentified pair is counted once."),
        "supplement_source_overlap":(overlap,"Exact code intersections between deliveries; no fuzzy patient linkage."),
        "supplement_cohort_flow":(flow,"Sequential filtering with explicit units; final selection is one earliest eligible encounter per patient."),
        "supplement_demographic_conflicts":(conflict_summary,"Counts of encounters with different nonempty normalized values across source versions; differences in administrative sex encoding are normalized."),
        "supplement_missingness":(completeness(patients),"Missingness includes unavailable or invalid numeric values and unknown/conflicting condition documentation."),
        "supplement_table_1_by_reported_history":(history_table,"Descriptive history strata only. Broad healthy statements do not establish first-ever stroke and are not controls in condition comparisons."),
        "supplement_table_1_by_supported_adult_age":(age_table,"Selected subset with original-supported age >=18; not representative of all patients."),
        "supplement_exploratory_comparisons":(tests,"Unadjusted sex and stroke-code contrasts. Stroke-history sensitivity uses stroke-specific negatives only. Groups with fewer than 20 assessable patients are not tested for condition contrasts. BH correction is within contrast and family."),
        "supplement_cohort_sensitivities":(sensitivity,"Changes in working definitions and demographic support; not estimates of clinical diagnostic accuracy."),
        "supplement_all_encounter_composition":(diag,"Reconciled treatment-code composition, including TIA, sequelae and nonstroke records."),
        "supplement_admission_discharge_code_transitions":(transitions,"Administrative diagnosis transitions across all encounters; not a validated stroke-mimic classification."),
        "supplement_repeat_attendance_selection":(pd.DataFrame(per_source_patients),"Repeat attendance within each selected delivery; not a hospital-wide readmission rate."),
        "supplement_data_quality_flags":(pd.DataFrame(quality),"Quality flags are retained for review; a flag is not automatically an erroneous patient record."),
    }
    for name,(table,caption) in tables.items():export_table(table,output_root/"tables",name,caption,paper=name.startswith("table_"))
    for name,table in [("table_1_numeric_long",t1long),("table_2_numeric_long",t2long),("table_3_numeric_long",t3long),("reported_history_numeric_long",historylong),("supported_age_numeric_long",agelong)]:
        table.to_csv(output_root/"tables"/f"{name}.csv",index=False)
    data_dictionary(encounters).to_csv(output_root/"tables/data_dictionary.csv",index=False)
    summary={
        "schema_version":__version__,"raw_record_objects":len(records),"selected_json_files":len(source_manifest),
        "unique_treatment_codes":len(encounters),"unique_patients_all_encounters":encounters.patient_id.nunique(),
        "source_objects_beyond_one_per_treatment_code":len(records)-len(encounters),
        "cross_batch_duplicate_treatment_codes":int(encounters.batches.str.contains(";").sum()),
        "quarantined_encounters":int(encounters.quarantined.sum()),"invalid_identifier_objects":len(invalid),
        "eligible_inpatient_encounters":len(eligible),"index_patients":len(patients),"acute_supported_patients":len(strict),
        "index_age_original_supported":int(patients.age_original_supported.notna().sum()),
        "index_birth_year_conflict":int(patients.birth_year_conflict.sum()),
        "index_original_supported_under18":int((patients.age_original_supported<18).sum()),
        "index_stroke_specific_negative_history":int(patients.prior_stroke_explicit_negative.sum()),
        "index_recorded_deaths":int(patients.recorded_death.sum()),"manual_review_encounters":len(review_queue),"clinical_review_sample_n":review_n,
        "index_sex_counts":patients.sex.value_counts().to_dict(),"index_stroke_type_counts":patients.stroke_type.value_counts().to_dict(),
        "index_prior_stroke_counts":patients.prior_stroke_group.value_counts().to_dict(),
        "index_disposition_counts":patients.disposition.value_counts().to_dict(),
        "index_condition_documentation_counts":{k:int(patients[f"documented_{k}"].sum()) for k in CONDITIONS},
        "index_median_length_of_stay_days":patients.length_of_stay_days.median(),
        "index_iqr_length_of_stay_days":patients.length_of_stay_days.quantile([.25,.75]).to_list(),
        "birth_year_status_all_encounters":encounters.birth_year_status.value_counts().to_dict(),
        "bn3_shadow_copy_audit":shadow,
    }
    print("[5/7] Rendering English tables and paper figures",flush=True)
    catalog=make_figures(encounters,patients,strict,flow,inventory,overlap,tests,output_root)
    write_json(output_root/"figure_catalog.json",catalog)
    make_report(output_root,summary,catalog,tables)
    (output_root/"insights_vi.txt").write_text(vietnamese_insights(summary,patients,tests),encoding="utf-8")
    write_json(output_root/"analysis_protocol.json",{"methods":[{"topic":t,"description":b} for t,b in METHODS],"seed":seed,"bootstrap_replicates":bootstrap,"excel_used":False,"external_services_used":False})
    print("[6/7] Checking invariants and verifying source checksums",flush=True)
    unchanged=all(hashlib.sha256((source_root/x["relative_path"]).read_bytes()).hexdigest()==x["sha256"] for x in source_manifest)
    checks={
        "raw_sources_unchanged":unchanged,
        "encounter_ids_unique":not encounters.encounter_id.duplicated().any(),
        "one_primary_index_per_patient":not patients.patient_id.duplicated().any(),
        "one_strict_index_per_patient":not strict.patient_id.duplicated().any(),
        "strict_patients_subset_of_primary":set(strict.patient_id)<=set(patients.patient_id),
        "index_ids_subset_of_encounters":set(patients.encounter_id)<=set(encounters.encounter_id),
        "no_quarantined_index":not patients.quarantined.any(),
        "only_explicit_inpatients_in_primary":bool((patients.encounter_kind=="Inpatient").all()),
        "only_primary_stroke_codes_in_primary":bool(patients.stroke_type.isin(STROKE_TYPES).all()),
        "no_routine_followup_in_primary":not patients.followup_wording.any(),
        "no_negative_length_of_stay_exported":bool((patients.length_of_stay_days.dropna()>=0).all()),
        "condition_state_accounting":all(patients[f"status_{k}"].isin(["Documented","Reported absent","Unknown","Conflicting"]).all() for k in CONDITIONS),
        "table_denominators_valid":all(((table.unknown_n>=0)&(table.unknown_n<=table.group_n)&(table.available_n+table.unknown_n==table.group_n)).all() for table in [t1long,t2long,t3long]),
        "comparison_intervals_ordered":bool((tests.dropna(subset=["ci_low","ci_high"]).ci_low<=tests.dropna(subset=["ci_low","ci_high"]).ci_high).all()),
        "figure_files_exist":all((output_root/f[x]).is_file() for f in catalog for x in ["png","pdf","svg"]),
        "no_direct_administrative_identifier_columns":not bool(set(encounters.columns)&{"patientCode","treatmentCode","patientDob","phone","patientAddress","cccdNumber","patientRelativeName"}),
    }
    write_json(output_root/"validation.json",{"passed":all(checks.values()),"checks":checks})
    if not all(checks.values()):raise AssertionError({k:v for k,v in checks.items() if not v})
    summary["figures_n"]=len(catalog)
    summary["paper_tables_n"]=3
    summary["validation_passed"]=True
    write_json(output_root/"summary.json",summary)
    versions={name:importlib.metadata.version(name) for name in ["numpy","pandas","scipy","matplotlib"]}
    code_paths=sorted(Path(__file__).parent.glob("*.py"))
    entrypoint=Path(__file__).resolve().parents[2]/"tools/analyze_bachmai_dataset.py"
    if entrypoint.exists():code_paths.append(entrypoint)
    manifest={"analysis_version":__version__,"generated_at_utc":datetime.now(timezone.utc).isoformat(),"python":platform.python_version(),"packages":versions,"seed":seed,"bootstrap_replicates":bootstrap,"source_root":str(source_root),"output_root":str(output_root),"source_checksums":"audit/source_file_manifest.json","code_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths},"runtime_seconds":round(time.monotonic()-started,3)}
    write_json(output_root/"run_manifest.json",manifest)
    print(f"[7/7] Complete: {len(patients):,} index patients; {len(catalog)} figures; source checksums unchanged",flush=True)
    return summary
