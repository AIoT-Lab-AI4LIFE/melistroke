create schema source;
create schema clinical;
create schema extraction;
create schema review;
create table source.batches(id text primary key, fingerprint text, metadata jsonb, imported_at timestamptz default now());
create table source.files(id text primary key,batch text,sha text,payload bytea);
create table source.import_issues(id text primary key,reason text,created_at timestamptz default now());
create table clinical.patients(id text primary key,code text unique not null,pending boolean default false,version integer default 1,created_at timestamptz default now());
create table clinical.encounters(
 id text primary key,pid text not null references clinical.patients,code text unique not null,batches text[] not null default '{}',
 admitted text,kind text,age numeric,sex text,department text,source_hash text,latest_run text,
 priority integer default 0,reason text,flags text[] default '{}',groups int[] default '{}',
 stats jsonb default '{}',total int default 0,done int default 0,unclear int default 0,na int default 0,
 unique(pid,id));
create index by_patient on clinical.encounters(pid,admitted);
create index by_priority on clinical.encounters(priority desc,admitted desc,id);
create table source.source_records(id text primary key,eid text references clinical.encounters,batch text not null,
 file_id text references source.files,pos int,sha text,body jsonb,blocked boolean default false,unique(file_id,pos));
create index raw_encounter on source.source_records(eid);
create table extraction.runs(id text primary key,metadata jsonb,created_at timestamptz default now());
create table clinical.records(
 id text primary key, pid text not null references clinical.patients,eid text not null,kind text not null,
 title text not null, fields jsonb not null, seq int not null,manual boolean default false,void boolean default false,
 foreign key(pid,eid) references clinical.encounters(pid,id),unique(pid,id));
create index by_visit on clinical.records(eid,seq);
create index by_event on clinical.records(pid,kind) where kind in ('stroke_episodes','encounter_episodes','follow_ups');
create table clinical.block_coverage(eid text references clinical.encounters,block int,capture_status text,primary key(eid,block));
create table extraction.proposals(run_id text references extraction.runs,record_id text references clinical.records,fields jsonb,primary key(run_id,record_id));
create table extraction.evidence(id text primary key,run_id text,eid text,segment_id text,field text,section text,quote text,source_ids text[]);
create index evidence_eid on extraction.evidence(eid,run_id);
create table extraction.proposal_evidence(run_id text,eid text,variable text,evidence_id text references extraction.evidence,method text,assertion text);
create index claims_for_chart on extraction.proposal_evidence(eid,run_id);
create table review.users(id text primary key,username text unique not null,display text not null,secret text not null,active boolean default true);
create table review.sessions(hash text primary key,doctor text references review.users,expires timestamptz);
create table review.rounds(id text primary key,pid text references clinical.patients,eid text references clinical.encounters,
 scope jsonb not null,third_reader text references review.users,state text default 'reading',created_at timestamptz default now());
create unique index one_round on review.rounds(pid) where state!='closed';
create table review.assignments(id text primary key,pid text references clinical.patients,doctor text references review.users,mode text default 'assisted',
 round_id text references review.rounds,state text default 'open',created_at timestamptz default now(),closed_at timestamptz);
create unique index one_assignee on review.assignments(pid) where mode='assisted' and state='open';
create index by_doctor on review.assignments(doctor,state);
create table review.drafts(aid text references review.assignments,rid text references clinical.records,field_key text,body jsonb,modified timestamptz default now(),primary key(aid,rid,field_key));
create table review.decisions(id bigint generated always as identity primary key,aid text references review.assignments,
 doctor text references review.users,rid text references clinical.records,field_key text,action text,previous jsonb,value jsonb,
 reason text,origin text,details jsonb,version int,run_id text,form_version text,supersedes bigint references review.decisions,
 reviewed_at timestamptz default now());
create index decisions_record on review.decisions(rid,field_key,id);
create table review.decision_evidence(decision_id bigint references review.decisions,source_id text references source.source_records,evidence_id text references extraction.evidence);
create table review.current_values(rid text references clinical.records,field_key text,decision_id bigint references review.decisions,
 state text,value jsonb,primary key(rid,field_key));
create table review.flags(id text primary key,rid text references clinical.records,field_key text,reason text,run_id text,opened timestamptz default now(),closed timestamptz);
create index open_flags on review.flags(rid) where closed is null;
create table review.audit_events(id bigint generated always as identity primary key,doctor text,event text,target text,at timestamptz default now());
create table review.requests(doctor text,request_id text,signature text,result jsonb,primary key(doctor,request_id));
create table clinical.encounter_demographics(record_id text primary key references clinical.records,recorded_sex text, age_at_encounter_years numeric, age_precision text, ethnicity_code text, residence_province_code text, occupation_code text, insurance_category text, recorded_time text, available_time text);
create table clinical.visit_details(record_id text primary key references clinical.records,encounter_type text, admit_time text, discharge_time text, chief_complaint text, department_code text, out_department text, recorded_time text, available_time text);
create table clinical.care_locations(record_id text primary key references clinical.records,department_code text, start_time text, end_time text, recorded_time text, available_time text);
create table clinical.stroke_assessments(record_id text primary key references clinical.records,acute_stroke_status text, stroke_subtype text, prior_stroke_status text, prior_stroke_count numeric, previous_stroke_date text, relationship_to_previous_episode text, event_phase text, symptom_onset_time text, last_known_well_time text, symptom_discovery_time text, first_medical_contact_time text, present_on_arrival text, recorded_time text, available_time text);
create table clinical.diagnoses(record_id text primary key references clinical.records,code text, display text, stage text, rank text, recorded_time text, available_time text);
create table clinical.stroke_episodes(record_id text primary key references clinical.records,event_class text, stroke_subtype text, verification_status text, etiology_classification text, etiology_category text, symptom_onset_time text, onset_lower text, onset_upper text, last_known_well_time text, symptom_discovery_time text, first_medical_contact_time text, relationship_to_previous_episode text, previous_stroke_episode_id text, recorded_time text, available_time text);
create table clinical.encounter_episodes(record_id text primary key references clinical.records,stroke_episode_id text, event_phase text, present_on_arrival text, recorded_time text, available_time text);
create table clinical.condition_assessments(record_id text primary key references clinical.records,condition_code text, subject text, assertion_status text, diagnosis_timing text, onset_time text, assessment_time text, treatment_status text, recorded_time text, available_time text);
create table clinical.lifestyle_assessments(record_id text primary key references clinical.records,assessment_name text, status_or_response text, quantity numeric, unit text, reference_period text, recorded_time text, available_time text);
create table clinical.vital_measurements(record_id text primary key references clinical.records,name text, value numeric, unit text, measurement_time text, measurement_context text, observation_group_id text, value_origin text, recorded_time text, available_time text);
create table clinical.neurological_assessments(record_id text primary key references clinical.records,instrument text, total_score numeric, timepoint text, assessment_time text, components text, stroke_episode_id text, recorded_time text, available_time text);
create table clinical.symptom_assessments(record_id text primary key references clinical.records,symptom_code text, assertion_status text, side text, onset_time text, timepoint text, recorded_time text, available_time text);
create table clinical.lab_results(record_id text primary key references clinical.records,analyte_name text, specimen_id text, local_code text, value_numeric numeric, value_text text, comparator text, unit text, reference_range text, specimen_collected_time text, result_status text, recorded_time text, available_time text);
create table clinical.imaging_studies(record_id text primary key references clinical.records,modality text, report_id text, acquisition_time text, impression_text text, recorded_time text, available_time text);
create table clinical.imaging_findings(record_id text primary key references clinical.records,report_id text, name text, value_text text, value_numeric numeric, unit text, recorded_time text, available_time text);
create table clinical.cardiac_investigations(record_id text primary key references clinical.records,exam_type text, performed_status text, start_time text, end_time text, rhythm_interpretation text, af_detected text, atrial_flutter_detected text, report_id text, recorded_time text, available_time text);
create table clinical.medications(record_id text primary key references clinical.records,active_ingredient text, order_id text, dose text, dose_unit text, route text, medication_context text, status text, recorded_time text, available_time text);
create table clinical.medication_administrations(record_id text primary key references clinical.records,active_ingredient text, order_id text, dose text, dose_unit text, route text, administration_time text, recorded_time text, available_time text);
create table clinical.procedures(record_id text primary key references clinical.records,procedure_name text, status text, performing_facility_id text, start_time text, end_time text, nonperformance_reason text, recorded_time text, available_time text);
create table clinical.reperfusion_assessments(record_id text primary key references clinical.records,procedure_name text, status text, eligibility text, nonperformance_reason text, performing_facility_id text, needle_time text, puncture_time text, reperfusion_result text, recorded_time text, available_time text);
create table clinical.clinical_notes(record_id text primary key references clinical.records,note_type text, text text, clinical_time text, authored_time text, signed_time text, recorded_time text, available_time text);
create table clinical.encounter_outcomes(record_id text primary key references clinical.records,disposition text, treatment_result text, recorded_time text, available_time text);
create table clinical.transfers(record_id text primary key references clinical.records,direction text, status text, from_facility_id text, to_facility_id text, transfer_time text, reason text, recorded_time text, available_time text);
create table clinical.vital_status_assessments(record_id text primary key references clinical.records,vital_status text, death_time text, last_verified_alive_time text, recorded_time text, available_time text);
create table clinical.observation_contexts(record_id text primary key references clinical.records,outside_facility_events_covered text, method text, period_start_time text, period_end_time text, recorded_time text, available_time text);
create table clinical.follow_ups(record_id text primary key references clinical.records,method text, contact_status text, period_start_time text, period_end_time text, stroke_during_period text, vital_status_at_assessment text, stroke_episode_id text, recorded_time text, available_time text);
create table clinical.questionnaire_responses(record_id text primary key references clinical.records,instrument_name text, instrument_version text, assessment_time text, reference_period text, item_responses text, recorded_time text, available_time text);
