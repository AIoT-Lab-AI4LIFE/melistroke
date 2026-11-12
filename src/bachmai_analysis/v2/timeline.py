"""Patient-level cohorts and conservative observed longitudinal endpoints."""
from __future__ import annotations

import math
import pandas as pd

from .rules import GROUPS


def cohorts(encounters):
    frame = encounters.copy()
    for k in ("admit_time","discharge_time"):
        frame[k]=pd.to_datetime(frame[k],errors="coerce")
    valid=frame.loc[~frame.quarantined].sort_values(["admit_time","encounter_id"],na_position="last",kind="stable")
    # Physician source confirmation establishes EVER-stroke membership, not
    # the timing/status of individual encounters or a previous stroke at index.
    frame["source_ever_stroke_confirmation"]=frame.batches.map(lambda s:bool(set(s.split(";"))&{"BN1","BN2","BN3"}))
    valid["source_ever_stroke_confirmation"]=frame.set_index("encounter_id").loc[valid.encounter_id,"source_ever_stroke_confirmation"].to_numpy()
    known=valid.source_ever_stroke_confirmation | valid.prior_stroke_status.eq("Documented") | valid.acute_status.eq("Acute stroke supported") | valid.stroke_sequela_code | valid.stroke_code | valid.secondary_stroke_code
    patient_ids=set(valid.loc[known,"patient_id"])
    all_stroke=valid.loc[valid.patient_id.isin(patient_ids)].drop_duplicates("patient_id",keep="first").copy()
    primary=valid.loc[valid.acute_status.eq("Acute stroke supported") & valid.encounter_kind.eq("Inpatient") & valid.admit_time.notna()]
    index=primary.drop_duplicates("patient_id",keep="first").copy()
    broad=valid.loc[valid.stroke_code & valid.encounter_kind.eq("Inpatient") & valid.admit_time.notna() & ~valid.followup_wording].drop_duplicates("patient_id",keep="first").copy()
    history_only=all_stroke.loc[~all_stroke.patient_id.isin(index.patient_id)].copy()
    return frame,all_stroke,index,history_only,broad


def longitudinal(encounters,index):
    """No elapsed-time cutoff establishes a recurrent stroke.

    Confirmed event here means rule-supported, never clinically adjudicated.
    A later acute-coded visit alone is an unresolved candidate, not an event.
    """
    patient_rows, contacts, episodes = [], [], []
    indexed=index.set_index("patient_id",drop=False)
    for pid,sub in encounters.groupby("patient_id",sort=True):
        if pid not in indexed.index: continue
        baseline=indexed.loc[pid]
        sub=sub.loc[~sub.quarantined & sub.admit_time.notna()].sort_values(["admit_time","encounter_id"],kind="stable")
        later=sub.loc[(sub.admit_time>=baseline.admit_time)&sub.encounter_id.ne(baseline.encounter_id)]
        previous=baseline
        distinct=0; candidates=0; first_interval=math.nan; next_contact=None; continuation_n=0
        # The index itself is one observed supported episode, not lifetime first.
        episodes.append({"patient_id":pid,"encounter_id":baseline.encounter_id,"episode_number":1,
                         "onset_date":baseline.onset_date,"admit_time":baseline.admit_time,"support":"Index supported acute admission"})
        for _,r in later.iterrows():
            same_onset=bool(pd.notna(r.onset_date) and pd.notna(previous.onset_date) and r.onset_date==previous.onset_date)
            overlap=bool(pd.notna(previous.discharge_time) and r.admit_time<=previous.discharge_time)
            new_dated=bool(pd.notna(r.onset_date) and pd.notna(previous.onset_date) and r.onset_date>previous.onset_date)
            # A new day alone is insufficient; demand explicit actual recurrence
            # plus distinct dated onset and acute support, excluding copied events.
            confirmed=bool(r.acute_status=="Acute stroke supported" and r.explicit_recurrent and new_dated and not same_onset)
            if same_onset or (overlap and not confirmed):
                continuation_n+=1
                continue
            gap=(r.admit_time-baseline.discharge_time).total_seconds()/86400 if pd.notna(baseline.discharge_time) else math.nan
            if r.encounter_kind=="Inpatient" and math.isfinite(gap) and gap>=0 and next_contact is None and not baseline.recorded_death:
                next_contact={"patient_id":pid,"index_encounter_id":baseline.encounter_id,"next_encounter_id":r.encounter_id,
                              "days_after_discharge":gap,"category":r.acute_status,"distinct_recurrent_stroke_supported":confirmed,
                              "interpretation":"Next observed nonoverlapping inpatient contact; planned status and complete ascertainment unknown"}
                contacts.append(next_contact)
            if confirmed:
                distinct+=1
                days=(pd.Timestamp(r.onset_date)-pd.Timestamp(previous.onset_date)).days
                if not math.isfinite(first_interval):first_interval=days
                episodes.append({"patient_id":pid,"encounter_id":r.encounter_id,"episode_number":distinct+1,
                                 "onset_date":r.onset_date,"admit_time":r.admit_time,
                                 "support":"Explicit recurrent acute stroke with distinct exact onset","days_since_previous_onset":days})
                previous=r
            elif r.acute_status in ("Acute stroke supported","Stroke-coded; timing unclear","Suspected / conflicting"):
                candidates+=1
        prior_interval=math.nan
        if baseline.previous_stroke_date_precision=="day" and pd.notna(baseline.onset_date):
            prior_interval=(pd.Timestamp(baseline.onset_date)-pd.Timestamp(baseline.previous_stroke_date)).days
            if prior_interval<=0:prior_interval=math.nan
        patient_rows.append({"patient_id":pid,"encounter_id":baseline.encounter_id,
                             "subsequent_distinct_stroke_n":distinct,"subsequent_uncertain_stroke_contacts_n":candidates,
                             "continuation_or_overlap_contacts_n":continuation_n,
                             "days_to_first_observed_recurrent_stroke":first_interval,
                             "previous_to_index_onset_days":prior_interval,
                             "next_inpatient_contact_days":next_contact["days_after_discharge"] if next_contact else math.nan})
    columns=["patient_id","encounter_id","subsequent_distinct_stroke_n","subsequent_uncertain_stroke_contacts_n",
             "continuation_or_overlap_contacts_n","days_to_first_observed_recurrent_stroke","previous_to_index_onset_days","next_inpatient_contact_days"]
    return pd.DataFrame(patient_rows,columns=columns),pd.DataFrame(contacts),pd.DataFrame(episodes)


def recurrence_estimates(index):
    n=len(index)
    counts=index.recurrence_group.value_counts()
    f,r,u=[int(counts.get(k,0)) for k in GROUPS]
    return {"n":n,"first_ever_n":f,"recurrent_n":r,"undetermined_n":u,
            "classified_n":f+r,"recurrent_fraction_classified":r/(f+r) if f+r else None,
            "unknown_status_lower_bound":r/n if n else None,
            "unknown_status_upper_bound":(r+u)/n if n else None}
