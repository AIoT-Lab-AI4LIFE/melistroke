"""Denominator-aware clinical tables and prespecified exploratory contrasts."""
from __future__ import annotations

import math
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

from ..clinical import CONDITIONS, LABS
from ..statistics import wilson, difference_ci, categorical_test, fdr_bh
from .rules import GROUPS, SYMPTOMS, EXTRA_DOMAINS
from .timeline import recurrence_estimates

BASELINE=[("age","Age (years)","continuous"),("sex","Female sex","female"),
          ("bmi","Recorded/calculated BMI (kg/m2)","continuous")]
BASELINE += [("status_"+k,label+" documented","condition") for k,(label,_,_) in CONDITIONS.items()]
BASELINE += [("smoking","Current/unspecified tobacco use documented","habit"),("alcohol","Alcohol use documented","habit")]
CLINICAL=[("stroke_type",s,"category") for s in ["Ischemic stroke","Intracerebral hemorrhage","Subarachnoid hemorrhage","Unspecified stroke","Mixed stroke codes","Other / missing diagnosis"]]
CLINICAL += [("symptom_"+k,label,"condition") for k,(label,_) in SYMPTOMS.items()]
CLINICAL += [("nihss_admission","NIHSS explicitly at admission","ordinal"),("nihss_recorded","Other/untimed recorded NIHSS","ordinal"),
             ("gcs_admission","GCS explicitly at admission","ordinal"),("gcs_recorded","Other/untimed recorded GCS","ordinal"),
             ("mrs_premorbid","Premorbid/history mRS","ordinal"),("systolic_bp","Recorded systolic BP (mmHg)","continuous"),
             ("diastolic_bp","Recorded diastolic BP (mmHg)","continuous"),
             ("ivt","IV thrombolysis delivery documented","treatment"),("evt","Mechanical thrombectomy delivery documented","treatment")]
DISPOSITIONS=["Discharged","Discharged with follow-up appointment","Discharged with prescription",
              "Transferred to another hospital","Discharge at patient request","Requested discharge with poor prognosis",
              "Recorded in-hospital death","Left without permission","Other / unknown"]
OUTCOMES=[("length_of_stay_days","Recorded hospital length of stay (days)","ordinal"),("mrs_discharge","Explicit discharge mRS","ordinal")]
OUTCOMES += [("disposition",s,"category") for s in DISPOSITIONS]


def pct(value):
    return f"{value:.2f}" if 0<value<.1 else f"{value:.1f}"


def co_documentation(frame):
    rows=[];n=len(frame)
    for a,b in combinations(CONDITIONS,2):
        sa=frame['status_'+a];sb=frame['status_'+b]
        both=int((sa.eq('Documented')&sb.eq('Documented')).sum())
        unknown=int((sa.isin(['Unknown','Conflicting'])|sb.isin(['Unknown','Conflicting'])).sum())
        rows.append({'Condition pair':CONDITIONS[a][0]+' + '+CONDITIONS[b][0],'Both documented n':both,
                     'Cohort N':n,'Documented proportion (%)':both/n*100 if n else math.nan,
                     'Incomplete component documentation n':unknown,
                     'Interpretation':'Co-documentation only; missing components do not establish no disease'})
    return pd.DataFrame(rows).sort_values('Both documented n',ascending=False,kind='stable').reset_index(drop=True)


def summarize(frame,key,label,kind):
    if kind=="treatment" and key in ("ivt","evt"):
        frame=frame.loc[frame.stroke_type.eq("Ischemic stroke")]
    n=len(frame);s=frame[key] if key in frame else pd.Series(index=frame.index,dtype=object)
    result={"variable":key,"label":label,"kind":kind,"group_n":n,"available_n":0,"unknown_n":n,"positive_n":None,"denominator_n":0,"percent":None,"ci_low":None,"ci_high":None,"median":None,"q1":None,"q3":None,"display":"Not available"}
    if kind in ("continuous","ordinal"):
        vals=pd.to_numeric(s,errors="coerce").dropna()
        result.update(available_n=len(vals),unknown_n=n-len(vals),denominator_n=len(vals))
        if len(vals):
            q=vals.quantile([.25,.5,.75]);result.update(median=float(q.loc[.5]),q1=float(q.loc[.25]),q3=float(q.loc[.75]))
            if kind=="continuous" and key in ("age","bmi"):
                sd=vals.std(ddof=1)
                result["display"]=f"{vals.mean():.1f} ({sd:.1f}); n={len(vals):,}" if len(vals)>1 else f"{vals.iloc[0]:.1f}; n=1"
            else:result["display"]=f"{q.loc[.5]:.1f} [{q.loc[.25]:.1f}, {q.loc[.75]:.1f}]; n={len(vals):,}"
    else:
        if kind=="female":
            available=s.isin(["Male","Female"]);positive=s.eq("Female");den=int(available.sum())
        elif kind=="condition":
            available=s.isin(["Documented","Reported absent"]);positive=s.eq("Documented");den=n
        elif kind=="habit":
            available=s.isin(["Use documented","Former use documented","Non-use reported"]);positive=s.eq("Use documented");den=n
        elif kind=="treatment":
            available=s.isin(["Performed / prescribed documented","Not performed explicitly"]);positive=s.eq("Performed / prescribed documented");den=n
        else:
            available=s.notna()&~s.isin(["Unknown","Other / unknown"]);positive=s.eq(label);den=n
        pos=int(positive.sum());known=int(available.sum());lo,hi=wilson(pos,den)
        result.update(available_n=known,unknown_n=n-known,positive_n=pos,denominator_n=den,
                      percent=pos/den*100 if den else None,ci_low=lo*100 if den else None,ci_high=hi*100 if den else None,
                      display=f"{pos:,}/{den:,} ({pct(pos/den*100)}%)" if den else "Not available")
    return result


def describe(frame,measures,group=None,groups=None):
    selections=[("All patients",frame)]
    if group:
        selections += [(str(g),frame.loc[frame[group].eq(g)]) for g in groups or sorted(frame[group].dropna().unique())]
    rows=[]
    wide={"Characteristic":[m[1] for m in measures]}
    for g,sub in selections:
        values=[]
        for key,label,kind in measures:
            r=summarize(sub,key,label,kind);r["group"]=g;rows.append(r);values.append(r["display"])
        wide[f"{g} (N={len(sub):,})"]=values
    wide["Unknown n (all)"]=[r["unknown_n"] for r in rows[:len(measures)]]
    return pd.DataFrame(wide),pd.DataFrame(rows)


def compare(index,seed=20261104,bootstrap=500):
    """Documentation contrasts are explicitly not clinical disease prevalence."""
    rng=np.random.default_rng(seed);rows=[]
    selections=[("First-ever vs recurrent",index.loc[index.recurrence_group.eq(GROUPS[0])],index.loc[index.recurrence_group.eq(GROUPS[1])]),
                ("Female vs male",index.loc[index.sex.eq("Female")],index.loc[index.sex.eq("Male")])]
    for contrast,a,b in selections:
        for k,(label,_,_) in CONDITIONS.items():
            for known_only in (False,True):
                aa=a.loc[a["status_"+k].isin(["Documented","Reported absent"])] if known_only else a
                bb=b.loc[b["status_"+k].isin(["Documented","Reported absent"])] if known_only else b
                x=int(aa["status_"+k].eq("Documented").sum());y=int(bb["status_"+k].eq("Documented").sum())
                effect,lo,hi,p=math.nan,math.nan,math.nan,math.nan;method="Not tested: fewer than 20 patients in a group"
                if min(len(aa),len(bb))>=20:
                    effect,lo,hi=difference_ci(x,len(aa),y,len(bb));p,method=categorical_test(x,len(aa),y,len(bb))
                rows.append({"contrast":contrast,"variable":k,"label":label,"family":"Explicitly assessed subset" if known_only else "Documentation rate",
                             "n_1":len(aa),"n_0":len(bb),"positive_1":x,"positive_0":y,"effect_type":"Percentage-point difference",
                             "effect":effect*100,"ci_low":lo*100,"ci_high":hi*100,"p_value":p,"method":method,
                             "interpretation":"Unadjusted; documentation and assessed-subset selection can differ; not causal"})
        for key,label in [("age","Age"),("length_of_stay_days","Hospital length of stay"),("nihss_admission","Explicit admission NIHSS")]:
            x=pd.to_numeric(a[key],errors="coerce").dropna().to_numpy();y=pd.to_numeric(b[key],errors="coerce").dropna().to_numpy()
            effect=lo=hi=p=math.nan;method="Not tested: fewer than 20 observations in a group"
            if min(len(x),len(y))>=20:
                if key=="age":
                    effect=float(x.mean()-y.mean());p=float(stats.ttest_ind(x,y,equal_var=False).pvalue)
                    vx=x.var(ddof=1)/len(x);vy=y.var(ddof=1)/len(y);se=math.sqrt(vx+vy)
                    if se:
                        dof=(vx+vy)**2/(vx*vx/(len(x)-1)+vy*vy/(len(y)-1));d=stats.t.ppf(.975,dof)*se;lo,hi=effect-d,effect+d
                    else:lo=hi=effect
                    method="Welch t-test"
                else:
                    effect=float(np.median(x)-np.median(y));p=float(stats.mannwhitneyu(x,y,alternative="two-sided").pvalue)
                    boot=[np.median(rng.choice(x,len(x),replace=True))-np.median(rng.choice(y,len(y),replace=True)) for _ in range(bootstrap)]
                    lo,hi=np.quantile(boot,[.025,.975]);method="Mann-Whitney distribution test; patient bootstrap median difference CI"
            rows.append({"contrast":contrast,"variable":key,"label":label,"family":"Continuous / ordinal",
                         "n_1":len(x),"n_0":len(y),"effect_type":"Mean difference" if key=="age" else "Median difference",
                         "effect":effect,"ci_low":lo,"ci_high":hi,"p_value":p,"method":method,"interpretation":"Unadjusted exploratory comparison"})
    result=pd.DataFrame(rows);result["q_value_bh"]=np.nan
    for _,loc in result.groupby(["contrast","family"]).groups.items():result.loc[loc,"q_value_bh"]=fdr_bh(result.loc[loc,"p_value"])
    return result


def longitudinal_table(index,long,contacts):
    rows=[];est=recurrence_estimates(index);n=len(index)
    def proportion(section,label,count,den,note):
        lo,hi=wilson(count,den)
        rows.append({"Section":section,"Measure":label,"Result":f"{count:,}/{den:,} ({pct(100*count/den)}%)" if den else "Not estimable",
                     "95% CI":f"{lo*100:.1f} to {hi*100:.1f}%" if den else "Not estimable","Interpretation":note})
    def interval(section,label,series,note):
        vals=pd.to_numeric(series,errors="coerce").dropna()
        display=f"{vals.median():.1f} [{vals.quantile(.25):.1f}, {vals.quantile(.75):.1f}]; n={len(vals):,}" if len(vals) else "No pairs with sufficient exact dates"
        rows.append({"Section":section,"Measure":label,"Result":display,"95% CI":"Not applicable","Interpretation":note})
    for label,key in [("First-ever, explicit documentation","first_ever_n"),("Recurrent, rule-supported","recurrent_n"),("Undetermined recurrence status","undetermined_n")]:
        proportion("A. Index stroke status",label,est[key],n,"At the first captured supported acute inpatient episode; not lifetime incidence")
    proportion("A. Index stroke status","Recurrent among classifiable index episodes",est["recurrent_n"],est["classified_n"],"Conditional on being classifiable; unknown cases excluded only from this denominator")
    rows.append({"Section":"A. Index stroke status","Measure":"Sensitivity bounds for unknown status","Result":f"{100*est['unknown_status_lower_bound']:.1f}% to {100*est['unknown_status_upper_bound']:.1f}%" if n else "Not estimable","95% CI":"These are NOT confidence limits","Interpretation":"All unknowns first-ever versus all unknowns recurrent; assumes classified labels are correct"})
    interval("A. Index stroke status","Previous-to-index stroke onset interval (days)",long.previous_to_index_onset_days,"Only explicit day-precision dates of distinct events; conditional distribution")
    proportion("B. Events after index","Patients with a strictly supported distinct subsequent stroke",int(long.subsequent_distinct_stroke_n.gt(0).sum()),n,"Observed capture only; requires distinct exact onset plus explicit recurrence; physician adjudication pending")
    proportion("B. Events after index","Patients with unresolved later stroke-related contacts",int(long.subsequent_uncertain_stroke_contacts_n.gt(0).sum()),n,"Candidates, not confirmed new strokes; may include continuation or copied histories")
    interval("B. Events after index","Time to first observed distinct recurrent stroke (days)",long.days_to_first_observed_recurrent_stroke,"Onset-to-onset, not discharge-to-readmission; no survival analysis")
    discharged=index.loc[~index.recorded_death & index.discharge_time.notna()]
    valid=long.loc[long.patient_id.isin(discharged.patient_id)]
    proportion("C. Hospital contacts","Next observed inpatient contact after discharge",int(valid.next_inpatient_contact_days.notna().sum()),len(discharged),"Recorded nonoverlapping contact; planned status, outside-hospital events and complete follow-up unknown")
    interval("C. Hospital contacts","Discharge-to-next inpatient contact interval (days)",valid.next_inpatient_contact_days,"Among observed returns; not a population readmission risk")
    if len(contacts):
        for cat,count in contacts.category.value_counts().items():proportion("C. Hospital contacts","Next contact: "+cat,int(count),len(contacts),"Composition of observed returns only")
    return pd.DataFrame(rows)


def build(index,all_stroke,history_only,broad,long,contacts):
    tables={};longs=[]
    for name,measures in [("table_1_baseline_and_risk_factors",BASELINE),("table_2_presentation_and_management",CLINICAL),("table_3_in_hospital_outcomes",OUTCOMES)]:
        wide,data=describe(index,measures,"recurrence_group",GROUPS);data["table"]=name;longs.append(data);tables[name]=wide
    profiles=[]
    for axis,groups in [("sex",["Male","Female","Unknown"]),("age_group",["<50","50-64","65-79","80+","Unknown"])]:
        for group in groups:
            sub=index.loc[index[axis].eq(group)]
            for key,label,kind in BASELINE[3:]:
                r=summarize(sub,key,label,kind)
                profiles.append({"Stratification":axis.replace("_"," ").title(),"Group":group,"Group N":len(sub),"Characteristic":label,"Documented n (%)":r["display"],"Unknown n":r["unknown_n"]})
    tables["table_4_risk_profiles_by_sex_and_age"]=pd.DataFrame(profiles)
    tables["table_5_recurrence_and_subsequent_contacts"]=longitudinal_table(index,long,contacts)
    tables["supplement_1_history_only_patients"],_=describe(history_only,BASELINE+[
        ("mrs_recorded","Other/untimed recorded mRS","ordinal"),("mrs_premorbid","History/premorbid mRS","ordinal"),
        ("rehabilitation","Rehabilitation delivery documented","treatment")])
    missing=pd.concat(longs,ignore_index=True)
    tables["supplement_2_availability"]=missing[["table","variable","label","group","group_n","available_n","unknown_n","denominator_n"]]
    sens=[]
    for label,sub in [("Supported acute inpatient index",index),("Broad stroke-coded inpatient index",broad),("Ever-stroke patient cohort",all_stroke),("History without captured supported acute admission",history_only)]:
        est=recurrence_estimates(sub)
        sens.append({"Cohort":label,"Patients":len(sub),"Explicit first-ever":est["first_ever_n"],"Rule-supported recurrent":est["recurrent_n"],"Undetermined":est["undetermined_n"],"Not applicable at selected encounter":int(sub.recurrence_group.eq("Not applicable").sum()),"Age available":int(sub.age.notna().sum()),"Recorded inpatient deaths":int(sub.recorded_death.sum())})
    tables["supplement_3_cohort_sensitivity"]=pd.DataFrame(sens)
    labs=[("lab_"+k,label+f" ({unit}); untimed distinct-value median","ordinal") for k,spec in LABS.items() for label,unit in [(spec.label,spec.unit)]]
    tables["supplement_4_recorded_laboratory_values"],_=describe(index,labs)
    care=[(k,label,"treatment") for k,label in [("rehabilitation","Rehabilitation delivery documented"),("antiplatelet","Antiplatelet prescription documented"),("anticoagulant","Anticoagulant prescription documented"),("statin","Statin prescription documented")]]
    tables["supplement_5_rehabilitation_and_secondary_prevention"],_=describe(index,care)
    tables["supplement_8_questionnaire_related_clinical_documentation"],_=describe(index,[("domain_"+k,label,"condition") for k,(label,_) in EXTRA_DOMAINS.items()])
    tables['supplement_9_condition_co_documentation']=co_documentation(index)
    return tables,missing
