"""Clinical-first English report; paper exports and Vietnamese interpretation."""
from __future__ import annotations

import html
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..clinical import CONDITIONS
from ..reporting import save_figure, COLORS
from ..statistics import wilson
from .rules import GROUPS
from .tables import co_documentation

TITLES={
    "table_1_baseline_and_risk_factors":"Table 1. Baseline characteristics and vascular risk factors",
    "table_2_presentation_and_management":"Table 2. Stroke presentation, severity, and management",
    "table_3_in_hospital_outcomes":"Table 3. In-hospital outcomes",
    "table_4_risk_profiles_by_sex_and_age":"Table 4. Vascular risk factor profiles by sex and age",
    "table_5_recurrence_and_subsequent_contacts":"Table 5. Documented recurrence and subsequent hospital contacts",
}
CAPTIONS={
    "table_1_baseline_and_risk_factors":"One supported acute inpatient index per patient. Age and BMI: mean (SD), with available n. Diagnoses/habits: documented n/all patients (%); missing documentation is not absence. Female sex uses known sex. All groups remain descriptive and unadjudicated.",
    "table_2_presentation_and_management":"Ordinal scores: median [Q1, Q3], available n. Untimed scores are shown separately and never promoted to admission/discharge. Treatment denominator is the ischemic-stroke subgroup; documentation does not establish eligibility, treatment location, or comparative effectiveness.",
    "table_3_in_hospital_outcomes":"Length of stay: median [Q1, Q3]. Disposition describes this hospital only. Transfer or poor-prognosis discharge does not establish later survival. Only explicitly timed discharge mRS is summarized.",
    "table_4_risk_profiles_by_sex_and_age":"Documentation proportions over each subgroup, with unknown n. Age and sex groups overlap as separate stratifications. These are hospital-sample profiles, not population stroke risks.",
    "table_5_recurrence_and_subsequent_contacts":"Index recurrence status, subsequent distinct stroke, and post-discharge hospital contacts are different estimands. Observation is incomplete. Exact-date intervals are conditional on available dates; no Kaplan-Meier, population recurrence risk, or 30/90-day survival is inferred.",
}


def table_html(frame):
    return '<div class="scroll">'+frame.to_html(index=False,border=0,escape=True,na_rep="Not available",float_format=lambda x:f"{x:.3g}")+"</div>"


def profile_panels(frame):
    panels=[]
    for axis,sub in frame.groupby("Stratification",sort=False):
        sub=sub.copy()
        sub["Documented n (%)"]=sub.apply(lambda r:str(r["Documented n (%)"])+f"; unknown={int(r['Unknown n'])}",axis=1)
        order=list(dict.fromkeys(sub["Group"]))
        labels={g:f"{g} (N={int(sub.loc[sub.Group.eq(g),'Group N'].iloc[0]):,})" for g in order}
        data=sub.pivot(index="Characteristic",columns="Group",values="Documented n (%)").reindex(columns=order)
        data=data.reindex(list(dict.fromkeys(sub.Characteristic))).rename(columns=labels).reset_index()
        panels.append((axis,data))
    return panels


def paper_table(frame,out,name,caption):
    """Size each row by its wrapped text; avoid clipped multiline table cells."""
    frame.to_csv(out/f"{name}.csv",index=False)
    (out/f"{name}.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>'+html.escape(name)+'</title><h1>'+html.escape(name.replace('_',' '))+'</h1><p>'+html.escape(caption)+'</p>'+table_html(frame))
    (out/f"{name}.tex").write_text(frame.to_latex(index=False,escape=True,caption=caption,label="tab:"+name))
    for page,start in enumerate(range(0,len(frame),12),1):
        part=frame.iloc[start:start+12].fillna("");cols=len(part.columns)
        widths=[44 if j==0 else 32 if cols<=5 else 24 for j in range(cols)]
        cells=[["\n".join(textwrap.wrap(str(v),width=widths[j])) for j,v in enumerate(row)] for row in part.itertuples(index=False,name=None)]
        headers=["\n".join(textwrap.wrap(str(v),width=widths[j])) for j,v in enumerate(part.columns)]
        units=[max(len(c.splitlines()) for c in headers)*.16+.22]+[max(len(c.splitlines()) or 1 for c in row)*.16+.22 for row in cells]
        height=max(4,sum(units)+2);width=max(12,min(24,3+2.7*(cols-1)))
        fig=plt.figure(figsize=(width,height));ax=fig.add_axes([.02,.19,.96,.70]);ax.axis("off")
        weights=[1.6]+[1]*(cols-1)
        tab=ax.table(cellText=cells,colLabels=headers,cellLoc="left",bbox=[0,0,1,1],colWidths=np.array(weights)/sum(weights))
        tab.auto_set_font_size(False);tab.set_fontsize(8.5)
        for (i,j),cell in tab.get_celld().items():
            cell.set_height(units[i]/sum(units));cell.set_edgecolor("#d2dce5");cell.set_linewidth(.5)
            if i==0:cell.set_facecolor("#173e54");cell.set_text_props(color="white",weight="bold")
            elif i%2==0:cell.set_facecolor("#eff4f7")
        fig.suptitle(name.replace("_"," ").title()+f" — page {page}",x=.02,ha="left",fontsize=13,weight="bold")
        fig.text(.02,.025,textwrap.fill(caption,160),fontsize=8,va="bottom")
        for ext in ("png","pdf"):fig.savefig(out/f"{name}_page_{page}.{ext}",dpi=300,bbox_inches="tight")
        plt.close(fig)


def figures(index,long,flow,out):
    catalog=[];directory=out/"figures"
    def finish(fig,name,caption):
        fig.tight_layout(rect=(0,.07,1,.97));save_figure(fig,directory,name,caption,catalog)
    fig,ax=plt.subplots(figsize=(12,6.5));ax.axis("off");ax.set_title("Formation of the stroke analysis cohorts",loc="left",weight="bold")
    for i,r in flow.iterrows():
        y=.92-i*.12
        ax.text(.02,y,textwrap.fill(r["Stage"],65),transform=ax.transAxes,va="center",bbox=dict(boxstyle="round,pad=.5",fc="#edf3f7",ec="none"))
        ax.text(.79,y,f"{int(r['N']):,} {r['Unit']}",transform=ax.transAxes,va="center",weight="bold")
    finish(fig,"figure_1_cohort_flow","Deidentified JSON only. Deliveries overlap. Acute support and recurrence labels are automated abstractions, not physician adjudication. The ever-stroke cohort also uses physician confirmation of BN1-BN3 source membership.")
    fig,ax=plt.subplots(figsize=(11,6))
    groups=["Female","Male"]
    for j,g in enumerate(groups):
        sub=index.loc[index.sex.eq(g)]
        if not len(sub):continue
        for i,(k,(_,_,_)) in enumerate(CONDITIONS.items()):
            c=int(sub["status_"+k].eq("Documented").sum());lo,hi=wilson(c,len(sub));p=c/len(sub)*100
            ax.errorbar(p,i+(j-(len(groups)-1)/2)*.18,xerr=[[p-lo*100],[hi*100-p]],fmt="o",capsize=2,color=COLORS[j],label=f"{g} (N={len(sub):,})" if i==0 else None)
    ax.set_yticks(range(len(CONDITIONS)),[v[0] for v in CONDITIONS.values()]);ax.invert_yaxis();ax.set_xlabel("Documented proportion of sex group (%; Wilson 95% CI)");ax.legend(frameon=False,fontsize=8,loc="lower right");ax.set_title("Vascular risk factor documentation by sex",loc="left",weight="bold")
    finish(fig,"figure_2_risk_profiles","Unknown documentation remains in the group denominator; these are documentation rates, not complete disease prevalence. Confidence intervals do not include misclassification or selection bias.")
    fig,ax=plt.subplots(figsize=(10,5.5));vals=[];labels=[]
    for g in ["Ischemic stroke","Intracerebral hemorrhage","Subarachnoid hemorrhage"]:
        x=index.loc[index.stroke_type.eq(g),"length_of_stay_days"].dropna()
        if len(x):vals.append(x.to_numpy());labels.append(f"{g}\nn={len(x):,}")
    if vals:
        bp=ax.boxplot(vals,tick_labels=labels,showfliers=False,patch_artist=True)
        for box,color in zip(bp["boxes"],COLORS):box.set_facecolor(color);box.set_alpha(.6)
    else:ax.text(.5,.5,"No valid length-of-stay values",ha="center",transform=ax.transAxes)
    ax.set_ylabel("Recorded hospital stay (days)");ax.set_title("Hospital length of stay by stroke type",loc="left",weight="bold")
    finish(fig,"figure_3_length_of_stay","One index admission per patient. Boxplots omit extreme points for readability; all valid observations are retained in numeric tables. Unknown recurrence status is not interpreted as first-ever.")
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,key,title,xlabel in [(axes[0],"previous_to_index_onset_days","Previous-to-index stroke interval","Days between documented stroke onsets"),(axes[1],"next_inpatient_contact_days","Next observed inpatient contact","Days from index discharge")]:
        values=long[key].dropna()
        if len(values)>=5:ax.hist(values,bins=min(25,max(4,int(np.sqrt(len(values))))),color=COLORS[0],edgecolor="white")
        elif len(values):ax.text(.5,.5,f"Only {len(values)} eligible pairs\nIndividual summaries are in Table 5",ha="center",va="center",transform=ax.transAxes)
        else:ax.text(.5,.5,"No eligible exact-date pairs",ha="center",va="center",transform=ax.transAxes)
        ax.set_title(f"{title}\nAvailable n={len(values):,}",loc="left");ax.set_xlabel(xlabel);ax.set_ylabel("Patients")
    finish(fig,"figure_4_observed_intervals","Different time origins and selected denominators. Distributions condition on documented events/returns and available dates. Absence of a later record does not establish event-free follow-up.")
    return catalog


METHODS=[
    ("Research design","Retrospective descriptive hospital-record study; no AI prediction model. Five clinical tables address baseline risk, clinical presentation/management, inpatient outcomes, age/sex profiles and recorded longitudinal events."),
    ("Sources","Only the four *-deid JSON directories are read. Excel and original/reidentifiable BN3 JSON are not used, even for demographic arbitration. Raw files are hashed and verified unchanged. Exact treatment codes define reconciled encounters; exact patient codes define linkage. Preservation of pseudonym linkage and relative dates remains a data-provider assumption requiring confirmation."),
    ("Sampling and generalizability","Deliveries are overlapping extracts, not independent recruitment waves or a guaranteed consecutive hospital registry. BN3 contains repeated-attendance enrichment in the supplied records; its extraction criterion must be confirmed with the provider. Source-specific repeat-attendance counts are in audit/source_sampling.csv. Never require future return to enter the index denominator. Results describe the supplied hospital sample, not population stroke incidence or complete recurrence/readmission risk."),
    ("Reconciliation","Distinct narrative versions and field-level evidence are preserved. Copied text is not independent corroboration. Material conflicts in identifiers, timestamps, primary discharge code or encounter type quarantine records. Conflicting nonempty measurements are withheld. Exact patient-code linkage is not probabilistic identity resolution."),
    ("Cohorts and index","Ever-stroke membership uses physician confirmation for BN1-BN3 plus chart evidence in BN4. This source-level confirmation never labels individual encounters acute or recurrent. The main cohort requires an explicitly inpatient encounter, valid admission time and rule-supported acute stroke evidence, selecting the earliest supported admission per patient. Broad primary-stroke-coded inpatients form a sensitivity cohort. History-only patients are retained separately."),
    ("Clinical extraction","Rules scan all preserved personal clinical fields, separating family history, explicit negation, uncertainty, history, current events, prevention and follow-up. Missing text and generic healthy statements never establish absence. Diagnoses describe documentation, not causal vascular risk or complete disease ascertainment. Recurrence/first-ever labels are rule-supported, unadjudicated abstractions."),
    ("Time and scores","Only explicitly timed NIHSS/GCS/mRS enter timed rows. Other/untimed scores are separate, never reconstructed from symptoms. Premorbid mRS is not discharge mRS. Age uses consistent deidentified birth year or explicit narrative age; discordant sources are unavailable. BMI conflicts and implausible vitals are withheld. Labs require readable units; shortened ambiguous units are excluded. Untimed reported lab summaries are not admission labs."),
    ("Timeliness coverage","The baseline does not report onset-to-door or treatment-window hours from calendar dates alone. Wake-up/discovery time, last-known-well time, symptom onset and procedure time require separate validation before a delay analysis. Explicit calendar onset dates are retained for the limited interval analyses; no exact hours are invented from vague or date-only histories."),
    ("Longitudinal endpoints","No fixed 28-day or other gap defines recurrence. Strict subsequent events require acute support, explicit actual recurrence and a different explicit full onset date. Overlapping encounters and matching onset dates are treated as continuation candidates unless a separate event is explicitly supported. Later acute/stroke-coded contacts without adequate distinct-event evidence remain unresolved candidates. Historical-onset intervals and discharge-to-next-inpatient-contact intervals are separate conditional distributions. No population recurrence/readmission risk, 30/90-day mortality, censoring assumption, or Kaplan-Meier estimate is made."),
    ("Statistics","Age/BMI: mean (SD) when available; ordinal/LOS: median [Q1,Q3]. Documented conditions/habits/treatments use cohort/group denominators with unknowns separately shown; sex uses known sex. Wilson 95% intervals describe selected-sample proportions. Prespecified first-ever/recurrent and female/male contrasts use Welch t-tests, Mann-Whitney distribution tests and chi-square/Fisher tests as appropriate. Minimum group n=20 for inferential contrasts. Newcombe proportion-difference and patient-bootstrap median-difference intervals are reported. BH adjustment is within contrast/family. Explicitly assessed subsets are sensitivity analyses, not a remedy for selective documentation. Sparse deaths are not used for multivariable outcome modeling."),
    ("Missingness and robustness","No imputation of clinical history, recurrence, scales, outcomes or absent records. Each table has available/unknown denominators; variable-by-group accounting is exported. Unknown-status bounds are sensitivity bounds, not confidence intervals. Results are compared with broad coded-cohort and history-only descriptions. Physician validation, including a random sample of apparently negative/accepted cases, remains required before publication."),
    ("Selective LLM extension","The baseline performs zero model calls. Only unresolved fields with relevant textual signals enter an optional local-Qwen task list. The model selects immutable evidence IDs; Python retrieves source text. Complete cached outputs are schema/evidence checked, fills never overwrite resolved rule values, and contradictions remain review items. Added facts remain explicitly unadjudicated. An enriched report uses a different directory and exports paired changes; incomplete enrichment is labeled partial."),
    ("Questionnaire coverage","The David Sibbritt questionnaire motivates vascular/lifestyle factors, function and healthcare contacts. Recorded BMI, smoking/alcohol, timed mRS and rehabilitation documentation are analyzed where present. No EQ-5D, CES-D, fatigue, hardiness, physical-activity MET or 12-month all-provider utilization score is inferred without the required responses and observation structure."),
]


def narratives(index,long,comparisons):
    n=len(index)
    def prop(c):return f"{int(c):,}/{n:,} ({100*c/n:.1f}%)" if n else "Not available"
    age=index.age.dropna();los=index.length_of_stay_days.dropna()
    groups=index.recurrence_group.value_counts();first=int(groups.get(GROUPS[0],0));recur=int(groups.get(GROUPS[1],0));unknown=int(groups.get(GROUPS[2],0))
    sex_known=int(index.sex.isin(['Female','Male']).sum());female=int(index.sex.eq('Female').sum())
    female_display=f"{female:,}/{sex_known:,} ({100*female/sex_known:.1f}%)" if sex_known else "not available"
    t1=f"The supported acute inpatient cohort contains {n:,} patients. Recorded female sex accounts for {female_display} among patients with known sex. Age is available for {len(age):,} patients"
    if len(age):t1+=f", with mean {age.mean():.1f} years (SD {age.std():.1f})"
    t1+=f". Recurrence is documented in {prop(recur)}; {unknown:,} patients remain unclassified. Explicit first-ever documentation is available for {first:,} patients."
    if first<20:t1+=" The first-ever comparator is too small for the prespecified inferential contrasts; missing history is not used to enlarge it."
    kinds="; ".join(f"{k}: {int(v):,} ({100*v/n:.1f}%)" for k,v in index.stroke_type.value_counts().items())
    t2=f"Stroke-type composition: {kinds}. Admission-timed NIHSS is available for {int(index.nihss_admission.notna().sum()):,} patients; other/untimed NIHSS for {int(index.nihss_recorded.notna().sum()):,}. These score groups are kept separate."
    ischemic=index.loc[index.stroke_type.eq("Ischemic stroke")]
    if len(ischemic):t2+=f" Among {len(ischemic):,} ischemic-stroke patients, IV thrombolysis delivery is documented in {int(ischemic.ivt.eq('Performed / prescribed documented').sum()):,} and thrombectomy in {int(ischemic.evt.eq('Performed / prescribed documented').sum()):,}; these are recorded delivery counts, not eligibility-adjusted treatment rates."
    t3=f"Recorded in-hospital death occurs in {prop(index.recorded_death.sum())}; transfer to another hospital in {prop(index.disposition.eq('Transferred to another hospital').sum())}. Post-transfer and post-discharge mortality cannot be determined."
    if len(los):t3+=f" Median stay is {los.median():.1f} days (IQR {los.quantile(.25):.1f}–{los.quantile(.75):.1f}; n={len(los):,})."
    t3+=f" Explicit discharge mRS is available for {int(index.mrs_discharge.notna().sum()):,} patients, limiting functional-outcome comparisons."
    effects=[]
    for var in ("hypertension","diabetes","atrial_fibrillation"):
        sub=comparisons.loc[comparisons.contrast.eq("Female vs male") & comparisons.family.eq("Documentation rate") & comparisons.variable.eq(var)]
        if len(sub) and pd.notna(sub.iloc[0].effect):
            r=sub.iloc[0];effects.append(f"{r.label}: female minus male {r.effect:+.1f} percentage points (95% CI {r.ci_low:+.1f} to {r.ci_high:+.1f})")
    t4=("; ".join(effects)+". " if effects else "")+"These are unadjusted differences in documentation. Age composition, selection and variable-specific missingness can explain differences; no causal or population-risk interpretation is made."
    pairs=co_documentation(index)
    if len(pairs):
        top=pairs.iloc[0];t4+=f" The most frequently co-documented pair is {top['Condition pair']} ({int(top['Both documented n']):,}/{n:,}); incomplete component documentation is shown in the appendix."
    t5=f"After the index admission, {int(long.subsequent_distinct_stroke_n.gt(0).sum()):,} patients meet the strict documented-distinct-recurrence rule; {int(long.subsequent_uncertain_stroke_contacts_n.gt(0).sum()):,} have unresolved later stroke-related contacts. The latter are candidates, not confirmed new strokes."
    ret=long.next_inpatient_contact_days.dropna()
    if len(ret):t5+=f" A subsequent nonoverlapping inpatient contact is recorded for {len(ret):,} patients, at a median of {ret.median():.1f} days after discharge (IQR {ret.quantile(.25):.1f}–{ret.quantile(.75):.1f}), conditional on returning in the collected records."
    t5+=f" Only {int(long.previous_to_index_onset_days.notna().sum()):,} previous-to-index pairs have sufficient exact dates. Neither these intervals nor the high recurrence proportion in the selectively classifiable subgroup estimate population recurrence risk."
    return dict(zip(TITLES,[t1,t2,t3,t4,t5]))


def render(out,summary,tables,catalog,comparisons,mode,comparison=None):
    styles="""body{font:15px/1.6 system-ui,sans-serif;max-width:1450px;margin:35px auto;padding:0 25px;color:#203347;background:#f8fafc}h1,h2{color:#143a50}section{background:white;padding:22px;margin:24px 0;border:1px solid #dde5eb;border-radius:10px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:12px}td,th{padding:9px;border-bottom:1px solid #dbe4eb;text-align:left;vertical-align:top}th{background:#eef4f7}figure{margin:20px 0}img{max-width:100%;height:auto}.note{padding:14px;background:#fff5da;border-left:4px solid #c79832}.cards{display:flex;gap:15px;flex-wrap:wrap}.card{background:#e9f1f5;padding:18px;min-width:180px;border-radius:8px}.card b{display:block;font-size:26px}.caption{font-size:12px;color:#52687b}a{color:#176890}pre{white-space:pre-wrap}nav a{margin-right:16px}"""
    header='<!doctype html><html lang="en"><meta charset="utf-8"><title>Bach Mai stroke dataset analysis</title><style>'+styles+'</style>'
    n=summary["index_patients"];recur=summary["index_recurrence"]
    cards=[("Supported acute inpatient patients",f"{n:,}"),("Documented recurrent at index",f"{recur['recurrent_n']:,}"),("Undetermined index status",f"{recur['undetermined_n']:,}"),("Median recorded stay",f"{summary['median_los_days']:.1f} days" if summary['median_los_days'] is not None else "Unavailable")]
    body=f"<h1>Bach Mai stroke clinic dataset</h1><p>Clinical characteristics, vascular risk factors, inpatient outcomes and recorded subsequent events.</p><p><strong>{html.escape(mode)}</strong> · Deidentified JSON only · Clinical adjudication pending</p>"
    body+='<nav>'+''.join(f'<a href="#{k}">Table {i}</a>' for i,k in enumerate(TITLES,1))+'<a href="methods.html">Methods</a><a href="appendix.html">Appendix</a><a href="how_to_run.html">Run / enrich</a><a href="insights_vi.txt">Vietnamese interpretation</a></nav>'
    body+='<div class="cards">'+''.join(f'<div class="card"><b>{v}</b>{label}</div>' for label,v in cards)+'</div>'
    body+='<p class="note">These are documented-data abstractions. First-ever status is never inferred from missing history. Later records are incompletely captured; observed returns are not population recurrence/readmission risks.</p>'
    if mode!="Rules-only baseline":
        body+=f'<p class="note">Selective enrichment: {summary["llm_complete_tasks"]:,}/{summary["llm_tasks"]:,} requested tasks have complete matching cache outputs. {summary["llm_encounters_changed"]:,} encounters have mechanically accepted additions; these have not been physician-adjudicated. The rules-only report is preserved.</p>'
        remaining=summary["llm_tasks"]-summary["llm_complete_tasks"]
        if remaining:
            body+=f'<p class="note">For {remaining:,} tasks without a complete matching LLM result, the original rule-derived values and unknowns are retained. These encounters are not excluded because extraction failed. Completion of an LLM request does not establish clinical accuracy.</p>'
    figure_by={f["name"]:f for f in catalog}
    def fig(name):
        f=figure_by[name]
        return f'<figure><img src="{f["png"]}" alt="{name}"><figcaption class="caption">{html.escape(f["caption"])} <a href="{f["pdf"]}">PDF</a> · <a href="{f["svg"]}">SVG</a></figcaption></figure>'
    body+=fig("figure_1_cohort_flow")
    for key,title in TITLES.items():
        body+=f'<section id="{key}"><h2>{title}</h2><p class="caption">{html.escape(CAPTIONS[key])}</p>'
        if key in summary.get("key_insights_en",{}):body+='<p>'+html.escape(summary['key_insights_en'][key])+'</p>'
        data=tables[key]
        if key=="table_4_risk_profiles_by_sex_and_age":
            for axis,panel in profile_panels(data):body+=f'<h3>By {html.escape(axis.lower())}</h3>'+table_html(panel)
        else:body+=table_html(data)
        body+=f'<p><a href="tables/{key}.csv">CSV</a> · <a href="tables/{key}.html">Standalone table</a></p>'
        if key=="table_1_baseline_and_risk_factors":body+=fig("figure_2_risk_profiles")
        if key=="table_3_in_hospital_outcomes":body+=fig("figure_3_length_of_stay")
        if key=="table_5_recurrence_and_subsequent_contacts":body+=fig("figure_4_observed_intervals")
        body+='</section>'
    if comparison is not None:
        body+='<section><h2>Changes relative to the rules-only baseline</h2>'+table_html(comparison)+'<p>Changed counts reflect abstraction changes, not demonstrated improvement in clinical accuracy.</p>'
        membership=summary.get("rules_vs_enriched_index_cohort")
        if membership:
            body+=f'<p>The index cohort changes from {membership["rules_index_patients"]:,} to {membership["enriched_index_patients"]:,} patients: {membership["newly_included_index_patients"]:,} newly included, {membership["no_longer_included_index_patients"]:,} no longer included, and {membership["changed_index_encounter_among_common"]:,} retained patients with a different selected index encounter. Cohort denominators and case composition therefore change; differences in summary percentages are not a comparison within one fixed patient sample. <a href="tables/rules_vs_enriched_index_cohort.csv">Cohort membership comparison CSV</a>.</p>'
        body+='</section>'
    body+='<section><h2>Further analyses and interpretation</h2><p>The appendix contains history-only patients, variable-level availability, laboratory summaries, rehabilitation/secondary-prevention documentation and prespecified exploratory comparisons. Functional, fatigue, depression and quality-of-life questionnaire scores require additional collected responses. Comparison with the reference studies concerns clinical questions and reporting structure, not equivalence of follow-up or sampling.</p><p><a href="appendix.html">Open clinical appendix</a> · <a href="methods.html">Read definitions and statistical methods</a> · <a href="audit.html">Technical audit</a> · <a href="summary.json">Machine-readable summary</a></p></section>'
    (out/"report.html").write_text(header+body+'</html>')
    appendix='<h1>Clinical appendix</h1><p><a href="report.html">Back to clinical report</a></p>'
    for key,data in tables.items():
        if key.startswith("supplement"):
            appendix+='<section><h2>'+html.escape(key.replace('_',' ').title())+'</h2>'+table_html(data)+'</section>'
    appendix+='<section><h2>Prespecified exploratory group comparisons</h2><p>Documentation contrasts are not disease prevalence comparisons. Explicitly assessed subsets may be selected. Empty/small groups are not tested.</p>'+table_html(comparisons)+'</section>'
    (out/"appendix.html").write_text(header+appendix+'</html>')
    methods='<h1>Study methods and variable definitions</h1><p><a href="report.html">Back to report</a></p>'
    for title,text in METHODS:methods+=f'<section><h2>{title}</h2><p>{html.escape(text)}</p></section>'
    methods+='<section><h2>Research references</h2><ul><li><a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC12226030/">Nutakki et al.: first-ever versus recurrent stroke</a></li><li><a href="https://doi.org/10.1177/17474930231177893">Ton et al.: sex differences in Vietnamese stroke registry</a></li><li><a href="https://pubmed.ncbi.nlm.nih.gov/19246709/">Putaala et al.: age/sex risk profiles</a></li><li><a href="https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1001885">RECORD reporting guidance</a></li></ul><p>The supplied David Sibbritt papers and Stroke questionnaire are mapped to the coverage described above.</p></section>'
    (out/"methods.html").write_text(header+methods+'</html>')
    audit='<h1>Technical audit</h1><p><a href="report.html">Back to clinical report</a></p><pre>'+html.escape(json.dumps(summary,indent=2,ensure_ascii=False))+'</pre><p>Source manifests, field conflicts and linkage are in audit/. Patient-level evidence, task inputs and clinical review material remain in restricted/. Validation checks are in validation.json.</p>'
    (out/"audit.html").write_text(header+audit+'</html>')
    commands="""# Run from the repository root, in the existing environment.
conda activate mimiciv

# Complete rules-only analysis. No serving credentials or network calls needed.
python tools/analyze_bachmai_dataset.py

# Optional selective local-Qwen sample. Full run reuses these exact cache entries.
python tools/enrich_bachmai_dataset.py --limit 12 --cache-dir results/bachmai_selective_llm_cache

# Optional full selective extraction, resumable. Limit defaults to 0 (all tasks).
mkdir -p results/bachmai_selective_llm_cache
nohup python -u tools/enrich_bachmai_dataset.py --cache-dir results/bachmai_selective_llm_cache > results/bachmai_selective_llm_cache/progress.log 2>&1 &
tail -f results/bachmai_selective_llm_cache/progress.log

# Build a separate report and paired changes after extraction finishes.
python tools/analyze_bachmai_dataset.py --llm-cache results/bachmai_selective_llm_cache --baseline-dir results/bachmai_dataset_paper_rules --output-dir results/bachmai_dataset_paper_enriched

# Check unique task completion across original and recovery attempts (no serving call).
python tools/enrich_bachmai_dataset.py --cache-dir results/bachmai_selective_llm_cache --status

# Recover failed tasks with bounded thinking and automatic direct-JSON fallback.
python tools/enrich_bachmai_dataset.py --cache-dir results/bachmai_selective_llm_cache --failed-only --retry-failed
"""
    guide='<h1>Run, resume, and compare analyses</h1><p><a href="report.html">Back to report</a></p><p>The baseline is a complete rules-only analysis. Selective LLM extraction is optional and cannot recover information absent from records. It targets only unresolved fields with textual signals. The extractor is configured for the user\'s local Qwen endpoint and reads the API key from the serving .env or BACHMAI_QWEN_API_KEY; no key is written into artifacts.</p><pre>'+html.escape(commands)+'</pre><p>Do not modify prompts, schemas, evidence segmentation or sampling configuration during a full job. Changed protocol/input hashes invalidate stale results. Use a separate cache directory for a different model or generation configuration. Failed/truncated outputs remain failed; they are not repaired. Existing failed outputs are skipped unless --retry-failed is explicit. Complete outputs are reused.</p><p>The enriched report is labeled partial if any requested task lacks a complete matching result. Mechanically accepted additions remain clinically unadjudicated. Resolved rules are preserved; contradictory claims go to the review queue. Review all key event candidates and a random sample of accepted/negative records before publication.</p><p>Relevant local artifacts: restricted/segments.jsonl.gz (original normalized evidence fragments), restricted/evidence.jsonl.gz (variable-level claims), restricted/source_linkage.csv (source lookup), restricted/clinical_review_sample.csv and clinical_review_queue.csv, and restricted/llm_tasks.jsonl. These contain chart material and belong in the research workspace, not in paper supplements.</p>'
    guide+='<p>Targeted recovery with --failed-only --retry-failed can use a larger output budget in the same cache: already-complete tasks are excluded across configurations, and failed attempts with a different budget are preserved. Run --status to count unique tasks across attempts; run_manifest.json and progress.json describe the most recent selected run only. Increasing the budget does not establish clinical accuracy or guarantee completion. Unresolved failures retain rule values and require review.</p>'
    guide+='<p>The default extraction policy reserves JSON output capacity: 8,192 thinking tokens within 12,288 output tokens, followed by at most one direct structured-JSON generation stage for technical output failures. Output budgets adapt to available context without dropping evidence. Transient HTTP failures receive bounded backoff; authentication failures stop recovery. Every requested variable must be returned exactly once, using explicit Unknown when evidence is insufficient. Missing or duplicate variables are incomplete responses, even when JSON syntax is valid. Failed attempts are archived, concurrent inference writers are blocked, and an unresolved extraction exits nonzero. Report generation requires complete extraction by default; --allow-partial-llm is an explicit exploratory override.</p><p>Serving references: <a href="https://huggingface.co/Qwen/Qwen3.5-35B-A3B">Official Qwen3.5 model card</a>; <a href="https://docs.vllm.ai/en/stable/features/reasoning_outputs/">vLLM thinking budget control</a>.</p>'
    (out/"how_to_run.html").write_text(header+guide+'</html>')


def insights(summary,index,long):
    n=len(index);est=summary["index_recurrence"]
    lines=["PHÂN TÍCH DỮ LIỆU ĐỘT QUỴ BẠCH MAI — KẾT QUẢ LÀM VIỆC",
           "Nhãn được trích xuất tự động, chưa có thẩm định lâm sàng độc lập. Không suy ra tiên phát từ việc không ghi tiền sử.",
           f"Nguồn: {summary['raw_objects']:,} object JSON đã khử định danh, gộp thành {summary['encounters']:,} mã điều trị của {summary['patients_all']:,} bệnh nhân. Không dùng Excel hoặc bản BN3 chưa khử định danh.",
           f"Tập có đột quỵ hiện tại/tiền sử được xác nhận theo nguồn và bệnh án: {summary['ever_stroke_patients']:,} bệnh nhân. Tập chính: {n:,} bệnh nhân có đợt nội trú được rule hỗ trợ là đột quỵ cấp; mỗi người một đợt chỉ số.",
           f"Tại đợt chỉ số: lần đầu có ghi rõ {est['first_ever_n']:,}; tái phát được rule hỗ trợ {est['recurrent_n']:,}; chưa xác định {est['undetermined_n']:,}."]
    if est["classified_n"]:lines.append(f"Trong {est['classified_n']:,} người phân loại được, tỷ lệ tái phát được ghi nhận là {est['recurrent_fraction_classified']*100:.1f}%. Nhóm này bị chọn lọc mạnh do bệnh án dễ ghi nhận đột quỵ cũ hơn là phủ định riêng tiền sử; không dùng số này làm tỷ lệ tái phát của toàn bộ người bệnh.")
    if n:
        lines.append(f"Nếu toàn bộ nhóm chưa rõ là lần đầu hoặc tái phát, tỷ lệ trên toàn tập chính nằm giữa {est['unknown_status_lower_bound']*100:.1f}% và {est['unknown_status_upper_bound']*100:.1f}%. Đây là khoảng nhạy cảm, không phải khoảng tin cậy.")
        for k,(label,_,_) in CONDITIONS.items():
            count=int(index["status_"+k].eq("Documented").sum());unknown=int(index["status_"+k].isin(["Unknown","Conflicting"]).sum())
            lines.append(f"{label}: có ghi nhận {count:,}/{n:,} ({count/n*100:.1f}%); chưa rõ/mâu thuẫn {unknown:,}. Đây là mức ghi nhận trong bệnh án, không phải tỷ lệ bệnh được khảo sát đầy đủ.")
        for g,count in index.stroke_type.value_counts().items():lines.append(f"Thể đột quỵ {g}: {count:,}/{n:,} ({count/n*100:.1f}%).")
        los=index.length_of_stay_days.dropna()
        if len(los):lines.append(f"Thời gian nội trú chỉ số: trung vị {los.median():.1f} ngày, IQR {los.quantile(.25):.1f}–{los.quantile(.75):.1f}, n={len(los):,}.")
        lines.append(f"Tử vong nội viện được ghi nhận: {int(index.recorded_death.sum()):,}/{n:,}. Chuyển viện: {int(index.disposition.eq('Transferred to another hospital').sum()):,}. Không suy ra tử vong sau xuất viện.")
    lines += [f"Có {int(long.subsequent_distinct_stroke_n.gt(0).sum()):,} bệnh nhân có đợt tái phát sau chỉ số đáp ứng tiêu chí rule rất chặt và {int(long.subsequent_uncertain_stroke_contacts_n.gt(0).sum()):,} bệnh nhân có lần liên hệ liên quan đột quỵ sau đó nhưng chưa đủ phân biệt đợt mới. Số strict thấp/0 không chứng minh không có tái phát.",
              f"Có {int(long.next_inpatient_contact_days.notna().sum()):,} bệnh nhân có lần nội trú tiếp theo được ghi nhận sau xuất viện, sau loại các liên hệ cùng ngày khởi phát/chồng thời gian rõ ràng. Không xem đây là nguy cơ tái nhập viện của toàn quần thể.",
              (f"LLM chọn lọc: nhập {summary['llm_complete_tasks']:,}/{summary['llm_tasks']:,} kết quả hoàn tất từ cache; {summary['llm_encounters_changed']:,} hồ sơ có giá trị bổ sung vượt qua kiểm tra cơ học, chưa được bác sĩ thẩm định. {summary['llm_tasks']-summary['llm_complete_tasks']:,} task chưa có kết quả hoàn tất giữ nguyên giá trị rule và phần chưa rõ; không loại hồ sơ vì LLM thất bại. Lượt tạo báo cáo không gọi LLM."
               if summary['analysis_mode']=='selective_llm' else f"Các task LLM chọn lọc được chuẩn bị: {summary['llm_tasks']:,}; bản rules-only không gọi LLM. Thông tin không có tín hiệu trong bệnh án vẫn để chưa rõ."),
              "Các câu hỏi còn cần bổ sung: phân loại lâm sàng độc lập của từng đợt; biến cố ở bệnh viện khác; theo dõi 30/90 ngày; các thang đo chất lượng sống, mệt mỏi, trầm cảm và hardiness theo questionnaire."]
    return "\n\n".join(lines)+"\n"
