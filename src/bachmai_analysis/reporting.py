"""English paper figures/tables, a local HTML report, and Vietnamese insights."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from .clinical import CONDITIONS, LABS, PRIOR_GROUPS
from .statistics import wilson

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
STROKE_TYPES = ["Ischemic stroke", "Intracerebral hemorrhage", "Subarachnoid hemorrhage", "Unspecified stroke"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
    "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.prop_cycle": plt.cycler(color=COLORS),
})


def wrap(value, width=25):
    return "\n".join(textwrap.wrap(str(value), width=width))


def save_figure(fig, directory: Path, name: str, caption: str, catalog: list):
    directory.mkdir(parents=True, exist_ok=True)
    fig.text(.01, .005, textwrap.fill(caption, 150), fontsize=8, color="#45515E", va="bottom")
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(directory/f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.16,
                    metadata={"Creator": "Bach Mai descriptive analysis"} if ext == "pdf" else None)
    catalog.append({"name": name, "caption": caption, "png": f"figures/{name}.png",
                    "pdf": f"figures/{name}.pdf", "svg": f"figures/{name}.svg"})
    plt.close(fig)


def export_table(frame, directory: Path, name, caption, paper=False):
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(directory/f"{name}.csv", index=False)
    styled = frame.to_html(index=False, escape=True, border=0, float_format=lambda x:f"{x:.4g}")
    (directory/f"{name}.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>'+html.escape(name)+
        '</title><style>body{font:14px Arial;margin:30px;color:#172b3a}table{border-collapse:collapse}th,td{padding:8px 12px;border-bottom:1px solid #dfe6eb;text-align:left}th{background:#edf3f7}caption{font-weight:bold;text-align:left;padding:12px}</style>'+
        f"<h1>{html.escape(name.replace('_',' '))}</h1><p>{html.escape(caption)}</p>"+styled,
        encoding="utf-8")
    if paper:
        (directory/f"{name}.tex").write_text(frame.to_latex(index=False, escape=True,
            caption=caption, label=f"tab:{name}"), encoding="utf-8")
        for page, start in enumerate(range(0,len(frame),18),1):
            part = frame.iloc[start:start+18].copy().fillna("")
            cells = [[wrap(v, 42 if j == 0 else 24) for j,v in enumerate(row)]
                     for row in part.itertuples(index=False,name=None)]
            labels = [wrap(v,20) for v in part.columns]
            width = max(12, 2.2*(len(part.columns)-1)+4.4)
            fig, ax = plt.subplots(figsize=(width, max(4, len(part)*.59+2.6)))
            ax.axis("off")
            table = ax.table(cellText=cells,colLabels=labels,loc="center",cellLoc="left",
                             colWidths=[.29]+[.71/(len(part.columns)-1)]*(len(part.columns)-1))
            table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1,2.6)
            for (i,j), cell in table.get_celld().items():
                cell.set_edgecolor("#d7e0e6");cell.set_linewidth(.5)
                if i == 0:
                    cell.set_facecolor("#12394B");cell.set_text_props(color="white",weight="bold");cell.set_height(.12)
                elif i % 2 == 0:
                    cell.set_facecolor("#F1F6F8")
            fig.suptitle(name.replace("_"," ").title()+f" — page {page}",x=.03,ha="left",fontsize=14,weight="bold")
            fig.text(.03,.025,textwrap.fill(caption,155),fontsize=8,color="#45515E")
            for ext in ["png","pdf"]:
                fig.savefig(directory/f"{name}_page_{page}.{ext}",dpi=300,bbox_inches="tight",pad_inches=.2)
            plt.close(fig)


def make_figures(encounters, patients, strict, flow, inventory, overlap, comparisons, out):
    directory, catalog = out/"figures", []
    n = len(patients)
    def finish(fig,name,caption):
        fig.tight_layout(rect=(0,.065,1,.97))
        save_figure(fig,directory,name,caption,catalog)
    # Flow is a table-shaped diagram with explicit unit changes and exclusions.
    fig, ax = plt.subplots(figsize=(12, max(6,len(flow)*.65)))
    ax.axis("off")
    ax.set_title("Formation of the working analysis cohort",loc="left",weight="bold",pad=20)
    for i,row in flow.iterrows():
        y = 1-(i+.5)/len(flow)
        color = "#12394B" if i in [0,len(flow)-1] else "#E9F1F5"
        ax.text(.02,y,wrap(row["stage"],68),transform=ax.transAxes,va="center",fontsize=10,
                bbox=dict(boxstyle="round,pad=.5",fc=color,ec="none"),color="white" if color=="#12394B" else "#172B3A")
        ax.text(.79,y,f'{int(row["n"]):,}  {row["unit"]}',transform=ax.transAxes,va="center",weight="bold")
    finish(fig,"figure_01_cohort_flow","JSON sources only. A treatment code is not necessarily a distinct stroke episode. The working cohort is not clinically adjudicated.")

    fig,axes=plt.subplots(1,2,figsize=(12,5))
    x=np.arange(len(inventory))
    axes[0].bar(x-.18,inventory.record_objects,.36,label="Record objects",color=COLORS[0])
    axes[0].bar(x+.18,inventory.distinct_treatment_codes,.36,label="Treatment codes",color=COLORS[1])
    axes[0].set_xticks(x,inventory.batch);axes[0].set_ylabel("Count");axes[0].legend(frameon=False)
    axes[0].set_title("Source inventory")
    matrix=overlap.pivot(index="batch_1",columns="batch_2",values="shared_treatment_codes").reindex(index=inventory.batch,columns=inventory.batch)
    axes[1].imshow(matrix,cmap="Blues")
    axes[1].set_xticks(x,inventory.batch);axes[1].set_yticks(x,inventory.batch)
    axes[1].set_title("Shared treatment codes")
    for i in x:
        for j in x:
            axes[1].text(j,i,f"{matrix.iloc[i,j]:,.0f}",ha="center",va="center",color="white" if matrix.iloc[i,j]>matrix.to_numpy().max()*.55 else "#172B3A")
    finish(fig,"figure_02_sources_and_overlap","The BN3 original and deidentified copies are paired for audit and counted once. Deliveries overlap and are not independent sampling waves.")

    fig,axes=plt.subplots(1,2,figsize=(13,5.5))
    diag=encounters.groupby(["primary_source","stroke_type"]).size().unstack(fill_value=0)
    order=[c for c in STROKE_TYPES+["Transient ischemic attack","Stroke sequelae","Other / missing diagnosis","Mixed stroke codes"] if c in diag]
    bottom=np.zeros(len(diag))
    for i,c in enumerate(order):
        p=diag[c]/diag.sum(axis=1)*100
        axes[0].bar(diag.index,p,bottom=bottom,label=c,color=(COLORS+["#8C98A4","#C8CFD5"])[i]);bottom+=p
    axes[0].set_ylim(0,100);axes[0].set_ylabel("Percentage of treatment codes");axes[0].set_title("Discharge diagnosis by source")
    axes[0].legend(fontsize=8,frameon=False,bbox_to_anchor=(.5,-.2),loc="upper center",ncol=2)
    kinds=encounters.groupby(["primary_source","encounter_kind"]).size().unstack(fill_value=0)
    bottom=np.zeros(len(kinds))
    for i,c in enumerate(kinds):
        p=kinds[c]/kinds.sum(axis=1)*100
        axes[1].bar(kinds.index,p,bottom=bottom,label=c,color=COLORS[i]);bottom+=p
    axes[1].set_ylim(0,100);axes[1].set_title("Encounter type by source");axes[1].legend(fontsize=8,frameon=False,bbox_to_anchor=(.5,-.2),loc="upper center",ncol=2)
    finish(fig,"figure_03_source_composition","One row per reconciled treatment code, attributed to its preferred source. Composition reflects extraction and referral patterns, not population incidence.")

    missing_vars={"Age: original supported":"age_original_supported","Recorded age: provisional":"recorded_age","Recorded BMI":"bmi","Examination NIHSS":"exam_nihss","Examination GCS":"exam_gcs","Examination mRS":"exam_mrs","Summary-note mRS":"summary_mrs","Systolic BP":"systolic_bp","Blood glucose":"lab_glucose","HbA1c":"lab_hba1c","LDL cholesterol":"lab_ldl"}
    group_list=[b for b in inventory.batch if (patients.primary_source==b).any()]
    values=np.array([[patients.loc[patients.primary_source==b,v].isna().mean()*100 for b in group_list] for v in missing_vars.values()])
    fig,ax=plt.subplots(figsize=(10,6.5))
    im=ax.imshow(values,vmin=0,vmax=100,cmap="YlOrRd",aspect="auto")
    ax.set_xticks(range(len(group_list)),[f"{b}\nN={(patients.primary_source==b).sum():,}" for b in group_list]);ax.set_yticks(range(len(missing_vars)),missing_vars)
    for i in range(len(missing_vars)):
        for j in range(len(group_list)):
            ax.text(j,i,f"{values[i,j]:.0f}%",ha="center",va="center",color="white" if values[i,j]>65 else "#172B3A")
    fig.colorbar(im,ax=ax,label="Missing / unavailable (%)")
    ax.set_title("Information gaps in index-patient records",loc="left",weight="bold")
    finish(fig,"figure_04_missingness","Primary-source attribution follows BN3 original > BN1 > BN2 > BN4. A source-specific gap can reflect selection, export design, or undocumented clinical care.")

    fig,axes=plt.subplots(1,2,figsize=(13,5.3))
    for ax,key,title in [(axes[0],"age_original_supported","Age supported by original JSON"),(axes[1],"recorded_age","All recorded ages: provisional")]:
        for sex,color in [("Male",COLORS[0]),("Female",COLORS[1])]:
            vals=patients.loc[patients.sex==sex,key].dropna()
            ax.hist(vals,bins=np.arange(0,111,5),histtype="step",linewidth=2,label=f"{sex} (n={len(vals):,})",color=color)
        ax.set_xlabel("Age from admission year minus birth year (years)");ax.set_ylabel("Patients");ax.set_title(title);ax.legend(frameon=False)
    finish(fig,"figure_05_age_and_sex","Original-supported age is available for a selected subset. Ages supported only by deidentified JSON are unverified; day/month of birth is not used.")

    fig,ax=plt.subplots(figsize=(12,5.5))
    states=["Documented","Reported absent","Unknown","Conflicting"]
    cols=[COLORS[0],"#84B6A1","#DCE3E8",COLORS[1]]
    bottom=np.zeros(len(CONDITIONS)); labels=[v[0] for v in CONDITIONS.values()]
    for state,color in zip(states,cols):
        vals=np.array([(patients[f"status_{k}"]==state).sum()/n*100 if n else 0 for k in CONDITIONS])
        ax.barh(labels,vals,left=bottom,label=state,color=color)
        for i,p in enumerate(vals):
            if p>=8:ax.text(bottom[i]+p/2,i,f"{p:.1f}%",ha="center",va="center",fontsize=9,color="white" if state in ["Documented","Conflicting"] else "#172B3A")
        bottom+=vals
    ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel("Percentage of all index patients");ax.set_title("Vascular-condition documentation",loc="left",weight="bold");ax.legend(frameon=False,ncol=4,bbox_to_anchor=(0,-.17),loc="upper left")
    finish(fig,"figure_06_condition_documentation","Affirmative personal history and/or a secondary diagnosis provides documentation. Unknown is not disease absence; broad negative history is a reported statement, not a negative diagnostic test.")

    for number,column,groups,title in [
        (7,"sex",["Male","Female"],"Condition documentation by sex"),
        (8,"verified_age_group",["18-49","50-64","65-79","80+"],"Condition documentation by original-supported adult age"),
    ]:
        fig,ax=plt.subplots(figsize=(12,6))
        positions=np.arange(len(CONDITIONS)); offset=.16 if len(groups)==2 else .12
        for gi,group in enumerate(groups):
            subset=patients.loc[patients[column]==group]
            if not len(subset):continue
            counts=np.array([int(subset[f"documented_{k}"].sum()) for k in CONDITIONS])
            p=counts/len(subset)*100
            ci=np.array([wilson(int(c),len(subset)) for c in counts])*100
            x=positions+(gi-(len(groups)-1)/2)*offset
            ax.errorbar(p,x,xerr=np.vstack([p-ci[:,0],ci[:,1]-p]),fmt="o",capsize=2,label=f"{group} (N={len(subset):,})",color=COLORS[gi])
        ax.set_yticks(positions,[x[0] for x in CONDITIONS.values()]);ax.invert_yaxis();ax.set_xlabel("Documented condition (% of all patients in group; Wilson 95% CI)");ax.set_xlim(0,100);ax.set_title(title,loc="left",weight="bold");ax.legend(frameon=False,bbox_to_anchor=(1.01,1),loc="upper left")
        finish(fig,f"figure_{number:02d}_conditions_by_{'sex' if column=='sex' else 'age'}","These are recorded-documentation rates, not adjusted disease prevalence. Group differences may reflect age, selection and missing information.")

    fig,ax=plt.subplots(figsize=(11,5))
    counts=patients.prior_stroke_group.value_counts().reindex(PRIOR_GROUPS,fill_value=0)
    bars=ax.barh([wrap(x,30) for x in counts.index],counts,color=[COLORS[0],COLORS[2],"#A6B4C0",COLORS[1]])
    for bar,c in zip(bars,counts):ax.text(bar.get_width()+max(n*.005,1),bar.get_y()+bar.get_height()/2,f"{c:,} ({c/n*100:.1f}%)" if n else "0",va="center")
    ax.set_xlim(0,max(counts.max()*1.27,1));ax.invert_yaxis();ax.set_xlabel("Index patients");ax.set_title("What the records establish about prior stroke",loc="left",weight="bold")
    finish(fig,"figure_09_prior_stroke_documentation","No prior stroke reported includes stroke-specific negatives and broad reports of no previous disease. It does not establish a clinically adjudicated first-ever stroke.")

    fig,ax=plt.subplots(figsize=(13,6))
    disposition_order=["Discharged","Discharged with follow-up appointment","Transferred to another hospital","Discharge at patient request","Requested discharge with poor prognosis","Recorded in-hospital death","Other / unknown"]
    dd=patients.copy();dd["plot_disposition"]=dd.disposition.where(dd.disposition.isin(disposition_order),"Other / unknown")
    groups=[g for g in STROKE_TYPES if (dd.stroke_type==g).any()]
    bottom=np.zeros(len(groups))
    for i,state in enumerate(disposition_order):
        vals=np.array([(dd.loc[dd.stroke_type==g,"plot_disposition"]==state).mean()*100 for g in groups])
        ax.barh([wrap(g,23) for g in groups],vals,left=bottom,label=state,color=(COLORS+["#ABB7C1"])[i]);bottom+=vals
    ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel("Index patients within stroke-code category (%)");ax.set_title("Recorded disposition at the index hospital",loc="left",weight="bold");ax.legend(frameon=False,fontsize=9,bbox_to_anchor=(1.01,1),loc="upper left")
    finish(fig,"figure_10_disposition","Hospital death is the recorded outcome at Bach Mai only. Transfer and discharge with poor prognosis do not establish subsequent survival or death.")

    fig,ax=plt.subplots(figsize=(11,5.5))
    groups=[g for g in STROKE_TYPES if patients.loc[patients.stroke_type==g,"length_of_stay_days"].notna().any()]
    values=[patients.loc[patients.stroke_type==g,"length_of_stay_days"].dropna().to_numpy() for g in groups]
    if values:
        box=ax.boxplot(values,orientation="horizontal",tick_labels=[wrap(g,25)+f"\n(n={len(v):,})" for g,v in zip(groups,values)],patch_artist=True,showfliers=False)
        for patch,color in zip(box["boxes"],COLORS):patch.set_facecolor(color);patch.set_alpha(.7)
    ax.invert_yaxis();ax.set_xlabel("Length of stay at Bach Mai (days)");ax.set_title("Recorded length of stay by stroke-code category",loc="left",weight="bold")
    finish(fig,"figure_11_length_of_stay","Boxes show median and interquartile range; whiskers use 1.5 x IQR. Outliers are hidden in this figure and retained in numeric summaries.")

    selected=["glucose","creatinine","hba1c","ldl","hemoglobin","platelets"]
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for ax,key in zip(axes.flat,selected):
        v=patients[f"lab_{key}"].dropna()
        ax.hist(v,bins=min(35,max(5,int(math.sqrt(len(v))))),color=COLORS[0],alpha=.85)
        ax.set_title(f"{LABS[key].label} (n={len(v):,})");ax.set_xlabel(LABS[key].unit);ax.set_ylabel("Patients")
    finish(fig,"figure_12_reported_laboratory_values","Each patient contributes the median of distinct parsed, unit-bearing values in the index investigation field. Measurement times are not verified; these are not admission laboratory values.")

    fig,axes=plt.subplots(1,2,figsize=(13,5.5))
    c=patients.documented_condition_count.value_counts().reindex(range(7),fill_value=0)
    axes[0].bar(c.index,c.values,color=COLORS[0]);axes[0].set_xticks(range(7));axes[0].set_xlabel("Number of documented conditions (out of six)");axes[0].set_ylabel("Index patients");axes[0].set_title("Documented condition count")
    x=patients[[f"documented_{k}" for k in CONDITIONS]].to_numpy(dtype=np.int64)
    co=x.T@x
    axes[1].imshow(co,cmap="Blues")
    short=["HTN","DM","Lipids","AF","CAD","HF"]
    axes[1].set_xticks(range(6),short);axes[1].set_yticks(range(6),short);axes[1].set_title("Patients with co-documented conditions")
    for i in range(6):
        for j in range(6):axes[1].text(j,i,f"{co[i,j]:,}",ha="center",va="center",color="white" if co[i,j]>co.max()*.55 else "#172B3A",fontsize=8)
    finish(fig,"figure_13_condition_co_documentation","Zero documented conditions does not mean no conditions. HTN: hypertension; DM: diabetes; AF: atrial fibrillation; CAD: coronary artery disease; HF: heart failure.")

    fig,axes=plt.subplots(1,2,figsize=(14,6),sharey=True)
    for ax,contrast in zip(axes,["Sex","Stroke-code category"]):
        data=comparisons.loc[(comparisons.contrast==contrast)&(comparisons.family=="Condition documentation")]
        for i,(_,r) in enumerate(data.iterrows()):
            if pd.notna(r.effect):
                ax.errorbar(r.effect,i,xerr=[[max(0,r.effect-r.ci_low)],[max(0,r.ci_high-r.effect)]],fmt="o",color=COLORS[0],capsize=3)
        ax.axvline(0,color="#8999A5",linestyle="--",linewidth=1)
        ax.set_yticks(range(len(data)),data.label);ax.set_title(contrast,loc="left",weight="bold");ax.set_xlabel("Difference in documentation (percentage points; 95% CI)")
        if len(data):
            r=data.iloc[0];ax.set_title(contrast+"\n"+f"{r.group_1} minus {r.group_0}",loc="left",fontsize=10,weight="bold")
    axes[0].invert_yaxis()
    finish(fig,"figure_14_exploratory_group_differences","Unadjusted documentation contrasts; Newcombe-Wilson intervals. No causal interpretation. Numeric tables include BH-adjusted exploratory p-values and explicit-history sensitivities.")
    return catalog


METHODS = [
    ("Sources and scope", "Only JSON files are analysed. Excel reports are not used as ground truth. BN3 original JSON is selected when available, with the deidentified pair audited but excluded from double counting. No AI training dataset, prediction label, external API or language model is used."),
    ("Reconciliation", "Objects and lists are flattened; treatment codes define encounter records. Patient IDs are linked by exact patient code only. Original BN3 > BN1 > BN2 > BN4 is the structured-field priority. The longest nonempty narrative version is selected per field without joining narratives from different encounters. Material conflicts in patient, timestamps, primary ICD or encounter type quarantine the encounter. Potential same-patient/same-time duplicates with different treatment codes are flagged, not silently merged."),
    ("Working primary cohort", "Reconciled, nonquarantined, explicitly inpatient records with discharge primary ICD I60, I61, I63 or I64, a valid admission time, and no explicit follow-up wording at the beginning of the admission reason/process are eligible. One earliest eligible encounter per patient is selected. All recorded ages are retained because birth-year verification is incomplete. This is a stroke-coded inpatient cohort, not a clinically adjudicated acute-stroke or age-verified adult cohort."),
    ("Acute-support sensitivity", "A separate index-patient cohort additionally requires acute infarct/hemorrhage wording in the current pathological-process field, or onset wording together with focal deficit wording. This text screen is not clinical adjudication and does not certify a distinct new stroke episode. TIA, sequelae, outpatients, unknown encounter types and nonstroke discharge diagnoses are kept in the encounter audit and excluded from the primary cohort."),
    ("Age", "Age is admission calendar year minus recorded birth year, not exact age. A consistent birth year in original BN3 JSON is preferred across that patient's records. Conflicting original birth years yield unavailable age; otherwise deidentified-only ages are provisional and conflicting deidentified birth years yield unavailable age. Primary age comparisons and age-stratified plots use the original-supported subset; the all-recorded-age plot is explicitly provisional. This subset is subject to BN3's repeat-attendance selection."),
    ("Condition documentation", "Personal pathological history is parsed with mention-level negation and uncertainty; family history is not used as the patient's condition. Secondary ICD diagnoses provide encounter-level documentation, not proof of pre-existing disease. Reported absence, unknown information and contradictory evidence remain distinct. Broad reports of no previous disease are reported statements. Unknown is never imputed as absent. Condition charts show documentation over all patients; explicit-history sensitivity tables exclude broad healthy statements."),
    ("Stroke history", "A prior stroke requires affirmative old-stroke, sequela, sufficiently old date/duration, or repeated-stroke wording. Recent or undated stroke mentions can describe the current episode and are retained as timing unclear. No prior stroke reported includes a stroke-specific negative or a broad statement of no previous disease. It does not establish first-ever stroke. Broad healthy statements are not controls in condition comparisons: that would make comorbidity contrasts circular. A separate sensitivity requires stroke-specific negatives only and is not tested if fewer than 20 patients in either group are assessable. The main comparisons use sex and stroke-code category."),
    ("Measurements", "Physiologically implausible values are set unavailable with flags; blood-pressure order is checked. SpO2 fractions in (0,1] are converted to percentages before range validation; zero-valued vital fields are flagged separately as unavailable. Possible height/weight swaps are flagged and are not automatically corrected. BMI is calculated from plausible recorded height/weight when available and disagreement with recorded BMI is audited. Examination NIHSS/GCS/mRS and summary-note mRS are parsed within scale ranges and kept separate; conflicting scores are unavailable. Their measurement times are unverified. Laboratory summaries are medians of distinct, explicitly unit-bearing values in the investigation field, with documented SI conversions. Shortened mmol/umol units are flagged assumptions. Laboratory units are never guessed by magnitude; CSF glucose is excluded."),
    ("Care and outcomes", "Imaging and treatment variables describe wording in source fields, not adjudicated procedure delivery or eligibility. Treatment location may be elsewhere. Disposition uses both end-type and treatment-result fields; death-field disagreement is flagged. Transfer, requested discharge and poor-prognosis requested discharge are separate. In-hospital recorded death cannot establish 30/90-day mortality. No recurrence incidence, survival curve or whole-population readmission rate is inferred."),
    ("Statistics", "Continuous variables are reported as median [Q1, Q3], with means/SD retained in numeric long tables. Categorical summaries show n/N (%) and variable-level unknown counts. Documentation denominators include all patients; female-sex denominators use known sex. Wilson intervals describe documentation rates; Newcombe-Wilson intervals describe independent percentage-point differences. Welch tests are used for original-supported mean age comparisons; Mann-Whitney tests describe NIHSS/length-of-stay distributions with bootstrap median-difference intervals. Chi-square or Fisher tests are chosen by expected cell counts. BH correction is applied within contrast and prespecified variable family. Condition contrasts require at least 20 assessable patients per group. Sex and stroke-code category are primary exploratory contrasts; stroke-history comparisons require stroke-specific negative evidence. All contrasts are unadjusted and exploratory."),
    ("Limits and interpretation", "Deliveries overlap, BN3 selects repeat attenders, BN4 is a selected mimic-related delivery, birth-year provenance is uneven, clinical text can be templated, measurements lack reliable timestamps, and follow-up outside Bach Mai is unavailable. Numerical results are reproducible descriptive drafts. Clinical adjudication and sampling-frame confirmation are needed before paper claims about first-ever stroke, recurrence, treatment effectiveness or population incidence."),
]


def make_report(out: Path, summary: dict, catalog, tables: dict):
    css="""body{font:16px/1.6 system-ui,Arial,sans-serif;color:#182f3e;margin:0;background:#f2f6f8}main{max-width:1280px;margin:auto;padding:36px}h1,h2,h3{line-height:1.2}header,.card,figure,section{background:white;padding:25px;margin-bottom:24px;border-radius:10px;border:1px solid #dce5eb}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}.metric{padding:18px;background:#eaf3f8;border-radius:8px}.metric strong{display:block;font-size:30px;color:#006da7}.note{border-left:5px solid #c87522;padding:14px;background:#fff5e8}img{width:100%;height:auto}figcaption{font-size:14px;color:#455868}a{color:#006aa6}table{border-collapse:collapse;font-size:13px;width:100%}th,td{padding:8px;border-bottom:1px solid #dce5eb;text-align:left}th{background:#edf3f7}.table-scroll{overflow-x:auto}code{font-size:13px}nav a{margin-right:18px}@media(max-width:800px){.metrics{grid-template-columns:repeat(2,1fr)}main{padding:12px}}"""
    parts=[f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Bach Mai Stroke Dataset — Descriptive Analysis</title><style>{css}</style><main>',
           '<header><h1>Bach Mai Stroke Dataset</h1><p>JSON-first descriptive analysis · four deliveries · reproducible working results</p><nav><a href="#methods">Methods</a><a href="#tables">Tables</a><a href="#figures">Figures</a><a href="insights_vi.txt">Vietnamese interpretation</a><a href="summary.json">Numeric summary</a></nav></header>']
    parts.append('<div class="metrics">')
    for label,key in [("Raw record objects","raw_record_objects"),("Unique treatment codes","unique_treatment_codes"),("Index patients","index_patients"),("Acute-support sensitivity patients","acute_supported_patients")]:
        parts.append(f'<div class="metric"><strong>{summary[key]:,}</strong>{label}</div>')
    parts.append('</div><p class="note"><b>Working clinical definitions:</b> the primary cohort describes stroke-coded inpatient index records. First-ever stroke, recurrence and acute stroke are not clinically adjudicated. Unknown information remains visible. Recorded death is restricted to the index hospital.</p>')
    parts.append('<section id="methods"><h2>Methods and interpretation</h2>')
    for title,body in METHODS:parts.append(f'<h3>{html.escape(title)}</h3><p>{html.escape(body)}</p>')
    parts.append('<p>Study-design references: <a href="https://doi.org/10.1177/17474930231177893">Ton et al., 2023</a>; <a href="https://doi.org/10.1161/STROKEAHA.108.529883">Putaala et al., 2009</a>; <a href="https://doi.org/10.1016/j.jns.2025.123473">Nutakki et al., 2025</a>; <a href="https://doi.org/10.1371/journal.pmed.1001885">RECORD statement</a>.</p></section>')
    parts.append('<section id="tables"><h2>Paper tables and supporting tables</h2>')
    for name,(frame,caption) in tables.items():
        parts.append(f'<h3>{html.escape(name.replace("_"," ").title())}</h3><p>{html.escape(caption)}</p><p><a href="tables/{name}.csv">CSV</a> · <a href="tables/{name}.html">Standalone table</a>'+ (f' · <a href="tables/{name}.tex">LaTeX</a>' if name.startswith("table_") else '')+'</p><div class="table-scroll">'+frame.to_html(index=False,escape=True,border=0,float_format=lambda x:f"{x:.4g}")+'</div>')
    parts.append('</section><section id="figures"><h2>Figures</h2><p>All figures are available as 300 dpi PNG, vector PDF, and editable-text SVG.</p></section>')
    for figure in catalog:
        parts.append(f'<figure><h3>{html.escape(figure["name"].replace("_"," ").title())}</h3><img loading="lazy" src="{figure["png"]}" alt="{html.escape(figure["name"])}"><figcaption>{html.escape(figure["caption"])}</figcaption><p><a href="{figure["pdf"]}">PDF</a> · <a href="{figure["svg"]}">SVG</a> · <a href="{figure["png"]}">PNG</a></p></figure>')
    parts.append('</main></html>')
    (out/"report.html").write_text("\n".join(parts),encoding="utf-8")
    (out/"methods.html").write_text('<!doctype html><meta charset="utf-8"><title>Analysis methods</title>'+''.join(f'<h2>{html.escape(t)}</h2><p>{html.escape(b)}</p>' for t,b in METHODS),encoding="utf-8")


def vietnamese_insights(summary, patients, comparisons):
    n=len(patients)
    vi={"Ischemic stroke":"Nhồi máu não","Intracerebral hemorrhage":"Xuất huyết não",
        "Subarachnoid hemorrhage":"Xuất huyết dưới nhện","Unspecified stroke":"Đột quỵ chưa xác định",
        "Prior stroke documented":"Có ghi nhận đột quỵ trước đó","No prior stroke reported":"Có lời khai không có tiền sử",
        "Unknown / timing unclear":"Chưa rõ tiền sử hoặc thời điểm","Conflicting history":"Tiền sử mâu thuẫn",
        "Hypertension":"Tăng huyết áp","Diabetes mellitus":"Đái tháo đường","Dyslipidemia":"Rối loạn lipid máu",
        "Atrial fibrillation":"Rung nhĩ","Coronary artery disease":"Bệnh động mạch vành","Heart failure":"Suy tim",
        "Sex":"Giới","Stroke-code category":"Thể đột quỵ","Female":"Nữ","Male":"Nam"}
    def count_percent(value):return f"{value:,}/{n:,} ({value/n*100:.1f}%)" if n else "không có dữ liệu"
    lines=[
        "PHÂN TÍCH MÔ TẢ DỮ LIỆU JSON BẠCH MAI",
        "Kết quả làm việc từ quy tắc tự động; chưa phải bộ nhãn lâm sàng đã được bác sĩ thẩm định.",
        "",
        f"1. Dữ liệu: {summary['raw_record_objects']:,} object JSON, gộp thành {summary['unique_treatment_codes']:,} mã điều trị của {summary['unique_patients_all_encounters']:,} bệnh nhân. Bản BN3 khử định danh được đối chiếu nhưng không đếm thêm.",
        f"Có {summary['cross_batch_duplicate_treatment_codes']:,} mã điều trị xuất hiện trong nhiều đợt; {summary['quarantined_encounters']:,} mã bị cách ly vì xung đột cấu trúc quan trọng.",
        f"2. Mẫu mô tả chính: {n:,} bệnh nhân, mỗi người một lượt nội trú có mã đột quỵ chính ở lúc kết thúc điều trị. Nhóm có thêm bằng chứng cấp trong văn bản: {summary['acute_supported_patients']:,} bệnh nhân. Các nhóm này chưa được xác nhận là đột quỵ cấp hoặc lần tái phát riêng biệt.",
        f"3. Tuổi: {summary['index_age_original_supported']:,}/{n:,} có năm sinh được hỗ trợ bởi JSON gốc. {summary['index_birth_year_conflict']:,} người có bất nhất năm sinh giữa các bản nguồn. Biểu đồ tuổi chính và so sánh tuổi chỉ dùng phần có nguồn gốc này; phần tuổi còn lại được ghi rõ là tạm thời hoặc thiếu.",
    ]
    if n:
        lines.append("4. Cơ cấu mã đột quỵ trong mẫu: "+"; ".join(f"{vi.get(k,k)}: {count_percent(int(v))}" for k,v in patients.stroke_type.value_counts().items())+". Đây là cơ cấu mẫu bệnh viện, không phải tỷ lệ mắc trong dân số.")
        ordered=sorted(CONDITIONS,key=lambda k:int(patients[f"documented_{k}"].sum()),reverse=True)
        lines.append("5. Các bệnh lý được ghi nhận nhiều nhất:")
        for k in ordered:
            doc=int(patients[f"documented_{k}"].sum());unknown=int(patients[f"status_{k}"].isin(["Unknown","Conflicting"]).sum())
            lines.append(f"   {vi[CONDITIONS[k][0]]}: ghi nhận {count_percent(doc)}; chưa rõ hoặc mâu thuẫn {unknown:,}/{n:,}. Tỷ lệ này mô tả thông tin được ghi nhận, không thay cho tỷ lệ bệnh thật.")
        lines.append("6. Tiền sử đột quỵ: "+"; ".join(f"{vi.get(k,k)}: {count_percent(int(v))}" for k,v in patients.prior_stroke_group.value_counts().items())+". Nhóm không khai tiền sử bao gồm cả lời khai chung trước đây khỏe mạnh; không được gọi là nhóm đột quỵ lần đầu đã xác nhận.")
        explicit=int(patients.prior_stroke_explicit_negative.sum())
        lines.append(f"Chỉ có {explicit:,} người có phủ định riêng về tiền sử đột quỵ. Lời khai trước đây khỏe mạnh không được dùng làm nhóm chứng để kiểm định bệnh đồng mắc, vì sẽ tạo so sánh vòng tròn. Các bảng chính chuyển sang giới và thể đột quỵ; nhóm tiền sử được mô tả và chờ thẩm định.")
        los=patients.length_of_stay_days.dropna()
        if len(los):lines.append(f"7. Thời gian nằm viện được ghi nhận: trung vị {los.median():.1f} ngày, IQR {los.quantile(.25):.1f}–{los.quantile(.75):.1f}, có dữ liệu ở {len(los):,}/{n:,} người.")
        death=int(patients.recorded_death.sum());transfer=int((patients.disposition=='Transferred to another hospital').sum());poor=int((patients.disposition=='Requested discharge with poor prognosis').sum())
        lines.append(f"Tử vong được ghi nhận tại viện: {count_percent(death)}; chuyển viện: {count_percent(transfer)}; xin về do tiên lượng nặng: {count_percent(poor)}. Tỷ lệ tử vong này không cho biết tử vong sau chuyển viện hoặc sau xuất viện.")
        lines.append("8. Độ đầy đủ của các nội dung quan trọng:")
        for label,key in [("NIHSS trong phần khám","exam_nihss"),("mRS trong phần khám","exam_mrs"),("mRS trong phần tóm tắt","summary_mrs"),("Glucose có đơn vị đọc được","lab_glucose"),("HbA1c có đơn vị đọc được","lab_hba1c"),("LDL có đơn vị đọc được","lab_ldl")]:
            lines.append(f"   {label}: {count_percent(int(patients[key].notna().sum()))}. Chưa xác minh thời điểm đo.")
        lines.append("9. Những chênh lệch về ghi nhận bệnh nền lớn nhất trong các so sánh định trước:")
        d=comparisons.loc[comparisons.family=='Condition documentation'].dropna(subset=['effect'])
        for contrast in d.contrast.unique():
            sub=d.loc[d.contrast==contrast].copy();sub['abs_effect']=sub.effect.abs()
            for _,r in sub.sort_values('abs_effect',ascending=False).head(2).iterrows():
                lines.append(f"   {vi.get(contrast,contrast)}: {vi.get(r.label,r.label)}, {vi.get(r.group_1,r.group_1)} trừ {vi.get(r.group_0,r.group_0)}: {r.effect:+.1f} điểm phần trăm (95% CI {r.ci_low:+.1f} đến {r.ci_high:+.1f}); q BH={r.q_value_bh:.3g}. Đây là so sánh thăm dò chưa hiệu chỉnh, chịu ảnh hưởng bởi tuổi và mức độ ghi chép.")
    lines += ["", "Các phần chưa thể kết luận từ bộ dữ liệu này: tỷ lệ tái phát/tái nhập viện toàn quần thể; kết cục 30/90 ngày; hiệu quả điều trị; điểm chất lượng sống, trầm cảm hoặc mệt mỏi chuẩn hóa.",
              "Trước khi dùng cho bài báo: rà soát danh sách hồ sơ cần thẩm định, xác nhận nguồn năm sinh và tiêu chí trích xuất; kiểm tra biến lâm sàng trên mẫu đối chiếu bệnh án. Raw JSON được giữ nguyên."]
    return "\n".join(lines)+"\n"
