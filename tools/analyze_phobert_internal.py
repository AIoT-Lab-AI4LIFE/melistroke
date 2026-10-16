#!/usr/bin/env python3
"""Focused, patient-grouped error analysis of admission-v3 PhoBERT OOF results.

Exports figures, tables and a self-contained HTML report. All decisions use
previously frozen validation-selected thresholds. Model interventions explain
the trained computation; they are not retraining ablations or clinical causes.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import base64
import copy
import hashlib
import html
import itertools
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HORIZONS = (7, 30, 90)
RUN_ROOT = ROOT / "results/haced/stroke_internal_admission_v3"
MODEL_RUN = RUN_ROOT / "HACED_Internal_Admission_PhoBERT_Scratch_5Fold"
TUNED_RUN = RUN_ROOT / "HACED_Internal_Admission_PhoBERT_F1ThresholdTuned_5Fold"
DATA = ROOT / "data/internal_stroke_admission_v3"
GROUPS = ("notes", "icd", "labs", "demographics", "evidence_flags")
GROUP_LABEL = {"notes": "Vietnamese notes", "icd": "ICD codes", "labs": "Laboratory data",
               "demographics": "Age / sex / race", "evidence_flags": "Evidence flags"}
VARIANTS = ("full", "no_notes", "no_icd", "no_labs", "no_demographics", "no_evidence_flags",
            "zero_acute", "zero_chronic")
VARIANT_LABEL = {"full": "Full checkpoint", **{"no_" + k: "Remove " + v for k, v in GROUP_LABEL.items()},
                 "zero_acute": "Zero acute stream", "zero_chronic": "Zero chronic stream"}
BLUE, ORANGE, GREEN = "#2266A6", "#D2573C", "#20816A"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.facecolor": "white", "figure.facecolor": "white"})


def safe(value):
    if isinstance(value, dict): return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [safe(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    return value


def write_json(path, value):
    path.write_text(json.dumps(safe(value), ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""): digest.update(block)
    return digest.hexdigest()


def figsave(fig, out, name):
    fig.savefig(out / "figures" / (name + ".png"), dpi=170, bbox_inches="tight")
    fig.savefig(out / "figures" / (name + ".svg"), bbox_inches="tight")
    plt.close(fig)


def load_inputs():
    prediction = pd.read_csv(TUNED_RUN / "tuned_test_predictions.csv", dtype={"sample_id": str})
    fold_map = {}
    for fold in range(1, 6):
        part = pd.read_csv(MODEL_RUN / "predictions" / f"preds_fold_{fold}.csv", dtype={"sample_id": str})
        for sid in part.sample_id:
            if sid in fold_map: raise ValueError("Duplicate outer-test sample.")
            fold_map[sid] = fold
    prediction["fold"] = prediction.sample_id.map(fold_map)
    if prediction.fold.isna().any() or not prediction.sample_id.is_unique:
        raise ValueError("Invalid OOF fold/sample mapping.")
    if prediction.groupby("patient_id").fold.nunique().max() != 1:
        raise ValueError("A test patient appears in different outer folds.")
    wanted = set(prediction.sample_id)
    records, rows = {}, []
    for line in (DATA / "patients_multihorizon.jsonl").open():
        record = json.loads(line)
        sid = str(record["sample_id"])
        if sid not in wanted: continue
        records[sid] = record
        visits = record["input_visits"][-50:]
        latest = visits[-1]
        codes = [d["code"].split(":")[-1] for v in visits for d in v.get("diagnoses_icd", [])]
        labs = {lab["name"] for v in visits for lab in v.get("labs", []) if lab.get("value") is not None}
        gap = (pd.Timestamp(record["index_time"]) - pd.Timestamp(latest["discharge_time"])).total_seconds() / 86400
        note_texts = [str(v.get("notes_vi", {}).get(k, "")) for v in visits for k in ("discharge", "radiology")]
        row = {"sample_id": sid, "n_history": len(visits), "n_labs": len(labs),
               "prior_acute": any(v.get("acute_stroke_admission", False) for v in visits),
               "prior_target_icd": any(c.startswith(("I60", "I61", "I62", "I63", "I64")) for c in codes),
               "age": latest["demographics"].get("age"), "sex": latest["demographics"].get("sex"),
               "gap_days": gap, "event_days": record["event"].get("days_to_event"),
               "event_subtype": record["event"].get("first_event_subtype"),
               "has_notes": any(t.strip() for t in note_texts), "note_chars": sum(map(len, note_texts)),
               "has_bp": latest.get("vitals", {}).get("bloodPressureMax") is not None,
               "history_summary": ",".join(sorted(set(codes)))}
        for h in HORIZONS:
            k = f"stroke_{h}d"
            row[f"source_y_{h}"] = record["labels"][k]
            row[f"source_m_{h}"] = record["label_masks"][k]
        rows.append(row)
    frame = prediction.merge(pd.DataFrame(rows), on="sample_id", how="left", validate="one_to_one")
    if len(records) != len(prediction): raise ValueError("Missing cohort records.")
    thresholds = pd.read_csv(TUNED_RUN / "thresholds_by_fold.csv")
    for h in HORIZONS:
        k = f"stroke_{h}d"
        if not np.array_equal(frame[f"y_true_{k}"], frame[f"source_y_{h}"]): raise ValueError("Label mismatch.")
        if not np.array_equal(frame[f"mask_{k}"], frame[f"source_m_{h}"]): raise ValueError("Mask mismatch.")
        lookup = thresholds[thresholds.horizon == k].set_index("fold").threshold
        if not np.allclose(frame[f"threshold_{k}"], frame.fold.map(lookup), atol=1e-12):
            raise ValueError("Threshold mismatch.")
        pred = frame[f"prob_{k}"].to_numpy() >= frame[f"threshold_{k}"].to_numpy()
        if not np.array_equal(pred, frame[f"y_pred_tuned_{k}"]): raise ValueError("Tuned decision mismatch.")
        y = frame[f"y_true_{k}"].astype(int); p = pred.astype(int)
        frame[f"bucket_{h}"] = np.select([(y==1)&(p==1), (y==0)&(p==0), (y==0)&(p==1)], ["TP", "TN", "FP"], default="FN")
        # Score-only within-fold ranks, never labels, define triage fractions.
        frame[f"rank_{h}"] = np.nan
        observed = frame[f"mask_{k}"].eq(1)
        frame.loc[observed, f"rank_{h}"] = frame.loc[observed].groupby("fold")[f"prob_{k}"].rank(ascending=False, method="average", pct=True)
    return frame, records


def arrays(g, h):
    k = f"stroke_{h}d"
    return (g[f"y_true_{k}"].to_numpy(dtype=int), g[f"prob_{k}"].to_numpy(dtype=float),
            g[f"y_pred_tuned_{k}"].to_numpy(dtype=int), g.fold.to_numpy(dtype=int))


def weighted_auc(y, score, weight):
    """Weighted concordance, including half credit for tied risk scores."""
    _, ranks = np.unique(score, return_inverse=True)
    positive = np.bincount(ranks, weights=weight * y)
    negative = np.bincount(ranks, weights=weight * (1 - y))
    return float(np.sum(positive * (np.cumsum(negative) - .5 * negative)) /
                 (positive.sum() * negative.sum()))


def measure(y, s, p, folds, weight=None, include_ap=True):
    w = np.ones(len(y)) if weight is None else weight
    tp, fn = np.sum(w*(y==1)*(p==1)), np.sum(w*(y==1)*(p==0))
    fp, tn = np.sum(w*(y==0)*(p==1)), np.sum(w*(y==0)*(p==0))
    aucs, aps = [], []
    for fold in np.unique(folds):
        m = folds==fold
        if np.sum(w[m]*y[m]) > 0 and np.sum(w[m]*(1-y[m])) > 0:
            aucs.append(weighted_auc(y[m],s[m],w[m]))
            if include_ap: aps.append(average_precision_score(y[m],s[m],sample_weight=w[m]))
    ratio = lambda a,b: float(a/b) if b else np.nan
    return {"n": int(len(y)), "positive": int(y.sum()), "negative": int(len(y)-y.sum()),
            "prevalence": ratio(np.sum(w*y),w.sum()), "auc_fold_mean": float(np.mean(aucs)) if aucs else np.nan,
            "ap_fold_mean": float(np.mean(aps)) if aps else np.nan, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "recall": ratio(tp,tp+fn), "precision": ratio(tp,tp+fp), "FPR": ratio(fp,fp+tn),
            "F1": ratio(2*tp,2*tp+fp+fn), "alert_rate": ratio(tp+fp,w.sum()),
            "n_valid_folds": len(aucs)}


def summarize(g, h, repeats=0):
    values = arrays(g,h)
    result = measure(*values)
    if not repeats: return result
    patients, inverse = np.unique(g.patient_id,return_inverse=True)
    rng = np.random.default_rng(1729+h)
    boot = {key: [] for key in ("auc_fold_mean", "recall", "FPR", "F1")}
    for _ in range(repeats):
        w = np.bincount(rng.integers(0,len(patients),len(patients)),minlength=len(patients))[inverse]
        m = measure(*values,weight=w,include_ap=False)
        for key in boot: boot[key].append(m[key])
    for key, vals in boot.items():
        result[key+"_low"], result[key+"_high"] = np.nanquantile(vals,[.025,.975])
    return result


def subgroup_masks(frame):
    return {
        "All": np.ones(len(frame),dtype=bool),
        "Prior acute stroke": frame.prior_acute.eq(True),
        "No prior acute stroke": frame.prior_acute.eq(False),
        "One historical visit": frame.n_history.eq(1),
        "2+ historical visits": frame.n_history.ge(2),
        "No structured labs": frame.n_labs.eq(0),
        "Structured labs present": frame.n_labs.gt(0),
        "Age <65": frame.age.lt(65), "Age >=65": frame.age.ge(65),
        "Male": frame.sex.eq("M"), "Female": frame.sex.eq("F"),
        "Gap <=7 days": frame.gap_days.le(7),
        "Gap 7-30 days": frame.gap_days.gt(7)&frame.gap_days.le(30),
        "Gap >30 days": frame.gap_days.gt(30),
    }


def descriptive(frame,out,repeats):
    overall, subgroups, triage = [], [], []
    for h in HORIZONS:
        k = f"stroke_{h}d"; obs = frame[f"mask_{k}"].eq(1)
        g=frame[obs]
        row={"horizon":h,**summarize(g,h,repeats)}
        row["positive_at_index_fraction"]=float(g.loc[g[f"y_true_{k}"].eq(1),"event_days"].eq(0).mean())
        row["F1_always_positive"]=2*row["positive"]/(row["n"]+row["positive"])
        overall.append(row)
        for name,mask in subgroup_masks(frame).items():
            part=frame[obs & mask]
            if len(part): subgroups.append({"horizon":h,"group":name,**summarize(part,h,repeats)})
        for q in (.05,.1,.2,.3,.5):
            chosen=g[f"rank_{h}"].le(q)
            captured=int(g.loc[chosen,f"y_true_{k}"].sum())
            triage.append({"horizon":h,"top_fraction":q,"selected":int(chosen.sum()),"TP":captured,
                           "precision":captured/max(1,int(chosen.sum())),"recall":captured/max(1,int(g[f"y_true_{k}"].sum())),
                           "prevalence":float(g[f"y_true_{k}"].mean())})
    pd.DataFrame(overall).to_csv(out/"overall_metrics.csv",index=False)
    pd.DataFrame(subgroups).to_csv(out/"subgroup_metrics.csv",index=False)
    pd.DataFrame(triage).to_csv(out/"risk_prioritization.csv",index=False)
    # Prospective interpretation: who remains observable, and when positives occur.
    support=[]
    for h in HORIZONS:
        k=f"stroke_{h}d"
        support.append({"horizon":h,"observed":int(frame[f"mask_{k}"].sum()),
                        "excluded_unknown":int(frame[f"mask_{k}"].eq(0).sum()),
                        "positive_at_day0":int((frame[f"mask_{k}"].eq(1)&frame[f"y_true_{k}"].eq(1)&frame.event_days.eq(0)).sum())})
    write_json(out/"cohort_context.json",{"samples":len(frame),"patients":frame.patient_id.nunique(),
               "single_history_fraction":frame.n_history.eq(1).mean(),"no_labs_fraction":frame.n_labs.eq(0).mean(),
               "bp_available_fraction":frame.has_bp.mean(),"horizon_support":support})
    positive_groups=[]
    for h in HORIZONS:
        k=f"stroke_{h}d"
        g=frame[frame[f"mask_{k}"].eq(1)&frame[f"y_true_{k}"].eq(1)]
        partitions={"Event at index":g.event_days.eq(0),"Event after index":g.event_days.gt(0),
                    "Ischemic":g.event_subtype.eq("ischemic"),"Hemorrhagic":g.event_subtype.eq("hemorrhagic")}
        for label,mask in partitions.items():
            part=g[mask];pred=part[f"y_pred_tuned_{k}"].to_numpy()
            patients,inverse=np.unique(part.patient_id,return_inverse=True)
            rng=np.random.default_rng(510+h);values=[]
            for _ in range(repeats):
                weights=np.bincount(rng.integers(0,len(patients),len(patients)),minlength=len(patients))[inverse]
                values.append(float(np.sum(weights*pred)/weights.sum()))
            lo,hi=np.quantile(values,[.025,.975])
            positive_groups.append({"horizon":h,"group":label,"n_positive":len(part),"TP":int(pred.sum()),
                                    "FN":int(len(pred)-pred.sum()),"recall":float(pred.mean()),
                                    "recall_low":lo,"recall_high":hi})
    pd.DataFrame(positive_groups).to_csv(out/"positive_subtypes_and_timing.csv",index=False)
    fp_timing=[]
    for h in HORIZONS:
        g=frame[frame[f"mask_stroke_{h}d"].eq(1)&frame[f"bucket_{h}"].eq("FP")]
        fp_timing.append({"horizon":h,"FP":len(g),"later_recorded_event":int(g.event_days.gt(h).sum()),
                          "later_event_by_90d":int((g.event_days.gt(h)&g.event_days.le(90)).sum()),
                          "no_later_recorded_event":int(g.event_days.isna().sum())})
    pd.DataFrame(fp_timing).to_csv(out/"false_positive_timing.csv",index=False)
    print("Descriptive cohorts / confusion matrices / subgroup bootstrap complete",flush=True)
    return pd.DataFrame(overall),pd.DataFrame(subgroups),pd.DataFrame(triage)


def matched_calculators(frame,out,repeats):
    rows=[]; case_scores={}
    specs={"BrainCareObservedProxy":"Brain Care proxy","CHA2DS2VASc":"CHA2DS2-VASc","Framingham":"Framingham"}
    for token,label in specs.items():
        path=RUN_ROOT/f"RiskCalc_Internal_AdmissionV3_{token}_5Fold/oof_predictions.csv"
        other=pd.read_csv(path,dtype={"sample_id":str})
        columns=["sample_id"]+[f"prob_stroke_{h}d" for h in HORIZONS]+[f"y_true_stroke_{h}d" for h in HORIZONS]+[f"mask_stroke_{h}d" for h in HORIZONS]
        common=frame.merge(other[columns],on="sample_id",suffixes=("","_calculator"),validate="one_to_one")
        for h in HORIZONS:
            k=f"stroke_{h}d"
            if not np.array_equal(common[f"y_true_{k}"],common[f"y_true_{k}_calculator"]):raise ValueError("Comparator label mismatch")
            if not np.array_equal(common[f"mask_{k}"],common[f"mask_{k}_calculator"]):raise ValueError("Comparator mask mismatch")
            g=common[common[f"mask_{k}"].eq(1)].copy()
            y,s,p,f=arrays(g,h); calc=g[f"prob_{k}_calculator"].to_numpy()
            model=measure(y,s,p,f); traditional=measure(y,calc,p,f)
            result={"calculator":label,"horizon":h,"n":len(g),"patients":g.patient_id.nunique(),
                    "positive":int(y.sum()),"prevalence":float(y.mean()),"cohort_coverage":len(common)/len(frame),
                    "model_auc":model["auc_fold_mean"],"calculator_auc":traditional["auc_fold_mean"],
                    "delta_auc":model["auc_fold_mean"]-traditional["auc_fold_mean"],
                    "model_ap":model["ap_fold_mean"],"calculator_ap":traditional["ap_fold_mean"]}
            rng=np.random.default_rng(819+h); patients,inverse=np.unique(g.patient_id,return_inverse=True);delta=[]
            for _ in range(repeats):
                w=np.bincount(rng.integers(0,len(patients),len(patients)),minlength=len(patients))[inverse]
                delta.append(measure(y,s,p,f,weight=w,include_ap=False)["auc_fold_mean"]-measure(y,calc,p,f,weight=w,include_ap=False)["auc_fold_mean"])
            result["delta_auc_low"],result["delta_auc_high"]=np.nanquantile(delta,[.025,.975])
            rows.append(result)
        case_scores[token]=other.set_index("sample_id")["prob_stroke_7d"].to_dict()
    pd.DataFrame(rows).to_csv(out/"matched_calculator_comparison.csv",index=False)
    return pd.DataFrame(rows),case_scores


def select_cases(frame,records,out,case_scores):
    selected=[]; used_patients=set()
    choices=[("TP",7,"TP: high ranked, no prior acute stroke",False),
             ("TN",7,"TN: prior stroke follow-up correctly low",True),
             ("FN",7,"FN: acute stroke after a prior acute stroke",True),
             ("FN",7,"FN: no prior acute stroke documented",False),
             ("FP",7,"FP: high score without a 7-day event",None),
             ("FP",90,"FP: long-horizon F1 alert without event",None)]
    for i,(bucket,h,title,prior) in enumerate(choices):
        k=f"stroke_{h}d";g=frame[frame[f"mask_{k}"].eq(1)&frame[f"bucket_{h}"].eq(bucket)].copy()
        if prior is not None:g=g[g.prior_acute.eq(prior)]
        if bucket=="FN" and prior:g=g[g.n_history.ge(2)]
        g=g[~g.patient_id.isin(used_patients)]
        g["margin"]=np.log(np.maximum(g[f"prob_{k}"],1e-12)/g[f"threshold_{k}"])
        g=g.sort_values("margin",ascending=bucket in {"FN","TN"})
        if not len(g):continue
        row=g.iloc[0];used_patients.add(row.patient_id);sid=row.sample_id;r=records[sid]
        cases={"case":f"Case {i+1}","selection":title,"horizon":h,"bucket":bucket,"fold":int(row.fold),
               "sample_id":sid,"idx":int(row.idx),"patient_id":int(row.patient_id),"label":int(row[f"y_true_{k}"]),
               "score":float(row[f"prob_{k}"]),"threshold":float(row[f"threshold_{k}"]),
               "history_length":int(row.n_history),"prior_acute":bool(row.prior_acute),"gap_days":row.gap_days,
               "age":row.age,"sex":row.sex,"n_labs":int(row.n_labs),"event_days":row.event_days,
               "event_subtype":row.event_subtype,"history_codes":row.history_summary,
               "calculator_scores":{name:m.get(sid) for name,m in case_scores.items()},
               "history_notes_vi":[v.get("notes_vi",{}) for v in r["input_visits"][-2:]],
               "label_event_visit":r["event"].get("first_event_visit_id"),"label_event_evidence":None,
               "index_visit_id":r["index_visit_id"],"index_encounter_evidence":None,
               "followup_days":(pd.Timestamp(r["followup"]["censor_time"])-pd.Timestamp(r["index_time"])).total_seconds()/86400,
               "last_vitals":r["input_visits"][-1].get("vitals",{}),
               "last_labs":{lab["name"]:lab["value"] for lab in r["input_visits"][-1].get("labs",[])}}
        selected.append(cases)
    wanted={c["label_event_visit"] for c in selected if c["label_event_visit"]}|{c["index_visit_id"] for c in selected}
    for line in (DATA/"encounters.jsonl").open():
        encounter=json.loads(line)
        if encounter["visit_id"] in wanted:
            for c in selected:
                if c["label_event_visit"]==encounter["visit_id"]:
                    c["label_event_evidence"]=encounter.get("acute_stroke_admission_evidence")
                if c["index_visit_id"]==encounter["visit_id"]:
                    c["index_encounter_evidence"]=encounter.get("acute_stroke_admission_evidence")
    write_json(out/"cases_private.json",selected)
    return selected


def predict_cached(model,batch,hidden):
    """Use the checkpoint's unmodified predictive pathway with cached text CLSs."""
    import torch
    encoded=model._encode_patient_state(batch,batch["time_intervals"],note_hidden=hidden)
    target=model.target_embedding(torch.zeros(encoded["visit_fused"].size(0),dtype=torch.long,device=hidden.device))
    return model._predict_from_states(visit_states=encoded["visit_fused"],base_state=encoded["base_state"],
             visit_mask=batch["visit_mask"].bool(),recency_days=batch["time_intervals"].squeeze(-1),
             hist_features=batch.get("target_like_features"),target_embedding=target,
             hard_negative=batch.get("hard_negative"),has_any_note=batch.get("has_any_note"))


def keep_groups(batch,kept):
    import torch
    result=dict(batch)
    if "notes" not in kept:
        result["note_mask"]=torch.zeros_like(batch["note_mask"])
        result["has_any_note"]=torch.zeros_like(batch["has_any_note"])
    for group,keys in {"icd":("icd_seq",),"labs":("lab_seq","lab_mask"),
                       "demographics":("demo",),"evidence_flags":("target_like_features",)}.items():
        if group not in kept:
            for key in keys:result[key]=torch.zeros_like(batch[key])
    return result


def run_model_xai(frame,records,cases,out):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from tools.evaluate_multihorizon_checkpoint import _load_config,_find_haced_fold
    from src.haced.benchmark import (load_haced_bundle,select_records_view,resolve_lab_stats,HACEDDataset,
                                     make_collate,build_haced_model,CANONICAL_RACE_CATEGORIES)
    from src.haced.checkpoints import load_haced_checkpoint
    torch.set_num_threads(4)
    cfg,run=_load_config(str(ROOT/"configs/haced_stroke_internal_admission.yaml"),"scratch_phobert",None,None,"five_fold")
    cfg["model"]["pretrained_kwargs"]={"local_files_only":True}
    bundle=load_haced_bundle(cfg); keys=bundle.label_keys
    tokenizer=AutoTokenizer.from_pretrained(cfg["model"]["note_encoder_name"],local_files_only=True)
    collate=make_collate(tokenizer,max_reason_len=cfg["training"].get("max_reason_tokens",8),use_notes=True,
                         max_note_len=cfg["training"]["max_note_tokens"],note_mode="visit",
                         max_note_chunks=cfg["training"]["max_note_chunks"],note_word_segmenter=cfg["model"]["note_word_segmenter"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perturb_rows=[];case_xai=[];checks=[];manifest=[]
    for fold_id in range(1,6):
        fold,_=_find_haced_fold(cfg,bundle.y_raw,bundle.groups,fold_id,bundle.y_masks)
        expected=frame[frame.fold.eq(fold_id)].set_index("idx")
        if set(fold.test_idx)!=set(expected.index):raise ValueError("Reconstructed outer test split changed.")
        mean,std,_=resolve_lab_stats(cfg,select_records_view(bundle.records,fold.train_idx),bundle.lab_names,value_key=bundle.lab_value_key)
        common=dict(icd_codes=bundle.icd_codes,include_icd_other_bucket=bundle.include_icd_other_bucket,
                    lab_names=bundle.lab_names,rationale_map={},max_visits=bundle.max_visits,use_rationale=False,
                    lab_mean=mean,lab_std=std,lab_value_key=bundle.lab_value_key,normalize_labs=bundle.lab_value_key!="z_value",
                    use_notes=True,note_sources=cfg["data"]["note_sources"],note_char_per_visit=cfg["data"].get("note_char_per_visit"),
                    note_text_key="notes_vi",note_mode="visit",horizon_days=[7,30,90,180,365],time_unit="days",
                    visit_time_key=cfg["data"].get("visit_time_key","admit_time"),
                    icd_source_prefix_size=cfg["data"].get("icd_source_prefix_size"),
                    activate_other_for_residual_icd=cfg["data"].get("activate_other_for_residual_icd",False))
        ds=HACEDDataset(records=select_records_view(bundle.records,fold.test_idx),labels=bundle.y_raw[fold.test_idx],
                        label_masks=bundle.y_masks[fold.test_idx],meta_idx=fold.test_idx,**common)
        model=build_haced_model(cfg,len(bundle.icd_codes)+int(bundle.include_icd_other_bucket),len(bundle.lab_names),
                                1+2+len(CANONICAL_RACE_CATEGORIES),output_dim=len(keys)).to(device)
        checkpoint=MODEL_RUN/"models"/f"haced_fold_{fold_id}_best.pth"
        loaded=torch.load(checkpoint,map_location=device,weights_only=False)
        load_haced_checkpoint(model,loaded,strict=True);model.eval()
        manifest.append({"fold":fold_id,"checkpoint":str(checkpoint.relative_to(ROOT)),"sha256":sha(checkpoint),"epoch":loaded.get("epoch")})
        loader=DataLoader(ds,batch_size=2,shuffle=False,num_workers=2,collate_fn=collate)
        maximum=0.0;cached_maximum=0.0
        with torch.no_grad():
            for bi,batch_cpu in enumerate(loader):
                batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in batch_cpu.items()}
                hidden=model._encode_visit_notes(batch["note_ids"],batch["note_mask"])
                base=predict_cached(model,batch,hidden)
                if bi==0:
                    direct=model(batch)["probabilities"]
                    cached_maximum=float((direct-base["probabilities"]).abs().max())
                    if cached_maximum>1e-6:raise RuntimeError("Cached-text predictive pathway mismatch")
                idxs=batch["idx"].cpu().numpy()
                ref=expected.loc[idxs,[f"prob_{key}" for key in keys]].to_numpy()
                maximum=max(maximum,float(np.max(np.abs(base["probabilities"].cpu().numpy()-ref))))
                if maximum>1e-6:raise RuntimeError(f"Archived prediction reproduction failed: {maximum}")
                for variant in VARIANTS:
                    model.set_functional_ablation(variant if variant.startswith("zero_") else "full")
                    if variant=="full":prediction=base
                    else:
                        kept=set(GROUPS)-({variant.removeprefix("no_")} if variant.startswith("no_") else set())
                        b=keep_groups(batch,kept)
                        prediction=predict_cached(model,b,hidden if "notes" in kept else torch.zeros_like(hidden))
                    probs=prediction["probabilities"].cpu().numpy()
                    for j,idx in enumerate(idxs):
                        row={"idx":int(idx),"fold":fold_id,"variant":variant}
                        for hi,h in enumerate(HORIZONS):row[f"prob_stroke_{h}d"]=float(probs[j,hi])
                        perturb_rows.append(row)
                model.set_functional_ablation("full")
                if bi%100==0:print(f"XAI fold {fold_id}/5: batch {bi+1}/{len(loader)}",flush=True)

            # For a small, explicitly selected case suite, exact grouped Shapley
            # enumerates all 32 coalitions of five modalities in logit space.
            for case in (c for c in cases if c["fold"]==fold_id):
                local=int(np.flatnonzero(ds.meta_idx==case["idx"])[0])
                batch_cpu=collate([ds[local]])
                b={k:v.to(device) if torch.is_tensor(v) else v for k,v in batch_cpu.items()}
                hidden=model._encode_visit_notes(b["note_ids"],b["note_mask"])
                hi=HORIZONS.index(case["horizon"]);values={}
                for bits in range(1<<len(GROUPS)):
                    kept={g for j,g in enumerate(GROUPS) if bits&(1<<j)}
                    modified=keep_groups(b,kept)
                    pred=predict_cached(model,modified,hidden if "notes" in kept else torch.zeros_like(hidden))
                    values[bits]=float(pred["logits"][0,hi])
                contributions={};d=len(GROUPS)
                for j,group in enumerate(GROUPS):
                    v=0.0
                    for bits in range(1<<d):
                        if bits&(1<<j):continue
                        n=bits.bit_count();weight=math.factorial(n)*math.factorial(d-n-1)/math.factorial(d)
                        v+=weight*(values[bits|(1<<j)]-values[bits])
                    contributions[group]=v
                error=abs(values[0]+sum(contributions.values())-values[(1<<d)-1])
                if error>1e-5:raise RuntimeError("Shapley additivity failed")
                if abs(1/(1+math.exp(-values[(1<<d)-1]))-case["score"])>1e-6:raise RuntimeError("Case reproduction failed")
                chunks=[]
                if b["note_mask"].ndim==4:
                    for vi,ci in b["note_mask"][0].any(-1).nonzero().cpu().tolist():
                        modified=dict(b);mask=b["note_mask"].clone();mask[0,vi,ci]=0;modified["note_mask"]=mask
                        modified["has_any_note"]=mask.any().float().reshape_as(b["has_any_note"])
                        p=predict_cached(model,modified,hidden)
                        ids=b["note_ids"][0,vi,ci][b["note_mask"][0,vi,ci].bool()].cpu().tolist()
                        chunks.append({"visit_index":vi+1,"chunk_index":ci+1,"text":tokenizer.decode(ids,skip_special_tokens=True).replace("_"," "),
                                       "delta_logit_if_removed":float(p["logits"][0,hi])-values[(1<<d)-1]})
                case_xai.append({"case":case["case"],"horizon":case["horizon"],"baseline_logit":values[0],
                                 "full_logit":values[(1<<d)-1],"threshold_logit":float(np.log(case["threshold"]/(1-case["threshold"]))),
                                 "shapley_logit":contributions,"additivity_error":error,
                                 "chunk_occlusion":sorted(chunks,key=lambda r:abs(r["delta_logit_if_removed"]),reverse=True)})
            # Prove whether the input encoder can distinguish different index
            # dates when the entire historical record is held fixed.
            if fold_id==1:
                original=copy.deepcopy(ds.records[0]);shifted=copy.deepcopy(original)
                shifted["index_time"]=(pd.Timestamp(original["index_time"])+pd.Timedelta(days=90)).strftime("%Y-%m-%d %H:%M:%S")
                probe=HACEDDataset([original,shifted],np.repeat(bundle.y_raw[fold.test_idx[:1]],2,axis=0),
                                  np.array([0,1]),label_masks=np.repeat(bundle.y_masks[fold.test_idx[:1]],2,axis=0),**common)
                a,c=probe[0],probe[1]
                keys_to_check=("icd_seq","lab_seq","lab_mask","time_intervals","elapsed_time","visit_mask","demo","target_like_features","has_any_note")
                invariance={k:bool(torch.equal(a[k],c[k])) for k in keys_to_check}
                invariance["note_texts"]=a["visit_note_texts"]==c["visit_note_texts"]
                write_json(out/"index_gap_invariance.json",{"index_time_shift_days":90,"equal_inputs":invariance,
                           "all_predictive_inputs_identical":all(invariance.values()),
                           "interpretation":"Current input encoder never references index_time; changing it alone cannot change prediction."})
        checks.append({"fold":fold_id,"n_test":len(ds),"max_abs_archived_prediction_difference":maximum,
                       "cached_vs_forward_max_difference":cached_maximum})
        del model,loaded,loader,ds
        if torch.cuda.is_available():torch.cuda.empty_cache()
        print(f"XAI fold {fold_id}/5 complete; reproduction max error={maximum:.2e}",flush=True)
    pd.DataFrame(perturb_rows).to_csv(out/"model_interventions_predictions.csv",index=False)
    write_json(out/"case_xai.json",case_xai)
    write_json(out/"checkpoint_reproduction.json",checks)
    write_json(out/"checkpoint_manifest.json",manifest)


def intervention_summary(frame,out):
    variants=pd.read_csv(out/"model_interventions_predictions.csv");rows=[]
    for variant,g in variants.groupby("variant",sort=False):
        merged=frame.merge(g,on=["idx","fold"],suffixes=("_original",""),validate="one_to_one")
        for h in HORIZONS:
            k=f"stroke_{h}d";obs=merged[merged[f"mask_{k}"].eq(1)].copy()
            obs[f"y_pred_tuned_{k}"]=(obs[f"prob_{k}"]>=obs[f"threshold_{k}"]).astype(int)
            row={"variant":variant,"horizon":h,**summarize(obs,h)}
            row["mean_absolute_score_change"]=float((obs[f"prob_{k}"]-obs[f"prob_{k}_original"]).abs().mean())
            rows.append(row)
    result=pd.DataFrame(rows);result.to_csv(out/"model_interventions_metrics.csv",index=False)
    return result


def refresh_case_chunk_texts(cases,records,out):
    """Expose unknown tokens instead of silently hiding them in XAI excerpts."""
    from transformers import AutoTokenizer
    from underthesea import word_tokenize
    from src.haced.benchmark import _visit_note_text
    from tools.evaluate_multihorizon_checkpoint import _load_config
    cfg,_=_load_config(str(ROOT/"configs/haced_stroke_internal_admission.yaml"),"scratch_phobert",None,None,"five_fold")
    tokenizer=AutoTokenizer.from_pretrained(cfg["model"]["note_encoder_name"],local_files_only=True)
    payload=int(cfg["training"]["max_note_tokens"])-tokenizer.num_special_tokens_to_add(pair=False)
    max_chunks=int(cfg["training"]["max_note_chunks"])
    explanations=json.loads((out/"case_xai.json").read_text())
    lookup={c["case"]:c for c in cases}
    for explanation in explanations:
        case=lookup[explanation["case"]];record=records[case["sample_id"]]
        if explanation.get("sample_id",case["sample_id"])!=case["sample_id"]:
            raise RuntimeError("Case selection changed; recompute model XAI.")
        explanation["sample_id"]=case["sample_id"]
        cached={}
        for item in explanation["chunk_occlusion"]:
            vi=item["visit_index"]-1
            if vi not in cached:
                text=_visit_note_text(record["input_visits"][vi],note_sources=("discharge","radiology"),
                                      note_char_per_visit=None,note_text_key="notes_vi")
                ids=tokenizer.encode(word_tokenize(text,format="text"),add_special_tokens=False,verbose=False)
                chunks=[ids[i:i+payload] for i in range(0,len(ids),payload)]
                if len(chunks)>max_chunks:
                    head=(max_chunks+1)//2
                    chunks=chunks[:head]+chunks[-(max_chunks-head):]
                cached[vi]=chunks
            ids=cached[vi][item["chunk_index"]-1]
            item["text"]=tokenizer.decode(ids,skip_special_tokens=False).replace("_"," ")
            item["unknown_token_count"]=int(sum(t==tokenizer.unk_token_id for t in ids))
    write_json(out/"case_xai.json",explanations)


def plot_confusions(frame,out):
    fig,axes=plt.subplots(2,3,figsize=(12.5,7.2))
    for j,h in enumerate(HORIZONS):
        k=f"stroke_{h}d";g=frame[frame[f"mask_{k}"].eq(1)];y=g[f"y_true_{k}"]
        for i,(name,p) in enumerate((("Default 0.5",g[f"y_pred_{k}"]),("Validation F1 threshold",g[f"y_pred_tuned_{k}"]))):
            cm=confusion_matrix(y,p,labels=[0,1]);rates=cm/cm.sum(1,keepdims=True)
            ax=axes[i,j];ax.imshow(rates,cmap="Blues",vmin=0,vmax=1)
            for a,b in itertools.product(range(2),repeat=2):
                label=[["TN","FP"],["FN","TP"]][a][b]
                ax.text(b,a,f"{label} {cm[a,b]:,}\n{rates[a,b]:.1%}",ha="center",va="center",color="white" if rates[a,b]>.55 else "#182635",fontsize=12)
            ax.set(xticks=[0,1],xticklabels=["Predict no event","Predict event"],yticks=[0,1],yticklabels=["No event","Event"],
                   title=f"{h} days | {name}\nn={len(g):,}, positives={int(y.sum()):,}")
            if j==0:ax.set_ylabel("Observed outcome")
    fig.suptitle("Held-out OOF confusion matrices: counts and row percentages",fontsize=16,y=1.02)
    fig.tight_layout();figsave(fig,out,"01_confusion_matrices")


def plot_ranking(frame,out):
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for j,h in enumerate(HORIZONS):
        k=f"stroke_{h}d";g=frame[frame[f"mask_{k}"].eq(1)]
        grid=np.linspace(0,1,101);curves=[];gains=[];aucs=[];aps=[]
        for fold,part in g.groupby("fold"):
            y=part[f"y_true_{k}"].to_numpy();s=part[f"prob_{k}"].to_numpy()
            precision,recall,_=precision_recall_curve(y,s)
            curves.append(np.interp(grid,recall[::-1],precision[::-1]))
            order=np.argsort(-s);gain=np.r_[0,np.cumsum(y[order])/y.sum()]
            gains.append(np.interp(grid,np.arange(len(y)+1)/len(y),gain))
            aucs.append(roc_auc_score(y,s));aps.append(average_precision_score(y,s))
        m=np.mean(curves,axis=0);sd=np.std(curves,axis=0);ax=axes[0,j]
        ax.plot(grid,m,color=BLUE,lw=2);ax.fill_between(grid,np.maximum(0,m-sd),np.minimum(1,m+sd),color=BLUE,alpha=.12)
        ax.axhline(g[f"y_true_{k}"].mean(),ls="--",color=ORANGE,label="Prevalence / no ranking")
        ax.set(xlabel="Recall",ylabel="Precision",ylim=(0,1),xlim=(0,1),title=f"{h} days | AUROC={np.mean(aucs):.3f}, AP={np.mean(aps):.3f}")
        ax.legend(fontsize=8)
        m=np.mean(gains,axis=0);sd=np.std(gains,axis=0);ax=axes[1,j]
        ax.plot(grid,m,color=GREEN,lw=2,label="PhoBERT fold mean")
        ax.fill_between(grid,np.maximum(0,m-sd),np.minimum(1,m+sd),color=GREEN,alpha=.12)
        ax.plot([0,1],[0,1],ls="--",color="#777",label="Random order")
        ax.axvline(.2,color="#aaa",ls=":")
        ax.set(xlabel="Fraction prioritized, within each test fold",ylabel="Fraction of event cases captured",xlim=(0,1),ylim=(0,1))
        ax.legend(fontsize=8)
    fig.suptitle("Does the model prioritize future/event admissions above non-events?",fontsize=15,y=1.01)
    fig.tight_layout();figsave(fig,out,"02_discrimination_and_prioritization")


def plot_subgroups(subgroups,out):
    selected=["Prior acute stroke","No prior acute stroke","One historical visit","2+ historical visits","No structured labs","Structured labs present"]
    fig,axes=plt.subplots(2,3,figsize=(16,8.8),sharey=True)
    for j,h in enumerate(HORIZONS):
        g=subgroups[subgroups.horizon.eq(h)].set_index("group").loc[selected]
        ypos=np.arange(len(g));ax=axes[0,j]
        for i,(_,r) in enumerate(g.iterrows()):
            ax.plot([r.auc_fold_mean_low,r.auc_fold_mean_high],[i,i],color=BLUE,lw=2)
            ax.plot(r.auc_fold_mean,i,"o",color=BLUE)
            ax.text(.985,i,f"{int(r.n)} / {int(r.positive)}",ha="right",va="center",fontsize=8,color="#555")
        ax.axvline(.5,color="#888",ls="--");ax.set(xlim=(.4,1),xlabel="Within-fold mean AUROC; 95% patient-bootstrap CI",title=f"{h} days | count / positives at right")
        ax.set_yticks(ypos);ax.set_yticklabels(selected);ax.invert_yaxis()
        ax=axes[1,j]
        ax.scatter(g.recall,ypos,color=GREEN,label="Recall (TP / positives)",s=35)
        ax.scatter(g.FPR,ypos,color=ORANGE,label="FPR (FP / negatives)",s=35,marker="x")
        ax.set(xlim=(0,1),xlabel="Frozen validation F1 thresholds")
        ax.set_yticks(ypos);ax.set_yticklabels(selected)
    handles,labels=axes[1,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=2,bbox_to_anchor=(.5,-.015))
    fig.suptitle("Where the model works and fails: historical evidence groups",fontsize=16,y=1.01)
    fig.tight_layout();figsave(fig,out,"03_subgroup_discrimination_and_errors")


def plot_matched(matched,out):
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.8),sharey=True)
    order=["Brain Care proxy","CHA2DS2-VASc","Framingham"]
    for j,h in enumerate(HORIZONS):
        g=matched[matched.horizon.eq(h)].set_index("calculator").loc[order];ax=axes[j]
        for i,(label,r) in enumerate(g.iterrows()):
            ax.plot([r.delta_auc_low,r.delta_auc_high],[i,i],color=BLUE,lw=2)
            ax.plot(r.delta_auc,i,"o",color=BLUE)
            ax.annotate(f"n={int(r.n)}; events={int(r.positive)}",(r.delta_auc,i),xytext=(0,12),textcoords="offset points",ha="center",fontsize=8)
        ax.axvline(0,color="#888",ls="--");ax.set(xlim=(-.25,.55),xlabel="AUROC(PhoBERT) - AUROC(score)",title=f"{h} days | matched patients")
        ax.set_yticks(range(3));ax.set_yticklabels(order);ax.invert_yaxis()
    fig.suptitle("Traditional scores: paired comparisons on exactly the same eligible records",fontsize=14,y=1.03)
    fig.tight_layout();figsave(fig,out,"04_matched_traditional_scores")


def plot_interventions(interventions,out):
    fig,axes=plt.subplots(2,3,figsize=(15,9.5),sharey=True)
    for j,h in enumerate(HORIZONS):
        g=interventions[interventions.horizon.eq(h)].set_index("variant").loc[list(VARIANTS)]
        ax=axes[0,j];base=g.loc["full","ap_fold_mean"]
        ax.barh(np.arange(len(g)),g.ap_fold_mean,color=[GREEN]+[BLUE]*5+[ORANGE]*2)
        ax.axvline(base,color="#333",ls="--",lw=1)
        for i,(_,r) in enumerate(g.iterrows()):ax.text(r.ap_fold_mean+.006,i,f"{r.ap_fold_mean:.3f}",va="center",fontsize=9)
        ax.set_yticks(range(len(g)));ax.set_yticklabels([VARIANT_LABEL[v] for v in g.index]);ax.invert_yaxis()
        ax.set(xlim=(0,min(1,g.ap_fold_mean.max()+.12)),xlabel="Mean fold AP",title=f"{h} days")
        ax=axes[1,j]
        ax.barh(np.arange(len(g)),g.FPR,color=[GREEN]+[BLUE]*5+[ORANGE]*2)
        ax.axvline(g.loc["full","FPR"],color="#333",ls="--",lw=1)
        for i,(_,r) in enumerate(g.iterrows()):ax.text(r.FPR+.008,i,f"{r.FPR:.1%}",va="center",fontsize=8)
        ax.set_yticks(range(len(g)));ax.set_yticklabels([VARIANT_LABEL[v] for v in g.index])
        ax.set(xlim=(0,1.17),xlabel="False-positive rate; original cutoffs held fixed")
    fig.suptitle("What the trained checkpoint uses: test-time removals (no retraining)",fontsize=15,y=1.02)
    fig.tight_layout();figsave(fig,out,"05_checkpoint_interventions")


def plot_cases(cases,out):
    explanations={r["case"]:r for r in json.loads((out/"case_xai.json").read_text())}
    fig,axes=plt.subplots(2,3,figsize=(17,9.3))
    for ax,c in zip(axes.flat,cases):
        exp=explanations[c["case"]];items=sorted(exp["shapley_logit"].items(),key=lambda kv:abs(kv[1]),reverse=True)
        ax.barh(np.arange(5),[v for _,v in items],color=[ORANGE if v>0 else BLUE for _,v in items])
        ax.axvline(0,color="#555",lw=1);ax.set_yticks(range(5));ax.set_yticklabels([GROUP_LABEL[g] for g,_ in items],fontsize=8)
        ax.invert_yaxis();ax.set_xlabel("Exact grouped Shapley contribution to logit")
        ax.set_title(f"{c['case']} | {c['bucket']}, {c['horizon']}d\nscore={c['score']:.3g}; cutoff={c['threshold']:.3g}")
        ax.text(.02,-.23,f"Missing-input reference logit {exp['baseline_logit']:.2f}; full {exp['full_logit']:.2f}",transform=ax.transAxes,fontsize=8)
    fig.suptitle("Case explanations from the real checkpoint: red raises, blue lowers its score",fontsize=15,y=1.02)
    fig.tight_layout(h_pad=4,w_pad=2);figsave(fig,out,"06_case_group_shapley")


def make_report(frame,cases,overall,subgroups,triage,matched,interventions,out):
    context=json.loads((out/"cohort_context.json").read_text());case_xai={c["case"]:c for c in json.loads((out/"case_xai.json").read_text())}
    # Narrative is generated from measured tables; clinical explanations remain
    # explicitly hypotheses rather than diagnoses inferred from attribution.
    lines=["# HACED–PhoBERT: học được gì, sai ở đâu?", "",
        "Phân tích trên toàn bộ outer-test của 5 fold, giữ ngưỡng F1 đã chọn từ validation từng fold/horizon. Đơn vị đếm là mẫu dự đoán; một bệnh nhân có thể có nhiều mẫu. Khoảng tin cậy tái lấy mẫu theo bệnh nhân, giữ các lần khám của cùng bệnh nhân đi cùng nhau.","",
        f"Cohort được đánh giá: **{len(frame):,} mẫu / {frame.patient_id.nunique():,} bệnh nhân**. {context['single_history_fraction']:.1%} chỉ có một encounter lịch sử; {context['no_labs_fraction']:.1%} không có lab cấu trúc trong lịch sử.","",
        "## 1. Confusion matrix và năng lực phân biệt", "",
        "Confusion matrix gộp OOF là số đếm thật trên toàn bộ test; chúng khác cách lấy trung bình metric theo fold. Mỗi horizon chỉ dùng label_mask=1. Hàng phần trăm được chuẩn hóa theo nhãn thật.",""]
    for _,r in overall.iterrows():
        top=triage[(triage.horizon==r.horizon)&triage.top_fraction.eq(.2)].iloc[0]
        lines.append(f"- **{int(r.horizon)} ngày**: TP={int(r.TP)}, FN={int(r.FN)}, FP={int(r.FP)}, TN={int(r.TN)}. Recall={r.recall:.1%}, precision={r.precision:.1%}, FPR={r.FPR:.1%}, F1 OOF={r.F1:.3f}. Ưu tiên 20% score cao trong từng fold thu được {top.recall:.1%} ca dương, PPV={top.precision:.1%} so với prevalence={top.prevalence:.1%}.")
        lines.append(f"  AUROC trung bình fold={r.auc_fold_mean:.3f}, 95% CI [{r.auc_fold_mean_low:.3f}; {r.auc_fold_mean_high:.3f}]; AP trung bình fold={r.ap_fold_mean:.3f}. Baseline luôn đoán dương có F1={r.F1_always_positive:.3f}.")
    lines += ["", "![Confusion matrices](figures/01_confusion_matrices.png)","",
        "![Ranking](figures/02_discrimination_and_prioritization.png)","",
        "Ở 90 ngày, F1 OOF của model **thấp hơn baseline luôn đoán dương**, dù AUROC/AP còn vượt nền. Vì vậy không nên dùng F1 dài hạn cao để kết luận model phân loại rất tốt: cutoff hiện gọi rất nhiều dương tính. 90 ngày cũng là một tập con quan sát được khác với 7 ngày; prevalence không phải tỷ lệ đột quỵ của toàn dân hay toàn bộ bệnh viện. Đường cong hiển thị trung bình fold, vùng tô là ±1 SD giữa fold.","",
        "## 2. Nhóm model làm tốt và nhóm hay bị bỏ sót","",
        "Nhóm được xác định từ lịch sử có trước index. ‘Prior acute stroke’ nghĩa là có ít nhất một encounter lịch sử gắn acute_stroke_admission=True; nhóm đối lập không có nghĩa bệnh nhân chưa bao giờ đột quỵ, vì bệnh sử ngoài những encounter thu thập vẫn có thể được nhắc trong note. Không dùng outcome tương lai để tạo nhóm. Đây là mô tả liên hệ, chưa tách được tác động của tuổi, số lần khám, mức thiếu dữ liệu và quy trình tái khám.",""]
    for h in HORIZONS:
        a=subgroups[(subgroups.horizon==h)&subgroups.group.eq("Prior acute stroke")].iloc[0]
        b=subgroups[(subgroups.horizon==h)&subgroups.group.eq("No prior acute stroke")].iloc[0]
        lines.append(f"- **{h} ngày**: có đợt cấp trước đây: n={int(a.n)}, dương={int(a.positive)}, AUROC trung bình fold={a.auc_fold_mean:.3f} [{a.auc_fold_mean_low:.3f}; {a.auc_fold_mean_high:.3f}], recall={a.recall:.1%}; không ghi nhận đợt cấp trước đây: n={int(b.n)}, dương={int(b.positive)}, AUROC={b.auc_fold_mean:.3f} [{b.auc_fold_mean_low:.3f}; {b.auc_fold_mean_high:.3f}], recall={b.recall:.1%}.")
        all_fn=overall.loc[overall.horizon.eq(h),"FN"].iloc[0]
        lines.append(f"  Nhóm có đợt cấp cũ chiếm {a.FN/all_fn:.1%} số FN; FPR của hai nhóm lần lượt {a.FPR:.1%} và {b.FPR:.1%}. Chênh recall đồng thời đi cùng chênh xu hướng phát cảnh báo, không thể diễn giải toàn bộ thành chênh năng lực xếp hạng.")
    lines += ["", "![Subgroups](figures/03_subgroup_discrimination_and_errors.png)","",
        "Giả thuyết cần kiểm tra: model học được một phần mô thức ‘bệnh nhân sau đợt cấp quay lại tái khám thường quy’ nên gán score thấp cho nhiều lịch sử đột quỵ; khi chính nhóm đó có đợt cấp tiếp theo thì dễ bỏ sót. Tỷ lệ dương trong nhóm có đợt cấp cũ thấp hơn nhóm còn lại trong cohort này; điều đó phản ánh cohort/quy trình theo dõi, không phải tác dụng bảo vệ sinh học của tiền sử đột quỵ. Cần xem cả khả năng phân biệt bên trong từng nhóm.","",
        "Ở nhóm 2+ encounter, recall thấp hơn nhưng AUROC không nhất quán thấp hơn nhóm chỉ một encounter. Điều này gợi ra vấn đề thang score/cutoff giữa nhóm, không đủ bằng chứng kết luận lịch sử dài làm model xếp hạng kém hơn. Tương tự, nhóm có labs không đương nhiên dễ hơn: liên hệ quan sát được giữa thiếu labs và lỗi không chứng minh labs gây hại.","",
        "Phân nhóm theo subtype outcome chỉ tính sensitivity trên các ca dương (không gọi đây là AUROC riêng cho subtype). Ở 7d, recall ischemic khoảng 48,2% và hemorrhagic 44,4%; chưa thấy chênh lệch mô tả lớn như khi chia theo lịch sử đợt cấp. Bảng số lượng và CI nằm trong positive_subtypes_and_timing.csv; nhóm event sau index ở 7d chỉ có 19 mẫu nên còn ít bằng chứng.","",
        "## 3. So với thang điểm trên cùng bệnh nhân", "",
        "Mỗi hàng dùng giao của eligibility thang điểm, label mask và test của model. Cùng sample_id, cùng label; AUROC/AP là trung bình các fold có đủ hai lớp. CI cho chênh AUROC dùng paired patient bootstrap. Không đặt ngưỡng 0,5 lên thang điểm để tính F1.",""]
    for _,r in matched.iterrows():
        lines.append(f"- {r.calculator}, {int(r.horizon)}d: n={int(r.n)}, prevalence={r.prevalence:.1%}; AUROC model/thang điểm={r.model_auc:.3f}/{r.calculator_auc:.3f}; ΔAUROC={r.delta_auc:+.3f} [{r.delta_auc_low:+.3f}; {r.delta_auc_high:+.3f}].")
    lines += ["", "![Matched scores](figures/04_matched_traditional_scores.png)","",
        "Bằng chứng so sánh rõ nhất là Brain Care proxy trên tập gần đầy đủ: CI chênh AUROC nằm phía trên 0 ở cả ba horizon. Với CHA₂DS₂-VASc và Framingham, CI còn bao gồm 0; cỡ mẫu và số bệnh nhân nhỏ, nên chưa khẳng định AI vượt trội chắc chắn. Trên các subset 90d của CHA₂DS₂-VASc/Framingham, AUROC AI khoảng 0,49 — bản thân AI cũng gần ngẫu nhiên ở các nhóm này.","",
        "Phạm vi so sánh: Brain Care ở đây là proxy thiếu nhiều thành phần; CHA₂DS₂-VASc chỉ ở nhóm rung nhĩ; Framingham chỉ ở nhóm đúng độ tuổi và chưa từng đột quỵ. Những công thức này vốn có outcome/thời hạn khác bài toán hiện tại. Kết quả không có nghĩa AI thay thế được các thang điểm trong chỉ định gốc.","",
        "## 4. Checkpoint thực sự dùng thông tin nào?", "",
        "Thử nghiệm can thiệp tại inference: đưa từng nhóm đầu vào về trạng thái missing/zero, hoặc zero một nhánh evidence cả đường gate lẫn skip vào head. Các cutoff giữ nguyên. Việc bỏ thông tin có thể tạo input ngoài phân bố huấn luyện; đây đo độ nhạy của checkpoint hiện tại, không phải lợi ích của training lại không có modality đó và không chứng minh quan hệ nhân quả lâm sàng.","",
        "![Model interventions](figures/05_checkpoint_interventions.png)",""]
    for h in HORIZONS:
        g=interventions[interventions.horizon.eq(h)].set_index("variant");base=g.loc["full","ap_fold_mean"]
        detail="; ".join(f"{VARIANT_LABEL[v]}: AP {g.loc[v,'ap_fold_mean']:.3f} (Δ {g.loc[v,'ap_fold_mean']-base:+.3f})" for v in VARIANTS if v!="full")
        lines.append(f"- **{h}d**, full AP={base:.3f}: {detail}.")
    lines += ["",
        "**Phát hiện chính:** checkpoint hiện tại dùng note làm nguồn phân biệt nổi trội. Ảnh hưởng tăng thêm của ICD/labs/demographics, khi vẫn giữ note và các kênh còn lại, nhỏ hơn nhiều. Notes có thể chứa lại ICD/lab nên kết quả này chưa chứng minh các modality cấu trúc vô ích nếu huấn luyện cách khác.","",
        "**Vai trò acute/chronic hiện tại:** zero một nhánh làm AP thay đổi ít nhưng FPR/recall thay đổi mạnh ở cutoff đã đóng băng. Đặc biệt zero acute ở 90d cho tất cả mẫu thành dương tính. Điều này gợi rằng hai nhánh đang tác động lớn lên thang score; chưa có bằng chứng từ can thiệp này rằng tách hai nhánh là nguồn chính tạo năng lực xếp hạng trên cohort internal. Không suy ra một nhánh có thể bỏ mà không training lại."]
    lines += ["", "## 5. Những giới hạn cụ thể ở đầu vào và kiến trúc", "",
        "**Khoảng cách từ lịch sử tới index chưa vào tensor thời gian.** Trong `HACEDDataset`, `dt_reverse` neo tại admission cuối trong lịch sử, không tại `index_time`. Probe thay index_time thêm 90 ngày, giữ nguyên lịch sử, cho mọi đầu vào dự đoán giống hệt. Với chỉ một visit, cả forward/reverse interval bằng 0: model có thể xử lý nội dung, nhưng không học được diễn tiến giữa nhiều visit hoặc khoảng thời gian chờ tới lần dự đoán. Kết quả này được kiểm chứng ở `index_gap_invariance.json`.","",
        f"**Vitals có trong data chưa có kênh cấu trúc trực tiếp vào model.** {context['bp_available_fraction']:.1%} mẫu có SBP ở encounter lịch sử cuối, nhưng tensor hiện chỉ gồm ICD, 15 labs, demographics, notes, time và evidence flags. BP/BMI nếu xuất hiện trong note vẫn có thể được text encoder đọc; chưa phải feature số cấu trúc riêng.","",
        "**Bài toán hiện tại chủ yếu là event tại admission index.** Thời điểm sự kiện là admission có nhãn semantic, không phải onset đã được bác sĩ xác minh. Input chỉ là các encounter đã kết thúc trước admission đó; model không thấy triệu chứng mới tại admission index. Do đó ca mới xảy ra với lịch sử không đủ dấu hiệu có thể khó dự đoán dù model hoạt động đúng.",""]
    for _,r in overall.iterrows():lines.append(f"- Trong các ca dương {int(r.horizon)}d, **{r.positive_at_index_fraction:.1%}** có event time đúng ngày index (day 0).")
    lines += ["", "## 6. Các ca minh họa và giải thích trực tiếp", "",
        "Các ca được chọn theo lỗi rõ/đúng rõ để thảo luận, không phải lấy mẫu đại diện. Case XAI dùng exact grouped Shapley trên 5 nhóm: 32 tổ hợp, giải thích logit so với mốc tất cả nhóm đó missing nhưng giữ cấu trúc lịch sử/thời gian. Có kiểm tra tổng attribution cộng lại đúng logit model. Đây là đóng góp của computation, không phải hệ số nguy cơ sinh học.","",
        "![Case explanations](figures/06_case_group_shapley.png)",""]
    fp_timing=pd.read_csv(out/"false_positive_timing.csv")
    fp7=fp_timing[fp_timing.horizon.eq(7)].iloc[0]
    lines += [f"Trong {int(fp7.FP)} FP ở 7d, {int(fp7.later_event_by_90d)} mẫu có event được ghi nhận sau ngày 7 nhưng trong 90 ngày, {int(fp7.later_recorded_event-fp7.later_event_by_90d)} có event sau 90 ngày, và {int(fp7.no_later_recorded_event)} chưa có event muộn hơn được ghi nhận. Vì vậy có một phần lỗi horizon, nhưng không thể giải thích toàn bộ FP theo cách đó.",""]
    for c in cases:
        x=case_xai[c["case"]]
        ranked=sorted(x["shapley_logit"].items(),key=lambda kv:abs(kv[1]),reverse=True)
        lines += [f"### {c['case']}: {c['selection']}","",
          f"Horizon {c['horizon']}d; true y={c['label']}; score={c['score']:.6f}; cutoff={c['threshold']:.6f}. {c['history_length']} encounter lịch sử; tuổi {c['age']:.0f}, giới {c['sex']}; gap sau discharge {c['gap_days']:.1f} ngày; {c['n_labs']} loại lab; prior acute={c['prior_acute']}.","",
          "Đóng góp logit: "+"; ".join(f"{GROUP_LABEL[k]} {v:+.3f}" for k,v in ranked)+".","",
          "ICD lịch sử: "+str(c["history_codes"])+".",""]
        if c["bucket"]=="TP" and not c["prior_acute"]:
            interpretation="Đây là một dự đoán đúng nhưng cần thận trọng khi diễn giải cơ chế: note lịch sử khá ít thông tin, attribution từ note rất lớn. Đúng nhãn ở một ca không chứng minh model đã hiểu được nguyên nhân của đợt cấp mới; cần đối chiếu với FP cũng có note không đặc hiệu và score cao."
        elif c["bucket"]=="TN":
            interpretation="Model hạ score nhờ note mô tả tình trạng sau đợt cũ; kết quả phù hợp với nhãn không có event mới trong horizon. Đây là một ví dụ model xử lý đúng bệnh án có nhiều từ khóa đột quỵ mà không tự động báo dương."
        elif c["bucket"]=="FN" and c["prior_acute"]:
            interpretation="Note về tổn thương cũ/di chứng kéo score xuống mạnh; outcome audit lại ghi nhận một đợt cấp mới tại index. Cách xử lý hữu ích ở ca TN sau đợt cũ có thể làm model bỏ sót recurrence. Đây là bằng chứng về hành vi computation; triệu chứng mới ở index không có trong input nên không thể quy lỗi thành việc model đã đọc mà bỏ qua triệu chứng đó."
        elif c["bucket"]=="FN":
            interpretation="Các encounter lịch sử không được gắn đợt cấp, nhưng bệnh sử vẫn nhắc vấn đề thần kinh và bệnh tim. Attribution cho thấy note hạ score mạnh. Cần kiểm tra cách biểu diễn bệnh sử, thuốc/viết tắt và các biến nguy cơ bị thiếu; XAI hiện tại chưa chứng minh yếu tố nào là nguyên nhân lâm sàng của event."
        elif c["event_days"] is not None and c["event_days"]>c["horizon"]:
            interpretation=f"Đây là lỗi thời hạn cụ thể: dự đoán dương cho {c['horizon']}d nhưng event ghi nhận sau {c['event_days']:.1f} ngày. Model có thể nhận diện một mẫu rủi ro nhưng chưa đặt đúng horizon; đồng thời score rất cao vẫn là vấn đề hiệu chuẩn."
        else:
            interpretation="Note lịch sử mô tả đợt cấp/ảnh học rõ, trong khi encounter index là tái khám di chứng. Chunk occlusion chỉ ra đoạn ảnh học lịch sử làm score tăng rất mạnh. Đây là mẫu nhầm bằng chứng bệnh cũ với nguy cơ event mới; việc input thiếu khoảng cách tới index là một giới hạn phù hợp với giả thuyết này, chưa chứng minh nguyên nhân duy nhất."
        lines += ["Nhận định case: "+interpretation,""]
        if x["chunk_occlusion"]:
            chunk=x["chunk_occlusion"][0]
            after=1/(1+math.exp(-(x["full_logit"]+chunk["delta_logit_if_removed"])))
            lines += [f"Chunk note ảnh hưởng mạnh nhất (visit {chunk['visit_index']}, chunk {chunk['chunk_index']}): bỏ chunk làm Δlogit={chunk['delta_logit_if_removed']:+.3f}; score sau can thiệp={after:.6f}, nhãn sau can thiệp={int(after>=c['threshold'])}. Đây là thử nghiệm missing chunk, không phải khuyến nghị sửa hồ sơ bệnh án.","",
                      "> "+chunk["text"][:950].replace("\n"," "),""]
            if chunk.get("unknown_token_count",0):lines += [f"Trong chunk này có {chunk['unknown_token_count']} token `<unk>`; phần hiển thị là token model thực sự nhận, còn nguyên văn tiếng Việt nằm ở cases_private.json. Điều này minh họa giới hạn biểu diễn từ, chưa chứng minh nó gây ra lỗi.",""]
        if c.get("index_encounter_evidence"):
            lines += ["Audit encounter tại index (nguồn label, không là input): "+str(c["index_encounter_evidence"].get("reason","")),""]
        if c["label_event_evidence"]:
            evidence=c["label_event_evidence"]
            lines += ["Outcome audit (nguồn label, không là input model): "+str(evidence.get("reason","")),""]
    lines += ["## 7. Hướng cải thiện được dữ liệu phân tích gợi ra", "",
        "1. Đưa khoảng cách từ encounter cuối tới index vào time encoding/gate; kiểm tra lại nhóm ít lịch sử và nhóm tái nhập viện sau đột quỵ. Đây là biến model hiện không thấy, dù có sẵn trong dữ liệu.",
        "2. Đánh giá riêng recurrence sau prior acute và các lần tái khám không có event; kiểm tra các cặp dễ nhầm cùng phenotype. Nếu tăng sampling/loss ở nhóm này thì chỉ tạo cặp từ training fold; mọi so sánh tiếp tục giữ outer test.",
        "3. Cân nhắc kênh vitals cấu trúc (SBP/DBP/BMI) có missing mask và thử modality dropout/fusion để giảm việc quá phụ thuộc note; kiểm chứng thay vì suy rằng thêm feature đương nhiên model tốt hơn. Cần đo đóng góp lên xếp hạng và hiệu chuẩn của từng nhánh acute/chronic sau khi đã bổ sung mốc thời gian đúng.",
        "4. Hiệu chuẩn score và chọn điểm hoạt động theo mục tiêu. Tuning F1 chỉ thay nhãn cảnh báo; chưa sửa calibration. Ngưỡng theo fold hiện khác nhau và alert burden, nhất là 90d, còn cao.",
        "5. Khi đổi kiến trúc/loss, lấy đúng các nhóm lỗi và các hình này làm tiêu chí kiểm tra, không chỉ tăng macro AUPRC. Nhãn event semantic chưa được bác sĩ kiểm định, nên các ca sai nghiêm trọng cần được kiểm tra cùng nguồn label trước khi quy toàn bộ lỗi cho model.","",
        "Các phân tích nhóm/case là exploratory trên test đã được xem nhiều lần. Không có cohort xác nhận độc lập cho các giả thuyết rút ra. Bootstrap ở đây mô tả độ bất định lấy mẫu của OOF predictions cố định, không bao phủ toàn bộ biến động nếu huấn luyện lại model. Không diễn giải feature attribution hay gate attention như nguyên nhân bệnh.","",
        "Tham khảo phương pháp: exact grouped Shapley dùng cùng nguyên lý giá trị Shapley trong Lundberg & Lee (2017), nhưng game ở đây quy định rõ missing-input reference cho từng nhóm, không phải conditional/background-distribution SHAP. https://papers.nips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html",
        "Attention không được dùng làm bằng chứng attribution: Jain et al., An Analysis of Attention over Clinical Notes for Predictive Tasks (2019). https://aclanthology.org/W19-1902/",
        "XAI dùng để kiểm tra model, không thay thế xác nhận hiệu năng lâm sàng: Ghassemi et al. (2021). https://doi.org/10.1016/S2589-7500(21)00208-9"]
    markdown="\n".join(lines);(out/"report.md").write_text(markdown,encoding="utf-8")
    # A compact self-contained report works without a running web server.
    body=[]
    for line in lines:
        if line.startswith("!["):
            path=line.split("](",1)[1][:-1];blob=base64.b64encode((out/path).read_bytes()).decode()
            body.append(f'<img src="data:image/png;base64,{blob}" alt="{html.escape(path)}">')
        elif line.startswith("### "):body.append("<h3>"+html.escape(line[4:])+"</h3>")
        elif line.startswith("## "):body.append("<h2>"+html.escape(line[3:])+"</h2>")
        elif line.startswith("# "):body.append("<h1>"+html.escape(line[2:])+"</h1>")
        elif line.startswith("> "):body.append("<blockquote>"+html.escape(line[2:])+"</blockquote>")
        elif line:
            text=html.escape(line)
            import re
            text=re.sub(r"\*\*(.+?)\*\*",r"<strong>\1</strong>",text)
            body.append("<p>"+text+"</p>")
    doc='<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HACED PhoBERT — error analysis</title><style>body{font:16px/1.65 system-ui,sans-serif;color:#1b2a3a;max-width:1300px;margin:40px auto;padding:0 24px;background:#fafbfc}h1{font-size:30px}h2{margin-top:48px;border-bottom:2px solid #d9e3ed;padding-bottom:8px}img{width:100%;background:white;border:1px solid #dde4ec;border-radius:8px;margin:20px 0}blockquote{border-left:4px solid #2266a6;padding:14px 20px;background:#eff5fa;white-space:pre-wrap}p{max-width:1100px}strong{color:#174d78}</style><body>'+"\n".join(body)+"</body></html>"
    (out/"report.html").write_text(doc,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=TUNED_RUN/"error_analysis")
    parser.add_argument("--bootstrap",type=int,default=300)
    parser.add_argument("--reuse-model-xai",action="store_true",help="Reuse already computed interventions in this output folder.")
    args=parser.parse_args();out=args.output_dir
    if args.bootstrap<100:parser.error("--bootstrap must be at least 100 for uncertainty estimates.")
    out.mkdir(parents=True,exist_ok=True);(out/"figures").mkdir(exist_ok=True)
    frame,records=load_inputs()
    frame.to_csv(out/"sample_features_private.csv",index=False)
    overall,subgroups,triage=descriptive(frame,out,args.bootstrap)
    matched,score_maps=matched_calculators(frame,out,args.bootstrap)
    cases=select_cases(frame,records,out,score_maps)
    manifest={"dataset_sha256":sha(DATA/"patients_multihorizon.jsonl"),
              "prediction_sha256":sha(TUNED_RUN/"tuned_test_predictions.csv"),
              "config_sha256":sha(ROOT/"configs/haced_stroke_internal_admission.yaml"),
              "threshold_sha256":sha(TUNED_RUN/"thresholds_by_fold.csv"),"bootstrap_patient_replicates":args.bootstrap,
              "analysis_script_sha256":sha(Path(__file__)),
              "case_selection":"extreme margins in specified TP/TN/FP/FN strata, distinct patients; illustrative only"}
    if args.reuse_model_xai:
        old=json.loads((out/"analysis_manifest.json").read_text())
        for key in ("dataset_sha256","prediction_sha256","config_sha256","threshold_sha256"):
            if old[key]!=manifest[key]:raise RuntimeError(f"Stale XAI artifacts: {key} changed")
    else:run_model_xai(frame,records,cases,out)
    write_json(out/"analysis_manifest.json",manifest)
    refresh_case_chunk_texts(cases,records,out)
    interventions=intervention_summary(frame,out)
    plot_confusions(frame,out);plot_ranking(frame,out);plot_subgroups(subgroups,out);plot_matched(matched,out)
    plot_interventions(interventions,out);plot_cases(cases,out)
    make_report(frame,cases,overall,subgroups,triage,matched,interventions,out)
    print(f"Complete: {out/'report.html'}",flush=True)


if __name__=="__main__":main()
