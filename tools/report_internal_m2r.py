#!/usr/bin/env python3
"""Paired M2R report, including event timing and same-budget case detection."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tools.report_internal_m1 import compare

RUNS = {"REF": "HACED_Internal_Admission_PhoBERT_Scratch_5Fold",
        "M1_STRUCT": "HACED_Internal_Admission_PhoBERT_M1_TIME_STRUCT_5Fold",
        **{k: f"HACED_Internal_Admission_PhoBERT_M2R_{k}_5Fold"
           for k in ("CONTROL", "EVENT_TIME", "RECURRENCE")}}
KEYS = ["stroke_7d", "stroke_30d", "stroke_90d"]


def report(root, cohort, output, runs=None):
    runs = RUNS if runs is None else runs
    compare(root, cohort, output, runs=runs, title="M2R comparison")
    out = Path(output)
    records = {str(r["sample_id"]): r for r in map(json.loads, open(cohort))}
    rows, correlations = [], []
    for name, run in runs.items():
        for fold in range(1, 6):
            f = pd.read_csv(Path(root) / run / "predictions" / f"preds_fold_{fold}.csv", dtype={"sample_id": str})
            for a, b in ((0,1),(0,2),(1,2)):
                correlations.append({"model": name, "fold": fold, "a": KEYS[a], "b": KEYS[b],
                    "score_spearman": spearmanr(f[f"prob_{KEYS[a]}"], f[f"prob_{KEYS[b]}"]).statistic})
            for key in KEYS:
                obs = f.loc[f[f"mask_{key}"].eq(1)].copy()
                obs["event_day"] = obs.sample_id.map(lambda sid: records[sid]["event"].get("days_to_event"))
                prior = obs.sample_id.map(lambda sid: any(v.get("acute_stroke_admission") is True
                    for v in records[sid]["input_visits"]))
                n_alert = int(len(obs) * .2)
                selected = set(obs.sort_values([f"prob_{key}", "idx"], ascending=[False,True]).head(n_alert).idx)
                y = obs[f"y_true_{key}"].eq(1)
                detected = obs.idx.isin(selected)
                at05 = obs[f"prob_{key}"].ge(.5)
                groups = {"all": pd.Series(True,index=obs.index), "prior_acute": prior,
                    "event_at_index": y & obs.event_day.eq(0),
                    "event_0_to_7": y & obs.event_day.gt(0) & obs.event_day.le(7),
                    "event_7_to_30": y & obs.event_day.gt(7) & obs.event_day.le(30),
                    "event_30_to_90": y & obs.event_day.gt(30) & obs.event_day.le(90),
                    "negative_but_future_event": ~y & obs.event_day.notna(),
                    "negative_no_event_recorded": ~y & obs.event_day.isna()}
                for group, mask in groups.items():
                    tp20 = int((mask & y & detected).sum()); positive = int((mask & y).sum())
                    rows.append({"model":name,"fold":fold,"horizon":key,"group":group,
                        "n":int(mask.sum()),"positive":positive,"top20_budget":n_alert,
                        "selected_top20":int((mask & detected).sum()),"TP_top20":tp20,
                        "recall_top20":tp20/positive if positive else np.nan,
                        "TP_05":int((mask & y & at05).sum()),"FN_05":int((mask & y & ~at05).sum()),
                        "FP_05":int((mask & ~y & at05).sum()),"TN_05":int((mask & ~y & ~at05).sum())})
    details = pd.DataFrame(rows)
    details.to_csv(out / "event_timing_by_fold.csv",index=False)
    pooled = details.groupby(["model","horizon","group"])[[
        "n","positive","top20_budget","selected_top20","TP_top20","TP_05","FP_05","FN_05","TN_05"]].sum()
    pooled["recall_top20"] = pooled.TP_top20 / pooled.positive.replace(0,np.nan)
    pooled.to_csv(out / "event_timing_pooled.csv")
    pd.DataFrame(correlations).to_csv(out / "horizon_rank_correlations.csv",index=False)
    plot_confusion(details, out, list(runs))
    with (out / "report.md").open("a") as handle:
        handle.write("\n## Timing / recurrence diagnostics\n\n"
            "See event_timing_by_fold.csv and event_timing_pooled.csv. Same top-20% budget is applied "
            "within the observed outer-test subset of each fold/horizon; no test outcome selects a threshold. "
            "This is a retrospective capacity comparison, not a deployed operating point. "
            "Inspect day-0 positives separately from delayed events (only 19 delayed 0-7d positives in the full cohort). "
            "Groups overlap. High cross-horizon score correlation is descriptive, not itself a bug. "
            "All confusion matrices use raw threshold 0.5; evaluate validation-only calibrated/tuned results separately.\n\n"
            "![Raw confusion matrices](confusion_05.png)\n")
    return details


def plot_confusion(details, output, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(models),3,figsize=(10,2.6*len(models)),squeeze=False)
    for i,name in enumerate(models):
        for j,key in enumerate(KEYS):
            d=details.loc[details.model.eq(name)&details.horizon.eq(key)&details.group.eq("all")]
            matrix=np.array([[d.TN_05.sum(),d.FP_05.sum()],[d.FN_05.sum(),d.TP_05.sum()]])
            ax=axes[i,j]
            ax.imshow(matrix,cmap="Blues")
            for (r,c),value in np.ndenumerate(matrix):
                ax.text(c,r,str(int(value)),ha="center",va="center",color="white" if value>matrix.max()*.6 else "black")
            ax.set_xticks([0,1],["Predict -","Predict +"])
            ax.set_yticks([0,1],["True -","True +"])
            ax.set_title(f"{name}: {key.replace('stroke_','')}")
    fig.suptitle("Pooled OOF confusion at raw threshold 0.5 (not validation-tuned)")
    fig.tight_layout(rect=(0,0,1,.97))
    fig.savefig(Path(output)/"confusion_05.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root",default="results/haced/stroke_internal_admission_v3")
    p.add_argument("--cohort",default="data/internal_stroke_admission_v3/patients_multihorizon.jsonl")
    p.add_argument("--output-dir",default="results/haced/stroke_internal_admission_v3/m2r_comparison")
    a=p.parse_args();report(a.results_root,a.cohort,a.output_dir)
