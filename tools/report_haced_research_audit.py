"""Create aggregate research-audit tables, provenance and standalone figures.

Run after tools/audit_haced_research.py all. Existing experiments are read only.
This script does not fit or select any predictive model.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_haced_research import HORIZONS, OUT, ROOT, TASKS, git_text, save_json


COLORS = {"stroke": "#2766a8", "ami": "#c86630", "aki": "#338469"}


def save_figure(fig, name):
    fig.savefig(OUT / "figures" / (name + ".png"), dpi=180, bbox_inches="tight")
    fig.savefig(OUT / "figures" / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def cohort_tables():
    rows, reused = [], []
    for task in TASKS:
        cohort = pd.read_pickle(OUT / f"restricted/cohort_{task}.pkl")
        for split in ("all", "train", "val", "test"):
            part = cohort if split == "all" else cohort[cohort.split.eq(split)]
            available = part[[f"m_{h}" for h in HORIZONS]].sum(axis=1).gt(0)
            rows.append({"task": task, "split": split, "raw_index_samples": len(part),
                         "represented_patients": part.subject_id.nunique(),
                         "model_eligible_samples": int(available.sum()),
                         "model_eligible_patients": part.loc[available].subject_id.nunique(),
                         "all_zero_mask_samples": int((~available).sum()),
                         "history_one_visit_fraction": part.history_length_full.eq(1).mean(),
                         "gap_discharge_median_days": part.gap_discharge_days.median(),
                         "gap_discharge_p90_days": part.gap_discharge_days.quantile(.9)})
        for h in HORIZONS:
            positive = cohort[cohort.split.eq("test") & cohort[f"y_{h}"].eq(1)]
            reused.append({"task": task, "horizon": h, "positive_index_samples": len(positive),
                           "distinct_target_admissions": positive[f"{task}_event_hadm"].nunique(),
                           "positive_indices_with_prior_target_fraction": positive[f"prior_{task}"].gt(0).mean()})
    pd.DataFrame(rows).to_csv(OUT / "cohort_denominators.csv", index=False)
    pd.DataFrame(reused).to_csv(OUT / "event_reuse.csv", index=False)


def masking_example():
    # A mathematical counterexample, NOT a fitted model of MIMIC censoring.
    event_rate, censor_rate = -np.log(.8), -np.log(.5)
    known_positive = event_rate / (event_rate + censor_rate) * (1 - np.exp(-event_rate - censor_rate))
    known_negative = np.exp(-event_rate - censor_rate)
    rng = np.random.default_rng(20261029)
    t = rng.exponential(1 / event_rate, 1_000_000)
    c = rng.exponential(1 / censor_rate, 1_000_000)
    known = ((t <= 1) & (t <= c)) | ((t > 1) & (c >= 1))
    save_json(OUT / "independent_censoring_counterexample.json", {
        "scope": "Analytical counterexample and independent simulation, not an estimate of MIMIC bias",
        "horizon": 1, "event_rate": event_rate, "censor_rate": censor_rate,
        "true_event_probability": .2, "censor_survival_to_horizon": .5,
        "probability_known_positive": known_positive,
        "probability_known_negative": known_negative,
        "observed_only_event_probability": known_positive / (known_positive + known_negative),
        "simulation_population_event_probability": np.mean(t <= 1),
        "simulation_observed_only_event_probability": np.mean(t[known] <= 1),
        "implication": "Independent censoring alone does not justify unweighted binary BCE on known-status observations. A correctly specified survival likelihood or justified censoring weights are different estimators.",
    })


def paper_reconciliation():
    # Values transcribed from the submitted PDFs, not inferred from run names.
    mapping = {
        "Full": "HACED",
        "No monotonic": "exp25_haced_rank_no_historical_no_monotonic",
        "No ranking": "exp26_haced_rank_no_historical_no_hard_negative_rank",
        "No prior": "exp27_haced_rank_no_historical_no_gate_prior",
        "Chronic output only": "Chronic output only",
    }
    table2 = {
        "stroke": [.1595, .1511, .1566, .1406, .1544],
        "ami": [.2015, .1960, .1988, .1991, .1977],
        "aki": [.6212, .6065, .6179, .6190, .6186],
    }
    macro = pd.read_csv(OUT / "macro_recomputed.csv").set_index(["task", "model"])
    rows = []
    for task, published in table2.items():
        for (label, model), value in zip(mapping.items(), published):
            actual = float(macro.loc[(task, model), "AUPRC"])
            rows.append({"paper_location": "Main Table 2", "task": task, "variant": label,
                         "metric": "macro_AUPRC", "paper_value": value, "artifact_recomputed": actual,
                         "difference": actual - value,
                         "agrees_at_printed_precision": round(actual, 4) == value})
    for task, model, value in [("ami", "exp01_lstm", .2010), ("aki", "exp03_ethos_corelike_cv", .3414)]:
        actual = float(macro.loc[(task, model), "Recall_test_ROC_FPR10"])
        rows.append({"paper_location": "Main Table 1", "task": task, "variant": model,
                     "metric": "macro_Recall_at_FPR10", "paper_value": value, "artifact_recomputed": actual,
                     "difference": actual - value, "agrees_at_printed_precision": round(actual, 4) == value})
    monotonic = pd.read_csv(OUT / "monotonicity.csv").set_index(["task", "model"])
    main_values = {"stroke": [.0379, .0000, .0000], "ami": [.1841, .0611, .2027], "aki": [.6241, .0819, .2704]}
    no_mono_values = {"stroke": [1.1016, .1508, .4853], "ami": [.2933, .1457, .4912], "aki": [1.1658, .1470, .4234]}
    columns = ["strict_pair_violation_percent", "tolerance_1e_3_pair_violation_percent", "tolerance_1e_3_any_violation_percent"]
    for variant, model, values in [("Full", "HACED", main_values), ("No monotonic", mapping["No monotonic"], no_mono_values)]:
        for task, published in values.items():
            for column, value in zip(columns, published):
                actual = float(monotonic.loc[(task, model), column])
                rows.append({"paper_location": "Supplement Table 6", "task": task, "variant": variant,
                             "metric": column, "paper_value": value, "artifact_recomputed": actual,
                             "difference": actual - value, "agrees_at_printed_precision": round(actual, 4) == value})
    pd.DataFrame(rows).to_csv(OUT / "paper_artifact_reconciliation.csv", index=False)


def figures():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    (OUT / "figures").mkdir(exist_ok=True)
    cohort = pd.read_csv(OUT / "cohort_horizons.csv")
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    for task in TASKS:
        x = cohort[cohort.task.eq(task) & cohort.split.eq("test")].sort_values("horizon")
        ax.plot(range(5), 100 * x.day0_positive / x.positive, "o-", label=task.upper(), color=COLORS[task])
    ax.set(xticks=range(5), xticklabels=HORIZONS, xlabel="Forecast horizon (days)",
           ylabel="Positive labels assigned time zero (%)", ylim=(0, 104),
           title="Most short-horizon positives are coded index admissions")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    save_figure(fig, "index_admission_positive_share")

    macro = pd.read_csv(OUT / "macro_recomputed.csv")
    labels = ["HACED", "Shared", "Chronic output only", "Acute output only", "No ranking", "No prior", "TFT-BCE", "GT-BEHRT", "Logistic hazard", "DeepHitSingle", "History logistic probe"]
    names = {"No ranking": "exp26_haced_rank_no_historical_no_hard_negative_rank",
             "No prior": "exp27_haced_rank_no_historical_no_gate_prior"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.1), sharey=True)
    for ax, task in zip(axes, TASKS):
        part = macro[macro.task.eq(task)].set_index("model")
        for i, label in enumerate(labels):
            key = names.get(label, label)
            if key not in part.index:
                continue
            value = part.loc[key, "AUPRC"]
            ax.barh(i, value, height=.64, color=COLORS[task] if label == "HACED" else "#99a7b5")
            ax.text(value + .002, i, f"{value:.4f}", va="center", fontsize=9)
        ax.set(title=task.upper(), xlabel="Macro-AUPRC", yticks=range(len(labels)), yticklabels=labels)
        ax.set_xlim(0, float(part.AUPRC.max()) * 1.17)
        ax.grid(axis="x", alpha=.15)
    axes[0].invert_yaxis()
    fig.suptitle("Saved checkpoints and an exploratory history-only logistic probe", y=1.02)
    fig.tight_layout()
    save_figure(fig, "macro_auprc_components")

    boot = pd.read_csv(OUT / "patient_bootstrap.csv")
    contrasts = ["Shared", "Chronic output only", "Acute output only", "TFT-BCE", "GT-BEHRT", "History logistic probe"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, task in zip(axes, TASKS):
        for j, model in enumerate(contrasts):
            row = boot[boot.task.eq(task) & boot.contrast.eq("HACED minus " + model)]
            if row.empty:
                continue
            r = row.iloc[0]
            ax.plot([r.CI95_low, r.CI95_high], [j, j], color=COLORS[task], linewidth=2)
            ax.scatter(r.delta_macro_AUPRC, j, color=COLORS[task], zorder=3)
        ax.axvline(0, color="#555", linewidth=1)
        ax.set(title=task.upper(), xlabel="HACED minus comparator: macro-AUPRC", yticks=range(len(contrasts)), yticklabels=contrasts)
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("95% patient-cluster bootstrap intervals (fixed models; 1,000 draws)", y=1.02)
    fig.tight_layout()
    save_figure(fig, "mechanism_bootstrap")

    gate = pd.read_csv(OUT / "gate_behavior.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), sharey=True)
    for ax, task in zip(axes, TASKS):
        g = gate[gate.task.eq(task)]
        ax.plot(range(5), g.chronic_prior, "--", color="#555", label="Imposed chronic prior")
        ax.errorbar(range(5), g.chronic_mean, yerr=g.chronic_std, fmt="o-", color=COLORS[task], label="Patient mean +/- SD", capsize=3)
        ax.set(title=task.upper(), xticks=range(5), xticklabels=HORIZONS, xlabel="Horizon (days)", ylim=(0, .95))
    axes[0].set_ylabel("Chronic gate coefficient")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Prior alignment and between-patient variation do not identify clinical streams", y=1.03)
    fig.tight_layout()
    save_figure(fig, "gates_and_prior")

    metrics = pd.read_csv(OUT / "metrics_recomputed.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    for ax, task in zip(axes, TASKS):
        d = metrics[metrics.task.eq(task) & metrics.model.eq("HACED")]
        ax.plot(HORIZONS, 100 * d.prevalence, "o-", color=COLORS[task], label="Observed-label prevalence")
        ax.plot(HORIZONS, 100 * d.mean_score, "s--", color="#555", label="Mean raw model score")
        ax.set(title=task.upper(), xlabel="Horizon (days)", ylabel="Percent")
        ax.grid(alpha=.15)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Calibration-in-the-large diagnostic on observed labels", y=1.02)
    fig.tight_layout()
    save_figure(fig, "raw_score_scale")


def provenance():
    source_paths = ["src/sequence/carer_benchmark.py", "src/sequence/multihorizon.py", "src/sequence/survival.py",
                    "src/sequence/mimiciv_stroke_v2.py", "src/sequence/mimiciv_event_v2.py",
                    "src/sequence/carer-pipeline/models/haced_surv.py", "src/sequence/carer-pipeline/models/encoders.py"]
    snapshots = OUT / "source_snapshot"
    snapshots.mkdir(exist_ok=True)
    for path in source_paths:
        content = git_text(path)
        if content is not None:
            (snapshots / path.replace("/", "__")).write_text(content)
    runs = pd.read_csv(OUT / "all_runs.csv")
    paths = list(ROOT.glob("tools/*haced*research*.py")) + [ROOT / "tools/audit_haced_architecture.py"]
    paths += [ROOT / p for p in ("src/haced/model.py", "src/haced/benchmark.py", "src/haced/encoders.py", "src/haced/m2.py", "src/haced/event_time.py")]
    paths += [ROOT / "docs/25893_HACED_Horizon_Aware_Acut.pdf", ROOT / "docs/TechnicalSupplement.pdf"]
    paths += list((ROOT / "docs/research").glob("haced_research_audit_*.md"))
    for path in runs.path:
        paths.extend(p for p in [(ROOT / path / "final_summary.json"), (ROOT / path / "predictions/preds_fold_1.csv")] if p.exists())
    paths += list(snapshots.glob("*.py"))
    rows = []
    for path in sorted(set(paths)):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(2 ** 20):
                digest.update(block)
        rows.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    pd.DataFrame(rows).to_csv(OUT / "provenance_sha256.csv", index=False)
    environment = json.loads((OUT / "environment.json").read_text())
    environment["python_version"] = sys.version.split()[0]
    for name in ("torch", "pyyaml"):
        environment["packages"][name] = importlib.metadata.version(name)
    save_json(OUT / "environment.json", environment)


def main():
    cohort_tables()
    masking_example()
    paper_reconciliation()
    save_json(OUT / "subgroup_protocol.json", {
        "threshold": "Full-test-selected conservative FPR<=0.10 cutoff; descriptive only, not a validation-fixed operating point",
        "AP": "Prevalence differs by subgroup; subgroup AP differences alone are not causal model effects",
        "no_day0": "Outcome-based retrospective sensitivity subset, not a prospectively deployable at-risk selection rule",
        "notes": "Availability comes from the existing AMI shared-history cache. Coverage is incomplete for stroke/AKI-specific eligible samples; unmatched samples are excluded from both note strata. These note subgroups are not full-cohort modality ablations.",
        "prior_target": "Prior target code in the retained completed-admission history, not adjudicated disease incidence/recurrence",
    })
    figures()
    provenance()
    print("Aggregate tables, five PNG/PDF figures and SHA-256 provenance saved.", flush=True)


if __name__ == "__main__":
    main()
