#!/usr/bin/env python3
"""Render English tables and figures from completed nested-CV outputs."""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {
    "demographics_lr": "Demographics + logistic regression",
    "word_tfidf_lr": "Word TF-IDF + logistic regression",
    "word_char_svm": "Word + character TF-IDF + linear SVM",
    "word_char_demographics_lr": "Word + character TF-IDF + demographics + logistic regression",
    "vihealthbert_lr": "Frozen ViHealthBERT + logistic regression",
    "vihealthbert_mlp": "Frozen ViHealthBERT + MLP",
}


def render(root):
    root = Path(root)
    status = json.loads((root / "status.json").read_text())
    if status["status"] != "complete":
        raise ValueError("Results are not complete")
    summary = json.loads((root / "summary.json").read_text())
    if (
        summary["scope"] == "full"
        and json.loads((root / "audit/validation.json").read_text())["status"]
        != "passed"
    ):
        raise ValueError("Full-run validation has not passed")
    embedding_path = root / "restricted/embeddings.json"
    embedding_info = (
        json.loads(embedding_path.read_text()) if embedding_path.exists() else None
    )
    run_config = json.loads((root / "run_identity.json").read_text())["config"]
    scores = pd.read_csv(root / "model_summary.csv")
    folds = pd.read_csv(root / "fold_metrics.csv")
    sub = pd.read_csv(root / "negative_subtype_metrics.csv")
    first_rows = sub[sub.negative_subtype == "first_ever"]
    first_count = int(first_rows.n.iloc[0]) if len(first_rows) else 0
    embedding_paragraph = (
        f"The frozen encoder receives at most {embedding_info['max_length']} tokens; "
        f"{embedding_info['truncated_samples']:,}/{embedding_info['samples']:,} inputs were truncated, "
        "whereas TF-IDF uses the full available input text. The relative comparison therefore includes this input-length difference."
        if embedding_info
        else "No frozen encoder was used in this run."
    )
    figdir = root / "figures"
    figdir.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    y = np.arange(len(scores))
    names = [NAMES.get(x, x) for x in scores.model]
    for ax, metric, lo, hi, label, baseline in [
        (axes[0], "auroc", "auroc_ci_low", "auroc_ci_high", "AUROC", 0.5),
        (
            axes[1],
            "average_precision",
            "ap_ci_low",
            "ap_ci_high",
            "Average precision",
            scores.positive.iloc[0] / scores.n.iloc[0],
        ),
    ]:
        value = scores[metric].to_numpy()
        error = np.stack([value - scores[lo].to_numpy(), scores[hi].to_numpy() - value])
        error = np.maximum(error, 0)
        ax.errorbar(value, y, xerr=error, fmt="o", color="#2b6585", capsize=3)
        ax.axvline(baseline, linestyle="--", color="#a34d32", label="Reference")
        ax.set_xlim(0, 1.02)
        ax.set_title(label)
        ax.set_xlabel("Pooled out-of-fold score (95% patient bootstrap CI)")
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(figdir / "model_comparison.png", dpi=180, bbox_inches="tight")
    fig.savefig(figdir / "model_comparison.svg", bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(
        math.ceil(len(scores) / 3),
        3,
        figsize=(12, 3.5 * math.ceil(len(scores) / 3)),
        squeeze=False,
    )
    for ax, (_, r) in zip(axes.ravel(), scores.iterrows()):
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=int)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(NAMES.get(r.model, r.model), fontsize=9)
        ax.set_xticks([0, 1], ["0", "1"])
        ax.set_yticks([0, 1], ["0", "1"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Observed")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                color="white" if v > cm.max() * 0.6 else "black",
            )
    for ax in axes.ravel()[len(scores) :]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(figdir / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    fig.savefig(figdir / "confusion_matrices.svg", bbox_inches="tight")
    plt.close(fig)
    show = scores[
        [
            "model",
            "fold_auroc_mean",
            "fold_auroc_sd",
            "fold_ap_mean",
            "fold_ap_sd",
            "auroc",
            "auroc_ci_low",
            "auroc_ci_high",
            "average_precision",
            "ap_ci_low",
            "ap_ci_high",
            "f1",
            "precision",
            "recall",
            "specificity",
        ]
    ].copy()
    show["model"] = show["model"].map(lambda x: NAMES.get(x, x))
    show.columns = [
        "Model",
        "Fold AUROC mean",
        "Fold AUROC SD",
        "Fold AP mean",
        "Fold AP SD",
        "Pooled AUROC",
        "AUROC CI low",
        "AUROC CI high",
        "Pooled AP",
        "AP CI low",
        "AP CI high",
        "F1",
        "Precision",
        "Recall",
        "Specificity",
    ]
    table = show.to_html(
        index=False, float_format=lambda x: f"{x:.3f}", escape=True, border=0
    )
    subs = sub.copy()
    subs["model"] = subs["model"].map(lambda x: NAMES.get(x, x))
    subs.columns = [
        "Model",
        "Negative subgroup",
        "N",
        "Predicted positive",
        "False positive rate",
        "AUROC versus positives",
    ]
    subtable = subs.to_html(
        index=False,
        float_format=lambda x: f"{x:.3f}",
        escape=True,
        border=0,
        na_rep="—",
    )
    params = folds[["model", "fold", "best_params", "inner_average_precision"]].copy()
    params["model"] = params["model"].map(lambda x: NAMES.get(x, x))
    params.columns = [
        "Model",
        "Outer fold",
        "Selected hyperparameters",
        "Inner mean AP",
    ]
    paramtable = params.to_html(
        index=False, float_format=lambda x: f"{x:.3f}", escape=True, border=0
    )
    shift_html = "<p>Delivery holdout analysis not available.</p>"
    if (root / "source_shift/metrics.csv").exists():
        if (
            json.loads((root / "source_shift/validation.json").read_text())["status"]
            != "passed"
        ):
            raise ValueError("Source holdout validation has not passed")
        shift = pd.read_csv(root / "source_shift/metrics.csv").merge(
            pd.read_csv(root / "source_shift/uncertainty.csv"),
            on=["train_batch", "test_batch", "model"],
            validate="one_to_one",
        )
        fig, ax = plt.subplots(figsize=(10, 3.8))
        sy = np.arange(len(shift))
        err = np.maximum(
            np.stack(
                [shift.auroc - shift.auroc_ci_low, shift.auroc_ci_high - shift.auroc]
            ),
            0,
        )
        ax.errorbar(shift.auroc, sy, xerr=err, fmt="o", color="#2b6585", capsize=3)
        ax.axvline(0.5, linestyle="--", color="#a34d32")
        ax.set_yticks(
            sy,
            [
                f"{r.train_batch} → {r.test_batch}: {NAMES[r.model]}"
                for r in shift.itertuples()
            ],
        )
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.grid(axis="x", alpha=0.2)
        ax.set_xlabel("Holdout AUROC (95% patient bootstrap CI)")
        fig.tight_layout()
        fig.savefig(figdir / "source_holdout.png", dpi=180, bbox_inches="tight")
        fig.savefig(figdir / "source_holdout.svg", bbox_inches="tight")
        plt.close(fig)
        shift["test_negative"] = shift.n - shift.positive
        shift["test_prevalence"] = shift.positive / shift.n
        shift["model"] = shift.model.map(NAMES)
        show_shift = shift[
            [
                "train_batch",
                "test_batch",
                "model",
                "train_positive",
                "train_negative",
                "positive",
                "test_negative",
                "test_prevalence",
                "auroc",
                "auroc_ci_low",
                "auroc_ci_high",
                "average_precision",
                "precision",
                "recall",
                "specificity",
            ]
        ].copy()
        show_shift.columns = [
            "Train batch",
            "Test batch",
            "Model",
            "Train positive",
            "Train negative",
            "Test positive",
            "Test negative",
            "Test prevalence",
            "AUROC",
            "AUROC CI low",
            "AUROC CI high",
            "AP",
            "Precision",
            "Recall",
            "Specificity",
        ]
        shift_html = (
            "<p>Exploratory holdout uses encounters recorded only in the indicated batch. Patients present in the test batch were excluded from training; mixed-batch encounters were excluded. Hyperparameters were tuned by grouped CV only within the source training subset. This is not external validation: both batches originate from the same hospital, and labels remain unadjudicated.</p>"
            "<p>The source batches are highly imbalanced in opposite directions; BN2 contains very few negative examples, and BN3 contains few positive examples. Interpret the estimates and thresholds with caution. AP depends strongly on the shown test prevalence. CIs resample held-out patients conditional on the fitted model.</p>"
            '<img src="figures/source_holdout.svg" alt="Source holdout AUROC">'
            + '<div class="table">'
            + show_shift.to_html(
                index=False, float_format=lambda x: f"{x:.3f}", escape=True, border=0
            )
            + "</div>"
            + '<p><a href="source_shift/metrics.csv">Holdout metrics</a> · <a href="source_shift/uncertainty.csv">Confidence intervals</a> · <a href="source_shift/validation.json">Validation</a></p>'
        )
    overlap_html = "<p>Overlap screening not available.</p>"
    if (root / "audit/overlap_sensitivity.csv").exists():
        overlap = json.loads((root / "audit/overlap_screen.json").read_text())
        sensitivity = pd.read_csv(root / "audit/overlap_sensitivity.csv")
        sensitivity = sensitivity[sensitivity["subset"] != "all"][
            ["model", "subset", "n", "auroc", "average_precision", "f1", "recall"]
        ].copy()
        sensitivity["model"] = sensitivity["model"].map(NAMES)
        sensitivity.columns = [
            "Model",
            "Evaluation subset",
            "N",
            "AUROC",
            "Average precision",
            "F1",
            "Recall",
        ]
        signals = pd.read_csv(root / "audit/text_signal_counts.csv")
        signals.columns = ["Text signal", "Label", "N", "Records with signal"]
        source_counts = pd.read_csv(root / "audit/source_batch_counts.csv")
        source_counts.columns = ["Source batch(es)", "Label", "Samples"]
        overlap_html = (
            f"<p>{overlap['exact_cross_fold_duplicates']} inputs have an exact match in a different fold; "
            f"{overlap['nearest_similarity_at_least_0_95']} have maximum character TF-IDF similarity ≥ 0.95. "
            "These are screening flags, not proof of the same patient or of leakage. "
            "The following sensitivity analysis filters held-out predictions after fitting; it does not retrain models or replace duplicate-grouped or external validation. Average precision depends on prevalence, which changes between filtered subsets.</p>"
            + '<div class="table">'
            + sensitivity.to_html(
                index=False, float_format=lambda x: f"{x:.3f}", escape=True, border=0
            )
            + "</div>"
            + '<p>Simple input text signals, counted without modifying the model:</p><div class="table">'
            + signals.to_html(index=False, escape=True, border=0)
            + "</div>"
            + '<p>Labels by source delivery; batch metadata was not used as a model input:</p><div class="table">'
            + source_counts.to_html(index=False, escape=True, border=0)
            + "</div>"
        )
    payload = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Bach Mai current encounter diagnosis: nested cross-validation</title>
 <style>body{{font:15px/1.5 Arial,sans-serif;max-width:1450px;margin:2rem auto;padding:0 1rem;color:#18242c}} h1,h2{{color:#143e57}} .note{{background:#fff2de;border-left:4px solid #b76c1d;padding:1rem}} .table{{overflow:auto}} table{{border-collapse:collapse;font-size:12px;width:100%}} th,td{{border-bottom:1px solid #ccd8df;padding:7px;text-align:right}} th:first-child,td:first-child{{text-align:left}} img{{max-width:100%}} code{{font-size:12px}}</style></head><body>
 <h1>Current encounter recurrence diagnosis</h1><p>Dataset v2.2.3: {summary["samples"]:,} encounters, {summary["patients"]:,} patients; labels are automatically extracted and physician adjudication is pending.</p>
 <div class="note"><strong>Interpretation:</strong> Negatives can include stable follow-up and nonstroke encounters; {first_count} are explicitly first-ever stroke. Small first-ever samples cannot establish performance for differentiating first-ever from recurrent stroke. Labels and predictors originate from the same records and are subject to shared extraction signals. Item availability timestamps and external clinical validation are unavailable.</div>
 <h2>Design</h2><p>{summary["outer_folds"]} outer stratified patient-grouped folds; {summary["inner_folds"]} inner patient-grouped folds tune hyperparameters using average precision. Every preprocessing step fitted from the data uses training folds only. When used, the pretrained ViHealthBERT encoder is frozen, locally cached, revision-pinned and applied without label fitting; its pretraining overlap with this dataset has not been established. Classifier default thresholds are fixed; SVM scores and class-balanced logistic probabilities are not calibrated clinical risks.</p>
 <p>Clinical input consists of assessment-proxy text and, for the demographics models, age and recorded sex. {embedding_paragraph}</p>
 <p>Fold means and standard deviations describe variation over the outer folds. Pooled out-of-fold confidence intervals use {run_config["bootstrap_iterations"]} patient-cluster bootstrap replicates conditional on the fitted models and folds; pooled scores from different folds can have different scales. Comparing and selecting a winner on these folds is exploratory and requires independent validation.</p>
 <h2>Model comparison</h2><img src="figures/model_comparison.svg" alt="Model AUROC and average precision comparison"><div class="table">{table}</div>
 <h2>Source-delivery holdout</h2>{shift_html}
 <h2>Out-of-fold confusion matrices</h2><img src="figures/confusion_matrices.svg" alt="Confusion matrices"><p>Thresholds are the estimators' default decision thresholds, selected without using the outer held-out folds.</p>
 <h2>Negative subgroup analysis</h2><p>Descriptive analysis of held-out predictions. First-ever count: {first_count}; small subgroups yield unstable estimates. Negative subgroup labels are not model inputs.</p><div class="table">{subtable}</div>
 <h2>Cross-patient text overlap screening</h2>{overlap_html}
 <h2>Selected hyperparameters</h2><div class="table">{paramtable}</div>
 <p>Detailed results: <a href="model_summary.csv">model summary</a>, <a href="fold_metrics.csv">fold metrics</a>, <a href="negative_subtype_metrics.csv">negative subgroups</a>, <a href="summary.json">run summary</a>, <a href="audit/validation.json">validation</a>, <a href="run.log">run log</a>. Patient-level predictions, group assignments, embedding caches and trained fold models are in the restricted directory.</p>
 <h2>Reproduce</h2><p>Use the recorded configuration and a new output directory. The runner resumes compatible completed folds in that directory and records interrupted or failed runs.</p>
 <pre>conda activate mimiciv
python -u tools/run_bachmai_diagnosis.py --config configs/bachmai_current_diagnosis.yaml --output results/bachmai_diagnosis_new_run
python tools/audit_bachmai_diagnosis.py --output results/bachmai_diagnosis_new_run
python tools/report_bachmai_diagnosis.py --output results/bachmai_diagnosis_new_run</pre>
 <p>Run ID: <code>{html.escape(summary["run_id"])}</code></p></body></html>"""
    (root / "report.html").write_text(payload)
    print("Report written:", root / "report.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/bachmai_current_diagnosis_v3")
    render(p.parse_args().output)
