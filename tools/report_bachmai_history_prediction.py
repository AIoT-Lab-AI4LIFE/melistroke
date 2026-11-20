#!/usr/bin/env python3
"""Create paper-friendly English tables/figures and a sourced literature review."""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bachmai_recurrence.io import read_jsonl

NAMES = {
    "time_only_lr": "Time and visit-count logistic regression",
    "last_visit_lr": "Last-visit embedding + logistic regression",
    "last_mean_lr": "Last + mean history embedding + logistic regression",
    "gru": "Visit-level GRU",
    "lstm": "Visit-level LSTM (repository baseline)",
    "retain": "RETAIN-inspired reverse attention",
    "hitanet": "HiTANet (repository adaptation)",
}


def render(root, config):
    root = Path(root)
    cfg = yaml.safe_load(Path(config).read_text())
    status = json.loads((root / "status.json").read_text())
    audit = json.loads((root / "audit/validation.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    embedding = json.loads((root / "restricted/embeddings.json").read_text())
    if status["status"] != "complete" or audit["status"] != "passed":
        raise ValueError("Full experiment and audit must pass")
    score = pd.read_csv(root / "model_summary.csv")
    fold = pd.read_csv(root / "fold_metrics.csv")
    strata = pd.read_csv(root / "history_length_metrics.csv")
    source = pd.read_csv(root / "audit/source_batch_counts.csv")
    overlap = pd.read_csv(root / "audit/overlap_sensitivity.csv")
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
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    y = np.arange(len(score))
    names = [NAMES[x] for x in score.model]
    for ax, metric, low, high, title, ref in [
        (axs[0], "auroc", "auroc_ci_low", "auroc_ci_high", "AUROC", 0.5),
        (
            axs[1],
            "average_precision",
            "ap_ci_low",
            "ap_ci_high",
            "Average precision",
            summary["positive"] / summary["samples"],
        ),
    ]:
        value = score[metric].to_numpy()
        err = np.maximum(
            np.stack([value - score[low].to_numpy(), score[high].to_numpy() - value]), 0
        )
        ax.errorbar(value, y, xerr=err, fmt="o", color="#246780", capsize=3)
        ax.axvline(ref, color="#ae5b35", linestyle="--")
        ax.set_xlim(0, 1.02)
        ax.set_title(title)
        ax.set_xlabel("Pooled out-of-fold score (95% patient bootstrap CI)")
        ax.grid(axis="x", alpha=0.2)
    axs[0].set_yticks(y, names)
    axs[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(figdir / "model_comparison.png", dpi=180, bbox_inches="tight")
    fig.savefig(figdir / "model_comparison.svg", bbox_inches="tight")
    plt.close(fig)
    task = list(
        read_jsonl(
            Path(cfg["dataset"]) / "tasks/history_to_current_recurrence/samples.jsonl"
        )
    )
    length = pd.DataFrame(
        {
            "history_length": [len(r["input_encounter_ids"]) for r in task],
            "label": [r["label"] for r in task],
        }
    )
    length["history_group"] = length.history_length.map(
        lambda n: str(n) if n < 4 else "4+"
    )
    counts = (
        length.groupby(["history_group", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(["1", "2", "3", "4+"], fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ind = np.arange(len(counts))
    ax.bar(ind - 0.18, counts[0], 0.36, label="Non-recurrent (0)", color="#6492aa")
    ax.bar(ind + 0.18, counts[1], 0.36, label="Recurrent (1)", color="#d7834a")
    ax.set_xticks(ind, counts.index)
    ax.set_xlabel("Prior completed encounters")
    ax.set_ylabel("Samples")
    ax.set_yscale("log")
    ax.set_title("Observed history lengths by label")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / "history_length.png", dpi=180, bbox_inches="tight")
    fig.savefig(figdir / "history_length.svg", bbox_inches="tight")
    plt.close(fig)
    show = score[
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
    show["model"] = show.model.map(NAMES)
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
    stratum = strata[
        [
            "model",
            "history_group",
            "n",
            "positive",
            "auroc",
            "average_precision",
            "f1",
            "recall",
            "specificity",
        ]
    ].copy()
    stratum["model"] = stratum.model.map(NAMES)
    stratum.columns = [
        "Model",
        "History group",
        "Samples",
        "Positive",
        "AUROC",
        "AP",
        "F1",
        "Recall",
        "Specificity",
    ]
    stratumtable = stratum.to_html(
        index=False, float_format=lambda x: f"{x:.3f}", escape=True, border=0
    )
    overlap = overlap[
        [
            "model",
            "subset",
            "excluded",
            "n",
            "positive",
            "auroc",
            "average_precision",
            "f1",
        ]
    ].copy()
    overlap["model"] = overlap.model.map(NAMES)
    overlap.columns = [
        "Model",
        "Subset",
        "Excluded",
        "Samples",
        "Positive",
        "AUROC",
        "AP",
        "F1",
    ]
    overlaptable = overlap.to_html(
        index=False, float_format=lambda x: f"{x:.3f}", escape=True, border=0
    )
    source.columns = ["Source batch(es)", "Label", "Samples"]
    sourcetable = source.to_html(index=False, escape=True, border=0)
    per_source = pd.read_csv(root / "audit/source_batch_metrics.csv")
    per_source = per_source[
        [
            "model",
            "source_batches",
            "n",
            "positive",
            "auroc",
            "average_precision",
            "recall",
            "specificity",
        ]
    ].copy()
    per_source["model"] = per_source.model.map(NAMES)
    per_source.columns = [
        "Model",
        "Source batch(es)",
        "Samples",
        "Positive",
        "AUROC",
        "AP",
        "Recall",
        "Specificity",
    ]
    source_metrics_table = per_source.to_html(
        index=False, float_format=lambda x: f"{x:.3f}", escape=True, border=0
    )
    ablation_path = root / "no_index_gap"
    ablation_html = ""
    history_only_html = ""
    if (ablation_path / "validation.json").exists():
        ablation_audit = json.loads((ablation_path / "validation.json").read_text())
        if ablation_audit["status"] != "passed":
            raise ValueError("No-index-gap audit did not pass")
        ablation = pd.read_csv(ablation_path / "model_summary.csv")
        paired = pd.concat(
            [score[score.model.isin(["last_visit_lr", "last_mean_lr"])], ablation],
            ignore_index=True,
        )
        names = {
            "last_visit_lr": "Last visit, with index gap",
            "last_mean_lr": "Last + mean, with index gap",
            "no_index_gap_last_lr": "Last visit, without index gap",
            "no_index_gap_last_mean_lr": "Last + mean, without index gap",
        }
        paired = paired[
            [
                "model",
                "fold_auroc_mean",
                "fold_auroc_sd",
                "fold_ap_mean",
                "fold_ap_sd",
                "auroc",
                "average_precision",
                "recall",
                "specificity",
            ]
        ].copy()
        paired["model"] = paired.model.map(names)
        paired.columns = [
            "Model",
            "Fold AUROC mean",
            "Fold AUROC SD",
            "Fold AP mean",
            "Fold AP SD",
            "Pooled AUROC",
            "Pooled AP",
            "Recall",
            "Specificity",
        ]
        ablation_table = paired.to_html(
            index=False, float_format=lambda x: f"{x:.3f}", escape=True, border=0
        )
        ablation_html = f'<h2>Removing the time to the current visit</h2><p>Paired patient folds and the same frozen historical visit embeddings, with and without the elapsed time to the current encounter. All models include historical visit count. The labels remain conditional on an observed subsequent visit; the no-gap analysis is not an unconditional fixed-horizon forecast.</p><div class="table">{ablation_table}</div>'
        history_seq_path = root / "history_only_sequences"
        if (history_seq_path / "validation.json").exists():
            seq_audit = json.loads((history_seq_path / "validation.json").read_text())
            if seq_audit["status"] != "passed":
                raise ValueError("History-only sequence audit did not pass")
            seq_score = pd.read_csv(history_seq_path / "model_summary.csv")
            history_score = pd.concat([ablation, seq_score], ignore_index=True)
            history_names = {
                "no_index_gap_last_lr": "Last-visit embedding + logistic regression",
                "no_index_gap_last_mean_lr": "Last + mean history embedding + logistic regression",
                **NAMES,
            }
            fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
            y_history = np.arange(len(history_score))
            for ax, metric, low, high, title, reference in (
                (axs[0], "auroc", "auroc_ci_low", "auroc_ci_high", "AUROC", 0.5),
                (
                    axs[1],
                    "average_precision",
                    "ap_ci_low",
                    "ap_ci_high",
                    "Average precision",
                    summary["positive"] / summary["samples"],
                ),
            ):
                values = history_score[metric].to_numpy()
                errors = np.maximum(
                    np.stack(
                        [
                            values - history_score[low].to_numpy(),
                            history_score[high].to_numpy() - values,
                        ]
                    ),
                    0,
                )
                ax.errorbar(
                    values, y_history, xerr=errors, fmt="o", color="#246780", capsize=3
                )
                ax.axvline(reference, color="#ae5b35", linestyle="--")
                ax.set_xlim(0, 1.02)
                ax.set_title(title)
                ax.set_xlabel("Pooled out-of-fold score (95% patient bootstrap CI)")
                ax.grid(axis="x", alpha=0.2)
            axs[0].set_yticks(
                y_history, [history_names[x] for x in history_score.model]
            )
            axs[0].invert_yaxis()
            fig.tight_layout()
            fig.savefig(
                figdir / "history_only_model_comparison.png",
                dpi=180,
                bbox_inches="tight",
            )
            fig.savefig(
                figdir / "history_only_model_comparison.svg", bbox_inches="tight"
            )
            plt.close(fig)
            history_score = history_score[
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
                    "precision",
                    "recall",
                    "specificity",
                    "f1",
                ]
            ].copy()
            history_score["model"] = history_score.model.map(history_names)
            history_score.columns = [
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
                "Precision",
                "Recall",
                "Specificity",
                "F1",
            ]
            history_table = history_score.to_html(
                index=False, float_format=lambda x: f"{x:.3f}", escape=True, border=0
            )
            history_only_html = f'<h2>Primary analysis: historical inputs only</h2><p>These six models exclude the current visit time, its time gap and all its clinical information. Sequence models use only intervals between past completed visits; the logistic baselines use visit embeddings and historical visit count. The outcome remains conditioned on the occurrence of a subsequent observed encounter. Threshold metrics use 0.5 with uncalibrated weighted models.</p><img src="figures/history_only_model_comparison.svg" alt="AUROC and average precision for history-only models"><div class="table">{history_table}</div>'
            subgroup_path = root / "history_only_analysis"
            for filename, heading, dimension in (
                (
                    "history_group_metrics.csv",
                    "History-only results by history length",
                    "history_group",
                ),
                (
                    "source_batches_metrics.csv",
                    "History-only results by source category",
                    "source_batches",
                ),
            ):
                if (subgroup_path / filename).exists():
                    subgroup = pd.read_csv(subgroup_path / filename)
                    subgroup = subgroup[
                        [
                            "model",
                            dimension,
                            "n",
                            "positive",
                            "auroc",
                            "average_precision",
                            "precision",
                            "recall",
                            "specificity",
                        ]
                    ].copy()
                    subgroup["model"] = subgroup.model.map(history_names)
                    subgroup.columns = [
                        "Model",
                        "Group",
                        "Samples",
                        "Positive",
                        "AUROC",
                        "AP",
                        "Precision",
                        "Recall",
                        "Specificity",
                    ]
                    subgroup_table = subgroup.to_html(
                        index=False,
                        float_format=lambda x: f"{x:.3f}",
                        escape=True,
                        border=0,
                    )
                    history_only_html += f'<h3>{heading}</h3><p>Descriptive pooled out-of-fold results; small subgroups and differing prevalence limit comparison. Source categories are not held-out sources.</p><div class="table">{subgroup_table}</div>'
    selected = fold[["model", "fold", "selected_parameter"]].copy()
    selected["model"] = selected.model.map(NAMES)
    selected.columns = ["Model", "Outer fold", "Selected hyperparameter"]
    selectedtable = selected.to_html(index=False, escape=True, border=0)
    c1 = int(((length.history_length == 1) & (length.label == 1)).sum())
    single = int((length.history_length == 1).sum())
    cross = audit["exact_history_content_other_fold"]
    review = """<h1>Literature review and methodological choices</h1>
 <p><a href="https://pubmed.ncbi.nlm.nih.gov/33804724/">Abedi et al., Prediction of Long-Term Stroke Recurrence Using Machine Learning Models</a> compared interpretable machine-learning methods for recurrence over fixed windows up to five years. Our outcome instead concerns the recurrence label at an observed current visit, with the visit time known, so outcomes and performance are not directly comparable.</p>
 <p><a href="https://papers.neurips.cc/paper_files/paper/2016/hash/231141b34c82aa95e48810a9d1b33a79-Abstract.html">Choi et al., RETAIN (2016)</a> used reverse-time two-level attention for longitudinal EHR prediction. Our RETAIN-inspired model uses continuous frozen text embeddings and time gaps; it is an adaptation, not a reproduction or proof that attention is causal.</p>
 <p><a href="https://pubmed.ncbi.nlm.nih.gov/28410981/">Pham et al., DeepCare</a> motivates sequential memory in EHR, while <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC7189231/">Li et al., BEHRT</a> evaluates future/next-visit diagnoses with Transformers. Our ordinary GRU and repository LSTM are baselines, not replications of DeepCare or BEHRT.</p>
 <p><a href="https://doi.org/10.1145/3394486.3403107">Luo et al., HiTANet (2020)</a> models visit time and attention for EHR prediction. We use the repository's standalone adaptation with frozen clinical-text embeddings, binary output and this dataset's timing; results cannot be compared as a paper reproduction.</p>
 <p><a href="https://www.jmir.org/2025/1/e73987">Albu et al., EHR extraction and temporal prediction practical guide</a> emphasizes availability times and temporal leakage. Here encounter end times precede the index, but item-level availability and later note edits are unavailable; therefore this is a proxy with residual temporal uncertainty.</p>
 <p>No HACED model or HACED training harness was used. Models share the same patient folds and frozen clinical encoder, while the time-only baseline omits clinical inputs. Primary models use only historical times; a separate analysis includes the current visit time. No current-visit clinical fields are used.</p>"""
    (root / "literature.html").write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Literature and methods</title><style>body{font:16px/1.6 Arial,sans-serif;max-width:1000px;margin:3rem auto;padding:0 1rem}</style></head><body>'
        + review
        + "</body></html>"
    )
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Bach Mai history-to-current recurrence</title><style>body{{font:15px/1.5 Arial,sans-serif;max-width:1450px;margin:2rem auto;padding:0 1rem;color:#18242c}} h1,h2{{color:#143e57}} .note{{background:#fff2de;border-left:4px solid #b76c1d;padding:1rem}} .table{{overflow:auto}} table{{border-collapse:collapse;font-size:12px;width:100%}} th,td{{border-bottom:1px solid #ccd8df;padding:7px;text-align:right}} th:first-child,td:first-child{{text-align:left}} img{{max-width:100%}}</style></head><body>
 <h1>History-to-current recurrence classification</h1><p>{summary["samples"]:,} samples from {summary["patients"]:,} patients, with {summary["positive"]:,} recurrent labels. The negative definition includes supported nonacute encounters and explicit first-ever stroke; this dataset is dominated by nonacute negatives. All labels are automatically extracted and not physician-adjudicated.</p>
 <div class="note"><strong>Target and timing:</strong> The index is the beginning of an observed current encounter. The primary analysis uses only previous completed encounters and excludes the index time. A separate sensitivity analysis includes the elapsed time to that known index; neither uses current-encounter clinical information. The outcome is the recurrence label at that encounter. This is conditional on an observed return and is not an unconditional future risk or a fixed-horizon risk at previous discharge. Item availability timestamps and external clinical validation are unavailable.</div>
 <p>{single:,}/{summary["samples"]:,} samples have exactly one observed previous encounter; {c1}/{summary["positive"]} positive samples are in that group. Sequence models cannot demonstrate multi-visit temporal reasoning on those samples.</p>
 <h2>Design</h2><p>{summary["outer_folds"]} outer and {summary["inner_folds"]} inner patient-grouped folds. Inner average precision selects logistic regularization or neural hidden dimension. Normalization is fitted solely on training visits of each split; neural networks train for a fixed {cfg["neural_epochs"]} epochs using class-weighted loss, with no held-out-fold early stopping. Scores from weighted models are not calibrated clinical risks. Confidence intervals use {cfg["bootstrap_iterations"]} patient-cluster bootstrap replicates conditional on out-of-fold fitted models.</p>
 <p>Clinical-input models serialize clinical text and available structured facts from each prior encounter into the same visit representation; the time-only baseline deliberately omits clinical content. A frozen, revision-pinned ViHealthBERT encodes {embedding["samples"]:,} unique visit texts in {embedding["total_chunks"]:,} independent segments, each with at most {embedding["max_length"]} tokens; all tokens are covered, and segment embeddings are combined by a token-count-weighted mean. This is not fine-tuning or cross-segment attention, and chunk order within a visit is not retained by the mean. The encoder's pretraining overlap with this dataset is unknown. The pinned encoder revision must be present in the local Hugging Face cache because the runner operates offline.</p>
 <p>Pooled scores from different outer folds can have different scales; confidence intervals are conditional on those fitted models. Comparing and selecting a winner on these folds is exploratory and requires independent validation.</p>
 {history_only_html}
 <h2>Sensitivity analysis: index time known</h2><img src="figures/model_comparison.svg" alt="AUROC and average precision by model"><div class="table">{table}</div>
 {ablation_html}
 <h2>History length: index-time-known models</h2><img src="figures/history_length.svg" alt="History length by label"><p>The y-axis is logarithmic. Subgroup results are descriptive; the multi-visit group has few positive samples.</p><div class="table">{stratumtable}</div>
 <h2>History-content overlap screening</h2><p>{cross} samples have an identical sequence of previous clinical text in another patient fold, ignoring elapsed-time gaps. This flag can arise from generic records and is not proof of the same patient. The following removes flagged held-out predictions after fitting; it is not a retrained duplicate-grouped evaluation.</p><div class="table">{overlaptable}</div>
 <h2>Source delivery</h2><p>Source-batch metadata is used only for auditing, never as a predictor. A reliable BN2-containing versus BN3-only holdout is not reported: after excluding shared patients one direction has just four negative training patients, and the reverse direction has only seven negative test samples. Source differences and missing longitudinal coverage limit transfer claims.</p><div class="table">{sourcetable}</div>
 <p>Descriptive OOF results for index-time-known models within source categories, without source-held-out training. Categories with one label are omitted. Class prevalences differ substantially, affecting AP; small categories yield unstable estimates.</p><div class="table">{source_metrics_table}</div>
 <h2>Selected hyperparameters</h2><div class="table">{selectedtable}</div>
 <p><a href="literature.html">Literature review and rationale</a> · <a href="model_summary.csv">Model summary</a> · <a href="fold_metrics.csv">Fold metrics</a> · <a href="history_length_metrics.csv">History-length subgroups</a> · <a href="audit/validation.json">Audit</a> · <a href="run.log">Run log</a>. Patient-level outputs and fold models are in restricted.</p>
 <h2>Reproduce</h2><pre>conda activate mimiciv
python -u tools/run_bachmai_history_prediction.py --config configs/bachmai_history_prediction.yaml --output results/bachmai_history_new_run
python tools/audit_bachmai_history_prediction.py --output results/bachmai_history_new_run
python tools/run_bachmai_history_no_gap.py --output results/bachmai_history_new_run
python tools/audit_bachmai_history_no_gap.py --output results/bachmai_history_new_run
python tools/run_bachmai_history_sequences_no_gap.py --output results/bachmai_history_new_run
python tools/audit_bachmai_history_sequences_no_gap.py --output results/bachmai_history_new_run
python tools/summarize_bachmai_history_only.py --output results/bachmai_history_new_run
python tools/report_bachmai_history_prediction.py --output results/bachmai_history_new_run</pre><p>Run ID: {html.escape(summary["run_id"])}</p></body></html>"""
    (root / "report.html").write_text(page)
    print("Report:", root / "report.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/bachmai_history_prediction_v1")
    p.add_argument("--config", default="configs/bachmai_history_prediction.yaml")
    a = p.parse_args()
    render(a.output, a.config)
