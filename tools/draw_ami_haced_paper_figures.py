#!/usr/bin/env python3
"""Recreate the paper's Figures 2 and 3 for the single AMI task.

Inputs are cached analysis tables. No model is rerun or modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
F1 = ROOT / "results/ami_haced_f1"
BEHAVIOUR = ROOT / "results/ami_haced_behaviour"
OUT = ROOT / "results/ami_haced_f1/paper_figures_ami"
HORIZONS = [7, 30, 90, 180, 365]
HORIZON_LABELS = ["7 d", "30 d", "90 d", "180 d", "365 d"]

# Paper palette: HACED is the emphasized rust line; baselines are lighter and
# dashed so all nine curves remain identifiable in the single-task figure.
HACED = "#b84300"
ACUTE = "#c45b26"
CHRONIC = "#4779a8"
NOTES = "#c45b26"
INK = "#202020"
GRID = "#c9d1db"

RUNS = [
    ("LSTM", ROOT / "results/sequence_ami_v2_1_existing_methods/exp01_lstm"),
    ("ODE-GAT", ROOT / "results/sequence_ami_v2_1_existing_methods/exp02_ode_gat"),
    ("ETHOS", ROOT / "results/sequence_ami_v2_1_existing_methods/exp03_ethos_corelike_cv"),
    ("HiTANet", ROOT / "results/sequence_ami_v2_1_existing_methods/exp04_hitanet"),
    ("GT-BEHRT", ROOT / "results/sequence_ami_v2_1_existing_methods/exp05_gt_behrt"),
    ("KEDGN", ROOT / "results/sequence_ami_v2_1_existing_methods/exp06_kedgn"),
    ("CARER", ROOT / "results/sequence_ami_v2_1_carer_existing_methods/exp02_carer_no_rationale"),
    ("TFT-BCE", ROOT / "results/sequence_ami_v2_1_additional_baselines/baseline_tft_bce"),
    ("HACED", ROOT / "results/sequence_ami_v2_1_haced_rank/exp21_haced_rank_no_historical"),
]
MODEL_STYLE = {
    "LSTM": ("#9bbf8a", "^"),
    "ODE-GAT": ("#9a83ad", "v"),
    "ETHOS": ("#d2a080", "D"),
    "HiTANet": ("#c5a84e", "X"),
    "GT-BEHRT": ("#8c9dbc", "<"),
    "KEDGN": ("#cf82a5", ">"),
    "CARER": ("#77aeb2", "P"),
    "TFT-BCE": ("#78b8d7", "s"),
    "HACED": (HACED, "o"),
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.edgecolor": "#737373",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Use the saved test metrics from the same AMI split for every paper
    # baseline.  This makes Figure 2 directly comparable to the paper's nine
    # model curves rather than showing HACED alone.
    performance_rows = []
    for model, run_dir in RUNS:
        path = run_dir / "results/test_metrics_by_horizon_fold_1.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing saved AMI test metrics for {model}: {path}")
        metrics = pd.read_csv(path)
        metrics["horizon"] = metrics.horizon.str.extract(r"(\d+)", expand=False).astype(int)
        metrics = metrics[metrics.horizon.isin(HORIZONS)]
        if set(metrics.horizon) != set(HORIZONS):
            raise ValueError(f"{model} does not have all five AMI horizons")
        for row in metrics.to_dict("records"):
            performance_rows.append(
                {
                    "model": model,
                    "horizon": int(row["horizon"]),
                    "n_observed": int(row["observed"]),
                    "n_positive": int(row["positive"]),
                    "prevalence": float(row["prevalence"]),
                    "AUPRC": float(row["AUPRC"]),
                    "AUC": float(row["AUC"]),
                    "Recall_at_FPR10": float(row["Recall_at_FPR_10"]),
                    "source": str(path.relative_to(ROOT)),
                }
            )
    performance = pd.DataFrame(performance_rows)
    expected_counts = {
        7: (50491, 1703),
        30: (45395, 1895),
        90: (40731, 2184),
        180: (36604, 2499),
        365: (31017, 2982),
    }
    for horizon, group in performance.groupby("horizon"):
        expected_n, expected_positive = expected_counts[horizon]
        if (
            group.n_observed.nunique() != 1
            or group.n_positive.nunique() != 1
            or int(group.n_observed.iloc[0]) != expected_n
            or int(group.n_positive.iloc[0]) != expected_positive
        ):
            raise ValueError(f"Baseline test cohorts differ at {horizon} days")

    gates = pd.read_csv(BEHAVIOUR / "tables/gate_behaviour.csv")
    gates["horizon"] = gates.horizon.astype(int)
    gates = gates.set_index("horizon").loc[HORIZONS].reset_index()
    gates["acute_mean"] = 1.0 - gates.chronic_mean
    gates["acute_p05"] = 1.0 - gates.chronic_p95
    gates["acute_p95"] = 1.0 - gates.chronic_p05

    # Preserve the parent notes-vs-structured split from the saved ablations,
    # then divide the structured share among its four child interventions in
    # proportion to each child's absolute score change for that sample.
    # This is a normalized sensitivity decomposition, not a causal attribution.
    xai_path = BEHAVIOUR / "restricted/test_xai.pkl"
    if not xai_path.exists():
        raise FileNotFoundError(f"Missing saved sample-level XAI interventions: {xai_path}")
    xai = pd.read_pickle(xai_path)
    xai = xai[(xai.split == "test") & xai.horizon.isin(HORIZONS)].copy()
    child_cols = {
        "icd_share": "delta_icd",
        "labs_share": "delta_labs",
        "demographics_share": "delta_demo",
        "time_share": "delta_time",
    }
    child_abs = xai[[*child_cols.values()]].abs()
    child_total = child_abs.sum(axis=1)
    if child_total.eq(0).any():
        raise ValueError("Cannot divide a structured parent share when child ablations are all zero")
    child_mix = child_abs.div(child_total, axis=0)
    modality_rows = []
    for horizon, group in xai.groupby("horizon", sort=True):
        idx = group.index
        row = {
            "horizon": int(horizon),
            "notes_share": float(group.share_notes.mean()),
            "structured_parent_share": float(group.share_structured.mean()),
            "n_observed": int(len(group)),
        }
        for col, score_col in child_cols.items():
            row[col] = float((group.share_structured * child_mix.loc[idx, score_col]).mean())
        modality_rows.append(row)
    modalities = pd.DataFrame(modality_rows).set_index("horizon").loc[HORIZONS].reset_index()
    return performance.sort_values(["model", "horizon"]), gates, modalities


def figure_02(performance: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), sharex=True)
    x = np.arange(len(HORIZONS))
    labels = ["7 d", "30 d", "90 d", "180 d", "365 d"]

    panels = [
        ("AUPRC", "AUPRC", (0.06, 0.33), [0.06, 0.12, 0.18, 0.24, 0.30]),
        ("Recall@FPR10", "Recall_at_FPR10", (0.27, 0.46), [0.28, 0.32, 0.36, 0.40, 0.44]),
    ]
    model_order = [name for name, _ in RUNS]
    for ax, (metric, column, ylim, yticks) in zip(axes, panels):
        for model in model_order:
            group = performance[performance.model == model].set_index("horizon").loc[HORIZONS]
            color, marker = MODEL_STYLE[model]
            highlighted = model == "HACED"
            ax.plot(
                x,
                group[column].to_numpy(),
                marker=marker,
                markersize=4.6 if highlighted else 3.7,
                linewidth=2.2 if highlighted else 1.15,
                linestyle="-" if highlighted else "--",
                color=color,
                markeredgecolor=color,
                alpha=1.0 if highlighted else 0.9,
                label=model,
                zorder=4 if highlighted else 2,
            )
        ax.set_title(metric, pad=9)
        ax.set_xticks(x, labels)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlabel("Prediction horizon")
        ax.grid(axis="y", color=GRID, linewidth=0.65, alpha=0.72)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("AUPRC")
    axes[1].set_ylabel("Recall")
    handles, labels_legend = axes[0].get_legend_handles_labels()
    handle_by_model = dict(zip(labels_legend, handles))
    labels_legend = ["HACED", "TFT-BCE", "LSTM", "ODE-GAT", "ETHOS", "CARER", "HiTANet", "GT-BEHRT", "KEDGN"]
    handles = [handle_by_model[name] for name in labels_legend]
    fig.legend(handles, labels_legend, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.015), columnspacing=1.4, handlelength=2.2)
    fig.suptitle("Per-horizon performance · AMI", fontsize=15, fontweight="bold", y=1.02)
    fig.text(
        0.5,
        -0.105,
        "Observed AMI test labels · Recall@FPR10 is interpolated from each model's test ROC curve",
        ha="center",
        color="#526174",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.15, 1, 0.95), w_pad=2.3)
    return fig


def figure_03(gates: pd.DataFrame, modalities: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharex=True)
    x = np.arange(len(HORIZONS))
    width = 0.32
    labels = ["7 d", "30 d", "90 d", "180 d", "365 d"]

    # Panel A: gate split. Whiskers are test-sample P5–P95 ranges, not CIs.
    ax = axes[0]
    ax.bar(x - width / 2, gates.acute_mean, width, color=ACUTE, label="Acute stream", zorder=2)
    ax.bar(x + width / 2, gates.chronic_mean, width, color=CHRONIC, label="Chronic stream", zorder=2)
    ax.errorbar(
        x - width / 2,
        gates.acute_mean,
        yerr=np.vstack(
            [gates.acute_mean - gates.acute_p05, gates.acute_p95 - gates.acute_mean]
        ),
        fmt="none",
        ecolor=INK,
        elinewidth=0.75,
        capsize=2.5,
        zorder=3,
    )
    ax.errorbar(
        x + width / 2,
        gates.chronic_mean,
        yerr=np.vstack(
            [gates.chronic_mean - gates.chronic_p05, gates.chronic_p95 - gates.chronic_mean]
        ),
        fmt="none",
        ecolor=INK,
        elinewidth=0.75,
        capsize=2.5,
        zorder=3,
    )
    ax.set_title("(a) Acute–chronic gate share", pad=10)
    ax.set_ylabel("Mean gate share")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="upper center", frameon=False, ncol=2, fontsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.65, alpha=0.72)
    ax.set_axisbelow(True)

    # Panel B: preserve the notes/structured parent split from the paper figure,
    # and show the structured parent as its four score-sensitivity sub-blocks.
    ax = axes[1]
    stacks = [
        ("notes_share", "Notes", NOTES, "white"),
        ("icd_share", "ICD", "#4779a8", "white"),
        ("labs_share", "Labs", "#8db5a7", INK),
        ("demographics_share", "Demographics", "#d5b968", INK),
        ("time_share", "Time", "#9a92ad", INK),
    ]
    bottom = np.zeros(len(HORIZONS))
    for col, label, color, text_color in stacks:
        values = modalities.set_index("horizon").loc[HORIZONS, col].to_numpy()
        bars = ax.bar(x, values, width=0.58, bottom=bottom, color=color, label=label, zorder=2)
        for bar, value, base in zip(bars, values, bottom):
            if value >= 0.045:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    base + value / 2,
                    f"{value:.0%}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8,
                    fontweight="bold",
                )
        bottom += values
    ax.set_title("(b) Normalized modality contribution", pad=10)
    ax.set_ylabel("Mean share of absolute score change")
    ax.set_ylim(0, 1.22)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="upper center", frameon=False, ncol=3, fontsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.65, alpha=0.72)
    ax.set_axisbelow(True)

    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_xlabel("Prediction horizon")
    fig.suptitle("Horizon-aware evidence behavior · AMI", fontsize=15, fontweight="bold", y=1.03)
    fig.text(
        0.5,
        -0.035,
        "Gate whiskers: sample P5–P95 (not CI). Structured share is divided by relative child-ablation changes; descriptive, not causal.",
        ha="center",
        color="#526174",
        fontsize=8.6,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.96), w_pad=2.7)
    return fig


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{stem}.{extension}", dpi=300, bbox_inches="tight", facecolor="white")


def main() -> None:
    setup_style()
    performance, gates, modalities = load_data()
    fig2 = figure_02(performance)
    fig3 = figure_03(gates, modalities)
    save_figure(fig2, "figure_02_per_horizon_performance")
    save_figure(fig3, "figure_03_horizon_evidence_behavior")
    with PdfPages(OUT / "ami_haced_figures_02_03.pdf") as pdf:
        pdf.savefig(fig2, bbox_inches="tight")
        pdf.savefig(fig3, bbox_inches="tight")
    plt.close(fig2)
    plt.close(fig3)

    performance.to_csv(OUT / "figure_02_data.csv", index=False)
    evidence_out = gates[
        ["horizon", "acute_mean", "acute_p05", "acute_p95", "chronic_mean", "chronic_p05", "chronic_p95"]
    ].merge(modalities, on="horizon", validate="one_to_one")
    evidence_out.to_csv(OUT / "figure_03_data.csv", index=False)
    paper_macro = {}
    for model, group in performance.groupby("model"):
        paper_macro[model] = {
            "AUPRC": float(group.AUPRC.mean()),
            "AUC": float(group.AUC.mean()),
            "Recall_at_FPR10": float(group.Recall_at_FPR10.mean()),
        }
    (OUT / "figure_notes.json").write_text(
        json.dumps(
            {
                "figure_02": {
                    "metric_source": "Saved test_metrics_by_horizon_fold_1.csv for all eight paper baselines and HACED",
                    "recall_at_fpr10": "The repository metric implementation interpolates each model's held-out test ROC curve at FPR=0.10; this is a threshold-independent ROC operating-point metric.",
                    "models": [name for name, _ in RUNS],
                    "macro_values_from_horizon_rows": paper_macro,
                    "note": "Metrics use observed labels only. Each model is evaluated on the same test admission rows at each horizon.",
                },
                "figure_03": {
                    "gate_source": "Test gate means and empirical P5-P95 from behavior analysis",
                    "parent_modality_source": "Sample-level normalized absolute score-change shares for notes and all structured inputs",
                    "structured_children": "The structured parent share is allocated across ICD, labs, demographics, and time in proportion to their absolute child-ablation score changes within each observed test sample.",
                    "n_observed_by_horizon": {str(int(r.horizon)): int(r.n_observed) for r in modalities.itertuples()},
                    "note": "Child shares describe checkpoint sensitivity, are not additive causal effects, and should not be interpreted as learned causal attribution.",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote figures and source tables to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
