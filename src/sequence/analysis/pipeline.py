from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from .loader import PredictionRepository, SequenceFeatureStore


@dataclass
class SequenceAnalysisConfig:
    results_root: str | Path = "results_sequence"
    experiments: list[str] = field(
        default_factory=lambda: [
            "exp01_lstm",
            "exp02_ode_gat",
            "exp03_ethos_supervised_cv",
            "exp04_ethos_corelike_cv",
        ]
    )
    output_dir: str | Path = "results_sequence/analysis"
    sequence_npz: str | Path | None = "data/sequence/sequence_data.npz"
    class_labels: tuple[int, ...] = (0, 1, 2)
    class_names: tuple[str, ...] = ("Class0", "Class1", "Class2")
    high_conf_threshold: float = 0.8
    hardest_top_k: int = 300
    pca_max_points: int | None = None
    random_state: int = 42


class SequenceAnalysisPipeline:
    def __init__(self, config: SequenceAnalysisConfig):
        self.cfg = config
        self.results_root = Path(config.results_root)
        self.output_dir = Path(config.output_dir)

        self.metrics_dir = self.output_dir / "metrics"
        self.tables_dir = self.output_dir / "tables"
        self.plots_dir = self.output_dir / "plots"
        self.confusion_dir = self.plots_dir / "confusion"
        self.history_dir = self.plots_dir / "history"
        self.confidence_dir = self.plots_dir / "confidence"
        self.disagreement_dir = self.plots_dir / "disagreement"
        self.pca_dir = self.plots_dir / "pca"

        self.repo = PredictionRepository(self.results_root, self.cfg.experiments)
        self.feature_store = SequenceFeatureStore(self.cfg.sequence_npz)

    def run(self) -> None:
        self._ensure_dirs()
        exp_frames = self.repo.load_all()
        exp_frames = self._rebuild_error_types(exp_frames)
        exp_frames = self._attach_history_lengths(exp_frames)

        overall_df, per_class_df, fold_df = self._build_metric_tables(exp_frames)
        overall_df.to_csv(self.metrics_dir / "overall_metrics_oof.csv", index=False)
        per_class_df.to_csv(self.metrics_dir / "per_class_metrics_oof.csv", index=False)
        fold_df.to_csv(self.metrics_dir / "fold_metrics.csv", index=False)

        for exp_name, df in exp_frames.items():
            df.to_csv(self.tables_dir / f"{exp_name}_oof_predictions.csv", index=False)
            self._save_error_taxonomy(exp_name, df)
            self._plot_confusion_suite(exp_name, df)
            self._plot_confidence_distribution(exp_name, df)
            self._plot_error_pair_heatmap(exp_name, df)
            if "history_length" in df.columns:
                self._save_history_tables(exp_name, df)
                self._plot_history_error_heatmap(exp_name, df)

        comparison_df = self._build_comparison_table(exp_frames)
        comparison_df.to_csv(self.tables_dir / "comparison_wide.csv", index=False)
        self._save_casebooks(comparison_df)
        self._save_disagreement(comparison_df)

        if self.feature_store.available:
            self._run_pca(comparison_df)

    def _ensure_dirs(self) -> None:
        for d in [
            self.output_dir,
            self.metrics_dir,
            self.tables_dir,
            self.plots_dir,
            self.confusion_dir,
            self.history_dir,
            self.confidence_dir,
            self.disagreement_dir,
            self.pca_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

    def _rebuild_error_types(self, exp_frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        thr = float(self.cfg.high_conf_threshold)
        for exp_name, df in exp_frames.items():
            x = df.copy()
            x["is_high_conf"] = (x["confidence"] >= thr).astype(np.int64)
            x["error_type"] = np.where(
                x["correct"] == 1,
                "correct",
                np.where(x["is_high_conf"] == 1, "wrong_high_conf", "wrong_low_conf"),
            )
            out[exp_name] = x
        return out

    def _attach_history_lengths(self, exp_frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        if not self.feature_store.available:
            return exp_frames
        length_df = self.feature_store.load_history_lengths()
        out: dict[str, pd.DataFrame] = {}
        for exp_name, df in exp_frames.items():
            merged = df.merge(length_df, on="idx", how="left")
            out[exp_name] = merged
        return out

    def _build_metric_tables(
        self, exp_frames: dict[str, pd.DataFrame]
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        overall_rows: list[dict] = []
        per_class_rows: list[dict] = []
        fold_rows: list[dict] = []

        for exp_name, df in exp_frames.items():
            summary = self._compute_metric_bundle(df)
            overall_rows.append({"experiment": exp_name, **summary["overall"]})

            for cls, p, r, f1, sup in zip(
                self.cfg.class_labels,
                summary["per_class"]["precision"],
                summary["per_class"]["recall"],
                summary["per_class"]["f1"],
                summary["per_class"]["support"],
            ):
                per_class_rows.append(
                    {
                        "experiment": exp_name,
                        "class_label": cls,
                        "class_name": self._class_name(cls),
                        "precision": p,
                        "recall": r,
                        "f1": f1,
                        "support": sup,
                    }
                )

            for fold_id, fold_df in df.groupby("fold"):
                fold_summary = self._compute_metric_bundle(fold_df)["overall"]
                fold_rows.append(
                    {
                        "experiment": exp_name,
                        "fold": int(fold_id),
                        **fold_summary,
                    }
                )

        overall_df = pd.DataFrame(overall_rows)
        per_class_df = pd.DataFrame(per_class_rows)
        fold_df = pd.DataFrame(fold_rows)
        return overall_df, per_class_df, fold_df

    def _compute_metric_bundle(self, df: pd.DataFrame) -> dict:
        y_true = df["y_true"].to_numpy(dtype=np.int64)
        y_pred = df["y_pred"].to_numpy(dtype=np.int64)
        y_prob = df[["prob_0", "prob_1", "prob_2"]].to_numpy(dtype=np.float32)

        auc = self._safe_auc(y_true, y_prob)
        overall = {
            "n_samples": int(len(df)),
            "auc_macro_ovr": auc,
            "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "error_rate": float((y_true != y_pred).mean()),
            "high_conf_error_rate": float(
                ((y_true != y_pred) & (df["confidence"].to_numpy() >= self.cfg.high_conf_threshold)).mean()
            ),
        }

        p, r, f1, support = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(self.cfg.class_labels),
            average=None,
            zero_division=0,
        )
        per_class = {
            "precision": p,
            "recall": r,
            "f1": f1,
            "support": support,
        }
        return {"overall": overall, "per_class": per_class}

    @staticmethod
    def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        try:
            return float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        except Exception:
            return 0.0

    def _plot_confusion_suite(self, exp_name: str, df: pd.DataFrame) -> None:
        y_true = df["y_true"].to_numpy(dtype=np.int64)
        y_pred = df["y_pred"].to_numpy(dtype=np.int64)
        labels = list(self.cfg.class_labels)
        names = [self._class_name(c) for c in labels]

        cm_raw = confusion_matrix(y_true, y_pred, labels=labels)
        cm_true = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
        cm_pred = confusion_matrix(y_true, y_pred, labels=labels, normalize="pred")

        pd.DataFrame(cm_raw, index=names, columns=names).to_csv(
            self.metrics_dir / f"{exp_name}_cm_raw.csv"
        )
        pd.DataFrame(cm_true, index=names, columns=names).to_csv(
            self.metrics_dir / f"{exp_name}_cm_row_norm.csv"
        )
        pd.DataFrame(cm_pred, index=names, columns=names).to_csv(
            self.metrics_dir / f"{exp_name}_cm_col_norm.csv"
        )

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        self._draw_heatmap(cm_raw, names, names, axes[0], "Raw Count", fmt="d")
        self._draw_heatmap(cm_true, names, names, axes[1], "Row-Normalized", fmt=".2f")
        self._draw_heatmap(cm_pred, names, names, axes[2], "Col-Normalized", fmt=".2f")
        fig.suptitle(f"Confusion Matrices - {exp_name}", fontsize=12)
        fig.tight_layout()
        fig.savefig(self.confusion_dir / f"{exp_name}_confusion_suite.png", dpi=220)
        plt.close(fig)

    @staticmethod
    def _draw_heatmap(
        matrix: np.ndarray,
        xticklabels: list[str],
        yticklabels: list[str],
        ax: plt.Axes,
        title: str,
        fmt: str,
    ) -> None:
        sns.heatmap(
            matrix,
            annot=True,
            fmt=fmt,
            cmap="Blues",
            xticklabels=xticklabels,
            yticklabels=yticklabels,
            cbar=True,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    def _plot_confidence_distribution(self, exp_name: str, df: pd.DataFrame) -> None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.histplot(
            data=df,
            x="confidence",
            hue="correct",
            bins=30,
            stat="density",
            common_norm=False,
            palette={0: "#D62728", 1: "#1F77B4"},
            ax=ax,
            alpha=0.45,
        )
        ax.axvline(self.cfg.high_conf_threshold, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"Confidence Distribution (Correct vs Wrong) - {exp_name}")
        ax.set_xlabel("Confidence = max(prob_0, prob_1, prob_2)")
        ax.set_ylabel("Density")
        fig.tight_layout()
        fig.savefig(self.confidence_dir / f"{exp_name}_confidence_hist.png", dpi=220)
        plt.close(fig)

        conf_stats = (
            df.groupby(["error_type"])["confidence"]
            .agg(["count", "mean", "std", "min", "max"])
            .reset_index()
        )
        conf_stats.to_csv(self.metrics_dir / f"{exp_name}_confidence_stats.csv", index=False)

    def _save_error_taxonomy(self, exp_name: str, df: pd.DataFrame) -> None:
        by_pair = (
            df.groupby(["y_true", "y_pred"], as_index=False)
            .agg(
                count=("idx", "count"),
                mean_confidence=("confidence", "mean"),
                mean_margin=("margin", "mean"),
            )
            .sort_values("count", ascending=False)
        )
        by_pair.to_csv(self.metrics_dir / f"{exp_name}_error_pair_counts.csv", index=False)

        by_type = (
            df.groupby(["error_type"], as_index=False)
            .agg(
                count=("idx", "count"),
                ratio=("idx", lambda s: len(s) / len(df)),
                mean_confidence=("confidence", "mean"),
                mean_margin=("margin", "mean"),
            )
            .sort_values("count", ascending=False)
        )
        by_type.to_csv(self.metrics_dir / f"{exp_name}_error_type_summary.csv", index=False)

        wrong_df = df[df["correct"] == 0].copy()
        wrong_df = wrong_df.sort_values(["confidence", "margin"], ascending=[False, False])
        wrong_df.head(self.cfg.hardest_top_k).to_csv(
            self.tables_dir / f"{exp_name}_top_high_conf_wrong.csv",
            index=False,
        )

    def _plot_error_pair_heatmap(self, exp_name: str, df: pd.DataFrame) -> None:
        labels = list(self.cfg.class_labels)
        names = [self._class_name(c) for c in labels]
        cm_true = confusion_matrix(
            df["y_true"].to_numpy(dtype=np.int64),
            df["y_pred"].to_numpy(dtype=np.int64),
            labels=labels,
            normalize="true",
        )
        fig, ax = plt.subplots(figsize=(5.5, 4.8))
        sns.heatmap(
            cm_true,
            annot=True,
            fmt=".2f",
            cmap="OrRd",
            xticklabels=names,
            yticklabels=names,
            cbar=True,
            ax=ax,
        )
        ax.set_title(f"Per-Class Prediction Distribution - {exp_name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        fig.tight_layout()
        fig.savefig(self.confusion_dir / f"{exp_name}_error_pair_row_norm.png", dpi=220)
        plt.close(fig)

    def _save_history_tables(self, exp_name: str, df: pd.DataFrame) -> None:
        x = df.copy()
        x["history_bin"] = self._history_bins(x["history_length"])

        acc_bin = (
            x.groupby("history_bin", observed=False)["correct"]
            .agg(["count", "mean"])
            .rename(columns={"mean": "accuracy"})
            .reset_index()
        )
        acc_bin.to_csv(self.metrics_dir / f"{exp_name}_history_bin_accuracy.csv", index=False)

        cls_recall = (
            x.groupby(["history_bin", "y_true"], observed=False)["correct"]
            .mean()
            .reset_index()
            .rename(columns={"correct": "recall_by_true_class"})
        )
        cls_recall["class_name"] = cls_recall["y_true"].map(self._class_name)
        cls_recall.to_csv(self.metrics_dir / f"{exp_name}_history_bin_class_recall.csv", index=False)

    def _plot_history_error_heatmap(self, exp_name: str, df: pd.DataFrame) -> None:
        x = df.copy()
        x["history_bin"] = self._history_bins(x["history_length"])
        pivot = (
            x.groupby(["y_true", "history_bin"], observed=False)["correct"]
            .mean()
            .reset_index()
            .pivot(index="y_true", columns="history_bin", values="correct")
        )
        if pivot.empty:
            return

        ordered_rows = [c for c in self.cfg.class_labels if c in pivot.index]
        pivot = pivot.loc[ordered_rows]
        pivot.index = [self._class_name(i) for i in pivot.index]

        fig, ax = plt.subplots(figsize=(8.2, 4.4))
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".2f",
            cmap="YlGnBu",
            cbar=True,
            ax=ax,
        )
        ax.set_title(f"Accuracy by True Class x History Length - {exp_name}")
        ax.set_xlabel("History Length Bin")
        ax.set_ylabel("True Class")
        fig.tight_layout()
        fig.savefig(self.history_dir / f"{exp_name}_history_class_heatmap.png", dpi=220)
        plt.close(fig)

    def _build_comparison_table(self, exp_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
        experiments = list(exp_frames.keys())
        idx_sets = [set(df["idx"].tolist()) for df in exp_frames.values()]
        common_idx = sorted(set.intersection(*idx_sets)) if idx_sets else []
        if not common_idx:
            raise ValueError("No common idx across experiments; cannot build comparison table.")

        first_exp = experiments[0]
        base_cols = ["idx", "y_true", "subject_id", "hadm_id", "admittime", "stroke_label", "history_length"]
        available_cols = [c for c in base_cols if c in exp_frames[first_exp].columns]
        base = exp_frames[first_exp][available_cols].copy()
        base = base[base["idx"].isin(common_idx)].drop_duplicates(subset=["idx"])

        for exp_name in experiments:
            cols = [
                "idx",
                "y_pred",
                "prob_0",
                "prob_1",
                "prob_2",
                "confidence",
                "margin",
                "correct",
                "fold",
                "error_type",
            ]
            sub = exp_frames[exp_name][cols].copy()
            sub = sub[sub["idx"].isin(common_idx)].drop_duplicates(subset=["idx"])
            sub = sub.rename(columns={c: f"{exp_name}__{c}" for c in cols if c != "idx"})
            base = base.merge(sub, on="idx", how="inner")

        pred_cols = [f"{e}__y_pred" for e in experiments]
        correct_cols = [f"{e}__correct" for e in experiments]
        conf_cols = [f"{e}__confidence" for e in experiments]

        base["n_models_correct"] = base[correct_cols].sum(axis=1)
        base["all_correct"] = (base["n_models_correct"] == len(experiments)).astype(np.int64)
        base["all_wrong"] = (base["n_models_correct"] == 0).astype(np.int64)
        base["n_unique_pred"] = base[pred_cols].nunique(axis=1)
        base["has_disagreement"] = (base["n_unique_pred"] > 1).astype(np.int64)
        base["mean_confidence"] = base[conf_cols].mean(axis=1)
        return base

    def _save_casebooks(self, comparison_df: pd.DataFrame) -> None:
        experiments = list(self.cfg.experiments)
        conf_cols = [f"{e}__confidence" for e in experiments]

        hardest = comparison_df.sort_values(
            by=["n_models_correct", "mean_confidence"],
            ascending=[True, False],
        ).head(self.cfg.hardest_top_k)
        easiest = comparison_df.sort_values(
            by=["n_models_correct", "mean_confidence"],
            ascending=[False, False],
        ).head(self.cfg.hardest_top_k)

        hardest.to_csv(self.tables_dir / "casebook_hardest_samples.csv", index=False)
        easiest.to_csv(self.tables_dir / "casebook_easiest_samples.csv", index=False)

        summary = {
            "n_samples": int(len(comparison_df)),
            "all_correct_rate": float(comparison_df["all_correct"].mean()),
            "all_wrong_rate": float(comparison_df["all_wrong"].mean()),
            "any_disagreement_rate": float(comparison_df["has_disagreement"].mean()),
            "mean_n_models_correct": float(comparison_df["n_models_correct"].mean()),
            "mean_confidence_global": float(comparison_df[conf_cols].mean(axis=1).mean()),
        }
        pd.DataFrame([summary]).to_csv(self.metrics_dir / "cross_model_casebook_summary.csv", index=False)

    def _save_disagreement(self, comparison_df: pd.DataFrame) -> None:
        experiments = list(self.cfg.experiments)
        pred_cols = {exp: f"{exp}__y_pred" for exp in experiments}

        mat = np.zeros((len(experiments), len(experiments)), dtype=np.float32)
        for i, exp_i in enumerate(experiments):
            for j, exp_j in enumerate(experiments):
                if i == j:
                    mat[i, j] = 0.0
                else:
                    mat[i, j] = float(
                        (comparison_df[pred_cols[exp_i]] != comparison_df[pred_cols[exp_j]]).mean()
                    )

        dis_df = pd.DataFrame(mat, index=experiments, columns=experiments)
        dis_df.to_csv(self.metrics_dir / "pairwise_disagreement_rate.csv")

        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        sns.heatmap(dis_df, annot=True, fmt=".3f", cmap="magma_r", cbar=True, ax=ax)
        ax.set_title("Pairwise Prediction Disagreement Rate")
        fig.tight_layout()
        fig.savefig(self.disagreement_dir / "pairwise_disagreement_heatmap.png", dpi=220)
        plt.close(fig)

    def _run_pca(self, comparison_df: pd.DataFrame) -> None:
        feat_df = self.feature_store.build_pca_features()
        merged = comparison_df.merge(feat_df, on="idx", how="inner")
        if merged.empty:
            return

        n_before = len(merged)
        if self.cfg.pca_max_points is not None and len(merged) > self.cfg.pca_max_points:
            merged = merged.sample(self.cfg.pca_max_points, random_state=self.cfg.random_state)

        feat_cols = [c for c in merged.columns if c.startswith("f_")]
        x = merged[feat_cols].to_numpy(dtype=np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x_scaled = StandardScaler().fit_transform(x)

        pca = PCA(n_components=2, random_state=self.cfg.random_state)
        coords = pca.fit_transform(x_scaled)
        merged["pc1"] = coords[:, 0]
        merged["pc2"] = coords[:, 1]
        merged["pca_explained_var_ratio"] = pca.explained_variance_ratio_.sum()
        merged.to_csv(self.tables_dir / "pca_projection_samples.csv", index=False)

        self._plot_pca_true_class(merged, n_before)
        for exp in self.cfg.experiments:
            self._plot_pca_correctness(merged, exp, n_before)

    def _plot_pca_true_class(self, df: pd.DataFrame, n_total: int) -> None:
        fig, ax = plt.subplots(figsize=(7.8, 6.2))
        sns.scatterplot(
            data=df,
            x="pc1",
            y="pc2",
            hue="y_true",
            palette="tab10",
            s=12,
            alpha=0.45,
            linewidth=0,
            ax=ax,
        )
        var = float(df["pca_explained_var_ratio"].iloc[0])
        ax.set_title(f"PCA of Sequence Features by True Class (explained={var:.3f}, n={len(df)}/{n_total})")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        fig.tight_layout()
        fig.savefig(self.pca_dir / "pca_true_class.png", dpi=220)
        plt.close(fig)

    def _plot_pca_correctness(self, df: pd.DataFrame, exp: str, n_total: int) -> None:
        col = f"{exp}__correct"
        if col not in df.columns:
            return
        fig, ax = plt.subplots(figsize=(7.8, 6.2))
        sns.scatterplot(
            data=df,
            x="pc1",
            y="pc2",
            hue=col,
            palette={0: "#D62728", 1: "#1F77B4"},
            s=12,
            alpha=0.45,
            linewidth=0,
            ax=ax,
        )
        var = float(df["pca_explained_var_ratio"].iloc[0])
        ax.set_title(f"PCA Correctness - {exp} (explained={var:.3f}, n={len(df)}/{n_total})")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        fig.tight_layout()
        fig.savefig(self.pca_dir / f"pca_correctness_{exp}.png", dpi=220)
        plt.close(fig)

    def _history_bins(self, series: Iterable[int]) -> pd.Categorical:
        bins = [0, 1, 2, 3, 5, 8, 13, 21]
        labels = ["1", "2", "3", "4-5", "6-8", "9-13", "14-20"]
        return pd.cut(series, bins=bins, labels=labels, include_lowest=True, right=True)

    def _class_name(self, cls: int) -> str:
        idx = int(cls)
        if idx < 0 or idx >= len(self.cfg.class_names):
            return str(idx)
        return self.cfg.class_names[idx]
