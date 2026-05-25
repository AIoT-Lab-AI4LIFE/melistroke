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

from src.sequence.classification_utils import default_class_names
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
    feature_dist_top_k: int = 12
    feature_dist_plot_max_points: int | None = 8000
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
        self.feature_dist_dir = self.plots_dir / "feature_distribution"

        self.repo = PredictionRepository(self.results_root, self.cfg.experiments)
        self.feature_store = SequenceFeatureStore(self.cfg.sequence_npz)

    def run(self) -> None:
        self._ensure_dirs()
        exp_frames = self.repo.load_all()
        self._maybe_align_class_config(exp_frames)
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
            self._run_feature_distribution(comparison_df)
            self._run_pca(comparison_df)

    def _maybe_align_class_config(self, exp_frames: dict[str, pd.DataFrame]) -> None:
        inferred_classes = 0
        for df in exp_frames.values():
            prob_cols = self._probability_columns(df)
            inferred_classes = max(inferred_classes, len(prob_cols))
            if not df.empty:
                inferred_classes = max(
                    inferred_classes,
                    int(max(df["y_true"].max(), df["y_pred"].max())) + 1,
                )

        if inferred_classes <= 0:
            return

        if tuple(range(inferred_classes)) != tuple(self.cfg.class_labels):
            self.cfg.class_labels = tuple(range(inferred_classes))
        if len(self.cfg.class_names) != inferred_classes:
            self.cfg.class_names = tuple(default_class_names(inferred_classes)[:inferred_classes])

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
            self.feature_dist_dir,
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
        y_prob = df[self._probability_columns(df)].to_numpy(dtype=np.float32)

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

    def _safe_auc(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        try:
            if len(self.cfg.class_labels) == 2:
                if y_prob.shape[1] < 2 or np.unique(y_true).size < 2:
                    return 0.0
                return float(roc_auc_score(y_true, y_prob[:, 1]))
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
        ax.set_xlabel("Confidence = max(prob_i)")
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
            prob_cols = self._probability_columns(exp_frames[exp_name])
            cols = ["idx", "y_pred", *prob_cols, "confidence", "margin", "correct", "fold", "error_type"]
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

    def _run_feature_distribution(self, comparison_df: pd.DataFrame) -> None:
        feat_df = self.feature_store.build_pca_features()
        merged = comparison_df.merge(feat_df, on="idx", how="inner")
        if merged.empty:
            return

        feat_cols = [c for c in merged.columns if c.startswith("f_")]
        if not feat_cols:
            return

        y_true = merged["y_true"].to_numpy(dtype=np.int64)
        score_rows: list[dict] = []
        for feat in feat_cols:
            values = merged[feat].to_numpy(dtype=np.float32)
            mask = np.isfinite(values)
            if mask.sum() < 5:
                continue
            vals = values[mask]
            y = y_true[mask]
            score_rows.append(
                {
                    "feature": feat,
                    "class_separation_score": self._class_separation_score(vals, y),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "q05": float(np.quantile(vals, 0.05)),
                    "q50": float(np.quantile(vals, 0.50)),
                    "q95": float(np.quantile(vals, 0.95)),
                }
            )

        if not score_rows:
            return

        score_df = pd.DataFrame(score_rows).sort_values(
            "class_separation_score", ascending=False
        )
        score_df.to_csv(self.metrics_dir / "feature_class_separation_scores.csv", index=False)

        top_k = max(1, int(self.cfg.feature_dist_top_k))
        top_features = score_df["feature"].head(top_k).tolist()
        plot_df = self._sample_for_plot(merged)

        self._save_top_feature_class_summary(plot_df, top_features)
        self._plot_feature_distribution_by_true_class(plot_df, top_features)
        if "history_length" in merged.columns:
            history_full_df = merged.copy()
            history_full_df["history_bin"] = self._history_bins(history_full_df["history_length"])
            history_full_df = history_full_df.dropna(subset=["history_bin"])
            if not history_full_df.empty:
                self._save_feature_history_bin_summary(history_full_df, top_features)
                history_plot_df = self._sample_for_plot(history_full_df)
                self._plot_feature_distribution_by_history_bin(history_plot_df, top_features)
                self._plot_feature_history_bin_zscore_heatmap(history_full_df, top_features)

        effect_tables: list[pd.DataFrame] = []
        for exp in self.cfg.experiments:
            correct_col = f"{exp}__correct"
            if correct_col not in plot_df.columns:
                continue
            exp_effect_df = self._build_feature_shift_table(merged, exp, top_features)
            if exp_effect_df.empty:
                continue
            exp_effect_df.to_csv(
                self.metrics_dir / f"{exp}_feature_correct_wrong_shift.csv",
                index=False,
            )
            effect_tables.append(exp_effect_df)
            self._plot_feature_distribution_by_correctness(plot_df, exp, exp_effect_df)

        if effect_tables:
            all_effects = pd.concat(effect_tables, ignore_index=True)
            pivot = all_effects.pivot(
                index="feature",
                columns="experiment",
                values="cohens_d_correct_minus_wrong",
            )
            pivot = pivot.reindex(top_features)
            pivot.to_csv(
                self.metrics_dir / "feature_correct_wrong_effectsize_matrix.csv"
            )
            self._plot_feature_effectsize_heatmap(pivot)

    def _class_separation_score(self, values: np.ndarray, y_true: np.ndarray) -> float:
        overall_mean = float(np.mean(values))
        between = 0.0
        within = 0.0
        for cls in self.cfg.class_labels:
            cls_vals = values[y_true == int(cls)]
            if len(cls_vals) == 0:
                continue
            cls_mean = float(np.mean(cls_vals))
            between += len(cls_vals) * (cls_mean - overall_mean) ** 2
            within += float(np.sum((cls_vals - cls_mean) ** 2))
        return float(between / (within + 1e-8))

    def _sample_for_plot(self, df: pd.DataFrame) -> pd.DataFrame:
        max_points = self.cfg.feature_dist_plot_max_points
        if max_points is None or len(df) <= int(max_points):
            return df
        return df.sample(int(max_points), random_state=self.cfg.random_state)

    def _save_top_feature_class_summary(
        self, df: pd.DataFrame, top_features: list[str]
    ) -> None:
        rows: list[dict] = []
        for feat in top_features:
            for cls in self.cfg.class_labels:
                cls_df = df[df["y_true"] == int(cls)]
                if cls_df.empty:
                    continue
                vals = cls_df[feat].to_numpy(dtype=np.float32)
                vals = vals[np.isfinite(vals)]
                if len(vals) == 0:
                    continue
                rows.append(
                    {
                        "feature": feat,
                        "class_label": int(cls),
                        "class_name": self._class_name(int(cls)),
                        "count": int(len(vals)),
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals)),
                        "q25": float(np.quantile(vals, 0.25)),
                        "q50": float(np.quantile(vals, 0.50)),
                        "q75": float(np.quantile(vals, 0.75)),
                    }
                )
        if rows:
            pd.DataFrame(rows).to_csv(
                self.metrics_dir / "feature_topk_class_distribution_summary.csv",
                index=False,
            )

    def _plot_feature_distribution_by_true_class(
        self, df: pd.DataFrame, top_features: list[str]
    ) -> None:
        if not top_features:
            return
        ncols = 3
        nrows = int(np.ceil(len(top_features) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows))
        axes = np.atleast_1d(axes).ravel()

        for i, feat in enumerate(top_features):
            ax = axes[i]
            sub = df[["y_true", feat]].dropna()
            if sub.empty:
                ax.set_visible(False)
                continue
            sub = sub.copy()
            sub["true_class"] = sub["y_true"].map(self._class_name)
            sns.boxplot(
                data=sub,
                x="true_class",
                y=feat,
                ax=ax,
                showfliers=False,
                color="#4C72B0",
            )
            ax.set_title(f"{feat} by True Class")
            ax.set_xlabel("True Class")
            ax.set_ylabel(feat)
            ax.tick_params(axis="x", rotation=20)

        for j in range(len(top_features), len(axes)):
            axes[j].set_visible(False)

        fig.suptitle("Top Feature Distributions by True Class", fontsize=12)
        fig.tight_layout()
        fig.savefig(
            self.feature_dist_dir / "top_features_by_true_class.png",
            dpi=220,
        )
        plt.close(fig)

    def _save_feature_history_bin_summary(
        self, df: pd.DataFrame, top_features: list[str]
    ) -> None:
        if not top_features:
            return

        ordered_bins = self._history_bin_labels()
        x = df.copy()
        x["history_bin"] = x["history_bin"].astype(str)
        x = x[x["history_bin"].isin(ordered_bins)]
        if x.empty:
            return

        rows_overall: list[dict] = []
        rows_by_class: list[dict] = []
        for feat in top_features:
            for hist_bin in ordered_bins:
                bin_df = x[x["history_bin"] == hist_bin]
                vals = bin_df[feat].to_numpy(dtype=np.float32)
                vals = vals[np.isfinite(vals)]
                if len(vals) == 0:
                    continue
                rows_overall.append(
                    {
                        "feature": feat,
                        "history_bin": hist_bin,
                        "count": int(len(vals)),
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals)),
                        "q25": float(np.quantile(vals, 0.25)),
                        "q50": float(np.quantile(vals, 0.50)),
                        "q75": float(np.quantile(vals, 0.75)),
                    }
                )
                for cls in self.cfg.class_labels:
                    cls_df = bin_df[bin_df["y_true"] == int(cls)]
                    cls_vals = cls_df[feat].to_numpy(dtype=np.float32)
                    cls_vals = cls_vals[np.isfinite(cls_vals)]
                    if len(cls_vals) == 0:
                        continue
                    rows_by_class.append(
                        {
                            "feature": feat,
                            "history_bin": hist_bin,
                            "class_label": int(cls),
                            "class_name": self._class_name(int(cls)),
                            "count": int(len(cls_vals)),
                            "mean": float(np.mean(cls_vals)),
                            "std": float(np.std(cls_vals)),
                            "q25": float(np.quantile(cls_vals, 0.25)),
                            "q50": float(np.quantile(cls_vals, 0.50)),
                            "q75": float(np.quantile(cls_vals, 0.75)),
                        }
                    )

        if rows_overall:
            pd.DataFrame(rows_overall).to_csv(
                self.metrics_dir / "feature_history_bin_summary.csv",
                index=False,
            )
        if rows_by_class:
            pd.DataFrame(rows_by_class).to_csv(
                self.metrics_dir / "feature_history_bin_class_summary.csv",
                index=False,
            )

    def _plot_feature_distribution_by_history_bin(
        self, df: pd.DataFrame, top_features: list[str]
    ) -> None:
        if not top_features:
            return

        ordered_bins = self._history_bin_labels()
        ncols = 3
        nrows = int(np.ceil(len(top_features) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows))
        axes = np.atleast_1d(axes).ravel()

        for i, feat in enumerate(top_features):
            ax = axes[i]
            sub = df[["history_bin", feat]].dropna()
            if sub.empty:
                ax.set_visible(False)
                continue
            sub = sub.copy()
            sub["history_bin"] = sub["history_bin"].astype(str)
            sub = sub[sub["history_bin"].isin(ordered_bins)]
            if sub.empty:
                ax.set_visible(False)
                continue
            sns.boxplot(
                data=sub,
                x="history_bin",
                y=feat,
                order=ordered_bins,
                ax=ax,
                showfliers=False,
                color="#55A868",
            )
            ax.set_title(f"{feat} by History Bin")
            ax.set_xlabel("History Length Bin")
            ax.set_ylabel(feat)
            ax.tick_params(axis="x", rotation=20)

        for j in range(len(top_features), len(axes)):
            axes[j].set_visible(False)

        fig.suptitle("Top Feature Distributions by History Length Bin", fontsize=12)
        fig.tight_layout()
        fig.savefig(
            self.feature_dist_dir / "top_features_by_history_bin.png",
            dpi=220,
        )
        plt.close(fig)

    def _plot_feature_history_bin_zscore_heatmap(
        self, df: pd.DataFrame, top_features: list[str]
    ) -> None:
        if not top_features:
            return

        ordered_bins = self._history_bin_labels()
        x = df.copy()
        x["history_bin"] = x["history_bin"].astype(str)
        x = x[x["history_bin"].isin(ordered_bins)]
        if x.empty:
            return

        long_df = x.melt(
            id_vars=["history_bin"],
            value_vars=top_features,
            var_name="feature",
            value_name="value",
        )
        long_df = long_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["value"])
        if long_df.empty:
            return

        mean_df = (
            long_df.groupby(["feature", "history_bin"], observed=False)["value"]
            .mean()
            .reset_index()
            .pivot(index="feature", columns="history_bin", values="value")
        )
        mean_df = mean_df.reindex(index=top_features, columns=ordered_bins)
        mean_df.to_csv(self.metrics_dir / "feature_history_bin_mean_raw.csv")

        row_mean = mean_df.mean(axis=1)
        row_std = mean_df.std(axis=1).replace(0, np.nan)
        z_df = mean_df.sub(row_mean, axis=0).div(row_std, axis=0).fillna(0.0)
        z_df.to_csv(self.metrics_dir / "feature_history_bin_mean_zscore.csv")

        fig, ax = plt.subplots(figsize=(8.6, max(4.4, 0.45 * len(z_df))))
        sns.heatmap(
            z_df,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0.0,
            cbar=True,
            ax=ax,
        )
        ax.set_title("Feature Drift Across History Bins (Row-wise z-score of mean)")
        ax.set_xlabel("History Length Bin")
        ax.set_ylabel("Feature")
        fig.tight_layout()
        fig.savefig(
            self.feature_dist_dir / "top_features_history_bin_drift_heatmap.png",
            dpi=220,
        )
        plt.close(fig)

    def _build_feature_shift_table(
        self, df: pd.DataFrame, exp: str, top_features: list[str]
    ) -> pd.DataFrame:
        correct_col = f"{exp}__correct"
        if correct_col not in df.columns:
            return pd.DataFrame()

        rows: list[dict] = []
        correct_mask = df[correct_col] == 1
        wrong_mask = df[correct_col] == 0

        for feat in top_features:
            corr_vals = df.loc[correct_mask, feat].to_numpy(dtype=np.float32)
            wrong_vals = df.loc[wrong_mask, feat].to_numpy(dtype=np.float32)
            corr_vals = corr_vals[np.isfinite(corr_vals)]
            wrong_vals = wrong_vals[np.isfinite(wrong_vals)]
            if len(corr_vals) == 0 or len(wrong_vals) == 0:
                continue

            d = self._cohens_d(corr_vals, wrong_vals)
            rows.append(
                {
                    "experiment": exp,
                    "feature": feat,
                    "n_correct": int(len(corr_vals)),
                    "n_wrong": int(len(wrong_vals)),
                    "mean_correct": float(np.mean(corr_vals)),
                    "mean_wrong": float(np.mean(wrong_vals)),
                    "delta_mean": float(np.mean(corr_vals) - np.mean(wrong_vals)),
                    "cohens_d_correct_minus_wrong": d,
                    "abs_cohens_d": abs(d),
                }
            )

        if not rows:
            return pd.DataFrame()

        return pd.DataFrame(rows).sort_values("abs_cohens_d", ascending=False)

    @staticmethod
    def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 2 or len(b) < 2:
            return 0.0
        var_a = float(np.var(a, ddof=1))
        var_b = float(np.var(b, ddof=1))
        pooled = ((len(a) - 1) * var_a + (len(b) - 1) * var_b) / max(len(a) + len(b) - 2, 1)
        pooled = float(np.sqrt(max(pooled, 1e-12)))
        return float((np.mean(a) - np.mean(b)) / pooled)

    def _plot_feature_distribution_by_correctness(
        self, df: pd.DataFrame, exp: str, effect_df: pd.DataFrame
    ) -> None:
        top_plot_features = effect_df["feature"].head(min(6, len(effect_df))).tolist()
        if not top_plot_features:
            return

        correct_col = f"{exp}__correct"
        sub = df[[correct_col] + top_plot_features].copy()
        sub["correctness"] = sub[correct_col].map({1: "correct", 0: "wrong"})

        ncols = 3
        nrows = int(np.ceil(len(top_plot_features) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows))
        axes = np.atleast_1d(axes).ravel()

        for i, feat in enumerate(top_plot_features):
            ax = axes[i]
            plot_data = sub[[feat, "correctness"]].dropna()
            if plot_data.empty:
                ax.set_visible(False)
                continue
            try:
                sns.kdeplot(
                    data=plot_data,
                    x=feat,
                    hue="correctness",
                    common_norm=False,
                    fill=True,
                    alpha=0.25,
                    ax=ax,
                )
            except Exception:
                sns.histplot(
                    data=plot_data,
                    x=feat,
                    hue="correctness",
                    element="step",
                    stat="density",
                    common_norm=False,
                    bins=35,
                    ax=ax,
                )
            ax.set_title(f"{feat} (correct vs wrong)")
            ax.set_xlabel(feat)
            ax.set_ylabel("Density")

        for j in range(len(top_plot_features), len(axes)):
            axes[j].set_visible(False)

        fig.suptitle(f"Feature Distribution by Correctness - {exp}", fontsize=12)
        fig.tight_layout()
        fig.savefig(
            self.feature_dist_dir / f"{exp}_feature_correct_wrong_distribution.png",
            dpi=220,
        )
        plt.close(fig)

    def _plot_feature_effectsize_heatmap(self, pivot: pd.DataFrame) -> None:
        if pivot.empty:
            return
        fig, ax = plt.subplots(figsize=(7.2, max(4.2, 0.45 * len(pivot))))
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0.0,
            cbar=True,
            ax=ax,
        )
        ax.set_title("Feature Shift Effect Size (Correct - Wrong)")
        ax.set_xlabel("Experiment")
        ax.set_ylabel("Feature")
        fig.tight_layout()
        fig.savefig(
            self.feature_dist_dir / "feature_effectsize_correct_vs_wrong_heatmap.png",
            dpi=220,
        )
        plt.close(fig)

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
        labels = self._history_bin_labels()
        return pd.cut(series, bins=bins, labels=labels, include_lowest=True, right=True)

    @staticmethod
    def _history_bin_labels() -> list[str]:
        return ["1", "2", "3", "4-5", "6-8", "9-13", "14-20"]

    @staticmethod
    def _probability_columns(df: pd.DataFrame) -> list[str]:
        cols = []
        for col in df.columns:
            if not str(col).startswith("prob_"):
                continue
            try:
                cols.append((int(str(col).split("_", 1)[1]), str(col)))
            except Exception:
                continue
        cols.sort(key=lambda item: item[0])
        return [col for _, col in cols]

    def _class_name(self, cls: int) -> str:
        idx = int(cls)
        if idx < 0 or idx >= len(self.cfg.class_names):
            return str(idx)
        return self.cfg.class_names[idx]
