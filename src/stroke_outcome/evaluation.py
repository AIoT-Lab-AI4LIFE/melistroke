"""Nested cross-validation and metrics for the stroke discharge-outcome benchmark.

The evaluation answers one question honestly: how well would this model score on
admissions it has never seen, including the hyper-parameter choice? That forces two
structural commitments.

Nested CV. Hyper-parameters are searched in an inner CV built only from the outer
training fold. Tuning on data that later gets scored -- the usual shortcut -- reports the
best of N attempts on the test set rather than a generalisation estimate, and at 164
positives that gap is wide enough to invent a result.

Grouped folds. Five patients have two admissions each. Splitting at random would put the
same patient on both sides, so folds are grouped by patient and stratified by outcome.

Repeats exist because a single 5-fold split of 164 positives is noisy: each repeat
reshuffles, and the spread across repeats is itself part of the finding.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

from .data import Dataset
from .models import build_pipeline, search_space


@dataclass(frozen=True)
class CVConfig:
    outer_folds: int = 5
    outer_repeats: int = 5
    inner_folds: int = 3
    random_state: int = 42
    # Outer folds are independent, so this is where parallelism belongs: each task is a
    # whole inner search (hundreds of fits), big enough to dwarf the cost of shipping it
    # to a worker.
    n_jobs: int = -1


@dataclass(frozen=True)
class SearchConfig:
    n_iter: int = 40
    scoring: str = "average_precision"
    # Serial on purpose. One fit on this cohort takes ~0.1s, so parallelising the inner
    # search spends more on pickling and process spin-up than on arithmetic -- measured
    # at 31x *slower* than serial, for identical scores. Parallelism lives on the outer
    # loop instead.
    n_jobs: int = 1
    random_state: int = 42


@dataclass
class ExperimentResult:
    name: str
    model: str
    feature_set: str
    fold_metrics: pd.DataFrame
    repeat_metrics: pd.DataFrame
    oof_predictions: pd.DataFrame
    best_params: list[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


def repeated_stratified_group_splits(
    dataset: Dataset, config: CVConfig
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield (repeat, fold, train_idx, test_idx).

    scikit-learn ships StratifiedGroupKFold but no repeated variant, so repeats are made
    by reseeding the shuffle -- each repeat is a different partition of the same cohort.
    """
    for repeat in range(config.outer_repeats):
        splitter = StratifiedGroupKFold(
            n_splits=config.outer_folds,
            shuffle=True,
            random_state=config.random_state + repeat,
        )
        for fold, (train_idx, test_idx) in enumerate(
            splitter.split(dataset.X, dataset.y, groups=dataset.groups)
        ):
            yield repeat, fold, train_idx, test_idx


def sensitivity_at_specificity(y_true: np.ndarray, y_score: np.ndarray, specificity: float) -> float:
    """Recall available once false alarms are held to (1 - specificity).

    A clinical model gets deployed at a threshold, not at a curve; this reports the
    recall reachable at a fixed false-positive budget.
    """
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    allowed = fpr <= (1.0 - specificity)
    return float(np.max(tpr[allowed])) if allowed.any() else 0.0


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Discrimination and calibration for one set of predictions.

    AUPRC leads: at 17% prevalence AUROC flatters a model that mostly ranks the easy
    negatives well, while AUPRC tracks performance on the positives that matter. Its
    no-skill floor is the prevalence, so it must be read against `prevalence`.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "brier": float("nan"),
            "sens_at_90_spec": float("nan"),
            "sens_at_80_spec": float("nan"),
            "prevalence": float(y_true.mean()),
            "n": int(len(y_true)),
            "n_positive": int(y_true.sum()),
        }
    return {
        "auroc": float(roc_auc_score(y_true, y_score)),
        "auprc": float(average_precision_score(y_true, y_score)),
        "brier": float(brier_score_loss(y_true, y_score)),
        "sens_at_90_spec": sensitivity_at_specificity(y_true, y_score, 0.90),
        "sens_at_80_spec": sensitivity_at_specificity(y_true, y_score, 0.80),
        "prevalence": float(y_true.mean()),
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()),
    }


def _fit_fold(
    dataset: Dataset,
    model_name: str,
    train_idx: np.ndarray,
    space: dict,
    cv_config: CVConfig,
    search_config: SearchConfig,
    seed: int,
    model_kwargs: dict | None = None,
) -> tuple[Any, dict]:
    """Fit one outer fold, tuning inside it. Returns (fitted estimator, chosen params)."""
    X_train = dataset.X.iloc[train_idx]
    y_train = dataset.y[train_idx]
    groups_train = dataset.groups[train_idx]

    pipeline = build_pipeline(model_name, dataset.feature_set, random_state=seed, model_kwargs=model_kwargs)
    if not space:
        pipeline.fit(X_train, y_train)
        return pipeline, {}

    # The inner split is grouped too: a patient's second admission leaking across the
    # inner boundary would bias the hyper-parameter choice, not just the score.
    inner_cv = StratifiedGroupKFold(
        n_splits=cv_config.inner_folds, shuffle=True, random_state=seed
    )
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=space,
        n_iter=search_config.n_iter,
        scoring=search_config.scoring,
        cv=inner_cv,
        n_jobs=search_config.n_jobs,
        random_state=seed,
        refit=True,
        error_score=float("nan"),
    )
    search.fit(X_train, y_train, groups=groups_train)
    return search.best_estimator_, dict(search.best_params_)


def _score_one_fold(
    dataset: Dataset,
    model_name: str,
    repeat: int,
    fold: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    space: dict,
    cv_config: CVConfig,
    search_config: SearchConfig,
    model_kwargs: dict | None = None,
) -> dict:
    """Tune on one outer training fold, then score its held-out fold exactly once."""
    # Seeded from (repeat, fold) rather than a shared counter so a fold's result does not
    # depend on how many folds ran before it -- that keeps parallel and serial runs equal.
    seed = cv_config.random_state + repeat * cv_config.outer_folds + fold
    with warnings.catch_warnings():
        # LightGBM invents placeholder names ("Column_0"...) when fitted on the array the
        # ColumnTransformer emits, then sklearn warns that predict-time input has none.
        # Verified cosmetic: predictions through the pipeline match feeding the estimator
        # the transformed array directly. Filtered narrowly so real warnings still surface.
        warnings.filterwarnings(
            "ignore", message="X does not have valid feature names", category=UserWarning
        )
        estimator, params = _fit_fold(
            dataset, model_name, train_idx, space, cv_config, search_config, seed, model_kwargs
        )
        y_score = estimator.predict_proba(dataset.X.iloc[test_idx])[:, 1]
    return {
        "repeat": repeat,
        "fold": fold,
        "params": params,
        "test_idx": test_idx,
        "y_score": y_score,
    }


def run_experiment(
    name: str,
    dataset: Dataset,
    model_name: str,
    cv_config: CVConfig,
    search_config: SearchConfig,
    param_overrides: dict | None = None,
    tune: bool = True,
    model_kwargs: dict | None = None,
) -> ExperimentResult:
    """Run nested CV for one (model, feature set) pair."""
    space = search_space(model_name, param_overrides) if tune else {}

    splits = list(repeated_stratified_group_splits(dataset, cv_config))
    fold_outputs = Parallel(n_jobs=cv_config.n_jobs, prefer="processes")(
        delayed(_score_one_fold)(
            dataset, model_name, repeat, fold, train_idx, test_idx, space, cv_config,
            search_config, model_kwargs,
        )
        for repeat, fold, train_idx, test_idx in splits
    )

    fold_rows: list[dict] = []
    oof_frames: list[pd.DataFrame] = []
    best_params: list[dict] = []

    for output in sorted(fold_outputs, key=lambda item: (item["repeat"], item["fold"])):
        repeat, fold, test_idx = output["repeat"], output["fold"], output["test_idx"]
        y_test = dataset.y[test_idx]
        y_score = output["y_score"]

        fold_rows.append({"repeat": repeat, "fold": fold, **compute_metrics(y_test, y_score)})
        best_params.append({"repeat": repeat, "fold": fold, **output["params"]})
        oof_frames.append(
            pd.DataFrame(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "row_index": test_idx,
                    "patient_code": dataset.groups[test_idx],
                    "y_true": y_test,
                    "y_score": y_score,
                }
            )
        )

    fold_metrics = pd.DataFrame(fold_rows)
    oof = pd.concat(oof_frames, ignore_index=True)

    # Each repeat covers every admission exactly once, so pooling its folds gives one
    # whole-cohort estimate. Pooling is the headline number: a per-fold AUPRC over ~33
    # positives swings hard, and averaging those swings hides how wide they are.
    repeat_rows = []
    for repeat, frame in oof.groupby("repeat"):
        repeat_rows.append({"repeat": int(repeat), **compute_metrics(frame["y_true"], frame["y_score"])})
    repeat_metrics = pd.DataFrame(repeat_rows)

    summary = {"name": name, "model": model_name, "feature_set": dataset.feature_set.name}
    for metric in ("auroc", "auprc", "brier", "sens_at_90_spec", "sens_at_80_spec"):
        values = repeat_metrics[metric].to_numpy(dtype=float)
        summary[f"{metric}_mean"] = float(np.nanmean(values))
        summary[f"{metric}_std"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
        summary[f"{metric}_min"] = float(np.nanmin(values))
        summary[f"{metric}_max"] = float(np.nanmax(values))
    summary["prevalence"] = float(dataset.prevalence)
    summary["n_samples"] = len(dataset)
    summary["n_positive"] = int(dataset.y.sum())
    summary["auprc_lift_over_prevalence"] = summary["auprc_mean"] - summary["prevalence"]

    return ExperimentResult(
        name=name,
        model=model_name,
        feature_set=dataset.feature_set.name,
        fold_metrics=fold_metrics,
        repeat_metrics=repeat_metrics,
        oof_predictions=oof,
        best_params=best_params,
        summary=summary,
    )
