"""Feature assembly for the stroke discharge-outcome task.

Reads the clean cohort produced by `tools/build_stroke_outcome_data.py`. That builder already
enforced the admission-only and de-identification rules, so nothing here needs to filter
for leakage -- but the guard below re-checks anyway, because a feature list is edited far
more often than a builder and is the likeliest place for a discharge field to sneak back in.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "outcome_poor"
GROUP_COLUMN = "patient_code"

# Injected into X when a feature set uses text, so a multimodal estimator can find each
# admission's note in the cache. Kept out of FeatureSet.columns: it is an address, not a
# feature, and no structured model ever sees it.
TEXT_KEY_SOURCE = "treatment_code"
TEXT_KEY_COLUMN = "__text_key__"

# Columns that describe the stay's end, or bookkeeping that would let a model identify a
# specific admission. None may become a feature.
FORBIDDEN_FEATURES = frozenset(
    {
        "outcome_raw",
        "outcome_poor",
        "outcome_ordinal3",
        "treatment_code",
        "patient_code",
        "admission_time",
        "n_source_records",
    }
)


@dataclass(frozen=True)
class FeatureSet:
    """A named group of columns to model.

    numeric and categorical are kept apart because they take different preprocessing:
    numerics get imputed and scaled, categoricals get one-hot encoded.

    `text=True` attaches the admission's treatment code so a multimodal estimator can look
    its note up in the text cache. The note itself never enters this frame -- carrying
    256x768 token states per row through pandas would be unworkable, and the cache is
    memory-mapped instead.
    """

    name: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    text: bool = False

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self.numeric) + tuple(self.categorical)


@dataclass(frozen=True)
class Dataset:
    """A feature matrix plus the label and the grouping key used to build CV folds."""

    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    feature_set: FeatureSet

    def __len__(self) -> int:
        return len(self.X)

    @property
    def prevalence(self) -> float:
        return float(self.y.mean())


def load_cohort(path: str | Path) -> pd.DataFrame:
    """Load the clean cohort, keeping the ID columns as strings."""
    cohort = pd.read_csv(path, dtype={"treatment_code": str, "patient_code": str})
    missing = {TARGET, GROUP_COLUMN} - set(cohort.columns)
    if missing:
        raise ValueError(f"Cohort at {path} is missing required columns: {sorted(missing)}")
    return cohort


def parse_feature_set(name: str, spec: dict) -> FeatureSet:
    """Build a FeatureSet from its config block, rejecting anything that would leak."""
    numeric = tuple(spec.get("numeric") or ())
    categorical = tuple(spec.get("categorical") or ())
    if not numeric and not categorical:
        raise ValueError(f"Feature set '{name}' is empty.")

    overlap = set(numeric) & set(categorical)
    if overlap:
        raise ValueError(f"Feature set '{name}' lists {sorted(overlap)} as both numeric and categorical.")

    forbidden = sorted((set(numeric) | set(categorical)) & FORBIDDEN_FEATURES)
    if forbidden:
        raise ValueError(
            f"Feature set '{name}' uses label or bookkeeping columns as features: {forbidden}"
        )
    return FeatureSet(
        name=name, numeric=numeric, categorical=categorical, text=bool(spec.get("text", False))
    )


def build_dataset(cohort: pd.DataFrame, feature_set: FeatureSet) -> Dataset:
    """Slice the cohort into (X, y, groups) for one feature set.

    Rows without a label are dropped: an admission whose discharge result was not one of
    the six known values cannot be scored either way, and quietly folding it into the
    majority class would invent a label the chart never recorded.
    """
    unknown = sorted(set(feature_set.columns) - set(cohort.columns))
    if unknown:
        raise ValueError(f"Feature set '{feature_set.name}' names columns absent from the cohort: {unknown}")

    labelled = cohort[cohort[TARGET].notna()].reset_index(drop=True)
    X = labelled.loc[:, list(feature_set.columns)].copy()
    for column in feature_set.numeric:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    for column in feature_set.categorical:
        X[column] = X[column].astype("object")

    if feature_set.text:
        # Address the text cache by treatment code, not by row position: dropping
        # unlabelled rows above would shift positions and silently pair each admission
        # with someone else's note.
        if TEXT_KEY_SOURCE not in labelled.columns:
            raise ValueError(
                f"Feature set '{feature_set.name}' needs text, but the cohort has no "
                f"'{TEXT_KEY_SOURCE}' column to key the cache by."
            )
        X[TEXT_KEY_COLUMN] = labelled[TEXT_KEY_SOURCE].astype(str)

    y = labelled[TARGET].to_numpy(dtype=int)
    groups = labelled[GROUP_COLUMN].to_numpy(dtype=str)
    return Dataset(X=X, y=y, groups=groups, feature_set=feature_set)


def describe_dataset(dataset: Dataset) -> dict:
    """Summarise a built dataset for the run log."""
    return {
        "feature_set": dataset.feature_set.name,
        "n_samples": len(dataset),
        "n_patients": int(pd.Series(dataset.groups).nunique()),
        "n_features": dataset.X.shape[1],
        "n_numeric": len(dataset.feature_set.numeric),
        "n_categorical": len(dataset.feature_set.categorical),
        "n_positive": int(dataset.y.sum()),
        "prevalence": round(dataset.prevalence, 4),
        "missing_rate": {
            column: round(float(dataset.X[column].isna().mean()), 4)
            for column in dataset.X.columns
            if dataset.X[column].isna().any()
        },
    }
