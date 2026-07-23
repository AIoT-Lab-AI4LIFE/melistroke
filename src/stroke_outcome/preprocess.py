"""Column preprocessing shared by the structured and multimodal models.

Kept in its own module so `models` and `fusion` can both use it without importing each
other: the fusion estimator is registered in `models`, and it needs the same imputation
and encoding that the structured pipelines use.

Preprocessing is always fitted inside the training fold. Imputing or scaling on the whole
cohort first would fold test-fold statistics into training and inflate every score.
"""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import FeatureSet


def _numeric_steps(impute: bool) -> Pipeline:
    if not impute:
        return Pipeline([("identity", "passthrough")])
    return Pipeline(
        [
            # add_indicator keeps the missingness itself as a feature. That matters here:
            # NIHSS is absent for 46% of admissions and its absence predicts the outcome
            # (67.7% missing among poor outcomes vs 42.2% among good), so imputing it away
            # would discard a real -- if uncomfortable -- signal.
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )


def build_preprocessor(feature_set: FeatureSet, impute: bool) -> ColumnTransformer:
    """Column-wise preprocessing for one feature set."""
    transformers: list[tuple[str, Any, list[str]]] = []
    if feature_set.numeric:
        transformers.append(("numeric", _numeric_steps(impute), list(feature_set.numeric)))
    if feature_set.categorical:
        # handle_unknown="ignore" keeps a rare subtype that lands only in the test fold
        # from raising instead of scoring.
        transformers.append(
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", drop=None, sparse_output=False),
                list(feature_set.categorical),
            )
        )
    if not transformers:
        raise ValueError(f"Feature set '{feature_set.name}' has no columns to transform.")
    # remainder="drop" is what keeps the injected __text_key__ address out of the matrix.
    return ColumnTransformer(transformers, remainder="drop")
