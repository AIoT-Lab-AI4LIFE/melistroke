"""Model registry and hyper-parameter search spaces for the discharge-outcome benchmark.

Every estimator is wrapped in a Pipeline whose preprocessing is fitted inside the
training fold only -- imputing or scaling on the full cohort first would leak test-fold
statistics into training and inflate every score reported downstream.

Missing values are handled the way each family actually handles them, rather than forcing
one scheme on all:

  * Linear/kernel/net models cannot take NaN, so numerics are median-imputed and an
    indicator column is appended. The indicator matters here: NIHSS is absent for 46% of
    admissions and its absence is informative (67.7% missing among poor outcomes vs 42.2%
    among good), so discarding that signal would throw away a real predictor.
  * Gradient-boosted trees learn a default direction per split, which encodes the same
    signal natively, so their NaNs are passed through untouched.

Class imbalance (17% positive) is not hard-coded either: `class_weight` and
`scale_pos_weight` sit in the search spaces so the inner CV picks the weighting on
evidence instead of on a rule of thumb.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from .data import FeatureSet

# Trees that read NaN directly; everything else needs imputation.
NATIVE_NAN_MODELS = frozenset({"xgboost", "lightgbm"})


def _numeric_steps(impute: bool) -> Pipeline:
    if not impute:
        return Pipeline([("identity", "passthrough")])
    return Pipeline(
        [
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
        # `handle_unknown="ignore"` keeps a rare subtype that lands only in the test fold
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
    return ColumnTransformer(transformers, remainder="drop")


def _logistic_regression(random_state: int) -> LogisticRegression:
    # saga is the only solver accepting the full 0..1 l1_ratio range, which lets the
    # inner CV tune the whole elastic-net continuum rather than just the L1/L2 endpoints.
    # It needs scaled inputs to converge -- the pipeline's StandardScaler supplies that.
    return LogisticRegression(max_iter=10000, solver="saga", random_state=random_state)


def _svm(random_state: int) -> SVC:
    # probability=True fits an internal Platt calibration, which is what makes the
    # ranking metrics comparable with the other estimators.
    return SVC(probability=True, kernel="rbf", random_state=random_state)


def _random_forest(random_state: int) -> RandomForestClassifier:
    return RandomForestClassifier(random_state=random_state, n_jobs=1)


def _mlp(random_state: int) -> MLPClassifier:
    # MLPClassifier accepts no class weighting, so it alone faces the 17% prevalence
    # unweighted. Worth remembering when reading its recall.
    return MLPClassifier(max_iter=2000, early_stopping=True, random_state=random_state)


def _xgboost(random_state: int):
    from xgboost import XGBClassifier

    return XGBClassifier(
        random_state=random_state,
        n_jobs=1,
        eval_metric="logloss",
        tree_method="hist",
        missing=np.nan,
    )


def _lightgbm(random_state: int):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(random_state=random_state, n_jobs=1, verbose=-1)


ESTIMATOR_FACTORIES: dict[str, Callable[[int], Any]] = {
    "logistic_regression": _logistic_regression,
    "svm_rbf": _svm,
    "random_forest": _random_forest,
    "mlp": _mlp,
    "xgboost": _xgboost,
    "lightgbm": _lightgbm,
}

# Distributions are sampled by RandomizedSearchCV inside each outer training fold.
# `model__` prefixes address the estimator step of the pipeline.
SEARCH_SPACES: dict[str, dict[str, Any]] = {
    "logistic_regression": {
        "model__C": loguniform(1e-3, 1e2),
        # sklearn 1.8 deprecated `penalty`; l1_ratio now spans the elastic-net mix,
        # 0 = ridge, 1 = lasso. Sampling it continuously subsumes the old l1/l2 choice.
        "model__l1_ratio": uniform(0.0, 1.0),
        "model__class_weight": [None, "balanced"],
    },
    "svm_rbf": {
        "model__C": loguniform(1e-2, 1e3),
        "model__gamma": loguniform(1e-4, 1e0),
        "model__class_weight": [None, "balanced"],
    },
    "random_forest": {
        "model__n_estimators": randint(200, 800),
        "model__max_depth": [None, 3, 5, 8, 12],
        "model__min_samples_leaf": randint(1, 20),
        "model__max_features": ["sqrt", "log2", None],
        "model__class_weight": [None, "balanced", "balanced_subsample"],
    },
    "mlp": {
        "model__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64)],
        "model__alpha": loguniform(1e-5, 1e0),
        "model__learning_rate_init": loguniform(1e-4, 1e-1),
    },
    "xgboost": {
        "model__n_estimators": randint(100, 600),
        "model__max_depth": randint(2, 7),
        "model__learning_rate": loguniform(1e-2, 3e-1),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__min_child_weight": randint(1, 12),
        "model__reg_lambda": loguniform(1e-2, 1e2),
        # Tuned rather than fixed at neg/pos: the best operating weight for AUPRC is an
        # empirical question, not a formula.
        "model__scale_pos_weight": uniform(1.0, 9.0),
    },
    "lightgbm": {
        "model__n_estimators": randint(100, 600),
        "model__num_leaves": randint(7, 63),
        "model__max_depth": [-1, 3, 5, 8],
        "model__learning_rate": loguniform(1e-2, 3e-1),
        "model__subsample": uniform(0.6, 0.4),
        "model__subsample_freq": [1],
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__min_child_samples": randint(5, 60),
        "model__reg_lambda": loguniform(1e-2, 1e2),
        "model__scale_pos_weight": uniform(1.0, 9.0),
    },
}


def available_models() -> list[str]:
    """Model names whose backing library is importable."""
    names = []
    for name in ESTIMATOR_FACTORIES:
        try:
            ESTIMATOR_FACTORIES[name](0)
        except ImportError:
            continue
        names.append(name)
    return names


def build_pipeline(model_name: str, feature_set: FeatureSet, random_state: int) -> Pipeline:
    """Assemble preprocessing + estimator for one experiment."""
    if model_name not in ESTIMATOR_FACTORIES:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(ESTIMATOR_FACTORIES)}"
        )
    impute = model_name not in NATIVE_NAN_MODELS
    return Pipeline(
        [
            ("preprocess", build_preprocessor(feature_set, impute=impute)),
            ("model", ESTIMATOR_FACTORIES[model_name](random_state)),
        ]
    )


def search_space(model_name: str, overrides: dict | None = None) -> dict:
    """Search space for a model, with optional per-experiment overrides from config."""
    space = dict(SEARCH_SPACES.get(model_name, {}))
    if overrides:
        space.update({f"model__{key}": value for key, value in overrides.items()})
    return space
