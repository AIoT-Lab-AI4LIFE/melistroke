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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .data import FeatureSet
from .preprocess import build_preprocessor  # re-exported: callers import it from here

__all__ = [
    "NATIVE_NAN_MODELS",
    "FUSION_MODELS",
    "SEARCH_SPACES",
    "available_models",
    "build_pipeline",
    "build_preprocessor",
    "search_space",
]

# Trees that read NaN directly; everything else needs imputation.
NATIVE_NAN_MODELS = frozenset({"xgboost", "lightgbm"})

# Multimodal estimators. These preprocess internally -- each structured concept group needs
# its own block to stay addressable as an attention query -- so they are not wrapped in a
# preprocessing ColumnTransformer.
FUSION_MODELS = frozenset({"cross_attention"})


def _sklearn_deprecated_penalty() -> bool:
    """True once `penalty` is deprecated and `l1_ratio` alone drives the elastic net (1.8+)."""
    import sklearn

    major, minor = (int(part) for part in sklearn.__version__.split(".")[:2])
    return (major, minor) >= (1, 8)


def _logistic_regression(random_state: int) -> LogisticRegression:
    """Elastic-net logistic regression, spelled for whichever scikit-learn is installed.

    saga is the only solver accepting the full 0..1 l1_ratio range, so the inner CV can
    tune the whole elastic-net continuum instead of just the L1/L2 endpoints. It needs
    scaled inputs to converge -- the pipeline's StandardScaler supplies that.

    The version gate is not cosmetic. Before 1.8, `l1_ratio` is read *only* when
    `penalty="elasticnet"`; set it under the default penalty="l2" and scikit-learn warns
    once and ignores it, so every candidate trains as plain ridge and the tuned dimension
    does nothing. From 1.8, `penalty` is deprecated and passing it warns instead. Either
    spelling is silently wrong on the other version.
    """
    kwargs: dict[str, Any] = dict(max_iter=10000, solver="saga", random_state=random_state)
    if not _sklearn_deprecated_penalty():
        # Pre-1.8 also *requires* an explicit l1_ratio once penalty="elasticnet", so it
        # gets 1.8's own default here. Both versions then start from pure ridge, and an
        # untuned experiment behaves the same on either.
        kwargs["penalty"] = "elasticnet"
        kwargs["l1_ratio"] = 0.0
    return LogisticRegression(**kwargs)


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


def _cross_attention(random_state: int):
    # Imported lazily: torch is only needed by the multimodal arm, and the structured
    # experiments must keep running in an environment without it.
    from .fusion import CrossAttentionClassifier

    return CrossAttentionClassifier(random_state=random_state)


ESTIMATOR_FACTORIES: dict[str, Callable[[int], Any]] = {
    "logistic_regression": _logistic_regression,
    "svm_rbf": _svm,
    "random_forest": _random_forest,
    "mlp": _mlp,
    "xgboost": _xgboost,
    "lightgbm": _lightgbm,
    "cross_attention": _cross_attention,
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
    # Deliberately small and heavily regularised. With 164 poor outcomes, a wide attention
    # stack memorises the training fold; d_model stays in the tens and dropout stays high.
    # Every d_model here divides by every n_heads -- MultiheadAttention requires it, and a
    # sampled mismatch would kill the fold rather than the candidate.
    "cross_attention": {
        "model__d_model": [32, 64, 128],
        "model__n_heads": [2, 4],
        "model__dropout": uniform(0.1, 0.4),
        "model__lr": loguniform(1e-4, 5e-3),
        "model__weight_decay": loguniform(1e-6, 1e-2),
        # Tuned rather than fixed at neg/pos: the best operating weight for AUPRC is an
        # empirical question, as it was for the boosted trees.
        "model__pos_weight": uniform(1.0, 9.0),
        "model__batch_size": [16, 32],
    },
}


def _torch_available() -> bool:
    from importlib.util import find_spec

    return find_spec("torch") is not None


def available_models() -> list[str]:
    """Model names whose backing library is importable.

    The fusion estimator imports cleanly without torch -- it defers the import to fit --
    so torch is checked separately here. Otherwise the runner would accept a multimodal
    experiment and only discover the missing dependency an hour into the folds.
    """
    names = []
    for name in ESTIMATOR_FACTORIES:
        try:
            ESTIMATOR_FACTORIES[name](0)
        except ImportError:
            continue
        if name in FUSION_MODELS and not _torch_available():
            continue
        names.append(name)
    return names


def build_pipeline(
    model_name: str,
    feature_set: FeatureSet,
    random_state: int,
    model_kwargs: dict | None = None,
) -> Pipeline:
    """Assemble preprocessing + estimator for one experiment.

    `model_kwargs` carries what the config knows but the feature set does not -- which text
    cache to read, the concept grouping, freeze vs LoRA. It is applied via set_params so
    RandomizedSearchCV still sees a plain estimator to clone and tune.
    """
    if model_name not in ESTIMATOR_FACTORIES:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(ESTIMATOR_FACTORIES)}"
        )
    estimator = ESTIMATOR_FACTORIES[model_name](random_state)
    if model_kwargs:
        estimator.set_params(**model_kwargs)

    if model_name in FUSION_MODELS:
        if not feature_set.text:
            raise ValueError(
                f"Model '{model_name}' is multimodal but feature set '{feature_set.name}' "
                f"does not set text: true."
            )
        # A single-step pipeline hands X through untouched, so the estimator sees the
        # concept columns and the text key together -- while keeping the `model__` prefix
        # identical to every other search space.
        return Pipeline([("model", estimator)])

    impute = model_name not in NATIVE_NAN_MODELS
    return Pipeline(
        [
            ("preprocess", build_preprocessor(feature_set, impute=impute)),
            ("model", estimator),
        ]
    )


def search_space(model_name: str, overrides: dict | None = None) -> dict:
    """Search space for a model, with optional per-experiment overrides from config."""
    space = dict(SEARCH_SPACES.get(model_name, {}))
    if overrides:
        space.update({f"model__{key}": value for key, value in overrides.items()})
    return space
