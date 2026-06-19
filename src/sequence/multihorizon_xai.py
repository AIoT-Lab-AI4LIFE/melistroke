from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.sequence.multihorizon import horizon_label_keys


HARD_NEGATIVE_TAG_COLUMNS = [
    "tag_prior_stroke_or_tia",
    "tag_prior_intracranial_hemorrhage",
    "tag_prior_sah_subdural",
    "tag_traumatic_hemorrhage",
    "tag_stroke_ruleout_language",
    "tag_focal_neuro_symptom_without_target",
    "tag_note_mentions_stroke_but_no_target",
    "tag_high_vascular_burden",
    "tag_severe_renal_burden",
    "tag_hard_negative_candidate",
]

VALID_SELECTIONS = {
    "all",
    "tp",
    "fp",
    "fn",
    "tn",
    "top_risk",
    "borderline",
    "errors",
    "high_conf_errors",
    "hard_negative_fp",
    "hard_negative_top_risk",
}

SELECTION_SUITES = {
    "none": ["all"],
    "important": ["top_risk", "fp", "fn", "borderline", "hard_negative_fp"],
    "buckets": ["tp", "fp", "fn", "tn"],
    "comprehensive": ["top_risk", "tp", "fp", "fn", "borderline", "hard_negative_fp", "hard_negative_top_risk"],
}


@dataclass(frozen=True)
class PredictionXAIResult:
    experiment: str
    fold: int
    horizon_key: str
    selection: str
    output_dir: Path
    summary: dict


def run_multihorizon_prediction_xai(
    results_root: str | Path,
    experiments: list[str],
    fold: int | str = 1,
    horizon: str = "all",
    selections: list[str] | None = None,
    max_samples: int = 0,
    threshold_strategy: str = "fpr",
    decision_threshold: float | None = None,
    target_fpr: float = 0.10,
    top_risk_fraction: float = 0.05,
    output_dir_name: str = "xai_prediction",
) -> list[PredictionXAIResult]:
    results_root = Path(results_root)
    selections = selections or ["top_risk"]
    invalid = sorted(set(selections).difference(VALID_SELECTIONS))
    if invalid:
        raise ValueError(f"Unsupported selection(s): {invalid}")

    fold_ids = _resolve_fold_ids(results_root, experiments, fold)
    outputs: list[PredictionXAIResult] = []
    for fold_id in fold_ids:
        for experiment in experiments:
            pred_path = results_root / experiment / "predictions" / f"preds_fold_{fold_id}.csv"
            if not pred_path.exists():
                raise FileNotFoundError(f"Missing prediction file: {pred_path}")
            pred_df = pd.read_csv(pred_path)
            horizon_keys = _resolve_horizons(pred_df, horizon)
            for horizon_key in horizon_keys:
                prepared = prepare_horizon_frame(
                    pred_df=pred_df,
                    horizon_key=horizon_key,
                    threshold_strategy=threshold_strategy,
                    decision_threshold=decision_threshold,
                    target_fpr=target_fpr,
                    top_risk_fraction=top_risk_fraction,
                )
                for selection in selections:
                    selected = select_cases(prepared, selection=selection, max_samples=max_samples)
                    out_dir = (
                        results_root
                        / experiment
                        / output_dir_name
                        / f"fold_{fold_id}"
                        / horizon_key
                        / _selection_tag(selection, threshold_strategy, decision_threshold, target_fpr, top_risk_fraction)
                    )
                    summary = write_prediction_xai_outputs(
                        out_dir=out_dir,
                        experiment=experiment,
                        fold=fold_id,
                        horizon_key=horizon_key,
                        selection=selection,
                        prepared=prepared,
                        selected=selected,
                    )
                    outputs.append(PredictionXAIResult(experiment, fold_id, horizon_key, selection, out_dir, summary))
    _write_global_summary(results_root, output_dir_name, outputs)
    return outputs


def _resolve_fold_ids(results_root: Path, experiments: list[str], fold: int | str) -> list[int]:
    raw = str(fold).strip().lower()
    if raw not in {"all", "*"}:
        return [int(raw)]

    fold_ids: set[int] = set()
    pattern = re.compile(r"^preds_fold_(\d+)\.csv$")
    for experiment in experiments:
        pred_dir = results_root / experiment / "predictions"
        if not pred_dir.exists():
            raise FileNotFoundError(f"Missing prediction directory: {pred_dir}")
        for path in pred_dir.glob("preds_fold_*.csv"):
            match = pattern.match(path.name)
            if match:
                fold_ids.add(int(match.group(1)))
    if not fold_ids:
        raise FileNotFoundError(f"No preds_fold_*.csv files found under {results_root} for {experiments}")
    return sorted(fold_ids)

def prepare_horizon_frame(
    pred_df: pd.DataFrame,
    horizon_key: str,
    threshold_strategy: str = "fpr",
    decision_threshold: float | None = None,
    target_fpr: float = 0.10,
    top_risk_fraction: float = 0.05,
) -> pd.DataFrame:
    prob_col, label_col, mask_col = _prediction_columns_for_horizon(pred_df, horizon_key)
    df = pred_df.copy()
    df["horizon_key"] = horizon_key
    df["xai_prob"] = df[prob_col].astype(float)
    df["xai_y_true"] = df[label_col].astype(int)
    df["xai_mask"] = df[mask_col].astype(int) if mask_col is not None else 1
    df = df[df["xai_mask"] > 0].copy()
    threshold, threshold_context = _resolve_threshold(
        df["xai_y_true"].to_numpy(dtype=np.int64),
        df["xai_prob"].to_numpy(dtype=np.float64),
        strategy=threshold_strategy,
        decision_threshold=decision_threshold,
        target_fpr=target_fpr,
        top_risk_fraction=top_risk_fraction,
    )
    df["xai_threshold"] = float(threshold)
    df["xai_y_pred"] = (df["xai_prob"] >= float(threshold)).astype(int)
    df["xai_correct"] = (df["xai_y_true"] == df["xai_y_pred"]).astype(int)
    df["prediction_bucket"] = [
        _prediction_bucket(y, p) for y, p in zip(df["xai_y_true"].tolist(), df["xai_y_pred"].tolist())
    ]
    df["threshold_margin"] = df["xai_prob"] - float(threshold)
    df["abs_threshold_margin"] = df["threshold_margin"].abs()
    df["score_rank_desc"] = df["xai_prob"].rank(method="first", ascending=False).astype(int)
    df["score_percentile_top"] = df["score_rank_desc"] / float(max(len(df), 1))
    for key, value in threshold_context.items():
        df[f"threshold_{key}"] = value
    return df


def select_cases(prepared: pd.DataFrame, selection: str, max_samples: int = 0) -> pd.DataFrame:
    df = prepared.copy()
    sel = str(selection).lower().strip()
    hard_neg = _hard_negative_mask(df)
    if sel == "tp":
        df = df[df["prediction_bucket"] == "tp"].sort_values("xai_prob", ascending=False)
    elif sel == "fp":
        df = df[df["prediction_bucket"] == "fp"].sort_values("xai_prob", ascending=False)
    elif sel == "fn":
        df = df[df["prediction_bucket"] == "fn"].sort_values("xai_prob", ascending=True)
    elif sel == "tn":
        df = df[df["prediction_bucket"] == "tn"].sort_values("xai_prob", ascending=True)
    elif sel in {"errors", "error", "wrong"}:
        df = df[df["xai_correct"] == 0].sort_values(["abs_threshold_margin", "xai_prob"], ascending=[False, False])
    elif sel in {"high_conf_errors", "high_conf_error", "confident_errors"}:
        df = df[(df["xai_correct"] == 0) & (df["abs_threshold_margin"] >= df["abs_threshold_margin"].quantile(0.75))]
        df = df.sort_values(["abs_threshold_margin", "xai_prob"], ascending=[False, False])
    elif sel in {"borderline", "near_threshold"}:
        df = df.sort_values(["abs_threshold_margin", "xai_prob"], ascending=[True, False])
    elif sel == "hard_negative_fp":
        df = df[hard_neg & (df["prediction_bucket"] == "fp")].sort_values("xai_prob", ascending=False)
    elif sel == "hard_negative_top_risk":
        df = df[hard_neg].sort_values("xai_prob", ascending=False)
    elif sel in {"all", "top_risk"}:
        df = df.sort_values("xai_prob", ascending=False)
    else:
        raise ValueError(f"Unsupported selection={selection}")
    if int(max_samples) > 0:
        df = df.head(int(max_samples))
    return df.copy()


def write_prediction_xai_outputs(
    out_dir: Path,
    experiment: str,
    fold: int,
    horizon_key: str,
    selection: str,
    prepared: pd.DataFrame,
    selected: pd.DataFrame,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = build_prediction_xai_summary(
        experiment=experiment,
        fold=fold,
        horizon_key=horizon_key,
        selection=selection,
        prepared=prepared,
        selected=selected,
    )
    _write_json(out_dir / "summary.json", summary)
    _casebook_columns(selected).to_csv(out_dir / "selected_cases.csv", index=False)
    _hard_negative_summary(prepared).to_csv(out_dir / "hard_negative_summary.csv", index=False)
    _history_length_summary(prepared).to_csv(out_dir / "history_length_summary.csv", index=False)
    _bucket_summary(prepared).to_csv(out_dir / "bucket_summary.csv", index=False)
    pd.DataFrame([summary["operating_context"]]).to_csv(out_dir / "threshold_summary.csv", index=False)
    return summary


def build_prediction_xai_summary(
    experiment: str,
    fold: int,
    horizon_key: str,
    selection: str,
    prepared: pd.DataFrame,
    selected: pd.DataFrame,
) -> dict:
    y = prepared["xai_y_true"].to_numpy(dtype=np.int64)
    p = prepared["xai_y_pred"].to_numpy(dtype=np.int64)
    s = prepared["xai_prob"].to_numpy(dtype=np.float64)
    threshold = float(prepared["xai_threshold"].iloc[0]) if len(prepared) else 0.5
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    hard_neg = _hard_negative_mask(prepared)
    return {
        "experiment": experiment,
        "fold": int(fold),
        "horizon_key": horizon_key,
        "selection": selection,
        "num_observed": int(len(prepared)),
        "num_selected": int(len(selected)),
        "operating_context": {
            "threshold": threshold,
            "threshold_strategy": str(prepared.get("threshold_strategy", pd.Series(["unknown"])).iloc[0]) if len(prepared) else "unknown",
            "target_fpr": _first_float(prepared, "threshold_target_fpr"),
            "top_risk_fraction": _first_float(prepared, "threshold_top_risk_fraction"),
            "prevalence": float(y.mean()) if len(y) else 0.0,
            "predicted_positive_rate": float(p.mean()) if len(p) else 0.0,
            "positive_precision": tp / float(tp + fp) if (tp + fp) else 0.0,
            "positive_recall": tp / float(tp + fn) if (tp + fn) else 0.0,
            "false_positive_rate": fp / float(fp + tn) if (fp + tn) else 0.0,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
        },
        "score_summary": _score_summary(s),
        "bucket_counts": {str(k): int(v) for k, v in Counter(prepared["prediction_bucket"].tolist()).items()},
        "hard_negative_candidate": {
            "count": int(hard_neg.sum()),
            "mean_score": float(prepared.loc[hard_neg, "xai_prob"].mean()) if hard_neg.any() else None,
            "fp": int((hard_neg & (prepared["prediction_bucket"] == "fp")).sum()),
            "top5_enrichment": _top_fraction_enrichment(prepared, hard_neg, fraction=0.05),
        },
        "selected_bucket_counts": {str(k): int(v) for k, v in Counter(selected.get("prediction_bucket", pd.Series(dtype=str)).tolist()).items()},
    }


def _horizon_alias_suffix(key: str) -> str:
    value = str(key).lower()
    if "_" in value:
        return value.rsplit("_", 1)[-1]
    return value.replace("stroke_", "")


def _resolve_horizons(pred_df: pd.DataFrame, horizon: str) -> list[str]:
    available = [col.removeprefix("prob_") for col in pred_df.columns if col.startswith("prob_")]
    if not available:
        available = [key for key in horizon_label_keys() if f"prob_{key}" in pred_df.columns]
    if not available:
        raise ValueError("Prediction file does not contain prob_<horizon_key> multi-horizon columns.")
    raw = str(horizon or "all").strip().lower()
    if raw in {"all", "*"}:
        return available
    aliases = {key.lower(): key for key in available}
    for key in available:
        suffix = _horizon_alias_suffix(key)
        aliases[suffix] = key
        aliases[suffix.replace("d", "")] = key
    if raw not in aliases:
        raise ValueError(f"Unsupported horizon={horizon}. Available: {available}")
    return [aliases[raw]]


def _prediction_columns_for_horizon(pred_df: pd.DataFrame, horizon_key: str) -> tuple[str, str, str | None]:
    prob_col = f"prob_{horizon_key}"
    label_candidates = [f"y_true_{horizon_key}", f"label_{horizon_key}", f"stroke_label_{horizon_key}"]
    mask_candidates = [f"mask_{horizon_key}", f"mask_{horizon_key}_x", f"stroke_mask_{horizon_key}"]
    label_col = next((col for col in label_candidates if col in pred_df.columns), None)
    mask_col = next((col for col in mask_candidates if col in pred_df.columns), None)
    missing = []
    if prob_col not in pred_df.columns:
        missing.append(prob_col)
    if label_col is None:
        missing.append("/".join(label_candidates))
    if missing:
        raise ValueError(f"Missing columns for horizon={horizon_key}: {missing}")
    return prob_col, label_col, mask_col


def _resolve_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    strategy: str,
    decision_threshold: float | None,
    target_fpr: float,
    top_risk_fraction: float,
) -> tuple[float, dict]:
    strategy = str(strategy or "fixed").lower().strip()
    fixed = 0.5 if decision_threshold is None else float(decision_threshold)
    if strategy in {"fixed", "threshold"}:
        threshold = fixed
    elif strategy in {"fpr", "target_fpr"}:
        threshold = _threshold_for_target_fpr(y_true, scores, float(target_fpr))
    elif strategy in {"top_pct", "top_percent", "top_risk"}:
        threshold = _threshold_for_top_fraction(scores, float(top_risk_fraction))
    else:
        raise ValueError("threshold_strategy must be fixed, fpr, or top_pct")
    return float(threshold), {
        "strategy": strategy,
        "fixed_threshold": float(fixed),
        "target_fpr": float(target_fpr),
        "top_risk_fraction": float(top_risk_fraction),
    }


def _threshold_for_target_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 0.5
    n_neg = int((y_true == 0).sum())
    if n_neg == 0:
        return float(np.min(scores))
    order = np.argsort(-scores)
    sorted_scores = scores[order]
    sorted_y = y_true[order]
    fp = 0
    best_threshold = float(np.nextafter(float(np.max(scores)), np.inf))
    target_fpr = float(np.clip(target_fpr, 0.0, 1.0))
    pos = 0
    while pos < len(sorted_scores):
        threshold = float(sorted_scores[pos])
        while pos < len(sorted_scores) and float(sorted_scores[pos]) == threshold:
            if int(sorted_y[pos]) == 0:
                fp += 1
            pos += 1
        fpr = fp / float(n_neg)
        if fpr <= target_fpr:
            best_threshold = threshold
        else:
            break
    return float(best_threshold)


def _threshold_for_top_fraction(scores: np.ndarray, top_fraction: float) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 0.5
    fraction = float(np.clip(top_fraction, 1.0 / float(scores.size), 1.0))
    k = min(max(int(np.ceil(scores.size * fraction)), 1), scores.size)
    return float(np.sort(scores)[::-1][k - 1])


def _prediction_bucket(y_true: int, y_pred: int) -> str:
    if int(y_true) == 1 and int(y_pred) == 1:
        return "tp"
    if int(y_true) == 0 and int(y_pred) == 1:
        return "fp"
    if int(y_true) == 1 and int(y_pred) == 0:
        return "fn"
    return "tn"


def _hard_negative_mask(df: pd.DataFrame) -> pd.Series:
    if "tag_hard_negative_candidate" in df.columns:
        return df["tag_hard_negative_candidate"].astype(bool)
    tag_cols = [col for col in HARD_NEGATIVE_TAG_COLUMNS if col in df.columns]
    if not tag_cols:
        return pd.Series(False, index=df.index)
    return df[tag_cols].astype(bool).any(axis=1)


def _hard_negative_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    top5 = df["score_rank_desc"] <= max(int(np.ceil(len(df) * 0.05)), 1) if len(df) else pd.Series(False, index=df.index)
    for col in HARD_NEGATIVE_TAG_COLUMNS:
        if col not in df.columns:
            continue
        mask = df[col].astype(bool)
        sub = df[mask]
        rows.append({
            "tag": col.removeprefix("tag_"),
            "count": int(mask.sum()),
            "prevalence_in_observed": float(mask.mean()) if len(mask) else 0.0,
            "positive_rate": float(sub["xai_y_true"].mean()) if len(sub) else None,
            "mean_score": float(sub["xai_prob"].mean()) if len(sub) else None,
            "median_score": float(sub["xai_prob"].median()) if len(sub) else None,
            "fp": int((mask & (df["prediction_bucket"] == "fp")).sum()),
            "fn": int((mask & (df["prediction_bucket"] == "fn")).sum()),
            "tp": int((mask & (df["prediction_bucket"] == "tp")).sum()),
            "tn": int((mask & (df["prediction_bucket"] == "tn")).sum()),
            "top5_count": int((mask & top5).sum()),
            "top5_enrichment": _top_fraction_enrichment(df, mask, fraction=0.05),
        })
    return pd.DataFrame(rows)


def _history_length_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "history_length" not in df.columns:
        return pd.DataFrame()
    bins = [0, 1, 3, 7, 15, np.inf]
    labels = ["1", "2-3", "4-7", "8-15", "16+"]
    work = df.copy()
    work["history_length_bin"] = pd.cut(work["history_length"].fillna(0).astype(float), bins=bins, labels=labels, include_lowest=True)
    rows = []
    for name, sub in work.groupby("history_length_bin", observed=False):
        if len(sub) == 0:
            continue
        rows.append({
            "history_length_bin": str(name),
            "count": int(len(sub)),
            "positive_rate": float(sub["xai_y_true"].mean()),
            "mean_score": float(sub["xai_prob"].mean()),
            "fp": int((sub["prediction_bucket"] == "fp").sum()),
            "fn": int((sub["prediction_bucket"] == "fn").sum()),
            "tp": int((sub["prediction_bucket"] == "tp").sum()),
            "tn": int((sub["prediction_bucket"] == "tn").sum()),
        })
    return pd.DataFrame(rows)


def _bucket_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for bucket, sub in df.groupby("prediction_bucket"):
        rows.append({
            "prediction_bucket": bucket,
            "count": int(len(sub)),
            "mean_score": float(sub["xai_prob"].mean()) if len(sub) else None,
            "median_score": float(sub["xai_prob"].median()) if len(sub) else None,
            "mean_history_length": float(sub["history_length"].mean()) if "history_length" in sub.columns and len(sub) else None,
            "hard_negative_rate": float(_hard_negative_mask(sub).mean()) if len(sub) else None,
        })
    return pd.DataFrame(rows)


def _casebook_columns(df: pd.DataFrame) -> pd.DataFrame:
    base_cols = [
        "idx", "sample_id", "patient_id", "subject_id", "hadm_id", "admittime", "horizon_key",
        "xai_y_true", "xai_prob", "xai_y_pred", "prediction_bucket", "xai_threshold",
        "threshold_margin", "score_rank_desc", "score_percentile_top", "history_length", "history_length_full",
    ]
    prob_cols = [col for col in df.columns if col.startswith("prob_")]
    tag_cols = [col for col in HARD_NEGATIVE_TAG_COLUMNS if col in df.columns]
    cols = [col for col in base_cols + prob_cols + tag_cols if col in df.columns]
    return df[cols].copy()


def _score_summary(scores: np.ndarray) -> dict:
    if scores.size == 0:
        return {}
    return {
        "min": float(np.min(scores)),
        "p25": float(np.quantile(scores, 0.25)),
        "median": float(np.quantile(scores, 0.50)),
        "p75": float(np.quantile(scores, 0.75)),
        "max": float(np.max(scores)),
    }


def _top_fraction_enrichment(df: pd.DataFrame, mask: pd.Series, fraction: float) -> float | None:
    if len(df) == 0 or mask.sum() == 0:
        return None
    k = max(int(np.ceil(len(df) * float(fraction))), 1)
    top = df.nsmallest(k, "score_rank_desc").index
    overall_rate = float(mask.mean())
    top_rate = float(mask.loc[top].mean()) if len(top) else 0.0
    if overall_rate <= 0:
        return None
    return top_rate / overall_rate


def _first_float(df: pd.DataFrame, col: str) -> float | None:
    if col not in df.columns or df.empty:
        return None
    return float(df[col].iloc[0])


def _selection_tag(selection: str, threshold_strategy: str, decision_threshold: float | None, target_fpr: float, top_risk_fraction: float) -> str:
    strategy = str(threshold_strategy).lower().strip()
    if strategy == "fpr":
        suffix = f"fpr{int(round(float(target_fpr) * 100))}"
    elif strategy == "top_pct":
        suffix = f"top{int(round(float(top_risk_fraction) * 100))}pct"
    else:
        threshold = 0.5 if decision_threshold is None else float(decision_threshold)
        suffix = "thr" + str(threshold).replace(".", "p")
    return f"{_clean_tag(selection)}_{suffix}"


def _clean_tag(value: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in {"-", "_", "."}) else "_" for ch in str(value)).strip("._") or "xai"


def _write_global_summary(results_root: Path, output_dir_name: str, outputs: list[PredictionXAIResult]) -> None:
    if not outputs:
        return
    out_dir = results_root / output_dir_name / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in outputs:
        op = item.summary.get("operating_context", {})
        hn = item.summary.get("hard_negative_candidate", {})
        rows.append({
            "experiment": item.experiment,
            "fold": item.fold,
            "horizon_key": item.horizon_key,
            "selection": item.selection,
            "output_dir": str(item.output_dir),
            "num_observed": item.summary.get("num_observed"),
            "num_selected": item.summary.get("num_selected"),
            "threshold": op.get("threshold"),
            "prevalence": op.get("prevalence"),
            "precision": op.get("positive_precision"),
            "recall": op.get("positive_recall"),
            "fpr": op.get("false_positive_rate"),
            "hard_negative_count": hn.get("count"),
            "hard_negative_fp": hn.get("fp"),
            "hard_negative_top5_enrichment": hn.get("top5_enrichment"),
        })
    pd.DataFrame(rows).to_csv(out_dir / "runs.csv", index=False)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)
