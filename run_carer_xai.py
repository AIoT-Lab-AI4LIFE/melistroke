from __future__ import annotations

import argparse

from src.sequence.carer_xai import run_carer_xai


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
    "important": ["top_risk", "fn", "fp", "borderline", "hard_negative_fp"],
    "buckets": ["tp", "fp", "fn", "tn"],
    "comprehensive": ["top_risk", "tp", "fp", "fn", "borderline", "hard_negative_fp", "hard_negative_top_risk"],
}


def _parse_suite_selections(value: str | None) -> list[str] | None:
    if value is None:
        return None
    selections = [part.strip().lower() for part in value.split(",") if part.strip()]
    return selections or None


def _threshold_tag(strategy: str, decision_threshold: float | None, target_fpr: float, top_risk_fraction: float) -> str:
    strategy = str(strategy).lower().strip()
    if strategy == "fpr":
        return f"fpr{int(round(float(target_fpr) * 100))}"
    if strategy == "top_pct":
        return f"top{int(round(float(top_risk_fraction) * 100))}pct"
    threshold = 0.5 if decision_threshold is None else float(decision_threshold)
    return "thr" + str(threshold).replace(".", "p")


def _default_output_tag(selection: str, args: argparse.Namespace) -> str:
    return f"{selection}_{_threshold_tag(args.threshold_strategy, args.decision_threshold, args.target_fpr, args.top_risk_fraction)}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run XAI analysis for trained CARER-based stroke experiments."
    )
    parser.add_argument(
        "--config",
        default="configs/sequence_stroke_prediction_standard_carer_balanced_config.yaml",
        help="Path to CARER experiment config.",
    )
    parser.add_argument(
        "--experiment",
        required=True,
        help="Experiment name from the CARER config.",
    )
    parser.add_argument(
        "--fold",
        required=True,
        help="Fold id to analyze, or 'all' to run and aggregate every completed fold.",
    )
    parser.add_argument(
        "--selection",
        default="all",
        choices=[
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
        ],
        help=(
            "Which prediction subset to analyze. TP/FP/FN/TN are computed with "
            "the XAI decision threshold, not necessarily 0.5."
        ),
    )
    parser.add_argument(
        "--selection-suite",
        default="none",
        choices=["none", "important", "buckets", "comprehensive"],
        help=(
            "Run several useful selections in one command. important=top_risk,fn,fp,borderline,hard_negative_fp; "
            "buckets=tp,fp,fn,tn; comprehensive adds hard_negative_fp and hard_negative_top_risk."
        ),
    )
    parser.add_argument(
        "--suite-selections",
        type=str,
        default=None,
        help="Comma-separated custom suite, e.g. top_risk,fn,fp,borderline,hard_negative_fp.",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help="Optional output subfolder under xai/fold_<k>/<horizon>. Suite mode auto-tags each selection.",
    )
    parser.add_argument(
        "--horizon",
        type=str,
        default="auto",
        help="Multi-horizon key to explain, e.g. stroke_30d or 30d. Use all for every horizon.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=25,
        help="Maximum number of selected samples to explain. Use 0 for all.",
    )
    parser.add_argument(
        "--disable-visit-ablation",
        action="store_true",
        help="Skip visit-level ablation to reduce runtime.",
    )
    parser.add_argument(
        "--top-k-tokens",
        type=int,
        default=12,
        help="Number of top note/rationale tokens to keep per sample.",
    )
    parser.add_argument(
        "--allow-hf-network",
        action="store_true",
        help="Allow Hugging Face from_pretrained calls to reach the network instead of forcing local cache.",
    )
    parser.add_argument(
        "--threshold-strategy",
        default="fixed",
        choices=["fixed", "fpr", "top_pct"],
        help=(
            "How to define the XAI decision threshold for TP/FP/FN/TN. "
            "Use fixed for --decision-threshold, fpr for --target-fpr, "
            "or top_pct for --top-risk-fraction."
        ),
    )
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=None,
        help="Fixed decision threshold. Defaults to 0.5 when --threshold-strategy fixed.",
    )
    parser.add_argument(
        "--target-fpr",
        type=float,
        default=0.10,
        help="Target false-positive rate when --threshold-strategy fpr.",
    )
    parser.add_argument(
        "--top-risk-fraction",
        type=float,
        default=0.05,
        help="Top-risk fraction when --threshold-strategy top_pct, e.g. 0.05 for top 5%%.",
    )
    parser.add_argument(
        "--sample-idx",
        type=int,
        help="Analyze a specific dataset idx from the fold instead of using selection buckets.",
    )
    parser.add_argument(
        "--patient-id",
        type=int,
        help="Analyze a specific patient_id from the fold instead of using selection buckets.",
    )
    args = parser.parse_args()

    custom_suite = _parse_suite_selections(args.suite_selections)
    if custom_suite is not None:
        selections = custom_suite
    elif args.selection_suite != "none":
        selections = SELECTION_SUITES[args.selection_suite]
    else:
        selections = [args.selection]

    invalid = sorted(set(selections).difference(VALID_SELECTIONS))
    if invalid:
        parser.error(f"Unsupported suite selection(s): {', '.join(invalid)}")

    for selection in selections:
        output_tag = args.output_tag
        if len(selections) > 1:
            default_tag = _default_output_tag(selection, args)
            output_tag = default_tag if output_tag is None else f"{output_tag}_{default_tag}"

        run_carer_xai(
            config_path=args.config,
            experiment=args.experiment,
            fold_id=args.fold,
            selection=selection,
            max_samples=args.max_samples,
            enable_visit_ablation=not args.disable_visit_ablation,
            top_k_tokens=args.top_k_tokens,
            prefer_local_hf_cache=not args.allow_hf_network,
            threshold_strategy=args.threshold_strategy,
            decision_threshold=args.decision_threshold,
            target_fpr=args.target_fpr,
            top_risk_fraction=args.top_risk_fraction,
            output_tag=output_tag,
            sample_idx=args.sample_idx,
            patient_id=args.patient_id,
            horizon=args.horizon,
        )


if __name__ == "__main__":
    main()
