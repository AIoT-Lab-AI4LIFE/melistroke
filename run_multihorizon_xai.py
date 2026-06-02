from __future__ import annotations

import argparse

from src.sequence.multihorizon_xai import SELECTION_SUITES, run_multihorizon_prediction_xai


def _parse_selections(args: argparse.Namespace) -> list[str]:
    if args.suite_selections:
        return [part.strip().lower() for part in args.suite_selections.split(",") if part.strip()]
    if args.selection_suite != "none":
        return list(SELECTION_SUITES[args.selection_suite])
    return [args.selection]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prediction-level XAI/casebook analysis for multi-horizon stroke experiments."
    )
    parser.add_argument("--results-root", required=True, help="Root directory containing experiment folders.")
    parser.add_argument("--experiments", nargs="+", required=True, help="Experiment folder names under results root.")
    parser.add_argument("--fold", default="1", help="Fold id to analyze, or all to analyze every preds_fold_*.csv.")
    parser.add_argument("--horizon", default="all", help="Horizon key/alias, e.g. stroke_30d, 30d, or all.")
    parser.add_argument(
        "--selection",
        default="top_risk",
        choices=[
            "all", "tp", "fp", "fn", "tn", "top_risk", "borderline", "errors", "high_conf_errors",
            "hard_negative_fp", "hard_negative_top_risk",
        ],
        help="Case selection when --selection-suite none.",
    )
    parser.add_argument(
        "--selection-suite",
        default="important",
        choices=sorted(SELECTION_SUITES.keys()),
        help="Run a useful selection suite in one command.",
    )
    parser.add_argument(
        "--suite-selections",
        default=None,
        help="Comma-separated custom selection suite, e.g. top_risk,fp,fn,borderline,hard_negative_fp.",
    )
    parser.add_argument("--max-samples", type=int, default=0, help="Rows per selection. Use 0 for all selected rows.")
    parser.add_argument(
        "--threshold-strategy",
        default="fpr",
        choices=["fixed", "fpr", "top_pct"],
        help="Threshold for prediction buckets.",
    )
    parser.add_argument("--decision-threshold", type=float, default=None, help="Fixed threshold when strategy=fixed.")
    parser.add_argument("--target-fpr", type=float, default=0.10, help="Target FPR when strategy=fpr.")
    parser.add_argument("--top-risk-fraction", type=float, default=0.05, help="Top-risk fraction when strategy=top_pct.")
    parser.add_argument("--output-dir-name", default="xai_prediction", help="Output subdirectory under each experiment.")
    args = parser.parse_args()

    outputs = run_multihorizon_prediction_xai(
        results_root=args.results_root,
        experiments=list(args.experiments),
        fold=args.fold,
        horizon=args.horizon,
        selections=_parse_selections(args),
        max_samples=int(args.max_samples),
        threshold_strategy=args.threshold_strategy,
        decision_threshold=args.decision_threshold,
        target_fpr=float(args.target_fpr),
        top_risk_fraction=float(args.top_risk_fraction),
        output_dir_name=args.output_dir_name,
    )
    print(f"[DONE] Wrote {len(outputs)} prediction-level XAI run(s).")
    for item in outputs[:20]:
        print(f"- {item.experiment} {item.horizon_key} {item.selection}: {item.output_dir}")
    if len(outputs) > 20:
        print(f"... {len(outputs) - 20} more")


if __name__ == "__main__":
    main()
