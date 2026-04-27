from __future__ import annotations

import argparse

from src.sequence.carer_xai import run_carer_xai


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
        choices=["all", "tp", "fp", "fn", "tn"],
        help="Which prediction subset to analyze.",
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

    run_carer_xai(
        config_path=args.config,
        experiment=args.experiment,
        fold_id=args.fold,
        selection=args.selection,
        max_samples=args.max_samples,
        enable_visit_ablation=not args.disable_visit_ablation,
        top_k_tokens=args.top_k_tokens,
        prefer_local_hf_cache=not args.allow_hf_network,
        sample_idx=args.sample_idx,
        patient_id=args.patient_id,
    )


if __name__ == "__main__":
    main()
