import argparse
from pathlib import Path

from src.sequence.analysis import SequenceAnalysisConfig, SequenceAnalysisPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-experiment error analysis for sequence models."
    )
    parser.add_argument(
        "--results-root",
        type=str,
        default="results_sequence",
        help="Root directory that contains experiment folders.",
    )
    parser.add_argument(
        "--experiments",
        type=str,
        nargs="+",
        default=[
            "exp01_lstm",
            "exp02_ode_gat",
            "exp03_ethos_supervised_cv",
            "exp04_ethos_corelike_cv",
        ],
        help="Experiment folder names under results root.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results_sequence/analysis",
        help="Output directory for analysis artifacts.",
    )
    parser.add_argument(
        "--sequence-npz",
        type=str,
        default="data/sequence/sequence_data.npz",
        help="Path to sequence_data.npz for history-length and PCA analysis.",
    )
    parser.add_argument(
        "--class-names",
        type=str,
        nargs="+",
        default=["Class0", "Class1", "Class2"],
        help="Class display names in order of labels 0,1,2.",
    )
    parser.add_argument(
        "--high-conf-threshold",
        type=float,
        default=0.8,
        help="Threshold for high-confidence errors.",
    )
    parser.add_argument(
        "--hardest-top-k",
        type=int,
        default=300,
        help="Number of rows to export for hardest/easiest casebooks.",
    )
    parser.add_argument(
        "--pca-max-points",
        type=int,
        default=None,
        help="Optional downsampling limit for PCA plots.",
    )
    parser.add_argument(
        "--feature-dist-top-k",
        type=int,
        default=12,
        help="Number of top ranked features to analyze for distribution.",
    )
    parser.add_argument(
        "--feature-dist-plot-max-points",
        type=int,
        default=8000,
        help="Optional downsampling limit for feature-distribution plots.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for sampling and PCA.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    npz_path = Path(args.sequence_npz) if args.sequence_npz else None
    if npz_path is not None and not npz_path.exists():
        print(
            f"[WARN] sequence_npz not found at {npz_path}. "
            "History-length and PCA parts will be skipped."
        )
        npz_path = None

    cfg = SequenceAnalysisConfig(
        results_root=args.results_root,
        experiments=args.experiments,
        output_dir=args.output_dir,
        sequence_npz=npz_path,
        class_labels=tuple(range(len(args.class_names))),
        class_names=tuple(args.class_names),
        high_conf_threshold=float(args.high_conf_threshold),
        hardest_top_k=int(args.hardest_top_k),
        pca_max_points=args.pca_max_points,
        feature_dist_top_k=int(args.feature_dist_top_k),
        feature_dist_plot_max_points=args.feature_dist_plot_max_points,
        random_state=int(args.random_state),
    )
    pipeline = SequenceAnalysisPipeline(cfg)
    pipeline.run()
    print(f"[DONE] Analysis artifacts saved to: {cfg.output_dir}")


if __name__ == "__main__":
    main()
