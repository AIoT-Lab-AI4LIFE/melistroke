"""Benchmark: predict a poor stroke discharge outcome from a single admission.

Runs nested, repeated, patient-grouped cross-validation for every experiment in the
config: hyper-parameters are searched inside each outer training fold, and the outer fold
is scored once with the winner. Nothing is tuned on data it is later scored against.

Usage:
  python run_stroke_outcome.py
  python run_stroke_outcome.py --experiments ref_lr_nihss_age full_xgboost
  python run_stroke_outcome.py --smoke     # 1 repeat x 5 candidates, for wiring checks
  python run_stroke_outcome.py --list
"""

from __future__ import annotations

import os

# Cap BLAS/OpenMP threads before numpy is imported -- these are read at load time, so a
# later assignment is ignored. Without this each worker spawns one thread per core, and
# `--n-jobs 8` on a 48-core box quietly becomes 8 x 48 = 384 threads fighting for it. With
# it, total load equals --n-jobs exactly. `setdefault` leaves an explicit env var alone.
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent / "src"))

from stroke_outcome.data import (  # noqa: E402
    build_dataset,
    describe_dataset,
    load_cohort,
    parse_feature_set,
)
from stroke_outcome.evaluation import CVConfig, SearchConfig, run_experiment  # noqa: E402
from stroke_outcome.models import FUSION_MODELS, available_models  # noqa: E402

RANKING_METRIC = "auprc_mean"


def build_model_kwargs(name: str, spec: dict, config: dict, feature_set) -> dict:
    """Fixed estimator settings for one experiment, as opposed to searched ones.

    Two things land here. Multimodal wiring -- which encoder cache to read, freeze vs LoRA,
    the concept grouping -- which the feature set cannot know. And, when `tune: false`, the
    experiment's `params` block: with tuning off there is no search space to override, so
    those values have to be set on the estimator directly or they would be read from the
    config, silently ignored, and the run would report defaults under the wrong label.
    """
    kwargs: dict = {}

    if spec["model"] in FUSION_MODELS:
        encoder = spec.get("encoder")
        if not encoder:
            raise SystemExit(f"Experiment '{name}' is multimodal but names no `encoder`.")
        text_cfg = config.get("text") or {}
        cache = Path(text_cfg.get("cache_root", "data/stroke_outcome/text")) / encoder
        if not cache.exists():
            raise SystemExit(
                f"Experiment '{name}' needs the text cache at {cache}, which does not exist.\n"
                f"Build it first:  python tools/build_text_embeddings.py --encoder {encoder}"
            )
        concept_groups = config.get("concept_groups")
        if not concept_groups:
            raise SystemExit(f"Experiment '{name}' is multimodal but the config has no `concept_groups`.")

        # A concept column absent from the feature set would be imputed out of thin air.
        known = set(feature_set.columns)
        for group, block in concept_groups.items():
            unknown = sorted(
                (set(block.get("numeric") or ()) | set(block.get("categorical") or ())) - known
            )
            if unknown:
                raise SystemExit(
                    f"Concept group '{group}' names columns missing from feature set "
                    f"'{feature_set.name}': {unknown}"
                )

        kwargs.update(
            text_cache=str(cache),
            encoder_key=encoder,
            finetune_mode=spec.get("finetune_mode", "freeze"),
            concept_groups=concept_groups,
            # Per experiment, because the right answer differs by mode: the frozen path
            # trains a small head over cached states and measures 2x *faster* on CPU than
            # on GPU, while LoRA back-propagates through the encoder and needs the GPU.
            device=spec.get("device", text_cfg.get("device", "auto")),
        )

    if not spec.get("tune", True) and spec.get("params"):
        kwargs.update(spec["params"])
    return kwargs


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_experiments(config: dict, requested: list[str] | None) -> dict[str, dict]:
    experiments = config.get("experiments") or {}
    if not experiments:
        raise SystemExit("Config defines no experiments.")
    if not requested:
        return experiments
    unknown = sorted(set(requested) - set(experiments))
    if unknown:
        raise SystemExit(f"Unknown experiments: {unknown}\nAvailable: {sorted(experiments)}")
    return {name: experiments[name] for name in requested}


def write_experiment_outputs(result, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    result.fold_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
    result.repeat_metrics.to_csv(out_dir / "repeat_metrics.csv", index=False)
    result.oof_predictions.to_csv(out_dir / "oof_predictions.csv", index=False)
    (out_dir / "best_params.json").write_text(
        json.dumps(result.best_params, indent=2, default=str), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(result.summary, indent=2, default=str), encoding="utf-8"
    )


def format_leaderboard(summaries: list[dict], prevalence: float) -> str:
    frame = pd.DataFrame(summaries).sort_values(RANKING_METRIC, ascending=False)
    lines = [
        "",
        "=" * 96,
        f"LEADERBOARD  (ranked by AUPRC; no-skill floor = prevalence = {prevalence:.3f})",
        "=" * 96,
        f"{'experiment':<24}{'features':<20}{'AUPRC':>16}{'AUROC':>16}{'Sens@90Spec':>14}",
        "-" * 96,
    ]
    for row in frame.itertuples():
        auprc = f"{row.auprc_mean:.3f}±{row.auprc_std:.3f}"
        auroc = f"{row.auroc_mean:.3f}±{row.auroc_std:.3f}"
        lines.append(
            f"{row.name:<24}{row.feature_set:<20}{auprc:>16}{auroc:>16}"
            f"{row.sens_at_90_spec_mean:>14.3f}"
        )
    lines.append("=" * 96)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=Path("configs/stroke_outcome_config.yaml"))
    parser.add_argument("--experiments", nargs="+", default=None, help="Subset to run.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Override the config output dir.")
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Worker processes (overrides cv.n_jobs). Each uses one thread, so this is "
        "the number of cores occupied. Shared box: keep it well under the core count.",
    )
    parser.add_argument("--list", action="store_true", help="List experiments and exit.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="1 repeat and 5 candidates: checks the wiring, not the science.",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    if args.list:
        text_cfg = config.get("text") or {}
        cache_root = Path(text_cfg.get("cache_root", "data/stroke_outcome/text"))
        print("Experiments:")
        for name, spec in (config.get("experiments") or {}).items():
            line = f"  {name:<28} model={spec['model']:<16} features={spec['features']:<20}"
            if spec.get("encoder"):
                cache = cache_root / spec["encoder"]
                ready = "cached" if cache.exists() else "NOT BUILT"
                line += f" encoder={spec['encoder']}/{spec.get('finetune_mode', 'freeze')} [{ready}]"
            print(line)
        print(f"\nModels available in this environment: {', '.join(available_models())}")
        missing = [
            spec["encoder"]
            for spec in (config.get("experiments") or {}).values()
            if spec.get("encoder") and not (cache_root / spec["encoder"]).exists()
        ]
        if missing:
            print(f"\nText caches to build first: {', '.join(sorted(set(missing)))}")
            for encoder in sorted(set(missing)):
                print(f"  python tools/build_text_embeddings.py --encoder {encoder}")
        return

    cv_cfg = config.get("cv", {})
    search_cfg = config.get("search", {})
    cv_config = CVConfig(
        outer_folds=cv_cfg.get("outer_folds", 5),
        outer_repeats=1 if args.smoke else cv_cfg.get("outer_repeats", 5),
        inner_folds=cv_cfg.get("inner_folds", 3),
        random_state=cv_cfg.get("random_state", 42),
        n_jobs=args.n_jobs if args.n_jobs is not None else cv_cfg.get("n_jobs", 8),
    )
    search_config = SearchConfig(
        n_iter=5 if args.smoke else search_cfg.get("n_iter", 40),
        scoring=search_cfg.get("scoring", "average_precision"),
        n_jobs=search_cfg.get("n_jobs", 1),
        random_state=search_cfg.get("random_state", 42),
    )

    cohort = load_cohort(config["data"]["cohort_csv"])
    feature_sets = {
        name: parse_feature_set(name, spec) for name, spec in config["feature_sets"].items()
    }
    experiments = resolve_experiments(config, args.experiments)

    out_dir = args.out_dir or Path(config["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    installed = set(available_models())
    workers = cv_config.n_jobs if cv_config.n_jobs > 0 else (os.cpu_count() or 1)
    print(f"Cohort          : {len(cohort)} admissions, {cohort['patient_code'].nunique()} patients")
    print(f"Outer CV        : {cv_config.outer_folds} folds x {cv_config.outer_repeats} repeats")
    print(f"Inner CV        : {cv_config.inner_folds} folds, {search_config.n_iter} candidates, "
          f"scoring={search_config.scoring}")
    print(f"Search          : RandomizedSearchCV, {search_config.n_iter} random draws per outer fold")
    print(f"CPU             : {workers} worker(s) x 1 thread on a {os.cpu_count()}-core box"
          f"{'  [!] using every core -- rude on a shared server' if workers >= (os.cpu_count() or 1) else ''}")
    print(f"Experiments     : {len(experiments)}")
    if args.smoke:
        print("MODE            : SMOKE (results are not meaningful)")
    print()

    summaries: list[dict] = []
    prevalence = 0.0
    for index, (name, spec) in enumerate(experiments.items(), start=1):
        model_name = spec["model"]
        if model_name not in installed:
            print(f"[{index}/{len(experiments)}] {name}: SKIPPED ({model_name} not installed)")
            continue

        feature_name = spec["features"]
        if feature_name not in feature_sets:
            raise SystemExit(f"Experiment '{name}' names unknown feature set '{feature_name}'.")

        dataset = build_dataset(cohort, feature_sets[feature_name])
        prevalence = dataset.prevalence

        tune = spec.get("tune", True)
        model_kwargs = build_model_kwargs(name, spec, config, dataset.feature_set)

        # One global worker count cannot be right for both device types: 8 CPU workers is
        # polite, 8 GPU workers is 8 CUDA contexts on a shared card. So an experiment may
        # carry its own. An explicit --n-jobs still wins -- that is the user speaking.
        fold_cv = cv_config
        if args.n_jobs is None and spec.get("n_jobs") is not None:
            fold_cv = replace(cv_config, n_jobs=int(spec["n_jobs"]))

        detail = f"model={model_name} features={feature_name}"
        if spec.get("encoder"):
            detail += (
                f" encoder={spec['encoder']}/{spec.get('finetune_mode', 'freeze')}"
                f" on {model_kwargs.get('device')}"
            )
        if fold_cv.n_jobs != cv_config.n_jobs:
            detail += f" [n_jobs={fold_cv.n_jobs}]"
        if not tune:
            detail += " [fixed params, no search]"
        print(f"[{index}/{len(experiments)}] {name}: {detail}", flush=True)

        started = time.time()
        result = run_experiment(
            name=name,
            dataset=dataset,
            model_name=model_name,
            cv_config=fold_cv,
            search_config=search_config,
            # With tuning off there is no space to override; those values were already set
            # on the estimator by build_model_kwargs.
            param_overrides=spec.get("params") if tune else None,
            tune=tune,
            model_kwargs=model_kwargs,
        )
        elapsed = time.time() - started

        write_experiment_outputs(result, out_dir / name)
        (out_dir / name / "dataset.json").write_text(
            json.dumps(describe_dataset(dataset), indent=2), encoding="utf-8"
        )

        summary = dict(result.summary)
        summary["seconds"] = round(elapsed, 1)
        summaries.append(summary)
        print(f"    AUPRC {summary['auprc_mean']:.3f}±{summary['auprc_std']:.3f} | "
              f"AUROC {summary['auroc_mean']:.3f}±{summary['auroc_std']:.3f} | "
              f"{elapsed:.0f}s", flush=True)

    if not summaries:
        raise SystemExit("No experiments ran.")

    leaderboard = pd.DataFrame(summaries).sort_values(RANKING_METRIC, ascending=False)
    leaderboard.to_csv(out_dir / "leaderboard.csv", index=False)
    print(format_leaderboard(summaries, prevalence))
    print(f"\nWrote -> {out_dir}/")
    print("  leaderboard.csv          ranked comparison")
    print("  <experiment>/            fold_metrics, repeat_metrics, oof_predictions, best_params")


if __name__ == "__main__":
    main()
