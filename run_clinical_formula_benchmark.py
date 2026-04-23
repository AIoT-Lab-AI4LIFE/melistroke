from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from risk_calculators.benchmark import run_formula_benchmark
from src.utils import set_seed, setup_logger


def main(config_path: str, experiment: str | None = None) -> None:
    with open(config_path, "r") as handle:
        config = yaml.safe_load(handle)

    exp_name = experiment or config.get("run_experiment")
    if not exp_name:
        raise ValueError("run_experiment is not set in config and --experiment not provided.")
    if exp_name not in config.get("experiments", {}):
        raise ValueError(f"Experiment '{exp_name}' not found in config.")

    set_seed(int(config["cv"]["random_state"]))

    root_output_dir = Path(config["paths"]["root_output_dir"])
    log_dir = root_output_dir / exp_name / "logs"
    logger = setup_logger(str(log_dir), f"clinical_formula_{exp_name}")
    logger.info("Loaded config: %s", config_path)
    logger.info("Running clinical formula experiment: %s", exp_name)

    summary = run_formula_benchmark(config=config, experiment=exp_name, logger=logger)
    logger.info("Completed %s | summary keys=%s", exp_name, sorted(summary.keys()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run clinical stroke risk formula benchmarks on the standard stroke cohort."
    )
    parser.add_argument(
        "--config",
        default="configs/clinical_risk_formula_config.yaml",
        help="Path to YAML config.",
    )
    parser.add_argument(
        "--experiment",
        default=None,
        help="Experiment name to run. Defaults to run_experiment in config.",
    )
    args = parser.parse_args()
    main(config_path=args.config, experiment=args.experiment)
