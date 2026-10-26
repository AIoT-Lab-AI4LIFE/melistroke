#!/usr/bin/env python3
"""Clinical-only / M2H+clinical residual experiments, using the admission config.

warm_start reads immutable archived M1/M2H caches. scratch requires a separately
trained scratch base and fits a NEW readout before the residual. Both are staged
hybrids, not joint neural/tree backpropagation. No dataset/label/API is changed.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.run_internal_head_probe import (
    atomic_npz, extract_fold, file_sha, load_npz, prediction_frame, save_json, summarize,
)
from tools.run_internal_head_regularization import load_reference_head, preflight_reference, smoke_subset
from src.haced.clinical_timeline import (
    VERSION as TIMELINE_VERSION, build_timeline, coverage, evidence_counts, extract_visit, feature_names,
)
from src.haced.clinical_hybrid import ClinicalBooster, select_booster, train_priors, validate_settings
from src.haced.head_probe import check_disjoint, select_head
from src.haced.multihorizon import compute_multihorizon_metrics, save_multihorizon_metrics
from tools.calibrate_internal_haced import score_fold
import numpy as np
import pandas as pd
from scipy.special import expit
import yaml

VERSION = "internal_clinical_hybrid_v1"
MODELS = [("M2H_BASE", "base_calibration"), ("CLINICAL_ONLY", "clinical_only_calibration"),
          ("HYBRID", "calibration_diagnostic")]


def resolve_settings(raw, setup):
    section = deepcopy(raw["clinical_hybrid"])
    if setup not in {"warm_start", "scratch"}:
        raise ValueError("Unknown clinical hybrid setup.")
    validate_settings(section["booster"])
    settings = {**section, **section["setups"][setup], "setup": setup}
    settings.pop("setups")
    if setup == "scratch":
        experiment = raw["experiments"][settings["source_experiment"]]
        if (experiment.get("execution") != "train_from_scratch"
                or experiment.get("training", {}).get("init_checkpoint") is not None
                or experiment.get("training", {}).get("transfer_adapter", {}).get("enabled", False)):
            raise ValueError("Scratch hybrid must use a newly trained, non-transfer source experiment.")
    return settings


def prepare_timeline(cfg, directory):
    """One shared feature artifact, NOT another cohort. No label fitting."""
    from src.haced.benchmark import load_haced_bundle
    directory = Path(directory).resolve(); directory.mkdir(parents=True, exist_ok=True)
    signature = {"version": TIMELINE_VERSION, "cohort_sha256": file_sha(cfg["data"]["patients_jsonl"]),
        "extractor_sha256": file_sha(ROOT/"src/haced/clinical_timeline.py"),
        "history_validator_sha256": file_sha(ROOT/"src/haced/clinical_features.py"),
        "max_visits": cfg["data"]["max_visits"], "visit_truncation": cfg["data"]["visit_truncation"],
        "drop_all_zero_mask": cfg["data"]["drop_all_zero_mask"],
        "max_samples": cfg["data"].get("max_samples"), "feature_names": feature_names()}
    with (directory/".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt_path, array_path = directory/"manifest.json", directory/"features.npz"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["signature"] != signature:
                raise ValueError("Clinical feature cache is stale; choose a new clinical_cache directory.")
            for name, digest in receipt["files"].items():
                if not (directory/name).is_file() or file_sha(directory/name) != digest:
                    raise ValueError(f"Clinical artifact checksum changed: {name}")
            return load_npz(array_path), receipt
        bundle = load_haced_bundle(cfg)
        cache, fingerprints, samples, private = {}, {}, [], []
        for i, record in enumerate(bundle.records):
            visits = list(record.get("__input_visits_truncated__", record["input_visits"]))
            for visit in visits:
                key = (str(record["patient_id"]), str(visit["visit_id"]))
                allowed = {k: visit.get(k) for k in ("notes_vi", "diagnoses_icd", "labs", "vitals", "demographics",
                                                     "admit_time", "discharge_time", "acute_stroke_admission")}
                fingerprint = json.dumps(allowed, sort_keys=True, ensure_ascii=False)
                if key in cache:
                    if fingerprints[key] != fingerprint:
                        raise ValueError("Conflicting copies of a historical encounter; cannot deduplicate safely.")
                    continue
                cache[key] = extract_visit(visit); fingerprints[key] = fingerprint
                private.append({"patient_id": key[0], "visit_id": key[1], **cache[key]})
            samples.append(build_timeline(record, max_visits=bundle.max_visits, visit_cache=cache))
        matrix = np.stack(samples)
        arrays = {"clinical": matrix, "idx": np.arange(len(samples)),
                  "patient_id": np.asarray([str(r["patient_id"]) for r in bundle.records]),
                  "sample_id": np.asarray([str(r["sample_id"]) for r in bundle.records])}
        atomic_npz(array_path, arrays)
        # Quotes are deliberately restricted to a local 0600 private audit file.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as handle:
            for row in private:
                # NaN is not JSON; facts use null for missing, unrelated to mandatory event booleans.
                row["facts"] = {k: v if np.isfinite(v) else None for k, v in row["facts"].items()}
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
            temporary = handle.name
        audit = directory/"extraction_evidence_private.jsonl"
        os.chmod(temporary, 0o600); os.replace(temporary, audit)
        pd.DataFrame(coverage(matrix)).to_csv(directory/"feature_coverage.csv", index=False)
        quality = {"unique_historical_encounters": len(cache), "samples": len(samples),
            "evidence_status_counts": evidence_counts(cache), "llm_used": False,
            "event_labels_changed": False, "notes_language": "vi_original",
            "measurement_time": "encounter-documented; discharge is availability proxy, not measurement time",
            "score_scope": "fullExam/partExam only; unique integer NIHSS 0..42 or GCS 3..15",
            "unknown_concepts": "NaN, never absence; negated=-1, affirmed=1; conflicts=NaN",
            "allowed_record_fields": ["patient_id (identity only)", "index_time", "index_visit_id (guard)", "input_visits"],
            "limitations": ["Conservative rule extraction, not clinician-validated clinical concepts.",
                "Exam time is not known precisely; score deltas are encounter-level proxies.",
                "No medication/adherence inference or LLM summary; no index/future notes or semantic label reasons."]}
        save_json(directory/"extraction_quality.json", quality)
        names = ["features.npz", "extraction_evidence_private.jsonl", "feature_coverage.csv", "extraction_quality.json"]
        receipt = {"signature": signature, "files": {name: file_sha(directory/name) for name in names}}
        save_json(receipt_path, receipt)
        return arrays, receipt


def attach_clinical(parts, clinical):
    out = {}
    for name, part in parts.items():
        idx = np.asarray(part["idx"], int)
        if (idx < 0).any() or (idx >= len(clinical["idx"])).any():
            raise ValueError("Clinical index mapping out of bounds.")
        for key in ("idx", "sample_id", "patient_id"):
            np.testing.assert_array_equal(clinical[key][idx].astype(str), part[key].astype(str))
        out[name] = {**part, "clinical": clinical["clinical"][idx]}
    return out


def write_predictions(output, model_name, folder, parts, logits, keys, fold, provenance):
    target = output/folder; target.mkdir(parents=True, exist_ok=True)
    frames = {name: prediction_frame(parts[name], logits[name], keys) for name in ("val", "test")}
    rows, params, thresholds, predictions = score_fold(frames["val"], frames["test"], keys)
    for row in rows:
        row.update(model=model_name, fold=fold)
    predictions.to_csv(target/f"calibrated_predictions_fold_{fold}.csv", index=False)
    pd.DataFrame(rows).to_csv(target/f"metrics_fold_{fold}.csv", index=False)
    save_json(target/f"calibrator_fold_{fold}.json", {"parameters": params, "validation_thresholds": thresholds,
        "fit_partition": "val", "test_used_for_fitting": False, "provenance": provenance})
    for name, frame in frames.items():
        directory = target/"exports"/name; directory.mkdir(parents=True, exist_ok=True)
        frame.to_csv(directory/f"preds_fold_{fold}.csv", index=False)
    if model_name == "HYBRID":
        target = output/"predictions"; target.mkdir(exist_ok=True)
        frames["test"].to_csv(target/f"preds_fold_{fold}.csv", index=False)
        metrics = compute_multihorizon_metrics(parts["test"]["labels"], parts["test"]["masks"],
                                                expit(logits["test"]), keys)
        save_multihorizon_metrics(metrics, str(output/"results"), "test", fold)


def run_fold(parts, base, keys, settings, fold, output):
    output = Path(output); (output/"results").mkdir(parents=True, exist_ok=True)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        check_disjoint(parts[a], parts[b])
    train, val = parts["train"], parts["val"]
    prior = train_priors(train)
    priors = {name: np.broadcast_to(prior, p["labels"].shape).copy() for name, p in parts.items()}
    predictions = {"M2H_BASE": base}
    choices, importance = [], []
    for name, clinical_only in (("CLINICAL_ONLY", True), ("HYBRID", False)):
        offset = priors if clinical_only else base
        model = select_booster(train, val, offset["train"], offset["val"], feature_names(), settings,
                               clinical_only=clinical_only, logger=logging.getLogger("clinical_hybrid"))
        directory = output/"models"/f"fold_{fold}"/name
        model.save(directory); restored = ClinicalBooster.load(directory)
        z = {p: restored.decision_function(part["clinical"], offset[p]) for p, part in parts.items()}
        np.testing.assert_array_equal(z["val"], model.decision_function(val["clinical"], offset["val"]))
        predictions[name] = z
        choices.append({"model": name, "fold": fold, **model.selection["chosen"],
                        "baseline_validation_macro_AUPRC": model.selection["baseline_validation_macro_AUPRC"]})
        pd.DataFrame(model.selection["search"]).to_csv(output/"results"/f"search_{name}_fold_{fold}.csv", index=False)
        for h, tree in enumerate(model.models):
            gains = tree[:model.rounds].get_score(importance_type="gain") if tree is not None else {}
            for feature in feature_names():
                importance.append({"model": name, "fold": fold, "horizon": keys[h], "feature": feature,
                                   "gain": gains.get(feature, 0.), "selected_multiplier": model.multiplier})
    for name, folder in MODELS:
        write_predictions(output, name, folder, parts, predictions[name], keys, fold,
                          {"fit_partition": "train", "selection_partition": "val", "test_used_for_selection": False})
    save_json(output/"models"/f"fold_{fold}"/"clinical_priors.json", {"prior_logits": prior.tolist(), "fit_partition": "train"})
    pd.DataFrame(choices).to_csv(output/"results"/f"selection_fold_{fold}.csv", index=False)
    pd.DataFrame(importance).to_csv(output/"results"/f"feature_importance_fold_{fold}.csv", index=False)


def completion_files(output, fold):
    # Explicit per-fold outputs: a corrupt/incomplete model cannot count as complete.
    files = list((output/"models"/f"fold_{fold}").rglob("*.json"))
    files += list((output/"models").glob(f"linear_head_fold_{fold}.*"))
    files += list((output/"results").glob(f"*fold_{fold}.csv"))
    files += [output/"results"/f"test_metrics_fold_{fold}.json", output/"predictions"/f"preds_fold_{fold}.csv"]
    for _, folder in MODELS:
        target = output/folder
        files += [target/f"calibrated_predictions_fold_{fold}.csv", target/f"calibrator_fold_{fold}.json",
                  target/f"metrics_fold_{fold}.csv"]
        files += [target/"exports"/p/f"preds_fold_{fold}.csv" for p in ("val", "test")]
    return {str(path.relative_to(output)): file_sha(path) for path in files}


def validate_completed(output, fold):
    path = output/"results"/f"completion_fold_{fold}.json"
    if not path.exists():
        return False
    receipt = json.loads(path.read_text())
    for name, digest in receipt["files"].items():
        if not (output/name).is_file() or file_sha(output/name) != digest:
            raise ValueError(f"Completed fold {fold} artifact corrupted: {name}")
    return True


def finish_report(output, folds, smoke):
    summarize(output, folds, smoke, main_model="HYBRID", model_folders=MODELS,
        report_title="Clinical timeline hybrid: frozen neural base + source-grounded residual",
        experiment_note="Exploratory patient-disjoint CV. Base and clinical trees fit TRAIN only; settings/round/lambda "
            "selected on VAL macro AP, calibration/F1 thresholds also VAL-only. Clinical-only is an independent control. "
            "A zero residual exactly retains M2H. No index notes, outcome reasons, English notes, relabeling or oversampling. "
            "Rule-extracted concepts are not clinical gold labels. Gain importance is not causal evidence. "
            "Scratch means a new supervised neural base + new readout + trees, staged rather than joint backpropagation.")
    rows = []
    for fold in folds:
        a = pd.read_csv(output/"base_calibration"/f"calibrated_predictions_fold_{fold}.csv")
        b = pd.read_csv(output/"calibration_diagnostic"/f"calibrated_predictions_fold_{fold}.csv")
        identity = [c for c in a if c in {"idx", "patient_id", "sample_id"} or c.startswith(("mask_", "y_true_"))]
        pd.testing.assert_frame_equal(a[identity], b[identity])
        for key in [c.removeprefix("mask_") for c in a if c.startswith("mask_")]:
            mask = a[f"mask_{key}"].eq(1); y = a.loc[mask, f"y_true_{key}"].astype(bool)
            old = a.loc[mask, f"PLATT_PAV_VAL_F1_pred_{key}"].astype(bool)
            new = b.loc[mask, f"PLATT_PAV_VAL_F1_pred_{key}"].astype(bool)
            rows.append({"fold": fold, "horizon": key, "FN_to_TP": int((y&~old&new).sum()),
                "TP_to_FN": int((y&old&~new).sum()), "FP_to_TN": int((~y&old&~new).sum()),
                "TN_to_FP": int((~y&~old&new).sum()), "persistent_FN": int((y&~old&~new).sum())})
    pd.DataFrame(rows).to_csv(output/"paired_errors_by_fold.csv", index=False)
    pd.concat([pd.read_csv(output/"results"/f"selection_fold_{f}.csv") for f in folds]).to_csv(output/"selection_by_fold.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/haced_stroke_internal_admission.yaml")
    parser.add_argument("--setup", choices=["warm_start", "scratch"], default="warm_start")
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-samples", type=int, default=24)
    args = parser.parse_args()
    raw = yaml.safe_load(Path(args.config).read_text()); settings = resolve_settings(raw, args.setup)
    folds = sorted(args.folds or settings["folds"])
    if not folds or len(set(folds)) != len(folds) or any(f not in range(1, 6) for f in folds):
        parser.error("Unique folds 1..5 required.")
    if args.smoke_samples < 8:
        parser.error("--smoke-samples must be >=8")
    from tools.evaluate_multihorizon_checkpoint import _load_config
    cfg, source_name = _load_config(args.config, settings["source_experiment"], None, None, "five_fold")
    if cfg["data"].get("note_text_key") != "notes_vi" or cfg["data"].get("m1_features") != "time_struct":
        raise ValueError("A Vietnamese TIME+STRUCT source is required.")
    clinical, clinical_receipt = prepare_timeline(cfg, settings["clinical_cache"])
    if args.prepare_only:
        print(f"Clinical features ready: {len(clinical['idx'])} samples x {len(feature_names())} features | {settings['clinical_cache']}")
        return
    output = (args.output_dir or Path(cfg["paths"]["root_output_dir"])/settings["run_name"]).resolve()
    if args.smoke:
        output = output.with_name(output.name+"_smoke")
    reference = (ROOT/settings["reference_run"]).resolve() if args.setup == "warm_start" else None
    source = (ROOT/Path(cfg["paths"]["root_output_dir"])/source_name).resolve()
    for protected in (source, reference, Path(settings["clinical_cache"]).resolve()):
        if protected is not None and (output == protected or output in protected.parents or protected in output.parents):
            raise ValueError("Output must be separate from source runs and clinical cache.")
    hp = deepcopy(raw["head_probe"])
    hp.update(source_experiment=settings["source_experiment"], checkpoint_template=str(source/"models/haced_fold_{fold}_best.pth"))
    if reference:
        preflight_reference(reference, raw["head_probe"])
    elif not args.smoke:
        summary = source/"final_summary_folds.csv"
        if not summary.is_file() or set(pd.read_csv(summary)["fold"]) != {1, 2, 3, 4, 5}:
            raise ValueError("Finish all five scratch base folds before fitting the clinical hybrid.")
    source_hashes = {}
    for fold in range(1, 6):
        cp = source/"models"/f"haced_fold_{fold}_best.pth"
        contract_path = source/"results"/f"m1_contract_fold_{fold}.json"
        if not cp.is_file() or not contract_path.is_file():
            raise FileNotFoundError(f"Source fold {fold} missing. Train all scratch base folds first if using --setup scratch: {cp}")
        contract = json.loads(contract_path.read_text())
        if args.setup == "scratch" and (contract["config"]["training"].get("init_checkpoint") is not None
                or contract["config"]["training"].get("transfer_adapter", {}).get("enabled", False)):
            raise ValueError("Scratch source was initialized from a supervised checkpoint.")
        source_hashes[str(fold)] = {"checkpoint": file_sha(cp), "contract": file_sha(contract_path)}
        if reference:
            source_hashes[str(fold)]["head"] = file_sha(reference/f"models/linear_head_fold_{fold}.npz")
    booster_settings = deepcopy(settings["booster"])
    if args.smoke:
        booster_settings.update(max_rounds=10, eval_every=5, depths=[2], reg_lambdas=[10.], min_child_weight=1.)
    receipt = {"version": VERSION, "settings": settings, "source_hashes": source_hashes,
        "clinical_manifest": clinical_receipt, "head_settings": hp, "smoke": args.smoke,
        "smoke_samples": args.smoke_samples if args.smoke else 0, "booster_settings": booster_settings,
        "packages": {p: importlib.metadata.version(p) for p in ("xgboost", "numpy", "scikit-learn")},
        "code_sha256": {str(p.relative_to(ROOT)): file_sha(p) for p in (
            Path(__file__).resolve(), ROOT/"src/haced/clinical_hybrid.py", ROOT/"src/haced/clinical_timeline.py",
            ROOT/"tools/run_internal_head_probe.py", ROOT/"src/haced/head_probe.py", ROOT/"tools/calibrate_internal_haced.py")}}
    output.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("clinical_hybrid"); logger.setLevel(logging.INFO); logger.propagate = False
    with (output/".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another clinical hybrid process owns {output}") from exc
        manifest = output/"run_manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != receipt:
            raise ValueError("Config/code/source changed; choose a new output directory. Existing runs remain intact.")
        save_json(manifest, receipt)
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for handler in list(logger.handlers):
            logger.removeHandler(handler); handler.close()
        for handler in (logging.StreamHandler(), logging.FileHandler(output/"run.log")):
            handler.setFormatter(formatter); logger.addHandler(handler)
        start = time.perf_counter()
        try:
            save_json(output/"status.json", {"state": "running", "setup": args.setup, "smoke": args.smoke, "complete_5fold": False})
            for fold in folds:
                if validate_completed(output, fold):
                    logger.info("[Fold %d/5] Verified completed artifacts; skip", fold); continue
                save_json(output/"status.json", {"state": "running", "active_fold": fold, "setup": args.setup,
                    "smoke": args.smoke, "complete_5fold": False,
                    "completed_folds": [f for f in range(1, 6) if validate_completed(output, f)],
                    "elapsed_seconds": time.perf_counter()-start})
                logger.info("[Fold %d/5] %s | %d clinical features", fold, args.setup, len(feature_names()))
                parts, keys, signature, replay = extract_fold(cfg, hp, fold, reference if reference else output,
                    0, logger, require_cache=reference is not None, require_source_replay=reference is not None)
                if reference:
                    head, _ = load_reference_head(reference, fold, signature, parts, keys)
                else:
                    head, search = select_head(parts["train"], parts["val"], hp["c_grid"],
                                               max_iter=hp["max_iter"], tol=hp["tolerance"])
                    atomic_npz(output/f"models/linear_head_fold_{fold}.npz", head.to_arrays())
                    save_json(output/f"models/linear_head_fold_{fold}.json", {"search": search, "source": signature,
                        "fit_partition": "train", "selection_partition": "val", "test_used_for_selection": False,
                        "initialization": "fresh_readout_on_fresh_supervised_scratch_backbone"})
                if args.smoke:
                    parts = smoke_subset(parts, args.smoke_samples, fold)
                parts = attach_clinical(parts, clinical)
                base = {name: head.decision_function(part["features"]) for name, part in parts.items()}
                run_fold(parts, base, keys, booster_settings, fold, output)
                if (file_sha(source/"models"/f"haced_fold_{fold}_best.pth") != source_hashes[str(fold)]["checkpoint"]
                        or file_sha(source/"results"/f"m1_contract_fold_{fold}.json") != source_hashes[str(fold)]["contract"]):
                    raise ValueError("Source checkpoint/contract changed while running; do not train the source concurrently.")
                save_json(output/"results"/f"completion_fold_{fold}.json", {"fold": fold, "source": signature,
                    "replay": replay, "files": completion_files(output, fold), "test_used_for_selection": False})
                logger.info("[Fold %d/5] Complete | elapsed %.1f minutes", fold, (time.perf_counter()-start)/60)
            completed = [f for f in range(1, 6) if validate_completed(output, f)]
            finish_report(output, completed, args.smoke)
            status = json.loads((output/"status.json").read_text())
            save_json(output/"status.json", {**status, "state": "complete" if len(completed) == 5 else "partial_complete",
                "setup": args.setup, "elapsed_seconds": time.perf_counter()-start})
            logger.info("Saved report: %s", output/"report.html")
        except BaseException as exc:
            save_json(output/"status.json", {"state": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                "error": type(exc).__name__, "message": str(exc), "complete_5fold": False, "smoke": args.smoke})
            raise


if __name__ == "__main__":
    main()
