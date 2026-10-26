#!/usr/bin/env python3
"""M2A: warm-start selective HACED evidence adaptation; one admission config."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "2")

import argparse
from copy import deepcopy
import fcntl
import json
import logging
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
import yaml

from src.haced.evidence_adaptation import (VERSION, AdaptationTrainer, EvidenceAdapter, CONTEXT_KEYS,
    context_batches, pack_contexts, predict, validate_contexts)
from src.haced.clinical_features import check_contract, dataset_kwargs, file_sha, save_json
from src.haced.multihorizon import compute_multihorizon_metrics, save_multihorizon_metrics
from tools.run_internal_head_probe import (atomic_npz, extract_fold, load_npz, prediction_frame, summarize)
from tools.run_internal_head_regularization import load_reference_head, preflight_reference
from tools.calibrate_internal_haced import score_fold


def settings_from_config(raw):
    settings = deepcopy(raw["evidence_adaptation"])
    required = ("epochs", "patience", "gradient_accumulation_steps")
    if any(int(settings[k]) < 1 for k in required):
        raise ValueError("Positive epochs/patience/accumulation required.")
    for key in ("selection_min_delta", "evidence_learning_rate", "head_learning_rate",
                "evidence_anchor_weight", "head_anchor_weight", "grad_clip"):
        if not np.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"Positive finite {key} required.")
    return settings


def select_source_batches(part, batch_size, smoke_samples, seed):
    groups = [np.arange(i, min(i+batch_size, len(part["idx"]))) for i in range(0, len(part["idx"]), batch_size)]
    if smoke_samples and len(part["idx"]) > smoke_samples:
        chosen = np.sort(np.random.default_rng(seed).choice(len(groups), max(2, smoke_samples//batch_size), replace=False))
        groups = [groups[i] for i in chosen]
    positions = np.concatenate(groups)
    metadata = {key: values[positions] for key, values in part.items()}
    return groups, metadata


def source_model_and_data(cfg, settings, fold, reference, device):
    from transformers import AutoTokenizer
    from src.haced.benchmark import (load_haced_bundle, select_records_view, resolve_lab_stats,
        HACEDDataset, make_collate, build_haced_model, CANONICAL_RACE_CATEGORIES)
    from src.haced.checkpoints import load_haced_checkpoint
    checkpoint = (ROOT/Path(settings["checkpoint_template"].format(fold=fold))).resolve()
    contract = json.loads((checkpoint.parent.parent/f"results/m1_contract_fold_{fold}.json").read_text())
    config = deepcopy(cfg); config["model"].update(num_classes=5, num_horizons=5)
    bundle = load_haced_bundle(config)
    train_records = select_records_view(bundle.records, contract["train_idx"])
    mean, std, _ = resolve_lab_stats(config, train_records, bundle.lab_names, value_key=bundle.lab_value_key)
    m1 = dataset_kwargs(config, train_records)
    expected = {**contract, "config": deepcopy(config), "lab_mean": mean.tolist(), "lab_std": std.tolist(),
                "vital_stats": m1["m1_stats"], "cohort_sha256": file_sha(config["data"]["patients_jsonl"]),
                "icd_codes": bundle.icd_codes, "include_icd_other_bucket": bundle.include_icd_other_bucket}
    check_contract(contract, expected)
    local = bool(settings["local_files_only"])
    config["model"]["pretrained_kwargs"] = {"local_files_only": local}
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["note_encoder_name"], local_files_only=local)
    collate = make_collate(tokenizer, max_reason_len=config["training"].get("max_reason_tokens", 8),
        use_notes=True, max_note_len=config["training"]["max_note_tokens"], note_mode="visit",
        max_note_chunks=config["training"]["max_note_chunks"], note_word_segmenter=config["model"]["note_word_segmenter"])
    model = build_haced_model(config, len(bundle.icd_codes)+int(bundle.include_icd_other_bucket),
                             len(bundle.lab_names), 1+2+len(CANONICAL_RACE_CATEGORIES), output_dim=5)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    check_contract(saved.get("m1_contract"), expected)
    load_haced_checkpoint(model, saved, strict=True); del saved
    model.requires_grad_(False); model.to(device).eval()
    common = dict(icd_codes=bundle.icd_codes, include_icd_other_bucket=bundle.include_icd_other_bucket,
        lab_names=bundle.lab_names, rationale_map={}, max_visits=bundle.max_visits, use_rationale=False,
        lab_mean=mean, lab_std=std, lab_value_key=bundle.lab_value_key, normalize_labs=bundle.lab_value_key!="z_value",
        use_notes=True, note_sources=config["data"]["note_sources"], note_char_per_visit=config["data"].get("note_char_per_visit"),
        note_text_key="notes_vi", note_mode="visit", horizon_days=config["task"]["horizons_days"],
        time_unit="days", visit_time_key=config["data"].get("visit_time_key", "admit_time"),
        icd_source_prefix_size=config["data"].get("icd_source_prefix_size"),
        activate_other_for_residual_icd=config["data"].get("activate_other_for_residual_icd", False), **m1)
    datasets = {}
    for partition in ("train", "val", "test"):
        idx = np.asarray(contract[f"{partition}_idx"])
        datasets[partition] = HACEDDataset(select_records_view(bundle.records, idx), bundle.y_raw[idx], idx,
                                          label_masks=bundle.y_masks[idx], **common)
    return model, datasets, collate


def contexts_for_fold(adapter, datasets, collate, parts, settings, output, signature, fold, smoke_samples, logger):
    from torch.utils.data import DataLoader
    caches, metadata = {}, {}
    for j, (partition, part) in enumerate(parts.items()):
        groups, meta = select_source_batches(part, settings["batch_size"], smoke_samples, settings["seed"]+fold*10+j)
        metadata[partition] = meta
        path = output/f"context_cache/fold_{fold}/{partition}.npz"
        sig = {"version": VERSION, "source": signature, "idx": meta["idx"].tolist(),
               "source_batch_groups": [g.tolist() for g in groups],
               "adaptation_code_sha256": file_sha(ROOT/"src/haced/evidence_adaptation.py")}
        receipt = path.with_suffix(".json")
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved["signature"] != sig or saved["sha256"] != file_sha(path):
                raise ValueError("Frozen context cache changed/corrupted; use a new output directory.")
            caches[partition] = load_npz(path); validate_contexts(caches[partition])
            logger.info("Context cache hit fold=%s %s", fold, partition)
            continue
        batches, order = [], []
        loader = DataLoader(datasets[partition], batch_sampler=groups, collate_fn=collate, num_workers=0)
        device = next(adapter.parameters()).device
        adapter.eval(); replay_m1, replay_probe = [], []
        with torch.no_grad():
            for bi, batch in enumerate(loader):
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                context = adapter.encode(batch)
                features = adapter.features(context)
                replay_m1.append(adapter.backbone.bce_head(features).squeeze(-1)[:, adapter.active].cpu().numpy())
                replay_probe.append(adapter.readout(features[:, adapter.active]).cpu().numpy())
                batches.append({k: context[k].cpu().numpy().copy() for k in CONTEXT_KEYS})
                order.extend(batch["idx"].cpu().tolist())
                if bi == 0 or (bi+1) % 100 == 0 or bi+1 == len(loader):
                    logger.info("Encode frozen contexts fold=%s %s batch=%s/%s", fold, partition, bi+1, len(loader))
        np.testing.assert_array_equal(order, meta["idx"])
        z = np.concatenate(replay_m1)
        np.testing.assert_allclose(z, meta["source_logits"], atol=3e-4, rtol=1e-5)
        original_z = adapter.readout  # Compare with the sklearn head on archived original features.
        old_z = (((meta["features"]-original_z.mean.cpu().numpy())/original_z.scale.cpu().numpy())
                 *original_z.coef.detach().cpu().numpy()).sum(-1)+original_z.intercept.detach().cpu().numpy()
        new_z = np.concatenate(replay_probe)
        np.testing.assert_allclose(new_z, old_z, atol=1e-3, rtol=1e-5)
        cache = pack_contexts(batches, meta); atomic_npz(path, cache)
        save_json(receipt, {"signature": sig, "sha256": file_sha(path),
            "max_m1_logit_difference": float(np.max(np.abs(z-meta["source_logits"]))),
            "max_m2h_logit_difference": float(np.max(np.abs(new_z-old_z)))})
        caches[partition] = cache
    return caches, metadata


def export_comparison(adapter, caches, meta, reference, fold, output, keys, provenance):
    # Test is evaluated only AFTER validation has selected and restored best.
    folders = [("SOURCE_M1", "reference_calibration"), ("ORIGINAL_PROBE", "original_probe_calibration"),
               ("EVIDENCE_ADAPT", "calibration_diagnostic")]
    for model, folder in folders:
        frames = {}
        for partition in ("val", "test"):
            if model == "EVIDENCE_ADAPT":
                frames[partition] = prediction_frame(meta[partition], predict(adapter, caches[partition]), keys)
            else:
                origin = "reference_calibration" if model == "SOURCE_M1" else "calibration_diagnostic"
                frame = pd.read_csv(reference/f"{origin}/exports/{partition}/preds_fold_{fold}.csv",
                                    dtype={"sample_id": str, "patient_id": str}).set_index("idx")
                frames[partition] = frame.loc[meta[partition]["idx"]].reset_index()
        rows, params, thresholds, predictions = score_fold(frames["val"], frames["test"], keys)
        for row in rows:
            row.update(model=model, fold=fold)
        target = output/folder; target.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(target/f"metrics_fold_{fold}.csv", index=False)
        predictions.to_csv(target/f"calibrated_predictions_fold_{fold}.csv", index=False)
        save_json(target/f"calibrator_fold_{fold}.json", {"parameters": params, "validation_thresholds": thresholds,
            "fit_partition": "val", "test_used_for_fitting": False, "provenance": provenance})
        for partition, frame in frames.items():
            path = target/f"exports/{partition}"; path.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path/f"preds_fold_{fold}.csv", index=False)
        if model == "EVIDENCE_ADAPT":
            test = frames["test"]
            metrics = compute_multihorizon_metrics(caches["test"]["labels"], caches["test"]["masks"],
                test[[f"prob_{k}" for k in keys]].to_numpy(), keys)
            save_multihorizon_metrics(metrics, str(output/"results"), "test", fold)
            (output/"predictions").mkdir(exist_ok=True)
            test.to_csv(output/f"predictions/preds_fold_{fold}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/haced_stroke_internal_admission.yaml")
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve(); raw = yaml.safe_load(config_path.read_text())
    settings = settings_from_config(raw)
    source_settings = raw["head_probe"]
    reference = (ROOT/Path(settings["reference_run"])).resolve()
    preflight_reference(reference, source_settings)
    from tools.evaluate_multihorizon_checkpoint import _load_config
    cfg, _ = _load_config(str(config_path), source_settings["source_experiment"], None, None, "five_fold")
    folds = sorted(args.folds or settings["folds"])
    if not folds or len(folds) != len(set(folds)) or any(f not in range(1, 6) for f in folds):
        parser.error("Unique folds 1..5 required.")
    if cfg["data"].get("note_text_key") != "notes_vi" or cfg["data"].get("m1_features") != "time_struct":
        raise ValueError("Original Vietnamese TIME+STRUCT source required.")
    if args.smoke:
        settings.update(epochs=2, patience=2)
    device = torch.device(settings["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; explicitly configure evidence_adaptation.device=cpu if intended.")
    torch.set_num_threads(2)
    output = args.output_dir or Path(cfg["paths"]["root_output_dir"])/settings["run_name"]
    if args.smoke:
        output = output.with_name(output.name+"_smoke")
    output = output.resolve()
    source = (ROOT/Path(source_settings["checkpoint_template"].format(fold=1))).resolve().parent.parent
    for protected in (reference, source):
        if output == protected or output in protected.parents or protected in output.parents:
            raise ValueError("Adaptation output must be separate from source runs and their parents.")
    receipt = {"version": VERSION, "config_sha256": file_sha(config_path), "settings": settings, "smoke": args.smoke,
        "source_settings": source_settings,
        "code": {str(p.relative_to(ROOT)): file_sha(p) for p in (Path(__file__).resolve(),
            ROOT/"src/haced/evidence_adaptation.py", ROOT/"tools/run_internal_head_probe.py")}}
    output.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("evidence_adaptation"); logger.setLevel(logging.INFO); logger.propagate = False
    with (output/".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another adaptation process is writing this run.") from exc
        manifest = output/"run_manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != receipt:
            raise ValueError("Run config/code changed; use a new output directory.")
        if not args.resume and any((output/"models").glob("fold_*/*.pth")):
            raise FileExistsError("Existing adaptation checkpoints; pass --resume or use a new output directory.")
        save_json(manifest, receipt)
        for handler in (logging.StreamHandler(), logging.FileHandler(output/"run.log")):
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s")); logger.addHandler(handler)
        try:
            started = time.perf_counter()
            save_json(output/"status.json", {"state": "running", "complete_5fold": False, "smoke": args.smoke})
            for fold in folds:
                logger.info("[Fold %s/5] Verify immutable M1/M2H source", fold)
                torch.manual_seed(settings["seed"]+fold)
                parts, keys, signature, replay = extract_fold(cfg, source_settings, fold, reference, 0, logger, require_cache=True)
                readout, original_receipt = load_reference_head(reference, fold, signature, parts, keys)
                model, datasets, collate = source_model_and_data(cfg, {**source_settings, **settings}, fold, reference, device)
                active = [cfg["data"]["label_keys"].index(k) for k in keys]
                adapter = EvidenceAdapter(model, readout, active).to(device)
                trainable = {name: p.numel() for name, p in adapter.named_parameters() if p.requires_grad}
                save_json(output/f"results/trainable_contract_fold_{fold}.json", {
                    "parameters": trainable, "trainable_count": sum(trainable.values()),
                    "phobert_trainable_count": 0, "source": signature, "readout_sha256": original_receipt["state_sha256"]})
                logger.info("[Fold %s/5] Trainable=%s; PhoBERT/structured/GRU/gate frozen", fold, sum(trainable.values()))
                caches, metadata = contexts_for_fold(adapter, datasets, collate, parts, {**source_settings, **settings},
                    output, signature, fold, 24 if args.smoke else 0, logger)
                contract = {**receipt, "source": signature, "readout_sha256": original_receipt["state_sha256"],
                    "contexts": {p: file_sha(output/f"context_cache/fold_{fold}/{p}.npz") for p in caches}}
                trainer = AdaptationTrainer(adapter, caches["train"], caches["val"], {**settings, "seed": settings["seed"]+fold},
                    output/f"models/fold_{fold}", contract, logger)
                history = trainer.fit(resume=args.resume)
                pd.DataFrame(history).to_csv(output/f"results/history_fold_{fold}.csv", index=False)
                atomic_npz(output/f"results/validation_trajectory_fold_{fold}.npz", {
                    **{k: caches["val"][k] for k in ("idx", "sample_id", "patient_id", "labels", "masks")},
                    **{f"epoch_{epoch}": z for epoch, z in trainer.validation_logits.items()}})
                best = torch.load(trainer.best_path, map_location="cpu", weights_only=False)
                export_comparison(adapter, caches, metadata, reference, fold, output, keys,
                    {"source": signature, "best_epoch": best["best_epoch"], "test_used_for_selection": False})
                save_json(output/f"results/completion_fold_{fold}.json", {"fold": fold, "best_epoch": best["best_epoch"],
                    "baseline_val_AP": best["baseline_score"], "selected_val_AP": best["best_score"],
                    "checkpoint_sha256": file_sha(trainer.best_path), "test_used_for_selection": False})
                del adapter, trainer, model, datasets, parts, caches
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            completed = sorted(int(p.stem.split("_")[-1]) for p in (output/"results").glob("completion_fold_*.json"))
            summarize(output, completed, args.smoke, include_original=True, main_model="EVIDENCE_ADAPT",
                experiment_note="M2A selective evidence + readout adaptation, warm-start M1/M2H. Frozen original encoders/GRU/gate; no new input or labels. TRAIN masked BCE + parameter anchors; VAL AP selects epoch including epoch-zero fallback; VAL-only calibration/F1 thresholds. Original microbatch padding widths retained. Previously inspected outer tests: exploratory, not external clinical validation.")
            status = json.loads((output/"status.json").read_text())
            status.update(state="complete", elapsed_seconds=time.perf_counter()-started)
            save_json(output/"status.json", status)
            logger.info("Complete folds=%s full_5fold=%s elapsed=%.1fs report=%s", completed, status["complete_5fold"], status["elapsed_seconds"], output/"report.html")
        except Exception:
            logger.exception("Adaptation stopped; source artifacts untouched. Resume with --resume.")
            save_json(output/"status.json", {"state": "failed", "complete_5fold": False, "smoke": args.smoke})
            raise
        finally:
            for handler in list(logger.handlers):
                handler.close(); logger.removeHandler(handler)


if __name__ == "__main__":
    main()
