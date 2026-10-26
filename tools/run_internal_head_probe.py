#!/usr/bin/env python3
"""M2H: cached frozen-M1 linear head diagnostic on the existing patient folds.

Run the single config's head_probe section. No backbone optimizer or training
is constructed. C is selected on validation only; test is evaluated afterward.
Full extraction is resumable by verified per-partition caches. --smoke writes
to a separate directory and never produces a complete-five-fold result.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "2")

import argparse
from copy import deepcopy
import fcntl
import gc
import html
import importlib.metadata
import json
import logging
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.special import expit
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.haced.clinical_features import check_contract, file_sha, save_json
from src.haced.head_probe import (FrozenLinearHead, check_disjoint, frozen_head_inputs,
                                  select_head, validate_partition, VERSION)
from src.haced.multihorizon import compute_multihorizon_metrics, save_multihorizon_metrics, save_multihorizon_summary
from tools.calibrate_internal_haced import score_fold

POLICY = "PLATT_PAV_VAL_F1"


def atomic_npz(path, arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        np.savez_compressed(handle, **arrays); temporary = handle.name
    os.replace(temporary, path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as values:
        return {k: values[k].copy() for k in values.files}


def load_cache(path, signature):
    path = Path(path); receipt = path.with_suffix(".json")
    if not receipt.exists():
        return None
    saved = json.loads(receipt.read_text())
    if saved["signature"] != signature:
        raise ValueError(f"Stale representation cache; use a new output-dir: {path}")
    if not path.exists() or saved["sha256"] != file_sha(path):
        raise ValueError(f"Representation cache corrupted: {path}")
    part = load_npz(path); validate_partition(part)
    return part


def save_cache(path, signature, part):
    validate_partition(part); atomic_npz(path, part)
    save_json(Path(path).with_suffix(".json"), {"signature": signature, "sha256": file_sha(path)})


def prediction_frame(part, logits, keys, *, source=False):
    z = np.asarray(logits, float)
    if z.shape != part["labels"].shape or not np.isfinite(z).all():
        raise ValueError("Wrong/nonfinite prediction logits.")
    d = pd.DataFrame({key: part[key] for key in ("idx", "sample_id", "patient_id", "prior_acute", "history_length", "has_labs")})
    prob = part["source_probabilities"] if source else expit(z)
    for j, key in enumerate(keys):
        d[f"y_true_{key}"] = part["labels"][:, j].astype(int)
        d[f"mask_{key}"] = part["masks"][:, j].astype(int)
        d[f"logit_{key}"] = z[:, j]
        d[f"prob_{key}"] = prob[:, j]
        d[f"y_pred_{key}"] = (prob[:, j] >= .5).astype(int)
    return d


def confusion_counts(y, pred):
    y,pred=np.asarray(y,bool),np.asarray(pred,bool)
    tp,fp,fn,tn=(int((y&pred).sum()),int((~y&pred).sum()),int((y&~pred).sum()),int((~y&~pred).sum()))
    ratio=lambda a,b:float(a/b) if b else 0.
    return {'n':len(y),'positive':int(y.sum()),'TP':tp,'FP':fp,'FN':fn,'TN':tn,
            'Precision':ratio(tp,tp+fp),'Recall':ratio(tp,tp+fn),
            'F1':ratio(2*tp,2*tp+fp+fn),'FPR':ratio(fp,tn+fp)}


def check_replay(part, source_dir, partition, fold, keys, logger):
    path = Path(source_dir) / "calibration_diagnostic/exports" / partition / f"preds_fold_{fold}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Source calibration exports required for strict replay: {path}")
    expected = pd.read_csv(path, dtype={"sample_id": str, "patient_id": str}).set_index("idx")
    wanted = expected.loc[part["idx"]]
    if not np.array_equal(wanted.sample_id.astype(str), part["sample_id"].astype(str)):
        raise ValueError("Archived sample mapping changed.")
    if not np.array_equal(wanted.patient_id.astype(str), part["patient_id"].astype(str)):
        raise ValueError("Archived patient mapping changed.")
    for j, key in enumerate(keys):
        np.testing.assert_array_equal(wanted[f"y_true_{key}"], part["labels"][:, j])
        np.testing.assert_array_equal(wanted[f"mask_{key}"], part["masks"][:, j])
    original_prob = wanted[[f"prob_{key}" for key in keys]].to_numpy()
    original_z = wanted[[f"logit_{key}" for key in keys]].to_numpy()
    # Rebatched/subset inference changes dynamic padding and float32 GEMM order.
    # Check logits too, plus exact weights/contract/identities; do not require
    # bit identity to the source export's different batch composition.
    np.testing.assert_allclose(part["source_probabilities"], original_prob, atol=2e-5, rtol=1e-5)
    np.testing.assert_allclose(part["source_logits"], original_z, atol=3e-4, rtol=1e-5)
    result = {"partition": partition, "samples": len(part["idx"]),
              "max_abs_probability_difference": float(np.max(np.abs(part["source_probabilities"]-original_prob))),
              "max_abs_logit_difference": float(np.max(np.abs(part["source_logits"]-original_z)))}
    logger.info("Strict source replay %s fold=%s: %s", partition, fold, result)
    return result


def _partition_indices(indices, smoke_samples, seed):
    indices = np.asarray(indices, dtype=np.int64)
    if smoke_samples and len(indices) > smoke_samples:
        # Labels do not determine the smoke subset; this is never a benchmark.
        indices = np.sort(np.random.default_rng(seed).choice(indices, smoke_samples, replace=False))
    return indices


def extract_partition(model, dataset, collate, records, indices, active, settings, logger, name):
    import torch
    from torch.utils.data import DataLoader
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=int(settings["batch_size"]), shuffle=False,
                        num_workers=int(settings.get("num_workers", 0)), collate_fn=collate)
    features, logits, probs, ys, masks, order = [], [], [], [], [], []
    versions = {k: p._version for k, p in model.named_parameters()}
    started = time.perf_counter()
    for bi, batch_cpu in enumerate(loader):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch_cpu.items()}
        x, z, p = frozen_head_inputs(model, batch)
        if bi == 0:
            with torch.inference_mode(): direct = model(batch)["logits"]
            torch.testing.assert_close(z, direct, atol=2e-5, rtol=1e-5)
        features.append(x[:, active].cpu().numpy()); logits.append(z[:, active].cpu().numpy())
        probs.append(p[:, active].cpu().numpy()); ys.append(batch["targets"][:, active].cpu().numpy())
        masks.append(batch["target_masks"][:, active].cpu().numpy()); order.extend(batch["idx"].cpu().numpy().tolist())
        if bi == 0 or (bi+1) % int(settings.get("log_every_batches", 25)) == 0 or bi+1 == len(loader):
            elapsed = time.perf_counter()-started; eta = elapsed/(bi+1)*(len(loader)-bi-1)
            logger.info("Extract %s: batch %d/%d | elapsed=%.1f min | ETA=%.1f min",
                        name, bi+1, len(loader), elapsed/60, eta/60)
    if any(p.requires_grad or p._version != versions[k] for k, p in model.named_parameters()):
        raise RuntimeError("Frozen backbone changed during extraction.")
    if not np.array_equal(order, indices): raise ValueError("Dataloader changed sample order.")
    source = [records[i] for i in indices]
    visits = [r.get("__input_visits_truncated__", r["input_visits"]) for r in source]
    part = {"features": np.concatenate(features).astype(np.float32), "source_logits": np.concatenate(logits),
            "source_probabilities": np.concatenate(probs), "labels": np.concatenate(ys), "masks": np.concatenate(masks),
            "idx": np.asarray(order, dtype=np.int64), "sample_id": np.asarray([str(r["sample_id"]) for r in source]),
            "patient_id": np.asarray([str(r["patient_id"]) for r in source]),
            "prior_acute": np.asarray([any(v.get("acute_stroke_admission") is True for v in vs) for vs in visits]),
            "history_length": np.asarray([len(vs) for vs in visits]),
            "has_labs": np.asarray([any(l.get("value") is not None for v in vs for l in v.get("labs", [])) for vs in visits])}
    validate_partition(part)
    return part


def extract_fold(config, settings, fold_id, output, smoke_samples, logger, *, require_cache=False,
                 require_source_replay=True):
    import torch
    from transformers import AutoTokenizer
    from src.haced.benchmark import (load_haced_bundle, resolve_lab_stats, select_records_view,
                                    HACEDDataset, make_collate, build_haced_model, CANONICAL_RACE_CATEGORIES)
    from src.haced.checkpoints import load_haced_checkpoint
    from src.haced.clinical_features import dataset_kwargs
    from tools.evaluate_multihorizon_checkpoint import _find_haced_fold

    cfg = deepcopy(config); all_keys = list(cfg["data"]["label_keys"])
    keys = [f"stroke_{h}d" for h in cfg["task"]["primary_horizons_days"]]
    active = [all_keys.index(k) for k in keys]
    if cfg["model"].get("prediction_head") != "bce" or cfg["data"].get("m1_features") != "time_struct":
        raise ValueError("Use a TIME+STRUCT BCE source experiment.")
    if cfg["data"].get("note_text_key") != "notes_vi": raise ValueError("Original Vietnamese notes required.")
    cfg["model"].update(num_classes=len(all_keys), num_horizons=len(all_keys))
    checkpoint = Path(settings["checkpoint_template"].format(fold=fold_id))
    if not checkpoint.is_absolute(): checkpoint = ROOT/checkpoint
    source = checkpoint.parent.parent
    contract_path = source/"results"/f"m1_contract_fold_{fold_id}.json"
    if not checkpoint.is_file() or not contract_path.is_file():
        raise FileNotFoundError(f"Missing M1 checkpoint/contract for fold {fold_id}: {checkpoint}")
    saved_contract = json.loads(contract_path.read_text())
    bundle = load_haced_bundle(cfg)
    fold, n_folds = _find_haced_fold(cfg, bundle.y_raw, bundle.groups, fold_id, bundle.y_masks)
    if n_folds != 5: raise ValueError("Only the archived five-fold protocol is supported.")
    for partition in ("train", "val", "test"):
        if saved_contract[f"{partition}_idx"] != getattr(fold, f"{partition}_idx").tolist():
            raise ValueError("Source checkpoint split differs from current config.")
    train_records = select_records_view(bundle.records, fold.train_idx)
    lab_mean, lab_std, _ = resolve_lab_stats(cfg, train_records, bundle.lab_names, value_key=bundle.lab_value_key)
    m1_options = dataset_kwargs(cfg, train_records)
    expected = {**saved_contract, "config": deepcopy(cfg), "lab_mean": lab_mean.tolist(), "lab_std": lab_std.tolist(),
                "vital_stats": m1_options["m1_stats"], "icd_codes": bundle.icd_codes,
                "include_icd_other_bucket": bundle.include_icd_other_bucket,
                "cohort_sha256": file_sha(cfg["data"]["patients_jsonl"])}
    check_contract(saved_contract, expected)
    packages = {n: importlib.metadata.version(n) for n in ["torch", "transformers", "underthesea", "numpy"]}
    signature_base = {"version": VERSION, "source_checkpoint_sha256": file_sha(checkpoint),
                      "cohort_sha256": expected["cohort_sha256"], "contract_sha256": file_sha(contract_path),
                      "feature_extractor_sha256": file_sha(ROOT/"src/haced/model.py"),
                      "dataset_code_sha256": file_sha(ROOT/"src/haced/benchmark.py"),
                      "clinical_features_sha256": file_sha(ROOT/"src/haced/clinical_features.py"),
                      "probe_extractor_sha256": file_sha(ROOT/"src/haced/head_probe.py"),
                      "keys": keys, "fold": fold_id, "packages": packages,
                      "smoke_samples": smoke_samples, "batch_size": int(settings["batch_size"])}
    parts, indices, signatures = {}, {}, {}
    cache_root = output/"representation_cache"/f"fold_{fold_id}"
    for j, partition in enumerate(("train", "val", "test")):
        indices[partition] = _partition_indices(getattr(fold, f"{partition}_idx"), smoke_samples, 42+fold_id*10+j)
        signatures[partition] = {**signature_base, "partition": partition, "idx": indices[partition].tolist()}
        parts[partition] = load_cache(cache_root/f"{partition}.npz", signatures[partition])
        if parts[partition] is not None:
            if not np.array_equal(parts[partition]["idx"], indices[partition]): raise ValueError("Cache index order mismatch.")
            logger.info("Cache hit fold=%d %s (%d samples)", fold_id, partition, len(indices[partition]))
    missing = [k for k in parts if parts[k] is None]
    if missing and require_cache:
        raise FileNotFoundError(f"Read-only cache reuse requires all partitions for fold {fold_id}: {missing}")
    if missing:
        local = bool(settings.get("local_files_only", True))
        cfg["model"]["pretrained_kwargs"] = {"local_files_only": local}
        tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["note_encoder_name"], local_files_only=local)
        collate = make_collate(tokenizer, max_reason_len=cfg["training"].get("max_reason_tokens", 8),
            use_notes=True, max_note_len=cfg["training"]["max_note_tokens"], note_mode="visit",
            max_note_chunks=cfg["training"]["max_note_chunks"], note_word_segmenter=cfg["model"]["note_word_segmenter"])
        device_name = settings.get("device", "cuda")
        if device_name == "auto": device_name = "cuda" if torch.cuda.is_available() else "cpu"
        if str(device_name).startswith("cuda") and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; set head_probe.device=cpu explicitly.")
        device = torch.device(device_name)
        model = build_haced_model(cfg, len(bundle.icd_codes)+int(bundle.include_icd_other_bucket),
            len(bundle.lab_names), 1+2+len(CANONICAL_RACE_CATEGORIES), output_dim=len(all_keys))
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        check_contract(state.get("m1_contract"), expected)
        load_haced_checkpoint(model, state, strict=True); del state
        model.requires_grad_(False); model.to(device).eval()
        common = dict(icd_codes=bundle.icd_codes, include_icd_other_bucket=bundle.include_icd_other_bucket,
            lab_names=bundle.lab_names, rationale_map={}, max_visits=bundle.max_visits, use_rationale=False,
            lab_mean=lab_mean, lab_std=lab_std, lab_value_key=bundle.lab_value_key,
            normalize_labs=bundle.lab_value_key!="z_value", use_notes=True, note_sources=cfg["data"]["note_sources"],
            note_char_per_visit=cfg["data"].get("note_char_per_visit"), note_text_key="notes_vi", note_mode="visit",
            horizon_days=cfg["task"]["horizons_days"], time_unit="days", visit_time_key=cfg["data"].get("visit_time_key", "admit_time"),
            icd_source_prefix_size=cfg["data"].get("icd_source_prefix_size"),
            activate_other_for_residual_icd=cfg["data"].get("activate_other_for_residual_icd", False), **m1_options)
        for partition in missing:
            ii = indices[partition]
            ds = HACEDDataset(select_records_view(bundle.records, ii), bundle.y_raw[ii], ii,
                              label_masks=bundle.y_masks[ii], **common)
            parts[partition] = extract_partition(model, ds, collate, bundle.records, ii, active, settings, logger,
                                                  f"fold {fold_id}/5 {partition}")
            save_cache(cache_root/f"{partition}.npz", signatures[partition], parts[partition])
        del model; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    # Verify source predictions on val and test, not merely matching tensor sizes.
    replay = ([check_replay(parts[k], source, k, fold_id, keys, logger) for k in ("val", "test")]
              if require_source_replay else [])
    if not require_source_replay:
        # New scratch sources need no pre-existing calibration directory. Their
        # test export must still reproduce the original training run.
        expected = pd.read_csv(source/"predictions"/f"preds_fold_{fold_id}.csv",
                               dtype={"sample_id": str, "patient_id": str}).set_index("idx")
        part = parts["test"]; wanted = expected.loc[part["idx"]]
        for field in ("sample_id", "patient_id"):
            np.testing.assert_array_equal(wanted[field].astype(str), part[field].astype(str))
        np.testing.assert_allclose(part["source_probabilities"], wanted[[f"prob_{k}" for k in keys]],
                                   atol=2e-5, rtol=1e-5)
        for j, key in enumerate(keys):
            np.testing.assert_array_equal(wanted[f"y_true_{key}"], part["labels"][:, j])
            np.testing.assert_array_equal(wanted[f"mask_{key}"], part["masks"][:, j])
        replay.append({"partition": "test", "source": "fresh_scratch_training_export", "samples": len(part["idx"])})
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(parts[a]["patient_id"]) & set(parts[b]["patient_id"]): raise ValueError("Patient split leakage.")
    return parts, keys, signature_base, replay


def run_fold(parts, keys, settings, fold, output, signature, replay, *, reference_head=None, reference_receipt=None):
    train, val, test = (parts[k] for k in ("train", "val", "test"))
    for a,b in ((train,val),(train,test),(val,test)):check_disjoint(a,b)
    head, search = select_head(train, val, settings["c_grid"], max_iter=settings.get("max_iter", 2000),
                               tol=settings.get("tolerance", 1e-6))
    models = output/"models"; models.mkdir(exist_ok=True)
    state = models/f"linear_head_fold_{fold}.npz"; atomic_npz(state, head.to_arrays())
    restored = FrozenLinearHead.from_arrays(load_npz(state))
    np.testing.assert_allclose(head.decision_function(val["features"]), restored.decision_function(val["features"]), atol=1e-12)
    receipt = {"source": signature, "fit_partition": "train", "selection_partition": "val", "test_used_for_selection": False,
               "selected_C": head.C, "search": search, "state_sha256": file_sha(state),
               "class_weight": None, "backbone_updated": False, "replay_checks": replay,
               "interpretation": "Frozen readout diagnostic, not DFR and not a clinically approved model."}
    save_json(state.with_suffix(".json"), receipt)
    results = output/"results"; results.mkdir(exist_ok=True)
    pd.DataFrame(search).to_csv(results/f"head_selection_fold_{fold}.csv", index=False)
    all_rows = []
    models = [("SOURCE_M1", None, "reference_calibration"), ("LINEAR_PROBE", head, "calibration_diagnostic")]
    if reference_head is not None:
        if reference_receipt is None:
            raise ValueError("Original probe comparison requires its provenance receipt.")
        models.append(("ORIGINAL_PROBE", reference_head, "original_probe_calibration"))
    for name, readout, folder in models:
        is_source = name == "SOURCE_M1"
        z_val = val["source_logits"] if is_source else readout.decision_function(val["features"])
        # Test has not entered fitting or C selection above.
        z_test = test["source_logits"] if is_source else readout.decision_function(test["features"])
        vf = prediction_frame(val, z_val, keys, source=is_source)
        tf = prediction_frame(test, z_test, keys, source=is_source)
        target = output/folder; target.mkdir(exist_ok=True)
        rows, parameters, thresholds, predictions = score_fold(vf, tf, keys)
        for row in rows: row.update(fold=fold, model=name)
        all_rows.extend(rows)
        predictions.to_csv(target/f"calibrated_predictions_fold_{fold}.csv", index=False)
        save_json(target/f"calibrator_fold_{fold}.json", {"parameters": parameters, "validation_thresholds": thresholds,
            "provenance": reference_receipt if name == "ORIGINAL_PROBE" else receipt,
            "fit_partition": "val", "test_used_for_fitting": False})
        pd.DataFrame(rows).to_csv(target/f"metrics_fold_{fold}.csv", index=False)
        for part, df in (("val", vf), ("test", tf)):
            directory = target/"exports"/part; directory.mkdir(parents=True, exist_ok=True)
            df.to_csv(directory/f"preds_fold_{fold}.csv", index=False)
        if name == "LINEAR_PROBE":
            pred_dir=output/"predictions"; pred_dir.mkdir(exist_ok=True); tf.to_csv(pred_dir/f"preds_fold_{fold}.csv",index=False)
            metrics=compute_multihorizon_metrics(test["labels"],test["masks"],expit(z_test),keys)
            save_multihorizon_metrics(metrics,str(results),"test",fold)
    save_json(results/f"completion_fold_{fold}.json", {"receipt": receipt, "keys": keys})
    return pd.DataFrame(all_rows)


def summarize(output, folds, smoke, *, include_original=False, main_model="LINEAR_PROBE", experiment_note=None,
              model_folders=None, report_title=None):
    complete = list(folds) == list(range(1, 6)) and not smoke
    rows=[]; group_rows=[]; pred_frames=[]; budget_rows=[]
    models = [("SOURCE_M1", "reference_calibration"), (main_model, "calibration_diagnostic")]
    if include_original:
        models.append(("ORIGINAL_PROBE", "original_probe_calibration"))
    if model_folders is not None:
        models = list(model_folders)
    for fold in folds:
        for model, folder in models:
            rows.append(pd.read_csv(output/folder/f"metrics_fold_{fold}.csv"))
            raw=pd.read_csv(output/folder/"exports/test"/f"preds_fold_{fold}.csv")
            cal=pd.read_csv(output/folder/f"calibrated_predictions_fold_{fold}.csv")
            keys=[c.removeprefix("mask_") for c in raw if c.startswith("mask_")]
            for group, mask in {"all":np.ones(len(raw),bool),"prior_acute":raw.prior_acute.astype(bool),
                "no_prior_acute_recorded":~raw.prior_acute.astype(bool),"one_history":raw.history_length.eq(1),
                "two_plus_history":raw.history_length.ge(2),
                "prior_multi_labs":raw.prior_acute.astype(bool)&raw.history_length.ge(2)&raw.has_labs.astype(bool)}.items():
                for key in keys:
                    obs=raw[f"mask_{key}"].eq(1)&mask
                    from src.haced.multihorizon import _binary_horizon_metrics
                    metric=_binary_horizon_metrics(raw.loc[obs,f"y_true_{key}"].to_numpy(),raw.loc[obs,f"prob_{key}"].to_numpy(),.5)
                    confusion=confusion_counts(raw.loc[obs,f"y_true_{key}"],cal.loc[obs,f"{POLICY}_pred_{key}"])
                    ranked=raw.loc[obs].sort_values([f"logit_{key}","idx"],ascending=[False,True])
                    # Within-group budget; not the global top20 intersection.
                    chosen=ranked.head(int(.2*len(ranked)))
                    if group == "all":
                        for fraction in (.05, .1, .2):
                            selected=ranked.head(int(fraction*len(ranked)))
                            tp=int(selected[f"y_true_{key}"].sum()); positive=int(ranked[f"y_true_{key}"].sum())
                            budget_rows.append({"model":model,"fold":fold,"horizon":key,"fraction":fraction,
                                "alerts":len(selected),"TP":tp,"positive":positive,
                                "Precision":tp/len(selected) if len(selected) else np.nan,
                                "Recall":tp/positive if positive else np.nan})
                    group_rows.append({"model":model,"fold":fold,"group":group,"horizon":key,
                        "AUC":metric["AUC"],"AUPRC":metric["AUPRC"],"valid_binary":metric["valid_binary"],
                        "top20_within_group_TP":int(chosen[f"y_true_{key}"].sum()),
                        "top20_within_group_alerts":len(chosen),**confusion})
            if model==main_model:raw["fold"]=fold;pred_frames.append(raw)
    frame=pd.concat(rows,ignore_index=True);frame.to_csv(output/"comparison_metrics_by_fold.csv",index=False)
    groups=pd.DataFrame(group_rows);groups.to_csv(output/"subgroup_metrics_by_fold.csv",index=False)
    budget=pd.DataFrame(budget_rows);budget.to_csv(output/"budget_metrics_by_fold.csv",index=False)
    budget_summary=budget.groupby(["model","horizon","fraction"])[["TP","alerts","positive"]].sum()
    budget_summary["Precision"]=budget_summary.TP/budget_summary.alerts.replace(0,np.nan)
    budget_summary["Recall"]=budget_summary.TP/budget_summary.positive.replace(0,np.nan)
    budget_summary.to_csv(output/"budget_summary.csv")
    group_summary=groups.groupby(["model","group","horizon"])[["AUC","AUPRC","F1","Precision","Recall"]].agg(["mean","std","count"])
    group_summary.to_csv(output/"subgroup_summary.csv")
    columns=["AUC","AUPRC","Brier","ECE","F1","Precision","Recall",
             "Recall_at_FPR_5","Recall_at_FPR_10","Recall_at_FPR_20"]
    macro=frame.groupby(["model","variant","fold"])[columns].mean().groupby(["model","variant"]).agg(["mean","std"])
    macro.to_csv(output/"comparison_macro.csv")
    for model,folder in models:
        d=frame[frame.model.eq(model)];d.to_csv(output/folder/"metrics_by_fold.csv",index=False)
        d.groupby(["variant","horizon"])[columns].agg(["mean","std"]).to_csv(output/folder/"summary_by_horizon.csv")
        d.groupby(["variant","fold"])[columns].mean().groupby("variant").agg(["mean","std"]).to_csv(output/folder/"summary_macro.csv")
    if complete:
        metrics=[json.loads((output/"results"/f"test_metrics_fold_{fold}.json").read_text()) for fold in folds]
        save_multihorizon_summary(metrics,str(output))
        pd.concat(pred_frames).sort_values("idx").to_csv(output/"oof_predictions.csv",index=False)
    # Small human-readable HTML only; no clinical notes or patient identities.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys=frame.horizon.unique();fig,axes=plt.subplots(len(models),len(keys),figsize=(12,3*len(models)),squeeze=False)
    for i,(model,_) in enumerate(models):
        for j,key in enumerate(keys):
            d=frame[frame.model.eq(model)&frame.horizon.eq(key)&frame.variant.eq(POLICY)]
            matrix=np.array([[d.TN.sum(),d.FP.sum()],[d.FN.sum(),d.TP.sum()]])
            ax=axes[i,j];ax.imshow(matrix/matrix.sum(1,keepdims=True).clip(min=1),vmin=0,vmax=1,cmap="Blues")
            for (r,c),n in np.ndenumerate(matrix):ax.text(c,r,str(int(n)),ha="center",va="center",color="black")
            ax.set(xticks=[0,1],xticklabels=["Predict -","Predict +"],yticks=[0,1],yticklabels=["True -","True +"],title=f"{model}: {key}")
    fig.suptitle("Validation-calibrated / validation-F1 confusion: "+("SMOKE ONLY" if smoke else f"{len(folds)} folds"));fig.tight_layout()
    fig.savefig(output/"confusion_tuned.png",dpi=140);plt.close(fig)
    note=("SMOKE ONLY — no performance conclusion." if smoke else
          "Exploratory readout diagnostic on previously inspected outer folds. Scaling/fitting TRAIN only; common C selected on validation AP. Calibration/F1 thresholds use validation. No backbone update, new feature, sampling or group loss. Not full DFR. AUPRC/ROC are mean-fold; confusion is pooled OOF. Subgroup top20 is within-group, not the global budget.")
    if include_original:
        note += " LINEAR_PROBE = extended regularization grid; ORIGINAL_PROBE = fixed archived M2H head; SOURCE_M1 = original M1 head. Test results do not choose C or automatically promote a model."
    if experiment_note is not None:
        note = ("SMOKE ONLY — no performance conclusion. " if smoke else "") + experiment_note
    title = report_title or ("M2H frozen head diagnostic" if main_model == "LINEAR_PROBE" else "M2A selective evidence adaptation")
    (output/"report.html").write_text('<!doctype html><html><meta charset="utf-8"><title>'+title+'</title><style>body{font:15px system-ui;margin:32px}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #ddd}img{max-width:1200px;width:100%}</style><h1>'+title+'</h1><p>'+html.escape(note)+'</p>'+macro.round(5).to_html()+'<h2>Subgroups (validation-tuned)</h2>'+group_summary.round(5).to_html()+'<h2>Fixed within-fold top 5/10/20% budget (pooled counts)</h2>'+budget_summary.round(5).to_html()+'<h2>Confusion</h2><img src="confusion_tuned.png"></html>')
    save_json(output/"status.json",{"completed_folds":list(folds),"complete_5fold":complete,"smoke":bool(smoke),"report":"report.html"})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/haced_stroke_internal_admission.yaml")
    parser.add_argument("--folds",nargs="+",type=int)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--smoke-samples",type=int,default=24)
    args=parser.parse_args()
    config_path=Path(args.config).resolve();raw=yaml.safe_load(config_path.read_text())
    settings=raw["head_probe"];folds=sorted(args.folds or settings.get("folds",[1,2,3,4,5]))
    if len(folds)!=len(set(folds)) or any(f not in range(1,6) for f in folds):parser.error("Unique folds 1..5 required.")
    if args.smoke_samples<4:parser.error("--smoke-samples must be >=4")
    if settings.get("selection")!="validation_macro_AUPRC" or settings.get("class_weight") is not None:
        parser.error("This first diagnostic requires validation_macro_AUPRC and class_weight:null.")
    if int(settings.get('batch_size',0))<1 or int(settings.get('num_workers',0))<0 or int(settings.get('log_every_batches',0))<1:
        parser.error('Positive batch_size/log_every_batches and nonnegative num_workers required.')
    grid=np.asarray(settings.get('c_grid',[]),dtype=float)
    if not len(grid) or not np.isfinite(grid).all() or (grid<=0).any():parser.error('Positive finite c_grid required.')
    from tools.evaluate_multihorizon_checkpoint import _load_config
    cfg,_=_load_config(str(config_path),settings["source_experiment"],None,None,"five_fold")
    output=args.output_dir or Path(cfg["paths"]["root_output_dir"])/settings["run_name"]
    if args.smoke:output=output.with_name(output.name+"_smoke")
    output=output.resolve();output.mkdir(parents=True,exist_ok=True)
    # Never overwrite source runs, nor mix full and smoke artifacts.
    source_parent=(ROOT/Path(settings["checkpoint_template"].format(fold=folds[0]))).resolve().parent.parent
    if output==source_parent or output in source_parent.parents or source_parent in output.parents:
        raise ValueError("Output cannot overwrite source run/parent or be nested inside it.")
    receipt={"version":VERSION,"config_sha256":file_sha(config_path),"settings":settings,"smoke":args.smoke,
             "smoke_samples":args.smoke_samples if args.smoke else 0,"sklearn":importlib.metadata.version("scikit-learn"),
             "head_code_sha256":file_sha(ROOT/'src/haced/head_probe.py'),
             "runner_code_sha256":file_sha(__file__)}
    manifest=output/"run_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())!=receipt:raise ValueError("Run config changed; use a new output directory.")
    # Prevent two terminals from racing on caches/results of the same run.
    run_lock=(output/'.run.lock').open('a')
    try:fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError as exc:raise RuntimeError(f'Another head-probe process owns {output}') from exc
    save_json(manifest,receipt)
    logger=logging.getLogger("head_probe");logger.setLevel(logging.INFO);logger.propagate=False
    formatter=logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(),logging.FileHandler(output/"run.log")):
        handler.setFormatter(formatter);logger.addHandler(handler)
    torch_threads=int(os.environ.get("OMP_NUM_THREADS","2"))
    import torch
    torch.set_num_threads(torch_threads)
    for fold in folds:
        logger.info("[Fold %d/5] Frozen M1 extraction; smoke=%s",fold,args.smoke)
        parts,keys,signature,replay=extract_fold(cfg,settings,fold,output,args.smoke_samples if args.smoke else 0,logger)
        logger.info("[Fold %d/5] Fit linear heads on TRAIN; choose common C on VAL",fold)
        run_fold(parts,keys,settings,fold,output,signature,replay)
        logger.info("[Fold %d/5] Head state, predictions and validation-only calibration saved",fold)
        del parts;gc.collect()
    completed=sorted(int(p.stem.split('_')[-1]) for p in (output/"results").glob("completion_fold_*.json"))
    summarize(output,completed,args.smoke)
    logger.info("Complete folds=%s | full_5fold=%s | report=%s",completed,completed==list(range(1,6)) and not args.smoke,output/"report.html")
    run_lock.close()


if __name__=="__main__":
    try:main()
    except Exception:
        logging.getLogger('head_probe').exception('Head probe failed; completed caches are retained.')
        raise
