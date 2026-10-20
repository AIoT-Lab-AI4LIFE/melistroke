#!/usr/bin/env python3
"""Validation-only F1 threshold selection and a separate AMI test/XAI report.

The checkpoint and original analysis are read-only inputs. Frozen note states
are memoized during validation inference; a saved-test reproduction subset and
archived validation metrics are checked before thresholds can be selected.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import html
import json
import os
from pathlib import Path
import pickle
import sys
import time
import types

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.analyze_ami_haced_behaviour import HORIZONS, RUN, binary_metrics, confusion, save_json, subgroup_definitions

OLD = ROOT / "results/ami_haced_behaviour"
OUT = ROOT / "results/ami_haced_f1"
CHECKPOINT = RUN / "models/carer_fold_1_best.pth"
SEED = 20261020


def log(message):
    print(message, flush=True)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def choose_f1(y, score):
    """Exact sweep of distinct prediction sets; ties choose fewer alerts."""
    y, score = np.asarray(y, dtype=int), np.asarray(score, dtype=float)
    if not np.isfinite(score).all() or np.unique(y).size != 2:
        raise ValueError("F1 threshold selection needs finite scores and both validation classes")
    order = np.argsort(-score, kind="stable")
    s, yy = score[order], y[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    tp = np.cumsum(yy)[ends]
    alerted = ends + 1
    f1 = 2 * tp / (alerted + y.sum())
    best = int(np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[0])
    threshold = float(s[ends[best]])
    curve = pd.DataFrame(dict(threshold=s[ends], F1=f1, precision=tp / alerted,
                               recall=tp / y.sum(), alerted=alerted, TP=tp,
                               FP=alerted - tp, FN=y.sum() - tp))
    return threshold, float(f1[best]), curve


def validation_inference(out, batch_size=16, workers=4):
    import torch
    import yaml
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from src.haced.benchmark import (CANONICAL_RACE_CATEGORIES, HACEDDataset, build_haced_model,
                                     compute_lab_stats, load_haced_bundle, make_collate, select_records_view)
    from src.haced.checkpoints import load_haced_checkpoint
    from src.haced.multihorizon import compute_multihorizon_metrics
    from src.haced.utils import set_seed

    target = out / "restricted/validation_predictions.csv"
    if target.exists() and (out / "audit/validation_inference.json").exists():
        audit = json.loads((out / "audit/validation_inference.json").read_text())
        if audit.get("passed") and audit["checkpoint_sha256"] == sha(CHECKPOINT):
            log("Using verified validation predictions")
            return pd.read_csv(target)
        raise ValueError("Existing validation export does not match the verified checkpoint")
    set_seed(42)
    torch.set_num_threads(4)
    config = yaml.safe_load((ROOT / "configs/haced_ami.yaml").read_text())
    config["model"]["pretrained_kwargs"] = {"local_files_only": True}
    config["training"]["batch_size"] = batch_size
    save_json(out / "audit/inference_config.json", config)
    cache_path = out / "restricted/preprocessing.pkl"
    if cache_path.exists():
        log("Loading matching dataset/preprocessing cache")
        with cache_path.open("rb") as f:
            bundle, train_indices, val_indices, lab_mean, lab_std, lab_counts = pickle.load(f)
    else:
        log("Loading the original dataset and fixed patient partitions")
        bundle = load_haced_bundle(config)
        train_indices = np.flatnonzero(bundle.meta_df.subset_split.to_numpy() == "train")
        val_indices = np.flatnonzero(bundle.meta_df.subset_split.to_numpy() == "val")
        log(f"Computing original TRAIN-only lab statistics: {len(train_indices):,} samples")
        lab_mean, lab_std, lab_counts = compute_lab_stats(select_records_view(bundle.records, train_indices), bundle.lab_names, value_key=bundle.lab_value_key)
        with cache_path.open("wb") as f:
            pickle.dump((bundle, train_indices, val_indices, lab_mean, lab_std, lab_counts), f, protocol=5)
    assert len(train_indices) == 176830 and len(val_indices) == 25051
    expected_counts = [838078, 60519, 849042, 846976, 42542, 39238, 39801, 61241, 539745, 539755, 516949, 840145, 844251, 840067, 54539]
    assert list(lab_counts) == expected_counts, "Training preprocessing differs from original log"
    common = dict(icd_codes=bundle.icd_codes, include_icd_other_bucket=bundle.include_icd_other_bucket,
                  lab_names=bundle.lab_names, rationale_map={}, max_visits=bundle.max_visits,
                  use_rationale=False, lab_mean=lab_mean, lab_std=lab_std, lab_value_key=bundle.lab_value_key,
                  normalize_labs=True, use_notes=True, note_sources=["discharge", "radiology"],
                  note_char_per_visit=2000, note_mode="visit", horizon_days=HORIZONS)
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["clinical_longformer"], local_files_only=True)
    collate = make_collate(tokenizer, max_reason_len=8, use_notes=True, max_note_len=384, note_mode="visit")

    def loader(indices, size=batch_size):
        dataset = HACEDDataset(records=select_records_view(bundle.records, indices), labels=bundle.y_raw[indices],
                               label_masks=bundle.y_masks[indices], meta_idx=indices, **common)
        return DataLoader(dataset, batch_size=size, shuffle=False, num_workers=workers,
                          pin_memory=True, collate_fn=collate, persistent_workers=workers > 0)

    model = build_haced_model(config, len(bundle.icd_codes) + 1, len(bundle.lab_names),
                              1 + 2 + len(CANONICAL_RACE_CATEGORIES), output_dim=5)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    compatibility = load_haced_checkpoint(model, checkpoint, strict=True)
    model = model.to("cuda").eval()
    original_encode = model._encode_visit_notes
    note_cache = OrderedDict()
    stats = dict(hits=0, misses=0)

    @torch.no_grad()
    def cached_encode(self, ids, mask):
        length = ids.shape[-1]
        flat_ids, flat_mask = ids.reshape(-1, length), mask.reshape(-1, length)
        host_ids, host_masks = flat_ids.cpu().numpy(), flat_mask.cpu().numpy()
        valid = host_masks.sum(axis=1) > 0
        keys, missing = {}, OrderedDict()
        for i in np.flatnonzero(valid):
            n = int(host_masks[i].sum())
            key = host_ids[i, :n].astype(np.int32).tobytes()
            keys[i] = key
            if key in note_cache:
                note_cache.move_to_end(key)
                stats["hits"] += 1
            else:
                missing.setdefault(key, (i, n))
        batch_new = {}
        items = list(missing.items())
        for start in range(0, len(items), 24):
            chunk = items[start:start + 24]
            positions = [x[1][0] for x in chunk]
            hidden = self.note_enc.model(input_ids=flat_ids[positions], attention_mask=flat_mask[positions]).last_hidden_state
            for j, (key, (_, n)) in enumerate(chunk):
                # Preserve FP32 hidden states. Masked padding never enters pooling.
                value = hidden[j, :n].detach().cpu().contiguous()
                note_cache[key] = value
                batch_new[key] = value
                stats["misses"] += 1
        result = torch.zeros((*flat_ids.shape, self.note_enc.model.config.hidden_size), device=ids.device, dtype=torch.float32)
        for i, key in keys.items():
            value = batch_new[key] if key in batch_new else note_cache[key]
            result[i, :len(value)] = value.to(ids.device, non_blocking=True)
        while len(note_cache) > 4096:
            note_cache.popitem(last=False)
        return result.reshape(*ids.shape, -1)

    def infer(indices, label, size=batch_size):
        pieces = []
        start = time.monotonic()
        with torch.inference_mode():
            for bi, batch in enumerate(loader(indices, size)):
                batch = {k: v.to("cuda", non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
                output = model(batch)
                score = output["probabilities"].cpu().numpy()
                ids = batch["idx"].cpu().numpy()
                part = bundle.meta_df.set_index("idx").loc[ids, ["sample_id", "patient_id", "subset_split"]].reset_index()
                for j, h in enumerate(HORIZONS):
                    part[f"y_true_ami_{h}d"] = batch["targets"][:, j].cpu().numpy().astype(int)
                    part[f"mask_ami_{h}d"] = batch["target_masks"][:, j].cpu().numpy().astype(int)
                    part[f"prob_ami_{h}d"] = score[:, j]
                pieces.append(part)
                if bi % 50 == 0:
                    n = min((bi + 1) * size, len(indices))
                    log(f"{label}: {n:,}/{len(indices):,} | {time.monotonic() - start:.0f}s | note cache {stats}")
        return pd.concat(pieces, ignore_index=True)

    reference = pd.read_csv(RUN / "predictions/preds_fold_1.csv")
    # Multiple history lengths, score ranges and classes; no tuning on these rows.
    control = pd.concat([reference.iloc[:32], reference.nlargest(16, "history_length"),
                         reference.nlargest(16, "prob_ami_365d")]).drop_duplicates("idx")
    control_indices = control.idx.to_numpy(dtype=int)
    log("Checking unchanged-model predictions on saved test samples")
    standard = infer(control_indices, "Reproduction standard", size=4)
    model._encode_visit_notes = types.MethodType(cached_encode, model)
    cached = infer(control_indices, "Reproduction memoized", size=8)
    columns = [f"prob_ami_{h}d" for h in HORIZONS]
    standard = standard.set_index("idx").loc[control_indices]
    cached = cached.set_index("idx").loc[control_indices]
    ref = reference.set_index("idx").loc[control_indices]
    max_standard = float(np.max(np.abs(standard[columns].to_numpy() - ref[columns].to_numpy())))
    max_cached = float(np.max(np.abs(cached[columns].to_numpy() - standard[columns].to_numpy())))
    save_json(out / "audit/test_reproduction.json", dict(rows=len(control), max_original_difference=max_standard,
                                                          max_cache_difference=max_cached, tolerance=2e-5,
                                                          passed=max_standard < 2e-5 and max_cached < 2e-5))
    assert max_standard < 2e-5 and max_cached < 2e-5, "Checkpoint/preprocessing reproduction failed"
    log(f"Reproduction passed: original difference {max_standard:.3g}; memoization {max_cached:.3g}")
    validation = infer(val_indices, "Validation")
    labels = validation[[f"y_true_ami_{h}d" for h in HORIZONS]].to_numpy()
    masks = validation[[f"mask_ami_{h}d" for h in HORIZONS]].to_numpy()
    scores = validation[columns].to_numpy()
    recovered = compute_multihorizon_metrics(labels, masks, scores, [f"ami_{h}d" for h in HORIZONS])
    deltas = {name: float(recovered["macro"][name] - checkpoint["metrics"]["macro"][name]) for name in ["macro_AUC", "macro_AUPRC", "macro_Brier"]}
    assert abs(deltas["macro_AUC"]) < 5e-5 and abs(deltas["macro_AUPRC"]) < 5e-5 and abs(deltas["macro_Brier"]) < 2e-6, deltas
    assert set(validation.patient_id).isdisjoint(set(reference.patient_id))
    validation.to_csv(target, index=False)
    save_json(out / "audit/validation_inference.json", dict(passed=True, rows=len(validation),
               subjects=int(validation.patient_id.nunique()), observed=masks.sum(axis=0), positives=(labels * masks).sum(axis=0),
               checkpoint_sha256=sha(CHECKPOINT), epoch=checkpoint["epoch"], checkpoint_compatibility=compatibility,
               validation_metric_differences=deltas, train_lab_counts=lab_counts, cache=stats,
               note_cache="FP32 token states, frozen encoder; checked against standard inference", batch_size=batch_size))
    save_json(out / "audit/recovered_validation_metrics.json", recovered)
    log(f"Verified validation export: {target}")
    note_cache.clear()
    model.cpu()
    torch.cuda.empty_cache()
    return validation


def decision_metrics(y, score, threshold):
    cm = confusion(y, np.asarray(score) >= threshold)
    tp, fp, fn, tn = [cm[x] for x in ["TP", "FP", "FN", "TN"]]
    return {**cm, "F1": 2 * tp / max(2 * tp + fp + fn, 1),
            "specificity": tn / max(tn + fp, 1), "NPV": tn / max(tn + fn, 1),
            "balanced_accuracy": .5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)),
            "alerts_per_true_positive": (tp + fp) / tp if tp else np.nan}


def analyze(validation, out, bootstrap):
    from tools.analyze_ami_haced_behaviour import fpr_threshold
    test = pd.read_pickle(OLD / "restricted/test_enriched.pkl")
    xai = pd.read_pickle(OLD / "restricted/test_xai.pkl")
    assert set(validation.patient_id).isdisjoint(set(test.subject_id))
    feature_meta = pd.read_pickle(OLD / "restricted/sample_features.pkl")
    expected_val = feature_meta[feature_meta.split == "val"]
    assert set(validation.sample_id) == set(expected_val.sample_id)
    old_metrics = pd.read_csv(OLD / "tables/metrics.csv").query("model == 'HACED'").set_index("horizon")
    threshold_rows, metric_rows, curve_rows, stability = [], [], [], []
    rng = np.random.default_rng(SEED)
    val_subjects, val_codes = np.unique(validation.patient_id, return_inverse=True)
    val_weights = rng.multinomial(len(val_subjects), np.full(len(val_subjects), 1 / len(val_subjects)), size=bootstrap).astype(np.float32)
    for h in HORIZONS:
        val_mask = validation[f"mask_ami_{h}d"].to_numpy() == 1
        y_val = validation.loc[val_mask, f"y_true_ami_{h}d"].to_numpy(dtype=int)
        s_val = validation.loc[val_mask, f"prob_ami_{h}d"].to_numpy(dtype=float)
        threshold, best_f1, curve = choose_f1(y_val, s_val)
        assert abs(decision_metrics(y_val, s_val, threshold)["F1"] - best_f1) < 1e-12
        fpr_val_threshold = fpr_threshold(y_val, s_val, .1)
        threshold_rows.append(dict(horizon=h, threshold=threshold, validation_F1=best_f1,
                                   val_observed=len(y_val), val_positive=int(y_val.sum()),
                                   val_FPR10_threshold=fpr_val_threshold))
        curve["horizon"] = h
        curve_rows.append(curve)
        policies = {"default_05": .5, "F1_validation": threshold,
                    "FPR10_validation": fpr_val_threshold,
                    "FPR10_test_reference": float(old_metrics.loc[h, "threshold_test_descriptive"])}
        mask = test[f"m_{h}"].to_numpy() == 1
        y = test.loc[mask, f"y_{h}"].to_numpy(dtype=int)
        score = test.loc[mask, f"prob_ami_{h}d"].to_numpy(dtype=float)
        for policy, cutoff in policies.items():
            row = dict(horizon=h, policy=policy, threshold=cutoff, **binary_metrics(y, score),
                       **decision_metrics(y, score, cutoff))
            alerted = row["TP"] + row["FP"]
            expected_tp = alerted * y.mean()
            row["random_expected_TP_same_alerts"] = expected_tp
            row["random_expected_F1_same_alerts"] = 2 * expected_tp / max(alerted + y.sum(), 1)
            row["capture_lift_over_random"] = row["TP"] / expected_tp if expected_tp else np.nan
            metric_rows.append(row)
        test[f"alert_f1_{h}"] = test[f"prob_ami_{h}d"] >= threshold
        order = np.argsort(-s_val, kind="stable")
        ss, yy, gg = s_val[order], y_val[order], val_codes[val_mask][order]
        ends = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
        for bi, w in enumerate(val_weights):
            tp = np.cumsum(w[gg] * yy)[ends]
            count = np.cumsum(w[gg])[ends]
            f1 = 2 * tp / np.maximum(count + tp[-1], 1)
            best = int(np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12, rtol=0))[0])
            stability.append(dict(horizon=h, bootstrap=bi, threshold=ss[ends[best]]))
        log(f"Selected {h}d threshold={threshold:.8g}, validation F1={best_f1:.4f}")
    thresholds = pd.DataFrame(threshold_rows)
    metrics = pd.DataFrame(metric_rows)
    thresholds.to_csv(out / "tables/thresholds_validation.csv", index=False)
    metrics.to_csv(out / "tables/test_policy_comparison.csv", index=False)
    pd.concat(curve_rows).to_csv(out / "tables/validation_F1_sweep.csv", index=False)
    pd.DataFrame(stability).to_csv(out / "tables/validation_threshold_bootstrap.csv", index=False)
    test.to_pickle(out / "restricted/test_f1.pkl")
    prediction_export = test[["idx", "sample_id", "subject_id", "admittime"]].copy()
    for h in HORIZONS:
        prediction_export[f"mask_ami_{h}d"] = test[f"m_{h}"]
        prediction_export[f"y_true_ami_{h}d"] = test[f"y_{h}"]
        prediction_export[f"prob_ami_{h}d"] = test[f"prob_ami_{h}d"]
        prediction_export[f"threshold_ami_{h}d"] = float(thresholds.set_index("horizon").loc[h, "threshold"])
        prediction_export[f"y_pred_f1_ami_{h}d"] = test[f"alert_f1_{h}"].astype(int)
    prediction_export.to_csv(out / "restricted/test_predictions_f1.csv", index=False)

    test_subjects, codes = np.unique(test.subject_id.to_numpy(), return_inverse=True)
    weights = rng.multinomial(len(test_subjects), np.full(len(test_subjects), 1 / len(test_subjects)), size=bootstrap).astype(np.float32)
    interval_rows, subgroup_rows, xai_rows, profiles, flips, transitions = [], [], [], [], [], []
    bootstrap_values = {}
    groups = subgroup_definitions(test)
    for h in HORIZONS:
        obs = test[f"m_{h}"].to_numpy() == 1
        yy = test[f"y_{h}"].to_numpy(dtype=bool)
        aa = test[f"alert_f1_{h}"].to_numpy(dtype=bool)
        for policy in metrics.policy.unique():
            row = metrics[(metrics.horizon == h) & (metrics.policy == policy)].iloc[0]
            alert = test[f"prob_ami_{h}d"].to_numpy() >= row.threshold
            cm_counts = np.asarray([np.bincount(codes[obs & selection], minlength=len(test_subjects))
                                    for selection in [yy & alert, ~yy & alert, yy & ~alert, ~yy & ~alert]], dtype=np.float32)
            wc = weights @ cm_counts.T
            tp, fp, fn, tn = wc.T
            values = dict(F1=2 * tp / np.maximum(2 * tp + fp + fn, 1), precision=tp / np.maximum(tp + fp, 1),
                          recall=tp / np.maximum(tp + fn, 1), FPR=fp / np.maximum(fp + tn, 1),
                          alert_rate=(tp + fp) / np.maximum(tp + fp + fn + tn, 1))
            bootstrap_values[(h, policy)] = values
            for name, v in values.items():
                low, high = np.quantile(v, [.025, .975])
                interval_rows.append(dict(horizon=h, policy=policy, metric=name, estimate=row[name], low=low, high=high))
        all_counts = []
        for _, _, _, group in groups:
            eligible = obs & group
            all_counts.extend(np.bincount(codes[sel], minlength=len(test_subjects)) for sel in
                              [eligible & yy & aa, eligible & ~yy & aa, eligible & yy & ~aa, eligible & ~yy & ~aa])
        wc = (weights @ np.asarray(all_counts, dtype=np.float32).T).reshape(bootstrap, len(groups), 4)
        for gi, (category, name, label, group) in enumerate(groups):
            eligible = obs & group
            stat = decision_metrics(yy[eligible], test.loc[eligible, f"prob_ami_{h}d"], thresholds.set_index("horizon").loc[h, "threshold"])
            tp, fp, fn, tn = wc[:, gi].T
            rr, fr = tp / np.maximum(tp + fn, 1), fp / np.maximum(fp + tn, 1)
            rlo, rhi = np.quantile(rr, [.025, .975]); flo, fhi = np.quantile(fr, [.025, .975])
            subgroup_rows.append(dict(horizon=h, category=category, group=name, label=label,
                                      n=int(eligible.sum()), positive=int((eligible & yy).sum()), **stat,
                                      recall_low=rlo, recall_high=rhi, FPR_low=flo, FPR_high=fhi,
                                      share_all_FP=stat["FP"] / max(1, int((obs & ~yy & aa).sum())),
                                      share_all_FN=stat["FN"] / max(1, int((obs & yy & ~aa).sum()))))
        cutoff = float(thresholds.set_index("horizon").loc[h, "threshold"])
        old_cutoff = float(old_metrics.loc[h, "threshold_test_descriptive"])
        x = xai[xai.horizon == h].copy()
        y = x[f"y_{h}"].to_numpy(dtype=bool)
        a = x[f"prob_ami_{h}d"].to_numpy() >= cutoff
        old_a = x[f"prob_ami_{h}d"].to_numpy() >= old_cutoff
        x["bucket_previous_fpr10"] = x.bucket
        x["bucket"] = np.select([y & a, ~y & a, y & ~a], ["TP", "FP", "FN"], default="TN")
        x["threshold_f1"] = cutoff
        x["margin_f1"] = x[f"prob_ami_{h}d"] - cutoff
        xai_rows.append(x)
        for old_bucket in ["TP", "FP", "FN", "TN"]:
            for new_bucket in ["TP", "FP", "FN", "TN"]:
                transitions.append(dict(horizon=h, old=old_bucket, new=new_bucket,
                                        n=int(((x.bucket_previous_fpr10 == old_bucket) & (x.bucket == new_bucket)).sum())))
        for bucket in ["TP", "FP", "FN", "TN"]:
            z = x[x.bucket == bucket]
            profiles.append(dict(horizon=h, bucket=bucket, n=len(z),
                                 mean_score=float(z[f"prob_ami_{h}d"].mean()),
                                 mean_note_delta=float(z.delta_notes.mean()),
                                 median_note_delta=float(z.delta_notes.median()),
                                 notes_lower_score_fraction=float((z.delta_notes < 0).mean()),
                                 prior_ami=float(z.prior_ami.mean()), cad=float(z.coronary_disease.mean()), ckd=float(z.ckd.mean()),
                                 median_history=float(z.history_length.median()), median_gap=float(z.gap_days.median())))
        for group in ["notes", "structured", "icd", "labs", "demo", "time"]:
            ablated_alert = x["without_" + group].to_numpy() >= cutoff
            flips.append(dict(horizon=h, intervention="without_" + group,
                              TP_to_FN=int((y & a & ~ablated_alert).sum()), FN_to_TP=int((y & ~a & ablated_alert).sum()),
                              FP_to_TN=int((~y & a & ~ablated_alert).sum()), TN_to_FP=int((~y & ~a & ablated_alert).sum()),
                              **decision_metrics(y, x["without_" + group], cutoff)))
    pd.DataFrame(interval_rows).to_csv(out / "tables/test_patient_bootstrap_intervals.csv", index=False)
    pd.DataFrame(subgroup_rows).to_csv(out / "tables/subgroups_F1_policy.csv", index=False)
    pd.DataFrame(profiles).to_csv(out / "tables/XAI_profiles_F1_policy.csv", index=False)
    pd.DataFrame(flips).to_csv(out / "tables/XAI_decision_flips_F1_policy.csv", index=False)
    pd.DataFrame(transitions).to_csv(out / "tables/transitions_from_previous_report.csv", index=False)
    enriched = pd.concat(xai_rows, ignore_index=True)
    enriched.to_pickle(out / "restricted/test_XAI_F1.pkl")
    macro = []
    for policy in metrics.policy.unique():
        for name in ["F1", "precision", "recall", "FPR", "alert_rate"]:
            values = np.mean([bootstrap_values[(h, policy)][name] for h in HORIZONS], axis=0)
            low, high = np.quantile(values, [.025, .975])
            macro.append(dict(policy=policy, metric=name, estimate=float(metrics[metrics.policy == policy][name].mean()), low=low, high=high))
    pd.DataFrame(macro).to_csv(out / "tables/macro_policy_comparison.csv", index=False)
    contradictions = []
    for left, right in zip(HORIZONS[:-1], HORIZONS[1:]):
        eligible = (test[f"m_{left}"] == 1) & (test[f"m_{right}"] == 1)
        inversion = eligible & test[f"alert_f1_{left}"] & ~test[f"alert_f1_{right}"]
        contradictions.append(dict(left=left, right=right, eligible=int(eligible.sum()), binary_alert_reversals=int(inversion.sum())))
    pd.DataFrame(contradictions).to_csv(out / "tables/cross_horizon_alert_reversals.csv", index=False)
    assert np.max(np.abs(metrics.query("policy == 'F1_validation'").set_index("horizon").AUPRC - old_metrics.AUPRC)) < 1e-9
    save_json(out / "analysis_protocol.json", dict(checkpoint=str(CHECKPOINT.relative_to(ROOT)),
               checkpoint_sha256=sha(CHECKPOINT), original_predictions_sha256=sha(RUN / "predictions/preds_fold_1.csv"),
               threshold_source="fixed validation partition; per-horizon maximum binary F1 on observed labels only",
               threshold_tie_break="highest cutoff / fewest alerts among equal F1", weights_changed=False,
               calibration_applied=False, test_used_for_threshold_selection=False,
               bootstrap_replicates=bootstrap, bootstrap_unit="patient", threshold_CI="validation patient bootstrap, diagnostic only",
               test_CI="test patient bootstrap conditional on fixed selected thresholds",
               xai="Reuse complete saved test interventions; recompute outcome buckets and flips with F1 validation cutoffs",
               previous_FPR10_policy="test-selected descriptive reference, not independent deployment comparison",
               uncertainty="conditional on one checkpoint; threshold bootstrap describes validation sampling variability separately"))
    render(out)


def case_examples(enriched, out):
    cases = []
    used = set()
    for h in [7, 365]:
        frame = enriched[enriched.horizon == h]
        for bucket in ["TP", "FP", "FN", "TN"]:
            part = frame[(frame.bucket == bucket) & ~frame.subject_id.isin(used)]
            preferred = part
            if bucket == "TP": preferred = part[part.prior_ami == 0]
            if bucket == "FP": preferred = part[(part.coronary_disease == 1) & (part.ckd == 1)]
            if bucket == "FN": preferred = part[(part.without_notes >= part.threshold_f1) & (part.has_note == 1)]
            if bucket == "TN": preferred = part[part.prior_ami == 1]
            if preferred.empty: preferred = part
            if preferred.empty: continue
            ranked = preferred.sort_values(f"prob_ami_{h}d")
            chosen = ranked.iloc[len(ranked) // 2]
            used.add(int(chosen.subject_id))
            case = dict(alias=f"{h}D-{bucket}", horizon=h, bucket=bucket, idx=int(chosen.idx),
                        patient_id=int(chosen.subject_id), sample_id=chosen.sample_id,
                        score=float(chosen[f"prob_ami_{h}d"]), threshold=float(chosen.threshold_f1),
                        history_length=int(chosen.history_length), age=float(chosen.age), sex=chosen.sex,
                        gap_days=float(chosen.gap_days), prior_ami=int(chosen.prior_ami), cad=int(chosen.coronary_disease),
                        ckd=int(chosen.ckd), diabetes=int(chosen.diabetes), heart_failure=int(chosen.heart_failure),
                        days_to_event=float(chosen.days_to_event) if pd.notna(chosen.days_to_event) else None,
                        ablated={group:float(chosen["without_" + group]) for group in ["notes", "icd", "labs", "time", "structured"]})
            cases.append(case)
    for h in [7, 365]:
        wanted = {x["idx"]:x for x in cases if x["horizon"] == h}
        source = RUN / f"xai/fold_1/ami_{h}d/top_risk_fpr10/local_explanations.jsonl"
        with source.open() as f:
            for line in f:
                obj = json.loads(line)
                if obj["idx"] in wanted:
                    case = wanted[obj["idx"]]
                    visits = obj.get("visit_summaries", [])
                    case["last_diagnoses"] = visits[-1].get("top_diagnoses", [])[:5] if visits else []
                    case["attention_tokens"] = [str(t.get("token", "")) for t in obj.get("top_note_tokens", [])[:5]]
    save_json(out / "restricted/case_mapping.json", cases)
    safe = [{k:v for k,v in x.items() if k not in {"patient_id", "sample_id", "idx"}} for x in cases]
    save_json(out / "case_examples.json", safe)
    return safe


def render(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import PercentFormatter

    metrics = pd.read_csv(out / "tables/test_policy_comparison.csv")
    thresholds = pd.read_csv(out / "tables/thresholds_validation.csv").set_index("horizon")
    intervals = pd.read_csv(out / "tables/test_patient_bootstrap_intervals.csv")
    groups = pd.read_csv(out / "tables/subgroups_F1_policy.csv")
    flips = pd.read_csv(out / "tables/XAI_decision_flips_F1_policy.csv")
    profiles = pd.read_csv(out / "tables/XAI_profiles_F1_policy.csv")
    transitions = pd.read_csv(out / "tables/transitions_from_previous_report.csv")
    stability = pd.read_csv(out / "tables/validation_threshold_bootstrap.csv")
    sweep = pd.read_csv(out / "tables/validation_F1_sweep.csv")
    macro = pd.read_csv(out / "tables/macro_policy_comparison.csv")
    enriched = pd.read_pickle(out / "restricted/test_XAI_F1.pkl")
    tuned = metrics[metrics.policy == "F1_validation"].set_index("horizon")
    default = metrics[metrics.policy == "default_05"].set_index("horizon")
    palette = {7:"#2563eb", 30:"#0f766e", 90:"#8b5cf6", 180:"#d97706", 365:"#dc2626"}
    blue, teal, red, grey = "#2563eb", "#0f766e", "#dc2626", "#64748b"
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.grid":True, "grid.alpha":.15,
                         "figure.titlesize":16, "pdf.fonttype":42, "svg.fonttype":"none"})
    pdf = PdfPages(out / "discussion_figures.pdf")
    catalog = []
    def save(fig, stem, title, caption):
        fig.text(.5, -.01, "HACED AMI exp21 · Ngưỡng F1 chọn trên validation, cố định trên test · Nhãn có quan sát · CI theo bệnh nhân", ha="center", va="top", fontsize=7.5, color=grey)
        for ext in ["png", "svg", "pdf"]:
            fig.savefig(out / f"figures/{stem}.{ext}", bbox_inches="tight", dpi=200, facecolor="white")
        pdf.savefig(fig, bbox_inches="tight", facecolor="white")
        catalog.append(dict(stem=stem, title=title, caption=caption))
        plt.close(fig)
        log(f"Rendered {stem}")

    fig, axes = plt.subplots(1, 3, figsize=(17,5), layout="constrained")
    for ax,h in zip(axes[:2], [7,365]):
        s = sweep[sweep.horizon == h]
        ax.plot(s.threshold, s.F1, color=palette[h], lw=1.6)
        theta = thresholds.loc[h, "threshold"]
        ax.axvline(theta, color=grey, ls="--")
        ax.scatter([theta], [thresholds.loc[h, "validation_F1"]], color=palette[h], zorder=4)
        ax.set(xscale="log", xlabel="Ngưỡng trên score xác suất thô (log)", ylabel="F1 trên validation", title=f"{h} ngày · θ={theta:.5f}", ylim=(0, .65))
        ax.text(.03,.94,f"Val F1 tối đa: {thresholds.loc[h,'validation_F1']:.3f}",transform=ax.transAxes,va="top")
    x=np.arange(5)
    axes[2].plot(x, tuned.loc[HORIZONS,"F1"], "o-",color=blue,label="Test: F1-tuned trên val")
    axes[2].plot(x, default.loc[HORIZONS,"F1"], "s--",color=grey,label="Test: ngưỡng 0,5")
    axes[2].plot(x,tuned.loc[HORIZONS,"random_expected_F1_same_alerts"],":",color=teal,label="Ngẫu nhiên cùng số cảnh báo")
    ci=intervals.query("policy=='F1_validation' and metric=='F1'").set_index("horizon").loc[HORIZONS]
    axes[2].fill_between(x,ci.low,ci.high,color=blue,alpha=.15)
    axes[2].set(xticks=x,xticklabels=[f"{h}d" for h in HORIZONS],ylabel="F1 test",title="Tăng F1 nhờ đổi quyết định")
    axes[2].legend(fontsize=8)
    fig.suptitle("01 · Chọn threshold bằng validation F1, rồi chấm trên test")
    save(fig,"figure_01_validation_thresholds","Ngưỡng F1 và hiệu quả trên test","Sweep chính xác mọi tập dự đoán phân biệt trên validation; nếu hòa F1 chọn ngưỡng cao hơn, ít cảnh báo hơn. Dải test là CI bootstrap theo bệnh nhân với ngưỡng đã cố định. Không dùng test để chọn ngưỡng.")

    fig, axes=plt.subplots(2,3,figsize=(16,9),layout="constrained")
    for ax,h in zip(axes.flat,HORIZONS):
        r=tuned.loc[h]; cm=np.array([[r.TN,r.FP],[r.FN,r.TP]])
        norm=cm/cm.sum(axis=1,keepdims=True)
        ax.imshow(norm,cmap="Blues",vmin=0,vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f"{cm[i,j]:,.0f}\n{norm[i,j]:.1%}",ha="center",va="center",fontsize=13,
                        color="white" if norm[i,j]>.6 else (red if i!=j else "#111827"))
        ax.set(xticks=[0,1],xticklabels=["Dự đoán âm","Dự đoán dương"],yticks=[0,1],yticklabels=["Thực âm","Thực dương"],
               title=f"{h} ngày · θ={r.threshold:.5f}\nF1={r.F1:.3f}; P={r.precision:.1%}; R={r.recall:.1%}")
        ax.grid(False)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(.05,.9,"Mỗi ô: số mẫu và % theo hàng\n\nTN       FP\nFN       TP\n\nRecall = TP / (TP+FN)\nPrecision = TP / (TP+FP)\nF1 = 2TP / (2TP+FP+FN)\n\nChỉ chấm nhãn có mask=1.\nKhông gộp 5 horizon thành\ncác mẫu độc lập.",va="top",fontsize=13,linespacing=1.7)
    fig.suptitle("02 · Confusion matrix test theo threshold F1 chọn trên validation")
    save(fig,"figure_02_confusion_matrices","Confusion matrix tại ngưỡng mới","Màu chuẩn hóa theo hàng để tránh TN đông che khuất FN. Đếm trên từng horizon riêng; các mốc của cùng bệnh nhân và nhãn ở nhiều horizon có thể liên quan nhau.")

    fig,axes=plt.subplots(1,3,figsize=(17,5),layout="constrained")
    for ax,name,title in zip(axes,["F1","precision","recall"],["F1","Precision","Recall"]):
        for policy,label,color,style in [("default_05","Mặc định 0,5",grey,"s--"),("F1_validation","F1 từ validation",blue,"o-"),("FPR10_validation","FPR10 từ validation",teal,"^-")]:
            z=metrics[metrics.policy==policy].set_index("horizon").loc[HORIZONS]
            ax.plot(x,z[name],style,color=color,label=label)
        ax.set(xticks=x,xticklabels=[f"{h}d" for h in HORIZONS],ylabel=title,title=title,ylim=(0,.8 if name=="precision" else .7))
        ax.legend(fontsize=8)
    fig.suptitle("03 · So sánh các policy quyết định trên cùng dự đoán test")
    save(fig,"figure_03_policy_tradeoffs","F1, precision và recall đổi thế nào?","F1-validation và FPR10-validation đều chọn ngưỡng từ validation rồi áp cố định lên test. Test FPR của policy FPR10-validation không bắt buộc đúng 10%. AUC/AP/Brier không thay đổi vì không đổi score hay checkpoint.")

    names=["prior_ami_yes","prior_ami_no","cad_yes","cad_no","ckd","heart_failure","history_1","history_10_plus","gap_0_7","gap_180_plus","sex_M","sex_F"]
    fig,axes=plt.subplots(1,2,figsize=(16,7),layout="constrained")
    for ax,metric,lo,hi,title in [(axes[0],"recall","recall_low","recall_high","Nhóm nào còn bị bỏ sót?"),(axes[1],"FPR","FPR_low","FPR_high","Nhóm nào còn bị báo nhầm?")]:
        for offset,h in [(-.12,7),(.12,365)]:
            z=groups[groups.horizon==h].set_index("group").loc[names]
            ax.errorbar(z[metric],np.arange(len(names))+offset,xerr=[z[metric]-z[lo],z[hi]-z[metric]],fmt="o",color=palette[h],capsize=2,label=f"{h}d")
        ax.set(yticks=np.arange(len(names)),yticklabels=z.label,xlim=(0,1 if metric=="recall" else .65),xlabel=metric,title=title)
        ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(1));ax.legend(fontsize=8)
    fig.suptitle("04 · Sai số theo nhóm sau khi chốt threshold F1 trên validation")
    save(fig,"figure_04_subgroup_errors","Nhóm sai ở policy F1 mới","Mọi nhóm dùng cùng threshold toàn validation cho một horizon. CI theo bệnh nhân có điều kiện trên ngưỡng đã chọn. Nhóm bệnh có thể chồng lấp; đây là phân tích khám phá, chưa hiệu chỉnh bệnh nền và nhiều so sánh.")

    modalities=["without_notes","without_icd","without_labs","without_demo","without_time","without_structured"]
    fig,axes=plt.subplots(1,2,figsize=(16,6),layout="constrained")
    for ax,h in zip(axes,[7,365]):
        z=flips[flips.horizon==h].set_index("intervention").loc[modalities]
        original=tuned.loc[h]
        fields=[("TP_to_FN","TP"),("FN_to_TP","FN"),("FP_to_TN","FP"),("TN_to_FP","TN")]
        matrix=np.array([[100*r[field]/max(original[den],1) for field,den in fields] for _,r in z.iterrows()])
        ax.imshow(matrix,cmap="YlOrRd",vmin=0,vmax=max(60,matrix.max()),aspect="auto")
        ax.set(xticks=np.arange(4),xticklabels=["TP → FN","FN → TP","FP → TN","TN → FP"],yticks=np.arange(6),
               yticklabels=["Che notes","Che ICD","Che labs","Che nhân khẩu","Che time","Che structured"],title=f"{h} ngày · % đổi trạng thái trong nhóm ban đầu")
        for i in range(6):
            for j in range(4):ax.text(j,i,f"{matrix[i,j]:.1f}%",ha="center",va="center",color="white" if matrix[i,j]>40 else "#111827")
    fig.suptitle("05 · XAI: quyết định đổi thế nào khi che từng nhóm thông tin?")
    save(fig,"figure_05_XAI_decision_flips","Intervention theo threshold F1 mới","Tái sử dụng score can thiệp đã lưu cho toàn bộ test có nhãn; áp threshold F1 mới và tính lại TP/FP/FN/TN. Mẫu số mỗi cột là số mẫu trong bucket gốc ở policy F1. Che đầu vào có thể tạo trạng thái ngoài phân bố và thay thang score; không diễn giải thành tác động nhân quả hay model retrain thiếu modality.")

    fig,axes=plt.subplots(1,2,figsize=(16,5.5),layout="constrained")
    for ax,h in zip(axes,[7,365]):
        frame=enriched[enriched.horizon==h]
        for j,(field,label,color) in enumerate([("delta_notes","Notes",blue),("delta_icd","ICD",teal),("delta_labs","Labs","#d97706"),("delta_time","Time","#8b5cf6")]):
            values=[frame.loc[frame.bucket==b,field].mean()/thresholds.loc[h,"threshold"] for b in ["TP","FP","FN","TN"]]
            ax.bar(np.arange(4)+(j-1.5)*.18,values,width=.18,label=label,color=color)
        ax.axhline(0,color=grey)
        ax.set(xticks=np.arange(4),xticklabels=[f"{b}\nn={(frame.bucket==b).sum():,}" for b in ["TP","FP","FN","TN"]],
               ylabel="Trung bình (score gốc − score khi che) / threshold",title=f"{h} ngày · thông tin nâng/hạ điểm theo nhóm")
        ax.legend(fontsize=8)
    fig.suptitle("06 · XAI: bằng chứng được dùng khác nhau ở các ca đúng và sai")
    save(fig,"figure_06_XAI_group_profiles","Độ nhạy score theo nhóm đúng/sai mới","Delta dương nghĩa che thông tin làm score giảm; delta âm nghĩa che làm score tăng. Chia cho threshold để so giữa các horizon, không coi là xác suất đã hiệu chuẩn. Trung bình có thể chịu ảnh hưởng của score cao; bảng đi kèm có thêm median cho notes.")

    fig,axes=plt.subplots(1,2,figsize=(16,5),layout="constrained")
    def transition(h,a,b):return int(transitions[(transitions.horizon==h)&(transitions.old==a)&(transitions.new==b)].n.iloc[0])
    for ax,a,b,c,d,title in [(axes[0],"FN","TP","TP","FN","Ca AMI: bắt thêm / bỏ sót thêm"),(axes[1],"FP","TN","TN","FP","Ca không AMI: giảm / tăng báo nhầm")]:
        good=[transition(h,a,b) for h in HORIZONS];bad=[transition(h,c,d) for h in HORIZONS]
        ax.bar(x,good,color=teal,label=f"{a} → {b}")
        ax.bar(x,-np.array(bad),color=red,label=f"{c} → {d}")
        ax.axhline(0,color=grey)
        ax.set(xticks=x,xticklabels=[f"{h}d" for h in HORIZONS],ylabel="Số mẫu đổi trạng thái",title=title)
        ax.legend(fontsize=8)
    fig.suptitle("07 · Đổi từ ngưỡng FPR10 hậu kiểm cũ sang F1 từ validation")
    save(fig,"figure_07_changes_from_previous_report","Những ca đổi trạng thái so với báo cáo cũ","Tham chiếu cũ chọn threshold FPR10 trên test và phục vụ hậu kiểm; nó không phải comparator deployment độc lập. Threshold mới chọn F1 trên validation. Hình mô tả đánh đổi case, không khẳng định policy mới tối ưu trên test.")

    fig,axes=plt.subplots(1,2,figsize=(16,5),layout="constrained")
    for h in HORIZONS:
        values=stability.loc[stability.horizon==h,"threshold"]
        axes[0].hist(np.log10(values),bins=30,histtype="step",lw=1.5,color=palette[h],label=f"{h}d")
    axes[0].set(xlabel="log10(threshold tối ưu F1 của bootstrap validation)",ylabel="Số lần bootstrap",title="Ngưỡng tối ưu có ổn định theo bệnh nhân?")
    axes[0].legend(fontsize=8)
    lo,hi=[],[]
    for h in HORIZONS:
        a,bq=np.quantile(stability.loc[stability.horizon==h,"threshold"],[.025,.975]);lo.append(a);hi.append(bq)
    theta=thresholds.loc[HORIZONS,"threshold"].to_numpy()
    axes[1].vlines(x,lo,hi,color=blue,lw=1.5)
    axes[1].scatter(x,theta,color=blue,zorder=3)
    axes[1].scatter(x,lo,marker="_",color=blue)
    axes[1].scatter(x,hi,marker="_",color=blue)
    axes[1].set(yscale="log",xticks=x,xticklabels=[f"{h}d" for h in HORIZONS],ylabel="Threshold (log)",title="Điểm chốt và khoảng bootstrap 95% trên validation")
    fig.suptitle("08 · Độ nhạy của threshold với tập validation")
    save(fig,"figure_08_threshold_stability","Độ ổn định của việc tuning threshold","Resample bệnh nhân validation và chọn lại threshold F1 trong từng lần. Phân bố này đo độ nhạy theo mẫu validation; ngưỡng công bố vẫn là ngưỡng chọn trên validation gốc. CI test ở các hình khác có điều kiện trên ngưỡng đã chốt, không cộng thêm bất định lựa chọn ngưỡng.")

    cases=case_examples(enriched,out)
    for figure_number,h in [(9,7),(10,365)]:
        fig,axes=plt.subplots(2,2,figsize=(16,9),layout="constrained")
        for ax,case in zip(axes.flat,[c for c in cases if c["horizon"]==h]):
            values=[case["score"]]+[case["ablated"][g] for g in ["notes","icd","labs","time"]]
            ax.barh(np.arange(5),np.array(values)/case["threshold"],color=[blue]+["#94a3b8"]*4)
            ax.axvline(1,color=red,ls="--",label="Ngưỡng quyết định")
            ax.set(yticks=np.arange(5),yticklabels=["Score gốc","Che notes","Che ICD","Che labs","Che time"],xlabel="Score / threshold F1 (cảnh báo khi ≥1)",
                   title=f"{case['alias']} · {case['sex']}, tuổi lịch sử {case['age']:.0f}\n{case['history_length']} visits; cách xuất viện {case['gap_days']:.0f} ngày")
            ax.invert_yaxis();ax.legend(fontsize=8)
        fig.suptitle(f"{figure_number:02d} · Case XAI ở {h} ngày theo threshold F1 mới")
        save(fig,f"figure_{figure_number:02d}_cases_{h}d",f"Case giải thích tại {h} ngày","Mẫu gần trung vị score trong một kiểu hình/bucket, không trùng bệnh nhân. Ưu tiên TP chưa có AMI lịch sử; FP có CAD/CKD; FN có score tăng qua ngưỡng khi che notes nếu có; TN có AMI lịch sử. Đây là case có chủ đích, không đại diện tần suất. Tên bệnh sử và thời gian sự kiện có trong báo cáo.")
    pdf.close()
    save_json(out/"figure_catalog.json",catalog)
    write_report(out,metrics,thresholds,intervals,groups,profiles,flips,transitions,macro,cases,catalog)
    log(f"Completed {out/'report.html'}")


def write_report(out,metrics,thresholds,intervals,groups,profiles,flips,transitions,macro,cases,catalog):
    tuned=metrics[metrics.policy=="F1_validation"].set_index("horizon")
    default=metrics[metrics.policy=="default_05"].set_index("horizon")
    reference=metrics[metrics.policy=="FPR10_test_reference"].set_index("horizon")
    audit=json.loads((out/"audit/validation_inference.json").read_text())
    protocol=json.loads((out/"analysis_protocol.json").read_text())
    pct=lambda value,digits=1:f"{100*value:.{digits}f}%"
    num=lambda value:f"{value:,.0f}".replace(",",".")
    def group(h,name):return groups[(groups.horizon==h)&(groups.group==name)].iloc[0]
    def mean(policy,metric):return macro[(macro.policy==policy)&(macro.metric==metric)].iloc[0]
    def table(frame,columns,formats=None):
        f=frame[list(columns)].copy()
        for name,func in (formats or {}).items():f[name]=f[name].map(func)
        return '<div class="table-scroll">'+f.rename(columns=columns).to_html(index=False,border=0,escape=True,na_rep="—")+'</div>'
    def figure(stem):
        item=next(x for x in catalog if x["stem"]==stem)
        return f'''<figure><a href="figures/{stem}.png"><img src="figures/{stem}.svg" alt="{html.escape(item['title'])}" loading="lazy"></a><figcaption><b>{html.escape(item['title'])}.</b> {html.escape(item['caption'])} <a href="figures/{stem}.png">PNG</a> · <a href="figures/{stem}.svg">SVG</a> · <a href="figures/{stem}.pdf">PDF</a></figcaption></figure>'''
    primary=tuned.reset_index().merge(thresholds[["validation_F1"]],left_on="horizon",right_index=True)
    ci=intervals.query("policy=='F1_validation' and metric=='F1'").set_index("horizon")
    primary["F1_CI"]=[f"[{ci.loc[h,'low']:.3f}; {ci.loc[h,'high']:.3f}]" for h in primary.horizon]
    cm_data={str(h):{policy:[[int(row.TN),int(row.FP)],[int(row.FN),int(row.TP)]]
                    for policy,row in metrics[metrics.horizon==h].set_index("policy").iterrows()} for h in HORIZONS}
    save_json(out/"confusion_matrices.json",dict(row_labels=["Actual negative","Actual positive"],column_labels=["Predicted negative","Predicted positive"],matrices=cm_data))
    save_json(out/"thresholds.json",dict(source="validation only",objective="maximum binary F1 per horizon",thresholds={str(h):float(thresholds.loc[h,"threshold"]) for h in HORIZONS}))
    final_summary={"macro_"+name:{"mean":float(mean("F1_validation",name).estimate),"ci95_low":float(mean("F1_validation",name).low),"ci95_high":float(mean("F1_validation",name).high)} for name in ["F1","precision","recall","FPR","alert_rate"]}
    final_summary.update({"macro_AUC":{"mean":float(tuned.AUC.mean())},"macro_AUPRC":{"mean":float(tuned.AUPRC.mean())},"macro_Brier":{"mean":float(tuned.Brier.mean())},"samples":50491,"observed_pairs":int(tuned.n.sum()),"threshold_source":"validation F1", "bootstrap_unit":"patient"})
    save_json(out/"final_summary.json",final_summary)
    first=tuned.loc[7];last=tuned.loc[365]
    prior=group(7,"prior_ami_yes");no_prior=group(7,"prior_ami_no");cad=group(7,"cad_yes");no_cad=group(7,"cad_no")
    notes7=flips[(flips.horizon==7)&(flips.intervention=="without_notes")].iloc[0]
    notes365=flips[(flips.horizon==365)&(flips.intervention=="without_notes")].iloc[0]
    macro_new=mean("F1_validation","F1");macro_old=mean("default_05","F1")
    macro_reference=mean("FPR10_test_reference","F1")
    macro_fpr_val=mean("FPR10_validation","F1")
    insights=[
        f"Đã chọn riêng 5 threshold tối ưu F1 trên {audit['rows']:,} mẫu validation / {audit['subjects']:,} bệnh nhân, đóng băng ngưỡng rồi chấm test. Không dùng nhãn test để chọn threshold.",
        f"Macro-F1 test từ {macro_old.estimate:.4f} tại 0,5 lên {macro_new.estimate:.4f}, CI theo bệnh nhân [{macro_new.low:.4f}; {macro_new.high:.4f}]. Đây là thay đổi policy quyết định trên cùng checkpoint, không phải model học thêm.",
        f"Báo cáo trước dùng FPR10 hậu kiểm test có macro-F1 {macro_reference.estimate:.4f}. F1-validation mới {macro_new.estimate:.4f}; FPR10-validation {macro_fpr_val.estimate:.4f}. Tối ưu F1 validation không bảo đảm F1 cao nhất trên test; cần đọc cùng đánh đổi precision/recall và không chọn lại policy bằng test.",
        f"7 ngày: theta={first.threshold:.6f}; F1={first.F1:.4f}, precision={pct(first.precision)}, recall={pct(first.recall)}, FPR={pct(first.FPR)}. TP={num(first.TP)}, FP={num(first.FP)}, FN={num(first.FN)}, TN={num(first.TN)}.",
        f"365 ngày: theta={last.threshold:.6f}; F1={last.F1:.4f}, precision={pct(last.precision)}, recall={pct(last.recall)}, FPR={pct(last.FPR)}. TP={num(last.TP)}, FP={num(last.FP)}, FN={num(last.FN)}, TN={num(last.TN)}.",
        f"7 ngày, ngẫu nhiên cùng số cảnh báo kỳ vọng bắt {first.random_expected_TP_same_alerts:.0f} AMI, model bắt {first.TP:.0f}: {first.capture_lift_over_random:.2f} lần. F1 ngẫu nhiên kỳ vọng {first.random_expected_F1_same_alerts:.4f}, model {first.F1:.4f}.",
        f"Nhóm chưa có mã AMI lịch sử vẫn chiếm {pct(no_prior.share_all_FN)} FN 7 ngày; recall có/không AMI lịch sử {pct(prior.recall)}/{pct(no_prior.recall)}. CAD chiếm {pct(cad.share_all_FP)} FP; FPR có/không CAD {pct(cad.FPR)}/{pct(no_cad.FPR)}.",
        f"Ở threshold F1 7 ngày, che notes làm {int(notes7.TP_to_FN)} TP thành FN, {int(notes7.FN_to_TP)} FN thành TP, {int(notes7.FP_to_TN)} FP thành TN và {int(notes7.TN_to_FP)} TN thành FP. Đây là độ nhạy checkpoint tại threshold cố định, không phải tác động nhân quả.",
        "AUC/AP/Brier giữ nguyên vì score và checkpoint giữ nguyên. Tuning F1 cải thiện quyết định nhị phân nhưng chưa sửa xác suất thô thấp, chưa thay đổi kết quả đối chứng logistic trong báo cáo trước.",
        "Task vẫn dùng thời gian nhập viện có mã AMI, chưa phải giờ khởi phát lâm sàng; 98,1% nhãn dương 7 ngày thuộc index admission. Đổi threshold không đổi định nghĩa outcome này.",
    ]
    save_json(out/"summary.json",dict(insights=insights,thresholds=thresholds.reset_index().to_dict(orient="records"),macro=macro.to_dict(orient="records"),tuned_test=tuned.reset_index().to_dict(orient="records")))
    (out/"insights_vi.txt").write_text("HACED AMI — THRESHOLD F1 CHỌN TRÊN VALIDATION\n\n"+"\n\n".join(f"{i+1}. {x}" for i,x in enumerate(insights)),encoding="utf-8")
    sections=[]
    sections.append(f'''<section><p class="eyebrow">Kết quả của policy mới</p><h2>Tối ưu F1 trên validation, confusion matrix và XAI trên test</h2>
      <p class="lead">Macro-F1 test đạt <b>{macro_new.estimate:.4f}</b>, so với {macro_old.estimate:.4f} ở ngưỡng 0,5. Ngưỡng được chọn riêng cho 7/30/90/180/365 ngày trên validation có nhãn, rồi áp cố định lên test. Report này đánh giá tác động của threshold và các ca đúng/sai theo policy mới.</p>
      <div class="cards"><div><strong>{macro_new.estimate:.3f}</strong><span>Macro-F1 test<br>CI 95% [{macro_new.low:.3f}; {macro_new.high:.3f}]</span></div><div><strong>{first.F1:.3f}</strong><span>F1 test 7 ngày<br>P={pct(first.precision)}, R={pct(first.recall)}</span></div><div><strong>{last.F1:.3f}</strong><span>F1 test 365 ngày<br>P={pct(last.precision)}, R={pct(last.recall)}</span></div><div><strong>{first.threshold:.5f}</strong><span>Threshold 7 ngày<br>Chọn bằng validation F1</span></div></div>
      <div class="notice"><b>Phân biệt với bản trước:</b> báo cáo hành vi trước dùng threshold FPR10 hậu kiểm trên test cho TP/FP/FN/TN; F1 trong summary gốc dùng threshold 0,5. Bản này dùng ngưỡng F1 từ validation. Tham chiếu FPR10 cũ chỉ xuất hiện trong phần phân tích ca đổi trạng thái.</div>
      <p><b>Kiểm tra nguồn:</b> tái chạy checkpoint best epoch {audit['epoch']} trên validation: {num(audit['rows'])} mẫu từ {num(audit['subjects'])} bệnh nhân. Tập đối chiếu test tái tạo khớp prediction gốc; AUC/AP/Brier validation khớp metric lưu trong checkpoint. Validation và test không có bệnh nhân giao nhau.</p></section>''')
    sections.append('<section id="threshold"><h2>1. Ngưỡng được chọn và metric test</h2>'+table(primary,
      {"horizon":"Ngày","threshold":"Threshold F1-val","validation_F1":"F1 validation","F1":"F1 test","F1_CI":"CI 95% test","precision":"Precision","recall":"Recall","FPR":"FPR","alert_rate":"% cảnh báo"},
      {"threshold":lambda x:f"{x:.7f}","validation_F1":lambda x:f"{x:.4f}","F1":lambda x:f"{x:.4f}","precision":pct,"recall":pct,"FPR":pct,"alert_rate":pct})+
      figure("figure_01_validation_thresholds")+
      '<p>Mỗi cutoff được chọn bằng sweep chính xác mọi tập dự đoán phân biệt theo điều kiện score ≥ threshold. Nếu nhiều cutoff có cùng F1, chọn cutoff cao hơn để có ít cảnh báo hơn. F1 validation là điểm đã tối ưu trên chính validation, nên không thay thế F1 test. CI test bootstrap theo bệnh nhân có điều kiện trên ngưỡng đã chốt.</p></section>')
    macro_comparison=[]
    for policy,label,source in [("default_05","Mặc định 0,5","Cố định"),("F1_validation","Tối ưu F1","Validation"),("FPR10_validation","Mục tiêu FPR10","Validation"),("FPR10_test_reference","FPR10 của report cũ","Test, hậu kiểm")]:
        macro_comparison.append(dict(policy=label,source=source,**{name:mean(policy,name).estimate for name in ["F1","precision","recall","FPR","alert_rate"]}))
    sections.append('<section id="confusion"><h2>2. Confusion matrix và khối lượng cảnh báo</h2>'+figure("figure_02_confusion_matrices")+
      table(tuned.reset_index(),{"horizon":"Ngày","n":"Có nhãn","positive":"AMI","TN":"TN","FP":"FP","FN":"FN","TP":"TP","alerts_per_true_positive":"Cảnh báo / TP"},
      {"n":num,"positive":num,"TN":num,"FP":num,"FN":num,"TP":num,"alerts_per_true_positive":lambda x:f"{x:.2f}"})+
      f'<p>Ở 7 ngày, policy mới phát {num(first.TP+first.FP)} cảnh báo: {num(first.TP)} đúng và {num(first.FP)} không có mã AMI trong cửa sổ. Khoảng {pct(1-first.precision)} cảnh báo là FP, đồng thời {pct(1-first.recall)} AMI chưa được bắt. Ngẫu nhiên cùng số cảnh báo kỳ vọng tìm {first.random_expected_TP_same_alerts:.0f} ca AMI, so với {first.TP:.0f} của model; hiệu suất tìm ca cao gấp {first.capture_lift_over_random:.2f} lần.</p>'+figure("figure_03_policy_tradeoffs")+
      table(pd.DataFrame(macro_comparison),{"policy":"Policy","source":"Nguồn chọn ngưỡng","F1":"Macro-F1 test","precision":"Macro-precision","recall":"Macro-recall","FPR":"Macro-FPR","alert_rate":"Macro-% cảnh báo"},
            {"F1":lambda x:f"{x:.4f}","precision":pct,"recall":pct,"FPR":pct,"alert_rate":pct})+
      f'<p><b>Tối ưu trên validation không bảo đảm tối ưu trên test:</b> macro-F1 mới {macro_new.estimate:.4f}, so với {macro_fpr_val.estimate:.4f} của FPR10-validation và {macro_reference.estimate:.4f} của mốc FPR10 hậu kiểm cũ. Đây là point estimate; không suy ra ưu thế thống kê giữa các policy từ bảng này. Kết quả F1-validation vẫn giữ nguyên ngưỡng đã chốt, không chọn lại theo test.</p>'+
      '<p>F1 cân bằng precision/recall theo một công thức thống kê. Nó không tự gán chi phí lâm sàng cho bỏ sót và báo nhầm. Các policy F1-validation và FPR10-validation trong hình đều dùng validation để chọn ngưỡng; FPR thực tế trên test có thể khác mục tiêu validation.</p></section>')
    errors=groups[(groups.horizon==7)&groups.group.isin(["prior_ami_yes","prior_ami_no","cad_yes","cad_no","ckd","gap_180_plus","sex_M","sex_F"])]
    sections.append('<section id="errors"><h2>3. Nhóm sai sau tuning F1</h2>'+figure("figure_04_subgroup_errors")+
      table(errors,{"label":"Nhóm 7 ngày","positive":"AMI","recall":"Recall","FPR":"FPR","share_all_FP":"% tổng FP","share_all_FN":"% tổng FN"},
      {"positive":num,"recall":pct,"FPR":pct,"share_all_FP":pct,"share_all_FN":pct})+
      f'<p><b>Bỏ sót:</b> nhóm chưa có mã AMI trong lịch sử chiếm {pct(no_prior.share_all_FN)} FN 7 ngày; recall của nhóm này là {pct(no_prior.recall)}, so với {pct(prior.recall)} khi đã có AMI lịch sử. <b>Báo nhầm:</b> nhóm có bệnh mạch vành liên quan chiếm {pct(cad.share_all_FP)} FP; FPR {pct(cad.FPR)} so với {pct(no_cad.FPR)} ngoài nhóm. Tuning thay đổi số lỗi nhưng chưa đảm bảo xóa được xu hướng thiên về gánh nặng bệnh sử.</p>'+
      '<p>Mỗi subgroup dùng cùng threshold toàn validation ở một horizon. Không chọn lại threshold riêng bằng test theo giới, tuổi hay bệnh nền. CI có tính đến nhiều lần nhập viện của một bệnh nhân; các nhóm bệnh có thể chồng lấp và chưa được hiệu chỉnh lẫn nhau.</p></section>')
    sections.append('<section id="xai"><h2>4. XAI tính lại theo TP/FP/FN/TN mới</h2>'+figure("figure_05_XAI_decision_flips")+figure("figure_06_XAI_group_profiles")+
      f'<p><b>Notes ở 7 ngày:</b> khi che notes và giữ nguyên threshold F1, {num(notes7.TP_to_FN)} TP thành FN; {num(notes7.FN_to_TP)} FN thành TP; {num(notes7.FP_to_TN)} FP thành TN; {num(notes7.TN_to_FP)} TN thành FP. Ở 365 ngày, bốn số tương ứng là {num(notes365.TP_to_FN)}, {num(notes365.FN_to_TP)}, {num(notes365.FP_to_TN)}, {num(notes365.TN_to_FP)}.</p>'+
      '<p>Những con số này đo độ nhạy quyết định của checkpoint. Score khi che input có thể đổi phân bố và calibration; không suy ra rằng retrain model thiếu modality sẽ có đúng hiệu năng đó, hoặc một từ/nhóm biến gây ra bệnh. Các delta có sẵn không phụ thuộc threshold, nhưng bucket và các lần vượt ngưỡng phải tính lại; báo cáo đã thực hiện việc này trên toàn bộ nhãn test có quan sát.</p></section>')
    sections.append('<section id="change"><h2>5. Các ca đổi trạng thái so với báo cáo trước</h2>'+figure("figure_07_changes_from_previous_report")+
      '<p>Hình cho thấy việc giảm báo nhầm có thể đi kèm bỏ sót thêm, hoặc tăng recall có thể tăng số cảnh báo, tùy horizon và threshold validation tối ưu. Tham chiếu cũ có FPR10 được chọn từ test nên chỉ dùng để giải thích sự khác nhau giữa hai report; so sánh policy độc lập chính ở đây là với 0,5 và FPR10-validation.</p></section>')
    cards=[]
    for case in cases:
        events="Không thấy đợt AMI đích trong phần theo dõi" if case["days_to_event"] is None else f"Đợt nhập viện AMI bắt đầu tại +{case['days_to_event']:.1f} ngày"
        flags=", ".join(label for name,label in [("prior_ami","AMI lịch sử"),("cad","bệnh mạch vành"),("ckd","CKD"),("diabetes","đái tháo đường"),("heart_failure","suy tim")] if case[name]) or "Chưa có các cờ bệnh sử trên"
        cards.append(f'''<article class="case"><span class="tag">{case['alias']}</span><h3>{case['bucket']} ở {case['horizon']} ngày · score / θ = {case['score']/case['threshold']:.2f}</h3><p>{case['sex']}; tuổi lịch sử {case['age']:.0f}; {case['history_length']} visits; cách xuất viện cuối {case['gap_days']:.0f} ngày. {html.escape(flags)}.</p><p>Score {pct(case['score'],3)}; threshold {pct(case['threshold'],3)}. {events}.</p><p class="small"><b>Chẩn đoán/mã visit cuối:</b> {html.escape('; '.join(case.get('last_diagnoses',[])))}</p><p class="small"><b>Token có attention cao:</b> {html.escape(', '.join(case.get('attention_tokens',[])))}. Attention là routing, không phải giải thích nhân quả.</p></article>''')
    sections.append('<section id="cases"><h2>6. Case XAI theo threshold F1</h2><p>Các case được chọn có chủ đích trong từng bucket, gần trung vị score của kiểu hình ưu tiên và không trùng bệnh nhân. Alias thay mã người bệnh; mapping để review nằm trong restricted/. Mỗi case dùng chính ngưỡng F1-validation của horizon tương ứng.</p><div class="case-grid">'+''.join(cards)+'</div>'+figure("figure_09_cases_7d")+figure("figure_10_cases_365d")+'</section>')
    reversals=pd.read_csv(out/"tables/cross_horizon_alert_reversals.csv")
    sections.append('<section id="stability"><h2>7. Độ ổn định và cách đọc các giới hạn</h2>'+figure("figure_08_threshold_stability")+
      f'<p><b>Hai nguồn bất định:</b> CI test ở report dùng {protocol["bootstrap_replicates"]} lần bootstrap bệnh nhân với threshold cố định. Phân bố threshold ở hình trên bootstrap bệnh nhân validation rồi tune lại; nó mô tả độ nhạy của bước chọn ngưỡng. CI này chưa bao gồm train seed hay quá trình chọn checkpoint.</p>'+
      '<p><b>Threshold riêng từng horizon:</b> dù xác suất gần đơn điệu, các cutoff F1 khác nhau có thể cho quyết định dương ở horizon ngắn và âm ở horizon dài. Đây là tính chất của các policy riêng; không được xem các quyết định này như một bộ nhãn sự kiện tích lũy nhất quán nếu chưa đặt thêm ràng buộc.</p>'+
      table(reversals,{"left":"Horizon trước","right":"Horizon sau","eligible":"Cặp có nhãn","binary_alert_reversals":"Dương trước → âm sau"},{"eligible":num,"binary_alert_reversals":num})+
      f'<p><b>Ý nghĩa thay đổi:</b> macro-AUC {tuned.AUC.mean():.4f}, macro-AP {tuned.AUPRC.mean():.4f} và Brier {tuned.Brier.mean():.4f} giữ nguyên. F1 tăng vì thay cutoff, không phải mô hình vừa học thêm hay xác suất đã được hiệu chuẩn. Các phát hiện về baseline logistic, độ thấp của score và thời điểm nhãn trong báo cáo trước vẫn cần được xem cùng kết quả này.</p>'+
      '<p><b>Outcome:</b> thời gian là giờ nhập viện mang mã AMI, không phải giờ khởi phát lâm sàng. 98,1% dương tính 7 ngày thuộc chính index admission. Ngưỡng mới không chuyển task này thành dự báo onset thuần túy sau mốc.</p>'+
      '<p><b>XAI:</b> score rerun của các intervention đã lưu có sai khác số học nhỏ so với CSV gốc. Bucket gốc của report lấy từ score CSV gốc và threshold mới; các case sát cutoff cần được đọc cùng sai khác tái lập trong audit. XAI không có visit-removal attribution mới; token attention chưa xác nhận rằng token đó quyết định dự đoán.</p></section>')
    old_html=(OLD/"report.html").read_text()
    css=old_html.split('<style>',1)[1].split('</style>',1)[0]
    document='''<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HACED AMI — Validation F1 thresholds, confusion matrices và XAI</title><style>'''+css+'''</style></head><body><main><header><p class="eyebrow">MIMIC-IV AMI · Checkpoint exp21 · Threshold F1 từ validation</p><h1>Confusion matrix và XAI sau tuning threshold F1</h1><p>Cùng checkpoint và score test; threshold chọn từ validation có nhãn, cố định trước khi chấm test.</p><p><a href="discussion_figures.pdf">Bộ hình PDF</a> · <a href="insights_vi.txt">Insights tiếng Việt</a> · <a href="thresholds.json">Thresholds</a> · <a href="final_summary.json">Summary metric</a> · <a href="../ami_haced_behaviour/report.html">Báo cáo hành vi trước</a></p></header><nav><a href="#threshold">Ngưỡng và F1</a><a href="#confusion">Confusion matrix</a><a href="#errors">Nhóm sai</a><a href="#xai">XAI</a><a href="#change">Ca đổi trạng thái</a><a href="#cases">Case review</a><a href="#stability">Độ ổn định</a></nav>'''
    footer='''<footer><h2>Dữ liệu và tái lập</h2><p><a href="tables/thresholds_validation.csv">Ngưỡng và F1 validation</a> · <a href="tables/test_policy_comparison.csv">Metric mọi policy/horizon</a> · <a href="confusion_matrices.json">Confusion matrices JSON</a> · <a href="tables/test_patient_bootstrap_intervals.csv">CI test</a> · <a href="tables/subgroups_F1_policy.csv">Nhóm sai và CI</a> · <a href="tables/XAI_decision_flips_F1_policy.csv">XAI decision flips</a> · <a href="tables/transitions_from_previous_report.csv">Chuyển nhóm so với report cũ</a></p><p><a href="analysis_protocol.json">Protocol</a> · <a href="audit/validation_inference.json">Validation inference audit</a> · <a href="audit/test_reproduction.json">Kiểm tra tái lập</a> · <a href="case_examples.json">Case alias JSON</a></p><p class="small">Tái lập: <code>HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 /home/azureuser/anaconda3/envs/mimiciv/bin/python tools/analyze_ami_haced_f1.py --bootstrap 500</code>. Dự đoán validation, test có threshold và mapping case nằm trong restricted/. Checkpoint và score gốc không được ghi lại.</p></footer>'''
    (out/"report.html").write_text(document+'\n'.join(sections)+footer+'</main></body></html>',encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    for name in ["restricted", "audit", "tables", "figures"]:
        (args.output_dir / name).mkdir(parents=True, exist_ok=True)
    if args.report_only:
        render(args.output_dir)
        return
    validation = validation_inference(args.output_dir, args.batch_size, args.workers)
    if not args.predict_only:
        analyze(validation, args.output_dir, args.bootstrap)


if __name__ == "__main__":
    main()
