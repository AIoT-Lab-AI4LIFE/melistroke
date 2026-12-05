"""Nested grouped CV, natural-prevalence calibration and resumable checkpoints."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.nn import functional as F

from src.bachmai_internal.data import FoldFeatures
from src.bachmai_internal.models import build_model
from src.bachmai_internal.native import prepare_native
from src.bachmai_internal.original import ORIGINAL_BINARY


def minibatch(features, indices, mode, device):
    b = features.batch(indices, mode)
    t = int(b["lengths"].max())
    for k, v in b.items():
        if k not in {"lengths", "static", "prefix_ids", "prefix_mask"} and v.ndim >= 2:
            b[k] = v[:, :t]
    if "prefix_ids" in b:
        n = int(b["prefix_mask"].sum(1).max())
        b["prefix_ids"] = b["prefix_ids"][:, :n]
        b["prefix_mask"] = b["prefix_mask"][:, :n]
    return {k: v.to(device) for k, v in b.items()}


def baseline_features(f, mode, name):
    x = f.base["struct"].numpy()
    text = f.base["note_mean"].numpy()
    if mode == "multimodal":
        x = np.concatenate((x, text), -1)
    lengths = f.base["lengths"].numpy()
    last = x[np.arange(len(x)), lengths - 1]
    count = np.log1p(lengths)[:, None]
    if name == "last_lr":
        return np.column_stack((last, count))
    return np.column_stack(
        (last, np.stack([x[i, :n].mean(0) for i, n in enumerate(lengths)]), count)
    )


def infer(model, f, indices, mode, cfg, device):
    model.eval()
    score = []
    gate = []
    available = []
    with torch.inference_mode():
        for k in range(0, len(indices), cfg["batch_size"]):
            ii = indices[k : k + cfg["batch_size"]]
            out = model(minibatch(f, ii, mode, device))
            score.extend(out["logits"].cpu().numpy())
            gate.extend(
                out.get("gate", torch.full((len(ii),), float("nan"), device=device))
                .cpu()
                .numpy()
            )
            available.extend(
                out.get(
                    "innovation_available",
                    torch.zeros(len(ii), dtype=torch.bool, device=device),
                )
                .cpu()
                .numpy()
            )
    return np.asarray(score), np.asarray(gate), np.asarray(available)


def fit(f, name, mode, train, test, param, cfg, seed, *, tune=False):
    start = time.monotonic()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if name.endswith("_lr"):
        a = baseline_features(f, mode, name)
        model = LogisticRegression(
            C=param["C"], max_iter=3000, class_weight=None, random_state=seed
        )
        model.fit(a[train], f.y[train])
        score = model.decision_function(a[test])
        return {
            "logit": score,
            "gate": np.full(len(test), np.nan),
            "available": np.zeros(len(test), bool),
            "state": model,
            "epoch": 1,
            "parameters": a.shape[1] + 1,
            "seconds": time.monotonic() - start,
            "history": [],
        }
    device = "cuda" if torch.cuda.is_available() and cfg["device"] == "cuda" else "cpu"
    model = build_model(name, f, cfg, param["hidden"], mode=mode).to(device)
    # Native classifier outputs differ; only this isolated task head is initialized.
    positive = float(f.y[train].mean())
    bias = np.log(positive / (1 - positive))
    head = getattr(model, "head", None)
    if head is not None and head.bias is not None:
        torch.nn.init.constant_(head.bias, bias)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    rng = np.random.default_rng(seed)
    batch_size = cfg["batch_size"]
    counts = Counter(
        (int(a), int(b))
        for i in train
        for t, (a, b) in enumerate(zip(f.sequences[i][:-1], f.sequences[i][1:]), 1)
        if f.innovation_masks[i][t]
    )
    pw = np.zeros((len(f.sequences), f.max_visits), np.float32)
    for i in train:
        for t, (a, b) in enumerate(zip(f.sequences[i][:-1], f.sequences[i][1:]), 1):
            if f.innovation_masks[i][t]:
                pw[i, t] = 1 / counts[a, b]
    pair_normalizer = max(len(counts) / len(train), 1e-8)
    # Stage 1 only consumes historical prefix tokens; no outcome token is present.
    if name == "ethos":
        model.train()
        for _ in range(cfg["ethos_pretrain_epochs"]):
            order = rng.permutation(train)
            for start_ in range(0, len(train), batch_size):
                ii = order[start_ : start_ + batch_size]
                b = minibatch(f, ii, mode, device)
                optimizer.zero_grad(set_to_none=True)
                loss, _ = model.core.compute_lm_loss(b["prefix_ids"], b["prefix_mask"])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite prefix LM loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
    best = -1.0
    best_state = None
    best_epoch = 0
    history = []
    epochs = cfg["epochs"] if tune else param["epochs"]
    lam = (
        cfg["prediction_weight"]
        if name != ORIGINAL_BINARY
        and (name.startswith("haced") or name == "shared-backbone")
        else 0.0
    )
    if name == "haced-no-prediction":
        lam = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        permutation = rng.permutation(train)
        for start_ in range(0, len(train), batch_size):
            ii = permutation[start_ : start_ + batch_size]
            b = minibatch(f, ii, mode, device)
            b["pair_weight"] = torch.from_numpy(pw[ii, : b["mask"].shape[1]]).to(device)
            b["pair_normalizer"] = pair_normalizer
            optimizer.zero_grad(set_to_none=True)
            output = model(b)
            loss = F.binary_cross_entropy_with_logits(
                output["logits"],
                torch.as_tensor(f.y[ii], dtype=torch.float32, device=device),
            )
            if name != ORIGINAL_BINARY:
                loss = loss + lam * output["prediction_loss"]
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite supervised loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            train_loss += float(loss.detach()) * len(ii)
        record = {"epoch": epoch, "train_loss": train_loss / len(train)}
        if tune:
            score, _, _ = infer(model, f, test, mode, cfg, device)
            ap = float(average_precision_score(f.y[test], score))
            record["validation_ap"] = ap
            if ap > best:
                best = ap
                best_epoch = epoch
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
        history.append(record)
    if tune:
        model.load_state_dict(best_state)
    score, gate, available = infer(model, f, test, mode, cfg, device)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    result = {
        "logit": score,
        "gate": gate,
        "available": available,
        "state": state,
        "epoch": best_epoch if tune else epochs,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "seconds": time.monotonic() - start,
        "history": history,
    }
    del model, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


def calibrate(inner_logits, y):
    # Fit slope AND intercept; temperature alone cannot remove a prevalence offset.
    model = LogisticRegression(C=1.0, max_iter=1000).fit(
        np.asarray(inner_logits)[:, None], y
    )
    a = max(float(model.coef_[0, 0]), 0.0)
    b = float(model.intercept_[0])
    if a == 0:
        # At the nonnegative-slope boundary the constrained optimum is the
        # training prevalence, not the unconstrained fit's old intercept.
        prevalence = float(np.mean(y))
        b = float(np.log(prevalence / (1 - prevalence)))
    calibrated = 1 / (1 + np.exp(-np.clip(a * inner_logits + b, -50, 50)))
    precision, recall, threshold = precision_recall_curve(y, calibrated)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    cut = float(threshold[int(np.argmax(f1))])
    fpr10 = float(np.quantile(inner_logits[y == 0], 0.9, method="higher"))
    return {
        "slope": a,
        "intercept": b,
        "threshold": cut,
        "fpr10_logit_threshold": fpr10,
        "training_prevalence": float(y.mean()),
    }


def prepare(data, cache, meta, train, cfg, name):
    return prepare_native(FoldFeatures(data, cache, meta, train, cfg), name)
