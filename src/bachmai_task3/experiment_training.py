"""Train the paper cores and clinical comparators on masked Task 3 outcomes."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from src.bachmai_internal.models import HACEDInternal, SequenceAdapter
from src.bachmai_internal.original import HACEDOriginalBinary
from src.bachmai_internal.training import baseline_features, minibatch
from src.haced.multihorizon import compute_pos_weight, monotonic_horizon_penalty

from .ranking import epoch_batches

HACED = {"haced", "haced_no_rank", "haced_index_only"}
LINEAR = {"index_lr", "summary_lr"}
SIMPLE = LINEAR | {"prevalence", "extra_trees"}
NATIVE = {"ode_gat", "gt_behrt", "kedgn", "ethos"}
BASELINES = {
    "lstm",
    "gru",
    "retain",
    "hitanet",
    "ode_gat",
    "gt_behrt",
    "kedgn",
    "ethos",
    "carer",
    "tft",
    "adacare",
}


def model_for(name, features, cfg, hidden):
    n = len(cfg["horizons_days"])
    if name in HACED:
        if features.max_visits > cfg["original_history_slots"]:
            raise ValueError(
                "HACED history capacity must cover the released encounters"
            )
        return HACEDOriginalBinary(
            features.code_dim,
            features.num_dim,
            cfg["note_dim"],
            hidden,
            cfg["dropout"],
            cfg["original_history_slots"],
            cfg["mode"],
            num_horizons=n,
        )
    shape = features.visit_struct.shape[1], cfg["note_dim"], hidden, cfg["dropout"]
    if name == "haced_internal":
        return HACEDInternal(*shape, num_outputs=n)
    return SequenceAdapter(
        name,
        *shape,
        features.max_visits,
        features.code_dim,
        features.num_dim,
        getattr(features, "native_info", None),
        num_outputs=n,
    )


def grid(name, cfg):
    if name == "prevalence":
        return [{}]
    if name in LINEAR:
        return [{"C": value} for value in cfg["lr_C"]]
    if name == "extra_trees":
        return [{"min_samples_leaf": value} for value in cfg["tree_min_leaf"]]
    return [{"hidden": value} for value in cfg["hidden_sizes"]]


def macro_ap(y, mask, logits):
    return float(
        np.mean(
            [
                average_precision_score(y[mask[:, h], h], logits[mask[:, h], h])
                for h in range(y.shape[1])
            ]
        )
    )


def fit_simple(name, features, data, train, test, param, cfg, seed):
    y, mask = data["y"], data["mask"]
    a = baseline_features(
        features, cfg["mode"], "last_lr" if name == "index_lr" else "last_mean_lr"
    )
    logits = []
    models = []
    for h in range(y.shape[1]):
        observed = train[mask[train, h]]
        labels = y[observed, h]
        if name == "prevalence":
            model = float(labels.mean())
            output = np.full(len(test), logit(model))
        elif name in LINEAR:
            model = LogisticRegression(C=param["C"], max_iter=2500, random_state=seed)
            model.fit(a[observed], labels)
            output = model.decision_function(a[test])
        else:
            model = ExtraTreesClassifier(
                n_estimators=cfg["tree_estimators"],
                max_features="sqrt",
                random_state=seed,
                n_jobs=1,
                **param,
            ).fit(a[observed], labels)
            output = logit(np.clip(model.predict_proba(a[test])[:, 1], 1e-6, 1 - 1e-6))
        logits.append(output)
        models.append(model)
    return {
        "logits": np.column_stack(logits),
        "epoch": 1,
        "trace": [],
        "state": models,
        "parameters": None,
    }


def infer(model, features, ids, cfg, device):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(ids), cfg["batch_size"]):
            batch = minibatch(
                features, ids[i : i + cfg["batch_size"]], cfg["mode"], device
            )
            chunks.append(model(batch)["logits"].cpu().numpy())
    logits = np.concatenate(chunks)
    if (
        logits.shape != (len(ids), len(cfg["horizons_days"]))
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Invalid Task 3 model logits")
    return logits


def supervised_loss(logits, targets, masks, pos_weight, horizon_frequency):
    # Expected observed-count normalization gives the two heads equal weight
    # over the training set while each unavailable label has zero gradient.
    terms = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=pos_weight
    )
    return ((terms * masks).mean(0) / horizon_frequency).mean()


def gate_loss(logits, prior):
    return (
        F.kl_div(
            F.log_softmax(logits[..., :2], dim=-1),
            prior.expand_as(logits[..., :2]),
            reduction="none",
        )
        .sum(-1)
        .mean()
    )


def ranking_loss(logits, pairs, margin):
    if not pairs:
        return logits.new_zeros(())
    a, b, h = torch.as_tensor(pairs, device=logits.device).T
    probabilities = logits.sigmoid()
    return (margin - probabilities[a, h] + probabilities[b, h]).relu().mean()


def fit_neural(name, features, data, train, test, param, cfg, seed, pools, epochs=None):
    torch.manual_seed(seed)
    device = torch.device(cfg["device"])
    rng = np.random.default_rng(seed)
    y, mask = data["y"], data["mask"]
    yy = torch.tensor(y, device=device)
    mm = torch.tensor(mask, device=device)
    weight = torch.from_numpy(
        compute_pos_weight(y[train], mask[train], cfg["pos_weight_cap"])
    ).to(device)
    frequency = mm[train].float().mean(0)
    model = model_for(name, features, cfg, param["hidden"]).to(device)
    prior = torch.tensor(cfg["gate_chronic_prior"], device=device)
    prior = torch.stack((prior, 1 - prior), dim=-1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    if name == "ethos":
        model.train()
        for _ in range(cfg["ethos_pretrain_epochs"]):
            order = rng.permutation(train)
            for status in range(0, len(order), cfg["batch_size"]):
                b = minibatch(
                    features,
                    order[status : status + cfg["batch_size"]],
                    cfg["mode"],
                    device,
                )
                loss, _ = model.core.compute_lm_loss(b["prefix_ids"], b["prefix_mask"])
                step(loss, model, optimizer)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )

    trace = []
    tuning = epochs is None
    best_score, best_epoch, best_logits = -np.inf, 0, None
    for epoch in range(1, (cfg["epochs"] if tuning else epochs) + 1):
        model.train()
        n_pairs = np.zeros(y.shape[1], int)
        average_loss = np.zeros(4)
        batches = epoch_batches(train, cfg["batch_size"], rng, pools)
        for ids, pairs in batches:
            b = minibatch(features, ids, cfg["mode"], device)
            out = model(b)
            logits = out["logits"]
            bce = supervised_loss(logits, yy[ids], mm[ids], weight, frequency)
            mono = monotonic_horizon_penalty(logits, mm[ids])
            rank = ranking_loss(logits, pairs, cfg["rank_margin"])
            loss = bce + cfg["monotonic_weight"] * mono + cfg["rank_weight"] * rank
            if name in HACED:
                loss = loss + cfg["gate_prior_weight"] * gate_loss(
                    out["gate_logits"], prior
                )
            if name == "haced_internal":
                loss = loss + cfg["prediction_weight"] * out["prediction_loss"]
            step(loss, model, optimizer)
            for _, _, h in pairs:
                n_pairs[h] += 1
            average_loss += torch.stack([loss, bce, mono, rank]).detach().cpu().numpy()
        entry = {
            "epoch": epoch,
            "mean_losses": (average_loss / len(batches)).tolist(),
            "rank_pairs": n_pairs.tolist(),
        }
        if tuning:
            logits = infer(model, features, test, cfg, device)
            score = macro_ap(y[test], mask[test], logits)
            entry["validation_macro_ap"] = score
            if score > best_score + 1e-8:
                best_score, best_epoch, best_logits = score, epoch, logits
        trace.append(entry)
        if tuning and epoch - best_epoch >= cfg["early_stopping_patience"]:
            break
    if not tuning:
        best_logits, best_epoch = infer(model, features, test, cfg, device), epochs
    return {
        "logits": best_logits,
        "epoch": best_epoch,
        "trace": trace,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "state": None
        if tuning
        else deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
    }


def step(loss, model, optimizer):
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite Task 3 objective")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
