"""Clinically matched negatives mined entirely inside a training partition."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.bachmai_internal.training import baseline_features


def candidate_pools(data, features, train, cfg, seed):
    """Score observed candidates with cross-fitted structured LR, hid from HACED."""
    y, masks = data["y"], data["mask"]
    groups, context = data["groups"], data["context"]
    x = baseline_features(features, "structured", "last_mean_lr")
    pools = {}
    for h in range(y.shape[1]):
        observed = train[masks[train, h]]
        labels = y[observed, h]
        folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + h)
        risk = np.full(len(y), np.nan)
        for a, b in folds.split(x[observed], labels, groups[observed]):
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=0.1, max_iter=1200)
            )
            model.fit(x[observed[a]], labels[a])
            risk[observed[b]] = model.decision_function(x[observed[b]])
        negatives = observed[(labels == 0) & data["candidate"][observed, h]]
        positives = observed[(labels == 1) & data["candidate"][observed, h]]
        for p in positives:
            anchor = context[p]
            if not anchor[0]:
                continue
            matches = [
                int(q)
                for q in negatives
                if context[q][:2] == anchor[:2] and groups[q] != groups[p]
            ]
            same_depth = [q for q in matches if context[q][2] == anchor[2]]
            matches = same_depth or matches
            if matches:
                cut = np.quantile(risk[matches], cfg["rank_mining_quantile"])
                pools[int(p), h] = [q for q in matches if risk[q] >= cut]
    return pools


def epoch_batches(train, size, rng, pools):
    """Fill each training batch once while keeping selected pair members together."""
    used = set()
    pairs = []
    keys = list(pools)
    for i in rng.permutation(len(keys)):
        p, h = keys[i]
        available = [q for q in pools[p, h] if q not in used]
        if p not in used and available:
            q = int(rng.choice(available))
            used.update((p, q))
            pairs.append((p, q, h))
    singles = rng.permutation([i for i in train if i not in used]).tolist()
    batches = []
    while pairs or singles:
        batch, local_pairs = [], []
        while pairs and len(batch) + 2 <= size:
            p, q, h = pairs.pop()
            local_pairs.append((len(batch), len(batch) + 1, h))
            batch.extend((p, q))
        take = min(size - len(batch), len(singles))
        if take:
            batch.extend(singles[-take:])
            del singles[-take:]
        batches.append((np.asarray(batch, dtype=int), local_pairs))
    return [batches[i] for i in rng.permutation(len(batches))]
