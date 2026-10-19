"""Training batches with valid ranking pairs and one exposure per sample."""

from __future__ import annotations

import numpy as np
from torch.utils.data import Sampler


class ContextHorizonPairBatchSampler(Sampler):
    """One exposure per epoch; horizon-specific negatives within history strata.

    Never consult the cohort-wide hard-negative tag. Pair members have distinct
    patients and observed opposite labels for their selected horizon. Other
    horizons may have different labels. Only train-fold arrays are supplied.
    """
    def __init__(self, labels, masks, contexts, patients, batch_size, horizons, seed=42):
        self.y, self.m = np.asarray(labels), np.asarray(masks)
        self.contexts, self.patients = np.asarray(contexts), np.asarray(patients).astype(str)
        self.batch_size, self.horizons = int(batch_size), list(horizons)
        self.seed, self.epoch = int(seed), 0
        if (self.y.ndim != 2 or self.m.shape != self.y.shape or self.batch_size < 2
                or self.contexts.shape != (len(self.y),) or self.patients.shape != (len(self.y),)
                or not self.horizons or any(h < 0 or h >= self.y.shape[1] for h in self.horizons)):
            raise ValueError("Invalid context pair sampler arrays/batch size/horizons.")
        self._batches, self.stats = None, {}

    def set_epoch(self, epoch):
        self.epoch, self._batches = int(epoch), None

    def _plan(self):
        if self._batches is not None:
            return self._batches
        rng = np.random.default_rng(self.seed + self.epoch)
        y, m = self.y, self.m > .5
        used = np.zeros(len(y), dtype=bool)
        pools = {(h, c): rng.permutation(np.flatnonzero(
            (y[:, h] < .5) & m[:, h] & (self.contexts == c))).tolist()
            for h in self.horizons for c in np.unique(self.contexts)}
        anchors = np.flatnonzero(((y[:, self.horizons] > .5) & m[:, self.horizons]).any(1))
        pairs, counts = [], {str(h): 0 for h in self.horizons}
        for i in rng.permutation(anchors):
            if used[i]:
                continue
            for h in rng.permutation(self.horizons):
                if not (m[i, h] and y[i, h] > .5):
                    continue
                pool = pools[h, self.contexts[i]]
                while pool and used[pool[-1]]:
                    pool.pop()
                at = next((k for k in range(len(pool) - 1, -1, -1)
                           if not used[pool[k]] and self.patients[pool[k]] != self.patients[i]), None)
                if at is not None:
                    j = pool.pop(at)
                    used[i] = used[j] = True
                    pairs.append([int(i), int(j)])
                    counts[str(h)] += 1
                    break
        # Keep pair members together without creating extra singleton batches
        # merely because a singleton was encountered before a full pair.
        singles = rng.permutation(np.flatnonzero(~used)).tolist()
        pair_count = len(pairs)
        rng.shuffle(pairs)
        batches = []
        while pairs:
            current = []
            while pairs and len(current) + 2 <= self.batch_size:
                current.extend(pairs.pop())
            while singles and len(current) < self.batch_size:
                current.append(int(singles.pop()))
            batches.append(current)
        while singles:
            batches.append([int(i) for i in singles[:self.batch_size]])
            singles = singles[self.batch_size:]
        rng.shuffle(batches)
        self._batches = batches
        self.stats = {"samples": len(y), "pairs": pair_count, "pairs_by_horizon": counts,
                      "batches": len(batches), "exposures_per_sample": 1}
        return batches

    def __iter__(self):
        return iter(self._plan())

    def __len__(self):
        return len(self._plan())


class HardNegativePairBatchSampler(Sampler):
    """Pair observed positives with hard negatives, without oversampling.

    Labels/tags come exclusively from the training fold. Every sample is used
    once per epoch. Validation and test use ordinary sequential batches.
    """

    def __init__(self, labels, masks, candidates, batch_size: int, horizons, seed: int = 42):
        self.labels = np.asarray(labels)
        self.masks = np.asarray(masks)
        self.candidates = np.asarray(candidates, dtype=bool)
        self.batch_size = int(batch_size)
        self.horizons = list(dict.fromkeys(int(h) for h in horizons))
        self.seed, self.epoch = int(seed), 0
        if self.batch_size < 2:
            raise ValueError("hard_negative_pairs requires batch_size >= 2.")
        if self.labels.ndim != 2 or self.masks.shape != self.labels.shape:
            raise ValueError("Pair sampling requires matching [N,K] labels and masks.")
        if self.candidates.shape != (len(self.labels),):
            raise ValueError("Candidate flags must have shape [N].")
        if not self.horizons or any(h < 0 or h >= self.labels.shape[1] for h in self.horizons):
            raise ValueError("Pair sampling requires valid horizon indices.")
        self._batches = None
        self.stats = {}

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        self._batches = None

    def _plan(self):
        if self._batches is not None:
            return self._batches
        rng = np.random.default_rng(self.seed + self.epoch)
        y, m = self.labels, self.masks > 0.5
        positive = (y[:, self.horizons] > 0.5) & m[:, self.horizons]
        any_positive = positive.any(axis=1)
        anchors = rng.permutation(np.flatnonzero(any_positive))
        # Prefer candidates negative at all selected horizons. Candidates that
        # turn positive later remain positive anchors, not mislabeled negatives.
        pools = {
            h: rng.permutation(np.flatnonzero(
                self.candidates & ~any_positive & (y[:, h] < 0.5) & m[:, h]
            )).tolist() for h in self.horizons
        }
        used = np.zeros(len(y), dtype=bool)
        pairs = []
        paired_by_horizon = {h: 0 for h in self.horizons}
        for anchor in anchors:
            eligible = sorted(h for h in self.horizons if y[anchor, h] > 0.5 and m[anchor, h])
            for h in eligible:
                pool = pools[h]
                while pool and used[pool[-1]]:
                    pool.pop()
                if pool:
                    negative = pool.pop()
                    used[anchor] = used[negative] = True
                    pairs.append([int(anchor), int(negative)])
                    paired_by_horizon[h] += 1
                    break

        singles = rng.permutation(np.flatnonzero(~used)).tolist()
        batches = []
        while pairs:
            batch = pairs.pop()
            while pairs and len(singles) < self.batch_size - len(batch) and len(batch) + 2 <= self.batch_size:
                batch.extend(pairs.pop())
            take = min(self.batch_size - len(batch), len(singles))
            if take:
                batch.extend(singles[-take:])
                del singles[-take:]
            batches.append(batch)
        batches.extend(singles[i:i + self.batch_size] for i in range(0, len(singles), self.batch_size))
        rng.shuffle(batches)
        for batch in batches:
            rng.shuffle(batch)
        self.stats = {
            "samples": len(y), "batches": len(batches),
            "positive_samples": int(any_positive.sum()),
            "paired_positive_samples": sum(paired_by_horizon.values()),
            "paired_by_horizon": paired_by_horizon,
        }
        self._batches = batches
        return batches

    def __iter__(self):
        return iter(self._plan())

    def __len__(self):
        return len(self._plan())
