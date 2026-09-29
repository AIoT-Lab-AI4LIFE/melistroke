"""Training batches with valid ranking pairs and one exposure per sample."""

from __future__ import annotations

import numpy as np
from torch.utils.data import Sampler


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
