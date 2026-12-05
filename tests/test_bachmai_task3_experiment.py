import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score

from src.bachmai_task3.experiment import (
    check_partitions,
    score_with_fit,
    threshold_and_calibration,
)
from src.bachmai_task3.experiment_data import split_rows
from src.bachmai_task3.experiment_report import bootstrap_weights, weighted_ap
from src.bachmai_task3.experiment_training import ranking_loss, supervised_loss
from src.bachmai_task3.ranking import epoch_batches
from src.haced.multihorizon import monotonic_horizon_penalty


def test_masks_exclude_unknown_values_and_gradients():
    logits = torch.tensor([[0.3, 4.0], [-0.2, 0.1], [-5.5, 0.0]], requires_grad=True)
    y = torch.zeros_like(logits)
    mask = torch.tensor([[True, False], [True, True], [False, True]])
    loss = supervised_loss(logits, y, mask, torch.ones(2), mask.float().mean(0))
    changed = logits.detach().clone()
    changed[~mask] = -50
    assert torch.allclose(
        loss, supervised_loss(changed, y, mask, torch.ones(2), mask.float().mean(0))
    )
    penalty = monotonic_horizon_penalty(logits, mask)
    (loss + penalty).backward()
    assert torch.count_nonzero(logits.grad[~mask]) == 0
    assert torch.count_nonzero(logits.grad[mask]) == mask.sum()


def test_ranking_uses_only_the_selected_horizon_and_pair():
    logits = torch.tensor([[1.0, -2.0], [0.0, 2.0], [2.0, 2.0]], requires_grad=True)
    value = ranking_loss(logits, [(0, 1, 1)], 0.02)
    assert value > 0
    value.backward()
    assert logits.grad[0, 1] < 0 < logits.grad[1, 1]
    assert not logits.grad[:, 0].any() and not logits.grad[2].any()


def test_pair_batches_have_no_replacement_and_retain_pair_coordinates():
    train = np.arange(11)
    pools = {(0, 0): [2, 3], (1, 1): [3, 4], (4, 1): [5, 6], (1, 0): [0]}
    batches = epoch_batches(train, 4, np.random.default_rng(12), pools)
    assert sorted(np.concatenate([a for a, _ in batches])) == train.tolist()
    count = 0
    for a, pairs in batches:
        assert len(a) <= 4
        for i, j, h in pairs:
            assert a[j] in pools[(a[i], h)]
            count += 1
    assert count >= 2


def test_nested_patient_overlap_is_rejected():
    g = np.array(["p1", "p2", "p1"])
    with pytest.raises(ValueError, match="Patient leakage"):
        check_partitions([0], [1], [2], g)


def test_split_keeps_observed_label_patterns_and_all_test_patients():
    y = np.repeat([[0, 0], [1, 1], [0, 1], [0, 0]], 15, axis=0)
    m = np.ones_like(y, bool)
    m[-15:, 1] = False
    g = np.arange(len(y))
    results = split_rows(y, m, g, 5, 122)
    assert len(results) == 5
    assert np.array_equal(np.sort(np.concatenate([v for _, v in results])), g)
    for a, b in results:
        assert not np.intersect1d(a, b).size
        assert y[b, 0].sum() >= 2
        assert (m[b, 1] & (y[b, 1] == 0)).sum() >= 2


def test_calibration_and_threshold_fitting_ignores_unknown_targets():
    raw = np.column_stack((np.arange(12), np.arange(12) ** 0.6))
    y = (raw > [4, 2.5]).astype(int)
    mask = np.ones_like(y, bool)
    mask[-2:, 1] = False
    p = threshold_and_calibration(raw, y, mask)
    raw[-2:, 1] = -100
    y[-2:, 1] = 1 - y[-2:, 1]
    assert p == threshold_and_calibration(raw, y, mask)
    prob, class_f1, class_fpr = score_with_fit(raw, p)
    assert prob.shape == class_f1.shape == class_fpr.shape == y.shape
    assert all(x["a"] > 0 for x in p)


def test_patient_bootstrap_ap_matches_sklearn_with_ties_and_zero_weights():
    y = np.array([0, 1, 0, 1, 0, 0])
    p = np.array([0.4, 0.4, 0.9, 0.4, 0.1, 0.9])
    w = bootstrap_weights(y, 18, 123)
    np.testing.assert_allclose(
        weighted_ap(y, p, w),
        [average_precision_score(y, p, sample_weight=row) for row in w],
    )
