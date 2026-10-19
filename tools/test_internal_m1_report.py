"""Regression checks for the paired reporting calculations (no GPU/download)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from tools.report_internal_m1_enhancement import counts, transitions, weighted_scores, validate_tables, Report, POLICY


def test_paired_transitions_partition_every_sample():
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    old = [0, 1, 0, 1, 1, 0, 1, 0]
    new = [1, 0, 0, 1, 0, 1, 1, 0]
    result = transitions(y, old, new)
    assert set(result.values()) == {1}
    assert sum(result.values()) == len(y)
    a, b = counts(y, old), counts(y, new)
    assert b['TP'] - a['TP'] == result['FN_to_TP'] - result['TP_to_FN']
    assert b['FP'] - a['FP'] == result['TN_to_FP'] - result['FP_to_TN']


def test_confusion_labels_and_zero_division():
    result = counts([0, 0, 1, 1], [0, 1, 0, 1])
    assert all(result[k] == 1 for k in ['TP', 'TN', 'FP', 'FN'])
    assert result['Precision'] == result['Recall'] == result['F1'] == .5
    assert counts([], [])['F1'] == 0
    assert counts([1, 1], [0, 0])['Recall'] == 0


def test_bootstrap_weighted_scores_match_sklearn_with_ties_and_zero_weights():
    y = np.array([0, 1, 1, 0, 1, 0], float)
    score = np.array([.1, .3, .3, .8, .8, .9])
    w = np.array([[1, 1, 1, 1, 1, 1], [0, 3, 1, 2, 0, 2], [2, 0, 0, 1, 3, 0]], float)
    auc, ap = weighted_scores(y, score, w)
    for i, weights in enumerate(w):
        np.testing.assert_allclose(auc[i], roc_auc_score(y, score, sample_weight=weights))
        np.testing.assert_allclose(ap[i], average_precision_score(y, score, sample_weight=weights))


def test_html_report_escapes_text_and_table_cells(tmp_path):
    report = Report(tmp_path)
    report.heading('hello <script>', 1)
    report.paragraph('<img onerror="alert(1)">')
    report.table(pd.DataFrame({'note': ['<script>'], 'value': [2]}))
    report.save()
    text = (tmp_path / 'report.html').read_text()
    assert '<script>' not in text
    assert '&lt;script&gt;' in text
    assert '<html lang="vi">' in text


def test_saved_metric_reconciliation_rejects_wrong_counts():
    overall=pd.DataFrame([{'model':'REF','horizon':7,'variant':POLICY,**counts([0,1],[0,1])}])
    metrics=pd.DataFrame([{'model':'REF','horizon':'stroke_7d','variant':POLICY,'fold':f,
                          'TP':1,'TN':1,'FP':0,'FN':0} for f in range(1,6)])
    with pytest.raises(ValueError,match='confusion differs'):
        validate_tables({'overall_pooled':overall},metrics)


def test_actual_adapter_dimension_is_structured64_not_haced256():
    from src.haced.model import HACEDModel
    model=HACEDModel(num_icd_codes=2,num_lab_items=15,demo_input_dim=8,
                     num_classes=3,horizon_days=[7,30,90],embed_dim=64,hidden_dim=256,
                     use_notes=False,use_rationale=False,m1_feature_dim=91)
    assert tuple(model.m1_projection.weight.shape)==(64,91)
    assert model.m1_projection.weight.numel()==5824
    assert model.m1_projection.bias is None
