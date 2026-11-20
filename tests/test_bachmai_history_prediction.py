from pathlib import Path

import numpy as np
import pytest
import torch

from src.bachmai_longitudinal.models import SequenceModel
from tools.run_bachmai_history_prediction import (
    arrays,
    baseline,
    token_chunks,
    visit_text,
)


def test_visit_projection_uses_past_clinical_values_not_identifiers():
    visit = {
        "demographics": {
            "age_at_encounter_years": 65,
            "recorded_sex": "female",
            "as_of_time": "SECRET",
        },
        "diagnoses": {
            "records": [
                {"codes": ["I63"], "display_text": "Stroke", "record_id": "SECRET"}
            ]
        },
        "clinical_notes": {
            "records": [{"text": "Previous note", "evidence_ids": ["SECRET"]}]
        },
    }
    text = visit_text(visit)
    assert "I63" in text and "Previous note" in text and "SECRET" not in text


@pytest.mark.parametrize("kind", ["gru", "lstm", "retain", "hitanet"])
def test_padded_visits_do_not_change_prediction(kind):
    torch.manual_seed(3)
    m = SequenceModel(kind, 9, 16, 5).eval()
    x = torch.randn(2, 5, 9)
    lengths = torch.tensor([2, 4])
    gaps = torch.tensor([[10.0, 3.0, 0, 0, 0], [20.0, 10.0, 4.0, 1.0, 0.0]])
    changed = x.clone()
    changed[0, 2:] = 500
    changed[1, 4:] = -500
    with torch.inference_mode():
        a = m(x, lengths, gaps)
        b = m(changed, lengths, gaps)
    assert a.shape == (2,) and torch.allclose(a, b, atol=1e-5)


def test_baselines_respect_visit_order_and_time():
    x, t, n = arrays([[0, 1], [2]], [[20.0, 5.0], [2.0]], np.eye(3, dtype=np.float32))
    last = baseline(x, t, n, "last_visit_lr")
    assert np.allclose(last[0, :3], [0, 1, 0])
    assert np.isclose(last[0, -2], np.log1p(5))


def test_chunking_preserves_every_token_and_caps_each_chunk():
    tokens = list(range(1100))
    chunks = token_chunks(tokens, 254)
    assert [token for chunk in chunks for token in chunk] == tokens
    assert max(map(len, chunks)) == 254
    assert token_chunks([], 254) == [[]]


def test_history_only_features_ignore_index_time(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from run_bachmai_history_no_gap import features
    from run_bachmai_history_sequences_no_gap import historical_gaps

    gaps = [[50.0, 20.0, 3.0], [8.0]]
    shifted = [[g + 100 for g in row] for row in gaps]
    past = historical_gaps(gaps)
    assert past == historical_gaps(shifted) == [[47.0, 17.0, 0.0], [0.0]]
    vectors = np.eye(4, dtype=np.float32)
    x, t, lens = arrays([[0, 1, 2], [3]], gaps, vectors)
    x_shifted, t_shifted, lens_shifted = arrays([[0, 1, 2], [3]], shifted, vectors)
    assert not np.array_equal(t, t_shifted)
    for model in ("no_index_gap_last_lr", "no_index_gap_last_mean_lr"):
        assert np.array_equal(
            features(x, lens, model), features(x_shifted, lens_shifted, model)
        )
