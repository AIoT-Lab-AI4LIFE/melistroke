from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import torch

from src.bachmai_internal.data import (
    DESCRIPTIONS,
    STATUS_NAMES,
    STATUS_VALUES,
    FoldFeatures,
    status_description,
)
from src.bachmai_internal.models import HACEDInternal, VisitFusion, build_model
from src.bachmai_internal.native import prepare_native
from src.bachmai_internal.original import ORIGINAL_BINARY
from src.bachmai_internal.training import minibatch
from src.haced.model import HACEDModel


@pytest.fixture
def fixture():
    rng = np.random.default_rng(4)
    n = 8
    note_dim = 16
    visits = [
        {
            "codes": ["I63" if i % 2 else "I10"],
            "numbers": {"age_at_encounter_years": 40 + i, "systolic_bp": 110 + 2 * i},
            "sex": "male" if i % 2 else "female",
            "states": {"smoking": ["Use documented"]},
            "descriptions": {"I63": "Nhồi máu não", "I10": "Tăng huyết áp"},
            "text": "history",
        }
        for i in range(n)
    ]
    descriptions = sorted(
        set(
            DESCRIPTIONS
            + [
                "Giới tính nam",
                "Giới tính nữ",
                "Giới tính không rõ",
                "Nhồi máu não",
                "Tăng huyết áp",
            ]
            + [status_description(a, b) for a in STATUS_NAMES for b in STATUS_VALUES]
        )
    )
    data = {
        "visits": visits,
        "sequences": [[0, 1, 2], [3], [4, 5], [6, 7]],
        "times": [[0.0, 3.0, 10.0], [0.0], [0.0, 8.0], [0.0, 4.0]],
        "sample_ids": np.array(["s1", "s2", "s3", "s4"]),
        "y": np.array([0, 1, 0, 1]),
        "groups": np.array(["p1", "p2", "p3", "p4"]),
    }
    mask = np.array([[1, 1, 0]] * n, dtype=bool)
    cache = {
        "chunks": rng.normal(size=(n, 3, note_dim)).astype("float32"),
        "mask": mask,
        "mass": mask.astype("float32") * 254,
        "semantics": rng.normal(size=(len(descriptions), note_dim)).astype("float32"),
    }
    cfg = {"max_codes": 24, "note_dim": note_dim, "dropout": 0.0}
    meta = {"description_texts": descriptions}
    return data, cache, meta, cfg


def test_training_only_unique_encounter_preprocessing(fixture):
    data, cache, meta, cfg = fixture
    a = FoldFeatures(data, cache, meta, [0, 1], cfg)
    changed = deepcopy(data)
    changed["visits"][7]["numbers"]["age_at_encounter_years"] = 5000
    changed["visits"][7]["codes"] = ["I99"]
    b = FoldFeatures(changed, cache, meta, [0, 1], cfg)
    assert a.train_visits == [0, 1, 2, 3]
    assert (
        a.codes == b.codes
        and np.array_equal(a.mean, b.mean)
        and np.array_equal(a.std, b.std)
    )


@pytest.mark.parametrize("mode", ["structured", "multimodal"])
@pytest.mark.parametrize("horizons", [(0,), (30, 90)])
def test_original_adapter_matches_legacy_readout(fixture, mode, horizons, monkeypatch):
    from src.bachmai_task3.experiment_training import model_for

    data, cache, meta, cfg = fixture
    cfg = {**cfg, "original_history_slots": 3}
    features = FoldFeatures(data, cache, meta, [0, 1], cfg)
    if len(horizons) == 1:
        adapter = build_model(ORIGINAL_BINARY, features, cfg, 32, mode=mode).eval()
    else:
        task_cfg = {**cfg, "horizons_days": horizons, "mode": mode}
        adapter = model_for("haced", features, task_cfg, 32).eval()
    original = HACEDModel(
        num_icd_codes=features.code_dim,
        num_lab_items=features.num_dim,
        demo_input_dim=0,
        num_classes=len(horizons),
        horizon_days=list(horizons),
        hidden_dim=32,
        max_visits=3,
        use_notes=False,
        hist_feature_dim=0,
        use_historical_stream=False,
        note_contrastive_weight=0,
        temporal_age_weight=0,
        historical_cf_weight=0,
        pair_ranking_weight=0,
        gate_prior_weight=0,
        decorrelation_weight=0,
        smoothness_weight=0,
    )
    original.struct_enc.load_state_dict(adapter.struct_enc.state_dict())
    original.evidence.load_state_dict(adapter.evidence.state_dict())
    original.visit_struct_proj.load_state_dict(adapter.visit_proj.state_dict())
    original.bce_head[0].load_state_dict(adapter.head_hidden[0].state_dict())
    original.bce_head[3].load_state_dict(adapter.head.state_dict())
    with torch.no_grad():
        original.target_embedding.weight.copy_(adapter.target_query)

    batch = features.batch([0, 1, 2, 3], mode)
    last_times = torch.tensor([[10.0], [0.0], [8.0], [4.0]])
    intervals = (last_times - batch["times"]).masked_fill(~batch["mask"], 0)
    legacy_batch = {
        "icd_seq": batch["values"][..., : features.code_dim],
        "lab_seq": batch["values"][..., features.code_dim :],
        "lab_mask": batch["observed"][..., features.code_dim :],
        "time_intervals": intervals.unsqueeze(-1),
        "visit_mask": batch["mask"],
        "demo": torch.empty((4, 0)),
        "has_any_note": batch["chunk_mask"].any((1, 2)),
    }
    if mode == "multimodal":
        original.use_notes = True
        original.note_attn_pool = deepcopy(adapter.note_pool)
        original.note_proj = deepcopy(adapter.note_proj)
        legacy_batch["note_mask"] = batch["chunk_mask"].unsqueeze(-1)
        legacy_batch["note_ids"] = torch.zeros_like(
            legacy_batch["note_mask"], dtype=torch.long
        )
        monkeypatch.setattr(original, "_encode_visit_notes", lambda *_: batch["chunks"])
    original.eval()
    with torch.no_grad():
        actual = adapter(batch)
        expected = original(legacy_batch)
    assert torch.allclose(actual["logits"], expected["logits"].squeeze(-1), atol=1e-6)
    assert torch.allclose(
        actual["gate"], expected["stream_gate"][..., 0].squeeze(-1), atol=1e-6
    )
    assert expected["aux_loss_terms"] == {}
    assert (
        expected["z_acute"][1].norm() > 0
    )  # Original residual includes the first visit.


def test_original_binary_ignores_padding_and_target_fields(fixture):
    data, cache, meta, cfg = fixture
    cfg = {**cfg, "original_history_slots": 3}
    features = FoldFeatures(data, cache, meta, [0, 1], cfg)
    model = build_model(ORIGINAL_BINARY, features, cfg, 32, mode="multimodal").eval()
    alone = features.batch([1], "multimodal")
    mixed = features.batch([0, 1], "multimodal")
    with torch.no_grad():
        clean = model(mixed)["logits"][1]
        mixed["values"][1, 1:] = 100
        mixed["times"][1, 1:] = 900
        mixed["chunks"][1, 1:] = -100
        mixed["chunk_mask"][1, 1:] = True
        mixed["index_time"] = torch.tensor([120, 10000])
        mixed["targets"] = torch.tensor([1, 0])
        mixed["hard_negative"] = torch.tensor([0, 1])
        assert torch.allclose(model(mixed)["logits"][1], clean, atol=1e-6)
        assert torch.allclose(model(alone)["logits"][0], clean, atol=1e-6)


def test_original_binary_masks_note_projection_bias_and_rejects_truncation(fixture):
    data, cache, meta, cfg = fixture
    cfg = {**cfg, "original_history_slots": 3}
    features = FoldFeatures(data, cache, meta, [0, 1], cfg)
    multimodal = build_model(
        ORIGINAL_BINARY, features, cfg, 32, mode="multimodal"
    ).eval()
    structured = build_model(
        ORIGINAL_BINARY, features, cfg, 32, mode="structured"
    ).eval()
    structured.load_state_dict(
        {key: multimodal.state_dict()[key] for key in structured.state_dict()}
    )
    batch = features.batch([0, 1], "multimodal")
    batch["chunk_mask"].zero_()
    with torch.no_grad():
        multimodal.note_proj[0].bias.fill_(9)
        assert torch.equal(multimodal(batch)["logits"], structured(batch)["logits"])
    with pytest.raises(ValueError, match="truncate input"):
        build_model(
            ORIGINAL_BINARY,
            features,
            {**cfg, "original_history_slots": 2},
            32,
            mode="structured",
        )


def test_prefix_invariance_and_first_visit_mask(fixture):
    data, cache, meta, cfg = fixture
    f = FoldFeatures(data, cache, meta, [0, 1], cfg)
    b = f.batch([0, 1])
    m = HACEDInternal(f.visit_struct.shape[1], cfg["note_dim"], 16, 0).eval()
    a = m.prefix_states(b)
    changed = {k: v.clone() for k, v in b.items()}
    changed["struct"][:, 2] += 200
    changed["chunks"][:, 2] -= 900
    changed["times"][:, 2] += 500
    c = m.prefix_states(changed)
    for x, y in zip(a, c, strict=True):
        assert torch.allclose(x[:, :2], y[:, :2], atol=1e-6)
    out = m(b)
    assert out["gate"][1] == 1 and not out["innovation_available"][1]
    single = {k: v[1:2].clone() for k, v in b.items()}
    before = m(single)["logits"]
    single["anchor"] *= 900
    assert torch.allclose(before, m(single)["logits"])


def test_no_note_path_is_exact(fixture):
    data, cache, meta, cfg = fixture
    f = FoldFeatures(data, cache, meta, [0, 1], cfg)
    b = f.batch([0, 1], "structured")
    m = VisitFusion(f.visit_struct.shape[1], cfg["note_dim"], 16, 0).eval()
    a = m(b)
    b["chunks"] += 500
    assert torch.equal(a, m(b))


def test_reference_predictor_receives_only_prediction_loss_gradient(fixture):
    data, cache, meta, cfg = fixture
    f = FoldFeatures(data, cache, meta, [0, 1], cfg)
    b = f.batch([0, 1])
    m = HACEDInternal(f.visit_struct.shape[1], cfg["note_dim"], 16, 0)
    o = m(b)
    o["logits"].sum().backward()
    assert all(p.grad is None for p in m.expected.parameters())
    m.zero_grad()
    m(b)["prediction_loss"].backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in m.expected.parameters()
    )


@pytest.mark.parametrize(
    "name",
    [
        "haced-internal",
        "shared-backbone",
        "haced-state-only",
        "haced-dual",
        "haced-recent",
        "haced-ordinary-residual",
        "haced-fixed-gate",
        "haced-bypass",
        "haced-no-prediction",
        "gru",
        "lstm",
        "retain",
        "hitanet",
        "tft",
        "carer",
        "ode_gat",
        "gt_behrt",
        "kedgn",
        "ethos",
        "adacare",
    ],
)
def test_all_adapters_forward_backward_and_padding(fixture, name):
    torch.set_num_threads(1)
    torch.manual_seed(8)
    data, cache, meta, cfg = fixture
    f = prepare_native(FoldFeatures(data, cache, meta, [0, 1], cfg), name)
    b = minibatch(f, np.array([0, 1, 2, 3]), "multimodal", "cpu")
    model = build_model(name, f, cfg, 16).eval()
    output = model(b)
    assert output["logits"].shape == (4,) and torch.isfinite(output["logits"]).all()
    altered = {k: v.clone() for k, v in b.items()}
    for k in ["struct", "chunks", "anchor", "note_mean", "values"]:
        altered[k][1, 1:] = 500
    after = model(altered)
    assert torch.allclose(output["logits"], after["logits"], atol=1e-5), name
    (output["logits"].mean() + 0.1 * output["prediction_loss"]).backward()
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_ethos_prefix_is_label_free_and_not_truncated(fixture):
    data, cache, meta, cfg = fixture
    a = prepare_native(FoldFeatures(data, cache, meta, [0, 1], cfg), "ethos")
    changed = deepcopy(data)
    changed["y"] = 1 - data["y"]
    b = prepare_native(FoldFeatures(changed, cache, meta, [0, 1], cfg), "ethos")
    assert (
        torch.equal(a.base["prefix_ids"], b.base["prefix_ids"])
        and a.native_info["truncated"] == 0
    )


def test_overlapping_encounters_do_not_create_innovation(fixture):
    data, cache, meta, cfg = fixture
    data["innovation_masks"] = [
        [False, False, False],
        [False],
        [False, True],
        [False, True],
    ]
    f = FoldFeatures(data, cache, meta, [0, 1], cfg)
    b = f.batch([0])
    m = HACEDInternal(f.visit_struct.shape[1], cfg["note_dim"], 16, 0).eval()
    o = m(b)
    assert o["gate"].item() == 1 and o["prediction_loss"].item() == 0
    assert torch.equal(o["innovation"], torch.zeros_like(o["innovation"]))


def test_legacy_haced_five_horizon_roundtrip_is_unchanged():
    from src.haced.model import HACEDModel

    options = {
        "num_icd_codes": 5,
        "num_lab_items": 2,
        "demo_input_dim": 3,
        "num_classes": 5,
        "embed_dim": 8,
        "hidden_dim": 16,
        "dropout": 0.0,
        "use_notes": False,
        "max_visits": 4,
        "time_attn_dim": 8,
        "transformer_heads": 2,
        "note_contrastive_weight": 0.0,
        "temporal_age_weight": 0.0,
        "historical_cf_weight": 0.0,
        "pair_ranking_weight": 0.0,
        "gate_prior_weight": 0.0,
        "decorrelation_weight": 0.0,
        "smoothness_weight": 0.0,
        "use_historical_stream": False,
    }
    model = HACEDModel(**options).eval()
    clone = HACEDModel(**options).eval()
    clone.load_state_dict(model.state_dict(), strict=True)
    b = {
        "icd_seq": torch.rand(2, 3, 5),
        "lab_seq": torch.rand(2, 3, 2),
        "lab_mask": torch.ones(2, 3, 2),
        "time_intervals": torch.tensor([[[5.0], [3.0], [0.0]], [[4.0], [0.0], [0.0]]]),
        "visit_mask": torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool),
        "demo": torch.rand(2, 3),
        "target_like_features": torch.zeros(2, 3, 6),
        "hard_negative": torch.zeros(2),
        "has_any_note": torch.zeros(2),
    }
    with torch.no_grad():
        a = model(b)["logits"]
        c = clone(b)["logits"]
    assert a.shape == (2, 5) and torch.equal(a, c)


@pytest.mark.parametrize(
    "name", ["shared-backbone", "haced-dual", "haced-recent", "haced-ordinary-residual"]
)
def test_decisive_controls_match_trainable_capacity(fixture, name):
    data, cache, meta, cfg = fixture
    f = FoldFeatures(data, cache, meta, [0, 1], cfg)
    reference = build_model("haced-internal", f, cfg, 32)
    control = build_model(name, f, cfg, 32)
    count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert abs(count(control) - count(reference)) / count(reference) < 0.04


@pytest.mark.parametrize("name", ["ode_gat", "gt_behrt", "kedgn", "ethos"])
def test_native_adapter_has_no_extra_structural_path_when_notes_absent(fixture, name):
    data, cache, meta, cfg = fixture
    f = prepare_native(FoldFeatures(data, cache, meta, [0, 1], cfg), name)
    b = minibatch(f, np.array([0, 1, 2, 3]), "structured", "cpu")
    m = build_model(name, f, cfg, 16).eval()
    with torch.no_grad():
        output = m(b)["logits"]
        if name == "ode_gat":
            native = m.core(
                b["struct"], b["lengths"], times=b["times"], last_only=True
            )[0].squeeze(-1)
        elif name == "gt_behrt":
            native = m.core(
                **{
                    k: b[k]
                    for k in [
                        "node_ids",
                        "node_type_ids",
                        "node_mask",
                        "visit_mask",
                        "age_ids",
                        "time_ids",
                        "type_ids",
                        "pos_ids",
                    ]
                }
            )["logits"].squeeze(-1)
        elif name == "kedgn":
            native = m.core(b["kv"], b["km"], b["lengths"], b["ka"], b["kt"]).squeeze(
                -1
            )
        else:
            native = m.core.multihorizon_head(
                m.core.get_prefix_representation(b["prefix_ids"], b["prefix_mask"])
            ).squeeze(-1)
    assert torch.allclose(output, native, atol=1e-5, rtol=1e-5)


def test_lazy_segment_loading_preserves_all_valid_segments(fixture):
    data, cache, meta, cfg = fixture
    f = FoldFeatures(data, cache, meta, [0, 1], cfg)
    assert "chunks" not in f.base
    b = f.batch([1, 2])
    assert b["struct"].shape[1] == 2 and b["chunks"].shape[1] == 2
    for i, sample in enumerate([1, 2]):
        for t, e in enumerate(data["sequences"][sample]):
            n = int(cache["mask"][e].sum())
            assert torch.equal(
                b["chunks"][i, t, :n], torch.from_numpy(cache["chunks"][e, :n])
            )
            assert b["chunk_mask"][i, t].sum() == n
    assert not b["chunk_mask"][0, 1].any()


def test_packed_gt_memory_path_matches_native_gradients(fixture):
    data, cache, meta, cfg = fixture
    f = prepare_native(FoldFeatures(data, cache, meta, [0, 1], cfg), "gt_behrt")
    b = minibatch(f, np.array([0, 1, 2, 3]), "structured", "cpu")
    m = build_model("gt_behrt", f, cfg, 16).train()
    m(b)["logits"].sum().backward()
    before = {
        k: p.grad.detach().clone()
        for k, p in m.core.named_parameters()
        if p.grad is not None
    }
    m.zero_grad(set_to_none=True)
    m.core(
        **{
            k: b[k]
            for k in [
                "node_ids",
                "node_type_ids",
                "node_mask",
                "visit_mask",
                "age_ids",
                "time_ids",
                "type_ids",
                "pos_ids",
            ]
        }
    )["logits"].sum().backward()
    for k, p in m.core.named_parameters():
        if k in before:
            assert p.grad is not None and torch.allclose(
                before[k], p.grad, atol=2e-5, rtol=2e-4
            ), k


def test_audit_carry_forward_uses_observed_prefix_and_training_fallback():
    from src.bachmai_internal.audit import last_observed_reference

    anchors = torch.tensor([[1.0, 0.0, 8.0], [0.0, 5.0, 0.0]])
    observed = torch.tensor([[True, False, False], [False, True, False]])
    fallback = torch.tensor([9.0, 9.0, 3.0])
    reference = last_observed_reference(anchors, observed, fallback)
    assert torch.equal(reference, torch.tensor([1.0, 5.0, 3.0]))
    anchors[0, 2] = -900  # Unobserved content cannot become a carried value.
    assert torch.equal(last_observed_reference(anchors, observed, fallback), reference)


def test_audit_rejects_incomplete_nonfinite_or_incorrect_best_epoch():
    from src.bachmai_internal.audit import check_training_trace

    trace = [
        {"epoch": 1, "train_loss": 0.2, "validation_ap": 0.4},
        {"epoch": 2, "train_loss": 0.1, "validation_ap": 0.3},
    ]
    check_training_trace({"history": trace, "epoch": 1}, 2, tune=True)
    check_training_trace({"history": trace, "epoch": 2}, 2, tune=False)
    with pytest.raises(ValueError, match="checkpoint epoch"):
        check_training_trace({"history": trace, "epoch": 2}, 2, tune=True)
    with pytest.raises(ValueError, match="Incomplete"):
        check_training_trace({"history": trace[:1], "epoch": 1}, 2, tune=True)
    bad = [dict(r) for r in trace]
    bad[0]["train_loss"] = float("nan")
    with pytest.raises(ValueError, match="loss"):
        check_training_trace({"history": bad, "epoch": 1}, 2, tune=True)


def test_monotone_calibration_boundary_restores_natural_prevalence():
    from scipy.special import expit

    from src.bachmai_internal.training import calibrate

    y = np.array([0] * 90 + [1] * 10)
    # Perfectly reversed rankings with a shifted score origin expose an
    # intercept that cannot be retained after clamping a negative slope.
    scores = -3.0 - 5.0 * y
    cal = calibrate(scores, y)
    assert cal["slope"] == 0
    assert np.isclose(expit(cal["intercept"]), 0.1)
    assert np.isclose(cal["threshold"], 0.1)
    positive = calibrate(-3.0 + 5.0 * y, y)
    assert positive["slope"] > 0


def test_report_preserves_flat_calibration_decisions_from_float32_logits():
    from src.bachmai_internal.report import calibrated_probabilities
    from src.bachmai_internal.training import calibrate

    y = np.array([0] * 1699 + [1] * 91)
    cal = calibrate(-3.0 - 5.0 * y, y)
    probability, ensemble = calibrated_probabilities(
        np.full((3, 17), -4.0, dtype=np.float32), cal
    )
    assert probability.dtype == np.float64
    assert np.all(ensemble >= cal["threshold"])
    assert np.array_equal(ensemble, probability[0])
