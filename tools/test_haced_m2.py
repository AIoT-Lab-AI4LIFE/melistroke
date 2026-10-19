"""M2 regression tests: no pretrained downloads or clinical-performance claims."""
from copy import deepcopy
import logging

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from src.haced.calibration import apply_platt, fit_positive_platt, monotone_probabilities
from src.haced.m2 import (ControlledFusion, GuardedAPSelector, accumulation_batches,
                          context_pair_loss, history_context, null_logits, proper_nll)
from src.haced.sampling import ContextHorizonPairBatchSampler
from tools.evaluate_multihorizon_checkpoint import _load_config


def test_nll_uses_logits_and_masks_not_rounded_probability():
    z = np.array([[1000., -1000., 10000.], [-1000., 1000., -10000.]])
    y = np.array([[0., 1., 0.], [0., 1., 1.]])
    m = np.array([[1., 1., 0.], [1., 1., 0.]])
    assert proper_nll(z, y, m) == pytest.approx(500.)
    assert np.isfinite(null_logits(y, m)).all()


def test_guarded_checkpoint_selection_fallback_and_resume():
    s = GuardedAPSelector(.6)
    assert s.consider(.9, 5.)  # fallback
    assert not s.consider(.99, 7.)
    assert s.consider(.8, .7)  # better proper loss, not better AP
    assert s.consider(.5, .59) and s.qualified
    assert not s.consider(.99, .61)  # AP cannot bypass guard
    clone = GuardedAPSelector(.6); clone.load_state_dict(s.state_dict())
    assert clone.consider(.55, .58)
    assert not clone.consider(float("nan"), .2)
    with pytest.raises(ValueError):
        GuardedAPSelector(.7).load_state_dict(s.state_dict())


def test_accumulation_matches_large_batch_including_partial_window():
    torch.manual_seed(0)
    x = torch.randn(5, 2); y = torch.randint(0, 2, (5, 2)).float()
    masks = torch.tensor([[1, 0], [1, 1], [1, 1], [1, 0], [1, 1]]).float()
    a = torch.nn.Linear(2, 2); b = deepcopy(a)
    oa, ob = torch.optim.SGD(a.parameters(), .1), torch.optim.SGD(b.parameters(), .1)
    loader = [{"x": x[i:i+1], "targets": y[i:i+1], "target_masks": masks[i:i+1]} for i in range(5)]
    for batch, weight, start, end in accumulation_batches(loader, 3):
        if start: oa.zero_grad()
        loss = (F.binary_cross_entropy_with_logits(a(batch["x"]), batch["targets"], reduction="none")
                * batch["target_masks"]).sum() / batch["target_masks"].sum()
        (weight * loss).backward()
        if end: oa.step()
    for sl in (slice(0,3), slice(3,5)):
        ob.zero_grad()
        loss = (F.binary_cross_entropy_with_logits(b(x[sl]), y[sl], reduction="none") * masks[sl]).sum() / masks[sl].sum()
        loss.backward(); ob.step()
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p, q)


def test_horizon_negative_can_be_positive_later_and_pair_has_gradient():
    y = np.array([[1, 1], [0, 1], [0, 0], [1, 1]])
    mask = np.array([[1, 1], [1, 1], [0, 0], [1, 1]])
    sampler = ContextHorizonPairBatchSampler(y, mask, [2, 2, 0, 2], [1, 2, 3, 1], 2, [0], seed=1)
    batches = list(sampler)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(4))
    pair = next(b for b in batches if 1 in b and len(b) == 2 and any(y[i,0] for i in b))
    z = torch.zeros((2, 2), requires_grad=True)
    loss = context_pair_loss(z, torch.tensor(y[pair]), torch.tensor(mask[pair]),
                             torch.tensor([2, 2]), [str(i) for i in pair], [0])
    loss.backward()
    assert loss > 0 and z.grad.abs().sum() > 0
    assert not z.grad[:, 1].any()
    assert context_pair_loss(z, torch.tensor(y[pair]), torch.tensor(mask[pair]),
                             torch.tensor([2, 2]), ["same", "same"], [0]) == 0


def test_pair_sampler_repeatability_exposure_context_and_masks():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=(101, 3)); m = rng.integers(0, 2, size=y.shape)
    ctx = rng.integers(0, 4, size=len(y)); pid = np.arange(len(y)) // 2
    s = ContextHorizonPairBatchSampler(y, m, ctx, pid, 2, [0,1,2])
    a = list(s); assert a == list(s)
    assert sorted(i for b in a for i in b) == list(range(101))
    assert s.stats["pairs"] > 0
    s.set_epoch(1); assert list(s) != a


def test_context_only_historical_no_outcome_or_index_visit():
    from tools.test_haced_m1 import record
    r = record(); a = history_context(r, 4)
    r.update(labels={"stroke_7d": 0}, index_visit={"acute_stroke_admission": False})
    assert history_context(r, 4) == a == 2


def test_controlled_fusion_missing_modality_dropout_and_aux_gradients():
    torch.manual_seed(3)
    f = ControlledFusion(8, 3, .15)
    s, t = torch.randn(3, 2, 8), torch.randn(3, 2, 8)
    visits = torch.tensor([[1, 0], [1,1], [1,0]], dtype=torch.bool)
    present = torch.tensor([[0,0], [1,1], [1,0]], dtype=torch.bool)
    f.eval()
    fused, gate, a, b, available = f(s, t, present, visits)
    assert not gate[0].any() and not fused[~visits].any()
    torch.testing.assert_close(f(s, t, present, visits)[0], fused)
    loss = fused.square().mean() + f.auxiliary_loss(a, b, available, visits, torch.ones(3,3), torch.ones(3,3))
    loss.backward()
    for module in (f.gate, f.struct_head, f.text_head):
        assert module.weight.grad is not None and module.weight.grad.abs().sum() > 0
    f.train(); f.note_dropout = 1.
    _, gate, *_ = f(s, t, present, visits)
    assert not gate.any()


def test_positive_platt_preserves_order_and_pav_is_label_free():
    z = np.linspace(-20, 20, 200)
    y = (np.arange(200) % 3 == 0).astype(int)
    params = fit_positive_platt(z, y)
    p = apply_platt(z, params)
    assert params["a"] > 0 and (np.diff(p) > 0).all()
    assert fit_positive_platt(z, np.ones(len(z)))["status"] == "identity_single_class"
    raw = np.array([[.8,.2,.5], [.1,.3,.8]])
    projected = monotone_probabilities(raw)
    np.testing.assert_allclose(projected, [[.5,.5,.5], [.1,.3,.8]])
    np.testing.assert_array_equal(monotone_probabilities(projected), projected)


def test_calibration_protocol_patient_disjoint_and_test_not_used_to_fit():
    from tools.calibrate_internal_haced import score_fold
    def frame(start):
        return pd.DataFrame({"idx": np.arange(start,start+8), "patient_id": np.arange(start,start+8),
            "y_true_stroke_7d": [0,0,1,0,1,1,0,1], "mask_stroke_7d": 1,
            "prob_stroke_7d": np.linspace(.1,.8,8), "logit_stroke_7d": np.linspace(-5,5,8)})
    val, test = frame(0), frame(10)
    _, a, ta, _ = score_fold(val, test, ["stroke_7d"])
    test["y_true_stroke_7d"] = 1 - test["y_true_stroke_7d"]
    _, b, tb, _ = score_fold(val, test, ["stroke_7d"])
    assert a == b and ta == tb
    with pytest.raises(ValueError, match="leakage"):
        score_fold(val, val, ["stroke_7d"])


def test_full_model_no_outcome_leakage_and_missing_notes(monkeypatch):
    from transformers import RobertaConfig, RobertaModel
    from src.haced.model import HACEDModel
    from tools.test_haced_m1 import dataset, batch
    tiny = RobertaConfig(vocab_size=64, hidden_size=16, num_hidden_layers=2,
                         num_attention_heads=2, intermediate_size=32)
    monkeypatch.setattr("transformers.AutoModel.from_pretrained", lambda *a, **k: RobertaModel(tiny))
    m = HACEDModel(1, 1, 8, 3, embed_dim=8, hidden_dim=8, dropout=0., use_notes=True,
        horizon_days=[7,30,90], transformer_heads=2, max_visits=4, m1_feature_dim=7,
        fusion_mode="controlled", modality_aux_weight=.1, pair_ranking_mode="context_logit",
        note_encoder_trainable_layers=1).eval()
    data = batch(dataset(mode="time")[0])
    data["note_ids"] = torch.zeros((1,4,1,8), dtype=torch.long)
    data["note_mask"] = torch.zeros_like(data["note_ids"])
    data["pair_context"], data["pair_patient_id"] = torch.tensor([2]), ["1"]
    with torch.no_grad():
        a = m(data)
        data["targets"] = 1 - data["targets"]
        data["target_masks"] *= 0
        data["hard_negative"] = 1 - data["hard_negative"]
        data["pair_context"] = torch.tensor([0])
        b = m(data)
        for k in ("targets", "target_masks", "pair_context", "pair_patient_id"):
            data.pop(k)
        c = m(data)
    assert not a["text_fusion_gate"].any()
    torch.testing.assert_close(a["probabilities"], b["probabilities"], rtol=0, atol=0)
    torch.testing.assert_close(a["probabilities"], c["probabilities"], rtol=0, atol=0)


@pytest.mark.parametrize("experiment", ["m2_stable", "m2_fusion", "m2_pair", "m2_simple"])
def test_configs_and_five_fold_training_resume_reload(tmp_path, monkeypatch, experiment):
    import yaml
    import run_haced
    from transformers import RobertaConfig, RobertaModel
    from tools.test_haced_vietnamese_notes import TinyTokenizer
    from tools.evaluate_multihorizon_checkpoint import evaluate_haced_fold
    tiny = RobertaConfig(vocab_size=64, hidden_size=16, num_hidden_layers=2,
                         num_attention_heads=2, intermediate_size=32, max_position_embeddings=130)
    monkeypatch.setattr("transformers.AutoModel.from_pretrained", lambda *a, **k: RobertaModel(tiny))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: TinyTokenizer())
    cfg = yaml.safe_load(open("configs/haced_stroke_internal_admission.yaml"))
    exp = cfg["experiments"][experiment]
    exp["model"].update(hidden_dim=8, icd_embed_dim=8, transformer_heads=2)
    exp["training"].update(num_workers=0, persistent_workers=False, max_note_tokens=64,
                           max_note_chunks=1, encoder_warmup_epochs=1, epochs=2, device="cpu")
    cfg["paths"]["root_output_dir"] = str(tmp_path)
    cfg["data"]["max_visits"] = 3
    path = tmp_path / "config.yaml"; path.write_text(yaml.safe_dump(cfg))
    run_haced.main(str(path), experiment=experiment, cv_profile="five_fold", max_samples=96)
    resolved, name = _load_config(str(path), experiment, None, None, "five_fold")
    resolved["data"]["max_samples"] = 96
    folder = tmp_path / f"{name}_smoke"
    oof = pd.read_csv(folder / "oof_predictions.csv")
    assert len(oof) == 96 and not oof.idx.duplicated().any()
    assert all(f"logit_stroke_{h}d" in oof for h in [7,30,90,180,365])
    checkpoint = folder / "models/haced_fold_1_best.pth"
    best = torch.load(checkpoint, weights_only=False)
    assert best["m2_protocol"]["version"] == "haced_m2_v1"
    history = pd.read_csv(folder / "results/history_fold_1.csv")
    assert history.encoder_frozen.tolist() == [True, False]
    assert np.isfinite(history.macro_NLL).all()
    evaluate_haced_fold(config=resolved, exp_name=name, fold_id=1, checkpoint_path=checkpoint,
        output_dir=tmp_path / "reload", logger=logging.getLogger("test"), save_val_from_checkpoint=False)
    before = pd.read_csv(folder / "predictions/preds_fold_1.csv")
    after = pd.read_csv(tmp_path / "reload/predictions/preds_fold_1.csv")
    np.testing.assert_array_equal(before.filter(regex="^prob_").to_numpy(), after.filter(regex="^prob_").to_numpy())
    run_haced.main(str(path), experiment=experiment, cv_profile="five_fold", max_samples=96, start_fold=1, end_fold=1, resume=True)
    last = torch.load(folder / "models/haced_fold_1_last.pth", weights_only=False)
    assert last["epoch"] == 1 and len(last["history"]) == 2


def test_interrupted_m2_resume_matches_uninterrupted_and_rejects_protocol_change(tmp_path, monkeypatch):
    import yaml
    import run_haced
    from src.haced.benchmark import HACEDTrainer
    from transformers import RobertaConfig, RobertaModel
    from tools.test_haced_vietnamese_notes import TinyTokenizer
    tiny = RobertaConfig(vocab_size=64, hidden_size=16, num_hidden_layers=2,
                         num_attention_heads=2, intermediate_size=32, max_position_embeddings=130)
    monkeypatch.setattr("transformers.AutoModel.from_pretrained", lambda *a, **k: RobertaModel(tiny))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: TinyTokenizer())
    cfg = yaml.safe_load(open("configs/haced_stroke_internal_admission.yaml"))
    exp = cfg["experiments"]["m2_pair"]
    exp["model"].update(hidden_dim=8, icd_embed_dim=8, transformer_heads=2)
    exp["training"].update(num_workers=0, persistent_workers=False, max_note_tokens=64,
        max_note_chunks=1, encoder_warmup_epochs=1, epochs=2, device="cpu")
    cfg["data"]["max_visits"] = 3
    path = tmp_path / "config.yaml"
    def run(root, resume=False):
        cfg["paths"]["root_output_dir"] = str(tmp_path / root)
        path.write_text(yaml.safe_dump(cfg))
        run_haced.main(str(path), experiment="m2_pair", cv_profile="five_fold", max_samples=96,
                       start_fold=1, end_fold=1, resume=resume)
    run("full")
    original = HACEDTrainer._save_last_checkpoint
    def interrupt(self, epoch, metrics, patience):
        original(self, epoch, metrics, patience)
        raise InterruptedError("simulated interruption after saved epoch")
    with monkeypatch.context() as local:
        local.setattr(HACEDTrainer, "_save_last_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            run("resumed")
    run("resumed", resume=True)
    relative = "HACED_Internal_Admission_PhoBERT_M2_PAIR_5Fold_smoke/models/haced_fold_1_last.pth"
    a, b = [torch.load(tmp_path / root / relative, weights_only=False) for root in ("full", "resumed")]
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    assert a["history"] == b["history"]
    exp["training"]["gradient_accumulation_steps"] = 3
    with pytest.raises(ValueError, match="protocol changed"):
        run("resumed", resume=True)
