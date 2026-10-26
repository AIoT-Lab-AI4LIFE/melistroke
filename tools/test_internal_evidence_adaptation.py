"""M2A correctness tests. Random/tiny tensors are fixtures, not patient data."""
from copy import deepcopy
import inspect
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.haced.evidence_adaptation import (AdaptationTrainer, EvidenceAdapter, ProbeReadout,
    context_batches, pack_contexts, predict, ranking, validate_contexts)
from src.haced.head_probe import fit_head
from tools.run_internal_head_probe import run_fold, save_cache, file_sha
from tools.run_internal_evidence_adaptation import select_source_batches, settings_from_config
from tools.test_haced_m1 import model, dataset, batch


KEYS = ["stroke_7d", "stroke_30d", "stroke_90d"]


def settings():
    return {"epochs": 2, "patience": 3, "selection_min_delta": .005,
            "evidence_learning_rate": 1e-4, "head_learning_rate": 1e-4,
            "evidence_anchor_weight": .01, "head_anchor_weight": .01,
            "gradient_accumulation_steps": 4, "grad_clip": 1., "seed": 42}


def fixture_partition(backbone, seed, start=0):
    rng = np.random.default_rng(seed); batches = []; sizes = [2]*7+[1]
    for i, n in enumerate(sizes):
        v = i % 3+1
        batches.append({"visit_states": rng.normal(size=(n, v, 8)).astype(np.float32),
            "base_state": rng.normal(size=(n, 8)).astype(np.float32),
            "visit_mask": np.ones((n, v), bool), "recency_days": np.full((n, v), 4., np.float32),
            "hist_features": np.zeros((n, v, 6), np.float32), "has_any_note": np.zeros(n, np.float32)})
    n = sum(sizes)
    meta = {"idx": np.arange(start, start+n), "sample_id": np.asarray([f's{i}' for i in range(start, start+n)]),
        "patient_id": np.asarray([f'p{i}' for i in range(start, start+n)]),
        "labels": ((np.arange(n)[:, None]+np.arange(3)) % 2).astype(float), "masks": np.ones((n, 3)),
        "prior_acute": np.arange(n) % 2 == 0, "history_length": np.repeat([1, 2, 3, 1, 2, 3, 1, 2], sizes),
        "has_labs": np.arange(n) % 3 == 0}
    meta["masks"][::4, 2] = 0
    cache = pack_contexts(batches, meta)
    xs, zs = [], []
    with torch.no_grad():
        for c, _, _ in context_batches(cache, 'cpu'):
            target = backbone.target_embedding(torch.zeros(len(c['base_state']), dtype=torch.long))
            out = backbone.evidence(**c, target_embedding=target)
            x = backbone._head_inputs(out, target); xs.append(x.numpy()); zs.append(backbone.bce_head(x).squeeze(-1).numpy())
    meta['features'] = np.concatenate(xs); meta['source_logits'] = np.concatenate(zs)
    meta['source_probabilities'] = 1/(1+np.exp(-meta['source_logits']))
    return cache, meta


def fixture():
    torch.manual_seed(7); net = model().eval()
    train, part = fixture_partition(net, 5)
    val, _ = fixture_partition(net, 6, 100)
    readout = fit_head(part, .01)
    return net, readout, train, val


def test_differentiable_head_matches_original_numpy_and_has_gradients():
    net, readout, train, _ = fixture(); torch_head = ProbeReadout(readout)
    _, part = fixture_partition(net, 5)
    x = torch.tensor(part['features'], requires_grad=True)
    actual = torch_head(x)
    np.testing.assert_allclose(actual.detach(), readout.decision_function(part['features']), atol=1e-12)
    actual.sum().backward(); assert x.grad.abs().sum() > 0


def test_only_declared_evidence_and_readout_train_and_frozen_modes_hold():
    net, readout, train, _ = fixture(); adapter = EvidenceAdapter(net, readout, [0, 1, 2])
    adapter.train(); names = [name for name, p in adapter.named_parameters() if p.requires_grad]
    assert all(name.startswith(('backbone.evidence.chronic_attn.', 'backbone.evidence.residual_proj.',
                               'backbone.evidence.acute_attn.', 'backbone.evidence.acute_decay', 'readout.')) for name in names)
    assert not adapter.backbone.struct_enc.training and not adapter.backbone.evidence.gate.training
    c, _, _ = next(context_batches(train, 'cpu')); adapter(c).sum().backward()
    adapter.assert_frozen()
    assert adapter.readout.coef.grad.abs().sum() > 0
    assert adapter.anchor_loss(.01, .01).item() == 0


def test_encoding_and_prediction_ignore_future_supervision():
    torch.manual_seed(4); net = model().eval(); ds = dataset(mode='off'); b = batch(ds[0])
    _, part = fixture_partition(net, 5); readout = fit_head(part, .01)
    adapter = EvidenceAdapter(net, readout, [0, 1, 2]).eval()
    a = adapter.encode(b); z = adapter(a)
    b['targets'].fill_(1); b['target_masks'].fill_(0); b['hard_negative'].fill_(1)
    zz = adapter(adapter.encode(b)); torch.testing.assert_close(z, zz)
    for key in a:
        assert not a[key].requires_grad


def test_context_padding_and_original_batch_groups_are_preserved():
    net, readout, train, _ = fixture(); adapter = EvidenceAdapter(net, readout, [0, 1, 2]).eval()
    _, part = fixture_partition(net, 5)
    np.testing.assert_allclose(predict(adapter, train), readout.decision_function(part['features']), atol=1e-12)
    assert {c['visit_states'].shape[1] for c, _, _ in context_batches(train, 'cpu')} == {1, 2, 3}
    groups, meta = select_source_batches(part, 2, 8, 42)
    assert all(len(g) == 2 or g[-1] == len(part['idx'])-1 for g in groups)
    changed = deepcopy(part); changed['labels'] = 1-changed['labels']
    other, _ = select_source_batches(changed, 2, 8, 42)
    assert [g.tolist() for g in groups] == [g.tolist() for g in other]
    np.testing.assert_array_equal(meta['idx'], part['idx'][np.concatenate(groups)])


def test_invalid_contexts_and_delta_checkpoint_rejected():
    net, readout, train, _ = fixture()
    for key in ['visit_states', 'labels']:
        bad = deepcopy(train); bad[key].flat[0] = np.nan
        with pytest.raises(ValueError):validate_contexts(bad)
    bad = deepcopy(train); bad['batch_width'][0] = 0
    with pytest.raises(ValueError):validate_contexts(bad)
    adapter = EvidenceAdapter(net, readout, [0, 1, 2])
    state = adapter.trainable_state(); state.pop(next(iter(state)))
    with pytest.raises(ValueError, match='schema'):adapter.load_trainable_state(state)


def train_fixture(tmp_path, cfg=None, stop=None, resume=False, net=None, readout=None, train=None, val=None):
    if net is None:
        net, readout, train, val = fixture()
    adapter = EvidenceAdapter(net, readout, [0, 1, 2])
    trainer = AdaptationTrainer(adapter, train, val, cfg or settings(), tmp_path, {'source': 'fixture'}, logging.getLogger('test'))
    history = trainer.fit(resume=resume, stop_after_epoch=stop)
    return adapter, trainer, history


def test_training_updates_small_blocks_but_epoch_zero_fallback_is_exact(tmp_path):
    net, readout, train, val = fixture(); cfg = settings(); cfg['selection_min_delta'] = 1.
    adapter = EvidenceAdapter(net, readout, [0, 1, 2]); initial = adapter.trainable_state()
    frozen = {n: p.clone() for n, p in adapter.named_parameters() if not p.requires_grad}
    trainer = AdaptationTrainer(adapter, train, val, cfg, tmp_path, {}, logging.getLogger('test'))
    history = trainer.fit()
    assert len(history) == 3 and all(h['optimizer_steps'] == 2 for h in history[1:])
    best = torch.load(trainer.best_path, weights_only=False)
    last = torch.load(trainer.last_path, weights_only=False)
    assert best['best_epoch'] == 0
    assert any(not torch.equal(initial[k], last['adapted_state'][k]) for k in initial)
    for n, p in adapter.named_parameters():
        torch.testing.assert_close(p, initial[n] if p.requires_grad else frozen[n], rtol=0, atol=0)
    assert not any(k.startswith('backbone.struct_enc') for k in best['adapted_state'])


def test_exact_interrupted_resume_and_protocol_change_rejected(tmp_path):
    _, full, _ = train_fixture(tmp_path/'full')
    train_fixture(tmp_path/'resumed', stop=1)
    _, resumed, _ = train_fixture(tmp_path/'resumed', resume=True)
    a = torch.load(full.last_path, weights_only=False); b = torch.load(resumed.last_path, weights_only=False)
    assert a['history'] == b['history'] and a['best_epoch'] == b['best_epoch']
    for key in a['adapted_state']:torch.testing.assert_close(a['adapted_state'][key], b['adapted_state'][key], rtol=0, atol=0)
    net, head, train, val = fixture()
    trainer = AdaptationTrainer(EvidenceAdapter(net, head, [0, 1, 2]), train, val, settings(), tmp_path/'resumed',
                                {'source': 'changed'}, logging.getLogger('test'))
    with pytest.raises(ValueError, match='changed'):trainer.fit(resume=True)


def test_masked_labels_do_not_change_training_and_test_not_accepted(tmp_path):
    assert 'test' not in inspect.signature(AdaptationTrainer).parameters
    net, readout, train, val = fixture(); altered = deepcopy(train)
    altered['labels'][altered['masks'] == 0] = 1-altered['labels'][altered['masks'] == 0]
    _, a, _ = train_fixture(tmp_path/'a', net=deepcopy(net), readout=readout, train=train, val=val)
    _, b, _ = train_fixture(tmp_path/'b', net=deepcopy(net), readout=readout, train=altered, val=val)
    aa = torch.load(a.last_path, weights_only=False); bb = torch.load(b.last_path, weights_only=False)
    for key in aa['adapted_state']:torch.testing.assert_close(aa['adapted_state'][key], bb['adapted_state'][key], rtol=0, atol=0)


def test_main_five_fold_training_and_report_with_tiny_contexts(tmp_path, monkeypatch):
    import tools.run_internal_evidence_adaptation as runner
    import tools.evaluate_multihorizon_checkpoint as evaluator
    raw = yaml.safe_load(Path('configs/haced_stroke_internal_admission.yaml').read_text())
    reference = tmp_path/'reference'; reference.mkdir()
    raw['evidence_adaptation'].update(reference_run=str(reference), device='cpu', epochs=1, patience=1,
                                      selection_min_delta=1., run_name='adapt_fixture')
    config_path = tmp_path/'config.yaml'; config_path.write_text(yaml.safe_dump(raw))
    data = {}; originals = {}
    for fold in range(1, 6):
        torch.manual_seed(7+fold); net = model().eval(); parts = {}; contexts = {}
        for i, name in enumerate(['train', 'val', 'test']):
            contexts[name], parts[name] = fixture_partition(net, 5+i, fold*1000+i*100)
        signature = {'version': 'fixture', 'fold': fold}
        run_fold(parts, KEYS, raw['head_probe'], fold, reference, signature, [])
        for part in parts:save_cache(reference/f'representation_cache/fold_{fold}/{part}.npz', {}, parts[part])
        data[fold] = (net, parts, contexts, signature)
    (reference/'status.json').write_text(json.dumps({'complete_5fold': True, 'smoke': False, 'completed_folds': [1, 2, 3, 4, 5]}))
    (reference/'run_manifest.json').write_text(json.dumps({'settings': raw['head_probe'], 'smoke': False}))
    before = {str(p): file_sha(p) for p in reference.rglob('*') if p.is_file()}
    monkeypatch.setattr(evaluator, '_load_config', lambda *a: ({'paths': {'root_output_dir': str(tmp_path)},
        'data': {'note_text_key': 'notes_vi', 'm1_features': 'time_struct', 'label_keys': KEYS}}, 'fixture'))
    def extract(cfg, settings, fold, ref, count, logger, **kwargs):
        net, parts, contexts, signature = data[fold]
        return parts, KEYS, signature, []
    monkeypatch.setattr(runner, 'extract_fold', extract)
    monkeypatch.setattr(runner, 'source_model_and_data', lambda cfg, settings, fold, *a: (deepcopy(data[fold][0]), {'fold': fold}, None))
    def contexts(adapter, datasets, collate, parts, settings, output, signature, fold, *a):
        for part in parts:
            path = output/f'context_cache/fold_{fold}/{part}.npz'; runner.atomic_npz(path, data[fold][2][part])
        return data[fold][2], parts
    monkeypatch.setattr(runner, 'contexts_for_fold', contexts)
    monkeypatch.setattr(sys, 'argv', ['runner', '--config', str(config_path)])
    runner.main()
    output = tmp_path/'adapt_fixture'; status = json.loads((output/'status.json').read_text())
    assert status['complete_5fold'] is True and status['smoke'] is False
    oof = pd.read_csv(output/'oof_predictions.csv'); assert len(oof) == 75 and oof.idx.is_unique
    metrics = pd.read_csv(output/'comparison_metrics_by_fold.csv')
    assert set(metrics.model) == {'EVIDENCE_ADAPT', 'SOURCE_M1', 'ORIGINAL_PROBE'}
    assert '<h1>M2A selective evidence adaptation</h1>' in (output/'report.html').read_text()
    for fold in range(1, 6):
        result = json.loads((output/f'results/completion_fold_{fold}.json').read_text())
        assert result['best_epoch'] == 0 and result['test_used_for_selection'] is False
    assert before == {str(p): file_sha(p) for p in reference.rglob('*') if p.is_file()}
    with pytest.raises(FileExistsError, match='resume'):runner.main()
    assert json.loads((output/'status.json').read_text())['state'] == 'complete'
    monkeypatch.setattr(sys, 'argv', ['runner', '--config', str(config_path), '--resume'])
    runner.main()


def test_config_and_invalid_settings():
    raw = yaml.safe_load(Path('configs/haced_stroke_internal_admission.yaml').read_text())
    cfg = settings_from_config(raw)
    assert cfg['reference_run'].endswith('M2H_LinearProbe_5Fold') and cfg['selection_min_delta'] == .005
    raw['evidence_adaptation']['evidence_learning_rate'] = -1
    with pytest.raises(ValueError):settings_from_config(raw)
