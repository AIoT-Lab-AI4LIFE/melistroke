"""M2R correctness and full-runner regression, not performance assertions."""
from copy import deepcopy
import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from src.haced.event_time import (EventTimeHead, cumulative_from_hazards,
    event_time_likelihood, fit_event_time_contract, interval_supervision, recurrence_balanced_loss)
from tools.evaluate_multihorizon_checkpoint import _load_config

H = [7, 30, 90, 180, 365]


def outcome(event, censor=100):
    y = np.array([int(event is not None and event <= h) for h in H], dtype=float)
    m = np.array([int(h <= 90 and (censor >= h or (event is not None and event <= h))) for h in H], dtype=float)
    return {"event": {"days_to_event": event}}, y, m


@pytest.mark.parametrize("event,slot", [(0, 0), (.001, 1), (7, 1), (7.001, 2), (22, 2), (30, 2), (90, 3)])
def test_interval_boundary_atom_and_no_supervision_after_event(event, slot):
    r,y,m = outcome(event)
    target, mask = interval_supervision(r,y,m,H)
    assert target[slot] == mask[slot] == 1
    assert target.sum() == 1
    assert mask[:slot+1].tolist() == [1] * (slot+1)
    assert not mask[slot+1:].any()


def test_censored_interval_is_not_negative_and_future_bins_unsupported():
    r,y,m = outcome(None, censor=20)
    target,mask = interval_supervision(r,y,m,H)
    assert not target.any()
    assert mask.tolist() == [1,1,0,0,0,0]
    r,y,m = outcome(100, censor=101)
    target,mask = interval_supervision(r,y,m,H)
    assert mask.tolist() == [1,1,1,1,0,0]
    assert not target.any()


@pytest.mark.parametrize("event", [float("nan"), -1, True, float("inf")])
def test_invalid_event_times_fail_closed(event):
    r,y,m = outcome(None)
    r["event"]["days_to_event"] = event
    with pytest.raises(ValueError):
        interval_supervision(r,y,m,H)


def test_time_label_contradiction_and_missing_time_rejected():
    r,y,m = outcome(None); y[0] = 1
    with pytest.raises(ValueError, match="contradicts"):
        interval_supervision(r,y,m,H)
    r,y,m = outcome(22); r.pop("event")
    with pytest.raises(ValueError, match="requires canonical"):
        interval_supervision(r,y,m,H)


def test_train_only_statistics_support_and_recurrence_cells():
    records=[];ys=[];ms=[]
    for event, prior in [(0, True), (22, True), (None, False)]:
        r,y,m=outcome(event)
        r["input_visits"]=[{"acute_stroke_admission":prior}]
        records.append(r);ys.append(y);ms.append(m)
    ds=SimpleNamespace(records=records, labels=np.array(ys), label_masks=np.array(ms), max_visits=50)
    contract=fit_event_time_contract(ds,H)
    assert contract["observed"] == [3,2,2,1,0,0]
    assert contract["positive"] == [1,0,1,0,0,0]
    assert contract["support"] == [True,True,True,True,False,False]
    assert np.isfinite(contract["initial_logits"]).all()
    assert np.max(contract["recurrence_weights"]) <= 4
    original=deepcopy(contract)
    unused_outer_record=outcome(7)[0]
    unused_outer_record["event"]["days_to_event"]=0
    assert fit_event_time_contract(ds,H) == original


def test_cumulative_probability_formula_monotonicity_and_extremes():
    z=torch.tensor([[0.,0.,0.,10.]])
    support=torch.tensor([True,True,True,False])
    logits,p=cumulative_from_hazards(z,support)
    torch.testing.assert_close(p,torch.tensor([[.75,.875,.875]]))
    torch.testing.assert_close(torch.sigmoid(logits),p)
    z=torch.tensor([[-1000.]*6,[1000.]*6],requires_grad=True)
    logits,p=cumulative_from_hazards(z,torch.ones(6,dtype=torch.bool))
    assert torch.isfinite(logits).all() and torch.isfinite(p).all()
    assert (p[:,1:] >= p[:,:-1]).all()
    with pytest.raises(ValueError):
        cumulative_from_hazards(z,torch.zeros(6,dtype=torch.bool))


def test_likelihood_excludes_after_event_and_censored_gradients():
    r,y,m=outcome(22)
    t,mask=interval_supervision(r,y,m,H)
    z=torch.zeros((1,6),requires_grad=True)
    loss=event_time_likelihood(z,torch.tensor(t)[None],torch.tensor(mask)[None])
    assert loss.item() == pytest.approx(3*np.log(2))
    loss.backward()
    assert z.grad[0,:3].abs().sum() > 0 and not z.grad[0,3:].any()
    assert z.grad[0,2] < 0 and z.grad[0,0] > 0


def test_head_has_independent_time_ordering_and_missing_delta():
    torch.manual_seed(42)
    head=EventTimeHead(8,H,width=8,dropout=0).eval()
    states=torch.randn(2,3,8);zs=torch.randn(2,5,8)
    mask=torch.tensor([[1,0,0],[1,1,0]],dtype=torch.bool)
    recency=torch.tensor([[3.,0,0],[30.,7.,0]])
    feat=torch.zeros(2,3,7)
    with torch.no_grad():
        head.readout_weight.normal_(std=.1)
    out=head(states,zs,mask,recency,feat)
    assert out["event_time_attention"][0,:,0].eq(1).all()
    assert not out["event_time_attention"][:,:,2].any()
    assert torch.isfinite(out["logits"]).all()
    assert (out["probabilities"][:,1:] >= out["probabilities"][:,:-1]).all()
    out["logits"].sum().backward()
    for p in [head.query,head.key.weight,head.trunk[0].weight,head.readout_weight]:
        assert p.grad is not None and p.grad.abs().sum() > 0


def test_recurrence_weights_change_loss_not_prediction_inputs():
    z=torch.zeros(2,3,requires_grad=True)
    y=torch.tensor([[1.,0,0],[1.,0,0]]);mask=torch.ones_like(y)
    w=torch.ones(2,3,2);w[1,0,1]=3
    loss=recurrence_balanced_loss(z,y,mask,torch.tensor([0,1]),w)
    loss.backward()
    assert z.grad[1,0] == pytest.approx(float(z.grad[0,0])*3)


def test_cold_start_head_can_learn_early_versus_late_on_synthetic_unit_fixture():
    # In-memory unit fixture only, never mixed into the clinical dataset.
    torch.manual_seed(16)
    head=EventTimeHead(8,[7,30,90],width=16,dropout=0)
    bits=torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]]).repeat(8,1)
    states=torch.zeros(32,1,8);states[:,0,:2]=bits*2-1
    z=torch.zeros(32,3,8);visit=torch.ones(32,1,dtype=torch.bool)
    recency=torch.ones(32,1);feat=torch.zeros(32,1,7)
    ys=[];ts=[];ms=[]
    for a,b in bits:
        event=0 if a else (22 if b else None)
        r,y,m=outcome(event)
        t,mask=interval_supervision(r,y[:3],m[:3],[7,30,90])
        ys.append(y[:3]);ts.append(t);ms.append(mask)
    y=torch.tensor(np.array(ys),dtype=torch.float32)
    t=torch.tensor(np.array(ts));mask=torch.tensor(np.array(ms))
    optimizer=torch.optim.Adam(head.parameters(),lr=.02)
    first=None
    for _ in range(120):
        optimizer.zero_grad()
        out=head(states,z,visit,recency,feat)
        loss=F.binary_cross_entropy_with_logits(out['logits'],y)+.2*event_time_likelihood(out['event_time_logits'],t,mask)
        if first is None:first=float(loss.detach())
        loss.backward();optimizer.step()
    assert float(loss.detach()) < first*.1
    p=head(states,z,visit,recency,feat)['probabilities'].detach()
    late=(bits[:,0]==0)&(bits[:,1]==1)
    assert p[late,0].max()<.1 and p[late,1].min()>.9


def tiny_encoder(monkeypatch):
    from transformers import RobertaConfig, RobertaModel
    from tools.test_haced_vietnamese_notes import TinyTokenizer
    tiny=RobertaConfig(vocab_size=64,hidden_size=16,num_hidden_layers=2,
        num_attention_heads=2,intermediate_size=32,max_position_embeddings=130)
    monkeypatch.setattr("transformers.AutoModel.from_pretrained",lambda *a,**k:RobertaModel(tiny))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained",lambda *a,**k:TinyTokenizer())


def test_new_head_shares_backbone_initialization_rng_and_has_no_outcome_leakage():
    from src.haced.model import HACEDModel
    from tools.test_haced_m1 import dataset,batch
    kwargs=dict(num_icd_codes=1,num_lab_items=1,demo_input_dim=8,num_classes=3,embed_dim=8,
        hidden_dim=8,dropout=0.,use_notes=False,max_visits=4,horizon_days=[7,30,90],
        transformer_heads=2,m1_feature_dim=7,temporal_age_weight=0,historical_cf_weight=0,
        pair_ranking_weight=0,gate_prior_weight=0)
    torch.manual_seed(8);a=HACEDModel(**kwargs);rng=torch.get_rng_state()
    torch.manual_seed(8);b=HACEDModel(**kwargs,prediction_head="event_time",event_time_loss_weight=.2,recurrence_loss_weight=.2).eval()
    assert torch.equal(rng,torch.get_rng_state())
    for k,v in a.state_dict().items():
        assert torch.equal(v,b.state_dict()[k])
    sample=batch(dataset(mode="time")[0])
    sample["interval_targets"]=torch.zeros(1,4);sample["interval_masks"]=torch.ones(1,4)
    first=b(sample)["probabilities"].detach()
    sample["targets"] = 1-sample["targets"]
    sample["target_masks"] *= 0
    sample["interval_targets"] = 1-sample["interval_targets"]
    sample["hard_negative"] = 1-sample["hard_negative"]
    torch.testing.assert_close(first,b(sample)["probabilities"],rtol=0,atol=0)
    for k in ("targets","target_masks","interval_targets","interval_masks"):
        sample.pop(k)
    torch.testing.assert_close(first,b(sample)["probabilities"],rtol=0,atol=0)


@pytest.mark.parametrize("experiment",["m2r_control","m2r_event_time","m2r_recurrence"])
def test_m2r_full_five_fold_runner_strict_reload_and_resume(tmp_path,monkeypatch,experiment):
    import yaml
    import run_haced
    from tools.evaluate_multihorizon_checkpoint import evaluate_haced_fold
    tiny_encoder(monkeypatch)
    cfg=yaml.safe_load(open('configs/haced_stroke_internal_admission.yaml'))
    exp=cfg['experiments'][experiment]
    exp['model'].update(hidden_dim=8,icd_embed_dim=8,transformer_heads=2,event_time_width=8)
    exp['training'].update(num_workers=0,persistent_workers=False,max_note_tokens=64,
        max_note_chunks=1,epochs=1,device='cpu')
    cfg['paths']['root_output_dir']=str(tmp_path)
    cfg['data']['max_visits']=3
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(cfg))
    run_haced.main(str(path),experiment=experiment,cv_profile='five_fold',max_samples=96)
    resolved,name=_load_config(str(path),experiment,None,None,'five_fold')
    resolved['data']['max_samples']=96
    folder=tmp_path/(name+'_smoke')
    oof=pd.read_csv(folder/'oof_predictions.csv')
    assert len(oof)==96 and not oof.idx.duplicated().any()
    history=pd.read_csv(folder/'results/history_fold_1.csv')
    assert history.optimizer_steps.iloc[0] == 34
    assert not history.encoder_frozen.any()
    saved=torch.load(folder/'models/haced_fold_1_best.pth',weights_only=False)
    if experiment!='m2r_control':
        assert saved['event_time_contract']['fit_partition']=='train'
        assert 'prob_index_event' in oof
        assert (np.diff(oof[[f'prob_stroke_{h}d' for h in H]].to_numpy(),axis=1)>=-1e-7).all()
        assert history.train_event_time_likelihood.iloc[0] > 0
        assert (history.train_recurrence_balanced.iloc[0] > 0) == (experiment=='m2r_recurrence')
    evaluate_haced_fold(config=resolved,exp_name=name,fold_id=1,
        checkpoint_path=folder/'models/haced_fold_1_best.pth',output_dir=tmp_path/'reload',
        logger=logging.getLogger('test'),save_val_from_checkpoint=False)
    before=pd.read_csv(folder/'predictions/preds_fold_1.csv')
    after=pd.read_csv(tmp_path/'reload/predictions/preds_fold_1.csv')
    np.testing.assert_array_equal(before.filter(regex='^prob_'),after.filter(regex='^prob_'))
    run_haced.main(str(path),experiment=experiment,cv_profile='five_fold',max_samples=96,
        start_fold=1,end_fold=1,resume=True)


def test_config_protocol_identical_except_planned_deltas():
    variants={k:_load_config('configs/haced_stroke_internal_admission.yaml',k,None,None,'five_fold')[0]
              for k in ['m2r_control','m2r_event_time','m2r_recurrence']}
    control=variants['m2r_control']
    for cfg in variants.values():
        assert cfg['data']==control['data'] and cfg['cv']==control['cv']
        assert cfg['training']['gradient_accumulation_steps']==1
        assert cfg['training']['encoder_warmup_epochs']==0
        assert cfg['training']['note_encoder_learning_rate']==1e-5
        assert cfg['training']['pos_weight']=='auto'
        assert cfg['training']['checkpoint_selection']=='ap_only'
        assert cfg['model'].get('fusion_mode','legacy')=='legacy'
        assert cfg['data']['note_text_key']=='notes_vi'


def test_event_time_interrupted_resume_restores_learned_bias_and_rng(tmp_path,monkeypatch):
    import yaml
    import run_haced
    from src.haced.benchmark import HACEDTrainer
    tiny_encoder(monkeypatch)
    cfg=yaml.safe_load(open('configs/haced_stroke_internal_admission.yaml'))
    exp=cfg['experiments']['m2r_recurrence']
    exp['model'].update(hidden_dim=8,icd_embed_dim=8,transformer_heads=2,event_time_width=8)
    exp['training'].update(num_workers=0,persistent_workers=False,max_note_tokens=64,
        max_note_chunks=1,epochs=2,device='cpu')
    cfg['data']['max_visits']=3
    path=tmp_path/'config.yaml'
    def run(folder,resume=False):
        cfg['paths']['root_output_dir']=str(tmp_path/folder)
        path.write_text(yaml.safe_dump(cfg))
        run_haced.main(str(path),experiment='m2r_recurrence',cv_profile='five_fold',max_samples=96,
            start_fold=1,end_fold=1,resume=resume)
    run('full')
    original=HACEDTrainer._save_last_checkpoint
    def stop(self,epoch,metrics,patience):
        original(self,epoch,metrics,patience)
        raise InterruptedError('simulated')
    with monkeypatch.context() as local:
        local.setattr(HACEDTrainer,'_save_last_checkpoint',stop)
        with pytest.raises(InterruptedError):run('resumed')
    run('resumed',resume=True)
    relative='HACED_Internal_Admission_PhoBERT_M2R_RECURRENCE_5Fold_smoke/models/haced_fold_1_last.pth'
    a,b=[torch.load(tmp_path/folder/relative,weights_only=False) for folder in ('full','resumed')]
    assert a['event_time_contract']==b['event_time_contract']
    for k in a['model']:
        torch.testing.assert_close(a['model'][k],b['model'][k],rtol=0,atol=0)
    assert a['history']==b['history']


def test_m2r_report_timing_groups_and_confusion(tmp_path):
    from tools.report_internal_m2r import report
    from tools.test_haced_m1 import record
    from src.haced.clinical_features import file_sha
    rows=[];records=[]
    for idx in range(25):
        event=[0,22,None,None,None][idx%5]
        r=record();r['sample_id']=str(idx);r['patient_id']=idx
        r['event']={'days_to_event':event};records.append(r)
        row={'idx':idx,'sample_id':str(idx),'patient_id':idx}
        for h in (7,30,90):
            key=f'stroke_{h}d'
            row[f'y_true_{key}']=int(event is not None and event<=h)
            row[f'mask_{key}']=1
            row[f'prob_{key}']=.9 if event==0 else .3
        rows.append(row)
    cohort=tmp_path/'cohort.jsonl';cohort.write_text(''.join(json.dumps(r)+'\n' for r in records))
    for name in ['REF_RUN','NEW_RUN']:
        folder=tmp_path/name
        (folder/'predictions').mkdir(parents=True)
        (folder/'results').mkdir()
        for fold in range(1,6):
            pd.DataFrame(rows[(fold-1)*5:fold*5]).to_csv(folder/'predictions'/f'preds_fold_{fold}.csv',index=False)
            (folder/'results'/f'm1_contract_fold_{fold}.json').write_text(json.dumps({'cohort_sha256':file_sha(cohort)}))
    details=report(tmp_path,cohort,tmp_path/'report',runs={'REF':'REF_RUN','NEW':'NEW_RUN'})
    row=details.loc[details.model.eq('NEW')&details.horizon.eq('stroke_7d')&details.group.eq('negative_but_future_event')]
    assert row.n.sum()==5 and row.positive.sum()==0
    assert (tmp_path/'report/confusion_05.png').exists()
