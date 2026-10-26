"""Fast M2H regression tests. Synthetic arrays are test fixtures only."""
from copy import deepcopy
import inspect
import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.haced.head_probe import (FrozenLinearHead, check_disjoint, fit_head, frozen_head_inputs,
                                  select_head, validate_partition)
from tools.run_internal_head_probe import (atomic_npz, load_npz, load_cache, save_cache,
                                          prediction_frame, run_fold, summarize)


def partition(n=60, seed=5, start=0):
    rng=np.random.default_rng(seed);x=rng.normal(size=(n,3,8)).astype(np.float32)
    x[:,:,6]=12.;x[:,:,7]=0.
    y=(x[:,:,0]+.5*x[:,:,1]>.1).astype(float)
    return {'features':x,'labels':y,'masks':np.ones((n,3)),
        'idx':np.arange(start,start+n),'sample_id':np.asarray([f's{i}' for i in range(start,start+n)]),
        'patient_id':np.asarray([f'p{i}' for i in range(start,start+n)]),
        'source_logits':x[:,:,0].copy(),'source_probabilities':1/(1+np.exp(-x[:,:,0])),
        'prior_acute':np.arange(n)%2==0,'history_length':np.arange(n)%3+1,'has_labs':np.arange(n)%4==0}


def test_scaler_train_only_and_constant_columns_ignored():
    train=partition();head=fit_head(train,.1)
    np.testing.assert_allclose(head.mean,train['features'].mean(0),atol=1e-6)
    assert not head.coef[:,6:].any()
    assert (head.scale>0).all()
    val=partition(20,8,100);val['features']+=500
    before=head.mean.copy();head.decision_function(val['features'])
    np.testing.assert_array_equal(head.mean,before)


def test_missing_labels_do_not_affect_fitting():
    train=partition();train['masks'][::2,1]=0
    a=fit_head(train,.1);changed=deepcopy(train);changed['labels'][::2,1]=1-changed['labels'][::2,1]
    b=fit_head(changed,.1)
    np.testing.assert_array_equal(a.coef,b.coef)
    np.testing.assert_array_equal(a.intercept,b.intercept)


def test_val_selection_has_no_test_input_and_no_scaler_leak():
    assert 'test' not in inspect.signature(select_head).parameters
    train,val=partition(),partition(35,8,100)
    a,receipt=select_head(train,val,[1,.01,.1])
    assert sum(r['selected'] for r in receipt)==1
    assert a.C in [.01,.1,1]
    direct=fit_head(train,a.C)
    np.testing.assert_array_equal(a.mean,direct.mean)
    np.testing.assert_array_equal(a.coef,direct.coef)


@pytest.mark.parametrize('field',['idx','sample_id','patient_id'])
def test_patient_or_sample_leakage_rejected(field):
    train,val=partition(),partition(20,8,100)
    val[field][0]=train[field][0]
    with pytest.raises(ValueError,match='leakage'):check_disjoint(train,val)


def test_single_class_and_unsupported_horizons_not_fabricated():
    train=partition();train['masks'][:,2]=0;train['labels'][:,1]=1
    h=fit_head(train,.1)
    assert h.supported.tolist()==[True,False,False]
    assert h.class_counts[2].sum()==0
    assert not h.coef[1:].any()
    assert np.isfinite(h.decision_function(train['features'])).all()
    train['masks'][:]=0
    with pytest.raises(ValueError,match='No supported'):select_head(train,partition(20,7,100),[.1])


def test_state_roundtrip_is_exact_and_cannot_pickle(tmp_path):
    train=partition();head=fit_head(train,.1);path=tmp_path/'head.npz'
    atomic_npz(path,head.to_arrays());restored=FrozenLinearHead.from_arrays(load_npz(path))
    np.testing.assert_array_equal(head.decision_function(train['features']),restored.decision_function(train['features']))
    arrays=head.to_arrays();arrays['scale'][0,0]=0
    with pytest.raises(ValueError,match='numeric'):FrozenLinearHead.from_arrays(arrays)


def test_cache_checks_checksum_and_signature(tmp_path):
    p=tmp_path/'part.npz';part=partition();sig={'checkpoint':'a','partition':'train'}
    assert load_cache(p,sig) is None
    save_cache(p,sig,part);loaded=load_cache(p,sig)
    np.testing.assert_array_equal(part['features'],loaded['features'])
    with pytest.raises(ValueError,match='Stale'):load_cache(p,dict(sig,checkpoint='b'))
    p.write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='corrupted'):load_cache(p,sig)


def test_invalid_labels_nan_features_and_duplicate_samples_rejected():
    for field,value in [('features',np.nan),('labels',2),('masks',2)]:
        part=partition();part[field].flat[0]=value
        with pytest.raises(ValueError):validate_partition(part)
    part=partition();part['sample_id'][0]=part['sample_id'][1]
    with pytest.raises(ValueError,match='Duplicate'):validate_partition(part)


def test_frozen_feature_extractor_replays_source_and_ignores_outcomes():
    from tools.test_haced_m1 import dataset,model,batch
    ds=dataset(mode='time_struct');net=model(len(ds.m1_feature_names)).eval();net.requires_grad_(False)
    b=batch(ds[0]);state={k:v.clone() for k,v in net.state_dict().items()}
    x,z,p=frozen_head_inputs(net,b)
    with torch.inference_mode():direct=net(b)
    torch.testing.assert_close(z,direct['logits']);torch.testing.assert_close(p,direct['probabilities'])
    changed=deepcopy(b);changed['targets'].fill_(1);changed['target_masks'].fill_(0);changed['hard_negative'].fill_(1)
    xx,zz,_=frozen_head_inputs(net,changed)
    torch.testing.assert_close(x,xx);torch.testing.assert_close(z,zz)
    for k,v in net.state_dict().items():assert torch.equal(v,state[k])
    assert not any(v.requires_grad for v in net.parameters())
    net.train()
    with pytest.raises(ValueError,match='eval'):frozen_head_inputs(net,b)


def test_one_fold_smoke_artifacts_and_tuned_predictions(tmp_path):
    keys=['stroke_7d','stroke_30d','stroke_90d']
    parts={'train':partition(50,5,0),'val':partition(30,6,100),'test':partition(30,7,200)}
    settings={'c_grid':[.01,.1],'max_iter':2000,'tolerance':1e-6}
    rows=run_fold(parts,keys,settings,1,tmp_path,{'version':'test'},[])
    assert len(rows)==30
    receipt=json.loads((tmp_path/'models/linear_head_fold_1.json').read_text())
    assert receipt['fit_partition']=='train' and receipt['selection_partition']=='val'
    assert receipt['test_used_for_selection'] is False and receipt['backbone_updated'] is False
    summarize(tmp_path,[1],True)
    assert not (tmp_path/'final_summary.json').exists()
    assert json.loads((tmp_path/'status.json').read_text())['complete_5fold'] is False
    assert (tmp_path/'report.html').exists()
    c=pd.read_csv(tmp_path/'calibration_diagnostic/calibrated_predictions_fold_1.csv')
    r=json.loads((tmp_path/'calibration_diagnostic/calibrator_fold_1.json').read_text())
    for key in keys:
        cutoff=r['validation_thresholds'][f'PLATT_PAV_VAL_F1/{key}']
        np.testing.assert_array_equal(c[f'PLATT_PAV_VAL_F1_prob_{key}']>=cutoff,c[f'PLATT_PAV_VAL_F1_pred_{key}'])


def test_test_labels_cannot_change_head_or_selected_C(tmp_path):
    parts={'train':partition(40,5,0),'val':partition(25,6,100),'test':partition(25,7,200)}
    settings={'c_grid':[.01,.1],'max_iter':2000,'tolerance':1e-6}
    out_a=tmp_path/'a';out_b=tmp_path/'b';out_a.mkdir();out_b.mkdir()
    run_fold(parts,['stroke_7d','stroke_30d','stroke_90d'],settings,1,out_a,{},[])
    parts['test']['labels']=1-parts['test']['labels']
    run_fold(parts,['stroke_7d','stroke_30d','stroke_90d'],settings,1,out_b,{},[])
    a,b=(load_npz(p/'models/linear_head_fold_1.npz') for p in [out_a,out_b])
    for key in ['coef','intercept','mean','scale','C']:np.testing.assert_array_equal(a[key],b[key])
    ca=json.loads((out_a/'calibration_diagnostic/calibrator_fold_1.json').read_text())
    cb=json.loads((out_b/'calibration_diagnostic/calibrator_fold_1.json').read_text())
    assert ca['parameters']==cb['parameters'] and ca['validation_thresholds']==cb['validation_thresholds']


def test_full_five_fold_summary_with_tiny_test_fixtures(tmp_path):
    keys=['stroke_7d','stroke_30d','stroke_90d'];settings={'c_grid':[.01],'max_iter':2000,'tolerance':1e-6}
    for fold in range(1,6):
        offset=fold*1000
        parts={'train':partition(35,5+fold,offset),'val':partition(25,6+fold,offset+100),'test':partition(25,7+fold,offset+200)}
        run_fold(parts,keys,settings,fold,tmp_path,{'version':'TEST_FIXTURE'},[])
    summarize(tmp_path,list(range(1,6)),False)
    assert (tmp_path/'final_summary.json').exists()
    assert json.loads((tmp_path/'status.json').read_text())['complete_5fold'] is True
    oof=pd.read_csv(tmp_path/'oof_predictions.csv')
    assert len(oof)==125 and oof.idx.is_unique
    for key in keys:assert f'mask_{key}' in oof
    # Fixtures exist in pytest tmp_path only; never merged with clinical outputs.


def test_probe_config_reuses_m1_and_does_not_affect_old_experiments():
    from tools.evaluate_multihorizon_checkpoint import _load_config
    path='configs/haced_stroke_internal_admission.yaml';raw=yaml.safe_load(open(path))
    settings=raw['head_probe'];cfg,name=_load_config(path,settings['source_experiment'],None,None,'five_fold')
    assert cfg['data']['note_text_key']=='notes_vi'
    assert cfg['data']['m1_features']=='time_struct'
    assert cfg['model']['prediction_head']=='bce'
    assert name=='HACED_Internal_Admission_PhoBERT_M1_TIME_STRUCT_5Fold'
    assert cfg['cv']['fold_manifest_path'].endswith('m1_preflight/folds.json')
    assert settings['class_weight'] is None
