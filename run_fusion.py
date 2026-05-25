import os
import yaml
import pandas as pd
import numpy as np
import torch
import logging
import os
import joblib
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from src.utils import setup_logger, set_seed
from src.preprocessor import DataPreprocessor
from src.text.model_factory import TextModelFactory
from src.fusion.utils import ExperimentManager
from src.fusion.dataset import FusionDataset, FusionProbDataset, FusionLeafDataset, load_and_merge_data
from src.fusion.backbones import BackboneFactory
from src.fusion.models import FusionClassifier, FusionProbClassifier, FusionLeafClassifier
from src.fusion.trainer import FusionTrainer


def compute_tabular_probs(exp_config, global_cfg):
    cfg = exp_config['tabular_prob']
    model_name = cfg['model_name']
    model_dir = cfg['model_dir']
    
    # ✅ SỬA: Load từ file gộp
    data_path = global_cfg['paths']['data_path']
    df = pd.read_csv(data_path)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # ✅ SỬA: Load base config để lấy feature columns
    base_cfg_path = cfg['base_config']
    with open(base_cfg_path) as f:
        base_cfg = yaml.safe_load(f)
    
    ds_name = base_cfg['current_dataset']
    drop_cols = base_cfg['datasets'][ds_name].get('drop_cols', [])
    target_col = base_cfg['datasets'][ds_name]['target_col']
    
    # ✅ SỬA: Tạo fold nếu chưa có
    if 'fold_id' not in df.columns:
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=global_cfg['cv']['n_folds'], 
                             shuffle=True, 
                             random_state=global_cfg['cv']['random_state'])
        df['fold_id'] = -1
        for fold, (_, val_idx) in enumerate(skf.split(df, df[target_col])):
            df.loc[df.index[val_idx], 'fold_id'] = fold + 1
    
    # ✅ SỬA: Exclude cột text
    exclude_cols = ['fold_id', 'hadm_id', 'subject_id', target_col, 
                    'clinical_text', 'rad_text'] + drop_cols
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    # ✅ SỬA: MULTICLASS - Tạo ma trận xác suất (N, 3)
    n_folds = global_cfg['cv']['n_folds']
    probs = np.zeros((len(df), 3))  # ← MULTICLASS: 3 classes
    
    for fold in range(1, n_folds + 1):
        path = os.path.join(model_dir, f"{model_name}_fold{fold}.joblib")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing tabular model: {path}")
        
        pipeline = joblib.load(path)
        idx = df['fold_id'] == fold
        X_fold = df.loc[idx, feature_cols]
        
        # ✅ SỬA: predict_proba trả về (N, 3)
        probs[idx] = pipeline.predict_proba(X_fold)
    
    # ✅ SỬA: Trả về DataFrame với 3 cột xác suất
    result = df[['hadm_id', 'fold_id', target_col]].copy()
    result['tab_prob_0'] = probs[:, 0]
    result['tab_prob_1'] = probs[:, 1]
    result['tab_prob_2'] = probs[:, 2]
    
    return result

def main():
    # 1. Config & Experiment Setup
    with open("configs/fusion_config.yaml") as f:
        global_cfg = yaml.safe_load(f)
        
    exp_manager = ExperimentManager(global_cfg)
    exp_manager.setup()
    exp_manager.save_config(global_cfg)
    
    # 2. Setup Logger
    logger = setup_logger(log_dir=exp_manager.log_dir, experiment_name="main_run")
    
    current_exp_name = global_cfg['run_experiment']
    exp_config = global_cfg['experiments'][current_exp_name]
    logger.info(f"Running Experiment: {current_exp_name}")
    
    set_seed(global_cfg['cv']['random_state'])

    # 3. Data Loading
    df = load_and_merge_data(global_cfg)

    # Chọn tokenizer theo checkpoint text của experiment
    text_cfg = exp_config['backbones']['text']
    tokenizer_ckpt = text_cfg.get('tokenizer_checkpoint') or text_cfg.get('hf_checkpoint') or "emilyalsentzer/Bio_ClinicalBERT"
    tokenizer = TextModelFactory.get_tokenizer({'checkpoint': tokenizer_ckpt})
    max_length = text_cfg.get('max_length', 512)
    
    fusion_mode = exp_config['fusion'].get('mode', 'cross_attention')

    tab_prob_df = None
    if fusion_mode == "text_prob":
        logger.info("   🧮 Computing tabular probabilities for text_prob fusion...")
        tab_prob_df = compute_tabular_probs(exp_config, global_cfg)
        df = df.merge(tab_prob_df[['hadm_id', 'tab_prob_0', 'tab_prob_1', 'tab_prob_2']], 
              on='hadm_id', how='inner')

    # For leaf_attention: determine feature columns
    leaf_feature_cols = None
    if fusion_mode == "leaf_attention":
        with open(exp_config['backbones']['tabular']['base_config']) as f:
            base_cfg = yaml.safe_load(f)
        ds_name = base_cfg['current_dataset']
        drop_cols = base_cfg['datasets'][ds_name].get('drop_cols', [])
        target_col = base_cfg['datasets'][ds_name]['target_col']
        exclude_cols = ['fold_id', 'hadm_id', target_col, 'combined_text',
                        global_cfg['paths']['text_col_clinical'],
                        global_cfg['paths']['text_col_radiology'],
                        'subject_id', 'detailed_label', 'target_label'] + drop_cols
        leaf_feature_cols = [c for c in df.columns if c not in exclude_cols]
        logger.info(f"   🍃 Leaf attention mode: using {len(leaf_feature_cols)} features")

    # 4. Cross-Validation
    n_folds = global_cfg['cv']['n_folds']
    fold_results = []
        
    for fold_id in range(1, n_folds + 1):
        logger.info(f"--- STARTING FOLD {fold_id} ---")
        
        ## 1. SPLIT BY FOLD_ID (Đã có trong DF nhờ hàm merge)
        df_train = df[df['fold_id'] != fold_id]
        df_val = df[df['fold_id'] == fold_id]
        
        # 2. Prepare data & loaders
        if fusion_mode == "cross_attention":
            cols_to_exclude = [
                'hadm_id', 'subject_id', 'stroke_label',
                'clinical_text', 'rad_text', 'combined_text',
                'fold_id'
            ]

            feature_cols = [c for c in df_train.columns if c not in cols_to_exclude]
            prep = DataPreprocessor(df_train[feature_cols], explicit_cat_cols=global_cfg['paths']['cat_cols'])
            tab_pipeline = prep.get_pipeline("dl")
            tab_pipeline.fit(df_train[feature_cols])

            train_ds = FusionDataset(df_train, prep, tab_pipeline, tokenizer, max_length=max_length)
            val_ds = FusionDataset(df_val, prep, tab_pipeline, tokenizer, max_length=max_length)

            train_loader = DataLoader(train_ds, batch_size=exp_config['training']['batch_size'], shuffle=True, num_workers=4)
            val_loader = DataLoader(val_ds, batch_size=exp_config['training']['batch_size'], shuffle=False, num_workers=4)

            logger.info("   🏗️  Loading Backbones...")
            tab_backbone = BackboneFactory.get_tabular(exp_config, fold_id)
            text_backbone = BackboneFactory.get_text(exp_config, fold_id)
            model = FusionClassifier(tab_backbone, text_backbone, exp_config)

        elif fusion_mode == "leaf_attention":
            logger.info("   🏗️  Loading CatBoost Leaf Backbone...")
            leaf_backbone = BackboneFactory.get_tabular(exp_config, fold_id)
            text_backbone = BackboneFactory.get_text(exp_config, fold_id)

            train_ds = FusionLeafDataset(df_train, leaf_backbone, leaf_feature_cols, tokenizer, max_length=max_length)
            val_ds = FusionLeafDataset(df_val, leaf_backbone, leaf_feature_cols, tokenizer, max_length=max_length)

            train_loader = DataLoader(train_ds, batch_size=exp_config['training']['batch_size'], shuffle=True, num_workers=4)
            val_loader = DataLoader(val_ds, batch_size=exp_config['training']['batch_size'], shuffle=False, num_workers=4)

            model = FusionLeafClassifier(leaf_backbone, text_backbone, exp_config)

        else:  # text_prob
            df_train_prob = df_train[['combined_text', 'tab_prob_0', 'tab_prob_1', 'tab_prob_2', 'stroke_label']].copy()
            df_val_prob = df_val[['combined_text', 'tab_prob_0', 'tab_prob_1', 'tab_prob_2', 'stroke_label']].copy()

            train_ds = FusionProbDataset(df_train_prob, tokenizer, max_length=max_length)
            val_ds = FusionProbDataset(df_val_prob, tokenizer, max_length=max_length)
            train_loader = DataLoader(train_ds, batch_size=exp_config['training']['batch_size'], shuffle=True, num_workers=4)
            val_loader = DataLoader(val_ds, batch_size=exp_config['training']['batch_size'], shuffle=False, num_workers=4)
            logger.info("   🏗️  Loading Text Backbone...")
            text_backbone = BackboneFactory.get_text(exp_config, fold_id)
            model = FusionProbClassifier(text_backbone, exp_config)
        
        # Train
        trainer = FusionTrainer(model, train_loader, val_loader, exp_config, fold_id, exp_manager, logger)
        best_auc = trainer.train()
        
        # Load Best Metrics
        saved_metrics = torch.load(
            exp_manager.get_checkpoint_path(f"fold_{fold_id}_best.pth"), 
            weights_only=False
        )['metrics']
        
        fold_results.append(saved_metrics)
        logger.info(f"Fold {fold_id} Best AUC: {saved_metrics['AUC']:.4f}")

    # 5. Final Summary
    summary_df = pd.DataFrame(fold_results)
    summary_path = os.path.join(exp_manager.eval_dir, "final_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    
    logger.info("FINAL RESULTS:")
    # In đẹp hơn
    mean_res = summary_df.mean()
    std_res = summary_df.std()
    for metric in mean_res.index:
        logger.info(f"{metric:<15}: {mean_res[metric]:.4f} ± {std_res[metric]:.4f}")
        
    logger.info(f"Saved summary to {summary_path}")

if __name__ == "__main__":
    main()
