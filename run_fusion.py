import os
import yaml
import pandas as pd
import torch
import logging
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from src.utils import setup_logger, set_seed
from src.preprocessor import DataPreprocessor
from src.text.model_factory import TextModelFactory
from src.fusion.utils import ExperimentManager
from src.fusion.dataset import FusionDataset, load_and_merge_data
from src.fusion.backbones import BackboneFactory
from src.fusion.models import FusionClassifier
from src.fusion.trainer import FusionTrainer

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
    
    # 4. Cross-Validation
    n_folds = global_cfg['cv']['n_folds']
    fold_results = []
        
    for fold_id in range(1, n_folds + 1):
        logger.info(f"--- STARTING FOLD {fold_id} ---")
        
        ## 1. SPLIT BY FOLD_ID (Đã có trong DF nhờ hàm merge)
        df_train = df[df['fold_id'] != fold_id]
        df_val = df[df['fold_id'] == fold_id]
        
        # 2. Fit Preprocessor 
        cols_to_exclude = [
            global_cfg['paths']['id_col'], global_cfg['paths']['target_col'],
            global_cfg['paths']['text_col_clinical'], global_cfg['paths']['text_col_radiology'],
            'combined_text', 'subject_id', 'detailed_label', 'target_label', 
            'fold_id' 
        ]
        
        feature_cols = [c for c in df_train.columns if c not in cols_to_exclude]
        prep = DataPreprocessor(df_train[feature_cols], explicit_cat_cols=global_cfg['paths']['cat_cols'])
        tab_pipeline = prep.get_pipeline("dl")
        tab_pipeline.fit(df_train[feature_cols])

        # 3. Loaders
        train_ds = FusionDataset(df_train, prep, tab_pipeline, tokenizer, max_length=max_length)
        val_ds = FusionDataset(df_val, prep, tab_pipeline, tokenizer, max_length=max_length)
        
        train_loader = DataLoader(train_ds, batch_size=exp_config['training']['batch_size'], shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=exp_config['training']['batch_size'], shuffle=False, num_workers=4)
        
        # Backbones
        logger.info("   🏗️  Loading Backbones...")
        tab_backbone = BackboneFactory.get_tabular(exp_config, fold_id)
        text_backbone = BackboneFactory.get_text(exp_config, fold_id)
        
        # Model
        model = FusionClassifier(tab_backbone, text_backbone, exp_config)
        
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
