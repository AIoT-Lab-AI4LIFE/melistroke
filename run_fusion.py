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
    tokenizer = TextModelFactory.get_tokenizer({'checkpoint': "emilyalsentzer/Bio_ClinicalBERT"})
    
    # 4. Cross-Validation
    skf = StratifiedKFold(n_splits=global_cfg['cv']['n_folds'], shuffle=True, random_state=42)
    fold_results = []
    
    target_col = global_cfg['paths']['target_col']
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df[target_col])):
        fold_id = fold + 1
        logger.info(f"--- STARTING FOLD {fold_id} ---")
        
        # Prep Data for this fold
        df_train, df_val = df.iloc[train_idx], df.iloc[val_idx]
        
        # === FIX LỖI TẠI ĐÂY ===
        # 1. Xác định các cột KHÔNG PHẢI là Feature để loại bỏ
        cols_to_exclude = [
            global_cfg['paths']['id_col'],
            global_cfg['paths']['target_col'],
            global_cfg['paths']['text_col_clinical'],
            global_cfg['paths']['text_col_radiology'],
            'combined_text',
            'subject_id', 'detailed_label', 'target_label' # Các cột rác nếu có
        ]
        
        # 2. Tạo DataFrame chỉ chứa Feature (Num + Cat) để fit Preprocessor
        # Chỉ lấy những cột có trong df_train và không nằm trong danh sách loại trừ
        feature_cols = [c for c in df_train.columns if c not in cols_to_exclude]
        df_train_features_only = df_train[feature_cols]
        
        logger.info(f"   ⚙️  Fitting Tabular Preprocessor on {len(feature_cols)} features...")
        
        # 3. Fit Preprocessor chỉ trên feature columns
        prep = DataPreprocessor(df_train_features_only, explicit_cat_cols=global_cfg['paths']['cat_cols'])
        tab_pipeline = prep.get_pipeline("dl")
        tab_pipeline.fit(df_train_features_only)
        # =======================

        # Datasets (Truyền thêm tab_pipeline đã fit)
        # Lưu ý: FusionDataset sẽ tự dùng prep.num_cols và prep.cat_cols để lấy đúng cột từ df_train đầy đủ
        train_ds = FusionDataset(df_train, prep, tab_pipeline, tokenizer, max_length=512)
        val_ds = FusionDataset(df_val, prep, tab_pipeline, tokenizer, max_length=512)
        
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