import yaml
import pandas as pd
import numpy as np
import os
import joblib
from src.data_loader import DataLoader
from src.preprocessor import DataPreprocessor
from src.trainer import Trainer
from src.utils import setup_logger, set_seed
from sklearn.model_selection import StratifiedKFold

def main():
    # 1. Load Config Tabular Gốc
    with open("configs/config.yaml") as f: 
        config = yaml.safe_load(f)
        
    SNAPSHOT_PATH = "configs/text_folds_snapshot.csv"
    
    # Cập nhật thư mục output
    config['output']['result_dir'] = "./results_tabular_filter_data" 
    config['output']['log_dir'] = "./results_tabular_filter_data/logs"
    
    set_seed(config['cv_strategy']['random_state'])
    logger = setup_logger(config['output']['log_dir'], "tabular_filter_data")
    
    logger.info("🚀 STARTING TABULAR TRAINING (FIXED FOLDS FROM SNAPSHOT)")
    
    # 2. Load Data Gốc
    loader = DataLoader(config)
    X_raw, y_raw = loader.load_data()
    
    df_temp = pd.read_csv(loader.data_path)

    X_raw['hadm_id'] = df_temp['hadm_id']
    X_raw[loader.target_col] = y_raw 
    
    # 3. Load Snapshot & Filter (INNER JOIN) - fallback nếu không có snapshot
    if os.path.exists(SNAPSHOT_PATH):
        df_snapshot = pd.read_csv(SNAPSHOT_PATH)
        logger.info(f"   📖 Loaded Snapshot: {len(df_snapshot)} rows")
        
        df_merged = X_raw.merge(df_snapshot[['hadm_id', 'fold_id']], on='hadm_id', how='inner')
        
        y = df_merged[loader.target_col]
        folds = df_merged['fold_id'].values
        
        cols_to_drop = loader.drop_cols + ['fold_id', 'hadm_id', loader.target_col]
        X = df_merged.drop(columns=[c for c in cols_to_drop if c in df_merged.columns], errors='ignore')
        
        logger.info(f"   ✅ Data Aligned Size: {len(X)} (Target should be 18172)")
    else:
        logger.warning(f"Snapshot not found at {SNAPSHOT_PATH}; falling back to standard StratifiedKFold splits.")
        y = y_raw
        folds = np.zeros(len(y_raw), dtype=int)
        skf = StratifiedKFold(n_splits=config['cv_strategy']['n_folds'], shuffle=True, random_state=config['cv_strategy']['random_state'])
        for fold_id, (_, val_idx) in enumerate(skf.split(X_raw, y_raw)):
            folds[val_idx] = fold_id + 1
        cols_to_drop = loader.drop_cols + ['hadm_id', loader.target_col]
        X = X_raw.drop(columns=[c for c in cols_to_drop if c in X_raw.columns], errors='ignore')
        logger.info(f"   ✅ Data size: {len(X)} | Using freshly generated folds")
    
    # 4. Fixed Fold Training Loop
    final_results = {}
    n_folds = config['cv_strategy']['n_folds']
    
    os.makedirs(os.path.join(config['output']['result_dir'], 'models'), exist_ok=True)
    
    for fold_id in range(1, n_folds + 1):
        logger.info(f"\n>>> FIXED FOLD {fold_id}/{n_folds} =============================")
        
        train_mask = (folds != fold_id)
        val_mask = (folds == fold_id)
        
        X_pool, X_test = X.iloc[train_mask], X.iloc[val_mask]
        y_pool, y_test = y.iloc[train_mask], y.iloc[val_mask]
        
        current_ds_name = config.get('current_dataset')
        cat_cols = config['datasets'][current_ds_name].get('categorical_columns', [])
        prep = DataPreprocessor(X_pool, explicit_cat_cols=cat_cols)
        
        trainer = Trainer(X_pool, y_pool, X_test, y_test, prep, logger, config)
        
        trainer.model_dir = os.path.join(config['output']['result_dir'], 'models')
        
        models_to_run = config['models_to_run']
        
        for model_name in models_to_run:
            try:
                metrics = trainer.train_and_eval(model_name, fold_id)
                if model_name not in final_results: final_results[model_name] = []
                final_results[model_name].append(metrics)
            except Exception as e:
                logger.error(f"Failed {model_name} Fold {fold_id}: {e}", exc_info=True)

    # 5. Summary
    print("\n" + "="*50)
    print("FINAL FIXED TABULAR REPORT")
    summary_data = []
    for model, metrics_list in final_results.items():
        if not metrics_list: continue
        avg_metrics = {k: np.mean([m[k] for m in metrics_list]) for k in metrics_list[0].keys()}
        print(f"{model:<15} | AUC: {avg_metrics['AUC']:.4f}")
        summary_data.append({'Model': model, **avg_metrics})
        
    pd.DataFrame(summary_data).to_csv(os.path.join(config['output']['result_dir'], "final_summary.csv"), index=False)

if __name__ == "__main__":
    main()
